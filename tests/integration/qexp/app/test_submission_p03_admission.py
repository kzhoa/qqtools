"""Integration tests for P03 (Owner Decision O1=A): strict remote registration admission."""

from __future__ import annotations

import io
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp.app.cli import dispatch
from qqtools.plugins.qexp.app.commands.group_ops import create_group, drain_group_worker
from qqtools.plugins.qexp.app.commands.setup_lifecycle import init_agent_runtime, init_project, register_project
from qqtools.plugins.qexp.app.commands.submission import clone_task, submit_tasks
from qqtools.plugins.qexp.kernel import (
    Digest,
    GroupName,
    Incarnation,
    Lane,
    MachineName,
    PlacementMode,
    PrincipalCapabilities,
    PrincipalKind,
    TaskPlacement,
    VerifiedActor,
)
from qqtools.plugins.qexp.machine.paths import MachinePaths
from qqtools.plugins.qexp.project import ProjectStore, SubmissionItemInput, SubmissionRequest
from qqtools.plugins.qexp.project.config import REQUIRED_CLASS_A_CHECKS, MountQualificationRecord, ProjectConfigStore
from qqtools.plugins.qexp.project.layout import ProjectLayout
from qqtools.plugins.qexp.project.registration import RegistrationStore
from qqtools.plugins.qexp.storage import DurableStore


@pytest.fixture(autouse=True)
def _allow_volatile_tmp_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    orig_resolve = MachinePaths.resolve

    def _resolve_allow(cls, root=None, *, env=None, allow_volatile_for_test=False, mountinfo_text=None):
        return orig_resolve(root, env=env, allow_volatile_for_test=True, mountinfo_text=mountinfo_text)

    monkeypatch.setattr(MachinePaths, "resolve", classmethod(_resolve_allow))


def _cli(argv: list[str], *, rt: Path, cwd: Path) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    rc = dispatch.dispatch_cli(
        argv,
        runtime_root=rt,
        cwd=cwd,
        stdout=out,
        stderr=err,
        env={"QEXP_RUNTIME_ROOT": str(rt), "NO_COLOR": "1"},
    )
    return rc, out.getvalue(), err.getvalue()


def _actor(machine: str = "host-a") -> VerifiedActor:
    return VerifiedActor(
        PrincipalKind.CLI,
        MachineName(machine),
        PrincipalCapabilities.SUBMIT_WORK
        | PrincipalCapabilities.MUTATE_QUEUE_CONTROL
        | PrincipalCapabilities.MUTATE_GROUP_WORKERS
        | PrincipalCapabilities.MUTATE_REGISTRATION
        | PrincipalCapabilities.ADVANCE_OBLIGATION
        | PrincipalCapabilities.OBSERVE,
    )


def _setup_proj(tmp_path: Path, *, machine: str = "host-a") -> tuple[Path, Path]:
    rt = tmp_path / f"rt-{machine}"
    proj = tmp_path / "proj"
    proj.mkdir(exist_ok=True)
    init_agent_runtime(rt, machine_name=machine, allow_volatile_for_test=True)
    if not (proj / ".qexp").exists():
        init_project(proj, machine_name=machine)
    register_project(rt, proj, allow_volatile_for_test=True)
    return rt, proj


def _register_peer(tmp_path: Path, proj: Path, *, machine: str) -> Path:
    rt = tmp_path / f"rt-{machine}"
    init_agent_runtime(rt, machine_name=machine, allow_volatile_for_test=True)
    layout = ProjectLayout(proj / ".qexp")
    if not layout.mount_qualification_file.exists():
        rec = MountQualificationRecord(
            qualified=True,
            qualification_mode="two_endpoint",
            class_a_qualified=True,
            canonical_shared_root=str(layout.shared_root),
            qualified_at="2026-01-01T00:00:00Z",
            endpoints=("host-a", machine),
            report_digest=Digest("0" * 64),
            checks={name: True for name in REQUIRED_CLASS_A_CHECKS},
        )
        ProjectConfigStore(layout, storage=DurableStore()).write_mount_qualification(rec)
    register_project(rt, proj, allow_volatile_for_test=True)
    return rt


def _set_registration_status(proj: Path, machine: str, *, status: str) -> None:
    shared_root = proj / ".qexp"
    storage = DurableStore()
    store = ProjectStore(shared_root, storage=storage)
    reg_store = RegistrationStore(store.layout, storage=storage, locks=store.locks)
    m = MachineName(machine)
    cur = reg_store.read_machine_registration(m, ensure_durable=True)
    assert cur is not None
    ts = datetime.now(timezone.utc)
    ts_str = ts.strftime("%Y-%m-%dT%H:%M:%SZ")
    if status == "superseded":
        assert cur.registration_generation is not None
        reg_store.supersede_registration(
            m,
            expected_generation=cur.registration_generation,
            superseded_by_generation=Incarnation("gen-successor-p03"),
            actor=_actor("host-a"),
            now_utc=ts,
        )
    elif status == "retired":
        with reg_store._locked(m, write=True, global_reg=True):
            reg_store._write_transition_locked(
                m,
                cur,
                "retired",
                ts=ts_str,
                actor=_actor("host-a"),
                retired_at=ts_str,
                retirement_reason="p03_test_retire",
            )
    else:
        raise ValueError(f"Unsupported status {status!r}")


def _set_stale_lease(proj: Path, machine: str) -> None:
    """Backdate lease_expires_at on an eligible registration to simulate an offline agent."""
    shared_root = proj / ".qexp"
    storage = DurableStore()
    store = ProjectStore(shared_root, storage=storage)
    reg_store = RegistrationStore(store.layout, storage=storage, locks=store.locks)
    m = MachineName(machine)
    cur = reg_store.read_machine_registration(m, ensure_durable=True)
    assert cur is not None and cur.status == "eligible"
    old_ts = (datetime.now(timezone.utc) - timedelta(days=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with reg_store._locked(m, write=True, global_reg=True):
        from qqtools.plugins.qexp.project.registration import _payload

        reg_store._publish(
            m,
            cur.rev.value,
            _payload(cur, _actor("host-a"), now_str, status="eligible", lease_expires_at=old_ts),
        )


def _count_tasks(proj: Path) -> int:
    store = ProjectStore(proj / ".qexp", storage=DurableStore())
    if not store.layout.tasks_dir.exists():
        return 0
    return sum(1 for entry in store.layout.tasks_dir.iterdir() if entry.is_dir())


def test_p03_eligible_offline_remote_target_admitted_in_preview_and_commit(tmp_path: Path) -> None:
    rt_a, proj = _setup_proj(tmp_path, machine="host-a")
    _register_peer(tmp_path, proj, machine="host-b")
    # Simulate offline peer: no running daemon and stale/expired lease timestamp.
    _set_stale_lease(proj, "host-b")

    rc_p, out_p, err_p = _cli(
        ["run", "--cpu", "--worker", "host-b", "--dry-run", "--json", "--", "echo", "ok"],
        rt=rt_a,
        cwd=proj,
    )
    assert rc_p == 0, err_p
    dp = json.loads(out_p)
    assert dp["outcome"] == "preview"
    assert dp["preview"]["evidence_gaps"] == []
    assert dp["preview"]["tasks"][0]["placement"]["machines"] == ["host-b"]

    assert _count_tasks(proj) == 0

    rc_c, out_c, err_c = _cli(
        ["run", "--cpu", "--worker", "host-b", "--no-activate", "--json", "--", "echo", "ok"],
        rt=rt_a,
        cwd=proj,
    )
    assert rc_c == 0, err_c
    dc = json.loads(out_c)
    assert dc["outcome"] == "committed"
    assert len(dc["task_ids"]) == 1
    # Proves _count_tasks is non-vacuous against Format-7 tasks/<tid>/ layout.
    assert _count_tasks(proj) == 1


@pytest.mark.parametrize(
    ("target_status", "setup_peer"),
    [
        ("missing", False),
        ("retired", True),
        ("superseded", True),
    ],
)
def test_p03_ineligible_remote_target_rejected_in_preview_and_commit(
    tmp_path: Path,
    target_status: str,
    setup_peer: bool,
) -> None:
    rt_a, proj = _setup_proj(tmp_path, machine="host-a")
    if setup_peer:
        _register_peer(tmp_path, proj, machine="host-b")
        _set_registration_status(proj, "host-b", status=target_status)

    before_tasks = _count_tasks(proj)

    for extra_flags in (["--dry-run"], ["--no-activate"]):
        rc, out, err = _cli(
            ["run", "--cpu", "--worker", "host-b", *extra_flags, "--json", "--", "true"],
            rt=rt_a,
            cwd=proj,
        )
        assert rc == 1, f"expected reject for {target_status} {extra_flags}: {out} {err}"
        data = json.loads(out)
        assert data["error"]["code"] == "unregistered_target_machine"
        assert target_status in data["error"]["message"] or "not eligible" in data["error"]["message"]
        details = data["error"]["details"]
        assert details["machine_name"] == "host-b"
        assert details["registration_status"] == target_status
        assert details["invalid_targets"] == [{"machine_name": "host-b", "registration_status": target_status}]

    # Verify actionable remediation steps via direct submit_tasks call.
    req = SubmissionRequest(
        items=(
            SubmissionItemInput(
                command=("true",),
                working_directory=str(proj),
                lane=Lane.CPU,
                requested_cpus=1,
                placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(MachineName("host-b"),)),
            ),
        )
    )
    for dry_run in (True, False):
        with pytest.raises(Exception) as exc_info:
            submit_tasks(req, shared_root=proj / ".qexp", actor=_actor("host-a"), dry_run=dry_run, activate=False)
        err_obj = exc_info.value
        assert getattr(err_obj, "code", None) == "unregistered_target_machine"
        rem_cmds = [step.command for step in getattr(err_obj, "remediation", ())]
        assert any(c.startswith("qexp machine list -p ") and str(proj) in c for c in rem_cmds)
        if target_status == "missing":
            assert any(
                c.startswith("qexp project register ") and "--adopt-existing" not in c and str(proj) in c
                for c in rem_cmds
            )
            assert not any(c.startswith("qexp up") for c in rem_cmds)
        else:
            assert any(c.startswith("qexp project register --adopt-existing ") and str(proj) in c for c in rem_cmds)
            assert not any(c.startswith("qexp up") for c in rem_cmds)

    assert _count_tasks(proj) == before_tasks


def test_p03_mixed_targets_reject_atomically_zero_tasks_created(tmp_path: Path) -> None:
    rt_a, proj = _setup_proj(tmp_path, machine="host-a")
    _register_peer(tmp_path, proj, machine="host-b")
    _set_registration_status(proj, "host-b", status="retired")

    req = SubmissionRequest(
        items=(
            SubmissionItemInput(
                command=("echo", "good"),
                working_directory=str(proj),
                lane=Lane.CPU,
                requested_cpus=1,
                placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(MachineName("host-a"),)),
            ),
            SubmissionItemInput(
                command=("echo", "bad-mixed"),
                working_directory=str(proj),
                lane=Lane.CPU,
                requested_cpus=1,
                placement=TaskPlacement(
                    mode=PlacementMode.MACHINES,
                    machines=(MachineName("ghost-c"), MachineName("host-a"), MachineName("host-b")),
                ),
            ),
        )
    )

    for dry_run in (True, False):
        with pytest.raises(Exception) as exc_info:
            submit_tasks(req, shared_root=proj / ".qexp", actor=_actor("host-a"), dry_run=dry_run, activate=False)
        err_obj = exc_info.value
        assert getattr(err_obj, "code", None) == "unregistered_target_machine"
        assert [dict(entry) for entry in err_obj.details["invalid_targets"]] == [
            {"machine_name": "ghost-c", "registration_status": "missing"},
            {"machine_name": "host-b", "registration_status": "retired"},
        ]

    assert _count_tasks(proj) == 0


def test_p03_group_membership_and_draining_worker_preserved(tmp_path: Path) -> None:
    rt_a, proj = _setup_proj(tmp_path, machine="host-a")
    _register_peer(tmp_path, proj, machine="host-b")
    _register_peer(tmp_path, proj, machine="host-c")

    create_group(
        proj / ".qexp",
        "g-p03",
        workers={"host-a": {}, "host-b": {}},
        actor=_actor("host-a"),
    )
    drain_group_worker(proj / ".qexp", "g-p03", "host-b", actor=_actor("host-a"))

    # Eligible peer host-c is NOT in g-p03 -> rejected in preview and submit.
    for extra in (["--dry-run"], ["--no-activate"]):
        rc, out, _ = _cli(
            ["run", "--cpu", "--group", "g-p03", "--worker", "host-c", *extra, "--json", "--", "true"],
            rt=rt_a,
            cwd=proj,
        )
        assert rc == 1
        assert json.loads(out)["error"]["code"] == "placement_machine_not_in_group"

    # Draining worker host-b cannot be re-added via worker_delta.
    drain_req = SubmissionRequest(
        items=(
            SubmissionItemInput(
                command=("true",),
                working_directory=str(proj),
                lane=Lane.CPU,
                requested_cpus=1,
                placement=TaskPlacement(mode=PlacementMode.GROUP, machines=()),
            ),
        ),
        target_group=GroupName("g-p03"),
        worker_delta={"host-b": {"scheduling_role": "primary"}},
    )
    for dry_run in (True, False):
        with pytest.raises(Exception) as exc_info:
            submit_tasks(drain_req, shared_root=proj / ".qexp", actor=_actor("host-a"), dry_run=dry_run, activate=False)
        assert getattr(exc_info.value, "code", None) == "worker_not_active"

    assert _count_tasks(proj) == 0


def test_p03_idempotency_replay_preserved_on_valid_and_after_rejection(tmp_path: Path) -> None:
    rt_a, proj = _setup_proj(tmp_path, machine="host-a")

    # 1. Rejection on missing peer does NOT consume the idempotency key.
    rc_rej, out_rej, _ = _cli(
        [
            "run",
            "--cpu",
            "--worker",
            "host-b",
            "--no-inherit-env",
            "--idempotency-key",
            "idem-p03",
            "--no-activate",
            "--json",
            "--",
            "true",
        ],
        rt=rt_a,
        cwd=proj,
    )
    assert rc_rej == 1
    assert json.loads(out_rej)["error"]["code"] == "unregistered_target_machine"

    # 2. After registering host-b, the same idempotency key commits cleanly.
    _register_peer(tmp_path, proj, machine="host-b")
    rc1, out1, err1 = _cli(
        [
            "run",
            "--cpu",
            "--worker",
            "host-b",
            "--no-inherit-env",
            "--idempotency-key",
            "idem-p03",
            "--no-activate",
            "--json",
            "--",
            "true",
        ],
        rt=rt_a,
        cwd=proj,
    )
    assert rc1 == 0, err1
    d1 = json.loads(out1)
    assert d1["outcome"] == "committed"
    assert len(d1["task_ids"]) == 1

    # 3. Replaying the same key converges even if host-b is later retired.
    _set_registration_status(proj, "host-b", status="retired")
    rc2, out2, err2 = _cli(
        [
            "run",
            "--cpu",
            "--worker",
            "host-b",
            "--no-inherit-env",
            "--idempotency-key",
            "idem-p03",
            "--no-activate",
            "--json",
            "--",
            "true",
        ],
        rt=rt_a,
        cwd=proj,
    )
    assert rc2 == 0, err2
    assert json.loads(out2)["task_ids"] == d1["task_ids"]


def test_p03_clone_task_rejects_ineligible_remote_target(tmp_path: Path) -> None:
    rt_a, proj = _setup_proj(tmp_path, machine="host-a")
    _register_peer(tmp_path, proj, machine="host-b")

    rc_src, out_src, err_src = _cli(
        ["run", "--cpu", "--worker", "host-a", "--no-activate", "--json", "--", "echo", "src"],
        rt=rt_a,
        cwd=proj,
    )
    assert rc_src == 0, err_src
    src_tid = json.loads(out_src)["task_ids"][0]
    assert _count_tasks(proj) == 1

    _set_registration_status(proj, "host-b", status="retired")
    for dry_run in (True, False):
        with pytest.raises(Exception) as exc_info:
            clone_task(
                src_tid,
                shared_root=proj / ".qexp",
                actor=_actor("host-a"),
                runtime_root=rt_a,
                placement={"mode": "machines", "machines": ["host-b"]},
                dry_run=dry_run,
                activate=False,
            )
        err_obj = exc_info.value
        assert getattr(err_obj, "code", None) == "unregistered_target_machine"
        assert err_obj.details["registration_status"] == "retired"
        assert any(
            c.startswith("qexp project register --adopt-existing ") and str(proj) in c
            for c in (s.command for s in err_obj.remediation)
        )

    assert _count_tasks(proj) == 1


def test_p03_manifest_mixed_batch_rejects_atomically(tmp_path: Path) -> None:
    rt_a, proj = _setup_proj(tmp_path, machine="host-a")
    _register_peer(tmp_path, proj, machine="host-b")
    _set_registration_status(proj, "host-b", status="retired")

    manifest = proj / "mixed.yml"
    manifest.write_text(
        "tasks:\n"
        "  - key: good\n"
        "    command: ['echo', 'ok']\n"
        "    requested_gpus: 0\n"
        "    requested_cpus: 1\n"
        "    placement: {mode: machines, machines: ['host-a']}\n"
        "  - key: bad\n"
        "    command: ['echo', 'nope']\n"
        "    requested_gpus: 0\n"
        "    requested_cpus: 1\n"
        "    placement: {mode: machines, machines: ['host-b', 'ghost-c']}\n",
        encoding="utf-8",
    )

    for extra in (["--dry-run"], ["--no-activate"]):
        rc, out, _ = _cli(["run", "-f", str(manifest), *extra, "--json"], rt=rt_a, cwd=proj)
        assert rc == 1
        data = json.loads(out)
        assert data["error"]["code"] == "unregistered_target_machine"
        assert data["error"]["details"]["invalid_targets"] == [
            {"machine_name": "ghost-c", "registration_status": "missing"},
            {"machine_name": "host-b", "registration_status": "retired"},
        ]

    assert _count_tasks(proj) == 0


def test_p03_class_a_qualification_still_enforced_for_multiwriter(tmp_path: Path) -> None:
    rt_a, proj = _setup_proj(tmp_path, machine="host-a")
    # Remove any mount qualification record so multi-writer commit must fail closed.
    layout = ProjectLayout(proj / ".qexp")
    assert not layout.mount_qualification_file.exists()

    req = SubmissionRequest(
        items=(
            SubmissionItemInput(
                command=("echo", "unqual"),
                working_directory=str(proj),
                lane=Lane.CPU,
                requested_cpus=1,
                placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(MachineName("host-a"),)),
            ),
        )
    )
    with pytest.raises(Exception) as exc_info:
        submit_tasks(
            req,
            shared_root=proj / ".qexp",
            actor=_actor("host-a"),
            require_class_a_for_multiwriter=True,
            activate=False,
        )
    assert getattr(exc_info.value, "code", None) in {"mount_unqualified", "multiwriter_unqualified"}
    assert _count_tasks(proj) == 0
