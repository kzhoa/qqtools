"""Integration tests for P03 (Owner Decision O1=A): strict remote registration admission."""

from __future__ import annotations

import io
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from qqtools.plugins.qexp import kernel
from qqtools.plugins.qexp.app.cli import dispatch
from qqtools.plugins.qexp.app.commands import submission
from qqtools.plugins.qexp.app.commands.activation import ActivationResult
from qqtools.plugins.qexp.app.commands.context import resolve_project
from qqtools.plugins.qexp.app.commands.group_ops import create_group, drain_group_worker
from qqtools.plugins.qexp.app.commands.models import OperationalError
from qqtools.plugins.qexp.app.commands.setup_lifecycle import (
    disable_project,
    enable_project,
    init_agent_runtime,
    init_project,
    register_project,
)
from qqtools.plugins.qexp.app.commands.submission import clone_task, submit_tasks
from qqtools.plugins.qexp.entry.worker import StorageBindingAuthorityGuard
from qqtools.plugins.qexp.isolation import BindingKey, OperationKind
from qqtools.plugins.qexp.isolation.worker import BindingAuthorityFenced
from qqtools.plugins.qexp.kernel import (
    GroupName,
    Incarnation,
    Lane,
    MachineName,
    PlacementMode,
    PrincipalCapabilities,
    PrincipalKind,
    TaskId,
    TaskPlacement,
    VerifiedActor,
)
from qqtools.plugins.qexp.machine.paths import MachinePaths
from qqtools.plugins.qexp.machine.registry import ProjectRegistry
from qqtools.plugins.qexp.project import ProjectStore, SubmissionItemInput, SubmissionRequest
from qqtools.plugins.qexp.project.execution_claim import CommitClaimRequest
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


def test_p03_submit_without_mount_report(tmp_path: Path) -> None:
    rt_a, proj = _setup_proj(tmp_path, machine="host-a")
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
    submit_tasks(req, shared_root=proj / ".qexp", actor=_actor("host-a"), activate=False)
    assert _count_tasks(proj) == 1


def _claim_request(rt: Path) -> SimpleNamespace:
    snap = ProjectRegistry(MachinePaths.resolve(rt)).load_snapshot()
    (binding,) = snap.bindings
    return SimpleNamespace(
        runtime_id=binding.runtime_id,
        binding_key=BindingKey(binding.runtime_id, binding.project_id, binding.binding_generation),
        canonical_shared_root=binding.shared_root,
        registry_revision=snap.revision,
        operation_kind=OperationKind.COMMIT_CLAIM,
        payload=None,
    )


def _file_state(root: Path) -> dict[Path, tuple[int, int]]:
    return {p: (p.stat().st_size, p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("mode", ["command", "manifest", "clone", "default", "explicit", "group"])
def test_disabled_submitter_preserves_placement_and_skips_wake(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    rt, proj = _setup_proj(tmp_path)
    peer = _register_peer(tmp_path, proj, machine="host-b")
    store = ProjectStore(proj / ".qexp", storage=DurableStore())
    wake = Mock(return_value=ActivationResult("started"))
    monkeypatch.setattr(submission, "ensure_local_agent_active", wake)
    local = mode in ("default", "explicit")
    targets = [] if mode == "group" else ["host-a" if local else "host-b"]
    if mode == "clone":
        rc, out, err = _cli(["run", "--cpu", "--json", "--no-activate", "--", "true"], rt=rt, cwd=proj)
        assert rc == 0, (out, err)
        args = ["clone", json.loads(out)["task_ids"][0], "--worker", "host-b", "--json"]
    elif mode == "manifest":
        manifest = proj / "tasks.yml"
        manifest.write_text(
            "tasks:\n"
            "  - key: one\n"
            "    command: ['true']\n"
            "    requested_gpus: 0\n"
            "    requested_cpus: 1\n"
            "    placement: {mode: machines, machines: ['host-b']}\n",
            encoding="utf-8",
        )
        args = ["run", "-f", str(manifest), "--json"]
    else:
        args = ["run", "--cpu", "--json"]
        if mode == "group":
            create_group(proj / ".qexp", "pool", workers={"host-a": {}, "host-b": {}}, actor=_actor())
            args.extend(["--group", "pool"])
        elif mode != "default":
            args.extend(["--worker", targets[0]])
        args.extend(["--", "true"])
    stale = _claim_request(rt)
    disable_project(rt, proj)
    before = _file_state(tmp_path)
    rc, out, err = _cli([args[0], "--dry-run", *args[1:]], rt=rt, cwd=proj)
    assert rc == 0, (out, err)
    assert json.loads(out)["preview"]["tasks"][0]["placement"]["machines"] == targets
    assert _file_state(tmp_path) == before
    rc, out, err = _cli(args, rt=rt, cwd=proj)
    assert rc == 0, (out, err)
    data = json.loads(out)
    assert data["outcome"] == "committed"
    assert "binding_enabled" not in data["project"]
    wake.assert_not_called()
    task = store.reader.read_task(TaskId(data["task_ids"][0]))
    assert task.phase == "queued" and task.active_claim is None
    assert [m.value for m in task.placement.machines] == targets
    if mode == "group":
        assert task.placement.mode == PlacementMode.GROUP
        assert set(store.reader.read_group(GroupName("pool")).worker_set) == {"host-a", "host-b"}
    with pytest.raises(BindingAuthorityFenced, match="requires an enabled binding"):
        StorageBindingAuthorityGuard(rt).verify_before_write(stale)
    if local:
        enable_project(rt, proj)
    _claim_task(store, task.task_id, rt if local else peer)


def _claim_task(store: ProjectStore, task_id: TaskId, rt: Path) -> None:
    envelope = _claim_request(rt)
    guard = StorageBindingAuthorityGuard(rt)
    guard.verify_before_write(envelope)
    resolved = guard.resolve_binding(envelope.binding_key)
    actor = VerifiedActor.for_principal(
        PrincipalKind.LIVE_AGENT,
        machine_name=resolved.machine_name,
        runtime_id=envelope.runtime_id,
        executor_epoch=kernel.Epoch(1),
        registration_generation=resolved.registration_generation,
    )
    task = store.reader.read_task(task_id)
    outcome = store.commit_claim(
        CommitClaimRequest(
            task_id=task_id,
            tx_id=kernel.TxId(f"claim-{task_id.value}"),
            machine_name=resolved.machine_name,
            acquisition_id=kernel.AcquisitionId(f"acq-{task_id.value}"),
            assigned_cpus=task.spec_ref.requested_cpus,
            authority_mode=kernel.AuthorityMode.HOLDER_BOUND,
        ),
        actor=actor,
    )
    assert outcome.status == "committed", outcome.reason
    assert outcome.task.phase == "running"


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_missing_self_registration_requires_enabled_binding(tmp_path: Path, mixed: bool, enabled: bool) -> None:
    rt, proj = _setup_proj(tmp_path)
    _register_peer(tmp_path, proj, machine="host-b")
    if not enabled:
        disable_project(rt, proj)
    cell = ProjectLayout(proj / ".qexp").machine_registration_dir(MachineName("host-a"))
    cell.rename(tmp_path / "removed")
    args = ["--worker", "host-a"]
    if mixed:
        args.extend(["--worker", "host-b"])
    for extra in (["--dry-run"], []):
        rc, out, err = _cli(["run", "--json", "--cpu", "--no-activate", *extra, *args, "--", "true"], rt=rt, cwd=proj)
        if enabled:
            assert rc == 0, (out, err)
            assert json.loads(out)["outcome"] == ("preview" if extra else "committed")
            continue
        assert rc == 1, (out, err)
        assert json.loads(out)["error"]["details"]["invalid_targets"] == [
            {"machine_name": "host-a", "registration_status": "missing"}
        ]
    assert _count_tasks(proj) == int(enabled)


@pytest.mark.parametrize("state", ["absent", "pending", "fenced"])
def test_remote_submission_requires_confirmed_binding(tmp_path: Path, state: str) -> None:
    rt, proj = _setup_proj(tmp_path)
    _register_peer(tmp_path, proj, machine="host-b")
    if state == "absent":
        rt = tmp_path / "unbound"
        init_agent_runtime(rt, machine_name="host-c", allow_volatile_for_test=True)
    else:
        binding = disable_project(rt, proj)
        path = rt / "projects-registry.json"
        registry = json.loads(path.read_text())
        if state == "pending":
            registry["bindings"][0]["recovery_operation_id"] = "op-pending"
        else:
            registry["active_recoveries"][binding.project_id.value] = {
                "operation_id": "op-pending",
                "phase": "awaiting_confirmation",
            }
        path.write_text(json.dumps(registry))
    before = _file_state(tmp_path)
    for extra in (["--dry-run"], []):
        rc, out, err = _cli(
            ["run", "--json", "--cpu", "--no-activate", *extra, "--worker", "host-b", "--", "true"], rt=rt, cwd=proj
        )
        assert rc == 1, (out, err)
        assert json.loads(out)["error"]["code"] == ("project_not_bound" if state == "absent" else "recovery_active")
    assert _file_state(tmp_path) == before


def test_disable_during_submission_fences_claim_and_allows_remote_submission_while_draining(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt, proj = _setup_proj(tmp_path)
    peer = _register_peer(tmp_path, proj, machine="host-b")
    store = ProjectStore(proj / ".qexp", storage=DurableStore())
    wake = Mock(return_value=ActivationResult("started"))
    monkeypatch.setattr(submission, "ensure_local_agent_active", wake)
    args = ["run", "--json", "--cpu", "--", "true"]
    rc, out, err = _cli(args, rt=rt, cwd=proj)
    assert rc == 0, (out, err)
    wake.assert_called_once()
    wake.reset_mock()
    running = TaskId(json.loads(out)["task_ids"][0])
    _claim_task(store, running, rt)
    stale = _claim_request(rt)
    original = ProjectStore.continue_submission

    def disable_before_commit(self, *args, **kwargs):
        disable_project(rt, proj)
        return original(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(ProjectStore, "continue_submission", disable_before_commit)
        rc, out, err = _cli(["run", "--no-activate", *args[1:]], rt=rt, cwd=proj)
    assert rc == 0, (out, err)
    assert store.reader.read_task(TaskId(json.loads(out)["task_ids"][0])).phase == "queued"
    with pytest.raises(BindingAuthorityFenced, match="requires an enabled binding"):
        StorageBindingAuthorityGuard(rt).verify_before_write(stale)
    for extra in (["--dry-run"], []):
        rc, out, err = _cli(["run", "--worker", "host-b", *extra, *args[1:]], rt=rt, cwd=proj)
        assert rc == 0, (out, err)
    _claim_task(store, TaskId(json.loads(out)["task_ids"][0]), peer)
    assert store.reader.read_task(running).phase == "running"
    wake.assert_not_called()


def test_disabled_binding_keeps_management_and_discovery_restrictions(tmp_path: Path) -> None:
    rt, proj = _setup_proj(tmp_path)
    disable_project(rt, proj)
    with pytest.raises(OperationalError) as exc:
        resolve_project(project_arg=proj, runtime_root=rt, require_local_binding=True, env={})
    assert exc.value.code == "project_not_bound"
    rc, out, err = _cli(["run", "--json", "--dry-run", "--", "true"], rt=rt, cwd=tmp_path)
    assert rc == 1, (out, err)
    assert json.loads(out)["error"]["code"] == "no_project_configured"


@pytest.mark.parametrize("retry", [False, True])
@pytest.mark.parametrize("missing_lock", [False, True])
def test_disabled_self_registration_loss_before_locked_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, retry: bool, missing_lock: bool
) -> None:
    rt, proj = _setup_proj(tmp_path)
    _register_peer(tmp_path, proj, machine="host-b")
    disable_project(rt, proj)
    layout = ProjectLayout(proj / ".qexp")
    machine = MachineName("host-a")
    original = ProjectStore.continue_submission

    def lose_registration(self, *args, **kwargs):
        layout.machine_registration_dir(machine).rename(tmp_path / "removed")
        if missing_lock:
            layout.machine_lock_file(machine).unlink()
        if retry:
            raise KeyboardInterrupt
        return original(self, *args, **kwargs)

    args = [
        "run",
        "--json",
        "--cpu",
        "--worker",
        "host-a",
        "--worker",
        "host-b",
        "--idempotency-key",
        "retry-local",
        "--no-activate",
        "--",
        "true",
    ]
    with monkeypatch.context() as patch:
        patch.setattr(ProjectStore, "continue_submission", lose_registration)
        rc, out, err = _cli(args, rt=rt, cwd=proj)
    if retry:
        assert rc != 0, (out, err)
        rc, out, err = _cli(args, rt=rt, cwd=proj)
    assert rc == 1, (out, err)
    result = json.loads(out)
    assert result["error"]["code"] == "unregistered_target_machine"
    assert result["operation"]["state"] == "ABORTED"
