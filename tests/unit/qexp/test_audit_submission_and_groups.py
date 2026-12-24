"""Regression tests for Auditor 2 submission, manifest, placement, and group fixes."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from qqtools.plugins.qexp.app.cli import dispatch
from qqtools.plugins.qexp.app.commands.group_ops import create_group, drain_group_worker
from qqtools.plugins.qexp.app.commands.setup_lifecycle import init_agent_runtime, init_project, register_project
from qqtools.plugins.qexp.kernel import Digest, MachineName, PrincipalCapabilities, PrincipalKind, VerifiedActor
from qqtools.plugins.qexp.machine.paths import MachinePaths
from qqtools.plugins.qexp.project import ProjectStore
from qqtools.plugins.qexp.project.config import REQUIRED_CLASS_A_CHECKS, MountQualificationRecord, ProjectConfigStore
from qqtools.plugins.qexp.project.layout import ProjectLayout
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


def _setup_proj(tmp_path: Path, *, machine: str = "host-a") -> tuple[Path, Path]:
    rt = tmp_path / f"rt-{machine}"
    proj = tmp_path / "proj"
    proj.mkdir(exist_ok=True)
    init_agent_runtime(rt, machine_name=machine, allow_volatile_for_test=True)
    if not (proj / ".qexp").exists():
        init_project(proj, machine_name=machine)
    register_project(rt, proj, allow_volatile_for_test=True)
    return rt, proj


def _actor(machine: str = "host-a") -> VerifiedActor:
    return VerifiedActor(
        PrincipalKind.CLI,
        MachineName(machine),
        PrincipalCapabilities.SUBMIT_WORK
        | PrincipalCapabilities.MUTATE_QUEUE_CONTROL
        | PrincipalCapabilities.MUTATE_GROUP_WORKERS
        | PrincipalCapabilities.ADVANCE_OBLIGATION
        | PrincipalCapabilities.OBSERVE,
    )


def test_a2_2_submission_option_matrix_rejects_invalid_combinations(tmp_path: Path) -> None:
    rt, proj = _setup_proj(tmp_path)
    manifest = proj / "jobs.yml"
    manifest.write_text("tasks:\n  - key: t1\n    command: ['echo', 'ok']\n", encoding="utf-8")

    bad_invocations = [
        ["run", "-f", str(manifest), "--depends-on", "0123456789ab"],
        ["run", "-f", str(manifest), "--name", "override-name"],
        ["run", "-f", str(manifest), "--", "echo", "override"],
        ["run", "--only", "t1", "--", "echo", "hi"],
        ["run", "--deps", "include", "--", "echo", "hi"],
        ["run", "-f", str(manifest), "--deps", "include"],
        ["run", "--quiet", "--dry-run", "--", "echo", "hi"],
    ]
    for argv in bad_invocations:
        rc, _, err = _cli(argv, rt=rt, cwd=proj)
        assert rc == 2, f"Expected exit 2 for {argv}, got {rc}: {err}"

    # Also check clone --quiet --dry-run
    rc_ok, out_ok, err_ok = _cli(["run", "--cpu", "--no-activate", "--json", "--", "true"], rt=rt, cwd=proj)
    assert rc_ok == 0, err_ok
    tid = json.loads(out_ok)["task_ids"][0]
    rc_c, _, _ = _cli(["clone", tid, "--quiet", "--dry-run"], rt=rt, cwd=proj)
    assert rc_c == 2


def _register_extra_machine(tmp_path: Path, proj: Path, *, machine: str) -> Path:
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


def test_a2_3_worker_policy_preserved_on_run_and_clone(tmp_path: Path) -> None:
    rt, proj = _setup_proj(tmp_path, machine="host-a")
    _register_extra_machine(tmp_path, proj, machine="host-b")
    _register_extra_machine(tmp_path, proj, machine="host-c")

    create_group(
        proj / ".qexp",
        "g1",
        workers={
            "host-a": {"scheduling_role": "borrow", "gpu_limit_gpus": 2},
            "host-b": {"scheduling_role": "primary", "gpu_limit_gpus": None},
        },
        actor=_actor("host-a"),
    )

    # Mismatched --workers on existing group fails without mutating policy
    rc_bad, _, _ = _cli(
        ["run", "--cpu", "--group", "g1", "--workers", "host-a", "--no-activate", "--", "true"],
        rt=rt,
        cwd=proj,
    )
    assert rc_bad == 1

    # Exact active-set match succeeds and preserves borrow + cap=2
    rc_ok, out_ok, err_ok = _cli(
        ["run", "--cpu", "--group", "g1", "--workers", "host-a,host-b", "--no-activate", "--json", "--", "true"],
        rt=rt,
        cwd=proj,
    )
    assert rc_ok == 0, err_ok
    tid = json.loads(out_ok)["task_ids"][0]

    store = ProjectStore(proj / ".qexp", storage=DurableStore())
    grp = store.reader.read_group("g1", ensure_durable=True)
    assert grp is not None
    assert grp.worker_set["host-a"].scheduling_role == "borrow"
    assert grp.worker_set["host-a"].gpu_limit_gpus == 2

    # Clone --workers appends host-c without overwriting host-a policy
    rc_cl, _, err_cl = _cli(
        ["clone", tid, "--workers", "host-a,host-c", "--no-activate", "--json"],
        rt=rt,
        cwd=proj,
    )
    assert rc_cl == 0, err_cl
    grp2 = store.reader.read_group("g1", ensure_durable=True)
    assert grp2 is not None
    assert set(grp2.worker_set.keys()) == {"host-a", "host-b", "host-c"}
    assert grp2.worker_set["host-a"].scheduling_role == "borrow"
    assert grp2.worker_set["host-a"].gpu_limit_gpus == 2
    assert grp2.worker_set["host-c"].scheduling_role == "primary"

    # Draining worker rejected on clone --workers
    drain_group_worker(proj / ".qexp", "g1", "host-b", actor=_actor("host-a"))
    rc_drain, _, _ = _cli(
        ["clone", tid, "--workers", "host-b", "--no-activate"],
        rt=rt,
        cwd=proj,
    )
    assert rc_drain == 1


def test_a2_4_default_group_creation_and_manifest_missing_group(tmp_path: Path) -> None:
    rt, proj = _setup_proj(tmp_path, machine="host-a")

    rc_g, _, err_g = _cli(["group", "create", "exp-grp"], rt=rt, cwd=proj)
    assert rc_g == 0, err_g
    store = ProjectStore(proj / ".qexp", storage=DurableStore())
    exp_grp = store.reader.read_group("exp-grp", ensure_durable=True)
    assert exp_grp is not None
    assert "host-a" in exp_grp.worker_set
    assert exp_grp.worker_set["host-a"].state == "active"

    # Command-mode missing group creation seeds submitting machine
    rc_r, _, err_r = _cli(
        ["run", "--cpu", "--group", "auto-cli", "--no-activate", "--", "true"],
        rt=rt,
        cwd=proj,
    )
    assert rc_r == 0, err_r
    cli_grp = store.reader.read_group("auto-cli", ensure_durable=True)
    assert cli_grp is not None and "host-a" in cli_grp.worker_set

    # File-mode missing group named only in YAML creates group and seeds submitting machine
    manifest = proj / "grouped.yml"
    manifest.write_text(
        "group:\n  name: yaml-grp\ntasks:\n  - command: ['true']\n    requested_gpus: 0\n    requested_cpus: 1\n",
        encoding="utf-8",
    )
    rc_f, out_f, err_f = _cli(["run", "-f", str(manifest), "--no-activate", "--json"], rt=rt, cwd=proj)
    assert rc_f == 0, err_f
    data_f = json.loads(out_f)
    assert data_f["group"]["name"] == "yaml-grp"
    assert data_f["group"]["source"] == "manifest"
    assert data_f["group"]["disposition"] == "created"
    yaml_grp = store.reader.read_group("yaml-grp", ensure_durable=True)
    assert yaml_grp is not None and "host-a" in yaml_grp.worker_set


def test_a2_7_placement_current_and_remote_group_validation(tmp_path: Path) -> None:
    rt, proj = _setup_proj(tmp_path, machine="host-a")
    _register_extra_machine(tmp_path, proj, machine="host-b")

    rc, out, err = _cli(
        ["run", "--cpu", "--worker", "current", "--dry-run", "--json", "--", "true"],
        rt=rt,
        cwd=proj,
    )
    assert rc == 0, err
    data = json.loads(out)
    assert data["preview"]["tasks"][0]["placement"]["machines"] == ["host-a"]

    # Unregistered remote target rejected
    rc_unreg, _, _ = _cli(
        ["run", "--cpu", "--worker", "ghost-node", "--dry-run", "--json", "--", "true"],
        rt=rt,
        cwd=proj,
    )
    assert rc_unreg == 1

    # Grouped placement on registered machine not in group rejected
    create_group(proj / ".qexp", "g-only-a", workers={"host-a": {}}, actor=_actor("host-a"))
    rc_notin, _, _ = _cli(
        ["run", "--cpu", "--group", "g-only-a", "--worker", "host-b", "--dry-run", "--json", "--", "true"],
        rt=rt,
        cwd=proj,
    )
    assert rc_notin == 1


def test_a2_8_cross_machine_idempotent_retry_converges(tmp_path: Path) -> None:
    rt_a, proj = _setup_proj(tmp_path, machine="host-a")
    rt_b = _register_extra_machine(tmp_path, proj, machine="host-b")

    rc1, out1, err1 = _cli(
        ["run", "--cpu", "--no-inherit-env", "--idempotency-key", "k-cross-1", "--no-activate", "--json", "--", "true"],
        rt=rt_a,
        cwd=proj,
    )
    assert rc1 == 0, err1
    d1 = json.loads(out1)

    rc2, out2, err2 = _cli(
        ["run", "--cpu", "--no-inherit-env", "--idempotency-key", "k-cross-1", "--no-activate", "--json", "--", "true"],
        rt=rt_b,
        cwd=proj,
    )
    assert rc2 == 0, err2
    d2 = json.loads(out2)
    assert d2["task_ids"] == d1["task_ids"]
    assert d2["operation"]["id"] == d1["operation"]["id"]

    # Also with --worker current
    rc3, out3, err3 = _cli(
        [
            "run",
            "--cpu",
            "--worker",
            "current",
            "--no-inherit-env",
            "--idempotency-key",
            "k-cross-cur",
            "--no-activate",
            "--json",
            "--",
            "true",
        ],
        rt=rt_a,
        cwd=proj,
    )
    assert rc3 == 0, err3
    rc4, out4, err4 = _cli(
        [
            "run",
            "--cpu",
            "--worker",
            "current",
            "--no-inherit-env",
            "--idempotency-key",
            "k-cross-cur",
            "--no-activate",
            "--json",
            "--",
            "true",
        ],
        rt=rt_b,
        cwd=proj,
    )
    assert rc4 == 0, err4
    assert json.loads(out4)["task_ids"] == json.loads(out3)["task_ids"]


def test_a2_9_manifest_omitted_workdir_defaults_to_project_root(tmp_path: Path) -> None:
    rt, proj = _setup_proj(tmp_path)
    cfg_dir = proj / "config"
    cfg_dir.mkdir()
    manifest = cfg_dir / "jobs.yml"
    manifest.write_text(
        "tasks:\n"
        "  - command: ['true']\n"
        "    requested_gpus: 0\n"
        "    requested_cpus: 1\n"
        "  - command: ['true']\n"
        "    requested_gpus: 0\n"
        "    requested_cpus: 1\n"
        "    working_directory: sub\n",
        encoding="utf-8",
    )
    rc, out, err = _cli(["run", "-p", str(proj), "-f", str(manifest), "--dry-run", "--json"], rt=rt, cwd=proj)
    assert rc == 0, err
    tasks = json.loads(out)["preview"]["tasks"]
    assert tasks[0]["working_directory"] == str(proj)
    assert tasks[1]["working_directory"] == str(cfg_dir / "sub")


def test_a2_10_coupled_gpu_cpu_lane_overrides(tmp_path: Path) -> None:
    rt, proj = _setup_proj(tmp_path)

    # Trigger A: clone GPU task with --cpus 4
    rc_gpu, out_gpu, err_gpu = _cli(["run", "--gpus", "1", "--no-activate", "--json", "--", "true"], rt=rt, cwd=proj)
    assert rc_gpu == 0, err_gpu
    gpu_tid = json.loads(out_gpu)["task_ids"][0]

    rc_cl, out_cl, err_cl = _cli(["clone", gpu_tid, "--cpus", "4", "--dry-run", "--json"], rt=rt, cwd=proj)
    assert rc_cl == 0, err_cl
    cl_task = json.loads(out_cl)["preview"]["tasks"][0]
    assert cl_task["lane"] == "cpu"
    assert cl_task["requested_gpus"] == 0
    assert cl_task["requested_cpus"] == 4

    # Trigger B: override CPU manifest task with --gpus 1
    manifest = proj / "cpu.yml"
    manifest.write_text(
        "tasks:\n  - command: ['true']\n    requested_gpus: 0\n    requested_cpus: 2\n",
        encoding="utf-8",
    )
    rc_ov, out_ov, err_ov = _cli(["run", "-f", str(manifest), "--gpus", "1", "--dry-run", "--json"], rt=rt, cwd=proj)
    assert rc_ov == 0, err_ov
    ov_task = json.loads(out_ov)["preview"]["tasks"][0]
    assert ov_task["lane"] == "gpu"
    assert ov_task["requested_gpus"] == 1
    assert ov_task["requested_cpus"] is None


def test_a2_11_submission_json_schema_and_masked_preview_ids(tmp_path: Path) -> None:
    rt, proj = _setup_proj(tmp_path)

    rc_p, out_p, err_p = _cli(["run", "--cpu", "--dry-run", "--json", "--", "echo", "hello"], rt=rt, cwd=proj)
    assert rc_p == 0, err_p
    dp = json.loads(out_p)
    assert dp["schema_version"] == 1
    assert dp["mode"] == "command"
    assert dp["outcome"] == "preview"
    assert dp["project"]["path"] == str(proj)
    assert dp["project"]["project_root"] == str(proj)
    assert dp["group"] == {"name": None, "source": "none", "disposition": None}
    assert dp["operation"] is None
    assert dp["task_ids"] == []
    assert dp["error"] is None
    assert dp["preview"]["group_action"] == "none"
    assert dp["preview"]["worker_additions"] == {}
    assert dp["preview"]["evidence_gaps"] == []
    assert dp["preview"]["tasks"][0]["index"] == 0
    assert dp["preview"]["tasks"][0]["task_id"] is None

    rc_c, out_c, err_c = _cli(["run", "--cpu", "--no-activate", "--json", "--", "echo", "hello"], rt=rt, cwd=proj)
    assert rc_c == 0, err_c
    dc = json.loads(out_c)
    assert dc["schema_version"] == 1
    assert dc["outcome"] == "committed"
    assert dc["operation"]["state"] == "COMMITTED"
    assert len(dc["task_ids"]) == 1
    assert dc["preview"] is None


def test_a2_3_expected_active_workers_revalidated_under_group_lock(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.kernel import ConflictError, ExpectedRevision, GroupName, Lane
    from qqtools.plugins.qexp.project import SubmissionItemInput, SubmissionRequest
    from qqtools.plugins.qexp.project.submission import SubmissionService

    rt, proj = _setup_proj(tmp_path, machine="host-a")
    _register_extra_machine(tmp_path, proj, machine="host-b")
    shared_root = proj / ".qexp"
    actor = _actor("host-a")

    create_group(
        shared_root,
        "g-toctou",
        workers={
            "host-a": {"scheduling_role": "primary", "gpu_limit_gpus": None},
            "host-b": {"scheduling_role": "primary", "gpu_limit_gpus": None},
        },
        actor=actor,
    )

    storage = DurableStore()
    store = ProjectStore(shared_root, storage=storage)
    identity = store.reader.read_project_identity()
    svc = SubmissionService(shared_root, project_id=identity.project_id, storage=storage)
    req = SubmissionRequest(
        items=(
            SubmissionItemInput(
                command=("true",),
                working_directory=str(proj),
                lane=Lane.CPU,
                requested_gpus=0,
                requested_cpus=1,
            ),
        ),
        target_group=GroupName("g-toctou"),
        worker_delta={
            "host-a": {"scheduling_role": "primary", "gpu_limit_gpus": None},
            "host-b": {"scheduling_role": "primary", "gpu_limit_gpus": None},
        },
        expected_active_workers=("host-a", "host-b"),
    )
    prepared = svc.prepare_submission(req, actor=actor)
    assert prepared.manifest.expected_active_workers == ("host-a", "host-b")

    # Mutate group membership between prepare_submission and continue_submission (drain host-b).
    drain_group_worker(shared_root, "g-toctou", "host-b", actor=actor)

    # Fresh SubmissionService instance ensures expected_active_workers comes from the persisted manifest.
    svc2 = SubmissionService(shared_root, project_id=identity.project_id, storage=DurableStore())
    with pytest.raises(ConflictError) as exc_info:
        svc2.continue_submission(
            prepared.operation_id,
            ExpectedRevision(prepared.prepared_rev),
            actor=actor,
        )
    assert exc_info.value.code == "worker_set_mismatch"

    # Group worker_set was NOT mutated back to active.
    grp = store.reader.read_group("g-toctou", ensure_durable=True)
    assert grp is not None
    assert grp.worker_set["host-b"].state == "draining"
