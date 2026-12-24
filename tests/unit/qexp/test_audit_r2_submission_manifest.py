"""Regression tests for Round-2 CLI/Control-Plane Audit findings (#6-#9, #15, #16, #18-#21, #36, #38)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from qqtools.plugins.qexp.app.cli import dispatch
from qqtools.plugins.qexp.app.commands.context import resolve_target
from qqtools.plugins.qexp.app.commands.group_ops import create_group
from qqtools.plugins.qexp.app.commands.manifest import parse_manifest_file
from qqtools.plugins.qexp.app.commands.models import UsageError
from qqtools.plugins.qexp.app.commands.setup_lifecycle import init_agent_runtime, init_project, register_project
from qqtools.plugins.qexp.app.commands.submission import clone_task, submit_tasks
from qqtools.plugins.qexp.kernel import (
    ConflictError,
    Digest,
    ExpectedRevision,
    GroupName,
    Lane,
    MachineName,
    PlacementMode,
    PrincipalCapabilities,
    PrincipalKind,
    ProjectId,
    TaskId,
    TaskPlacement,
    ValidationError,
    VerifiedActor,
)
from qqtools.plugins.qexp.machine.paths import MachinePaths
from qqtools.plugins.qexp.project import ProjectStore, SubmissionItemInput, SubmissionRequest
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


def _setup_proj(tmp_path: Path, *, machine: str = "host-a") -> tuple[Path, Path]:
    rt = tmp_path / f"rt-{machine}"
    proj = tmp_path / "proj"
    proj.mkdir(exist_ok=True)
    init_agent_runtime(rt, machine_name=machine, allow_volatile_for_test=True)
    if not (proj / ".qexp").exists():
        init_project(proj, machine_name=machine)
    register_project(rt, proj, allow_volatile_for_test=True)
    return rt, proj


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


def test_r2_6_rejects_nonexistent_uncommitted_and_cleaned_prerequisites(tmp_path: Path) -> None:
    rt, proj = _setup_proj(tmp_path)
    store = ProjectStore(proj / ".qexp", storage=DurableStore(), require_class_a_for_multiwriter=False)
    actor = _actor("host-a")
    missing_tid = TaskId.from_entropy(b"missing1")

    # Nonexistent prerequisite in manifest rejected in dry-run preview and execution
    bad_manifest = proj / "bad_dep.yml"
    bad_manifest.write_text(
        f"tasks:\n  - command: ['true']\n    requested_gpus: 0\n    requested_cpus: 1\n    depends_on_task_ids: [{missing_tid.value}]\n",
        encoding="utf-8",
    )
    rc_dry, out_dry, _ = _cli(
        ["run", "-f", str(bad_manifest), "--dry-run", "--json"],
        rt=rt,
        cwd=proj,
    )
    assert rc_dry == 1
    assert json.loads(out_dry)["error"]["code"] == "prereq_not_found"

    bad_req = SubmissionRequest(
        items=(
            SubmissionItemInput(
                command=("true",),
                working_directory=str(proj),
                lane=Lane.CPU,
                requested_gpus=0,
                requested_cpus=1,
                placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(MachineName("host-a"),)),
                depends_on_task_ids=(missing_tid,),
            ),
        )
    )
    with pytest.raises(ValidationError) as exc_prev:
        store.preview_submission(bad_req, actor=actor)
    assert exc_prev.value.code == "prereq_not_found"

    # Uncommitted (PREPARED-only) prerequisite rejected
    prep_only_tid = TaskId.from_entropy(b"preponly")
    prep_req = SubmissionRequest(
        items=(
            SubmissionItemInput(
                command=("true",),
                working_directory=str(proj),
                lane=Lane.CPU,
                requested_gpus=0,
                requested_cpus=1,
                task_id=prep_only_tid,
                placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(MachineName("host-a"),)),
            ),
        )
    )
    store.prepare_submission(prep_req, actor=actor)
    dep_on_prep = SubmissionRequest(
        items=(
            SubmissionItemInput(
                command=("true",),
                working_directory=str(proj),
                lane=Lane.CPU,
                requested_gpus=0,
                requested_cpus=1,
                placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(MachineName("host-a"),)),
                depends_on_task_ids=(prep_only_tid,),
            ),
        )
    )
    # Even if prepare_submission succeeds (L1 invariant), continue_submission rejects at dependency lock
    cp = store.prepare_submission(dep_on_prep, actor=actor)
    with pytest.raises(ValidationError) as exc_cont:
        store.continue_submission(cp.operation_id, ExpectedRevision(cp.prepared_rev), actor=actor)
    assert exc_cont.value.code == "prereq_not_found"

    # Cleaned (tombstoned) prerequisite rejected
    from qqtools.plugins.qexp.kernel import OperationId, Revision
    from qqtools.plugins.qexp.project.task_cell import TaskTombstone

    tomb_tid = TaskId.from_entropy(b"tomb0001")
    store._services().submission_service._tasks.write_tombstone(
        TaskTombstone(
            task_id=tomb_tid,
            cleanup_obligation_id=OperationId("obl-cleanup-seed"),
            cleaned_at="2026-01-01T00:00:00Z",
            cleaned_by_machine=MachineName("host-a"),
            final_task_rev=Revision(1),
            required_machines=(MachineName("host-a"),),
            last_attempt_number=0,
            fencing_epoch=0,
        )
    )
    dep_on_tomb = SubmissionRequest(
        items=(
            SubmissionItemInput(
                command=("true",),
                working_directory=str(proj),
                lane=Lane.CPU,
                requested_gpus=0,
                requested_cpus=1,
                placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(MachineName("host-a"),)),
                depends_on_task_ids=(tomb_tid,),
            ),
        )
    )
    with pytest.raises(ConflictError) as exc_tomb:
        store.preview_submission(dep_on_tomb, actor=actor)
    assert exc_tomb.value.code == "task_cleaned"

    # Same-submission forward key dependency succeeds
    manifest = proj / "chain.yml"
    manifest.write_text(
        "tasks:\n"
        "  - key: second\n"
        "    command: ['true']\n"
        "    requested_gpus: 0\n"
        "    requested_cpus: 1\n"
        "    depends_on_keys: [first]\n"
        "  - key: first\n"
        "    command: ['true']\n"
        "    requested_gpus: 0\n"
        "    requested_cpus: 1\n",
        encoding="utf-8",
    )
    rc_ok, out_ok, err_ok = _cli(["run", "-f", str(manifest), "--no-activate", "--json"], rt=rt, cwd=proj)
    assert rc_ok == 0, err_ok
    assert len(json.loads(out_ok)["task_ids"]) == 2


def test_r2_7_keyed_manifest_replay_with_disclosed_idempotency_key_succeeds(tmp_path: Path) -> None:
    rt, proj = _setup_proj(tmp_path)
    manifest = proj / "keyed.yml"
    manifest.write_text(
        "tasks:\n  - key: train\n    command: ['true']\n    requested_gpus: 0\n    requested_cpus: 1\n",
        encoding="utf-8",
    )
    rc1, out1, err1 = _cli(["run", "-f", str(manifest), "--no-activate", "--json"], rt=rt, cwd=proj)
    assert rc1 == 0, err1
    d1 = json.loads(out1)
    disclosed_key = d1["idempotency_key"]
    assert disclosed_key

    rc2, out2, err2 = _cli(
        ["run", "-f", str(manifest), "--idempotency-key", disclosed_key, "--no-activate", "--json"],
        rt=rt,
        cwd=proj,
    )
    assert rc2 == 0, err2
    d2 = json.loads(out2)
    assert d2["task_ids"] == d1["task_ids"]
    assert d2["operation"]["id"] == d1["operation"]["id"]


def test_r2_8_cross_machine_replay_clone_intent_and_prepared_worker_delta(tmp_path: Path) -> None:
    rt_a, proj = _setup_proj(tmp_path, machine="host-a")
    rt_b = _register_extra_machine(tmp_path, proj, machine="host-b")
    create_group(proj / ".qexp", "g-only-a", workers={"host-a": {}}, actor=_actor("host-a"))

    # 8a: Grouped --worker current on host-a replayed from host-b (outside group) succeeds
    rc1, out1, err1 = _cli(
        [
            "run",
            "--cpu",
            "--group",
            "g-only-a",
            "--worker",
            "current",
            "--no-inherit-env",
            "--idempotency-key",
            "k-grp-cur",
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
    rc2, out2, err2 = _cli(
        [
            "run",
            "--cpu",
            "--group",
            "g-only-a",
            "--worker",
            "current",
            "--no-inherit-env",
            "--idempotency-key",
            "k-grp-cur",
            "--no-activate",
            "--json",
            "--",
            "true",
        ],
        rt=rt_b,
        cwd=proj,
    )
    assert rc2 == 0, err2
    assert json.loads(out2)["task_ids"] == d1["task_ids"]

    # 8b: clone_task preserves raw_placement_intents for --worker current across machines
    src_tid = d1["task_ids"][0]
    cl1 = clone_task(
        src_tid,
        shared_root=proj / ".qexp",
        actor=_actor("host-a"),
        runtime_root=rt_a,
        placement={"mode": "machines", "machines": ["current"]},
        idempotency_key="k-clone-cur",
        submitting_machine="host-a",
        activate=False,
    )
    cl2 = clone_task(
        src_tid,
        shared_root=proj / ".qexp",
        actor=_actor("host-b"),
        runtime_root=rt_b,
        placement={"mode": "machines", "machines": ["current"]},
        idempotency_key="k-clone-cur",
        submitting_machine="host-b",
        activate=False,
    )
    assert cl1.task_ids == cl2.task_ids

    # 8c: PREPARED new-group submission resumed from host-b freezes host-a in group worker set
    store = ProjectStore(proj / ".qexp", storage=DurableStore(), require_class_a_for_multiwriter=False)
    prep_req = SubmissionRequest(
        items=(
            SubmissionItemInput(
                command=("true",),
                working_directory=str(proj),
                lane=Lane.CPU,
                requested_gpus=0,
                requested_cpus=1,
                placement=TaskPlacement(mode=PlacementMode.GROUP, machines=()),
            ),
        ),
        target_group=GroupName("g-freeze-a"),
        create_group=True,
        idempotency_key="k-freeze-a",
    )
    prep = store.prepare_submission(prep_req, actor=_actor("host-a"))
    res = store.continue_submission(prep.operation_id, ExpectedRevision(prep.prepared_rev), actor=_actor("host-b"))
    assert res.status == "committed"
    grp = store.reader.read_group("g-freeze-a", ensure_durable=True)
    assert grp is not None and "host-a" in grp.worker_set and "host-b" not in grp.worker_set


def test_r2_9_idempotency_rejects_different_raw_request_even_when_semantic_matches(tmp_path: Path) -> None:
    rt_a, proj = _setup_proj(tmp_path, machine="host-a")
    rc1, _, err1 = _cli(
        [
            "run",
            "--cpu",
            "--worker",
            "current",
            "--no-inherit-env",
            "--idempotency-key",
            "k-raw-auth",
            "--no-activate",
            "--json",
            "--",
            "true",
        ],
        rt=rt_a,
        cwd=proj,
    )
    assert rc1 == 0, err1

    rc2, out2, _ = _cli(
        [
            "run",
            "--cpu",
            "--worker",
            "host-a",
            "--no-inherit-env",
            "--idempotency-key",
            "k-raw-auth",
            "--no-activate",
            "--json",
            "--",
            "true",
        ],
        rt=rt_a,
        cwd=proj,
    )
    assert rc2 == 1
    assert json.loads(out2)["error"]["code"] == "idempotency_key_conflict"


def test_r2_9_l1_prepare_submission_accepts_matching_semantic_digest_with_different_raw_intent(tmp_path: Path) -> None:
    """L1 prepare_submission() preserves dual-digest replay per qexp_runtime_spec.md."""
    _rt_a, proj = _setup_proj(tmp_path, machine="host-a")
    store = ProjectStore(proj / ".qexp", storage=DurableStore(), require_class_a_for_multiwriter=False)
    actor = _actor("host-a")
    item = SubmissionItemInput(
        command=("true",),
        working_directory=str(proj),
        lane=Lane.CPU,
        requested_gpus=0,
        requested_cpus=1,
        placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(MachineName("host-a"),)),
    )
    req1 = SubmissionRequest(
        items=(item,),
        idempotency_key="k-l1-dual",
        raw_placement_intents=({"mode": "machines", "machines": ["current"]},),
    )
    req2 = SubmissionRequest(
        items=(item,),
        idempotency_key="k-l1-dual",
        raw_placement_intents=({"mode": "machines", "machines": ["host-a"]},),
    )
    preview1 = store.preview_submission(req1, actor=actor)
    preview2 = store.preview_submission(req2, actor=actor)
    assert preview1.semantic_digest == preview2.semantic_digest
    assert preview1.raw_request_digest != preview2.raw_request_digest
    prep1 = store.prepare_submission(req1, actor=actor)
    prep2 = store.prepare_submission(req2, actor=actor)
    assert prep2.reused_existing is True
    assert prep2.operation_id == prep1.operation_id


def test_r2_15_submission_requires_verified_local_binding_and_allows_remote_target(tmp_path: Path) -> None:
    # Uninitialized runtime must not fall back to "local"
    proj = tmp_path / "proj"
    proj.mkdir()
    init_project(proj, machine_name="host-a")
    rt_uninit = tmp_path / "rt-uninit"
    rc_uninit, out_uninit, _ = _cli(["run", "--cpu", "-p", str(proj), "--json", "--", "true"], rt=rt_uninit, cwd=proj)
    assert rc_uninit == 1
    assert json.loads(out_uninit)["error"]["code"] == "machine_not_initialized"

    # Initialized runtime without local project binding fails closed
    rt_a = tmp_path / "rt-host-a"
    init_agent_runtime(rt_a, machine_name="host-a", allow_volatile_for_test=True)
    rc_unbound, out_unbound, _ = _cli(["run", "--cpu", "-p", str(proj), "--json", "--", "true"], rt=rt_a, cwd=proj)
    assert rc_unbound == 1
    assert json.loads(out_unbound)["error"]["code"] == "project_not_bound"

    # Bound host-a targeting registered peer host-b succeeds
    register_project(rt_a, proj, allow_volatile_for_test=True)
    _register_extra_machine(tmp_path, proj, machine="host-b")
    rc_rem, out_rem, err_rem = _cli(
        ["run", "--cpu", "-p", str(proj), "--worker", "host-b", "--no-activate", "--json", "--", "true"],
        rt=rt_a,
        cwd=proj,
    )
    assert rc_rem == 0, err_rem
    assert len(json.loads(out_rem)["task_ids"]) == 1


def test_r2_16_preview_preserves_spilled_dependencies(tmp_path: Path) -> None:
    rt, proj = _setup_proj(tmp_path)
    store = ProjectStore(proj / ".qexp", storage=DurableStore(), require_class_a_for_multiwriter=False)
    actor = _actor("host-a")
    prereqs: list[TaskId] = []
    # Seed 65 committed prerequisite tasks
    seed_items = tuple(
        SubmissionItemInput(
            command=("true",),
            working_directory=str(proj),
            lane=Lane.CPU,
            requested_gpus=0,
            requested_cpus=1,
            placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(MachineName("host-a"),)),
        )
        for _ in range(65)
    )
    seed_res = submit_tasks(
        SubmissionRequest(items=seed_items),
        shared_root=proj / ".qexp",
        actor=actor,
        runtime_root=rt,
        activate=False,
    )
    prereqs = [TaskId(tid) for tid in seed_res.task_ids]
    dep_req = SubmissionRequest(
        items=(
            SubmissionItemInput(
                command=("true",),
                working_directory=str(proj),
                lane=Lane.CPU,
                requested_gpus=0,
                requested_cpus=1,
                placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(MachineName("host-a"),)),
                depends_on_task_ids=tuple(prereqs),
            ),
        )
    )
    res = submit_tasks(
        dep_req,
        shared_root=proj / ".qexp",
        actor=actor,
        runtime_root=rt,
        dry_run=True,
        activate=False,
        project_store=store,
    )
    assert res.outcome == "preview"
    assert res.preview is not None
    assert res.preview["blob_spill_count"] >= 1
    assert len(res.preview["tasks"][0]["depends_on_task_ids"]) == 65


def test_r2_18_submission_json_v1_emitted_on_parse_and_activation_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt, proj = _setup_proj(tmp_path)
    manifest = proj / "m.yml"
    manifest.write_text("tasks:\n  - command: ['true']\n", encoding="utf-8")

    # Parse/option error on run --json emits Submission JSON v1
    rc_bad, out_bad, _ = _cli(["run", "-f", str(manifest), "--name", "bad", "--json"], rt=rt, cwd=proj)
    assert rc_bad == 2
    d_bad = json.loads(out_bad)
    assert d_bad["schema_version"] == 1
    assert d_bad["mode"] == "file"
    assert d_bad["outcome"] == "rejected"
    assert d_bad["task_ids"] == []
    assert d_bad["preview"] is None
    assert d_bad["error"]["code"] == "invalid_input"

    # Post-commit activation failure populates error instead of null
    from qqtools.plugins.qexp.app.commands import activation
    from qqtools.plugins.qexp.app.commands import submission as sub_cmd

    monkeypatch.setattr(
        sub_cmd,
        "ensure_local_agent_active",
        lambda *a, **kw: activation.ActivationResult(outcome="failed", detail="boom"),
    )
    rc_act, out_act, _ = _cli(["run", "--cpu", "--json", "--", "true"], rt=rt, cwd=proj)
    assert rc_act == 1
    d_act = json.loads(out_act)
    assert d_act["outcome"] == "committed"
    assert len(d_act["task_ids"]) == 1
    assert d_act["error"] is not None and d_act["error"]["code"] == "activation_failed"


def test_r2_19_preview_masks_generated_manifest_ids_and_exposes_keys(tmp_path: Path) -> None:
    rt, proj = _setup_proj(tmp_path)
    manifest = proj / "keys.yml"
    manifest.write_text(
        "tasks:\n"
        "  - key: prep\n"
        "    command: ['echo', 'prep']\n"
        "    requested_gpus: 0\n"
        "    requested_cpus: 1\n"
        "  - key: train\n"
        "    command: ['echo', 'train']\n"
        "    requested_gpus: 0\n"
        "    requested_cpus: 1\n"
        "    depends_on_keys: [prep]\n",
        encoding="utf-8",
    )
    rc, out, err = _cli(["run", "-f", str(manifest), "--dry-run", "--json"], rt=rt, cwd=proj)
    assert rc == 0, err
    tasks = json.loads(out)["preview"]["tasks"]
    assert tasks[0]["task_id"] is None
    assert tasks[0]["key"] == "prep"
    assert tasks[0]["sources"]["task_id"] == "generated"
    assert tasks[1]["task_id"] is None
    assert tasks[1]["key"] == "train"
    assert tasks[1]["depends_on_keys"] == ["prep"]
    assert tasks[1]["depends_on_task_ids"] == []


def test_r2_20_explicit_empty_workers_does_not_seed_origin_machine(tmp_path: Path) -> None:
    rt, proj = _setup_proj(tmp_path)
    manifest = proj / "empty_workers.yml"
    manifest.write_text(
        "group:\n"
        "  name: g-empty\n"
        "  workers: []\n"
        "tasks:\n"
        "  - command: ['true']\n"
        "    requested_gpus: 0\n"
        "    requested_cpus: 1\n",
        encoding="utf-8",
    )
    rc_dry, out_dry, err_dry = _cli(["run", "-f", str(manifest), "--dry-run", "--json"], rt=rt, cwd=proj)
    assert rc_dry == 2
    assert json.loads(out_dry)["error"]["code"] == "invalid_workers"

    rc_run, out_run, _ = _cli(["run", "-f", str(manifest), "--no-activate", "--json"], rt=rt, cwd=proj)
    assert rc_run == 2
    assert json.loads(out_run)["error"]["code"] == "invalid_workers"


def test_r2_21_manifest_placement_inherits_defaults_machines_mode(tmp_path: Path) -> None:
    manifest = tmp_path / "inherit_place.yml"
    manifest.write_text(
        "defaults:\n"
        "  placement:\n"
        "    mode: machines\n"
        "    machines: [host-a]\n"
        "tasks:\n"
        "  - command: ['true']\n"
        "    requested_gpus: 0\n"
        "    requested_cpus: 1\n"
        "    placement:\n"
        "      machines: [host-b]\n",
        encoding="utf-8",
    )
    parsed = parse_manifest_file(manifest, submitting_machine="host-a")
    assert parsed.items[0].placement == TaskPlacement(
        mode=PlacementMode.MACHINES,
        machines=(MachineName("host-b"),),
    )


def test_r2_36_explicit_submission_path_never_routes_to_colliding_project_id(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    init_agent_runtime(rt, machine_name="host-a", allow_volatile_for_test=True)

    proj_other = tmp_path / "other"
    proj_other.mkdir()
    other_pid = ProjectId("0123456789abcdef0123456789")
    init_project(proj_other, machine_name="host-a", project_id=other_pid)
    register_project(rt, proj_other, allow_volatile_for_test=True)

    # Create a directory whose basename equals other_pid.value, initialized as a DIFFERENT project
    proj_dir = tmp_path / other_pid.value
    proj_dir.mkdir()
    local_pid = ProjectId("fedcba9876543210fedcba9876")
    init_project(proj_dir, machine_name="host-a", project_id=local_pid)
    register_project(rt, proj_dir, allow_volatile_for_test=True)

    rc, out, err = _cli(
        ["run", "--cpu", "-p", other_pid.value, "--no-activate", "--json", "--", "true"], rt=rt, cwd=tmp_path
    )
    assert rc == 0, err
    data = json.loads(out)
    assert Path(data["project"]["path"]) == proj_dir


def test_r2_38_resolve_target_enforces_allowed_phase_handles() -> None:
    res = resolve_target("@queued", allow_phase_handle=True, allowed_phase_handles=frozenset({"@queued"}))
    assert res.kind == "phase_handle" and res.phase_handle == "@queued"

    with pytest.raises(UsageError) as exc_info:
        resolve_target("@blocked", allow_phase_handle=True, allowed_phase_handles=frozenset({"@queued"}))
    assert exc_info.value.code == "phase_handle_not_allowed"


def test_r2_b2_submission_error_receipts_preserve_frozen_context_and_null_disposition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt, proj = _setup_proj(tmp_path)
    missing_tid = TaskId.from_entropy(b"missb201")

    # 1. Post-resolution ValidationError (prereq_not_found) targeting a new group:
    # must emit resolved project + group name + disposition=None (never "created").
    bad_dep_manifest = proj / "bad_dep_b2.yml"
    bad_dep_manifest.write_text(
        "tasks:\n"
        "  - command: ['true']\n"
        "    requested_gpus: 0\n"
        "    requested_cpus: 1\n"
        f"    depends_on_task_ids: [{missing_tid.value}]\n",
        encoding="utf-8",
    )
    rc_pre, out_pre, _ = _cli(
        [
            "run",
            "-f",
            str(bad_dep_manifest),
            "--group",
            "g-uncreated",
            "--no-activate",
            "--json",
        ],
        rt=rt,
        cwd=proj,
    )
    assert rc_pre == 1, out_pre
    d_pre = json.loads(out_pre)
    assert d_pre["outcome"] == "rejected"
    assert d_pre["error"]["code"] == "prereq_not_found"
    assert Path(d_pre["project"]["path"]) == proj
    assert d_pre["group"]["name"] == "g-uncreated"
    assert d_pre["group"]["source"] == "cli"
    assert d_pre["group"]["disposition"] is None

    # 2. Post-resolution OperationalError (worker_set_mismatch) on an existing group:
    create_group(proj / ".qexp", "g-mismatch", workers={"host-a": {}}, actor=_actor("host-a"))
    rc_mis, out_mis, _ = _cli(
        [
            "run",
            "--cpu",
            "--group",
            "g-mismatch",
            "--workers",
            "host-b",
            "--no-activate",
            "--json",
            "--",
            "true",
        ],
        rt=rt,
        cwd=proj,
    )
    assert rc_mis == 1
    d_mis = json.loads(out_mis)
    assert d_mis["outcome"] == "rejected"
    assert d_mis["error"]["code"] == "worker_set_mismatch"
    assert Path(d_mis["project"]["path"]) == proj
    assert d_mis["group"]["name"] == "g-mismatch"
    assert d_mis["group"]["source"] == "cli"
    assert d_mis["group"]["disposition"] is None

    # 3. Post-prepare locked ValidationError("prereq_not_found") during continue_submission():
    # must preserve durable operation.id and idempotency_key with disposition=None.
    def _fail_continue(self, op_id, expected_rev, *, actor, fence=None):
        raise ValidationError("prereq_not_found", "Locked prerequisite vanished after prepare.")

    monkeypatch.setattr(ProjectStore, "continue_submission", _fail_continue)
    rc_post, out_post, _ = _cli(
        [
            "run",
            "--cpu",
            "--group",
            "g-post-fail",
            "--idempotency-key",
            "k-post-prepare",
            "--no-activate",
            "--json",
            "--",
            "true",
        ],
        rt=rt,
        cwd=proj,
    )
    assert rc_post == 1, out_post
    d_post = json.loads(out_post)
    assert d_post["outcome"] == "rejected"
    assert d_post["error"]["code"] == "prereq_not_found"
    assert Path(d_post["project"]["path"]) == proj
    assert d_post["group"]["name"] == "g-post-fail"
    assert d_post["group"]["source"] == "cli"
    assert d_post["group"]["disposition"] is None
    assert d_post["operation"] is not None and d_post["operation"]["id"]
    assert d_post["idempotency_key"] == "k-post-prepare"

    # 4. Preparation failure with omitted --idempotency-key must preserve the generated key.
    def _fail_prepare(self, req, *, actor, fence=None, strict_raw_idempotency=False):
        raise ValidationError("prepare_failed", "Simulated preparation failure.")

    monkeypatch.setattr(ProjectStore, "prepare_submission", _fail_prepare)
    rc_prep, out_prep, _ = _cli(
        [
            "run",
            "--cpu",
            "--group",
            "g-prep-fail",
            "--no-activate",
            "--json",
            "--",
            "true",
        ],
        rt=rt,
        cwd=proj,
    )
    assert rc_prep == 1, out_prep
    d_prep = json.loads(out_prep)
    assert d_prep["outcome"] == "rejected"
    assert d_prep["error"]["code"] == "prepare_failed"
    assert Path(d_prep["project"]["path"]) == proj
    assert d_prep["group"]["name"] == "g-prep-fail"
    assert d_prep["group"]["source"] == "cli"
    assert d_prep["group"]["disposition"] is None
    assert isinstance(d_prep["idempotency_key"], str) and d_prep["idempotency_key"].startswith("submit:")
