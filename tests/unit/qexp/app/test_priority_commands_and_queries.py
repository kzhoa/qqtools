"""Unit tests for Wave 3A priority app commands and read-only queries."""

from __future__ import annotations

import io
from datetime import datetime, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.app.commands import (
    PHASE_HANDLES,
    OperationalError,
    UsageError,
    build_cli_submission_request,
    build_project_store,
    clone_task,
    create_group,
    expedite_tasks,
    parse_manifest_file,
    set_group_config,
    submit_tasks,
)
from qqtools.plugins.qexp.app.commands.setup_lifecycle import init_project
from qqtools.plugins.qexp.app.commands.task_ops import ALLOWED_PHASE_HANDLES_BY_COMMAND
from qqtools.plugins.qexp.app.queries import (
    QueryFacade,
    build_queue_view,
    explain_task_readiness,
    inspect_task,
    list_groups,
    show_group,
)
from qqtools.plugins.qexp.project.group_cell import GroupObservationPolicy
from qqtools.plugins.qexp.project.submission import SubmissionItemInput, SubmissionRequest
from qqtools.plugins.qexp.projections.ready.selector import QueueEngine

_NOW = datetime(2026, 12, 29, 10, 0, 0, tzinfo=timezone.utc)
_MACHINE = kernel.MachineName("m1")
_RUNTIME_ID = kernel.RuntimeId("1" * 64)
_HOST_ID = kernel.HostId("2" * 32)
_BOOT_ID = kernel.BootId("33333333-3333-4333-8333-333333333333")
_PID = kernel.ProjectId("0123456789abcdef")


def _cli_actor() -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=_MACHINE)


def _agent_actor() -> kernel.VerifiedActor:
    return kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.LIVE_AGENT,
        machine_name=_MACHINE,
        runtime_id=_RUNTIME_ID,
    )


def _clock() -> kernel.ClockObservation:
    return kernel.ClockObservation(
        observed_at=_NOW,
        provider=kernel.ClockProviderKind.CONTROLLED_NTP,
        max_skew_seconds=0.0,
    )


def _setup_project(tmp_path: Path) -> tuple[Path, project.ProjectStore, kernel.VerifiedActor]:
    proj_dir = tmp_path / "proj"
    proj_dir.mkdir()
    init_res = init_project(proj_dir, machine_name=_MACHINE)
    shared = init_res.shared_root
    actor = _cli_actor()
    store = build_project_store(shared, actor=actor, project_id=init_res.project_id)
    store.register_machine(
        project.RegisterMachineRequest(
            machine_name=_MACHINE,
            runtime_id=_RUNTIME_ID,
            shared_root=shared,
            host_id=_HOST_ID,
            now_utc=_NOW,
        ),
        actor=actor,
    )
    return shared, store, actor


def _submit_one(
    shared: Path,
    store: project.ProjectStore,
    actor: kernel.VerifiedActor,
    *,
    group: str | None = None,
    lane: kernel.Lane = kernel.Lane.GPU,
    requested_gpus: int | None = 1,
    requested_cpus: int | None = None,
    expedited: bool = False,
    name: str = "job",
) -> kernel.TaskId:
    grp = None if group is None else kernel.GroupName(group)
    placement = (
        kernel.TaskPlacement(mode=kernel.PlacementMode.GROUP, machines=())
        if grp is not None
        else kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(_MACHINE,))
    )
    req = SubmissionRequest(
        items=(
            SubmissionItemInput(
                command=("echo", name),
                working_directory="/tmp",
                lane=lane,
                requested_gpus=requested_gpus,
                requested_cpus=requested_cpus,
                name=name,
                placement=placement,
                expedited=expedited,
            ),
        ),
        target_group=grp,
        create_group=False,
    )
    res = submit_tasks(
        req,
        shared_root=shared,
        actor=actor,
        project_store=store,
        activate=False,
        disclosure_stream=io.StringIO(),
    )
    assert res.outcome == "committed"
    return kernel.TaskId(res.task_ids[0])


def _snapshot_tree(root: Path) -> set[Path]:
    if not root.exists():
        return set()
    return {p.relative_to(root) for p in root.rglob("*")}


# --- Group priority commands ---


def test_create_and_set_group_config_priority_and_lock_internal_merge(tmp_path: Path) -> None:
    shared, store, actor = _setup_project(tmp_path)

    grp = create_group(shared, "train", priority="high", actor=actor, store=store)
    assert grp.priority is kernel.GroupPriority.HIGH

    # Enable live_progress_mode concurrently, then update priority only — must NOT clobber live_progress_mode.
    with_lp = set_group_config(shared, "train", live_progress_mode="on", actor=actor, store=store)
    assert with_lp.observation_policy.live_progress_mode == "on"
    assert with_lp.priority is kernel.GroupPriority.HIGH

    # Guard against pre-reading group outside the lock in set_group_config.
    orig_read_group = store.reader.read_group

    def _forbid_preread(*args: object, **kwargs: object) -> None:
        raise AssertionError("set_group_config must not pre-read group outside GROUP(40, EX)")

    store.reader.read_group = _forbid_preread  # type: ignore[method-assign]
    try:
        updated = set_group_config(shared, "train", priority="low", actor=actor, store=store)
    finally:
        store.reader.read_group = orig_read_group  # type: ignore[method-assign]

    assert updated.priority is kernel.GroupPriority.LOW
    assert updated.observation_policy == GroupObservationPolicy(live_progress_mode="on", source="configured")


def test_group_config_errors(tmp_path: Path) -> None:
    shared, store, actor = _setup_project(tmp_path)

    with pytest.raises(UsageError) as exc_empty:
        set_group_config(shared, "missing", actor=actor, store=store)
    assert exc_empty.value.code == "empty_group_config_update"

    with pytest.raises(UsageError) as exc_bad_prio:
        create_group(shared, "bad", priority="urgent", actor=actor, store=store)
    assert exc_bad_prio.value.code == "invalid_priority"

    with pytest.raises(UsageError) as exc_bad_set:
        set_group_config(shared, "missing", priority="urgent", actor=actor, store=store)
    assert exc_bad_set.value.code == "invalid_priority"

    with pytest.raises(OperationalError) as exc_missing:
        set_group_config(shared, "missing", priority="high", actor=actor, store=store)
    assert exc_missing.value.code == "group_not_found"


# --- Expedite command & read-only dry-run ---


def test_expedite_rejects_all_phase_handles(tmp_path: Path) -> None:
    shared, store, actor = _setup_project(tmp_path)
    assert ALLOWED_PHASE_HANDLES_BY_COMMAND["expedite"] == frozenset()
    for handle in sorted(PHASE_HANDLES):
        with pytest.raises(UsageError) as exc:
            expedite_tasks(shared, [handle], actor=actor, store=store)
        assert exc.value.code == "phase_handle_not_allowed"


def test_expedite_sets_clears_and_dry_run_is_read_only(tmp_path: Path) -> None:
    shared, store, actor = _setup_project(tmp_path)
    tid = _submit_one(shared, store, actor, name="exp-target")

    # Dry-run under read_only_guard creates zero lock files / changes.
    before = _snapshot_tree(shared)
    with storage.read_only_guard("test_expedite_dry_run", process_wide=False):
        dry_set = expedite_tasks(shared, [tid], expedited=True, dry_run=True, actor=actor, store=store)
    assert _snapshot_tree(shared) == before
    assert dry_set.items[0].status == "dry_run"

    # Real expedite sets flag.
    res_set = expedite_tasks(shared, [tid], expedited=True, activate=False, actor=actor, store=store)
    assert res_set.applied_count == 1
    assert res_set.items[0].details.get("expedited") is True
    assert store.reader.read_task(tid, ensure_durable=True).scheduling.expedited is True  # type: ignore[union-attr]

    # Idempotent clear via dry-run and real call.
    res_same = expedite_tasks(shared, [tid], expedited=True, activate=False, actor=actor, store=store)
    assert res_same.skipped_count == 1

    res_clear = expedite_tasks(shared, [tid], expedited=False, activate=False, actor=actor, store=store)
    assert res_clear.applied_count == 1
    assert res_clear.items[0].details.get("expedited") is False
    assert store.reader.read_task(tid, ensure_durable=True).scheduling.expedited is False  # type: ignore[union-attr]


def test_expedite_dry_run_rejects_uncommitted_prepared_even_when_clearing(tmp_path: Path) -> None:
    shared, store, actor = _setup_project(tmp_path)
    req = SubmissionRequest(
        items=(
            SubmissionItemInput(
                command=("echo", "draft"),
                working_directory="/tmp",
                lane=kernel.Lane.GPU,
                requested_gpus=1,
                name="draft",
                placement=kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(_MACHINE,)),
            ),
        ),
        idempotency_key="submit:prepared-draft",
    )
    prepared = store.prepare_submission(req, actor=actor, strict_raw_idempotency=True)
    tid = store.reader.read_submission_page(prepared.operation_id, 0, ensure_durable=True).items[0].task_id

    def _boom(name: str) -> None:
        if name == "before_manifest_commit":
            raise RuntimeError("failpoint:before_manifest_commit")

    with pytest.raises(RuntimeError, match="failpoint:before_manifest_commit"):
        store._services().submission_service.continue_submission(  # type: ignore[attr-defined]
            prepared.operation_id,
            kernel.ExpectedRevision(prepared.prepared_rev),
            actor=actor,
            failpoint=_boom,
        )

    manifest = store.reader.read_submission_manifest(prepared.operation_id, ensure_durable=True)
    assert manifest is not None and manifest.state == "PREPARED"

    before = _snapshot_tree(shared)
    with storage.read_only_guard("test_expedite_uncommitted_dry_run", process_wide=False):
        dry = expedite_tasks(shared, [tid], expedited=False, dry_run=True, actor=actor, store=store)
    assert _snapshot_tree(shared) == before
    assert dry.items[0].status == "skipped"
    assert dry.items[0].reason is not None
    assert dry.items[0].reason.code == "submission_uncommitted"


# --- Manifest precedence & strict bool ---


def test_manifest_expedited_precedence_and_strict_bool(tmp_path: Path) -> None:
    manifest = tmp_path / "batch.yaml"
    manifest.write_text(
        "\n".join(
            [
                "defaults:",
                "  requested_gpus: 1",
                "  expedited: true",
                "tasks:",
                "  - key: inherit_default",
                "    command: ['echo', 'a']",
                "  - key: task_false",
                "    expedited: false",
                "    command: ['echo', 'b']",
            ]
        ),
        encoding="utf-8",
    )

    # No CLI override: task.expedited > defaults.expedited > False
    parsed = parse_manifest_file(manifest, submitting_machine="m1")
    assert [it.expedited for it in parsed.items] == [True, False]

    # CLI override expedited=True wins over both task=False and defaults=True
    parsed_cli_true = parse_manifest_file(manifest, submitting_machine="m1", expedited=True)
    assert [it.expedited for it in parsed_cli_true.items] == [True, True]

    # CLI builder supports expedited
    cli_req = build_cli_submission_request(["echo", "hi"], submitting_machine="m1", expedited=True)
    assert cli_req.items[0].expedited is True

    # Non-bool rejected strictly
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "defaults:\n  expedited: 'yes'\ntasks:\n  - command: ['echo', 'a']\n",
        encoding="utf-8",
    )
    with pytest.raises(UsageError) as exc:
        parse_manifest_file(bad, submitting_machine="m1")
    assert exc.value.code == "invalid_expedited"


# --- clone_task ---


def test_clone_task_defaults_expedited_false_and_preserves_priority_front(tmp_path: Path) -> None:
    shared, store, actor = _setup_project(tmp_path)
    src = _submit_one(shared, store, actor, expedited=True, name="src-exp")
    assert store.reader.read_task(src, ensure_durable=True).scheduling.expedited is True  # type: ignore[union-attr]

    # Default clone does NOT inherit expedited=True
    cloned_default = clone_task(
        src,
        shared_root=shared,
        actor=actor,
        project_store=store,
        activate=False,
        disclosure_stream=io.StringIO(),
    )
    cid_default = kernel.TaskId(cloned_default.task_ids[0])
    assert store.reader.read_task(cid_default, ensure_durable=True).scheduling.expedited is False  # type: ignore[union-attr]

    # Explicit expedited=True + priority="high" (maps to front queue_rank!)
    cloned_exp = clone_task(
        src,
        shared_root=shared,
        actor=actor,
        project_store=store,
        expedited=True,
        priority="high",
        activate=False,
        disclosure_stream=io.StringIO(),
    )
    cid_exp = kernel.TaskId(cloned_exp.task_ids[0])
    agg_exp = store.reader.read_task(cid_exp, ensure_durable=True)
    agg_def = store.reader.read_task(cid_default, ensure_durable=True)
    assert agg_exp is not None and agg_def is not None
    assert agg_exp.scheduling.expedited is True
    assert agg_exp.scheduling.queue_rank < agg_def.scheduling.queue_rank  # type: ignore[operator]


# --- Read-only queries: queue lane pushdown, groups, tasks, readiness ---


def test_queries_expose_priority_and_queue_pushes_lane_filter(tmp_path: Path) -> None:
    shared, store, actor = _setup_project(tmp_path)
    create_group(
        shared, "high-cpu", workers={"m1": {"scheduling_role": "primary"}}, priority="high", actor=actor, store=store
    )
    create_group(
        shared, "low-gpu", workers={"m1": {"scheduling_role": "primary"}}, priority="low", actor=actor, store=store
    )

    # Submit 12 high-priority expedited CPU tasks (> limit=8) — must NOT starve the GPU row when lane="gpu" is passed.
    cpu_req = SubmissionRequest(
        items=tuple(
            SubmissionItemInput(
                command=("echo", f"cpu-{idx}"),
                working_directory="/tmp",
                lane=kernel.Lane.CPU,
                requested_gpus=None,
                requested_cpus=1,
                name=f"cpu-{idx}",
                placement=kernel.TaskPlacement(mode=kernel.PlacementMode.GROUP, machines=()),
                expedited=True,
            )
            for idx in range(12)
        ),
        target_group=kernel.GroupName("high-cpu"),
        create_group=False,
    )
    cpu_res = submit_tasks(
        cpu_req,
        shared_root=shared,
        actor=actor,
        project_store=store,
        activate=False,
        disclosure_stream=io.StringIO(),
    )
    assert cpu_res.outcome == "committed"
    gpu_tid = _submit_one(shared, store, actor, group="low-gpu", lane=kernel.Lane.GPU, requested_gpus=1, name="gpu-0")

    facade = QueryFacade(None, shared_root=shared, process_wide_guard=False)
    assert isinstance(facade.queue_engine(shared), QueueEngine)

    with storage.read_only_guard("test_priority_queries", process_wide=False):
        qview = build_queue_view(
            facade, shared_root=shared, machine_name="m1", lane="gpu", limit=8, timeout_seconds=15.0
        )
        gpu_rows = [row for row in qview.lanes.get("gpu", ()) if row["task_id"] == gpu_tid.value]
        assert len(gpu_rows) == 1, f"warnings={qview.warnings} coverage={qview.coverage}"
        assert gpu_rows[0]["group_priority"] == "low"
        assert gpu_rows[0]["expedited"] is False
        assert gpu_rows[0]["effective_priority"] == "low"

        glist = list_groups(facade, shared_root=shared)
        by_name = {g["group_name"]: g for g in glist.groups}
        assert by_name["high-cpu"]["priority"] == "high"
        assert by_name["low-gpu"]["priority"] == "low"

        gshow = show_group(facade, "low-gpu", shared_root=shared)
        assert gshow.priority == "low"

        tshow = inspect_task(facade, gpu_tid, shared_root=shared, enable_pull=False)
        assert tshow.group_priority == "low"
        assert tshow.expedited is False
        assert tshow.effective_priority == "low"

        tready = explain_task_readiness(facade, gpu_tid, shared_root=shared)
        assert tready.group_priority == "low"
        assert tready.expedited is False
        assert tready.effective_priority == "low"
        assert type(tready.queue_rank) is int
