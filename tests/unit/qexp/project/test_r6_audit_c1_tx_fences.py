"""Round-6 Track-1 regression tests for pre-write ScopeFence ordering and cleanup post-lock events.

Covers:
- T1-P0-1: rejected / no-op operations in ``dependency_graph``, ``queue_controls``,
  ``submission``, and ``gather`` must not leave unborn ``PendingTxIntent`` entries on any
  ``ScopeFence``.
- T1-P1-3: ``CleanupService.prepare_task_cleanup`` emits a post-lock ``TaskUpsertedEvent``
  and updates ``hints/activity.json`` when it marks ``cleanup_pending=True``.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, storage
from qqtools.plugins.qexp.project.blobs import ProjectBlobStore
from qqtools.plugins.qexp.project.cleanup import CleanupPrepareRequest, CleanupService
from qqtools.plugins.qexp.project.dependency_graph import (
    DependencyCycleError,
    DependencyEditRequest,
    DependencyGraphStore,
)
from qqtools.plugins.qexp.project.events import DomainEvent, TaskUpsertedEvent
from qqtools.plugins.qexp.project.format import initialize_shared_root
from qqtools.plugins.qexp.project.gather import ArmGatherRequest, GatherStore
from qqtools.plugins.qexp.project.group_cell import GroupCellStore, GroupWorkerEntry
from qqtools.plugins.qexp.project.layout import (
    ProjectLayout,
    dependency_shard_scope_key,
    observation_shard_scope_key,
    ready_owner_scope_key,
)
from qqtools.plugins.qexp.project.locks import LockSpec, ProjectLockManager
from qqtools.plugins.qexp.project.obligations import ObligationStore
from qqtools.plugins.qexp.project.queue_controls import QueueControlService
from qqtools.plugins.qexp.project.registration import RegisterMachineRequest, RegistrationStore
from qqtools.plugins.qexp.project.scope_fence import ScopeFenceStore
from qqtools.plugins.qexp.project.submission import SubmissionItemInput, SubmissionRequest, SubmissionService
from qqtools.plugins.qexp.project.submission_pages import SubmissionPagesStore
from qqtools.plugins.qexp.project.task_cell import (
    TaskActor,
    TaskAggregate,
    TaskCellStore,
    TaskSchedulingState,
    TaskSpecRef,
)
from qqtools.plugins.qexp.project.tx import ProjectTx

_T0 = datetime(2026, 12, 24, 12, 0, 0, tzinfo=timezone.utc)
_T0_STR = "2026-12-24T12:00:00Z"
_PROJECT_ID = kernel.ProjectId("proj-r6-c1-tx-fences")
_MACHINE_A = kernel.MachineName("gpu-01")
_MACHINE_B = kernel.MachineName("gpu-02")
_GROUP = kernel.GroupName("exp-r6")
_CLI = kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=_MACHINE_A)


def _tid(label: str) -> kernel.TaskId:
    return kernel.TaskId.from_entropy(hashlib.sha256(label.encode("utf-8")).digest())


def _digest(label: str) -> kernel.Digest:
    return kernel.Digest(storage.canonical_json_digest({"label": label}))


def _machines(*names: kernel.MachineName) -> kernel.TaskPlacement:
    return kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=tuple(names))


class _RecordingSink:
    def __init__(self, locks: ProjectLockManager) -> None:
        self._locks = locks
        self.events: list[DomainEvent] = []
        self.held_on_emit: list[tuple[Any, ...]] = []

    def on_committed_events(self, events: tuple[DomainEvent, ...]) -> None:
        self.held_on_emit.append(self._locks.held_locks())
        self.events.extend(events)


def _all_pending_intents(layout: ProjectLayout, scope_fences: ScopeFenceStore) -> dict[str, list[str]]:
    """Return ``{scope_key: [tx_id, ...]}`` for any ScopeFence with non-empty pending intents."""
    pending: dict[str, list[str]] = {}
    scopes_dir = layout.shared_root / "scopes"
    if not scopes_dir.exists():
        return pending
    for entry in sorted(scopes_dir.rglob("head.json")):
        rel = entry.relative_to(scopes_dir)
        if len(rel.parts) == 2:
            scope_key = kernel.ScopeKey(rel.parts[0])
            snap = scope_fences.read_scope_fence(scope_key, ensure_durable=False)
            if snap is not None and snap.pending:
                pending[scope_key.value] = sorted(snap.pending.keys())
    return pending


def _pending_for_keys(scope_fences: ScopeFenceStore, keys: tuple[kernel.ScopeKey, ...]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for sk in keys:
        snap = scope_fences.read_scope_fence(sk, ensure_durable=False)
        if snap is not None and snap.pending:
            out[sk.value] = sorted(snap.pending.keys())
    return out


def _make_env(tmp_path: Path) -> dict[str, Any]:
    store = storage.DurableStore()
    root = tmp_path / ".qexp"
    initialize_shared_root(root, storage=store, project_id=_PROJECT_ID, created_at=_T0)
    layout = ProjectLayout(root)
    locks = ProjectLockManager(layout)
    sink = _RecordingSink(locks)
    scope_fences = ScopeFenceStore(layout, project_id=_PROJECT_ID, storage=store, locks=locks)
    blobs = ProjectBlobStore(layout, storage=store, locks=locks)
    tx = ProjectTx(
        layout,
        project_id=_PROJECT_ID,
        storage=store,
        locks=locks,
        scope_fences=scope_fences,
        projection_sink=sink,
        require_class_a_for_multiwriter=False,
    )
    tasks = TaskCellStore(layout, storage=store, locks=locks, blob_store=blobs)
    groups = GroupCellStore(layout, storage=store, locks=locks)
    regs = RegistrationStore(layout, storage=store, locks=locks)
    obligations = ObligationStore(layout, storage=store, locks=locks)
    deps = DependencyGraphStore(
        layout,
        project_id=_PROJECT_ID,
        storage_store=store,
        locks=locks,
        task_store=tasks,
        project_tx=tx,
    )
    gathers = GatherStore(
        layout,
        project_id=_PROJECT_ID,
        storage=store,
        locks=locks,
        scope_fences=scope_fences,
        task_store=tasks,
        group_store=groups,
        registration_store=regs,
        project_tx=tx,
    )
    queue_controls = QueueControlService(
        layout,
        project_id=_PROJECT_ID,
        storage=store,
        locks=locks,
        scope_fences=scope_fences,
        task_store=tasks,
        group_store=groups,
        project_tx=tx,
        projection_sink=sink,
        require_class_a_for_multiwriter=False,
    )
    pages = SubmissionPagesStore(layout, storage=store, locks=locks)
    submissions = SubmissionService(
        layout,
        project_id=_PROJECT_ID,
        storage=store,
        locks=locks,
        scope_fences=scope_fences,
        blob_store=blobs,
        task_store=tasks,
        group_store=groups,
        obligation_store=obligations,
        pages_store=pages,
        dependency_graph=deps,
        project_tx=tx,
        projection_sink=sink,
        require_class_a_for_multiwriter=False,
    )
    cleanup = CleanupService(
        layout,
        project_id=_PROJECT_ID,
        storage=store,
        locks=locks,
        scope_fences=scope_fences,
        blob_store=blobs,
        task_store=tasks,
        registration_store=regs,
        obligation_store=obligations,
        dependency_graph=deps,
        project_tx=tx,
        projection_sink=sink,
        require_class_a_for_multiwriter=False,
    )
    return {
        "layout": layout,
        "storage": store,
        "locks": locks,
        "sink": sink,
        "scope_fences": scope_fences,
        "blobs": blobs,
        "tx": tx,
        "tasks": tasks,
        "groups": groups,
        "regs": regs,
        "obligations": obligations,
        "deps": deps,
        "gathers": gathers,
        "queue_controls": queue_controls,
        "pages": pages,
        "submissions": submissions,
        "cleanup": cleanup,
    }


def _seed_task(
    env: dict[str, Any],
    task_id: kernel.TaskId,
    *,
    phase: str = "queued",
    placement: kernel.TaskPlacement | None = None,
    group_name: kernel.GroupName | None = None,
    queue_rank: int = 1,
) -> TaskAggregate:
    tasks: TaskCellStore = env["tasks"]
    resolved_placement = placement if placement is not None else _machines(_MACHINE_A)
    agg = TaskAggregate(
        task_id=task_id,
        name=f"task-{task_id.value[:6]}",
        created_at=_T0_STR,
        updated_at=_T0_STR,
        phase=phase,  # type: ignore[arg-type]
        phase_changed_at=_T0_STR,
        spec_ref=TaskSpecRef(
            lane=kernel.Lane.GPU,
            requested_gpus=1,
            requested_cpus=None,
            working_directory="/tmp",
            spec_digest=_digest("spec-" + task_id.value),
            inline_spec={"cmd": ["echo", "ok"]},
        ),
        placement=resolved_placement,
        scheduling=TaskSchedulingState(queue_rank=queue_rank),
        actor=TaskActor.from_verified(_CLI),
        group_name=group_name,
        rev=kernel.Revision(1),
    )
    tx: ProjectTx = env["tx"]
    locks: ProjectLockManager = env["locks"]
    res = tx.run_locked_tx(
        locks=(LockSpec(locks.task_key(task_id), mode="exclusive"),),
        scope_touches=(),
        tx_id=kernel.TxId(f"seed-{task_id.value[:8]}"),
        action=lambda: (
            tasks.cell(task_id).cas_publish(
                0,
                agg.to_payload(),
                tx_id=f"seed-{task_id.value[:8]}",
                commit_nonce="0" * 32,
                causal_chain_verifier=lambda _head, _tx, _nonce: True,
            ),
            (),
        ),
        actor=_CLI,
        updated_at=_T0_STR,
    )
    assert isinstance(res.value, storage.Won)
    loaded = tasks.read_task(task_id, ensure_durable=True)
    assert loaded is not None
    return loaded


def _register_machine(env: dict[str, Any], machine: kernel.MachineName, *, gen: str = "r" * 32) -> None:
    regs: RegistrationStore = env["regs"]
    layout: ProjectLayout = env["layout"]
    regs.register_machine(
        RegisterMachineRequest(
            machine_name=machine,
            runtime_id=kernel.RuntimeId(gen * 2),
            shared_root=layout.shared_root,
            registration_generation=kernel.Incarnation(gen),
            now_utc=_T0,
        ),
        actor=_CLI,
    )


def _seed_group(env: dict[str, Any], group_name: kernel.GroupName, workers: tuple[str, ...]) -> None:
    groups: GroupCellStore = env["groups"]
    tx: ProjectTx = env["tx"]
    locks: ProjectLockManager = env["locks"]
    tx.run_locked_tx(
        locks=(LockSpec(locks.group_key(group_name), mode="exclusive"),),
        scope_touches=(),
        tx_id=kernel.TxId(f"seed-grp-{group_name.value}"),
        action=lambda: (
            groups.cell(group_name).cas_publish(
                0,
                groups.prepare_group_write(
                    group_name=group_name,
                    tx_id=kernel.TxId(f"seed-grp-{group_name.value}"),
                    dispatch_state="active",
                    dispatch_epoch=0,
                    worker_set_epoch=1,
                    next_seq=1,
                    pending_submission=None,
                    member_intervals_hot=(),
                    intervals_root=None,
                    worker_set={
                        m: GroupWorkerEntry(
                            state="active",
                            scheduling_role="primary",
                            gpu_limit_gpus=None,
                            state_epoch=1,
                        )
                        for m in workers
                    },
                    cancellation_barriers=(),
                    completed_high_watermark=0,
                    observation_policy=None,
                    updated_at=_T0_STR,
                    actor=_CLI,
                    mutation_fence=None,
                ),
                tx_id=f"seed-grp-{group_name.value}",
                commit_nonce="1" * 32,
                causal_chain_verifier=lambda _head, _tx, _nonce: True,
            ),
            (),
        ),
        actor=_CLI,
        updated_at=_T0_STR,
    )


def test_edit_dependencies_rejected_leaves_no_unborn_scope_intents(tmp_path: Path) -> None:
    env = _make_env(tmp_path)
    deps: DependencyGraphStore = env["deps"]
    scope_fences: ScopeFenceStore = env["scope_fences"]
    t_a, t_b = _tid("dep-a"), _tid("dep-b")
    _seed_task(env, t_a)
    _seed_task(env, t_b)

    dec = deps.edit_dependencies(
        DependencyEditRequest(task_id=t_a, depends_on_task_ids=(t_b,), tx_id=kernel.TxId("dep-valid-1")),
        actor=_CLI,
        updated_at=_T0,
    )
    assert dec.materialized is True

    watched = (
        kernel.ScopeKey("dep:graph"),
        dependency_shard_scope_key(t_a),
        dependency_shard_scope_key(t_b),
        ready_owner_scope_key(_machines(_MACHINE_A)),
        observation_shard_scope_key(t_a),
        observation_shard_scope_key(t_b),
    )

    before_stale = {sk.value: scope_fences.read_scope_fence(sk) for sk in watched}
    with pytest.raises(kernel.ConflictError) as exc_info:
        deps.edit_dependencies(
            DependencyEditRequest(
                task_id=t_b,
                depends_on_task_ids=(t_a,),
                expected_graph_rev=kernel.ExpectedRevision(kernel.Revision(0)),
                tx_id=kernel.TxId("dep-stale-1"),
            ),
            actor=_CLI,
            updated_at=_T0,
        )
    assert exc_info.value.code == "dependency_graph_rev_mismatch"
    for sk in watched:
        after = scope_fences.read_scope_fence(sk)
        assert after == before_stale[sk.value], f"Scope {sk.value} mutated on stale expected_graph_rev"
        if after is not None:
            assert "dep-stale-1" not in after.pending

    before_cycle = {sk.value: scope_fences.read_scope_fence(sk) for sk in watched}
    with pytest.raises(DependencyCycleError):
        deps.edit_dependencies(
            DependencyEditRequest(
                task_id=t_b,
                depends_on_task_ids=(t_a,),
                tx_id=kernel.TxId("dep-cycle-1"),
            ),
            actor=_CLI,
            updated_at=_T0,
        )
    for sk in watched:
        after = scope_fences.read_scope_fence(sk)
        assert after == before_cycle[sk.value], f"Scope {sk.value} mutated on cycle rejection"
        if after is not None:
            assert "dep-cycle-1" not in after.pending


def test_remove_task_edges_noop_leaves_no_unborn_scope_intents(tmp_path: Path) -> None:
    env = _make_env(tmp_path)
    deps: DependencyGraphStore = env["deps"]
    scope_fences: ScopeFenceStore = env["scope_fences"]
    t_solo = _tid("rm-solo")
    _seed_task(env, t_solo)

    watched = (kernel.ScopeKey("dep:graph"), dependency_shard_scope_key(t_solo))
    deps.remove_task_edges(t_solo, tx_id=kernel.TxId("dep-rm-noop"), actor=_CLI, updated_at=_T0)
    assert _pending_for_keys(scope_fences, watched) == {}
    assert _all_pending_intents(env["layout"], scope_fences) == {}


def test_set_task_placement_rejected_leaves_no_unborn_scope_intents(tmp_path: Path) -> None:
    env = _make_env(tmp_path)
    qc: QueueControlService = env["queue_controls"]
    scope_fences: ScopeFenceStore = env["scope_fences"]
    _register_machine(env, _MACHINE_A, gen="a" * 32)
    _register_machine(env, _MACHINE_B, gen="b" * 32)
    t_q = _tid("qc-place")
    _seed_task(env, t_q, placement=_machines(_MACHINE_A))

    watched = (
        kernel.ScopeKey("ready:catalog"),
        ready_owner_scope_key(_machines(_MACHINE_A)),
        ready_owner_scope_key(_machines(_MACHINE_B)),
        observation_shard_scope_key(t_q),
    )

    res = qc.set_task_placement(
        t_q,
        placement=_machines(_MACHINE_B),
        actor=_CLI,
        expected_rev=kernel.ExpectedRevision(kernel.Revision(99)),
        tx_id=kernel.TxId("qc-stale-rev"),
        updated_at=_T0,
    )
    assert res.items[0].status == "rejected"
    assert _pending_for_keys(scope_fences, watched) == {}


def test_record_group_pending_rejected_leaves_no_unborn_scope_intents(tmp_path: Path) -> None:
    env = _make_env(tmp_path)
    subs: SubmissionService = env["submissions"]
    pages: SubmissionPagesStore = env["pages"]
    scope_fences: ScopeFenceStore = env["scope_fences"]
    _register_machine(env, _MACHINE_A, gen="a" * 32)
    _seed_group(env, _GROUP, workers=(_MACHINE_A.value,))

    item = SubmissionItemInput(
        command=("echo", "bad"),
        working_directory="/tmp",
        task_id=_tid("sub-bad-place"),
        placement=_machines(_MACHINE_B),
        name="bad-place",
    )
    req = SubmissionRequest(items=(item,), target_group=_GROUP, create_group=False)
    prepared = subs.prepare_submission(req, actor=_CLI, updated_at=_T0)
    manifest = pages.read_manifest(prepared.operation_id, ensure_durable=True)
    assert manifest is not None

    with pytest.raises(kernel.ConflictError) as exc_info:
        subs._record_group_pending(
            manifest,
            actor=_CLI,
            updated_at=_T0_STR,
            mutation_fence=None,
        )
    assert exc_info.value.code == "placement_machine_not_in_group"

    watched = (kernel.ScopeKey("ready:catalog"), kernel.ScopeKey(f"ready:group.{_GROUP.value}"))
    assert _pending_for_keys(scope_fences, watched) == {}


def test_gather_step_rejected_and_noop_leave_no_unborn_scope_intents(tmp_path: Path) -> None:
    env = _make_env(tmp_path)
    gathers: GatherStore = env["gathers"]
    scope_fences: ScopeFenceStore = env["scope_fences"]
    _register_machine(env, _MACHINE_A, gen="a" * 32)
    t_missing = _tid("gth-missing")
    t_running = _tid("gth-running")
    _seed_task(env, t_running, phase="running")

    outcome = gathers.arm_gather(
        ArmGatherRequest(machine_name=_MACHINE_A, task_id=t_running),
        actor=_CLI,
        updated_at=_T0,
    )
    assert outcome.status == "rejected"
    watched = (
        kernel.ScopeKey(f"ready:gather.{_MACHINE_A.value}"),
        ready_owner_scope_key(_machines(_MACHINE_A)),
        observation_shard_scope_key(t_running),
        observation_shard_scope_key(t_missing),
    )
    assert _pending_for_keys(scope_fences, watched) == {}

    rel = gathers.release_task_gather_binding(
        t_running,
        kernel.GatherBinding(
            gather_id=kernel.GatherId("g-noop"),
            target_machine=_MACHINE_A,
            generation=kernel.Generation(1),
        ),
        actor=_CLI,
        updated_at=_T0,
    )
    assert rel.status == "noop"
    assert _pending_for_keys(scope_fences, watched) == {}


def test_prepare_task_cleanup_emits_task_upserted_and_activity_hint(tmp_path: Path) -> None:
    env = _make_env(tmp_path)
    cleanup: CleanupService = env["cleanup"]
    sink: _RecordingSink = env["sink"]
    layout: ProjectLayout = env["layout"]
    _register_machine(env, _MACHINE_A, gen="a" * 32)
    t_clean = _tid("clean-emit")
    agg = _seed_task(env, t_clean, phase="succeeded")
    sink.events.clear()
    sink.held_on_emit.clear()

    prepared = cleanup.prepare_task_cleanup(
        CleanupPrepareRequest(task_id=t_clean, tx_id=kernel.TxId("prep-clean-emit")),
        actor=_CLI,
        updated_at=_T0 + timedelta(seconds=1),
    )
    assert prepared.created is True

    task_events = [ev for ev in sink.events if isinstance(ev, TaskUpsertedEvent) and ev.task_id == t_clean]
    assert len(task_events) == 1
    ev = task_events[0]
    assert ev.tx_id == kernel.TxId("prep-clean-emit")
    assert ev.task_rev == kernel.Revision(agg.rev.value + 1)
    assert ev.snapshot is not None and ev.snapshot.control.cleanup_pending is True
    assert ev.entered_terminal is False
    assert all(len(held) == 0 for held in sink.held_on_emit)

    hint_path = layout.shared_root / "hints" / "activity.json"
    assert hint_path.exists()
    hint_text = hint_path.read_text(encoding="utf-8")
    assert "prep-clean-emit" in hint_text


def test_gather_marks_live_rev_after_concurrent_task_bump(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """When task.rev advances between _collect_plan and lock acquisition, _mark_scopes uses live rev + 1."""
    env = _make_env(tmp_path)
    gathers: GatherStore = env["gathers"]
    tasks: TaskCellStore = env["tasks"]
    tx: ProjectTx = env["tx"]
    locks: ProjectLockManager = env["locks"]
    scope_fences: ScopeFenceStore = env["scope_fences"]
    _register_machine(env, _MACHINE_A, gen="a" * 32)
    t_queued = _tid("gth-live-rev")
    seeded = _seed_task(env, t_queued, phase="queued")
    assert seeded.rev == kernel.Revision(1)

    recorded_min_revs: dict[str, list[int]] = {}
    orig_mark = scope_fences.mark_pending_pre_write

    def _spy_mark(touch: Any, **kwargs: Any) -> Any:
        recorded_min_revs.setdefault(touch.scope_key.value, []).append(touch.min_source_rev)
        return orig_mark(touch, **kwargs)

    monkeypatch.setattr(scope_fences, "mark_pending_pre_write", _spy_mark)

    orig_collect = gathers._collect_plan
    bumped = False

    def _bump_after_plan(*args: Any, **kwargs: Any) -> Any:
        nonlocal bumped
        plan = orig_collect(*args, **kwargs)
        if not bumped:
            bumped = True
            # Simulate a concurrent writer bumping task.rev from 1 -> 2 before gather acquires locks.
            updated = TaskAggregate(
                task_id=seeded.task_id,
                name=seeded.name,
                created_at=seeded.created_at,
                updated_at=_T0_STR,
                phase=seeded.phase,
                phase_changed_at=seeded.phase_changed_at,
                spec_ref=seeded.spec_ref,
                placement=seeded.placement,
                scheduling=TaskSchedulingState(queue_rank=seeded.scheduling.queue_rank, ready_generation=2),
                actor=seeded.actor,
                rev=kernel.Revision(2),
            )
            tx.run_locked_tx(
                locks=(LockSpec(locks.task_key(t_queued), mode="exclusive"),),
                scope_touches=(),
                tx_id=kernel.TxId("bump-gth-task-rev"),
                action=lambda: (
                    tasks.cell(t_queued).cas_publish(
                        1,
                        updated.to_payload(),
                        tx_id="bump-gth-task-rev",
                        commit_nonce="2" * 32,
                        causal_chain_verifier=lambda _head, _tx, _nonce: True,
                        expected_incarnation=seeded.cell_incarnation.value if seeded.cell_incarnation else None,
                    ),
                    (),
                ),
                actor=_CLI,
                updated_at=_T0_STR,
            )
        return plan

    monkeypatch.setattr(gathers, "_collect_plan", _bump_after_plan)

    outcome = gathers.arm_gather(
        ArmGatherRequest(machine_name=_MACHINE_A, task_id=t_queued),
        actor=_CLI,
        updated_at=_T0,
    )
    assert outcome.status == "armed"
    assert bumped is True
    owner_key = ready_owner_scope_key(_machines(_MACHINE_A)).value
    obs_key = observation_shard_scope_key(t_queued).value
    # Pre-lock plan saw rev=1 (hint=2); live under-lock read sees rev=2 (min_source_rev=3), never stale 2.
    assert 2 not in recorded_min_revs[owner_key]
    assert 2 not in recorded_min_revs[obs_key]
    assert recorded_min_revs[owner_key][0] == 3
    assert recorded_min_revs[obs_key][0] == 3


def test_gather_in_lock_noop_active_same_task_leaves_no_unborn_intents(tmp_path: Path) -> None:
    """In-lock active-slot same-task no-op (replace_existing=False) leaves zero unborn ScopeFence intents."""
    env = _make_env(tmp_path)
    gathers: GatherStore = env["gathers"]
    scope_fences: ScopeFenceStore = env["scope_fences"]
    _register_machine(env, _MACHINE_A, gen="a" * 32)
    t_q = _tid("gth-noop-active")
    _seed_task(env, t_q, phase="queued")

    first = gathers.arm_gather(
        ArmGatherRequest(machine_name=_MACHINE_A, task_id=t_q),
        actor=_CLI,
        updated_at=_T0,
    )
    assert first.status == "armed"

    watched = (
        kernel.ScopeKey(f"ready:gather.{_MACHINE_A.value}"),
        ready_owner_scope_key(_machines(_MACHINE_A)),
        observation_shard_scope_key(t_q),
    )
    before = {sk.value: scope_fences.read_scope_fence(sk) for sk in watched}

    noop = gathers.arm_gather(
        ArmGatherRequest(machine_name=_MACHINE_A, task_id=t_q, replace_existing=False),
        actor=_CLI,
        updated_at=_T0,
    )
    assert noop.status == "noop"
    for sk in watched:
        after = scope_fences.read_scope_fence(sk)
        assert after == before[sk.value], f"Scope {sk.value} mutated on in-lock gather no-op"
