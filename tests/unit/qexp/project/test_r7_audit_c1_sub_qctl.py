"""Regression tests for Round-7 Track-1 P0 fixes in ``queue_controls`` and ``submission``."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from qqtools.plugins.qexp import kernel, storage
from qqtools.plugins.qexp.project import (
    NULL_PROJECTION_SINK,
    ProjectStore,
    RegisterMachineRequest,
    SubmissionItemInput,
    SubmissionRequest,
    observation_shard_scope_key,
    ready_owner_scope_key,
)
from qqtools.plugins.qexp.project.dependency_graph import dependency_shard_index
from qqtools.plugins.qexp.project.submission import FinalizeSubmissionStepRequest, _hash_tx_id
from qqtools.plugins.qexp.projections.coverage.publisher import (
    LeafApplyResult,
    MonotonicProjectionPublisher,
    _is_leaf_scope,
)

_T0 = datetime(2026, 12, 24, 12, 0, 0, tzinfo=timezone.utc)
_M1 = kernel.MachineName("gpu-01")
_M2 = kernel.MachineName("gpu-02")
_GROUP = kernel.GroupName("grp-r7-c1")
_READY_CATALOG_SCOPE = kernel.ScopeKey("ready:catalog")
_DEP_GRAPH_SCOPE = kernel.ScopeKey("dep:graph")
_CLI_ACTOR = kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=_M1)
_AGENT_ACTOR = kernel.VerifiedActor.for_principal(
    kernel.PrincipalKind.LIVE_AGENT,
    machine_name=_M1,
    runtime_id=kernel.RuntimeId("1" * 64),
    executor_epoch=kernel.Epoch(1),
    registration_generation=kernel.Incarnation("1" * 32),
)
_ABORT_REASON = kernel.ReasonRef(namespace="cli", code="user_cancelled")


def _ts(offset_seconds: int = 0) -> datetime:
    return _T0 + timedelta(seconds=offset_seconds)


def _init_project(tmp_path: Path) -> tuple[ProjectStore, MonotonicProjectionPublisher]:
    root = tmp_path / "shared"
    store = ProjectStore(
        root,
        storage=storage.DurableStore(),
        projection_sink=NULL_PROJECTION_SINK,
        require_class_a_for_multiwriter=False,
        now_fn=lambda: _T0,
    )
    store.initialize_project(actor=_CLI_ACTOR, updated_at=_ts(0))
    for idx, machine in enumerate((_M1, _M2), start=1):
        runtime_id = kernel.RuntimeId(f"{idx}" * 64)
        reg_gen = kernel.Incarnation(f"{idx}" * 32)
        store.register_machine(
            RegisterMachineRequest(
                machine_name=machine,
                runtime_id=runtime_id,
                shared_root=root,
                host_id=kernel.HostId(f"host-r7-{idx}"),
                registration_generation=reg_gen,
                now_utc=_ts(idx),
            ),
            actor=kernel.VerifiedActor.for_principal(
                kernel.PrincipalKind.LIVE_AGENT,
                machine_name=machine,
                runtime_id=runtime_id,
                executor_epoch=kernel.Epoch(1),
                registration_generation=reg_gen,
            ),
        )
    return store, MonotonicProjectionPublisher(store)


def _submit_item(
    cmd: str = "echo ok",
    *,
    machine: kernel.MachineName = _M1,
    depends_on: tuple[kernel.TaskId, ...] = (),
) -> SubmissionItemInput:
    return SubmissionItemInput(
        command=(cmd,),
        working_directory="/tmp",
        lane=kernel.Lane.GPU,
        requested_gpus=1,
        placement=kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (machine,)),
        depends_on_task_ids=depends_on,
    )


def _budget() -> kernel.WorkBudget:
    ticks = [0]

    def _clock_ns() -> int:
        ticks[0] += 1_000
        return ticks[0]

    return kernel.WorkBudget(
        kernel.WorkBudgetPolicy(items_limit=32, operations_limit=128, soft_deadline_ms=60_000, initial_batch_size=8),
        clock_ns=_clock_ns,
    )


class _NoopLeafApplier:
    def apply_to_leaf(
        self,
        manifest: object,
        _deltas: object,
        *,
        clear_all_floors: bool = False,
    ) -> LeafApplyResult:
        del clear_all_floors
        return LeafApplyResult(
            view_root=None if manifest is None else getattr(manifest, "root_ref", None),
            view_root_digest=None if manifest is None else getattr(manifest, "root_digest", None),
            changed=False,
        )


def _reconcile_scope(
    publisher: MonotonicProjectionPublisher,
    scope_key: kernel.ScopeKey,
) -> tuple[object, ...]:
    if _is_leaf_scope(scope_key):
        return publisher.reconcile_stalled_pending(
            scope_key,
            actor=_AGENT_ACTOR,
            max_intents=16,
            applier=_NoopLeafApplier(),
            submission_delta_builder=lambda _intent, _manifest: (),
        )
    return publisher.reconcile_stalled_pending(scope_key, actor=_AGENT_ACTOR, max_intents=16)


def _submit_now(
    store: ProjectStore,
    req: SubmissionRequest,
    *,
    offset_seconds: int,
) -> tuple[kernel.TaskId, ...]:
    services = store._services()
    prep = services.submission_service.prepare_submission(req, actor=_CLI_ACTOR, updated_at=_ts(offset_seconds))
    res = services.submission_service.continue_submission(
        prep.operation_id,
        kernel.ExpectedRevision(prep.prepared_rev),
        actor=_CLI_ACTOR,
        updated_at=_ts(offset_seconds + 1),
    )
    assert res.status == "committed"
    return res.task_ids


def test_t1_p0_1_cross_owner_placement_high_task_rev_reconciles_catalog(tmp_path: Path) -> None:
    """Cross-owner ``set_task_placement`` must stamp ``ready:catalog`` with ``entity_kind='task'``."""
    store, publisher = _init_project(tmp_path)
    services = store._services()

    task_ids = _submit_now(
        store,
        SubmissionRequest(
            idempotency_key="sub-t1-p0-1",
            items=(_submit_item(machine=_M1),),
        ),
        offset_seconds=10,
    )
    tid = task_ids[0]
    assert store.reader.read_task(tid, ensure_durable=True) is not None

    # Bump task.rev well above ready:catalog.rev via same-owner pause/resume mutations.
    for step in range(3):
        p_env = services.queue_control_service.pause_tasks(
            (tid,),
            actor=_CLI_ACTOR,
            updated_at=_ts(20 + step * 2),
        )
        assert p_env.items[0].status == "updated"
        r_env = services.queue_control_service.resume_tasks(
            (tid,),
            actor=_CLI_ACTOR,
            updated_at=_ts(21 + step * 2),
        )
        assert r_env.items[0].status == "updated"

    task_before = store.reader.read_task(tid, ensure_durable=True)
    catalog_before = store.reader.read_scope_catalog(ensure_durable=True)
    assert task_before is not None
    assert task_before.rev.value > catalog_before.rev.value

    # Cross-owner move M1 -> M2 with NULL_PROJECTION_SINK leaves pending intent on ready:catalog.
    move_env = services.queue_control_service.set_task_placement(
        tid,
        kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_M2,)),
        actor=_CLI_ACTOR,
        updated_at=_ts(30),
    )
    assert move_env.items[0].status == "updated"
    move_tx_id = move_env.tx_id

    cat_fence = services.scope_fences.read_scope_fence(_READY_CATALOG_SCOPE, ensure_durable=True)
    assert cat_fence is not None
    assert move_tx_id.value in cat_fence.pending
    intent = cat_fence.pending[move_tx_id.value]
    assert intent.entity_kind == "task"
    assert intent.subject_kind is kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION
    assert intent.subject_id == tid.value

    resolutions = publisher.reconcile_stalled_pending(_READY_CATALOG_SCOPE, actor=_AGENT_ACTOR, max_intents=16)
    by_tx = {r.tx_id: r for r in resolutions}
    assert move_tx_id in by_tx
    assert by_tx[move_tx_id].action == "noop_monotonic"
    cat_fence_after = services.scope_fences.read_scope_fence(_READY_CATALOG_SCOPE, ensure_durable=True)
    assert cat_fence_after is not None
    assert move_tx_id.value not in cat_fence_after.pending


def test_t1_p0_2_aborted_draft_task_with_deps_leaves_clearable_intents(tmp_path: Path) -> None:
    """Aborted draft task creation/deletion must use submission intents and matching ``dep_tx_id``."""
    store, publisher = _init_project(tmp_path)
    services = store._services()

    up_task_ids = _submit_now(
        store,
        SubmissionRequest(
            idempotency_key="sub-t1-p0-2-up",
            items=(_submit_item("echo up", machine=_M1),),
        ),
        offset_seconds=10,
    )
    up_tid = up_task_ids[0]

    # Prepare & create draft task with dependency edge, then abort before manifest commit.
    req_with_dep = SubmissionRequest(
        idempotency_key="sub-t1-p0-2-dep",
        items=(_submit_item("echo dep", machine=_M1, depends_on=(up_tid,)),),
    )
    prep = services.submission_service.prepare_submission(req_with_dep, actor=_CLI_ACTOR, updated_at=_ts(15))
    try:
        services.submission_service.continue_submission(
            prep.operation_id,
            kernel.ExpectedRevision(prep.prepared_rev),
            actor=_CLI_ACTOR,
            updated_at=_ts(16),
            failpoint=lambda name: (
                (_ for _ in ()).throw(RuntimeError(f"fp:{name}")) if name == "before_manifest_commit" else None
            ),
        )
    except RuntimeError as exc:
        assert "before_manifest_commit" in str(exc)

    draft_tid = tuple(services.submission_service._pages.iter_plan_items(prep.manifest, ensure_durable=True))[0].task_id
    abort_res = services.submission_service.abort_submission(
        prep.operation_id,
        kernel.ExpectedRevision(prep.prepared_rev),
        actor=_CLI_ACTOR,
        reason=_ABORT_REASON,
        updated_at=_ts(17),
    )
    assert abort_res.manifest.state == "ABORTED"
    services.submission_service.finalize_submission_step(
        FinalizeSubmissionStepRequest(
            operation_id=prep.operation_id,
            obligation_id=abort_res.obligation_id,
            updated_at=_ts(18),
        ),
        budget=_budget(),
        actor=_AGENT_ACTOR,
    )
    assert store.reader.read_task(draft_tid, ensure_durable=True) is None

    # Verify non-dep scopes carry entity_kind="submission" and reconcile cleanly (no skipped_unknown/pending).
    owner_scope = ready_owner_scope_key(kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_M1,)))
    obs_scope = observation_shard_scope_key(draft_tid)
    expected_dep_tx = _hash_tx_id("sub-rmdep", prep.operation_id.value, draft_tid.value)
    draft_shard = f"{dependency_shard_index(draft_tid):02x}"
    up_shard = f"{dependency_shard_index(up_tid):02x}"

    for sk in (_READY_CATALOG_SCOPE, owner_scope, obs_scope):
        fence = services.scope_fences.read_scope_fence(sk, ensure_durable=True)
        assert fence is not None
        sub_intents = [it for it in fence.pending.values() if it.subject_id == prep.operation_id.value]
        assert sub_intents, f"Expected submission intent on {sk.value}"
        assert all(it.entity_kind == "submission" and it.min_source_rev == 1 for it in sub_intents)
        resolutions = _reconcile_scope(publisher, sk)
        for r in resolutions:
            if r.tx_id in {it.tx_id for it in sub_intents}:
                assert r.action not in {"skipped_unknown", "skipped_pending"}

    # Verify dep scopes used exact dep_tx_id (not sub-del-...).
    for sk in (_DEP_GRAPH_SCOPE, kernel.ScopeKey(f"dep:{draft_shard}"), kernel.ScopeKey(f"dep:{up_shard}")):
        fence = services.scope_fences.read_scope_fence(sk, ensure_durable=True)
        assert fence is not None
        assert expected_dep_tx.value in fence.pending
        assert all(not k.startswith("sub-del-") for k in fence.pending)

    # Empty-dep aborted draft task must not mark any dep scopes with sub-rmdep.
    req_empty = SubmissionRequest(
        idempotency_key="sub-t1-p0-2-empty",
        items=(_submit_item("echo empty", machine=_M2),),
    )
    prep_empty = services.submission_service.prepare_submission(req_empty, actor=_CLI_ACTOR, updated_at=_ts(20))
    try:
        services.submission_service.continue_submission(
            prep_empty.operation_id,
            kernel.ExpectedRevision(prep_empty.prepared_rev),
            actor=_CLI_ACTOR,
            updated_at=_ts(21),
            failpoint=lambda name: (
                (_ for _ in ()).throw(RuntimeError(f"fp:{name}")) if name == "before_manifest_commit" else None
            ),
        )
    except RuntimeError as exc:
        assert "before_manifest_commit" in str(exc)

    empty_tid = tuple(services.submission_service._pages.iter_plan_items(prep_empty.manifest, ensure_durable=True))[
        0
    ].task_id
    empty_abort = services.submission_service.abort_submission(
        prep_empty.operation_id,
        kernel.ExpectedRevision(prep_empty.prepared_rev),
        actor=_CLI_ACTOR,
        reason=_ABORT_REASON,
        updated_at=_ts(22),
    )
    services.submission_service.finalize_submission_step(
        FinalizeSubmissionStepRequest(
            operation_id=prep_empty.operation_id,
            obligation_id=empty_abort.obligation_id,
            updated_at=_ts(23),
        ),
        budget=_budget(),
        actor=_AGENT_ACTOR,
    )
    empty_dep_tx = _hash_tx_id("sub-rmdep", prep_empty.operation_id.value, empty_tid.value)
    dep_graph_fence = services.scope_fences.read_scope_fence(_DEP_GRAPH_SCOPE, ensure_durable=True)
    assert dep_graph_fence is not None
    assert empty_dep_tx.value not in dep_graph_fence.pending


def test_t1_p0_3_aborted_provisional_group_leaves_clearable_intents(tmp_path: Path) -> None:
    """Aborted submission creating a provisional new group must not leave stuck ``group`` intents."""
    store, publisher = _init_project(tmp_path)
    services = store._services()

    prep = services.submission_service.prepare_submission(
        SubmissionRequest(
            idempotency_key="sub-t1-p0-3",
            target_group=_GROUP,
            create_group=True,
            items=(
                SubmissionItemInput(
                    command=("echo grp",),
                    working_directory="/tmp",
                    lane=kernel.Lane.GPU,
                    requested_gpus=1,
                    placement=kernel.TaskPlacement(kernel.PlacementMode.GROUP),
                ),
            ),
        ),
        actor=_CLI_ACTOR,
        updated_at=_ts(10),
    )
    try:
        services.submission_service.continue_submission(
            prep.operation_id,
            kernel.ExpectedRevision(prep.prepared_rev),
            actor=_CLI_ACTOR,
            updated_at=_ts(11),
            failpoint=lambda name: (
                (_ for _ in ()).throw(RuntimeError(f"fp:{name}")) if name == "after_group_pending" else None
            ),
        )
    except RuntimeError as exc:
        assert "after_group_pending" in str(exc)

    assert store.reader.read_group(_GROUP, ensure_durable=True) is not None
    abort_res = services.submission_service.abort_submission(
        prep.operation_id,
        kernel.ExpectedRevision(prep.prepared_rev),
        actor=_CLI_ACTOR,
        reason=_ABORT_REASON,
        updated_at=_ts(12),
    )
    assert abort_res.manifest.state == "ABORTED"
    assert store.reader.read_group(_GROUP, ensure_durable=True) is None

    group_scope = kernel.ScopeKey(f"ready:group.{_GROUP.value}")
    for sk in (_READY_CATALOG_SCOPE, group_scope):
        fence = services.scope_fences.read_scope_fence(sk, ensure_durable=True)
        assert fence is not None
        sub_intents = [it for it in fence.pending.values() if it.subject_id == prep.operation_id.value]
        assert sub_intents, f"Expected submission intents on {sk.value}"
        assert all(it.entity_kind == "submission" and it.min_source_rev == 1 for it in sub_intents)
        resolutions = _reconcile_scope(publisher, sk)
        for r in resolutions:
            if r.tx_id in {it.tx_id for it in sub_intents}:
                assert r.action not in {"skipped_pending", "skipped_unknown"}


def test_committed_submission_clears_via_live_projection_sink(tmp_path: Path) -> None:
    """Committed submission with ``entity_kind='submission'`` clears cleanly via live ``ProjectionSinkImpl``."""
    from qqtools.plugins.qexp.projections.observation import observation_shard_hex
    from qqtools.plugins.qexp.projections.sink import ProjectionSinkImpl

    class _ForwardingSink:
        def __init__(self) -> None:
            self.target: object | None = None

        def on_committed_events(self, events: tuple[object, ...]) -> None:
            if self.target is not None:
                self.target.on_committed_events(events)  # type: ignore[attr-defined]

    root = tmp_path / "shared"
    fwd = _ForwardingSink()
    durable = storage.DurableStore()
    store = ProjectStore(
        root,
        storage=durable,
        projection_sink=fwd,  # type: ignore[arg-type]
        require_class_a_for_multiwriter=False,
        now_fn=lambda: _T0,
    )
    store.initialize_project(actor=_CLI_ACTOR, updated_at=_ts(0))
    runtime_id = kernel.RuntimeId("1" * 64)
    reg_gen = kernel.Incarnation("1" * 32)
    store.register_machine(
        RegisterMachineRequest(
            machine_name=_M1,
            runtime_id=runtime_id,
            shared_root=root,
            host_id=kernel.HostId("host-r7-sink"),
            registration_generation=reg_gen,
            now_utc=_ts(1),
        ),
        actor=_AGENT_ACTOR,
    )
    sink = ProjectionSinkImpl(
        store,
        default_actor=_AGENT_ACTOR,
        storage=durable,
        locks=store.locks,
    )
    fwd.target = sink

    services = store._services()
    prep = services.submission_service.prepare_submission(
        SubmissionRequest(
            idempotency_key="sub-r7-live-sink",
            items=(_submit_item("echo live", machine=_M1),),
        ),
        actor=_CLI_ACTOR,
        updated_at=_ts(10),
    )
    res = services.submission_service.continue_submission(
        prep.operation_id,
        kernel.ExpectedRevision(prep.prepared_rev),
        actor=_CLI_ACTOR,
        updated_at=_ts(11),
    )
    assert res.status == "committed"
    tid = res.task_ids[0]
    sub_task_tx = _hash_tx_id("sub-task", prep.operation_id.value, tid.value)
    owner_scope = ready_owner_scope_key(kernel.TaskPlacement(kernel.PlacementMode.MACHINES, (_M1,)))
    obs_scope = observation_shard_scope_key(tid)

    for sk in (_READY_CATALOG_SCOPE, owner_scope, obs_scope):
        fence = services.scope_fences.read_scope_fence(sk, ensure_durable=True)
        assert fence is not None
        assert sub_task_tx.value not in fence.pending, f"{sub_task_tx.value} still pending on {sk.value}"

    ready_manifest = sink.ready_index.read_owner_manifest(owner_scope)
    assert ready_manifest is not None
    ready_ids = {
        entry.task_id
        for bucket in ready_manifest.buckets
        for entry in sink.ready_index.iter_bucket_entries(owner_scope, bucket, manifest=ready_manifest)
    }
    assert tid in ready_ids

    obs_rows = sink.observation_index.read_shard_rows(observation_shard_hex(tid))
    assert tid.value in {row.task_id for row in obs_rows}
