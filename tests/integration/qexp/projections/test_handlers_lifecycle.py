"""Integration tests for ``qexp_v2.projections.runner.handlers_lifecycle`` (G2-PR10)."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.project.dependency_graph import DependencyEditRequest, DependencyGraphStore
from qqtools.plugins.qexp.project.layout import observation_shard_scope_key
from qqtools.plugins.qexp.project.task_cell import (
    TaskActor,
    TaskAggregate,
    TaskCellStore,
    TaskSchedulingState,
    TaskSpecRef,
)
from qqtools.plugins.qexp.project.tx import ProjectTx
from qqtools.plugins.qexp.projections.coverage import CoverageVerifier, CowPageStore, default_leaf_base_dir
from qqtools.plugins.qexp.projections.dependencies import DependencyIndex
from qqtools.plugins.qexp.projections.observation import ObservationIndex
from qqtools.plugins.qexp.projections.runner.contracts import (
    LocalCleanupAckEvidence,
    LocalCleanupIntent,
    LocalCleanupStepResult,
    ProgressScope,
    RunnerContext,
    WaitScope,
    WorkBudget,
)
from qqtools.plugins.qexp.projections.runner.handlers_lifecycle import (
    handle_closed_gc,
    handle_projection_repair,
    handle_task_cleanup,
)

_UTC = datetime(2026, 12, 21, 19, 30, 0, tzinfo=timezone.utc)
_UTC_STR = "2026-12-21T19:30:00Z"
_PROJECT_ID = kernel.ProjectId("proj-handlers-lc")
_MACHINE_A = kernel.MachineName("gpu-01")
_MACHINE_B = kernel.MachineName("gpu-02")
_RUNTIME_A = kernel.RuntimeId("a" * 64)
_RUNTIME_B = kernel.RuntimeId("b" * 64)
_HOST_A = kernel.HostId("host-a")
_HOST_B = kernel.HostId("host-b")


def _actor(
    machine: kernel.MachineName = _MACHINE_A,
    principal: kernel.PrincipalKind = kernel.PrincipalKind.LIVE_AGENT,
) -> kernel.VerifiedActor:
    caps = kernel.effective_capabilities(principal)
    needs_claim = kernel.PrincipalCapabilities.CLAIM_AND_RENEW in caps
    rt = _RUNTIME_A if machine == _MACHINE_A else _RUNTIME_B
    return kernel.VerifiedActor(
        principal=principal,
        machine_name=machine,
        capabilities=caps,
        runtime_id=rt if needs_claim else None,
        executor_epoch=kernel.Epoch(1) if needs_claim else None,
        registration_generation=kernel.Incarnation("reg-gen-1") if needs_claim else None,
    )


def _budget(items: int = 64, ops: int = 256) -> WorkBudget:
    ticks = [0]

    def _clock() -> int:
        ticks[0] += 100_000
        return ticks[0]

    policy = kernel.WorkBudgetPolicy(
        items_limit=items,
        operations_limit=ops,
        initial_batch_size=min(4, items),
    )
    return WorkBudget(policy, clock_ns=_clock)


def _task_id(seed: int) -> kernel.TaskId:
    return kernel.TaskId.from_entropy(seed.to_bytes(8, "big"))


def _digest(label: str) -> kernel.Digest:
    return kernel.Digest(storage.canonical_json_digest({"label": label}))


def _setup(tmp_path: Path):
    durable = storage.DurableStore()
    root = tmp_path / "shared" / ".qexp"
    store = project.ProjectStore(root, storage=durable, require_class_a_for_multiwriter=False)
    store.initialize_project(actor=_actor(), project_id=_PROJECT_ID, updated_at=_UTC)
    layout = store.layout
    locks = store.locks
    fences = project.ScopeFenceStore(layout, project_id=_PROJECT_ID, storage=durable, locks=locks)
    task_store = TaskCellStore(layout, storage=durable, locks=locks)
    ptx = ProjectTx(
        layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=locks,
        scope_fences=fences,
        require_class_a_for_multiwriter=False,
    )
    dep_graph = DependencyGraphStore(
        layout,
        project_id=_PROJECT_ID,
        storage_store=durable,
        locks=locks,
        task_store=task_store,
        project_tx=ptx,
    )
    dep_index = DependencyIndex(
        layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=locks,
        project_store=store,
    )
    obs_index = ObservationIndex(
        layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=locks,
        project_store=store,
    )
    ctx = RunnerContext(
        project_id=_PROJECT_ID,
        layout=layout,
        local_machine_name=_MACHINE_A,
        store=store,
        reader=store.reader,
        now_utc=lambda: _UTC,
        locks=locks.hierarchy,
    )
    return ctx, durable, store, task_store, ptx, fences, dep_graph, dep_index, obs_index


def _put_task(
    task_store: TaskCellStore,
    ptx: ProjectTx,
    task_id: kernel.TaskId,
    *,
    phase: str = "succeeded",
    depends_on: tuple[kernel.TaskId, ...] = (),
    dependency_graph_rev: int = 0,
    expected_rev: int = 0,
    tx_suffix: str = "init",
    record_decision: bool = False,
) -> TaskAggregate:
    tx_id = kernel.TxId(f"tx-{task_id.value}-{tx_suffix}")
    hot = {}
    if record_decision:
        hot[tx_id.value] = project.TxDecisionRecord(
            tx_id=tx_id,
            subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
            op_kind="seed_task",
            outcome="committed",
            commit_nonce="0" * 32,
            input_digest=_digest(tx_id.value),
            rev=expected_rev + 1,
        )
    agg = TaskAggregate(
        task_id=task_id,
        name=f"t-{task_id.value}",
        group_name=None,
        phase=phase,  # type: ignore[arg-type]
        placement=kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(_MACHINE_A,)),
        spec_ref=TaskSpecRef(
            lane=kernel.Lane.GPU,
            requested_gpus=1,
            requested_cpus=None,
            working_directory="/tmp/work",
            spec_digest=_digest(task_id.value),
            inline_spec={"cmd": ["echo", task_id.value]},
        ),
        actor=TaskActor(principal=kernel.PrincipalKind.CLI, machine_name=_MACHINE_A),
        scheduling=TaskSchedulingState(ready_generation=1, queue_rank=10),
        depends_on_task_ids=tuple(sorted(depends_on)),
        dependency_graph_rev=dependency_graph_rev,
        tx_decisions=project.TxDecisionTable(hot=hot),
        phase_changed_at=_UTC_STR,
        created_at=_UTC_STR,
        updated_at=_UTC_STR,
    )
    res = task_store.publish_task_via_tx(
        ptx,
        task_id,
        expected_rev=kernel.ExpectedRevision(kernel.Revision(expected_rev)),
        tx_id=tx_id,
        build_update=lambda _cur: (agg, lambda: None, ()),
        actor=_actor(principal=kernel.PrincipalKind.CLI),
        updated_at=_UTC_STR,
    )
    assert res.outcome == "won" and res.task is not None
    return res.task


def _register_machine(
    store: project.ProjectStore,
    machine: kernel.MachineName,
    runtime_id: kernel.RuntimeId,
    host_id: kernel.HostId,
) -> project.RegistrationRecord:
    return store.register_machine(
        project.RegisterMachineRequest(
            machine_name=machine,
            runtime_id=runtime_id,
            shared_root=store.layout.shared_root,
            host_id=host_id,
            now_utc=_UTC,
        ),
        actor=_actor(machine, kernel.PrincipalKind.CLI),
    )


def _prepare_cleanup(
    store: project.ProjectStore,
    task_id: kernel.TaskId,
    *,
    machines: tuple[kernel.MachineName, ...] = (_MACHINE_A,),
    expected_attempts: dict[str, frozenset[kernel.AttemptId]] | None = None,
) -> tuple[project.CleanupPrepared, project.ObligationRecord]:
    prepared = store.prepare_task_cleanup(
        project.CleanupPrepareRequest(
            task_id=task_id,
            participating_machines=machines,
            expected_attempt_ids_by_machine=expected_attempts or {},
            due_at=_UTC,
        ),
        actor=_actor(principal=kernel.PrincipalKind.CLI),
        updated_at=_UTC,
    )
    obl = store.reader.read_obligation_item(prepared.obligation_id, ensure_durable=True)
    assert obl is not None
    return prepared, obl


def _make_ack(
    prepared: project.CleanupPrepared,
    machine: kernel.MachineName = _MACHINE_A,
    *,
    cleanup_revision: kernel.Revision | None = None,
    verified_attempts: tuple[kernel.AttemptId, ...] = (),
    receipt_id: str = "rcpt-1",
    label: str = "rcpt-1",
) -> LocalCleanupAckEvidence:
    return LocalCleanupAckEvidence(
        obligation_id=prepared.obligation_id,
        task_id=prepared.task_id,
        cleanup_revision=cleanup_revision or prepared.final_task_rev,
        machine_name=machine,
        proof_kind="cleanup_receipt",
        receipt_id=receipt_id,
        receipt_digest=_digest(label),
        cleaned_acquisition_ids=(),
        verified_attempt_ids=verified_attempts,
        completed_at=_UTC_STR,
    )


def _sync_dep_shards(
    store: project.ProjectStore,
    dep_index: DependencyIndex,
    actor: kernel.VerifiedActor,
    *,
    tx_name: str = "dep-graph-clean",
) -> None:
    graph = store.reader.read_dependency_graph(ensure_durable=True)
    dep_graph_scope = kernel.ScopeKey("dep:graph")
    current = store.reader.read_scope_fence(dep_graph_scope, ensure_durable=True)
    expected_rev = kernel.ExpectedRevision(kernel.Revision(0 if current is None else current.rev.value))
    covered_rev = (0 if current is None else current.rev.value) + 1
    clear_ids = () if current is None else tuple(intent.tx_id for intent in current.pending.values())
    with (
        store.locks.shared(store.locks.schema_key(), create=False),
        store.locks.exclusive(store.locks.scope_key(dep_graph_scope)),
    ):
        store.commit_scope_rebuild(
            project.CommitScopeRebuildRequest(
                scope_key=dep_graph_scope,
                expected_rev=expected_rev,
                tx_id=kernel.TxId(tx_name),
                covered_rev=covered_rev,
                domain_meta={"covered_graph_rev": graph.graph_rev},
                clear_tx_ids=clear_ids,
                updated_at=_UTC,
            ),
            actor=actor,
        )
    for i in range(project.DEPENDENCY_SHARD_COUNT):
        dep_index.rebuild_shard(f"{i:02x}", actor=actor, updated_at=_UTC)


def _commit_handler_result(
    store: project.ProjectStore,
    obl: project.ObligationRecord,
    result,
    actor: kernel.VerifiedActor,
    tx_name: str,
) -> project.ObligationRecord:
    req = result.to_commit_request(
        expected_key=obl.key,
        tx_id=kernel.TxId(tx_name),
        next_due_at=_UTC_STR,
        updated_at=_UTC,
    )
    outcome = store.commit_obligation_step(req, actor=actor)
    assert outcome.status == "committed" and outcome.record is not None
    return outcome.record


class _FakeLocalCleanupPort:
    def __init__(self, ctx: RunnerContext, result: LocalCleanupStepResult) -> None:
        self._ctx = ctx
        self._result = result
        self.calls: list[
            tuple[kernel.OperationId, kernel.TaskId, kernel.MachineName, tuple[kernel.AttemptId, ...], int]
        ] = []

    def advance_local_cleanup(
        self,
        operation_id: kernel.OperationId,
        task_id: kernel.TaskId,
        *,
        machine_name: kernel.MachineName,
        expected_attempt_ids: tuple[kernel.AttemptId, ...],
        max_local_ops: int,
    ) -> LocalCleanupStepResult:
        self._ctx.store.locks.assert_stack_empty()
        self.calls.append((operation_id, task_id, machine_name, expected_attempt_ids, max_local_ops))
        return self._result


def test_task_cleanup_without_port_emits_local_cleanup_intent_without_local_fs(tmp_path: Path) -> None:
    ctx, _durable, store, task_store, ptx, _fences, _dep_graph, _dep_index, _obs_index = _setup(tmp_path)
    tid = _task_id(1)
    aid = kernel.AttemptId(task_id=tid, attempt_number=1)
    _put_task(task_store, ptx, tid, phase="succeeded")
    prepared, obl = _prepare_cleanup(store, tid, expected_attempts={_MACHINE_A.value: frozenset({aid})})

    forbidden_local = tmp_path / "machine-runtime"
    with storage.forbid_root_io_guard((forbidden_local,), reason="worker_no_local_io"):
        res = handle_task_cleanup(ctx, obl, _budget(), actor=_actor(), local_cleanup_port=None)

    assert not res.completed
    assert res.wait_scope is WaitScope.LOCAL_BLOCKER
    assert res.idle_blocking is True
    assert isinstance(res.local_cleanup_intent, LocalCleanupIntent)
    intent = res.local_cleanup_intent
    assert intent.obligation_id == prepared.obligation_id
    assert intent.task_id == tid
    assert intent.cleanup_revision == prepared.final_task_rev
    assert intent.required_local_machine == _MACHINE_A
    assert intent.expected_attempt_ids == (aid,)
    assert intent.shared_proof_kind == "task_terminal"
    assert intent.shared_proof_ref.startswith(f"tasks/{tid.value}/")
    assert type(intent.shared_proof_digest) is kernel.Digest
    store.locks.assert_stack_empty()


def test_task_cleanup_completed_local_acks_idempotent_and_fail_closed(tmp_path: Path) -> None:
    ctx, _durable, store, task_store, ptx, _fences, _dep_graph, _dep_index, _obs_index = _setup(tmp_path)
    tid = _task_id(2)
    aid = kernel.AttemptId(task_id=tid, attempt_number=1)
    _put_task(task_store, ptx, tid, phase="succeeded")
    prepared, obl = _prepare_cleanup(
        store,
        tid,
        machines=(_MACHINE_A, _MACHINE_B),
        expected_attempts={_MACHINE_A.value: frozenset({aid})},
    )

    bad_rev = _make_ack(
        prepared,
        cleanup_revision=kernel.Revision(prepared.final_task_rev.value + 5),
        verified_attempts=(aid,),
    )
    with pytest.raises(kernel.ConflictError, match="cleanup_revision"):
        handle_task_cleanup(ctx, obl, _budget(), actor=_actor(), completed_local_acks=(bad_rev,))

    incomplete = _make_ack(prepared, verified_attempts=())
    with pytest.raises(kernel.ValidationError, match="verified attempts"):
        handle_task_cleanup(ctx, obl, _budget(), actor=_actor(), completed_local_acks=(incomplete,))

    valid_ack = _make_ack(prepared, verified_attempts=(aid,))
    res1 = handle_task_cleanup(ctx, obl, _budget(), actor=_actor(), completed_local_acks=(valid_ack,))
    assert not res1.completed
    assert res1.progress_scope is ProgressScope.SHARED
    assert res1.wait_scope is WaitScope.PEER_LOCAL
    assert res1.idle_blocking is False

    obl_after = store.reader.read_obligation_item(prepared.obligation_id, ensure_durable=True)
    assert obl_after is not None
    assert _MACHINE_A.value in obl_after.payload["acknowledgements"]

    # Re-sending the exact same ack is idempotent.
    res2 = handle_task_cleanup(ctx, obl_after, _budget(), actor=_actor(), completed_local_acks=(valid_ack,))
    assert not res2.completed
    assert res2.wait_scope is WaitScope.PEER_LOCAL


def test_task_cleanup_cli_port_runs_unlocked_and_finalizes_to_tombstone(tmp_path: Path) -> None:
    ctx, _durable, store, task_store, ptx, _fences, _dep_graph, dep_index, _obs_index = _setup(tmp_path)
    tid = _task_id(3)
    _put_task(task_store, ptx, tid, phase="failed")
    _sync_dep_shards(store, dep_index, _actor(), tx_name="dep-clean-cli")
    prepared, obl = _prepare_cleanup(store, tid)

    ack = _make_ack(prepared, receipt_id="rcpt-cli", label="rcpt-cli")
    port = _FakeLocalCleanupPort(ctx, LocalCleanupStepResult(status="ready_to_ack", ack_evidence=ack))
    res = handle_task_cleanup(ctx, obl, _budget(), actor=_actor(), local_cleanup_port=port)

    assert len(port.calls) == 1
    assert res.completed is True
    assert res.progress_scope is ProgressScope.OBLIGATION_COMPLETE
    assert res.wait_scope is WaitScope.NONE
    assert res.next_state == "COMPLETED"
    assert store.reader.read_task_tombstone(tid, ensure_durable=True) is not None
    assert not store.layout.task_dir(tid).exists()
    store.locks.assert_stack_empty()


def test_task_cleanup_blocks_on_live_dependent_and_unavailable_dep_index(tmp_path: Path) -> None:
    ctx, _durable, store, task_store, ptx, _fences, dep_graph, dep_index, _obs_index = _setup(tmp_path)
    prereq = _task_id(4)
    dependent = _task_id(5)
    _put_task(task_store, ptx, prereq, phase="succeeded")
    _put_task(task_store, ptx, dependent, phase="queued")

    prepared, obl = _prepare_cleanup(store, prereq)
    ack = _make_ack(prepared, receipt_id="rcpt-dep", label="rcpt-dep")

    # 1. DependencyIndex never built -> fail-closed block without creating tombstone.
    blocked_unavail = handle_task_cleanup(ctx, obl, _budget(), actor=_actor(), completed_local_acks=(ack,))
    assert not blocked_unavail.completed
    assert blocked_unavail.wait_scope is WaitScope.SHARED
    assert blocked_unavail.idle_blocking is True
    assert store.reader.read_task_tombstone(prereq, ensure_durable=True) is None

    # 2. Add a live dependent edge and rebuild DependencyIndex -> still blocked cleanly.
    dep_graph.edit_dependencies(
        DependencyEditRequest(task_id=dependent, depends_on_task_ids=(prereq,)),
        actor=_actor(principal=kernel.PrincipalKind.CLI),
        updated_at=_UTC,
    )
    _sync_dep_shards(store, dep_index, _actor(), tx_name="dep-clean-live")
    obl2 = store.reader.read_obligation_item(prepared.obligation_id, ensure_durable=True)
    assert obl2 is not None
    blocked_live = handle_task_cleanup(ctx, obl2, _budget(), actor=_actor())
    assert not blocked_live.completed
    assert blocked_live.wait_scope is WaitScope.SHARED
    assert blocked_live.reason is not None
    assert blocked_live.reason.code == "task_has_live_dependents"
    assert store.reader.read_task_tombstone(prereq, ensure_durable=True) is None

    # 3. Remove edge and rebuild -> cleanup now succeeds to tombstone.
    dep_graph.edit_dependencies(
        DependencyEditRequest(task_id=dependent, depends_on_task_ids=()),
        actor=_actor(principal=kernel.PrincipalKind.CLI),
        updated_at=_UTC,
    )
    _sync_dep_shards(store, dep_index, _actor(), tx_name="dep-clean-removed")
    done = handle_task_cleanup(ctx, obl2, _budget(), actor=_actor())
    assert done.completed is True
    assert done.progress_scope is ProgressScope.OBLIGATION_COMPLETE
    assert store.reader.read_task_tombstone(prereq, ensure_durable=True) is not None


def test_task_cleanup_auto_waives_retired_machine(tmp_path: Path) -> None:
    ctx, _durable, store, task_store, ptx, _fences, _dep_graph, _dep_index, _obs_index = _setup(tmp_path)
    reg_b = store.register_machine(
        project.RegisterMachineRequest(
            machine_name=_MACHINE_B,
            runtime_id=_RUNTIME_B,
            shared_root=store.layout.shared_root,
            host_id=_HOST_B,
            lease_ttl_seconds=10.0,
            now_utc=datetime(2026, 12, 21, 9, 59, 0, tzinfo=timezone.utc),
        ),
        actor=_actor(_MACHINE_B, kernel.PrincipalKind.CLI),
    )
    tid = _task_id(6)
    _put_task(task_store, ptx, tid, phase="succeeded")
    prepared, obl = _prepare_cleanup(store, tid, machines=(_MACHINE_A, _MACHINE_B))

    clock_obs = kernel.ClockObservation(
        observation_id="obs-retire-b",
        provider=kernel.ClockProviderKind.CHRONY,
        observed_at=_UTC,
        monotonic_observed_at=1.0,
        boot_id=kernel.BootId("00000000-0000-4000-8000-000000000001"),
        lower_error_seconds=0.0,
        upper_error_seconds=0.0,
        max_drift_rate=1e-4,
        provider_margin_seconds=0.1,
    )
    store.retire_machine(
        project.RetireMachineRequest(
            machine_name=_MACHINE_B,
            expected_generation=reg_b.registration_generation,
            reason="decommissioned",
            now_utc=_UTC,
        ),
        reclaimer_clock=clock_obs,
        actor=_actor(_MACHINE_B, kernel.PrincipalKind.CLI),
    )

    ack = _make_ack(prepared, receipt_id="rcpt-waive", label="rcpt-waive")
    res = handle_task_cleanup(ctx, obl, _budget(), actor=_actor(), completed_local_acks=(ack,))
    assert not res.completed
    assert res.progress_scope is ProgressScope.SHARED
    assert res.payload_updates is not None
    assert _MACHINE_B.value in res.payload_updates["acknowledgements"]
    assert res.payload_updates["acknowledgements"][_MACHINE_B.value]["waived"] is True
    assert res.payload_updates["acknowledgements"][_MACHINE_B.value]["waived_reason"] == "machine_retired"


def test_projection_repair_reconciles_stalled_pending_and_rebuilds_with_budget(tmp_path: Path) -> None:
    ctx, durable, store, task_store, ptx, fences, _dep_graph, _dep_index, obs_index = _setup(tmp_path)
    tid = _task_id(7)
    _put_task(task_store, ptx, tid, phase="queued")
    scope = observation_shard_scope_key(tid)
    shard_hex = scope.value.removeprefix("obs:")
    obs_index.rebuild_shard(shard_hex, actor=_actor(), updated_at=_UTC)

    base_fence = store.reader.read_scope_fence(scope, ensure_durable=True)
    assert base_fence is not None
    # Inject (1) a dead-writer intent (no CAS write) and (2) a committed task intent.
    stalled_tx = kernel.TxId("tx-stalled-dead")
    with (
        store.locks.shared(store.locks.schema_key(), create=False),
        store.locks.exclusive(store.locks.scope_key(scope)),
    ):
        fences.mark_pending_pre_write(
            project.ScopeTouch(
                scope_key=scope,
                entity_kind="task",
                subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
                subject_id=tid.value,
                min_source_rev=99,
                op_kind="dead_writer",
            ),
            tx_id=stalled_tx,
            updated_at=_UTC,
            actor=_actor(),
        )
    _put_task(
        task_store,
        ptx,
        tid,
        phase="running",
        expected_rev=1,
        tx_suffix="committed",
        record_decision=True,
    )
    # Mark committed tx pending in scope fence so projection_repair sees both dead-writer and committed intents.
    with (
        store.locks.shared(store.locks.schema_key(), create=False),
        store.locks.exclusive(store.locks.scope_key(scope)),
    ):
        fences.mark_pending_pre_write(
            project.ScopeTouch(
                scope_key=scope,
                entity_kind="task",
                subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
                subject_id=tid.value,
                min_source_rev=2,
                op_kind="seed_task",
            ),
            tx_id=kernel.TxId(f"tx-{tid.value}-committed"),
            updated_at=_UTC,
            actor=_actor(),
        )

    obl_store = project.ObligationStore(store.layout, storage=durable, locks=store.locks)
    obl_id = kernel.OperationId("repair-obs-1")
    enq = obl_store.enqueue_obligation(
        obligation_id=obl_id,
        obligation_kind="projection_repair",
        target_id=scope.value,
        tx_id=kernel.TxId("tx-enq-repair"),
        actor=_actor(),
        phase="init",
        payload={"scope_key": scope.value, "scope_incarnation": base_fence.scope_incarnation.value},
        created_at=_UTC,
        due_at=_UTC,
    )
    assert enq.status == "committed" and enq.record is not None

    # First step with items_limit=1 reconciles at most 1 intent and yields BUDGET_EXHAUSTED.
    res1 = handle_projection_repair(ctx, enq.record, _budget(items=1, ops=4), actor=_actor())
    assert not res1.completed
    assert res1.wait_scope is WaitScope.BUDGET_EXHAUSTED
    assert res1.items_processed == 1
    obl2 = _commit_handler_result(store, enq.record, res1, _actor(), "tx-step-repair-1")

    # Follow-up step completes sealing + rebuild until scope is verified clean.
    cur_obl = obl2
    for step_idx in range(4):
        step_res = handle_projection_repair(ctx, cur_obl, _budget(items=16, ops=64), actor=_actor())
        if step_res.completed:
            assert step_res.progress_scope is ProgressScope.OBLIGATION_COMPLETE
            break
        cur_obl = _commit_handler_result(store, cur_obl, step_res, _actor(), f"tx-step-repair-f-{step_idx}")
    else:
        pytest.fail("projection_repair did not converge to COMPLETED within 4 steps.")

    verifier = CoverageVerifier(
        store.layout, project_id=_PROJECT_ID, reader=store.reader, storage=durable, locks=store.locks.hierarchy
    )
    status, vec, dirty = verifier.capture_vector("observation", (scope,), include_catalog=False)
    assert status.value == "verified" and vec is not None and not dirty
    rows = obs_index.read_shard_rows(shard_hex)
    assert len(rows) == 1 and rows[0].phase == "running"


def test_closed_gc_delegates_all_four_store_kinds_and_sweeps_retired_cow_pages(tmp_path: Path) -> None:
    ctx, durable, store, task_store, ptx, _fences, _dep_graph, _dep_index, obs_index = _setup(tmp_path)
    actor = _actor()
    cli_actor = _actor(principal=kernel.PrincipalKind.CLI)

    # 1. Blobs: one truly unreferenced blob, one referenced by a PREPARED submission (must stay!).
    blobs = project.ProjectBlobStore(store.layout, storage=durable, locks=store.locks)
    unref_ref = blobs.put_json({"kind": "unref", "n": 1})
    unref_stat = blobs.stat_blob(kernel.Digest(unref_ref.sha256))
    assert unref_stat is not None

    sub_stamp = storage.directory_stamp(store.layout.submissions_dir)
    # Create a PREPARED submission AFTER capturing sub_stamp -> simulates concurrent writer!
    prepared_sub = store.prepare_submission(
        project.SubmissionRequest(
            items=(
                project.SubmissionItemInput(
                    command=("echo", "keep"),
                    working_directory="/tmp/work",
                    lane=kernel.Lane.GPU,
                    requested_gpus=1,
                    placement=kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(_MACHINE_A,)),
                    extra_spec={"payload": "z" * 1024},
                ),
            ),
            idempotency_key="gc-prepared-keep",
        ),
        actor=cli_actor,
        updated_at=_UTC,
    )
    prep_blob_ref = blobs.put_json({"kind": "prepared-referenced"})
    prep_stat = blobs.stat_blob(kernel.Digest(prep_blob_ref.sha256))
    assert prep_stat is not None and prepared_sub.manifest.state == "PREPARED"

    # Separate clean stamp proof for the truly unreferenced blob.
    clean_unref = blobs.put_json({"kind": "truly-unref"})
    clean_stat = blobs.stat_blob(kernel.Digest(clean_unref.sha256))
    assert clean_stat is not None
    fresh_stamp = storage.directory_stamp(store.layout.submissions_dir)

    # 2. Orphan task artifact vs live hot decision file.
    tid = _task_id(8)
    _put_task(task_store, ptx, tid, phase="succeeded", expected_rev=0, tx_suffix="v1")
    _put_task(task_store, ptx, tid, phase="succeeded", expected_rev=1, tx_suffix="v2")
    _put_task(task_store, ptx, tid, phase="succeeded", expected_rev=2, tx_suffix="v3", record_decision=True)
    dec_dir = store.layout.task_decisions_dir(tid)
    dec_dir.mkdir(parents=True, exist_ok=True)
    orphan_file = dec_dir / "tx-orphan-dead.json"
    orphan_file.write_text('{"dead":true}', encoding="utf-8")
    live_dec = dec_dir / f"tx-{tid.value}-v3.json"
    live_dec.write_text('{"live":true}', encoding="utf-8")
    task_now = store.reader.read_task(tid, ensure_durable=True)
    assert task_now is not None
    assert f"tx-{tid.value}-v3" in task_now.tx_decisions.hot

    # 3. Closed tmp generation.
    gen_dir = store.layout.tmp_dir / _RUNTIME_B.value / "old-gen-1"
    gen_dir.mkdir(parents=True, exist_ok=True)
    tmp_leftover = gen_dir / "stale.tmp"
    tmp_leftover.write_bytes(b"tmp")

    # 4. Retired CoW page / old incarnation manifest vs live page / young retired page.
    obs_scope = observation_shard_scope_key(tid)
    shard_hex = obs_scope.value.removeprefix("obs:")
    obs_index.rebuild_shard(shard_hex, actor=actor, updated_at=_UTC)
    leaf_dir = default_leaf_base_dir(store.layout, obs_scope)
    fence_now = store.reader.read_scope_fence(obs_scope, ensure_durable=True)
    assert fence_now is not None and fence_now.view_root is not None
    live_manifest_path = leaf_dir / fence_now.view_root
    cow = CowPageStore(leaf_dir, project_id=_PROJECT_ID, domain="observation", scope_key=obs_scope, storage=durable)
    live_manifest = cow.read_manifest(fence_now.view_root, expected_digest=fence_now.view_root_digest)
    live_page_path = leaf_dir / cow.iter_manifest_page_refs(live_manifest)[0].page_path

    old_inc = "1" * 32
    old_page = cow.write_page(
        incarnation=old_inc,
        page_rev=1,
        page_index=0,
        entries=({"k": "retired"},),
        min_key=("a",),
        max_key=("a",),
        rel_path="pages/retired-old.json",
    )
    old_m_rel, _ = cow.write_manifest(incarnation=old_inc, rev=1, page_refs=(old_page,))
    old_page_path = leaf_dir / old_page.page_path
    old_m_path = leaf_dir / old_m_rel
    young_page = cow.write_page(
        incarnation=old_inc,
        page_rev=2,
        page_index=1,
        entries=({"k": "young"},),
        min_key=("b",),
        max_key=("b",),
        rel_path="pages/retired-young.json",
    )
    young_page_path = leaf_dir / young_page.page_path
    old_mtime = _UTC.timestamp() - 300.0
    young_mtime = _UTC.timestamp() - 10.0
    os.utime(old_page_path, (old_mtime, old_mtime))
    os.utime(old_m_path, (old_mtime, old_mtime))
    os.utime(live_manifest_path, (old_mtime, old_mtime))
    os.utime(live_page_path, (old_mtime, old_mtime))
    os.utime(young_page_path, (young_mtime, young_mtime))
    symlink_target = tmp_path / "do-not-delete.txt"
    symlink_target.write_text("safe", encoding="utf-8")
    symlink_in_pages = leaf_dir / "pages" / "evil-link.json"
    os.symlink(symlink_target, symlink_in_pages)

    obl_store = project.ObligationStore(store.layout, storage=durable, locks=store.locks)
    # Missing audit_proof with unreferenced_blobs fails closed.
    bad_obl = obl_store.enqueue_obligation(
        obligation_id=kernel.OperationId("gc-bad-proof"),
        obligation_kind="closed_gc",
        target_id="gc",
        tx_id=kernel.TxId("tx-gc-bad"),
        actor=actor,
        payload={
            "unreferenced_blobs": [
                {
                    "blob_ref": project.format_blob_ref(clean_unref.sha256),
                    "expected_stat": [clean_stat.st_dev, clean_stat.st_ino, clean_stat.st_ctime_ns],
                }
            ]
        },
        created_at=_UTC,
        due_at=_UTC,
    )
    assert bad_obl.record is not None
    with pytest.raises(kernel.ValidationError, match="audit_proof"):
        handle_closed_gc(ctx, bad_obl.record, _budget(), actor=actor)

    # First run: stale submissions_dir_stamp refuses deleting prep_blob_ref.
    gc_refuse = obl_store.enqueue_obligation(
        obligation_id=kernel.OperationId("gc-refuse-prepared"),
        obligation_kind="closed_gc",
        target_id="gc",
        tx_id=kernel.TxId("tx-gc-refuse"),
        actor=actor,
        payload={
            "audit_proof": {
                "audit_id": "audit-stale",
                "captured_at": _UTC_STR,
                "submissions_dir_stamp": {"dev": sub_stamp.dev, "ino": sub_stamp.ino, "ctime_ns": sub_stamp.ctime_ns},
                "unreferenced_digests": [prep_blob_ref.sha256],
            },
            "unreferenced_blobs": [
                {
                    "blob_ref": project.format_blob_ref(prep_blob_ref.sha256),
                    "expected_stat": [prep_stat.st_dev, prep_stat.st_ino, prep_stat.st_ctime_ns],
                }
            ],
        },
        created_at=_UTC,
        due_at=_UTC,
    )
    assert gc_refuse.record is not None
    res_refuse = handle_closed_gc(ctx, gc_refuse.record, _budget(), actor=actor)
    assert old_page_path.exists()
    assert old_m_path.exists()
    assert res_refuse.completed is True
    assert store.layout.blob_file(kernel.Digest(prep_blob_ref.sha256)).exists()

    # Full run covering all 4 ProjectStore GC kinds + CoW grace-window sweep.
    gc_full = obl_store.enqueue_obligation(
        obligation_id=kernel.OperationId("gc-full-run"),
        obligation_kind="closed_gc",
        target_id="gc",
        tx_id=kernel.TxId("tx-gc-full"),
        actor=actor,
        payload={
            "audit_proof": {
                "audit_id": "audit-fresh",
                "captured_at": _UTC_STR,
                "submissions_dir_stamp": {
                    "dev": fresh_stamp.dev,
                    "ino": fresh_stamp.ino,
                    "ctime_ns": fresh_stamp.ctime_ns,
                },
                "unreferenced_digests": [clean_unref.sha256],
            },
            "unreferenced_blobs": [
                {
                    "blob_ref": project.format_blob_ref(clean_unref.sha256),
                    "expected_stat": [clean_stat.st_dev, clean_stat.st_ino, clean_stat.st_ctime_ns],
                }
            ],
            "orphan_task_artifacts": [
                {"task_id": tid.value, "artifact_ref": f"tasks/{tid.value}/decisions/tx-orphan-dead.json"},
                {"task_id": tid.value, "artifact_ref": f"tasks/{tid.value}/decisions/tx-{tid.value}-v3.json"},
            ],
            "compact_cells": [{"cell_kind": "task", "entity_id": tid.value}],
            "closed_tmp_generations": [{"runtime_id": _RUNTIME_B.value, "build_gen": "old-gen-1"}],
            "cow_gc_scopes": [obs_scope.value],
            "grace_seconds": 60.0,
            "retain_manifests": 2,
        },
        created_at=_UTC,
        due_at=_UTC,
    )
    assert gc_full.record is not None
    res_full = handle_closed_gc(ctx, gc_full.record, _budget(), actor=actor)
    assert res_full.completed is True
    assert res_full.progress_scope is ProgressScope.OBLIGATION_COMPLETE
    assert not store.layout.blob_file(kernel.Digest(clean_unref.sha256)).exists()
    assert store.layout.blob_file(kernel.Digest(prep_blob_ref.sha256)).exists()
    assert not orphan_file.exists()
    assert live_dec.exists()
    assert not (store.layout.task_dir(tid) / "v1.json").exists()
    assert not gen_dir.exists()
    assert not old_page_path.exists()
    assert not old_m_path.exists()
    assert live_manifest_path.exists()
    assert live_page_path.exists()
    assert young_page_path.exists()
    assert symlink_target.exists()
    assert symlink_in_pages.is_symlink()
    assert res_full.items_processed >= 5
    store.locks.assert_stack_empty()
