"""Integration tests for ``projections.runner.{engine, audit, __init__}`` (G2-PR12)."""

from __future__ import annotations

import ast
import concurrent.futures
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.project.dependency_graph import DependencyGraphStore
from qqtools.plugins.qexp.project.task_cell import (
    TaskActor,
    TaskAggregate,
    TaskCellStore,
    TaskSchedulingState,
    TaskSpecRef,
)
from qqtools.plugins.qexp.project.tx import ProjectTx
from qqtools.plugins.qexp.projections import coverage as cov
from qqtools.plugins.qexp.projections import dependencies as deps
from qqtools.plugins.qexp.projections import observation as obs
from qqtools.plugins.qexp.projections import ready as rdy
from qqtools.plugins.qexp.projections import runner

_T0 = datetime(2026, 12, 21, 21, 0, 0, tzinfo=timezone.utc)
_T0_STR = "2026-12-21T21:00:00Z"
_PROJECT_ID = kernel.ProjectId("proj-runner-g2pr12")
_GROUP = kernel.GroupName("exp-eng")
_MACHINE_A = kernel.MachineName("gpu-01")
_MACHINE_B = kernel.MachineName("gpu-02")
_RUNTIME_A = kernel.RuntimeId("a" * 64)
_RUNTIME_B = kernel.RuntimeId("b" * 64)
_HOST_A = kernel.HostId("host-a")
_HOST_B = kernel.HostId("host-b")
_CLI = kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=_MACHINE_A)
_AGENT = kernel.VerifiedActor(
    principal=kernel.PrincipalKind.LIVE_AGENT,
    machine_name=_MACHINE_A,
    capabilities=kernel.effective_capabilities(kernel.PrincipalKind.LIVE_AGENT),
    runtime_id=_RUNTIME_A,
    executor_epoch=kernel.Epoch(1),
    registration_generation=kernel.Incarnation("reg-gen-a"),
)


def _budget(items: int = 64, ops: int = 256) -> kernel.WorkBudget:
    tick = [0]

    def _clock() -> int:
        tick[0] += 10_000
        return tick[0]

    return kernel.WorkBudget(
        kernel.WorkBudgetPolicy(items_limit=items, operations_limit=ops, initial_batch_size=min(4, items)),
        clock_ns=_clock,
    )


def _digest(label: str) -> kernel.Digest:
    return kernel.Digest(storage.canonical_json_digest({"label": label}))


def _task_id(seed: int) -> kernel.TaskId:
    return kernel.TaskId.from_entropy(seed.to_bytes(8, "big"))


def _make_store(
    tmp_path: Path,
    *,
    locks: project.ProjectLockManager | None = None,
    now_dt: datetime = _T0,
) -> tuple[project.ProjectStore, runner.RunnerContext, project.ObligationStore]:
    root = tmp_path / "shared" / ".qexp"
    durable = storage.DurableStore()
    store = project.ProjectStore(root, storage=durable, locks=locks, require_class_a_for_multiwriter=False)
    if not (root / "schema" / "version.json").exists():
        store.initialize_project(actor=_CLI, project_id=_PROJECT_ID, updated_at=now_dt)
        store.register_machine(
            project.RegisterMachineRequest(
                machine_name=_MACHINE_A,
                runtime_id=_RUNTIME_A,
                shared_root=root,
                host_id=_HOST_A,
                now_utc=now_dt,
            ),
            actor=_CLI,
        )
    obl_store = project.ObligationStore(store.layout, storage=durable, locks=store.locks)
    ctx = runner.RunnerContext(
        project_id=_PROJECT_ID,
        layout=store.layout,
        local_machine_name=_MACHINE_A,
        store=store,
        reader=store.reader,
        now_utc=lambda: now_dt,
        locks=None
        if locks is not None and type(locks.hierarchy) is not storage.LockHierarchy
        else store.locks.hierarchy,
    )
    return store, ctx, obl_store


def _put_task(
    store: project.ProjectStore,
    task_id: kernel.TaskId,
    *,
    phase: str = "succeeded",
    queue_rank: int | None = 10,
    tx_suffix: str = "init",
) -> TaskAggregate:
    durable = storage.DurableStore()
    fences = project.ScopeFenceStore(store.layout, project_id=_PROJECT_ID, storage=durable, locks=store.locks)
    task_store = TaskCellStore(store.layout, storage=durable, locks=store.locks)
    ptx = ProjectTx(
        store.layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=store.locks,
        scope_fences=fences,
        require_class_a_for_multiwriter=False,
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
        scheduling=TaskSchedulingState(ready_generation=1, queue_rank=queue_rank),
        phase_changed_at=_T0_STR,
        created_at=_T0_STR,
        updated_at=_T0_STR,
    )
    res = task_store.publish_task_via_tx(
        ptx,
        task_id,
        expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
        tx_id=kernel.TxId(f"tx-{task_id.value}-{tx_suffix}"),
        build_update=lambda _cur: (agg, lambda: None, ()),
        actor=_CLI,
        updated_at=_T0_STR,
    )
    assert res.outcome == "won" and res.task is not None
    return res.task


def _rebuild_all_projections(store: project.ProjectStore) -> None:
    durable = storage.DurableStore()
    layout = store.layout
    fences = project.ScopeFenceStore(layout, project_id=_PROJECT_ID, storage=durable, locks=store.locks)
    dep_graph = DependencyGraphStore(
        layout,
        project_id=_PROJECT_ID,
        storage_store=durable,
        locks=store.locks,
        task_store=TaskCellStore(layout, storage=durable, locks=store.locks),
    )
    dep_graph_snap = dep_graph.read_dependency_graph(ensure_durable=True)
    for scope_key, meta in (
        (kernel.ScopeKey("ready:catalog"), {"owner_keys_digest": storage.canonical_json_digest([])}),
        (kernel.ScopeKey("dep:graph"), {"covered_graph_rev": dep_graph_snap.graph_rev}),
    ):
        existing = store.reader.read_scope_fence(scope_key, ensure_durable=True)
        if existing is None or existing.covered_rev != existing.rev.value or existing.pending:
            exp_rev = kernel.Revision(0) if existing is None else existing.rev
            clear_ids = () if existing is None else tuple(intent.tx_id for intent in existing.pending.values())
            with (
                store.locks.shared(store.locks.schema_key(), create=False),
                store.locks.exclusive(store.locks.scope_key(scope_key)),
            ):
                fences.commit_scope_rebuild(
                    project.CommitScopeRebuildRequest(
                        scope_key=scope_key,
                        expected_rev=kernel.ExpectedRevision(exp_rev),
                        tx_id=kernel.TxId(f"tx-clean-{scope_key.value.replace(':', '-')}"),
                        covered_rev=exp_rev.value + 1,
                        domain_meta=meta,
                        clear_tx_ids=clear_ids,
                        updated_at=_T0_STR,
                    ),
                    actor=_CLI,
                )
    obs_idx = obs.ObservationIndex(layout, project_id=_PROJECT_ID, storage=durable, project_store=store)
    dep_idx = deps.DependencyIndex(layout, project_id=_PROJECT_ID, storage=durable, project_store=store)
    rdy_idx = rdy.ReadyIndex(layout, project_id=_PROJECT_ID, storage=durable, project_store=store)
    for i in range(project.OBSERVATION_SHARD_COUNT):
        obs_idx.rebuild_shard(f"{i:02x}", actor=_CLI, updated_at=_T0)
    for i in range(project.DEPENDENCY_SHARD_COUNT):
        dep_idx.rebuild_shard(f"{i:02x}", actor=_CLI, updated_at=_T0)
    rdy_idx.rebuild_owner(kernel.ScopeKey(f"ready:machine.{_MACHINE_A.value}"), actor=_CLI, updated_at=_T0)


def _chmod_tree(root: Path, mode_dir: int, mode_file: int) -> None:
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            os.chmod(Path(dirpath) / name, mode_file)
    for dirpath, dirnames, _filenames in os.walk(root, topdown=False):
        for name in dirnames:
            os.chmod(Path(dirpath) / name, mode_dir)
    os.chmod(root, mode_dir)


def _snapshot_tree(root: Path) -> dict[str, tuple[int, int, int]]:
    out: dict[str, tuple[int, int, int]] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        for name in sorted(dirnames) + sorted(filenames):
            p = Path(dirpath) / name
            st = os.lstat(p)
            out[str(p.relative_to(root))] = (st.st_mode, st.st_size, st.st_mtime_ns)
    return out


class _RecordingLockHierarchy(storage.LockHierarchy):
    """Records nested lock pairs to detect any ``70 -> 20..69`` or cross-domain inversion."""

    def __init__(self) -> None:
        super().__init__()
        self.edges: list[tuple[tuple[str, int], tuple[str, int]]] = []

    def _record(self, key: storage.LockKey) -> None:
        held = self.held_locks()
        if held:
            top_key, _ = held[-1]
            self.edges.append(((top_key.domain, top_key.rank), (key.domain, key.rank)))

    def shared(self, key: storage.LockKey, *, blocking: bool = True, create: bool = False):  # type: ignore[override]
        self._record(key)
        return super().shared(key, blocking=blocking, create=create)

    def exclusive(self, key: storage.LockKey, *, blocking: bool = True, create: bool = False):  # type: ignore[override]
        self._record(key)
        return super().exclusive(key, blocking=blocking, create=create)


def test_lock_order_zero_rank70_inversion_workload_and_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec_hier = _RecordingLockHierarchy()
    root = tmp_path / "shared" / ".qexp"
    layout = project.ProjectLayout(root)
    locks = project.ProjectLockManager(layout, hierarchy=rec_hier)
    store, ctx, obl_store = _make_store(tmp_path, locks=locks)

    # Seed one workload obligation (submission_finalize) and one lifecycle obligation (closed_gc).
    sub_items = (
        project.SubmissionItemInput(
            command=("echo", "hi"),
            working_directory="/tmp",
            lane=kernel.Lane.GPU,
            requested_gpus=1,
            name="wl-job",
            placement=kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(_MACHINE_A,)),
        ),
    )
    prep = store.prepare_submission(
        project.SubmissionRequest(idempotency_key="k-lock-1", items=sub_items),
        actor=_CLI,
        updated_at=_T0,
    )
    store.continue_submission(
        prep.operation_id,
        kernel.ExpectedRevision(prep.prepared_rev),
        actor=_CLI,
        updated_at=_T0,
    )
    obl_store.enqueue_obligation(
        obligation_id=kernel.OperationId("obl-sub-lock"),
        obligation_kind="submission_finalize",
        target_id=prep.operation_id.value,
        tx_id=kernel.TxId("tx-enq-sub-lock"),
        actor=_CLI,
        phase="finalize",
        cursor={},
        payload={"operation_id": prep.operation_id.value},
        due_at=_T0_STR,
        created_at=_T0_STR,
    )
    obl_store.enqueue_obligation(
        obligation_id=kernel.OperationId("obl-gc-lock"),
        obligation_kind="closed_gc",
        target_id="gc-target",
        tx_id=kernel.TxId("tx-enq-gc-lock"),
        actor=_CLI,
        phase="unreferenced_blobs",
        cursor={},
        payload={},
        due_at=_T0_STR,
        created_at=_T0_STR,
    )

    # Assert lock stack is empty inside both Phase-2 handlers.
    orig_sub = runner.engine.handle_submission_finalize
    orig_gc = runner.engine.handle_closed_gc
    seen_handlers: list[str] = []

    def _spy_sub(*args: Any, **kwargs: Any):
        assert rec_hier.held_locks() == ()
        seen_handlers.append("submission_finalize")
        return orig_sub(*args, **kwargs)

    def _spy_gc(*args: Any, **kwargs: Any):
        assert rec_hier.held_locks() == ()
        seen_handlers.append("closed_gc")
        return orig_gc(*args, **kwargs)

    monkeypatch.setattr(runner.engine, "handle_submission_finalize", _spy_sub)
    monkeypatch.setattr(runner.engine, "handle_closed_gc", _spy_gc)

    eng = runner.ObligationRunner()
    for _ in range(8):
        rep = eng.advance_step(ctx, _budget(), actor=_CLI)
        if rep.idle_clear and rep.tail_proof.confirmed_global_empty:
            break

    assert "submission_finalize" in seen_handlers
    assert "closed_gc" in seen_handlers
    for (pd, pr), (cd, cr) in rec_hier.edges:
        assert pd == cd, f"Cross-domain nesting detected: {(pd, pr)} -> {(cd, cr)}"
        if pd == "shared" and pr == 70:
            assert cr > 70, f"Forbidden 70 -> {cr} lock inversion detected"
    assert rec_hier.held_locks() == ()


def test_ab02_exit_gate_all_four_combinations(tmp_path: Path) -> None:
    # Direct predicate truth table across all 4 (more, idle_blocking) combinations.
    assert runner.is_outbox_idle_clear(runner.OutboxTailProof(False, False, True, kernel.Revision(1), 0, 0)) is True
    assert runner.is_outbox_idle_clear(runner.OutboxTailProof(False, False, False, kernel.Revision(1), 1, 1)) is True
    assert runner.is_outbox_idle_clear(runner.OutboxTailProof(False, True, False, kernel.Revision(1), 1, 1)) is False
    assert runner.is_outbox_idle_clear(runner.OutboxTailProof(True, False, False, kernel.Revision(1), 1, 0)) is False
    assert runner.is_outbox_idle_clear(runner.OutboxTailProof(True, True, False, kernel.Revision(1), 1, 0)) is False

    store, ctx, obl_store = _make_store(tmp_path)
    elig_store = runner.LocalEligibilityStore(tmp_path / "local", project_key=_PROJECT_ID.value)
    eng = runner.ObligationRunner(local_eligibility_store=elig_store)

    # 1) Empty outbox: (False, False, confirmed_global_empty=True).
    r_empty = eng.advance_step(ctx, _budget(), actor=_CLI)
    assert r_empty.tail_proof.more is False
    assert r_empty.tail_proof.idle_blocking is False
    assert r_empty.tail_proof.confirmed_global_empty is True
    assert r_empty.idle_clear is True
    assert r_empty.progress_scope is runner.ProgressScope.OUTBOX_DRAINED

    # 2) PEER_LOCAL WAITING slot in future: (False, False, confirmed_global_empty=False) -> idle_clear=True!
    future_str = kernel.format_utc_seconds(_T0 + timedelta(seconds=15))
    obl_store.enqueue_obligation(
        obligation_id=kernel.OperationId("obl-peer-wait"),
        obligation_kind="task_cleanup",
        target_id=_task_id(101).value,
        tx_id=kernel.TxId("tx-enq-peer-1"),
        actor=_CLI,
        phase="awaiting_acks",
        state="WAITING",
        due_at=future_str,
        created_at=_T0_STR,
        idle_blocking=False,
        wait_scope=runner.WaitScope.PEER_LOCAL,
        payload={
            "task_id": _task_id(101).value,
            "cleanup_revision": 1,
            "required_machines": [_MACHINE_B.value],
            "exempted_machines": {},
            "acknowledgements": {},
        },
    )
    elig_snap = elig_store.read_local_eligibility_view()
    elig_store.merge_step_result(
        obligation_id="obl-peer-wait",
        wait_scope=runner.WaitScope.PEER_LOCAL,
        now_utc=_T0,
        expected_merge_seq=elig_snap.merge_seq,
    )
    p_peer = eng.probe_outbox_tail(ctx)
    assert p_peer.more is False
    assert p_peer.idle_blocking is False
    assert p_peer.confirmed_global_empty is False
    assert runner.is_outbox_idle_clear(p_peer) is True

    # 3) LOCAL_BLOCKER deferral: (False, True) -> idle_clear=False.
    elig_snap2 = elig_store.read_local_eligibility_view()
    elig_store.merge_step_result(
        obligation_id="obl-peer-wait",
        wait_scope=runner.WaitScope.LOCAL_BLOCKER,
        now_utc=_T0,
        expected_merge_seq=elig_snap2.merge_seq,
    )
    p_local = eng.probe_outbox_tail(ctx)
    assert p_local.more is False
    assert p_local.idle_blocking is True
    assert runner.is_outbox_idle_clear(p_local) is False

    # 4) Budget exhausted with due item: (True, True) -> idle_clear=False.
    exhausted = _budget(items=1, ops=1)
    r_ex = eng.advance_step(ctx, exhausted, actor=_CLI)
    assert r_ex.tail_proof.idle_blocking is True
    exhausted.consume_item()
    r_ex2 = eng.advance_step(ctx, exhausted, actor=_CLI)
    assert r_ex2.wait_scope is runner.WaitScope.BUDGET_EXHAUSTED
    assert r_ex2.tail_proof.more is True
    assert r_ex2.tail_proof.idle_blocking is True
    assert r_ex2.idle_clear is False


def test_expected_key_exact_routing_and_conflict_rejection(tmp_path: Path) -> None:
    _store, ctx, obl_store = _make_store(tmp_path)
    out_a = obl_store.enqueue_obligation(
        obligation_id=kernel.OperationId("obl-gc-a"),
        obligation_kind="closed_gc",
        target_id="gc-a",
        tx_id=kernel.TxId("tx-enq-gc-a"),
        actor=_CLI,
        phase="unreferenced_blobs",
        due_at=_T0_STR,
        created_at=_T0_STR,
    )
    out_b = obl_store.enqueue_obligation(
        obligation_id=kernel.OperationId("obl-gc-b"),
        obligation_kind="closed_gc",
        target_id="gc-b",
        tx_id=kernel.TxId("tx-enq-gc-b"),
        actor=_CLI,
        phase="unreferenced_blobs",
        due_at=_T0_STR,
        created_at=_T0_STR,
    )
    assert out_a.record is not None and out_b.record is not None
    eng = runner.ObligationRunner()

    # Stale generation mismatch must be rejected with zero mutation.
    bad_gen = runner.ObligationKey(
        obligation_id=out_b.record.obligation_id,
        generation=kernel.Generation(out_b.record.generation.value + 1),
        phase=out_b.record.phase,
        expected_cursor_digest=out_b.record.cursor_digest,
        expected_progress_rev=out_b.record.progress_rev,
    )
    rep_bad_gen = eng.advance_step(ctx, _budget(), actor=_CLI, expected_key=bad_gen)
    assert rep_bad_gen.progress_scope is runner.ProgressScope.NONE
    assert rep_bad_gen.items_processed == 0
    assert rep_bad_gen.reason == project.project_reason(project.ProjectReasonCode.OBLIGATION_CONFLICT)

    # Wrong phase mismatch must also be rejected with zero mutation.
    bad_phase = runner.ObligationKey(
        obligation_id=out_b.record.obligation_id,
        generation=out_b.record.generation,
        phase="wrong_phase",
        expected_cursor_digest=out_b.record.cursor_digest,
        expected_progress_rev=out_b.record.progress_rev,
    )
    rep_bad_phase = eng.advance_step(ctx, _budget(), actor=_CLI, expected_key=bad_phase)
    assert rep_bad_phase.reason == project.project_reason(project.ProjectReasonCode.OBLIGATION_CONFLICT)
    assert _store.reader.read_obligation_item(out_b.record.obligation_id) == out_b.record

    # Exact key routes strictly to B, leaving A untouched.
    rep_b = eng.advance_step(ctx, _budget(), actor=_CLI, expected_key=out_b.record.key)
    assert rep_b.obligation_id == out_b.record.obligation_id
    after_a = _store.reader.read_obligation_item(out_a.record.obligation_id)
    after_b = _store.reader.read_obligation_item(out_b.record.obligation_id)
    assert after_a is not None and after_a.state == "PENDING"
    assert after_b is not None and after_b.state == "COMPLETED"


def test_concurrent_dual_runners_converge_idempotently(tmp_path: Path) -> None:
    store, ctx_a, obl_store = _make_store(tmp_path)
    store_b = project.ProjectStore(
        store.layout.shared_root, storage=storage.DurableStore(), require_class_a_for_multiwriter=False
    )
    ctx_b = runner.RunnerContext(
        project_id=_PROJECT_ID,
        layout=store.layout,
        local_machine_name=_MACHINE_A,
        store=store_b,
        reader=store_b.reader,
        now_utc=lambda: _T0,
        locks=store_b.locks.hierarchy,
    )
    out = obl_store.enqueue_obligation(
        obligation_id=kernel.OperationId("obl-gc-race"),
        obligation_kind="closed_gc",
        target_id="gc-race",
        tx_id=kernel.TxId("tx-enq-gc-race"),
        actor=_CLI,
        phase="unreferenced_blobs",
        due_at=_T0_STR,
        created_at=_T0_STR,
    )
    assert out.record is not None

    eng = runner.ObligationRunner()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(eng.advance_step, ctx_a, _budget(), actor=_CLI)
        f2 = pool.submit(eng.advance_step, ctx_b, _budget(), actor=_CLI)
        r1, r2 = f1.result(), f2.result()

    assert {r1.obligation_id, r2.obligation_id} <= {out.record.obligation_id, None}
    final = store.reader.read_obligation_item(out.record.obligation_id, ensure_durable=True)
    assert final is not None and final.state == "COMPLETED"
    tail = eng.probe_outbox_tail(ctx_a)
    assert tail.more is False
    assert tail.idle_blocking is False
    assert tail.confirmed_global_empty is True


def test_ad02_worker_mode_local_cleanup_intent_and_ack_round_trip(tmp_path: Path) -> None:
    store, ctx, _obl_store = _make_store(tmp_path)
    tid = _task_id(42)
    _put_task(store, tid, phase="succeeded")
    attempt_id = kernel.AttemptId(tid, 1)
    prepared = store.prepare_task_cleanup(
        project.CleanupPrepareRequest(
            task_id=tid,
            participating_machines=(_MACHINE_A,),
            expected_attempt_ids_by_machine={_MACHINE_A.value: frozenset({attempt_id})},
            due_at=_T0,
        ),
        actor=_CLI,
        updated_at=_T0,
    )
    obl = store.reader.read_obligation_item(prepared.obligation_id, ensure_durable=True)
    assert obl is not None
    elig_store = runner.LocalEligibilityStore(tmp_path / "local", project_key=_PROJECT_ID.value)
    eng = runner.ObligationRunner(local_eligibility_store=elig_store)

    # Step 1: worker mode (local_cleanup_port=None) emits 8-field LocalCleanupIntent + LOCAL_BLOCKER.
    rep1 = eng.advance_step(ctx, _budget(), actor=_AGENT, expected_key=obl.key, local_cleanup_port=None)
    assert rep1.wait_scope is runner.WaitScope.LOCAL_BLOCKER
    assert rep1.local_cleanup_intent is not None
    intent = rep1.local_cleanup_intent
    assert intent.obligation_id == prepared.obligation_id
    assert intent.task_id == tid
    assert intent.required_local_machine == _MACHINE_A
    assert intent.expected_attempt_ids == (attempt_id,)
    assert rep1.tail_proof.idle_blocking is True
    assert rep1.idle_clear is False

    # Mismatched obligation_id on ack fails closed.
    bad_ack = runner.LocalCleanupAckEvidence(
        obligation_id=kernel.OperationId("obl-wrong"),
        task_id=tid,
        cleanup_revision=intent.cleanup_revision,
        machine_name=_MACHINE_A,
        proof_kind="cleanup_receipt",
        receipt_id="rcpt-bad",
        receipt_digest=_digest("rcpt-bad"),
        cleaned_acquisition_ids=(),
        verified_attempt_ids=(attempt_id,),
        completed_at=_T0_STR,
    )
    with pytest.raises(kernel.ValidationError) as exc_info:
        eng.advance_step(
            ctx,
            _budget(),
            actor=_AGENT,
            expected_key=obl.key,
            local_cleanup_port=None,
            completed_local_acks=(bad_ack,),
        )
    assert exc_info.value.code == "cleanup_ack_obligation_mismatch"

    # Step 2: rebuild dep index so zero-dependents proof succeeds, then deliver matching ack.
    _rebuild_all_projections(store)
    ack = runner.LocalCleanupAckEvidence(
        obligation_id=prepared.obligation_id,
        task_id=tid,
        cleanup_revision=intent.cleanup_revision,
        machine_name=_MACHINE_A,
        proof_kind="cleanup_receipt",
        receipt_id="rcpt-ok",
        receipt_digest=_digest("rcpt-ok"),
        cleaned_acquisition_ids=(),
        verified_attempt_ids=(attempt_id,),
        completed_at=_T0_STR,
    )
    late_ctx = runner.RunnerContext(
        project_id=ctx.project_id,
        layout=ctx.layout,
        local_machine_name=ctx.local_machine_name,
        store=ctx.store,
        reader=ctx.reader,
        now_utc=lambda: _T0 + timedelta(seconds=10),
        locks=ctx.locks,
    )
    obl_cur = store.reader.read_obligation_item(prepared.obligation_id, ensure_durable=True)
    assert obl_cur is not None
    rep2 = eng.advance_step(
        late_ctx,
        _budget(),
        actor=_AGENT,
        expected_key=obl_cur.key,
        local_cleanup_port=None,
        completed_local_acks=(ack,),
    )
    assert rep2.progress_scope in {runner.ProgressScope.OBLIGATION_COMPLETE, runner.ProgressScope.OUTBOX_DRAINED}
    assert rep2.idle_clear is True
    assert rep2.tail_proof.confirmed_global_empty is True
    assert store.reader.read_task_tombstone(tid, ensure_durable=True) is not None


def test_full_audit_coordinator_resumable_rank_repair_and_retry_intervention(tmp_path: Path) -> None:
    store, ctx, obl_store = _make_store(tmp_path)
    _put_task(store, _task_id(1), queue_rank=100)
    _put_task(store, _task_id(2), queue_rank=500)
    # Force rank_authority out of bounds (still empty rev 0).
    assert store.reader.read_rank_authority().empty is True

    # Enqueue and retire one obligation as INTERVENTION.
    enq = obl_store.enqueue_obligation(
        obligation_id=kernel.OperationId("obl-int-1"),
        obligation_kind="closed_gc",
        target_id="gc-int",
        tx_id=kernel.TxId("tx-enq-int-1"),
        actor=_CLI,
        phase="unreferenced_blobs",
        due_at=_T0_STR,
        created_at=_T0_STR,
    )
    assert enq.record is not None
    store.commit_obligation_step(
        project.CommitObligationStepRequest(
            expected_key=enq.record.key,
            tx_id=kernel.TxId("tx-retire-int-1"),
            next_state="INTERVENTION",
            next_phase="halted",
            next_cursor={},
            next_due_at=_T0_STR,
            idle_blocking=True,
            retirement_proof={"reason": "injected"},
            updated_at=_T0,
        ),
        actor=_CLI,
    )

    cursor_path = tmp_path / "local" / "audit-cursor.json"
    coord = runner.FullAuditCoordinator(cursor_path=cursor_path)
    assert len(runner.FULL_AUDIT_PHASE_ORDER) == 11

    steps = 0
    cursor: str | None = None
    report: runner.AuditReport | None = None
    while steps < 64:
        steps += 1
        report = coord.advance(
            ctx,
            _budget(items=3, ops=16),
            actor=_CLI,
            cursor=cursor,
            retry_intervention=True,
        )
        if not report.incomplete:
            break
        assert report.next_cursor is not None
        assert cursor_path.exists()
        assert report.coverage.state is cov.CoverageState.PARTIAL
        cursor = report.next_cursor

    assert steps > 1
    assert report is not None and not report.incomplete
    assert report.phases_completed == runner.FULL_AUDIT_PHASE_ORDER
    assert not cursor_path.exists()

    # Rank authority was widened to cover [100, 500].
    bounds = store.reader.read_rank_authority(ensure_durable=True)
    assert bounds.empty is False
    assert bounds.min_rank <= 100 and bounds.max_rank >= 500
    assert any(f.code == "rank_authority_repaired" for f in report.findings)

    # INTERVENTION obligation was re-enqueued as a fresh generation PENDING sibling.
    retried = [f for f in report.findings if f.code == "intervention_retried"]
    assert len(retried) == 1
    sel = store.select_due_obligation(now_utc=_T0)
    assert sel.status == "selected" and sel.record is not None
    assert sel.record.obligation_kind == "closed_gc"
    assert sel.record.generation == kernel.Generation(2)


def test_project_audit_engine_readonly_healthy_missing_locks_and_corruption(tmp_path: Path) -> None:
    store, ctx, _obl_store = _make_store(tmp_path)
    tid = _task_id(7)
    _put_task(store, tid, queue_rank=1)
    store.repair_rank_authority(actor=_CLI, observed_ranks=(1,))
    _rebuild_all_projections(store)
    root = store.layout.shared_root

    engine = runner.ProjectAuditEngine()

    # 1) Healthy project under read_only_guard() + chmod 0555: zero writes, VERIFIED.
    _chmod_tree(root, 0o555, 0o444)
    before_healthy = _snapshot_tree(root)
    try:
        with storage.read_only_guard("test_audit_healthy"):
            rep_ok = engine.verify_shared_integrity(ctx)
        after_healthy = _snapshot_tree(root)
    finally:
        _chmod_tree(root, 0o755, 0o644)

    assert before_healthy == after_healthy
    assert rep_ok.healthy is True
    assert rep_ok.phases_completed == runner.FULL_AUDIT_PHASE_ORDER
    assert rep_ok.coverage.state is cov.CoverageState.VERIFIED
    assert rep_ok.coverage.verdict is kernel.ProofVerdict.VERIFIED

    # 2) Missing lock file under read_only_guard() + chmod 0555: detects missing lock, zero recreation.
    obl_lock = store.layout.obligations_lock_file
    os.unlink(obl_lock)
    _chmod_tree(root, 0o555, 0o444)
    before_miss = _snapshot_tree(root)
    try:
        with storage.read_only_guard("test_audit_missing_lock"):
            rep_miss = engine.verify_shared_integrity(ctx)
        after_miss = _snapshot_tree(root)
    finally:
        _chmod_tree(root, 0o755, 0o644)

    assert before_miss == after_miss
    assert not obl_lock.exists()
    assert rep_miss.healthy is False
    assert rep_miss.coverage.state is cov.CoverageState.UNVERIFIED
    assert rep_miss.coverage.reason == cov.ProjectionReasonCode.FENCE_LOCK_MISSING.to_ref()
    assert any(f.code == "missing_lock_file" for f in rep_miss.findings)

    # Restore lock, then inject task cell corruption under chmod 0555.
    storage.ensure_lock_file(obl_lock)
    task_versions = sorted(p for p in store.layout.task_dir(tid).iterdir() if p.name.startswith("v"))
    assert task_versions
    task_versions[-1].write_text("{corrupt", encoding="utf-8")
    _chmod_tree(root, 0o555, 0o444)
    before_corrupt = _snapshot_tree(root)
    try:
        with storage.read_only_guard("test_audit_corrupt"):
            rep_bad = engine.verify_shared_integrity(ctx)
        after_corrupt = _snapshot_tree(root)
    finally:
        _chmod_tree(root, 0o755, 0o644)

    assert before_corrupt == after_corrupt
    assert rep_bad.healthy is False
    assert rep_bad.coverage.state is cov.CoverageState.UNVERIFIED
    assert any(f.code == "task_corrupt" for f in rep_bad.findings)


def test_runner_exports_and_import_hygiene() -> None:
    expected = {
        "FULL_AUDIT_PHASE_ORDER",
        "FullAuditCoordinator",
        "ObligationRunner",
        "ProjectAuditEngine",
        "handle_closed_gc",
        "handle_gather_recovery",
        "handle_group_cancel",
        "handle_projection_repair",
        "handle_submission_finalize",
        "handle_task_cleanup",
        "handle_worker_remove",
        "LocalEligibilityStore",
        "OutboxTailProof",
        "is_outbox_idle_clear",
    }
    assert expected <= set(runner.__all__)
    runner_dir = Path(runner.__file__).parent
    for fname in ("engine.py", "audit.py", "__init__.py"):
        src = (runner_dir / fname).read_text(encoding="utf-8")
        assert "# fmt: skip" not in src
        assert "Path.resolve" not in src and ".resolve(" not in src
        assert "fcntl.flock" not in src
        assert "json.loads" not in src and "json.dumps" not in src
        tree = ast.parse(src, filename=fname)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                for forbidden in ("machine", "execution", "isolation", "agent", "app", "qqtools.plugins.qexp."):
                    assert forbidden not in node.module, f"Forbidden import {node.module} in {fname}"


@pytest.mark.parametrize("mutate_kind", ["cursor", "payload"])
def test_p1_cleanup_cas_refresh_rejects_concurrent_progress_interleaving(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutate_kind: str,
) -> None:
    store, ctx, _obl_store = _make_store(tmp_path)
    tid = _task_id(88)
    _put_task(store, tid, phase="succeeded")
    attempt_id = kernel.AttemptId(tid, 1)
    prepared = store.prepare_task_cleanup(
        project.CleanupPrepareRequest(
            task_id=tid,
            participating_machines=(_MACHINE_A,),
            expected_attempt_ids_by_machine={_MACHINE_A.value: frozenset({attempt_id})},
            due_at=_T0,
        ),
        actor=_CLI,
        updated_at=_T0,
    )
    obl0 = store.reader.read_obligation_item(prepared.obligation_id, ensure_durable=True)
    assert obl0 is not None
    raw_rev = obl0.payload.get("cleanup_revision", obl0.payload.get("final_task_rev"))
    ack = runner.LocalCleanupAckEvidence(
        obligation_id=prepared.obligation_id,
        task_id=tid,
        cleanup_revision=kernel.Revision(int(raw_rev)),
        machine_name=_MACHINE_A,
        proof_kind="cleanup_receipt",
        receipt_id="rcpt-race",
        receipt_digest=_digest("rcpt-race"),
        cleaned_acquisition_ids=(),
        verified_attempt_ids=(attempt_id,),
        completed_at=_T0_STR,
    )

    orig_handler = runner.engine.handle_task_cleanup
    injected: dict[str, Any] = {}

    def _interleaved_handler(*args: Any, **kwargs: Any):
        res = orig_handler(*args, **kwargs)
        cur = store.reader.read_obligation_item(prepared.obligation_id, ensure_durable=True)
        assert cur is not None
        if mutate_kind == "cursor":
            new_cursor = {**dict(cur.cursor), "concurrent_marker": "peer-won"}
            payload_updates = None
            injected["cursor"] = new_cursor
        else:
            new_cursor = dict(cur.cursor)
            payload_updates = {"concurrent_note": "peer-won"}
            injected["payload_note"] = "peer-won"
        out = store.commit_obligation_step(
            project.CommitObligationStepRequest(
                expected_key=cur.key,
                tx_id=kernel.TxId(f"tx-peer-{mutate_kind}"),
                next_state=cur.state,
                next_phase=cur.phase,
                next_cursor=new_cursor,
                next_due_at=_T0_STR,
                idle_blocking=cur.idle_blocking,
                wait_scope=cur.wait_scope,
                payload_updates=payload_updates,
                updated_at=_T0,
            ),
            actor=_CLI,
        )
        assert out.status == "committed"
        return res

    monkeypatch.setattr(runner.engine, "handle_task_cleanup", _interleaved_handler)
    eng = runner.ObligationRunner()
    rep = eng.advance_step(
        ctx,
        _budget(),
        actor=_AGENT,
        expected_key=obl0.key,
        local_cleanup_port=None,
        completed_local_acks=(ack,),
    )
    assert rep.progress_scope is runner.ProgressScope.NONE
    assert rep.local_cleanup_intent is None
    assert rep.reason == project.project_reason(project.ProjectReasonCode.OBLIGATION_CONFLICT)

    after = store.reader.read_obligation_item(prepared.obligation_id, ensure_durable=True)
    assert after is not None
    if mutate_kind == "cursor":
        assert after.cursor.get("concurrent_marker") == "peer-won"
    else:
        assert after.payload.get("concurrent_note") == "peer-won"


def test_p1_stale_cleanup_intent_suppressed_on_failed_cas(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, ctx, _obl_store = _make_store(tmp_path)
    tid = _task_id(89)
    _put_task(store, tid, phase="succeeded")
    prepared = store.prepare_task_cleanup(
        project.CleanupPrepareRequest(
            task_id=tid,
            participating_machines=(_MACHINE_A,),
            due_at=_T0,
        ),
        actor=_CLI,
        updated_at=_T0,
    )
    obl0 = store.reader.read_obligation_item(prepared.obligation_id, ensure_durable=True)
    assert obl0 is not None
    elig_store = runner.LocalEligibilityStore(tmp_path / "local", project_key=_PROJECT_ID.value)
    eng = runner.ObligationRunner(local_eligibility_store=elig_store)

    orig_handler = runner.engine.handle_task_cleanup

    def _retire_during_phase2(*args: Any, **kwargs: Any):
        res = orig_handler(*args, **kwargs)
        assert res.local_cleanup_intent is not None
        out = store.commit_obligation_step(
            project.CommitObligationStepRequest(
                expected_key=obl0.key,
                tx_id=kernel.TxId("tx-peer-retire"),
                next_state="COMPLETED",
                next_phase="cleaned",
                next_cursor={},
                next_due_at=_T0_STR,
                idle_blocking=False,
                retirement_proof={"reason": "peer_completed"},
                updated_at=_T0,
            ),
            actor=_CLI,
        )
        assert out.status == "committed"
        return res

    monkeypatch.setattr(runner.engine, "handle_task_cleanup", _retire_during_phase2)
    rep = eng.advance_step(ctx, _budget(), actor=_AGENT, expected_key=obl0.key, local_cleanup_port=None)
    assert rep.local_cleanup_intent is None
    assert rep.progress_scope in {runner.ProgressScope.NONE, runner.ProgressScope.OUTBOX_DRAINED}
    assert rep.reason == project.project_reason(project.ProjectReasonCode.OBLIGATION_CONFLICT)
    snap = elig_store.read_local_eligibility_view()
    assert prepared.obligation_id.value not in snap.entries


def test_p1_full_audit_one_item_budget_converges_without_stall(tmp_path: Path) -> None:
    _store, ctx, obl_store = _make_store(tmp_path)
    for idx in (1, 2):
        obl_store.enqueue_obligation(
            obligation_id=kernel.OperationId(f"obl-one-{idx}"),
            obligation_kind="closed_gc",
            target_id=f"gc-{idx}",
            tx_id=kernel.TxId(f"tx-enq-one-{idx}"),
            actor=_CLI,
            phase="unreferenced_blobs",
            due_at=_T0_STR,
            created_at=_T0_STR,
        )
    coord = runner.FullAuditCoordinator(cursor_path=tmp_path / "local" / "one-item.json")
    cursor: str | None = None
    report: runner.AuditReport | None = None
    for _ in range(120):
        report = coord.advance(ctx, _budget(items=1, ops=16), actor=_CLI, cursor=cursor)
        if not report.incomplete:
            break
        cursor = report.next_cursor
    assert report is not None and not report.incomplete
    assert report.phases_completed == runner.FULL_AUDIT_PHASE_ORDER


def test_p1_audit_cursor_lexical_stability_and_cross_project_reject(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, ctx, _obl_store = _make_store(tmp_path)
    tids = sorted(_task_id(seed) for seed in (10, 20, 30, 40))
    for tid in tids:
        _put_task(store, tid, queue_rank=10)
    store.repair_rank_authority(actor=_CLI, observed_ranks=(10, 20))
    _rebuild_all_projections(store)
    extra_tid = _task_id(50)
    assert extra_tid.value > tids[-1].value

    seen_tasks: list[str] = []
    orig_read_task = ctx.reader.read_task

    def _spy_read_task(tid: kernel.TaskId, **kwargs: Any):
        seen_tasks.append(tid.value)
        return orig_read_task(tid, **kwargs)

    monkeypatch.setattr(ctx.reader, "read_task", _spy_read_task)

    # Budget-gated enumeration check: exhausted budget must not scan dirs.
    scan_calls = 0
    orig_scandir = os.scandir

    def _spy_scandir(*args: Any, **kwargs: Any):
        nonlocal scan_calls
        scan_calls += 1
        return orig_scandir(*args, **kwargs)

    exhausted = _budget(items=1, ops=1)
    exhausted.consume_item()
    monkeypatch.setattr(os, "scandir", _spy_scandir)
    coord = runner.FullAuditCoordinator()
    paused_zero = coord.advance(ctx, exhausted, actor=_CLI)
    assert paused_zero.incomplete is True
    assert scan_calls == 0
    monkeypatch.setattr(os, "scandir", orig_scandir)

    # Advance until tasks phase processes tids[0], then delete tids[0] and insert extra_tid.
    cursor: str | None = paused_zero.next_cursor
    mutated = False
    report: runner.AuditReport | None = None
    for _ in range(120):
        report = coord.advance(ctx, _budget(items=1, ops=16), actor=_CLI, cursor=cursor)
        if not mutated and tids[0].value in seen_tasks:
            import shutil

            shutil.rmtree(store.layout.task_dir(tids[0]))
            _put_task(store, extra_tid, queue_rank=20)
            mutated = True
        if not report.incomplete:
            break
        cursor = report.next_cursor
    assert mutated is True
    assert report is not None and not report.incomplete
    for survivor in tids[1:]:
        assert survivor.value in seen_tasks
    assert report.healthy is False
    assert report.coverage.state is cov.CoverageState.INCOMPLETE
    assert any(f.code == "directory_changed_during_audit" for f in report.findings)

    # Cross-project cursor reuse must fail closed.
    early = coord.advance(ctx, _budget(items=1, ops=4), actor=_CLI)
    assert early.next_cursor is not None
    other_store, other_ctx, _ = _make_store(tmp_path / "other")
    del other_store
    foreign_ctx = runner.RunnerContext(
        project_id=kernel.ProjectId("proj-foreign"),
        layout=other_ctx.layout,
        local_machine_name=_MACHINE_A,
        store=other_ctx.store,
        reader=other_ctx.reader,
        now_utc=lambda: _T0,
    )
    with pytest.raises(kernel.ConflictError) as exc_info:
        coord.advance(foreign_ctx, _budget(), actor=_CLI, cursor=early.next_cursor)
    assert exc_info.value.code == "audit_cursor_project_mismatch"


def test_p1_readonly_audit_checks_indexed_outbox_edge_shards_and_partial_flag(tmp_path: Path) -> None:
    store, ctx, obl_store = _make_store(tmp_path)
    t_a, t_b = _task_id(201), _task_id(202)
    _put_task(store, t_a, phase="queued", queue_rank=1)
    _put_task(store, t_b, phase="queued", queue_rank=2)
    store.repair_rank_authority(actor=_CLI, observed_ranks=(1, 2))
    store.edit_dependencies(
        project.DependencyEditRequest(task_id=t_b, depends_on_task_ids=(t_a,)),
        actor=_CLI,
        updated_at=_T0,
    )
    _rebuild_all_projections(store)

    engine = runner.ProjectAuditEngine()

    # (c) include_projections=False must omit "projections" and return PARTIAL (not VERIFIED).
    rep_partial = engine.verify_shared_integrity(store.layout, include_projections=False)
    assert "projections" not in rep_partial.phases_completed
    assert rep_partial.coverage.state is cov.CoverageState.PARTIAL
    assert rep_partial.coverage.verdict is kernel.ProofVerdict.INCOMPLETE
    assert rep_partial.healthy is False

    # (b) Corrupt dependency edge-shard page -> dependency_graph_corrupt.
    dep_pages = sorted(store.layout.dependency_pages_dir.glob("*.json"))
    assert dep_pages
    orig_dep_bytes = dep_pages[0].read_bytes()
    dep_pages[0].write_bytes(b"{corrupt")
    try:
        with storage.read_only_guard("test_audit_edge_shard"):
            rep_dep = engine.verify_shared_integrity(ctx, include_projections=False)
        assert rep_dep.healthy is False
        assert rep_dep.coverage.state in {cov.CoverageState.PARTIAL, cov.CoverageState.UNVERIFIED}
        assert any(f.code == "dependency_graph_corrupt" for f in rep_dep.findings)
    finally:
        dep_pages[0].write_bytes(orig_dep_bytes)

    # (a) Synthetic indexed outbox (pages_index_ref set) with corrupted data page -> outbox_corrupt.
    obl_store.enqueue_obligation(
        obligation_id=kernel.OperationId("obl-idx-1"),
        obligation_kind="closed_gc",
        target_id="gc-idx",
        tx_id=kernel.TxId("tx-enq-idx-1"),
        actor=_CLI,
        phase="unreferenced_blobs",
        due_at=_T0_STR,
        created_at=_T0_STR,
    )
    ob = store.reader.read_obligation_outbox(ensure_durable=True)
    assert ob.pages
    data_ref = ob.pages[0]
    pages_dir = store.layout.obligation_outbox_pages_dir
    idx_name = "index.000000.test.0001.json"
    idx_env = {
        "schema_version": project.OBLIGATION_OUTBOX_INDEX_SCHEMA_VERSION,
        "prev_index_page": None,
        "items": [data_ref.to_dict()],
    }
    receipt = storage.write_immutable_page(
        pages_dir / idx_name,
        idx_env,
        budget=storage.PageBudget(max_items=64, max_bytes=16 * 1024),
    )
    idx_ref = project.ObligationOutboxIndexRef(f"pages/{idx_name}", kernel.Digest(receipt.sha256), 1)
    cell = storage.VersionedCasCell(
        store.layout.obligation_outbox_dir,
        storage.StagingArea(store.layout.tmp_dir, "test", "outbox"),
        max_bytes=project.OBLIGATION_OUTBOX_MAX_BYTES,
        lock_key=store.locks.obligations_key(),
    )
    new_ob = project.ObligationOutboxSnapshot(
        ob.rev.next(),
        ob.cell_incarnation,
        ob.queue_epoch,
        ob.selection_revision.next(),
        ob.active_slot_count,
        ob.next_slot_position,
        1,
        (),
        idx_ref,
    )
    with (
        store.locks.shared(store.locks.schema_key(), create=False),
        store.locks.exclusive(store.locks.obligations_key()),
    ):
        res = cell.cas_publish(
            ob.rev.value,
            new_ob.to_payload(),
            tx_id="tx-idx-ob",
            commit_nonce="1" * 32,
            causal_chain_verifier=lambda h, _t, n: cell.verify_hash_chain_membership(h, ob.rev.value + 1, n),
            expected_incarnation=ob.cell_incarnation.value,
        )
    assert isinstance(res, storage.Won)
    data_path = store.layout.obligation_outbox_dir / data_ref.ref
    data_path.write_bytes(b"{corrupt")
    with storage.read_only_guard("test_audit_indexed_outbox"):
        rep_ob = engine.verify_shared_integrity(ctx)
    assert rep_ob.healthy is False
    assert rep_ob.coverage.state is cov.CoverageState.UNVERIFIED
    assert any(f.code == "outbox_corrupt" for f in rep_ob.findings)


def test_p1_projection_repair_rechecks_health_after_rebuild(tmp_path: Path) -> None:
    store, ctx, _obl_store = _make_store(tmp_path)
    tid = _task_id(301)
    _put_task(store, tid, phase="queued", queue_rank=1)
    store.repair_rank_authority(actor=_CLI, observed_ranks=(1,))
    _rebuild_all_projections(store)

    # Bump obs shard fence with an uncleared pending intent whose min_source_rev > live task rev.
    obs_scope = project.observation_shard_scope_key(tid)
    store.bump_scope_fences(
        project.BumpScopeFencesRequest(
            tx_id=kernel.TxId("tx-stuck-pending"),
            touches=(
                project.ScopeTouch(
                    scope_key=obs_scope,
                    entity_kind="task",
                    subject_id=tid.value,
                    min_source_rev=999,
                    op_kind="upsert",
                ),
            ),
            updated_at=_T0_STR,
        ),
        actor=_CLI,
    )

    coord = runner.FullAuditCoordinator()
    rep = coord.advance(ctx, _budget(items=128, ops=512), actor=_CLI, repair_projections=True)
    assert not rep.incomplete
    assert rep.healthy is False
    assert obs_scope in rep.coverage.dirty_scope_ids
    assert any(f.code == "projection_repair_incomplete" for f in rep.findings)
    assert any(f.code == "unresolved_dirty_scopes" for f in rep.findings)


def test_r2_p1_cleanup_port_blocked_rejects_concurrent_ack_and_ready_to_ack_refreshes(tmp_path: Path) -> None:
    store, ctx, _obl_store = _make_store(tmp_path)
    tid = _task_id(401)
    _put_task(store, tid, phase="succeeded")
    attempt_id = kernel.AttemptId(tid, 1)
    prepared = store.prepare_task_cleanup(
        project.CleanupPrepareRequest(
            task_id=tid,
            participating_machines=(_MACHINE_A,),
            expected_attempt_ids_by_machine={_MACHINE_A.value: frozenset({attempt_id})},
            due_at=_T0,
        ),
        actor=_CLI,
        updated_at=_T0,
    )
    obl0 = store.reader.read_obligation_item(prepared.obligation_id, ensure_durable=True)
    assert obl0 is not None

    class _BlockedWithConcurrentAck:
        def advance_local_cleanup(self, operation_id: kernel.OperationId, task_id: kernel.TaskId, **kwargs: Any):
            store.record_cleanup_ack(
                project.CleanupAckRequest(
                    obligation_id=operation_id,
                    task_id=task_id,
                    machine_name=_MACHINE_A,
                    proof_kind="cleanup_receipt",
                    receipt_id="rcpt-concurrent",
                    receipt_digest=_digest("rcpt-concurrent"),
                    verified_attempt_ids=frozenset({attempt_id}),
                    acknowledged_at=_T0_STR,
                ),
                actor=_AGENT,
            )
            return runner.LocalCleanupStepResult(status="blocked", detail="local busy")

    eng = runner.ObligationRunner()
    rep_bad = eng.advance_step(
        ctx,
        _budget(),
        actor=_AGENT,
        expected_key=obl0.key,
        local_cleanup_port=_BlockedWithConcurrentAck(),
    )
    assert rep_bad.progress_scope is runner.ProgressScope.NONE
    assert rep_bad.local_cleanup_intent is None
    assert rep_bad.reason == project.project_reason(project.ProjectReasonCode.OBLIGATION_CONFLICT)
    after_bad = store.reader.read_obligation_item(prepared.obligation_id, ensure_durable=True)
    assert after_bad is not None
    assert after_bad.payload["acknowledgements"][_MACHINE_A.value]["receipt_id"] == "rcpt-concurrent"

    # Positive case: ready_to_ack records ack and Phase 3 CAS refreshes cleanly using recorded_local_acks.
    tid2 = _task_id(402)
    _put_task(store, tid2, phase="succeeded")
    attempt2 = kernel.AttemptId(tid2, 1)
    prepared2 = store.prepare_task_cleanup(
        project.CleanupPrepareRequest(
            task_id=tid2,
            participating_machines=(_MACHINE_A,),
            expected_attempt_ids_by_machine={_MACHINE_A.value: frozenset({attempt2})},
            due_at=_T0,
        ),
        actor=_CLI,
        updated_at=_T0,
    )
    _rebuild_all_projections(store)
    obl2 = store.reader.read_obligation_item(prepared2.obligation_id, ensure_durable=True)
    assert obl2 is not None
    rev2 = kernel.Revision(int(obl2.payload.get("cleanup_revision", obl2.payload.get("final_task_rev"))))

    class _ReadyToAck:
        def advance_local_cleanup(self, operation_id: kernel.OperationId, task_id: kernel.TaskId, **kwargs: Any):
            return runner.LocalCleanupStepResult(
                status="ready_to_ack",
                ack_evidence=runner.LocalCleanupAckEvidence(
                    obligation_id=operation_id,
                    task_id=task_id,
                    cleanup_revision=rev2,
                    machine_name=_MACHINE_A,
                    proof_kind="cleanup_receipt",
                    receipt_id="rcpt-ready",
                    receipt_digest=_digest("rcpt-ready"),
                    cleaned_acquisition_ids=(),
                    verified_attempt_ids=(attempt2,),
                    completed_at=_T0_STR,
                ),
            )

    rep_ok = eng.advance_step(
        ctx,
        _budget(),
        actor=_AGENT,
        expected_key=obl2.key,
        local_cleanup_port=_ReadyToAck(),
    )
    assert rep_ok.progress_scope in {runner.ProgressScope.OBLIGATION_COMPLETE, runner.ProgressScope.OUTBOX_DRAINED}
    assert store.reader.read_task_tombstone(tid2, ensure_durable=True) is not None


def test_r2_p1_audit_detects_insertion_sorting_before_last_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, ctx, _obl_store = _make_store(tmp_path)
    tids = sorted(_task_id(seed) for seed in (20, 30, 40))
    for tid in tids:
        _put_task(store, tid, queue_rank=10)
    store.repair_rank_authority(actor=_CLI, observed_ranks=(5, 10))
    _rebuild_all_projections(store)
    early_tid = _task_id(10)
    assert early_tid.value < tids[0].value

    seen_tasks: list[str] = []
    orig_read_task = ctx.reader.read_task

    def _spy_read_task(tid: kernel.TaskId, **kwargs: Any):
        seen_tasks.append(tid.value)
        return orig_read_task(tid, **kwargs)

    monkeypatch.setattr(ctx.reader, "read_task", _spy_read_task)
    coord = runner.FullAuditCoordinator()
    cursor: str | None = None
    inserted = False
    report: runner.AuditReport | None = None
    for _ in range(120):
        report = coord.advance(ctx, _budget(items=1, ops=16), actor=_CLI, cursor=cursor)
        if not inserted and tids[0].value in seen_tasks:
            _put_task(store, early_tid, queue_rank=5)
            inserted = True
        if not report.incomplete:
            break
        cursor = report.next_cursor

    assert inserted is True
    assert report is not None and not report.incomplete
    assert early_tid.value not in seen_tasks
    assert report.healthy is False
    assert report.coverage.state is cov.CoverageState.INCOMPLETE
    assert report.coverage.verdict is kernel.ProofVerdict.INCOMPLETE
    assert any(f.code == "directory_changed_during_audit" for f in report.findings)


def test_r2_p1_audit_resumes_multipage_indexed_outbox_and_dep_shards_within_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, ctx, obl_store = _make_store(tmp_path)
    # Build two real dependency edge-page mutations so edge shard chain is exercised.
    t_a, t_b, t_c = _task_id(501), _task_id(502), _task_id(503)
    for t in (t_a, t_b, t_c):
        _put_task(store, t, phase="queued", queue_rank=1)
    store.repair_rank_authority(actor=_CLI, observed_ranks=(1,))
    store.edit_dependencies(
        project.DependencyEditRequest(task_id=t_b, depends_on_task_ids=(t_a,)), actor=_CLI, updated_at=_T0
    )
    store.edit_dependencies(
        project.DependencyEditRequest(task_id=t_c, depends_on_task_ids=(t_a,)), actor=_CLI, updated_at=_T0
    )

    # Enqueue 2 obligations, then build a 2-data-page, 2-index-page chained outbox.
    for idx in (1, 2):
        obl_store.enqueue_obligation(
            obligation_id=kernel.OperationId(f"obl-mp-{idx}"),
            obligation_kind="closed_gc",
            target_id=f"gc-mp-{idx}",
            tx_id=kernel.TxId(f"tx-enq-mp-{idx}"),
            actor=_CLI,
            phase="unreferenced_blobs",
            due_at=_T0_STR,
            created_at=_T0_STR,
        )
    ob = store.reader.read_obligation_outbox(ensure_durable=True)
    orig_page = store.reader.read_obligation_outbox_page(ob.pages[0].ref, expected_digest=ob.pages[0].digest)
    assert len(orig_page.items) == 2
    pages_dir = store.layout.obligation_outbox_pages_dir
    budget_pg = storage.PageBudget(max_items=64, max_bytes=16 * 1024)

    def _write_data(page_idx: int, slot: project.ObligationOutboxSlot) -> project.ObligationOutboxPageRef:
        name = f"page.{page_idx:06d}.test.{page_idx + 1:04d}.json"
        env = {
            "schema_version": project.OBLIGATION_OUTBOX_PAGE_SCHEMA_VERSION,
            "page_index": page_idx,
            "items": [slot.to_dict()],
        }
        rcpt = storage.write_immutable_page(pages_dir / name, env, budget=budget_pg)
        return project.ObligationOutboxPageRef(page_idx, f"pages/{name}", 1, _T0_STR, kernel.Digest(rcpt.sha256))

    dref0 = _write_data(0, orig_page.items[0])
    dref1 = _write_data(1, orig_page.items[1])

    def _write_idx(name: str, data_ref: project.ObligationOutboxPageRef, prev: dict[str, str] | None) -> dict[str, str]:
        env = {
            "schema_version": project.OBLIGATION_OUTBOX_INDEX_SCHEMA_VERSION,
            "prev_index_page": prev,
            "items": [data_ref.to_dict()],
        }
        rcpt = storage.write_immutable_page(pages_dir / name, env, budget=budget_pg)
        return {"ref": f"pages/{name}", "digest": rcpt.sha256}

    idx0 = _write_idx("index.000000.test.0001.json", dref0, None)
    idx1 = _write_idx("index.000001.test.0002.json", dref1, idx0)
    idx_ref = project.ObligationOutboxIndexRef(idx1["ref"], kernel.Digest(idx1["digest"]), 2)
    cell = storage.VersionedCasCell(
        store.layout.obligation_outbox_dir,
        storage.StagingArea(store.layout.tmp_dir, "test", "outbox-mp"),
        max_bytes=project.OBLIGATION_OUTBOX_MAX_BYTES,
        lock_key=store.locks.obligations_key(),
    )
    new_ob = project.ObligationOutboxSnapshot(
        ob.rev.next(),
        ob.cell_incarnation,
        ob.queue_epoch,
        ob.selection_revision.next(),
        2,
        ob.next_slot_position,
        2,
        (),
        idx_ref,
    )
    with (
        store.locks.shared(store.locks.schema_key(), create=False),
        store.locks.exclusive(store.locks.obligations_key()),
    ):
        res = cell.cas_publish(
            ob.rev.value,
            new_ob.to_payload(),
            tx_id="tx-idx-mp",
            commit_nonce="2" * 32,
            causal_chain_verifier=lambda h, _t, n: cell.verify_hash_chain_membership(h, ob.rev.value + 1, n),
            expected_incarnation=ob.cell_incarnation.value,
        )
    assert isinstance(res, storage.Won)
    _rebuild_all_projections(store)

    page_reads: list[str] = []
    idx_reads: list[str] = []
    orig_read_ob_pg = ctx.reader.read_obligation_outbox_page
    orig_read_imm = storage.read_immutable_page

    def _spy_ob_pg(ref: str, **kwargs: Any):
        page_reads.append(ref)
        return orig_read_ob_pg(ref, **kwargs)

    def _spy_imm(path: Path, **kwargs: Any):
        if "index." in path.name:
            idx_reads.append(path.name)
        return orig_read_imm(path, **kwargs)

    monkeypatch.setattr(ctx.reader, "read_obligation_outbox_page", _spy_ob_pg)
    monkeypatch.setattr(storage, "read_immutable_page", _spy_imm)

    coord = runner.FullAuditCoordinator()
    cursor: str | None = None
    report: runner.AuditReport | None = None
    for _ in range(160):
        b = _budget(items=1, ops=16)
        report = coord.advance(ctx, b, actor=_CLI, cursor=cursor)
        assert b.snapshot().operations_consumed <= 8
        if not report.incomplete:
            break
        cursor = report.next_cursor

    assert report is not None and not report.incomplete
    assert report.healthy is True
    assert idx_reads == ["index.000001.test.0002.json", "index.000000.test.0001.json"]
    assert page_reads == [dref1.ref, dref0.ref]

    # Corrupting the older data page behind idx0 must still be detected across resumed slices.
    (store.layout.obligation_outbox_dir / dref0.ref).write_bytes(b"{corrupt")
    cursor = None
    rep_bad: runner.AuditReport | None = None
    for _ in range(160):
        rep_bad = coord.advance(ctx, _budget(items=1, ops=16), actor=_CLI, cursor=cursor)
        if not rep_bad.incomplete:
            break
        cursor = rep_bad.next_cursor
    assert rep_bad is not None and not rep_bad.incomplete
    assert rep_bad.healthy is False
    assert rep_bad.coverage.state is cov.CoverageState.UNVERIFIED
    assert rep_bad.coverage.verdict is kernel.ProofVerdict.CORRUPT
    assert any(f.code == "outbox_corrupt" for f in rep_bad.findings)


def test_r2_p1_audit_findings_overflow_preserves_corrupt_verdict_and_cursor_bound(tmp_path: Path) -> None:
    store, ctx, _obl_store = _make_store(tmp_path)
    # Create 135 invalid task directories sorting before real TaskId '0000000000nx' to overflow _MAX_FINDINGS=128.
    for idx in range(135):
        (store.layout.tasks_dir / f"0000000000-bad-padding-entry-for-overflow-{idx:03d}").mkdir(parents=True)
    bad_tid = _task_id(701)
    assert bad_tid.value > "0000000000-bad-padding-entry-for-overflow-134"
    _put_task(store, bad_tid, queue_rank=1)
    task_versions = sorted(p for p in store.layout.task_dir(bad_tid).iterdir() if p.name.startswith("v"))
    task_versions[-1].write_text("{corrupt", encoding="utf-8")

    coord = runner.FullAuditCoordinator(cursor_path=tmp_path / "local" / "overflow-cursor.json")
    cursor: str | None = None
    report: runner.AuditReport | None = None
    for _ in range(80):
        report = coord.advance(ctx, _budget(items=10, ops=16), actor=_CLI, cursor=cursor)
        if report.incomplete:
            assert report.next_cursor is not None
            assert len(report.next_cursor.encode("utf-8")) <= runner.AUDIT_CURSOR_MAX_BYTES
            cursor = report.next_cursor
            continue
        break

    assert report is not None and not report.incomplete
    assert report.healthy is False
    assert len(report.findings) <= 128
    assert report.coverage.omitted_count > 0
    assert report.coverage.state is cov.CoverageState.UNVERIFIED
    assert report.coverage.verdict is kernel.ProofVerdict.CORRUPT
    assert report.coverage.reason == cov.ProjectionReasonCode.DIGEST_MISMATCH.to_ref()


@pytest.mark.parametrize(
    "rel_lock",
    [
        "locks/rank-authority.lock",
        "locks/dependency-graph.lock",
        "locks/obligations.lock",
        "locks/schema.lock",
        "locks/scopes/observation/00.lock",
    ],
)
def test_r2_p1_audit_probes_all_precreated_locks_without_creation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rel_lock: str,
) -> None:
    store, ctx, _obl_store = _make_store(tmp_path)
    _rebuild_all_projections(store)
    expected_locks = set(store.layout.precreated_lock_files())
    assert store.layout.rank_authority_lock_file in expected_locks
    assert store.layout.dependency_graph_lock_file in expected_locks

    probed: set[Path] = set()
    orig_probe = storage.probe_lock_held

    def _spy_probe(path: Path):
        probed.add(Path(path))
        return orig_probe(path)

    target = store.layout.shared_root / rel_lock
    os.unlink(target)
    monkeypatch.setattr(storage, "probe_lock_held", _spy_probe)
    with storage.read_only_guard("test_r2_missing_precreated_lock"):
        report = runner.ProjectAuditEngine().verify_shared_integrity(ctx)

    assert expected_locks <= probed
    assert not target.exists()
    assert report.healthy is False
    assert report.coverage.state is cov.CoverageState.UNVERIFIED
    assert report.coverage.reason == cov.ProjectionReasonCode.FENCE_LOCK_MISSING.to_ref()
    assert any(f.code == "missing_lock_file" and f.target_id == target.name for f in report.findings)


def test_r3_p1_bounded_dir_traversal_and_o1_stamp_under_one_op_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, ctx, _obl_store = _make_store(tmp_path)
    _rebuild_all_projections(store)
    for idx in range(100):
        (store.layout.tasks_dir / f"bad-entry-{idx:03d}").mkdir(parents=True)

    # Run with ops=16 (exceeding per-page _SCAN_MAX_ENTRIES_INSPECTED=8).
    slice_entries = [0]
    slice_bytes = [0]
    slice_scandirs = [0]
    tasks_scandirs = 0
    orig_scan = storage.scan_directory_resumable_page
    orig_scandir = os.scandir

    def _spy_scandir(target: Any) -> Any:
        slice_scandirs[0] += 1
        return orig_scandir(target)

    def _spy_scan(directory: Path, **kwargs: Any) -> storage.ResumableDirectoryPage:
        page = orig_scan(directory, **kwargs)
        slice_entries[0] += page.entries_visited
        slice_bytes[0] += page.bytes_read
        return page

    monkeypatch.setattr(os, "scandir", _spy_scandir)
    monkeypatch.setattr(storage, "scan_directory_resumable_page", _spy_scan)
    coord = runner.FullAuditCoordinator()
    cursor: str | None = None
    max_entries_per_slice = 0
    total_audit_entries = 0
    total_bytes_consumed = 0
    total_page_bytes = 0
    final_ver_scandirs = 0
    report: runner.AuditReport | None = None
    for _ in range(300):
        slice_entries[0] = 0
        slice_bytes[0] = 0
        slice_scandirs[0] = 0
        prev_phases = () if report is None else report.phases_completed
        b = _budget(items=1, ops=16)
        report = coord.advance(ctx, b, actor=_CLI, cursor=cursor)
        total_bytes_consumed += b.snapshot().bytes_consumed
        total_page_bytes += slice_bytes[0]
        assert b.snapshot().bytes_consumed == slice_bytes[0]
        max_entries_per_slice = max(max_entries_per_slice, slice_entries[0])
        if "groups" in prev_phases and "tasks" not in report.phases_completed:
            total_audit_entries += slice_entries[0]
            tasks_scandirs += slice_scandirs[0]
        if "projections" in prev_phases and "final_verification" in report.phases_completed:
            final_ver_scandirs = slice_scandirs[0]
        if not report.incomplete:
            break
        cursor = report.next_cursor

    assert report is not None and not report.incomplete
    assert total_audit_entries == 102  # 100 task dirs + '.' + '..'
    assert max_entries_per_slice <= 8
    assert total_bytes_consumed == total_page_bytes > 0
    assert tasks_scandirs == 0
    assert final_ver_scandirs <= 2  # only CAS cell reads for dep_graph/outbox; verify_dirs uses O(1) fstat


def test_r3_p1_audit_cursor_bounded_on_long_chain_and_many_dirty_scopes(tmp_path: Path) -> None:
    store, ctx, _obl_store = _make_store(tmp_path)
    t_a, t_b = _task_id(801), _task_id(802)
    _put_task(store, t_a, phase="queued", queue_rank=1)
    _put_task(store, t_b, phase="queued", queue_rank=2)
    store.repair_rank_authority(actor=_CLI, observed_ranks=(1, 2))
    store.edit_dependencies(
        project.DependencyEditRequest(task_id=t_b, depends_on_task_ids=(t_a,)), actor=_CLI, updated_at=_T0
    )
    # Build a synthetic 80-page dependency edge chain for shard of t_a.
    dep_g = store.reader.read_dependency_graph(ensure_durable=True)
    shard_hex, _orig_ref = next(iter(dep_g.edge_shards.items()))
    pages_dir = store.layout.dependency_pages_dir
    budget_pg = storage.PageBudget(max_items=64, max_bytes=16 * 1024)
    prev_ref: dict[str, str] | None = None
    for idx in range(80):
        name = f"s{shard_hex}.chain.{idx:04d}.json"
        env = {
            "schema_version": 1,
            "prev_page": prev_ref,
            "items": [{"prereq_task_id": t_a.value, "dependent_task_id": t_b.value}],
        }
        rcpt = storage.write_immutable_page(pages_dir / name, env, budget=budget_pg)
        prev_ref = {"ref": f"pages/{name}", "digest": rcpt.sha256}
    assert prev_ref is not None
    new_shards = dict(dep_g.edge_shards)
    new_shards[shard_hex] = project.DependencyEdgeShardRef(prev_ref["ref"], kernel.Digest(prev_ref["digest"]), 80, 80)
    cell = storage.VersionedCasCell(
        store.layout.dependency_graph_dir,
        storage.StagingArea(store.layout.tmp_dir, "test", "dep-chain"),
        max_bytes=project.DEPENDENCY_GRAPH_MAX_BYTES,
        lock_key=store.locks.dependency_graph_key(),
    )
    new_g = project.DependencyGraphSnapshot(
        dep_g.graph_rev + 1,
        dep_g.cell_incarnation,
        dep_g.latest_tx_ref,
        dep_g.unmaterialized_tx_refs,
        new_shards,
        _T0_STR,
    )
    with (
        store.locks.shared(store.locks.schema_key(), create=False),
        store.locks.exclusive(store.locks.dependency_graph_key()),
    ):
        res = cell.cas_publish(
            dep_g.graph_rev,
            new_g.to_payload(),
            tx_id="tx-dep-chain-80",
            commit_nonce="3" * 32,
            causal_chain_verifier=lambda h, _t, n: cell.verify_hash_chain_membership(h, dep_g.graph_rev + 1, n),
            expected_incarnation=dep_g.cell_incarnation.value,
        )
    assert isinstance(res, storage.Won)

    # Also seed 80 ready owner dirs to overflow _MAX_DIRTY=64.
    for idx in range(80):
        (store.layout.ready_indexes_dir / "owners" / f"machine.m{idx:02d}").mkdir(parents=True, exist_ok=True)

    coord = runner.FullAuditCoordinator()
    cursor: str | None = None
    max_cursor_bytes = 0
    max_rec_len = 0
    report: runner.AuditReport | None = None
    for _ in range(320):
        report = coord.advance(ctx, _budget(items=1, ops=16), actor=_CLI, cursor=cursor)
        if not report.incomplete:
            break
        assert report.next_cursor is not None
        raw = report.next_cursor.encode("utf-8")
        max_cursor_bytes = max(max_cursor_bytes, len(raw))
        assert len(raw) < runner.AUDIT_CURSOR_MAX_BYTES
        parsed = storage.decode_strict_json_object(raw, max_bytes=runner.AUDIT_CURSOR_MAX_BYTES)
        rec = parsed["inner_meta"].get("rec")
        if isinstance(rec, list):
            max_rec_len = max(max_rec_len, len(rec))
        cursor = report.next_cursor

    assert report is not None and not report.incomplete
    assert max_cursor_bytes < runner.AUDIT_CURSOR_MAX_BYTES
    assert max_rec_len <= 16
    assert len(report.coverage.dirty_scope_ids) <= 64
    assert report.coverage.overflow_count > 0
    assert report.coverage.full_rescan_required is True
    assert report.healthy is False


def test_r3_p1_dependency_graph_read_failure_after_header_terminates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, ctx, _obl_store = _make_store(tmp_path)
    t_a, t_b = _task_id(811), _task_id(812)
    _put_task(store, t_a, phase="queued", queue_rank=1)
    _put_task(store, t_b, phase="queued", queue_rank=2)
    store.repair_rank_authority(actor=_CLI, observed_ranks=(1, 2))
    store.edit_dependencies(
        project.DependencyEditRequest(task_id=t_b, depends_on_task_ids=(t_a,)), actor=_CLI, updated_at=_T0
    )
    _rebuild_all_projections(store)

    orig_read_dg = ctx.reader.read_dependency_graph
    calls = [0]

    def _flaky_dg(**kwargs: Any):
        calls[0] += 1
        if calls[0] == 1:
            return orig_read_dg(**kwargs)
        raise OSError("simulated stale dependency graph")

    monkeypatch.setattr(ctx.reader, "read_dependency_graph", _flaky_dg)
    coord = runner.FullAuditCoordinator()
    cursor: str | None = None
    rep_coord: runner.AuditReport | None = None
    for _ in range(160):
        rep_coord = coord.advance(ctx, _budget(items=1, ops=16), actor=_CLI, cursor=cursor)
        if not rep_coord.incomplete:
            break
        cursor = rep_coord.next_cursor
    assert rep_coord is not None and not rep_coord.incomplete
    assert rep_coord.healthy is False
    assert any(f.code == "dependency_graph_corrupt" for f in rep_coord.findings)

    calls[0] = 0
    rep_ro = runner.ProjectAuditEngine().verify_shared_integrity(ctx)
    assert rep_ro.healthy is False
    assert rep_ro.coverage.state is cov.CoverageState.UNVERIFIED
    assert any(f.code == "dependency_graph_corrupt" for f in rep_ro.findings)


@pytest.mark.parametrize("mode", ["outbox", "dep_graph", "owner_dir"])
def test_r3_p1_snapshot_pinning_detects_dep_outbox_and_owner_changes(tmp_path: Path, mode: str) -> None:
    store, ctx, obl_store = _make_store(tmp_path)
    t_a, t_b, t_c = _task_id(821), _task_id(822), _task_id(823)
    for t in (t_a, t_b, t_c):
        _put_task(store, t, phase="queued", queue_rank=1)
    store.repair_rank_authority(actor=_CLI, observed_ranks=(1,))
    store.edit_dependencies(
        project.DependencyEditRequest(task_id=t_b, depends_on_task_ids=(t_a,)), actor=_CLI, updated_at=_T0
    )
    enq = obl_store.enqueue_obligation(
        obligation_id=kernel.OperationId("obl-pin-1"),
        obligation_kind="closed_gc",
        target_id="gc-pin-1",
        tx_id=kernel.TxId("tx-enq-pin-1"),
        actor=_CLI,
        phase="unreferenced_blobs",
        due_at=_T0_STR,
        created_at=_T0_STR,
    )
    assert enq.record is not None
    _rebuild_all_projections(store)

    coord = runner.FullAuditCoordinator()
    cursor: str | None = None
    mutated = False
    report: runner.AuditReport | None = None
    for _ in range(200):
        report = coord.advance(ctx, _budget(items=1, ops=16), actor=_CLI, cursor=cursor)
        if not report.incomplete:
            break
        assert report.next_cursor is not None
        parsed = storage.decode_strict_json_object(
            report.next_cursor.encode("utf-8"), max_bytes=runner.AUDIT_CURSOR_MAX_BYTES
        )
        if not mutated:
            if mode == "outbox" and parsed["ob_dig"] is not None:
                # Same active_slot_count=1 and page_count=1, different outbox rev/digest.
                store.commit_obligation_step(
                    project.CommitObligationStepRequest(
                        expected_key=enq.record.key,
                        tx_id=kernel.TxId("tx-pin-ob-bump"),
                        next_state="PENDING",
                        next_phase="orphan_task_artifacts",
                        next_cursor={},
                        next_due_at=_T0_STR,
                        idle_blocking=True,
                        updated_at=_T0,
                    ),
                    actor=_CLI,
                )
                mutated = True
            elif mode == "dep_graph" and parsed["dep_dig"] is not None:
                store.edit_dependencies(
                    project.DependencyEditRequest(task_id=t_b, depends_on_task_ids=(t_c,)), actor=_CLI, updated_at=_T0
                )
                mutated = True
            elif mode == "owner_dir" and "indexes/ready/owners" in parsed["dir_stamps"]:
                (store.layout.ready_indexes_dir / "owners" / "machine.gpu-99").mkdir(parents=True, exist_ok=True)
                mutated = True
        cursor = report.next_cursor

    assert mutated is True
    assert report is not None and not report.incomplete
    assert report.healthy is False
    expected_code = "directory_changed_during_audit" if mode == "owner_dir" else "snapshot_changed_during_audit"
    assert any(f.code == expected_code for f in report.findings)


@pytest.mark.parametrize("kind", ["symlink", "directory", "permission_error"])
def test_r3_p1_invalid_mandatory_lock_files_do_not_abort_audit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    store, ctx, _obl_store = _make_store(tmp_path)
    _rebuild_all_projections(store)
    lp = store.layout.obligations_lock_file
    if kind == "symlink":
        os.unlink(lp)
        os.symlink(tmp_path / "dangling-target", lp)
    elif kind == "directory":
        os.unlink(lp)
        lp.mkdir()
    else:
        orig_probe = storage.probe_lock_held

        # Root ignores chmod 000 on Linux, so raise PermissionError directly to exercise the OSError path.
        def _deny(path: Path):
            if Path(path) == lp:
                raise PermissionError(13, "Permission denied", str(lp))
            return orig_probe(path)

        monkeypatch.setattr(storage, "probe_lock_held", _deny)

    with storage.read_only_guard(f"test_r3_invalid_lock_{kind}"):
        report = runner.ProjectAuditEngine().verify_shared_integrity(ctx)

    assert report.healthy is False
    assert report.coverage.state is cov.CoverageState.UNVERIFIED
    assert any(f.code == "lock_file_invalid" and f.target_id == lp.name for f in report.findings)


@pytest.mark.parametrize("size", [32, 33, 2048, 2049])
def test_n06_fresh_coordinator_cold_resume_is_o1_and_converges(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    size: int,
) -> None:
    store, ctx, _obl_store = _make_store(tmp_path)
    _rebuild_all_projections(store)
    tasks_dir = store.layout.tasks_dir
    for idx in range(size):
        (tasks_dir / f"bad-cold-{idx:04d}").mkdir()

    orig_scan = storage.scan_directory_resumable_page
    max_entries_per_call = [0]
    task_entries_total = [0]
    total_page_bytes = [0]
    tasks_stat = os.stat(tasks_dir)

    def _spy_scan(directory: Path, **kwargs: Any) -> storage.ResumableDirectoryPage:
        page = orig_scan(directory, **kwargs)
        max_entries_per_call[0] = max(max_entries_per_call[0], page.entries_visited)
        total_page_bytes[0] += page.bytes_read
        st = os.stat(directory)
        if (st.st_dev, st.st_ino) == (tasks_stat.st_dev, tasks_stat.st_ino):
            task_entries_total[0] += page.entries_visited
        return page

    monkeypatch.setattr(storage, "scan_directory_resumable_page", _spy_scan)

    # Fresh coordinator per slice with bounded I/O budget (items=64 for large dirs, items=1 for boundary dirs).
    items_per_slice = 1 if size <= 33 else 64
    cursor: str | None = None
    total_bytes = 0
    rep: runner.AuditReport | None = None
    max_steps = size + 400 if items_per_slice == 1 else (size // 8) + 400
    for _ in range(max_steps):
        b = _budget(items=items_per_slice, ops=max(32, items_per_slice * 4))
        rep = runner.FullAuditCoordinator().advance(ctx, b, actor=_CLI, cursor=cursor)
        total_bytes += b.snapshot().bytes_consumed
        if not rep.incomplete:
            break
        cursor = rep.next_cursor

    assert rep is not None and not rep.incomplete
    assert rep.healthy is True
    assert rep.coverage.state is cov.CoverageState.VERIFIED
    assert max_entries_per_call[0] <= 8
    assert task_entries_total[0] == size + 2  # O(N) total across entire cold-resume loop (N dirs + '.' + '..')
    assert total_bytes == total_page_bytes[0] > 0


def test_n06_junk_regular_files_empty_intermediate_pages_converge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, ctx, _obl_store = _make_store(tmp_path)
    _rebuild_all_projections(store)
    tasks_dir = store.layout.tasks_dir
    for idx in range(500):
        (tasks_dir / f"junk-{idx:04d}.tmp").write_text("x", encoding="utf-8")
    target_tid = _task_id(777)
    _put_task(store, target_tid, queue_rank=1)
    store.repair_rank_authority(actor=_CLI, observed_ranks=(1,))

    seen_tasks: list[str] = []
    orig_read_task = ctx.reader.read_task

    def _spy_read_task(tid: kernel.TaskId, **kwargs: Any) -> Any:
        seen_tasks.append(tid.value)
        return orig_read_task(tid, **kwargs)

    monkeypatch.setattr(ctx.reader, "read_task", _spy_read_task)

    cursor: str | None = None
    rep: runner.AuditReport | None = None
    for _ in range(250):
        rep = runner.FullAuditCoordinator().advance(ctx, _budget(items=4, ops=64), actor=_CLI, cursor=cursor)
        if not rep.incomplete:
            break
        cursor = rep.next_cursor
    assert rep is not None and not rep.incomplete
    assert rep.healthy is True
    assert rep.coverage.state is cov.CoverageState.VERIFIED
    assert target_tid.value in seen_tasks


def test_n06_initially_missing_mandatory_root_fails_unhealthy(tmp_path: Path) -> None:
    store, ctx, _obl_store = _make_store(tmp_path)
    _rebuild_all_projections(store)
    store.layout.tasks_dir.rmdir()

    cursor: str | None = None
    rep: runner.AuditReport | None = None
    for _ in range(200):
        rep = runner.FullAuditCoordinator().advance(ctx, _budget(items=1, ops=16), actor=_CLI, cursor=cursor)
        if not rep.incomplete:
            break
        cursor = rep.next_cursor
    assert rep is not None and not rep.incomplete
    assert rep.healthy is False
    assert rep.coverage.state is cov.CoverageState.UNVERIFIED
    assert any(f.code == "missing_directory" and f.target_id == "tasks" for f in rep.findings)


@pytest.mark.parametrize("fail_kind", ["symlink", "oserror"])
def test_n06_owner_scan_failure_cursor_decodes_on_one_item_cold_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fail_kind: str,
) -> None:
    store, ctx, _obl_store = _make_store(tmp_path)
    _rebuild_all_projections(store)
    owners_dir = store.layout.ready_indexes_dir / "owners"
    scopes_dir = store.layout.scheduling_scopes_dir
    owners_dir.mkdir(parents=True, exist_ok=True)
    scopes_dir.mkdir(parents=True, exist_ok=True)
    orig_scan = storage.scan_directory_resumable_page
    fail_targets = {owners_dir.resolve(), scopes_dir.resolve()}

    def _spy_scan(directory: Path, **kwargs: Any) -> storage.ResumableDirectoryPage:
        if directory.resolve() in fail_targets:
            if fail_kind == "symlink":
                raise storage.SymlinkRejectedError(f"injected symlink in {directory}")
            raise OSError(5, "injected I/O error", str(directory))
        return orig_scan(directory, **kwargs)

    monkeypatch.setattr(storage, "scan_directory_resumable_page", _spy_scan)

    cursor: str | None = None
    rep: runner.AuditReport | None = None
    for _ in range(250):
        rep = runner.FullAuditCoordinator().advance(ctx, _budget(items=1, ops=16), actor=_CLI, cursor=cursor)
        if not rep.incomplete:
            break
        cursor = rep.next_cursor
    assert rep is not None and not rep.incomplete
    assert rep.healthy is False
    want_code = "symlink_rejected" if fail_kind == "symlink" else "directory_unreadable"
    assert any(f.code == want_code for f in rep.findings)


def test_n06_admin_audit_repair_converges_with_max_work_items_one_and_64(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.app.commands.admin_ops import audit_repair_project

    store, _ctx, _obl_store = _make_store(tmp_path)
    _rebuild_all_projections(store)
    for idx in range(35):
        (store.layout.tasks_dir / f"bad-cli-{idx:03d}").mkdir()

    for max_items in (1, 64):
        result: dict[str, Any] | None = None
        for _ in range(300):
            result = audit_repair_project(
                store.layout.shared_root,
                machine_name=_CLI.machine_name,
                max_work_items=max_items,
                repair_projections=False,
                actor=_CLI,
            )
            if result["complete"]:
                break
        assert result is not None and result["complete"] is True
        assert result["healthy"] is True


def test_n05_compact_obs_scope_uses_parent_sub_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, ctx, _obl_store = _make_store(tmp_path)
    _rebuild_all_projections(store)
    seen_budgets: list[kernel.WorkBudget] = []
    orig_compact = store.compact_authority_cell

    def _spy_compact(kind: str, key: str, *, budget: kernel.WorkBudget, **kwargs: Any) -> Any:
        seen_budgets.append(budget)
        return orig_compact(kind, key, budget=budget, **kwargs)

    # Make obs:00 fence exceed CAS_NO_REUSE_DEPTH_THRESHOLD so _compact_obs_scope triggers.
    orig_read_fence = ctx.reader.read_scope_fence

    def _spy_read_fence(scope_key: kernel.ScopeKey, **kwargs: Any) -> Any:
        from dataclasses import replace

        real = orig_read_fence(scope_key, **kwargs)
        if scope_key.value == "obs:00" and real is not None:
            return replace(
                real,
                rev=kernel.Revision(kernel.ProtocolBounds.CAS_NO_REUSE_DEPTH_THRESHOLD + 10),
                covered_rev=kernel.ProtocolBounds.CAS_NO_REUSE_DEPTH_THRESHOLD + 10,
            )
        return real

    monkeypatch.setattr(store, "compact_authority_cell", _spy_compact)
    monkeypatch.setattr(ctx.reader, "read_scope_fence", _spy_read_fence)

    parent_budget = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=64,
            operations_limit=128,
            bytes_limit=512 * 1024,
            soft_deadline_ms=1_500,
        ),
        clock_ns=lambda: 0,
    )
    runner.FullAuditCoordinator().advance(
        ctx,
        parent_budget,
        actor=_CLI,
        repair_projections=True,
    )
    assert seen_budgets, "Expected compact_authority_cell to be invoked for obs:00"
    child = seen_budgets[0]
    assert child._parent is parent_budget
    assert child._policy.operations_limit <= parent_budget._policy.operations_limit
    assert child._policy.bytes_limit <= parent_budget._policy.bytes_limit
    assert child._policy.soft_deadline_ms <= parent_budget._policy.soft_deadline_ms

    # Behavioral exhaustion: a child sub_budget cannot reserve beyond parent's remaining ops, bytes, or deadline.
    tight_parent = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=2,
            operations_limit=1,
            bytes_limit=1024,
            soft_deadline_ms=100,
            initial_batch_size=1,
        ),
        clock_ns=lambda: 0,
    )
    tight_child = tight_parent.sub_budget(operations_limit=512, bytes_limit=4 * 1024 * 1024)
    held = tight_parent.reserve(max_operations=1, allow_first_overrun=False)
    assert held is not None
    try:
        assert tight_child.reserve(max_operations=1, allow_first_overrun=False) is None
        assert tight_parent.snapshot().operations_consumed == 0
    finally:
        held.release()

    byte_parent = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=2,
            operations_limit=16,
            bytes_limit=100,
            soft_deadline_ms=100,
            initial_batch_size=1,
        ),
        clock_ns=lambda: 0,
    )
    byte_child = byte_parent.sub_budget(operations_limit=16, bytes_limit=4 * 1024 * 1024)
    held_b = byte_parent.reserve(max_operations=1, max_bytes=80, allow_first_overrun=False)
    assert held_b is not None
    try:
        assert byte_child.reserve(max_operations=1, max_bytes=32, allow_first_overrun=False) is None
        assert byte_parent.snapshot().bytes_consumed == 0
    finally:
        held_b.release()

    ticks = [0, 500_000_000]  # 0ns start, 500ms > 100ms soft deadline
    tpos = [0]

    def _exp_clk() -> int:
        val = ticks[min(tpos[0], len(ticks) - 1)]
        tpos[0] += 1
        return val

    dl_parent = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=2,
            operations_limit=16,
            bytes_limit=1024,
            soft_deadline_ms=100,
            initial_batch_size=1,
        ),
        clock_ns=_exp_clk,
    )
    dl_child = dl_parent.sub_budget(operations_limit=16, bytes_limit=1024, soft_deadline_ms=2_000)
    assert dl_child.reserve(max_operations=1, allow_first_overrun=False) is None
    assert dl_child.snapshot().exhaustion_reason is kernel.ExhaustionReason.DEADLINE


def test_r4_p1_retry_intervention_never_certifies_clean_same_pass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, ctx, obl_store = _make_store(tmp_path)
    _rebuild_all_projections(store)
    enq = obl_store.enqueue_obligation(
        obligation_id=kernel.OperationId("obl-r4-int"),
        obligation_kind="closed_gc",
        target_id="gc-r4-int",
        tx_id=kernel.TxId("tx-enq-r4-int"),
        actor=_CLI,
        phase="unreferenced_blobs",
        due_at=_T0_STR,
        created_at=_T0_STR,
    )
    assert enq.record is not None
    store.commit_obligation_step(
        project.CommitObligationStepRequest(
            expected_key=enq.record.key,
            tx_id=kernel.TxId("tx-retire-r4-int"),
            next_state="INTERVENTION",
            next_phase="halted",
            next_cursor={},
            next_due_at=_T0_STR,
            idle_blocking=True,
            retirement_proof={"reason": "injected"},
            updated_at=_T0,
        ),
        actor=_CLI,
    )

    orig_retry = runner.audit._retry_int

    def _retry_plus_concurrent_enqueue(*args: Any, **kwargs: Any) -> None:
        orig_retry(*args, **kwargs)
        obl_store.enqueue_obligation(
            obligation_id=kernel.OperationId("obl-r4-unrelated"),
            obligation_kind="closed_gc",
            target_id="gc-r4-unrelated",
            tx_id=kernel.TxId("tx-enq-r4-unrelated"),
            actor=_CLI,
            phase="unreferenced_blobs",
            due_at=_T0_STR,
            created_at=_T0_STR,
        )

    monkeypatch.setattr(runner.audit, "_retry_int", _retry_plus_concurrent_enqueue)
    rep = runner.FullAuditCoordinator().advance(ctx, _budget(items=128, ops=256), actor=_CLI, retry_intervention=True)
    assert not rep.incomplete
    assert rep.phases_completed == runner.FULL_AUDIT_PHASE_ORDER
    assert any(f.code == "intervention_retried" for f in rep.findings)
    assert rep.healthy is False
    assert rep.coverage.state is cov.CoverageState.INCOMPLETE


@pytest.mark.parametrize(
    "tamper",
    [
        "skip_all",
        "reordered",
        "terminal_pending",
        "legacy_skip",
        "cookie_without_more",
        "more_true_without_cookie",
        "more_non_bool",
        "bad_dir_stamp_shape",
        "bool_in_dir_stamp",
        "cookie_out_of_range",
        "tasks_more_false",
        "proj_dep_bypass",
        "bad_digest",
    ],
)
def test_r4_p1_cursor_decode_rejects_inconsistent_state_and_finalize_checks_phases(
    tmp_path: Path,
    tamper: str,
) -> None:
    _store, ctx, _obl_store = _make_store(tmp_path)
    coord = runner.FullAuditCoordinator()
    early = coord.advance(ctx, _budget(items=1, ops=16), actor=_CLI)
    assert early.next_cursor is not None
    payload = dict(
        storage.decode_strict_json_object(early.next_cursor.encode("utf-8"), max_bytes=runner.AUDIT_CURSOR_MAX_BYTES)
    )
    if tamper == "skip_all":
        payload["phase_index"] = 11
        payload["completed_phases"] = []
    elif tamper == "reordered":
        payload["phase_index"] = 2
        payload["completed_phases"] = ["submissions", "format_identity"]
    elif tamper == "terminal_pending":
        payload["phase_index"] = 11
        payload["completed_phases"] = list(runner.FULL_AUDIT_PHASE_ORDER)
        payload["pending_keys"] = ["leftover"]
    elif tamper == "legacy_skip":
        payload["phase_index"] = 4
        payload["completed_phases"] = list(runner.FULL_AUDIT_PHASE_ORDER[:4])
        payload["inner_meta"] = {"skip": 1}
    elif tamper == "cookie_without_more":
        payload["phase_index"] = 4
        payload["completed_phases"] = list(runner.FULL_AUDIT_PHASE_ORDER[:4])
        payload["dir_stamps"] = {"tasks": [1, 2, 3]}
        payload["inner_meta"] = {"cookie": 42, "more": False}
    elif tamper == "more_true_without_cookie":
        payload["phase_index"] = 4
        payload["completed_phases"] = list(runner.FULL_AUDIT_PHASE_ORDER[:4])
        payload["dir_stamps"] = {"tasks": [1, 2, 3]}
        payload["inner_meta"] = {"more": True}
    elif tamper == "more_non_bool":
        payload["phase_index"] = 4
        payload["completed_phases"] = list(runner.FULL_AUDIT_PHASE_ORDER[:4])
        payload["dir_stamps"] = {"tasks": [1, 2, 3]}
        payload["inner_meta"] = {"more": 1, "cookie": 42}
    elif tamper == "bad_dir_stamp_shape":
        payload["phase_index"] = 4
        payload["completed_phases"] = list(runner.FULL_AUDIT_PHASE_ORDER[:4])
        payload["dir_stamps"] = {"tasks": [1, 2]}
    elif tamper == "bool_in_dir_stamp":
        payload["phase_index"] = 4
        payload["completed_phases"] = list(runner.FULL_AUDIT_PHASE_ORDER[:4])
        payload["dir_stamps"] = {"tasks": [True, 2, 3]}
    elif tamper == "cookie_out_of_range":
        payload["phase_index"] = 4
        payload["completed_phases"] = list(runner.FULL_AUDIT_PHASE_ORDER[:4])
        payload["dir_stamps"] = {"tasks": [1, 2, 3]}
        payload["inner_meta"] = {"cookie": 1 << 63, "more": True}
    elif tamper == "tasks_more_false":
        payload["phase_index"] = runner.FULL_AUDIT_PHASE_ORDER.index("tasks")
        payload["completed_phases"] = list(runner.FULL_AUDIT_PHASE_ORDER[: payload["phase_index"]])
        payload["pending_keys"] = []
        payload["inner_meta"] = {"more": False}
    elif tamper == "proj_dep_bypass":
        payload["phase_index"] = runner.FULL_AUDIT_PHASE_ORDER.index("projections")
        payload["completed_phases"] = list(runner.FULL_AUDIT_PHASE_ORDER[: payload["phase_index"]])
        payload["inner_key"] = "dep"
        payload["inner_meta"] = {"idx": project.DEPENDENCY_SHARD_COUNT}
    else:
        # Modify payload while keeping the stale cursor_digest.
        payload["dir_changed"] = True
    if tamper != "bad_digest":
        body = {k: v for k, v in payload.items() if k != "cursor_digest"}
        payload["cursor_digest"] = storage.canonical_json_digest(body)

    tampered = storage.canonical_json_bytes(payload).decode("utf-8")
    expected_exc = kernel.ConflictError if tamper == "bad_digest" else kernel.ValidationError
    with pytest.raises(expected_exc) as exc_info:
        coord.advance(ctx, _budget(), actor=_CLI, cursor=tampered)
    want_code = (
        "audit_cursor_digest_mismatch"
        if tamper == "bad_digest"
        else ("int_out_of_range" if tamper == "cookie_out_of_range" else "invalid_audit_cursor")
    )
    assert exc_info.value.code == want_code

    # Direct _finalize guard: incomplete completed_phases can never yield healthy=True or VERIFIED.
    st = runner.audit._AuditState.new(_PROJECT_ID.value, "audit-fin-guard", _T0_STR)
    rep = runner.audit._finalize(_PROJECT_ID, st, incomplete=False)
    assert rep.healthy is False
    assert rep.coverage.state is cov.CoverageState.INCOMPLETE


def test_r6_p1_genuine_intermediate_cursors_reject_cleared_pending_work(tmp_path: Path) -> None:
    store, ctx, _ = _make_store(tmp_path)
    _put_task(store, _task_id(1), queue_rank=10)
    _put_task(store, _task_id(2), queue_rank=20)
    store.repair_rank_authority(actor=_CLI, observed_ranks=(10, 20))
    _rebuild_all_projections(store)

    # 1) Genuine format_identity intermediate cursor (last_key="", non-empty pending_keys) with cleared pending_keys.
    coord1 = runner.FullAuditCoordinator()
    rep_fmt = coord1.advance(ctx, _budget(items=1, ops=16), actor=_CLI)
    assert rep_fmt.incomplete and rep_fmt.next_cursor is not None
    fmt_obj = dict(storage.decode_strict_json_object(rep_fmt.next_cursor.encode("utf-8"), max_bytes=65_536))
    assert fmt_obj["phase_index"] == 0 and fmt_obj["last_key"] == "" and fmt_obj["pending_keys"]
    fmt_obj["pending_keys"] = []
    fmt_body = {k: v for k, v in fmt_obj.items() if k != "cursor_digest"}
    fmt_obj["cursor_digest"] = storage.canonical_json_digest(fmt_body)
    fmt_tampered = storage.canonical_json_bytes(fmt_obj).decode("utf-8")
    with pytest.raises(kernel.ValidationError) as exc_fmt:
        runner.FullAuditCoordinator().advance(ctx, _budget(), actor=_CLI, cursor=fmt_tampered)
    assert exc_fmt.value.code == "invalid_audit_cursor"

    # 2) Genuine tasks intermediate cursor (stamped dir, more=False, non-empty pending_keys) with cleared pending_keys.
    coord2 = runner.FullAuditCoordinator()
    cur: str | None = None
    tasks_obj: dict[str, Any] | None = None
    for _ in range(100):
        rep = coord2.advance(ctx, _budget(items=1, ops=16), actor=_CLI, cursor=cur)
        assert rep.incomplete and rep.next_cursor is not None
        cur = rep.next_cursor
        cand = dict(storage.decode_strict_json_object(cur.encode("utf-8"), max_bytes=65_536))
        if cand["phase_index"] == runner.FULL_AUDIT_PHASE_ORDER.index("tasks") and cand["pending_keys"]:
            tasks_obj = cand
            break
    assert tasks_obj is not None
    assert "tasks" in tasks_obj["dir_stamps"]
    assert tasks_obj["inner_meta"].get("more") is False
    tasks_obj["pending_keys"] = []
    tasks_body = {k: v for k, v in tasks_obj.items() if k != "cursor_digest"}
    tasks_obj["cursor_digest"] = storage.canonical_json_digest(tasks_body)
    tasks_tampered = storage.canonical_json_bytes(tasks_obj).decode("utf-8")
    with pytest.raises(kernel.ValidationError) as exc_tasks:
        runner.FullAuditCoordinator().advance(ctx, _budget(), actor=_CLI, cursor=tasks_tampered)
    assert exc_tasks.value.code == "invalid_audit_cursor"


def test_r4_p2_chain_step_uses_declared_page_count_without_4096_cap() -> None:
    meta: dict[str, Any] = {}
    for i in range(5000):
        runner.audit._chain_step(meta, f"pages/p{i:05d}.json", "corrupt_dependency_edge_page", 5000)
    assert meta["steps"] == 5000
    assert len(meta["rec"]) == 16

    with pytest.raises(kernel.FailClosedError) as exc_over:
        runner.audit._chain_step(meta, "pages/p05000.json", "corrupt_dependency_edge_page", 5000)
    assert exc_over.value.code == "corrupt_dependency_edge_page"

    with pytest.raises(kernel.FailClosedError) as exc_cycle:
        runner.audit._chain_step(meta, "pages/p04999.json", "corrupt_dependency_edge_page", 6000)
    assert exc_cycle.value.code == "corrupt_dependency_edge_page"


def test_r4_p2_dir_entry_is_dir_oserror_does_not_abort_or_leak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, ctx, _obl_store = _make_store(tmp_path)
    _rebuild_all_projections(store)
    _put_task(store, _task_id(901), queue_rank=1)
    orig_scan = storage.scan_directory_resumable_page
    tasks_stat = os.stat(store.layout.tasks_dir)

    def _spy_scan(directory: Path, **kwargs: Any) -> storage.ResumableDirectoryPage:
        st = os.stat(directory)
        if (st.st_dev, st.st_ino) == (tasks_stat.st_dev, tasks_stat.st_ino):
            raise PermissionError(13, "denied", str(directory))
        return orig_scan(directory, **kwargs)

    monkeypatch.setattr(storage, "scan_directory_resumable_page", _spy_scan)
    rep_ro = runner.ProjectAuditEngine().verify_shared_integrity(ctx)
    assert rep_ro.healthy is False
    assert rep_ro.coverage.state is cov.CoverageState.UNVERIFIED
    assert any(f.code == "directory_unreadable" for f in rep_ro.findings)

    coord = runner.FullAuditCoordinator()
    cursor: str | None = None
    rep_c: runner.AuditReport | None = None
    for _ in range(160):
        rep_c = coord.advance(ctx, _budget(items=1, ops=16), actor=_CLI, cursor=cursor)
        if not rep_c.incomplete:
            break
        cursor = rep_c.next_cursor
    assert rep_c is not None and not rep_c.incomplete
    assert rep_c.healthy is False
    assert rep_c.coverage.state is cov.CoverageState.UNVERIFIED
    assert any(f.code == "directory_unreadable" for f in rep_c.findings)


def test_r5_p1_interrupted_reseek_charges_visited_entries_and_deadline_preserves_cursor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, ctx, _obl_store = _make_store(tmp_path)
    _rebuild_all_projections(store)
    for idx in range(120):
        (store.layout.tasks_dir / f"bad-r5-{idx:03d}").mkdir(parents=True)

    # Advance a fresh coordinator with items=1 so it pauses mid-tasks with a non-null cookie and empty pending_keys.
    cursor: str | None = None
    tasks_idx = runner.FULL_AUDIT_PHASE_ORDER.index("tasks")
    saved_cookie: int | None = None
    for _ in range(300):
        rep = runner.FullAuditCoordinator().advance(ctx, _budget(items=1, ops=16), actor=_CLI, cursor=cursor)
        assert rep.incomplete and rep.next_cursor is not None
        parsed = storage.decode_strict_json_object(
            rep.next_cursor.encode("utf-8"), max_bytes=runner.AUDIT_CURSOR_MAX_BYTES
        )
        cursor = rep.next_cursor
        if parsed["phase_index"] == tasks_idx and "cookie" in parsed["inner_meta"] and not parsed["pending_keys"]:
            saved_cookie = parsed["inner_meta"]["cookie"]
            break
    else:
        raise AssertionError("Did not reach tasks mid-scan with cookie and empty pending_keys")

    # (a) Temporary deadline expiration preserves cookie cursor cleanly.
    ticks = [0, 1_000_000_000]  # start=0ns, next check=1s > 50ms soft deadline
    pos = [0]

    def _expired_clock() -> int:
        val = ticks[min(pos[0], len(ticks) - 1)]
        pos[0] += 1
        return val

    expired_bud = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(items_limit=4, operations_limit=16, soft_deadline_ms=50, initial_batch_size=1),
        clock_ns=_expired_clock,
    )
    rep_exp = runner.FullAuditCoordinator().advance(ctx, expired_bud, actor=_CLI, cursor=cursor)
    assert rep_exp.incomplete is True and rep_exp.next_cursor is not None
    parsed_exp = storage.decode_strict_json_object(
        rep_exp.next_cursor.encode("utf-8"), max_bytes=runner.AUDIT_CURSOR_MAX_BYTES
    )
    assert parsed_exp["dir_changed"] is False
    assert parsed_exp["inner_meta"]["cookie"] == saved_cookie

    # (b) Directory mutation mid-audit (stamp_changed) fails closed as INCOMPLETE (never falsely healthy).
    (store.layout.tasks_dir / "mutated-mid-audit").mkdir()
    mut_cur = rep_exp.next_cursor
    rep_mut: runner.AuditReport | None = None
    for _ in range(100):
        rep_mut = runner.FullAuditCoordinator().advance(ctx, _budget(items=4, ops=16), actor=_CLI, cursor=mut_cur)
        if not rep_mut.incomplete:
            break
        mut_cur = rep_mut.next_cursor
    assert rep_mut is not None and not rep_mut.incomplete
    assert rep_mut.healthy is False
    assert rep_mut.coverage.state is cov.CoverageState.INCOMPLETE
    assert any(f.code == "directory_changed_during_audit" for f in rep_mut.findings)

    # (c) Fresh audit after directory stabilizes converges cleanly to VERIFIED.
    fresh_cur: str | None = None
    rep_ok: runner.AuditReport | None = None
    for _ in range(200):
        rep_ok = runner.FullAuditCoordinator().advance(ctx, _budget(items=4, ops=16), actor=_CLI, cursor=fresh_cur)
        if not rep_ok.incomplete:
            break
        fresh_cur = rep_ok.next_cursor
    assert rep_ok is not None and not rep_ok.incomplete
    assert rep_ok.healthy is True
    assert rep_ok.coverage.state is cov.CoverageState.VERIFIED
