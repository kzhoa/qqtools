"""Integration tests for ``qexp_v2.project.dependency_graph``."""

from __future__ import annotations

import shutil
import threading
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.kernel import (
    CapabilityDeniedError,
    ConflictError,
    Digest,
    Epoch,
    ExpectedRevision,
    FailClosedError,
    GroupName,
    Incarnation,
    Lane,
    MachineName,
    OperationId,
    PlacementMode,
    PrincipalKind,
    ProjectId,
    Revision,
    RuntimeId,
    ScopeKey,
    TaskId,
    TaskPlacement,
    TxId,
    TxSubjectKind,
    ValidationError,
    VerifiedActor,
)
from qqtools.plugins.qexp.project.blobs import ProjectBlobStore
from qqtools.plugins.qexp.project.dependency_graph import (
    MAX_UNMATERIALIZED_TX_REFS,
    DependencyCycleError,
    DependencyEdgeEntry,
    DependencyEdgeShardRef,
    DependencyEditRequest,
    DependencyGraphStore,
    SharedDependencyGraphLockRank,
    _merge_chunked_edges,
    would_create_cycle,
)
from qqtools.plugins.qexp.project.events import DependencyGraphUpdatedEvent, DomainEvent, TaskUpsertedEvent
from qqtools.plugins.qexp.project.format import initialize_shared_root
from qqtools.plugins.qexp.project.layout import (
    DEPENDENCY_GRAPH_MAX_BYTES,
    DEPENDENCY_PAGE_MAX_BYTES,
    DEPENDENCY_TX_MAX_BYTES,
    ProjectLayout,
    dependency_shard_index,
    dependency_shard_scope_key,
    observation_shard_scope_key,
    ready_owner_scope_key,
)
from qqtools.plugins.qexp.project.locks import ProjectLockManager
from qqtools.plugins.qexp.project.scope_fence import ScopeFenceStore
from qqtools.plugins.qexp.project.task_cell import (
    TASK_DEPENDS_ON_MAX_ITEMS,
    TaskActor,
    TaskAggregate,
    TaskCellStore,
    TaskSchedulingState,
    TaskSpecRef,
    TaskTombstone,
)
from qqtools.plugins.qexp.project.tx import ProjectTx
from qqtools.plugins.qexp.storage import DurableStore, Won, canonical_json_digest, read_only_guard

_T0 = datetime(2026, 12, 21, 11, 0, 0, tzinfo=timezone.utc)
_T0_STR = "2026-12-21T11:00:00Z"
_PROJECT_ID = ProjectId("proj-dep-graph")
_MACHINE = MachineName("gpu-01")
_RUNTIME_ID = RuntimeId("a" * 64)
_INC = Incarnation("b" * 32)
_CLI_ACTOR = VerifiedActor.for_principal(PrincipalKind.CLI, machine_name=_MACHINE)
_AGENT_ACTOR = VerifiedActor.for_principal(
    PrincipalKind.LIVE_AGENT,
    machine_name=_MACHINE,
    runtime_id=_RUNTIME_ID,
    executor_epoch=Epoch(1),
    registration_generation=_INC,
)
_RUNNER_ACTOR = VerifiedActor.for_principal(PrincipalKind.RUNNER, machine_name=_MACHINE)


def _ts(offset_seconds: int = 0) -> str:
    return (_T0 + timedelta(seconds=offset_seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _task_id(seed: int) -> TaskId:
    return TaskId.from_entropy(seed.to_bytes(8, "big"))


def _digest(label: str) -> Digest:
    return Digest(canonical_json_digest({"label": label}))


class _RecordingSink:
    def __init__(self, locks: ProjectLockManager) -> None:
        self._locks = locks
        self.events: list[DomainEvent] = []
        self.lock_stack_empty_on_call: list[bool] = []

    def on_committed_events(self, events: tuple[DomainEvent, ...]) -> None:
        self.lock_stack_empty_on_call.append(len(self._locks.held_locks()) == 0)
        self.events.extend(events)


def _setup(
    tmp_path: Path,
) -> tuple[
    ProjectLayout,
    DurableStore,
    ProjectLockManager,
    ScopeFenceStore,
    TaskCellStore,
    ProjectTx,
    _RecordingSink,
    DependencyGraphStore,
]:
    storage = DurableStore()
    root = tmp_path / ".qexp"
    initialize_shared_root(root, storage=storage, project_id=_PROJECT_ID)
    layout = ProjectLayout(root)
    locks = ProjectLockManager(layout)
    scope_fences = ScopeFenceStore(layout, project_id=_PROJECT_ID, storage=storage, locks=locks)
    sink = _RecordingSink(locks)
    project_tx = ProjectTx(
        layout,
        project_id=_PROJECT_ID,
        storage=storage,
        locks=locks,
        scope_fences=scope_fences,
        projection_sink=sink,
        require_class_a_for_multiwriter=False,
    )
    blobs = ProjectBlobStore(layout, storage=storage, locks=locks)
    tasks = TaskCellStore(layout, storage=storage, locks=locks, blob_store=blobs)
    graph = DependencyGraphStore(
        layout,
        project_id=_PROJECT_ID,
        storage_store=storage,
        locks=locks,
        task_store=tasks,
        project_tx=project_tx,
    )
    return layout, storage, locks, scope_fences, tasks, project_tx, sink, graph


def _seed_task(
    tasks: TaskCellStore,
    project_tx: ProjectTx,
    task_id: TaskId,
    *,
    phase: str = "queued",
    group_name: GroupName | None = None,
    depends_on: tuple[TaskId, ...] = (),
    queue_rank: int = 1,
) -> TaskAggregate:
    placement = (
        TaskPlacement(mode=PlacementMode.GROUP, machines=())
        if group_name is not None
        else TaskPlacement(mode=PlacementMode.MACHINES, machines=(_MACHINE,))
    )
    spec_ref = TaskSpecRef(
        lane=Lane.GPU,
        requested_gpus=1,
        requested_cpus=None,
        working_directory="/tmp/work",
        spec_digest=_digest(f"spec-{task_id.value}"),
        inline_spec={"command": ["python", "train.py"]},
    )
    agg = TaskAggregate(
        task_id=task_id,
        name=f"task-{task_id.value[-6:]}",
        created_at=_T0_STR,
        updated_at=_T0_STR,
        phase=phase,  # type: ignore[arg-type]
        phase_changed_at=_T0_STR,
        spec_ref=spec_ref,
        placement=placement,
        scheduling=TaskSchedulingState(queue_rank=queue_rank),
        actor=TaskActor.from_verified(_CLI_ACTOR),
        group_name=group_name,
        depends_on_task_ids=depends_on,
    )
    res = tasks.publish_task_via_tx(
        project_tx,
        task_id,
        expected_rev=ExpectedRevision(Revision(0)),
        tx_id=TxId(f"seed-{task_id.value[-10:]}"),
        build_update=lambda _cur: (agg, lambda: None, ()),
        actor=_CLI_ACTOR,
        updated_at=_T0_STR,
    )
    assert res.outcome == "won" and res.task is not None
    return res.task


# ---------------------------------------------------------------------------
# 1. Pure cycle detection & lock rank invariant
# ---------------------------------------------------------------------------


def test_lock_rank_enum_and_would_create_cycle() -> None:
    assert SharedDependencyGraphLockRank.DEPENDENCY_GRAPH == 30
    assert list(SharedDependencyGraphLockRank) == [SharedDependencyGraphLockRank.DEPENDENCY_GRAPH]

    a, b, c, d = _task_id(1), _task_id(2), _task_id(3), _task_id(4)

    # Self-loop
    assert would_create_cycle({}, a, [a]) is True
    assert would_create_cycle({}, "task-a", ["task-a"]) is True

    # 2-node cycle
    assert would_create_cycle({a: [b]}, b, [a]) is True
    assert would_create_cycle({a.value: [b.value]}, b, [a]) is True

    # Multi-hop cycle
    assert would_create_cycle({a: [b], b: [c], c: [d]}, d, [a]) is True
    assert would_create_cycle({a: [b], b: [c], c: [d]}, d, []) is False

    # Diamond DAG allowed
    assert would_create_cycle({b: [a], c: [a]}, d, [b, c]) is False

    # Removing an edge from an existing cycle is allowed
    assert would_create_cycle({a: [b], b: [a]}, b, []) is False
    assert would_create_cycle({a: [b], b: [a]}, b, [c]) is False

    # Deep iterative chain (> Python recursion limit)
    depth = 2_500
    deep_edges = {f"n{i}": (f"n{i + 1}",) for i in range(depth)}
    assert would_create_cycle(deep_edges, f"n{depth}", ["n0"]) is True
    assert would_create_cycle(deep_edges, f"n{depth}", ["leaf"]) is False


# ---------------------------------------------------------------------------
# 2. edit_dependencies end-to-end (cell, shard, Task, ScopeFence, Events)
# ---------------------------------------------------------------------------


def test_edit_dependencies_end_to_end_and_guards(tmp_path: Path) -> None:
    layout, _storage, locks, scope_fences, tasks, project_tx, sink, graph = _setup(tmp_path)
    t_a, t_b, t_c = _task_id(10), _task_id(11), _task_id(12)
    group = GroupName("exp-deps")
    _seed_task(tasks, project_tx, t_a, group_name=group)
    _seed_task(tasks, project_tx, t_b, group_name=group)
    _seed_task(tasks, project_tx, t_c, phase="succeeded", group_name=group)

    # Unauthorized actor denied
    with pytest.raises(CapabilityDeniedError):
        graph.edit_dependencies(DependencyEditRequest(task_id=t_a, depends_on_task_ids=(t_b,)), actor=_RUNNER_ACTOR)

    # Terminal target rejected
    with pytest.raises(ConflictError, match="terminal"):
        graph.edit_dependencies(DependencyEditRequest(task_id=t_c, depends_on_task_ids=(t_b,)), actor=_CLI_ACTOR)

    # Self-loop rejected
    with pytest.raises(DependencyCycleError):
        graph.edit_dependencies(DependencyEditRequest(task_id=t_a, depends_on_task_ids=(t_a,)), actor=_CLI_ACTOR)

    # Missing prereq rejected
    missing = _task_id(999)
    with pytest.raises(ValidationError, match="not found"):
        graph.edit_dependencies(DependencyEditRequest(task_id=t_a, depends_on_task_ids=(missing,)), actor=_CLI_ACTOR)

    # Tombstoned prereq rejected
    tomb_id = _task_id(13)
    tasks.write_tombstone(
        TaskTombstone(
            task_id=tomb_id,
            cleanup_obligation_id=OperationId("obl-clean-13"),
            cleaned_at=_T0_STR,
            cleaned_by_machine=_MACHINE,
            final_task_rev=tasks.read_task(t_c).rev,  # type: ignore[union-attr]
            required_machines=(_MACHINE,),
            last_attempt_number=0,
            fencing_epoch=0,
        )
    )
    with pytest.raises(ConflictError, match="cleaned"):
        graph.edit_dependencies(DependencyEditRequest(task_id=t_a, depends_on_task_ids=(tomb_id,)), actor=_CLI_ACTOR)

    # Valid edit: A depends on B
    tx_id = TxId("dep-edit-a-b")
    decision = graph.edit_dependencies(
        DependencyEditRequest(task_id=t_a, depends_on_task_ids=(t_b,), tx_id=tx_id),
        actor=_CLI_ACTOR,
        updated_at=_ts(5),
    )
    assert decision.materialized is True
    assert decision.tx_id == tx_id
    assert decision.depends_on_task_ids == (t_b,)
    assert decision.task_rev is not None
    assert len(locks.held_locks()) == 0

    # Verify single-slot graph snapshot and byte bounds
    snap = graph.read_dependency_graph(ensure_durable=True)
    assert snap.graph_rev == decision.graph_rev.value
    assert snap.unmaterialized_tx_refs == ()
    assert snap.latest_tx_ref is not None
    assert snap.latest_tx_ref.tx_ref == decision.tx_ref
    for path in layout.dependency_graph_dir.glob("v*.json"):
        assert path.stat().st_size <= DEPENDENCY_GRAPH_MAX_BYTES

    tx_doc = graph.read_dependency_tx(decision.tx_ref, expected_digest=decision.tx_digest, ensure_durable=True)
    assert tx_doc.updates[t_a.value] == (t_b,)
    assert (layout.dependency_graph_dir / decision.tx_ref).stat().st_size <= DEPENDENCY_TX_MAX_BYTES

    # Verify Task materialized + tx_decision recorded
    task_a = tasks.read_task(t_a, ensure_durable=True)
    assert task_a is not None
    assert task_a.depends_on_task_ids == (t_b,)
    assert task_a.dependency_graph_rev == 1
    recorded_dec = tasks.lookup_tx_decision(t_a, tx_id, ensure_durable=True)
    assert recorded_dec is not None
    assert recorded_dec.subject_kind is TxSubjectKind.TASK_WORKLOAD_MUTATION
    assert recorded_dec.outcome == "committed"

    # Verify pre-write ScopeFence markings
    expected_scopes = {
        ScopeKey("dep:graph"),
        dependency_shard_scope_key(t_a),
        dependency_shard_scope_key(t_b),
        ready_owner_scope_key(task_a.placement, group_name=task_a.group_name),
        observation_shard_scope_key(t_a),
    }
    for sk in expected_scopes:
        fence = scope_fences.read_scope_fence(sk, ensure_durable=True)
        assert fence is not None, f"missing scope fence for {sk.value}"
        assert tx_id.value in fence.pending

    # Verify post-commit events fired strictly AFTER lock release
    assert sink.lock_stack_empty_on_call and all(sink.lock_stack_empty_on_call)
    assert any(isinstance(ev, DependencyGraphUpdatedEvent) and ev.tx_id == tx_id for ev in sink.events)
    assert any(isinstance(ev, TaskUpsertedEvent) and ev.task_id == t_a and ev.tx_id == tx_id for ev in sink.events)


def test_edit_dependencies_spills_over_64_prereqs_to_blob(tmp_path: Path) -> None:
    _layout, _storage, _locks, _scopes, tasks, project_tx, _sink, graph = _setup(tmp_path)
    target = _task_id(200)
    prereqs = tuple(_task_id(201 + i) for i in range(TASK_DEPENDS_ON_MAX_ITEMS + 6))
    _seed_task(tasks, project_tx, target)
    for prereq in prereqs:
        _seed_task(tasks, project_tx, prereq)

    decision = graph.edit_dependencies(
        DependencyEditRequest(task_id=target, depends_on_task_ids=prereqs, tx_id=TxId("dep-wide-fanin")),
        actor=_CLI_ACTOR,
    )
    assert decision.materialized is True
    updated = tasks.read_task(target, ensure_durable=True)
    assert updated is not None
    assert updated.depends_on_task_ids == ()
    assert updated.depends_on_blob_ref is not None
    assert tasks.resolve_depends_on_task_ids(updated) == tuple(sorted(prereqs))


# ---------------------------------------------------------------------------
# 3. Concurrent U -> V vs V -> U CAS race (lock-bypass + 2-thread race)
# ---------------------------------------------------------------------------


def test_concurrent_uv_vs_vu_lock_bypass_cas_race(tmp_path: Path) -> None:
    _layout, _storage, _locks, _scopes, tasks, project_tx, _sink, graph = _setup(tmp_path)
    u, v = _task_id(30), _task_id(31)
    _seed_task(tasks, project_tx, u)
    _seed_task(tasks, project_tx, v)

    # Seed rev 1 with an unrelated edge so both racers compete against expected_rev=1.
    w, z = _task_id(32), _task_id(33)
    _seed_task(tasks, project_tx, w)
    _seed_task(tasks, project_tx, z)
    graph.edit_dependencies(DependencyEditRequest(task_id=w, depends_on_task_ids=(z,)), actor=_CLI_ACTOR)
    base_snap = graph.read_dependency_graph(ensure_durable=True)

    def _competing_v_depends_on_u(expected_rev: int) -> None:
        assert expected_rev == base_snap.graph_rev
        v_shard = f"{dependency_shard_index(v):02x}"
        existing_entries = (
            dict(graph._read_shard_entries(base_snap.edge_shards[v_shard], ensure_durable=True))
            if v_shard in base_snap.edge_shards
            else {}
        )
        existing_entries[v.value] = (u,)
        new_rev = expected_rev + 1
        compete_tx = TxId("dep-compete-v-u")
        new_shard_ref = graph._write_shard_pages(v_shard, existing_entries, rev=new_rev, tx_id=compete_tx)
        tx_ref = graph._write_tx_record(
            graph_rev=new_rev,
            tx_id=compete_tx,
            op_kind="edit_dependencies",
            updates={v.value: (u,)},
            removed_task_ids=(),
            affected_shards=[v_shard, f"{dependency_shard_index(u):02x}"],
            created_at=_ts(10),
        )
        next_shards = dict(base_snap.edge_shards)
        next_shards[v_shard] = new_shard_ref
        payload = {
            "schema_format": 7,
            "kind": "dependency_graph",
            "graph_rev": new_rev,
            "latest_tx_ref": tx_ref.to_dict(),
            "unmaterialized_tx_refs": [tx_ref.to_dict()],
            "edge_pages_root": {"shards": {s: r.to_dict() for s, r in sorted(next_shards.items())}},
            "updated_at": _ts(10),
        }
        cell = graph.cell()
        res = cell.cas_publish(
            expected_rev,
            payload,
            tx_id=compete_tx.value,
            commit_nonce="c" * 32,
            causal_chain_verifier=lambda head_rev, _tx, n: cell.verify_hash_chain_membership(head_rev, new_rev, n),
            expected_incarnation=base_snap.cell_incarnation.value if base_snap.cell_incarnation else None,
        )
        assert isinstance(res, Won)

    # U -> V loses the CAS to V -> U, rereads with ensure_durable=True, and raises DependencyCycleError!
    with pytest.raises(DependencyCycleError):
        graph.edit_dependencies(
            DependencyEditRequest(task_id=u, depends_on_task_ids=(v,), tx_id=TxId("dep-lose-u-v")),
            actor=_CLI_ACTOR,
            _inject_before_graph_cas=_competing_v_depends_on_u,
        )

    final_snap = graph.read_dependency_graph(ensure_durable=True)
    edges = graph._read_all_edges(final_snap, ensure_durable=True)
    assert edges.get(v.value) == (u,)
    assert u.value not in edges
    assert would_create_cycle(edges, u, [v]) is True


def test_concurrent_uv_vs_vu_threaded_race(tmp_path: Path) -> None:
    layout, storage, _locks, _scopes, tasks, project_tx, _sink, graph = _setup(tmp_path)
    u, v = _task_id(40), _task_id(41)
    _seed_task(tasks, project_tx, u)
    _seed_task(tasks, project_tx, v)

    barrier = threading.Barrier(2)
    results: dict[str, str] = {}

    def _run(label: str, src: TaskId, dst: TaskId) -> None:
        local_locks = ProjectLockManager(layout)
        local_fences = ScopeFenceStore(layout, project_id=_PROJECT_ID, storage=storage, locks=local_locks)
        local_tx = ProjectTx(
            layout,
            project_id=_PROJECT_ID,
            storage=storage,
            locks=local_locks,
            scope_fences=local_fences,
            require_class_a_for_multiwriter=False,
        )
        local_tasks = TaskCellStore(layout, storage=storage, locks=local_locks)
        local_graph = DependencyGraphStore(
            layout,
            project_id=_PROJECT_ID,
            storage_store=storage,
            locks=local_locks,
            task_store=local_tasks,
            project_tx=local_tx,
        )
        barrier.wait()
        try:
            local_graph.edit_dependencies(
                DependencyEditRequest(task_id=src, depends_on_task_ids=(dst,), tx_id=TxId(f"race-{label}")),
                actor=_CLI_ACTOR,
            )
            results[label] = "won"
        except DependencyCycleError:
            results[label] = "cycle"
        except Exception as exc:
            results[label] = f"err:{type(exc).__name__}:{exc}"

    t1 = threading.Thread(target=_run, args=("uv", u, v))
    t2 = threading.Thread(target=_run, args=("vu", v, u))
    t1.start()
    t2.start()
    t1.join(timeout=10)
    t2.join(timeout=10)

    assert sorted(results.values()) == ["cycle", "won"], results
    edges = graph._read_all_edges(graph.read_dependency_graph(ensure_durable=True), ensure_durable=True)
    # Graph must be acyclic: never both u->v and v->u.
    assert not (edges.get(u.value) == (v,) and edges.get(v.value) == (u,))


# ---------------------------------------------------------------------------
# 4. Crash recovery after graph CAS win & >16 pending refs backpressure
# ---------------------------------------------------------------------------


def test_crash_after_graph_cas_and_idempotent_materialization(tmp_path: Path) -> None:
    _layout, _storage, _locks, _scopes, tasks, project_tx, _sink, graph = _setup(tmp_path)
    t_a, t_b = _task_id(50), _task_id(51)
    _seed_task(tasks, project_tx, t_a)
    _seed_task(tasks, project_tx, t_b)

    class _SimulatedCrashError(RuntimeError):
        pass

    def _crash(_rev: int) -> None:
        raise _SimulatedCrashError("simulated crash after graph CAS win")

    with pytest.raises(_SimulatedCrashError):
        graph.edit_dependencies(
            DependencyEditRequest(task_id=t_a, depends_on_task_ids=(t_b,), tx_id=TxId("dep-crash-1")),
            actor=_CLI_ACTOR,
            _inject_crash_after_graph_cas=_crash,
        )

    snap = graph.read_dependency_graph(ensure_durable=True)
    assert len(snap.unmaterialized_tx_refs) == 1
    assert snap.unmaterialized_tx_refs[0].tx_id == TxId("dep-crash-1")
    assert snap.unmaterialized_tx_refs[0].affected_count == 1
    # Task cell is NOT updated yet!
    task_before = tasks.read_task(t_a, ensure_durable=True)
    assert task_before is not None and task_before.depends_on_task_ids == ()
    assert task_before.dependency_graph_rev == 0

    # Recovery materializes onto Task and clears unmaterialized_tx_refs.
    assert graph.materialize_pending_dependency_tx(actor=_AGENT_ACTOR, updated_at=_ts(20)) == 1
    task_after = tasks.read_task(t_a, ensure_durable=True)
    assert task_after is not None
    assert task_after.depends_on_task_ids == (t_b,)
    assert task_after.dependency_graph_rev == snap.graph_rev

    snap_after = graph.read_dependency_graph(ensure_durable=True)
    assert snap_after.unmaterialized_tx_refs == ()

    # Re-running materialization is a no-op (idempotent).
    assert graph.materialize_pending_dependency_tx(actor=_AGENT_ACTOR, updated_at=_ts(21)) == 0


def test_unmaterialized_tx_refs_help_materialize_and_backpressure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _layout, _storage, _locks, _scopes, tasks, project_tx, _sink, graph = _setup(tmp_path)
    prereq = _task_id(60)
    _seed_task(tasks, project_tx, prereq)
    targets = [_task_id(61 + i) for i in range(MAX_UNMATERIALIZED_TX_REFS + 1)]
    for tid in targets:
        _seed_task(tasks, project_tx, tid)

    def _crash(_rev: int) -> None:
        raise RuntimeError("crash")

    for i in range(MAX_UNMATERIALIZED_TX_REFS):
        with pytest.raises(RuntimeError, match="crash"):
            graph.edit_dependencies(
                DependencyEditRequest(
                    task_id=targets[i],
                    depends_on_task_ids=(prereq,),
                    tx_id=TxId(f"dep-pend-{i:02d}"),
                ),
                actor=_CLI_ACTOR,
                _inject_crash_after_graph_cas=_crash,
            )

    full_snap = graph.read_dependency_graph(ensure_durable=True)
    assert len(full_snap.unmaterialized_tx_refs) == MAX_UNMATERIALIZED_TX_REFS

    # Backpressure: if help-materialization cannot clear refs, raises ConflictError and drops NOTHING.
    real_materialize = graph.materialize_pending_dependency_tx
    monkeypatch.setattr(graph, "materialize_pending_dependency_tx", lambda **_kw: 0)
    with pytest.raises(ConflictError, match="unmaterialized_tx_refs"):
        graph.edit_dependencies(
            DependencyEditRequest(task_id=targets[-1], depends_on_task_ids=(prereq,), tx_id=TxId("dep-bp-fail")),
            actor=_CLI_ACTOR,
        )
    assert len(graph.read_dependency_graph(ensure_durable=True).unmaterialized_tx_refs) == MAX_UNMATERIALIZED_TX_REFS

    # Restore help-materialization: 17th edit clears pending refs and commits cleanly!
    monkeypatch.setattr(graph, "materialize_pending_dependency_tx", real_materialize)
    dec = graph.edit_dependencies(
        DependencyEditRequest(task_id=targets[-1], depends_on_task_ids=(prereq,), tx_id=TxId("dep-bp-ok")),
        actor=_CLI_ACTOR,
    )
    assert dec.materialized is True
    assert graph.read_dependency_graph(ensure_durable=True).unmaterialized_tx_refs == ()
    for tid in targets:
        loaded = tasks.read_task(tid, ensure_durable=True)
        assert loaded is not None and loaded.depends_on_task_ids == (prereq,)


# ---------------------------------------------------------------------------
# 5. Multi-page 16-shard overflow, terminal dependents & submission batch
# ---------------------------------------------------------------------------


def test_multipage_shard_overflow_and_terminal_dependents(tmp_path: Path) -> None:
    layout, _storage, _locks, _scopes, tasks, project_tx, _sink, graph = _setup(tmp_path)

    # Pick many TaskIds landing in the exact same shard "00" so the shard exceeds 16 KiB!
    same_shard_ids: list[TaskId] = []
    seed = 1_000
    while len(same_shard_ids) < 220:
        cand = _task_id(seed)
        seed += 1
        if dependency_shard_index(cand) == 0:
            same_shard_ids.append(cand)

    prereq = _task_id(500)
    prereq_b = _task_id(501)
    batch = {tid: (prereq, prereq_b) for tid in same_shard_ids}
    snap = graph.register_submission_edges(batch, tx_id=TxId("sub-overflow-01"), actor=_CLI_ACTOR)
    assert "00" in snap.edge_shards
    shard_ref = snap.edge_shards["00"]
    assert shard_ref.page_count >= 2
    assert shard_ref.entry_count == len(same_shard_ids)

    # Every immutable page file on disk must be <= 16 KiB.
    page_files = list(layout.dependency_pages_dir.glob("*.json"))
    assert len(page_files) >= 2
    for pf in page_files:
        assert pf.stat().st_size <= DEPENDENCY_PAGE_MAX_BYTES

    # Verify full edge round-trip across linked pages.
    entries = graph._read_shard_entries(shard_ref, ensure_durable=True)
    assert len(entries) == len(same_shard_ids)
    assert entries[same_shard_ids[0].value] == tuple(sorted((prereq, prereq_b)))

    # Terminal direct dependents still count as live dependents for cleanup safety!
    term_dep = _task_id(700)
    _seed_task(tasks, project_tx, prereq)
    _seed_task(tasks, project_tx, term_dep, phase="succeeded", depends_on=(prereq,))
    graph.register_submission_edges({term_dep: (prereq,)}, tx_id=TxId("sub-term-dep"), actor=_CLI_ACTOR)
    assert graph.has_live_dependents(prereq, ensure_durable=True) is True
    assert term_dep in graph.list_dependents(prereq, ensure_durable=True)

    # Cyclic batch rejected cleanly.
    x, y, z = _task_id(800), _task_id(801), _task_id(802)
    with pytest.raises(DependencyCycleError):
        graph.register_submission_edges(
            {x: (y,), y: (z,), z: (x,)},
            tx_id=TxId("sub-cycle-batch"),
            actor=_CLI_ACTOR,
        )

    # Removing task edges drops it from dependents.
    graph.remove_task_edges(term_dep, actor=_CLI_ACTOR)
    assert term_dep not in graph.list_dependents(prereq, ensure_durable=True)


# ---------------------------------------------------------------------------
# 6. read_only_guard() across all read APIs
# ---------------------------------------------------------------------------


def test_read_only_guard_passes_for_all_read_apis(tmp_path: Path) -> None:
    layout, _storage, _locks, _scopes, tasks, project_tx, _sink, graph = _setup(tmp_path)
    t_a, t_b = _task_id(90), _task_id(91)
    _seed_task(tasks, project_tx, t_a)
    _seed_task(tasks, project_tx, t_b)
    dec = graph.edit_dependencies(
        DependencyEditRequest(task_id=t_a, depends_on_task_ids=(t_b,), tx_id=TxId("dep-ro-01")),
        actor=_CLI_ACTOR,
    )
    snap_before = graph.read_dependency_graph(ensure_durable=True)
    shard_key = f"{dependency_shard_index(t_a):02x}"
    page_ref = snap_before.edge_shards[shard_key].ref

    with read_only_guard(layout.shared_root):
        snap = graph.read_dependency_graph(ensure_durable=True)
        assert snap.graph_rev == snap_before.graph_rev
        tx_doc = graph.read_dependency_tx(dec.tx_ref, expected_digest=dec.tx_digest, ensure_durable=True)
        assert tx_doc.updates[t_a.value] == (t_b,)
        edge_page = graph.read_dependency_edge_page(page_ref, ensure_durable=True)
        assert edge_page.shard == shard_key
        assert graph.has_live_dependents(t_b, ensure_durable=True) is True
        assert graph.list_dependents(t_b, ensure_durable=True) == (t_a,)

    # Fresh uninitialized root: zero lock files or dirs created.
    fresh_root = tmp_path / "fresh-qexp"
    fresh_graph = DependencyGraphStore(fresh_root, project_id=_PROJECT_ID)
    with read_only_guard(fresh_root):
        empty_snap = fresh_graph.read_dependency_graph()
        assert empty_snap.graph_rev == 0
        assert fresh_graph.has_live_dependents(t_b) is False
        assert fresh_graph.list_dependents(t_b) == ()
    assert not fresh_root.exists()


# ---------------------------------------------------------------------------
# 7. Astra R1 regressions: P1(#1), P1(#4), P2(#6)
# ---------------------------------------------------------------------------


def test_materialize_retries_on_competing_task_cas_loss(tmp_path: Path) -> None:
    _layout, _storage, _locks, _scopes, tasks, project_tx, _sink, graph = _setup(tmp_path)
    t_a, t_b = _task_id(1100), _task_id(1101)
    _seed_task(tasks, project_tx, t_a)
    _seed_task(tasks, project_tx, t_b)

    def _crash(_rev: int) -> None:
        raise RuntimeError("crash after graph CAS")

    with pytest.raises(RuntimeError, match="crash"):
        graph.edit_dependencies(
            DependencyEditRequest(task_id=t_a, depends_on_task_ids=(t_b,), tx_id=TxId("dep-mat-race")),
            actor=_CLI_ACTOR,
            _inject_crash_after_graph_cas=_crash,
        )

    pending_snap = graph.read_dependency_graph(ensure_durable=True)
    assert len(pending_snap.unmaterialized_tx_refs) == 1
    injected = {"done": False}

    def _compete_unrelated_task_cas(tid: TaskId, expected_rev: int) -> None:
        if injected["done"] or tid != t_a:
            return
        injected["done"] = True
        current = tasks.read_task(tid, ensure_durable=True)
        assert current is not None and current.rev is not None and current.cell_incarnation is not None
        assert current.rev.value == expected_rev
        renamed = replace(current, name="renamed-by-racer", rev=None, cell_incarnation=None)
        cell = tasks.cell(tid)
        res = cell.cas_publish(
            expected_rev,
            renamed.to_payload(),
            tx_id="unrelated-task-rename",
            commit_nonce="d" * 32,
            causal_chain_verifier=tasks.build_causal_chain_verifier(tid),
            expected_incarnation=current.cell_incarnation.value,
        )
        assert isinstance(res, Won)

    count = graph.materialize_pending_dependency_tx(
        actor=_AGENT_ACTOR,
        updated_at=_ts(30),
        _inject_before_task_cas=_compete_unrelated_task_cas,
    )
    assert count == 1
    assert injected["done"] is True

    # Pending ref cleared ONLY after Task actually received the materialized update!
    final_task = tasks.read_task(t_a, ensure_durable=True)
    assert final_task is not None
    assert final_task.name == "renamed-by-racer"
    assert final_task.depends_on_task_ids == (t_b,)
    assert final_task.dependency_graph_rev == pending_snap.graph_rev
    assert graph.read_dependency_graph(ensure_durable=True).unmaterialized_tx_refs == ()


def test_materialize_missing_task_without_tombstone_retains_ref(tmp_path: Path) -> None:
    layout, _storage, _locks, _scopes, tasks, project_tx, _sink, graph = _setup(tmp_path)
    t_a, t_b = _task_id(1110), _task_id(1111)
    _seed_task(tasks, project_tx, t_a)
    _seed_task(tasks, project_tx, t_b)

    def _crash(_rev: int) -> None:
        raise RuntimeError("crash after graph CAS")

    with pytest.raises(RuntimeError, match="crash"):
        graph.edit_dependencies(
            DependencyEditRequest(task_id=t_a, depends_on_task_ids=(t_b,), tx_id=TxId("dep-mat-missing")),
            actor=_CLI_ACTOR,
            _inject_crash_after_graph_cas=_crash,
        )

    shutil.rmtree(layout.task_dir(t_a))
    assert not tasks.has_tombstone(t_a)

    with pytest.raises(FailClosedError, match="missing"):
        graph.materialize_pending_dependency_tx(actor=_AGENT_ACTOR, updated_at=_ts(35))

    # Pending ref MUST remain intact when Task is missing without a tombstone.
    snap = graph.read_dependency_graph(ensure_durable=True)
    assert len(snap.unmaterialized_tx_refs) == 1
    assert snap.unmaterialized_tx_refs[0].tx_id == TxId("dep-mat-missing")


def test_concurrent_acyclic_lock_bypass_retries_with_fresh_tx_id(tmp_path: Path) -> None:
    _layout, _storage, _locks, _scopes, tasks, project_tx, _sink, graph = _setup(tmp_path)
    u, v, w, z, s0, s1 = (_task_id(1120 + i) for i in range(6))
    for tid in (u, v, w, z, s0, s1):
        _seed_task(tasks, project_tx, tid)
    graph.edit_dependencies(DependencyEditRequest(task_id=s0, depends_on_task_ids=(s1,)), actor=_CLI_ACTOR)
    base_snap = graph.read_dependency_graph(ensure_durable=True)
    injected = {"done": False}

    def _competing_acyclic_w_z(expected_rev: int) -> None:
        if injected["done"]:
            return
        injected["done"] = True
        assert expected_rev == base_snap.graph_rev
        w_shard = f"{dependency_shard_index(w):02x}"
        existing_entries = (
            dict(graph._read_shard_entries(base_snap.edge_shards[w_shard], ensure_durable=True))
            if w_shard in base_snap.edge_shards
            else {}
        )
        existing_entries[w.value] = (z,)
        new_rev = expected_rev + 1
        compete_tx = TxId("dep-compete-w-z")
        new_shard_ref = graph._write_shard_pages(w_shard, existing_entries, rev=new_rev, tx_id=compete_tx)
        tx_ref = graph._write_tx_record(
            graph_rev=new_rev,
            tx_id=compete_tx,
            op_kind="edit_dependencies",
            updates={w.value: (z,)},
            removed_task_ids=(),
            affected_shards=[w_shard, f"{dependency_shard_index(z):02x}"],
            created_at=_ts(40),
        )
        next_shards = dict(base_snap.edge_shards)
        next_shards[w_shard] = new_shard_ref
        payload = {
            "schema_format": 7,
            "kind": "dependency_graph",
            "graph_rev": new_rev,
            "latest_tx_ref": tx_ref.to_dict(),
            "unmaterialized_tx_refs": [tx_ref.to_dict()],
            "edge_pages_root": {"shards": {s: r.to_dict() for s, r in sorted(next_shards.items())}},
            "updated_at": _ts(40),
        }
        cell = graph.cell()
        res = cell.cas_publish(
            expected_rev,
            payload,
            tx_id=compete_tx.value,
            commit_nonce="e" * 32,
            causal_chain_verifier=lambda head_rev, _tx, n: cell.verify_hash_chain_membership(head_rev, new_rev, n),
            expected_incarnation=base_snap.cell_incarnation.value if base_snap.cell_incarnation else None,
        )
        assert isinstance(res, Won)

    base_tx_id = TxId("dep-retry-base")
    decision = graph.edit_dependencies(
        DependencyEditRequest(task_id=u, depends_on_task_ids=(v,), tx_id=base_tx_id),
        actor=_CLI_ACTOR,
        _inject_before_graph_cas=_competing_acyclic_w_z,
    )
    assert injected["done"] is True
    assert decision.materialized is True
    assert decision.tx_id != base_tx_id
    assert decision.tx_id.value.startswith("dep-retry-base-r1-")

    final_snap = graph.read_dependency_graph(ensure_durable=True)
    edges = graph._read_all_edges(final_snap, ensure_durable=True)
    assert edges.get(w.value) == (z,)
    assert edges.get(u.value) == (v,)
    task_u = tasks.read_task(u, ensure_durable=True)
    assert task_u is not None and task_u.depends_on_task_ids == (v,)


def test_high_fan_in_1150_prereqs_chunks_across_pages_and_recovers(tmp_path: Path) -> None:
    layout, _storage, locks, _scopes, tasks, project_tx, _sink, graph = _setup(tmp_path)
    target = _task_id(2000)
    _seed_task(tasks, project_tx, target)
    prereqs = tuple(_task_id(2001 + i) for i in range(1_150))
    for i, prereq in enumerate(prereqs):
        spec_ref = TaskSpecRef(
            lane=Lane.GPU,
            requested_gpus=1,
            requested_cpus=None,
            working_directory="/tmp/work",
            spec_digest=_digest(f"spec-fanin-{i}"),
            inline_spec={"command": ["python", "train.py"]},
        )
        agg = TaskAggregate(
            task_id=prereq,
            name=f"prereq-{i}",
            created_at=_T0_STR,
            updated_at=_T0_STR,
            phase="queued",
            phase_changed_at=_T0_STR,
            spec_ref=spec_ref,
            placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(_MACHINE,)),
            scheduling=TaskSchedulingState(queue_rank=i + 1),
            actor=TaskActor.from_verified(_CLI_ACTOR),
        )
        cell = tasks.cell(prereq)
        with locks.shared(locks.schema_key(), create=False), locks.exclusive(locks.task_key(prereq)):
            res = cell.cas_publish(
                0,
                agg.to_payload(),
                tx_id=f"seed-fanin-{i}",
                commit_nonce=f"{i + 1:032x}",
                causal_chain_verifier=tasks.build_causal_chain_verifier(prereq),
            )
        assert isinstance(res, Won)

    def _crash(_rev: int) -> None:
        raise RuntimeError("crash after wide fan-in graph CAS")

    with pytest.raises(RuntimeError, match="crash"):
        graph.edit_dependencies(
            DependencyEditRequest(task_id=target, depends_on_task_ids=prereqs, tx_id=TxId("dep-fanin-1150")),
            actor=_CLI_ACTOR,
            _inject_crash_after_graph_cas=_crash,
        )

    snap = graph.read_dependency_graph(ensure_durable=True)
    target_shard = f"{dependency_shard_index(target):02x}"
    shard_ref = snap.edge_shards[target_shard]
    assert shard_ref.page_count >= 2
    assert shard_ref.entry_count == 5

    # All shard pages and tx pages on disk must stay <= 16 KiB.
    page_files = list(layout.dependency_pages_dir.glob("*.json"))
    tx_files = list(layout.dependency_tx_dir.glob("*.json"))
    assert len(page_files) >= 2
    assert len(tx_files) >= 2
    for pf in page_files:
        assert pf.stat().st_size <= DEPENDENCY_PAGE_MAX_BYTES
    for tf in tx_files:
        assert tf.stat().st_size <= DEPENDENCY_TX_MAX_BYTES

    tx_head = graph.read_dependency_tx(
        snap.unmaterialized_tx_refs[0].tx_ref,
        expected_digest=snap.unmaterialized_tx_refs[0].tx_digest,
        ensure_durable=True,
    )
    assert tx_head.prev_page is not None

    # Full graph reconstruction, cycle check, and dependent lookup succeed cleanly.
    edges = graph._read_all_edges(snap, ensure_durable=True)
    expected_sorted = tuple(sorted(prereqs))
    assert edges[target.value] == expected_sorted
    assert would_create_cycle(edges, prereqs[0], [target]) is True
    assert would_create_cycle(edges, prereqs[-1], [target]) is True
    assert graph.has_live_dependents(prereqs[0], ensure_durable=True) is True
    assert graph.has_live_dependents(prereqs[-1], ensure_durable=True) is True

    # Missing chunk detection fails closed in O(1) memory even for huge chunk_count.
    with pytest.raises(FailClosedError, match="Incomplete chunks"):
        _merge_chunked_edges(
            [DependencyEdgeEntry(task_id=target, depends_on=(prereqs[0],), chunk_index=0, chunk_count=2)],
            record_label="test",
        )
    with pytest.raises(FailClosedError, match="Incomplete chunks"):
        _merge_chunked_edges(
            [DependencyEdgeEntry(task_id=target, depends_on=(prereqs[0],), chunk_index=0, chunk_count=1_000_000_000)],
            record_label="test-huge",
        )

    # Crash-replay materialization writes all 1,150 prereqs to Task blob overflow and clears pending ref.
    assert graph.materialize_pending_dependency_tx(actor=_AGENT_ACTOR, updated_at=_ts(50)) == 1
    assert graph.read_dependency_graph(ensure_durable=True).unmaterialized_tx_refs == ()
    loaded_target = tasks.read_task(target, ensure_durable=True)
    assert loaded_target is not None
    assert loaded_target.depends_on_task_ids == ()
    assert loaded_target.depends_on_blob_ref is not None
    assert tasks.resolve_depends_on_task_ids(loaded_target) == expected_sorted


def test_materialize_replans_when_competing_cas_changes_ready_owner(tmp_path: Path) -> None:
    _layout, _storage, _locks, scope_fences, tasks, project_tx, _sink, graph = _setup(tmp_path)
    t_a, t_b = _task_id(2200), _task_id(2201)
    _seed_task(tasks, project_tx, t_a)
    _seed_task(tasks, project_tx, t_b)

    def _crash(_rev: int) -> None:
        raise RuntimeError("crash after graph CAS")

    with pytest.raises(RuntimeError, match="crash"):
        graph.edit_dependencies(
            DependencyEditRequest(task_id=t_a, depends_on_task_ids=(t_b,), tx_id=TxId("dep-replan-owner")),
            actor=_CLI_ACTOR,
            _inject_crash_after_graph_cas=_crash,
        )

    pending_snap = graph.read_dependency_graph(ensure_durable=True)
    new_machine = MachineName("gpu-02")
    new_owner_scope = ScopeKey("ready:machine.gpu-02")
    state = {"injected": False, "new_scope_dirty_before_write": False}

    def _compete_change_placement(tid: TaskId, expected_rev: int) -> None:
        if tid != t_a:
            return
        if not state["injected"]:
            state["injected"] = True
            current = tasks.read_task(tid, ensure_durable=True)
            assert current is not None and current.rev is not None and current.cell_incarnation is not None
            moved = replace(
                current,
                placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(new_machine,)),
                rev=None,
                cell_incarnation=None,
            )
            res = tasks.cell(tid).cas_publish(
                expected_rev,
                moved.to_payload(),
                tx_id="move-owner-to-gpu-02",
                commit_nonce="f" * 32,
                causal_chain_verifier=tasks.build_causal_chain_verifier(tid),
                expected_incarnation=current.cell_incarnation.value,
            )
            assert isinstance(res, Won)
            return
        # On replanned attempt (before Task CAS publish), new ready-owner scope MUST already be dirty!
        new_fence = scope_fences.read_scope_fence(new_owner_scope, ensure_durable=True)
        state["new_scope_dirty_before_write"] = new_fence is not None and any(
            intent.subject_id == t_a.value for intent in new_fence.pending.values()
        )

    assert (
        graph.materialize_pending_dependency_tx(
            actor=_AGENT_ACTOR,
            updated_at=_ts(55),
            _inject_before_task_cas=_compete_change_placement,
        )
        == 1
    )
    assert state["injected"] is True
    assert state["new_scope_dirty_before_write"] is True

    final_task = tasks.read_task(t_a, ensure_durable=True)
    assert final_task is not None
    assert final_task.placement.machines == (new_machine,)
    assert final_task.depends_on_task_ids == (t_b,)
    assert final_task.dependency_graph_rev == pending_snap.graph_rev
    assert graph.read_dependency_graph(ensure_durable=True).unmaterialized_tx_refs == ()


def test_persisted_huge_chunk_count_fails_closed_o1(tmp_path: Path) -> None:
    layout, storage, _locks, _scopes, _tasks, _tx, _sink, graph = _setup(tmp_path)
    t_a, t_b = _task_id(2300), _task_id(2301)
    shard = f"{dependency_shard_index(t_a):02x}"
    bad_page = {
        "schema_format": 7,
        "kind": "dependency_edge_page",
        "shard": shard,
        "rev": 1,
        "tx_id": "bad-chunk-tx",
        "prev_page": None,
        "items": [{"task_id": t_a.value, "depends_on": [t_b.value], "chunk_index": 0, "chunk_count": 1_000_000_000}],
    }
    page_path = layout.dependency_pages_dir / f"s{shard}.r0000000001.bad.json"
    storage.create_if_absent_json(page_path, bad_page, max_bytes=DEPENDENCY_PAGE_MAX_BYTES)
    page_digest = Digest(canonical_json_digest(bad_page))
    with pytest.raises(FailClosedError, match="Incomplete chunks"):
        graph._read_shard_entries(
            DependencyEdgeShardRef(ref=f"pages/{page_path.name}", digest=page_digest, page_count=1, entry_count=1)
        )

    bad_tx = {
        "schema_format": 7,
        "kind": "dependency_edge_tx",
        "graph_rev": 1,
        "tx_id": "bad-chunk-tx",
        "op_kind": "edit_dependencies",
        "items": [{"task_id": t_a.value, "depends_on": [t_b.value], "chunk_index": 0, "chunk_count": 1_000_000_000}],
        "removed_task_ids": [],
        "affected_shards": [shard],
        "prev_page": None,
        "created_at": _T0_STR,
    }
    tx_path = layout.dependency_tx_dir / "0000000001.badchunk.json"
    storage.create_if_absent_json(tx_path, bad_tx, max_bytes=DEPENDENCY_TX_MAX_BYTES)
    tx_digest = Digest(canonical_json_digest(bad_tx))
    with pytest.raises(FailClosedError, match="Incomplete chunks"):
        graph._read_tx_chain(f"tx/{tx_path.name}", expected_digest=tx_digest)


def test_materialize_multi_task_replan_preserves_first_task_event(tmp_path: Path) -> None:
    _layout, _storage, _locks, _scopes, tasks, project_tx, sink, graph = _setup(tmp_path)
    t_a, t_b, t_p1, t_p2 = (_task_id(2400 + i) for i in range(4))
    for tid in (t_a, t_b, t_p1, t_p2):
        _seed_task(tasks, project_tx, tid)

    pending_snap = graph.register_submission_edges(
        {t_a: (t_p1,), t_b: (t_p2,)},
        tx_id=TxId("sub-batch-replan"),
        actor=_CLI_ACTOR,
        track_unmaterialized=True,
        updated_at=_ts(60),
    )
    assert len(pending_snap.unmaterialized_tx_refs) == 1
    sink.events.clear()

    new_machine = MachineName("gpu-02")
    moved_b = {"done": False}

    def _move_b_after_a_commits(tid: TaskId, expected_rev: int) -> None:
        if tid != t_b or moved_b["done"]:
            return
        # Confirm t_a has already materialized on disk before moving t_b's owner.
        loaded_a = tasks.read_task(t_a, ensure_durable=True)
        assert loaded_a is not None and loaded_a.dependency_graph_rev == pending_snap.graph_rev
        moved_b["done"] = True
        current_b = tasks.read_task(t_b, ensure_durable=True)
        assert current_b is not None and current_b.cell_incarnation is not None
        relocated = replace(
            current_b,
            placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(new_machine,)),
            rev=None,
            cell_incarnation=None,
        )
        res = tasks.cell(t_b).cas_publish(
            expected_rev,
            relocated.to_payload(),
            tx_id="move-b-owner-during-multi-mat",
            commit_nonce="c" * 32,
            causal_chain_verifier=tasks.build_causal_chain_verifier(t_b),
            expected_incarnation=current_b.cell_incarnation.value,
        )
        assert isinstance(res, Won)

    assert (
        graph.materialize_pending_dependency_tx(
            actor=_AGENT_ACTOR,
            updated_at=_ts(61),
            _inject_before_task_cas=_move_b_after_a_commits,
        )
        == 1
    )
    assert moved_b["done"] is True
    assert graph.read_dependency_graph(ensure_durable=True).unmaterialized_tx_refs == ()

    # Both Tasks materialized cleanly AND both TaskUpsertedEvents were dispatched exactly once!
    final_a = tasks.read_task(t_a, ensure_durable=True)
    final_b = tasks.read_task(t_b, ensure_durable=True)
    assert final_a is not None and final_a.depends_on_task_ids == (t_p1,)
    assert final_b is not None and final_b.depends_on_task_ids == (t_p2,)
    assert final_b.placement.machines == (new_machine,)

    upserted_ids = [ev.task_id for ev in sink.events if isinstance(ev, TaskUpsertedEvent)]
    assert upserted_ids.count(t_a) == 1
    assert upserted_ids.count(t_b) == 1


def test_register_submission_edges_validates_extra_locks_and_replans_stale_rev(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.project.locks import LockSpec
    from qqtools.plugins.qexp.storage import LockOrderViolationError

    _layout, _storage, locks, scope_fences, tasks, project_tx, _sink, graph = _setup(tmp_path)
    t_a, t_b, t_c, t_d = (_task_id(2500 + i) for i in range(4))
    for tid in (t_a, t_b, t_c, t_d):
        _seed_task(tasks, project_tx, tid)

    # Disallowed extra lock ranks/modes and duplicates are rejected before locking.
    with pytest.raises(LockOrderViolationError, match="forbidden_extra_lock"):
        graph.register_submission_edges(
            {t_b: (t_a,)},
            tx_id=TxId("sub-bad-rank"),
            actor=_CLI_ACTOR,
            updated_at=_ts(70),
            extra_locks=(LockSpec(locks.task_key(t_b), mode="exclusive"),),
        )
    with pytest.raises(LockOrderViolationError, match="duplicate_extra_lock"):
        graph.register_submission_edges(
            {t_b: (t_a,)},
            tx_id=TxId("sub-dup-rank"),
            actor=_CLI_ACTOR,
            updated_at=_ts(70),
            extra_locks=(
                LockSpec(locks.group_key(GroupName("grp-a")), mode="exclusive"),
                LockSpec(locks.group_key(GroupName("grp-b")), mode="exclusive"),
            ),
        )
    with pytest.raises(ValidationError):
        graph.register_submission_edges(
            {t_b: (t_a,)},
            tx_id=TxId("sub-bad-type"),
            actor=_CLI_ACTOR,
            updated_at=_ts(70),
            extra_locks=("not-a-lock",),  # type: ignore[arg-type]
        )

    # Stale graph_rev detected inside pre_mark_check leaves zero pending ScopeFence for attempt 0 and replans cleanly.
    orig_read = graph.read_dependency_graph
    stale_injected: dict[str, Any] = {"done": False, "after_edit_rev": None}
    seen_tx_ids: list[str] = []

    def _inject_competing_edit_once(*, ensure_durable: bool = False) -> Any:
        snap = orig_read(ensure_durable=ensure_durable)
        if not ensure_durable and not stale_injected["done"]:
            stale_injected["done"] = True
            graph.edit_dependencies(
                DependencyEditRequest(task_id=t_d, depends_on_task_ids=(t_c,)),
                actor=_CLI_ACTOR,
                updated_at=_ts(71),
            )
            stale_injected["after_edit_rev"] = orig_read(ensure_durable=True).graph_rev
        return snap

    graph.read_dependency_graph = _inject_competing_edit_once  # type: ignore[method-assign]
    try:
        res_snap = graph.register_submission_edges(
            {t_b: (t_a,)},
            tx_id=TxId("sub-stale-0"),
            actor=_CLI_ACTOR,
            updated_at=_ts(72),
            extra_locks=(LockSpec(locks.group_key(GroupName("grp-ok")), mode="exclusive"),),
            tx_id_factory=lambda attempt: seen_tx_ids.append(f"sub-det-{attempt}") or TxId(f"sub-det-{attempt}"),
        )
    finally:
        graph.read_dependency_graph = orig_read  # type: ignore[method-assign]

    assert stale_injected["done"] is True
    assert seen_tx_ids == ["sub-det-0", "sub-det-1"]
    assert res_snap.graph_rev == stale_injected["after_edit_rev"] + 1
    assert graph.list_dependents(t_a) == (t_b,)
    assert graph.list_dependents(t_c) == (t_d,)
    dep_fence = scope_fences.read_scope_fence(ScopeKey("dep:graph"))
    assert dep_fence is None or "sub-det-0" not in dep_fence.pending

    # before_publish_locked raising stops before ScopeFence mark and leaves graph untouched.
    before_rev = graph.read_dependency_graph(ensure_durable=True).graph_rev
    with pytest.raises(ConflictError, match="aborted"):
        graph.register_submission_edges(
            {t_c: (t_a,)},
            tx_id=TxId("sub-before-abort"),
            actor=_CLI_ACTOR,
            updated_at=_ts(73),
            before_publish_locked=lambda: (_ for _ in ()).throw(ConflictError("submission_aborted", "aborted")),
        )
    assert graph.read_dependency_graph(ensure_durable=True).graph_rev == before_rev
    assert graph.list_dependents(t_a) == (t_b,)
