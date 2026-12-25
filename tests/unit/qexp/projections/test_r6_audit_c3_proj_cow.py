"""Regression tests for Round-6 Track-2 projection & CoW findings (T2-P1-1, T2-P1-2, T2-P2-1, T2-P2-2, T2-P2-3)."""

from __future__ import annotations

import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.agent import progress_mailbox as _mb
from qqtools.plugins.qexp.project.dependency_graph import DependencyEditRequest, DependencyGraphStore
from qqtools.plugins.qexp.project.task_cell import (
    TaskActor,
    TaskAggregate,
    TaskCellStore,
    TaskSchedulingState,
    TaskSpecRef,
)
from qqtools.plugins.qexp.project.tx import ProjectTx
from qqtools.plugins.qexp.projections import coverage as _cov
from qqtools.plugins.qexp.projections.coverage.cow_pages import candidate_dir_rel as _candidate_dir_rel
from qqtools.plugins.qexp.projections.dependencies import index as _dep_index
from qqtools.plugins.qexp.projections.ready import index as _ready_index
from qqtools.plugins.qexp.projections.runner import audit as _audit
from qqtools.plugins.qexp.projections.runner import handlers_lifecycle as _lifecycle
from qqtools.plugins.qexp.projections.runner.contracts import RunnerContext, WorkBudget

_UTC = datetime(2026, 12, 24, 22, 0, 0, tzinfo=UTC)
_UTC_STR = "2026-12-24T22:00:00Z"
_PROJECT_ID = kernel.ProjectId("proj-r6-c3")
_MACHINE_A = kernel.MachineName("m1")


def _actor(
    name: str = "m1",
    *,
    principal: kernel.PrincipalKind = kernel.PrincipalKind.LIVE_AGENT,
) -> kernel.VerifiedActor:
    caps = kernel.effective_capabilities(principal)
    return kernel.VerifiedActor(
        principal=principal,
        machine_name=kernel.MachineName(name),
        capabilities=caps,
        runtime_id=kernel.RuntimeId("a" * 64),
        executor_epoch=kernel.Epoch(1),
        registration_generation=kernel.Incarnation("reg-gen-1"),
    )


def _task_id(seed: int) -> kernel.TaskId:
    return kernel.TaskId.from_entropy(seed.to_bytes(8, "big"))


def _digest(label: str) -> kernel.Digest:
    return kernel.Digest(storage.canonical_json_digest({"label": label}))


def _runner_ctx(store: project.ProjectStore) -> RunnerContext:
    return RunnerContext(
        project_id=_PROJECT_ID,
        layout=store.layout,
        local_machine_name=_MACHINE_A,
        store=store,
        reader=store.reader,
        now_utc=lambda: _UTC,
    )


def _budget(
    *,
    items: int = 64,
    ops: int = 256,
    nbytes: int = 512 * 1024,
    soft_deadline_ms: int = 5000,
) -> WorkBudget:
    ticks = [0]

    def _clock() -> int:
        ticks[0] += 1000
        return ticks[0]

    return WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=items,
            operations_limit=ops,
            bytes_limit=nbytes,
            soft_deadline_ms=soft_deadline_ms,
            initial_batch_size=min(4, items),
        ),
        clock_ns=_clock,
    )


def _setup(tmp_path: Path):
    durable = storage.DurableStore()
    root = tmp_path / "shared" / ".qexp"
    store = project.ProjectStore(root, storage=durable, require_class_a_for_multiwriter=False)
    actor = _actor()
    store.initialize_project(actor=actor, project_id=_PROJECT_ID, updated_at=_UTC)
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
    return durable, store, task_store, ptx, dep_graph, actor


def _put_task(
    task_store: TaskCellStore,
    ptx: ProjectTx,
    task_id: kernel.TaskId,
    *,
    phase: str = "queued",
    depends_on: tuple[kernel.TaskId, ...] = (),
    tx_suffix: str = "init",
) -> TaskAggregate:
    tx_id = kernel.TxId(f"tx-{task_id.value}-{tx_suffix}")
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
        dependency_graph_rev=0,
        tx_decisions=project.TxDecisionTable(hot={}),
        phase_changed_at=_UTC_STR,
        created_at=_UTC_STR,
        updated_at=_UTC_STR,
    )
    res = task_store.publish_task_via_tx(
        ptx,
        task_id,
        expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
        tx_id=tx_id,
        build_update=lambda _cur: (agg, lambda: None, ()),
        actor=_actor(principal=kernel.PrincipalKind.CLI),
        updated_at=_UTC_STR,
    )
    assert res.outcome == "won"
    return agg


# ---------------------------------------------------------------------------
# T2-P1-1 (DependencyIndex): tight WorkBudget never writes partial spill run
# ---------------------------------------------------------------------------


def test_t2_p1_1_dependency_index_tight_budget_no_partial_spill_write(tmp_path: Path) -> None:
    durable, store, task_store, ptx, dep_graph, actor = _setup(tmp_path)
    prereq = _task_id(1)
    d1 = _task_id(2)
    d2 = _task_id(3)
    _put_task(task_store, ptx, prereq)
    _put_task(task_store, ptx, d1)
    _put_task(task_store, ptx, d2)
    cli = _actor(principal=kernel.PrincipalKind.CLI)
    dep_graph.edit_dependencies(
        DependencyEditRequest(task_id=d1, depends_on_task_ids=(prereq,)), actor=cli, updated_at=_UTC
    )
    dep_graph.edit_dependencies(
        DependencyEditRequest(task_id=d2, depends_on_task_ids=(prereq,)), actor=cli, updated_at=_UTC
    )

    shard_hex = _dep_index.dependency_shard_hex(prereq)
    idx = _dep_index.DependencyIndex(
        store.layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=store.locks,
        project_store=store,
    )

    first = idx.rebuild_shard_step(shard_hex, actor=actor, budget=_budget(ops=3, nbytes=512 * 1024))
    assert first.cursor is not None
    cursor = first.cursor
    assert cursor.phase == "scan_forward"

    scope = kernel.ScopeKey(f"dep:{shard_hex}")
    base_dir = _cov.default_leaf_base_dir(store.layout, scope)
    spill_dir = base_dir / _candidate_dir_rel(cursor.candidate.candidate_gen) / "spill"

    # With ops=4: read_graph(1) + read_edge_page(1) leaves rem_ops=2 -> must NOT read tombstone or write partial run.
    tight = idx.rebuild_shard_step(
        shard_hex,
        actor=actor,
        cursor=cursor,
        budget=_budget(ops=4, nbytes=512 * 1024),
    )
    assert tight.status == "budget_exhausted"
    assert tight.cursor == cursor
    assert not spill_dir.exists() or list(spill_dir.iterdir()) == []

    # Direct check on _write_spill_run: insufficient ops for pages + meta must fail before writing page 0.
    cow = idx._cow(scope)
    with pytest.raises(_cov.ProjectionUnavailableError) as exc_info:
        idx._write_spill_run(
            cow,
            cursor,
            0,
            [(prereq.value, d1.value)],
            budget=_budget(ops=1, nbytes=512 * 1024),
        )
    assert exc_info.value.reason is not None
    assert exc_info.value.reason.code == _cov.ProjectionReasonCode.BUDGET_EXHAUSTED.value
    assert not spill_dir.exists() or list(spill_dir.iterdir()) == []

    # Subsequent steps with ample budget complete cleanly with no AlreadyExistsError.
    cur = tight.cursor
    for _ in range(32):
        step = idx.rebuild_shard_step(shard_hex, actor=actor, cursor=cur, budget=_budget(ops=256, nbytes=512 * 1024))
        if step.status == "published":
            break
        cur = step.cursor
    else:
        raise AssertionError("DependencyIndex rebuild did not publish within 32 steps.")


def test_t2_p1_1_dependency_index_tight_byte_budget_makes_progress(tmp_path: Path) -> None:
    durable, store, task_store, ptx, dep_graph, actor = _setup(tmp_path)
    prereq = _task_id(51)
    d1 = _task_id(52)
    _put_task(task_store, ptx, prereq)
    _put_task(task_store, ptx, d1)
    cli = _actor(principal=kernel.PrincipalKind.CLI)
    dep_graph.edit_dependencies(
        DependencyEditRequest(task_id=d1, depends_on_task_ids=(prereq,)), actor=cli, updated_at=_UTC
    )
    shard_hex = _dep_index.dependency_shard_hex(prereq)
    idx = _dep_index.DependencyIndex(
        store.layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=store.locks,
        project_store=store,
    )
    # 72 KiB per step is above the realistic tombstone + minimal spill threshold (~9 KiB)
    # and must NOT livelock waiting for COW_PAGE_MAX_BYTES + tombstone headroom.
    cur = None
    for _ in range(40):
        step = idx.rebuild_shard_step(shard_hex, actor=actor, cursor=cur, budget=_budget(ops=16, nbytes=72 * 1024))
        if step.status == "published":
            break
        cur = step.cursor
    else:
        raise AssertionError("DependencyIndex rebuild livelocked under 72 KiB byte budget.")


def test_t2_p1_1_dependency_index_tight_parent_sub_budget_no_partial_spill(tmp_path: Path) -> None:
    durable, store, task_store, ptx, dep_graph, actor = _setup(tmp_path)
    prereq = _task_id(61)
    d1 = _task_id(62)
    _put_task(task_store, ptx, prereq)
    _put_task(task_store, ptx, d1)
    cli = _actor(principal=kernel.PrincipalKind.CLI)
    dep_graph.edit_dependencies(
        DependencyEditRequest(task_id=d1, depends_on_task_ids=(prereq,)), actor=cli, updated_at=_UTC
    )
    shard_hex = _dep_index.dependency_shard_hex(prereq)
    idx = _dep_index.DependencyIndex(
        store.layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=store.locks,
        project_store=store,
    )
    first = idx.rebuild_shard_step(shard_hex, actor=actor, budget=_budget(ops=3, nbytes=512 * 1024))
    assert first.cursor is not None
    cursor = first.cursor
    scope = kernel.ScopeKey(f"dep:{shard_hex}")
    base_dir = _cov.default_leaf_base_dir(store.layout, scope)
    spill_dir = base_dir / _candidate_dir_rel(cursor.candidate.candidate_gen) / "spill"
    cow = idx._cow(scope)

    # Generous child budget (16 ops), but parent only has 1 op left (15 pre-consumed) -> can_admit must reject.
    parent = _budget(ops=16, nbytes=512 * 1024)
    pre = parent.reserve(max_operations=15, max_bytes=1)
    assert pre is not None
    pre.commit(actual_operations=15, actual_bytes=1)
    child = parent.sub_budget()
    assert child.policy.operations_limit == 16
    with pytest.raises(_cov.ProjectionUnavailableError) as exc_info:
        idx._write_spill_run(cow, cursor, 0, [(prereq.value, d1.value)], budget=child)
    assert exc_info.value.reason is not None
    assert exc_info.value.reason.code == _cov.ProjectionReasonCode.BUDGET_EXHAUSTED.value
    assert not spill_dir.exists() or list(spill_dir.iterdir()) == []


# ---------------------------------------------------------------------------
# T2-P1-1 (ReadyIndex): tight WorkBudget never writes partial spill run
# ---------------------------------------------------------------------------


def test_t2_p1_1_ready_index_tight_budget_no_partial_spill_write(tmp_path: Path) -> None:
    durable, store, task_store, ptx, _dep_graph, actor = _setup(tmp_path)
    _put_task(task_store, ptx, _task_id(10))
    _put_task(task_store, ptx, _task_id(11))

    scope = kernel.ScopeKey("ready:machine.m1")
    ridx = _ready_index.ReadyIndex(
        store.layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=store.locks,
        project_store=store,
    )

    # Build a scan cursor by starting rebuild with minimal scan budget.
    init_res = ridx.rebuild_owner_step(
        scope, actor=actor, cursor=None, scan_batch_size=1, budget=_budget(ops=16, nbytes=512 * 1024)
    )
    assert init_res.cursor is not None
    cur = init_res.cursor
    if cur.phase != "scan":
        cur = _ready_index.ReadyRebuildCursor(
            phase="scan",
            owner_key=cur.owner_key,
            scope_evidence=cur.scope_evidence,
            candidate=cur.candidate,
            catalog_rev=cur.catalog_rev,
        )

    base_dir = _cov.default_leaf_base_dir(store.layout, scope)
    spill_dir = base_dir / _candidate_dir_rel(cur.candidate.candidate_gen) / "spill"

    existing_spill = sorted(p.name for p in spill_dir.iterdir()) if spill_dir.exists() else []

    # Tight budget (ops_limit=16, 13 pre-consumed -> remaining_ops=3): must yield before writing any spill page.
    tight_budget = _budget(ops=16, nbytes=512 * 1024)
    pre_res = tight_budget.reserve(max_operations=13, max_bytes=1)
    assert pre_res is not None
    pre_res.commit(actual_operations=13, actual_bytes=1)
    tight = ridx.rebuild_owner_step(scope, actor=actor, cursor=cur, budget=tight_budget)
    assert tight.status == "incomplete"
    assert tight.cursor == cur
    after_spill = sorted(p.name for p in spill_dir.iterdir()) if spill_dir.exists() else []
    assert after_spill == existing_spill

    # Parent sub_budget exhaustion right before spill writes: child has 16 ops, parent only has 3 ops left
    # (13 pre-consumed + 1 dir scan + 1 task read = 15 consumed, leaving 1 op < 2 needed for spill page + meta).
    fresh_cur = _ready_index.ReadyRebuildCursor(
        phase="scan",
        owner_key=cur.owner_key,
        scope_evidence=cur.scope_evidence,
        candidate=cur.candidate,
        catalog_rev=cur.catalog_rev,
        run_tail=cur.run_tail + 1,
    )
    parent = _budget(ops=16, nbytes=512 * 1024)
    pre = parent.reserve(max_operations=13, max_bytes=1)
    assert pre is not None
    pre.commit(actual_operations=13, actual_bytes=1)
    child = parent.sub_budget()
    assert child.policy.operations_limit == 16
    cow = ridx._cow(scope)
    sub_res = ridx._rebuild_step_scan(scope, fresh_cur, cow, actor=actor, budget=child, scan_batch_size=1)
    assert sub_res.status == "incomplete"
    assert sub_res.cursor == fresh_cur
    assert parent.snapshot().operations_consumed == 15
    after_sub_spill = sorted(p.name for p in spill_dir.iterdir()) if spill_dir.exists() else []
    assert after_sub_spill == existing_spill

    # Subsequent steps with ample budget complete cleanly with no AlreadyExistsError.
    cur = tight.cursor
    for _ in range(32):
        step = ridx.rebuild_owner_step(scope, actor=actor, cursor=cur, budget=_budget(ops=256, nbytes=512 * 1024))
        if step.status == "complete":
            break
        cur = step.cursor
    else:
        raise AssertionError("ReadyIndex rebuild did not complete within 32 steps.")


# ---------------------------------------------------------------------------
# T2-P1-2: _sweep_cow_pages continues when base_dir/manifests is missing
# ---------------------------------------------------------------------------


def test_t2_p1_2_sweep_cow_pages_missing_manifests_dir_continues_sweep(tmp_path: Path) -> None:
    durable, store, task_store, ptx, _dep_graph, actor = _setup(tmp_path)
    _put_task(task_store, ptx, _task_id(20))

    scope = kernel.ScopeKey("ready:machine.m1")
    ridx = _ready_index.ReadyIndex(
        store.layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=store.locks,
        project_store=store,
    )
    cur = None
    for _ in range(32):
        step = ridx.rebuild_owner_step(scope, actor=actor, cursor=cur, budget=_budget(ops=256, nbytes=512 * 1024))
        if step.status == "complete":
            break
        cur = step.cursor
    else:
        raise AssertionError("ReadyIndex rebuild did not complete.")

    base_dir = _cov.default_leaf_base_dir(store.layout, scope)
    assert not (base_dir / "manifests").exists()

    orphan = base_dir / "pages" / "orphan.old.json"
    orphan.parent.mkdir(parents=True, exist_ok=True)
    orphan.write_text("{}", encoding="utf-8")
    old_ts = _UTC.timestamp() - 3600.0
    os.utime(orphan, (old_ts, old_ts))

    ctx = _runner_ctx(store)
    cur_state: dict[str, Any] = {}
    deleted, more = _lifecycle._sweep_cow_pages(
        ctx,
        scope,
        durable,
        _budget(ops=256, nbytes=512 * 1024),
        grace_seconds=60.0,
        retain_manifests=2,
        scope_cursor=cur_state,
    )
    assert not more
    assert deleted >= 1
    assert not orphan.exists()


# ---------------------------------------------------------------------------
# T2-P2-2: Invalid page_index_mode raises ProjectionUnavailableError (not AttributeError)
# ---------------------------------------------------------------------------


def test_t2_p2_2_collect_live_cow_paths_invalid_mode_raises_projection_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    durable, store, _task_store, _ptx, _dep_graph, _actor_val = _setup(tmp_path)
    scope = kernel.ScopeKey("ready:machine.m1")
    base_dir = _cov.default_leaf_base_dir(store.layout, scope)
    cow = _cov.CowPageStore(
        base_dir,
        project_id=_PROJECT_ID,
        domain="ready",
        scope_key=scope,
        storage=durable,
    )
    monkeypatch.setattr(cow, "read_manifest", lambda *_a, **_kw: {"page_index_mode": "unknown_mode"})

    with pytest.raises(_cov.ProjectionUnavailableError) as exc_info:
        _lifecycle._collect_live_cow_paths_resumable(
            cow,
            "ready",
            "manifests/m0000000001.json",
            _digest("bad"),
            budget=_budget(),
            live=set(),
            state={},
            idx_key="page_ref_idx",
            ovf_key="pending_overflows",
        )
    assert exc_info.value.code == "corrupt_cow_manifest"
    assert exc_info.value.reason is not None
    assert exc_info.value.reason.code == _cov.ProjectionReasonCode.DIGEST_MISMATCH.value


# ---------------------------------------------------------------------------
# T2-P2-1: FullAuditCoordinator refreshes ready/owners dir stamp after rebuild
# ---------------------------------------------------------------------------


def test_t2_p2_1_audit_ready_rebuild_refreshes_owner_dir_stamp(tmp_path: Path) -> None:
    _durable, store, task_store, ptx, _dep_graph, _actor_val = _setup(tmp_path)
    _put_task(task_store, ptx, _task_id(30))
    cli = _actor(principal=kernel.PrincipalKind.CLI)

    owners_dir = store.layout.ready_indexes_dir / "owners"
    if owners_dir.exists():
        shutil.rmtree(owners_dir)
    owners_dir.mkdir(parents=True, exist_ok=True)
    scope = kernel.ScopeKey("ready:machine.m1")
    with (
        store.locks.shared(store.locks.schema_key(), create=False),
        store.locks.exclusive(store.locks.scope_key(scope)),
    ):
        store._services().scope_fences.mark_pending_pre_write(
            project.ScopeTouch(
                scope_key=scope,
                entity_kind="task",
                subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
                subject_id=_task_id(30).value,
                min_source_rev=1,
                op_kind="seed_dirty",
            ),
            tx_id=kernel.TxId("tx-ready-dirty"),
            updated_at=_UTC,
            actor=cli,
        )

    ctx = _runner_ctx(store)
    coord = _audit.FullAuditCoordinator()
    cursor = None
    rep = None
    for _ in range(200):
        rep = coord.advance(ctx, _budget(items=128, ops=512), actor=cli, cursor=cursor, repair_projections=True)
        if not rep.incomplete:
            break
        cursor = rep.next_cursor
    assert rep is not None and not rep.incomplete
    assert any(f.code == "projection_rebuilt" and f.target_id == "ready:machine.m1" for f in rep.findings)
    assert (owners_dir / "machine.m1").exists()
    changed_findings = [
        f for f in rep.findings if f.code == "directory_changed_during_audit" and f.target_id == "indexes/ready/owners"
    ]
    assert changed_findings == []


# ---------------------------------------------------------------------------
# T2-P2-3: Negative local_seq rejected as invalid_local_seq, never latches overflow
# ---------------------------------------------------------------------------


def test_t2_p2_3_progress_mailbox_negative_local_seq_not_overflow(tmp_path: Path) -> None:
    mb_path = tmp_path / _mb.PROGRESS_MAILBOX_FILENAME
    mb_path.write_text(
        json.dumps({"local_seq": -1, "step": 1}),
        encoding="utf-8",
    )
    tid = _task_id(40)
    aid = kernel.AttemptId(tid, 1)
    ref = _mb.LiveAttemptRef(
        project_id=_PROJECT_ID,
        task_id=tid,
        attempt_id=aid,
        fencing_token=kernel.FencingToken(1),
        mailbox_path=mb_path,
    )
    poller = _mb.ProgressMailboxReader(startup_sequence=1)
    samples = poller.poll_batch((ref,))
    assert samples == ()
    assert poller.last_errors[ref.attempt_key] == "invalid_local_seq"
    assert ref.attempt_key not in poller.halted_overflow_attempts
    assert not poller.halted_overflow
