"""Wave 10 Card C2 regression tests (T2-P0-1, T2-P0-4, T2-P1-1, T2-P1-2, T2-P2-2, T1-P0-1)."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.project.task_cell import (
    TaskActor,
    TaskAggregate,
    TaskCellStore,
    TaskSchedulingState,
    TaskSpecRef,
)
from qqtools.plugins.qexp.project.tx import ProjectTx
from qqtools.plugins.qexp.projections import coverage as _cov
from qqtools.plugins.qexp.projections.coverage.cow_pages import (
    COW_MANIFEST_MAX_BYTES,
    COW_PAGE_MAX_BYTES,
    CowCandidateBuilder,
    CowPageStore,
    candidate_dir_rel,
)
from qqtools.plugins.qexp.projections.dependencies import index as _dep_index
from qqtools.plugins.qexp.projections.dependencies.index import DependencyRebuildCursor, DependencyReverseEntry
from qqtools.plugins.qexp.projections.runner import ObligationRunner, RunnerContext
from qqtools.plugins.qexp.projections.runner import handlers_lifecycle as _lifecycle
from qqtools.plugins.qexp.projections.runner.contracts import ProgressScope, WaitScope, WorkBudget

_UTC = datetime(2026, 12, 25, 2, 0, 0, tzinfo=UTC)
_UTC_STR = "2026-12-25T02:00:00Z"
_PROJECT_ID = kernel.ProjectId("proj-r10-c2")
_MACHINE_A = kernel.MachineName("m1")
_SUB_BYTES = 123_264
_PARENT_BYTES = 262_144


def _actor() -> kernel.VerifiedActor:
    return kernel.VerifiedActor(
        principal=kernel.PrincipalKind.LIVE_AGENT,
        machine_name=_MACHINE_A,
        capabilities=kernel.effective_capabilities(kernel.PrincipalKind.LIVE_AGENT),
        runtime_id=kernel.RuntimeId("a" * 64),
        executor_epoch=kernel.Epoch(1),
        registration_generation=kernel.Incarnation("reg-gen-1"),
    )


def _cli_actor() -> kernel.VerifiedActor:
    return kernel.VerifiedActor(
        principal=kernel.PrincipalKind.CLI,
        machine_name=_MACHINE_A,
        capabilities=kernel.effective_capabilities(kernel.PrincipalKind.CLI),
        runtime_id=kernel.RuntimeId("a" * 64),
        executor_epoch=kernel.Epoch(1),
        registration_generation=kernel.Incarnation("reg-gen-1"),
    )


def _task_id(seed: int) -> kernel.TaskId:
    return kernel.TaskId.from_entropy(seed.to_bytes(8, "big"))


def _digest(label: str) -> kernel.Digest:
    return kernel.Digest(storage.canonical_json_digest({"label": label}))


def _budget(*, items: int = 64, ops: int = 256, bytes_limit: int = _PARENT_BYTES) -> WorkBudget:
    ticks = [0]

    def _clock() -> int:
        ticks[0] += 1000
        return ticks[0]

    return kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=items,
            operations_limit=ops,
            bytes_limit=bytes_limit,
            soft_deadline_ms=10_000,
        ),
        clock_ns=_clock,
    )


def _sub_budget(*, items: int = 64, ops: int = 256, nbytes: int = _SUB_BYTES) -> WorkBudget:
    parent = _budget(items=max(items * 2, 128), ops=max(ops * 2, 512), bytes_limit=_PARENT_BYTES)
    return parent.sub_budget(
        items_limit=items,
        operations_limit=ops,
        bytes_limit=nbytes,
        soft_deadline_ms=5_000,
    )


def _runner_ctx(store: project.ProjectStore) -> RunnerContext:
    return RunnerContext(
        project_id=_PROJECT_ID,
        layout=store.layout,
        store=store,
        reader=store.reader,
        local_machine_name=_MACHINE_A,
        now_utc=lambda: _UTC,
    )


def _setup_dep(tmp_path: Path):
    durable = storage.DurableStore()
    store = project.ProjectStore(tmp_path / ".qexp", storage=durable, require_class_a_for_multiwriter=False)
    actor = _actor()
    store.initialize_project(actor=actor, project_id=_PROJECT_ID, updated_at=_UTC)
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
    dep_idx = _dep_index.DependencyIndex(
        store.layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=store.locks,
        reader=store.reader,
        project_store=store,
    )
    return durable, store, task_store, ptx, fences, dep_idx, actor


def _put_task(task_store: TaskCellStore, ptx: ProjectTx, task_id: kernel.TaskId) -> TaskAggregate:
    agg = TaskAggregate(
        task_id=task_id,
        name=f"t-{task_id.value}",
        group_name=None,
        phase="queued",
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
        depends_on_task_ids=(),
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
        tx_id=kernel.TxId(f"tx-{task_id.value}-init"),
        build_update=lambda _cur: (agg, lambda: None, ()),
        actor=_cli_actor(),
        updated_at=_UTC_STR,
    )
    assert res.outcome == "won"
    return agg


# ---------------------------------------------------------------------------
# T2-P0-1: ObligationRunner vs handle_projection_repair headroom dead-zone
# ---------------------------------------------------------------------------


def test_t2_p0_1_runner_yields_winner_cont_when_phase1_consumes_140k_for_projection_repair(
    tmp_path: Path,
) -> None:
    """When Phase 1 consumes ~140 KiB of a 256 KiB budget, runner preserves winner_cont instead of dead-zoning."""
    durable = storage.DurableStore()
    store = project.ProjectStore(tmp_path / ".qexp", storage=durable, require_class_a_for_multiwriter=False)
    actor = _actor()
    store.initialize_project(actor=actor, project_id=_PROJECT_ID, updated_at=_UTC)

    tid = _task_id(101)
    scope = _dep_index.dependency_shard_scope_key(tid)
    obl_store = project.ObligationStore(store.layout, storage=durable, locks=store.locks)
    enq = obl_store.enqueue_obligation(
        obligation_id=kernel.OperationId("obl-r10-deadzone"),
        obligation_kind="projection_repair",
        target_id=scope.value,
        tx_id=kernel.TxId("tx-r10-deadzone"),
        actor=actor,
        phase="init",
        payload={"scope_key": scope.value, "scope_incarnation": "inc-dep-1"},
        created_at=_UTC,
        due_at=_UTC,
    )
    assert enq.record is not None
    ctx = _runner_ctx(store)
    runner = ObligationRunner()

    # Simulate Phase 1 having consumed 140 KiB before calling Phase 2 (leaving ~116 KiB < 192 KiB).
    b1 = _budget(items=64, ops=256, bytes_limit=256 * 1024)
    res_sim = b1.reserve(max_operations=2, max_bytes=140 * 1024)
    assert res_sim is not None
    b1.commit(res_sim, actual_operations=2, actual_bytes=140 * 1024)

    rep1 = runner.advance_step(ctx, b1, actor=actor)
    assert rep1.wait_scope is WaitScope.BUDGET_EXHAUSTED
    assert rep1.select_continuation is not None
    assert rep1.expected_key is not None
    assert rep1.expected_key.obligation_id == kernel.OperationId("obl-r10-deadzone")

    # Turn 2 resumes directly from winner_cont with fresh 256 KiB budget and makes shared forward progress!
    b2 = _budget(items=64, ops=256, bytes_limit=256 * 1024)
    rep2 = runner.advance_step(ctx, b2, actor=actor, select_continuation=rep1.select_continuation)
    assert rep2.obligation_id == kernel.OperationId("obl-r10-deadzone")
    assert rep2.progress_scope is ProgressScope.SHARED
    assert rep2.shared_write_committed is True


# ---------------------------------------------------------------------------
# T2-P0-4: Compact dir_index & multi-ref 2-turn base_pending split
# ---------------------------------------------------------------------------


def test_t2_p0_4_compact_dir_index_and_multiref_base_pending_under_123k(tmp_path: Path) -> None:
    """Compact dir_index keeps manifest near 65 KiB finalizable under sub_bytes=123_264 and packs multi-refs."""
    durable = storage.DurableStore()
    scope = kernel.ScopeKey("dep:00")
    cow = CowPageStore(
        tmp_path / "dep00",
        project_id=_PROJECT_ID,
        domain="dependency",
        scope_key=scope,
        storage=durable,
    )
    builder = CowCandidateBuilder(cow)
    state = builder.begin(
        incarnation="inc-r10-c2",
        target_rev=1,
        source_evidence_digest=_digest("ev"),
        source_scope_rev=0,
        candidate_gen="cand-1-aabbccddeeff",
    )

    # Append 64 leaf pages with keys large enough that dir 0 fills by bytes (no tail-extension),
    # verifying compact 6-element list entries in dir_index.
    for i in range(64):
        key = (f"k{i:04d}-" + ("x" * 160),)
        step = builder.append_page(
            state,
            entries=[{"k": key[0]}],
            min_key=key,
            max_key=key,
        )
        assert step.committed
        state = step.state

    # Checkpoint first 20 pages without tail-extension, then finalize remaining 44 pages.
    cur = state
    s0 = builder._checkpoint_next_dir_node(
        cur, chunk_size=20, budget=_sub_budget(items=64, ops=256, nbytes=_SUB_BYTES), max_bytes=COW_MANIFEST_MAX_BYTES
    )
    cur = s0.state
    idx0_data = json.loads((cow._base_dir / builder._resolve_dir_index_rel(cur)).read_text(encoding="utf-8"))
    assert len(idx0_data["dir_refs"]) == 1
    assert isinstance(idx0_data["dir_refs"][0], list) and len(idx0_data["dir_refs"][0]) == 6

    turns = 0
    while not cur.is_finalized:
        turns += 1
        assert turns < 80, "CowCandidateBuilder livelocked!"
        fin = builder.finalize_manifest(
            cur,
            extra_fields={"covered_graph_rev": 1, "entry_count": cur.entries_written, "deletion_floors": {}},
            budget=_sub_budget(items=64, ops=256, nbytes=_SUB_BYTES),
            max_bytes=COW_MANIFEST_MAX_BYTES,
            checkpoint_refs=32,
        )
        cur = fin.state

    assert cur.is_finalized
    assert cur.dirs_written >= 1
    idx_final = json.loads((cow._base_dir / builder._resolve_dir_index_rel(cur)).read_text(encoding="utf-8"))
    assert all(isinstance(entry, list) and len(entry) in (6, 7) for entry in idx_final["dir_refs"])

    # Seed 25 distinct standard dir nodes with long keys so prev_idx > 10 KiB triggers the 2-turn base_pending split.
    state2 = builder.begin(
        incarnation="inc-r10-c2b",
        target_rev=1,
        source_evidence_digest=_digest("ev2"),
        source_scope_rev=0,
        candidate_gen="cand-2-aabbccddeeff",
    )
    for i in range(31):
        key = (f"m{i:04d}-" + ("y" * 200),)
        payload = [{"k": key[0], "pad": "z" * (8_000 if i >= 25 else 10)}]
        state2 = builder.append_page(state2, entries=payload, min_key=key, max_key=key).state
    dir_refs_compact: list[list[object]] = []
    dir_chain = _cow_mod_init = kernel.Digest("0" * 64)
    page_chain = _cow_mod_init
    for i in range(25):
        p_rel = _cov.cow_pages.candidate_page_rel(state2.candidate_gen, i, 1)
        env, _ = cow.read_page_measured(p_rel)
        pref = _cov.CowPageRef(p_rel, env.page_rev, env.min_key, env.max_key, env.entry_count, env.content_digest)
        page_chain = _cov.cow_pages._chain_page_ref_digest(page_chain, pref)
        d_rel = _cov.cow_pages.candidate_dir_node_rel(state2.candidate_gen, i, 1)
        dref = cow.write_dir_node(incarnation="inc-r10-c2b", dir_rev=1, dir_index=i, page_refs=[pref], rel_path=d_rel)
        dir_chain = _cov.cow_pages._chain_dir_ref_digest(dir_chain, dref)
        dir_refs_compact.append(
            _cov.cow_pages._encode_dir_index_entry(dref, candidate_gen=state2.candidate_gen, target_rev=1)
        )
    idx_rel2 = _cov.cow_pages.candidate_dir_index_rel(state2.candidate_gen, 25)
    idx_bytes2 = storage.canonical_json_bytes(
        {
            "dir_refs": dir_refs_compact,
            "dir_refs_chain_digest": dir_chain.value,
            "page_refs_chain_digest": page_chain.value,
            "page_count": 25,
            "entry_count": 25,
            "last_max_key": [f"m{24:04d}-" + ("y" * 200)],
        },
        record_type="cow_dir_index",
    )
    cow._write(idx_rel2, idx_bytes2)
    state2 = replace(
        state2,
        dirs_written=25,
        pages_checkpointed=25,
        dir_refs_chain_digest=dir_chain,
    )

    # Force 2-turn base_pending branch by passing a budget strictly below 2*prev_idx + first_leaf + 6144,
    # while still giving Turn 2 enough headroom for > 1 compact ref.
    prev_bytes = len(idx_bytes2)
    assert prev_bytes > 10_000
    tight_budget = _sub_budget(ops=32, nbytes=2 * prev_bytes + 12_000)
    t1 = builder._checkpoint_next_dir_node(state2, chunk_size=6, budget=tight_budget, max_bytes=COW_MANIFEST_MAX_BYTES)
    assert t1.exhausted_reason is kernel.ExhaustionReason.BYTES
    v_rel = builder._dir_verify_rel(state2.candidate_gen, state2.dirs_written)
    v_data = json.loads((cow._base_dir / v_rel).read_text(encoding="utf-8"))
    assert v_data.get("base_pending") is True
    assert v_data["target_len"] > 1, f"Expected multi-ref base_pending split, got {v_data['target_len']}"

    # Turn 2 finishes cleanly without re-reading leaves.
    t2 = builder._checkpoint_next_dir_node(
        state2, chunk_size=6, budget=_sub_budget(ops=32, nbytes=_SUB_BYTES), max_bytes=COW_MANIFEST_MAX_BYTES
    )
    assert t2.exhausted_reason is None
    assert t2.state.dirs_written == 26
    assert t2.state.pages_checkpointed == 25 + v_data["target_len"]


# ---------------------------------------------------------------------------
# T2-P1-1 & T2-P2-2: DependencyIndex verify_ovf_rel resume skips manifest/leaf
# ---------------------------------------------------------------------------


def test_t2_p1_1_verify_ovf_rel_resume_skips_manifest_and_leaf_reread(tmp_path: Path) -> None:
    """When resuming with verify_ovf_rel set, publish phase verifies overflow directly with 0 manifest/leaf reads."""
    _durable, store, task_store, ptx, fences, dep_idx, actor = _setup_dep(tmp_path)
    prereq = _task_id(401)
    _put_task(task_store, ptx, prereq)
    scope = _dep_index.dependency_shard_scope_key(prereq)
    hx = scope.value.removeprefix("dep:")
    cow = dep_idx._cow(scope)
    builder = CowCandidateBuilder(cow)
    graph = store.reader.read_dependency_graph(ensure_durable=True)
    ev = fences.capture_scope_evidence((scope,), ensure_durable=True)[0]
    cand = builder.begin(
        incarnation="inc-r10-ovf-res",
        target_rev=1,
        source_evidence_digest=ev.digest(),
        source_scope_rev=ev.rev,
        candidate_gen="cand-1-123456abcdef",
    )
    cur = DependencyRebuildCursor(
        shard_hex=hx,
        phase="emit_pages",
        graph_rev=graph.graph_rev,
        graph_incarnation=graph.cell_incarnation,
        scope_evidence=ev,
        candidate=cand,
    )
    # Write a 2-hop overflow chain and finalize a candidate manifest.
    c1_rel, c1_dig = dep_idx._write_ovf_chunk(
        cow, cur, prereq, [prereq.value], next_rel=None, next_dig=None, chunk_idx=1, budget=None
    )
    c0_rel, c0_dig = dep_idx._write_ovf_chunk(
        cow, cur, prereq, [prereq.value], next_rel=c1_rel, next_dig=c1_dig, chunk_idx=0, budget=None
    )
    rev_entry = DependencyReverseEntry(
        prereq, graph.graph_rev, 1, 0, (), overflow_page_rel=c0_rel, overflow_page_digest=c0_dig
    ).to_dict()
    appended = builder.append_page(
        cand, entries=[rev_entry], min_key=(prereq.value,), max_key=(prereq.value,), max_bytes=COW_PAGE_MAX_BYTES
    )
    fin = builder.finalize_manifest(
        appended.state,
        extra_fields={"covered_graph_rev": graph.graph_rev, "entry_count": 1, "deletion_floors": {}},
    )
    assert fin.committed
    resume_cur = DependencyRebuildCursor(
        shard_hex=hx,
        phase="publish",
        graph_rev=graph.graph_rev,
        graph_incarnation=graph.cell_incarnation,
        scope_evidence=ev,
        candidate=fin.state,
        entry_count=1,
        verify_page_idx=0,
        verify_ovf_entry_idx=0,
        verify_ovf_rel=c1_rel,
        verify_ovf_digest=c1_dig.value,
        verify_ovf_hops=1,
    )
    orig_read_manifest = cow.read_manifest_measured
    manifest_reads_completed: list[str] = []

    def _spy_manifest(rel: str, *args, **kwargs):
        out = orig_read_manifest(rel, *args, **kwargs)
        manifest_reads_completed.append(rel)
        return out

    with patch.object(CowPageStore, "read_manifest_measured", side_effect=_spy_manifest):
        # Provide ops=2: op1=live_graph, op2=c1_rel; manifest read is rejected by budget with 0 disk I/O!
        step = dep_idx.rebuild_shard_step(
            hx,
            actor=actor,
            cursor=resume_cur,
            budget=_sub_budget(ops=2, nbytes=16 * 1024),
            updated_at=_UTC,
        )
    assert step.status == "in_progress"
    assert step.cursor is not None
    assert step.cursor.verify_ovf_rel is None
    assert step.cursor.verify_ovf_entry_idx == 1
    assert step.cursor.verify_ovf_hops == 0
    assert manifest_reads_completed == []


# ---------------------------------------------------------------------------
# T2-P1-2: _sweep_cow_pages protects active dep_overflow with grace_seconds=0
# ---------------------------------------------------------------------------


def test_t2_p1_2_sweep_protects_active_dep_overflow_with_zero_grace_and_long_emit(tmp_path: Path) -> None:
    """Active candidate dep_overflow is protected even with grace_seconds=0.0 or when cand_dir itself is old."""
    _durable, store, _task_store, _ptx, _fences, dep_idx, actor = _setup_dep(tmp_path)
    durable = _durable
    tid = _task_id(501)
    scope = _dep_index.dependency_shard_scope_key(tid)
    dep_idx.rebuild_shard(scope.value.removeprefix("dep:"), actor=actor, updated_at=_UTC)

    base_dir = _cov.default_leaf_base_dir(store.layout, scope)
    cand_gen = "cand-1-abcdef012345"
    cand_dir = base_dir / candidate_dir_rel(cand_gen)
    cand_pages = cand_dir / "pages"
    cand_pages.mkdir(parents=True, exist_ok=True)
    ovf_file = base_dir / "pages" / f"dep_overflow.{tid.value}.{cand_gen}.0000.json"
    ovf_file.parent.mkdir(parents=True, exist_ok=True)
    ovf_file.write_text("{}", encoding="utf-8")

    # Case A: grace_seconds=0.0 with fresh cand_dir -> MUST be protected!
    now_ts = _UTC.timestamp()
    old_ts = now_ts - 3600.0
    os.utime(ovf_file, (old_ts, old_ts))
    os.utime(cand_dir, (now_ts, now_ts))
    os.utime(cand_pages, (now_ts, now_ts))
    ctx = _runner_ctx(store)
    deleted, exhausted = _lifecycle._sweep_cow_pages(
        ctx, scope, durable, _budget(items=64, ops=256), grace_seconds=0.0, retain_manifests=2
    )
    assert not exhausted
    assert deleted == 0
    assert ovf_file.exists()

    # Case B: cand_dir aged >60s, but cand_dir/pages touched recently (long emit_reverse) -> MUST be protected!
    os.utime(cand_dir, (old_ts, old_ts))
    os.utime(cand_pages, (now_ts, now_ts))
    deleted2, exhausted2 = _lifecycle._sweep_cow_pages(
        ctx, scope, durable, _budget(items=64, ops=256), grace_seconds=60.0, retain_manifests=2
    )
    assert not exhausted2
    assert deleted2 == 0
    assert ovf_file.exists()

    # Case C: both cand_dir and cand_dir/pages aged 3600s (abandoned) -> MUST be reclaimed!
    os.utime(cand_pages, (old_ts, old_ts))
    deleted3, exhausted3 = _lifecycle._sweep_cow_pages(
        ctx, scope, durable, _budget(items=64, ops=256), grace_seconds=60.0, retain_manifests=2
    )
    assert not exhausted3
    assert deleted3 >= 1
    assert not ovf_file.exists()


# ---------------------------------------------------------------------------
# T1-P0-1: Standalone DependencyIndex rebuild clears unborn dependency intent
# ---------------------------------------------------------------------------


def test_t1_p0_1_standalone_dependency_rebuild_clears_unborn_intent(tmp_path: Path) -> None:
    """Standalone DependencyIndex.rebuild_shard clears unborn dependency intents (min_source_rev > graph_rev)."""
    _durable, store, _task_store, _ptx, fences, dep_idx, actor = _setup_dep(tmp_path)
    tid = _task_id(601)
    scope = _dep_index.dependency_shard_scope_key(tid)
    hx = scope.value.removeprefix("dep:")
    # Seed initial shard manifest at rev 1.
    dep_idx.rebuild_shard(hx, actor=actor, updated_at=_UTC)

    # Register an unborn dependency intent whose min_source_rev (99) > graph_rev (0).
    unborn_tx = kernel.TxId("tx-unborn-dep-0001")
    with store.locks.acquire_specs(
        (
            project.LockSpec(store.locks.schema_key(), "shared"),
            project.LockSpec(store.locks.scope_key(scope), "exclusive", create=True),
        )
    ):
        fences.mark_pending_pre_write(
            project.ScopeTouch(
                scope_key=scope,
                entity_kind="dependency",
                subject_kind=None,
                subject_id=tid.value,
                min_source_rev=99,
                expected_graph_rev=99,
                op_kind="dependency_update",
                permanent_delete=False,
            ),
            tx_id=unborn_tx,
            actor=actor,
            updated_at=_UTC,
        )

    fence_before = store.reader.read_scope_fence(scope, ensure_durable=True)
    assert fence_before is not None and not fence_before.pending_empty

    # Standalone rebuild proves the intent is unborn under 10(SH)->30(EX) and clears it!
    dep_idx.rebuild_shard(hx, actor=actor, updated_at=_UTC)
    fence_after = store.reader.read_scope_fence(scope, ensure_durable=True)
    assert fence_after is not None
    assert fence_after.pending_empty
    assert fence_after.covered_rev >= fence_after.rev.value


def test_t2_p0_4_tail_extended_near_65k_manifest_finalizes_under_123k(tmp_path: Path) -> None:
    """Compact 7-element encoding for tail-extended .pXXXXXX dir nodes finalizes near-65-KiB manifest under 123_264."""
    durable = storage.DurableStore()
    scope = kernel.ScopeKey("dep:00")
    cow = CowPageStore(
        tmp_path / "dep00-ext",
        project_id=_PROJECT_ID,
        domain="dependency",
        scope_key=scope,
        storage=durable,
    )
    builder = CowCandidateBuilder(cow)
    state = builder.begin(
        incarnation="inc-r10-ext",
        target_rev=1,
        source_evidence_digest=_digest("ev-ext"),
        source_scope_rev=0,
        candidate_gen="cand-9-aabbccddeeff",
    )
    num_dirs = 80
    for i in range(num_dirs):
        key = (f"e{i:04d}-" + ("z" * 220),)
        state = builder.append_page(state, entries=[{"k": key[0]}], min_key=key, max_key=key).state

    # Seed num_dirs - 1 extended (.pXXXXXX) dir nodes into a compact dir_index.
    dir_refs_compact: list[list[object]] = []
    dir_chain = kernel.Digest("0" * 64)
    page_chain = kernel.Digest("0" * 64)
    for i in range(num_dirs - 1):
        p_rel = _cov.cow_pages.candidate_page_rel(state.candidate_gen, i, 1)
        env, _ = cow.read_page_measured(p_rel)
        pref = _cov.CowPageRef(p_rel, env.page_rev, env.min_key, env.max_key, env.entry_count, env.content_digest)
        page_chain = _cov.cow_pages._chain_page_ref_digest(page_chain, pref)
        end_p = i + 1
        d_rel = _cov.cow_pages._candidate_dir_node_ext_rel(state.candidate_gen, i, end_p, 1)
        dref = cow.write_dir_node(incarnation="inc-r10-ext", dir_rev=1, dir_index=i, page_refs=[pref], rel_path=d_rel)
        dir_chain = _cov.cow_pages._chain_dir_ref_digest(dir_chain, dref)
        encoded = _cov.cow_pages._encode_dir_index_entry(dref, candidate_gen=state.candidate_gen, target_rev=1)
        assert isinstance(encoded, list) and len(encoded) == 7
        dir_refs_compact.append(encoded)
    idx_rel = _cov.cow_pages._candidate_dir_index_ext_rel(state.candidate_gen, num_dirs - 1, num_dirs - 1)
    idx_bytes = storage.canonical_json_bytes(
        {
            "dir_refs": dir_refs_compact,
            "dir_refs_chain_digest": dir_chain.value,
            "page_refs_chain_digest": page_chain.value,
            "page_count": num_dirs - 1,
            "entry_count": num_dirs - 1,
            "last_max_key": [f"e{num_dirs - 2:04d}-" + ("z" * 220)],
        },
        record_type="cow_dir_index",
    )
    cow._write(idx_rel, idx_bytes)
    cur = replace(
        state,
        dirs_written=num_dirs - 1,
        pages_checkpointed=num_dirs - 1,
        dir_refs_chain_digest=dir_chain,
    )

    turns = 0
    while not cur.is_finalized:
        turns += 1
        assert turns < 20, "Tail-extended near-65-KiB finalize livelocked!"
        fin = builder.finalize_manifest(
            cur,
            extra_fields={"covered_graph_rev": 1, "entry_count": cur.entries_written, "deletion_floors": {}},
            budget=_sub_budget(items=64, ops=64, nbytes=_SUB_BYTES),
            max_bytes=COW_MANIFEST_MAX_BYTES,
            checkpoint_refs=4,
        )
        cur = fin.state
    assert cur.is_finalized
    assert cur.manifest_path is not None
    manifest_size = os.stat(cow._base_dir / cur.manifest_path).st_size
    assert manifest_size > 50_000
    assert manifest_size <= COW_MANIFEST_MAX_BYTES
    assert len(idx_bytes) < manifest_size
    assert len(idx_bytes) + manifest_size < _SUB_BYTES
