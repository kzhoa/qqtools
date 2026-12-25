"""Wave 11 Card C2 regression tests (T2-P0-1, T2-P0-2, T2-P0-4, T2-P0-5, T2-P1-1, T2-P2-1, T2-P2-3)."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import pytest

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
from qqtools.plugins.qexp.projections.coverage import cow_pages as _cow_mod
from qqtools.plugins.qexp.projections.coverage.cow_pages import (
    COW_MANIFEST_MAX_BYTES,
    COW_PAGE_MAX_BYTES,
    CowCandidateBuilder,
    CowDirRef,
    CowPageRef,
    CowPageStore,
    _chain_dir_ref_digest,
    _chain_page_ref_digest,
    _encode_dir_index_entry,
    _initial_chain_digest,
    candidate_dir_index_rel,
    candidate_dir_node_rel,
    candidate_page_rel,
)
from qqtools.plugins.qexp.projections.dependencies import index as _dep_index
from qqtools.plugins.qexp.projections.dependencies.index import DependencyRebuildCursor, DependencyReverseEntry
from qqtools.plugins.qexp.projections.runner import ObligationRunner, RunnerContext
from qqtools.plugins.qexp.projections.runner.contracts import ProgressScope, WaitScope, WorkBudget

_UTC = datetime(2026, 12, 25, 2, 0, 0, tzinfo=UTC)
_UTC_STR = "2026-12-25T02:00:00Z"
_PROJECT_ID = kernel.ProjectId("proj-r11-c2")
_MACHINE_A = kernel.MachineName("m1")
_SUB_BYTES = 123_264
_SUB_96K = 96 * 1024  # 98_304
_PARENT_BYTES = 512 * 1024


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


def _cow_store(tmp_path: Path, name: str = "dep:00") -> CowPageStore:
    durable = storage.DurableStore()
    return CowPageStore(
        tmp_path / "cow",
        project_id=_PROJECT_ID,
        domain="dependency",
        scope_key=kernel.ScopeKey(name),
        storage=durable,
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
# T2-P0-1: CowPageStore._write AlreadyExistsError single reserve/commit
# ---------------------------------------------------------------------------


def test_t2_p0_1_cow_write_already_exists_64k_manifest_under_123k_no_double_commit(tmp_path: Path) -> None:
    cow = _cow_store(tmp_path)
    payload = b"{" + b'"x":"' + b"a" * (64 * 1024 - 8) + b'"}'
    assert len(payload) == 64 * 1024
    rel = "manifests/m0000000001.json"

    # First write creates the file.
    cow._write(rel, payload, budget=_sub_budget(nbytes=_SUB_BYTES))

    # Replay hits AlreadyExistsError: must commit exactly 1 * len(payload) and 1 op.
    b = _sub_budget(nbytes=_SUB_BYTES)
    cow._write(rel, payload, budget=b)
    snap = b.snapshot()
    assert snap.bytes_consumed == len(payload)
    assert snap.bytes_reserved == 0
    assert snap.operations_consumed == 1
    assert snap.operations_reserved == 0


def test_t2_p0_1_cow_write_already_exists_56k_page_under_96k_no_double_commit(tmp_path: Path) -> None:
    cow = _cow_store(tmp_path)
    payload = b"{" + b'"p":"' + b"b" * (56 * 1024 - 8) + b'"}'
    assert len(payload) == 56 * 1024
    rel = "pages/p0000000001.json"

    cow._write(rel, payload, budget=_sub_budget(nbytes=_SUB_96K))

    b = _sub_budget(nbytes=_SUB_96K)
    cow._write(rel, payload, budget=b)
    snap = b.snapshot()
    assert snap.bytes_consumed == len(payload)
    assert snap.bytes_reserved == 0
    assert snap.operations_consumed == 1
    assert snap.operations_reserved == 0


# ---------------------------------------------------------------------------
# T2-P0-2 + T2-P2-1 + T2-P2-3: CowCandidateBuilder Turn-1/Turn-2 & cleanups
# ---------------------------------------------------------------------------


def _seed_candidate_with_prev_idx(
    cow: CowPageStore,
    *,
    target_prev_idx_bytes: int,
    num_new_pages: int = 4,
):
    builder = CowCandidateBuilder(cow)
    inc = "cow-r11-test"
    ev_dig = _digest("ev-r11")
    state = builder.begin(
        incarnation=inc,
        target_rev=1,
        source_evidence_digest=ev_dig,
        source_scope_rev=1,
    )

    # Create a real previous dir_node (index 0) and pad key length so dir_index_1 reaches target size.
    dir_refs: list[CowDirRef] = []
    dir_chain = _initial_chain_digest()
    page_chain = _initial_chain_digest()
    d_idx = 0
    p_idx = 0
    while True:
        dummy_dref = CowDirRef(
            dir_path=candidate_dir_node_rel(state.candidate_gen, d_idx, state.target_rev),
            dir_rev=state.target_rev,
            min_key=(f"k{d_idx:04d}-" + "p" * 180,),
            max_key=(f"k{d_idx:04d}-" + "q" * 180,),
            entry_count=1,
            page_count=1,
            content_digest=_digest(f"d-{d_idx}"),
        )
        dir_refs.append(dummy_dref)
        dir_chain = _chain_dir_ref_digest(dir_chain, dummy_dref)
        d_idx += 1
        encoded = storage.canonical_json_bytes(
            {
                "dir_refs": [
                    _encode_dir_index_entry(d, candidate_gen=state.candidate_gen, target_rev=state.target_rev)
                    for d in dir_refs
                ],
                "dir_refs_chain_digest": dir_chain.value,
                "page_refs_chain_digest": page_chain.value,
                "page_count": d_idx,
                "entry_count": d_idx,
                "last_max_key": list(dir_refs[-1].max_key),
            },
            record_type="cow_dir_index",
        )
        if len(encoded) >= target_prev_idx_bytes:
            break

    idx_rel = candidate_dir_index_rel(state.candidate_gen, d_idx)
    cow._write(idx_rel, encoded)

    # Write real candidate leaf pages for the next dir_node.
    start_p = d_idx
    p_idx = start_p
    for i in range(num_new_pages):
        key = (f"z{i:04d}",)
        cow.write_page(
            incarnation=inc,
            page_rev=state.target_rev,
            page_index=p_idx,
            entries=[{"k": key[0]}],
            min_key=key,
            max_key=key,
            rel_path=candidate_page_rel(state.candidate_gen, p_idx, state.target_rev),
            max_bytes=COW_PAGE_MAX_BYTES,
        )
        p_idx += 1

    state = replace(
        state,
        pages_written=p_idx,
        entries_written=p_idx,
        dirs_written=d_idx,
        pages_checkpointed=start_p,
        dir_refs_chain_digest=dir_chain,
        page_refs_chain_digest=page_chain,
        last_max_key=dir_refs[-1].max_key,
    )
    return builder, state, len(encoded)


@pytest.mark.parametrize(
    ("prev_idx_bytes", "budget_bytes"),
    [
        (46_000, _SUB_96K),
        (50_000, _SUB_BYTES),
    ],
)
def test_t2_p0_2_turn1_turn2_base_pending_converges_without_livelock(
    tmp_path: Path, prev_idx_bytes: int, budget_bytes: int
) -> None:
    cow = _cow_store(tmp_path)
    builder, state, actual_prev_bytes = _seed_candidate_with_prev_idx(
        cow, target_prev_idx_bytes=prev_idx_bytes, num_new_pages=8
    )
    assert actual_prev_bytes >= prev_idx_bytes

    start_dirs = state.dirs_written
    cur = state
    for _ in range(12):
        b = _sub_budget(ops=32, nbytes=budget_bytes)
        res = builder._checkpoint_next_dir_node(cur, chunk_size=16, budget=b, max_bytes=COW_MANIFEST_MAX_BYTES)
        cur = res.state
        if cur.dirs_written > start_dirs:
            break
    assert cur.dirs_written == start_dirs + 1
    assert cur.pages_checkpointed > state.pages_checkpointed


def test_t2_p2_1_extending_tail_checks_byte_headroom(tmp_path: Path) -> None:
    cow = _cow_store(tmp_path)
    builder = CowCandidateBuilder(cow)
    inc = "cow-r11-ext"
    state = builder.begin(
        incarnation=inc,
        target_rev=1,
        source_evidence_digest=_digest("ev-ext"),
        source_scope_rev=1,
    )
    # Write 2 pages and checkpoint page 0 (dirs_written=1, pages_checkpointed=1).
    for i in range(2):
        k = (f"k{i:04d}",)
        cow.write_page(
            incarnation=inc,
            page_rev=1,
            page_index=i,
            entries=[{"k": k[0]}],
            min_key=k,
            max_key=k,
            rel_path=candidate_page_rel(state.candidate_gen, i, 1),
            max_bytes=COW_PAGE_MAX_BYTES,
        )
    state = replace(state, pages_written=2, entries_written=2)
    res1 = builder._checkpoint_next_dir_node(
        state, chunk_size=1, budget=_sub_budget(), max_bytes=COW_MANIFEST_MAX_BYTES
    )
    assert res1.state.dirs_written == 1
    assert res1.state.pages_checkpointed == 1

    # Enter extending_tail=True and hit line 2007's pair byte headroom check
    # (remaining_bytes < needed_pair_bytes) without creating v_rel.
    orig_read_page = cow.read_page_measured

    def _read_page_leaving_tight_headroom(rel_path, *args, **kwargs):
        out = orig_read_page(rel_path, *args, **kwargs)
        # Consume just enough budget so remaining < needed_pair_bytes at line 2007.
        rem = _cow_mod.effective_remaining_bytes(tight)
        burn = max(0, rem - 2_000)
        if burn > 0:
            r = tight.reserve(max_operations=1, max_bytes=burn)
            assert r is not None
            tight.commit(r, actual_operations=1, actual_bytes=burn)
        return out

    tight = _sub_budget(ops=16, nbytes=_SUB_96K)
    with patch.object(cow, "read_page_measured", side_effect=_read_page_leaving_tight_headroom):
        res2 = builder._checkpoint_next_dir_node(
            res1.state, chunk_size=1, budget=tight, max_bytes=COW_MANIFEST_MAX_BYTES
        )
    assert res2.committed is False
    assert res2.state.pages_checkpointed == 1
    assert res2.exhausted_reason is kernel.ExhaustionReason.BYTES
    v_rel = builder._dir_verify_rel(res1.state.candidate_gen, res1.state.dirs_written)
    assert not (cow._base_dir / v_rel).exists()


def test_t2_p2_3_decode_dir_index_entry_wraps_validation_error() -> None:
    with pytest.raises(_cov.ProjectionUnavailableError):
        _cow_mod._decode_dir_index_entry(
            ["not-an-int", ["a"], ["b"], 1, 1, "0" * 64],
            candidate_gen="cg-1",
            target_rev=1,
        )
    with pytest.raises(_cov.ProjectionUnavailableError):
        _cow_mod._decode_dir_index_entry(
            [0, ["a"], ["b"], 1, 1, "not-a-digest"],
            candidate_gen="cg-1",
            target_rev=1,
        )


# ---------------------------------------------------------------------------
# T2-P0-5: ObligationRunner headroom gap & general safety net
# ---------------------------------------------------------------------------


def _seed_repair_obligation(
    store: project.ProjectStore, durable: storage.DurableStore, actor: kernel.VerifiedActor
) -> kernel.OperationId:
    obl_id = kernel.OperationId("obl-repair-r11")
    scope = kernel.ScopeKey("dep:00")
    obl_store = project.ObligationStore(store.layout, storage=durable, locks=store.locks)
    enq = obl_store.enqueue_obligation(
        obligation_id=obl_id,
        obligation_kind="projection_repair",
        target_id=scope.value,
        tx_id=kernel.TxId("tx-obl-r11-init"),
        actor=actor,
        phase="init",
        payload={"scope_key": scope.value, "scope_incarnation": "inc-dep-1"},
        created_at=_UTC,
        due_at=_UTC,
    )
    assert enq.record is not None
    return obl_id


@pytest.mark.parametrize(
    ("bytes_limit", "p1_consumed"),
    [
        (262_144, 62 * 1024),  # 256 KiB budget, Phase 1 scanned 62 KiB
        (196_608, 64 * 1024),  # 192 KiB budget, Phase 1 scanned 64 KiB
    ],
)
def test_t2_p0_5_runner_preserves_winner_cont_on_headroom_or_phase2_exhaustion(
    tmp_path: Path, bytes_limit: int, p1_consumed: int
) -> None:
    durable = storage.DurableStore()
    store = project.ProjectStore(tmp_path / ".qexp", storage=durable, require_class_a_for_multiwriter=False)
    actor = _actor()
    store.initialize_project(actor=actor, project_id=_PROJECT_ID, updated_at=_UTC)
    obl_id = _seed_repair_obligation(store, durable, actor)
    ctx = _runner_ctx(store)
    runner = ObligationRunner()

    b = _budget(ops=128, bytes_limit=bytes_limit)
    # Simulate Phase 1 having consumed p1_consumed bytes before Phase 2.
    r = b.reserve(max_operations=1, max_bytes=p1_consumed)
    assert r is not None
    b.commit(r, actual_operations=1, actual_bytes=p1_consumed)

    from qqtools.plugins.qexp.projections.runner.engine import _Phase2Normalized

    def _fake_phase2(*args, **kwargs):
        return _Phase2Normalized(
            next_state="pending",
            next_phase="rebuild",
            next_cursor={},
            progress_scope=ProgressScope.NONE,
            wait_scope=WaitScope.BUDGET_EXHAUSTED,
            items_processed=0,
            idle_blocking=True,
            already_terminal=False,
            skip_shared_commit=False,
            local_cleanup_intent=None,
            retirement_proof=None,
            payload_updates=None,
            reason=kernel.ReasonRef("projections", "budget_exhausted"),
            recorded_local_acks=(),
        )

    with patch("qqtools.plugins.qexp.projections.runner.engine._dispatch_phase2", side_effect=_fake_phase2):
        report = runner.advance_step(ctx, b, actor=actor)

    assert report.wait_scope is WaitScope.BUDGET_EXHAUSTED
    assert report.progress_scope is ProgressScope.NONE
    assert report.obligation_id == obl_id
    assert report.select_continuation is not None


def test_t2_p0_5_safety_net_does_not_drop_changed_cursor_phase3_commit(tmp_path: Path) -> None:
    durable = storage.DurableStore()
    store = project.ProjectStore(tmp_path / ".qexp", storage=durable, require_class_a_for_multiwriter=False)
    actor = _actor()
    store.initialize_project(actor=actor, project_id=_PROJECT_ID, updated_at=_UTC)
    obl_id = _seed_repair_obligation(store, durable, actor)
    ctx = _runner_ctx(store)
    runner = ObligationRunner()

    b = _budget(ops=128, bytes_limit=196_608)
    # Pre-consume 40 KiB (above 128 KiB headroom threshold, so Phase 2 runs).
    r = b.reserve(max_operations=1, max_bytes=40 * 1024)
    assert r is not None
    b.commit(r, actual_operations=1, actual_bytes=40 * 1024)

    from qqtools.plugins.qexp.projections.runner.engine import _Phase2Normalized

    def _fake_phase2(*args, **kwargs):
        return _Phase2Normalized(
            next_state="PENDING",
            next_phase="rebuilding",
            next_cursor={"step": 1},
            progress_scope=ProgressScope.NONE,
            wait_scope=WaitScope.BUDGET_EXHAUSTED,
            items_processed=0,
            idle_blocking=True,
            already_terminal=False,
            skip_shared_commit=False,
            local_cleanup_intent=None,
            retirement_proof=None,
            payload_updates=None,
            reason=kernel.ReasonRef("projections", "budget_exhausted"),
            recorded_local_acks=(),
        )

    with patch("qqtools.plugins.qexp.projections.runner.engine._dispatch_phase2", side_effect=_fake_phase2):
        report = runner.advance_step(ctx, b, actor=actor)

    assert report.obligation_id == obl_id
    assert report.shared_write_committed is True
    assert report.wait_scope is WaitScope.BUDGET_EXHAUSTED
    obl_store = project.ObligationStore(store.layout, storage=durable, locks=store.locks)
    saved = obl_store.read_obligation_item(obl_id, ensure_durable=True)
    assert saved is not None
    assert saved.cursor == {"step": 1}
    assert saved.phase == "rebuilding"


# ---------------------------------------------------------------------------
# T2-P0-4: DependencyIndex publish direct leaf read + hop-0 yield
# ---------------------------------------------------------------------------


def test_t2_p0_4_dep_publish_skips_manifest_and_dir_reads_and_yields_before_hop0(tmp_path: Path) -> None:
    _durable, _store, _task_store, _ptx, fences, dep_idx, actor = _setup_dep(tmp_path)
    scope = kernel.ScopeKey("dep:00")
    cow = dep_idx._cow(scope)
    builder = CowCandidateBuilder(cow)
    inc = "dep-r11-ovf"
    ev = fences.capture_scope_evidence((scope,), ensure_durable=True)[0]
    graph = dep_idx._reader.read_dependency_graph(ensure_durable=True)
    cand = builder.begin(
        incarnation=inc,
        target_rev=1,
        source_evidence_digest=ev.digest(),
        source_scope_rev=ev.rev,
    )

    # Write a ~57 KiB overflow page.
    pid = _task_id(100)
    dep_ids = [_task_id(1000 + i).value for i in range(3000)]
    ovf_rel = _dep_index._cand_ovf_rel(cand.candidate_gen, pid, 1, 0)
    ovf_body = {
        "prereq_task_id": pid.value,
        "source_graph_rev": graph.graph_rev,
        "dependent_task_ids": dep_ids,
        "next_overflow_rel": None,
        "next_overflow_digest": None,
    }
    ovf_dig = cow.write_page(
        incarnation=inc,
        page_rev=1,
        page_index=0,
        entries=[ovf_body],
        min_key=(pid.value,),
        max_key=(pid.value,),
        rel_path=ovf_rel,
        max_bytes=COW_PAGE_MAX_BYTES,
    ).content_digest

    # Write a ~49 KiB leaf page referencing that overflow page.
    padding_entries = [
        DependencyReverseEntry(
            prereq_task_id=_task_id(200 + i),
            source_graph_rev=graph.graph_rev,
            source_task_rev=1,
            tombstone_bit=0,
            dependent_task_ids=(_task_id(5000 + i),),
            overflow_page_rel=None,
            overflow_page_digest=None,
        ).to_dict()
        for i in range(250)
    ]
    ovf_entry = DependencyReverseEntry(
        prereq_task_id=pid,
        source_graph_rev=graph.graph_rev,
        source_task_rev=1,
        tombstone_bit=0,
        dependent_task_ids=(),
        overflow_page_rel=ovf_rel,
        overflow_page_digest=ovf_dig,
    ).to_dict()
    entries = [ovf_entry, *padding_entries]
    entries.sort(key=lambda e: e["prereq_task_id"])
    leaf_rel = candidate_page_rel(cand.candidate_gen, 0, 1)
    cow.write_page(
        incarnation=inc,
        page_rev=1,
        page_index=0,
        entries=entries,
        min_key=(entries[0]["prereq_task_id"],),
        max_key=(entries[-1]["prereq_task_id"],),
        rel_path=leaf_rel,
        max_bytes=COW_PAGE_MAX_BYTES,
    )

    cand = replace(
        cand,
        pages_written=1,
        entries_written=len(entries),
        manifest_path=f"candidates/{cand.candidate_gen}/manifests/m0000000001.json",
        manifest_digest=_digest("fake-manifest-must-not-be-read"),
    )
    cur = DependencyRebuildCursor(
        shard_hex="00",
        phase="publish",
        graph_rev=graph.graph_rev,
        graph_incarnation=graph.cell_incarnation,
        scope_evidence=ev,
        candidate=cand,
    )

    with (
        patch.object(cow, "read_manifest_measured", side_effect=AssertionError("must not read manifest")),
        patch.object(cow, "read_dir_node", side_effect=AssertionError("must not read dir_node")),
    ):
        # Turn 1 under tight 70 KiB budget (leaf ~42 KiB + ovf ~45 KiB > 70 KiB):
        # reads leaf page directly, yields before hop 0 with verify_ovf_rel set.
        res1 = dep_idx.rebuild_shard_step(
            "00",
            actor=actor,
            cursor=cur,
            budget=_sub_budget(ops=16, nbytes=70_000),
        )
        assert res1.status == "in_progress"
        assert res1.cursor is not None
        assert res1.cursor.verify_ovf_rel == ovf_rel
        assert res1.cursor.verify_ovf_hops == 0

        # Turn 2 under 96 KiB: jumps straight to hop 0 and verifies overflow page!
        res2 = dep_idx.rebuild_shard_step(
            "00",
            actor=actor,
            cursor=res1.cursor,
            budget=_sub_budget(ops=16, nbytes=_SUB_96K),
        )
        assert res2.status == "in_progress"
        assert res2.cursor is not None
        assert res2.cursor.verify_ovf_rel is None
        assert res2.cursor.verify_page_idx == 1
        assert res2.cursor.verify_ovf_entry_idx == 0


# ---------------------------------------------------------------------------
# T2-P1-1: Incremental clear plan for pending task_cleanup intents
# ---------------------------------------------------------------------------


def _seed_pending_cleanups(
    store: project.ProjectStore,
    fences: project.ScopeFenceStore,
    task_store: TaskCellStore,
    ptx: ProjectTx,
    actor: kernel.VerifiedActor,
    count: int,
) -> None:
    scope = kernel.ScopeKey("dep:00")
    for i in range(count):
        tid = _task_id(8000 + i)
        _put_task(task_store, ptx, tid)
        with store.locks.acquire_specs(
            (
                project.LockSpec(store.locks.schema_key(), "shared"),
                project.LockSpec(store.locks.scope_key(scope), "exclusive", create=True),
            )
        ):
            fences.mark_pending_pre_write(
                project.ScopeTouch(
                    scope_key=scope,
                    entity_kind="task",
                    subject_kind=None,
                    subject_id=tid.value,
                    min_source_rev=1,
                    expected_graph_rev=None,
                    op_kind="task_cleanup",
                    permanent_delete=False,
                ),
                tx_id=kernel.TxId(f"tx-cln-{i:04d}"),
                actor=actor,
                updated_at=_UTC,
            )


@pytest.mark.parametrize(
    ("intent_count", "ops_limit", "bytes_limit"),
    [
        (20, 16, _SUB_BYTES),
        (60, 64, _SUB_BYTES),
    ],
)
def test_t2_p1_1_dep_publish_converges_with_many_pending_cleanup_intents(
    tmp_path: Path, intent_count: int, ops_limit: int, bytes_limit: int
) -> None:
    _durable, store, task_store, ptx, fences, dep_idx, actor = _setup_dep(tmp_path)
    _seed_pending_cleanups(store, fences, task_store, ptx, actor, intent_count)

    cur: DependencyRebuildCursor | None = None
    final = None
    for _ in range(40):
        res = dep_idx.rebuild_shard_step(
            "00",
            actor=actor,
            cursor=cur,
            budget=_sub_budget(ops=ops_limit, nbytes=bytes_limit),
        )
        if res.status == "published":
            final = res
            break
        assert res.status == "in_progress", f"unexpected status={res.status} detail={res.detail}"
        cur = res.cursor
    assert final is not None
    assert final.status == "published"


def test_t2_p1_1_rebuild_cursor_l1_compat_without_clear_plan_idx(tmp_path: Path) -> None:
    _durable, _store, _task_store, _ptx, fences, dep_idx, _actor = _setup_dep(tmp_path)
    scope = kernel.ScopeKey("dep:00")
    cow = dep_idx._cow(scope)
    builder = CowCandidateBuilder(cow)
    ev = fences.capture_scope_evidence((scope,), ensure_durable=True)[0]
    graph = dep_idx._reader.read_dependency_graph(ensure_durable=True)
    cand = builder.begin(
        incarnation="dep-l1",
        target_rev=1,
        source_evidence_digest=ev.digest(),
        source_scope_rev=ev.rev,
    )
    cur = DependencyRebuildCursor(
        shard_hex="00",
        phase="publish",
        graph_rev=graph.graph_rev,
        graph_incarnation=graph.cell_incarnation,
        scope_evidence=ev,
        candidate=cand,
    )
    raw = cur.to_dict()
    raw.pop("clear_plan_idx", None)
    loaded = DependencyRebuildCursor.from_dict(raw)
    assert loaded.clear_plan_idx == 0
    assert json.loads(json.dumps(loaded.to_dict()))["clear_plan_idx"] == 0


def test_t2_p1_1_mixed_intents_bitmask_overwrite_and_small_fence_zero_extra_io(tmp_path: Path) -> None:
    durable, store, task_store, ptx, fences, dep_idx, actor = _setup_dep(tmp_path)
    scope = kernel.ScopeKey("dep:00")

    # Seed 6 intents (> 4 triggers incremental bitmask plan):
    # - 2 tombstoned task_cleanup (clearable)
    # - 2 live (non-tombstoned) task_cleanup (NOT clearable)
    # - 2 unborn dependency intents (clearable under graph lock)
    live_txs = set()
    for i in range(6):
        tid = _task_id(9000 + i)
        _put_task(task_store, ptx, tid)
        if i < 2:
            task_store.write_tombstone(
                project.TaskTombstone(
                    task_id=tid,
                    cleanup_obligation_id=kernel.OperationId(f"obl-del-{i:04d}"),
                    cleaned_at=_UTC_STR,
                    cleaned_by_machine=_MACHINE_A,
                    final_task_rev=kernel.Revision(1),
                    required_machines=(_MACHINE_A,),
                    last_attempt_number=0,
                    fencing_epoch=1,
                ),
            )
            touch = project.ScopeTouch(
                scope_key=scope,
                entity_kind="task",
                subject_kind=None,
                subject_id=tid.value,
                min_source_rev=1,
                expected_graph_rev=None,
                op_kind="task_cleanup",
                permanent_delete=False,
            )
            tx_id = kernel.TxId(f"tx-mix-tomb-{i:04d}")
        elif i < 4:
            touch = project.ScopeTouch(
                scope_key=scope,
                entity_kind="task",
                subject_kind=None,
                subject_id=tid.value,
                min_source_rev=1,
                expected_graph_rev=None,
                op_kind="task_cleanup",
                permanent_delete=False,
            )
            tx_id = kernel.TxId(f"tx-mix-live-{i:04d}")
            live_txs.add(tx_id)
        else:
            touch = project.ScopeTouch(
                scope_key=scope,
                entity_kind="dependency",
                subject_kind=None,
                subject_id=tid.value,
                min_source_rev=99,
                expected_graph_rev=99,
                op_kind="dependency_update",
                permanent_delete=False,
            )
            tx_id = kernel.TxId(f"tx-mix-dep-{i:04d}")
        with store.locks.acquire_specs(
            (
                project.LockSpec(store.locks.schema_key(), "shared"),
                project.LockSpec(store.locks.scope_key(scope), "exclusive", create=True),
            )
        ):
            fences.mark_pending_pre_write(touch, tx_id=tx_id, actor=actor, updated_at=_UTC)

    # First run with tight ops forces multi-turn overwrite of plan/clear_plan.json (no AlreadyExistsError).
    cur: DependencyRebuildCursor | None = None
    final = None
    saw_plan_file = False
    for _ in range(30):
        res = dep_idx.rebuild_shard_step(
            "00",
            actor=actor,
            cursor=cur,
            budget=_sub_budget(ops=8, nbytes=_SUB_BYTES),
        )
        if res.cursor is not None:
            plan_path = dep_idx._cow(scope)._base_dir / _dep_index._clear_plan_rel(res.cursor.candidate.candidate_gen)
            if plan_path.exists():
                saw_plan_file = True
        if res.status == "published":
            final = res
            break
        assert res.status == "in_progress", f"unexpected status={res.status} detail={res.detail}"
        cur = res.cursor
    assert final is not None
    assert saw_plan_file is True

    # Live (non-tombstoned) task_cleanup intents must remain pending, and covered_rev must NOT advance.
    fence_after = store.reader.read_scope_fence(scope, ensure_durable=True)
    assert fence_after is not None
    remaining_txs = {it.tx_id for it in fences.iter_pending_intents(fence_after, ensure_durable=True)}
    assert remaining_txs == live_txs
    assert fence_after.covered_rev < fence_after.rev.value

    # Small fence (<= 4 pending intents) does ZERO extra pre-resolution fence/plan I/O.
    calls = 0
    orig_read_fence = dep_idx._read_scope_fence_budgeted

    def _counting_read_fence(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_read_fence(*args, **kwargs)

    with patch.object(dep_idx, "_read_scope_fence_budgeted", side_effect=_counting_read_fence):
        cur_small: DependencyRebuildCursor | None = None
        for _ in range(5):
            res_small = dep_idx.rebuild_shard_step(
                "00", actor=actor, cursor=cur_small, budget=_sub_budget(ops=64, nbytes=_SUB_BYTES)
            )
            if res_small.status == "published":
                break
            cur_small = res_small.cursor
    assert res_small.status == "published"
    # Only the initial capture (1) + the in-lock fence read (1) = 2 calls (no pre-resolution read!).
    assert calls == 2
