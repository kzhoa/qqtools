"""Regression tests for Round-9 Track-2 findings T2-P0-1 and T2-P1-3."""

from __future__ import annotations

import json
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
from qqtools.plugins.qexp.projections.coverage.cow_pages import CowCandidateBuilder, CowPageStore
from qqtools.plugins.qexp.projections.dependencies import index as _dep_index
from qqtools.plugins.qexp.projections.dependencies.index import (
    DependencyRebuildCursor,
    DependencyReverseEntry,
    _pack_spill_pages,
    _page_bytes,
    _spill_meta_rel,
    _spill_page_rel,
)

_UTC = datetime(2026, 12, 25, 0, 0, 0, tzinfo=UTC)
_UTC_STR = "2026-12-25T00:00:00Z"
_PROJECT_ID = kernel.ProjectId("proj-r9-c2")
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


def _task_id(seed: int) -> kernel.TaskId:
    return kernel.TaskId.from_entropy(seed.to_bytes(8, "big"))


def _digest(label: str) -> kernel.Digest:
    return kernel.Digest(storage.canonical_json_digest({"label": label}))


def _sub_budget(*, items: int = 64, ops: int = 256, nbytes: int = _SUB_BYTES) -> kernel.WorkBudget:
    ticks = [0]

    def _clock() -> int:
        ticks[0] += 1000
        return ticks[0]

    parent = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=max(items * 2, 128),
            operations_limit=max(ops * 2, 512),
            bytes_limit=_PARENT_BYTES,
            soft_deadline_ms=10_000,
            initial_batch_size=4,
        ),
        clock_ns=_clock,
    )
    return parent.sub_budget(
        items_limit=items,
        operations_limit=ops,
        bytes_limit=nbytes,
        soft_deadline_ms=5_000,
    )


def _setup_dep(tmp_path: Path):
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
    idx = _dep_index.DependencyIndex(
        layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=locks,
        project_store=store,
    )
    return durable, store, task_store, ptx, fences, idx, actor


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
    cli_actor = kernel.VerifiedActor(
        principal=kernel.PrincipalKind.CLI,
        machine_name=_MACHINE_A,
        capabilities=kernel.effective_capabilities(kernel.PrincipalKind.CLI),
        runtime_id=kernel.RuntimeId("a" * 64),
        executor_epoch=kernel.Epoch(1),
        registration_generation=kernel.Incarnation("reg-gen-1"),
    )
    res = task_store.publish_task_via_tx(
        ptx,
        task_id,
        expected_rev=kernel.ExpectedRevision(kernel.Revision(0)),
        tx_id=kernel.TxId(f"tx-{task_id.value}-init"),
        build_update=lambda _cur: (agg, lambda: None, ()),
        actor=cli_actor,
        updated_at=_UTC_STR,
    )
    assert res.outcome == "won"
    return agg


def _init_candidate(idx: _dep_index.DependencyIndex, store: project.ProjectStore, fences, shard_hex: str):
    scope = kernel.ScopeKey(f"dep:{shard_hex}")
    cow = idx._cow(scope)
    builder = CowCandidateBuilder(cow)
    live_graph = store.reader.read_dependency_graph(ensure_durable=True)
    assert live_graph is not None
    ev = fences.capture_scope_evidence((scope,), ensure_durable=True)[0]
    cand = builder.begin(
        incarnation=kernel.Incarnation(f"dep-{shard_hex}-r9test"),
        target_rev=1,
        source_evidence_digest=ev.digest(),
        source_scope_rev=ev.rev,
    )
    return cow, builder, live_graph, ev, cand


def _write_spill_run(
    cow: CowPageStore,
    cand_gen: str,
    incarnation: str,
    target_rev: int,
    run_idx: int,
    pages: list[list[dict[str, str]]],
) -> None:
    for p_idx, rows in enumerate(pages):
        cow.write_page(
            incarnation=incarnation,
            page_rev=target_rev,
            page_index=p_idx,
            entries=rows,
            min_key=(rows[0]["p"], rows[0]["d"]),
            max_key=(rows[-1]["p"], rows[-1]["d"]),
            rel_path=_spill_page_rel(cand_gen, run_idx, p_idx),
            max_bytes=_cov.COW_PAGE_MAX_BYTES,
            budget=None,
        )
    meta_bytes = storage.canonical_json_bytes({"pages": len(pages)}, record_type="spill_meta")
    cow._write(_spill_meta_rel(cand_gen, run_idx), meta_bytes, budget=None)


def _find_prereq_in_shard(shard_hex: str, *, start_seed: int = 1, count: int = 1) -> list[kernel.TaskId]:
    out: list[kernel.TaskId] = []
    seed = start_seed
    while len(out) < count:
        tid = _task_id(seed)
        seed += 1
        if _dep_index.dependency_shard_hex(tid) == shard_hex:
            out.append(tid)
    return sorted(out, key=lambda t: t.value)


def test_t2_p0_1a_publish_resumes_overflow_chain_under_sub_budget(tmp_path: Path) -> None:
    """phase=='publish' resumes a 10-page overflow chain across turns under 123_264 bytes."""
    _durable, store, task_store, ptx, fences, idx, actor = _setup_dep(tmp_path)
    p1 = _task_id(1)
    shard_hex = _dep_index.dependency_shard_hex(p1)
    _put_task(task_store, ptx, p1)
    cow, builder, live_graph, ev, cand = _init_candidate(idx, store, fences, shard_hex)

    # Build a 10-page overflow chain (~22 KiB each -> ~220 KiB total, >> 123_264 sub_budget).
    cur_seed_cursor = DependencyRebuildCursor(
        shard_hex=shard_hex,
        phase="emit_pages",
        graph_rev=live_graph.graph_rev,
        graph_incarnation=live_graph.cell_incarnation,
        scope_evidence=ev,
        candidate=cand,
        merge_head=0,
        merge_tail=1,
    )
    next_rel: str | None = None
    next_dig: kernel.Digest | None = None
    for hop in range(9, -1, -1):
        deps = sorted(_task_id(10_000 + hop * 2000 + i).value for i in range(1500))
        next_rel, next_dig = idx._write_ovf_chunk(
            cow,
            cur_seed_cursor,
            p1,
            deps,
            next_rel=next_rel,
            next_dig=next_dig,
            chunk_idx=hop,
            budget=None,
        )
    assert next_rel is not None and next_dig is not None

    rev_entry = DependencyReverseEntry(p1, live_graph.graph_rev, 1, 0, (), next_rel, next_dig).to_dict()
    appended = builder.append_page(
        cand,
        entries=[rev_entry],
        min_key=(p1.value,),
        max_key=(p1.value,),
        scan_cursor=p1.value,
        budget=None,
        max_bytes=_dep_index.DEPENDENCY_PAGE_MAX_BYTES,
    )
    assert appended.committed
    finalized = builder.finalize_manifest(
        appended.state,
        extra_fields={
            "covered_graph_rev": live_graph.graph_rev,
            "entry_count": 1,
            "deletion_floors": {},
        },
        budget=None,
    )
    assert finalized.committed

    cur: DependencyRebuildCursor | None = DependencyRebuildCursor(
        shard_hex=shard_hex,
        phase="publish",
        graph_rev=live_graph.graph_rev,
        graph_incarnation=live_graph.cell_incarnation,
        scope_evidence=ev,
        candidate=finalized.state,
        verify_page_idx=0,
    )

    saw_ovf_resume = False
    turns = 0
    for _ in range(30):
        turns += 1
        res = idx.rebuild_shard_step(shard_hex, actor=actor, budget=_sub_budget(), cursor=cur)
        if res.status == "published":
            assert res.result is not None
            break
        assert res.status == "in_progress", f"Unexpected status {res.status} ({res.exhausted_reason})"
        assert res.cursor is not None
        if res.cursor.verify_ovf_rel is not None:
            saw_ovf_resume = True
            assert res.cursor.verify_ovf_hops >= 1
        # Confirm JSON round-trip preserves the new checkpoint fields strictly.
        cur = DependencyRebuildCursor.from_dict(json.loads(json.dumps(res.cursor.to_dict())))
    else:
        pytest.fail("publish did not complete 10-page overflow verification within 30 turns")

    assert turns >= 2, f"Expected multi-turn resumable publish, finished in {turns} turn(s)"
    assert saw_ovf_resume, "Expected at least one resumable overflow-chain checkpoint during publish"


def test_t2_p0_1b_publish_skips_manifest_reread_after_verify_under_sub_budget(tmp_path: Path) -> None:
    """When verify_page_idx == pages_written, publish reads cand_manifest ONLY ONCE."""
    _durable, store, _task_store, _ptx, fences, idx, actor = _setup_dep(tmp_path)
    p1 = _task_id(1)
    shard_hex = _dep_index.dependency_shard_hex(p1)
    cow, builder, live_graph, ev, cand = _init_candidate(idx, store, fences, shard_hex)

    # Create enough distinct leaf pages that cand_manifest approaches ~58 KiB
    # (so 2 * cand_manifest would exceed sub_budget=123_264).
    prereqs = _find_prereq_in_shard(shard_hex, start_seed=1, count=180)
    state = cand
    for pid in prereqs:
        entry = DependencyReverseEntry(pid, live_graph.graph_rev, 1, 0, (), None, None).to_dict()
        appended = builder.append_page(
            state,
            entries=[entry],
            min_key=(pid.value,),
            max_key=(pid.value,),
            scan_cursor=pid.value,
            budget=None,
            max_bytes=_dep_index.DEPENDENCY_PAGE_MAX_BYTES,
        )
        assert appended.committed
        state = appended.state
        if state.pages_written >= 120:
            break

    finalized = builder.finalize_manifest(
        state,
        extra_fields={
            "covered_graph_rev": live_graph.graph_rev,
            "entry_count": state.pages_written,
            "deletion_floors": {},
            "pad": "x" * 56_000,
        },
        budget=None,
    )
    assert finalized.committed
    assert finalized.state.manifest_path is not None
    manifest_size = (cow._base_dir / finalized.state.manifest_path).stat().st_size
    assert 55_000 <= manifest_size <= _cov.COW_MANIFEST_MAX_BYTES, f"Unexpected manifest size: {manifest_size}"

    cur = DependencyRebuildCursor(
        shard_hex=shard_hex,
        phase="publish",
        graph_rev=live_graph.graph_rev,
        graph_incarnation=live_graph.cell_incarnation,
        scope_evidence=ev,
        candidate=finalized.state,
        verify_page_idx=finalized.state.pages_written,
    )

    # Backward compat: legacy cursor JSON omitting the 4 verify_ovf_* keys still parses.
    legacy_dict = cur.to_dict()
    for key in ("verify_ovf_rel", "verify_ovf_digest", "verify_ovf_hops", "verify_ovf_entry_idx"):
        legacy_dict.pop(key)
    cur = DependencyRebuildCursor.from_dict(legacy_dict)
    assert cur.verify_ovf_rel is None and cur.verify_ovf_hops == 0 and cur.verify_ovf_entry_idx == 0

    manifest_reads = 0
    orig_read = CowPageStore.read_manifest_measured

    def _counting_read(self_cow, manifest_rel_path, *args, **kwargs):
        nonlocal manifest_reads
        if manifest_rel_path == finalized.state.manifest_path:
            manifest_reads += 1
        return orig_read(self_cow, manifest_rel_path, *args, **kwargs)

    with patch.object(CowPageStore, "read_manifest_measured", _counting_read):
        res = idx.rebuild_shard_step(shard_hex, actor=actor, budget=_sub_budget(), cursor=cur)

    assert res.status == "published", f"Unexpected status {res.status} ({res.exhausted_reason})"
    assert manifest_reads == 1, f"Expected cand_manifest read exactly once, got {manifest_reads}"


def test_t2_p1_3_spill_pages_capped_and_merge_emit_under_sub_budget(tmp_path: Path) -> None:
    """_pack_spill_pages caps pages at <= 32_768 bytes and merge+emit complete under 123_264 bytes."""
    assert _dep_index._SPILL_PAGE_MAX_BYTES == 32_768

    _durable, store, task_store, ptx, fences, idx, actor = _setup_dep(tmp_path)
    p1 = _task_id(1)
    shard_hex = _dep_index.dependency_shard_hex(p1)
    prereqs = _find_prereq_in_shard(shard_hex, start_seed=1, count=40)
    for pid in prereqs:
        _put_task(task_store, ptx, pid)

    pairs_a = sorted((prereqs[i % len(prereqs)].value, _task_id(20_000 + i).value) for i in range(1200))
    pairs_b = sorted((prereqs[i % len(prereqs)].value, _task_id(30_000 + i).value) for i in range(1200))
    run_a = _pack_spill_pages(pairs_a)
    run_b = _pack_spill_pages(pairs_b)
    assert len(run_a) >= 2 and len(run_b) >= 2
    for page in run_a + run_b:
        pbytes = _page_bytes(page, [page[0]["p"], page[0]["d"]], [page[-1]["p"], page[-1]["d"]])
        assert pbytes <= 32_768, f"Spill page exceeded 32 KiB cap: {pbytes}"

    cow, _builder, live_graph, ev, cand = _init_candidate(idx, store, fences, shard_hex)
    _write_spill_run(cow, cand.candidate_gen, cand.incarnation, cand.target_rev, 0, run_a)
    _write_spill_run(cow, cand.candidate_gen, cand.incarnation, cand.target_rev, 1, run_b)

    cur: DependencyRebuildCursor = DependencyRebuildCursor(
        shard_hex=shard_hex,
        phase="merge",
        graph_rev=live_graph.graph_rev,
        graph_incarnation=live_graph.cell_incarnation,
        scope_evidence=ev,
        candidate=cand,
        merge_head=0,
        merge_tail=2,
    )

    for _ in range(120):
        # Charge a realistic ~15 KiB live_graph cost before each step (matching a full graph head).
        budget = _sub_budget()
        g_res = budget.reserve(max_operations=1, max_bytes=15_360)
        assert g_res is not None
        budget.commit(g_res, actual_operations=1, actual_bytes=15_360)
        res = idx.rebuild_shard_step(shard_hex, actor=actor, budget=budget, cursor=cur)
        assert res.status == "in_progress", f"Unexpected status {res.status} ({res.exhausted_reason})"
        assert res.cursor is not None
        cur = res.cursor
        if cur.phase == "finalize":
            break
    else:
        pytest.fail("merge + emit_pages did not reach finalize under 123_264 sub_budget")

    assert cur.entry_count == len(prereqs)


def test_t2_p0_1_multi_entry_leaf_page_advances_entry_idx_on_hop0_exhaust(tmp_path: Path) -> None:
    """If entry 0 completes and entry 1 hits budget exhaustion on hop 0, cursor advances to entry 1."""
    _durable, store, task_store, ptx, fences, idx, actor = _setup_dep(tmp_path)
    p1 = _task_id(1)
    shard_hex = _dep_index.dependency_shard_hex(p1)
    p1, p2 = _find_prereq_in_shard(shard_hex, start_seed=1, count=2)
    _put_task(task_store, ptx, p1)
    _put_task(task_store, ptx, p2)
    cow, builder, live_graph, ev, cand = _init_candidate(idx, store, fences, shard_hex)

    seed_cur = DependencyRebuildCursor(
        shard_hex=shard_hex,
        phase="emit_pages",
        graph_rev=live_graph.graph_rev,
        graph_incarnation=live_graph.cell_incarnation,
        scope_evidence=ev,
        candidate=cand,
        merge_head=0,
        merge_tail=1,
    )
    rel1, dig1 = idx._write_ovf_chunk(
        cow,
        seed_cur,
        p1,
        sorted(_task_id(40_000 + i).value for i in range(400)),
        next_rel=None,
        next_dig=None,
        chunk_idx=0,
        budget=None,
    )
    rel2, dig2 = idx._write_ovf_chunk(
        cow,
        seed_cur,
        p2,
        sorted(_task_id(50_000 + i).value for i in range(1800)),
        next_rel=None,
        next_dig=None,
        chunk_idx=0,
        budget=None,
    )
    entries = [
        DependencyReverseEntry(p1, live_graph.graph_rev, 1, 0, (), rel1, dig1).to_dict(),
        DependencyReverseEntry(p2, live_graph.graph_rev, 1, 0, (), rel2, dig2).to_dict(),
    ]
    appended = builder.append_page(
        cand,
        entries=entries,
        min_key=(p1.value,),
        max_key=(p2.value,),
        scan_cursor=p2.value,
        budget=None,
        max_bytes=_dep_index.DEPENDENCY_PAGE_MAX_BYTES,
    )
    assert appended.committed
    finalized = builder.finalize_manifest(
        appended.state,
        extra_fields={
            "covered_graph_rev": live_graph.graph_rev,
            "entry_count": 2,
            "deletion_floors": {},
        },
        budget=None,
    )
    assert finalized.committed

    cur = DependencyRebuildCursor(
        shard_hex=shard_hex,
        phase="publish",
        graph_rev=live_graph.graph_rev,
        graph_incarnation=live_graph.cell_incarnation,
        scope_evidence=ev,
        candidate=finalized.state,
        verify_page_idx=0,
    )

    # Tight budget fits graph + manifest + leaf + entry 0 (~7 KiB), NOT entry 1 (~27 KiB).
    rel1_bytes = (cow._base_dir / rel1).stat().st_size
    rel2_bytes = (cow._base_dir / rel2).stat().st_size
    assert rel2_bytes > rel1_bytes
    tight = _sub_budget(nbytes=16_384 + 4_096 + 4_096 + rel1_bytes + 4_096)
    res1 = idx.rebuild_shard_step(shard_hex, actor=actor, budget=tight, cursor=cur)
    assert res1.status == "in_progress", f"Unexpected status {res1.status} ({res1.exhausted_reason})"
    assert res1.cursor is not None
    assert res1.cursor.verify_page_idx == 0
    assert res1.cursor.verify_ovf_entry_idx == 1
    assert res1.cursor.verify_ovf_rel == rel2
    assert res1.cursor.verify_ovf_hops == 0

    # Next turn resumes at entry 1 and publishes cleanly.
    res2 = idx.rebuild_shard_step(shard_hex, actor=actor, budget=_sub_budget(), cursor=res1.cursor)
    assert res2.status == "published", f"Unexpected status {res2.status} ({res2.exhausted_reason})"


def test_t2_p0_1_two_turn_verify_then_publish_under_sub_budget(tmp_path: Path) -> None:
    """Verify completes on turn 1 (persisting verify_page_idx==pages_written), publish succeeds on turn 2."""
    _durable, store, _task_store, _ptx, fences, idx, actor = _setup_dep(tmp_path)
    p1 = _task_id(1)
    shard_hex = _dep_index.dependency_shard_hex(p1)
    cow, builder, live_graph, ev, cand = _init_candidate(idx, store, fences, shard_hex)

    entry = DependencyReverseEntry(p1, live_graph.graph_rev, 1, 0, (), None, None).to_dict()
    appended = builder.append_page(
        cand,
        entries=[entry],
        min_key=(p1.value,),
        max_key=(p1.value,),
        scan_cursor=p1.value,
        budget=None,
        max_bytes=_dep_index.DEPENDENCY_PAGE_MAX_BYTES,
    )
    assert appended.committed
    finalized = builder.finalize_manifest(
        appended.state,
        extra_fields={
            "covered_graph_rev": live_graph.graph_rev,
            "entry_count": 1,
            "deletion_floors": {},
            "pad": "x" * 56_000,
        },
        budget=None,
    )
    assert finalized.committed

    cur = DependencyRebuildCursor(
        shard_hex=shard_hex,
        phase="publish",
        graph_rev=live_graph.graph_rev,
        graph_incarnation=live_graph.cell_incarnation,
        scope_evidence=ev,
        candidate=finalized.state,
        verify_page_idx=0,
    )

    # Turn 1 completes verification, hits budget before publish's manifest read -> returns in_progress.
    res1 = idx.rebuild_shard_step(shard_hex, actor=actor, budget=_sub_budget(nbytes=50_000), cursor=cur)
    assert res1.status == "in_progress", f"Unexpected status {res1.status} ({res1.exhausted_reason})"
    assert res1.cursor is not None
    assert res1.cursor.verify_page_idx == finalized.state.pages_written

    # Turn 2 skips verification and publishes reading cand_manifest once.
    manifest_reads = 0
    orig_read = CowPageStore.read_manifest_measured

    def _counting_read(self_cow, manifest_rel_path, *args, **kwargs):
        nonlocal manifest_reads
        if manifest_rel_path == finalized.state.manifest_path:
            manifest_reads += 1
        return orig_read(self_cow, manifest_rel_path, *args, **kwargs)

    with patch.object(CowPageStore, "read_manifest_measured", _counting_read):
        res2 = idx.rebuild_shard_step(shard_hex, actor=actor, budget=_sub_budget(), cursor=res1.cursor)

    assert res2.status == "published", f"Unexpected status {res2.status} ({res2.exhausted_reason})"
    assert manifest_reads == 1
