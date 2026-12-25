"""Regression tests for Round-9 Track-2 fixes: T2-P1-1a, T2-P1-1b, and T2-P1-2."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.projections import coverage as _cov
from qqtools.plugins.qexp.projections.coverage import cow_pages as _cow
from qqtools.plugins.qexp.projections.ready import index as _ready_index
from qqtools.plugins.qexp.projections.ready import layout as _ready_layout

_UTC = datetime(2026, 12, 25, 1, 0, 0, tzinfo=UTC)
_PROJECT_ID = kernel.ProjectId("proj-r9-c3")
_SUB_BYTES = 123_264
_PARENT_BYTES = 262_144


def _digest(label: str) -> kernel.Digest:
    return kernel.Digest(storage.canonical_json_digest({"label": label}))


def _sub_budget(
    *,
    items: int = 64,
    ops: int = 256,
    sub_bytes: int = _SUB_BYTES,
    parent_ops: int | None = None,
    parent_bytes: int = _PARENT_BYTES,
) -> kernel.WorkBudget:
    ticks = [0]

    def _clock() -> int:
        ticks[0] += 1000
        return ticks[0]

    parent = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=items,
            operations_limit=ops if parent_ops is None else parent_ops,
            bytes_limit=parent_bytes,
            soft_deadline_ms=5000,
        ),
        clock_ns=_clock,
    )
    return parent.sub_budget(
        items_limit=items,
        operations_limit=ops,
        bytes_limit=sub_bytes,
        soft_deadline_ms=5000,
    )


def _actor() -> kernel.VerifiedActor:
    principal = kernel.PrincipalKind.LIVE_AGENT
    return kernel.VerifiedActor(
        principal=principal,
        machine_name=kernel.MachineName("m1"),
        capabilities=kernel.effective_capabilities(principal),
        runtime_id=kernel.RuntimeId("a" * 64),
        executor_epoch=kernel.Epoch(1),
        registration_generation=kernel.Incarnation("reg-gen-1"),
    )


def _ready_scope_ev(scope: kernel.ScopeKey, *, pending_count: int = 0) -> _ready_index.ScopeEvidence:
    return _ready_index.ScopeEvidence(
        scope_key=scope,
        exists=False,
        scope_incarnation=None,
        cell_incarnation=None,
        rev=0,
        covered_rev=0,
        view_root=None,
        view_root_digest=None,
        domain_meta_digest=_digest("meta"),
        pending_count=pending_count,
        pending_digest=_digest("pend"),
    )


def _make_cow(tmp_path: Path, name: str) -> _cov.CowPageStore:
    store = storage.DurableStore()
    return _cov.CowPageStore(
        tmp_path / name,
        project_id=_PROJECT_ID,
        domain="ready",
        scope_key=kernel.ScopeKey("ready:group.g1"),
        storage=store,
    )


def _seed_large_dir_index(
    cow: _cov.CowPageStore,
    builder: _cow.CowCandidateBuilder,
    state: _cow.CowCandidateState,
    *,
    num_dirs: int,
    key_pad: int = 220,
) -> _cow.CowCandidateState:
    """Create ``num_dirs`` full dir nodes + cumulative dir_index matching target size."""
    dir_refs_dicts: list[dict[str, Any]] = []
    dir_chain = _cow._initial_chain_digest()
    page_chain = _cow._initial_chain_digest()
    pages_written = 0
    entries_written = 0
    last_max_key: tuple[Any, ...] | None = None

    for d_idx in range(num_dirs):
        p_idx = d_idx
        pad = f"{d_idx:04d}-" + ("x" * key_pad)
        min_k = ("b0", pad, "a")
        max_k = ("b0", pad, "z")
        rel = _cow.candidate_page_rel(state.candidate_gen, p_idx, state.target_rev)
        pref = cow.write_page(
            incarnation=state.incarnation,
            page_rev=state.target_rev,
            page_index=p_idx,
            entries=[{"k": pad, "v": 1}],
            min_key=min_k,
            max_key=max_k,
            rel_path=rel,
        )
        page_chain = _cow._chain_page_ref_digest(page_chain, pref)
        pages_written += 1
        entries_written += pref.entry_count
        last_max_key = max_k

        dir_rel = _cow.candidate_dir_node_rel(state.candidate_gen, d_idx, state.target_rev)
        dref = cow.write_dir_node(
            incarnation=state.incarnation,
            dir_rev=state.target_rev,
            dir_index=d_idx,
            page_refs=[pref],
            rel_path=dir_rel,
        )
        dir_chain = _cow._chain_dir_ref_digest(dir_chain, dref)
        dir_refs_dicts.append(dref.to_dict())

    idx_payload = {
        "dir_refs": dir_refs_dicts,
        "dir_refs_chain_digest": dir_chain.value,
        "page_refs_chain_digest": page_chain.value,
        "page_count": pages_written,
        "entry_count": entries_written,
        "last_max_key": list(last_max_key) if last_max_key is not None else None,
    }
    idx_encoded = storage.canonical_json_bytes(idx_payload, record_type="cow_dir_index")
    cow._write(_cow.candidate_dir_index_rel(state.candidate_gen, num_dirs), idx_encoded)

    # Now append one large (~50 KiB) uncheckpointed leaf page.
    last_idx = pages_written
    big_entries = [{"k": f"z-{i:04d}", "blob": "B" * 480} for i in range(95)]
    last_min_k = ("b0", f"z-{last_idx:04d}-" + ("x" * key_pad), "a")
    last_max_k = ("b0", f"z-{last_idx:04d}-" + ("x" * key_pad), "z")
    last_rel = _cow.candidate_page_rel(state.candidate_gen, last_idx, state.target_rev)
    last_pref = cow.write_page(
        incarnation=state.incarnation,
        page_rev=state.target_rev,
        page_index=last_idx,
        entries=big_entries,
        min_key=last_min_k,
        max_key=last_max_k,
        rel_path=last_rel,
    )
    final_page_chain = _cow._chain_page_ref_digest(page_chain, last_pref)
    return _cow.CowCandidateState(
        candidate_gen=state.candidate_gen,
        incarnation=state.incarnation,
        target_rev=state.target_rev,
        pages_written=pages_written + 1,
        entries_written=entries_written + last_pref.entry_count,
        source_evidence_digest=state.source_evidence_digest,
        source_scope_rev=state.source_scope_rev,
        page_refs_chain_digest=final_page_chain,
        last_max_key=last_max_k,
        dirs_written=num_dirs,
        pages_checkpointed=pages_written,
        dir_refs_chain_digest=dir_chain,
    )


def test_t2_p1_1a_two_turn_fresh_dir_checkpoint_under_123kib(tmp_path: Path) -> None:
    """_checkpoint_next_dir_node with prev_idx ~43 KiB + ~50 KiB leaf completes in 2 turns."""
    cow = _make_cow(tmp_path, "cow-t2p11a")
    builder = _cow.CowCandidateBuilder(cow)
    ev_digest = _digest("r9-1a")
    base_state = builder.begin(
        incarnation="inc-r9-1a",
        target_rev=1,
        source_evidence_digest=ev_digest,
        source_scope_rev=0,
        candidate_gen="cand-r9-1a",
    )
    state = _seed_large_dir_index(cow, builder, base_state, num_dirs=62, key_pad=220)
    prev_idx_path = cow._base_dir / _cow.candidate_dir_index_rel(state.candidate_gen, state.dirs_written)
    last_leaf_path = cow._base_dir / _cow.candidate_page_rel(
        state.candidate_gen, state.pages_checkpointed, state.target_rev
    )
    prev_idx_size = os.stat(prev_idx_path).st_size
    last_leaf_size = os.stat(last_leaf_path).st_size
    assert 38_000 <= prev_idx_size <= 50_000, f"unexpected prev_idx_size={prev_idx_size}"
    assert 44_000 <= last_leaf_size <= _cov.COW_PAGE_MAX_BYTES, f"unexpected last_leaf_size={last_leaf_size}"
    # Confirm single-turn read+read+write would exceed 123_264.
    assert 2 * prev_idx_size + last_leaf_size + 6144 > _SUB_BYTES

    # Turn 1: writes 1-ref fresh dir node + v_rel with base_pending=True, leaves state unchanged.
    v_path = cow._base_dir / builder._dir_verify_rel(state.candidate_gen, state.dirs_written)
    step1 = builder._checkpoint_next_dir_node(
        state,
        chunk_size=4,
        budget=_sub_budget(),
        max_bytes=_cov.COW_MANIFEST_MAX_BYTES,
    )
    assert step1.exhausted_reason == kernel.ExhaustionReason.BYTES
    assert step1.state.dirs_written == state.dirs_written
    assert step1.state.pages_checkpointed == state.pages_checkpointed
    assert v_path.exists()

    # Turn 2: resumes via v_rel (0 leaf reads), reads prev_idx, writes dir_index, advances state.
    step2 = builder._checkpoint_next_dir_node(
        step1.state,
        chunk_size=4,
        budget=_sub_budget(),
        max_bytes=_cov.COW_MANIFEST_MAX_BYTES,
    )
    assert step2.exhausted_reason is None
    assert step2.state.dirs_written == state.dirs_written + 1
    assert step2.state.pages_checkpointed == state.pages_written
    assert not v_path.exists()

    # Finalize manifest cleanly in a fresh 123_264 B sub-budget and verify full digest/counts.
    fin = builder.finalize_manifest(
        step2.state,
        budget=_sub_budget(),
        max_bytes=_cov.COW_MANIFEST_MAX_BYTES,
    )
    assert fin.committed is True
    assert fin.state.manifest_path is not None
    assert fin.state.manifest_digest is not None
    manifest = cow.read_manifest(fin.state.manifest_path, expected_digest=fin.state.manifest_digest)
    assert manifest["candidate_meta"]["page_count"] == state.pages_written
    assert manifest["candidate_meta"]["entry_count"] == state.entries_written
    assert manifest["candidate_meta"]["page_refs_chain_digest"] == state.page_refs_chain_digest.value
    assert len(manifest["page_dir_refs"]) == state.dirs_written + 1


def test_t2_p1_1b_finalize_spills_catalog_with_large_dir_index_under_123kib(tmp_path: Path) -> None:
    """_rebuild_step_finalize Phase B completes with ~43 KiB catalog + ~20 KiB dir_index under 123_264 B."""
    layout = project.ProjectLayout(tmp_path / "proj-r9-1b")
    ready = _ready_index.ReadyIndex(layout, project_id=_PROJECT_ID)
    scope = kernel.ScopeKey("ready:group.g1")
    cow = ready._cow(scope)
    builder = _cow.CowCandidateBuilder(cow)
    ev = _ready_scope_ev(scope)
    base_cand = builder.begin(
        incarnation="inc-r9-1b",
        target_rev=1,
        source_evidence_digest=ev.digest(),
        source_scope_rev=0,
        candidate_gen="cand-r9-1b",
    )
    # Seed a ~20 KiB cumulative dir_index (30 dirs).
    cand = _seed_large_dir_index(cow, builder, base_cand, num_dirs=36, key_pad=220)
    # Complete checkpointing of the last leaf page.
    while cand.pages_checkpointed < cand.pages_written:
        st = builder._checkpoint_next_dir_node(
            cand, chunk_size=4, budget=_sub_budget(), max_bytes=_cov.COW_MANIFEST_MAX_BYTES
        )
        cand = st.state
    dir_idx_rel = builder._resolve_dir_index_rel(cand)
    dir_idx_size = os.stat(cow._base_dir / dir_idx_rel).st_size
    assert 16_000 <= dir_idx_size <= 26_000, f"unexpected dir_idx_size={dir_idx_size}"

    # Build a ~43 KiB catalog at cat_000001.json (single slice already folded).
    cdir = _cow.candidate_dir_rel(cand.candidate_gen)
    buckets: dict[str, dict[str, Any]] = {}
    for i in range(175):
        bname = f"group.g1:m.m{i:03d}:lane-cpu:w1"
        addr = _ready_layout.PersistedBucketAddress(
            owner_key="group.g1",
            eligibility_key=f"m.m{i:03d}",
            lane="cpu",
            width=1,
        )
        buckets[bname] = {
            "bucket_name": bname,
            "address": addr.to_dict(),
            "revision": 1,
            "entry_count": 1,
            "dead_prefix_count": 0,
            "page_offset": 0,
            "page_count": 1,
        }
    cat_payload = {"subsets": {}, "buckets": buckets}
    cat_bytes = len(storage.canonical_json_bytes(cat_payload))
    assert 37_000 <= cat_bytes <= 46_000, f"unexpected cat_bytes={cat_bytes}"
    assert _ready_index._write_candidate_json(
        cow, f"{cdir}/plan/cat_{cand.pages_written:06d}.json", cat_payload, budget=_sub_budget()
    )
    assert _ready_index._write_candidate_json(
        cow, _ready_index._run_meta_rel(cdir, 0), {"page_count": 0}, budget=_sub_budget()
    )

    cur = _ready_index.ReadyRebuildCursor(
        phase="finalize",
        owner_key="group.g1",
        scope_evidence=ev,
        candidate=cand,
        scan_done=True,
        run_head=0,
        run_tail=1,
        emit_done=True,
        emit_bucket_count=cand.pages_written,
        finalize_slice_idx=cand.pages_written,
    )
    # Must advance to publish phase across bounded 123_264 B turns without livelock.
    for _ in range(4):
        res = ready._rebuild_step_finalize(
            scope,
            cur,
            cow,
            budget=_sub_budget(),
            checkpoint_refs=4,
        )
        assert res.cursor is not None
        cur = res.cursor
        if cur.phase == "publish":
            break
    assert cur.phase == "publish"
    assert cur.candidate.manifest_path is not None
    assert (cow._base_dir / f"{cdir}/plan/cat_{cand.pages_written:06d}_spilled.json").exists()
    manifest = cow.read_manifest(cur.candidate.manifest_path, expected_digest=cur.candidate.manifest_digest)
    assert "bucket_catalog_refs" in manifest
    assert manifest["buckets"] == {}


def test_t2_p1_2_scan_and_clear_ids_with_two_pending_expect_pages_under_123kib(tmp_path: Path) -> None:
    """_rebuild_step_scan + _compute_candidate_clear_ids succeed with >=2 pending_expect pages under 123_264 B."""
    layout = project.ProjectLayout(tmp_path / "proj-r9-2")
    layout.tasks_dir.mkdir(parents=True, exist_ok=True)
    # Create a real task dir so scan_directory_resumable_page reads an actual entry.
    tdir = layout.tasks_dir / "t00000000001"
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / "task.json").write_text('{"id":"t00000000001"}', encoding="utf-8")

    ready = _ready_index.ReadyIndex(layout, project_id=_PROJECT_ID)
    scope = kernel.ScopeKey("ready:group.g1")
    cow = ready._cow(scope)
    builder = _cow.CowCandidateBuilder(cow)
    ev = _ready_scope_ev(scope, pending_count=500)
    cand = builder.begin(
        incarnation="inc-r9-2",
        target_rev=1,
        source_evidence_digest=ev.digest(),
        source_scope_rev=0,
        candidate_gen="cand-r9-2",
    )
    cdir = _cow.candidate_dir_rel(cand.candidate_gen)

    # Create 600 pending task intents with realistic tx_ids across >= 2 pending_expect_p*.json pages.
    pending_rows = [
        {
            "tx_id": f"tx-{i:04d}-{'a' * 24}",
            "entity_kind": "task",
            "subject_id": f"t0000000{i:04d}",
            "min_source_rev": 1,
            "op_kind": "task_update",
        }
        for i in range(600)
    ]
    exp_chunks = _ready_index._pack_spill_rows(pending_rows)
    assert len(exp_chunks) >= 2
    for p_idx, p_chunk in enumerate(exp_chunks):
        assert _ready_index._write_candidate_json(
            cow,
            f"{cdir}/pending_expect_p{p_idx:04d}.json",
            {"items": p_chunk},
            budget=_sub_budget(),
            max_bytes=_ready_layout.READY_PAGE_MAX_BYTES,
        )
    # Write compact deduplicated pending_subjects.json as _begin_rebuild_cursor now does.
    pending_subjects = sorted({str(r["subject_id"]) for r in pending_rows})
    assert _ready_index._write_candidate_json(
        cow,
        f"{cdir}/pending_subjects.json",
        {"subjects": pending_subjects},
        budget=_sub_budget(),
        max_bytes=_ready_index._REBUILD_PLAN_MAX_BYTES,
    )
    compact_size = os.stat(cow._base_dir / f"{cdir}/pending_subjects.json").st_size
    assert compact_size < 10_000, f"expected compact pending_subjects.json, got {compact_size}"

    # Fake reader: task-0001 exists at rev=1; tombstones absent.
    ready._reader = SimpleNamespace(  # type: ignore[assignment]
        read_task=lambda _tid, *, ensure_durable=False: None,
        read_task_tombstone=lambda _tid, *, ensure_durable=False: None,
    )
    cur = _ready_index.ReadyRebuildCursor(
        phase="scan",
        owner_key="group.g1",
        scope_evidence=ev,
        candidate=cand,
        pending_count=len(pending_rows),
        pending_expect_pages=len(exp_chunks),
    )

    # Scan must finish cleanly under 123_264 B across bounded turns (no livelock before dir scan reserve).
    for _ in range(4):
        res = ready._rebuild_step_scan(
            scope,
            cur,
            cow,
            actor=_actor(),
            budget=_sub_budget(),
            scan_batch_size=8,
        )
        assert res.status == "incomplete"
        assert res.cursor is not None
        cur = res.cursor
        if cur.scan_done:
            break
    assert cur.scan_done is True

    # _compute_candidate_clear_ids must also succeed under 123_264 B.
    pub_cur = _ready_index.ReadyRebuildCursor(
        phase="publish",
        owner_key="group.g1",
        scope_evidence=ev,
        candidate=builder.finalize_manifest(cand, budget=_sub_budget()).state,
        scan_done=True,
        pending_count=len(pending_rows),
        pending_expect_pages=len(exp_chunks),
    )
    clear_ids = ready._compute_candidate_clear_ids(pub_cur, cow, budget=_sub_budget())
    assert clear_ids is not None
    assert clear_ids == ()


def test_t2_p1_1b_finalize_spills_when_cat_plus_dir_index_exceeds_50k(tmp_path: Path) -> None:
    """_rebuild_step_finalize Phase B spills when cat <= 36 KiB but cat + dir_index > 50_000 B."""
    layout = project.ProjectLayout(tmp_path / "proj-r9-1b-combined")
    ready = _ready_index.ReadyIndex(layout, project_id=_PROJECT_ID)
    scope = kernel.ScopeKey("ready:group.g1")
    cow = ready._cow(scope)
    builder = _cow.CowCandidateBuilder(cow)
    ev = _ready_scope_ev(scope)
    base_cand = builder.begin(
        incarnation="inc-r9-1b-comb",
        target_rev=1,
        source_evidence_digest=ev.digest(),
        source_scope_rev=0,
        candidate_gen="cand-r9-1b-comb",
    )
    cand = _seed_large_dir_index(cow, builder, base_cand, num_dirs=46, key_pad=220)
    while cand.pages_checkpointed < cand.pages_written:
        st = builder._checkpoint_next_dir_node(
            cand, chunk_size=4, budget=_sub_budget(), max_bytes=_cov.COW_MANIFEST_MAX_BYTES
        )
        cand = st.state
    dir_idx_rel = builder._resolve_dir_index_rel(cand)
    dir_idx_size = os.stat(cow._base_dir / dir_idx_rel).st_size
    assert 22_000 <= dir_idx_size <= 32_000

    cdir = _cow.candidate_dir_rel(cand.candidate_gen)
    buckets: dict[str, dict[str, Any]] = {}
    for i in range(95):
        bname = f"group.g1:m.m{i:03d}:lane-cpu:w1"
        addr = _ready_layout.PersistedBucketAddress(
            owner_key="group.g1",
            eligibility_key=f"m.m{i:03d}",
            lane="cpu",
            width=1,
        )
        buckets[bname] = {
            "bucket_name": bname,
            "address": addr.to_dict(),
            "revision": 1,
            "entry_count": 1,
            "dead_prefix_count": 0,
            "page_offset": 0,
            "page_count": 1,
        }
    cat_payload = {"subsets": {}, "buckets": buckets}
    cat_bytes = len(storage.canonical_json_bytes(cat_payload))
    assert cat_bytes <= _ready_index._CAT_SPILL_BYTES
    assert cat_bytes + dir_idx_size > 46_000
    assert _ready_index._write_candidate_json(
        cow, f"{cdir}/plan/cat_{cand.pages_written:06d}.json", cat_payload, budget=_sub_budget()
    )
    assert _ready_index._write_candidate_json(
        cow, _ready_index._run_meta_rel(cdir, 0), {"page_count": 0}, budget=_sub_budget()
    )

    cur = _ready_index.ReadyRebuildCursor(
        phase="finalize",
        owner_key="group.g1",
        scope_evidence=ev,
        candidate=cand,
        scan_done=True,
        run_head=0,
        run_tail=1,
        emit_done=True,
        emit_bucket_count=cand.pages_written,
        finalize_slice_idx=cand.pages_written,
    )
    for _ in range(4):
        res = ready._rebuild_step_finalize(
            scope,
            cur,
            cow,
            budget=_sub_budget(),
            checkpoint_refs=4,
        )
        assert res.cursor is not None
        cur = res.cursor
        if cur.phase == "publish":
            break
    assert cur.phase == "publish"
    assert (cow._base_dir / f"{cdir}/plan/cat_{cand.pages_written:06d}_spilled.json").exists()


def test_t2_p1_2_non_task_pending_intents_write_empty_pending_subjects(tmp_path: Path) -> None:
    """_begin_rebuild_cursor writes empty pending_subjects.json for non-task pending intents."""
    layout = project.ProjectLayout(tmp_path / "proj-r9-2-nontask")
    ready = _ready_index.ReadyIndex(layout, project_id=_PROJECT_ID)
    scope = kernel.ScopeKey("ready:group.g1")
    cow = ready._cow(scope)

    non_task_intents = tuple(
        SimpleNamespace(
            tx_id=kernel.TxId(f"tx-{i:04d}-{'b' * 24}"),
            entity_kind="group",
            subject_id="g1",
            min_source_rev=1,
            op_kind="group_update",
        )
        for i in range(600)
    )
    ev = _ready_scope_ev(scope, pending_count=len(non_task_intents))
    fake_sf = SimpleNamespace(
        capture_scope_evidence=lambda _scopes, *, ensure_durable=True: (ev,),
        read_scope_fence=lambda _s, *, ensure_durable=True: SimpleNamespace(rev=kernel.Revision(1)),
        iter_pending_intents=lambda _snap, *, ensure_durable=True: non_task_intents,
    )
    ready._scope_fences = lambda: fake_sf  # type: ignore[method-assign]
    ready._reader = SimpleNamespace(  # type: ignore[assignment]
        read_group=lambda _g, *, ensure_durable=True: None,
        read_scope_catalog=lambda *, ensure_durable=True: SimpleNamespace(rev=kernel.Revision(1)),
    )
    cur = ready._begin_rebuild_cursor(scope, "group.g1", cow, budget=_sub_budget())
    assert cur is not None
    assert cur.pending_expect_pages >= 2
    cdir = _cow.candidate_dir_rel(cur.candidate.candidate_gen)
    subjects_path = cow._base_dir / f"{cdir}/pending_subjects.json"
    assert subjects_path.exists()
    assert _ready_index._read_candidate_json(cow, f"{cdir}/pending_subjects.json", budget=_sub_budget()) == {
        "subjects": []
    }
    # Scan with no tasks_dir reads compact pending_subjects.json (not pending_expect_p*.json).
    scan_res = ready._rebuild_step_scan(scope, cur, cow, actor=_actor(), budget=_sub_budget(), scan_batch_size=8)
    assert scan_res.cursor is not None
    assert scan_res.cursor.scan_done is True
