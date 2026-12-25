"""Regression tests for Round-8 fixes: T2-P0-3, T2-P1-1, and T1-P1-2."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.projections import coverage as _cov
from qqtools.plugins.qexp.projections.coverage import cow_pages as _cow
from qqtools.plugins.qexp.projections.coverage import publisher as _pub
from qqtools.plugins.qexp.projections.observation import index as _obs_index
from qqtools.plugins.qexp.projections.ready import index as _ready_index

_UTC = datetime(2026, 12, 25, 0, 30, 0, tzinfo=UTC)
_PROJECT_ID = kernel.ProjectId("proj-r8-c2")
_SUB_BYTES = 139_264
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


def _ready_scope_ev(scope: kernel.ScopeKey, *, pending_empty: bool = True) -> _ready_index.ScopeEvidence:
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
        pending_count=0 if pending_empty else 1,
        pending_digest=_digest("pend"),
    )


def _obs_scope_ev(scope: kernel.ScopeKey, *, pending_count: int = 0) -> Any:
    return project.scope_fence.ScopeEvidence(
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


def _ready_row(bucket: str, rank: int, task_id: str) -> dict[str, Any]:
    return {
        "bucket_name": bucket,
        "entry": {
            "task_id": task_id,
            "queue_rank": rank,
            "group_name": "g1",
            "subset_id": None,
            "subset_machines": [],
            "address": "cpu",
        },
    }


def _make_gather_intent(tx_id: str, machine: str, min_rev: int) -> project.PendingTxIntent:
    return project.PendingTxIntent(
        tx_id=kernel.TxId(tx_id),
        entity_kind="gather",
        subject_kind=None,
        subject_id=machine,
        min_source_rev=min_rev,
        expected_graph_rev=None,
        op_kind="gather_update",
        permanent_delete=False,
        registered_at="2026-12-25T00:30:00Z",
    )


def test_t2_p0_3_ready_finalize_skips_cat_during_phase_a_and_persists_spilled_cat(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Phase A skips reading cat_{N}.json & _spill_map; Phase B persists cat_{N}_spilled.json."""
    layout = project.ProjectLayout(tmp_path / "proj")
    ready = _ready_index.ReadyIndex(layout, project_id=_PROJECT_ID)
    scope = kernel.ScopeKey("ready:group.g1")
    cow = ready._cow(scope)
    builder = _cow.CowCandidateBuilder(cow)
    ev = _ready_scope_ev(scope)

    cand = builder.begin(
        incarnation="inc-r8-p03",
        target_rev=1,
        source_evidence_digest=ev.digest(),
        source_scope_rev=0,
        candidate_gen="cand-r8-p03",
    )
    page_count = _cow.COW_INLINE_PAGE_DIR_LIMIT + 2
    for i in range(page_count):
        # Give the first 2 pages ~50 KiB payloads to stress real byte budgets under sub_bytes = 139_264.
        row = _ready_row("b0", i, f"t{i:04d}")
        if i < 2:
            row["entry"]["pad"] = "p" * 48_000
        cand = builder.append_page(
            cand,
            entries=[row],
            min_key=("b0", i, f"t{i:04d}"),
            max_key=("b0", i, f"t{i:04d}"),
        ).state
    assert cand.pages_written == page_count
    assert cand.pages_checkpointed == 0

    cdir = _cow.candidate_dir_rel(cand.candidate_gen)
    # Build a large ~60 KiB catalog (buckets map).
    big_buckets = {
        f"bucket_{i:04d}": {
            "bucket_name": f"bucket_{i:04d}",
            "address": "gpu-" + ("x" * 28),
            "revision": 1,
            "entry_count": 1,
            "dead_prefix_count": 0,
            "page_offset": i % page_count,
            "page_count": 1,
        }
        for i in range(360)
    }
    cat_payload = {"subsets": {}, "buckets": big_buckets}
    cat_bytes = len(storage.canonical_json_bytes(cat_payload))
    assert cat_bytes > 55_000
    unspilled_cat_rel = f"{cdir}/plan/cat_{page_count:06d}.json"
    assert _ready_index._write_candidate_json(
        cow,
        unspilled_cat_rel,
        cat_payload,
        budget=_sub_budget(ops=16, sub_bytes=_SUB_BYTES),
    )
    assert _ready_index._write_candidate_json(
        cow,
        _ready_index._run_meta_rel(cdir, 0),
        {"total_pages": 0},
        budget=_sub_budget(ops=16, sub_bytes=_SUB_BYTES),
    )

    spill_calls = 0
    real_spill = _ready_index._spill_map
    read_paths: list[str] = []
    real_read_candidate = _ready_index._read_candidate_json

    def _counting_spill(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        nonlocal spill_calls
        spill_calls += 1
        return real_spill(*args, **kwargs)

    def _spy_read_candidate(
        store: Any, rel_path: str, *, budget: Any, max_bytes: int = _ready_index._REBUILD_PLAN_MAX_BYTES
    ) -> Any:
        read_paths.append(rel_path)
        return real_read_candidate(store, rel_path, budget=budget, max_bytes=max_bytes)

    monkeypatch.setattr(_ready_index, "_spill_map", _counting_spill)
    monkeypatch.setattr(_ready_index, "_read_candidate_json", _spy_read_candidate)

    cur = _ready_index.ReadyRebuildCursor(
        phase="finalize",
        owner_key="group.g1",
        scope_evidence=ev,
        candidate=cand,
        scan_done=True,
        run_head=0,
        run_tail=1,
        emit_done=True,
        emit_run_page=0,
        emit_run_total_pages=0,
        emit_bucket_count=page_count,
        finalize_slice_idx=page_count,
    )

    # Run Phase A turns under tight sub_bytes = 139_264.
    for _ in range(10):
        res = ready._rebuild_step_finalize(
            scope,
            cur,
            cow,
            budget=_sub_budget(ops=32, sub_bytes=_SUB_BYTES),
            checkpoint_refs=40,
        )
        cur = res.cursor
        if cur.candidate.pages_checkpointed == cur.candidate.pages_written:
            break

    assert cur.candidate.pages_checkpointed == cur.candidate.pages_written
    assert cur.phase == "finalize"
    # Phase A must never have read cat_{N}.json, run _spill_map, or created cat_{N}_spilled.json.
    assert unspilled_cat_rel not in read_paths
    assert spill_calls == 0
    spilled_path = cow._base_dir / f"{cdir}/plan/cat_{page_count:06d}_spilled.json"
    assert not spilled_path.exists()

    # Phase B spills once, writes cat_{N}_spilled.json, and commits manifest within sub_bytes = 139_264.
    res_b = ready._rebuild_step_finalize(
        scope,
        cur,
        cow,
        budget=_sub_budget(ops=64, sub_bytes=_SUB_BYTES),
        checkpoint_refs=40,
    )
    if res_b.cursor.phase != "publish":
        # If the spill turn exhausted bytes before Phase B manifest write, the next turn
        # reads the compact cat_{N}_spilled.json and completes without re-spilling.
        assert spilled_path.exists()
        read_paths.clear()
        res_b = ready._rebuild_step_finalize(
            scope,
            res_b.cursor,
            cow,
            budget=_sub_budget(ops=64, sub_bytes=_SUB_BYTES),
            checkpoint_refs=40,
        )
        assert unspilled_cat_rel not in read_paths
    assert res_b.cursor.phase == "publish"
    assert res_b.cursor.candidate.is_finalized
    assert spill_calls == 1
    assert spilled_path.exists()

    # Verify manifest actually contains owner_key and spilled bucket_catalog_refs (not empty extra_fields).
    manifest_path = cow._base_dir / res_b.cursor.candidate.manifest_path
    manifest_doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest_doc["owner_key"] == "group.g1"
    assert manifest_doc.get("bucket_catalog_refs")
    assert manifest_doc["buckets"] == {}

    # Re-entering finalize with cat_{N}_spilled.json present must NOT read cat_{N}.json or call _spill_map again.
    read_paths.clear()
    cur_retry = _ready_index.ReadyRebuildCursor(
        phase="finalize",
        owner_key="group.g1",
        scope_evidence=ev,
        candidate=cur.candidate,
        scan_done=True,
        run_head=0,
        run_tail=1,
        emit_done=True,
        emit_run_page=0,
        emit_run_total_pages=0,
        emit_bucket_count=page_count,
        finalize_slice_idx=page_count,
    )
    res_retry = ready._rebuild_step_finalize(
        scope,
        cur_retry,
        cow,
        budget=_sub_budget(ops=64, sub_bytes=_SUB_BYTES),
        checkpoint_refs=40,
    )
    assert res_retry.cursor.phase == "publish"
    assert unspilled_cat_rel not in read_paths
    assert spill_calls == 1


def test_t2_p1_1_effective_remaining_ops_and_dir_verify_resume(tmp_path: Path) -> None:
    """effective_remaining_ops walks parents; resume verify respects small leaf size & parent ops."""
    ticks = [0]

    def _clock() -> int:
        ticks[0] += 1000
        return ticks[0]

    parent = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(items_limit=10, operations_limit=5, bytes_limit=100_000, soft_deadline_ms=5000),
        clock_ns=_clock,
    )
    child = parent.sub_budget(items_limit=10, operations_limit=20, bytes_limit=100_000, soft_deadline_ms=5000)
    res = parent.reserve(max_operations=3, max_bytes=100)
    assert res is not None
    res.commit(actual_operations=3, actual_bytes=100)
    assert _cow.effective_remaining_ops(child) == 2

    store = _cow.CowPageStore(
        tmp_path / "cow" / "pages",
        project_id=_PROJECT_ID,
        domain="ready",
        scope_key=kernel.ScopeKey("ready:group.g1"),
    )
    builder = _cow.CowCandidateBuilder(store)
    cand = builder.begin(
        incarnation="inc-r8-p11",
        target_rev=1,
        source_evidence_digest=_digest("src"),
        source_scope_rev=0,
        candidate_gen="cand-r8-p11",
    )
    for i in range(3):
        cand = builder.append_page(
            cand,
            entries=[{"k": i, "v": "small"}],
            min_key=(i,),
            max_key=(i,),
        ).state

    # Fresh dir node path refuses to write d0 when remaining bytes cannot cover dir_node + dir_index + 4096.
    tiny_bytes_budget = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(items_limit=64, operations_limit=64, bytes_limit=4_000, soft_deadline_ms=5000),
        clock_ns=_clock,
    )
    step_blocked = builder.finalize_manifest(
        cand, checkpoint_refs=3, budget=tiny_bytes_budget, max_bytes=_cow.COW_MANIFEST_MAX_BYTES
    )
    assert step_blocked.exhausted_reason is not None
    assert step_blocked.state.dirs_written == 0
    d0_path = store._base_dir / _cow.candidate_dir_node_rel(cand.candidate_gen, 0, 1)
    assert not d0_path.exists()

    # Write a real dir node d0 + verify state to test _resume_verify_existing_dir_node.
    refs = []
    for i in range(3):
        rel = _cow.candidate_page_rel(cand.candidate_gen, i, 1)
        env, _ = store.read_page_measured(rel)
        refs.append(_cow.CowPageRef(rel, env.page_rev, env.min_key, env.max_key, env.entry_count, env.content_digest))
    d0_rel = _cow.candidate_dir_node_rel(cand.candidate_gen, 0, 1)
    dref = store.write_dir_node(incarnation="inc-r8-p11", dir_rev=1, dir_index=0, page_refs=refs, rel_path=d0_rel)
    v_rel = builder._dir_verify_rel(cand.candidate_gen, 0)
    builder._write_dir_verify_state(
        v_rel,
        {
            "incarnation": cand.incarnation,
            "target_rev": cand.target_rev,
            "dir_index": 0,
            "dir_rel": d0_rel,
            "dir_digest": dref.content_digest.value,
            "start": 0,
            "target_len": 3,
            "verified_count": 0,
            "page_refs_chain_digest": _cow._initial_chain_digest().value,
            "page_count": 0,
            "entry_count": 0,
            "last_max_key": None,
        },
        budget=None,
    )

    # Parent budget with only 2 ops left after reading d0+v0 causes _resume_verify_existing_dir_node to pause cleanly.
    tight_ops_child = _sub_budget(ops=32, parent_ops=4, sub_bytes=100_000, parent_bytes=100_000)
    res_ops = builder._resume_verify_existing_dir_node(
        cand,
        dir_rel=d0_rel,
        v_rel=v_rel,
        dir_refs_dicts=[],
        base_page_chain=_cow._initial_chain_digest(),
        base_total_pages=0,
        base_total_entries=0,
        base_prev_max=None,
        budget=tight_ops_child,
        max_bytes=_cow.COW_MANIFEST_MAX_BYTES,
    )
    assert res_ops.exhausted_reason is not None
    assert res_ops.state.pages_checkpointed == 0

    # Real max_bytes = COW_MANIFEST_MAX_BYTES (65_536) succeeds with bounded v_rel/dir_rel reads.
    small_bytes_budget = _sub_budget(ops=32, sub_bytes=58_000, parent_bytes=58_000)
    res_ok = builder._resume_verify_existing_dir_node(
        cand,
        dir_rel=d0_rel,
        v_rel=v_rel,
        dir_refs_dicts=[],
        base_page_chain=_cow._initial_chain_digest(),
        base_total_pages=0,
        base_total_entries=0,
        base_prev_max=None,
        budget=small_bytes_budget,
        max_bytes=_cow.COW_MANIFEST_MAX_BYTES,
    )
    assert res_ok.exhausted_reason is None
    assert res_ok.state.pages_checkpointed == 3
    assert res_ok.state.dirs_written == 1

    # With dirs_written > 0 and ~50 KiB leaf pages under sub_bytes = 139_264, _checkpoint_next_dir_node
    # defers reading prev_idx until leaf verification finishes and completes cleanly.
    cand2 = builder.begin(
        incarnation="inc-r8-p11b",
        target_rev=1,
        source_evidence_digest=_digest("src2"),
        source_scope_rev=0,
        candidate_gen="cand-r8-p11b",
    )
    big_pad = "x" * 48_000
    for i in range(3):
        cand2 = builder.append_page(
            cand2,
            entries=[{"k": i, "v": big_pad}],
            min_key=(i,),
            max_key=(i,),
        ).state
    # Checkpoint page 0 into dir node 0 so dirs_written == 1 and prev_idx exists on disk.
    cand2 = builder._checkpoint_next_dir_node(
        cand2, chunk_size=1, budget=None, max_bytes=_cow.COW_MANIFEST_MAX_BYTES
    ).state
    assert cand2.dirs_written == 1
    assert cand2.pages_checkpointed == 1

    refs_d1 = []
    for i in range(1, 3):
        rel = _cow.candidate_page_rel(cand2.candidate_gen, i, 1)
        env, _ = store.read_page_measured(rel)
        refs_d1.append(
            _cow.CowPageRef(rel, env.page_rev, env.min_key, env.max_key, env.entry_count, env.content_digest)
        )
    d1_rel = _cow.candidate_dir_node_rel(cand2.candidate_gen, 1, 1)
    d1_ref = store.write_dir_node(incarnation="inc-r8-p11b", dir_rev=1, dir_index=1, page_refs=refs_d1, rel_path=d1_rel)
    v1_rel = builder._dir_verify_rel(cand2.candidate_gen, 1)
    builder._write_dir_verify_state(
        v1_rel,
        {
            "incarnation": cand2.incarnation,
            "target_rev": cand2.target_rev,
            "dir_index": 1,
            "dir_rel": d1_rel,
            "dir_digest": d1_ref.content_digest.value,
            "start": 1,
            "target_len": 2,
            "verified_count": 0,
            "page_refs_chain_digest": cand2.page_refs_chain_digest.value,
            "page_count": 1,
            "entry_count": 1,
            "last_max_key": [0],
        },
        budget=None,
    )
    # Drive via _checkpoint_next_dir_node under sub_bytes = 139_264 until dirs_written == 2.
    cur_c2 = cand2
    for _ in range(6):
        step = builder._checkpoint_next_dir_node(
            cur_c2,
            chunk_size=2,
            budget=_sub_budget(ops=32, sub_bytes=_SUB_BYTES, parent_bytes=_PARENT_BYTES),
            max_bytes=_cow.COW_MANIFEST_MAX_BYTES,
        )
        cur_c2 = step.state
        if cur_c2.dirs_written == 2:
            break
    assert cur_c2.dirs_written == 2
    assert cur_c2.pages_checkpointed == 3


def test_t1_p1_2_gather_leaf_skipped_in_reconcile_and_cleared_in_rebuilds(tmp_path: Path) -> None:
    """Gather leaf intents are skipped_unmaterializable in reconcile and cleared in Ready/Obs rebuilds."""
    slot_ready = SimpleNamespace(rev=kernel.Revision(5))
    slot_stale = SimpleNamespace(rev=kernel.Revision(2))

    def _read_gather(machine: kernel.MachineName, *, ensure_durable: bool = False) -> Any:
        assert ensure_durable is True
        return slot_ready if machine.value == "m-ready" else slot_stale

    fake_reader = SimpleNamespace(read_gather_slot=_read_gather)

    intent_ready = _make_gather_intent("tx-g-ready", "m-ready", 5)
    intent_stale = _make_gather_intent("tx-g-stale", "m-stale", 5)

    # publisher._resolve_single_intent: leaf scope MUST return skipped_unmaterializable when rev >= min_source_rev,
    # and skipped_pending when gather lock is contended (in-flight writer) while rev < min_source_rev.
    from contextlib import nullcontext

    fake_pub_self = SimpleNamespace(
        _locks=SimpleNamespace(
            assert_stack_empty=lambda: None,
            gather_key=lambda m: f"gather:{m.value}",
        ),
        _hold_entity_lock=lambda _lock_key, **_kw: nullcontext(False),
    )
    prep_leaf = _pub.MonotonicProjectionPublisher._resolve_single_intent(  # type: ignore[arg-type]
        fake_pub_self,
        intent_ready,
        is_leaf=True,
        reader=fake_reader,
        actor=_actor(),
        task_delta_builder=None,
        dependency_delta_builder=None,
        submission_delta_builder=None,
        domain_meta_builder=None,
    )
    assert isinstance(prep_leaf, _pub.StalledIntentResolution)
    assert prep_leaf.action == "skipped_unmaterializable"

    prep_leaf_stale = _pub.MonotonicProjectionPublisher._resolve_single_intent(  # type: ignore[arg-type]
        fake_pub_self,
        intent_stale,
        is_leaf=True,
        reader=fake_reader,
        actor=_actor(),
        task_delta_builder=None,
        dependency_delta_builder=None,
        submission_delta_builder=None,
        domain_meta_builder=None,
    )
    assert isinstance(prep_leaf_stale, _pub.StalledIntentResolution)
    assert prep_leaf_stale.action == "skipped_pending"

    # ReadyIndex._clearable
    assert _ready_index._clearable(fake_reader, intent_ready, {}) is True  # type: ignore[arg-type]
    assert _ready_index._clearable(fake_reader, intent_stale, {}) is False  # type: ignore[arg-type]

    # ReadyIndex._compute_candidate_clear_ids
    layout = project.ProjectLayout(tmp_path / "proj-gather")
    ready = _ready_index.ReadyIndex(layout, project_id=_PROJECT_ID)
    scope = kernel.ScopeKey("ready:group.g1")
    cow = ready._cow(scope)
    builder = _cow.CowCandidateBuilder(cow)
    ev = _ready_scope_ev(scope, pending_empty=False)
    cand = builder.begin(
        incarnation="inc-r8-gather",
        target_rev=1,
        source_evidence_digest=ev.digest(),
        source_scope_rev=0,
        candidate_gen="cand-r8-gather",
    )
    cdir = _cow.candidate_dir_rel(cand.candidate_gen)
    _ready_index._write_candidate_json(
        cow,
        f"{cdir}/pending_expect_p0000.json",
        {
            "items": [
                {
                    "tx_id": "tx-g-ready",
                    "entity_kind": "gather",
                    "subject_id": "m-ready",
                    "min_source_rev": 5,
                    "op_kind": "gather_update",
                    "pre_gather_rev": 5,
                },
                {
                    "tx_id": "tx-g-stale",
                    "entity_kind": "gather",
                    "subject_id": "m-stale",
                    "min_source_rev": 5,
                    "op_kind": "gather_update",
                    "pre_gather_rev": 2,
                },
            ]
        },
        budget=_sub_budget(),
    )
    ready._reader = fake_reader  # type: ignore[assignment]
    cur = _ready_index.ReadyRebuildCursor(
        phase="publish",
        owner_key="group.g1",
        scope_evidence=ev,
        candidate=builder.finalize_manifest(cand, budget=_sub_budget()).state,
        scan_done=True,
        pending_count=2,
        pending_expect_pages=1,
    )
    clear_ids = ready._compute_candidate_clear_ids(cur, cow, budget=_sub_budget())
    assert clear_ids is not None
    assert {tx.value for tx in clear_ids} == {"tx-g-ready"}

    # ObservationIndex._step_plan_floors clears tx-g-ready and retains tx-g-stale.
    obs = _obs_index.ObservationIndex(layout, project_id=_PROJECT_ID)
    hx = "00"
    obs_scope = kernel.ScopeKey(f"obs:{hx}")
    obs_cow = obs.cow_store_for_shard(hx)
    obs_builder = _cow.CowCandidateBuilder(obs_cow)
    obs_ev = _obs_scope_ev(obs_scope, pending_count=2)
    obs_cand = obs_builder.begin(
        incarnation="inc-r8-gather-obs",
        target_rev=1,
        source_evidence_digest=obs_ev.digest(),
        source_scope_rev=0,
        candidate_gen="cand-r8-gather-obs",
    )
    _obs_index._write_spill_json(
        obs_cow,
        _obs_index._pre_gather_revs_rel(obs_cand.candidate_gen),
        {"revs": {"m-ready": 5, "m-stale": 2}},
        budget=_sub_budget(),
    )
    fake_fence = SimpleNamespace(rev=kernel.Revision(1), scope_incarnation=kernel.Incarnation("inc-f1"))
    fake_obs_reader = SimpleNamespace(
        read_gather_slot=_read_gather,
        read_scope_fence=lambda _s, *, ensure_durable=False: fake_fence,
    )
    fake_pub = SimpleNamespace(
        read_all_pending_intents=lambda _f, *, ensure_durable=False: (intent_ready, intent_stale)
    )
    obs._reader = fake_obs_reader  # type: ignore[assignment]
    obs._compute_preserved_floors = lambda *_a, **_kw: {}  # type: ignore[method-assign]
    obs_cur = _obs_index.ObservationRebuildCursor(
        shard_hex=hx,
        phase="plan_floors",
        view_index=0,
        emit_page_idx=0,
        tasks_dir_stamp=None,
        tasks_dir_cookie=None,
        tomb_dir_stamp=None,
        tomb_dir_cookie=None,
        run_heads=_obs_index._ZERO_VIEW_MAP,
        run_tails=_obs_index._ZERO_VIEW_MAP,
        merge_active=False,
        merge_left_page=0,
        merge_left_idx=0,
        merge_right_page=0,
        merge_right_idx=0,
        merge_out_page=0,
        obs_pages_written=0,
        plan_obs_page_idx=0,
        candidate_state=obs_cand,
        source_evidence=obs_ev,
        covered_rev=0,
        entry_count=0,
        phase_counts={},
        paused_queued_count=0,
        view_counts=_obs_index._ZERO_VIEW_MAP,
        expected_view_counts=_obs_index._ZERO_VIEW_MAP,
        clear_tx_count=0,
        clear_tx_pages=0,
    )
    next_obs_cur, early = obs._step_plan_floors(hx, obs_scope, obs_cur, obs_cow, fake_pub, budget=_sub_budget())  # type: ignore[arg-type]
    assert early is None
    assert next_obs_cur.clear_tx_count == 1
    cleared_doc = _obs_index._read_spill_json(
        obs_cow, _obs_index._clear_tx_ids_rel(obs_cand.candidate_gen, 0), budget=_sub_budget()
    )
    assert set(cleared_doc["tx_ids"]) == {"tx-g-ready"}
