"""Regression tests for Wave 10 Card C4 (ObservationIndex sub_budget livelocks, ckpt_refs, unborn gather clearing)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.project.scope_fence import PendingTxIntent
from qqtools.plugins.qexp.projections import coverage as _cov
from qqtools.plugins.qexp.projections.coverage import cow_pages as _cow
from qqtools.plugins.qexp.projections.observation import index as _obs_index
from qqtools.plugins.qexp.projections.observation import layout as _obs_layout

_UTC = datetime(2026, 12, 25, 1, 45, 0, tzinfo=UTC)
_PROJECT_ID = kernel.ProjectId("proj-r10-c4")
_PARENT_BYTES = 262_144
_SUB_BYTES_96K = 96 * 1024
_SUB_BYTES_123K = 123_264
_SUB_BYTES_64K = 64 * 1024


def _digest(label: str) -> kernel.Digest:
    return kernel.Digest(storage.canonical_json_digest({"label": label}))


def _sub_budget(
    *,
    items: int = 64,
    ops: int = 256,
    sub_bytes: int = _SUB_BYTES_123K,
    parent_bytes: int = _PARENT_BYTES,
) -> kernel.WorkBudget:
    ticks = [0]

    def _clock() -> int:
        ticks[0] += 1000
        return ticks[0]

    parent = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=items,
            operations_limit=ops,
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


def _obs_scope_ev(scope: kernel.ScopeKey, *, pending_count: int = 0, rev: int = 0) -> project.scope_fence.ScopeEvidence:
    return project.scope_fence.ScopeEvidence(
        scope_key=scope,
        exists=rev > 0,
        scope_incarnation=kernel.Incarnation("inc-scope-1") if rev > 0 else None,
        cell_incarnation=kernel.Incarnation("inc-cell-1") if rev > 0 else None,
        rev=rev,
        covered_rev=0,
        view_root=None,
        view_root_digest=None,
        domain_meta_digest=_digest("meta"),
        pending_count=pending_count,
        pending_digest=_digest("pend"),
    )


def _obs_item(task_id: str, pad: str = "") -> tuple[tuple[str, ...], dict[str, Any]]:
    row = {
        "task_id": task_id,
        "source_task_rev": 1,
        "tombstone_bit": 0,
        "submission_op_id": None,
        "name": f"n-{task_id}-{pad}",
        "group_name": "g1",
        "phase": "queued",
        "paused": False,
        "phase_changed_at": "2026-12-25T00:00:00+00:00",
        "lane": "gpu",
        "requested_gpus": 1,
        "requested_cpus": 4,
        "queue_rank": 1,
        "claim_machine": None,
        "current_attempt_id": None,
        "created_at": "2026-12-25T00:00:00+00:00",
    }
    return _obs_layout.primary_key(task_id), row


def _make_cand(
    scope: kernel.ScopeKey,
    ev: project.scope_fence.ScopeEvidence,
    gen: str,
    *,
    entries_written: int = 0,
    pages_written: int = 0,
    is_finalized: bool = False,
    manifest_path: str | None = None,
    manifest_digest: kernel.Digest | None = None,
) -> _cow.CowCandidateState:
    return _cow.CowCandidateState(
        candidate_gen=gen,
        incarnation="inc-r10-1",
        target_rev=ev.rev + 1,
        pages_written=pages_written,
        entries_written=entries_written,
        source_evidence_digest=ev.digest(),
        source_scope_rev=ev.rev,
        page_refs_chain_digest=_cow._initial_chain_digest(),
        last_max_key=None,
        dirs_written=0,
        pages_checkpointed=0,
        dir_refs_chain_digest=_cow._initial_chain_digest(),
        scan_cursor=None,
        manifest_path=manifest_path if is_finalized else None,
        manifest_digest=manifest_digest if is_finalized else None,
    )


def _base_cursor(
    hx: str,
    cand: _cow.CowCandidateState,
    ev: project.scope_fence.ScopeEvidence,
    **overrides: Any,
) -> _obs_index.ObservationRebuildCursor:
    kwargs: dict[str, Any] = {
        "shard_hex": hx,
        "phase": "merge_views",
        "view_index": 0,
        "emit_page_idx": 0,
        "tasks_dir_stamp": None,
        "tasks_dir_cookie": None,
        "tomb_dir_stamp": None,
        "tomb_dir_cookie": None,
        "run_heads": dict(_obs_index._ZERO_VIEW_MAP),
        "run_tails": dict(_obs_index._ZERO_VIEW_MAP),
        "merge_active": False,
        "merge_left_page": 0,
        "merge_left_idx": 0,
        "merge_right_page": 0,
        "merge_right_idx": 0,
        "merge_out_page": 0,
        "obs_pages_written": 0,
        "plan_obs_page_idx": 0,
        "plan_v5_pages_written": 0,
        "candidate_state": cand,
        "source_evidence": ev,
        "covered_rev": 1,
        "entry_count": 0,
        "phase_counts": {},
        "paused_queued_count": 0,
        "view_counts": _obs_index._ZERO_VIEW_MAP,
        "expected_view_counts": _obs_index._ZERO_VIEW_MAP,
        "clear_tx_count": 0,
        "clear_tx_pages": 0,
    }
    kwargs.update(overrides)
    return _obs_index.ObservationRebuildCursor(**kwargs)


def test_c4_spill_page_size_24k_and_bounded_read_reservation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert _obs_index._OBS_SPILL_MAX_BYTES == 24 * 1024
    layout = project.ProjectLayout(tmp_path / "proj-c4-spill")
    obs = _obs_index.ObservationIndex(layout, project_id=_PROJECT_ID)
    cow = obs.cow_store_for_shard("00")
    gen = "cand-c4-spill"

    pad = "x" * 200
    items = sorted(
        (_obs_item(kernel.TaskId.from_entropy((i + 1).to_bytes(8, "big")).value, pad) for i in range(120)),
        key=lambda kv: kv[0],
    )
    pages = _obs_index._write_sorted_spill_run(
        cow, gen, "0", 0, items, budget=_sub_budget(sub_bytes=512_000, parent_bytes=512_000)
    )
    assert pages >= 2
    for p_idx in range(pages):
        p = cow._base_dir / _obs_index._spill_run_page_rel(gen, "0", 0, p_idx)
        assert p.stat().st_size <= _obs_index._OBS_SPILL_MAX_BYTES

    seen_limits: list[int] = []
    orig_read = cow._read_json_measured

    def _spy(rel_path: str, limit: int, rec: str, raw_digest: Any, *, budget: Any = None) -> Any:
        seen_limits.append(limit)
        return orig_read(rel_path, limit, rec, raw_digest, budget=budget)

    monkeypatch.setattr(cow, "_read_json_measured", _spy)
    meta = _obs_index._read_spill_json(cow, _obs_index._spill_run_meta_rel(gen, "0", 0), budget=_sub_budget())
    assert meta["page_count"] == pages
    assert seen_limits == [4096]


def test_c4_merge_views_completes_under_96k_sub_budget(tmp_path: Path) -> None:
    layout = project.ProjectLayout(tmp_path / "proj-c4-merge-96k")
    obs = _obs_index.ObservationIndex(layout, project_id=_PROJECT_ID)
    hx = "00"
    scope = kernel.ScopeKey(f"obs:{hx}")
    cow = obs.cow_store_for_shard(hx)
    ev = _obs_scope_ev(scope)
    cand = _make_cand(scope, ev, "cand-c4-merge")

    pad = "m" * 200
    left_items = sorted(
        (_obs_item(kernel.TaskId.from_entropy((i * 2 + 1).to_bytes(8, "big")).value, pad) for i in range(160)),
        key=lambda kv: kv[0],
    )
    right_items = sorted(
        (_obs_item(kernel.TaskId.from_entropy((i * 2 + 2).to_bytes(8, "big")).value, pad) for i in range(160)),
        key=lambda kv: kv[0],
    )
    _obs_index._write_sorted_spill_run(
        cow, cand.candidate_gen, "0", 0, left_items, budget=_sub_budget(sub_bytes=512_000, parent_bytes=512_000)
    )
    _obs_index._write_sorted_spill_run(
        cow, cand.candidate_gen, "0", 1, right_items, budget=_sub_budget(sub_bytes=512_000, parent_bytes=512_000)
    )

    tails = dict(_obs_index._ZERO_VIEW_MAP)
    tails["0"] = 2
    cur = _base_cursor(
        hx, cand, ev, phase="merge_views", run_tails=tails, entry_count=320, phase_counts={"queued": 320}
    )

    turns = 0
    while cur.phase == "merge_views":
        budget = _sub_budget(sub_bytes=_SUB_BYTES_96K, parent_bytes=_PARENT_BYTES)
        cur, early = obs._step_merge_views(scope, cur, cow, budget=budget)
        assert budget.snapshot().bytes_consumed <= _SUB_BYTES_96K
        turns += 1
        assert turns <= 64
        if early is not None:
            cur = early.cursor  # type: ignore[assignment]
    assert cur.phase == "emit_views"
    out_run = cur.run_heads["0"]
    out_meta = _obs_index._read_spill_json(
        cow, _obs_index._spill_run_meta_rel(cand.candidate_gen, "0", out_run), budget=_sub_budget()
    )
    merged_keys: list[tuple[str, ...]] = []
    for p_idx in range(int(out_meta["page_count"])):
        merged_keys.extend(
            k
            for k, _ in _obs_index._read_spill_page_items(
                cow, cand.candidate_gen, "0", out_run, p_idx, budget=_sub_budget()
            )
        )
    assert merged_keys == sorted([k for k, _ in left_items] + [k for k, _ in right_items])


def test_c4_scan_tasks_makes_progress_under_64k_sub_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proj_root = tmp_path / "proj-c4-scan-64k"
    store = project.ProjectStore(proj_root, storage=storage.DurableStore(), require_class_a_for_multiwriter=False)
    store.initialize_project(actor=_actor(), project_id=_PROJECT_ID, updated_at=_UTC)
    layout = store.layout
    obs = _obs_index.ObservationIndex(layout, project_id=_PROJECT_ID, project_store=store)

    hx = "00"
    created_tids: list[kernel.TaskId] = []
    seed = 1
    while len(created_tids) < 6:
        tid = kernel.TaskId.from_entropy(seed.to_bytes(8, "big"))
        seed += 1
        if _obs_index.observation_shard_hex(tid) != hx:
            continue
        layout.task_dir(tid).mkdir(parents=True, exist_ok=True)
        created_tids.append(tid)

    scope = kernel.ScopeKey(f"obs:{hx}")
    cow = obs.cow_store_for_shard(hx)
    ev = _obs_scope_ev(scope)
    cand = _make_cand(scope, ev, "cand-c4-scan")
    cur = _base_cursor(hx, cand, ev, phase="scan_tasks")

    seen_limits: list[int] = []
    orig_scan = storage.scan_directory_resumable_page

    def _spy_scan(*args: Any, **kwargs: Any) -> Any:
        seen_limits.append(int(kwargs["limit"]))
        return orig_scan(*args, **kwargs)

    monkeypatch.setattr(storage, "scan_directory_resumable_page", _spy_scan)
    monkeypatch.setattr(obs._reader, "read_task_tombstone", lambda tid, ensure_durable=True: None)
    monkeypatch.setattr(
        _obs_index.ObservationRow,
        "from_task_aggregate",
        classmethod(lambda cls, agg: cls(**agg.row_dict)),
    )
    monkeypatch.setattr(
        obs._reader,
        "read_task",
        lambda tid, ensure_durable=True: SimpleNamespace(
            row_dict={
                "task_id": tid.value,
                "source_task_rev": 1,
                "tombstone_bit": 0,
                "submission_op_id": None,
                "name": f"task-{tid.value[:8]}",
                "group_name": None,
                "phase": "queued",
                "paused": False,
                "phase_changed_at": "2026-12-25T00:00:00+00:00",
                "lane": "gpu",
                "requested_gpus": 1,
                "requested_cpus": 4,
                "queue_rank": 1,
                "claim_machine": None,
                "current_attempt_id": None,
                "created_at": "2026-12-25T00:00:00+00:00",
            }
        ),
    )
    pub: Any = SimpleNamespace()
    turns = 0
    while cur.phase == "scan_tasks":
        budget = _sub_budget(sub_bytes=_SUB_BYTES_64K, parent_bytes=_PARENT_BYTES)
        cur, early = obs._step_scan_tasks(hx, scope, cur, cow, pub, actor=_actor(), budget=budget)
        assert budget.snapshot().bytes_consumed <= _SUB_BYTES_64K
        turns += 1
        assert turns <= 32
        if early is not None:
            cur = early.cursor  # type: ignore[assignment]
    assert seen_limits
    assert max(seen_limits) <= 2
    assert cur.entry_count == len(created_tids)


def test_c4_plan_floors_resumes_multipage_obs_state_and_v5_under_96k(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout = project.ProjectLayout(tmp_path / "proj-c4-plan-floors")
    obs = _obs_index.ObservationIndex(layout, project_id=_PROJECT_ID)
    hx = "00"
    scope = kernel.ScopeKey(f"obs:{hx}")
    cow = obs.cow_store_for_shard(hx)
    ev = _obs_scope_ev(scope, pending_count=1, rev=2)
    cand = _make_cand(scope, ev, "cand-c4-plan")

    # Seed 2 observation spill pages with a legacy obs_state_0 schema check.
    tids = []
    seed = 1
    while len(tids) < 200:
        tid = kernel.TaskId.from_entropy(seed.to_bytes(8, "big"))
        seed += 1
        if _obs_index.observation_shard_hex(tid) == hx:
            tids.append(tid)
    _obs_index._write_spill_json(
        cow,
        _obs_index._obs_page_rel(cand.candidate_gen, 0),
        {"records": [{"t": t.value, "r": 1, "b": 1, "s": "d"} for t in tids[:100]]},
        budget=_sub_budget(sub_bytes=512_000, parent_bytes=512_000),
    )
    _obs_index._write_spill_json(
        cow,
        _obs_index._obs_page_rel(cand.candidate_gen, 1),
        {"records": [{"t": t.value, "r": 2, "b": 1, "s": "d"} for t in tids[100:]]},
        budget=_sub_budget(sub_bytes=512_000, parent_bytes=512_000),
    )

    fence = SimpleNamespace(
        scope_key=scope,
        rev=kernel.Revision(2),
        covered_rev=0,
        pending={},
    )
    # One un-clearable submission intent keeps View '5' floors preserved across > 1 page.
    pending_intent = PendingTxIntent(
        tx_id=kernel.TxId("tx-keep-1"),
        entity_kind="submission",
        subject_kind=None,
        subject_id="op-keep-1",
        min_source_rev=1,
        expected_graph_rev=None,
        op_kind="submit",
        permanent_delete=False,
        registered_at="2026-12-25T00:00:00Z",
    )
    monkeypatch.setattr(obs._reader, "read_scope_fence", lambda s, ensure_durable=True: fence)
    monkeypatch.setattr(obs._reader, "read_submission_manifest", lambda op, ensure_durable=True: None)
    pub = SimpleNamespace(read_all_pending_intents=lambda f, ensure_durable=True: (pending_intent,))

    # Build a synthetic multi-page View '5' (> 24 KiB) to verify resumable per-page emission.
    orig_write = _obs_index._write_spill_json
    v5_writes = 0
    failed_once = False
    decision_seen = False

    def _fail_second_v5_page(
        c: _cow.CowPageStore,
        rel: str,
        payload: Any,
        *,
        max_bytes: int = _obs_index._OBS_SPILL_MAX_BYTES,
        budget: Any = None,
    ) -> int:
        nonlocal v5_writes, failed_once, decision_seen
        if rel.endswith("clear_decision.json"):
            decision_seen = True
        elif decision_seen and "/spill/v5_" in rel and "_p" in rel:
            v5_writes += 1
            if v5_writes == 2 and not failed_once:
                failed_once = True
                raise _cov.ProjectionUnavailableError(
                    "budget_exhausted",
                    "injected v5 mid-run exhaustion",
                    reason=_cov.ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref(),
                )
        return orig_write(c, rel, payload, max_bytes=max_bytes, budget=budget)

    monkeypatch.setattr(_obs_index, "_write_spill_json", _fail_second_v5_page)

    # Lower spill limit in-test so View '5' deterministically spans >= 2 pages.
    monkeypatch.setattr(_obs_index, "_OBS_SPILL_MAX_BYTES", 2048)

    # Extra synthetic floors ensure v5 spans >= 2 pages.
    big_floors = {t.value: _cov.DeletionFloor(rev=(1,), tombstone_bit=1) for t in tids}
    monkeypatch.setattr(
        obs,
        "_compute_preserved_floors",
        lambda hx_, f_, live_, tomb_, candidate_task_ids=None: big_floors,
    )

    cur = _base_cursor(hx, cand, ev, phase="plan_floors", obs_pages_written=2)
    cur_partial, early = obs._step_plan_floors(
        hx, scope, cur, cow, pub, budget=_sub_budget(sub_bytes=_SUB_BYTES_96K, parent_bytes=_PARENT_BYTES)
    )
    assert early is not None
    assert early.status == "incomplete"
    assert cur_partial.phase == "plan_floors"
    assert cur_partial.plan_v5_pages_written == 1

    # Round-trip cursor to confirm new field serializes cleanly.
    cur_rt = _obs_index.ObservationRebuildCursor.from_dict(cur_partial.to_dict())
    assert cur_rt.plan_v5_pages_written == 1

    # With no pending task intents, Step 1 emits extra dir_tombs directly as v5 runs (0 obs_state writes),
    # and clear_decision.json freezes the clearance decision before Step 2 emits View '5'.
    assert cur_rt.plan_obs_state_idx == -1
    assert cur_rt.run_tails["5"] == 2
    assert (cow._base_dir / _obs_index._clear_decision_rel(cand.candidate_gen)).exists()

    # On resume, Step 2 MUST NOT re-evaluate live submission manifests or gather slots.
    live_calls = 0

    def _forbid_live(op: Any, ensure_durable: bool = True) -> None:
        nonlocal live_calls
        live_calls += 1
        return None

    monkeypatch.setattr(obs._reader, "read_submission_manifest", _forbid_live)

    cur_done, early2 = obs._step_plan_floors(
        hx, scope, cur_rt, cow, pub, budget=_sub_budget(sub_bytes=_SUB_BYTES_96K, parent_bytes=_PARENT_BYTES)
    )
    assert early2 is None
    assert live_calls == 0
    assert cur_done.phase == "merge_views"
    assert cur_done.plan_v5_pages_written == 0
    assert cur_done.plan_obs_state_idx == -1
    assert cur_done.run_tails["5"] == cur_done.run_heads["5"] + 3

    # Merging the 3 View '5' runs deduplicates overlapping floor keys and updates expected_view_counts['5'].
    cur_merge = cur_done
    while cur_merge.phase == "merge_views":
        cur_merge, early_m = obs._step_merge_views(
            scope, cur_merge, cow, budget=_sub_budget(sub_bytes=_SUB_BYTES_96K, parent_bytes=_PARENT_BYTES)
        )
        if early_m is not None:
            cur_merge = early_m.cursor  # type: ignore[assignment]
    assert cur_merge.phase == "emit_views"
    assert cur_merge.expected_view_counts["5"] == len(big_floors)


def test_c4_finalize_ckpt_refs_gt_1_and_publish_yields_with_clear_tx_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj_root = tmp_path / "proj-c4-fin-pub"
    store = project.ProjectStore(proj_root, storage=storage.DurableStore(), require_class_a_for_multiwriter=False)
    store.initialize_project(actor=_actor(), project_id=_PROJECT_ID, updated_at=_UTC)
    layout = store.layout
    obs = _obs_index.ObservationIndex(layout, project_id=_PROJECT_ID, project_store=store)
    hx = "00"
    scope = kernel.ScopeKey(f"obs:{hx}")
    cow = obs.cow_store_for_shard(hx)
    ev = _obs_scope_ev(scope, pending_count=2, rev=0)
    cand = _make_cand(scope, ev, "cand-c4-fin")

    # Write 2 clear_tx_ids pages.
    gen = cand.candidate_gen
    tx_ids = [kernel.TxId(f"tx-clear-{i:03d}") for i in range(4)]
    _obs_index._write_spill_json(
        cow, _obs_index._clear_tx_ids_rel(gen, 0), {"tx_ids": [tx.value for tx in tx_ids[:2]]}, budget=_sub_budget()
    )
    _obs_index._write_spill_json(
        cow, _obs_index._clear_tx_ids_rel(gen, 1), {"tx_ids": [tx.value for tx in tx_ids[2:]]}, budget=_sub_budget()
    )

    cur = _base_cursor(
        hx,
        cand,
        ev,
        phase="finalize",
        view_index=len(_obs_layout.OBSERVATION_VIEW_TAGS),
        clear_tx_count=4,
        clear_tx_pages=2,
    )

    seen_ckpt: list[int] = []
    orig_finalize = _cow.CowCandidateBuilder.finalize_manifest

    def _spy_finalize(self: Any, state: Any, **kwargs: Any) -> Any:
        seen_ckpt.append(int(kwargs["checkpoint_refs"]))
        # Simulate finalize consuming almost all remaining bytes so publish must yield cleanly.
        b: kernel.WorkBudget = kwargs["budget"]
        res = b.reserve(max_operations=1, max_bytes=_SUB_BYTES_123K - 6000)
        if res is not None:
            res.commit(actual_operations=1, actual_bytes=_SUB_BYTES_123K - 6000)
        return orig_finalize(self, state, **kwargs)

    monkeypatch.setattr(_cow.CowCandidateBuilder, "finalize_manifest", _spy_finalize)
    monkeypatch.setattr(
        project.scope_fence.ScopeFenceStore,
        "verify_scope_evidence_unchanged",
        lambda self, *args, **kwargs: (),
    )
    monkeypatch.setattr(
        _cov.MonotonicProjectionPublisher,
        "publish_candidate_rebuild",
        lambda self, *args, **kwargs: SimpleNamespace(
            clear_tx_ids=kwargs["clear_tx_ids"],
            published_rev=2,
        ),
    )

    step1 = obs.rebuild_shard_step(
        hx,
        actor=_actor(),
        budget=_sub_budget(sub_bytes=_SUB_BYTES_123K, parent_bytes=_PARENT_BYTES),
        cursor=cur,
        updated_at=_UTC,
    )
    assert seen_ckpt and seen_ckpt[0] > 1
    assert step1.status == "incomplete"
    assert step1.cursor is not None
    assert step1.cursor.phase == "publish"

    step2 = obs.rebuild_shard_step(
        hx,
        actor=_actor(),
        budget=_sub_budget(sub_bytes=_SUB_BYTES_123K, parent_bytes=_PARENT_BYTES),
        cursor=step1.cursor,
        updated_at=_UTC,
    )
    assert step2.status == "completed"
    assert step2.rebuild_result is not None
    assert len(step2.rebuild_result.clear_tx_ids) == 4


def test_c4_unborn_gather_intent_cleared_in_plan_floors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proj_root = tmp_path / "proj-c4-unborn-gather"
    store = project.ProjectStore(proj_root, storage=storage.DurableStore(), require_class_a_for_multiwriter=False)
    store.initialize_project(actor=_actor(), project_id=_PROJECT_ID, updated_at=_UTC)
    layout = store.layout
    obs = _obs_index.ObservationIndex(layout, project_id=_PROJECT_ID, project_store=store)
    hx = "00"
    scope = kernel.ScopeKey(f"obs:{hx}")
    cow = obs.cow_store_for_shard(hx)
    ev = _obs_scope_ev(scope, pending_count=1, rev=2)
    cand = _make_cand(scope, ev, "cand-c4-gather")

    fence = SimpleNamespace(
        scope_key=scope,
        rev=kernel.Revision(2),
        covered_rev=0,
        pending={},
    )
    gather_intent = PendingTxIntent(
        tx_id=kernel.TxId("tx-unborn-gather-1"),
        entity_kind="gather",
        subject_kind=None,
        subject_id="m-unborn",
        min_source_rev=5,
        expected_graph_rev=None,
        op_kind="gather",
        permanent_delete=False,
        registered_at="2026-12-25T00:00:00Z",
    )
    monkeypatch.setattr(obs._reader, "read_scope_fence", lambda s, ensure_durable=True: fence)
    monkeypatch.setattr(
        obs._reader,
        "read_gather_slot",
        lambda machine, ensure_durable=True: SimpleNamespace(rev=None),
    )
    pub = SimpleNamespace(read_all_pending_intents=lambda f, ensure_durable=True: (gather_intent,))

    cur = _base_cursor(hx, cand, ev, phase="plan_floors")
    cur_done, early = obs._step_plan_floors(
        hx, scope, cur, cow, pub, budget=_sub_budget(sub_bytes=_SUB_BYTES_96K, parent_bytes=_PARENT_BYTES)
    )
    assert early is None
    assert cur_done.phase == "merge_views"
    assert cur_done.clear_tx_count == 1
    assert cur_done.clear_tx_pages == 1
    assert cur_done.covered_rev == ev.rev + 1
    assert cur_done.expected_view_counts["5"] == 0


def test_c4_plan_floors_large_40k_obs_state_under_96k_and_gather_busy_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj_root = tmp_path / "proj-c4-large-obs"
    store = project.ProjectStore(proj_root, storage=storage.DurableStore(), require_class_a_for_multiwriter=False)
    store.initialize_project(actor=_actor(), project_id=_PROJECT_ID, updated_at=_UTC)
    layout = store.layout
    obs = _obs_index.ObservationIndex(layout, project_id=_PROJECT_ID, project_store=store)
    hx = "00"
    scope = kernel.ScopeKey(f"obs:{hx}")
    cow = obs.cow_store_for_shard(hx)
    ev = _obs_scope_ev(scope, pending_count=1, rev=2)
    cand = _make_cand(scope, ev, "cand-c4-large-obs")

    # Build 3 obs pages totaling > 40 KiB of dir_tomb state when combined.
    tids = []
    seed = 1
    while len(tids) < 2700:
        tid = kernel.TaskId.from_entropy(seed.to_bytes(8, "big"))
        seed += 1
        if _obs_index.observation_shard_hex(tid) == hx:
            tids.append(tid)
    # 3 pages of 900 dir_tomb entries each (~46 KiB of View '5' floors total).
    for p_idx in range(3):
        chunk = tids[p_idx * 900 : (p_idx + 1) * 900]
        _obs_index._write_spill_json(
            cow,
            _obs_index._obs_page_rel(cand.candidate_gen, p_idx),
            {"records": [{"t": t.value, "r": 1, "b": 1, "s": "d"} for t in chunk]},
            max_bytes=64 * 1024,
            budget=_sub_budget(sub_bytes=512_000, parent_bytes=512_000),
        )

    fence = SimpleNamespace(scope_key=scope, rev=kernel.Revision(2), covered_rev=0, pending={})
    gather_intent = PendingTxIntent(
        tx_id=kernel.TxId("tx-gather-busy"),
        entity_kind="gather",
        subject_kind=None,
        subject_id="m-busy",
        min_source_rev=5,
        expected_graph_rev=None,
        op_kind="gather",
        permanent_delete=False,
        registered_at="2026-12-25T00:00:00Z",
    )
    monkeypatch.setattr(obs._reader, "read_scope_fence", lambda s, ensure_durable=True: fence)
    monkeypatch.setattr(obs._reader, "read_gather_slot", lambda machine, ensure_durable=True: SimpleNamespace(rev=None))
    pub = SimpleNamespace(read_all_pending_intents=lambda f, ensure_durable=True: (gather_intent,))

    cur = _base_cursor(hx, cand, ev, phase="plan_floors", obs_pages_written=3)
    turns = 0
    while cur.phase == "plan_floors":
        budget = _sub_budget(sub_bytes=_SUB_BYTES_96K, parent_bytes=_PARENT_BYTES)
        cur, early = obs._step_plan_floors(hx, scope, cur, cow, pub, budget=budget)
        assert budget.snapshot().bytes_consumed <= _SUB_BYTES_96K
        turns += 1
        assert turns <= 16
        if early is not None:
            cur = early.cursor  # type: ignore[assignment]
    assert cur.phase == "merge_views"
    assert cur.plan_obs_state_idx == -1
    # Unborn gather intent cleared => Step-1 extra dir_tomb runs discarded cleanly with 0 extra I/O.
    assert cur.expected_view_counts["5"] == 0
    assert cur.run_heads["5"] == cur.run_tails["5"]

    # Verify _gather_intent_clearable returns False when GATHER lock is busy (non-blocking).
    from contextlib import contextmanager

    @contextmanager
    def _busy_exclusive(*args: Any, **kwargs: Any):
        assert kwargs.get("blocking") is False
        yield SimpleNamespace(acquired=False)

    monkeypatch.setattr(obs._locks, "exclusive", _busy_exclusive)
    assert obs._gather_intent_clearable(gather_intent) is False


def test_c4_plan_floors_16_obs_pages_under_min_ops_and_pre_decision_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proj_root = tmp_path / "proj-c4-16pages"
    store = project.ProjectStore(proj_root, storage=storage.DurableStore(), require_class_a_for_multiwriter=False)
    store.initialize_project(actor=_actor(), project_id=_PROJECT_ID, updated_at=_UTC)
    layout = store.layout
    obs = _obs_index.ObservationIndex(layout, project_id=_PROJECT_ID, project_store=store)
    hx = "00"
    scope = kernel.ScopeKey(f"obs:{hx}")
    cow = obs.cow_store_for_shard(hx)
    ev = _obs_scope_ev(scope, pending_count=2, rev=2)
    cand = _make_cand(scope, ev, "cand-c4-16p")

    tids = []
    seed = 1
    while len(tids) < 16:
        tid = kernel.TaskId.from_entropy(seed.to_bytes(8, "big"))
        seed += 1
        if _obs_index.observation_shard_hex(tid) == hx:
            tids.append(tid)
    for p_idx, tid in enumerate(tids):
        _obs_index._write_spill_json(
            cow,
            _obs_index._obs_page_rel(cand.candidate_gen, p_idx),
            {"records": [{"t": tid.value, "r": 1, "b": 1, "s": "d"}]},
            budget=_sub_budget(sub_bytes=512_000, parent_bytes=512_000),
        )

    sub1 = PendingTxIntent(
        tx_id=kernel.TxId("tx-sub-1"),
        entity_kind="submission",
        subject_kind=None,
        subject_id="op-sub-1",
        min_source_rev=1,
        expected_graph_rev=None,
        op_kind="submit",
        permanent_delete=False,
        registered_at="2026-12-25T00:00:00Z",
    )
    sub2 = PendingTxIntent(
        tx_id=kernel.TxId("tx-sub-2"),
        entity_kind="submission",
        subject_kind=None,
        subject_id="op-sub-2",
        min_source_rev=1,
        expected_graph_rev=None,
        op_kind="submit",
        permanent_delete=False,
        registered_at="2026-12-25T00:00:00Z",
    )
    fence = SimpleNamespace(scope_key=scope, rev=kernel.Revision(2), covered_rev=0, pending={})
    monkeypatch.setattr(obs._reader, "read_scope_fence", lambda s, ensure_durable=True: fence)
    pub = SimpleNamespace(read_all_pending_intents=lambda f, ensure_durable=True: (sub1, sub2))

    # Initially sub1 is COMMITTED and sub2 is PENDING; inject failure when writing clear_decision.json.
    sub_states = {"op-sub-1": "COMMITTED", "op-sub-2": "PENDING"}
    monkeypatch.setattr(
        obs._reader,
        "read_submission_manifest",
        lambda op, ensure_durable=True: SimpleNamespace(state=sub_states[op.value]),
    )
    orig_write = _obs_index._write_spill_json
    failed_decision = False

    def _fail_decision(
        c: _cow.CowPageStore,
        rel: str,
        payload: Any,
        *,
        max_bytes: int = _obs_index._OBS_SPILL_MAX_BYTES,
        budget: Any = None,
    ) -> int:
        nonlocal failed_decision
        if rel.endswith("clear_decision.json") and not failed_decision:
            failed_decision = True
            raise _cov.ProjectionUnavailableError(
                "budget_exhausted",
                "injected failure before clear_decision.json",
                reason=_cov.ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref(),
            )
        return orig_write(c, rel, payload, max_bytes=max_bytes, budget=budget)

    monkeypatch.setattr(_obs_index, "_write_spill_json", _fail_decision)

    cur = _base_cursor(hx, cand, ev, phase="plan_floors", obs_pages_written=16)
    turns = 0
    while cur.phase == "plan_floors":
        if failed_decision:
            # sub2 settles AFTER clear_tx_p0 was written and BEFORE clear_decision.json existed.
            sub_states["op-sub-2"] = "COMMITTED"
            break
        budget = _sub_budget(ops=_obs_index.MIN_REBUILD_STEP_OPS, sub_bytes=_SUB_BYTES_96K, parent_bytes=_PARENT_BYTES)
        cur, early = obs._step_plan_floors(hx, scope, cur, cow, pub, budget=budget)
        turns += 1
        assert turns <= 32
        if early is not None:
            cur = early.cursor  # type: ignore[assignment]
    assert failed_decision
    assert cur.clear_tx_pages == 1
    assert cur.clear_tx_count == 1
    assert not (cow._base_dir / _obs_index._clear_decision_rel(cand.candidate_gen)).exists()

    # Resume: must preserve clear_tx_p0 (tx-sub-1), append tx-sub-2 in clear_tx_p1, and advance covered_rev!
    cur_done, early2 = obs._step_plan_floors(
        hx,
        scope,
        cur,
        cow,
        pub,
        budget=_sub_budget(ops=_obs_index.MIN_REBUILD_STEP_OPS, sub_bytes=_SUB_BYTES_96K, parent_bytes=_PARENT_BYTES),
    )
    assert early2 is None
    assert cur_done.phase == "merge_views"
    assert cur_done.clear_tx_pages == 2
    assert cur_done.clear_tx_count == 2
    assert cur_done.covered_rev == ev.rev + 1
    p0 = orig_write.__globals__["_read_spill_json"](
        cow, _obs_index._clear_tx_ids_rel(cand.candidate_gen, 0), budget=_sub_budget()
    )
    p1 = orig_write.__globals__["_read_spill_json"](
        cow, _obs_index._clear_tx_ids_rel(cand.candidate_gen, 1), budget=_sub_budget()
    )
    assert p0["tx_ids"] == ["tx-sub-1"]
    assert p1["tx_ids"] == ["tx-sub-2"]
