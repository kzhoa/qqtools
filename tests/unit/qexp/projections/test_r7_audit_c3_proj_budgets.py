"""Regression tests for Round-7 Track-2 projection budget & progress findings (T2-P0-1..4, T2-P1-3) and submission clearability."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.project.submission_pages import SubmissionManifest
from qqtools.plugins.qexp.projections import coverage as _cov
from qqtools.plugins.qexp.projections.coverage import cow_pages as _cow
from qqtools.plugins.qexp.projections.observation import index as _obs_index
from qqtools.plugins.qexp.projections.ready import index as _ready_index

_UTC = datetime(2026, 12, 24, 23, 30, 0, tzinfo=UTC)
_PROJECT_ID = kernel.ProjectId("proj-r7-c3")
_SUB_BYTES = 139_264
_PARENT_BYTES = 262_144


def _digest(label: str) -> kernel.Digest:
    return kernel.Digest(storage.canonical_json_digest({"label": label}))


def _sub_budget(
    *,
    items: int = 64,
    ops: int = 256,
    sub_bytes: int = _SUB_BYTES,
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


def _ready_row(bucket: str, rank: int, task_id: str, pad: str = "") -> dict[str, Any]:
    return {
        "bucket_name": bucket,
        "entry": {
            "task_id": task_id,
            "queue_rank": rank,
            "group_name": "g1",
            "subset_id": None,
            "subset_machines": [],
            "address": "cpu",
            "padding": pad,
        },
    }


def _obs_item(tid: str, pad: str = "") -> tuple[tuple[str, ...], dict[str, Any]]:
    row = {
        "task_id": tid,
        "name": f"task-{tid}-{pad}",
        "group_name": "g1",
        "phase": "queued",
        "paused": False,
        "phase_changed_at": "2026-12-24T23:00:00Z",
        "created_at": "2026-12-24T23:00:00Z",
        "source_task_rev": 1,
        "tombstone_bit": 0,
        "claim_machine": None,
        "current_attempt_id": None,
        "lane": "cpu",
        "queue_rank": 0,
        "requested_cpus": 1,
        "requested_gpus": 0,
        "submission_op_id": "op-1",
    }
    return (_obs_index.primary_key(tid), row)


def test_t2_p0_1_ready_finalize_and_fold_progress_under_139k_sub_budget(tmp_path: Path) -> None:
    layout = project.ProjectLayout(tmp_path / "proj")
    ready = _ready_index.ReadyIndex(layout, project_id=_PROJECT_ID)
    scope = kernel.ScopeKey("ready:group.g1")
    cow = ready._cow(scope)
    builder = _cow.CowCandidateBuilder(cow)
    cand = builder.begin(
        incarnation="inc-r7-p0-1",
        target_rev=1,
        source_evidence_digest=_digest("ev"),
        source_scope_rev=1,
        candidate_gen="cand-r7-p0-1",
    )
    cdir = _cow.candidate_dir_rel(cand.candidate_gen)

    # Seed one bp slice and one run meta with pending_obs.
    bp_doc = {
        "bucket_name": "b0",
        "subset_id": None,
        "subset_machines": [],
        "address": "cpu",
        "entry_count": 1,
        "page_offset": 0,
        "page_count": 0,
    }
    _ready_index._write_candidate_json(cow, f"{cdir}/plan/bp_000000.json", bp_doc, budget=_sub_budget())
    _ready_index._write_candidate_json(
        cow,
        _ready_index._run_meta_rel(cdir, 0),
        {"page_count": 0, "pending_obs": [{"sid": "t-1", "kind": "tombstone", "rev": 3}]},
        budget=_sub_budget(),
    )

    # Append 1 page so emit_bucket_count == candidate.pages_written passes cursor validation.
    cand = builder.append_page(
        cand,
        entries=({"queue_rank": 0, "task_id": "t-0"},),
        min_key=("b0", 0, "t-0"),
        max_key=("b0", 0, "t-0"),
    ).state

    ev = _ready_scope_ev(scope, pending_empty=True)
    cur = _ready_index.ReadyRebuildCursor(
        phase="finalize",
        owner_key="group.g1",
        scope_evidence=ev,
        candidate=cand,
        scan_done=True,
        run_head=0,
        run_tail=1,
        emit_bucket_count=1,
        emit_run_page=0,
        emit_run_total_pages=0,
        emit_done=True,
        finalize_slice_idx=0,
        pending_obs_pages=1,
        pending_resolve_idx=0,
    )

    # Even with sub_bytes=128_000 (< 2 * _REBUILD_PLAN_MAX_BYTES = 131_072), finalize advances.
    b1 = _sub_budget(sub_bytes=128_000)
    res1 = ready._rebuild_step_finalize(scope, cur, cow, budget=b1, checkpoint_refs=4)
    assert res1.cursor is not None
    assert res1.cursor.finalize_slice_idx == 1 or res1.cursor.phase == "publish"

    # _fold_pending_obs_step also advances under sub_bytes=128_000.
    b2 = _sub_budget(sub_bytes=128_000)
    res2 = ready._fold_pending_obs_step(scope, cur, cow, budget=b2)
    assert res2.cursor is not None
    assert res2.cursor.pending_resolve_idx == 1


def test_t2_p0_2_cow_checkpoint_dir_node_progress_under_139k_sub_budget(tmp_path: Path) -> None:
    store = _cow.CowPageStore(
        tmp_path / "cow-r7-p0-2",
        project_id=_PROJECT_ID,
        domain="ready",
        scope_key=kernel.ScopeKey("ready:group.g1"),
    )
    builder = _cow.CowCandidateBuilder(store)
    state = builder.begin(
        incarnation="inc-r7-p0-2",
        target_rev=1,
        source_evidence_digest=_digest("ev2"),
        source_scope_rev=1,
        candidate_gen="cand-r7-p0-2",
    )
    # Write enough pages so tail dir node is sizable (~35-45 KiB).
    for i in range(180):
        key = (f"sub{i:04d}.cpu.w{i % 16}", i, f"t-{i:04d}")
        step = builder.append_page(
            state,
            entries=({"queue_rank": i, "task_id": f"t-{i:04d}"},),
            min_key=key,
            max_key=key,
        )
        assert step.committed is True
        state = step.state

    # Checkpoint first 160 pages to build a large tail dir node.
    while state.pages_checkpointed < 160:
        fin = builder.finalize_manifest(
            state,
            budget=_sub_budget(ops=32, sub_bytes=512 * 1024, parent_bytes=1024 * 1024),
            checkpoint_refs=20,
        )
        state = fin.state
        assert fin.state.pages_checkpointed > 0

    # Remaining 20 pages MUST make strict forward progress every turn under sub_bytes=139_264.
    turns = 0
    while not state.is_finalized:
        prev_ckpt = state.pages_checkpointed
        prev_dirs = state.dirs_written
        fin = builder.finalize_manifest(
            state,
            budget=_sub_budget(ops=32, sub_bytes=_SUB_BYTES, parent_bytes=_PARENT_BYTES),
            checkpoint_refs=12,
        )
        state = fin.state
        turns += 1
        assert state.is_finalized or state.pages_checkpointed > prev_ckpt or state.dirs_written > prev_dirs
        assert turns <= 32
    assert state.is_finalized


def test_t2_p0_2_cow_checkpoint_large_50k_leaf_pages_under_139k_sub_budget(tmp_path: Path) -> None:
    store = _cow.CowPageStore(
        tmp_path / "cow-r7-p0-2-50k",
        project_id=_PROJECT_ID,
        domain="ready",
        scope_key=kernel.ScopeKey("ready:group.g1"),
    )
    builder = _cow.CowCandidateBuilder(store)
    state = builder.begin(
        incarnation="inc-r7-p0-2-50k",
        target_rev=1,
        source_evidence_digest=_digest("ev2-50k"),
        source_scope_rev=1,
        candidate_gen="cand-r7-p0-2-50k",
    )
    pad = "p" * 48_000
    for i in range(6):
        key = (f"sub{i:04d}.cpu.w0", i, f"t-{i:04d}")
        step = builder.append_page(
            state,
            entries=({"queue_rank": i, "task_id": f"t-{i:04d}", "pad": pad},),
            min_key=key,
            max_key=key,
        )
        assert step.committed is True
        state = step.state

    turns = 0
    while not state.is_finalized:
        prev_ckpt = state.pages_checkpointed
        prev_dirs = state.dirs_written
        fin = builder.finalize_manifest(
            state,
            budget=_sub_budget(ops=32, sub_bytes=_SUB_BYTES, parent_bytes=_PARENT_BYTES),
            checkpoint_refs=4,
        )
        state = fin.state
        turns += 1
        assert state.is_finalized or state.pages_checkpointed > prev_ckpt or state.dirs_written > prev_dirs
        assert turns <= 16
    assert state.is_finalized
    assert state.pages_checkpointed == 6


def test_t2_p0_3_ready_merge_caps_output_page_under_139k_sub_budget(tmp_path: Path) -> None:
    layout = project.ProjectLayout(tmp_path / "proj-r7-m")
    ready = _ready_index.ReadyIndex(layout, project_id=_PROJECT_ID)
    scope = kernel.ScopeKey("ready:group.g1")
    cow = ready._cow(scope)
    builder = _cow.CowCandidateBuilder(cow)
    cand = builder.begin(
        incarnation="inc-r7-p0-3r",
        target_rev=1,
        source_evidence_digest=_digest("ev3r"),
        source_scope_rev=1,
        candidate_gen="cand-r7-p0-3r",
    )
    cdir = _cow.candidate_dir_rel(cand.candidate_gen)
    pad = "x" * 16_000
    # Each run page is ~49 KiB (3 rows). Reading both is ~98 KiB, leaving ~41 KiB under 139_264.
    left_rows = [_ready_row("b0", i * 2, f"t-{i * 2:03d}", pad) for i in range(3)]
    right_rows = [_ready_row("b0", i * 2 + 1, f"t-{i * 2 + 1:03d}", pad) for i in range(3)]
    _ready_index._write_candidate_json(
        cow, _ready_index._run_page_rel(cdir, 0, 0), {"rows": left_rows}, budget=_sub_budget()
    )
    _ready_index._write_candidate_json(
        cow, _ready_index._run_meta_rel(cdir, 0), {"page_count": 1}, budget=_sub_budget()
    )
    _ready_index._write_candidate_json(
        cow, _ready_index._run_page_rel(cdir, 1, 0), {"rows": right_rows}, budget=_sub_budget()
    )
    _ready_index._write_candidate_json(
        cow, _ready_index._run_meta_rel(cdir, 1), {"page_count": 1}, budget=_sub_budget()
    )

    ev = _ready_scope_ev(scope, pending_empty=True)
    cur = _ready_index.ReadyRebuildCursor(
        phase="merge",
        owner_key="group.g1",
        scope_evidence=ev,
        candidate=cand,
        scan_done=True,
        run_head=0,
        run_tail=2,
    )

    budget = _sub_budget(sub_bytes=_SUB_BYTES, parent_bytes=_PARENT_BYTES)
    res = ready._rebuild_step_merge(scope, cur, cow, budget=budget)
    assert res.cursor is not None
    # Must advance merge progress in one turn without overflowing sub_bytes.
    assert (
        res.cursor.merge_left_idx > 0
        or res.cursor.merge_right_idx > 0
        or res.cursor.merge_out_page > 0
        or res.cursor.phase == "emit"
    )
    snap = budget.snapshot()
    assert snap.bytes_consumed <= _SUB_BYTES


def test_t2_p0_3_observation_merge_single_page_under_139k_sub_budget(tmp_path: Path) -> None:
    layout = project.ProjectLayout(tmp_path / "proj-r7-om")
    obs = _obs_index.ObservationIndex(layout, project_id=_PROJECT_ID)
    hx = "00"
    scope = kernel.ScopeKey(f"obs:{hx}")
    cow = obs.cow_store_for_shard(hx)
    builder = _cow.CowCandidateBuilder(cow)
    ev = _obs_scope_ev(scope, pending_count=0)
    cand = builder.begin(
        incarnation="inc-r7-p0-3o",
        target_rev=1,
        source_evidence_digest=ev.digest(),
        source_scope_rev=0,
        candidate_gen="cand-r7-p0-3o",
    )
    # Near-full (~45-48 KiB) spill pages: 90 items each (~510 B per row -> ~46 KiB/page).
    pad = "y" * 200
    left_items = [_obs_item(kernel.TaskId.from_entropy((i * 2 + 1).to_bytes(8, "big")).value, pad) for i in range(180)]
    right_items = [_obs_item(kernel.TaskId.from_entropy((i * 2 + 2).to_bytes(8, "big")).value, pad) for i in range(180)]
    left_items.sort(key=lambda kv: kv[0])
    right_items.sort(key=lambda kv: kv[0])
    _obs_index._write_sorted_spill_run(
        cow, cand.candidate_gen, "0", 0, left_items, budget=_sub_budget(sub_bytes=512_000, parent_bytes=512_000)
    )
    _obs_index._write_sorted_spill_run(
        cow, cand.candidate_gen, "0", 1, right_items, budget=_sub_budget(sub_bytes=512_000, parent_bytes=512_000)
    )

    heads = dict(_obs_index._ZERO_VIEW_MAP)
    tails = dict(_obs_index._ZERO_VIEW_MAP)
    tails["0"] = 2
    cur = _obs_index.ObservationRebuildCursor(
        shard_hex=hx,
        phase="merge_views",
        view_index=0,
        emit_page_idx=0,
        tasks_dir_stamp=None,
        tasks_dir_cookie=None,
        tomb_dir_stamp=None,
        tomb_dir_cookie=None,
        run_heads=heads,
        run_tails=tails,
        merge_active=False,
        merge_left_page=0,
        merge_left_idx=0,
        merge_right_page=0,
        merge_right_idx=0,
        merge_out_page=0,
        obs_pages_written=0,
        plan_obs_page_idx=0,
        candidate_state=cand,
        source_evidence=ev,
        covered_rev=1,
        entry_count=360,
        phase_counts={"queued": 360},
        paused_queued_count=0,
        view_counts=_obs_index._ZERO_VIEW_MAP,
        expected_view_counts=_obs_index._ZERO_VIEW_MAP,
        clear_tx_count=0,
        clear_tx_pages=0,
    )

    turns = 0
    while cur.phase == "merge_views":
        budget = _sub_budget(sub_bytes=_SUB_BYTES, parent_bytes=_PARENT_BYTES)
        cur, _ = obs._step_merge_views(scope, cur, cow, budget=budget)
        assert budget.snapshot().bytes_consumed <= _SUB_BYTES
        turns += 1
        assert turns <= 64
    assert cur.phase == "emit_views"
    # Verify all 360 items are preserved in sorted order with zero drops/duplicates.
    out_run = cur.run_heads["0"]
    out_meta = _obs_index._read_spill_json(
        cow, _obs_index._spill_run_meta_rel(cand.candidate_gen, "0", out_run), budget=_sub_budget()
    )
    merged_keys: list[tuple[str, ...]] = []
    for p_idx in range(int(out_meta["page_count"])):
        items = _obs_index._read_spill_page_items(cow, cand.candidate_gen, "0", out_run, p_idx, budget=_sub_budget())
        merged_keys.extend(k for k, _ in items)
    expected_keys = sorted([k for k, _ in left_items] + [k for k, _ in right_items])
    assert merged_keys == expected_keys


def test_t2_p0_4_observation_write_sorted_spill_run_no_partial_on_budget_exhaustion(tmp_path: Path) -> None:
    layout = project.ProjectLayout(tmp_path / "proj-r7-p0-4")
    obs = _obs_index.ObservationIndex(layout, project_id=_PROJECT_ID)
    cow = obs.cow_store_for_shard("00")
    gen = "cand-r7-p0-4"
    pad = "z" * 16_000
    items = [_obs_item(f"t-{i:03d}", pad) for i in range(4)]

    # Budget is smaller than full multi-page spill run + meta: MUST fail before writing chunk 0.
    tight_budget = _sub_budget(sub_bytes=20_000, parent_bytes=20_000)
    with pytest.raises(_cov.ProjectionUnavailableError) as exc_info:
        _obs_index._write_sorted_spill_run(cow, gen, "0", 0, items, budget=tight_budget)
    assert exc_info.value.reason is not None
    assert exc_info.value.reason.code == _cov.ProjectionReasonCode.BUDGET_EXHAUSTED.value

    p0 = cow._base_dir / _obs_index._spill_run_page_rel(gen, "0", 0, 0)
    meta = cow._base_dir / _obs_index._spill_run_meta_rel(gen, "0", 0)
    assert not p0.exists()
    assert not meta.exists()


def test_t2_p1_3_ready_scan_eof_tombstone_budget_exhaustion_preserves_incomplete(tmp_path: Path) -> None:
    layout = project.ProjectLayout(tmp_path / "proj-r7-p1-3")
    ready = _ready_index.ReadyIndex(layout, project_id=_PROJECT_ID)
    scope = kernel.ScopeKey("ready:group.g1")
    cow = ready._cow(scope)
    builder = _cow.CowCandidateBuilder(cow)
    cand = builder.begin(
        incarnation="inc-r7-p1-3",
        target_rev=1,
        source_evidence_digest=_digest("evp13"),
        source_scope_rev=1,
        candidate_gen="cand-r7-p1-3",
    )
    cdir = _cow.candidate_dir_rel(cand.candidate_gen)
    tids = [kernel.TaskId.from_entropy((42 + i).to_bytes(8, "big")) for i in range(6)]

    # Create tasks_dir (empty) and tombstone files for 4 pending subjects absent from tasks_dir.
    layout.tasks_dir.mkdir(parents=True, exist_ok=True)
    for tid in tids:
        tomb_path = layout.tombstone_file(tid)
        tomb_path.parent.mkdir(parents=True, exist_ok=True)
        tomb_path.write_text("{}", encoding="utf-8")

    _ready_index._write_candidate_json(
        cow,
        f"{cdir}/pending_expect_p0000.json",
        {
            "items": [
                {
                    "tx_id": f"tx-{i}",
                    "entity_kind": "task",
                    "subject_id": tid.value,
                    "min_source_rev": 1,
                    "op_kind": "task_update",
                }
                for i, tid in enumerate(tids)
            ]
        },
        budget=_sub_budget(),
    )

    ev = _ready_scope_ev(scope, pending_empty=False)
    cur = _ready_index.ReadyRebuildCursor(
        phase="scan",
        owner_key="group.g1",
        scope_evidence=ev,
        candidate=cand,
        pending_count=6,
        pending_expect_pages=1,
    )

    # Stub tombstone reader so we exercise multiple EOF tombstone reads until ops run out.
    ready._reader = SimpleNamespace(  # type: ignore[assignment]
        read_task_tombstone=lambda _tid, *, ensure_durable=False: SimpleNamespace(final_task_rev=kernel.Revision(1))
    )
    # Give enough ops to pass the 4 + pending_expect_pages pre-check and scan tasks_dir,
    # then exhaust ops inside the EOF tombstone loop.
    tight = _sub_budget(ops=7, sub_bytes=_SUB_BYTES, parent_bytes=_PARENT_BYTES)
    res = ready._rebuild_step_scan(scope, cur, cow, actor=_actor(), budget=tight, scan_batch_size=16)
    assert tight.snapshot().operations_consumed >= 2
    assert res.cursor is not None
    assert res.cursor.scan_done is False
    assert res.cursor.phase == "scan_tombstones"


def test_t1_submission_clearability_ready_and_observation(tmp_path: Path) -> None:
    layout = project.ProjectLayout(tmp_path / "proj-r7-sub")
    ready = _ready_index.ReadyIndex(layout, project_id=_PROJECT_ID)
    scope = kernel.ScopeKey("ready:group.g1")
    cow = ready._cow(scope)
    builder = _cow.CowCandidateBuilder(cow)
    cand = builder.begin(
        incarnation="inc-r7-sub",
        target_rev=1,
        source_evidence_digest=_digest("evsub"),
        source_scope_rev=1,
        candidate_gen="cand-r7-sub",
    )
    cdir = _cow.candidate_dir_rel(cand.candidate_gen)

    states = {
        "op-committed": "COMMITTED",
        "op-aborted": "ABORTED",
        "op-prepared": "PREPARED",
    }

    def _fake_read_manifest(op_id: kernel.OperationId, *, ensure_durable: bool = False) -> Any:
        st = states.get(op_id.value)
        if st is None:
            return None
        return SimpleNamespace(state=st)

    fake_reader = SimpleNamespace(read_submission_manifest=_fake_read_manifest)

    def _intent(tx_id: str, op_id: str) -> project.PendingTxIntent:
        return project.PendingTxIntent(
            tx_id=kernel.TxId(tx_id),
            entity_kind="submission",
            subject_kind=None,
            subject_id=op_id,
            min_source_rev=1,
            expected_graph_rev=None,
            op_kind="batch_submit",
            permanent_delete=False,
            registered_at="2026-12-24T23:30:00Z",
        )

    assert _ready_index._clearable(fake_reader, _intent("tx-c", "op-committed"), {}) is True
    assert _ready_index._clearable(fake_reader, _intent("tx-a", "op-aborted"), {}) is True
    assert _ready_index._clearable(fake_reader, _intent("tx-p", "op-prepared"), {}) is False

    # Resumable ReadyIndex._compute_candidate_clear_ids
    _ready_index._write_candidate_json(
        cow,
        f"{cdir}/pending_expect_p0000.json",
        {
            "items": [
                {
                    "tx_id": "tx-c",
                    "entity_kind": "submission",
                    "subject_id": "op-committed",
                    "min_source_rev": 1,
                    "op_kind": "batch_submit",
                },
                {
                    "tx_id": "tx-a",
                    "entity_kind": "submission",
                    "subject_id": "op-aborted",
                    "min_source_rev": 1,
                    "op_kind": "batch_submit",
                },
                {
                    "tx_id": "tx-p",
                    "entity_kind": "submission",
                    "subject_id": "op-prepared",
                    "min_source_rev": 1,
                    "op_kind": "batch_submit",
                },
            ]
        },
        budget=_sub_budget(),
    )
    ready._reader = fake_reader  # type: ignore[assignment]
    ev = _ready_scope_ev(scope, pending_empty=False)
    cand = builder.finalize_manifest(cand, budget=_sub_budget()).state
    cur = _ready_index.ReadyRebuildCursor(
        phase="publish",
        owner_key="group.g1",
        scope_evidence=ev,
        candidate=cand,
        scan_done=True,
        pending_count=3,
        pending_expect_pages=1,
    )
    clear_ids = ready._compute_candidate_clear_ids(cur, cow, budget=_sub_budget())
    assert clear_ids is not None
    assert {tx.value for tx in clear_ids} == {"tx-c", "tx-a"}

    # ObservationIndex._step_plan_floors clears COMMITTED/ABORTED and retains PREPARED.
    obs = _obs_index.ObservationIndex(layout, project_id=_PROJECT_ID)
    hx = "00"
    obs_scope = kernel.ScopeKey(f"obs:{hx}")
    obs_cow = obs.cow_store_for_shard(hx)
    obs_builder = _cow.CowCandidateBuilder(obs_cow)
    obs_ev = _obs_scope_ev(obs_scope, pending_count=3)
    obs_cand = obs_builder.begin(
        incarnation="inc-r7-sub-obs",
        target_rev=1,
        source_evidence_digest=obs_ev.digest(),
        source_scope_rev=0,
        candidate_gen="cand-r7-sub-obs",
    )
    pending_tuple = (
        _intent("tx-c", "op-committed"),
        _intent("tx-a", "op-aborted"),
        _intent("tx-p", "op-prepared"),
    )
    fake_fence = SimpleNamespace(rev=kernel.Revision(1), scope_incarnation=kernel.Incarnation("inc-f1"))
    fake_obs_reader = SimpleNamespace(
        read_submission_manifest=_fake_read_manifest,
        read_scope_fence=lambda _s, *, ensure_durable=False: fake_fence,
    )
    fake_pub = SimpleNamespace(read_all_pending_intents=lambda _f, *, ensure_durable=False: pending_tuple)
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
    assert next_obs_cur.clear_tx_count == 2
    cleared_doc = _obs_index._read_spill_json(
        obs_cow, _obs_index._clear_tx_ids_rel(obs_cand.candidate_gen, 0), budget=_sub_budget()
    )
    assert set(cleared_doc["tx_ids"]) == {"tx-c", "tx-a"}
    assert SubmissionManifest is not None
