"""Regression tests for Round-10 Card C3: ReadyIndex sub_budget livelocks & unborn group/gather clearing."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.projections import coverage as _cov
from qqtools.plugins.qexp.projections.coverage import cow_pages as _cow
from qqtools.plugins.qexp.projections.ready import index as _ready_index
from qqtools.plugins.qexp.projections.ready import layout as _ready_layout

_UTC = datetime(2026, 12, 25, 2, 0, 0, tzinfo=UTC)
_PROJECT_ID = kernel.ProjectId("proj-r10-c3")
_PARENT_BYTES = 262_144
_SUB_BYTES = 123_264
_TIGHT_SUB_BYTES = 96 * 1024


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


def _init_project(root: Path) -> tuple[project.ProjectLayout, project.ProjectStore, _ready_index.ReadyIndex]:
    durable = storage.DurableStore()
    pstore = project.ProjectStore(root / ".qexp", storage=durable, require_class_a_for_multiwriter=False)
    pstore.initialize_project(actor=_actor(), project_id=_PROJECT_ID, updated_at=_UTC)
    ready = _ready_index.ReadyIndex(
        pstore.layout,
        project_id=_PROJECT_ID,
        storage=durable,
        locks=pstore.locks,
        reader=pstore.reader,
        project_store=pstore,
    )
    return pstore.layout, pstore, ready


def _record_intents(
    pstore: project.ProjectStore,
    scope: kernel.ScopeKey,
    intents: tuple[project.PendingTxIntent, ...],
) -> None:
    sf = project.ScopeFenceStore(
        pstore.layout,
        project_id=_PROJECT_ID,
        storage=pstore._storage,
        locks=pstore.locks,
    )
    actor = _actor()
    with pstore.locks.shared(pstore.locks.schema_key(), create=False):
        with pstore.locks.exclusive(pstore.locks.scope_key(scope), create=True):
            for it in intents:
                touch = project.ScopeTouch(
                    scope_key=scope,
                    entity_kind=it.entity_kind,
                    subject_id=it.subject_id,
                    min_source_rev=it.min_source_rev,
                    op_kind=it.op_kind,
                )
                sf.mark_pending_pre_write(touch, tx_id=it.tx_id, actor=actor, updated_at=_UTC)


def _ready_row(bucket_name: str, rank: int, task_id: str, pad: str = "") -> dict[str, Any]:
    addr = _ready_layout.PersistedBucketAddress("group.g1", "any", "gpu", 1)
    return {
        "bucket_name": bucket_name,
        "address": addr.to_dict(),
        "subset_id": None,
        "subset_machines": None,
        "entry": {
            "queue_rank": rank,
            "task_id": task_id,
            "ready_generation": 1,
            "source_task_rev": 1,
            "pad": pad,
        },
    }


def _ready_scope_ev(
    scope: kernel.ScopeKey,
    *,
    exists: bool = False,
    rev: int = 0,
    covered_rev: int = 0,
    pending_count: int = 0,
) -> _ready_index.ScopeEvidence:
    return _ready_index.ScopeEvidence(
        scope_key=scope,
        exists=exists,
        scope_incarnation=kernel.Incarnation("inc-scope") if exists else None,
        cell_incarnation=None,
        rev=rev,
        covered_rev=covered_rev,
        view_root=None,
        view_root_digest=None,
        domain_meta_digest=_digest("meta"),
        pending_count=pending_count,
        pending_digest=_digest("pend"),
    )


def _make_intent(
    tx_id: str,
    entity_kind: str,
    subject_id: str,
    min_source_rev: int,
    op_kind: str,
) -> project.PendingTxIntent:
    return project.PendingTxIntent(
        tx_id=kernel.TxId(tx_id),
        entity_kind=entity_kind,  # type: ignore[arg-type]
        subject_kind=None,
        subject_id=subject_id,
        min_source_rev=min_source_rev,
        expected_graph_rev=None,
        op_kind=op_kind,  # type: ignore[arg-type]
        permanent_delete=False,
        registered_at="2026-12-25T02:00:00Z",
    )


@pytest.mark.parametrize("sub_bytes", [_TIGHT_SUB_BYTES, _SUB_BYTES])
def test_t2_p0_2_merge_completes_under_tight_sub_budget_with_pending_obs(tmp_path: Path, sub_bytes: int) -> None:
    """_REBUILD_SPILL_MAX_BYTES=28KiB + bounded _read_candidate_json + sidecar obs lets merge finish under 96 KiB."""
    assert _ready_index._REBUILD_SPILL_MAX_BYTES == 28 * 1024
    layout = project.ProjectLayout(tmp_path / f"proj-merge-{sub_bytes}")
    ready = _ready_index.ReadyIndex(layout, project_id=_PROJECT_ID)
    scope = kernel.ScopeKey("ready:group.g1")
    cow = ready._cow(scope)
    builder = _cow.CowCandidateBuilder(cow)
    ev = _ready_scope_ev(scope, pending_count=200)
    cand = builder.begin(
        incarnation="inc-r10-merge",
        target_rev=1,
        source_evidence_digest=ev.digest(),
        source_scope_rev=0,
        candidate_gen="cand-r10-merge",
    )
    cdir = _cow.candidate_dir_rel(cand.candidate_gen)
    pad = "x" * 10_000
    for run_id in range(2):
        rows = [_ready_row("b0", i * 2 + run_id, f"t-{i * 2 + run_id:03d}", pad) for i in range(4)]
        chunks = _ready_index._pack_spill_rows(rows)
        for p_idx, chunk in enumerate(chunks):
            assert _ready_index._write_candidate_json(
                cow,
                _ready_index._run_page_rel(cdir, run_id, p_idx),
                {"rows": chunk},
                budget=_sub_budget(sub_bytes=200_000),
                max_bytes=_ready_index._REBUILD_SPILL_MAX_BYTES,
            )
        # Sidecar pending_obs keeps r<id>_meta.json tiny (< 1 KiB).
        obs_rows = [{"sid": f"t-obs-{run_id}-{i:03d}", "kind": "task", "rev": 2} for i in range(150)]
        assert _ready_index._write_candidate_json(
            cow,
            _ready_index._run_obs_rel(cdir, run_id),
            {"pending_obs": obs_rows},
            budget=_sub_budget(sub_bytes=200_000),
            max_bytes=_ready_index._REBUILD_PLAN_MAX_BYTES,
        )
        assert _ready_index._write_candidate_json(
            cow,
            _ready_index._run_meta_rel(cdir, run_id),
            {"page_count": len(chunks)},
            budget=_sub_budget(sub_bytes=200_000),
            max_bytes=_ready_index._REBUILD_SPILL_MAX_BYTES,
        )
        assert os.stat(cow._base_dir / _ready_index._run_meta_rel(cdir, run_id)).st_size < 1024

    cur = _ready_index.ReadyRebuildCursor(
        phase="merge",
        owner_key="group.g1",
        scope_evidence=ev,
        candidate=cand,
        scan_done=True,
        run_head=0,
        run_tail=2,
        pending_count=300,
        pending_obs_pages=2,
    )

    for _ in range(40):
        b = _sub_budget(sub_bytes=sub_bytes)
        res = ready._rebuild_step_merge(scope, cur, cow, budget=b)
        assert res.status == "incomplete"
        assert res.cursor is not None
        assert b.snapshot().bytes_consumed <= sub_bytes
        cur = res.cursor
        if cur.phase == "emit":
            break
    assert cur.phase == "emit"
    assert cur.run_head == 2
    assert cur.run_tail == 3

    # Verify _fold_pending_obs_step reads sidecar r<id>_obs.json to completion with zero loss (all 300 obs).
    fin_cur = _ready_index.ReadyRebuildCursor(
        phase="finalize",
        owner_key="group.g1",
        scope_evidence=ev,
        candidate=cand,
        scan_done=True,
        run_head=0,
        run_tail=0,
        pending_count=300,
        pending_obs_pages=2,
    )
    for _ in range(10):
        fold_res = ready._fold_pending_obs_step(scope, fin_cur, cow, budget=_sub_budget(sub_bytes=sub_bytes))
        assert fold_res.cursor is not None
        fin_cur = fold_res.cursor
        if fin_cur.pending_resolve_idx >= fin_cur.pending_obs_pages:
            break
    assert fin_cur.pending_resolve_idx == 2
    pobs_doc = _ready_index._read_candidate_json(
        cow, f"{cdir}/plan/pobs_000002.json", budget=_sub_budget(sub_bytes=sub_bytes)
    )
    assert pobs_doc is not None
    assert len(pobs_doc["observed"]) == 300


def test_t2_p0_2_publish_resumes_clear_ids_across_turns_under_123kib(tmp_path: Path) -> None:
    """_rebuild_step_publish resolves multiple pending_expect pages across turns then publishes under 123_264 B."""
    layout, pstore, ready = _init_project(tmp_path / "proj-pub-resume")
    scope = kernel.ScopeKey("ready:group.g1")
    cow = ready._cow(scope)
    builder = _cow.CowCandidateBuilder(cow)
    ev = _ready_scope_ev(scope, exists=False, rev=0, covered_rev=0, pending_count=0)

    # Build 650 pending task intents spanning >= 3 pending_expect_p*.json pages (28 KiB cap).
    pending_rows = [
        {
            "tx_id": f"tx-pub-r10-{i:04d}-{'a' * 16}",
            "entity_kind": "task",
            "subject_id": f"t-{i:04d}",
            "min_source_rev": 1,
            "op_kind": "task_mutate",
        }
        for i in range(650)
    ]
    exp_chunks = _ready_index._pack_spill_rows(pending_rows)
    assert len(exp_chunks) >= 3

    base_cand = builder.begin(
        incarnation="inc-r10-pub",
        target_rev=1,
        source_evidence_digest=ev.digest(),
        source_scope_rev=0,
        candidate_gen="cand-r10-pub",
    )
    cdir = _cow.candidate_dir_rel(base_cand.candidate_gen)
    for p_idx, p_chunk in enumerate(exp_chunks):
        assert _ready_index._write_candidate_json(
            cow,
            f"{cdir}/pending_expect_p{p_idx:04d}.json",
            {"items": p_chunk},
            budget=_sub_budget(sub_bytes=200_000),
            max_bytes=_ready_layout.READY_PAGE_MAX_BYTES,
        )
    # Mark all tasks observed at rev 1.
    obs_rows = [{"sid": f"t-{i:04d}", "kind": "task", "rev": 1} for i in range(len(pending_rows))]
    assert _ready_index._write_candidate_json(
        cow,
        f"{cdir}/plan/pobs_000001.json",
        {"observed": obs_rows},
        budget=_sub_budget(sub_bytes=200_000),
        max_bytes=_ready_index._REBUILD_PLAN_MAX_BYTES,
    )
    final_cand = builder.finalize_manifest(base_cand, budget=_sub_budget(sub_bytes=200_000)).state
    assert final_cand.is_finalized

    cur = _ready_index.ReadyRebuildCursor(
        phase="publish",
        owner_key="group.g1",
        scope_evidence=ev,
        candidate=final_cand,
        scan_done=True,
        pending_count=len(pending_rows),
        pending_expect_pages=len(exp_chunks),
        pending_obs_pages=1,
        pending_resolve_idx=1,
    )
    # Round-trip cursor serialization with new fields.
    roundtripped = _ready_index.ReadyRebuildCursor.from_dict(cur.to_dict())
    assert roundtripped.pending_clear_idx == 0
    assert roundtripped.clear_ids_ready is False

    # Step _rebuild_step_publish until clear_ids_ready flips True under tight budget that forces multi-turn resume.
    saw_partial = False
    for _ in range(15):
        b = _sub_budget(sub_bytes=84_000)
        res = ready._rebuild_step_publish(scope, cur, cow, actor=_actor(), budget=b, updated_at=_UTC)
        assert res.status == "incomplete"
        assert res.cursor is not None
        assert b.snapshot().bytes_consumed <= 84_000
        if 0 < res.cursor.pending_clear_idx < len(exp_chunks):
            saw_partial = True
        cur = res.cursor
        if cur.clear_ids_ready:
            break
    assert cur.clear_ids_ready is True
    assert cur.pending_clear_idx == len(exp_chunks)
    assert saw_partial is True

    # Verify per-page immutable clear_p*.json files contain all expected tx_ids.
    all_tx_ids: list[str] = []
    for p_idx in range(len(exp_chunks)):
        page_doc = _ready_index._read_candidate_json(
            cow, f"{cdir}/plan/clear_p{p_idx:04d}.json", budget=_sub_budget(sub_bytes=_SUB_BYTES)
        )
        assert page_doc is not None
        all_tx_ids.extend(page_doc["tx_ids"])
    assert len(all_tx_ids) == len(pending_rows)

    # Exercise the final publish step after clear_ids_ready becomes True (reaches publisher under 123_264 B).
    pub_budget = _sub_budget(sub_bytes=_SUB_BYTES)
    pub_res = ready._rebuild_step_publish(scope, cur, cow, actor=_actor(), budget=pub_budget, updated_at=_UTC)
    assert pub_budget.snapshot().bytes_consumed <= _SUB_BYTES
    # Synthetic evidence digest triggers real publisher evidence check (proving clear_p*.json read + publish reached).
    assert pub_res.status == "conflict"
    assert pub_res.conflict_code is not None
    assert "budget" not in pub_res.conflict_code


def test_t2_p0_2_init_pending_resumes_across_turns(tmp_path: Path) -> None:
    """_begin_rebuild_cursor enters init_pending when budget runs out mid-write and resumes to scan."""
    layout, pstore, ready = _init_project(tmp_path / "proj-init-pending")
    scope = kernel.ScopeKey("ready:machine.m1")
    intents = tuple(
        _make_intent(f"tx-init-{i:04d}-{'b' * 64}", "task", f"t-{i:04d}", 1, "task_mutate") for i in range(220)
    )
    _record_intents(pstore, scope, intents)

    # First turn with tight ops/bytes budget forces init_pending before all pending_expect pages are written.
    b1 = _sub_budget(ops=20, sub_bytes=48_000, parent_ops=20, parent_bytes=_PARENT_BYTES)
    cur = ready._begin_rebuild_cursor(scope, "machine.m1", ready._cow(scope), budget=b1)
    assert cur is not None
    assert cur.phase == "init_pending"
    assert cur.pending_expect_pages >= 2
    assert cur.pending_init_written < cur.pending_expect_pages

    # Serialization round-trip preserves init_pending state.
    cur = _ready_index.ReadyRebuildCursor.from_dict(cur.to_dict())
    assert cur.phase == "init_pending"

    cow = ready._cow(scope)
    for _ in range(20):
        res = ready.rebuild_owner_step(scope, actor=_actor(), budget=_sub_budget(sub_bytes=_SUB_BYTES), cursor=cur)
        assert res.status == "incomplete"
        assert res.cursor is not None
        cur = res.cursor
        if cur.phase == "scan":
            break
    assert cur.phase == "scan"
    assert cur.pending_init_written == cur.pending_expect_pages
    cdir = _cow.candidate_dir_rel(cur.candidate.candidate_gen)
    assert (cow._base_dir / f"{cdir}/pending_subjects.json").exists()


def test_t2_p0_2_tombstone_scan_resumes_across_turns(tmp_path: Path) -> None:
    """EOF tombstone-only pending_subjects loop resumes via tombstone_scan_idx instead of restarting from 0."""
    layout = project.ProjectLayout(tmp_path / "proj-tomb-resume")
    ready = _ready_index.ReadyIndex(layout, project_id=_PROJECT_ID)
    scope = kernel.ScopeKey("ready:machine.m1")
    cow = ready._cow(scope)
    builder = _cow.CowCandidateBuilder(cow)
    ev = _ready_scope_ev(scope, pending_count=3)
    cand = builder.begin(
        incarnation="inc-r10-tomb",
        target_rev=1,
        source_evidence_digest=ev.digest(),
        source_scope_rev=0,
        candidate_gen="cand-r10-tomb",
    )
    cdir = _cow.candidate_dir_rel(cand.candidate_gen)
    subjects = ["a" * 12, "b" * 12, "c" * 12]
    assert _ready_index._write_candidate_json(
        cow,
        f"{cdir}/pending_subjects.json",
        {"subjects": subjects},
        budget=_sub_budget(),
    )
    # Create tombstone files on disk for all 3 subjects (tasks_dir does not exist).
    for tid_s in subjects:
        tp = layout.tombstone_file(kernel.TaskId(tid_s))
        tp.parent.mkdir(parents=True, exist_ok=True)
        tp.write_text("{}", encoding="utf-8")

    # Monkeypatch read_task_tombstone to return fake tombstone rev.
    read_calls: list[str] = []

    def _fake_read_tomb(tid: kernel.TaskId, *, ensure_durable: bool = False) -> Any:
        read_calls.append(tid.value)
        return SimpleNamespace(final_task_rev=kernel.Revision(5))

    ready._reader = SimpleNamespace(read_task_tombstone=_fake_read_tomb)  # type: ignore[assignment]

    cur = _ready_index.ReadyRebuildCursor(
        phase="scan",
        owner_key="machine.m1",
        scope_evidence=ev,
        candidate=cand,
        pending_count=3,
        pending_expect_pages=1,
    )

    # First call transitions into scan_tombstones (since tasks_dir does not exist).
    res0 = ready._rebuild_step_scan(
        scope,
        cur,
        cow,
        actor=_actor(),
        budget=_sub_budget(),
        scan_batch_size=None,
    )
    assert res0.status == "incomplete"
    assert res0.cursor is not None
    assert res0.cursor.phase == "scan_tombstones"

    # Next call has enough bytes for pending_subjects + 1 tombstone read + obs flush headroom, then yields.
    res1 = ready._rebuild_step_scan_tombstones(
        scope,
        res0.cursor,
        cow,
        budget=_sub_budget(ops=32, sub_bytes=_ready_index._REBUILD_TASK_EST_BYTES + 16_000),
    )
    assert res1.status == "incomplete"
    assert res1.cursor is not None
    assert res1.cursor.tombstone_scan_idx >= 1
    assert res1.cursor.phase == "scan_tombstones" or res1.cursor.scan_done is True

    # Resume until scan_tombstones finishes; previously scanned subjects are NOT re-read.
    cur = res1.cursor
    for _ in range(10):
        if cur.scan_done:
            break
        res = ready._rebuild_step_scan_tombstones(scope, cur, cow, budget=_sub_budget())
        assert res.cursor is not None
        cur = res.cursor
    assert cur.scan_done is True
    assert read_calls == subjects


def test_t1_p0_1_unborn_group_and_gather_intents_cleared_in_rebuild(tmp_path: Path) -> None:
    """Unborn group and gather intents are proven unborn under SCHEMA->GROUP/GATHER locks and cleared."""
    layout, pstore, ready = _init_project(tmp_path / "proj-unborn")
    actor = _actor()

    # 1. Unborn group intent on ready:group.g1 (group g1 does not exist / rev is None).
    g_scope = kernel.ScopeKey("ready:group.g1")
    g_intent = _make_intent("tx-unborn-group-1", "group", "g1", 5, "group_update")
    _record_intents(pstore, g_scope, (g_intent,))

    g_cur = ready._begin_rebuild_cursor(g_scope, "group.g1", ready._cow(g_scope), budget=_sub_budget())
    assert g_cur is not None
    for _ in range(30):
        res = ready.rebuild_owner_step(g_scope, actor=actor, budget=_sub_budget(), cursor=g_cur, updated_at=_UTC)
        if res.status == "complete":
            break
        assert res.status == "incomplete"
        assert res.cursor is not None
        g_cur = res.cursor
    assert res.status == "complete"
    g_fence = pstore.reader.read_scope_fence(g_scope, ensure_durable=True)
    assert g_fence is not None
    assert g_fence.covered_rev == g_fence.rev.value
    assert g_fence.pending_empty is True

    # 2. Unborn gather intent on ready:machine.m1 (gather slot for m-unborn has rev=None < min_source_rev=7).
    a_scope = kernel.ScopeKey("ready:machine.m1")
    a_intent = _make_intent("tx-unborn-gather-1", "gather", "m-unborn", 7, "gather_update")
    _record_intents(pstore, a_scope, (a_intent,))

    a_cur = ready._begin_rebuild_cursor(a_scope, "machine.m1", ready._cow(a_scope), budget=_sub_budget())
    assert a_cur is not None
    for _ in range(30):
        res = ready.rebuild_owner_step(a_scope, actor=actor, budget=_sub_budget(), cursor=a_cur, updated_at=_UTC)
        if res.status == "complete":
            break
        assert res.status == "incomplete"
        assert res.cursor is not None
        a_cur = res.cursor
    assert res.status == "complete"
    a_fence = pstore.reader.read_scope_fence(a_scope, ensure_durable=True)
    assert a_fence is not None
    assert a_fence.covered_rev == a_fence.rev.value
    assert a_fence.pending_empty is True


def test_t1_p0_1_group_intent_clearable_negative_cases(tmp_path: Path) -> None:
    """_is_group_intent_clearable returns False on concurrently born group or held GROUP(40, EX) lock."""
    layout, pstore, ready = _init_project(tmp_path / "proj-unborn-neg")
    scope = kernel.ScopeKey("ready:group.g1")
    cow = ready._cow(scope)
    cand = _cow.CowCandidateBuilder(cow).begin(
        incarnation="inc-r10-neg",
        target_rev=1,
        source_evidence_digest=_digest("neg"),
        source_scope_rev=0,
        candidate_gen="cand-r10-neg",
    )
    cur = _ready_index.ReadyRebuildCursor(
        phase="publish",
        owner_key="group.g1",
        scope_evidence=_ready_scope_ev(scope),
        candidate=_cow.CowCandidateBuilder(cow).finalize_manifest(cand, budget=_sub_budget()).state,
        scan_done=True,
        group_rev=2,
    )

    # 1. Concurrently born group (live rev 5 >= min_rev 5 while cursor.group_rev 2 < 5) MUST return False.
    read_calls: list[str] = []

    def _fake_read_group(g: kernel.GroupName, *, ensure_durable: bool = False) -> Any:
        read_calls.append(g.value)
        return SimpleNamespace(rev=kernel.Revision(5))

    orig_reader = ready._reader
    ready._reader = SimpleNamespace(read_group=_fake_read_group)  # type: ignore[assignment]
    try:
        assert ready._is_group_intent_clearable("g1", "g1", 5, cur) is False
        assert read_calls == ["g1"]

        # 2. Held GROUP(40, EX) lock contention (from another thread) MUST return False without blocking or calling read_group.
        import threading

        read_calls.clear()
        g_lock = pstore.locks.group_key(kernel.GroupName("g1"))
        held = threading.Event()
        release = threading.Event()

        def _hold_group_lock() -> None:
            other_locks = project.ProjectLockManager(layout)
            with other_locks.shared(other_locks.schema_key(), create=False):
                with other_locks.exclusive(g_lock, create=True):
                    held.set()
                    release.wait(timeout=5.0)

        t = threading.Thread(target=_hold_group_lock)
        t.start()
        try:
            assert held.wait(timeout=5.0)
            assert ready._is_group_intent_clearable("g1", "g1", 5, cur) is False
            assert read_calls == []
        finally:
            release.set()
            t.join(timeout=5.0)
    finally:
        ready._reader = orig_reader


def test_t2_p0_2_cursor_l1_compat_missing_optional_keys(tmp_path: Path) -> None:
    """ReadyRebuildCursor.from_dict accepts pre-R10 serialized cursors without the 4 new optional keys."""
    layout = project.ProjectLayout(tmp_path / "proj-l1-compat")
    ready = _ready_index.ReadyIndex(layout, project_id=_PROJECT_ID)
    scope = kernel.ScopeKey("ready:machine.m1")
    cow = ready._cow(scope)
    cand = _cow.CowCandidateBuilder(cow).begin(
        incarnation="inc-r10-l1",
        target_rev=1,
        source_evidence_digest=_digest("l1"),
        source_scope_rev=0,
        candidate_gen="cand-r10-l1",
    )
    cur = _ready_index.ReadyRebuildCursor(
        phase="scan",
        owner_key="machine.m1",
        scope_evidence=_ready_scope_ev(scope),
        candidate=cand,
    )
    legacy_dict = cur.to_dict()
    for opt_key in ("pending_init_written", "tombstone_scan_idx", "pending_clear_idx", "clear_ids_ready"):
        legacy_dict.pop(opt_key)
    restored = _ready_index.ReadyRebuildCursor.from_dict(legacy_dict)
    assert restored.pending_init_written == 0
    assert restored.tombstone_scan_idx == 0
    assert restored.pending_clear_idx == 0
    assert restored.clear_ids_ready is False


def test_t2_p0_2_tasks_dir_eof_tombstone_resume_no_duplicate_rows(tmp_path: Path) -> None:
    """tasks_dir EOF flushes live rows and transitions to scan_tombstones so resuming never duplicates live rows."""
    layout, pstore, ready = _init_project(tmp_path / "proj-eof-nodup")
    scope = kernel.ScopeKey("ready:machine.m1")
    cow = ready._cow(scope)
    builder = _cow.CowCandidateBuilder(cow)
    live_tid = kernel.TaskId("d" * 12)
    tomb_tids = [kernel.TaskId("e" * 12), kernel.TaskId("f" * 12)]

    # Create tasks_dir with 1 live queued task and tombstones for 2 deleted tasks.
    (layout.tasks_dir / live_tid.value).mkdir(parents=True, exist_ok=True)
    for ttid in tomb_tids:
        tp = layout.tombstone_file(ttid)
        tp.parent.mkdir(parents=True, exist_ok=True)
        tp.write_text("{" + " " * 20_000 + "}", encoding="utf-8")

    ev = _ready_scope_ev(scope, pending_count=2)
    cand = builder.begin(
        incarnation="inc-r10-eof",
        target_rev=1,
        source_evidence_digest=ev.digest(),
        source_scope_rev=0,
        candidate_gen="cand-r10-eof",
    )
    cdir = _cow.candidate_dir_rel(cand.candidate_gen)
    pending_rows = [
        {
            "tx_id": f"tx-eof-{i}",
            "entity_kind": "task",
            "subject_id": ttid.value,
            "min_source_rev": 3,
            "op_kind": "task_mutate",
        }
        for i, ttid in enumerate(tomb_tids)
    ]
    exp_chunks = _ready_index._pack_spill_rows(pending_rows)
    assert _ready_index._write_candidate_json(
        cow, f"{cdir}/pending_expect_p0000.json", {"items": exp_chunks[0]}, budget=_sub_budget()
    )
    assert _ready_index._write_candidate_json(
        cow, f"{cdir}/pending_subjects.json", {"subjects": [t.value for t in tomb_tids]}, budget=_sub_budget()
    )

    live_task_reads: list[str] = []
    tomb_reads: list[str] = []
    fake_live_task = SimpleNamespace(
        task_id=live_tid,
        rev=kernel.Revision(1),
        phase="queued",
        group_name=None,
        placement=kernel.models.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(kernel.MachineName("m1"),)),
        scheduling=SimpleNamespace(paused=False, queue_rank=1, ready_generation=1),
        control=SimpleNamespace(cancellation_requested_at=None, terminate_running=False),
        spec_ref=SimpleNamespace(lane=SimpleNamespace(value="gpu"), requested_gpus=1, requested_cpus=0),
    )

    def _fake_read_task(tid: kernel.TaskId, *, ensure_durable: bool = False) -> Any:
        live_task_reads.append(tid.value)
        return fake_live_task if tid == live_tid else None

    def _fake_read_tomb(tid: kernel.TaskId, *, ensure_durable: bool = False) -> Any:
        tomb_reads.append(tid.value)
        return SimpleNamespace(final_task_rev=kernel.Revision(3))

    ready._reader = SimpleNamespace(read_task=_fake_read_task, read_task_tombstone=_fake_read_tomb)  # type: ignore[assignment]

    cur = _ready_index.ReadyRebuildCursor(
        phase="scan",
        owner_key="machine.m1",
        scope_evidence=ev,
        candidate=cand,
        pending_count=2,
        pending_expect_pages=1,
    )
    for _ in range(5):
        res_scan = ready._rebuild_step_scan(scope, cur, cow, actor=_actor(), budget=_sub_budget(), scan_batch_size=8)
        assert res_scan.status == "incomplete"
        assert res_scan.cursor is not None
        cur = res_scan.cursor
        if cur.phase == "scan_tombstones":
            break
    assert cur.phase == "scan_tombstones"
    assert cur.run_tail == 1
    assert live_task_reads == [live_tid.value]

    # Resume scan_tombstones under tight budget: reads 1 tombstone, flushes obs, yields, then finishes.
    res_t1 = ready._rebuild_step_scan_tombstones(
        scope, cur, cow, budget=_sub_budget(ops=32, sub_bytes=_ready_index._REBUILD_TASK_EST_BYTES + 16_000)
    )
    assert res_t1.cursor is not None
    assert res_t1.cursor.tombstone_scan_idx == 1
    assert res_t1.cursor.phase == "scan_tombstones"

    res_t2 = ready._rebuild_step_scan_tombstones(scope, res_t1.cursor, cow, budget=_sub_budget())
    assert res_t2.cursor is not None
    assert res_t2.cursor.scan_done is True
    # Live task was NEVER re-scanned (zero duplicate rows).
    assert live_task_reads == [live_tid.value]
    assert tomb_reads == [t.value for t in tomb_tids]

    # Check run 0 has exactly 1 live row, and folding obs yields both tombstone observations.
    r0_page = _ready_index._read_candidate_json(cow, _ready_index._run_page_rel(cdir, 0, 0), budget=_sub_budget())
    assert r0_page is not None
    assert len(r0_page["rows"]) == 1
    assert r0_page["rows"][0]["entry"]["task_id"] == live_tid.value

    fold_cur = res_t2.cursor
    for _ in range(10):
        if fold_cur.pending_resolve_idx >= fold_cur.pending_obs_pages:
            break
        fold_res = ready._fold_pending_obs_step(scope, fold_cur, cow, budget=_sub_budget())
        assert fold_res.cursor is not None
        fold_cur = fold_res.cursor
    assert fold_cur.pending_resolve_idx == fold_cur.pending_obs_pages
    pobs = _ready_index._read_candidate_json(
        cow, f"{cdir}/plan/pobs_{fold_cur.pending_resolve_idx:06d}.json", budget=_sub_budget()
    )
    assert pobs is not None
    assert {r["sid"] for r in pobs["observed"]} == {t.value for t in tomb_tids}
