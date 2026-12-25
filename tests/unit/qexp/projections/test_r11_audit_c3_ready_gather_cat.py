"""Regression tests for Round-11 Card C3: ReadyIndex pre-scan gather snapshot & cat_*.json cap."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.projections.coverage import cow_pages as _cow
from qqtools.plugins.qexp.projections.ready import index as _ready_index
from qqtools.plugins.qexp.projections.ready import layout as _ready_layout

_UTC = datetime(2026, 12, 25, 2, 30, 0, tzinfo=UTC)
_PROJECT_ID = kernel.ProjectId("proj-r11-c3")
_PARENT_BYTES = 262_144
_SUB_BYTES = 123_264
_TIGHT_SUB_BYTES = 96 * 1024


def _sub_budget(
    *,
    items: int = 64,
    ops: int = 256,
    sub_bytes: int = _TIGHT_SUB_BYTES,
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
        registered_at="2026-12-25T02:30:00Z",
    )


def _patch_gather_reader(
    ready: _ready_index.ReadyIndex,
    revs: dict[str, int | None],
) -> None:
    orig_read = ready._reader.read_gather_slot

    def _read_gather(machine: kernel.MachineName, *, ensure_durable: bool = False) -> Any:
        if machine.value in revs:
            val = revs[machine.value]
            return SimpleNamespace(rev=None if val is None else kernel.Revision(val))
        return orig_read(machine, ensure_durable=ensure_durable)

    ready._reader = SimpleNamespace(  # type: ignore[assignment]
        read_gather_slot=_read_gather,
        read_group=ready._reader.read_group,
        read_scope_catalog=ready._reader.read_scope_catalog,
        read_scope_fence=ready._reader.read_scope_fence,
        read_task=ready._reader.read_task,
        read_task_tombstone=ready._reader.read_task_tombstone,
        read_submission_manifest=ready._reader.read_submission_manifest,
    )


def test_t2_p0_3_resumable_rebuild_keeps_post_scan_committed_gather_intent(tmp_path: Path) -> None:
    """Gather committing after pre-scan snapshot must NOT be cleared by rebuild_owner_step."""
    _, pstore, ready = _init_project(tmp_path)
    scope = kernel.ScopeKey("ready:machine.m1")

    intents = (
        _make_gather_intent("tx-g-post-scan", "m-race", 5),
        _make_gather_intent("tx-g-pre-committed", "m-pre", 5),
        _make_gather_intent("tx-g-unborn", "m-unborn", 5),
    )
    _record_intents(pstore, scope, intents)

    live_revs: dict[str, int | None] = {
        "m-race": 2,  # < min_source_rev at pre-scan snapshot; will bump to 5 post-scan!
        "m-pre": 5,  # >= min_source_rev at pre-scan snapshot -> clearable
        "m-unborn": 1,  # stays < min_source_rev under GATHER(60, EX) -> clearable
    }
    _patch_gather_reader(ready, live_revs)

    # First step runs _begin_rebuild_cursor and snapshots pre_gather_rev into pending_expect_p0000.json.
    step = ready.rebuild_owner_step(scope, actor=_actor(), budget=_sub_budget())
    assert step.status == "incomplete"
    assert step.cursor is not None

    # Simulate coalesced gather tx committing AFTER scan began!
    live_revs["m-race"] = 5

    # Drive remaining steps to completion.
    cur = step.cursor
    for _ in range(30):
        step = ready.rebuild_owner_step(scope, actor=_actor(), budget=_sub_budget(), cursor=cur)
        if step.status == "complete":
            break
        assert step.status == "incomplete", step
        assert step.cursor is not None
        cur = step.cursor
    assert step.status == "complete"

    fence = pstore.reader.read_scope_fence(scope, ensure_durable=True)
    assert fence is not None
    remaining = {it.tx_id.value for it in ready._scope_fences().iter_pending_intents(fence, ensure_durable=True)}
    # ONLY tx-g-post-scan remains pending; pre-scan committed and strictly unborn are cleared.
    assert remaining == {"tx-g-post-scan"}
    assert fence.pending_empty is False


def test_t2_p0_3_missing_pre_gather_rev_is_conservative(tmp_path: Path) -> None:
    """Legacy candidate items lacking pre_gather_rev must NOT clear when live slot.rev >= min_source_rev."""
    layout, pstore, ready = _init_project(tmp_path)
    scope = kernel.ScopeKey("ready:group.g1")
    cow = ready._cow(scope)
    builder = _cow.CowCandidateBuilder(cow)
    ev = ready._scope_fences().capture_scope_evidence((scope,), ensure_durable=True)[0]
    cand = builder.begin(
        incarnation="inc-r11-legacy",
        target_rev=1,
        source_evidence_digest=ev.digest(),
        source_scope_rev=0,
        candidate_gen="cand-r11-legacy",
    )
    cdir = _cow.candidate_dir_rel(cand.candidate_gen)
    _ready_index._write_candidate_json(
        cow,
        f"{cdir}/pending_expect_p0000.json",
        {
            "items": [
                {
                    "tx_id": "tx-g-legacy-live-high",
                    "entity_kind": "gather",
                    "subject_id": "m-high",
                    "min_source_rev": 5,
                    "op_kind": "gather_update",
                },
                {
                    "tx_id": "tx-g-legacy-unborn",
                    "entity_kind": "gather",
                    "subject_id": "m-low",
                    "min_source_rev": 5,
                    "op_kind": "gather_update",
                },
            ]
        },
        budget=_sub_budget(),
    )
    _patch_gather_reader(ready, {"m-high": 5, "m-low": 2})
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
    # Conservative: live-high without pre_gather_rev is kept pending; strictly unborn is cleared.
    assert {tx.value for tx in clear_ids} == {"tx-g-legacy-unborn"}


def test_t2_p0_3_sync_rebuild_owner_keeps_post_scan_committed_gather_intent(tmp_path: Path) -> None:
    """Sync rebuild_owner must snapshot gather revs before scanning tasks and keep post-scan commits pending."""
    _, pstore, ready = _init_project(tmp_path)
    scope = kernel.ScopeKey("ready:machine.m1")
    intents = (
        _make_gather_intent("tx-g-sync-race", "m-sync-race", 5),
        _make_gather_intent("tx-g-sync-pre", "m-sync-pre", 5),
        _make_gather_intent("tx-g-sync-unborn", "m-sync-unborn", 5),
    )
    _record_intents(pstore, scope, intents)

    live_revs: dict[str, int | None] = {
        "m-sync-race": 2,
        "m-sync-pre": 6,
        "m-sync-unborn": None,
    }
    _patch_gather_reader(ready, live_revs)

    # Simulate coalesced gather tx committing while _iter_tasks() runs (after pre-scan snapshot!).
    orig_iter = ready._iter_tasks

    def _racing_iter() -> Any:
        live_revs["m-sync-race"] = 5
        return orig_iter()

    ready._iter_tasks = _racing_iter  # type: ignore[method-assign]
    ready.rebuild_owner(scope, actor=_actor(), updated_at=_UTC)

    fence = pstore.reader.read_scope_fence(scope, ensure_durable=True)
    assert fence is not None
    remaining = {it.tx_id.value for it in ready._scope_fences().iter_pending_intents(fence, ensure_durable=True)}
    assert remaining == {"tx-g-sync-race"}
    assert fence.pending_empty is False


@pytest.mark.parametrize("sub_bytes", [_TIGHT_SUB_BYTES, _SUB_BYTES])
def test_t2_p0_6_finalize_64_large_subsets_and_buckets_under_tight_budget(tmp_path: Path, sub_bytes: int) -> None:
    """Finalize with 64 large subsets (~22 KiB) + ~36 KiB buckets + ~20 KiB dir_index finishes under 96 KiB."""
    _, pstore, ready = _init_project(tmp_path)
    scope = kernel.ScopeKey("ready:group.g1")
    cow = ready._cow(scope)
    builder = _cow.CowCandidateBuilder(cow)
    ev = ready._scope_fences().capture_scope_evidence((scope,), ensure_durable=True)[0]
    cand = builder.begin(
        incarnation="inc-r11-cat-cap",
        target_rev=1,
        source_evidence_digest=ev.digest(),
        source_scope_rev=0,
        candidate_gen="cand-r11-cat-cap",
    )
    cdir = _cow.candidate_dir_rel(cand.candidate_gen)

    # Create 64 distinct valid subsets (~22 KiB total).
    subset_pairs: list[tuple[str, tuple[str, ...]]] = []
    for i in range(_ready_layout.MAX_SUBSETS_PER_OWNER):
        machines = [f"node-r11-{i:02d}-slot-{j:02d}" for j in range(14)]
        elig_key, sub_id, ordered = _ready_layout.eligibility_key_for_machines(machines)
        assert elig_key == f"sub.{sub_id}"
        subset_pairs.append((sub_id, ordered))

    # Build ~180 distinct buckets (~36 KiB of bucket_descs) referencing the 64 subsets, sorted by bucket_name.
    total_buckets = 180
    bucket_specs: list[tuple[str, _ready_layout.PersistedBucketAddress, str, tuple[str, ...]]] = []
    for b_idx in range(total_buckets):
        sub_id, ordered = subset_pairs[b_idx % len(subset_pairs)]
        lane = "gpu" if b_idx % 2 == 0 else "cpu"
        width = 1 + (b_idx // len(subset_pairs))
        addr = _ready_layout.PersistedBucketAddress("group.g1", f"sub.{sub_id}", lane, width)
        bucket_specs.append((addr.bucket_name, addr, sub_id, ordered))
    bucket_specs.sort(key=lambda item: item[0])
    expected_bucket_names: set[str] = set()
    for b_idx, (bname, addr, sub_id, ordered) in enumerate(bucket_specs):
        expected_bucket_names.add(bname)
        bkt_rec = {
            "bucket_name": bname,
            "address": addr.to_dict(),
            "subset_id": sub_id,
            "subset_machines": list(ordered),
            "entry_count": 1,
            "page_offset": b_idx,
            "page_count": 1,
        }
        assert _ready_index._write_candidate_json(
            cow,
            f"{cdir}/plan/bp_{b_idx:06d}.json",
            bkt_rec,
            budget=_sub_budget(sub_bytes=sub_bytes),
            max_bytes=_ready_index._REBUILD_SPILL_MAX_BYTES,
        )
        step_p = builder.append_page(
            cand,
            entries=[
                {
                    "queue_rank": b_idx,
                    "task_id": f"task-{b_idx:06d}",
                    "ready_generation": 1,
                    "source_task_rev": 1,
                    "tombstone_bit": 0,
                }
            ],
            min_key=[bname, b_idx, f"task-{b_idx:06d}"],
            max_key=[bname, b_idx, f"task-{b_idx:06d}"],
            budget=None,
            max_bytes=_ready_layout.READY_PAGE_MAX_BYTES,
        )
        assert step_p.committed
        cand = step_p.state

    # Checkpoint all 180 pages so dirs_written > 0 and dir_index is large (~15-20 KiB).
    while cand.pages_checkpointed < cand.pages_written:
        ck = builder._checkpoint_next_dir_node(
            cand,
            chunk_size=2,
            budget=None,
            max_bytes=_ready_index._REBUILD_PLAN_MAX_BYTES,
        )
        cand = ck.state
    assert cand.dirs_written > 0

    assert _ready_index._write_candidate_json(
        cow,
        _ready_index._run_meta_rel(cdir, 0),
        {"page_count": 0},
        budget=None,
        max_bytes=_ready_index._REBUILD_SPILL_MAX_BYTES,
    )
    cur = _ready_index.ReadyRebuildCursor(
        phase="finalize",
        owner_key="group.g1",
        scope_evidence=ev,
        candidate=cand,
        scan_done=True,
        run_head=0,
        run_tail=1,
        emit_bucket_count=total_buckets,
        emit_done=True,
    )

    for _ in range(total_buckets + 60):
        res = ready._rebuild_step_finalize(
            scope,
            cur,
            cow,
            budget=_sub_budget(ops=256, sub_bytes=sub_bytes),
            checkpoint_refs=4,
        )
        assert res.status == "incomplete"
        assert res.cursor is not None
        cur = res.cursor
        if cur.phase == "publish":
            break
    assert cur.phase == "publish"
    assert cur.candidate.manifest_path is not None

    # Every cat_*.json under {cdir}/plan/ must stay <= 28 KiB.
    plan_dir = cow._base_dir / cdir / "plan"
    cat_files = sorted(plan_dir.glob("cat_*.json"))
    assert cat_files
    for cf in cat_files:
        size = cf.stat().st_size
        assert size <= 28 * 1024, f"{cf.name} exceeded 28 KiB cap: {size} B"

    # Resulting manifest decodes cleanly with all 64 subsets and all 180 buckets.
    raw = cow.read_manifest(cur.candidate.manifest_path, expected_digest=cur.candidate.manifest_digest)
    decoded = _ready_index._decode_manifest(cow, raw, scope, "group.g1")
    assert len(decoded.subsets) == _ready_layout.MAX_SUBSETS_PER_OWNER
    assert set(decoded.buckets.keys()) == expected_bucket_names


def test_t2_p0_6_finalize_64_huge_subsets_32_machines_under_96kib(tmp_path: Path) -> None:
    """Finalize with 64 subsets x 32 machines (~45 KiB subsets) + buckets completes under 96 KiB with cat <= 28 KiB."""
    _, pstore, ready = _init_project(tmp_path)
    scope = kernel.ScopeKey("ready:group.g1")
    cow = ready._cow(scope)
    builder = _cow.CowCandidateBuilder(cow)
    ev = ready._scope_fences().capture_scope_evidence((scope,), ensure_durable=True)[0]
    cand = builder.begin(
        incarnation="inc-r11-huge-sub",
        target_rev=1,
        source_evidence_digest=ev.digest(),
        source_scope_rev=0,
        candidate_gen="cand-r11-huge-sub",
    )
    cdir = _cow.candidate_dir_rel(cand.candidate_gen)

    # 64 distinct subsets x 32 long machine names (~45 KiB subsets alone!).
    subset_pairs: list[tuple[str, tuple[str, ...]]] = []
    for i in range(_ready_layout.MAX_SUBSETS_PER_OWNER):
        machines = [f"node-r11-huge-{i:02d}-slot-{j:02d}" for j in range(32)]
        elig_key, sub_id, ordered = _ready_layout.eligibility_key_for_machines(machines)
        assert elig_key == f"sub.{sub_id}"
        subset_pairs.append((sub_id, ordered))

    total_buckets = 128
    bucket_specs: list[tuple[str, _ready_layout.PersistedBucketAddress, str, tuple[str, ...]]] = []
    for b_idx in range(total_buckets):
        sub_id, ordered = subset_pairs[b_idx % len(subset_pairs)]
        lane = "gpu" if b_idx < len(subset_pairs) else "cpu"
        addr = _ready_layout.PersistedBucketAddress("group.g1", f"sub.{sub_id}", lane, 1)
        bucket_specs.append((addr.bucket_name, addr, sub_id, ordered))
    bucket_specs.sort(key=lambda item: item[0])

    expected_bucket_names: set[str] = set()
    for b_idx, (bname, addr, sub_id, ordered) in enumerate(bucket_specs):
        expected_bucket_names.add(bname)
        bkt_rec = {
            "bucket_name": bname,
            "address": addr.to_dict(),
            "subset_id": sub_id,
            "subset_machines": list(ordered),
            "entry_count": 1,
            "page_offset": b_idx,
            "page_count": 1,
        }
        assert _ready_index._write_candidate_json(
            cow,
            f"{cdir}/plan/bp_{b_idx:06d}.json",
            bkt_rec,
            budget=None,
            max_bytes=_ready_index._REBUILD_SPILL_MAX_BYTES,
        )
        step_p = builder.append_page(
            cand,
            entries=[
                {
                    "queue_rank": b_idx,
                    "task_id": f"task-{b_idx:06d}",
                    "ready_generation": 1,
                    "source_task_rev": 1,
                    "tombstone_bit": 0,
                }
            ],
            min_key=[bname, b_idx, f"task-{b_idx:06d}"],
            max_key=[bname, b_idx, f"task-{b_idx:06d}"],
            budget=None,
            max_bytes=_ready_layout.READY_PAGE_MAX_BYTES,
        )
        assert step_p.committed
        cand = step_p.state

    while cand.pages_checkpointed < cand.pages_written:
        ck = builder._checkpoint_next_dir_node(
            cand,
            chunk_size=2,
            budget=None,
            max_bytes=_ready_index._REBUILD_PLAN_MAX_BYTES,
        )
        cand = ck.state
    assert cand.dirs_written > 0

    assert _ready_index._write_candidate_json(
        cow,
        _ready_index._run_meta_rel(cdir, 0),
        {"page_count": 0},
        budget=None,
        max_bytes=_ready_index._REBUILD_SPILL_MAX_BYTES,
    )
    cur = _ready_index.ReadyRebuildCursor(
        phase="finalize",
        owner_key="group.g1",
        scope_evidence=ev,
        candidate=cand,
        scan_done=True,
        run_head=0,
        run_tail=1,
        emit_bucket_count=total_buckets,
        emit_done=True,
    )

    for _ in range(total_buckets + 60):
        res = ready._rebuild_step_finalize(
            scope,
            cur,
            cow,
            budget=_sub_budget(ops=256, sub_bytes=_TIGHT_SUB_BYTES),
            checkpoint_refs=4,
        )
        assert res.status == "incomplete"
        assert res.cursor is not None
        cur = res.cursor
        if cur.phase == "publish":
            break
    assert cur.phase == "publish"
    assert cur.candidate.manifest_path is not None

    plan_dir = cow._base_dir / cdir / "plan"
    cat_files = sorted(plan_dir.glob("cat_*.json"))
    assert cat_files
    for cf in cat_files:
        size = cf.stat().st_size
        assert size <= 28 * 1024, f"{cf.name} exceeded 28 KiB cap: {size} B"

    raw = cow.read_manifest(cur.candidate.manifest_path, expected_digest=cur.candidate.manifest_digest)
    decoded = _ready_index._decode_manifest(cow, raw, scope, "group.g1")
    assert len(decoded.subsets) == _ready_layout.MAX_SUBSETS_PER_OWNER
    assert set(decoded.buckets.keys()) == expected_bucket_names
