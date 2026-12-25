"""Integration tests for bounded WorkBudget pagination, tail proof, CoW commit, and eligibility accounting."""

from __future__ import annotations

import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp.kernel import (
    Digest,
    FailClosedError,
    Generation,
    Incarnation,
    MachineName,
    OperationId,
    PrincipalKind,
    Revision,
    TxId,
    VerifiedActor,
    WaitScope,
    WorkBudget,
    WorkBudgetPolicy,
)
from qqtools.plugins.qexp.project.format import initialize_shared_root
from qqtools.plugins.qexp.project.layout import ProjectLayout
from qqtools.plugins.qexp.project.locks import ProjectLockManager
from qqtools.plugins.qexp.project.obligations import (
    OBLIGATION_OUTBOX_INDEX_SCHEMA_VERSION,
    OBLIGATION_OUTBOX_PAGE_MAX_ITEMS,
    OBLIGATION_PENDING_SYNC_FILENAME,
    OBLIGATION_SCHEMA_FORMAT,
    CommitObligationStepRequest,
    ObligationOutboxSlot,
    ObligationRecord,
    ObligationStore,
    OutboxScanCursor,
    _PendingSyncIntent,
)
from qqtools.plugins.qexp.project.store import ProjectStore
from qqtools.plugins.qexp.projections.runner.local_eligibility import LocalEligibilityStore
from qqtools.plugins.qexp.storage import DurableStore, canonical_json_digest

_T0 = datetime(2026, 12, 24, 12, 0, 0, tzinfo=timezone.utc)
_T1 = _T0 + timedelta(seconds=30)
_T2 = _T0 + timedelta(minutes=10)
_CLI_ACTOR = VerifiedActor.for_principal(PrincipalKind.CLI, machine_name=MachineName("gpu-01"))
_MACHINE_A = MachineName("gpu-01")
_MACHINE_B = MachineName("gpu-02")


def _make_clock() -> list[int]:
    return [1_000_000_000]


def _make_budget(
    *,
    items_limit: int = 1024,
    operations_limit: int = 64,
    bytes_limit: int = 2 * 1024 * 1024,
    soft_deadline_ms: int = 60_000,
) -> WorkBudget:
    clock = _make_clock()
    return WorkBudget(
        WorkBudgetPolicy(
            items_limit=items_limit,
            operations_limit=operations_limit,
            bytes_limit=bytes_limit,
            soft_deadline_ms=soft_deadline_ms,
        ),
        clock_ns=lambda: clock[0],
    )


def _make_store(tmp_path: Path) -> tuple[ProjectLayout, DurableStore, ProjectLockManager, ObligationStore]:
    storage = DurableStore()
    root = tmp_path / "proj" / ".qexp"
    initialize_shared_root(root, storage=storage, created_at=_T0)
    layout = ProjectLayout(root)
    locks = ProjectLockManager(layout)
    store = ObligationStore(layout, storage=storage, locks=locks)
    return layout, storage, locks, store


def _seed_large_outbox(
    store: ObligationStore,
    *,
    total_slots: int,
    due_indices: set[int] = frozenset(),
    peer_cleanup_indices: set[int] = frozenset(),
    write_items_for: set[int] = frozenset(),
) -> list[ObligationOutboxSlot]:
    """Seed a multi-page outbox directly using ObligationStore page helpers for fast large-scale tests."""
    slots: list[ObligationOutboxSlot] = []
    with store._with_write_locks(None):
        for idx in range(total_slots):
            oid = OperationId(f"obl-{idx:04d}")
            is_peer = idx in peer_cleanup_indices
            is_due = idx in due_indices
            due_dt = _T0 if is_due else _T2
            due_str = due_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
            slot = ObligationOutboxSlot(
                slot_position=idx + 1,
                obligation_id=oid,
                obligation_kind="task_cleanup" if is_peer else "closed_gc",
                target_id=f"tgt-{idx:04d}",
                generation=Generation(1),
                state="WAITING" if is_peer else "PENDING",
                due_at=due_str,
                draining_eligible=is_peer,
                idle_blocking=not is_peer,
                wait_scope=WaitScope.PEER_LOCAL if is_peer else None,
            )
            slots.append(slot)
            if idx in write_items_for or is_due or is_peer:
                payload = (
                    {
                        "required_machines": [_MACHINE_A.value, _MACHINE_B.value],
                        "acknowledgements": {_MACHINE_A.value: due_str},
                        "exempted_machines": {},
                    }
                    if is_peer
                    else {}
                )
                cursor = {"idx": idx}
                rec = ObligationRecord(
                    Revision(1),
                    Incarnation(secrets.token_hex(16)),
                    oid,
                    slot.obligation_kind,
                    slot.target_id,
                    Generation(1),
                    slot.state,
                    "awaiting_acks" if is_peer else "init",
                    cursor,
                    Digest(canonical_json_digest(cursor)),
                    Revision(1),
                    due_str,
                    0,
                    payload,
                    slot.draining_eligible,
                    slot.idle_blocking,
                    None,
                    _T0.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    _T0.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    OBLIGATION_SCHEMA_FORMAT,
                    slot.wait_scope,
                )
                cell = store._cell(store._layout.obligation_item_dir(oid), 16 * 1024)
                store._publish_cell(cell, 0, rec.to_payload(), TxId(f"tx-seed-{idx}"), None)

        outbox = store._read_outbox_unlocked(ensure_durable=True)
        pub = store._publish_outbox(outbox, slots, TxId("tx-seed-outbox"), next_slot_position=total_slots + 1)
    assert hasattr(pub, "rev")
    return slots


def test_select_due_obligation_paginates_4096_slots_within_budget_and_resumes(tmp_path: Path) -> None:
    _, _, _, store = _make_store(tmp_path)
    total = 4096
    due_idx = 3900
    _seed_large_outbox(store, total_slots=total, due_indices={due_idx})

    outbox = store.read_obligation_outbox()
    assert outbox.active_slot_count == total
    assert outbox.page_count >= total // OBLIGATION_OUTBOX_PAGE_MAX_ITEMS
    assert outbox.pages_index_ref is not None

    cursor: OutboxScanCursor | None = None
    steps = 0
    selected_id: OperationId | None = None
    while steps < 40:
        steps += 1
        # Budget enough for outbox head + pending-sync + index chain + ~5 pages per slice.
        budget = _make_budget(operations_limit=12, bytes_limit=512 * 1024)
        sel = store.select_due_obligation(now_utc=_T1, budget=budget, cursor=cursor)
        snap = budget.snapshot()
        assert snap.operations_consumed <= budget.policy.operations_limit
        assert snap.bytes_consumed <= budget.policy.bytes_limit
        assert snap.operations_reserved == 0
        assert snap.bytes_reserved == 0
        if sel.status == "selected":
            assert sel.record is not None
            selected_id = sel.record.obligation_id
            break
        assert sel.status == "incomplete"
        assert sel.budget_exhausted is True
        assert sel.continuation is not None
        assert sel.continuation.outbox_rev == outbox.rev
        assert sel.continuation.cell_incarnation == outbox.cell_incarnation
        cursor = sel.continuation

    assert selected_id == OperationId(f"obl-{due_idx:04d}")
    assert steps > 1


def test_confirm_outbox_tail_incomplete_never_reports_empty_or_idle_clear(tmp_path: Path) -> None:
    _, _, _, store = _make_store(tmp_path)
    total = 512
    _seed_large_outbox(store, total_slots=total)

    # Budget too tight to read all pages -> MUST NOT claim more=False or confirmed_global_empty=True.
    tight = _make_budget(operations_limit=4, bytes_limit=256 * 1024)
    proof = store.confirm_outbox_tail(now_utc=_T1, budget=tight)
    assert proof.more is True
    assert proof.idle_blocking is True
    assert proof.confirmed_global_empty is False
    assert proof.budget_exhausted is True
    assert proof.continuation is not None
    assert proof.continuation.outbox_rev == store.read_obligation_outbox().rev
    assert tight.snapshot().operations_reserved == 0
    assert tight.snapshot().bytes_reserved == 0

    # Resume with continuation across bounded slices until proof completes.
    cursor = proof.continuation
    final_proof = proof
    for _ in range(30):
        slice_budget = _make_budget(operations_limit=6, bytes_limit=256 * 1024)
        final_proof = store.confirm_outbox_tail(now_utc=_T1, budget=slice_budget, cursor=cursor)
        assert slice_budget.snapshot().operations_consumed <= slice_budget.policy.operations_limit
        assert slice_budget.snapshot().bytes_consumed <= slice_budget.policy.bytes_limit
        if not final_proof.budget_exhausted:
            break
        assert final_proof.more is True
        assert final_proof.idle_blocking is True
        assert final_proof.confirmed_global_empty is False
        cursor = final_proof.continuation
    assert final_proof.budget_exhausted is False
    assert final_proof.confirmed_global_empty is False
    assert final_proof.active_slot_count == total


def test_confirm_outbox_tail_accounts_cleanup_peer_item_reads_against_budget(tmp_path: Path) -> None:
    _, _, _, store = _make_store(tmp_path)
    peer_indices = set(range(10))
    _seed_large_outbox(store, total_slots=16, peer_cleanup_indices=peer_indices)

    # 1 outbox head + 1 pending + 1 page + 10 cleanup items + 1 outbox_after + 1 pending_after = 15 ops.
    # A budget of 8 ops must exhaust INSIDE cleanup-item reads and fail closed.
    tight = _make_budget(operations_limit=8, bytes_limit=512 * 1024)
    proof_tight = store.confirm_outbox_tail(
        now_utc=_T1,
        local_machine_name=_MACHINE_A,
        budget=tight,
    )
    assert proof_tight.budget_exhausted is True
    assert proof_tight.more is True
    assert proof_tight.idle_blocking is True
    assert proof_tight.confirmed_global_empty is False
    assert tight.snapshot().operations_consumed == 8

    # Generous budget reads all cleanup items, proving none are locally actionable on gpu-01.
    full_budget = _make_budget(operations_limit=32, bytes_limit=512 * 1024)
    proof_full = store.confirm_outbox_tail(
        now_utc=_T1,
        local_machine_name=_MACHINE_A,
        budget=full_budget,
    )
    assert proof_full.budget_exhausted is False
    assert proof_full.more is False
    assert proof_full.idle_blocking is True  # 6 non-peer closed_gc slots remain
    assert full_budget.snapshot().operations_consumed >= 15


def test_select_pending_sync_overlay_and_stale_continuation_invalidation(tmp_path: Path) -> None:
    layout, _, _, store = _make_store(tmp_path)
    _seed_large_outbox(store, total_slots=256, due_indices={200})

    # Write a due item not yet published to outbox + durable pending-sync.json.
    new_oid = OperationId("obl-pending-overlay")
    due_str = _T0.strftime("%Y-%m-%dT%H:%M:%SZ")
    rec = ObligationRecord(
        Revision(1),
        Incarnation(secrets.token_hex(16)),
        new_oid,
        "closed_gc",
        "tgt-overlay",
        Generation(1),
        "PENDING",
        "init",
        {"k": 1},
        Digest(canonical_json_digest({"k": 1})),
        Revision(1),
        due_str,
        0,
        {},
        False,
        True,
        None,
        due_str,
        due_str,
        OBLIGATION_SCHEMA_FORMAT,
        None,
    )
    cell = store._cell(layout.obligation_item_dir(new_oid), 16 * 1024)
    with store._with_write_locks(None):
        store._publish_cell(cell, 0, rec.to_payload(), TxId("tx-ov"), None)
        intent = _PendingSyncIntent(
            OBLIGATION_SCHEMA_FORMAT,
            new_oid,
            TxId("tx-ov"),
            "enqueue",
            1,
            "PENDING",
            due_str,
        )
        store._write_pending_sync_unlocked(intent)

    # First, create a stale cursor with pending_sync_digest=None and next_page_pos=99 (past end).
    outbox = store.read_obligation_outbox()
    stale_cursor = OutboxScanCursor(outbox.rev, outbox.cell_incarnation, None, 99, 0)
    budget = _make_budget(operations_limit=32, bytes_limit=1024 * 1024)
    sel = store.select_due_obligation(now_utc=_T1, budget=budget, cursor=stale_cursor)
    # Because pending_sync_digest changed, stale cursor MUST restart from page 0.
    # Deterministic winner: obl-0200 (slot_position=201) beats appended overlay (slot_position=257).
    assert sel.status == "selected"
    assert sel.record is not None
    assert sel.record.obligation_id == OperationId("obl-0200")

    # With local_order prioritizing the overlaid pending item, it is selected.
    budget2 = _make_budget(operations_limit=32, bytes_limit=1024 * 1024)
    sel2 = store.select_due_obligation(
        now_utc=_T1,
        local_order=((0, new_oid.value), (1, "obl-0200")),
        budget=budget2,
    )
    assert sel2.status == "selected"
    assert sel2.record is not None
    assert sel2.record.obligation_id == new_oid

    # Cleanup pending-sync marker.
    assert (layout.obligation_outbox_dir / OBLIGATION_PENDING_SYNC_FILENAME).is_file()
    store._unlink_pending_sync_unlocked()


def test_commit_obligation_step_cow_reuses_unchanged_pages(tmp_path: Path) -> None:
    _, _, _, store = _make_store(tmp_path)
    total = 512
    target_idx = 20
    _seed_large_outbox(store, total_slots=total, write_items_for={target_idx})

    outbox_before = store.read_obligation_outbox()
    refs_before = store.read_obligation_outbox_page_refs(outbox_before)
    assert len(refs_before) >= 8

    target_oid = OperationId(f"obl-{target_idx:04d}")
    current = store.read_obligation_item(target_oid)
    assert current is not None

    commit_budget = _make_budget(operations_limit=64, bytes_limit=1024 * 1024)
    outcome = store.commit_obligation_step(
        CommitObligationStepRequest(
            expected_key=current.key,
            tx_id=TxId("tx-cow-update"),
            next_state="PENDING",
            next_phase="step2",
            next_cursor={"idx": target_idx, "step": 2},
            next_due_at=_T1,
            updated_at=_T1,
        ),
        actor=_CLI_ACTOR,
        budget=commit_budget,
    )
    assert outcome.status == "committed"
    assert commit_budget.snapshot().operations_consumed > 0
    assert commit_budget.snapshot().bytes_consumed > 0

    outbox_after = store.read_obligation_outbox()
    refs_after = store.read_obligation_outbox_page_refs(outbox_after)
    assert len(refs_after) == len(refs_before)

    changed_pages = [
        idx for idx, (before, after) in enumerate(zip(refs_before, refs_after, strict=True)) if before.ref != after.ref
    ]
    # Strictly O(1) page rewrite: only the single page containing obl-0020 changed!
    assert len(changed_pages) == 1
    assert outbox_after.active_slot_count == total


def test_commit_obligation_step_budget_exhausted_leaves_no_writes(tmp_path: Path) -> None:
    layout, _, _, store = _make_store(tmp_path)
    _seed_large_outbox(store, total_slots=128, write_items_for={10})
    target = store.read_obligation_item(OperationId("obl-0010"))
    assert target is not None
    outbox_before = store.read_obligation_outbox()

    # Budget allows reading head + item (2 ops) but fails before writing pending-sync.
    tiny = _make_budget(operations_limit=2, bytes_limit=1024 * 1024)
    outcome = store.commit_obligation_step(
        CommitObligationStepRequest(
            expected_key=target.key,
            tx_id=TxId("tx-no-write"),
            next_state="COMPLETED",
            next_phase="done",
            next_cursor={"done": True},
            next_due_at=_T1,
            retirement_proof={"ok": True},
            updated_at=_T1,
        ),
        actor=_CLI_ACTOR,
        budget=tiny,
    )
    assert outcome.status == "conflict"
    assert store.read_obligation_outbox().rev == outbox_before.rev
    assert not (layout.obligation_outbox_dir / OBLIGATION_PENDING_SYNC_FILENAME).exists()


def test_project_store_forwards_budget_and_local_eligibility_charges(tmp_path: Path) -> None:
    layout, storage, _, obl_store = _make_store(tmp_path)
    _seed_large_outbox(obl_store, total_slots=64, due_indices={5})
    pstore = ProjectStore(layout.shared_root, storage=storage)

    budget = _make_budget(operations_limit=16, bytes_limit=1024 * 1024)
    sel = pstore.select_due_obligation(now_utc=_T1, budget=budget)
    assert sel.status == "selected"
    assert budget.snapshot().operations_consumed > 0

    elig = LocalEligibilityStore(tmp_path / "local", project_key="proj-budget")
    elig_budget = _make_budget(operations_limit=8, bytes_limit=4 * 1024 * 1024)
    merged = elig.merge_step_result(
        obligation_id="obl-0005",
        wait_scope=WaitScope.PEER_LOCAL,
        now_utc=_T0,
        expected_merge_seq=0,
        budget=elig_budget,
    )
    assert merged.applied is True
    assert elig_budget.snapshot().operations_consumed == 2  # 1 read + 1 write
    assert elig_budget.snapshot().bytes_consumed > 0

    view = elig.read_local_eligibility_view(budget=elig_budget)
    assert view.merge_seq == 1
    assert elig_budget.snapshot().operations_consumed == 3

    # Exhausted budget fails closed instead of silently dropping deferrals.
    exhausted = _make_budget(operations_limit=1, bytes_limit=100)
    with pytest.raises(FailClosedError) as exc_info:
        elig.read_local_eligibility_view(budget=exhausted)
    assert exc_info.value.code == "local_eligibility_budget_exhausted"


def test_select_early_due_fixed_budget_no_livelock(tmp_path: Path) -> None:
    """Slot 0 due in an inline multi-page outbox under a tight 4-op budget must converge with no livelock."""
    _, _, _, store = _make_store(tmp_path)
    _seed_large_outbox(store, total_slots=160, due_indices={0})

    cursor: OutboxScanCursor | None = None
    selected_id: OperationId | None = None
    for _ in range(10):
        budget = _make_budget(operations_limit=4, bytes_limit=512 * 1024)
        sel = store.select_due_obligation(now_utc=_T1, budget=budget, cursor=cursor)
        snap = budget.snapshot()
        assert snap.operations_consumed <= 4
        assert snap.operations_reserved == 0
        assert snap.bytes_reserved == 0
        if sel.status == "selected":
            assert sel.record is not None
            selected_id = sel.record.obligation_id
            break
        assert sel.status == "incomplete"
        assert sel.continuation is not None
        cursor = sel.continuation

    assert selected_id == OperationId("obl-0000")


def test_confirm_outbox_tail_resumed_preserves_blocking_and_checked_membership(tmp_path: Path) -> None:
    """Resuming tail proof after page 0 blocking slot must never report false quiescence."""
    _, _, _, store = _make_store(tmp_path)
    # Page 0 has due blocking slot (idx 0); remaining pages have non-actionable peer cleanups on gpu-01.
    peer_indices = set(range(1, 192))
    _seed_large_outbox(store, total_slots=192, due_indices={0}, peer_cleanup_indices=peer_indices)

    cursor: OutboxScanCursor | None = None
    proof = None
    for _ in range(40):
        budget = _make_budget(operations_limit=8, bytes_limit=512 * 1024)
        proof = store.confirm_outbox_tail(now_utc=_T1, local_machine_name=_MACHINE_A, budget=budget, cursor=cursor)
        if not proof.budget_exhausted:
            break
        assert proof.more is True
        assert proof.idle_blocking is True
        assert proof.confirmed_global_empty is False
        cursor = proof.continuation

    assert proof is not None
    assert proof.budget_exhausted is False
    # Page 0 blocking due slot MUST still be reflected after resuming across pages 1..2!
    assert proof.more is True
    assert proof.idle_blocking is True
    assert proof.confirmed_global_empty is False

    # Wrong cursor mode is rejected explicitly.
    wrong_cursor = OutboxScanCursor(
        outbox_rev=store.read_obligation_outbox().rev,
        cell_incarnation=store.read_obligation_outbox().cell_incarnation,
        pending_sync_digest=None,
        next_page_pos=0,
        mode="select",
    )
    with pytest.raises(Exception, match="Expected tail cursor"):
        store.confirm_outbox_tail(now_utc=_T1, cursor=wrong_cursor)

    # Absent checked_slot on a NON-EMPTY outbox MUST fail closed (never accepted as valid).
    from qqtools.plugins.qexp.kernel import ObligationKey

    absent_key = ObligationKey(
        obligation_id=OperationId("obl-never-in-outbox"),
        generation=Generation(1),
        phase="init",
        expected_cursor_digest=Digest(canonical_json_digest({})),
        expected_progress_rev=Revision(1),
    )
    absent_proof = store.confirm_outbox_tail(now_utc=_T1, checked_slot=absent_key)
    assert absent_proof.more is True
    assert absent_proof.idle_blocking is True
    assert absent_proof.confirmed_global_empty is False


def test_select_sliced_resume_matches_unbudgeted_global_order(tmp_path: Path) -> None:
    """Sliced resumed selection must match unbudgeted selection for global host-local priority."""
    _, _, _, store = _make_store(tmp_path)
    _seed_large_outbox(store, total_slots=256, due_indices={5, 220})
    order = ((0, "obl-0220"), (1, "obl-0005"))

    expected = store.select_due_obligation(now_utc=_T1, local_order=order)
    assert expected.status == "selected" and expected.record is not None
    assert expected.record.obligation_id == OperationId("obl-0220")

    cursor: OutboxScanCursor | None = None
    actual = None
    for _ in range(20):
        budget = _make_budget(operations_limit=4, bytes_limit=512 * 1024)
        actual = store.select_due_obligation(now_utc=_T1, local_order=order, budget=budget, cursor=cursor)
        if actual.status != "incomplete":
            break
        cursor = actual.continuation

    assert actual is not None
    assert actual.status == "selected" and actual.record is not None
    assert actual.record.obligation_id == expected.record.obligation_id


def test_cow_commit_hint_reads_only_affected_page_and_partial_admission_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Warmed CoW update reads & writes only the single affected page; insufficient tx budget writes nothing."""
    layout, _, _, store = _make_store(tmp_path)
    total = 512
    target_idx = 300
    _seed_large_outbox(store, total_slots=total, due_indices={target_idx}, write_items_for={target_idx})

    # Warm hint via select.
    sel = store.select_due_obligation(now_utc=_T1, target_obligation_id=OperationId(f"obl-{target_idx:04d}"))
    assert sel.status == "selected" and sel.record is not None
    target = sel.record

    # Spy on page reads & writes.
    read_refs: list[str] = []
    written_pages: list[int] = []
    orig_read_page = store._read_page_unlocked
    orig_write_page = store._write_single_page_items

    def _spy_read(page_ref: str, *, expected_digest=None, ensure_durable: bool, budget=None, **kwargs):
        read_refs.append(page_ref)
        return orig_read_page(
            page_ref, expected_digest=expected_digest, ensure_durable=ensure_durable, budget=budget, **kwargs
        )

    def _spy_write(page_index: int, items, tx_id, *, tx_acct=None):
        written_pages.append(page_index)
        return orig_write_page(page_index, items, tx_id, tx_acct=tx_acct)

    monkeypatch.setattr(store, "_read_page_unlocked", _spy_read)
    monkeypatch.setattr(store, "_write_single_page_items", _spy_write)

    # 1. Partial-publication budget boundary: enough to read head + item + 1 page (4 ops),
    #    NOT enough for the full upfront atomic pair (needs >= 7 ops) -> ZERO writes!
    outbox_before = store.read_obligation_outbox()
    tight_tx = _make_budget(operations_limit=6, bytes_limit=1024 * 1024)
    aborted = store.commit_obligation_step(
        CommitObligationStepRequest(
            expected_key=target.key,
            tx_id=TxId("tx-abort-upfront"),
            next_state="PENDING",
            next_phase="step2",
            next_cursor={"idx": target_idx, "step": 2},
            next_due_at=_T1,
            updated_at=_T1,
        ),
        actor=_CLI_ACTOR,
        budget=tight_tx,
    )
    assert aborted.status == "conflict"
    assert written_pages == []
    assert not (layout.obligation_outbox_dir / OBLIGATION_PENDING_SYNC_FILENAME).exists()
    assert store.read_obligation_outbox().rev == outbox_before.rev
    assert store.read_obligation_item(target.obligation_id).rev == target.rev

    # 2. Sufficient budget: reads ONLY 1 page (via hint) and writes ONLY 1 page!
    read_refs.clear()
    written_pages.clear()
    ok_budget = _make_budget(operations_limit=32, bytes_limit=1024 * 1024)
    committed = store.commit_obligation_step(
        CommitObligationStepRequest(
            expected_key=target.key,
            tx_id=TxId("tx-cow-ok"),
            next_state="PENDING",
            next_phase="step2",
            next_cursor={"idx": target_idx, "step": 2},
            next_due_at=_T1,
            updated_at=_T1,
        ),
        actor=_CLI_ACTOR,
        budget=ok_budget,
    )
    assert committed.status == "committed"
    assert len(read_refs) == 1
    assert len(written_pages) == 1


def test_local_eligibility_exhaustion_after_read_before_write_leaves_file_unchanged(tmp_path: Path) -> None:
    """Budget allowing read (1 op) but not write (2nd op) must leave snapshot and merge_seq unchanged."""
    elig = LocalEligibilityStore(tmp_path / "local", project_key="proj-rw-bound")
    first = elig.merge_step_result(
        obligation_id="obl-1",
        wait_scope=WaitScope.PEER_LOCAL,
        now_utc=_T0,
        expected_merge_seq=0,
    )
    assert first.applied is True
    before_bytes = elig.file_path.read_bytes()

    one_op = _make_budget(operations_limit=1, bytes_limit=4 * 1024 * 1024)
    with pytest.raises(FailClosedError) as exc_info:
        elig.merge_step_result(
            obligation_id="obl-2",
            wait_scope=WaitScope.LOCAL_BLOCKER,
            now_utc=_T1,
            expected_merge_seq=1,
            budget=one_op,
        )
    assert exc_info.value.code == "local_eligibility_budget_exhausted"
    assert one_op.snapshot().operations_consumed == 1
    assert elig.file_path.read_bytes() == before_bytes
    assert elig.read_local_eligibility_view().merge_seq == 1


def test_oversized_cursor_position_and_fractional_utc_and_exception_accounting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify oversized tail cursor rejection, fractional-second UTC ordering, and exception op charging."""
    layout, _, _, store = _make_store(tmp_path)
    _seed_large_outbox(store, total_slots=128, due_indices={10, 100})

    # 1. Oversized tail cursor with matching inputs_digest must raise ValidationError("invalid_cursor_position").
    from qqtools.plugins.qexp.kernel import ValidationError
    from qqtools.plugins.qexp.project.obligations import _budget_op
    from qqtools.plugins.qexp.storage import canonical_json_digest as _cjd

    outbox = store.read_obligation_outbox()
    tail_digest = Digest(
        _cjd(
            {
                "now_utc": _T1.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "checked_slot": None,
                "deferrals": {},
                "local_machine": None,
            }
        )
    )
    oversized = OutboxScanCursor(
        outbox_rev=outbox.rev,
        cell_incarnation=outbox.cell_incarnation,
        pending_sync_digest=None,
        next_page_pos=99,
        mode="tail",
        inputs_digest=tail_digest,
    )
    with pytest.raises(ValidationError) as exc_info:
        store.confirm_outbox_tail(now_utc=_T1, cursor=oversized)
    assert exc_info.value.code == "invalid_cursor_position"

    # 2. Fractional-second UTC ordering that DIFFERS lexically:
    #    "2026-12-22T08:00:00.1Z" < "2026-12-22T08:00:00Z" lexically ('.' < 'Z'),
    #    but 00.000 < 00.100 numerically!
    t_early = "2026-12-22T08:00:00Z"
    t_late = "2026-12-22T08:00:00.1Z"
    _, _, _, fstore = _make_store(tmp_path / "frac")
    for oid_s, due_s in (("obl-late", t_late), ("obl-early", t_early)):
        res = fstore.enqueue_obligation(
            obligation_id=OperationId(oid_s),
            obligation_kind="closed_gc",
            target_id=oid_s,
            tx_id=TxId(f"tx-{oid_s}"),
            due_at=due_s,
            created_at=_T0,
            actor=_CLI_ACTOR,
        )
        assert res.status == "committed"
    sel = fstore.select_due_obligation(now_utc=_T1, budget=_make_budget(operations_limit=16, bytes_limit=512 * 1024))
    assert sel.status == "selected" and sel.record is not None
    assert sel.record.obligation_id == OperationId("obl-early")

    # 3. Oversized page_slot_offset on page 0 must raise ValidationError("invalid_cursor_position").
    bad_offset = OutboxScanCursor(
        outbox_rev=outbox.rev,
        cell_incarnation=outbox.cell_incarnation,
        pending_sync_digest=None,
        next_page_pos=0,
        page_slot_offset=999,
        mode="tail",
        inputs_digest=tail_digest,
    )
    with pytest.raises(ValidationError) as exc_off:
        store.confirm_outbox_tail(now_utc=_T1, cursor=bad_offset)
    assert exc_off.value.code == "invalid_cursor_position"

    # 3b. EOF cursor with non-zero page_slot_offset must raise ValidationError in BOTH tail & select.
    eof_bad_tail = OutboxScanCursor(
        outbox_rev=outbox.rev,
        cell_incarnation=outbox.cell_incarnation,
        pending_sync_digest=None,
        next_page_pos=outbox.page_count,
        page_slot_offset=1,
        mode="tail",
        inputs_digest=tail_digest,
    )
    with pytest.raises(ValidationError) as exc_eof_t:
        store.confirm_outbox_tail(now_utc=_T1, cursor=eof_bad_tail)
    assert exc_eof_t.value.code == "invalid_cursor_position"

    select_digest = Digest(
        _cjd(
            {
                "now_utc": _T1.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "deferrals": {},
                "local_order": [],
                "draining_only": False,
                "target_obligation_id": None,
            }
        )
    )
    eof_bad_sel = OutboxScanCursor(
        outbox_rev=outbox.rev,
        cell_incarnation=outbox.cell_incarnation,
        pending_sync_digest=None,
        next_page_pos=outbox.page_count,
        page_slot_offset=1,
        mode="select",
        inputs_digest=select_digest,
    )
    with pytest.raises(ValidationError) as exc_eof_s:
        store.select_due_obligation(now_utc=_T1, cursor=eof_bad_sel)
    assert exc_eof_s.value.code == "invalid_cursor_position"

    # 4. Failed I/O inside _budget_op still charges 1 op instead of releasing 0.
    ex_budget = _make_budget(operations_limit=4, bytes_limit=1024)
    with pytest.raises(OSError, match="boom"):
        with _budget_op(ex_budget, max_operations=1, max_bytes=128):
            raise OSError("boom")
    assert ex_budget.snapshot().operations_consumed == 1
    assert ex_budget.snapshot().operations_reserved == 0


def test_tx_exception_accounting_and_middle_page_retirement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Injected exception mid-atomic-pair commits executed ops; middle-page retirement reuses untouched pages."""
    _, _, _, store = _make_store(tmp_path)
    _seed_large_outbox(store, total_slots=256, write_items_for={100})
    outbox_before = store.read_obligation_outbox()
    refs_before = store.read_obligation_outbox_page_refs(outbox_before)
    target = store.read_obligation_item(OperationId("obl-0100"))
    assert target is not None

    # 1. Middle-page retirement drops only the target slot and reuses all other pages verbatim.
    ret_budget = _make_budget(operations_limit=64, bytes_limit=1024 * 1024)
    ret_res = store.commit_obligation_step(
        CommitObligationStepRequest(
            expected_key=target.key,
            tx_id=TxId("tx-ret-mid"),
            next_state="COMPLETED",
            next_phase="done",
            next_cursor={"done": True},
            next_due_at=_T1,
            retirement_proof={"ok": True},
            updated_at=_T1,
        ),
        actor=_CLI_ACTOR,
        budget=ret_budget,
    )
    assert ret_res.status == "committed"
    outbox_after = store.read_obligation_outbox()
    refs_after = store.read_obligation_outbox_page_refs(outbox_after)
    assert outbox_after.active_slot_count == 255
    changed = [i for i, (a, b) in enumerate(zip(refs_before, refs_after, strict=True)) if a.ref != b.ref]
    assert len(changed) == 1

    # 2. Exception after pending-sync write inside _execute_atomic_pair commits executed ops (never releases 0).
    orig_pub = store._publish_cell

    def _boom(*args, **kwargs):
        raise RuntimeError("injected crash after pending-sync")

    monkeypatch.setattr(store, "_publish_cell", _boom)
    tx_budget = _make_budget(operations_limit=32, bytes_limit=1024 * 1024)
    with pytest.raises(RuntimeError, match="injected crash"):
        with store._with_write_locks(None):
            store._execute_atomic_pair(
                operation="advance",
                candidate=target,
                outbox=outbox_after,
                slots=(),
                tx_id=TxId("tx-crash-acct"),
                expected_rev=target.rev.value,
                expected_incarnation=target.cell_incarnation.value,
                next_slot_position=outbox_after.next_slot_position,
                is_terminal=False,
                budget=tx_budget,
            )
    monkeypatch.setattr(store, "_publish_cell", orig_pub)
    assert tx_budget.snapshot().operations_consumed >= 1
    assert tx_budget.snapshot().operations_reserved == 0


def test_cold_multi_index_page_resume_across_fresh_stores_no_livelock(tmp_path: Path) -> None:
    """Multi-index-page outbox streams 1 index page at a time across fresh stores under a 4-op budget."""
    layout, storage, _, store = _make_store(tmp_path)
    total = 4096
    due_idx = 3000
    _seed_large_outbox(store, total_slots=total, due_indices={due_idx})
    outbox = store.read_obligation_outbox()
    assert outbox.pages_index_ref is not None

    # Force a fresh ObligationStore instance on EVERY slice so _page_refs_cache is always cold!
    cursor: OutboxScanCursor | None = None
    selected_id: OperationId | None = None
    slices = 0
    while slices < 120:
        slices += 1
        fresh_store = ObligationStore(layout, storage=storage)
        budget = _make_budget(operations_limit=4, bytes_limit=512 * 1024)
        sel = fresh_store.select_due_obligation(now_utc=_T1, budget=budget, cursor=cursor)
        snap = budget.snapshot()
        assert snap.operations_consumed <= 4
        assert snap.operations_reserved == 0
        if sel.status == "selected":
            assert sel.record is not None
            selected_id = sel.record.obligation_id
            break
        assert sel.status == "incomplete"
        assert sel.continuation is not None
        cursor = sel.continuation

    assert selected_id == OperationId(f"obl-{due_idx:04d}")
    assert slices > 1

    # Same cold fresh-store resume for confirm_outbox_tail under 4-op budget!
    t_cursor: OutboxScanCursor | None = None
    proof = None
    t_slices = 0
    while t_slices < 120:
        t_slices += 1
        fresh_store = ObligationStore(layout, storage=storage)
        budget = _make_budget(operations_limit=4, bytes_limit=512 * 1024)
        proof = fresh_store.confirm_outbox_tail(now_utc=_T1, budget=budget, cursor=t_cursor)
        assert budget.snapshot().operations_consumed <= 4
        assert budget.snapshot().operations_reserved == 0
        if not proof.budget_exhausted:
            break
        assert proof.more is True
        assert proof.idle_blocking is True
        assert proof.confirmed_global_empty is False
        t_cursor = proof.continuation

    assert proof is not None
    assert proof.budget_exhausted is False
    assert proof.more is True
    assert proof.idle_blocking is True
    assert proof.confirmed_global_empty is False
    assert proof.active_slot_count == total
