"""Integration tests for ``qexp_v2.project.obligations``."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from qqtools.plugins.qexp.kernel import (
    CapabilityDeniedError,
    ConflictError,
    Digest,
    FailClosedError,
    Generation,
    Incarnation,
    MachineName,
    ObligationKey,
    OperationId,
    PrincipalKind,
    Revision,
    ScopeKey,
    TxId,
    ValidationError,
    VerifiedActor,
    WaitScope,
)
from qqtools.plugins.qexp.project import obligations as obligations_mod
from qqtools.plugins.qexp.project.events import ProjectReasonCode, project_reason
from qqtools.plugins.qexp.project.format import initialize_shared_root
from qqtools.plugins.qexp.project.layout import ProjectLayout
from qqtools.plugins.qexp.project.locks import ProjectLockManager
from qqtools.plugins.qexp.project.obligations import (
    ACTIVE_OBLIGATION_STATES,
    OBLIGATION_OUTBOX_HEAD_MAX_BYTES,
    OBLIGATION_OUTBOX_INLINE_MAX_PAGES,
    OBLIGATION_OUTBOX_PAGE_MAX_ITEMS,
    OBLIGATION_PENDING_SYNC_FILENAME,
    TERMINAL_OBLIGATION_STATES,
    CommitObligationStepRequest,
    ObligationBusinessStepResult,
    ObligationOutboxSlot,
    ObligationRecord,
    ObligationStore,
    SharedObligationLockRank,
)
from qqtools.plugins.qexp.storage import (
    DurableStore,
    MutationFence,
    MutationFenceError,
    assert_lock_stack_empty,
    canonical_json_digest,
    read_only_guard,
)

_T0 = datetime(2026, 12, 21, 10, 0, 0, tzinfo=timezone.utc)
_T1 = _T0 + timedelta(seconds=30)
_T2 = _T0 + timedelta(minutes=5)
_CLI_ACTOR = VerifiedActor.for_principal(PrincipalKind.CLI, machine_name=MachineName("gpu-01"))
_DRAIN_ACTOR = VerifiedActor.for_principal(PrincipalKind.CLI_DRAIN, machine_name=MachineName("gpu-01"))
_RUNNER_ACTOR = VerifiedActor.for_principal(PrincipalKind.RUNNER, machine_name=MachineName("gpu-01"))


def _make_store(tmp_path: Path) -> tuple[ProjectLayout, DurableStore, ProjectLockManager, ObligationStore]:
    storage = DurableStore()
    root = tmp_path / "proj" / ".qexp"
    initialize_shared_root(root, storage=storage, created_at=_T0)
    layout = ProjectLayout(root)
    locks = ProjectLockManager(layout)
    store = ObligationStore(layout, storage=storage, locks=locks)
    return layout, storage, locks, store


def test_lock_rank_declares_only_obligations_70() -> None:
    members = [(member.name, member.value) for member in SharedObligationLockRank]
    assert members == [("OBLIGATIONS", 70)]
    assert ACTIVE_OBLIGATION_STATES == frozenset({"PREPARED", "PENDING", "WAITING"})
    assert TERMINAL_OBLIGATION_STATES == frozenset({"COMPLETED", "INTERVENTION", "SUPERSEDED"})


def test_pagination_over_64_slots_with_dotdot_tx_id_never_uses_blobs(tmp_path: Path) -> None:
    layout, _, _, store = _make_store(tmp_path)
    total = OBLIGATION_OUTBOX_PAGE_MAX_ITEMS + 6
    dotdot_tx = TxId("tx..with..dots")

    for idx in range(total):
        outcome = store.enqueue_obligation(
            obligation_id=OperationId(f"obl-{idx:03d}"),
            obligation_kind="task_cleanup",
            target_id=f"task-{idx:03d}",
            tx_id=dotdot_tx if idx == total - 1 else TxId(f"tx-enq-{idx:03d}"),
            due_at=_T0 + timedelta(seconds=idx),
            created_at=_T0,
            actor=_CLI_ACTOR,
        )
        assert outcome.status == "committed"
        assert outcome.record is not None

    outbox = store.read_obligation_outbox()
    assert outbox.active_slot_count == total
    assert outbox.page_count == 2
    assert outbox.pages[0].slot_count == 64
    assert outbox.pages[1].slot_count == 6
    assert outbox.next_slot_position == total + 1
    assert not (layout.obligation_outbox_dir / OBLIGATION_PENDING_SYNC_FILENAME).exists()

    assert list(layout.blobs_dir.iterdir()) == []
    page_files = sorted(path.name for path in layout.obligation_outbox_pages_dir.iterdir())
    assert page_files
    assert all(".." not in name for name in page_files)
    assert all(".." not in ref.ref for ref in outbox.pages)

    seen_ids: list[str] = []
    for ref in outbox.pages:
        page = store.read_obligation_outbox_page(ref.ref, expected_digest=ref.digest, ensure_durable=True)
        assert page.page_index == ref.page_index
        assert len(page.items) == ref.slot_count
        seen_ids.extend(slot.obligation_id.value for slot in page.items)
    assert seen_ids == [f"obl-{idx:03d}" for idx in range(total)]


def test_select_due_obligation_read_only_filters_and_ordering(tmp_path: Path) -> None:
    layout, _, _, store = _make_store(tmp_path)

    store.enqueue_obligation(
        obligation_id=OperationId("obl-alpha"),
        obligation_kind="submission_finalize",
        target_id="sub-1",
        tx_id=TxId("tx-a"),
        due_at=_T0,
        draining_eligible=False,
        created_at=_T0,
        actor=_CLI_ACTOR,
    )
    store.enqueue_obligation(
        obligation_id=OperationId("obl-beta"),
        obligation_kind="task_cleanup",
        target_id="task-1",
        tx_id=TxId("tx-b"),
        due_at=_T0 + timedelta(seconds=10),
        draining_eligible=True,
        created_at=_T0,
        actor=_CLI_ACTOR,
    )
    store.enqueue_obligation(
        obligation_id=OperationId("obl-gamma"),
        obligation_kind="group_cancel",
        target_id="grp-1",
        tx_id=TxId("tx-c"),
        due_at=_T2,
        draining_eligible=False,
        created_at=_T0,
        actor=_CLI_ACTOR,
    )

    with read_only_guard("test_select"):
        sel = store.select_due_obligation(now_utc=_T1)
        assert_lock_stack_empty()
        assert sel.status == "selected"
        assert sel.record is not None
        assert sel.record.obligation_id == OperationId("obl-alpha")
        assert sel.checked_slot == sel.record.key

        sel_drain = store.select_due_obligation(now_utc=_T1, draining_only=True)
        assert_lock_stack_empty()
        assert sel_drain.status == "selected"
        assert sel_drain.record is not None
        assert sel_drain.record.obligation_id == OperationId("obl-beta")

        sel_target = store.select_due_obligation(now_utc=_T1, target_obligation_id=OperationId("obl-beta"))
        assert sel_target.status == "selected"
        assert sel_target.record is not None
        assert sel_target.record.obligation_id == OperationId("obl-beta")

        sel_order = store.select_due_obligation(
            now_utc=_T1,
            local_order=((0, "obl-beta"), (1, "obl-alpha")),
        )
        assert sel_order.status == "selected"
        assert sel_order.record is not None
        assert sel_order.record.obligation_id == OperationId("obl-beta")

        sel_def = store.select_due_obligation(
            now_utc=_T1,
            local_deferrals={"obl-alpha": _T2, "obl-beta": _T2},
        )
        assert sel_def.status == "deferred_only"
        assert sel_def.record is None
        assert sel_def.next_due_at == "2026-12-21T10:05:00Z"

        sel_miss = store.select_due_obligation(now_utc=_T1, target_obligation_id=OperationId("obl-missing"))
        assert sel_miss.status == "empty"

        assert store.has_active_obligation("task_cleanup", "task-1") is True
        assert store.has_active_obligation("task_cleanup", "task-none") is False
        assert store.read_obligation_item(OperationId("obl-beta")) is not None

    layout.obligations_lock_file.unlink()
    with read_only_guard("test_no_lock_create"):
        assert store.select_due_obligation(now_utc=_T1).status == "empty"
        assert store.has_active_obligation("task_cleanup", "task-1") is False
        assert store.read_obligation_item(OperationId("obl-beta")) is None
        assert store.read_obligation_outbox().active_slot_count == 0
    assert not layout.obligations_lock_file.exists()


def test_commit_obligation_step_cas_conflicts_progression_and_retirement(tmp_path: Path) -> None:
    layout, storage, _, store = _make_store(tmp_path)

    enq = store.enqueue_obligation(
        obligation_id=OperationId("obl-step"),
        obligation_kind="task_cleanup",
        target_id="task-9",
        tx_id=TxId("tx-enq"),
        phase="prepare",
        cursor={"idx": 0},
        draining_eligible=True,
        due_at=_T0,
        created_at=_T0,
        actor=_CLI_ACTOR,
    )
    assert enq.status == "committed" and enq.record is not None
    initial = enq.record

    store.enqueue_obligation(
        obligation_id=OperationId("obl-keep"),
        obligation_kind="closed_gc",
        target_id="audit-1",
        tx_id=TxId("tx-keep"),
        due_at=_T2,
        draining_eligible=False,
        created_at=_T0,
        actor=_CLI_ACTOR,
    )

    wrong_keys = (
        ObligationKey(
            obligation_id=initial.obligation_id,
            generation=Generation(2),
            phase=initial.phase,
            expected_cursor_digest=initial.cursor_digest,
            expected_progress_rev=initial.progress_rev,
        ),
        ObligationKey(
            obligation_id=initial.obligation_id,
            generation=initial.generation,
            phase="wrong_phase",
            expected_cursor_digest=initial.cursor_digest,
            expected_progress_rev=initial.progress_rev,
        ),
        ObligationKey(
            obligation_id=initial.obligation_id,
            generation=initial.generation,
            phase=initial.phase,
            expected_cursor_digest=Digest("f" * 64),
            expected_progress_rev=initial.progress_rev,
        ),
        ObligationKey(
            obligation_id=initial.obligation_id,
            generation=initial.generation,
            phase=initial.phase,
            expected_cursor_digest=initial.cursor_digest,
            expected_progress_rev=Revision(99),
        ),
    )
    for bad_key in wrong_keys:
        conflict = store.commit_obligation_step(
            CommitObligationStepRequest(
                expected_key=bad_key,
                tx_id=TxId("tx-bad"),
                next_state="PENDING",
                next_phase="run",
                next_cursor={"idx": 1},
                next_due_at=_T1,
                updated_at=_T1,
            ),
            actor=_CLI_ACTOR,
        )
        assert conflict.status == "conflict"
        assert conflict.record == initial

    biz_step = ObligationBusinessStepResult(
        status="progressed",
        next_phase="sweep",
        next_cursor={"idx": 5},
        next_due_at=_T1.strftime("%Y-%m-%dT%H:%M:%SZ"),
        wait_scope=WaitScope.RETRY_BACKOFF,
        idle_blocking=True,
    )
    progressed = store.commit_obligation_step(
        CommitObligationStepRequest(
            expected_key=initial.key,
            tx_id=TxId("tx-prog"),
            next_state="WAITING",
            next_phase=biz_step.next_phase or "sweep",
            next_cursor=biz_step.next_cursor or {},
            next_due_at=biz_step.next_due_at or _T1,
            retry_count=1,
            wait_scope=biz_step.wait_scope,
            idle_blocking=biz_step.idle_blocking,
            payload_updates={"note": "halfway"},
            updated_at=_T1,
        ),
        actor=_DRAIN_ACTOR,
    )
    assert progressed.status == "committed" and progressed.record is not None
    mid = progressed.record
    assert mid.progress_rev == Revision(2)
    assert mid.phase == "sweep"
    assert mid.cursor_digest == Digest(canonical_json_digest({"idx": 5}))
    assert mid.retry_count == 1
    assert mid.payload["note"] == "halfway"
    assert mid.wait_scope is WaitScope.RETRY_BACKOFF

    retired = store.commit_obligation_step(
        CommitObligationStepRequest(
            expected_key=mid.key,
            tx_id=TxId("tx-retire"),
            next_state="COMPLETED",
            next_phase="done",
            next_cursor={"idx": 5, "done": True},
            next_due_at=_T1,
            retirement_proof={"receipt_id": "rcpt-1"},
            updated_at=_T1,
        ),
        actor=_DRAIN_ACTOR,
    )
    assert retired.status == "committed"
    assert retired.retired_ref == "retired/obl-step.1.json"
    retired_path = layout.obligation_retired_dir / "obl-step.1.json"
    assert retired_path.is_file()
    retired_doc = storage.read_json_limited(retired_path, max_bytes=16_384, record_type="obligation_retired")
    assert retired_doc["state"] == "COMPLETED"
    assert retired_doc["retirement_proof"] == {"receipt_id": "rcpt-1"}

    outbox = store.read_obligation_outbox()
    assert outbox.active_slot_count == 1
    assert store.has_active_obligation("task_cleanup", "task-9") is False
    assert store.has_active_obligation("closed_gc", "audit-1") is True

    replay = store.commit_obligation_step(
        CommitObligationStepRequest(
            expected_key=mid.key,
            tx_id=TxId("tx-replay"),
            next_state="COMPLETED",
            next_phase="done",
            next_cursor={"idx": 5, "done": True},
            next_due_at=_T1,
        ),
        actor=_CLI_ACTOR,
    )
    assert replay.status == "already_terminal"


def test_confirm_outbox_tail_ab02_quiescence_and_concurrency(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, _, _, store = _make_store(tmp_path)

    with read_only_guard("tail_empty"):
        empty_proof = store.confirm_outbox_tail(now_utc=_T0)
        assert_lock_stack_empty()
    assert empty_proof.more is False
    assert empty_proof.idle_blocking is False
    assert empty_proof.confirmed_global_empty is True

    peer_enq = store.enqueue_obligation(
        obligation_id=OperationId("obl-peer"),
        obligation_kind="task_cleanup",
        target_id="task-peer",
        tx_id=TxId("tx-peer"),
        state="WAITING",
        due_at=_T0,
        idle_blocking=False,
        wait_scope=WaitScope.PEER_LOCAL,
        created_at=_T0,
        actor=_CLI_ACTOR,
    )
    assert peer_enq.record is not None
    with read_only_guard("tail_peer"):
        peer_proof = store.confirm_outbox_tail(now_utc=_T1, checked_slot=peer_enq.record.key)
    assert peer_proof.more is False
    assert peer_proof.idle_blocking is False
    assert peer_proof.confirmed_global_empty is False
    assert peer_proof.active_slot_count == 1

    with read_only_guard("tail_local_def"):
        def_proof = store.confirm_outbox_tail(
            now_utc=_T1,
            checked_slot=peer_enq.record.key,
            local_deferrals={"obl-peer": _T2},
        )
    assert def_proof.more is False
    assert def_proof.idle_blocking is True
    assert def_proof.deferred_count == 1

    due_enq = store.enqueue_obligation(
        obligation_id=OperationId("obl-due"),
        obligation_kind="worker_remove",
        target_id="gpu-02",
        tx_id=TxId("tx-due"),
        due_at=_T0,
        idle_blocking=True,
        created_at=_T0,
        actor=_CLI_ACTOR,
    )
    assert due_enq.record is not None
    with read_only_guard("tail_due"):
        due_proof = store.confirm_outbox_tail(now_utc=_T1)
    assert due_proof.more is True
    assert due_proof.idle_blocking is True
    assert due_proof.confirmed_global_empty is False

    stale_key = ObligationKey(
        obligation_id=peer_enq.record.obligation_id,
        generation=peer_enq.record.generation,
        phase="stale",
        expected_cursor_digest=peer_enq.record.cursor_digest,
        expected_progress_rev=peer_enq.record.progress_rev,
    )
    stale_proof = store.confirm_outbox_tail(now_utc=_T1, checked_slot=stale_key)
    assert stale_proof.more is True
    assert stale_proof.idle_blocking is True

    original_read = store._read_outbox_unlocked
    calls = 0

    def _bumped_read(*, ensure_durable: bool = False):
        nonlocal calls
        calls += 1
        snap = original_read(ensure_durable=ensure_durable)
        if calls == 2:
            return type(snap)(
                rev=snap.rev.next(),
                cell_incarnation=snap.cell_incarnation,
                queue_epoch=snap.queue_epoch,
                selection_revision=snap.selection_revision.next(),
                active_slot_count=snap.active_slot_count,
                next_slot_position=snap.next_slot_position,
                page_count=snap.page_count,
                pages=snap.pages,
            )
        return snap

    monkeypatch.setattr(store, "_read_outbox_unlocked", _bumped_read)
    raced = store.confirm_outbox_tail(now_utc=_T1)
    assert raced.more is True
    assert raced.idle_blocking is True
    assert raced.reason is not None


def test_p0_1_crash_atomic_pending_sync_recovery_all_three_ops(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    layout, storage, locks, store = _make_store(tmp_path)
    pending_path = layout.obligation_outbox_dir / OBLIGATION_PENDING_SYNC_FILENAME

    def _crash(*args, **kwargs):
        raise RuntimeError("simulated crash before outbox publish")

    # 1. Crash after ENQUEUE item publish, before outbox publish.
    monkeypatch.setattr(store, "_publish_outbox", _crash)
    with pytest.raises(RuntimeError, match="simulated crash"):
        store.enqueue_obligation(
            obligation_id=OperationId("obl-crash-1"),
            obligation_kind="task_cleanup",
            target_id="task-crash-1",
            tx_id=TxId("tx-crash-enq"),
            state="WAITING",
            wait_scope=WaitScope.PEER_LOCAL,
            idle_blocking=False,
            draining_eligible=True,
            due_at=_T0,
            created_at=_T0,
            actor=_CLI_ACTOR,
        )
    assert pending_path.is_file()

    # Reopen a fresh store and check read-side safety under read_only_guard().
    fresh = ObligationStore(layout, storage=storage, locks=locks)
    with read_only_guard("tail_pending_enq"):
        tail = fresh.confirm_outbox_tail(now_utc=_T1)
        assert tail.more is True
        assert tail.idle_blocking is True
        assert tail.confirmed_global_empty is False
        assert tail.reason == project_reason(ProjectReasonCode.OBLIGATION_CONFLICT)
        assert fresh.has_active_obligation("task_cleanup", "task-crash-1") is True
        sel = fresh.select_due_obligation(now_utc=_T1)
        assert sel.status == "selected"
        assert sel.record is not None
        assert sel.record.obligation_id == OperationId("obl-crash-1")

    # Reconciling recovers the outbox slot including exact PEER_LOCAL wait_scope and removes pending-sync.json.
    assert fresh.reconcile_pending_sync(actor=_DRAIN_ACTOR) is True
    assert not pending_path.exists()
    outbox = fresh.read_obligation_outbox()
    assert outbox.active_slot_count == 1
    page = fresh.read_obligation_outbox_page(outbox.pages[0].ref, expected_digest=outbox.pages[0].digest)
    assert page.items[0].obligation_id == OperationId("obl-crash-1")
    assert page.items[0].wait_scope is WaitScope.PEER_LOCAL
    assert page.items[0].idle_blocking is False

    # 2. Crash after ADVANCE item publish, before outbox publish; recovered by another caller's enqueue.
    rec1 = fresh.read_obligation_item(OperationId("obl-crash-1"))
    assert rec1 is not None
    monkeypatch.setattr(fresh, "_publish_outbox", _crash)
    with pytest.raises(RuntimeError, match="simulated crash"):
        fresh.commit_obligation_step(
            CommitObligationStepRequest(
                expected_key=rec1.key,
                tx_id=TxId("tx-crash-adv"),
                next_state="PENDING",
                next_phase="running",
                next_cursor={"step": 2},
                next_due_at=_T1,
                idle_blocking=True,
                wait_scope=WaitScope.SHARED,
                updated_at=_T1,
            ),
            actor=_CLI_ACTOR,
        )
    assert pending_path.is_file()

    other = ObligationStore(layout, storage=storage, locks=locks)
    with read_only_guard("tail_pending_adv"):
        assert other.confirm_outbox_tail(now_utc=_T1).more is True
    other.enqueue_obligation(
        obligation_id=OperationId("obl-other"),
        obligation_kind="closed_gc",
        target_id="gc-other",
        tx_id=TxId("tx-other"),
        due_at=_T2,
        created_at=_T1,
        actor=_CLI_ACTOR,
    )
    assert not pending_path.exists()
    outbox_after_adv = other.read_obligation_outbox()
    assert outbox_after_adv.active_slot_count == 2
    adv_page = other.read_obligation_outbox_page(outbox_after_adv.pages[0].ref)
    adv_slot = next(slot for slot in adv_page.items if slot.obligation_id == OperationId("obl-crash-1"))
    assert adv_slot.state == "PENDING"
    assert adv_slot.idle_blocking is True
    assert adv_slot.wait_scope is WaitScope.SHARED

    # 3. Crash after RETIRE item publish, before outbox removal.
    rec2 = other.read_obligation_item(OperationId("obl-crash-1"))
    assert rec2 is not None
    monkeypatch.setattr(other, "_publish_outbox", _crash)
    with pytest.raises(RuntimeError, match="simulated crash"):
        other.commit_obligation_step(
            CommitObligationStepRequest(
                expected_key=rec2.key,
                tx_id=TxId("tx-crash-retire"),
                next_state="COMPLETED",
                next_phase="done",
                next_cursor={"step": 2, "done": True},
                next_due_at=_T1,
                retirement_proof={"receipt_id": "rcpt-crash"},
                updated_at=_T1,
            ),
            actor=_CLI_ACTOR,
        )
    assert pending_path.is_file()

    recoverer = ObligationStore(layout, storage=storage, locks=locks)
    with read_only_guard("tail_pending_retire"):
        assert recoverer.confirm_outbox_tail(now_utc=_T2).more is True
        assert recoverer.has_active_obligation("task_cleanup", "task-crash-1") is False
    assert recoverer.reconcile_pending_sync(actor=_CLI_ACTOR) is True
    assert not pending_path.exists()
    assert recoverer.read_obligation_outbox().active_slot_count == 1
    assert (layout.obligation_retired_dir / "obl-crash-1.1.json").is_file()


def test_p0_1_pending_sync_with_absent_item_cleans_up(tmp_path: Path) -> None:
    layout, storage, _, store = _make_store(tmp_path)
    pending_path = layout.obligation_outbox_dir / OBLIGATION_PENDING_SYNC_FILENAME
    storage.ensure_directory(layout.obligation_outbox_dir, mode=0o755)
    storage.atomic_replace_json(
        pending_path,
        {
            "schema_format": 7,
            "obligation_id": "obl-ghost",
            "tx_id": "tx-ghost",
            "operation": "enqueue",
            "target_item_rev": 1,
            "target_state": "PENDING",
            "updated_at": "2026-12-21T10:00:00Z",
        },
        max_bytes=4096,
    )
    assert store.confirm_outbox_tail(now_utc=_T0).more is True
    assert store.reconcile_pending_sync(actor=_CLI_ACTOR) is True
    assert not pending_path.exists()
    assert store.confirm_outbox_tail(now_utc=_T0).confirmed_global_empty is True


def test_p1_5_non_blocking_wait_scope_enforced_strictly(tmp_path: Path) -> None:
    layout, storage, _, store = _make_store(tmp_path)
    empty_digest = Digest(canonical_json_digest({}))

    # Reject RETRY_BACKOFF + idle_blocking=False on ObligationRecord, Slot, Request, BusinessStep, and enqueue.
    with pytest.raises(ValidationError, match="idle_blocking"):
        ObligationRecord(
            Revision(1),
            Incarnation("1" * 32),
            OperationId("obl-bad"),
            "task_cleanup",
            "task-1",
            Generation(1),
            "WAITING",
            "init",
            {},
            empty_digest,
            Revision(1),
            "2026-12-21T10:00:00Z",
            0,
            {},
            False,
            False,
            None,
            "2026-12-21T10:00:00Z",
            "2026-12-21T10:00:00Z",
            wait_scope=WaitScope.RETRY_BACKOFF,
        )
    with pytest.raises(ValidationError, match="idle_blocking"):
        ObligationOutboxSlot(
            1,
            OperationId("obl-bad"),
            "task_cleanup",
            "task-1",
            Generation(1),
            "WAITING",
            "2026-12-21T10:00:00Z",
            False,
            False,
            WaitScope.RETRY_BACKOFF,
        )
    with pytest.raises(ValidationError, match="idle_blocking"):
        CommitObligationStepRequest(
            expected_key=ObligationKey(
                OperationId("obl-bad"),
                Generation(1),
                "init",
                expected_cursor_digest=empty_digest,
                expected_progress_rev=Revision(1),
            ),
            tx_id=TxId("tx-bad"),
            next_state="WAITING",
            next_phase="wait",
            next_cursor={},
            next_due_at="2026-12-21T10:00:00Z",
            wait_scope=WaitScope.RETRY_BACKOFF,
            idle_blocking=False,
        )
    with pytest.raises(ValidationError, match="idle_blocking"):
        ObligationBusinessStepResult(
            status="waiting",
            wait_scope=WaitScope.RETRY_BACKOFF,
            idle_blocking=False,
        )
    with pytest.raises(ValidationError, match="idle_blocking"):
        store.enqueue_obligation(
            obligation_id=OperationId("obl-bad-enq"),
            obligation_kind="task_cleanup",
            target_id="task-bad",
            tx_id=TxId("tx-bad-enq"),
            state="WAITING",
            wait_scope=WaitScope.RETRY_BACKOFF,
            idle_blocking=False,
            actor=_CLI_ACTOR,
        )
    with pytest.raises(ValidationError, match="idle_blocking"):
        store.enqueue_obligation(
            obligation_id=OperationId("obl-bad-state"),
            obligation_kind="task_cleanup",
            target_id="task-bad-2",
            tx_id=TxId("tx-bad-2"),
            state="PENDING",
            wait_scope=WaitScope.PEER_LOCAL,
            idle_blocking=False,
            actor=_CLI_ACTOR,
        )

    # Corrupt outbox page containing RETRY_BACKOFF + idle_blocking=False fails decoding and tail proof.
    enq = store.enqueue_obligation(
        obligation_id=OperationId("obl-peer-ok"),
        obligation_kind="task_cleanup",
        target_id="task-ok",
        tx_id=TxId("tx-ok"),
        state="WAITING",
        wait_scope=WaitScope.PEER_LOCAL,
        idle_blocking=False,
        due_at=_T0,
        created_at=_T0,
        actor=_CLI_ACTOR,
    )
    assert enq.status == "committed"
    outbox = store.read_obligation_outbox()
    page_path = layout.obligation_outbox_dir / outbox.pages[0].ref
    raw_page = storage.read_json_limited(page_path, max_bytes=16_384, record_type="outbox_page")
    raw_page["items"][0]["wait_scope"] = WaitScope.RETRY_BACKOFF.value
    storage.atomic_replace_json(page_path, raw_page, max_bytes=16_384)
    proof = store.confirm_outbox_tail(now_utc=_T1)
    assert proof.more is True
    assert proof.idle_blocking is True


def test_p1_6_capability_and_drain_policy_enforcement(tmp_path: Path) -> None:
    _, _, _, store = _make_store(tmp_path)

    # actor=None forbidden on all write/reconcile entry points.
    with pytest.raises(ValidationError, match="VerifiedActor"):
        store.enqueue_obligation(
            obligation_id=OperationId("obl-no-actor"),
            obligation_kind="task_cleanup",
            target_id="t1",
            tx_id=TxId("tx-na"),
            actor=None,  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError, match="VerifiedActor"):
        store.reconcile_pending_sync(actor=None)  # type: ignore[arg-type]

    # CLI_DRAIN forbidden from enqueueing even task_cleanup or group_cancel.
    with pytest.raises(CapabilityDeniedError):
        store.enqueue_obligation(
            obligation_id=OperationId("obl-drain-gc"),
            obligation_kind="group_cancel",
            target_id="grp-1",
            tx_id=TxId("tx-dg"),
            draining_eligible=True,
            actor=_DRAIN_ACTOR,
        )
    with pytest.raises(CapabilityDeniedError):
        store.enqueue_obligation(
            obligation_id=OperationId("obl-drain-tc"),
            obligation_kind="task_cleanup",
            target_id="t1",
            tx_id=TxId("tx-dt"),
            draining_eligible=True,
            actor=_DRAIN_ACTOR,
        )

    # Even CLI cannot mark non-drain kinds as draining_eligible=True.
    with pytest.raises(ValidationError, match="draining_eligible"):
        store.enqueue_obligation(
            obligation_id=OperationId("obl-bad-drain"),
            obligation_kind="group_cancel",
            target_id="grp-1",
            tx_id=TxId("tx-bd"),
            draining_eligible=True,
            actor=_CLI_ACTOR,
        )

    gc_enq = store.enqueue_obligation(
        obligation_id=OperationId("obl-non-drain"),
        obligation_kind="group_cancel",
        target_id="grp-1",
        tx_id=TxId("tx-nd"),
        draining_eligible=False,
        created_at=_T0,
        actor=_CLI_ACTOR,
    )
    assert gc_enq.record is not None
    with pytest.raises(ValidationError, match="VerifiedActor"):
        store.commit_obligation_step(
            CommitObligationStepRequest(
                expected_key=gc_enq.record.key,
                tx_id=TxId("tx-no-act"),
                next_state="PENDING",
                next_phase="run",
                next_cursor={},
                next_due_at=_T1,
            ),
            actor=None,  # type: ignore[arg-type]
        )
    with pytest.raises(CapabilityDeniedError):
        store.commit_obligation_step(
            CommitObligationStepRequest(
                expected_key=gc_enq.record.key,
                tx_id=TxId("tx-drain-deny"),
                next_state="PENDING",
                next_phase="run",
                next_cursor={},
                next_due_at=_T1,
            ),
            actor=_DRAIN_ACTOR,
        )
    with pytest.raises(CapabilityDeniedError):
        store.commit_obligation_step(
            CommitObligationStepRequest(
                expected_key=gc_enq.record.key,
                tx_id=TxId("tx-runner-deny"),
                next_state="PENDING",
                next_phase="run",
                next_cursor={},
                next_due_at=_T1,
            ),
            actor=_RUNNER_ACTOR,
        )


def test_p1_8_retirement_archive_canonical_conflict_and_identical_retry(tmp_path: Path) -> None:
    layout, storage, _, store = _make_store(tmp_path)
    enq = store.enqueue_obligation(
        obligation_id=OperationId("obl-ret"),
        obligation_kind="task_cleanup",
        target_id="task-ret",
        tx_id=TxId("tx-ret-enq"),
        created_at=_T0,
        actor=_CLI_ACTOR,
    )
    assert enq.record is not None
    rec = enq.record

    retired_path = layout.obligation_retired_dir / "obl-ret.1.json"
    storage.ensure_directory(layout.obligation_retired_dir, mode=0o755)
    base_archive = {
        "schema_format": 7,
        "kind": "obligation_item",
        "obligation_id": "obl-ret",
        "obligation_kind": "task_cleanup",
        "target_id": "task-ret",
        "generation": 1,
        "state": "COMPLETED",
        "phase": "done",
        "cursor": {"done": True},
        "cursor_digest": canonical_json_digest({"done": True}),
        "progress_rev": 2,
        "retry_count": 0,
        "payload": {},
        "retirement_proof": {"receipt_id": "rcpt-expected"},
        "retired_at": "2026-12-21T10:01:00Z",
        "created_at": "2026-12-21T10:00:00Z",
        "tx_id": "tx-earlier-attempt",
    }
    storage.atomic_replace_json(retired_path, base_archive, max_bytes=16_384)

    # Conflicting retirement_proof raises ConflictError("retirement_archive_conflict") and clears pending-sync.json.
    with pytest.raises(ConflictError) as exc_info:
        store.commit_obligation_step(
            CommitObligationStepRequest(
                expected_key=rec.key,
                tx_id=TxId("tx-ret-conflict"),
                next_state="COMPLETED",
                next_phase="done",
                next_cursor={"done": True},
                next_due_at=_T1,
                retirement_proof={"receipt_id": "rcpt-DIFFERENT"},
                updated_at=_T1,
            ),
            actor=_CLI_ACTOR,
        )
    assert exc_info.value.code == "retirement_archive_conflict"
    assert (layout.obligation_outbox_dir / OBLIGATION_PENDING_SYNC_FILENAME).is_file()
    # Reconciling sees the winning terminal item Cell (R2-P1-3) and still refuses to overwrite a conflicting archive.
    with pytest.raises(ConflictError) as rec_exc:
        store.reconcile_pending_sync(actor=_CLI_ACTOR)
    assert rec_exc.value.code == "retirement_archive_conflict"

    # Replacing the archive with semantically identical content (different retired_at/tx_id) reconciles cleanly.
    matching_archive = {
        **base_archive,
        "retirement_proof": {"receipt_id": "rcpt-DIFFERENT"},
        "retired_at": "2026-12-21T10:09:00Z",
        "tx_id": "tx-other-retry",
    }
    storage.atomic_replace_json(retired_path, matching_archive, max_bytes=16_384)
    assert store.reconcile_pending_sync(actor=_CLI_ACTOR) is True
    assert not (layout.obligation_outbox_dir / OBLIGATION_PENDING_SYNC_FILENAME).exists()
    assert store.read_obligation_outbox().active_slot_count == 0


def test_p2_11_marker_kinds_exact_schema_and_immutable_locators(tmp_path: Path) -> None:
    layout, _, _, store = _make_store(tmp_path)

    for bad_payload in (
        {"machine_name": "gpu-01"},
        {"machine_name": "gpu-01", "generation": 3, "extra": "nope"},
    ):
        with pytest.raises(ValidationError):
            store.enqueue_obligation(
                obligation_id=OperationId("obl-bad-gather"),
                obligation_kind="gather_recovery",
                target_id="gpu-01",
                tx_id=TxId("tx-bg"),
                payload=bad_payload,
                actor=_CLI_ACTOR,
            )

    for bad_payload in (
        {"scope_key": "ready:standalone"},
        {"scope_key": "ready:standalone", "scope_incarnation": Incarnation("a" * 32).value, "extra": 1},
    ):
        with pytest.raises(ValidationError):
            store.enqueue_obligation(
                obligation_id=OperationId("obl-bad-proj"),
                obligation_kind="projection_repair",
                target_id="ready:standalone",
                tx_id=TxId("tx-bp"),
                payload=bad_payload,
                actor=_CLI_ACTOR,
            )

    gather_res = store.enqueue_obligation(
        obligation_id=OperationId("obl-gather"),
        obligation_kind="gather_recovery",
        target_id="gpu-01",
        tx_id=TxId("tx-g"),
        payload={"machine_name": "gpu-01", "generation": 3},
        created_at=_T0,
        actor=_CLI_ACTOR,
    )
    proj_res = store.enqueue_obligation(
        obligation_id=OperationId("obl-proj"),
        obligation_kind="projection_repair",
        target_id="ready:standalone",
        tx_id=TxId("tx-p"),
        payload={"scope_key": "ready:standalone", "scope_incarnation": Incarnation("a" * 32).value},
        created_at=_T0,
        actor=_CLI_ACTOR,
    )
    gc_res = store.enqueue_obligation(
        obligation_id=OperationId("obl-gc"),
        obligation_kind="closed_gc",
        target_id="full-audit",
        tx_id=TxId("tx-gc"),
        cursor={"stage": "blobs", "offset": 12},
        payload={"audit_epoch": 1},
        created_at=_T0,
        actor=_CLI_ACTOR,
    )
    assert gather_res.record is not None and proj_res.record is not None and gc_res.record is not None

    with pytest.raises(ValidationError) as g_exc:
        store.commit_obligation_step(
            CommitObligationStepRequest(
                expected_key=gather_res.record.key,
                tx_id=TxId("tx-g-mut"),
                next_state="PENDING",
                next_phase="retry",
                next_cursor={},
                next_due_at=_T1,
                payload_updates={"generation": 4},
            ),
            actor=_CLI_ACTOR,
        )
    assert g_exc.value.code == "immutable_marker_locator"

    with pytest.raises(ValidationError) as p_exc:
        store.commit_obligation_step(
            CommitObligationStepRequest(
                expected_key=proj_res.record.key,
                tx_id=TxId("tx-p-mut"),
                next_state="PENDING",
                next_phase="retry",
                next_cursor={},
                next_due_at=_T1,
                payload_updates={"scope_key": "ready:catalog"},
            ),
            actor=_CLI_ACTOR,
        )
    assert p_exc.value.code == "immutable_marker_locator"

    dup_res = store.enqueue_obligation(
        obligation_id=OperationId("obl-gc"),
        obligation_kind="closed_gc",
        target_id="full-audit",
        tx_id=TxId("tx-gc-dup"),
        cursor={"stage": "blobs", "offset": 12},
        payload={"audit_epoch": 1},
        created_at=_T0,
        actor=_CLI_ACTOR,
    )
    assert dup_res.status == "committed"
    assert store.read_obligation_outbox().active_slot_count == 3

    target_dup = store.enqueue_obligation(
        obligation_id=OperationId("obl-gc-2"),
        obligation_kind="closed_gc",
        target_id="full-audit",
        tx_id=TxId("tx-gc-2"),
        dedup_active_target=True,
        created_at=_T0,
        actor=_CLI_ACTOR,
    )
    assert target_dup.status == "conflict"

    layout.obligations_lock_file.unlink()
    fence = MutationFence(root=layout.shared_root, before_write=lambda: (_ for _ in ()).throw(MutationFenceError("no")))
    with pytest.raises(MutationFenceError):
        store.enqueue_obligation(
            obligation_id=OperationId("obl-fenced"),
            obligation_kind="closed_gc",
            target_id="fenced",
            tx_id=TxId("tx-fenced"),
            mutation_fence=fence,
            actor=_CLI_ACTOR,
        )
    assert not layout.obligations_lock_file.exists()
    assert not layout.obligation_item_dir(OperationId("obl-fenced")).exists()


def test_r2_p1_2_outbox_index_overflow_and_active_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    layout, storage, locks, store = _make_store(tmp_path)

    # Seed 40 real data pages (long target_ids force > 32 pages and > OBLIGATION_OUTBOX_HEAD_MAX_BYTES inline).
    real_enq = store.enqueue_obligation(
        obligation_id=OperationId("obl-real-0"),
        obligation_kind="task_cleanup",
        target_id="task-real-0",
        tx_id=TxId("tx-real-0"),
        draining_eligible=True,
        due_at=_T0,
        created_at=_T0,
        actor=_CLI_ACTOR,
    )
    assert real_enq.record is not None
    long_target = "t" * 200
    bulk_slots = [
        ObligationOutboxSlot(
            1,
            OperationId("obl-real-0"),
            "task_cleanup",
            "task-real-0",
            Generation(1),
            "PENDING",
            "2026-12-21T10:00:00Z",
            True,
            True,
        ),
        *(
            ObligationOutboxSlot(
                idx + 2,
                OperationId(f"obl-bulk-{idx:04d}"),
                "closed_gc",
                f"{long_target}-{idx:04d}",
                Generation(1),
                "PENDING",
                "2026-12-21T10:05:00Z",
                False,
                True,
            )
            for idx in range(1600)
        ),
    ]
    with store._with_write_locks(None):
        current_outbox = store._read_outbox_unlocked(ensure_durable=True)
        published = store._publish_outbox(
            current_outbox, bulk_slots, TxId("tx..bulk..index"), next_slot_position=len(bulk_slots) + 1
        )
        assert hasattr(published, "pages_index_ref")
    outbox = store.read_obligation_outbox()
    assert outbox.page_count > OBLIGATION_OUTBOX_INLINE_MAX_PAGES
    assert outbox.pages == ()
    assert outbox.pages_index_ref is not None
    head_path = layout.obligation_outbox_dir / f"v{outbox.rev.value:010d}.json"
    assert head_path.stat().st_size <= OBLIGATION_OUTBOX_HEAD_MAX_BYTES
    refs = store.read_obligation_outbox_page_refs(outbox, ensure_durable=True)
    assert len(refs) == outbox.page_count
    assert all(".." not in ref.ref for ref in refs)
    assert ".." not in outbox.pages_index_ref.ref

    with read_only_guard("overflow_reads"):
        sel = store.select_due_obligation(now_utc=_T1)
        assert sel.status == "selected" and sel.record is not None
        assert sel.record.obligation_id == OperationId("obl-real-0")
        tail = store.confirm_outbox_tail(now_utc=_T1)
        assert tail.more is True and tail.idle_blocking is True

    # Interrupted retirement on overflowed outbox recovers cleanly via fresh store.
    def _crash(*args, **kwargs):
        raise RuntimeError("crash before overflow outbox publish")

    monkeypatch.setattr(store, "_publish_outbox", _crash)
    with pytest.raises(RuntimeError, match="crash before overflow"):
        store.commit_obligation_step(
            CommitObligationStepRequest(
                expected_key=real_enq.record.key,
                tx_id=TxId("tx-retire-overflow"),
                next_state="COMPLETED",
                next_phase="done",
                next_cursor={"ok": True},
                next_due_at=_T1,
                retirement_proof={"receipt_id": "rcpt-ovf"},
                updated_at=_T1,
            ),
            actor=_CLI_ACTOR,
        )
    fresh = ObligationStore(layout, storage=storage, locks=locks)
    assert fresh.confirm_outbox_tail(now_utc=_T1).more is True
    assert fresh.reconcile_pending_sync(actor=_CLI_ACTOR) is True
    after = fresh.read_obligation_outbox()
    assert after.active_slot_count == 1600
    assert after.pages_index_ref is not None
    assert (layout.obligation_retired_dir / "obl-real-0.1.json").is_file()

    # Cap enforcement blocks NEW enqueue before writing pending-sync.json or item Cell, while allowing advance/retire.
    monkeypatch.setattr(obligations_mod, "MAX_ACTIVE_OBLIGATIONS", 1600)
    with pytest.raises(FailClosedError) as cap_exc:
        fresh.enqueue_obligation(
            obligation_id=OperationId("obl-over-cap"),
            obligation_kind="closed_gc",
            target_id="over-cap",
            tx_id=TxId("tx-over-cap"),
            actor=_CLI_ACTOR,
        )
    assert cap_exc.value.code == "obligation_outbox_full"
    assert not (layout.obligation_outbox_dir / OBLIGATION_PENDING_SYNC_FILENAME).exists()
    assert not layout.obligation_item_dir(OperationId("obl-over-cap")).exists()


def test_r2_p1_3_terminal_item_before_retirement_archive_prevents_poisoning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout, storage, locks, store = _make_store(tmp_path)
    pending_path = layout.obligation_outbox_dir / OBLIGATION_PENDING_SYNC_FILENAME
    retired_path = layout.obligation_retired_dir / "obl-poison.1.json"

    enq = store.enqueue_obligation(
        obligation_id=OperationId("obl-poison"),
        obligation_kind="task_cleanup",
        target_id="task-poison",
        tx_id=TxId("tx-p-enq"),
        due_at=_T0,
        created_at=_T0,
        actor=_CLI_ACTOR,
    )
    assert enq.record is not None
    rec1 = enq.record

    # (a) Crash after pending-sync.json, BEFORE terminal item CAS -> NO retirement archive poisoned!
    def _crash_item(*args, **kwargs):
        raise RuntimeError("crash before item publish")

    monkeypatch.setattr(store, "_publish_cell", _crash_item)
    with pytest.raises(RuntimeError, match="crash before item"):
        store.commit_obligation_step(
            CommitObligationStepRequest(
                expected_key=rec1.key,
                tx_id=TxId("tx-p-ret-abort"),
                next_state="COMPLETED",
                next_phase="done",
                next_cursor={"attempt": 1},
                next_due_at=_T1,
                retirement_proof={"receipt_id": "rcpt-aborted"},
                updated_at=_T1,
            ),
            actor=_CLI_ACTOR,
        )
    assert pending_path.is_file()
    assert not retired_path.exists()

    reopened = ObligationStore(layout, storage=storage, locks=locks)
    adv = reopened.commit_obligation_step(
        CommitObligationStepRequest(
            expected_key=rec1.key,
            tx_id=TxId("tx-p-adv"),
            next_state="PENDING",
            next_phase="step2",
            next_cursor={"attempt": 2},
            next_due_at=_T1,
            updated_at=_T1,
        ),
        actor=_CLI_ACTOR,
    )
    assert adv.status == "committed" and adv.record is not None
    assert adv.record.progress_rev == Revision(2)
    assert not pending_path.exists()
    assert not retired_path.exists()

    # (b) Crash after terminal item CAS, BEFORE _write_retirement_archive -> reconcile creates exact archive.
    def _crash_archive(*args, **kwargs):
        raise RuntimeError("crash before archive write")

    monkeypatch.setattr(reopened, "_write_retirement_archive", _crash_archive)
    with pytest.raises(RuntimeError, match="crash before archive"):
        reopened.commit_obligation_step(
            CommitObligationStepRequest(
                expected_key=adv.record.key,
                tx_id=TxId("tx-p-ret-final"),
                next_state="COMPLETED",
                next_phase="done",
                next_cursor={"attempt": 3},
                next_due_at=_T1,
                retirement_proof={"receipt_id": "rcpt-final"},
                updated_at=_T1,
            ),
            actor=_CLI_ACTOR,
        )
    assert pending_path.is_file()
    assert not retired_path.exists()

    recoverer = ObligationStore(layout, storage=storage, locks=locks)
    assert recoverer.reconcile_pending_sync(actor=_CLI_ACTOR) is True
    assert not pending_path.exists()
    assert retired_path.is_file()
    doc = storage.read_json_limited(retired_path, max_bytes=16_384, record_type="obligation_retired")
    assert doc["progress_rev"] == 3
    assert doc["retirement_proof"] == {"receipt_id": "rcpt-final"}
    assert recoverer.read_obligation_outbox().active_slot_count == 0


def test_r2_p1_4_pending_sync_drain_auth_blocks_non_drain_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout, storage, locks, store = _make_store(tmp_path)
    pending_path = layout.obligation_outbox_dir / OBLIGATION_PENDING_SYNC_FILENAME

    def _crash_outbox(*args, **kwargs):
        raise RuntimeError("crash before outbox")

    monkeypatch.setattr(store, "_publish_outbox", _crash_outbox)
    with pytest.raises(RuntimeError, match="crash before outbox"):
        store.enqueue_obligation(
            obligation_id=OperationId("obl-gc-pending"),
            obligation_kind="group_cancel",
            target_id="grp-secret",
            tx_id=TxId("tx-gc-pend"),
            due_at=_T0,
            created_at=_T0,
            actor=_CLI_ACTOR,
        )
    assert pending_path.is_file()
    pending_before = pending_path.read_bytes()
    outbox_rev_before = store.read_obligation_outbox().rev

    drain_store = ObligationStore(layout, storage=storage, locks=locks)
    empty_digest = Digest(canonical_json_digest({}))
    with pytest.raises(CapabilityDeniedError):
        drain_store.commit_obligation_step(
            CommitObligationStepRequest(
                expected_key=ObligationKey(
                    OperationId("obl-nonexistent"),
                    Generation(1),
                    "init",
                    expected_cursor_digest=empty_digest,
                    expected_progress_rev=Revision(1),
                ),
                tx_id=TxId("tx-drain-probe"),
                next_state="PENDING",
                next_phase="next",
                next_cursor={},
                next_due_at=_T1,
            ),
            actor=_DRAIN_ACTOR,
        )
    assert pending_path.read_bytes() == pending_before
    assert drain_store.read_obligation_outbox().rev == outbox_rev_before

    # Absent item pending-sync is also blocked for drain-only actors.
    storage.atomic_replace_json(
        pending_path,
        {
            "schema_format": 7,
            "obligation_id": "obl-ghost-auth",
            "tx_id": "tx-ghost-auth",
            "operation": "enqueue",
            "target_item_rev": 1,
            "target_state": "PENDING",
            "updated_at": "2026-12-21T10:00:00Z",
        },
        max_bytes=4096,
    )
    with pytest.raises(CapabilityDeniedError):
        drain_store.reconcile_pending_sync(actor=_DRAIN_ACTOR)
    assert pending_path.is_file()


def test_immutable_settlement_payload_keys_guard_group_cancel_and_worker_remove(tmp_path: Path) -> None:
    """Settlement-only guard blocks mutating/injecting immutable keys without breaking no-payload enqueues."""
    _, _, _, store = _make_store(tmp_path)

    gc_enq = store.enqueue_obligation(
        obligation_id=OperationId("obl-gc-imm"),
        obligation_kind="group_cancel",
        target_id="grp-1",
        tx_id=TxId("tx-gc-imm"),
        payload={
            "group_name": "grp-1",
            "obligation_id": "obl-gc-imm",
            "high_watermark": 1,
            "terminate_running": False,
        },
        due_at=_T0,
        created_at=_T0,
        actor=_CLI_ACTOR,
    )
    assert gc_enq.record is not None
    gc_rec = gc_enq.record

    for bad_update in (
        {"group_name": "grp-2"},
        {"obligation_id": "obl-gc-other"},
        {"high_watermark": 2},
        {"high_watermark": True},  # bool != int
        {"terminate_running": True},
        {"terminate_running": 0},  # int != bool
    ):
        with pytest.raises(ValidationError) as exc:
            store.commit_obligation_step(
                CommitObligationStepRequest(
                    expected_key=gc_rec.key,
                    tx_id=TxId("tx-gc-bad"),
                    next_state="PENDING",
                    next_phase=gc_rec.phase,
                    next_cursor=gc_rec.cursor,
                    next_due_at=_T1,
                    payload_updates=bad_update,
                    updated_at=_T1,
                ),
                actor=_CLI_ACTOR,
            )
        assert exc.value.code == "immutable_obligation_payload"

    # Non-immutable keys remain updatable (and exact same-value same-type immutable key is allowed).
    gc_ok = store.commit_obligation_step(
        CommitObligationStepRequest(
            expected_key=gc_rec.key,
            tx_id=TxId("tx-gc-ok"),
            next_state="PENDING",
            next_phase=gc_rec.phase,
            next_cursor=gc_rec.cursor,
            next_due_at=_T1,
            payload_updates={"high_watermark": 1, "note": "scanned"},
            updated_at=_T1,
        ),
        actor=_CLI_ACTOR,
    )
    assert gc_ok.status == "committed"
    assert gc_ok.record is not None
    assert gc_ok.record.payload["note"] == "scanned"
    assert gc_ok.record.payload["high_watermark"] == 1

    wr_enq = store.enqueue_obligation(
        obligation_id=OperationId("obl-wr-imm"),
        obligation_kind="worker_remove",
        target_id="grp-1:gpu-01",
        tx_id=TxId("tx-wr-imm"),
        payload={
            "group_name": "grp-1",
            "machine_name": "gpu-01",
            "removal_obligation_id": "obl-wr-imm",
            "expected_worker_state_epoch": 3,
            "terminate_running": False,
        },
        due_at=_T0,
        created_at=_T0,
        actor=_CLI_ACTOR,
    )
    assert wr_enq.record is not None
    wr_rec = wr_enq.record

    for bad_update in (
        {"group_name": "grp-2"},
        {"machine_name": "gpu-02"},
        {"removal_obligation_id": "obl-wr-other"},
        {"expected_worker_state_epoch": 4},
        {"terminate_running": 0},
    ):
        with pytest.raises(ValidationError) as exc:
            store.commit_obligation_step(
                CommitObligationStepRequest(
                    expected_key=wr_rec.key,
                    tx_id=TxId("tx-wr-bad"),
                    next_state="PENDING",
                    next_phase=wr_rec.phase,
                    next_cursor=wr_rec.cursor,
                    next_due_at=_T1,
                    payload_updates=bad_update,
                    updated_at=_T1,
                ),
                actor=_CLI_ACTOR,
            )
        assert exc.value.code == "immutable_obligation_payload"

    # Monotonic escalation terminate_running: False -> True is permitted on worker_remove,
    # while downgrading True -> False or non-bool coercion remains strictly rejected.
    wr_esc = store.commit_obligation_step(
        CommitObligationStepRequest(
            expected_key=wr_rec.key,
            tx_id=TxId("tx-wr-esc"),
            next_state="PENDING",
            next_phase=wr_rec.phase,
            next_cursor=wr_rec.cursor,
            next_due_at=_T1,
            payload_updates={"terminate_running": True},
            updated_at=_T1,
        ),
        actor=_CLI_ACTOR,
    )
    assert wr_esc.status == "committed" and wr_esc.record is not None
    wr_rec = wr_esc.record
    for bad_after_esc in ({"terminate_running": False}, {"terminate_running": 1}):
        with pytest.raises(ValidationError) as exc:
            store.commit_obligation_step(
                CommitObligationStepRequest(
                    expected_key=wr_rec.key,
                    tx_id=TxId("tx-wr-downgrade"),
                    next_state="PENDING",
                    next_phase=wr_rec.phase,
                    next_cursor=wr_rec.cursor,
                    next_due_at=_T1,
                    payload_updates=bad_after_esc,
                    updated_at=_T1,
                ),
                actor=_CLI_ACTOR,
            )
        assert exc.value.code == "immutable_obligation_payload"

    wr_ok = store.commit_obligation_step(
        CommitObligationStepRequest(
            expected_key=wr_rec.key,
            tx_id=TxId("tx-wr-ok"),
            next_state="PENDING",
            next_phase=wr_rec.phase,
            next_cursor=wr_rec.cursor,
            next_due_at=_T1,
            payload_updates={"note": "draining"},
            updated_at=_T1,
        ),
        actor=_CLI_ACTOR,
    )
    assert wr_ok.status == "committed"
    assert wr_ok.record is not None
    assert wr_ok.record.payload["note"] == "draining"

    # Generic no-payload enqueue still works, and injecting an absent immutable key is rejected.
    bare_enq = store.enqueue_obligation(
        obligation_id=OperationId("obl-gc-bare"),
        obligation_kind="group_cancel",
        target_id="grp-bare",
        tx_id=TxId("tx-gc-bare"),
        due_at=_T0,
        created_at=_T0,
        actor=_CLI_ACTOR,
    )
    assert bare_enq.record is not None
    with pytest.raises(ValidationError) as exc_inject:
        store.commit_obligation_step(
            CommitObligationStepRequest(
                expected_key=bare_enq.record.key,
                tx_id=TxId("tx-gc-inject"),
                next_state="PENDING",
                next_phase=bare_enq.record.phase,
                next_cursor=bare_enq.record.cursor,
                next_due_at=_T1,
                payload_updates={"terminate_running": False},
                updated_at=_T1,
            ),
            actor=_CLI_ACTOR,
        )
    assert exc_inject.value.code == "immutable_obligation_payload"
