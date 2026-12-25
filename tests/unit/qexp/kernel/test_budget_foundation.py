"""Unit tests for W1-A N05/D01 foundation: BudgetReservation context, sub_budget, and AuditReport."""

from __future__ import annotations

import pytest

from qqtools.plugins.qexp import kernel
from qqtools.plugins.qexp.kernel.budget import BudgetReservation, ExhaustionReason, WorkBudget, WorkBudgetPolicy
from qqtools.plugins.qexp.kernel.errors import InvariantViolationError, ValidationError
from qqtools.plugins.qexp.projections import coverage as cov
from qqtools.plugins.qexp.projections.runner.contracts import AuditFinding, AuditReport


def _make_budget(
    *,
    items_limit: int = 8,
    operations_limit: int = 16,
    bytes_limit: int = 1024,
    soft_deadline_ms: int = 100,
    clock_ns: list[int] | None = None,
) -> tuple[WorkBudget, list[int]]:
    now = [0] if clock_ns is None else clock_ns
    policy = WorkBudgetPolicy(
        items_limit=items_limit,
        operations_limit=operations_limit,
        bytes_limit=bytes_limit,
        soft_deadline_ms=soft_deadline_ms,
        minimum_batch_size=1,
        initial_batch_size=1,
    )
    return WorkBudget(policy, clock_ns=lambda: now[0]), now


def _verified_envelope() -> cov.CoverageEnvelope:
    return cov.CoverageEnvelope(
        cov.CoverageState.VERIFIED,
        kernel.ProofVerdict.VERIFIED,
        None,
        (),
        0,
        0,
        False,
    )


def _partial_envelope() -> cov.CoverageEnvelope:
    return cov.CoverageEnvelope(
        cov.CoverageState.PARTIAL,
        kernel.ProofVerdict.INCOMPLETE,
        kernel.ReasonRef("projection", "index_not_ready"),
        (),
        0,
        0,
        False,
    )


# ---------------------------------------------------------------------------
# BudgetReservation context manager
# ---------------------------------------------------------------------------


def test_reservation_context_releases_on_exception_and_uncommitted_exit() -> None:
    budget, _ = _make_budget(operations_limit=6, bytes_limit=200)

    res = budget.reserve(max_operations=4, max_bytes=120)
    assert isinstance(res, BudgetReservation)
    with pytest.raises(RuntimeError, match="boom"):
        with res as token:
            assert token is res
            assert token.active is True
            assert budget.snapshot().operations_reserved == 4
            raise RuntimeError("boom")
    assert res.active is False
    snap = budget.snapshot()
    assert snap.operations_reserved == 0
    assert snap.operations_consumed == 0
    assert snap.bytes_reserved == 0
    assert snap.bytes_consumed == 0

    # Normal exit without commit also releases
    res2 = budget.reserve(max_operations=3, max_bytes=50)
    assert res2 is not None
    with res2:
        assert budget.snapshot().operations_reserved == 3
    assert res2.active is False
    assert budget.snapshot().operations_reserved == 0
    assert budget.snapshot().operations_consumed == 0

    # Committed reservation is not released on exit
    res3 = budget.reserve(max_operations=3, max_bytes=50)
    assert res3 is not None
    with res3:
        res3.commit(actual_operations=2, actual_bytes=30)
        assert res3.active is False
    snap3 = budget.snapshot()
    assert snap3.operations_consumed == 2
    assert snap3.operations_reserved == 0
    assert snap3.bytes_consumed == 30
    assert snap3.bytes_reserved == 0


# ---------------------------------------------------------------------------
# WorkBudget.sub_budget() bounded delegation
# ---------------------------------------------------------------------------


def test_sub_budget_is_genuine_work_budget_and_caps_to_parent() -> None:
    parent, _ = _make_budget(items_limit=4, operations_limit=10, bytes_limit=500, soft_deadline_ms=50)
    child = parent.sub_budget(items_limit=99, operations_limit=99, bytes_limit=9999, soft_deadline_ms=999)

    assert type(child) is WorkBudget
    assert child.policy.items_limit == 4
    assert child.policy.operations_limit == 10
    assert child.policy.bytes_limit == 500
    assert child.policy.soft_deadline_ms == 50

    with pytest.raises(ValidationError):
        parent.sub_budget(operations_limit=0)
    with pytest.raises(ValidationError):
        parent.sub_budget(bytes_limit=True)  # type: ignore[arg-type]


def test_sub_budget_enforces_own_and_parent_limits() -> None:
    parent, _ = _make_budget(items_limit=5, operations_limit=10, bytes_limit=400, soft_deadline_ms=100)
    # Parent already uses 6 ops and 250 bytes
    r_parent = parent.reserve(max_operations=6, max_bytes=250)
    assert r_parent is not None
    parent.commit(r_parent, actual_operations=6, actual_bytes=250)

    # Child asks for 8 ops / 300 bytes, but parent only has 4 ops / 150 bytes left
    child = parent.sub_budget(items_limit=2, operations_limit=8, bytes_limit=300)
    assert child.can_admit(max_operations=5, max_bytes=10) is False
    assert child._state.exhaustion_reason is None
    assert child.can_admit(max_operations=4, max_bytes=150) is True

    # Over-request on child fails and records parent exhaustion reason
    assert child.reserve(max_operations=5, max_bytes=10) is None
    assert child.snapshot().exhaustion_reason is ExhaustionReason.OPERATIONS

    # Valid reservation on child consumes parent capacity
    child2 = parent.sub_budget(items_limit=2, operations_limit=3, bytes_limit=100)
    r_child = child2.reserve(max_operations=2, max_bytes=80)
    assert r_child is not None
    assert parent.snapshot().operations_reserved == 2
    assert parent.snapshot().bytes_reserved == 80
    child2.commit(r_child, actual_operations=1, actual_bytes=50)
    assert parent.snapshot().operations_consumed == 7
    assert parent.snapshot().operations_reserved == 0
    assert parent.snapshot().bytes_consumed == 300
    assert parent.snapshot().bytes_reserved == 0

    # Child hits its own items_limit (2) while parent still has items left (5)
    child2.consume_item()
    child2.consume_item()
    assert parent.snapshot().items_consumed == 2
    with pytest.raises(InvariantViolationError, match="items_limit"):
        child2.consume_item()
    assert child2.snapshot().exhaustion_reason is ExhaustionReason.ITEMS
    assert parent.snapshot().items_consumed == 2


def test_sub_budget_split_context_release_and_cross_budget_isolation() -> None:
    parent, _ = _make_budget(operations_limit=10, bytes_limit=500)
    child = parent.sub_budget(operations_limit=6, bytes_limit=300)
    grandchild = child.sub_budget(operations_limit=5, bytes_limit=250)

    r_gc = grandchild.reserve(max_operations=4, max_bytes=200)
    assert r_gc is not None
    assert child.snapshot().operations_reserved == 4
    assert parent.snapshot().operations_reserved == 4

    # Cross-budget use is strictly rejected
    with pytest.raises(InvariantViolationError) as exc_info:
        parent.commit(r_gc, actual_operations=1)
    assert exc_info.value.code == "foreign_reservation"
    with pytest.raises(InvariantViolationError) as exc_info:
        child.release(r_gc)
    assert exc_info.value.code == "foreign_reservation"

    # Splitting on grandchild splits paired reservations up the chain
    assert len(grandchild._live_reservations) == 1
    assert len(child._live_reservations) == 1
    assert len(parent._live_reservations) == 1
    assert len(grandchild._parent_reservations) == 1
    assert len(child._parent_reservations) == 1
    assert len(parent._parent_reservations) == 0

    r_part = grandchild.split(r_gc, operations=1, bytes_amount=50)
    assert len(grandchild._live_reservations) == 2
    assert len(child._live_reservations) == 2
    assert len(parent._live_reservations) == 2
    assert len(grandchild._parent_reservations) == 2
    assert len(child._parent_reservations) == 2
    assert len(parent._parent_reservations) == 0
    assert r_gc.operations == 3 and r_gc.bytes == 150
    assert r_part.operations == 1 and r_part.bytes == 50
    assert parent.snapshot().operations_reserved == 4
    assert parent.snapshot().bytes_reserved == 200

    grandchild.commit(r_part, actual_operations=1, actual_bytes=40)
    assert len(grandchild._live_reservations) == 1
    assert len(child._live_reservations) == 1
    assert len(parent._live_reservations) == 1
    assert len(grandchild._parent_reservations) == 1
    assert len(child._parent_reservations) == 1
    assert len(parent._parent_reservations) == 0
    assert parent.snapshot().operations_consumed == 1
    assert parent.snapshot().operations_reserved == 3
    assert parent.snapshot().bytes_consumed == 40
    assert parent.snapshot().bytes_reserved == 150

    # Exception inside context releases grandchild, child, AND parent
    with pytest.raises(ValueError, match="abort"):
        with r_gc:
            raise ValueError("abort")
    for b in (grandchild, child, parent):
        snap = b.snapshot()
        assert snap.operations_reserved == 0
        assert snap.bytes_reserved == 0
        assert snap.operations_consumed == 1
        assert snap.bytes_consumed == 40
        assert len(b._live_reservations) == 0
        assert len(b._parent_reservations) == 0


def test_exception_after_split_nested_contexts_release_both_tokens() -> None:
    parent, _ = _make_budget(operations_limit=10, bytes_limit=400)
    child = parent.sub_budget(operations_limit=6, bytes_limit=300)
    r_main = child.reserve(max_operations=4, max_bytes=200)
    assert r_main is not None
    with pytest.raises(RuntimeError, match="nested"):
        with r_main:
            r_split = child.split(r_main, operations=1, bytes_amount=50)
            with r_split:
                assert len(child._live_reservations) == 2
                assert len(child._parent_reservations) == 2
                raise RuntimeError("nested")
    for b in (child, parent):
        snap = b.snapshot()
        assert snap.operations_reserved == 0
        assert snap.bytes_reserved == 0
        assert snap.operations_consumed == 0
        assert snap.bytes_consumed == 0
        assert len(b._live_reservations) == 0
        assert len(b._parent_reservations) == 0


def test_clock_failure_during_settlement_preserves_consistency_and_retry() -> None:
    fail_clock = [False]
    clock_calls = [0]
    now = [0]

    def clock_ns() -> int:
        clock_calls[0] += 1
        if fail_clock[0]:
            raise RuntimeError("clock unavailable")
        return now[0]

    policy = WorkBudgetPolicy(
        items_limit=8,
        operations_limit=10,
        bytes_limit=500,
        soft_deadline_ms=100,
        minimum_batch_size=1,
        initial_batch_size=1,
    )
    parent = WorkBudget(policy, clock_ns=clock_ns)
    child = parent.sub_budget(operations_limit=8, bytes_limit=400)
    grandchild = child.sub_budget(operations_limit=6, bytes_limit=300)

    r_gc = grandchild.reserve(max_operations=4, max_bytes=200)
    assert r_gc is not None

    # Clock failure on commit leaves all ledgers and mappings intact
    fail_clock[0] = True
    clock_calls[0] = 0
    with pytest.raises(RuntimeError, match="clock unavailable"):
        grandchild.commit(r_gc, actual_operations=1, actual_bytes=40)
    assert clock_calls[0] == 1
    for b in (grandchild, child, parent):
        assert b._state.operations_reserved == 4
        assert b._state.operations_consumed == 0
        assert len(b._live_reservations) == 1
    assert len(grandchild._parent_reservations) == 1
    assert len(child._parent_reservations) == 1

    # Clock failure on release also leaves all ledgers and mappings intact
    clock_calls[0] = 0
    with pytest.raises(RuntimeError, match="clock unavailable"):
        grandchild.release(r_gc)
    assert clock_calls[0] == 1
    for b in (grandchild, child, parent):
        assert b._state.operations_reserved == 4
        assert len(b._live_reservations) == 1
    assert len(grandchild._parent_reservations) == 1
    assert len(child._parent_reservations) == 1

    # Clock failure on charge_unreserved leaves all ledgers unchanged
    clock_calls[0] = 0
    with pytest.raises(RuntimeError, match="clock unavailable"):
        grandchild.charge_unreserved(operations=1, bytes_amount=10)
    assert clock_calls[0] == 1
    for b in (grandchild, child, parent):
        assert b._state.operations_consumed == 0
        assert b._state.bytes_consumed == 0

    # Once clock recovers, each settlement across the 3-level chain reads the clock exactly once
    fail_clock[0] = False
    clock_calls[0] = 0
    grandchild.commit(r_gc, actual_operations=1, actual_bytes=40)
    assert clock_calls[0] == 1
    for b in (grandchild, child, parent):
        snap = b.snapshot()
        assert snap.operations_consumed == 1
        assert snap.operations_reserved == 0
        assert snap.bytes_consumed == 40
        assert snap.bytes_reserved == 0
        assert len(b._live_reservations) == 0
        assert len(b._parent_reservations) == 0

    r_rel = grandchild.reserve(max_operations=1, max_bytes=10)
    assert r_rel is not None
    clock_calls[0] = 0
    grandchild.release(r_rel)
    assert clock_calls[0] == 1

    clock_calls[0] = 0
    grandchild.charge_unreserved(operations=1, bytes_amount=10)
    assert clock_calls[0] == 1


def test_reservation_exit_preserves_original_exception_when_cleanup_fails() -> None:
    fail_clock = [False]

    def clock_ns() -> int:
        if fail_clock[0]:
            raise RuntimeError("clock broke during unwind")
        return 0

    policy = WorkBudgetPolicy(
        items_limit=4,
        operations_limit=6,
        bytes_limit=200,
        soft_deadline_ms=100,
        minimum_batch_size=1,
        initial_batch_size=1,
    )
    parent = WorkBudget(policy, clock_ns=clock_ns)
    child = parent.sub_budget(operations_limit=4, bytes_limit=150)

    r1 = child.reserve(max_operations=2, max_bytes=50)
    assert r1 is not None
    with pytest.raises(ValueError, match="primary failure") as exc_info:
        with r1:
            fail_clock[0] = True
            raise ValueError("primary failure")
    assert any("BudgetReservation.release() failed" in n for n in (exc_info.value.__notes__ or []))
    assert r1.active is True
    assert len(child._parent_reservations) == 1

    # When no block exception occurred, cleanup failure propagates normally
    with pytest.raises(RuntimeError, match="clock broke during unwind"):
        with r1:
            pass

    # Recovery release cleans up cleanly
    fail_clock[0] = False
    r1.release()
    assert r1.active is False
    assert parent.snapshot().operations_reserved == 0
    assert child.snapshot().operations_reserved == 0


def test_sub_budget_exhausted_ancestors_all_dimensions_and_first_overrun() -> None:
    # ITEMS exhausted on parent
    p_items, _ = _make_budget(items_limit=1, operations_limit=10, bytes_limit=100)
    p_items.consume_item()
    c_items = p_items.sub_budget(items_limit=1, operations_limit=10, bytes_limit=100)
    assert c_items.reserve(max_operations=1) is None
    assert c_items.snapshot().exhaustion_reason is ExhaustionReason.ITEMS

    # OPERATIONS exhausted on parent
    p_ops, _ = _make_budget(items_limit=5, operations_limit=1, bytes_limit=100)
    p_ops.charge_unreserved(operations=1)
    c_ops = p_ops.sub_budget(items_limit=5, operations_limit=1, bytes_limit=100)
    assert c_ops.reserve(max_operations=1) is None
    assert c_ops.snapshot().exhaustion_reason is ExhaustionReason.OPERATIONS

    # BYTES exhausted on parent (non-zero byte request denied, zero-byte request allowed)
    p_bts, _ = _make_budget(items_limit=5, operations_limit=10, bytes_limit=10)
    p_bts.charge_unreserved(bytes_amount=10)
    c_bts = p_bts.sub_budget(items_limit=5, operations_limit=10, bytes_limit=10)
    assert c_bts.reserve(max_operations=1, max_bytes=1) is None
    assert c_bts.snapshot().exhaustion_reason is ExhaustionReason.BYTES
    r_zero = c_bts.reserve(max_operations=1, max_bytes=0)
    assert r_zero is not None
    r_zero.release()

    # DEADLINE + _first_overrun_used cannot be reset via siblings or deeper children
    now = [-1]
    policy = WorkBudgetPolicy(
        items_limit=4,
        operations_limit=10,
        bytes_limit=100,
        soft_deadline_ms=50,
        minimum_batch_size=1,
        initial_batch_size=1,
    )
    root = WorkBudget(policy, clock_ns=lambda: 0 if now[0] == -1 else now[0])
    now[0] = 80_000_000
    child_a = root.sub_budget(operations_limit=5)
    child_b = root.sub_budget(operations_limit=5)
    grandchild_a = child_a.sub_budget(operations_limit=3)
    assert child_a.can_admit(max_operations=1, allow_first_overrun=True) is True
    r_over = grandchild_a.reserve(max_operations=1, allow_first_overrun=True)
    assert r_over is not None
    r_over.release()
    # Neither grandchild, nor sibling, nor root can reuse first overrun
    assert grandchild_a.reserve(max_operations=1, allow_first_overrun=True) is None
    assert child_b.reserve(max_operations=1, allow_first_overrun=True) is None
    assert root.reserve(max_operations=1, allow_first_overrun=True) is None
    assert child_b.snapshot().exhaustion_reason is ExhaustionReason.DEADLINE


def test_sub_budget_deadline_and_charge_unreserved_propagate() -> None:
    parent, now = _make_budget(operations_limit=6, bytes_limit=200, soft_deadline_ms=50)
    child = parent.sub_budget(operations_limit=6, bytes_limit=200, soft_deadline_ms=50)

    # charge_unreserved updates parent and rejects overflow against parent
    parent.charge_unreserved(operations=4, bytes_amount=150)
    with pytest.raises(InvariantViolationError, match="operations_limit"):
        child.charge_unreserved(operations=3, bytes_amount=10)
    assert child.snapshot().exhaustion_reason is ExhaustionReason.OPERATIONS

    child.charge_unreserved(operations=1, bytes_amount=20)
    assert parent.snapshot().operations_consumed == 5
    assert parent.snapshot().bytes_consumed == 170

    # Deadline expiry on parent blocks child admission on a fresh child ledger
    parent_dl, now = _make_budget(operations_limit=6, bytes_limit=200, soft_deadline_ms=50)
    child_dl = parent_dl.sub_budget(operations_limit=6, bytes_limit=200, soft_deadline_ms=50)
    now[0] = 60_000_000
    assert child_dl.can_admit(max_operations=1) is False
    assert child_dl.reserve(max_operations=1) is None
    assert child_dl.snapshot().exhaustion_reason is ExhaustionReason.DEADLINE
    assert child_dl.snapshot().deadline_overrun_ms == 10


# ---------------------------------------------------------------------------
# AuditReport extended contract (D01)
# ---------------------------------------------------------------------------


def test_audit_report_backwards_compatible_and_extended_fields() -> None:
    pid = kernel.ProjectId("proj-test")
    cov_ok = _verified_envelope()
    cov_part = _partial_envelope()
    budget, _ = _make_budget()
    bstate = budget.snapshot()

    # Existing minimal construction still works unchanged
    minimal = AuditReport(project_id=pid, healthy=True, coverage=cov_ok)
    assert minimal.audit_id is None
    assert minimal.current_phase is None
    assert minimal.blocked_count == 0
    assert minimal.findings_omitted == 0
    assert minimal.budget_state is None
    assert minimal.next_due_at is None
    assert minimal.outcome is None

    # Full D01-ready partial report
    partial = AuditReport(
        project_id=pid,
        healthy=False,
        coverage=cov_part,
        findings=(AuditFinding("tasks", "warning", "slow_scan", "Paused at budget limit."),),
        phases_completed=("format_identity",),
        incomplete=True,
        next_cursor="opaque-cursor",
        audit_id="audit-0123456789abcdef",
        current_phase="tasks",
        blocked_count=0,
        findings_omitted=3,
        budget_state=bstate,
        next_due_at="2026-12-24T12:30:00Z",
        outcome="partial",
    )
    assert partial.outcome == "partial"
    assert partial.current_phase == "tasks"
    assert partial.findings_omitted == 3
    assert partial.budget_state == bstate

    # Completed unhealthy -> blocked is allowed (including blocked_count=0)
    unhealthy_zero = AuditReport(
        project_id=pid,
        healthy=False,
        coverage=cov_ok,
        incomplete=False,
        blocked_count=0,
        outcome="blocked",
    )
    assert unhealthy_zero.outcome == "blocked"
    unhealthy_done = AuditReport(
        project_id=pid,
        healthy=False,
        coverage=cov_ok,
        incomplete=False,
        blocked_count=2,
        outcome="blocked",
    )
    assert unhealthy_done.outcome == "blocked"

    # Confirmed blocker mid-scan -> blocked with incomplete=True is allowed
    mid_blocked = AuditReport(
        project_id=pid,
        healthy=False,
        coverage=cov_part,
        incomplete=True,
        blocked_count=1,
        outcome="blocked",
    )
    assert mid_blocked.outcome == "blocked"


def test_audit_report_validation_rejects_invalid_fields() -> None:
    pid = kernel.ProjectId("proj-test")
    cov_ok = _verified_envelope()
    cov_part = _partial_envelope()

    with pytest.raises(ValidationError):
        AuditReport(project_id=pid, healthy=True, coverage=cov_ok, outcome="done")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        AuditReport(project_id=pid, healthy=True, coverage=cov_ok, incomplete=True, outcome="completed")
    with pytest.raises(ValidationError):
        AuditReport(project_id=pid, healthy=False, coverage=cov_ok, incomplete=False, outcome="completed")
    with pytest.raises(ValidationError):
        AuditReport(project_id=pid, healthy=True, coverage=cov_ok, blocked_count=1, outcome="completed")
    with pytest.raises(ValidationError):
        AuditReport(project_id=pid, healthy=False, coverage=cov_part, incomplete=False, outcome="partial")
    with pytest.raises(ValidationError):
        AuditReport(
            project_id=pid, healthy=False, coverage=cov_part, incomplete=True, blocked_count=1, outcome="partial"
        )
    with pytest.raises(ValidationError):
        AuditReport(project_id=pid, healthy=True, coverage=cov_ok, outcome="blocked")
    with pytest.raises(ValidationError):
        AuditReport(project_id=pid, healthy=True, coverage=cov_ok, blocked_count=-1)
    with pytest.raises(ValidationError):
        AuditReport(project_id=pid, healthy=True, coverage=cov_ok, findings_omitted=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        AuditReport(project_id=pid, healthy=True, coverage=cov_ok, audit_id="")
    with pytest.raises(ValidationError):
        AuditReport(project_id=pid, healthy=True, coverage=cov_ok, current_phase="bad phase!")
    with pytest.raises(ValidationError):
        AuditReport(project_id=pid, healthy=True, coverage=cov_ok, next_due_at="not-a-timestamp")
    with pytest.raises(ValidationError):
        AuditReport(project_id=pid, healthy=True, coverage=cov_ok, budget_state="bad")  # type: ignore[arg-type]
