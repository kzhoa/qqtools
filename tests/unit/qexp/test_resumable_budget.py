"""A service turn settles its reservation even on failed or partial work."""

import pytest

from qqtools.plugins.qexp.runtime.work_budget import InvocationLedger, SliceBudget, WorkBudgetPolicy


def test_admitted_cost_on_failure_and_explicit_transfer():
    ledger = InvocationLedger(2, operation_limit=7, clock_ns=lambda: 0)
    with pytest.raises(OSError):
        with ledger.admitted(maximum_operations=6, charge=lambda: 3) as slot:
            assert slot and ledger.operations_remaining == 1
            ledger.consume_semantic_item()
            raise OSError("read")
    assert ledger.operations_consumed == 3 and ledger.operations_reserved == 0
    with ledger.admitted(maximum_operations=4, charge=lambda: 1) as slot:
        child = ledger.split_reservation(slot, operations=2)
    assert ledger.operations_reserved == 2 and ledger.operations_consumed == 4
    child.commit(actual_operations=2)
    with ledger.admitted(maximum_operations=2, charge=lambda: pytest.fail("denied")) as slot:
        assert slot is None
    with ledger.admitted(maximum_operations=1, charge=lambda: pytest.fail("released")) as slot:
        slot.release()
    assert ledger.operations_remaining == 1


def test_expired_slice_stops_at_resumable_boundary_and_keeps_hard_cap():
    now = 0
    budget = SliceBudget(policy=WorkBudgetPolicy(operation_hard_limit=3), clock_ns=lambda: now)
    with budget.resumable():
        now = 99_000_000
        assert budget.at_checkpoint_limit and budget.can_start_record()
        budget.consume_record()
        assert not budget.can_start_record()
        assert budget.can_start_operation(operations=2)
        budget.consume_operation(operations=2)
        assert not budget.can_start_operation()
        with pytest.raises(RuntimeError):
            budget.consume_operation()
        with pytest.raises(RuntimeError):
            with budget.resumable():
                pytest.fail("nested grant")
    assert not budget.at_checkpoint_limit and budget.operations_used == 3


def test_expiry_does_not_reopen_a_used_ledger():
    now = 0
    ledger = InvocationLedger(2, operation_limit=2, clock_ns=lambda: now)
    now = 100_000_000
    assert not ledger.can_admit()
    with ledger.admitted(maximum_operations=2, charge=lambda: 1, allow_first_overrun=True) as grant:
        assert grant
        ledger.consume_semantic_item()
    assert not ledger.can_admit(allow_first_overrun=True)
