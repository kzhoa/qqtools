import pytest

from qqtools.plugins.qexp.runtime.work_budget import (
    DEFAULT_OPERATION_HARD_LIMIT,
    DEFAULT_PROBE_SLICE_DEADLINE_MS,
    DEFAULT_RECORD_HARD_LIMIT,
    AdaptiveBatchSizer,
    InvocationLedger,
    SliceBudget,
    WorkBudgetPolicy,
    bounded_records,
    probe_work_budget_policy,
)


class _Clock:
    def __init__(self) -> None:
        self.now_ns = 0

    def __call__(self) -> int:
        return self.now_ns

    def advance(self, elapsed_ns: int) -> None:
        self.now_ns += elapsed_ns


class _FailOnExtraRead:
    def __init__(self, count: int) -> None:
        self.count = count
        self.reads = 0

    def __iter__(self):
        for value in range(self.count):
            self.reads += 1
            yield value


@pytest.mark.parametrize("history_size", [0, 1, 100, 1000, 10000])
@pytest.mark.parametrize("scenario", ["full", "idle_empty", "idle_ready"])
def test_slice_operation_count_is_independent_of_terminal_history(history_size: int, scenario: str) -> None:
    policy = WorkBudgetPolicy(record_hard_limit=64, operation_hard_limit=256)
    budget = SliceBudget(policy=policy)
    active_count = {"full": 0, "idle_empty": 0, "idle_ready": 1000}[scenario]
    project = {
        "terminal_task_count": history_size,
        "ready_candidates": range(active_count),
    }

    inspected = list(bounded_records(project["ready_candidates"], budget))

    expected = min(active_count, policy.record_hard_limit)
    assert len(inspected) == expected
    assert budget.records_used == expected
    assert budget.operations_used <= policy.operation_hard_limit
    assert project["terminal_task_count"] == history_size


def test_slice_budget_uses_monotonic_deadline_between_records() -> None:
    clock = _Clock()
    budget = SliceBudget(
        policy=WorkBudgetPolicy(soft_deadline_ms=10, initial_batch_size=1),
        clock_ns=clock,
    )
    inspected = []
    for record in bounded_records(range(10), budget):
        inspected.append(record)
        clock.advance(4_000_000)

    assert inspected == [0, 1, 2]
    assert budget.records_used == 3


def test_slice_budget_does_not_prefetch_after_hard_limit() -> None:
    records = _FailOnExtraRead(10)
    budget = SliceBudget(
        policy=WorkBudgetPolicy(
            record_hard_limit=4,
            operation_hard_limit=4,
            initial_batch_size=4,
        )
    )

    assert list(bounded_records(records, budget)) == [0, 1, 2, 3]
    assert records.reads == 4


def test_slice_budget_rejects_record_when_required_operations_do_not_fit() -> None:
    budget = SliceBudget(
        policy=WorkBudgetPolicy(
            record_hard_limit=4,
            operation_hard_limit=2,
            initial_batch_size=4,
        )
    )

    assert budget.can_start_record(operations=3) is False
    assert budget.records_used == 0
    assert budget.operations_used == 0


@pytest.mark.parametrize("operations", [0, -1, True])
def test_slice_budget_rejects_invalid_operation_requirements(operations: int) -> None:
    budget = SliceBudget()

    with pytest.raises(ValueError, match="positive integer"):
        budget.can_start_record(operations=operations)


def test_work_budget_rejects_boolean_limits() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        WorkBudgetPolicy(record_hard_limit=True)


def test_adaptive_batch_shrinks_on_delay_and_recovers_one_step_at_a_time() -> None:
    policy = WorkBudgetPolicy(
        record_hard_limit=8,
        soft_deadline_ms=8,
        initial_batch_size=8,
        growth_observations=2,
    )
    sizer = AdaptiveBatchSizer(policy)

    assert sizer.observe(20_000_000) == 1
    recovery = [sizer.observe(100_000) for _ in range(20)]
    assert recovery == sorted(recovery)
    assert recovery[-1] == policy.record_hard_limit
    assert sizer.batch_size <= policy.record_hard_limit


def test_failed_record_does_not_hide_hard_limit_or_cursor_progress() -> None:
    policy = WorkBudgetPolicy(record_hard_limit=4, operation_hard_limit=4)
    budget = SliceBudget(policy=policy)
    visited = []

    for record in bounded_records(range(10), budget):
        visited.append(record)
        try:
            if record == 1:
                raise OSError("injected read failure")
        except OSError:
            continue

    assert visited == [0, 1, 2, 3]
    assert budget.records_used == policy.record_hard_limit
    assert visited[-1] + 1 == 4


def test_invocation_ledger_reserves_commit_cost_before_semantic_admission() -> None:
    ledger = InvocationLedger(semantic_item_limit=1, operation_limit=8)

    reservation = ledger.reserve_operations(maximum_operations=6)

    assert reservation is not None
    assert ledger.operations_remaining == 2
    ledger.consume_semantic_item()
    reservation.commit(actual_operations=4)
    assert ledger.report() == {
        "semantic_items_consumed": 1,
        "operations_consumed": 4,
        "elapsed_ms": pytest.approx(0, abs=100),
        "semantic_items_remaining": 0,
        "operations_remaining": 4,
        "exhaustion_reason": "semantic_items",
        "deadline_overrun_ms": 0,
    }


def test_invocation_ledger_releases_unused_reservation_and_rejects_reuse() -> None:
    ledger = InvocationLedger(semantic_item_limit=2, operation_limit=3)
    reservation = ledger.reserve_operations(maximum_operations=3)

    assert reservation is not None
    assert ledger.reserve_operations(maximum_operations=1) is None
    reservation.release()
    assert ledger.operations_remaining == 3
    with pytest.raises(ValueError, match="no longer active"):
        reservation.release()


@pytest.mark.parametrize("value", [0, -1, True])
def test_invocation_ledger_rejects_invalid_reservation_counts(value: int) -> None:
    ledger = InvocationLedger(semantic_item_limit=1)

    with pytest.raises(ValueError, match="positive integer"):
        ledger.reserve_operations(maximum_operations=value)


def test_invocation_ledger_stops_new_work_after_deadline_and_reports_overrun() -> None:
    clock = _Clock()
    ledger = InvocationLedger(semantic_item_limit=2, operation_limit=8, deadline_ms=1, clock_ns=clock)
    reservation = ledger.reserve_operations(maximum_operations=2)
    assert reservation is not None
    ledger.consume_semantic_item()
    clock.advance(3_000_000)
    reservation.commit(actual_operations=2)

    assert ledger.reserve_operations(maximum_operations=1) is None
    report = ledger.report()
    assert report["exhaustion_reason"] == "deadline"
    assert report["deadline_overrun_ms"] == 2


def test_split_admission_keeps_hard_limit_and_finishes_after_deadline():
    clock = _Clock()
    ledger = InvocationLedger(semantic_item_limit=2, operation_limit=8, deadline_ms=1, clock_ns=clock)
    first = ledger.reserve_operations(maximum_operations=8)
    clock.advance(2_000_000)
    exit_cost = ledger.split_reservation(first, operations=2)
    assert ledger.operations_reserved == 8
    assert ledger.operations_remaining == 0
    assert ledger.reserve_operations(maximum_operations=1) is None
    ledger.consume_semantic_item()
    first.commit(actual_operations=5)
    exit_cost.commit(actual_operations=2)
    assert ledger.operations_reserved == 0
    assert ledger.operations_consumed == 7
    assert ledger.reserve_operations(maximum_operations=1) is None
    with pytest.raises(ValueError, match="no longer active"):
        ledger.split_reservation(first, operations=1)


@pytest.mark.parametrize("operations", [0, -1, True, 4, 5])
def test_split_admission_rejects_invalid_transfer_without_changing_budget(operations):
    ledger = InvocationLedger(semantic_item_limit=1, operation_limit=4)
    reservation = ledger.reserve_operations(maximum_operations=4)
    with pytest.raises(ValueError):
        ledger.split_reservation(reservation, operations=operations)
    assert reservation.operations == 4
    assert ledger.operations_reserved == 4
    other = InvocationLedger(semantic_item_limit=1)
    with pytest.raises(ValueError, match="another ledger"):
        other.split_reservation(reservation, operations=1)


def test_probe_work_budget_policy_tolerates_slow_shared_storage_within_hard_limits() -> None:
    policy = probe_work_budget_policy()
    assert policy.soft_deadline_ms == DEFAULT_PROBE_SLICE_DEADLINE_MS
    assert policy.soft_deadline_ms >= 500
    assert policy.record_hard_limit == DEFAULT_RECORD_HARD_LIMIT
    assert policy.operation_hard_limit == DEFAULT_OPERATION_HARD_LIMIT

    clock = _Clock()
    budget = SliceBudget(policy=policy, clock_ns=clock)
    clock.advance(333_000_000)
    assert budget.can_start_operation() is True
    clock.advance(167_000_000)
    assert budget.can_start_operation() is False
