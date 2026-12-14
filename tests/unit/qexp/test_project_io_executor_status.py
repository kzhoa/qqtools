"""Unit tests for pure Executor status projection and handler-free OperationPolicy."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from qqtools.plugins.qexp.agent.project_io.execution import (
    ExecutorStatusFacts,
    RequestStatusFacts,
    project_executor_status,
    timestamp_seconds,
    unknown_executor_status,
)
from qqtools.plugins.qexp.agent.project_io.protocol import (
    PROJECT_IO_CAPACITY,
    PROJECT_IO_OPERATIONS,
    PROJECT_IO_OVERDUE_SECONDS,
    PROJECT_IO_PROTOCOL_VERSION,
    PROJECT_IO_SUPPORTED_HANG_LIMIT,
)
from qqtools.plugins.qexp.agent.project_io.protocol.operation_policy import (
    OPERATION_POLICIES,
    OUTCOME_UNKNOWN_ON_WORKER_EXIT,
    RETRYABLE_ON_WORKER_EXIT,
    OperationPolicy,
)

_PROJECT_ROOT = Path(__file__).parents[3]
_PROJECT_IO_DIR = _PROJECT_ROOT / "src/qqtools/plugins/qexp/agent/project_io"
_EPOCH = "e" * 32
_BASE_TS = "2026-09-28T00:00:00Z"
_BASE_SECONDS = timestamp_seconds(_BASE_TS)


def _request_facts(
    index: int = 0,
    *,
    project_id: str | None = None,
    operation_kind: str = "validate_binding",
    request_executor_epoch: str = _EPOCH,
    prepared_at: str = _BASE_TS,
    has_result: bool = False,
    process_identity_state: str | None = None,
    process_state: str | None = None,
    idle_guard_observed_at: float | None = None,
) -> RequestStatusFacts:
    return RequestStatusFacts(
        request_id=f"{index:032x}",
        project_id=project_id or f"project-{index}",
        operation_kind=operation_kind,
        request_executor_epoch=request_executor_epoch,
        prepared_at=prepared_at,
        has_result=has_result,
        process_identity_state=process_identity_state,  # type: ignore[arg-type]
        process_state=process_state,
        idle_guard_observed_at=idle_guard_observed_at,
    )


def test_status_projection_module_has_zero_os_fs_clock_or_pool_imports() -> None:
    status_path = _PROJECT_IO_DIR / "execution/status.py"
    tree = ast.parse(status_path.read_text(encoding="utf-8"), filename=str(status_path))
    forbidden_roots = {
        "os",
        "time",
        "pathlib",
        "socket",
        "subprocess",
        "shutil",
        "fcntl",
        "signal",
        "pool",
        "transport",
        "executor",
        "operations",
        "handlers",
    }
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in forbidden_roots:
                    imported.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            parts = [part for part in module.split(".") if part]
            if any(part in forbidden_roots for part in parts):
                imported.append(module)
    assert imported == []


def test_unknown_status_when_epoch_is_none() -> None:
    facts = ExecutorStatusFacts(
        executor_epoch=None,
        epoch_active=False,
        now=_BASE_SECONDS,
        requests=(_request_facts(0),),
        free_slot_count=4,
    )
    assert project_executor_status(facts) == unknown_executor_status()


@pytest.mark.parametrize("request_count", [1, 2])
def test_status_marks_only_overdue_prepared_requests_as_degraded(request_count: int) -> None:
    requests = tuple(_request_facts(index) for index in range(request_count))
    facts = ExecutorStatusFacts(
        executor_epoch=_EPOCH,
        epoch_active=True,
        now=_BASE_SECONDS + PROJECT_IO_OVERDUE_SECONDS + 1.0,
        requests=requests,
        free_slot_count=PROJECT_IO_CAPACITY - request_count,
    )

    status = project_executor_status(facts)

    assert status["protocol_version"] == PROJECT_IO_PROTOCOL_VERSION
    assert status["executor_epoch"] == _EPOCH
    assert status["capacity"] == PROJECT_IO_CAPACITY
    assert status["supported_hang_limit"] == PROJECT_IO_SUPPORTED_HANG_LIMIT
    assert status["envelope"] == "degraded"
    assert status["active_worker_count"] == 0
    assert status["overdue_worker_count"] == request_count
    assert status["oldest_overdue_at"] == _BASE_TS
    assert status["blocking_project_ids"] == [f"project-{index}" for index in range(request_count)]
    assert status["free_slot_count"] == PROJECT_IO_CAPACITY - request_count


def test_status_keeps_request_healthy_at_exact_overdue_threshold() -> None:
    facts = ExecutorStatusFacts(
        executor_epoch=_EPOCH,
        epoch_active=True,
        now=_BASE_SECONDS + PROJECT_IO_OVERDUE_SECONDS,
        requests=(_request_facts(0),),
        free_slot_count=PROJECT_IO_CAPACITY - 1,
    )

    status = project_executor_status(facts)

    assert status["envelope"] == "healthy"
    assert status["overdue_worker_count"] == 0
    assert status["oldest_overdue_at"] is None
    assert status["blocking_project_ids"] == []


def test_status_marks_exceeded_above_supported_hang_limit() -> None:
    overdue_count = PROJECT_IO_SUPPORTED_HANG_LIMIT + 1
    requests = tuple(
        _request_facts(
            index,
            prepared_at=f"2026-09-28T00:00:0{2 - index}Z",
        )
        for index in range(overdue_count)
    )
    facts = ExecutorStatusFacts(
        executor_epoch=_EPOCH,
        epoch_active=True,
        now=_BASE_SECONDS + PROJECT_IO_OVERDUE_SECONDS + 10.0,
        requests=requests,
        free_slot_count=PROJECT_IO_CAPACITY - overdue_count,
    )

    status = project_executor_status(facts)

    assert status["envelope"] == "exceeded"
    assert status["overdue_worker_count"] == overdue_count
    assert status["oldest_overdue_at"] == "2026-09-28T00:00:00Z"


def test_unverified_identity_takes_precedence_over_exceeded_overdue_status() -> None:
    requests = (
        _request_facts(0, process_identity_state="unverified", process_state="running"),
        _request_facts(1),
        _request_facts(2),
    )
    facts = ExecutorStatusFacts(
        executor_epoch=_EPOCH,
        epoch_active=True,
        now=_BASE_SECONDS + PROJECT_IO_OVERDUE_SECONDS + 1.0,
        requests=requests,
        free_slot_count=1,
    )

    status = project_executor_status(facts)

    assert status["envelope"] == "unknown"
    assert status["overdue_worker_count"] == 3
    assert status["exit_unverified_worker_count"] == 1
    assert set(status["blocking_project_ids"]) == {"project-0", "project-1", "project-2"}


def test_stop_targeted_live_worker_is_degraded() -> None:
    facts = ExecutorStatusFacts(
        executor_epoch=_EPOCH,
        epoch_active=True,
        now=_BASE_SECONDS,
        requests=(
            _request_facts(0, project_id="project", process_identity_state="live", process_state="stop_targeted"),
        ),
        free_slot_count=PROJECT_IO_CAPACITY - 1,
    )

    status = project_executor_status(facts)

    assert status["envelope"] == "degraded"
    assert status["active_worker_count"] == 1
    assert status["unreaped_worker_count"] == 1
    assert status["blocking_project_ids"] == ["project"]


def test_inactive_epoch_with_unresolved_request_is_degraded() -> None:
    facts = ExecutorStatusFacts(
        executor_epoch=_EPOCH,
        epoch_active=False,
        now=_BASE_SECONDS,
        requests=(_request_facts(0, project_id="project"),),
        free_slot_count=PROJECT_IO_CAPACITY - 1,
    )

    status = project_executor_status(facts)

    assert status["envelope"] == "degraded"
    assert status["blocking_project_ids"] == ["project"]


def test_require_reconciled_marks_absent_unresolved_process_unknown() -> None:
    facts = ExecutorStatusFacts(
        executor_epoch=_EPOCH,
        epoch_active=True,
        now=_BASE_SECONDS,
        requests=(_request_facts(0, process_identity_state="absent", process_state="running", has_result=False),),
        free_slot_count=PROJECT_IO_CAPACITY - 1,
        require_reconciled=True,
    )

    status = project_executor_status(facts)

    assert status["envelope"] == "unknown"
    assert status["blocking_project_ids"] == ["project-0"]


def test_idle_decision_guard_uses_observed_at_when_live_running_in_active_epoch() -> None:
    observed_at = _BASE_SECONDS + 100.0
    healthy_facts = ExecutorStatusFacts(
        executor_epoch=_EPOCH,
        epoch_active=True,
        now=observed_at + PROJECT_IO_OVERDUE_SECONDS,
        requests=(
            _request_facts(
                0,
                operation_kind="idle_decision_guard",
                process_identity_state="live",
                process_state="running",
                idle_guard_observed_at=observed_at,
            ),
        ),
        free_slot_count=PROJECT_IO_CAPACITY - 1,
    )
    overdue_facts = ExecutorStatusFacts(
        executor_epoch=_EPOCH,
        epoch_active=True,
        now=observed_at + PROJECT_IO_OVERDUE_SECONDS + 1.0,
        requests=healthy_facts.requests,
        free_slot_count=PROJECT_IO_CAPACITY - 1,
    )

    assert project_executor_status(healthy_facts)["envelope"] == "healthy"
    overdue_status = project_executor_status(overdue_facts)
    assert overdue_status["envelope"] == "degraded"
    assert overdue_status["overdue_worker_count"] == 1
    assert overdue_status["oldest_overdue_at"] == "2026-09-28T00:01:40Z"


def test_blocking_project_ids_deduplicates_and_caps_at_capacity() -> None:
    requests = tuple(
        _request_facts(index, project_id=f"project-{index if index != 1 else 0}")
        for index in range(PROJECT_IO_CAPACITY + 2)
    )
    facts = ExecutorStatusFacts(
        executor_epoch=_EPOCH,
        epoch_active=True,
        now=_BASE_SECONDS + PROJECT_IO_OVERDUE_SECONDS + 1.0,
        requests=requests,
        free_slot_count=0,
    )

    status = project_executor_status(facts)

    assert status["blocking_project_ids"] == ["project-0", "project-2", "project-3", "project-4"]


def test_operation_policy_partitions_operations_and_rejects_inconsistent_outcome() -> None:
    assert frozenset(OPERATION_POLICIES) == PROJECT_IO_OPERATIONS
    assert OUTCOME_UNKNOWN_ON_WORKER_EXIT & RETRYABLE_ON_WORKER_EXIT == frozenset()
    assert OUTCOME_UNKNOWN_ON_WORKER_EXIT | RETRYABLE_ON_WORKER_EXIT == PROJECT_IO_OPERATIONS

    for kind, policy in OPERATION_POLICIES.items():
        if policy.mutating:
            assert kind in OUTCOME_UNKNOWN_ON_WORKER_EXIT
            assert policy.worker_exit_outcome == "outcome_unknown"
        else:
            assert kind in RETRYABLE_ON_WORKER_EXIT
            assert policy.worker_exit_outcome == "retryable_error"

    with pytest.raises(ValueError, match="inconsistent worker_exit_outcome"):
        OperationPolicy(operation_kind="bad", mutating=True, worker_exit_outcome="retryable_error")
