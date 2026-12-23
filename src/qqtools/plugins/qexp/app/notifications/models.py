"""Notification event models, provider protocol, and transport errors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable


class NotificationTransportError(RuntimeError):
    """Sanitized provider/HTTP transport failure raised by ``Notifier.send``."""

    def __init__(
        self,
        reason_code: str,
        *,
        http_status: int | None = None,
        business_code: str | None = None,
        error_type: str | None = None,
    ) -> None:
        super().__init__(reason_code)
        self.reason_code = reason_code
        self.http_status = http_status
        self.business_code = business_code
        self.error_type = error_type


@dataclass(frozen=True, slots=True)
class TaskLifecycleEvent:
    """Immutable terminal task lifecycle notification payload."""

    task_id: str
    attempt_id: str
    phase: str
    finished_at: str
    project_id: str | None = None
    project: str = ""
    group_name: str | None = None
    task_name: str | None = None
    reason: str | None = None
    exit_code: int | None = None
    execution_machine_name: str | None = None
    dispatching_machine_name: str | None = None
    execution_started_at: str | None = None
    duration_ms: int | None = None
    event_type: Literal["task_terminal"] = "task_terminal"


@dataclass(frozen=True, slots=True)
class GroupSettlementEvent:
    """Immutable Group-cohort settlement summary payload."""

    event_type: Literal["group_settled"]
    project_id: str | None
    project: str
    group_name: str
    creation_operation_id: str | None
    settlement_seq: int
    total_tasks: int
    succeeded_count: int
    failed_count: int
    cancelled_count: int
    duration_ms: int | None
    finished_at: str
    dispatching_machine_name: str
    failed_highlights: tuple[tuple[str, str | None], ...] = ()


@dataclass(frozen=True, slots=True)
class ProjectReadinessEvent:
    """Immutable project scheduling readiness transition notification payload."""

    event_type: Literal["project_scheduling_blocked", "project_scheduling_recovered"]
    event_id: str
    project_id: str
    machine_name: str
    reason: str
    registration_generation: str | None
    fault_generation: int | str | None
    fault_event_id: str | None
    timestamp: str


NotificationEvent = TaskLifecycleEvent | GroupSettlementEvent | ProjectReadinessEvent


@runtime_checkable
class Notifier(Protocol):
    """Notification delivery provider protocol."""

    name: str

    def send(
        self,
        event: Any,
        *,
        webhook: str,
        secret: str | None,
        timeout_seconds: float,
    ) -> dict[str, Any]: ...


__all__ = (
    "GroupSettlementEvent",
    "NotificationEvent",
    "NotificationTransportError",
    "Notifier",
    "ProjectReadinessEvent",
    "TaskLifecycleEvent",
)
