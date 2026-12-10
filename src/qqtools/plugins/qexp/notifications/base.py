"""Provider protocol shared by qexp notification implementations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol

from ..runtime.project_readiness import ProjectReadinessEvent as ProjectReadinessEvent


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


class Notifier(Protocol):
    name: str

    def send(self, event: Any, *, webhook: str, secret: str | None, timeout_seconds: float) -> dict[str, Any]: ...
