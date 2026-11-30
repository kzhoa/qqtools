"""Provider protocol shared by qexp notification implementations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True, slots=True)
class ProjectReadinessEvent:
    event_id: str
    event_type: str
    project_id: str
    machine_name: str
    registration_generation: str
    fault_generation: str
    fault_event_id: str
    reason: str
    timestamp: str


class Notifier(Protocol):
    name: str

    def send(self, event: Any, *, webhook: str, secret: str | None, timeout_seconds: float) -> dict[str, Any]: ...
