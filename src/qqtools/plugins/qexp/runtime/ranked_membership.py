"""Task truth shared by ranked publication, observation and recovery."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .records import TaskRecord


def is_unpaused_ranked_queue_member(task: TaskRecord) -> bool:
    """Dependency-waiting Tasks remain members until explicitly retired."""
    return (
        task.is_ranked_queue
        and task.state.get("projection") == "queued"
        and not task.is_paused
        and task.control.get("cancellation_requested_at") is None
        and task.claim_control.get("active_claim") is None
    )
