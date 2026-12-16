"""Shared Retry selection and completion signals for command consumers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..runtime.records import AttemptRecord, TaskRecord
    from .batch_mutations import FrozenTaskTarget


class _RetryCommittedWithIndexError(Exception):
    """Task truth committed but index publication or intent retirement failed."""


@dataclass(frozen=True, slots=True)
class GuardedRetryCheck:
    """Recheck a frozen target and opt into reporting committed index failures."""

    target: FrozenTaskTarget

    def __call__(self, task: TaskRecord, current: AttemptRecord | None) -> str | None:
        target = self.target
        if task.task_id != target.task_id:
            return "state_changed_since_preview"
        claim = task.claim_control.get("active_claim")
        if isinstance(claim, dict) and claim:
            return "active_claim_present"
        if (
            task.meta.get("revision") != target.expected_revision
            or str(task.state.get("projection") or "") != target.expected_projection
            or task.attempt_control.get("current_attempt_id") != target.expected_attempt_id
            or task.attempt_control.get("current_attempt_number") != target.expected_attempt_number
        ):
            return "state_changed_since_preview"
        if current is not None and (
            current.task_id != target.task_id
            or current.attempt_number != target.expected_attempt_number
            or (target.expected_attempt_id is not None and current.attempt_id != target.expected_attempt_id)
        ):
            return "state_changed_since_preview"
        return None
