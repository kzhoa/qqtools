"""Write-ahead transaction, transition kind, and fencing capability contracts."""

from __future__ import annotations

from enum import StrEnum
from typing import Protocol, runtime_checkable


class TaskTransitionKind(StrEnum):
    """Authoritative readiness-affecting Task/Group mutation kinds."""

    ORDINARY_QUEUE_CONTROL = "ordinary_queue_control"
    PRELAUNCH_REQUEUE = "prelaunch_requeue"
    SUBMISSION = "submission"
    CLAIM = "claim"
    QUEUED_CANCELLATION = "queued_cancellation"
    ATTEMPT_TERMINAL = "attempt_terminal"


class TruthOutcome(StrEnum):
    """Authoritative shared-truth commit outcome for a write-ahead transaction."""

    COMMITTED = "committed"
    DEFINITELY_NOT_COMMITTED = "definitely_not_committed"
    OUTCOME_UNKNOWN = "outcome_unknown"


class PublicationOutcome(StrEnum):
    """Sidecar index publication outcome for a write-ahead transaction."""

    PUBLISHED = "published"
    NOT_PUBLISHED = "not_published"
    UNPUBLISHED = "unpublished"
    UNKNOWN = "unknown"


_CLEARABLE_OUTCOME_PAIRS: frozenset[tuple[TruthOutcome, PublicationOutcome]] = frozenset(
    {
        (TruthOutcome.DEFINITELY_NOT_COMMITTED, PublicationOutcome.NOT_PUBLISHED),
        (TruthOutcome.COMMITTED, PublicationOutcome.PUBLISHED),
    }
)


def should_clear_intent(
    truth_outcome: TruthOutcome,
    publication_outcome: PublicationOutcome,
) -> bool:
    """Return True only when an operation's write-ahead intent marker may be retired.

    Intent markers are cleared strictly for:
    - (DEFINITELY_NOT_COMMITTED, NOT_PUBLISHED)
    - (COMMITTED, PUBLISHED)
    All other combinations retain the marker for explicit recovery.
    """
    if not isinstance(truth_outcome, TruthOutcome):
        raise TypeError(f"truth_outcome must be TruthOutcome, got {truth_outcome!r}")
    if not isinstance(publication_outcome, PublicationOutcome):
        raise TypeError(f"publication_outcome must be PublicationOutcome, got {publication_outcome!r}")
    return (truth_outcome, publication_outcome) in _CLEARABLE_OUTCOME_PAIRS


@runtime_checkable
class MutationFenceCapability(Protocol):
    """Injected fencing capability verified before every independent shared write."""

    def before_write(self) -> None:
        """Verify that the caller still holds valid write authority; raise if fenced."""
        ...


__all__ = [
    "MutationFenceCapability",
    "PublicationOutcome",
    "TaskTransitionKind",
    "TruthOutcome",
    "should_clear_intent",
]
