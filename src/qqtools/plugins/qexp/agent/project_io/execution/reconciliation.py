"""Pure reconciliation decision helpers over sampled Project I/O facts."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal

from ..protocol.operation_policy import OUTCOME_UNKNOWN_ON_WORKER_EXIT, RETRYABLE_ON_WORKER_EXIT
from .status import ProcessIdentityState

_AUTHORITY_RETENTION_OPERATIONS = frozenset(
    {
        "authority_termination_commit",
        "authority_orphan_recovery",
        "authority_terminal_publish",
    }
)
_AMBIGUOUS_EXIT_RESULT_STATUSES = frozenset({"outcome_unknown", "retryable_error"})
_OFFER_CONVERGED_STATES = frozenset({"matching_active", "matching_released"})
_PROCESS_UNVERIFIED_PRESERVED_STATES = frozenset({"exit_unverified", "stop_targeted"})


class ReconciliationAction(str, Enum):
    """Pure reconciliation action selected from sampled Executor facts."""

    KEEP_WORKER = "keep_worker"
    CLOSE_WORKER_CHANNEL = "close_worker_channel"
    ABANDON_WORKER = "abandon_worker"
    WAIT_FOR_ACK = "wait_for_ack"
    SETTLE_WORKER = "settle_worker"
    KEEP_LIVE = "keep_live"
    MARK_EXIT_UNVERIFIED = "mark_exit_unverified"
    RETIRE_EXITED = "retire_exited"
    RETAIN_REQUEST = "retain_request"
    ARCHIVE_STALE = "archive_stale"
    RECLAIM_ARCHIVED = "reclaim_archived"


@dataclass(frozen=True, slots=True)
class ReconciliationFacts:
    """Immutable sampled facts for pure Project I/O reconciliation decisions."""

    executor_epoch: str = ""
    epoch_active: bool = False
    request_executor_epoch: str = ""
    operation_kind: str = ""
    process_identity_state: ProcessIdentityState | None = None
    process_state: str | None = None
    has_result: bool = False
    result_status: str | None = None
    result_matches_request: bool = False
    worker_present: bool = False
    worker_epoch: str = ""
    worker_has_request_id: bool = False
    owns_pool_process: bool = False
    worker_settled: bool = False
    worker_ack: bool | None = None
    has_fresh_result: bool = False
    fresh_result_status: str | None = None
    ack_deadline_set: bool = False
    ack_deadline_expired: bool = False
    has_extra_ack: bool = False
    archived_resolution: Literal["consumed", "stale"] | None = None
    offer_classification: str | None = None


@dataclass(frozen=True, slots=True)
class ReconciliationDecision:
    """Immutable decision produced by pure reconciliation helpers."""

    action: ReconciliationAction
    close_worker_channel: bool = False
    start_ack_deadline: bool = False
    updated_process_state: str | None = None
    synthesized_result_status: str | None = None
    synthesized_reason_code: str | None = None
    invalidation_reason: str | None = None
    worker_invalidation_reason: str | None = None


def decide_pool_worker_reconciliation(facts: ReconciliationFacts) -> ReconciliationDecision:
    """Decide whether a pool worker remains valid for the current epoch and process."""
    if not facts.epoch_active or facts.worker_epoch != facts.executor_epoch:
        return ReconciliationDecision(
            action=ReconciliationAction.CLOSE_WORKER_CHANNEL,
            close_worker_channel=True,
            invalidation_reason="executor_epoch_changed",
        )
    if facts.worker_has_request_id and not facts.owns_pool_process:
        return ReconciliationDecision(action=ReconciliationAction.ABANDON_WORKER)
    return ReconciliationDecision(action=ReconciliationAction.KEEP_WORKER)


def can_accept_pool_ack(facts: ReconciliationFacts) -> bool:
    """Return whether a live pool worker acknowledgment satisfies exact epoch and result checks."""
    return (
        facts.has_fresh_result
        and facts.fresh_result_status == "completed"
        and facts.result_matches_request
        and facts.process_state == "running"
        and facts.epoch_active
        and facts.request_executor_epoch == facts.worker_epoch == facts.executor_epoch
    )


def decide_pool_ack_reconciliation(facts: ReconciliationFacts) -> ReconciliationDecision:
    """Decide whether a live pool worker settles, waits for an ACK, or must be abandoned."""
    if facts.worker_ack is False or (facts.has_fresh_result and facts.fresh_result_status != "completed"):
        return ReconciliationDecision(action=ReconciliationAction.ABANDON_WORKER)
    if facts.worker_ack is None:
        if facts.has_fresh_result:
            if not facts.ack_deadline_set:
                return ReconciliationDecision(action=ReconciliationAction.WAIT_FOR_ACK, start_ack_deadline=True)
            if facts.ack_deadline_expired:
                return ReconciliationDecision(action=ReconciliationAction.ABANDON_WORKER)
        return ReconciliationDecision(action=ReconciliationAction.WAIT_FOR_ACK)
    if not can_accept_pool_ack(facts) or facts.has_extra_ack:
        return ReconciliationDecision(action=ReconciliationAction.ABANDON_WORKER)
    return ReconciliationDecision(action=ReconciliationAction.SETTLE_WORKER)


def decide_process_reconciliation(facts: ReconciliationFacts) -> ReconciliationDecision:
    """Decide the per-process reconciliation action from sampled identity and result facts."""
    state = facts.process_identity_state
    if state not in {"live", "unverified", "absent"}:
        raise ValueError(f"Unsupported process_identity_state: {state!r}")

    close_worker_channel = False
    worker_invalidation_reason: str | None = None
    if facts.worker_present:
        if state == "live":
            if facts.worker_settled:
                return ReconciliationDecision(action=ReconciliationAction.SETTLE_WORKER)
        else:
            close_worker_channel = True
            worker_invalidation_reason = "worker_eof_or_exit"

    if state == "unverified":
        updated_state = "exit_unverified" if facts.process_state not in _PROCESS_UNVERIFIED_PRESERVED_STATES else None
        return ReconciliationDecision(
            action=ReconciliationAction.MARK_EXIT_UNVERIFIED,
            close_worker_channel=close_worker_channel,
            updated_process_state=updated_state,
            invalidation_reason="process_exit_unverified",
            worker_invalidation_reason=worker_invalidation_reason,
        )

    if state == "live":
        updated_state = "running" if facts.process_state == "exit_unverified" else None
        return ReconciliationDecision(
            action=ReconciliationAction.KEEP_LIVE,
            updated_process_state=updated_state,
        )

    synthesized_result_status: str | None = None
    synthesized_reason_code: str | None = None
    invalidation_reason: str | None = None
    if not facts.has_result:
        if facts.operation_kind in OUTCOME_UNKNOWN_ON_WORKER_EXIT:
            synthesized_result_status = "outcome_unknown"
            synthesized_reason_code = "project_io_outcome_unknown"
        elif facts.operation_kind in RETRYABLE_ON_WORKER_EXIT:
            synthesized_result_status = "retryable_error"
            synthesized_reason_code = "project_io_worker_exited_without_result"
        else:
            raise ValueError("worker-exit recovery policy is missing.")
        invalidation_reason = "worker_exited_without_result"

    return ReconciliationDecision(
        action=ReconciliationAction.RETIRE_EXITED,
        close_worker_channel=close_worker_channel,
        synthesized_result_status=synthesized_result_status,
        synthesized_reason_code=synthesized_reason_code,
        invalidation_reason=invalidation_reason,
        worker_invalidation_reason=worker_invalidation_reason,
    )


def decide_archive_reconciliation(facts: ReconciliationFacts) -> ReconciliationDecision:
    """Decide whether a processless request is retained for replay or archived/reclaimed."""
    if facts.archived_resolution is None:
        if facts.request_executor_epoch == facts.executor_epoch:
            return ReconciliationDecision(action=ReconciliationAction.RETAIN_REQUEST)
        if facts.operation_kind in _AUTHORITY_RETENTION_OPERATIONS and (
            not facts.has_result or facts.result_status in _AMBIGUOUS_EXIT_RESULT_STATUSES
        ):
            return ReconciliationDecision(action=ReconciliationAction.RETAIN_REQUEST)
        if facts.operation_kind == "scheduler_claim" and facts.offer_classification not in _OFFER_CONVERGED_STATES:
            return ReconciliationDecision(action=ReconciliationAction.RETAIN_REQUEST)
        return ReconciliationDecision(action=ReconciliationAction.ARCHIVE_STALE)

    if (
        facts.archived_resolution == "consumed"
        and facts.request_executor_epoch == facts.executor_epoch
        and facts.epoch_active
    ):
        return ReconciliationDecision(action=ReconciliationAction.RETAIN_REQUEST)
    return ReconciliationDecision(action=ReconciliationAction.RECLAIM_ARCHIVED)
