"""Pure result-publish decision logic for Project I/O worker results."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

PublishAction = Literal["abort", "keep_existing", "write"]

_ACTIVE_PROCESS_STATES = frozenset({"running", "stop_targeted", "exit_unverified"})
_SUPERSEDABLE_EXISTING_STATUSES = frozenset({"outcome_unknown", "retryable_error"})
_FENCED_REASON_CODE = "project_io_executor_epoch_fenced"


@dataclass(frozen=True, slots=True)
class PublishDecisionFacts:
    """Immutable facts sampled under the Project I/O lock to classify result publication."""

    request: Any
    current_request: Any
    current_process_request: Any
    process_pid: int
    current_process_pid: int
    process_start_time_ticks: int
    current_process_start_time_ticks: int
    current_process_state: str
    request_runtime_id: str
    request_executor_epoch: str
    request_operation_kind: str
    epoch_active: bool
    epoch_runtime_id: str
    epoch_executor_epoch: str
    status: str
    reason_code: str | None
    spec_present: bool
    spec_mutating: bool
    spec_epoch_fence_policy: str | None
    spec_supersedes_outcome_unknown: bool
    spec_outcome_unknown_reason: str | None
    reconcile_fenced_claim: bool = False
    reconcile_authority_orphan_recovery: bool = False
    reconcile_authority_termination_commit: bool = False
    reconcile_authority_terminal_publish: bool = False
    reconciliation_epoch: str | None = None
    shared_write_possible: bool = False
    fence_substage: str | None = None
    has_existing: bool = False
    existing_request: Any = None
    existing_status: str | None = None


@dataclass(frozen=True, slots=True)
class PublishDecision:
    """Pure classification of whether and how to publish a Project I/O worker result."""

    action: PublishAction
    status: str
    reason_code: str | None
    clear_evidence: bool


def classify_publish_decision(facts: PublishDecisionFacts) -> PublishDecision:
    """Classify whether a worker result should abort, keep existing, or write."""
    if (
        facts.current_request != facts.request
        or facts.current_process_request != facts.request
        or facts.current_process_pid != facts.process_pid
        or facts.current_process_start_time_ticks != facts.process_start_time_ticks
        or facts.current_process_state not in _ACTIVE_PROCESS_STATES
        or facts.epoch_runtime_id != facts.request_runtime_id
    ):
        return PublishDecision(
            action="abort",
            status=facts.status,
            reason_code=facts.reason_code,
            clear_evidence=False,
        )

    claim_replay = bool(
        facts.reconcile_fenced_claim
        and facts.epoch_active
        and facts.spec_present
        and facts.spec_epoch_fence_policy == "reconcile_completed_claim"
        and facts.epoch_runtime_id == facts.request_runtime_id
    )
    replay_supersedes = bool(
        facts.spec_present
        and facts.spec_supersedes_outcome_unknown
        and facts.epoch_active
        and facts.epoch_runtime_id == facts.request_runtime_id
        and facts.epoch_executor_epoch == facts.reconciliation_epoch
        and (
            (facts.reconcile_authority_orphan_recovery and facts.request_operation_kind == "authority_orphan_recovery")
            or (
                facts.reconcile_authority_termination_commit
                and facts.request_operation_kind == "authority_termination_commit"
            )
            or (
                facts.reconcile_authority_terminal_publish
                and facts.request_operation_kind == "authority_terminal_publish"
            )
        )
    )

    status = facts.status
    reason_code = facts.reason_code
    clear_evidence = False
    if (
        (not facts.epoch_active or facts.epoch_executor_epoch != facts.request_executor_epoch)
        and status != "outcome_unknown"
        and not claim_replay
        and not replay_supersedes
    ):
        if (
            facts.shared_write_possible
            and facts.spec_present
            and facts.spec_mutating
            and not (
                facts.spec_epoch_fence_policy == "reconcile_completed_claim"
                and facts.fence_substage != "cursor_commit_started"
            )
        ):
            status = "outcome_unknown"
            reason_code = facts.spec_outcome_unknown_reason
        else:
            status = "fenced"
            reason_code = _FENCED_REASON_CODE
        clear_evidence = True
    elif status == "fenced":
        reason_code = _FENCED_REASON_CODE
        clear_evidence = True

    if facts.has_existing:
        if facts.existing_request != facts.request:
            return PublishDecision(
                action="abort",
                status=status,
                reason_code=reason_code,
                clear_evidence=clear_evidence,
            )
        if not (
            (
                facts.reconcile_authority_orphan_recovery
                or facts.reconcile_authority_termination_commit
                or facts.reconcile_authority_terminal_publish
            )
            and facts.existing_status in _SUPERSEDABLE_EXISTING_STATUSES
        ):
            return PublishDecision(
                action="keep_existing",
                status=status,
                reason_code=reason_code,
                clear_evidence=clear_evidence,
            )

    return PublishDecision(
        action="write",
        status=status,
        reason_code=reason_code,
        clear_evidence=clear_evidence,
    )
