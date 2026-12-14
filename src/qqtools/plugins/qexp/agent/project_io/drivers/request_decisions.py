"""Pure request-progress decision logic for ProjectIO drivers."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class RequestProgress(str, Enum):
    """Pure decision outcome for an unresolved or candidate ProjectIO request."""

    DEFER = "defer"
    OFFER_NEW = "offer_new"
    START_EXISTING = "start_existing"
    CONSUME_CURRENT = "consume_current"
    RESOLVE_STALE = "resolve_stale"
    RETAIN_AMBIGUOUS = "retain_ambiguous"
    RETRY_EXACT = "retry_exact"


@dataclass(frozen=True)
class RequestProgressFacts:
    """Immutable facts describing a candidate or unresolved ProjectIO request."""

    has_unresolved_request: bool
    binding_is_current: bool = True
    request_matches: bool = True
    already_processed: bool = False
    process_running: bool = False
    has_result: bool = False
    result_status: str | None = None
    can_start: bool = True
    retry_is_due: bool = True
    ledger_is_due: bool = True
    defer_retryable_stale: bool = False
    ambiguous_resolves_as_stale: bool = False
    ambiguous_resets_for_retry: bool = False
    ambiguous_consumes: bool = False


def decide_request_progress(facts: RequestProgressFacts) -> RequestProgress:
    """Return the pure request-progress action for the given facts."""
    if not facts.has_unresolved_request:
        if (
            not facts.binding_is_current
            or facts.already_processed
            or not facts.can_start
            or not facts.retry_is_due
            or not facts.ledger_is_due
        ):
            return RequestProgress.DEFER
        return RequestProgress.OFFER_NEW

    if not facts.binding_is_current or not facts.request_matches:
        if facts.defer_retryable_stale:
            return RequestProgress.DEFER
        return RequestProgress.RESOLVE_STALE

    if facts.process_running:
        return RequestProgress.DEFER

    if not facts.has_result:
        if facts.can_start and facts.retry_is_due:
            return RequestProgress.START_EXISTING
        return RequestProgress.DEFER

    if facts.result_status == "outcome_unknown":
        if facts.ambiguous_resolves_as_stale:
            return RequestProgress.RESOLVE_STALE
        if facts.ambiguous_resets_for_retry:
            return RequestProgress.RETRY_EXACT
        if facts.ambiguous_consumes:
            return RequestProgress.CONSUME_CURRENT
        return RequestProgress.RETAIN_AMBIGUOUS

    return RequestProgress.CONSUME_CURRENT
