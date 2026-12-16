"""Classify missing results when retiring a prepared mutation's intent."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .mutation_contracts import PublicationOutcome, TruthOutcome

if TYPE_CHECKING:
    from .admission_contexts import LockedMutationContext
    from .mutation_coordinator import MutationCoordinator, PreparedTransition, PublicationResult, TruthCommitResult


def clear_after_attempt(
    coordinator: MutationCoordinator,
    locked_ctx: LockedMutationContext,
    prepared: PreparedTransition,
    truth_result: TruthCommitResult | None,
    publication_result: PublicationResult | None,
) -> BaseException | None:
    """Attempt one clear after entering commit, even if it was interrupted."""
    truth = truth_result.outcome if truth_result is not None else TruthOutcome.OUTCOME_UNKNOWN
    if truth_result is not None and publication_result is not None:
        publication = publication_result.outcome
    elif truth is TruthOutcome.DEFINITELY_NOT_COMMITTED:
        publication = PublicationOutcome.NOT_PUBLISHED
    else:
        publication = PublicationOutcome.UNKNOWN
    return coordinator.clear_intent(locked_ctx, prepared.op_id, truth, publication)[1]
