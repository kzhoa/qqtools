"""Pure claim eligibility and resource-selection planning for SchedulerDispatchDriver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

MAX_PENDING_CLAIM_OFFERS = 4


@dataclass(frozen=True, slots=True)
class ClaimPlanFacts:
    """Immutable facts sampled to evaluate scheduler claim eligibility."""

    lane: str
    admission_role: str
    requested_gpus: int
    requested_cpus: int
    allowed_gpu_ids: tuple[int, ...]
    reserved_gpu_ids: frozenset[int]
    remaining_cpu_slots: int
    defer_request: bool = False
    pending_offer_count: int = 0
    owner_has_pending_offer: bool = False
    borrow_admission_present: bool = False
    borrow_grant_matches: bool = False
    borrow_capacity_digest_matches: bool = False
    borrow_registry_revision_matches: bool = False
    borrow_identities_match: bool = False


@dataclass(frozen=True, slots=True)
class ClaimPlan:
    """Pure claim eligibility and resource-selection plan.

    Does not grant resources, reservations, or launch permissions; the driver
    must still acquire locks, re-read registry state, persist provisional
    offers, and prepare/start workers.
    """

    lane: str
    selected_gpu_ids: tuple[int, ...]
    cpu_slots: int
    defer_request: bool
    consume_borrow_grant: bool


@dataclass(frozen=True, slots=True)
class ClaimRejection:
    """Pure rejection outcome for an ineligible or capacity-insufficient claim candidate."""

    reason: str
    drop_observation: bool
    consume_borrow_grant: bool = False


@dataclass(frozen=True, slots=True)
class PendingClaimFacts:
    """Immutable facts sampled to evaluate a deferred pending claim offer."""

    pending_offer_matches: bool
    current_registry_revision: int | None = None
    expected_registry_revision: int = 0
    binding_present: bool = False
    offer_executor_epoch: str = ""
    observed_executor_epoch: str = ""


@dataclass(frozen=True, slots=True)
class PendingClaimDecision:
    """Pure decision for a deferred pending claim offer."""

    action: Literal["ignore", "release_offer", "prepare"]
    reason: str | None = None


def plan_claim(facts: ClaimPlanFacts) -> ClaimPlan | ClaimRejection:
    """Evaluate pure claim eligibility, borrow admission, lane capacity, and GPU/CPU selection."""
    if facts.defer_request:
        if facts.pending_offer_count >= MAX_PENDING_CLAIM_OFFERS:
            return ClaimRejection(
                reason="pending_offer_limit_reached",
                drop_observation=False,
                consume_borrow_grant=False,
            )
        if facts.owner_has_pending_offer:
            return ClaimRejection(
                reason="owner_has_pending_offer",
                drop_observation=False,
                consume_borrow_grant=False,
            )

    consume_borrow_grant = facts.admission_role == "borrow"
    if consume_borrow_grant and not (
        facts.borrow_admission_present
        and facts.borrow_grant_matches
        and facts.borrow_capacity_digest_matches
        and facts.borrow_registry_revision_matches
        and facts.borrow_identities_match
    ):
        return ClaimRejection(
            reason="invalid_borrow_admission",
            drop_observation=False,
            consume_borrow_grant=False,
        )

    if facts.lane == "gpu":
        if facts.requested_gpus < 1:
            return ClaimRejection(
                reason="invalid_requested_gpus",
                drop_observation=True,
                consume_borrow_grant=consume_borrow_grant,
            )
        selected_gpu_ids = tuple(gpu_id for gpu_id in facts.allowed_gpu_ids if gpu_id not in facts.reserved_gpu_ids)[
            : facts.requested_gpus
        ]
        if len(selected_gpu_ids) < facts.requested_gpus:
            return ClaimRejection(
                reason="insufficient_gpus",
                drop_observation=True,
                consume_borrow_grant=consume_borrow_grant,
            )
        return ClaimPlan(
            lane="gpu",
            selected_gpu_ids=selected_gpu_ids,
            cpu_slots=0,
            defer_request=facts.defer_request,
            consume_borrow_grant=consume_borrow_grant,
        )

    if facts.requested_cpus < 1 or facts.remaining_cpu_slots < facts.requested_cpus:
        return ClaimRejection(
            reason="insufficient_cpu_slots",
            drop_observation=True,
            consume_borrow_grant=consume_borrow_grant,
        )
    return ClaimPlan(
        lane=facts.lane,
        selected_gpu_ids=(),
        cpu_slots=facts.requested_cpus,
        defer_request=facts.defer_request,
        consume_borrow_grant=consume_borrow_grant,
    )


def plan_pending_claim(facts: PendingClaimFacts) -> PendingClaimDecision:
    """Decide whether a deferred pending claim offer should be ignored, released, or prepared."""
    if not facts.pending_offer_matches:
        return PendingClaimDecision(action="ignore", reason="stale_pending_offer")
    if facts.current_registry_revision != facts.expected_registry_revision:
        return PendingClaimDecision(action="release_offer", reason="registry_revision_changed")
    if not facts.binding_present:
        return PendingClaimDecision(action="release_offer", reason="binding_missing")
    if facts.offer_executor_epoch != facts.observed_executor_epoch:
        return PendingClaimDecision(action="release_offer", reason="executor_epoch_changed")
    return PendingClaimDecision(action="prepare")
