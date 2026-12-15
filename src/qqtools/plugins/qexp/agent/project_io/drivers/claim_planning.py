"""Resource selection and deferred offer validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class ClaimPlanFacts:
    """Available resources and one candidate’s requirements."""

    lane: str
    requested_gpus: int
    requested_cpus: int
    allowed_gpu_ids: tuple[int, ...]
    reserved_gpu_ids: frozenset[int]
    remaining_cpu_slots: int


@dataclass(frozen=True, slots=True)
class ClaimPlan:
    """Resources to request under the binding guard."""

    selected_gpu_ids: tuple[int, ...]
    cpu_slots: int


@dataclass(frozen=True, slots=True)
class ClaimRejection:
    """Pure rejection outcome for an ineligible or capacity-insufficient claim candidate."""

    reason: str


@dataclass(frozen=True, slots=True)
class PendingClaimFacts:
    """Immutable facts sampled to evaluate a deferred pending claim offer."""

    current_registry_revision: int | None = None
    expected_registry_revision: int = 0
    binding_present: bool = False
    offer_executor_epoch: str = ""
    observed_executor_epoch: str = ""


@dataclass(frozen=True, slots=True)
class PendingClaimDecision:
    """Pure decision for a deferred pending claim offer."""

    action: Literal["release_offer", "prepare"]
    reason: str | None = None


def plan_claim(facts: ClaimPlanFacts) -> ClaimPlan | ClaimRejection:
    """Select resources in scheduler order within the current batch budget."""
    if facts.lane == "gpu":
        if facts.requested_gpus < 1:
            return ClaimRejection(reason="invalid_requested_gpus")
        selected_gpu_ids = tuple(gpu_id for gpu_id in facts.allowed_gpu_ids if gpu_id not in facts.reserved_gpu_ids)[
            : facts.requested_gpus
        ]
        if len(selected_gpu_ids) < facts.requested_gpus:
            return ClaimRejection(reason="insufficient_gpus")
        return ClaimPlan(selected_gpu_ids=selected_gpu_ids, cpu_slots=0)

    if facts.requested_cpus < 1 or facts.remaining_cpu_slots < facts.requested_cpus:
        return ClaimRejection(reason="insufficient_cpu_slots")
    return ClaimPlan(selected_gpu_ids=(), cpu_slots=facts.requested_cpus)


def plan_pending_claim(facts: PendingClaimFacts) -> PendingClaimDecision:
    """Decide whether a deferred pending claim offer should be released, or prepared."""
    if facts.current_registry_revision != facts.expected_registry_revision:
        return PendingClaimDecision(action="release_offer", reason="registry_revision_changed")
    if not facts.binding_present:
        return PendingClaimDecision(action="release_offer", reason="binding_missing")
    if facts.offer_executor_epoch != facts.observed_executor_epoch:
        return PendingClaimDecision(action="release_offer", reason="executor_epoch_changed")
    return PendingClaimDecision(action="prepare")
