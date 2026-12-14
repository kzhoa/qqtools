"""Pure Gather capacity, per-Worker Group quota, and competitor-barrier policy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .queue_contracts import MachineView

GatherPolicyState = Literal[
    "permanently_infeasible",
    "unresolved",
    "external_vram_suspended",
    "local_quota_draining",
    "accumulating",
    "runnable",
]
PrimaryDemandState = Literal[
    "runnable_now",
    "waiting_for_aggregation",
    "no_primary_demand",
    "unresolved",
]
QuiescenceState = Literal["active", "pending", "quiescent"]


@dataclass(frozen=True, slots=True)
class GatherPolicyDecision:
    """Pure capacity and barrier reduction for an active Gather target."""

    state: GatherPolicyState
    primary_demand: PrimaryDemandState
    quiescence: QuiescenceState
    barrier_active: bool
    target_runnable: bool
    c_structural: int
    c_ext: int
    u_usable: int
    requested_gpus: int
    group_gpu_usage: int
    group_gpu_limit: int | None
    target_task_id: str | None = None
    reason: str | None = None
    maintenance_hint: str | None = None


@dataclass(frozen=True, slots=True)
class GatherCompetitorDecision:
    """Pure admission decision for a competing Task under an active Gather policy."""

    allowed: bool
    reason: str | None = None
    held_by_task_id: str | None = None


def _compute_usable_gpus(
    machine_view: MachineView,
    *,
    target_task_id: str | None,
    requested_gpus: int,
) -> tuple[int, int, int]:
    visible = frozenset(machine_view.visible_gpus)
    draining = frozenset(machine_view.draining_gpus)
    if machine_view.external_vram_policy in (None, "skip-busy"):
        busy = frozenset(machine_view.external_busy_gpus)
    else:
        busy = frozenset()

    c_structural = len(visible - draining)
    c_ext = len(visible - draining - busy)

    if machine_view.reserved_gpus:
        reserved = frozenset(machine_view.reserved_gpus)
        base_u = len(visible - draining - reserved - busy)
    else:
        base_u = min(c_ext, max(0, machine_view.unreserved_gpu_capacity))

    u_for_target = base_u
    if (
        machine_view.provisional_offer_deducted
        and target_task_id is not None
        and machine_view.provisional_offer_task_id == target_task_id
        and machine_view.provisional_offer_gpus == requested_gpus
    ):
        u_for_target = min(c_ext, base_u + machine_view.provisional_offer_gpus)

    return c_structural, c_ext, u_for_target


def evaluate_gather_policy(
    machine_view: MachineView,
    *,
    requested_gpus: int,
    group_gpu_usage: int = 0,
    group_gpu_limit: int | None = None,
    target_task_id: str | None = None,
    target_structurally_infeasible: bool = False,
    authority_known: bool = True,
) -> GatherPolicyDecision:
    """Evaluate the normative Gather capacity and per-Worker Group quota decision table."""
    if requested_gpus < 1:
        raise ValueError("Gather target requested_gpus must be >= 1.")
    if group_gpu_usage < 0:
        raise ValueError("group_gpu_usage must be non-negative.")
    if group_gpu_limit is not None and group_gpu_limit < 0:
        raise ValueError("group_gpu_limit must be non-negative.")

    if (
        not authority_known
        or machine_view.is_stale
        or not machine_view.capacity_known
        or not machine_view.group_usage_known
    ):
        return GatherPolicyDecision(
            state="unresolved",
            primary_demand="unresolved",
            quiescence="pending",
            barrier_active=True,
            target_runnable=False,
            c_structural=0,
            c_ext=0,
            u_usable=0,
            requested_gpus=requested_gpus,
            group_gpu_usage=group_gpu_usage,
            group_gpu_limit=group_gpu_limit,
            target_task_id=target_task_id,
            reason="unresolved_evidence",
        )

    c_structural, c_ext, u_usable = _compute_usable_gpus(
        machine_view,
        target_task_id=target_task_id,
        requested_gpus=requested_gpus,
    )

    if (
        target_structurally_infeasible
        or c_structural < requested_gpus
        or (group_gpu_limit is not None and requested_gpus > group_gpu_limit)
    ):
        return GatherPolicyDecision(
            state="permanently_infeasible",
            primary_demand="no_primary_demand",
            quiescence="quiescent",
            barrier_active=False,
            target_runnable=False,
            c_structural=c_structural,
            c_ext=c_ext,
            u_usable=u_usable,
            requested_gpus=requested_gpus,
            group_gpu_usage=group_gpu_usage,
            group_gpu_limit=group_gpu_limit,
            target_task_id=target_task_id,
            reason="permanently_infeasible",
            maintenance_hint="gather_released_infeasible",
        )

    if c_ext < requested_gpus:
        return GatherPolicyDecision(
            state="external_vram_suspended",
            primary_demand="no_primary_demand",
            quiescence="quiescent",
            barrier_active=False,
            target_runnable=False,
            c_structural=c_structural,
            c_ext=c_ext,
            u_usable=u_usable,
            requested_gpus=requested_gpus,
            group_gpu_usage=group_gpu_usage,
            group_gpu_limit=group_gpu_limit,
            target_task_id=target_task_id,
            reason="external_vram_hold",
        )

    if group_gpu_limit is not None and group_gpu_usage + requested_gpus > group_gpu_limit:
        return GatherPolicyDecision(
            state="local_quota_draining",
            primary_demand="waiting_for_aggregation",
            quiescence="active",
            barrier_active=True,
            target_runnable=False,
            c_structural=c_structural,
            c_ext=c_ext,
            u_usable=u_usable,
            requested_gpus=requested_gpus,
            group_gpu_usage=group_gpu_usage,
            group_gpu_limit=group_gpu_limit,
            target_task_id=target_task_id,
            reason="group_gpu_limit",
        )

    if u_usable < requested_gpus:
        return GatherPolicyDecision(
            state="accumulating",
            primary_demand="waiting_for_aggregation",
            quiescence="active",
            barrier_active=True,
            target_runnable=False,
            c_structural=c_structural,
            c_ext=c_ext,
            u_usable=u_usable,
            requested_gpus=requested_gpus,
            group_gpu_usage=group_gpu_usage,
            group_gpu_limit=group_gpu_limit,
            target_task_id=target_task_id,
            reason="waiting_gpus",
        )

    return GatherPolicyDecision(
        state="runnable",
        primary_demand="runnable_now",
        quiescence="active",
        barrier_active=True,
        target_runnable=True,
        c_structural=c_structural,
        c_ext=c_ext,
        u_usable=u_usable,
        requested_gpus=requested_gpus,
        group_gpu_usage=group_gpu_usage,
        group_gpu_limit=group_gpu_limit,
        target_task_id=target_task_id,
        reason="active_gather_target",
    )


def evaluate_gather_competitor_admission(
    decision: GatherPolicyDecision,
    *,
    competitor_gpus: int,
    same_group: bool,
    machine_view: MachineView | None = None,
    competitor_task_id: str | None = None,
) -> GatherCompetitorDecision:
    """Decide whether a competing Task of width ``competitor_gpus`` is admitted."""
    if competitor_gpus < 0:
        raise ValueError("competitor_gpus must be non-negative.")
    # G-09: CPU-only Tasks are never constrained by GPU Gather.
    if competitor_gpus == 0:
        return GatherCompetitorDecision(allowed=True)

    if decision.state == "permanently_infeasible":
        return GatherCompetitorDecision(allowed=True)

    if decision.state == "unresolved":
        return GatherCompetitorDecision(allowed=False, reason="gather_unresolved")

    offer_already_deducted = (
        machine_view is not None
        and machine_view.provisional_offer_deducted
        and competitor_task_id is not None
        and machine_view.provisional_offer_task_id == competitor_task_id
        and machine_view.provisional_offer_gpus == competitor_gpus
    )
    remaining_u = decision.u_usable if offer_already_deducted else decision.u_usable - competitor_gpus

    if decision.state == "external_vram_suspended":
        if remaining_u >= 0:
            return GatherCompetitorDecision(allowed=True)
        return GatherCompetitorDecision(allowed=False, reason="waiting_gpus")

    if decision.state == "local_quota_draining":
        if same_group:
            return GatherCompetitorDecision(
                allowed=False,
                reason="held_by_gather",
                held_by_task_id=decision.target_task_id,
            )
        if remaining_u >= decision.requested_gpus:
            return GatherCompetitorDecision(allowed=True)
        return GatherCompetitorDecision(
            allowed=False,
            reason="held_by_gather",
            held_by_task_id=decision.target_task_id,
        )

    if decision.state == "accumulating":
        return GatherCompetitorDecision(
            allowed=False,
            reason="held_by_gather",
            held_by_task_id=decision.target_task_id,
        )

    # decision.state == "runnable": surplus competitor permitted only if U - w >= W
    # and (if same Group) A + w + W <= L.
    if remaining_u < decision.requested_gpus:
        return GatherCompetitorDecision(
            allowed=False,
            reason="held_by_gather",
            held_by_task_id=decision.target_task_id,
        )
    if (
        same_group
        and decision.group_gpu_limit is not None
        and decision.group_gpu_usage + competitor_gpus + decision.requested_gpus > decision.group_gpu_limit
    ):
        return GatherCompetitorDecision(
            allowed=False,
            reason="held_by_gather",
            held_by_task_id=decision.target_task_id,
        )
    return GatherCompetitorDecision(allowed=True)


def gather_primary_demand_state(decision: GatherPolicyDecision) -> PrimaryDemandState:
    """Return the canonical primary-demand state for a GatherPolicyDecision."""
    return decision.primary_demand


def gather_quiescence_state(decision: GatherPolicyDecision) -> QuiescenceState:
    """Return the canonical quiescence state for a GatherPolicyDecision."""
    return decision.quiescence
