"""Pure cross-package scheduling, Gather, placement, rank, VRAM, and dependency-gate policies."""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, Literal

from .errors import ReasonRef, ValidationError
from .ids import (
    MAX_GPU_INDEX,
    GroupName,
    MachineName,
    ProtocolBounds,
    TaskId,
    machine_subset_id,
    require_hex_token,
    require_strict_bool,
    require_strict_int,
)
from .models import (
    AdmissionRole,
    BucketAddress,
    Candidate,
    DependencyGate,
    DependencyGateState,
    EffectivePriority,
    ExternalVramPolicy,
    GroupDispatchState,
    GroupPriority,
    GroupRecord,
    Lane,
    MachineView,
    PlacementMode,
    SelectionKey,
    TaskPhase,
    TaskRecord,
    WorkerMember,
    WorkerState,
)

_GATHER_NS: Final[str] = "kernel.gather"
_POLICY_NS: Final[str] = "kernel.policy"
_DEPENDENCY_NS: Final[str] = "kernel.dependency"

_WIDTH_RE = re.compile(r"^[1-9][0-9]*\Z", re.ASCII)

_REASON_UNRESOLVED_EVIDENCE: Final[ReasonRef] = ReasonRef(_GATHER_NS, "unresolved_evidence")
_REASON_PERMANENTLY_INFEASIBLE: Final[ReasonRef] = ReasonRef(_GATHER_NS, "permanently_infeasible")
_REASON_GATHER_RELEASED_INFEASIBLE: Final[ReasonRef] = ReasonRef(_GATHER_NS, "gather_released_infeasible")
_REASON_EXTERNAL_VRAM_HOLD: Final[ReasonRef] = ReasonRef(_GATHER_NS, "external_vram_hold")
_REASON_GROUP_GPU_LIMIT: Final[ReasonRef] = ReasonRef(_GATHER_NS, "group_gpu_limit")
_REASON_WAITING_GPUS: Final[ReasonRef] = ReasonRef(_GATHER_NS, "waiting_gpus")
_REASON_ACTIVE_GATHER_TARGET: Final[ReasonRef] = ReasonRef(_GATHER_NS, "active_gather_target")
_REASON_GATHER_UNRESOLVED: Final[ReasonRef] = ReasonRef(_GATHER_NS, "gather_unresolved")
_REASON_HELD_BY_GATHER: Final[ReasonRef] = ReasonRef(_GATHER_NS, "held_by_gather")

_REASON_NOT_QUEUED: Final[ReasonRef] = ReasonRef(_POLICY_NS, "not_queued")
_REASON_ACTIVE_CLAIM: Final[ReasonRef] = ReasonRef(_POLICY_NS, "active_claim")
_REASON_CLEANUP_IN_PROGRESS: Final[ReasonRef] = ReasonRef(_POLICY_NS, "cleanup_in_progress")
_REASON_CANCELLATION_PENDING: Final[ReasonRef] = ReasonRef(_POLICY_NS, "cancellation_pending")
_REASON_TASK_PAUSED: Final[ReasonRef] = ReasonRef(_POLICY_NS, "task_paused")
_REASON_PLACEMENT_MISMATCH: Final[ReasonRef] = ReasonRef(_POLICY_NS, "placement_mismatch")
_REASON_GROUP_MISMATCH: Final[ReasonRef] = ReasonRef(_POLICY_NS, "group_mismatch")
_REASON_GROUP_CHANGED: Final[ReasonRef] = ReasonRef(_POLICY_NS, "group_changed")
_REASON_GROUP_NOT_ACTIVE: Final[ReasonRef] = ReasonRef(_POLICY_NS, "group_not_active")
_REASON_WORKER_MISSING: Final[ReasonRef] = ReasonRef(_POLICY_NS, "worker_missing")
_REASON_WORKER_NOT_ACTIVE: Final[ReasonRef] = ReasonRef(_POLICY_NS, "worker_not_active")
_REASON_WORKER_GPU_LIMIT_EXCEEDED: Final[ReasonRef] = ReasonRef(_POLICY_NS, "worker_gpu_limit_exceeded")
_REASON_INVALID_GROUP_WORKER: Final[ReasonRef] = ReasonRef(_POLICY_NS, "invalid_group_worker")


# ---------------------------------------------------------------------------
# Gather Policy Types
# ---------------------------------------------------------------------------


class GatherPolicyState(StrEnum):
    """Canonical six-state Gather capacity and barrier reduction."""

    UNRESOLVED = "unresolved"
    PERMANENTLY_INFEASIBLE = "permanently_infeasible"
    EXTERNAL_VRAM_SUSPENDED = "external_vram_suspended"
    LOCAL_QUOTA_DRAINING = "local_quota_draining"
    ACCUMULATING = "accumulating"
    RUNNABLE = "runnable"


class PrimaryDemandState(StrEnum):
    """Primary scheduling demand status emitted by Gather policy reduction."""

    UNRESOLVED = "unresolved"
    NO_PRIMARY_DEMAND = "no_primary_demand"
    PRIMARY_DEMAND = "primary_demand"


class QuiescenceState(StrEnum):
    """Quiescence status of a Gather barrier."""

    PENDING = "pending"
    QUIESCENT = "quiescent"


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
    target_task_id: TaskId | None = None
    target_group_name: GroupName | None = None
    reason: ReasonRef | None = None
    maintenance_hint: ReasonRef | None = None

    def __post_init__(self) -> None:
        if type(self.state) is not GatherPolicyState:
            raise ValidationError("invalid_gather_state", "state must be a GatherPolicyState.")
        if type(self.primary_demand) is not PrimaryDemandState:
            raise ValidationError("invalid_primary_demand", "primary_demand must be a PrimaryDemandState.")
        if type(self.quiescence) is not QuiescenceState:
            raise ValidationError("invalid_quiescence_state", "quiescence must be a QuiescenceState.")
        require_strict_bool(self.barrier_active, "barrier_active")
        require_strict_bool(self.target_runnable, "target_runnable")
        require_strict_int(self.c_structural, "c_structural", min_value=0)
        require_strict_int(self.c_ext, "c_ext", min_value=0)
        require_strict_int(self.u_usable, "u_usable", min_value=0)
        require_strict_int(self.requested_gpus, "requested_gpus", min_value=1)
        require_strict_int(self.group_gpu_usage, "group_gpu_usage", min_value=0)
        if self.group_gpu_limit is not None:
            require_strict_int(self.group_gpu_limit, "group_gpu_limit", min_value=0)
        if self.target_task_id is not None and type(self.target_task_id) is not TaskId:
            raise ValidationError("invalid_task_id", "target_task_id must be a TaskId or None.")
        if self.target_group_name is not None and type(self.target_group_name) is not GroupName:
            raise ValidationError("invalid_group_name", "target_group_name must be a GroupName or None.")
        if self.reason is not None and type(self.reason) is not ReasonRef:
            raise ValidationError("invalid_reason", "reason must be a ReasonRef or None.")
        if self.maintenance_hint is not None and type(self.maintenance_hint) is not ReasonRef:
            raise ValidationError("invalid_reason", "maintenance_hint must be a ReasonRef or None.")


@dataclass(frozen=True, slots=True)
class GatherCompetitorDecision:
    """Pure admission decision for a competing Task under an active Gather policy."""

    allowed: bool
    reason: ReasonRef | None = None
    held_by_task_id: TaskId | None = None

    def __post_init__(self) -> None:
        require_strict_bool(self.allowed, "allowed")
        if self.reason is not None and type(self.reason) is not ReasonRef:
            raise ValidationError("invalid_reason", "reason must be a ReasonRef or None.")
        if self.held_by_task_id is not None and type(self.held_by_task_id) is not TaskId:
            raise ValidationError("invalid_task_id", "held_by_task_id must be a TaskId or None.")


# ---------------------------------------------------------------------------
# Dependency Gate Prerequisite Types
# ---------------------------------------------------------------------------


class PrerequisiteStatus(StrEnum):
    """Observed status of one direct prerequisite Task."""

    MISSING = "missing"
    MALFORMED = "malformed"
    CLEANING = "cleaning"
    UNCOMMITTED = "uncommitted"
    QUEUED = "queued"
    CLAIMED = "claimed"
    STARTING = "starting"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


_INVALID_PREREQ_STATUSES: Final[frozenset[PrerequisiteStatus]] = frozenset(
    {
        PrerequisiteStatus.MISSING,
        PrerequisiteStatus.MALFORMED,
        PrerequisiteStatus.CLEANING,
        PrerequisiteStatus.UNCOMMITTED,
    }
)
_BLOCKED_PREREQ_STATUSES: Final[frozenset[PrerequisiteStatus]] = frozenset(
    {
        PrerequisiteStatus.FAILED,
        PrerequisiteStatus.CANCELLED,
    }
)


@dataclass(frozen=True, slots=True)
class PrerequisiteEvidence:
    """Immutable status evidence for one direct prerequisite Task."""

    task_id: TaskId
    status: PrerequisiteStatus
    reason: ReasonRef | None = None

    def __post_init__(self) -> None:
        if type(self.task_id) is not TaskId:
            raise ValidationError("invalid_task_id", "PrerequisiteEvidence.task_id must be a TaskId.")
        if type(self.status) is not PrerequisiteStatus:
            raise ValidationError("invalid_prerequisite_status", "status must be a PrerequisiteStatus.")
        if self.reason is not None and type(self.reason) is not ReasonRef:
            raise ValidationError("invalid_reason", "PrerequisiteEvidence.reason must be a ReasonRef or None.")


# ---------------------------------------------------------------------------
# Worker Quota and Gather Policy Functions (G-01..G-18)
# ---------------------------------------------------------------------------


def fits_worker_gpu_limit(requested: int, limit: int | None, *, used: int = 0) -> bool:
    """Compare candidate GPU demand against an inclusive Worker Group quota."""
    req = require_strict_int(requested, "requested", min_value=0)
    current = require_strict_int(used, "used", min_value=0)
    if limit is None:
        return True
    cap = require_strict_int(limit, "limit", min_value=0)
    return current + req <= cap


def compute_usable_gpus(
    machine_view: MachineView,
    *,
    target_task_id: TaskId | None = None,
    requested_gpus: int = 0,
) -> tuple[int, int, int]:
    """Compute ``(c_structural, c_ext, u_usable)`` from a ``MachineView``.

    When ``machine_view.provisional_offer_deducted`` matches ``(target_task_id, requested_gpus)``,
    the deducted provisional offer is added back (capped at ``c_ext``) to prevent double-counting.
    """
    if type(machine_view) is not MachineView:
        raise ValidationError("invalid_machine_view", "machine_view must be a MachineView.")
    if target_task_id is not None and type(target_task_id) is not TaskId:
        raise ValidationError("invalid_task_id", "target_task_id must be a TaskId or None.")
    req = require_strict_int(requested_gpus, "requested_gpus", min_value=0)

    visible = frozenset(machine_view.visible_gpus)
    draining = frozenset(machine_view.draining_gpus)
    if machine_view.external_vram_policy is ExternalVramPolicy.SKIP_BUSY:
        busy = frozenset(machine_view.external_busy_gpus)
    else:
        busy = frozenset()

    c_structural = len(visible - draining)
    c_ext = len(visible - draining - busy)

    if machine_view.reserved_gpus:
        reserved = frozenset(machine_view.reserved_gpus)
        base_u = len(visible - draining - reserved - busy)
    else:
        base_u = min(c_ext, machine_view.unreserved_gpu_capacity)

    u_for_target = base_u
    if (
        machine_view.provisional_offer_deducted
        and target_task_id is not None
        and machine_view.provisional_offer_task_id == target_task_id
        and machine_view.provisional_offer_gpus == req
    ):
        u_for_target = min(c_ext, base_u + machine_view.provisional_offer_gpus)

    return (c_structural, c_ext, u_for_target)


def evaluate_gather_policy(
    machine_view: MachineView,
    *,
    requested_gpus: int,
    group_gpu_usage: int = 0,
    group_gpu_limit: int | None = None,
    target_task_id: TaskId | None = None,
    target_group_name: GroupName | None = None,
    target_structurally_infeasible: bool = False,
    authority_known: bool = True,
) -> GatherPolicyDecision:
    """Evaluate the normative Gather capacity and per-Worker Group quota decision table."""
    if type(machine_view) is not MachineView:
        raise ValidationError("invalid_machine_view", "machine_view must be a MachineView.")
    req = require_strict_int(requested_gpus, "requested_gpus", min_value=1)
    usage = require_strict_int(group_gpu_usage, "group_gpu_usage", min_value=0)
    limit = None if group_gpu_limit is None else require_strict_int(group_gpu_limit, "group_gpu_limit", min_value=0)
    if target_task_id is not None and type(target_task_id) is not TaskId:
        raise ValidationError("invalid_task_id", "target_task_id must be a TaskId or None.")
    if target_group_name is not None and type(target_group_name) is not GroupName:
        raise ValidationError("invalid_group_name", "target_group_name must be a GroupName or None.")
    infeasible = require_strict_bool(target_structurally_infeasible, "target_structurally_infeasible")
    known = require_strict_bool(authority_known, "authority_known")

    # G-17: Unknown, stale, or missing evidence always fails closed as UNRESOLVED.
    if (
        not known
        or machine_view.is_stale
        or not machine_view.is_lane_capacity_known("gpu")
        or not machine_view.group_usage_known
    ):
        return GatherPolicyDecision(
            state=GatherPolicyState.UNRESOLVED,
            primary_demand=PrimaryDemandState.UNRESOLVED,
            quiescence=QuiescenceState.PENDING,
            barrier_active=True,
            target_runnable=False,
            c_structural=0,
            c_ext=0,
            u_usable=0,
            requested_gpus=req,
            group_gpu_usage=usage,
            group_gpu_limit=limit,
            target_task_id=target_task_id,
            target_group_name=target_group_name,
            reason=_REASON_UNRESOLVED_EVIDENCE,
        )

    c_structural, c_ext, u_usable = compute_usable_gpus(
        machine_view,
        target_task_id=target_task_id,
        requested_gpus=req,
    )

    if infeasible or c_structural < req or not fits_worker_gpu_limit(req, limit):
        return GatherPolicyDecision(
            state=GatherPolicyState.PERMANENTLY_INFEASIBLE,
            primary_demand=PrimaryDemandState.NO_PRIMARY_DEMAND,
            quiescence=QuiescenceState.QUIESCENT,
            barrier_active=False,
            target_runnable=False,
            c_structural=c_structural,
            c_ext=c_ext,
            u_usable=u_usable,
            requested_gpus=req,
            group_gpu_usage=usage,
            group_gpu_limit=limit,
            target_task_id=target_task_id,
            target_group_name=target_group_name,
            reason=_REASON_PERMANENTLY_INFEASIBLE,
            maintenance_hint=_REASON_GATHER_RELEASED_INFEASIBLE,
        )

    if c_ext < req:
        return GatherPolicyDecision(
            state=GatherPolicyState.EXTERNAL_VRAM_SUSPENDED,
            primary_demand=PrimaryDemandState.NO_PRIMARY_DEMAND,
            quiescence=QuiescenceState.QUIESCENT,
            barrier_active=False,
            target_runnable=False,
            c_structural=c_structural,
            c_ext=c_ext,
            u_usable=u_usable,
            requested_gpus=req,
            group_gpu_usage=usage,
            group_gpu_limit=limit,
            target_task_id=target_task_id,
            target_group_name=target_group_name,
            reason=_REASON_EXTERNAL_VRAM_HOLD,
        )

    if not fits_worker_gpu_limit(req, limit, used=usage):
        return GatherPolicyDecision(
            state=GatherPolicyState.LOCAL_QUOTA_DRAINING,
            primary_demand=PrimaryDemandState.PRIMARY_DEMAND,
            quiescence=QuiescenceState.PENDING,
            barrier_active=True,
            target_runnable=False,
            c_structural=c_structural,
            c_ext=c_ext,
            u_usable=u_usable,
            requested_gpus=req,
            group_gpu_usage=usage,
            group_gpu_limit=limit,
            target_task_id=target_task_id,
            target_group_name=target_group_name,
            reason=_REASON_GROUP_GPU_LIMIT,
        )

    if u_usable < req:
        return GatherPolicyDecision(
            state=GatherPolicyState.ACCUMULATING,
            primary_demand=PrimaryDemandState.PRIMARY_DEMAND,
            quiescence=QuiescenceState.PENDING,
            barrier_active=True,
            target_runnable=False,
            c_structural=c_structural,
            c_ext=c_ext,
            u_usable=u_usable,
            requested_gpus=req,
            group_gpu_usage=usage,
            group_gpu_limit=limit,
            target_task_id=target_task_id,
            target_group_name=target_group_name,
            reason=_REASON_WAITING_GPUS,
        )

    return GatherPolicyDecision(
        state=GatherPolicyState.RUNNABLE,
        primary_demand=PrimaryDemandState.PRIMARY_DEMAND,
        quiescence=QuiescenceState.PENDING,
        barrier_active=True,
        target_runnable=True,
        c_structural=c_structural,
        c_ext=c_ext,
        u_usable=u_usable,
        requested_gpus=req,
        group_gpu_usage=usage,
        group_gpu_limit=limit,
        target_task_id=target_task_id,
        target_group_name=target_group_name,
        reason=_REASON_ACTIVE_GATHER_TARGET,
    )


def evaluate_gather_competitor_admission(
    decision: GatherPolicyDecision,
    *,
    competitor_gpus: int,
    same_group: bool,
    machine_view: MachineView | None = None,
    competitor_task_id: TaskId | None = None,
) -> GatherCompetitorDecision:
    """Decide whether a competing Task of width ``competitor_gpus`` is admitted."""
    if type(decision) is not GatherPolicyDecision:
        raise ValidationError("invalid_gather_decision", "decision must be a GatherPolicyDecision.")
    comp_gpus = require_strict_int(competitor_gpus, "competitor_gpus", min_value=0)
    is_same_group = require_strict_bool(same_group, "same_group")
    if machine_view is not None and type(machine_view) is not MachineView:
        raise ValidationError("invalid_machine_view", "machine_view must be a MachineView or None.")
    if competitor_task_id is not None and type(competitor_task_id) is not TaskId:
        raise ValidationError("invalid_task_id", "competitor_task_id must be a TaskId or None.")

    # G-09: CPU-only Tasks are unconditionally exempt from GPU Gather barriers.
    if comp_gpus == 0:
        return GatherCompetitorDecision(allowed=True)

    if decision.state is GatherPolicyState.PERMANENTLY_INFEASIBLE:
        return GatherCompetitorDecision(allowed=True)

    if decision.state is GatherPolicyState.UNRESOLVED:
        return GatherCompetitorDecision(allowed=False, reason=_REASON_GATHER_UNRESOLVED)

    offer_already_deducted = (
        machine_view is not None
        and machine_view.provisional_offer_deducted
        and competitor_task_id is not None
        and machine_view.provisional_offer_task_id == competitor_task_id
        and machine_view.provisional_offer_gpus == comp_gpus
    )
    remaining_u = decision.u_usable if offer_already_deducted else decision.u_usable - comp_gpus

    if decision.state is GatherPolicyState.EXTERNAL_VRAM_SUSPENDED:
        if remaining_u >= 0:
            return GatherCompetitorDecision(allowed=True)
        return GatherCompetitorDecision(allowed=False, reason=_REASON_WAITING_GPUS)

    if decision.state is GatherPolicyState.LOCAL_QUOTA_DRAINING:
        if is_same_group:
            return GatherCompetitorDecision(
                allowed=False,
                reason=_REASON_HELD_BY_GATHER,
                held_by_task_id=decision.target_task_id,
            )
        if remaining_u >= decision.requested_gpus:
            return GatherCompetitorDecision(allowed=True)
        return GatherCompetitorDecision(
            allowed=False,
            reason=_REASON_HELD_BY_GATHER,
            held_by_task_id=decision.target_task_id,
        )

    if decision.state is GatherPolicyState.ACCUMULATING:
        return GatherCompetitorDecision(
            allowed=False,
            reason=_REASON_HELD_BY_GATHER,
            held_by_task_id=decision.target_task_id,
        )

    # RUNNABLE: allow surplus competitor iff remaining_u >= W and (if same group) A + w + W <= L.
    if remaining_u < decision.requested_gpus or (
        is_same_group
        and not fits_worker_gpu_limit(
            decision.requested_gpus + comp_gpus,
            decision.group_gpu_limit,
            used=decision.group_gpu_usage,
        )
    ):
        return GatherCompetitorDecision(
            allowed=False,
            reason=_REASON_HELD_BY_GATHER,
            held_by_task_id=decision.target_task_id,
        )
    return GatherCompetitorDecision(allowed=True)


# ---------------------------------------------------------------------------
# Placement, Eligibility, and Dispatch Policies
# ---------------------------------------------------------------------------


def _require_task(task: object) -> TaskRecord:
    if type(task) is not TaskRecord:
        raise ValidationError("invalid_task_record", "task must be a TaskRecord.")
    return task


def _require_machine(machine: object) -> MachineName:
    if type(machine) is not MachineName:
        raise ValidationError("invalid_machine_name", "machine must be a MachineName.")
    return machine


def _require_optional_group(group: object) -> GroupRecord | None:
    if group is not None and type(group) is not GroupRecord:
        raise ValidationError("invalid_group_record", "group must be a GroupRecord or None.")
    return group


def _placement_allows_machine(task: TaskRecord, machine: MachineName) -> bool:
    if task.placement.mode is PlacementMode.GROUP:
        return True
    return machine in task.placement.machines


def task_local_scheduling_block(task: TaskRecord) -> ReasonRef | None:
    """Return a canonical block reason from loaded Task fields, or ``None`` if locally schedulable."""
    checked = _require_task(task)
    if checked.phase is not TaskPhase.QUEUED:
        return _REASON_NOT_QUEUED
    if checked.active_claim is not None:
        return _REASON_ACTIVE_CLAIM
    if checked.control.cleanup_operation_id is not None:
        return _REASON_CLEANUP_IN_PROGRESS
    if checked.control.cancel_requested:
        return _REASON_CANCELLATION_PENDING
    if checked.scheduling.paused:
        return _REASON_TASK_PAUSED
    return None


def is_ready_queue_member(task: TaskRecord) -> bool:
    """Return True iff ``task`` is an active, unpaused, unclaimed member of the ready queue."""
    return task_local_scheduling_block(task) is None


def task_gather_blocks_machine(task: TaskRecord, machine: MachineName) -> bool:
    """Return True iff ``task`` holds a Gather overlay targeting a different machine."""
    checked = _require_task(task)
    target = _require_machine(machine)
    gather = checked.scheduling.gather
    return gather is not None and gather.target_machine != target


def task_machine_matches(task: TaskRecord, machine: MachineName) -> bool:
    """Return True iff durable placement and any active Gather overlay permit ``machine``."""
    checked = _require_task(task)
    target = _require_machine(machine)
    if task_gather_blocks_machine(checked, target):
        return False
    return _placement_allows_machine(checked, target)


def group_worker_admits(
    worker: WorkerMember,
    *,
    requested_gpus: int,
    group_gpu_usage: int = 0,
) -> ReasonRef | None:
    """Return ``None`` if an active Worker admits ``requested_gpus`` under ``group_gpu_usage``."""
    if type(worker) is not WorkerMember:
        raise ValidationError("invalid_worker_member", "worker must be a WorkerMember.")
    req = require_strict_int(requested_gpus, "requested_gpus", min_value=0)
    usage = require_strict_int(group_gpu_usage, "group_gpu_usage", min_value=0)
    if worker.state is not WorkerState.ACTIVE:
        return _REASON_WORKER_NOT_ACTIVE
    if req > 0 and not fits_worker_gpu_limit(req, worker.gpu_limit_gpus, used=usage):
        return _REASON_WORKER_GPU_LIMIT_EXCEEDED
    return None


def validate_candidate_group_worker(
    task: TaskRecord,
    group: GroupRecord | None,
    machine: MachineName,
) -> ReasonRef | None:
    """Validate Group membership, dispatch state, Worker state, placement, and static width."""
    checked_task = _require_task(task)
    checked_group = _require_optional_group(group)
    checked_machine = _require_machine(machine)

    if checked_task.group_name is None:
        if checked_group is not None:
            return _REASON_GROUP_MISMATCH
        return None if task_machine_matches(checked_task, checked_machine) else _REASON_PLACEMENT_MISMATCH

    if checked_group is None or checked_group.name != checked_task.group_name:
        return _REASON_GROUP_CHANGED
    if checked_group.dispatch_state is not GroupDispatchState.ACTIVE:
        return _REASON_GROUP_NOT_ACTIVE
    worker = checked_group.workers.get(checked_machine)
    if worker is None:
        return _REASON_WORKER_MISSING
    if worker.state is not WorkerState.ACTIVE:
        return _REASON_WORKER_NOT_ACTIVE
    if not task_machine_matches(checked_task, checked_machine):
        return _REASON_PLACEMENT_MISMATCH
    if checked_task.spec.requested_gpus > 0 and not fits_worker_gpu_limit(
        checked_task.spec.requested_gpus,
        worker.gpu_limit_gpus,
    ):
        return _REASON_WORKER_GPU_LIMIT_EXCEEDED
    return None


def dispatch_blocker(
    task: TaskRecord,
    machine: MachineName,
    *,
    group: GroupRecord | None = None,
    group_gpu_usage: int = 0,
) -> ReasonRef | None:
    """Evaluate dispatch-time eligibility across local state, placement, Gather, and Group Worker."""
    checked_task = _require_task(task)
    checked_machine = _require_machine(machine)
    checked_group = _require_optional_group(group)
    usage = require_strict_int(group_gpu_usage, "group_gpu_usage", min_value=0)

    local_block = task_local_scheduling_block(checked_task)
    if local_block is not None:
        return local_block
    if not task_machine_matches(checked_task, checked_machine):
        return _REASON_PLACEMENT_MISMATCH
    if checked_group is not None:
        if checked_task.group_name is not None and checked_group.name != checked_task.group_name:
            return _REASON_GROUP_CHANGED
        if checked_group.dispatch_state is not GroupDispatchState.ACTIVE:
            return _REASON_GROUP_NOT_ACTIVE
        worker = checked_group.workers.get(checked_machine)
        if worker is None:
            return _REASON_WORKER_MISSING
        return group_worker_admits(
            worker,
            requested_gpus=checked_task.spec.requested_gpus,
            group_gpu_usage=usage,
        )
    return None


def post_transition_eligibility(
    task: TaskRecord,
    group_after_change: GroupRecord,
    *,
    exclude_machine: MachineName | None = None,
) -> bool:
    """Return True iff durable placement retains at least one eligible active Worker.

    Deliberately ignores transient ``task.scheduling.gather`` overlays so Worker removal
    cannot be misled by an in-flight Gather targeting a different machine.
    """
    checked_task = _require_task(task)
    if type(group_after_change) is not GroupRecord:
        raise ValidationError("invalid_group_record", "group_after_change must be a GroupRecord.")
    excluded = None if exclude_machine is None else _require_machine(exclude_machine)

    width = checked_task.spec.requested_gpus
    for name, worker in group_after_change.workers.items():
        if excluded is not None and name == excluded:
            continue
        if worker.state is not WorkerState.ACTIVE:
            continue
        if not _placement_allows_machine(checked_task, name):
            continue
        if width == 0 or fits_worker_gpu_limit(width, worker.gpu_limit_gpus):
            return True
    return False


def ranked_worker_error(
    task: TaskRecord,
    group: GroupRecord | None,
    machine: MachineName,
) -> ReasonRef | None:
    """Validate that pinned machines belong to ``group`` and at least one target fits ``task``."""
    checked_task = _require_task(task)
    checked_group = _require_optional_group(group)
    checked_machine = _require_machine(machine)

    if checked_task.group_name is None:
        if checked_group is not None:
            return _REASON_INVALID_GROUP_WORKER
        if checked_task.placement.mode is PlacementMode.MACHINES and checked_machine in checked_task.placement.machines:
            return None
        return _REASON_INVALID_GROUP_WORKER

    if checked_group is None or checked_group.name != checked_task.group_name:
        return _REASON_INVALID_GROUP_WORKER

    if checked_task.placement.mode is PlacementMode.GROUP:
        if not checked_group.workers or checked_machine not in checked_group.workers:
            return _REASON_INVALID_GROUP_WORKER
        targets = tuple(checked_group.workers.values())
    else:
        for pinned in checked_task.placement.machines:
            if pinned not in checked_group.workers:
                return _REASON_INVALID_GROUP_WORKER
        targets = tuple(checked_group.workers[pinned] for pinned in checked_task.placement.machines)

    requested = checked_task.spec.requested_gpus
    for worker in targets:
        if requested == 0 or fits_worker_gpu_limit(requested, worker.gpu_limit_gpus):
            return None
    return _REASON_WORKER_GPU_LIMIT_EXCEEDED


# ---------------------------------------------------------------------------
# Ready Bucket Addressing
# ---------------------------------------------------------------------------


def bucket_address_for_task(task: TaskRecord) -> BucketAddress:
    """Derive the canonical ``BucketAddress`` for a ranked ``TaskRecord``."""
    checked = _require_task(task)
    lane = checked.spec.lane
    width = checked.spec.width
    mode = checked.placement.mode
    machines = checked.placement.machines

    if checked.group_name is not None:
        owner_key = f"group.{checked.group_name.value}"
        if mode is PlacementMode.GROUP:
            return BucketAddress(owner_key=owner_key, eligibility_key="pool", lane=lane, width=width)
        if len(machines) == 1:
            return BucketAddress(
                owner_key=owner_key,
                eligibility_key=f"pin.{machines[0].value}",
                lane=lane,
                width=width,
            )
        sub_id = machine_subset_id(machines)
        return BucketAddress(
            owner_key=owner_key,
            eligibility_key=f"subset.{sub_id}",
            lane=lane,
            width=width,
            subset_machines=machines,
        )

    if len(machines) == 1:
        return BucketAddress(
            owner_key=f"machine.{machines[0].value}",
            eligibility_key=f"pin.{machines[0].value}",
            lane=lane,
            width=width,
        )
    sub_id = machine_subset_id(machines)
    return BucketAddress(
        owner_key="standalone",
        eligibility_key=f"subset.{sub_id}",
        lane=lane,
        width=width,
        subset_machines=machines,
    )


def parse_bucket_key(bucket_key: str) -> BucketAddress:
    """Parse ``'<owner_key>/<eligibility_key>.<lane>.<width>'`` strictly into a ``BucketAddress``."""
    if type(bucket_key) is not str or "/" not in bucket_key:
        raise ValidationError("invalid_bucket_key", f"Invalid bucket_key: {bucket_key!r}.")
    owner_key, bucket_name = bucket_key.split("/", 1)
    if "/" in bucket_name:
        raise ValidationError("invalid_bucket_key", f"Invalid bucket_key: {bucket_key!r}.")

    is_group_owner = False
    if owner_key == "standalone":
        pass
    elif owner_key.startswith("group."):
        GroupName(owner_key.removeprefix("group."))
        is_group_owner = True
    elif owner_key.startswith("machine."):
        MachineName(owner_key.removeprefix("machine."))
    else:
        raise ValidationError("invalid_bucket_key", f"Invalid bucket owner_key: {owner_key!r}.")

    parts = bucket_name.rsplit(".", 2)
    if len(parts) != 3:
        raise ValidationError("invalid_bucket_key", f"Invalid bucket_name: {bucket_name!r}.")
    eligibility_key, raw_lane, width_str = parts

    if eligibility_key == "pool":
        if not is_group_owner:
            raise ValidationError("invalid_bucket_key", "pool eligibility requires a group.<name> owner_key.")
    elif eligibility_key.startswith("pin."):
        MachineName(eligibility_key.removeprefix("pin."))
    elif eligibility_key.startswith("subset."):
        require_hex_token(eligibility_key.removeprefix("subset."), "subset_id", min_length=12)
    else:
        raise ValidationError("invalid_bucket_key", f"Invalid bucket eligibility_key: {eligibility_key!r}.")

    if raw_lane not in {Lane.GPU.value, Lane.CPU.value}:
        raise ValidationError("invalid_bucket_key", f"Invalid bucket lane: {raw_lane!r}.")
    if _WIDTH_RE.fullmatch(width_str) is None:
        raise ValidationError("invalid_bucket_key", f"Invalid bucket width: {width_str!r}.")
    width = int(width_str, 10)
    return BucketAddress(
        owner_key=owner_key,
        eligibility_key=eligibility_key,
        lane=Lane(raw_lane),
        width=width,
    )


def bucket_matches_machine(
    bucket: BucketAddress,
    machine: MachineName,
    *,
    group: GroupRecord | None = None,
) -> bool:
    """Return True iff ``bucket`` can serve tasks eligible to run on ``machine``."""
    if type(bucket) is not BucketAddress:
        raise ValidationError("invalid_bucket_address", "bucket must be a BucketAddress.")
    target = _require_machine(machine)
    checked_group = _require_optional_group(group)

    owner_key = bucket.owner_key
    is_group_owner = False
    if owner_key.startswith("group."):
        is_group_owner = True
        if checked_group is None or f"group.{checked_group.name.value}" != owner_key:
            return False
        if checked_group.dispatch_state is not GroupDispatchState.ACTIVE:
            return False
        worker = checked_group.workers.get(target)
        if worker is None or worker.state is not WorkerState.ACTIVE:
            return False
        if bucket.lane is Lane.GPU and not fits_worker_gpu_limit(bucket.width, worker.gpu_limit_gpus):
            return False
    elif owner_key.startswith("machine."):
        if owner_key != f"machine.{target.value}":
            return False
    elif owner_key == "standalone":
        pass
    else:
        return False

    eligibility_key = bucket.eligibility_key
    if eligibility_key == "pool":
        return is_group_owner
    if eligibility_key.startswith("pin."):
        return eligibility_key == f"pin.{target.value}"
    if eligibility_key.startswith("subset."):
        return target in bucket.subset_machines
    return False


# ---------------------------------------------------------------------------
# Ranking, First-Fit Selection, External VRAM Ordering, Dependency Gate
# ---------------------------------------------------------------------------


_GROUP_PRIORITY_BANDS: Final[dict[GroupPriority, int]] = {
    GroupPriority.HIGH: 1,
    GroupPriority.NORMAL: 2,
    GroupPriority.LOW: 3,
}
_GROUP_PRIORITY_BY_VALUE: Final[dict[str, GroupPriority]] = {member.value: member for member in GroupPriority}


def _normalize_group_priority(group_priority: GroupPriority | str) -> GroupPriority:
    if type(group_priority) is GroupPriority:
        return group_priority
    if type(group_priority) is str and group_priority in _GROUP_PRIORITY_BY_VALUE:
        return _GROUP_PRIORITY_BY_VALUE[group_priority]
    raise ValidationError(
        "invalid_group_priority",
        f"group_priority must be GroupPriority or one of 'low'|'normal'|'high', got {group_priority!r}.",
    )


def admission_role_rank(role: AdmissionRole) -> int:
    """Return the canonical admission-role sort rank (0=primary, 1=borrow)."""
    if type(role) is not AdmissionRole:
        raise ValidationError("invalid_admission_role", "role must be an AdmissionRole.")
    return 0 if role is AdmissionRole.PRIMARY else 1


def priority_band(group_priority: GroupPriority | str, *, expedited: bool = False) -> int:
    """Return the canonical scheduling band (0=expedited, 1=high, 2=normal, 3=low)."""
    is_expedited = require_strict_bool(expedited, "expedited")
    normalized = _normalize_group_priority(group_priority)
    return 0 if is_expedited else _GROUP_PRIORITY_BANDS[normalized]


def effective_priority_label(group_priority: GroupPriority | str, *, expedited: bool = False) -> EffectivePriority:
    """Return the canonical effective priority label for a task."""
    is_expedited = require_strict_bool(expedited, "expedited")
    normalized = _normalize_group_priority(group_priority)
    if is_expedited:
        return "expedited"
    return normalized.value  # type: ignore[return-value]


def candidate_sort_key(candidate: Candidate) -> SelectionKey:
    """Return the strict total-order sort key ``(role_rank, priority_band, queue_rank, task_id)``."""
    if type(candidate) is not Candidate:
        raise ValidationError("invalid_candidate", "candidate must be a Candidate.")
    return (
        admission_role_rank(candidate.admission_role),
        candidate.priority_band,
        candidate.queue_rank,
        candidate.task_id.value,
    )


def allocate_rank_block(
    current_min: int,
    current_max: int,
    count: int,
    *,
    position: Literal["front", "back"],
) -> tuple[tuple[int, ...], int, int]:
    """Allocate a contiguous rank interval at the front or back of ``[current_min, current_max]``."""
    low = require_strict_int(current_min, "current_min")
    high = require_strict_int(current_max, "current_max")
    if low > high:
        raise ValidationError("invalid_rank_bounds", f"current_min ({low}) must be <= current_max ({high}).")
    n = require_strict_int(count, "count", min_value=1)
    if type(position) is not str or position not in {"front", "back"}:
        raise ValidationError("invalid_rank_position", f"position must be 'front' or 'back', got {position!r}.")

    if position == "front":
        start = low - n
        return (tuple(range(start, low)), start, high)
    start = high + 1
    new_max = high + n
    return (tuple(range(start, new_max + 1)), low, new_max)


def first_fit_select(
    candidates: Sequence[Candidate],
    *,
    free_gpu_capacity: int,
    free_cpu_capacity: int,
    machine_view: MachineView | None = None,
    gather_decision: GatherPolicyDecision | None = None,
) -> Candidate | None:
    """Select the first fitting candidate in strict ``(role_rank, priority_band, queue_rank, task_id)`` order.

    A wide task that exceeds free capacity never blocks narrower subsequent candidates
    unless an active ``gather_decision`` barrier blocks competing GPU demand.
    """
    if isinstance(candidates, (str, bytes, bytearray, Mapping)) or not isinstance(candidates, Sequence):
        raise ValidationError("invalid_candidates", "candidates must be a sequence of Candidate.")
    checked_candidates: list[Candidate] = []
    for item in candidates:
        if type(item) is not Candidate:
            raise ValidationError("invalid_candidate", "candidates entries must be Candidate instances.")
        checked_candidates.append(item)
    free_gpus = require_strict_int(free_gpu_capacity, "free_gpu_capacity", min_value=0)
    free_cpus = require_strict_int(free_cpu_capacity, "free_cpu_capacity", min_value=0)
    if machine_view is not None and type(machine_view) is not MachineView:
        raise ValidationError("invalid_machine_view", "machine_view must be a MachineView or None.")
    if gather_decision is not None and type(gather_decision) is not GatherPolicyDecision:
        raise ValidationError("invalid_gather_decision", "gather_decision must be a GatherPolicyDecision or None.")

    target_group_known = False
    effective_target_group: GroupName | None = None
    has_binding_group_quota = False
    if gather_decision is not None:
        has_binding_group_quota = (
            gather_decision.group_gpu_limit is not None
            or gather_decision.state is GatherPolicyState.LOCAL_QUOTA_DRAINING
        )
        if gather_decision.target_group_name is not None:
            effective_target_group = gather_decision.target_group_name
            target_group_known = True
        elif gather_decision.target_task_id is not None:
            for item in checked_candidates:
                if item.task_id == gather_decision.target_task_id:
                    effective_target_group = item.group_name
                    target_group_known = True
                    break

    for candidate in sorted(checked_candidates, key=candidate_sort_key):
        if candidate.lane is Lane.GPU:
            if candidate.requested_gpus > free_gpus:
                continue
            if candidate.gpu_limit_gpus is not None:
                used = (
                    machine_view.group_gpu_usage.get(candidate.group_name, 0)
                    if machine_view is not None and candidate.group_name is not None
                    else 0
                )
                if not fits_worker_gpu_limit(candidate.requested_gpus, candidate.gpu_limit_gpus, used=used):
                    continue
            if gather_decision is not None:
                if gather_decision.target_task_id is not None and candidate.task_id == gather_decision.target_task_id:
                    if not gather_decision.target_runnable:
                        continue
                else:
                    if target_group_known:
                        same_group = (
                            candidate.group_name is not None
                            and effective_target_group is not None
                            and candidate.group_name == effective_target_group
                        )
                    else:
                        # Fail closed when target group is unknown under an active quota constraint.
                        same_group = has_binding_group_quota and candidate.group_name is not None
                    comp = evaluate_gather_competitor_admission(
                        gather_decision,
                        competitor_gpus=candidate.requested_gpus,
                        same_group=same_group,
                        machine_view=machine_view,
                        competitor_task_id=candidate.task_id,
                    )
                    if not comp.allowed:
                        continue
            return candidate

        # CPU lane: unconditionally exempt from GPU Gather barriers (G-09).
        if candidate.requested_cpus <= free_cpus:
            return candidate

    return None


def order_free_gpus_by_external_vram(
    free_gpu_ids: Sequence[int],
    *,
    busy_gpu_ids: Collection[int],
    policy: ExternalVramPolicy,
    telemetry_available: bool,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Order or filter free GPU indices according to external VRAM policy, preserving input order.

    Returns ``(preferred_gpu_ids, excluded_busy_gpu_ids)``.
    """
    if isinstance(free_gpu_ids, (str, bytes, bytearray, Mapping)) or not isinstance(free_gpu_ids, Sequence):
        raise ValidationError("invalid_gpu_ids", "free_gpu_ids must be a sequence of nonnegative ints.")
    if isinstance(busy_gpu_ids, (str, bytes, bytearray, Mapping)) or not isinstance(busy_gpu_ids, Collection):
        raise ValidationError("invalid_gpu_ids", "busy_gpu_ids must be a collection of nonnegative ints.")
    if type(policy) is not ExternalVramPolicy:
        raise ValidationError("invalid_external_vram_policy", "policy must be an ExternalVramPolicy.")
    available = require_strict_bool(telemetry_available, "telemetry_available")

    ordered_free = tuple(require_strict_int(gpu_id, "free_gpu_id", min_value=0) for gpu_id in free_gpu_ids)
    busy_set = frozenset(require_strict_int(gpu_id, "busy_gpu_id", min_value=0) for gpu_id in busy_gpu_ids)

    if policy is ExternalVramPolicy.IGNORE or not available:
        return (ordered_free, ())

    clean = tuple(gpu_id for gpu_id in ordered_free if gpu_id not in busy_set)
    busy = tuple(gpu_id for gpu_id in ordered_free if gpu_id in busy_set)
    if policy is ExternalVramPolicy.SKIP_BUSY:
        return (clean, busy)
    return (clean + busy, ())


def evaluate_dependency_gate(prerequisites: Mapping[TaskId, PrerequisiteEvidence]) -> DependencyGate:
    """Evaluate the four-level dependency readiness gate: ``INVALID > BLOCKED > WAITING > READY``."""
    if not isinstance(prerequisites, Mapping):
        raise ValidationError("invalid_prerequisites", "prerequisites must be a Mapping of TaskId to evidence.")
    validated: dict[TaskId, PrerequisiteEvidence] = {}
    for task_id, evidence in prerequisites.items():
        if type(task_id) is not TaskId:
            raise ValidationError("invalid_task_id", "prerequisites keys must be TaskId instances.")
        if type(evidence) is not PrerequisiteEvidence:
            raise ValidationError(
                "invalid_prerequisite_evidence",
                "prerequisites values must be PrerequisiteEvidence instances.",
            )
        if evidence.task_id != task_id:
            raise ValidationError(
                "prerequisite_task_mismatch",
                f"prerequisites key {task_id.value!r} does not match evidence.task_id {evidence.task_id.value!r}.",
            )
        validated[task_id] = evidence

    if not validated:
        return DependencyGate(state=DependencyGateState.READY)

    invalid: list[ReasonRef] = []
    blocked: list[ReasonRef] = []
    waiting: list[ReasonRef] = []
    for task_id in sorted(validated):
        evidence = validated[task_id]
        status = evidence.status
        if status is PrerequisiteStatus.SUCCEEDED:
            continue
        reason = evidence.reason if evidence.reason is not None else ReasonRef(_DEPENDENCY_NS, status.value)
        if status in _INVALID_PREREQ_STATUSES:
            invalid.append(reason)
        elif status in _BLOCKED_PREREQ_STATUSES:
            blocked.append(reason)
        else:
            waiting.append(reason)

    if invalid:
        return DependencyGate(state=DependencyGateState.INVALID, reasons=tuple(invalid))
    if blocked:
        return DependencyGate(state=DependencyGateState.BLOCKED, reasons=tuple(blocked))
    if waiting:
        return DependencyGate(state=DependencyGateState.WAITING, reasons=tuple(waiting))
    return DependencyGate(state=DependencyGateState.READY)


def reduce_dependency_gate_state(
    current: DependencyGateState,
    status: PrerequisiteStatus,
) -> DependencyGateState:
    """Fold one prerequisite ``status`` into an aggregate ``DependencyGateState``."""
    if type(current) is not DependencyGateState:
        raise ValidationError("invalid_dependency_gate_state", "current must be a DependencyGateState.")
    if type(status) is not PrerequisiteStatus:
        raise ValidationError("invalid_prerequisite_status", "status must be a PrerequisiteStatus.")
    if current is DependencyGateState.INVALID or status in _INVALID_PREREQ_STATUSES:
        return DependencyGateState.INVALID
    if current is DependencyGateState.BLOCKED or status in _BLOCKED_PREREQ_STATUSES:
        return DependencyGateState.BLOCKED
    if current is DependencyGateState.WAITING or status is not PrerequisiteStatus.SUCCEEDED:
        return DependencyGateState.WAITING
    return DependencyGateState.READY


# ---------------------------------------------------------------------------
# LaunchIntent Evidence Encoding Budget (Shared Single Source of Truth)
# ---------------------------------------------------------------------------

EVIDENCE_MAX_BYTES: Final[int] = 65_536
WINNER_PROOF_NONCE_MAX_BYTES: Final[int] = 128

_MAX_INT_DIGITS_ESTIMATE: Final[int] = 20  # covers unsigned 64-bit integers (max 20 decimal digits)
_MAX_UTC_TIMESTAMP_BYTES: Final[int] = 32  # e.g. "2026-12-31T23:59:59.999999+00:00"
_MAX_ID_JSON_BYTES: Final[int] = ProtocolBounds.MAX_IDENTIFIER_LENGTH + 2
_MAX_GPU_INDEX_TOKEN_BYTES: Final[int] = len(str(MAX_GPU_INDEX)) + 1  # digits + comma separator


def _canonical_json_str_bytes(value: str) -> int:
    """Return exact UTF-8 byte length of ``json.dumps(value, ensure_ascii=False)``."""
    total = 2  # surrounding double quotes
    for ch in value:
        code = ord(ch)
        if code in (0x08, 0x09, 0x0A, 0x0C, 0x0D, 0x22, 0x5C):
            total += 2  # \b, \t, \n, \f, \r, \", \\
        elif code < 0x20:
            total += 6  # \u00xx
        elif code < 0x80:
            total += 1
        elif code < 0x800:
            total += 2
        elif code < 0x10000:
            total += 3
        else:
            total += 4
    return total


def _json_object_overhead(fields: tuple[tuple[str, int], ...]) -> int:
    return 2 + max(0, len(fields) - 1) + sum(_canonical_json_str_bytes(k) + 1 + v for k, v in fields)


_CLAIMANT_MAX_BYTES: Final[int] = _json_object_overhead(
    (
        ("acquisition_id", _MAX_ID_JSON_BYTES),
        ("attempt_id", ProtocolBounds.TASK_ID_LENGTH + len("-attempt-") + _MAX_INT_DIGITS_ESTIMATE + 2),
        ("binding_gen", _MAX_ID_JSON_BYTES),
        ("boot_id", 36 + 2),
        ("fencing_token", _MAX_INT_DIGITS_ESTIMATE),
        ("host_id", _MAX_ID_JSON_BYTES),
        ("launch_id", _MAX_ID_JSON_BYTES),
        ("pid_ns", _MAX_INT_DIGITS_ESTIMATE),
        ("project_id", _MAX_ID_JSON_BYTES),
        ("runner_nonce", 64 + 2),
        ("runtime_id", 64 + 2),
        ("wrapper_pid", _MAX_INT_DIGITS_ESTIMATE),
        ("wrapper_start_ticks", _MAX_INT_DIGITS_ESTIMATE),
    )
)
_WINNER_PROOF_MAX_BYTES: Final[int] = _json_object_overhead(
    (
        ("cell_incarnation", _MAX_ID_JSON_BYTES),
        ("commit_nonce", WINNER_PROOF_NONCE_MAX_BYTES + 2),
        ("rev", _MAX_INT_DIGITS_ESTIMATE),
        ("tx_id", _MAX_ID_JSON_BYTES),
    )
)
_LAUNCH_INTENT_FIXED_OVERHEAD_BYTES: Final[int] = _json_object_overhead(
    (
        ("assigned_gpus", 2),  # []
        ("attempt_number", _MAX_INT_DIGITS_ESTIMATE),
        ("claimant", _CLAIMANT_MAX_BYTES),
        ("command", 2),  # []
        ("consume_winner_proof", _WINNER_PROOF_MAX_BYTES),
        ("created_at", _MAX_UTC_TIMESTAMP_BYTES + 2),
        ("is_cpu_only", 5),  # "false"
        ("kind", _canonical_json_str_bytes("intent")),
        ("schema_version", 1),  # "2"
        ("task_id", ProtocolBounds.TASK_ID_LENGTH + 2),
        ("working_directory", 0),  # quoted string added separately
    )
)


def estimate_launch_intent_max_bytes(
    command: Sequence[str],
    working_directory: str,
    *,
    requested_gpus: int = 0,
) -> int:
    """Return a provable worst-case canonical UTF-8 JSON size for ``LaunchIntentRecord``.

    Pure L0 calculation matching ``json.dumps(..., ensure_ascii=False, sort_keys=True,
    separators=(",", ":"))`` without importing ``json``. Assumes assigned GPU indices
    are strictly ``<= MAX_GPU_INDEX`` and cardinality matches ``requested_gpus``.
    """
    if isinstance(command, (str, bytes, bytearray)) or not isinstance(command, Sequence):
        raise ValidationError("invalid_command", "command must be a non-empty sequence of strings.")
    cmd = tuple(command)
    if not cmd:
        raise ValidationError("invalid_command", "command must not be empty.")
    if type(working_directory) is not str:
        raise ValidationError("invalid_working_directory", "working_directory must be a str.")
    gpus = require_strict_int(requested_gpus, "requested_gpus", min_value=0)

    cmd_bytes = sum(_canonical_json_str_bytes(token) for token in cmd) + max(0, len(cmd) - 1)
    workdir_bytes = _canonical_json_str_bytes(working_directory)
    gpu_bytes = 0 if gpus == 0 else (gpus * _MAX_GPU_INDEX_TOKEN_BYTES - 1)
    return _LAUNCH_INTENT_FIXED_OVERHEAD_BYTES + cmd_bytes + workdir_bytes + gpu_bytes


__all__ = (
    "EVIDENCE_MAX_BYTES",
    "MAX_GPU_INDEX",
    "WINNER_PROOF_NONCE_MAX_BYTES",
    "GatherCompetitorDecision",
    "GatherPolicyDecision",
    "GatherPolicyState",
    "PrerequisiteEvidence",
    "PrerequisiteStatus",
    "PrimaryDemandState",
    "QuiescenceState",
    "admission_role_rank",
    "allocate_rank_block",
    "bucket_address_for_task",
    "bucket_matches_machine",
    "candidate_sort_key",
    "compute_usable_gpus",
    "dispatch_blocker",
    "effective_priority_label",
    "estimate_launch_intent_max_bytes",
    "evaluate_dependency_gate",
    "evaluate_gather_competitor_admission",
    "evaluate_gather_policy",
    "first_fit_select",
    "fits_worker_gpu_limit",
    "group_worker_admits",
    "is_ready_queue_member",
    "order_free_gpus_by_external_vram",
    "parse_bucket_key",
    "post_transition_eligibility",
    "priority_band",
    "ranked_worker_error",
    "reduce_dependency_gate_state",
    "task_gather_blocks_machine",
    "task_local_scheduling_block",
    "task_machine_matches",
    "validate_candidate_group_worker",
)
