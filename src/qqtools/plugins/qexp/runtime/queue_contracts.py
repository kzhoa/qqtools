"""Shared runtime QueueProvider protocols, selection contexts, and typed outcomes."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Protocol, runtime_checkable

from .admission_contexts import LockedMutationContext, ProjectReadContext
from .work_budget import SliceBudget as WorkSliceBudget


@dataclass(frozen=True, slots=True)
class HealthFinding:
    """Structured read-only health finding for ready_v3 and rank authority."""

    code: str
    severity: Literal["error", "warning"]
    message: str
    path: str | None = None
    task_id: str | None = None
    details: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
        }
        if self.path is not None:
            payload["path"] = self.path
        if self.task_id is not None:
            payload["task_id"] = self.task_id
        if self.details is not None:
            payload["details"] = dict(self.details)
        return payload


def working_directory_reason(spec: Any) -> str | None:
    """Return the machine-local reason a TaskSpec working directory cannot be started."""
    root = Path(spec.working_directory)
    try:
        if not root.exists():
            return "missing"
        if not root.is_dir():
            return "not_directory"
        if not os.access(root, os.R_OK | os.X_OK):
            return "not_readable_or_searchable"
    except OSError:
        return "unreadable"
    return None


# QQTOOLS-COMPAT-0037: Bounded L1 v1.4.6-controller / v1.5.0-worker shim for initial empty legacy probe_state.
def is_initial_empty_legacy_probe_state(value: object) -> bool:
    """Return True iff *value* is an untouched initial legacy PrimaryProbeSession payload."""
    if not isinstance(value, Mapping) or "scheduling_model" in value:
        return False
    routes = value.get("routes")
    if not isinstance(routes, Mapping) or not routes or not set(routes).issubset({"shared", "home"}):
        return False
    if value.get("next_recheck_scope") is not None:
        return False
    pending = value.get("pending_scopes")
    if pending is not None and (
        not isinstance(pending, list | tuple)
        or len(pending) > 2
        or any(not isinstance(scope, str) or scope not in {"shared", "home"} for scope in pending)
        or len(set(pending)) != len(pending)
    ):
        return False
    for route in routes.values():
        if not isinstance(route, Mapping):
            return False
        if route.get("is_complete") is not False:
            return False
        if route.get("revision") not in (None, 0):
            return False
        if route.get("cursor") is not None:
            return False
        if route.get("recheck") is not None:
            return False
    return True


def _freeze_int_mapping(mapping: Mapping[str, int] | None) -> Mapping[str, int]:
    if not mapping:
        return MappingProxyType({})
    if isinstance(mapping, MappingProxyType):
        return mapping
    return MappingProxyType({str(k): int(v) for k, v in mapping.items()})


@dataclass(frozen=True, slots=True)
class SliceBudget:
    """Bounded traversal budget for a single read-only queue observation slice."""

    max_buckets: int = 64
    max_pages: int = 64
    max_entries: int = 512
    max_bytes: int = 16384


@dataclass(frozen=True, slots=True)
class SelectionContext:
    """Read-only selection context passed to QueueProvider.select_next."""

    machine_name: str
    lane: Literal["gpu", "cpu"]
    admission_role: Literal["primary", "borrow"]
    binding_generation: str | None
    free_capacity: int
    group_gpu_usage: Mapping[str, int] = field(default_factory=lambda: MappingProxyType({}))
    slice_budget: SliceBudget = field(default_factory=SliceBudget)
    work_budget: WorkSliceBudget | None = None

    def __post_init__(self) -> None:
        if self.lane not in ("gpu", "cpu"):
            raise ValueError(f"SelectionContext.lane must be 'gpu' or 'cpu', got {self.lane!r}.")
        if self.admission_role not in ("primary", "borrow"):
            raise ValueError(
                f"SelectionContext.admission_role must be 'primary' or 'borrow', got {self.admission_role!r}."
            )
        if self.free_capacity < 0:
            raise ValueError("SelectionContext.free_capacity must be non-negative.")
        object.__setattr__(self, "group_gpu_usage", _freeze_int_mapping(self.group_gpu_usage))


@dataclass(frozen=True, slots=True)
class MachineView:
    """Local machine resource snapshot produced by the machine executor/controller."""

    machine_name: str
    visible_gpus: tuple[int, ...] = ()
    draining_gpus: tuple[int, ...] = ()
    external_busy_gpus: tuple[int, ...] = ()
    unreserved_gpu_capacity: int = 0
    unreserved_cpu_capacity: int = 0
    provisional_offer_deducted: bool = False
    group_gpu_usage: Mapping[str, int] = field(default_factory=lambda: MappingProxyType({}))
    snapshot_generation: str | None = None
    is_stale: bool = False
    external_vram_policy: str | None = None
    capacity_known: bool = True
    group_usage_known: bool = True
    reserved_gpus: tuple[int, ...] = ()
    provisional_offer_gpus: int = 0
    provisional_offer_task_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "visible_gpus", tuple(self.visible_gpus))
        object.__setattr__(self, "draining_gpus", tuple(self.draining_gpus))
        object.__setattr__(self, "external_busy_gpus", tuple(self.external_busy_gpus))
        object.__setattr__(self, "reserved_gpus", tuple(self.reserved_gpus))
        object.__setattr__(self, "group_gpu_usage", _freeze_int_mapping(self.group_gpu_usage))


@dataclass(frozen=True, slots=True)
class Candidate:
    """Typed kernel candidate metadata independent of queue-specific evidence."""

    task_id: str
    task_revision: int
    ready_generation: int
    lane: Literal["gpu", "cpu"]
    admission_role: Literal["primary", "borrow"]
    requested_gpus: int = 0
    requested_cpus: int = 0
    group_name: str | None = None
    group_dispatch_epoch: int | None = None
    group_worker_set_epoch: int | None = None
    worker_state_epoch: int | None = None
    worker_scheduling_role: str | None = None
    gpu_limit_gpus: int | None = None
    attempt_number: int = 1
    attempt_id: str | None = None
    fencing_token: int | None = None


class RepairScope(StrEnum):
    """Explicit repair scope when read-only selection cannot proceed cleanly."""

    DIRTY_RECOVERY = "dirty_recovery"
    INDEX_REBUILD = "index_rebuild"


class RecoveryOutcome(StrEnum):
    """Typed outcome of kernel-scheduled recovery or maintenance."""

    CLEAN = "clean"
    PROGRESSED = "progressed"
    DEFERRED = "deferred"
    REPAIR_REQUIRED = "repair_required"


@dataclass(frozen=True, slots=True)
class Selected:
    """Selection outcome carrying a typed candidate and opaque queue evidence."""

    candidate: Candidate
    queue_evidence: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class Exhausted:
    """Selection outcome proving no eligible candidate exists in the queue."""


@dataclass(frozen=True, slots=True)
class BudgetExhausted:
    """Selection outcome when the bounded slice budget was exhausted."""

    next_continuation: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class NoFreeCapacity:
    """Selection outcome when the machine has no usable free capacity."""


@dataclass(frozen=True, slots=True)
class RepairRequired:
    """Selection outcome when read-only observation encounters repairable index debt."""

    scope: RepairScope
    detail: str | None = None


@dataclass(frozen=True, slots=True)
class Unresolved:
    """Selection outcome when eligibility could not be resolved cleanly."""

    reason: str


SelectionOutcome = Selected | Exhausted | BudgetExhausted | NoFreeCapacity | RepairRequired | Unresolved


@dataclass(frozen=True, slots=True)
class SelectionResult:
    """In-process selection result with orthogonal optional witness and maintenance_hint."""

    outcome: SelectionOutcome
    witness: Mapping[str, Any] | None = None
    maintenance_hint: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class CandidateValidation:
    """Result of locked provider validation prior to Claim truth persistence."""

    valid: bool
    reason: str | None = None
    detail: str | None = None
    admitted_as_borrow: bool = False


@dataclass(frozen=True, slots=True)
class PrimaryDemandResult:
    """Result of probing single-lane primary demand."""

    has_primary_demand: bool
    is_locally_valid: bool = True
    min_aggregation_needed: int = 0
    proof: Mapping[str, Any] | None = None
    next_continuation: Mapping[str, Any] | None = None
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class ActivityResult:
    """Result of probing dual-lane quiescence and scheduling readiness."""

    idle_job: bool
    scheduling_readiness: str
    quiescent: bool
    pinned_witness: Mapping[str, Any] | None = None
    next_continuation: Mapping[str, Any] | None = None
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class WitnessVerification:
    """Result of verifying a shared emptiness witness against current index watermarks."""

    valid: bool
    reason: str | None = None
    witness_digest: str | None = None


@runtime_checkable
class CandidateSelectorProtocol(Protocol):
    """Narrow protocol for bounded read-only candidate selection."""

    def select_next(
        self,
        read_ctx: ProjectReadContext,
        selection_ctx: SelectionContext,
        machine_view: MachineView,
        continuation: Mapping[str, Any] | None = None,
    ) -> SelectionResult:
        """Select the next eligible candidate or return a typed non-selected outcome."""
        ...


@runtime_checkable
class CandidateValidatorProtocol(Protocol):
    """Narrow protocol for locked candidate & queue-evidence validation."""

    def validate_candidate_locked(
        self,
        locked_ctx: LockedMutationContext,
        candidate: Candidate,
        queue_evidence: Mapping[str, Any],
        machine_view: MachineView,
    ) -> CandidateValidation:
        """Validate candidate invariants and queue evidence under held locks."""
        ...


@runtime_checkable
class PrimaryDemandProbeProtocol(Protocol):
    """Narrow protocol for single-lane primary demand probing."""

    def probe_primary_demand(
        self,
        read_ctx: ProjectReadContext,
        machine_view: MachineView,
        free_cap: int,
        lane: Literal["gpu", "cpu"],
        continuation: Mapping[str, Any] | None = None,
    ) -> PrimaryDemandResult:
        """Probe whether primary demand exists for the given lane."""
        ...


@runtime_checkable
class QuiescenceProbeProtocol(Protocol):
    """Narrow protocol for dual-lane quiescence probing."""

    def probe_quiescence(
        self,
        read_ctx: ProjectReadContext,
        machine_view: MachineView,
        free_cap: int,
        mode: str,
        continuation: Mapping[str, Any] | None = None,
    ) -> ActivityResult:
        """Probe queue activity, scheduling readiness, and quiescence."""
        ...


@runtime_checkable
class WitnessVerifierProtocol(Protocol):
    """Narrow protocol for verifying shared emptiness proofs."""

    def verify_witness(
        self,
        read_ctx: ProjectReadContext,
        witness: Mapping[str, Any],
    ) -> WitnessVerification:
        """Verify an emptiness witness against current index state."""
        ...


@runtime_checkable
class ProjectionMutatorProtocol(Protocol):
    """Provider lifecycle protocol for write-ahead sidecar projection updates."""

    def prepare_projection_locked(
        self,
        locked_ctx: LockedMutationContext,
        *,
        task_ids: Sequence[str],
        metadata: Mapping[str, Any] | None = None,
    ) -> str:
        """Reserve projection capacity and persist write-ahead dirty intent."""
        ...

    def publish_projection_locked(
        self,
        locked_ctx: LockedMutationContext,
        *,
        before_snapshot: Mapping[str, Any] | None = None,
        after_snapshot: Mapping[str, Any] | None = None,
    ) -> None:
        """Publish updated projection state under leaf locks."""
        ...

    def recover_projection_locked(
        self,
        locked_ctx: LockedMutationContext,
    ) -> RecoveryOutcome:
        """Reconcile pending dirty markers or projection inconsistencies."""
        ...


@runtime_checkable
class RankAllocatorProtocol(Protocol):
    """Provider lifecycle protocol for delayed queue_rank allocation."""

    def allocate_ranks_locked(
        self,
        locked_ctx: LockedMutationContext,
        count: int,
    ) -> tuple[int, ...]:
        """Allocate *count* monotonic queue ranks under rank_authority.lock."""
        ...


@runtime_checkable
class QueueMaintenanceProtocol(Protocol):
    """Provider lifecycle protocol for bounded compaction and repair."""

    def run_maintenance_locked(
        self,
        locked_ctx: LockedMutationContext,
        *,
        scope: RepairScope | None = None,
    ) -> RecoveryOutcome:
        """Execute bounded maintenance/repair and return a typed RecoveryOutcome."""
        ...


@runtime_checkable
class QueueHealthProtocol(Protocol):
    """Provider lifecycle protocol for read-only health inspection."""

    def check_health(self, read_ctx: ProjectReadContext) -> list[HealthFinding]:
        """Inspect sidecar index and rank authority without mutating disk state."""
        ...


@runtime_checkable
class QueueProviderProtocol(
    CandidateSelectorProtocol,
    CandidateValidatorProtocol,
    PrimaryDemandProbeProtocol,
    QuiescenceProbeProtocol,
    WitnessVerifierProtocol,
    ProjectionMutatorProtocol,
    RankAllocatorProtocol,
    QueueMaintenanceProtocol,
    QueueHealthProtocol,
    Protocol,
):
    """Composite static QueueProvider contract combining dispatch, probes, and lifecycle."""

    @property
    def provider_name(self) -> str:
        """Stable identifier of the static QueueProvider implementation."""
        ...


__all__ = [
    "ActivityResult",
    "BudgetExhausted",
    "Candidate",
    "CandidateSelectorProtocol",
    "CandidateValidation",
    "CandidateValidatorProtocol",
    "Exhausted",
    "HealthFinding",
    "MachineView",
    "NoFreeCapacity",
    "PrimaryDemandProbeProtocol",
    "PrimaryDemandResult",
    "ProjectionMutatorProtocol",
    "QueueHealthProtocol",
    "QueueMaintenanceProtocol",
    "QueueProviderProtocol",
    "QuiescenceProbeProtocol",
    "RankAllocatorProtocol",
    "RecoveryOutcome",
    "RepairRequired",
    "RepairScope",
    "Selected",
    "SelectionContext",
    "SelectionOutcome",
    "SelectionResult",
    "SliceBudget",
    "Unresolved",
    "WitnessVerification",
    "WitnessVerifierProtocol",
    "is_initial_empty_legacy_probe_state",
    "working_directory_reason",
]
