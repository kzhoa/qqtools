"""Pure immutable cross-package domain value models for the qexp kernel."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, is_dataclass
from datetime import datetime, timezone
from enum import Enum, StrEnum
from types import MappingProxyType
from typing import Final, Literal, TypeGuard

from .clock import AuthorityMode, ClockProviderKind
from .errors import InvariantViolationError, ReasonRef, ValidationError
from .ids import (
    AcquisitionId,
    AttemptId,
    Epoch,
    FencingToken,
    GatherId,
    Generation,
    GroupName,
    Incarnation,
    LaunchClaimant,
    LaunchId,
    MachineName,
    OperationId,
    ProcessIdentity,
    ProtocolBounds,
    ResourceVector,
    Revision,
    TaskId,
    canonical_gpu_ids,
    require_bounded_utf8,
    require_finite_float,
    require_identifier,
    require_strict_bool,
    require_strict_int,
)

ENV_KEY_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}\Z", re.ASCII)
RESERVED_ENV_KEYS: Final[frozenset[str]] = frozenset({"CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"})
RESERVED_ENV_PREFIXES: Final[tuple[str, ...]] = ("QEXP_",)
_VALID_INHERIT_MODES: Final[frozenset[str]] = frozenset({"auto", "none", "local"})
_MAX_TASK_COMMAND_ARG_BYTES: Final[int] = 32 * 1024
_MAX_TASK_NAME_BYTES: Final[int] = 256
_MAX_DETAIL_BYTES: Final[int] = 4_096


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class Lane(StrEnum):
    """Scheduling resource lane."""

    GPU = "gpu"
    CPU = "cpu"


class PlacementMode(StrEnum):
    """Task placement mode for ranked scheduling."""

    GROUP = "group"
    MACHINES = "machines"


class TaskPhase(StrEnum):
    """Canonical lifecycle phases for a Task."""

    QUEUED = "queued"
    CLAIMED = "claimed"
    STARTING = "starting"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


TERMINAL_TASK_PHASES: Final[frozenset[TaskPhase]] = frozenset(
    {
        TaskPhase.SUCCEEDED,
        TaskPhase.FAILED,
        TaskPhase.CANCELLED,
    }
)


class AttemptPhase(StrEnum):
    """Canonical six-state Attempt lifecycle (no legacy ``orphaned`` phase)."""

    CLAIMED = "claimed"
    STARTING = "starting"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


_TERMINAL_ATTEMPT_PHASES: Final[frozenset[AttemptPhase]] = frozenset(
    {
        AttemptPhase.SUCCEEDED,
        AttemptPhase.FAILED,
        AttemptPhase.CANCELLED,
    }
)


class LaunchState(StrEnum):
    """Execution launch state tracked inside an ``ActiveClaim``."""

    CLAIMED = "claimed"
    STARTING = "starting"
    RUNNING = "running"


class GroupDispatchState(StrEnum):
    """Dispatch control state for a Group."""

    ACTIVE = "active"
    PAUSED = "paused"


class WorkerState(StrEnum):
    """Membership lifecycle state of a Worker within a Group."""

    ACTIVE = "active"
    DRAINING = "draining"
    REMOVING = "removing"


class AdmissionRole(StrEnum):
    """Scheduling admission role for a Group Worker or selection request."""

    PRIMARY = "primary"
    BORROW = "borrow"


class GroupPriority(StrEnum):
    """Scheduling priority tier for a Group."""

    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"


EffectivePriority = Literal["expedited", "high", "normal", "low"]
SelectionKey = tuple[int, int, int, str]


class IdleJobState(StrEnum):
    """Public seven-state status enum for machine-local Idle Job reporting."""

    DISABLED = "disabled"
    WAITING = "waiting"
    RUNNING = "running"
    STOPPING = "stopping"
    BACKOFF = "backoff"
    BLOCKED = "blocked"
    UNKNOWN = "unknown"


class AgentMode(StrEnum):
    """Supported Agent daemon lifecycle modes."""

    ON_DEMAND = "on_demand"
    DAEMON = "daemon"


class ExternalVramPolicy(StrEnum):
    """Policy controlling how external GPU VRAM activity affects placement."""

    PREFER_CLEAN = "prefer-clean"
    SKIP_BUSY = "skip-busy"
    IGNORE = "ignore"


class DependencyGateState(StrEnum):
    """Four-level derived dependency readiness gate."""

    READY = "ready"
    WAITING = "waiting"
    BLOCKED = "blocked"
    INVALID = "invalid"


class RepairScope(StrEnum):
    """Explicit repair scope when read-only selection cannot proceed cleanly."""

    DIRTY_RECOVERY = "dirty_recovery"
    INDEX_REBUILD = "index_rebuild"


class RecoveryOutcome(StrEnum):
    """Outcome of bounded recovery or maintenance."""

    CLEAN = "clean"
    PROGRESSED = "progressed"
    DEFERRED = "deferred"
    REPAIR_REQUIRED = "repair_required"


class TerminationResult(StrEnum):
    """Observed outcome of terminating a local Attempt process group."""

    SIGNALLED = "signalled"
    ALREADY_EXITED = "already_exited"
    TIMED_OUT = "timed_out"
    KILLED = "killed"
    FAILED = "failed"
    UNKNOWN = "unknown"


# ---------------------------------------------------------------------------
# Internal validation helpers
# ---------------------------------------------------------------------------


def _require_utc(value: object, name: str) -> datetime:
    if type(value) is not datetime or value.tzinfo is not timezone.utc:
        raise ValidationError("invalid_utc_datetime", f"{name} must be a UTC-aware datetime with tzinfo=timezone.utc.")
    return value


def _require_sequence_items(value: object, name: str) -> tuple[object, ...]:
    if isinstance(value, (str, bytes, bytearray, Mapping)) or not isinstance(value, Sequence):
        raise ValidationError("invalid_sequence", f"{name} must be a sequence, got {type(value).__name__}.")
    return tuple(value)


def _freeze_value(value: object, name: str, _seen: set[int]) -> object:
    if value is None or isinstance(value, (bool, int, float, str, bytes, datetime, Enum)):
        return value
    if isinstance(value, Mapping):
        obj_id = id(value)
        if obj_id in _seen:
            raise ValidationError("cyclic_payload", f"{name} contains a cyclic Mapping.")
        _seen.add(obj_id)
        try:
            copied: dict[str, object] = {}
            for key, item in value.items():
                if type(key) is not str:
                    raise ValidationError("invalid_mapping_key", f"{name} keys must be str, got {type(key).__name__}.")
                copied[key] = _freeze_value(item, f"{name}.{key}", _seen)
            return MappingProxyType(copied)
        finally:
            _seen.remove(obj_id)
    if type(value) in (list, tuple):
        obj_id = id(value)
        if obj_id in _seen:
            raise ValidationError("cyclic_payload", f"{name} contains a cyclic sequence.")
        _seen.add(obj_id)
        try:
            return tuple(_freeze_value(item, f"{name}[]", _seen) for item in value)
        finally:
            _seen.remove(obj_id)
    if type(value) in (set, frozenset):
        obj_id = id(value)
        if obj_id in _seen:
            raise ValidationError("cyclic_payload", f"{name} contains a cyclic set.")
        _seen.add(obj_id)
        try:
            return frozenset(_freeze_value(item, f"{name}{{}}", _seen) for item in value)
        finally:
            _seen.remove(obj_id)
    if is_dataclass(value) and not isinstance(value, type) and value.__dataclass_params__.frozen:
        return value
    raise ValidationError(
        "unsupported_mutable_value",
        f"{name} contains unsupported or mutable value of type {type(value).__name__}.",
    )


def _freeze_mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValidationError("invalid_mapping", f"{name} must be a Mapping, got {type(value).__name__}.")
    return _freeze_value(value, name, set())  # type: ignore[return-value]


def _freeze_optional_mapping(value: object, name: str) -> Mapping[str, object] | None:
    if value is None:
        return None
    return _freeze_mapping(value, name)


def is_valid_env_key(key: object) -> TypeGuard[str]:
    """Return True iff ``key`` is a strict ``str`` matching the task-env identifier grammar."""
    return type(key) is str and ENV_KEY_RE.fullmatch(key) is not None


def is_reserved_env_key(key: str) -> bool:
    """Return True if ``key`` is owned by qexp runtime or GPU isolation."""
    return key in RESERVED_ENV_KEYS or any(key.startswith(prefix) for prefix in RESERVED_ENV_PREFIXES)


def _validate_env_key(key: object) -> str:
    if not is_valid_env_key(key):
        raise ValidationError("invalid_env_key", f"Environment variable key is invalid: {key!r}.")
    if is_reserved_env_key(key):
        raise ValidationError("reserved_env_key", f"Environment variable key is reserved: {key!r}.")
    return key


def _validate_env_value(value: object, key: str) -> tuple[str, int]:
    validated = require_bounded_utf8(
        value,
        f"explicit_env.{key}",
        max_bytes=ProtocolBounds.MAX_ENV_VALUE_BYTES,
        allow_empty=True,
        reject_control=False,
    )
    return validated, len(validated.encode("utf-8"))


# ---------------------------------------------------------------------------
# Task, Attempt, and Scheduling Value Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TaskSpec:
    """Immutable resource and command specification for a Task."""

    command: tuple[str, ...]
    working_directory: str
    lane: Lane
    requested_gpus: int
    requested_cpus: int | None = None

    def __post_init__(self) -> None:
        cmd = _require_sequence_items(self.command, "command")
        if not cmd:
            raise ValidationError("empty_command", "TaskSpec.command must not be empty.")
        normalized_cmd: list[str] = []
        for idx, arg in enumerate(cmd):
            normalized_cmd.append(
                require_bounded_utf8(
                    arg,
                    f"command[{idx}]",
                    max_bytes=_MAX_TASK_COMMAND_ARG_BYTES,
                    allow_empty=idx > 0,
                    reject_control=False,
                )
            )
        workdir = require_bounded_utf8(
            self.working_directory,
            "working_directory",
            max_bytes=ProtocolBounds.MAX_PATH_BYTES,
            allow_empty=False,
            reject_control=False,
        )
        if not workdir.startswith("/"):
            raise ValidationError("invalid_working_directory", "working_directory must start with '/'.")
        if type(self.lane) is not Lane:
            raise ValidationError("invalid_lane", f"lane must be Lane, got {type(self.lane).__name__}.")
        if self.lane is Lane.GPU:
            require_strict_int(self.requested_gpus, "requested_gpus", min_value=1)
            if self.requested_cpus is not None:
                raise ValidationError("invalid_cpu_request", "GPU lane TaskSpec must have requested_cpus=None.")
        else:
            gpus = require_strict_int(self.requested_gpus, "requested_gpus", min_value=0)
            if gpus != 0:
                raise ValidationError("invalid_gpu_request", "CPU lane TaskSpec must have requested_gpus=0.")
            require_strict_int(self.requested_cpus, "requested_cpus", min_value=1)
        object.__setattr__(self, "command", tuple(normalized_cmd))

    @property
    def width(self) -> int:
        """Return requested GPU count on the GPU lane or CPU count on the CPU lane."""
        if self.lane is Lane.GPU:
            return self.requested_gpus
        assert self.requested_cpus is not None
        return self.requested_cpus

    @property
    def resources(self) -> ResourceVector:
        """Return requested GPU/CPU demand as a ``ResourceVector``."""
        return ResourceVector(gpus=self.requested_gpus, cpus=self.requested_cpus or 0)


@dataclass(frozen=True, slots=True)
class TaskPlacement:
    """Immutable ranked placement target for a Task."""

    mode: PlacementMode
    machines: tuple[MachineName, ...] = ()

    def __post_init__(self) -> None:
        if type(self.mode) is not PlacementMode:
            raise ValidationError(
                "invalid_placement_mode",
                f"mode must be PlacementMode, got {type(self.mode).__name__}.",
            )
        raw_machines = _require_sequence_items(self.machines, "machines")
        machines: list[MachineName] = []
        for item in raw_machines:
            if type(item) is not MachineName:
                raise ValidationError(
                    "invalid_machine_name",
                    f"placement.machines entries must be MachineName, got {type(item).__name__}.",
                )
            machines.append(item)
        if self.mode is PlacementMode.GROUP:
            if machines:
                raise ValidationError("invalid_placement", "GROUP placement must have empty machines.")
        else:
            if not machines:
                raise ValidationError("invalid_placement", "MACHINES placement must specify at least one machine.")
            for prev, curr in zip(machines, machines[1:], strict=False):
                if prev >= curr:
                    raise ValidationError(
                        "invalid_placement",
                        "MACHINES placement must contain strictly ascending unique MachineName entries.",
                    )
        object.__setattr__(self, "machines", tuple(machines))


@dataclass(frozen=True, slots=True)
class GatherBinding:
    """Immutable gather-slot reservation bound to a queued Task."""

    gather_id: GatherId
    target_machine: MachineName
    generation: Generation

    def __post_init__(self) -> None:
        if type(self.gather_id) is not GatherId:
            raise ValidationError("invalid_gather_id", "gather_id must be a GatherId.")
        if type(self.target_machine) is not MachineName:
            raise ValidationError("invalid_machine_name", "target_machine must be a MachineName.")
        if type(self.generation) is not Generation:
            raise ValidationError("invalid_generation", "generation must be a Generation.")


@dataclass(frozen=True, slots=True)
class TaskScheduling:
    """Immutable scheduling metadata for a ranked Task."""

    queue_rank: int
    paused: bool = False
    paused_at: datetime | None = None
    gather: GatherBinding | None = None

    def __post_init__(self) -> None:
        require_strict_int(self.queue_rank, "queue_rank")
        require_strict_bool(self.paused, "paused")
        if self.paused_at is not None:
            _require_utc(self.paused_at, "paused_at")
        if self.paused != (self.paused_at is not None):
            raise ValidationError(
                "invalid_pause_state",
                "TaskScheduling.paused must be True iff paused_at is non-None.",
            )
        if self.gather is not None and type(self.gather) is not GatherBinding:
            raise ValidationError("invalid_gather_binding", "gather must be a GatherBinding or None.")


@dataclass(frozen=True, slots=True)
class ActiveClaim:
    """Active claim metadata attached to a non-terminal Task (18 fields, 4 hard invariants)."""

    claim_id: str
    attempt_id: AttemptId
    machine_name: MachineName
    acquisition_id: AcquisitionId
    fencing_token: FencingToken
    claimed_at: datetime
    authority_mode: AuthorityMode
    launch_state: LaunchState
    launch_id: LaunchId | None = None
    launch_consumed: bool = False
    launch_claimant: LaunchClaimant | None = None
    launch_authorized_at: datetime | None = None
    lease_expires_at: datetime | None = None
    clock_error_bound_seconds: float | None = None
    clock_provider: ClockProviderKind | None = None
    clock_observation_id: str | None = None
    group_dispatch_epoch: Epoch | None = None
    group_worker_set_epoch: Epoch | None = None

    def __post_init__(self) -> None:
        require_identifier(self.claim_id, "claim_id")
        if type(self.attempt_id) is not AttemptId:
            raise ValidationError("invalid_attempt_id", "attempt_id must be an AttemptId.")
        if type(self.machine_name) is not MachineName:
            raise ValidationError("invalid_machine_name", "machine_name must be a MachineName.")
        if type(self.acquisition_id) is not AcquisitionId:
            raise ValidationError("invalid_acquisition_id", "acquisition_id must be an AcquisitionId.")
        if type(self.fencing_token) is not FencingToken:
            raise ValidationError("invalid_fencing_token", "fencing_token must be a FencingToken.")
        _require_utc(self.claimed_at, "claimed_at")
        if type(self.authority_mode) is not AuthorityMode:
            raise ValidationError("invalid_authority_mode", "authority_mode must be an AuthorityMode.")
        if type(self.launch_state) is not LaunchState:
            raise ValidationError("invalid_launch_state", "launch_state must be a LaunchState.")
        if self.launch_id is not None and type(self.launch_id) is not LaunchId:
            raise ValidationError("invalid_launch_id", "launch_id must be a LaunchId or None.")
        require_strict_bool(self.launch_consumed, "launch_consumed")
        if self.launch_claimant is not None and type(self.launch_claimant) is not LaunchClaimant:
            raise ValidationError("invalid_launch_claimant", "launch_claimant must be a LaunchClaimant or None.")
        if self.launch_authorized_at is not None:
            _require_utc(self.launch_authorized_at, "launch_authorized_at")
        if self.lease_expires_at is not None:
            _require_utc(self.lease_expires_at, "lease_expires_at")
        if self.clock_error_bound_seconds is not None:
            bound = require_finite_float(
                self.clock_error_bound_seconds,
                "clock_error_bound_seconds",
                min_value=0.0,
            )
            object.__setattr__(self, "clock_error_bound_seconds", bound)
        if self.clock_provider is not None and type(self.clock_provider) is not ClockProviderKind:
            raise ValidationError("invalid_clock_provider", "clock_provider must be a ClockProviderKind or None.")
        if self.clock_observation_id is not None:
            require_identifier(self.clock_observation_id, "clock_observation_id")
        if self.group_dispatch_epoch is not None and type(self.group_dispatch_epoch) is not Epoch:
            raise ValidationError("invalid_epoch", "group_dispatch_epoch must be an Epoch or None.")
        if self.group_worker_set_epoch is not None and type(self.group_worker_set_epoch) is not Epoch:
            raise ValidationError("invalid_epoch", "group_worker_set_epoch must be an Epoch or None.")

        lease_fields = (
            self.lease_expires_at,
            self.clock_error_bound_seconds,
            self.clock_provider,
            self.clock_observation_id,
        )
        # Invariant 1: BOUNDED_LEASE requires CLAIMED and all 4 lease/clock fields populated.
        if self.authority_mode is AuthorityMode.BOUNDED_LEASE:
            if self.launch_state is not LaunchState.CLAIMED:
                raise InvariantViolationError(
                    "bounded_lease_post_launch",
                    "BOUNDED_LEASE is only allowed when launch_state is CLAIMED.",
                )
            if any(field_val is None for field_val in lease_fields):
                raise InvariantViolationError(
                    "bounded_lease_missing_evidence",
                    "BOUNDED_LEASE requires all four lease/clock evidence fields.",
                )
        # Invariant 2: HOLDER_BOUND forbids any lease/clock evidence fields.
        elif any(field_val is not None for field_val in lease_fields):
            raise InvariantViolationError(
                "holder_bound_with_lease_evidence",
                "HOLDER_BOUND requires all four lease/clock evidence fields to be None.",
            )

        # Invariant 3: STARTING/RUNNING must be HOLDER_BOUND with launch_id and launch_authorized_at.
        if self.launch_state in {LaunchState.STARTING, LaunchState.RUNNING}:
            if (
                self.authority_mode is not AuthorityMode.HOLDER_BOUND
                or self.launch_id is None
                or self.launch_authorized_at is None
            ):
                raise InvariantViolationError(
                    "post_launch_missing_authority",
                    "STARTING/RUNNING requires HOLDER_BOUND, launch_id, and launch_authorized_at.",
                )

        # Invariant 4: launch_consumed=True requires matching launch_claimant.
        if self.launch_consumed:
            if self.launch_claimant is None or self.launch_id is None:
                raise InvariantViolationError(
                    "consumed_launch_missing_claimant",
                    "launch_consumed=True requires non-None launch_claimant and launch_id.",
                )
            if (
                self.launch_claimant.attempt_id != self.attempt_id
                or self.launch_claimant.fencing_token != self.fencing_token
                or self.launch_claimant.launch_id != self.launch_id
            ):
                raise InvariantViolationError(
                    "consumed_launch_claimant_mismatch",
                    "launch_claimant must match ActiveClaim (attempt_id, fencing_token, launch_id).",
                )


@dataclass(frozen=True, slots=True)
class TaskControl:
    """Immutable cancellation and stop request metadata attached to a Task."""

    cancel_requested: bool = False
    cancel_requested_at: datetime | None = None
    cancel_reason: ReasonRef | None = None
    cancel_operation_id: OperationId | None = None
    terminate_running: bool = False
    cleanup_operation_id: OperationId | None = None

    def __post_init__(self) -> None:
        require_strict_bool(self.cancel_requested, "cancel_requested")
        require_strict_bool(self.terminate_running, "terminate_running")
        if self.cancel_requested_at is not None:
            _require_utc(self.cancel_requested_at, "cancel_requested_at")
        if self.cancel_reason is not None and type(self.cancel_reason) is not ReasonRef:
            raise ValidationError("invalid_reason", "cancel_reason must be a ReasonRef or None.")
        if self.cancel_operation_id is not None and type(self.cancel_operation_id) is not OperationId:
            raise ValidationError("invalid_operation_id", "cancel_operation_id must be an OperationId or None.")
        if self.cleanup_operation_id is not None and type(self.cleanup_operation_id) is not OperationId:
            raise ValidationError("invalid_operation_id", "cleanup_operation_id must be an OperationId or None.")
        if self.cancel_requested and self.cancel_requested_at is None:
            raise ValidationError(
                "invalid_task_control",
                "cancel_requested_at is required when cancel_requested is True.",
            )
        if not self.cancel_requested and self.cancel_requested_at is not None:
            raise ValidationError(
                "invalid_task_control",
                "cancel_requested_at must be None when cancel_requested is False.",
            )


@dataclass(frozen=True, slots=True)
class TaskRecord:
    """Canonical immutable domain record for a Task."""

    task_id: TaskId
    revision: Revision
    created_at: datetime
    group_name: GroupName | None
    group_membership_sequence: int | None
    submission_operation_id: OperationId | None
    name: str | None
    depends_on: tuple[TaskId, ...]
    ready_generation: Generation
    spec: TaskSpec
    placement: TaskPlacement
    scheduling: TaskScheduling
    phase: TaskPhase
    reason: ReasonRef | None
    phase_changed_at: datetime
    control: TaskControl
    next_attempt_number: int
    current_attempt_id: AttemptId | None
    fencing_epoch: Epoch
    active_claim: ActiveClaim | None
    detached_live_count: int = 0
    has_pending_releases: bool = False

    def __post_init__(self) -> None:
        if type(self.task_id) is not TaskId:
            raise ValidationError("invalid_task_id", "task_id must be a TaskId.")
        if type(self.revision) is not Revision:
            raise ValidationError("invalid_revision", "revision must be a Revision.")
        _require_utc(self.created_at, "created_at")
        if self.group_name is not None and type(self.group_name) is not GroupName:
            raise ValidationError("invalid_group_name", "group_name must be a GroupName or None.")
        if self.group_membership_sequence is not None:
            require_strict_int(self.group_membership_sequence, "group_membership_sequence", min_value=1)
        if self.submission_operation_id is not None and type(self.submission_operation_id) is not OperationId:
            raise ValidationError("invalid_operation_id", "submission_operation_id must be an OperationId or None.")
        if self.name is not None:
            require_bounded_utf8(self.name, "name", max_bytes=_MAX_TASK_NAME_BYTES, allow_empty=False)

        raw_deps = _require_sequence_items(self.depends_on, "depends_on")
        deps: list[TaskId] = []
        for dep in raw_deps:
            if type(dep) is not TaskId:
                raise ValidationError("invalid_task_id", "depends_on entries must be TaskId instances.")
            if dep == self.task_id:
                raise ValidationError("self_dependency", f"Task {self.task_id.value!r} cannot depend on itself.")
            deps.append(dep)
        for prev, curr in zip(deps, deps[1:], strict=False):
            if prev >= curr:
                raise ValidationError(
                    "invalid_dependencies",
                    "depends_on must contain strictly ascending unique TaskId entries.",
                )
        object.__setattr__(self, "depends_on", tuple(deps))

        if type(self.ready_generation) is not Generation:
            raise ValidationError("invalid_generation", "ready_generation must be a Generation.")
        if type(self.spec) is not TaskSpec:
            raise ValidationError("invalid_task_spec", "spec must be a TaskSpec.")
        if type(self.placement) is not TaskPlacement:
            raise ValidationError("invalid_task_placement", "placement must be a TaskPlacement.")
        if self.group_name is None and self.placement.mode is PlacementMode.GROUP:
            raise ValidationError(
                "groupless_group_placement",
                "Tasks without a group_name cannot use PlacementMode.GROUP.",
            )
        if type(self.scheduling) is not TaskScheduling:
            raise ValidationError("invalid_task_scheduling", "scheduling must be a TaskScheduling.")
        if type(self.phase) is not TaskPhase:
            raise ValidationError("invalid_task_phase", "phase must be a TaskPhase.")
        if self.reason is not None and type(self.reason) is not ReasonRef:
            raise ValidationError("invalid_reason", "reason must be a ReasonRef or None.")
        _require_utc(self.phase_changed_at, "phase_changed_at")
        if self.phase_changed_at < self.created_at:
            raise InvariantViolationError(
                "phase_changed_before_created",
                "phase_changed_at must not precede created_at.",
            )
        if type(self.control) is not TaskControl:
            raise ValidationError("invalid_task_control", "control must be a TaskControl.")
        require_strict_int(self.next_attempt_number, "next_attempt_number", min_value=1)
        if self.current_attempt_id is not None:
            if type(self.current_attempt_id) is not AttemptId:
                raise ValidationError("invalid_attempt_id", "current_attempt_id must be an AttemptId or None.")
            if self.current_attempt_id.task_id != self.task_id:
                raise InvariantViolationError(
                    "attempt_task_mismatch",
                    "current_attempt_id must belong to TaskRecord.task_id.",
                )
        if type(self.fencing_epoch) is not Epoch:
            raise ValidationError("invalid_epoch", "fencing_epoch must be an Epoch.")
        if self.active_claim is not None and type(self.active_claim) is not ActiveClaim:
            raise ValidationError("invalid_active_claim", "active_claim must be an ActiveClaim or None.")
        require_strict_int(self.detached_live_count, "detached_live_count", min_value=0)
        require_strict_bool(self.has_pending_releases, "has_pending_releases")

        if self.phase in TERMINAL_TASK_PHASES:
            if self.active_claim is not None or self.current_attempt_id is not None:
                raise InvariantViolationError(
                    "terminal_task_has_active_state",
                    "Terminal TaskRecord must have active_claim=None and current_attempt_id=None.",
                )
        if self.active_claim is not None:
            if self.active_claim.attempt_id.task_id != self.task_id:
                raise InvariantViolationError(
                    "claim_task_mismatch",
                    "active_claim.attempt_id must belong to TaskRecord.task_id.",
                )
            if self.current_attempt_id != self.active_claim.attempt_id:
                raise InvariantViolationError(
                    "claim_attempt_mismatch",
                    "current_attempt_id must equal active_claim.attempt_id when active_claim is set.",
                )
            if self.fencing_epoch.value != self.active_claim.fencing_token.value:
                raise InvariantViolationError(
                    "fencing_epoch_mismatch",
                    "fencing_epoch must equal active_claim.fencing_token when active_claim is set.",
                )


@dataclass(frozen=True, slots=True)
class AttemptRecord:
    """Canonical immutable domain record for an execution Attempt."""

    attempt_id: AttemptId
    phase: AttemptPhase
    machine_name: MachineName
    lane: Lane
    assigned_gpus: tuple[int, ...]
    assigned_cpus: int | None
    acquisition_id: AcquisitionId
    current_fencing_token: FencingToken
    token_history: tuple[FencingToken, ...]
    authority_mode: AuthorityMode | None
    launch_id: LaunchId | None = None
    launch_claimant: LaunchClaimant | None = None
    process_identity: ProcessIdentity | None = None
    termination_result: TerminationResult | None = None
    exit_code: int | None = None
    signal: int | None = None
    reason: ReasonRef | None = None

    def __post_init__(self) -> None:
        if type(self.attempt_id) is not AttemptId:
            raise ValidationError("invalid_attempt_id", "attempt_id must be an AttemptId.")
        if type(self.phase) is not AttemptPhase:
            raise ValidationError("invalid_attempt_phase", "phase must be an AttemptPhase.")
        if type(self.machine_name) is not MachineName:
            raise ValidationError("invalid_machine_name", "machine_name must be a MachineName.")
        if type(self.lane) is not Lane:
            raise ValidationError("invalid_lane", "lane must be a Lane.")
        raw_gpus = _require_sequence_items(self.assigned_gpus, "assigned_gpus")
        gpus = canonical_gpu_ids(raw_gpus, allow_empty=True)  # type: ignore[arg-type]
        if tuple(raw_gpus) != gpus:
            raise ValidationError(
                "invalid_assigned_gpus",
                "assigned_gpus must be strictly ascending unique nonnegative ints.",
            )
        object.__setattr__(self, "assigned_gpus", gpus)
        if self.assigned_cpus is not None:
            require_strict_int(self.assigned_cpus, "assigned_cpus", min_value=1)
        if self.lane is Lane.GPU and self.assigned_cpus is not None:
            raise ValidationError("invalid_assigned_cpus", "GPU Attempt must have assigned_cpus=None.")
        if self.lane is Lane.CPU and gpus:
            raise ValidationError("invalid_assigned_gpus", "CPU Attempt must have empty assigned_gpus.")
        if type(self.acquisition_id) is not AcquisitionId:
            raise ValidationError("invalid_acquisition_id", "acquisition_id must be an AcquisitionId.")
        if type(self.current_fencing_token) is not FencingToken:
            raise ValidationError("invalid_fencing_token", "current_fencing_token must be a FencingToken.")

        raw_history = _require_sequence_items(self.token_history, "token_history")
        if not raw_history:
            raise InvariantViolationError("empty_token_history", "token_history must not be empty.")
        history: list[FencingToken] = []
        for token in raw_history:
            if type(token) is not FencingToken:
                raise ValidationError("invalid_fencing_token", "token_history entries must be FencingToken.")
            history.append(token)
        for prev, curr in zip(history, history[1:], strict=False):
            if prev >= curr:
                raise InvariantViolationError(
                    "non_monotonic_token_history",
                    "token_history must be strictly ascending.",
                )
        if history[-1] != self.current_fencing_token:
            raise InvariantViolationError(
                "token_history_tail_mismatch",
                "token_history must end with current_fencing_token.",
            )
        object.__setattr__(self, "token_history", tuple(history))

        if self.authority_mode is None:
            if self.phase not in _TERMINAL_ATTEMPT_PHASES:
                raise InvariantViolationError(
                    "missing_authority_mode",
                    "Only a terminal Attempt may have authority_mode=None.",
                )
        elif type(self.authority_mode) is not AuthorityMode:
            raise ValidationError("invalid_authority_mode", "authority_mode must be an AuthorityMode or None.")

        if self.phase in {AttemptPhase.STARTING, AttemptPhase.RUNNING}:
            if self.authority_mode is not AuthorityMode.HOLDER_BOUND:
                raise InvariantViolationError(
                    "attempt_post_launch_authority",
                    "STARTING/RUNNING Attempt must use AuthorityMode.HOLDER_BOUND.",
                )
        if self.launch_id is not None and type(self.launch_id) is not LaunchId:
            raise ValidationError("invalid_launch_id", "launch_id must be a LaunchId or None.")
        if self.launch_claimant is not None and type(self.launch_claimant) is not LaunchClaimant:
            raise ValidationError("invalid_launch_claimant", "launch_claimant must be a LaunchClaimant or None.")
        if self.process_identity is not None and type(self.process_identity) is not ProcessIdentity:
            raise ValidationError("invalid_process_identity", "process_identity must be a ProcessIdentity or None.")
        if self.phase is AttemptPhase.RUNNING and self.process_identity is None:
            raise InvariantViolationError(
                "running_attempt_missing_process",
                "RUNNING Attempt requires non-None process_identity.",
            )
        if self.termination_result is not None and type(self.termination_result) is not TerminationResult:
            raise ValidationError(
                "invalid_termination_result",
                "termination_result must be a TerminationResult or None.",
            )
        if self.exit_code is not None:
            require_strict_int(self.exit_code, "exit_code")
        if self.signal is not None:
            require_strict_int(self.signal, "signal", min_value=0)
        if self.reason is not None and type(self.reason) is not ReasonRef:
            raise ValidationError("invalid_reason", "reason must be a ReasonRef or None.")


# ---------------------------------------------------------------------------
# Group and Worker Value Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class WorkerMember:
    """Immutable Group Worker membership record."""

    machine_name: MachineName
    state: WorkerState
    scheduling_role: AdmissionRole
    gpu_limit_gpus: int | None
    state_epoch: Epoch
    terminate_running: bool = False

    def __post_init__(self) -> None:
        if type(self.machine_name) is not MachineName:
            raise ValidationError("invalid_machine_name", "machine_name must be a MachineName.")
        if type(self.state) is not WorkerState:
            raise ValidationError("invalid_worker_state", "state must be a WorkerState.")
        if type(self.scheduling_role) is not AdmissionRole:
            raise ValidationError("invalid_admission_role", "scheduling_role must be an AdmissionRole.")
        if self.gpu_limit_gpus is not None:
            require_strict_int(self.gpu_limit_gpus, "gpu_limit_gpus", min_value=1)
        if type(self.state_epoch) is not Epoch:
            raise ValidationError("invalid_epoch", "state_epoch must be an Epoch.")
        require_strict_bool(self.terminate_running, "terminate_running")


@dataclass(frozen=True, slots=True)
class CancellationBarrier:
    """Immutable Group cancellation barrier entry."""

    obligation_id: OperationId
    high_watermark: int
    terminate_running: bool
    state: Literal["active", "completed"] = "active"

    def __post_init__(self) -> None:
        if type(self.obligation_id) is not OperationId:
            raise ValidationError("invalid_operation_id", "obligation_id must be an OperationId.")
        require_strict_int(self.high_watermark, "high_watermark", min_value=0)
        require_strict_bool(self.terminate_running, "terminate_running")
        if type(self.state) is not str or self.state not in {"active", "completed"}:
            raise ValidationError("invalid_barrier_state", f"Invalid barrier state: {self.state!r}.")


@dataclass(frozen=True, slots=True)
class PendingSubmissionCommit:
    """Immutable in-flight submission reservation on a Group."""

    operation_id: OperationId
    seq_start: int
    seq_end: int
    created_group: bool = False

    def __post_init__(self) -> None:
        if type(self.operation_id) is not OperationId:
            raise ValidationError("invalid_operation_id", "operation_id must be an OperationId.")
        start = require_strict_int(self.seq_start, "seq_start", min_value=1)
        end = require_strict_int(self.seq_end, "seq_end", min_value=start)
        require_strict_bool(self.created_group, "created_group")
        if end < start:
            raise ValidationError("invalid_seq_range", "seq_end must be >= seq_start.")


@dataclass(frozen=True, slots=True)
class GroupRecord:
    """Canonical immutable Group domain record."""

    name: GroupName
    revision: Revision
    creation_operation_id: OperationId | None
    dispatch_state: GroupDispatchState
    dispatch_epoch: Epoch
    worker_set_epoch: Epoch
    next_membership_sequence: int
    pending_submission: PendingSubmissionCommit | None
    workers: Mapping[MachineName, WorkerMember]
    cancellation_barriers: tuple[CancellationBarrier, ...] = ()

    def __post_init__(self) -> None:
        if type(self.name) is not GroupName:
            raise ValidationError("invalid_group_name", "name must be a GroupName.")
        if type(self.revision) is not Revision:
            raise ValidationError("invalid_revision", "revision must be a Revision.")
        if self.creation_operation_id is not None and type(self.creation_operation_id) is not OperationId:
            raise ValidationError("invalid_operation_id", "creation_operation_id must be an OperationId or None.")
        if type(self.dispatch_state) is not GroupDispatchState:
            raise ValidationError("invalid_group_dispatch_state", "dispatch_state must be a GroupDispatchState.")
        if type(self.dispatch_epoch) is not Epoch:
            raise ValidationError("invalid_epoch", "dispatch_epoch must be an Epoch.")
        if type(self.worker_set_epoch) is not Epoch:
            raise ValidationError("invalid_epoch", "worker_set_epoch must be an Epoch.")
        require_strict_int(self.next_membership_sequence, "next_membership_sequence", min_value=1)
        if self.pending_submission is not None and type(self.pending_submission) is not PendingSubmissionCommit:
            raise ValidationError(
                "invalid_pending_submission",
                "pending_submission must be a PendingSubmissionCommit or None.",
            )
        if not isinstance(self.workers, Mapping):
            raise ValidationError("invalid_workers", "workers must be a Mapping of MachineName to WorkerMember.")
        copied_workers: dict[MachineName, WorkerMember] = {}
        for key, member in self.workers.items():
            if type(key) is not MachineName:
                raise ValidationError("invalid_machine_name", "workers keys must be MachineName instances.")
            if type(member) is not WorkerMember:
                raise ValidationError("invalid_worker_member", "workers values must be WorkerMember instances.")
            if key != member.machine_name:
                raise InvariantViolationError(
                    "worker_key_mismatch",
                    f"workers key {key.value!r} does not match member.machine_name {member.machine_name.value!r}.",
                )
            copied_workers[key] = member
        object.__setattr__(self, "workers", MappingProxyType(copied_workers))

        raw_barriers = _require_sequence_items(self.cancellation_barriers, "cancellation_barriers")
        barriers: list[CancellationBarrier] = []
        for barrier in raw_barriers:
            if type(barrier) is not CancellationBarrier:
                raise ValidationError(
                    "invalid_cancellation_barrier",
                    "cancellation_barriers entries must be CancellationBarrier instances.",
                )
            barriers.append(barrier)
        object.__setattr__(self, "cancellation_barriers", tuple(barriers))


# ---------------------------------------------------------------------------
# Machine Policy and View Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MachinePolicy:
    """Resolved lifecycle policy for a local Agent."""

    agent_mode: AgentMode
    exit_when_idle: bool

    def __post_init__(self) -> None:
        if type(self.agent_mode) is not AgentMode:
            raise ValidationError("invalid_agent_mode", "agent_mode must be an AgentMode.")
        require_strict_bool(self.exit_when_idle, "exit_when_idle")

    @classmethod
    def for_mode(cls, mode: AgentMode) -> MachinePolicy:
        """Return the canonical ``MachinePolicy`` for the given ``AgentMode``."""
        if type(mode) is not AgentMode:
            raise ValidationError("invalid_agent_mode", "mode must be an AgentMode.")
        return cls(agent_mode=mode, exit_when_idle=mode is AgentMode.ON_DEMAND)


@dataclass(frozen=True, slots=True)
class MachineView:
    """Immutable local machine resource view consumed by pure scheduling policies."""

    machine_name: MachineName
    visible_gpus: tuple[int, ...] = ()
    draining_gpus: tuple[int, ...] = ()
    reserved_gpus: tuple[int, ...] = ()
    external_busy_gpus: tuple[int, ...] = ()
    external_vram_policy: ExternalVramPolicy = ExternalVramPolicy.PREFER_CLEAN
    unreserved_gpu_capacity: int = 0
    unreserved_cpu_capacity: int = 0
    group_gpu_usage: Mapping[GroupName, int] = field(default_factory=lambda: MappingProxyType({}))
    provisional_offer_deducted: bool = False
    provisional_offer_task_id: TaskId | None = None
    provisional_offer_gpus: int = 0
    capacity_known: bool = True
    group_usage_known: bool = True
    is_stale: bool = False
    snapshot_generation: Incarnation | None = None
    gpu_capacity_known: bool | None = None

    def __post_init__(self) -> None:
        if type(self.machine_name) is not MachineName:
            raise ValidationError("invalid_machine_name", "machine_name must be a MachineName.")
        for field_name in ("visible_gpus", "draining_gpus", "reserved_gpus", "external_busy_gpus"):
            raw = _require_sequence_items(getattr(self, field_name), field_name)
            canonical = canonical_gpu_ids(raw, allow_empty=True)  # type: ignore[arg-type]
            if tuple(raw) != canonical:
                raise ValidationError(
                    "invalid_gpu_ids",
                    f"{field_name} must contain strictly ascending unique nonnegative ints.",
                )
            object.__setattr__(self, field_name, canonical)
        if type(self.external_vram_policy) is not ExternalVramPolicy:
            raise ValidationError(
                "invalid_external_vram_policy",
                "external_vram_policy must be an ExternalVramPolicy.",
            )
        require_strict_int(self.unreserved_gpu_capacity, "unreserved_gpu_capacity", min_value=0)
        require_strict_int(self.unreserved_cpu_capacity, "unreserved_cpu_capacity", min_value=0)
        if not isinstance(self.group_gpu_usage, Mapping):
            raise ValidationError("invalid_group_gpu_usage", "group_gpu_usage must be a Mapping.")
        copied_usage: dict[GroupName, int] = {}
        for group_name, used in self.group_gpu_usage.items():
            if type(group_name) is not GroupName:
                raise ValidationError("invalid_group_name", "group_gpu_usage keys must be GroupName instances.")
            require_strict_int(used, f"group_gpu_usage.{group_name.value}", min_value=0)
            copied_usage[group_name] = used
        object.__setattr__(self, "group_gpu_usage", MappingProxyType(copied_usage))

        require_strict_bool(self.provisional_offer_deducted, "provisional_offer_deducted")
        if self.provisional_offer_task_id is not None and type(self.provisional_offer_task_id) is not TaskId:
            raise ValidationError("invalid_task_id", "provisional_offer_task_id must be a TaskId or None.")
        offer_gpus = require_strict_int(self.provisional_offer_gpus, "provisional_offer_gpus", min_value=0)
        if self.provisional_offer_deducted and (self.provisional_offer_task_id is None or offer_gpus < 1):
            raise InvariantViolationError(
                "invalid_provisional_offer",
                "provisional_offer_deducted=True requires provisional_offer_task_id and provisional_offer_gpus >= 1.",
            )
        if not self.provisional_offer_deducted and (self.provisional_offer_task_id is not None or offer_gpus != 0):
            raise InvariantViolationError(
                "invalid_provisional_offer",
                "provisional_offer_deducted=False requires provisional_offer_task_id=None and provisional_offer_gpus=0.",
            )
        require_strict_bool(self.capacity_known, "capacity_known")
        if self.gpu_capacity_known is not None:
            require_strict_bool(self.gpu_capacity_known, "gpu_capacity_known")
        require_strict_bool(self.group_usage_known, "group_usage_known")
        require_strict_bool(self.is_stale, "is_stale")
        if self.snapshot_generation is not None and type(self.snapshot_generation) is not Incarnation:
            raise ValidationError("invalid_incarnation", "snapshot_generation must be an Incarnation or None.")

    def is_lane_capacity_known(self, lane: str | Lane) -> bool:
        """Return whether capacity for ``lane`` (``'cpu'`` or ``'gpu'``) is known."""
        lane_val = lane.value if isinstance(lane, Lane) else lane
        if lane_val == "cpu":
            return self.capacity_known
        if lane_val == "gpu":
            return self.capacity_known and (self.gpu_capacity_known if self.gpu_capacity_known is not None else True)
        raise ValidationError("invalid_lane", f"Unknown lane: {lane!r}.")


# ---------------------------------------------------------------------------
# Selection Models and Outcomes
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Candidate:
    """Immutable candidate metadata produced by bounded queue selection."""

    task_id: TaskId
    task_revision: Revision
    ready_generation: Generation
    lane: Lane
    admission_role: AdmissionRole
    requested_gpus: int = 0
    requested_cpus: int = 0
    group_name: GroupName | None = None
    group_dispatch_epoch: Epoch | None = None
    group_worker_set_epoch: Epoch | None = None
    worker_state_epoch: Epoch | None = None
    worker_scheduling_role: AdmissionRole | None = None
    gpu_limit_gpus: int | None = None
    attempt_number: int = 1
    attempt_id: AttemptId | None = None
    fencing_token: FencingToken | None = None
    queue_rank: int = 0
    priority_band: int = 2

    def __post_init__(self) -> None:
        if type(self.task_id) is not TaskId:
            raise ValidationError("invalid_task_id", "task_id must be a TaskId.")
        if type(self.task_revision) is not Revision:
            raise ValidationError("invalid_revision", "task_revision must be a Revision.")
        if type(self.ready_generation) is not Generation:
            raise ValidationError("invalid_generation", "ready_generation must be a Generation.")
        if type(self.lane) is not Lane:
            raise ValidationError("invalid_lane", "lane must be a Lane.")
        if type(self.admission_role) is not AdmissionRole:
            raise ValidationError("invalid_admission_role", "admission_role must be an AdmissionRole.")
        gpus = require_strict_int(self.requested_gpus, "requested_gpus", min_value=0)
        cpus = require_strict_int(self.requested_cpus, "requested_cpus", min_value=0)
        if self.lane is Lane.GPU and (gpus < 1 or cpus != 0):
            raise ValidationError("invalid_candidate_resources", "GPU Candidate requires gpus >= 1 and cpus == 0.")
        if self.lane is Lane.CPU and (gpus != 0 or cpus < 1):
            raise ValidationError("invalid_candidate_resources", "CPU Candidate requires gpus == 0 and cpus >= 1.")
        if self.group_name is not None and type(self.group_name) is not GroupName:
            raise ValidationError("invalid_group_name", "group_name must be a GroupName or None.")
        if self.group_dispatch_epoch is not None and type(self.group_dispatch_epoch) is not Epoch:
            raise ValidationError("invalid_epoch", "group_dispatch_epoch must be an Epoch or None.")
        if self.group_worker_set_epoch is not None and type(self.group_worker_set_epoch) is not Epoch:
            raise ValidationError("invalid_epoch", "group_worker_set_epoch must be an Epoch or None.")
        if self.worker_state_epoch is not None and type(self.worker_state_epoch) is not Epoch:
            raise ValidationError("invalid_epoch", "worker_state_epoch must be an Epoch or None.")
        if self.worker_scheduling_role is not None and type(self.worker_scheduling_role) is not AdmissionRole:
            raise ValidationError("invalid_admission_role", "worker_scheduling_role must be an AdmissionRole or None.")
        if self.gpu_limit_gpus is not None:
            require_strict_int(self.gpu_limit_gpus, "gpu_limit_gpus", min_value=1)
        require_strict_int(self.attempt_number, "attempt_number", min_value=1)
        if self.attempt_id is not None and type(self.attempt_id) is not AttemptId:
            raise ValidationError("invalid_attempt_id", "attempt_id must be an AttemptId or None.")
        if self.attempt_id is not None and self.attempt_id.task_id != self.task_id:
            raise InvariantViolationError("attempt_task_mismatch", "attempt_id must belong to Candidate.task_id.")
        if self.fencing_token is not None and type(self.fencing_token) is not FencingToken:
            raise ValidationError("invalid_fencing_token", "fencing_token must be a FencingToken or None.")
        require_strict_int(self.queue_rank, "queue_rank")
        require_strict_int(self.priority_band, "priority_band", min_value=0, max_value=3)


@dataclass(frozen=True, slots=True)
class SelectionContext:
    """Read-only selection context passed to bounded candidate selection."""

    machine_name: MachineName
    lane: Lane
    admission_role: AdmissionRole
    binding_generation: Incarnation | None
    free_capacity: int
    group_gpu_usage: Mapping[GroupName, int] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if type(self.machine_name) is not MachineName:
            raise ValidationError("invalid_machine_name", "machine_name must be a MachineName.")
        if type(self.lane) is not Lane:
            raise ValidationError("invalid_lane", "lane must be a Lane.")
        if type(self.admission_role) is not AdmissionRole:
            raise ValidationError("invalid_admission_role", "admission_role must be an AdmissionRole.")
        if self.binding_generation is not None and type(self.binding_generation) is not Incarnation:
            raise ValidationError("invalid_incarnation", "binding_generation must be an Incarnation or None.")
        require_strict_int(self.free_capacity, "free_capacity", min_value=0)
        if not isinstance(self.group_gpu_usage, Mapping):
            raise ValidationError("invalid_group_gpu_usage", "group_gpu_usage must be a Mapping.")
        copied: dict[GroupName, int] = {}
        for group_name, used in self.group_gpu_usage.items():
            if type(group_name) is not GroupName:
                raise ValidationError("invalid_group_name", "group_gpu_usage keys must be GroupName instances.")
            require_strict_int(used, f"group_gpu_usage.{group_name.value}", min_value=0)
            copied[group_name] = used
        object.__setattr__(self, "group_gpu_usage", MappingProxyType(copied))


@dataclass(frozen=True, slots=True)
class Selected:
    """Selection outcome carrying a candidate and opaque immutable queue evidence."""

    candidate: Candidate
    queue_evidence: Mapping[str, object]

    def __post_init__(self) -> None:
        if type(self.candidate) is not Candidate:
            raise ValidationError("invalid_candidate", "candidate must be a Candidate.")
        object.__setattr__(self, "queue_evidence", _freeze_mapping(self.queue_evidence, "queue_evidence"))


@dataclass(frozen=True, slots=True)
class Exhausted:
    """Selection outcome proving no eligible candidate exists in the queue."""


@dataclass(frozen=True, slots=True)
class BudgetExhausted:
    """Selection outcome when the bounded slice budget was exhausted."""

    next_continuation: Mapping[str, object]

    def __post_init__(self) -> None:
        object.__setattr__(self, "next_continuation", _freeze_mapping(self.next_continuation, "next_continuation"))


@dataclass(frozen=True, slots=True)
class NoFreeCapacity:
    """Selection outcome when the machine has no usable free capacity."""


@dataclass(frozen=True, slots=True)
class RepairRequired:
    """Selection outcome when read-only observation encounters repairable index debt."""

    scope: RepairScope
    detail: str | None = None

    def __post_init__(self) -> None:
        if type(self.scope) is not RepairScope:
            raise ValidationError("invalid_repair_scope", "scope must be a RepairScope.")
        if self.detail is not None:
            require_bounded_utf8(self.detail, "detail", max_bytes=_MAX_DETAIL_BYTES, allow_empty=False)


@dataclass(frozen=True, slots=True)
class Unresolved:
    """Selection outcome when eligibility could not be resolved cleanly."""

    reason: ReasonRef

    def __post_init__(self) -> None:
        if type(self.reason) is not ReasonRef:
            raise ValidationError("invalid_reason", "reason must be a ReasonRef.")


SelectionOutcome = Selected | Exhausted | BudgetExhausted | NoFreeCapacity | RepairRequired | Unresolved
_SELECTION_OUTCOME_TYPES: Final[tuple[type[object], ...]] = (
    Selected,
    Exhausted,
    BudgetExhausted,
    NoFreeCapacity,
    RepairRequired,
    Unresolved,
)


# ---------------------------------------------------------------------------
# Ready Bucket, Task Environment, and Dependency Gate Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BucketAddress:
    """Canonical location of one ``(owner_key, eligibility_key, lane, width)`` bucket."""

    owner_key: str
    eligibility_key: str
    lane: Lane
    width: int
    subset_machines: tuple[MachineName, ...] = ()

    def __post_init__(self) -> None:
        require_bounded_utf8(self.owner_key, "owner_key", max_bytes=128, allow_empty=False)
        require_bounded_utf8(self.eligibility_key, "eligibility_key", max_bytes=128, allow_empty=False)
        if type(self.lane) is not Lane:
            raise ValidationError("invalid_lane", "lane must be a Lane.")
        require_strict_int(self.width, "width", min_value=1)
        raw = _require_sequence_items(self.subset_machines, "subset_machines")
        machines: list[MachineName] = []
        for item in raw:
            if type(item) is not MachineName:
                raise ValidationError("invalid_machine_name", "subset_machines entries must be MachineName.")
            machines.append(item)
        for prev, curr in zip(machines, machines[1:], strict=False):
            if prev >= curr:
                raise ValidationError(
                    "invalid_subset_machines",
                    "subset_machines must contain strictly ascending unique MachineName entries.",
                )
        object.__setattr__(self, "subset_machines", tuple(machines))

    @property
    def bucket_name(self) -> str:
        """Return canonical ``<eligibility_key>.<lane>.<width>`` name."""
        return f"{self.eligibility_key}.{self.lane.value}.{self.width}"

    @property
    def bucket_key(self) -> str:
        """Return canonical ``<owner_key>/<bucket_name>`` key."""
        return f"{self.owner_key}/{self.bucket_name}"

    @property
    def lock_id(self) -> str:
        """Return canonical ``<owner_key>__<bucket_name>`` lock identifier."""
        return f"{self.owner_key}__{self.bucket_name}"


@dataclass(frozen=True, slots=True)
class TaskEnvSpec:
    """Immutable per-Task environment override specification (zero OS I/O)."""

    inherit_mode: Literal["auto", "none", "local"] = "auto"
    explicit_env: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if type(self.inherit_mode) is not str or self.inherit_mode not in _VALID_INHERIT_MODES:
            raise ValidationError(
                "invalid_inherit_mode",
                f"inherit_mode must be one of {sorted(_VALID_INHERIT_MODES)}, got {self.inherit_mode!r}.",
            )
        if not isinstance(self.explicit_env, Mapping):
            raise ValidationError("invalid_explicit_env", "explicit_env must be a Mapping of str to str.")
        if len(self.explicit_env) > ProtocolBounds.MAX_ENV_KEYS:
            raise ValidationError(
                "env_too_many_keys",
                f"explicit_env exceeds {ProtocolBounds.MAX_ENV_KEYS} keys ({len(self.explicit_env)}).",
            )
        validated: dict[str, str] = {}
        total_bytes = 0
        for raw_key, raw_value in self.explicit_env.items():
            key = _validate_env_key(raw_key)
            value, val_bytes = _validate_env_value(raw_value, key)
            total_bytes += len(key.encode("utf-8")) + val_bytes
            if total_bytes > ProtocolBounds.MAX_ENV_TOTAL_BYTES:
                raise ValidationError(
                    "env_too_large",
                    f"explicit_env total UTF-8 size exceeds {ProtocolBounds.MAX_ENV_TOTAL_BYTES} bytes.",
                )
            validated[key] = value
        ordered = {key: validated[key] for key in sorted(validated)}
        object.__setattr__(self, "explicit_env", MappingProxyType(ordered))


@dataclass(frozen=True, slots=True)
class DependencyGate:
    """Derived four-level dependency readiness gate for a Task."""

    state: DependencyGateState
    reasons: tuple[ReasonRef, ...] = ()

    def __post_init__(self) -> None:
        if type(self.state) is not DependencyGateState:
            raise ValidationError("invalid_dependency_gate_state", "state must be a DependencyGateState.")
        raw_reasons = _require_sequence_items(self.reasons, "reasons")
        reasons: list[ReasonRef] = []
        for reason in raw_reasons:
            if type(reason) is not ReasonRef:
                raise ValidationError("invalid_reason", "DependencyGate.reasons entries must be ReasonRef.")
            reasons.append(reason)
        object.__setattr__(self, "reasons", tuple(reasons))

    @property
    def is_ready(self) -> bool:
        """Return True iff the dependency gate state is ``READY``."""
        return self.state is DependencyGateState.READY


__all__ = (
    "ENV_KEY_RE",
    "RESERVED_ENV_KEYS",
    "RESERVED_ENV_PREFIXES",
    "TERMINAL_TASK_PHASES",
    "ActiveClaim",
    "AdmissionRole",
    "AgentMode",
    "AttemptPhase",
    "AttemptRecord",
    "BucketAddress",
    "BudgetExhausted",
    "CancellationBarrier",
    "Candidate",
    "DependencyGate",
    "DependencyGateState",
    "EffectivePriority",
    "Exhausted",
    "ExternalVramPolicy",
    "GatherBinding",
    "GroupDispatchState",
    "GroupPriority",
    "GroupRecord",
    "IdleJobState",
    "Lane",
    "LaunchState",
    "MachinePolicy",
    "MachineView",
    "NoFreeCapacity",
    "PendingSubmissionCommit",
    "PlacementMode",
    "RecoveryOutcome",
    "RepairRequired",
    "RepairScope",
    "Selected",
    "SelectionContext",
    "SelectionKey",
    "SelectionOutcome",
    "TaskControl",
    "TaskEnvSpec",
    "TaskPhase",
    "TaskPlacement",
    "TaskRecord",
    "TaskScheduling",
    "TaskSpec",
    "TerminationResult",
    "Unresolved",
    "WorkerMember",
    "WorkerState",
    "is_reserved_env_key",
    "is_valid_env_key",
)
