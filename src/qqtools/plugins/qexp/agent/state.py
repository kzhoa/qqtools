"""Pure zero-I/O single-writer state models for ``qexp.agent``.

Preserves ``IdleCommitKey``, ``CommitKey``, ``LocalCommitKind``,
``DegradedAdmissionState``, and ``InFlightLocalCommit`` unchanged and adds
single-writer ``ReactorState`` and binding/cleanup/quiescence records.
Launch handoff tracking stays solely in ``DetachedRunnerLauncher`` (no
``pending_launches`` mirror here).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal

from ..isolation import BindingKey, LocalCleanupAckEvidence, LocalCleanupIntent, PortRequest
from ..kernel import (
    AcquisitionId,
    AdmissionRole,
    BootId,
    Digest,
    Epoch,
    ExpectedRevision,
    HostId,
    Incarnation,
    InstanceId,
    Lane,
    OperationId,
    ProjectId,
    ReasonRef,
    RequestId,
    Revision,
    RuntimeId,
    TaskId,
    TxId,
    ValidationError,
    require_finite_float,
    require_strict_bool,
    require_strict_int,
)
from ..machine import BorrowGrant, IdleInstanceId, ProjectBinding

if TYPE_CHECKING:
    from .local_probes import GpuProbeSnapshot, IdleReadSnapshot

LocalCleanupStage = Literal["pending_local", "receipt_committed", "ack_in_flight", "ack_committed_retiring"]
LaneQuiescenceState = Literal["quiescent", "active", "unknown"]
BindingResidency = Literal["resident", "dormant"]
AgentModeLiteral = Literal["daemon", "on_demand"]

_CLEANUP_STAGES: tuple[str, ...] = ("pending_local", "receipt_committed", "ack_in_flight", "ack_committed_retiring")
_LANE_QUIESCENCE_STATES: tuple[str, ...] = ("quiescent", "active", "unknown")
_RESIDENCIES: tuple[str, ...] = ("resident", "dormant")
_AGENT_MODES: tuple[str, ...] = ("daemon", "on_demand")


def _require_typed(value: object, expected: type[Any], name: str) -> Any:
    if type(value) is not expected:
        raise ValidationError(f"invalid_{name}", f"{name} must be {expected.__name__}, got {type(value).__name__}.")
    return value


def _require_opt_typed(value: object, expected: type[Any], name: str) -> Any:
    if value is not None:
        _require_typed(value, expected, name)
    return value


def _require_literal(value: object, allowed: tuple[str, ...], name: str) -> Any:
    if type(value) is not str or value not in allowed:
        raise ValidationError(f"invalid_{name}", f"{name} must be one of {allowed}, got {value!r}.")
    return value


def _require_nonempty_str(value: object, name: str) -> str:
    if type(value) is not str or not value or "\x00" in value:
        raise ValidationError(f"invalid_{name}", f"{name} must be a non-empty NUL-free str.")
    return value


def _require_mono(value: object, name: str) -> float:
    return require_finite_float(value, name, min_value=0.0)


@dataclass(frozen=True, slots=True)
class IdleCommitKey:
    """Commit key for Idle Job ledger mutations, distinct from ``InstanceId`` and ``AcquisitionId``."""

    idle_instance_id: IdleInstanceId

    def __post_init__(self) -> None:
        _require_typed(self.idle_instance_id, IdleInstanceId, "idle_instance_id")


CommitKey = AcquisitionId | IdleCommitKey


class LocalCommitKind(StrEnum):
    """Supported serial CAS mutation kinds executed by ``LocalCommitLane``."""

    RESERVE_PROVISIONAL = "reserve_provisional"
    COMMIT_SEND_GATE = "commit_send_gate"
    RELEASE_UNPREPARED_OFFER = "release_unprepared_offer"
    APPLY_TRANSITION = "apply_transition"
    BEGIN_PREEMPTIBLE_LEASE = "begin_preemptible_lease"
    ACTIVATE_PREEMPTIBLE_LEASE_AND_SEND = "activate_preemptible_lease_and_send"
    CONFIRM_PREEMPTIBLE_LEASE_RUNNING = "confirm_preemptible_lease_running"
    REQUEST_PREEMPTIBLE_STOP = "request_preemptible_stop"
    RELEASE_PREEMPTIBLE_LEASE = "release_preemptible_lease"


@dataclass(slots=True)
class DegradedAdmissionState:
    """Explicit machine-wide ``degraded / no-new-admission`` state driven by ``LocalCommitLane``."""

    active: bool = False
    reason: ReasonRef | None = None
    since_mono: float | None = None
    stalled_op_id: OperationId | None = None
    stale_completion_count: int = 0

    def __post_init__(self) -> None:
        require_strict_bool(self.active, "active")
        _require_opt_typed(self.reason, ReasonRef, "reason")
        if self.since_mono is not None:
            self.since_mono = _require_mono(self.since_mono, "since_mono")
        _require_opt_typed(self.stalled_op_id, OperationId, "stalled_op_id")
        require_strict_int(self.stale_completion_count, "stale_completion_count", min_value=0)


@dataclass(frozen=True, slots=True)
class InFlightLocalCommit:
    """Single in-flight local CAS operation tracked per ``CommitKey``."""

    commit_key: CommitKey
    expected_rev: ExpectedRevision | None
    op_id: OperationId
    owner_instance_id: InstanceId
    executor_epoch: Epoch
    registry_revision: Revision
    binding_key: BindingKey | None
    kind: LocalCommitKind
    submitted_mono: float
    tx_id: TxId | None = None
    request_id: RequestId | None = None
    follow_up_request: PortRequest[Any] | None = None

    def __post_init__(self) -> None:
        if type(self.commit_key) not in (AcquisitionId, IdleCommitKey):
            raise ValidationError("invalid_commit_key", f"Unexpected commit_key: {type(self.commit_key).__name__}.")
        _require_opt_typed(self.expected_rev, ExpectedRevision, "expected_rev")
        _require_typed(self.op_id, OperationId, "op_id")
        _require_typed(self.owner_instance_id, InstanceId, "owner_instance_id")
        _require_typed(self.executor_epoch, Epoch, "executor_epoch")
        _require_typed(self.registry_revision, Revision, "registry_revision")
        _require_opt_typed(self.binding_key, BindingKey, "binding_key")
        if not isinstance(self.kind, LocalCommitKind):
            raise ValidationError("invalid_commit_kind", f"kind must be LocalCommitKind, got {type(self.kind)!r}.")
        object.__setattr__(self, "submitted_mono", _require_mono(self.submitted_mono, "submitted_mono"))
        _require_opt_typed(self.tx_id, TxId, "tx_id")
        _require_opt_typed(self.request_id, RequestId, "request_id")
        if self.follow_up_request is not None and not isinstance(self.follow_up_request, PortRequest):
            raise ValidationError("invalid_follow_up_request", "follow_up_request must be PortRequest | None.")


@dataclass(frozen=True, slots=True)
class LocalCleanupKey:
    """Deduplication key for ``LOCAL_BLOCKER`` task-cleanup intents."""

    binding_key: BindingKey
    obligation_id: OperationId
    task_id: TaskId
    cleanup_revision: Revision

    def __post_init__(self) -> None:
        _require_typed(self.binding_key, BindingKey, "binding_key")
        _require_typed(self.obligation_id, OperationId, "obligation_id")
        _require_typed(self.task_id, TaskId, "task_id")
        _require_typed(self.cleanup_revision, Revision, "cleanup_revision")

    @property
    def project_id(self) -> ProjectId:
        return self.binding_key.project_id


@dataclass(slots=True)
class PendingLocalCleanup:
    """Pending ``LOCAL_BLOCKER`` task-cleanup intent tracking deferral, retry, and ack state."""

    key: LocalCleanupKey
    intent: LocalCleanupIntent
    stage: LocalCleanupStage = "pending_local"
    ack_evidence: LocalCleanupAckEvidence | None = None
    defer_until_mono: float = 0.0
    retry_count: int = 0
    last_error: ReasonRef | None = None

    def __post_init__(self) -> None:
        _require_typed(self.key, LocalCleanupKey, "key")
        _require_typed(self.intent, LocalCleanupIntent, "intent")
        if (self.intent.obligation_id, self.intent.task_id, self.intent.cleanup_revision) != (
            self.key.obligation_id,
            self.key.task_id,
            self.key.cleanup_revision,
        ):
            raise ValidationError("cleanup_key_intent_mismatch", "intent identity must match key.")
        _require_literal(self.stage, _CLEANUP_STAGES, "stage")
        _require_opt_typed(self.ack_evidence, LocalCleanupAckEvidence, "ack_evidence")
        self.defer_until_mono = _require_mono(self.defer_until_mono, "defer_until_mono")
        require_strict_int(self.retry_count, "retry_count", min_value=0)
        _require_opt_typed(self.last_error, ReasonRef, "last_error")


class QuiescenceLane(StrEnum):
    """Exact four orthogonal working-set quiescence lanes."""

    SCHEDULER = "scheduler"
    AUTHORITY = "authority"
    OBLIGATIONS = "obligations"
    PUBLICATION = "publication"


@dataclass(frozen=True, slots=True)
class LaneQuiescence:
    """Per-lane quiescence observation recorded for one binding."""

    state: LaneQuiescenceState
    reason: ReasonRef | None = None
    updated_mono: float = 0.0

    def __post_init__(self) -> None:
        _require_literal(self.state, _LANE_QUIESCENCE_STATES, "state")
        _require_opt_typed(self.reason, ReasonRef, "reason")
        object.__setattr__(self, "updated_mono", _require_mono(self.updated_mono, "updated_mono"))


@dataclass(frozen=True, slots=True)
class RetainedCandidate:
    """Retained candidate metadata carried between observation and admission."""

    task_id: TaskId
    lane: Lane
    admission_role: AdmissionRole
    round_id: OperationId
    observed_mono: float
    scope_vector_digest: Digest | None = None
    continuation_cursor: str | None = None

    def __post_init__(self) -> None:
        _require_typed(self.task_id, TaskId, "task_id")
        if not isinstance(self.lane, Lane):
            raise ValidationError("invalid_lane", f"lane must be Lane, got {type(self.lane).__name__}.")
        if not isinstance(self.admission_role, AdmissionRole):
            raise ValidationError("invalid_admission_role", f"Expected AdmissionRole, got {self.admission_role!r}.")
        _require_typed(self.round_id, OperationId, "round_id")
        object.__setattr__(self, "observed_mono", _require_mono(self.observed_mono, "observed_mono"))
        _require_opt_typed(self.scope_vector_digest, Digest, "scope_vector_digest")
        if self.continuation_cursor is not None:
            _require_nonempty_str(self.continuation_cursor, "continuation_cursor")


@dataclass(frozen=True, slots=True)
class PrimaryEmptinessProof:
    """Primary emptiness witness bound to ``binding_gen`` and ``scope_vector_digest``."""

    binding_key: BindingKey
    registry_revision: Revision
    local_wake_turn: int
    scope_vector_digest: Digest
    observed_mono: float
    lane: Lane | None = None
    min_aggregation_needed: int | None = None
    free_gpu_count: int | None = None
    free_cpu_count: int | None = None

    def __post_init__(self) -> None:
        _require_typed(self.binding_key, BindingKey, "binding_key")
        _require_typed(self.registry_revision, Revision, "registry_revision")
        require_strict_int(self.local_wake_turn, "local_wake_turn", min_value=0)
        _require_typed(self.scope_vector_digest, Digest, "scope_vector_digest")
        object.__setattr__(self, "observed_mono", _require_mono(self.observed_mono, "observed_mono"))
        if self.lane is not None and not isinstance(self.lane, Lane):
            raise ValidationError("invalid_lane", f"lane must be Lane | None, got {type(self.lane).__name__}.")
        if self.min_aggregation_needed is not None:
            require_strict_int(self.min_aggregation_needed, "min_aggregation_needed", min_value=0)
        if self.free_gpu_count is not None:
            require_strict_int(self.free_gpu_count, "free_gpu_count", min_value=0)
        if self.free_cpu_count is not None:
            require_strict_int(self.free_cpu_count, "free_cpu_count", min_value=0)

    @property
    def binding_gen(self) -> Incarnation:
        return self.binding_key.binding_gen


@dataclass(frozen=True, slots=True)
class MachineTimer:
    """Monotonic machine-level timer explicitly declaring whether it blocks Idle exit."""

    name: str
    due_mono: float
    idle_blocking: bool = False
    reason: ReasonRef | None = None

    def __post_init__(self) -> None:
        _require_nonempty_str(self.name, "name")
        object.__setattr__(self, "due_mono", _require_mono(self.due_mono, "due_mono"))
        require_strict_bool(self.idle_blocking, "idle_blocking")
        _require_opt_typed(self.reason, ReasonRef, "reason")


@dataclass(slots=True)
class BindingRuntimeState:
    """Per-binding mutable runtime state owned exclusively by the single-writer reactor."""

    binding: ProjectBinding
    residency: BindingResidency = "resident"
    validated_epoch: Epoch | None = None
    validated_registry_rev: Revision | None = None
    initially_reconciled: bool = False
    local_wake_turn: int = 0
    scope_vector_digest: Digest | None = None
    lane_states: dict[QuiescenceLane, LaneQuiescence] = field(default_factory=dict)
    outbox_tail_confirmed: bool = False
    outbox_revision: int | None = None
    snapshot_instance_id: InstanceId | None = None
    snapshot_overdue: bool = False
    last_cold_probe_mono: float | None = None
    next_cold_probe_mono: float = 0.0
    primary_emptiness_proof: PrimaryEmptinessProof | None = None
    retained_candidates: dict[tuple[Lane, AdmissionRole], RetainedCandidate] = field(default_factory=dict)
    pending_obligations_blocking_idle: bool = False
    upgrade_admission_blocked: bool = False
    next_retry_mono: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_typed(self.binding, ProjectBinding, "binding")
        _require_literal(self.residency, _RESIDENCIES, "residency")
        for name, expected in (
            ("validated_epoch", Epoch),
            ("validated_registry_rev", Revision),
            ("scope_vector_digest", Digest),
            ("snapshot_instance_id", InstanceId),
            ("primary_emptiness_proof", PrimaryEmptinessProof),
        ):
            _require_opt_typed(getattr(self, name), expected, name)
        require_strict_int(self.local_wake_turn, "local_wake_turn", min_value=0)
        for flag in (
            "initially_reconciled",
            "outbox_tail_confirmed",
            "snapshot_overdue",
            "pending_obligations_blocking_idle",
            "upgrade_admission_blocked",
        ):
            require_strict_bool(getattr(self, flag), flag)
        if self.outbox_revision is not None:
            require_strict_int(self.outbox_revision, "outbox_revision", min_value=0)
        if self.last_cold_probe_mono is not None:
            self.last_cold_probe_mono = _require_mono(self.last_cold_probe_mono, "last_cold_probe_mono")
        self.next_cold_probe_mono = _require_mono(self.next_cold_probe_mono, "next_cold_probe_mono")

    @property
    def binding_key(self) -> BindingKey:
        b = self.binding
        return BindingKey(runtime_id=b.runtime_id, project_id=b.project_id, binding_gen=b.binding_generation)

    @property
    def binding_gen(self) -> Incarnation:
        return self.binding.binding_generation

    @property
    def dormant(self) -> bool:
        return self.residency == "dormant"

    @property
    def primary_emptiness(self) -> PrimaryEmptinessProof | None:
        return self.primary_emptiness_proof


@dataclass(slots=True)
class ReactorState:
    """Single-writer mutable state owned exclusively by ``AgentReactor``."""

    runtime_id: RuntimeId
    instance_id: InstanceId
    startup_sequence: int
    host_id: HostId
    boot_id: BootId
    pid: int
    start_ticks: int
    executor_epoch: Epoch
    registry_revision: Revision | None = None
    local_wake_turn: int = 0
    policy_rev_requested: Revision = Revision(0)
    policy_rev_acknowledged: Revision | None = None
    agent_mode: AgentModeLiteral = "on_demand"
    loop_interval_s: float = 5.0
    cold_census_complete: bool = False
    responsibility_count: int = 0
    has_consumed_binding: bool = False
    bindings: dict[BindingKey, BindingRuntimeState] = field(default_factory=dict)
    in_flight_commits: dict[CommitKey, InFlightLocalCommit] = field(default_factory=dict)
    pending_local_cleanups: dict[LocalCleanupKey, PendingLocalCleanup] = field(default_factory=dict)
    active_borrow_grants: dict[Lane, BorrowGrant] = field(default_factory=dict)
    gpu_probe: GpuProbeSnapshot | None = None
    idle_read: IdleReadSnapshot | None = None
    admission_degraded: DegradedAdmissionState = field(default_factory=DegradedAdmissionState)
    machine_timers: dict[str, MachineTimer] = field(default_factory=dict)
    idle_since_mono: float | None = None
    sample_seq: int = 0
    stop_requested_signal: int | None = None
    stop_reason: str | None = None

    def __post_init__(self) -> None:
        for name, expected in (
            ("runtime_id", RuntimeId),
            ("instance_id", InstanceId),
            ("host_id", HostId),
            ("boot_id", BootId),
            ("executor_epoch", Epoch),
            ("policy_rev_requested", Revision),
            ("admission_degraded", DegradedAdmissionState),
        ):
            _require_typed(getattr(self, name), expected, name)
        _require_opt_typed(self.registry_revision, Revision, "registry_revision")
        _require_opt_typed(self.policy_rev_acknowledged, Revision, "policy_rev_acknowledged")
        for name, min_val in (
            ("startup_sequence", 1),
            ("pid", 1),
            ("start_ticks", 0),
            ("local_wake_turn", 0),
            ("responsibility_count", 0),
            ("sample_seq", 0),
        ):
            require_strict_int(getattr(self, name), name, min_value=min_val)
        _require_literal(self.agent_mode, _AGENT_MODES, "agent_mode")
        self.loop_interval_s = _require_mono(self.loop_interval_s, "loop_interval_s")
        if self.loop_interval_s <= 0.0:
            raise ValidationError("invalid_loop_interval_s", "loop_interval_s must be strictly positive.")
        require_strict_bool(self.cold_census_complete, "cold_census_complete")
        require_strict_bool(self.has_consumed_binding, "has_consumed_binding")
        if self.idle_since_mono is not None:
            self.idle_since_mono = _require_mono(self.idle_since_mono, "idle_since_mono")
        if self.stop_requested_signal is not None:
            require_strict_int(self.stop_requested_signal, "stop_requested_signal", min_value=1)
        if self.stop_reason is not None:
            _require_nonempty_str(self.stop_reason, "stop_reason")


__all__ = (
    "AgentModeLiteral",
    "BindingResidency",
    "BindingRuntimeState",
    "BorrowGrant",
    "CommitKey",
    "DegradedAdmissionState",
    "IdleCommitKey",
    "InFlightLocalCommit",
    "LaneQuiescence",
    "LaneQuiescenceState",
    "LocalCleanupKey",
    "LocalCleanupStage",
    "LocalCommitKind",
    "MachineTimer",
    "PendingLocalCleanup",
    "PrimaryEmptinessProof",
    "QuiescenceLane",
    "ReactorState",
    "RetainedCandidate",
)
