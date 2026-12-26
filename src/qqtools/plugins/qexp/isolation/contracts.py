"""Frozen 12-family operation contracts, wire DTOs, and request validator for ``qexp.isolation``.

Owns ``IsolationReasonCode`` (namespaced ``isolation:*``), all 12 Request/Response payload
DTOs, ``OPERATION_CONTRACTS`` as the single executable truth shared across all three
``ProjectPort`` implementations and ``HandlerRegistry``, and ``validate_port_request()``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Annotated, Any, Final, Generic, Literal, TypeVar

from ..kernel import (
    AcquisitionId,
    AttemptId,
    AuthorityStatus,
    ConsumeLaunchStatus,
    Digest,
    EffectStatus,
    Epoch,
    ExpectedRevision,
    FencingToken,
    Generation,
    Incarnation,
    InstanceId,
    LaunchId,
    MachineName,
    OperationId,
    PrincipalCapabilities,
    PrincipalKind,
    ProcessIdentity,
    ProgressScope,
    ProjectId,
    ProofVerdict,
    ReasonRef,
    RequestId,
    Revision,
    RuntimeId,
    TaskId,
    TxDecisionStatus,
    TxId,
    TxSubjectKind,
    ValidationError,
    WaitScope,
    effective_capabilities,
    is_valid_utc_timestamp,
)
from .codec import PROTOCOL_VERSION, CodecError, IntRange, SchemaCodec, StrRule, TupleRule

TReq = TypeVar("TReq")
TRes = TypeVar("TRes")

ISOLATION_REASON_NAMESPACE: Final[str] = "isolation"

DelegatorPrincipal = Literal[
    PrincipalKind.LIVE_AGENT,
    PrincipalKind.CLI,
    PrincipalKind.CLI_DRAIN,
]

ServiceClass = Literal["authority", "primary", "background"]

TerminalCommitMode = Literal[
    "active_terminal",
    "historical_terminal",
    "close_unconsumed_launch",
    "ack_release_due",
    "expire_prelaunch",
]

EpochMode = Literal["normal", "stop_epoch"]
PoolEnvelope = Literal["healthy", "degraded", "exceeded", "unknown"]
TaskPhaseLiteral = Literal["queued", "running", "succeeded", "failed", "cancelled", "blocked"]
_OBSERVE_SCOPE_MAX_TASK_STATES: Final[int] = 512

_ALLOWED_DELEGATORS: Final[frozenset[PrincipalKind]] = frozenset(
    {
        PrincipalKind.LIVE_AGENT,
        PrincipalKind.CLI,
        PrincipalKind.CLI_DRAIN,
    }
)

_LIVE_AGENT_ONLY: Final[frozenset[PrincipalKind]] = frozenset({PrincipalKind.LIVE_AGENT})
_LIVE_AGENT_OR_CLI: Final[frozenset[PrincipalKind]] = frozenset({PrincipalKind.LIVE_AGENT, PrincipalKind.CLI})
_LIVE_AGENT_OR_CLI_DRAIN: Final[frozenset[PrincipalKind]] = frozenset(
    {PrincipalKind.LIVE_AGENT, PrincipalKind.CLI_DRAIN}
)
_ALL_DELEGATORS: Final[frozenset[PrincipalKind]] = _ALLOWED_DELEGATORS

DRAIN_CONVERGENCE_OBLIGATIONS: Final[frozenset[str]] = frozenset(
    {
        "terminal_cleanup",
        "release_due_convergence",
        "outbox_tail_drain",
        "recovery_rebind_convergence",
    }
)


def is_drain_allowed_obligation(payload: Any) -> bool:
    """Return True for frozen drain obligations or pinned ``task_cleanup`` acks with evidence."""
    ob_kind = getattr(payload, "obligation_kind", None)
    if ob_kind in DRAIN_CONVERGENCE_OBLIGATIONS:
        return True
    return (
        ob_kind == "task_cleanup"
        and getattr(payload, "obligation_id", None) is not None
        and bool(getattr(payload, "completed_local_cleanup_acks", ()))
    )


_DEFAULT_MAX_PAYLOAD_BYTES: Final[int] = 65_536
_LARGE_OBSERVE_MAX_RESPONSE_BYTES: Final[int] = 131_072
_DEFAULT_OVERDUE_SECONDS: Final[float] = 10.0
_DEFAULT_SOFT_BUDGET_SECONDS: Final[float] = 5.0
_SLICE_SOFT_BUDGET_SECONDS: Final[float] = 2.0
_DEFAULT_BUDGET_ITEMS_LIMIT: Final[int] = 64
_DEFAULT_BUDGET_OPERATIONS_LIMIT: Final[int] = 256
_DEFAULT_BUDGET_BYTES_LIMIT: Final[int] = 256 * 1024
_OBSERVE_SCOPE_BUDGET_ITEMS_LIMIT: Final[int] = 512
_OBSERVE_SCOPE_BUDGET_OPERATIONS_LIMIT: Final[int] = 640
_OBSERVE_SCOPE_BUDGET_BYTES_LIMIT: Final[int] = 8 * 1024 * 1024

_DEFAULT_VALIDATOR_CODEC: Final[SchemaCodec] = SchemaCodec()


# ---------------------------------------------------------------------------
# Isolation Reason Codes & Core Contract Enums
# ---------------------------------------------------------------------------


class IsolationReasonCode(StrEnum):
    """Namespaced reason codes owned exclusively by ``isolation/``."""

    EXECUTOR_EPOCH_FENCED = "executor_epoch_fenced"
    BINDING_AUTHORITY_FENCED = "binding_authority_fenced"
    WORKER_FRAME_TRUNCATED = "worker_frame_truncated"
    WORKER_FRAME_PROTOCOL_ERROR = "worker_frame_protocol_error"
    CODEC_REQUEST_REJECTED = "codec_request_rejected"
    CODEC_RESPONSE_REJECTED = "codec_response_rejected"
    RESPONSE_IDENTITY_MISMATCH = "response_identity_mismatch"
    WORKER_EXITED_WITHOUT_RESPONSE = "worker_exited_without_response"
    REQUEST_EXPIRED = "request_expired"
    ONESHOT_TIMEOUT = "oneshot_timeout"
    COMMIT_SEND_GATE_STALE = "commit_send_gate_stale"
    ALLOW_DRAINING_VIOLATION = "allow_draining_violation"
    CAPABILITY_DENIED = "capability_denied"
    POOL_SATURATED = "pool_saturated"

    def to_ref(self) -> ReasonRef:
        """Convert this code into a namespaced ``kernel.ReasonRef``."""
        return ReasonRef(namespace=ISOLATION_REASON_NAMESPACE, code=self.value)


class BindingPolicy(StrEnum):
    """Four-state binding availability requirement for operation dispatch."""

    ENABLED_ONLY = "enabled_only"
    ALLOW_DISABLED_ACTIVE_WORK = "allow_disabled_active"
    ALLOW_DRAINING = "allow_draining"
    ALLOW_PRE_ELIGIBLE = "allow_pre_eligible"


class EffectModel(StrEnum):
    """Three-state shared-write effect classification for operation families."""

    READ_ONLY = "read_only"
    MUTATING = "mutating"
    MODE_DEPENDENT = "mode_dependent"


@dataclass(frozen=True, slots=True)
class BindingKey:
    """Exact binding identity using ``Incarnation`` for ``binding_gen``."""

    runtime_id: RuntimeId
    project_id: ProjectId
    binding_gen: Incarnation


class OperationKind(StrEnum):
    """Exact 12 orthogonal worker operation families."""

    VALIDATE_AND_RENEW_REGISTRATION = "ValidateAndRenewRegistration"
    PUBLISH_MACHINE_SNAPSHOT = "PublishMachineSnapshot"
    OBSERVE_SCOPE_STATE = "ObserveScopeState"
    OBSERVE_CANDIDATES = "ObserveCandidates"
    COMMIT_CLAIM = "CommitClaim"
    AUTHORIZE_LAUNCH = "AuthorizeLaunch"
    RECONCILE_TX = "ReconcileTx"
    SYNC_RUNNING_ATTEMPT = "SyncRunningAttempt"
    COMMIT_TERMINATION_SIGNAL = "CommitTerminationSignal"
    COMMIT_TERMINAL_ATTEMPT = "CommitTerminalAttempt"
    ADVANCE_OBLIGATION_STEP = "AdvanceObligationStep"
    PUBLISH_PROGRESS = "PublishProgress"


# ---------------------------------------------------------------------------
# 12-Family Strongly Typed Request & Response Payload DTOs
# ---------------------------------------------------------------------------


# #1 ValidateAndRenewRegistration
@dataclass(frozen=True, slots=True)
class ValidateAndRenewRegistrationRequestPayload:
    """Request payload for ``ValidateAndRenewRegistration``."""

    action: Literal["validate", "renew"]
    machine_name: MachineName
    expected_registration_gen: Incarnation | None = None
    expected_revision: ExpectedRevision | None = None


@dataclass(frozen=True, slots=True)
class ValidateAndRenewRegistrationResponsePayload:
    """Response payload for ``ValidateAndRenewRegistration``."""

    action: Literal["validate", "renew"]
    machine_name: MachineName
    registration_gen: Incarnation
    registration_revision: Revision
    eligible: bool
    lease_expires_at: str | None = None
    reason: ReasonRef | None = None


# #2 PublishMachineSnapshot
@dataclass(frozen=True, slots=True)
class PublishMachineSnapshotRequestPayload:
    """Request payload for ``PublishMachineSnapshot``."""

    machine_name: MachineName
    instance_id: InstanceId
    snapshot_seq: Revision
    stop_snapshot: bool
    observed_at: str
    usable_gpu_count: Annotated[int, IntRange(min_value=0, max_value=1024)] = 0
    free_gpu_count: Annotated[int, IntRange(min_value=0, max_value=1024)] = 0
    usable_cpu_count: Annotated[int, IntRange(min_value=0, max_value=65_536)] = 0
    free_cpu_count: Annotated[int, IntRange(min_value=0, max_value=65_536)] = 0
    drain_active: bool = False
    visible_gpu_ids: tuple[int, ...] = ()
    reserved_gpu_ids: tuple[int, ...] = ()
    free_gpu_ids: tuple[int, ...] = ()
    draining_gpu_ids: tuple[int, ...] = ()
    external_busy_gpu_ids: tuple[int, ...] = ()
    external_vram_policy: str | None = None
    gpu_policy_revision: Revision | None = None
    gpu_policy_source: str | None = None
    gpu_discovery_status: str | None = None


@dataclass(frozen=True, slots=True)
class PublishMachineSnapshotResponsePayload:
    """Response payload for ``PublishMachineSnapshot``."""

    machine_name: MachineName
    accepted_snapshot_seq: Revision
    superseded: bool = False
    published_at: str | None = None


# #3 ObserveScopeState
@dataclass(frozen=True, slots=True)
class ObservedTaskState:
    """Compact typed task state item returned by paginated ``ObserveScopeState``."""

    task_id: TaskId
    phase: TaskPhaseLiteral


@dataclass(frozen=True, slots=True)
class ObserveScopeStateRequestPayload:
    """Request payload for ``ObserveScopeState``."""

    scope_kind: Literal["attempt", "scope_fence", "primary_demand", "quiescence", "drain_status"]
    scope_keys: tuple[str, ...] = ()
    task_id: TaskId | None = None
    attempt_id: AttemptId | None = None
    expected_vector_digest: Digest | None = None
    require_enabled_binding: bool = False
    continuation_cursor: Annotated[str, StrRule(min_len=1, max_len=4096)] | None = None
    max_entries: Annotated[int, IntRange(min_value=1, max_value=_OBSERVE_SCOPE_MAX_TASK_STATES)] | None = None


@dataclass(frozen=True, slots=True)
class ObserveScopeStateResponsePayload:
    """Response payload for ``ObserveScopeState``."""

    scope_kind: Literal["attempt", "scope_fence", "primary_demand", "quiescence", "drain_status"]
    verdict: ProofVerdict
    scope_vector_digest: Digest | None = None
    has_demand: bool | None = None
    quiescent: bool | None = None
    continuation_cursor: str | None = None
    summary_entries: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    more: bool = False
    task_states: Annotated[tuple[ObservedTaskState, ...], TupleRule(max_len=_OBSERVE_SCOPE_MAX_TASK_STATES)] = ()
    min_aggregation_needed: int | None = field(default=None, metadata={"omit_if_none": True})
    outbox_revision: int | None = field(default=None, metadata={"omit_if_none": True})
    sampled_free_gpu_count: int | None = field(default=None, metadata={"omit_if_none": True})
    sampled_free_cpu_count: int | None = field(default=None, metadata={"omit_if_none": True})
    gather_maintenance_task_id: TaskId | None = field(default=None, metadata={"omit_if_none": True})


# #4 ObserveCandidates
@dataclass(frozen=True, slots=True)
class ObserveCandidatesRequestPayload:
    """Request payload for ``ObserveCandidates``."""

    lane: Literal["gpu", "cpu"]
    admission_role: str
    round_id: OperationId
    max_candidates: Annotated[int, IntRange(min_value=1, max_value=256)] = 16
    continuation_cursor: str | None = None
    expected_capacity_digest: Digest | None = None


@dataclass(frozen=True, slots=True)
class ObserveCandidatesResponsePayload:
    """Response payload for ``ObserveCandidates``."""

    round_id: OperationId
    verdict: ProofVerdict
    candidate_task_ids: tuple[TaskId, ...] = ()
    continuation_cursor: str | None = None
    more: bool = False
    scope_vector_digest: Digest | None = None
    candidate_entries: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    gather_maintenance_task_id: str | None = field(default=None, metadata={"omit_if_none": True})
    gather_maintenance_reason: str | None = field(default=None, metadata={"omit_if_none": True})


# #5 CommitClaim
@dataclass(frozen=True, slots=True)
class CommitClaimRequestPayload:
    """Request payload for ``CommitClaim`` (always requires ``CommitSendGate``)."""

    task_id: TaskId
    acquisition_id: AcquisitionId
    machine_name: MachineName
    lane: Literal["gpu", "cpu"]
    expected_task_rev: ExpectedRevision
    claim_digest: Digest
    gpu_ids: tuple[int, ...] = ()
    cpu_count: Annotated[int, IntRange(min_value=0, max_value=65_536)] = 0
    admitted_as_borrow: bool = False
    expected_group_worker_set_epoch: int | None = field(default=None, metadata={"omit_if_none": True})
    expected_worker_state_epoch: int | None = field(default=None, metadata={"omit_if_none": True})
    gather_target_group_gpu_usage: int | None = field(default=None, metadata={"omit_if_none": True})
    gather_target_group_name: str | None = field(default=None, metadata={"omit_if_none": True})


@dataclass(frozen=True, slots=True)
class CommitClaimResponsePayload:
    """Response payload for ``CommitClaim``."""

    task_id: TaskId
    acquisition_id: AcquisitionId
    decision: TxDecisionStatus
    attempt_id: AttemptId | None = None
    fencing_token: FencingToken | None = None
    task_rev: Revision | None = None
    reason: ReasonRef | None = None


# #6 AuthorizeLaunch
@dataclass(frozen=True, slots=True)
class AuthorizeLaunchRequestPayload:
    """Request payload for ``AuthorizeLaunch``."""

    task_id: TaskId
    attempt_id: AttemptId
    fencing_token: FencingToken
    launch_id: LaunchId
    acquisition_id: AcquisitionId
    expected_task_rev: ExpectedRevision
    authorization_digest: Digest


@dataclass(frozen=True, slots=True)
class AuthorizeLaunchResponsePayload:
    """Response payload for ``AuthorizeLaunch``."""

    task_id: TaskId
    attempt_id: AttemptId
    launch_id: LaunchId
    decision: TxDecisionStatus
    task_rev: Revision | None = None
    consume_status: ConsumeLaunchStatus | None = None
    reason: ReasonRef | None = None
    launch_handoff_timeout_seconds: float | None = None


# #7 ReconcileTx
@dataclass(frozen=True, slots=True)
class ReconcileTxRequestPayload:
    """Request payload for ``ReconcileTx``."""

    mode: Literal["execution_reconcile", "scope_fence_seal"]
    subject_kind: TxSubjectKind
    task_id: TaskId
    original_tx_id: TxId
    input_digest: Digest
    attempt_id: AttemptId | None = None
    acquisition_id: AcquisitionId | None = None
    scope_key: str | None = None


@dataclass(frozen=True, slots=True)
class ReconcileTxResponsePayload:
    """Wire response DTO carrying kernel handoff values (local routing stays in ``machine/``)."""

    subject_kind: TxSubjectKind
    task_id: TaskId
    attempt_id: AttemptId | None
    acquisition_id: AcquisitionId | None
    tx_id: TxId
    input_digest: Digest
    decision: TxDecisionStatus
    current_disposition: str
    reason: ReasonRef | None = None
    fencing_token: FencingToken | None = field(default=None, metadata={"omit_if_none": True})


# #8 SyncRunningAttempt
@dataclass(frozen=True, slots=True)
class SyncRunningAttemptRequestPayload:
    """Request payload for ``SyncRunningAttempt``."""

    sync_kind: Literal["renew_lease", "publish_running"]
    task_id: TaskId
    attempt_id: AttemptId
    fencing_token: FencingToken
    lease_expires_at: str | None = None
    process_identity: ProcessIdentity | None = None
    expected_task_rev: ExpectedRevision | None = None


@dataclass(frozen=True, slots=True)
class SyncRunningAttemptResponsePayload:
    """Response payload for ``SyncRunningAttempt``."""

    sync_kind: Literal["renew_lease", "publish_running"]
    task_id: TaskId
    attempt_id: AttemptId
    fencing_token: FencingToken
    accepted: bool
    lease_expires_at: str | None = None
    task_rev: Revision | None = None
    reason: ReasonRef | None = None


# #9 CommitTerminationSignal
@dataclass(frozen=True, slots=True)
class CommitTerminationSignalRequestPayload:
    """Request payload for ``CommitTerminationSignal`` (checks ``PUBLISH_EXECUTION_STATE``)."""

    task_id: TaskId
    attempt_id: AttemptId
    fencing_token: FencingToken
    signal_kind: Literal["sigterm", "sigkill", "cancel_request"]
    decision_id: OperationId
    requested_at: str
    reason: ReasonRef | None = None
    process_identity: ProcessIdentity | None = field(default=None, metadata={"omit_if_none": True})


@dataclass(frozen=True, slots=True)
class CommitTerminationSignalResponsePayload:
    """Response payload for ``CommitTerminationSignal``."""

    task_id: TaskId
    attempt_id: AttemptId
    decision_id: OperationId
    decision: TxDecisionStatus
    task_rev: Revision | None = None
    reason: ReasonRef | None = None


# #10 CommitTerminalAttempt
@dataclass(frozen=True, slots=True)
class CommitTerminalAttemptRequestPayload:
    """Request payload for ``CommitTerminalAttempt`` across all 5 frozen modes."""

    mode: TerminalCommitMode
    task_id: TaskId
    attempt_id: AttemptId
    fencing_token: FencingToken
    transition_digest: Digest
    acquisition_id: AcquisitionId | None = None
    exit_code: int | None = None
    terminal_status: str | None = None
    terminated_at: str | None = None
    expected_task_rev: ExpectedRevision | None = None
    release_due_effect_id: str | None = field(default=None, metadata={"omit_if_none": True})
    signal: int | None = field(default=None, metadata={"omit_if_none": True})


@dataclass(frozen=True, slots=True)
class CommitTerminalAttemptResponsePayload:
    """Response payload for ``CommitTerminalAttempt``."""

    mode: TerminalCommitMode
    task_id: TaskId
    attempt_id: AttemptId
    decision: TxDecisionStatus
    task_rev: Revision | None = None
    release_due_acked: bool = False
    reason: ReasonRef | None = None


# #11 AdvanceObligationStep
@dataclass(frozen=True, slots=True)
class LocalCleanupIntent:
    """Exact 8-field cross-process local cleanup handoff DTO emitted by ``entry/worker.py``."""

    obligation_id: OperationId
    task_id: TaskId
    cleanup_revision: Revision
    required_local_machine: MachineName
    expected_attempt_ids: tuple[AttemptId, ...]
    shared_proof_kind: str
    shared_proof_ref: str
    shared_proof_digest: Digest


@dataclass(frozen=True, slots=True)
class LocalCleanupAckEvidence:
    """Strong local cleanup acknowledgement evidence; strictly rejects ``none_present``."""

    proof_kind: Literal["cleanup_receipt", "verified_no_local_residue"]
    receipt_id: Annotated[str, StrRule(min_len=1, max_len=128)]
    receipt_digest: Digest
    cleaned_acquisition_ids: tuple[AcquisitionId, ...]
    verified_attempt_ids: tuple[AttemptId, ...]
    completed_at: str

    def __post_init__(self) -> None:
        if self.proof_kind not in ("cleanup_receipt", "verified_no_local_residue"):
            raise ValidationError(
                "invalid_cleanup_proof_kind",
                f"LocalCleanupAckEvidence.proof_kind must be 'cleanup_receipt' or "
                f"'verified_no_local_residue', got {self.proof_kind!r}.",
            )
        if type(self.receipt_id) is not str or not 1 <= len(self.receipt_id) <= 128 or "\x00" in self.receipt_id:
            raise ValidationError(
                "invalid_receipt_id",
                f"LocalCleanupAckEvidence.receipt_id must be 1..128 non-NUL chars: {self.receipt_id!r}.",
            )
        if type(self.receipt_digest) is not Digest:
            raise ValidationError(
                "invalid_receipt_digest",
                "LocalCleanupAckEvidence.receipt_digest must be a kernel Digest.",
            )


@dataclass(frozen=True, slots=True)
class AdvanceObligationStepRequestPayload:
    """Wire request DTO for ``AdvanceObligationStep`` including local cleanup acknowledgements."""

    obligation_id: OperationId | None
    obligation_kind: str | None
    generation: Generation | None
    phase: str | None
    expected_cursor: str | None = None
    expected_cursor_digest: Digest | None = None
    expected_progress_rev: Revision | None = None
    draining_only: bool = False
    completed_local_cleanup_acks: tuple[LocalCleanupAckEvidence, ...] = ()
    gather_maintenance_task_id: str | None = field(default=None, metadata={"omit_if_none": True})
    outbox_continuation: str | None = field(default=None, metadata={"omit_if_none": True})


@dataclass(frozen=True, slots=True)
class AdvanceObligationStepResponsePayload:
    """Wire response DTO for ``AdvanceObligationStep`` including optional cleanup handoff."""

    obligation_id: OperationId | None
    progress_scope: ProgressScope
    wait_scope: WaitScope
    next_cursor: str | None
    more: bool
    idle_blocking: bool
    local_cleanup_intent: LocalCleanupIntent | None = None
    outbox_continuation: str | None = field(default=None, metadata={"omit_if_none": True})
    outbox_revision: int | None = field(default=None, metadata={"omit_if_none": True})


# #12 PublishProgress
@dataclass(frozen=True, slots=True)
class PublishProgressRequestPayload:
    """Request payload for ``PublishProgress``."""

    task_id: TaskId
    attempt_id: AttemptId
    fencing_token: FencingToken
    producer_context_id: str
    progress_seq: Annotated[int, IntRange(min_value=0)]
    payload_json: str
    payload_digest: Digest
    observed_at: str | None = field(default=None, metadata={"omit_if_none": True})

    def __post_init__(self) -> None:
        if self.observed_at is not None and (
            type(self.observed_at) is not str or not is_valid_utc_timestamp(self.observed_at)
        ):
            raise ValidationError(
                "invalid_observed_at",
                f"observed_at must be a strict UTC timestamp or None, got {self.observed_at!r}.",
            )


@dataclass(frozen=True, slots=True)
class PublishProgressResponsePayload:
    """Response payload for ``PublishProgress``."""

    task_id: TaskId
    attempt_id: AttemptId
    accepted_progress_seq: Annotated[int, IntRange(min_value=0)]
    superseded: bool = False


# ---------------------------------------------------------------------------
# Operation Contracts & Single Executable Validator
# ---------------------------------------------------------------------------


def _is_registration_renew(payload: Any) -> bool:
    return isinstance(payload, ValidateAndRenewRegistrationRequestPayload) and payload.action == "renew"


@dataclass(frozen=True, slots=True)
class OperationContract:
    """Declarative contract specification for one of the 12 worker operation families."""

    kind: OperationKind
    effect_model: EffectModel
    requires_send_gate: bool
    binding_policy: BindingPolicy
    default_service_class: ServiceClass
    allowed_service_classes: frozenset[ServiceClass]
    inherits_caller_class: bool
    required_capabilities: PrincipalCapabilities
    request_payload_type: type[Any]
    response_payload_type: type[Any]
    max_request_bytes: int = _DEFAULT_MAX_PAYLOAD_BYTES
    max_response_bytes: int = _DEFAULT_MAX_PAYLOAD_BYTES
    overdue_seconds: float = _DEFAULT_OVERDUE_SECONDS
    soft_budget_seconds: float = _DEFAULT_SOFT_BUDGET_SECONDS
    budget_items_limit: int = _DEFAULT_BUDGET_ITEMS_LIMIT
    budget_operations_limit: int = _DEFAULT_BUDGET_OPERATIONS_LIMIT
    budget_bytes_limit: int = _DEFAULT_BUDGET_BYTES_LIMIT
    mutating_predicate: Callable[[Any], bool] | None = None


OPERATION_CONTRACTS: Final[Mapping[OperationKind, OperationContract]] = MappingProxyType(
    {
        OperationKind.VALIDATE_AND_RENEW_REGISTRATION: OperationContract(
            kind=OperationKind.VALIDATE_AND_RENEW_REGISTRATION,
            effect_model=EffectModel.MODE_DEPENDENT,
            requires_send_gate=False,
            binding_policy=BindingPolicy.ALLOW_PRE_ELIGIBLE,
            default_service_class="background",
            allowed_service_classes=frozenset({"authority", "primary", "background"}),
            inherits_caller_class=True,
            required_capabilities=PrincipalCapabilities.OBSERVE,
            request_payload_type=ValidateAndRenewRegistrationRequestPayload,
            response_payload_type=ValidateAndRenewRegistrationResponsePayload,
            mutating_predicate=_is_registration_renew,
        ),
        OperationKind.PUBLISH_MACHINE_SNAPSHOT: OperationContract(
            kind=OperationKind.PUBLISH_MACHINE_SNAPSHOT,
            effect_model=EffectModel.MUTATING,
            requires_send_gate=False,
            binding_policy=BindingPolicy.ALLOW_DISABLED_ACTIVE_WORK,
            default_service_class="background",
            allowed_service_classes=frozenset({"authority", "background"}),
            inherits_caller_class=False,
            required_capabilities=PrincipalCapabilities.MUTATE_REGISTRATION,
            request_payload_type=PublishMachineSnapshotRequestPayload,
            response_payload_type=PublishMachineSnapshotResponsePayload,
        ),
        OperationKind.OBSERVE_SCOPE_STATE: OperationContract(
            kind=OperationKind.OBSERVE_SCOPE_STATE,
            effect_model=EffectModel.READ_ONLY,
            requires_send_gate=False,
            binding_policy=BindingPolicy.ALLOW_DISABLED_ACTIVE_WORK,
            default_service_class="background",
            allowed_service_classes=frozenset({"authority", "primary", "background"}),
            inherits_caller_class=True,
            required_capabilities=PrincipalCapabilities.OBSERVE,
            request_payload_type=ObserveScopeStateRequestPayload,
            response_payload_type=ObserveScopeStateResponsePayload,
            max_response_bytes=_LARGE_OBSERVE_MAX_RESPONSE_BYTES,
            soft_budget_seconds=_SLICE_SOFT_BUDGET_SECONDS,
            budget_items_limit=_OBSERVE_SCOPE_BUDGET_ITEMS_LIMIT,
            budget_operations_limit=_OBSERVE_SCOPE_BUDGET_OPERATIONS_LIMIT,
            budget_bytes_limit=_OBSERVE_SCOPE_BUDGET_BYTES_LIMIT,
        ),
        OperationKind.OBSERVE_CANDIDATES: OperationContract(
            kind=OperationKind.OBSERVE_CANDIDATES,
            effect_model=EffectModel.READ_ONLY,
            requires_send_gate=False,
            binding_policy=BindingPolicy.ENABLED_ONLY,
            default_service_class="primary",
            allowed_service_classes=frozenset({"primary"}),
            inherits_caller_class=False,
            required_capabilities=PrincipalCapabilities.OBSERVE,
            request_payload_type=ObserveCandidatesRequestPayload,
            response_payload_type=ObserveCandidatesResponsePayload,
            max_response_bytes=_LARGE_OBSERVE_MAX_RESPONSE_BYTES,
            soft_budget_seconds=_SLICE_SOFT_BUDGET_SECONDS,
            budget_operations_limit=_OBSERVE_SCOPE_BUDGET_OPERATIONS_LIMIT,
            budget_bytes_limit=_OBSERVE_SCOPE_BUDGET_BYTES_LIMIT,
        ),
        OperationKind.COMMIT_CLAIM: OperationContract(
            kind=OperationKind.COMMIT_CLAIM,
            effect_model=EffectModel.MUTATING,
            requires_send_gate=True,
            binding_policy=BindingPolicy.ENABLED_ONLY,
            default_service_class="primary",
            allowed_service_classes=frozenset({"primary"}),
            inherits_caller_class=False,
            required_capabilities=PrincipalCapabilities.CLAIM_AND_RENEW,
            request_payload_type=CommitClaimRequestPayload,
            response_payload_type=CommitClaimResponsePayload,
        ),
        OperationKind.AUTHORIZE_LAUNCH: OperationContract(
            kind=OperationKind.AUTHORIZE_LAUNCH,
            effect_model=EffectModel.MUTATING,
            requires_send_gate=False,
            binding_policy=BindingPolicy.ENABLED_ONLY,
            default_service_class="primary",
            allowed_service_classes=frozenset({"primary"}),
            inherits_caller_class=False,
            required_capabilities=PrincipalCapabilities.CLAIM_AND_RENEW,
            request_payload_type=AuthorizeLaunchRequestPayload,
            response_payload_type=AuthorizeLaunchResponsePayload,
        ),
        OperationKind.RECONCILE_TX: OperationContract(
            kind=OperationKind.RECONCILE_TX,
            effect_model=EffectModel.MUTATING,
            requires_send_gate=False,
            binding_policy=BindingPolicy.ALLOW_DISABLED_ACTIVE_WORK,
            default_service_class="authority",
            allowed_service_classes=frozenset({"authority", "primary", "background"}),
            inherits_caller_class=True,
            required_capabilities=PrincipalCapabilities.PUBLISH_EXECUTION_STATE,
            request_payload_type=ReconcileTxRequestPayload,
            response_payload_type=ReconcileTxResponsePayload,
        ),
        OperationKind.SYNC_RUNNING_ATTEMPT: OperationContract(
            kind=OperationKind.SYNC_RUNNING_ATTEMPT,
            effect_model=EffectModel.MUTATING,
            requires_send_gate=False,
            binding_policy=BindingPolicy.ALLOW_DISABLED_ACTIVE_WORK,
            default_service_class="authority",
            allowed_service_classes=frozenset({"authority"}),
            inherits_caller_class=False,
            required_capabilities=PrincipalCapabilities.CLAIM_AND_RENEW,
            request_payload_type=SyncRunningAttemptRequestPayload,
            response_payload_type=SyncRunningAttemptResponsePayload,
        ),
        OperationKind.COMMIT_TERMINATION_SIGNAL: OperationContract(
            kind=OperationKind.COMMIT_TERMINATION_SIGNAL,
            effect_model=EffectModel.MUTATING,
            requires_send_gate=False,
            binding_policy=BindingPolicy.ALLOW_DISABLED_ACTIVE_WORK,
            default_service_class="authority",
            allowed_service_classes=frozenset({"authority"}),
            inherits_caller_class=False,
            required_capabilities=PrincipalCapabilities.PUBLISH_EXECUTION_STATE,
            request_payload_type=CommitTerminationSignalRequestPayload,
            response_payload_type=CommitTerminationSignalResponsePayload,
        ),
        OperationKind.COMMIT_TERMINAL_ATTEMPT: OperationContract(
            kind=OperationKind.COMMIT_TERMINAL_ATTEMPT,
            effect_model=EffectModel.MUTATING,
            requires_send_gate=False,
            binding_policy=BindingPolicy.ALLOW_DISABLED_ACTIVE_WORK,
            default_service_class="authority",
            allowed_service_classes=frozenset({"authority", "background"}),
            inherits_caller_class=False,
            required_capabilities=PrincipalCapabilities.PUBLISH_EXECUTION_STATE,
            request_payload_type=CommitTerminalAttemptRequestPayload,
            response_payload_type=CommitTerminalAttemptResponsePayload,
        ),
        OperationKind.ADVANCE_OBLIGATION_STEP: OperationContract(
            kind=OperationKind.ADVANCE_OBLIGATION_STEP,
            effect_model=EffectModel.MUTATING,
            requires_send_gate=False,
            binding_policy=BindingPolicy.ALLOW_DRAINING,
            default_service_class="background",
            allowed_service_classes=frozenset({"background"}),
            inherits_caller_class=False,
            required_capabilities=PrincipalCapabilities.ADVANCE_OBLIGATION,
            request_payload_type=AdvanceObligationStepRequestPayload,
            response_payload_type=AdvanceObligationStepResponsePayload,
            soft_budget_seconds=_SLICE_SOFT_BUDGET_SECONDS,
        ),
        OperationKind.PUBLISH_PROGRESS: OperationContract(
            kind=OperationKind.PUBLISH_PROGRESS,
            effect_model=EffectModel.MUTATING,
            requires_send_gate=False,
            binding_policy=BindingPolicy.ALLOW_DISABLED_ACTIVE_WORK,
            default_service_class="background",
            allowed_service_classes=frozenset({"background"}),
            inherits_caller_class=False,
            required_capabilities=PrincipalCapabilities.PUBLISH_EXECUTION_STATE,
            request_payload_type=PublishProgressRequestPayload,
            response_payload_type=PublishProgressResponsePayload,
            soft_budget_seconds=_SLICE_SOFT_BUDGET_SECONDS,
        ),
    }
)


# ---------------------------------------------------------------------------
# Port Envelopes & Pool Diagnostics DTOs
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PortRequest(Generic[TReq]):
    """Caller request submitted to any ``ProjectPort`` implementation."""

    request_id: RequestId
    tx_id: TxId
    operation_kind: OperationKind
    binding_key: BindingKey
    canonical_shared_root: str
    registry_revision: Revision
    delegator_principal: DelegatorPrincipal
    actor_capabilities: PrincipalCapabilities
    binding_enabled: bool
    source_revisions: Mapping[str, Revision | Digest | None]
    payload: TReq
    deadline_mono: float | None = None
    submit_deadline_mono: float | None = None


@dataclass(frozen=True, slots=True)
class RequestEnvelope(Generic[TReq]):
    """Wire request envelope serialized across the ``QXP2`` socket boundary."""

    protocol_version: int
    runtime_id: RuntimeId
    executor_epoch: Epoch
    request_id: RequestId
    tx_id: TxId
    operation_kind: OperationKind
    binding_key: BindingKey
    canonical_shared_root: str
    registry_revision: Revision
    delegator_principal: DelegatorPrincipal
    binding_enabled: bool
    source_revisions: Mapping[str, Revision | Digest | None]
    deadline_mono: float | None
    payload: TReq


@dataclass(frozen=True, slots=True)
class ResponseEnvelope(Generic[TRes]):
    """Wire response envelope carrying all 11 echoed identity fields and two-axis outcome."""

    protocol_version: int
    runtime_id: RuntimeId
    executor_epoch: Epoch
    request_id: RequestId
    tx_id: TxId
    operation_kind: OperationKind
    binding_key: BindingKey
    registry_revision: Revision
    worker_slot: int | None
    worker_pid: int
    worker_start_ticks: int
    authority_status: AuthorityStatus
    effect_status: EffectStatus
    reason: ReasonRef | None = None
    worker_retiring: bool = False
    payload: TRes | None = None


@dataclass(frozen=True, slots=True)
class PortEvent(Generic[TRes]):
    """Normalized two-axis outcome emitted by ``ProjectPort.poll()`` / ``execute()``."""

    request_id: RequestId
    tx_id: TxId
    operation_kind: OperationKind
    binding_key: BindingKey
    executor_epoch: Epoch
    registry_revision: Revision
    authority_status: AuthorityStatus
    effect_status: EffectStatus
    reason: ReasonRef | None
    payload: TRes | None
    worker_slot: int | None
    latency_ms: float


@dataclass(frozen=True, slots=True)
class SlotDiagnostic:
    """Read-only per-slot status snapshot for diagnostics and health telemetry."""

    slot_index: int
    state: str
    binding_key: BindingKey | None = None
    request_id: RequestId | None = None
    worker_pid: int | None = None
    worker_start_ticks: int | None = None
    overdue: bool = False
    age_ms: float | None = None


@dataclass(frozen=True, slots=True)
class PoolHealthSnapshot:
    """Aggregate health projection for the 4-slot worker sandbox pool."""

    protocol_version: int
    executor_epoch: Epoch | None
    epoch_active: bool
    epoch_mode: EpochMode
    capacity: int
    supported_hang_limit: int
    active_worker_count: int
    idle_worker_count: int
    overdue_worker_count: int
    foreign_occupied_slot_count: int
    unreaped_worker_count: int
    buffered_event_count: int
    free_slot_count: int
    envelope: PoolEnvelope
    oldest_overdue_mono: float | None
    blocking_project_ids: tuple[ProjectId, ...]
    slot_states: tuple[SlotDiagnostic, ...]


@dataclass(frozen=True, slots=True)
class SubmitReceipt:
    """Receipt returned when ``ProjectPort.submit()`` accepts a request into a worker slot."""

    request_id: RequestId
    tx_id: TxId
    operation_kind: OperationKind
    binding_key: BindingKey
    executor_epoch: Epoch
    worker_slot: int
    accepted_at_mono: float


@dataclass(frozen=True, slots=True)
class StopEpochSummary:
    """Summary emitted by ``ProjectPort.end_stop_epoch()`` after the 2.0s stop window."""

    executor_epoch: Epoch
    budget_seconds: float
    elapsed_seconds: float
    published_projects: tuple[ProjectId, ...]
    failed_projects: tuple[ProjectId, ...]
    skipped_blocked_projects: tuple[ProjectId, ...]
    timed_out: bool


# ---------------------------------------------------------------------------
# Single Executable Request Validation Truth
# ---------------------------------------------------------------------------


class ContractViolationError(Exception):
    """Raised whenever a ``PortRequest`` violates its ``OperationContract``."""

    def __init__(
        self,
        message: str,
        *,
        reason: ReasonRef | None = None,
        operation_kind: OperationKind | None = None,
    ) -> None:
        super().__init__(message)
        self.reason: ReasonRef = IsolationReasonCode.CAPABILITY_DENIED.to_ref() if reason is None else reason
        self.operation_kind = operation_kind


def _has_capability(granted: PrincipalCapabilities, required: PrincipalCapabilities) -> bool:
    return (granted.value & required.value) == required.value


def _require_delegator(
    delegator: PrincipalKind,
    allowed: frozenset[PrincipalKind],
    kind: OperationKind,
    detail: str,
) -> None:
    if delegator not in allowed:
        raise ContractViolationError(
            f"{kind.value}: delegator {delegator.value!r} is not permitted for {detail}",
            reason=IsolationReasonCode.CAPABILITY_DENIED.to_ref(),
            operation_kind=kind,
        )


def _require_any_capability(
    granted: PrincipalCapabilities,
    options: tuple[PrincipalCapabilities, ...],
    kind: OperationKind,
    detail: str,
) -> None:
    if not any(_has_capability(granted, option) for option in options):
        raise ContractViolationError(
            f"{kind.value}: actor_capabilities {granted!r} missing required capability for {detail}",
            reason=IsolationReasonCode.CAPABILITY_DENIED.to_ref(),
            operation_kind=kind,
        )


def _validate_operation_rules(request: PortRequest[Any], contract: OperationContract) -> None:
    kind = contract.kind
    delegator = request.delegator_principal
    caps = request.actor_capabilities
    payload = request.payload

    if kind is OperationKind.VALIDATE_AND_RENEW_REGISTRATION:
        _require_delegator(delegator, _LIVE_AGENT_OR_CLI, kind, f"action={payload.action!r}")
        required = (
            PrincipalCapabilities.MUTATE_REGISTRATION if payload.action == "renew" else PrincipalCapabilities.OBSERVE
        )
        _require_any_capability(caps, (required,), kind, f"action={payload.action!r}")
        return

    if kind is OperationKind.PUBLISH_MACHINE_SNAPSHOT:
        _require_delegator(delegator, _LIVE_AGENT_ONLY, kind, "machine snapshot publication")
        _require_any_capability(caps, (PrincipalCapabilities.MUTATE_REGISTRATION,), kind, "machine snapshot")
        return

    if kind is OperationKind.OBSERVE_SCOPE_STATE:
        _require_delegator(delegator, _ALL_DELEGATORS, kind, "scope observation")
        _require_any_capability(caps, (PrincipalCapabilities.OBSERVE,), kind, "scope observation")
        if payload.require_enabled_binding and not request.binding_enabled:
            raise ContractViolationError(
                f"{kind.value}: require_enabled_binding=True requires an enabled binding",
                reason=IsolationReasonCode.BINDING_AUTHORITY_FENCED.to_ref(),
                operation_kind=kind,
            )
        return

    if kind is OperationKind.OBSERVE_CANDIDATES:
        _require_delegator(delegator, _LIVE_AGENT_ONLY, kind, "candidate observation")
        _require_any_capability(caps, (PrincipalCapabilities.OBSERVE,), kind, "candidate observation")
        return

    if kind in (OperationKind.COMMIT_CLAIM, OperationKind.AUTHORIZE_LAUNCH):
        _require_delegator(delegator, _LIVE_AGENT_ONLY, kind, kind.value)
        _require_any_capability(caps, (PrincipalCapabilities.CLAIM_AND_RENEW,), kind, kind.value)
        return

    if kind is OperationKind.RECONCILE_TX:
        if payload.mode == "execution_reconcile":
            _require_delegator(delegator, _LIVE_AGENT_OR_CLI_DRAIN, kind, "mode='execution_reconcile'")
            _require_any_capability(
                caps,
                (PrincipalCapabilities.PUBLISH_EXECUTION_STATE, PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP),
                kind,
                "mode='execution_reconcile'",
            )
        elif payload.mode == "scope_fence_seal":
            _require_delegator(delegator, _LIVE_AGENT_OR_CLI, kind, "mode='scope_fence_seal'")
            _require_any_capability(
                caps,
                (PrincipalCapabilities.ADVANCE_OBLIGATION,),
                kind,
                "mode='scope_fence_seal'",
            )
        else:
            raise ContractViolationError(
                f"{kind.value}: unsupported mode {payload.mode!r}",
                reason=IsolationReasonCode.CODEC_REQUEST_REJECTED.to_ref(),
                operation_kind=kind,
            )
        return

    if kind is OperationKind.SYNC_RUNNING_ATTEMPT:
        _require_delegator(delegator, _LIVE_AGENT_ONLY, kind, f"sync_kind={payload.sync_kind!r}")
        required = (
            PrincipalCapabilities.CLAIM_AND_RENEW
            if payload.sync_kind == "renew_lease"
            else PrincipalCapabilities.PUBLISH_EXECUTION_STATE
        )
        _require_any_capability(caps, (required,), kind, f"sync_kind={payload.sync_kind!r}")
        return

    if kind is OperationKind.COMMIT_TERMINATION_SIGNAL:
        # Shared RPC checks PUBLISH_EXECUTION_STATE only; local SEND_SIGNAL is stripped from WORKER.
        _require_delegator(delegator, _LIVE_AGENT_ONLY, kind, "termination signal commit")
        _require_any_capability(
            caps,
            (PrincipalCapabilities.PUBLISH_EXECUTION_STATE,),
            kind,
            "termination signal commit",
        )
        return

    if kind is OperationKind.COMMIT_TERMINAL_ATTEMPT:
        if payload.mode == "close_unconsumed_launch":
            _require_delegator(delegator, _LIVE_AGENT_ONLY, kind, "mode='close_unconsumed_launch'")
            _require_any_capability(
                caps,
                (PrincipalCapabilities.PUBLISH_EXECUTION_STATE,),
                kind,
                "mode='close_unconsumed_launch'",
            )
        elif payload.mode in (
            "active_terminal",
            "historical_terminal",
            "ack_release_due",
            "expire_prelaunch",
        ):
            _require_delegator(delegator, _LIVE_AGENT_OR_CLI_DRAIN, kind, f"mode={payload.mode!r}")
            _require_any_capability(
                caps,
                (PrincipalCapabilities.PUBLISH_EXECUTION_STATE, PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP),
                kind,
                f"mode={payload.mode!r}",
            )
        else:
            raise ContractViolationError(
                f"{kind.value}: unsupported terminal mode {payload.mode!r}",
                reason=IsolationReasonCode.CODEC_REQUEST_REJECTED.to_ref(),
                operation_kind=kind,
            )
        return

    if kind is OperationKind.ADVANCE_OBLIGATION_STEP:
        _require_delegator(delegator, _ALL_DELEGATORS, kind, "obligation step")
        _require_any_capability(
            caps,
            (PrincipalCapabilities.ADVANCE_OBLIGATION, PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP),
            kind,
            "obligation step",
        )
        drain_restricted = (
            not request.binding_enabled
            or payload.draining_only
            or delegator is PrincipalKind.CLI_DRAIN
            or not _has_capability(caps, PrincipalCapabilities.ADVANCE_OBLIGATION)
        )
        if drain_restricted and not is_drain_allowed_obligation(payload):
            raise ContractViolationError(
                f"{kind.value}: obligation_kind {payload.obligation_kind!r} is forbidden under "
                f"ALLOW_DRAINING / CLI_DRAIN (allowed: {sorted(DRAIN_CONVERGENCE_OBLIGATIONS)!r} "
                "or pinned task_cleanup ack with evidence)",
                reason=IsolationReasonCode.ALLOW_DRAINING_VIOLATION.to_ref(),
                operation_kind=kind,
            )
        return

    if kind is OperationKind.PUBLISH_PROGRESS:
        _require_delegator(delegator, _LIVE_AGENT_ONLY, kind, "progress publication")
        _require_any_capability(caps, (PrincipalCapabilities.PUBLISH_EXECUTION_STATE,), kind, "progress publication")
        return

    raise ContractViolationError(
        f"Unhandled OperationKind: {kind!r}",
        reason=IsolationReasonCode.CODEC_REQUEST_REJECTED.to_ref(),
        operation_kind=kind,
    )


def validate_port_request(
    request: PortRequest[Any],
    *,
    contract: OperationContract,
    codec: SchemaCodec | None = None,
) -> None:
    """Validate operation identity, delegated capabilities, binding policy, and payload codec/size."""
    if not isinstance(request, PortRequest):
        raise ContractViolationError(
            f"request must be PortRequest, got {type(request).__name__}",
            reason=IsolationReasonCode.CODEC_REQUEST_REJECTED.to_ref(),
        )
    if not isinstance(contract, OperationContract):
        raise ContractViolationError(
            f"contract must be OperationContract, got {type(contract).__name__}",
            reason=IsolationReasonCode.CODEC_REQUEST_REJECTED.to_ref(),
        )
    kind = contract.kind
    if request.operation_kind is not kind:
        raise ContractViolationError(
            f"Request operation_kind {request.operation_kind!r} does not match contract {kind!r}",
            reason=IsolationReasonCode.CODEC_REQUEST_REJECTED.to_ref(),
            operation_kind=kind,
        )
    if type(request.delegator_principal) is not PrincipalKind or request.delegator_principal not in _ALLOWED_DELEGATORS:
        raise ContractViolationError(
            f"{kind.value}: invalid delegator_principal {request.delegator_principal!r}",
            reason=IsolationReasonCode.CAPABILITY_DENIED.to_ref(),
            operation_kind=kind,
        )
    if type(request.actor_capabilities) is not PrincipalCapabilities:
        raise ContractViolationError(
            f"{kind.value}: actor_capabilities must be PrincipalCapabilities",
            reason=IsolationReasonCode.CAPABILITY_DENIED.to_ref(),
            operation_kind=kind,
        )
    if type(request.binding_enabled) is not bool:
        raise ContractViolationError(
            f"{kind.value}: binding_enabled must be bool",
            reason=IsolationReasonCode.CODEC_REQUEST_REJECTED.to_ref(),
            operation_kind=kind,
        )

    ceiling = effective_capabilities(PrincipalKind.WORKER, delegator=request.delegator_principal)
    if (request.actor_capabilities.value & ~ceiling.value) != 0:
        raise ContractViolationError(
            f"{kind.value}: actor_capabilities {request.actor_capabilities!r} exceed attenuated "
            f"WORKER & {request.delegator_principal.value} ceiling {ceiling!r}",
            reason=IsolationReasonCode.CAPABILITY_DENIED.to_ref(),
            operation_kind=kind,
        )

    if contract.binding_policy is BindingPolicy.ENABLED_ONLY and not request.binding_enabled:
        raise ContractViolationError(
            f"{kind.value}: requires an enabled binding (BindingPolicy.ENABLED_ONLY)",
            reason=IsolationReasonCode.BINDING_AUTHORITY_FENCED.to_ref(),
            operation_kind=kind,
        )

    if type(request.payload) is not contract.request_payload_type:
        raise ContractViolationError(
            f"{kind.value}: expected payload {contract.request_payload_type.__name__}, "
            f"got {type(request.payload).__name__}",
            reason=IsolationReasonCode.CODEC_REQUEST_REJECTED.to_ref(),
            operation_kind=kind,
        )

    _validate_operation_rules(request, contract)

    active_codec = _DEFAULT_VALIDATOR_CODEC if codec is None else codec
    try:
        encoded = active_codec.encode_bytes(
            contract.request_payload_type,
            request.payload,
            max_bytes=contract.max_request_bytes,
        )
        active_codec.decode_bytes(
            contract.request_payload_type,
            encoded,
            max_bytes=contract.max_request_bytes,
        )
    except CodecError as exc:
        raise ContractViolationError(
            f"{kind.value}: payload failed SchemaCodec validation: {exc}",
            reason=IsolationReasonCode.CODEC_REQUEST_REJECTED.to_ref(),
            operation_kind=kind,
        ) from exc


__all__ = (
    "DRAIN_CONVERGENCE_OBLIGATIONS",
    "ISOLATION_REASON_NAMESPACE",
    "OPERATION_CONTRACTS",
    "PROTOCOL_VERSION",
    "AdvanceObligationStepRequestPayload",
    "AdvanceObligationStepResponsePayload",
    "AuthorizeLaunchRequestPayload",
    "AuthorizeLaunchResponsePayload",
    "BindingKey",
    "BindingPolicy",
    "CommitClaimRequestPayload",
    "CommitClaimResponsePayload",
    "CommitTerminalAttemptRequestPayload",
    "CommitTerminalAttemptResponsePayload",
    "CommitTerminationSignalRequestPayload",
    "CommitTerminationSignalResponsePayload",
    "ContractViolationError",
    "DelegatorPrincipal",
    "EffectModel",
    "EpochMode",
    "IsolationReasonCode",
    "LocalCleanupAckEvidence",
    "LocalCleanupIntent",
    "ObserveCandidatesRequestPayload",
    "ObserveCandidatesResponsePayload",
    "ObserveScopeStateRequestPayload",
    "ObserveScopeStateResponsePayload",
    "ObservedTaskState",
    "OperationContract",
    "OperationKind",
    "PoolEnvelope",
    "PoolHealthSnapshot",
    "PortEvent",
    "PortRequest",
    "PublishMachineSnapshotRequestPayload",
    "PublishMachineSnapshotResponsePayload",
    "PublishProgressRequestPayload",
    "PublishProgressResponsePayload",
    "ReconcileTxRequestPayload",
    "ReconcileTxResponsePayload",
    "RequestEnvelope",
    "ResponseEnvelope",
    "ServiceClass",
    "SlotDiagnostic",
    "StopEpochSummary",
    "SubmitReceipt",
    "SyncRunningAttemptRequestPayload",
    "SyncRunningAttemptResponsePayload",
    "TaskPhaseLiteral",
    "TerminalCommitMode",
    "ValidateAndRenewRegistrationRequestPayload",
    "ValidateAndRenewRegistrationResponsePayload",
    "is_drain_allowed_obligation",
    "validate_port_request",
)
