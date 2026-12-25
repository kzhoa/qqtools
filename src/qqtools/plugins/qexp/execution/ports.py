"""Narrow ports, cleanup-ack DTOs, and supervisor report types for ``execution/``."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Final, Literal, Protocol, TypeAlias

from .. import kernel as _k
from .. import machine as _m
from ..storage.codec import canonical_json_digest, freeze_json_value
from ..storage.errors import StrictJsonError

CleanupProofKind: TypeAlias = Literal["cleanup_receipt", "verified_no_local_residue"]
SyncRunningKind: TypeAlias = Literal["publish_running", "renew_lease"]
TerminationSignalKind: TypeAlias = Literal["sigterm", "sigkill", "cancel_request"]

_SYNC_RUNNING_KINDS: Final[tuple[str, ...]] = ("publish_running", "renew_lease")
_TERMINATION_SIGNAL_KINDS: Final[tuple[str, ...]] = ("sigterm", "sigkill", "cancel_request")
_CLEANUP_PROOF_KINDS: Final[tuple[str, ...]] = ("cleanup_receipt", "verified_no_local_residue")
_ABSENCE_PROOF_KINDS: Final[tuple[str, ...]] = ("verified_no_local_residue",)
_TRANSITION_OUTCOME_TYPES: Final[tuple[type[Any], ...]] = (
    _m.TransitionApplied,
    _m.RecordUnlinked,
    _m.TransitionCasConflict,
    _m.TransitionNotFound,
    _m.BusyLockYield,
)


def _require_exact(value: object, expected: type[Any], field_name: str) -> None:
    if type(value) is not expected:
        raise _k.ValidationError(
            "type_mismatch",
            f"{field_name} must be {expected.__name__}, got {type(value).__name__}.",
        )


def _require_optional_exact(value: object, expected: type[Any], field_name: str) -> None:
    if value is not None:
        _require_exact(value, expected, field_name)


def _require_literal(
    value: object,
    allowed: tuple[str, ...],
    field_name: str,
    *,
    code: str = "type_mismatch",
) -> None:
    if type(value) is not str or value not in allowed:
        raise _k.ValidationError(code, f"{field_name} must be in {allowed}, got {value!r}.")


def _require_tuple_of(value: object, elem_type: type[Any], field_name: str) -> None:
    if type(value) is not tuple or any(type(item) is not elem_type for item in value):
        raise _k.ValidationError(
            "type_mismatch",
            f"{field_name} must be a tuple of {elem_type.__name__}, got {value!r}.",
        )


def _require_utc(value: object, field_name: str) -> None:
    _require_exact(value, str, field_name)
    _k.parse_utc_strict(value)  # type: ignore[arg-type]


def _require_optional_utc(value: object, field_name: str) -> None:
    if value is not None:
        _require_utc(value, field_name)


def _require_bounded_text(value: object, field_name: str, *, max_bytes: int) -> None:
    _require_exact(value, str, field_name)
    _k.require_bounded_utf8(value, field_name, max_bytes=max_bytes)


def _require_receipt_id(value: object, field_name: str) -> None:
    if type(value) is not str:
        raise _k.ValidationError(
            "type_mismatch",
            f"{field_name} must be str, got {type(value).__name__}.",
        )
    if not 1 <= len(value) <= 128 or "\x00" in value:
        raise _k.ValidationError("invalid_receipt_id", f"{field_name} must be 1..128 non-NUL chars.")


def _require_transition_outcome(value: object, field_name: str, *, allow_none: bool = False) -> None:
    if value is None and allow_none:
        return
    if type(value) not in _TRANSITION_OUTCOME_TYPES:
        raise _k.ValidationError(
            "type_mismatch",
            f"{field_name} must be a TransitionOutcome, got {type(value).__name__}.",
        )


def _require_attempt_for_task(attempt_id: _k.AttemptId, task_id: _k.TaskId, field_name: str) -> None:
    if attempt_id.task_id != task_id:
        raise _k.ValidationError("attempt_task_mismatch", f"{field_name} must belong to task_id.")


def _require_attempts_for_task(attempt_ids: tuple[_k.AttemptId, ...], task_id: _k.TaskId, field_name: str) -> None:
    if any(aid.task_id != task_id for aid in attempt_ids):
        raise _k.ValidationError(
            "attempt_task_mismatch",
            f"{field_name} entry does not belong to task {task_id.value}.",
        )


@dataclass(frozen=True, slots=True)
class SyncOperationKey:
    operation_kind: str
    acquisition_id: _k.AcquisitionId | None = None
    attempt_id: _k.AttemptId | None = None
    tx_id: _k.TxId | None = None
    decision_id: str | None = None

    def __post_init__(self) -> None:
        _k.require_identifier(self.operation_kind, "SyncOperationKey.operation_kind")
        _require_optional_exact(self.acquisition_id, _k.AcquisitionId, "SyncOperationKey.acquisition_id")
        _require_optional_exact(self.attempt_id, _k.AttemptId, "SyncOperationKey.attempt_id")
        _require_optional_exact(self.tx_id, _k.TxId, "SyncOperationKey.tx_id")
        if self.decision_id is not None:
            _k.require_identifier(self.decision_id, "SyncOperationKey.decision_id")


@dataclass(frozen=True, slots=True)
class SyncTicket:
    key: SyncOperationKey
    request_id: _k.RequestId
    enqueued_at: str | None = None

    def __post_init__(self) -> None:
        _require_exact(self.key, SyncOperationKey, "SyncTicket.key")
        _require_exact(self.request_id, _k.RequestId, "SyncTicket.request_id")
        _require_optional_utc(self.enqueued_at, "SyncTicket.enqueued_at")


@dataclass(frozen=True, slots=True)
class SyncRunningRequest:
    sync_kind: SyncRunningKind
    project_id: _k.ProjectId
    task_id: _k.TaskId
    attempt_id: _k.AttemptId
    acquisition_id: _k.AcquisitionId
    fencing_token: _k.FencingToken
    process_identity: _k.ProcessIdentity | None = None
    lease_expires_at: str | None = None
    expected_task_rev: _k.ExpectedRevision | None = None
    proof_digest: _k.Digest | None = None

    def __post_init__(self) -> None:
        _require_literal(self.sync_kind, _SYNC_RUNNING_KINDS, "SyncRunningRequest.sync_kind")
        _require_exact(self.project_id, _k.ProjectId, "SyncRunningRequest.project_id")
        _require_exact(self.task_id, _k.TaskId, "SyncRunningRequest.task_id")
        _require_exact(self.attempt_id, _k.AttemptId, "SyncRunningRequest.attempt_id")
        _require_exact(self.acquisition_id, _k.AcquisitionId, "SyncRunningRequest.acquisition_id")
        _require_exact(self.fencing_token, _k.FencingToken, "SyncRunningRequest.fencing_token")
        _require_optional_exact(self.process_identity, _k.ProcessIdentity, "SyncRunningRequest.process_identity")
        _require_optional_utc(self.lease_expires_at, "SyncRunningRequest.lease_expires_at")
        _require_optional_exact(self.expected_task_rev, _k.ExpectedRevision, "SyncRunningRequest.expected_task_rev")
        _require_optional_exact(self.proof_digest, _k.Digest, "SyncRunningRequest.proof_digest")
        _require_attempt_for_task(self.attempt_id, self.task_id, "SyncRunningRequest.attempt_id")


@dataclass(frozen=True, slots=True)
class _AttemptScopedRequest:
    project_id: _k.ProjectId
    task_id: _k.TaskId
    attempt_id: _k.AttemptId
    acquisition_id: _k.AcquisitionId
    fencing_token: _k.FencingToken

    def _validate_attempt_scope(self) -> None:
        label = type(self).__name__
        _require_exact(self.project_id, _k.ProjectId, f"{label}.project_id")
        _require_exact(self.task_id, _k.TaskId, f"{label}.task_id")
        _require_exact(self.attempt_id, _k.AttemptId, f"{label}.attempt_id")
        _require_exact(self.acquisition_id, _k.AcquisitionId, f"{label}.acquisition_id")
        _require_exact(self.fencing_token, _k.FencingToken, f"{label}.fencing_token")
        _require_attempt_for_task(self.attempt_id, self.task_id, f"{label}.attempt_id")

    def __post_init__(self) -> None:
        self._validate_attempt_scope()


@dataclass(frozen=True, slots=True)
class CloseUnconsumedLaunchRequest(_AttemptScopedRequest):
    launch_id: _k.LaunchId
    aborted_digest: _k.Digest
    cause: str
    expected_task_rev: _k.ExpectedRevision | None = None

    def __post_init__(self) -> None:
        self._validate_attempt_scope()
        _require_exact(self.launch_id, _k.LaunchId, "CloseUnconsumedLaunchRequest.launch_id")
        _require_exact(self.aborted_digest, _k.Digest, "CloseUnconsumedLaunchRequest.aborted_digest")
        _require_bounded_text(self.cause, "CloseUnconsumedLaunchRequest.cause", max_bytes=4096)
        _require_optional_exact(
            self.expected_task_rev, _k.ExpectedRevision, "CloseUnconsumedLaunchRequest.expected_task_rev"
        )


@dataclass(frozen=True, slots=True)
class CommitTerminationSignalRequest(_AttemptScopedRequest):
    signal_kind: TerminationSignalKind
    decision_id: _k.OperationId
    requested_at: str
    reason: _k.ReasonRef | None = None
    process_identity: _k.ProcessIdentity | None = None

    def __post_init__(self) -> None:
        self._validate_attempt_scope()
        _require_literal(self.signal_kind, _TERMINATION_SIGNAL_KINDS, "CommitTerminationSignalRequest.signal_kind")
        _require_exact(self.decision_id, _k.OperationId, "CommitTerminationSignalRequest.decision_id")
        _require_utc(self.requested_at, "CommitTerminationSignalRequest.requested_at")
        _require_optional_exact(self.reason, _k.ReasonRef, "CommitTerminationSignalRequest.reason")
        _require_optional_exact(
            self.process_identity, _k.ProcessIdentity, "CommitTerminationSignalRequest.process_identity"
        )


@dataclass(frozen=True, slots=True)
class CommitTerminalRequest(_AttemptScopedRequest):
    transition_digest: _k.Digest
    is_historical: bool = False
    exit_code: int | None = None
    terminal_status: str | None = None
    terminated_at: str | None = None
    expected_task_rev: _k.ExpectedRevision | None = None
    expire_prelaunch: bool = False
    release_due_effect_id: str | None = None
    signal: int | None = None

    def __post_init__(self) -> None:
        self._validate_attempt_scope()
        _require_exact(self.transition_digest, _k.Digest, "CommitTerminalRequest.transition_digest")
        _require_exact(self.is_historical, bool, "CommitTerminalRequest.is_historical")
        _require_optional_exact(self.exit_code, int, "CommitTerminalRequest.exit_code")
        if self.terminal_status is not None:
            _require_bounded_text(self.terminal_status, "CommitTerminalRequest.terminal_status", max_bytes=128)
        _require_optional_utc(self.terminated_at, "CommitTerminalRequest.terminated_at")
        _require_optional_exact(self.expected_task_rev, _k.ExpectedRevision, "CommitTerminalRequest.expected_task_rev")
        _require_exact(self.expire_prelaunch, bool, "CommitTerminalRequest.expire_prelaunch")
        if self.release_due_effect_id is not None:
            _k.require_identifier(self.release_due_effect_id, "CommitTerminalRequest.release_due_effect_id")
        if self.signal is not None:
            _k.require_strict_int(self.signal, "CommitTerminalRequest.signal", min_value=0)
        if self.is_historical and self.expire_prelaunch:
            raise _k.ValidationError(
                "invalid_terminal_request",
                "CommitTerminalRequest cannot set both is_historical and expire_prelaunch.",
            )


@dataclass(frozen=True, slots=True)
class ObserveAttemptRequest:
    project_id: _k.ProjectId
    task_id: _k.TaskId
    attempt_id: _k.AttemptId
    acquisition_id: _k.AcquisitionId | None = None
    expected_fencing_token: _k.FencingToken | None = None

    def __post_init__(self) -> None:
        _require_exact(self.project_id, _k.ProjectId, "ObserveAttemptRequest.project_id")
        _require_exact(self.task_id, _k.TaskId, "ObserveAttemptRequest.task_id")
        _require_exact(self.attempt_id, _k.AttemptId, "ObserveAttemptRequest.attempt_id")
        _require_optional_exact(self.acquisition_id, _k.AcquisitionId, "ObserveAttemptRequest.acquisition_id")
        _require_optional_exact(
            self.expected_fencing_token, _k.FencingToken, "ObserveAttemptRequest.expected_fencing_token"
        )
        _require_attempt_for_task(self.attempt_id, self.task_id, "ObserveAttemptRequest.attempt_id")


@dataclass(frozen=True, slots=True)
class AckReleaseDueRequest(_AttemptScopedRequest):
    release_due_effect_id: str
    transition_digest: _k.Digest
    expected_task_rev: _k.ExpectedRevision | None = None

    def __post_init__(self) -> None:
        self._validate_attempt_scope()
        _k.require_identifier(self.release_due_effect_id, "AckReleaseDueRequest.release_due_effect_id")
        _require_exact(self.transition_digest, _k.Digest, "AckReleaseDueRequest.transition_digest")
        _require_optional_exact(self.expected_task_rev, _k.ExpectedRevision, "AckReleaseDueRequest.expected_task_rev")


@dataclass(frozen=True, slots=True)
class ReconcileTxRequest:
    project_id: _k.ProjectId
    task_id: _k.TaskId
    subject_kind: _k.TxSubjectKind
    original_tx_id: _k.TxId
    input_digest: _k.Digest
    attempt_id: _k.AttemptId | None = None
    acquisition_id: _k.AcquisitionId | None = None

    def __post_init__(self) -> None:
        _require_exact(self.project_id, _k.ProjectId, "ReconcileTxRequest.project_id")
        _require_exact(self.task_id, _k.TaskId, "ReconcileTxRequest.task_id")
        _require_exact(self.subject_kind, _k.TxSubjectKind, "ReconcileTxRequest.subject_kind")
        _require_exact(self.original_tx_id, _k.TxId, "ReconcileTxRequest.original_tx_id")
        _require_exact(self.input_digest, _k.Digest, "ReconcileTxRequest.input_digest")
        _require_optional_exact(self.attempt_id, _k.AttemptId, "ReconcileTxRequest.attempt_id")
        _require_optional_exact(self.acquisition_id, _k.AcquisitionId, "ReconcileTxRequest.acquisition_id")
        if self.attempt_id is not None:
            _require_attempt_for_task(self.attempt_id, self.task_id, "ReconcileTxRequest.attempt_id")


@dataclass(frozen=True, slots=True)
class ExecutionSyncResult:
    request_id: _k.RequestId
    authority_status: _k.AuthorityStatus
    effect_status: _k.EffectStatus
    subject_kind: _k.TxSubjectKind | None = None
    decision_status: _k.TxDecisionStatus | None = None
    reason: _k.ReasonRef | None = None
    payload: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        _require_exact(self.request_id, _k.RequestId, "ExecutionSyncResult.request_id")
        _require_exact(self.authority_status, _k.AuthorityStatus, "ExecutionSyncResult.authority_status")
        _require_exact(self.effect_status, _k.EffectStatus, "ExecutionSyncResult.effect_status")
        _require_optional_exact(self.subject_kind, _k.TxSubjectKind, "ExecutionSyncResult.subject_kind")
        _require_optional_exact(self.decision_status, _k.TxDecisionStatus, "ExecutionSyncResult.decision_status")
        _require_optional_exact(self.reason, _k.ReasonRef, "ExecutionSyncResult.reason")
        if not isinstance(self.payload, Mapping):
            raise _k.ValidationError(
                "type_mismatch",
                f"ExecutionSyncResult.payload must be a Mapping, got {type(self.payload).__name__}.",
            )
        try:
            object.__setattr__(
                self, "payload", freeze_json_value(self.payload, field_name="ExecutionSyncResult.payload")
            )
        except StrictJsonError as exc:
            raise _k.ValidationError("invalid_payload", f"ExecutionSyncResult.payload: {exc}") from exc


class ExecutionSyncSink(Protocol):
    """Exact 9-method async shared-sync boundary injected into ``AttemptSupervisor``."""

    def submit_sync_running(self, req: SyncRunningRequest) -> SyncTicket: ...
    def submit_close_unconsumed_launch(self, req: CloseUnconsumedLaunchRequest) -> SyncTicket: ...
    def submit_commit_termination_signal(self, req: CommitTerminationSignalRequest) -> SyncTicket: ...
    def submit_commit_terminal(self, req: CommitTerminalRequest) -> SyncTicket: ...
    def submit_observe_attempt(self, req: ObserveAttemptRequest) -> SyncTicket: ...
    def submit_ack_release_due(self, req: AckReleaseDueRequest) -> SyncTicket: ...
    def submit_reconcile_tx(self, req: ReconcileTxRequest) -> SyncTicket: ...
    def poll_results(self, *, max_items: int = 64) -> Sequence[ExecutionSyncResult]: ...
    def inflight_keys(self) -> frozenset[SyncOperationKey]: ...


@dataclass(frozen=True, slots=True)
class TransitionSubmitted:
    op_id: _k.OperationId
    acquisition_id: _k.AcquisitionId
    expected_rev: _k.ExpectedRevision
    request_id: _k.RequestId | None = None

    def __post_init__(self) -> None:
        _require_exact(self.op_id, _k.OperationId, "TransitionSubmitted.op_id")
        _require_exact(self.acquisition_id, _k.AcquisitionId, "TransitionSubmitted.acquisition_id")
        _require_exact(self.expected_rev, _k.ExpectedRevision, "TransitionSubmitted.expected_rev")
        _require_optional_exact(self.request_id, _k.RequestId, "TransitionSubmitted.request_id")


@dataclass(frozen=True, slots=True)
class TransitionAppliedImmediate:
    op_id: _k.OperationId
    outcome: _m.TransitionOutcome

    def __post_init__(self) -> None:
        _require_exact(self.op_id, _k.OperationId, "TransitionAppliedImmediate.op_id")
        _require_transition_outcome(self.outcome, "TransitionAppliedImmediate.outcome")


@dataclass(frozen=True, slots=True)
class TransitionRejectedImmediate:
    op_id: _k.OperationId
    acquisition_id: _k.AcquisitionId
    reason: _k.ReasonRef
    detail: str = ""

    def __post_init__(self) -> None:
        _require_exact(self.op_id, _k.OperationId, "TransitionRejectedImmediate.op_id")
        _require_exact(self.acquisition_id, _k.AcquisitionId, "TransitionRejectedImmediate.acquisition_id")
        _require_exact(self.reason, _k.ReasonRef, "TransitionRejectedImmediate.reason")
        _require_exact(self.detail, str, "TransitionRejectedImmediate.detail")


TransitionSubmitOutcome: TypeAlias = TransitionSubmitted | TransitionAppliedImmediate | TransitionRejectedImmediate


@dataclass(frozen=True, slots=True)
class CompletedTransitionEvent:
    acquisition_id: _k.AcquisitionId
    expected_rev: _k.ExpectedRevision
    op_id: _k.OperationId
    request_id: _k.RequestId | None
    owner_instance_id: _k.InstanceId
    outcome: _m.TransitionOutcome | None
    record: _m.LocalResponsibilityRecord | None
    stale_completion: bool = False
    reason: _k.ReasonRef | None = None

    def __post_init__(self) -> None:
        _require_exact(self.acquisition_id, _k.AcquisitionId, "CompletedTransitionEvent.acquisition_id")
        _require_exact(self.expected_rev, _k.ExpectedRevision, "CompletedTransitionEvent.expected_rev")
        _require_exact(self.op_id, _k.OperationId, "CompletedTransitionEvent.op_id")
        _require_optional_exact(self.request_id, _k.RequestId, "CompletedTransitionEvent.request_id")
        _require_exact(self.owner_instance_id, _k.InstanceId, "CompletedTransitionEvent.owner_instance_id")
        _require_transition_outcome(self.outcome, "CompletedTransitionEvent.outcome", allow_none=True)
        _require_optional_exact(self.record, _m.LocalResponsibilityRecord, "CompletedTransitionEvent.record")
        _require_exact(self.stale_completion, bool, "CompletedTransitionEvent.stale_completion")
        _require_optional_exact(self.reason, _k.ReasonRef, "CompletedTransitionEvent.reason")


class ResponsibilitySink(Protocol):
    """Exact 5-method local responsibility ledger boundary."""

    def read_census(
        self, *, max_records: int = 4096, blocking: bool = False
    ) -> _m.CensusSnapshot | _m.BusyLockYield: ...
    def iter_responsibilities(self) -> Iterator[_m.LocalResponsibilityRecord] | _m.BusyLockYield: ...
    def read_responsibility(self, acquisition_id: _k.AcquisitionId) -> _m.LocalResponsibilityRecord | None: ...
    def submit_transition(
        self,
        acquisition_id: _k.AcquisitionId,
        expected_rev: _k.ExpectedRevision,
        transition: _m.ResponsibilityTransition,
        *,
        capabilities: _k.PrincipalCapabilities,
        op_id: _k.OperationId,
        request_id: _k.RequestId | None = None,
    ) -> TransitionSubmitOutcome: ...
    def poll_completed_transitions(self) -> Sequence[CompletedTransitionEvent]: ...


@dataclass(frozen=True, slots=True)
class LocalCleanupIntent:
    """8-field intent isomorphic to ``isolation.contracts.LocalCleanupIntent``."""

    obligation_id: _k.OperationId
    task_id: _k.TaskId
    cleanup_revision: _k.Revision
    required_local_machine: _k.MachineName
    expected_attempt_ids: tuple[_k.AttemptId, ...]
    shared_proof_kind: str
    shared_proof_ref: str
    shared_proof_digest: _k.Digest

    def __post_init__(self) -> None:
        _require_exact(self.obligation_id, _k.OperationId, "LocalCleanupIntent.obligation_id")
        _require_exact(self.task_id, _k.TaskId, "LocalCleanupIntent.task_id")
        _require_exact(self.cleanup_revision, _k.Revision, "LocalCleanupIntent.cleanup_revision")
        _require_exact(self.required_local_machine, _k.MachineName, "LocalCleanupIntent.required_local_machine")
        _require_tuple_of(self.expected_attempt_ids, _k.AttemptId, "LocalCleanupIntent.expected_attempt_ids")
        _require_bounded_text(self.shared_proof_kind, "LocalCleanupIntent.shared_proof_kind", max_bytes=128)
        _require_bounded_text(self.shared_proof_ref, "LocalCleanupIntent.shared_proof_ref", max_bytes=256)
        _require_exact(self.shared_proof_digest, _k.Digest, "LocalCleanupIntent.shared_proof_digest")
        _require_attempts_for_task(self.expected_attempt_ids, self.task_id, "LocalCleanupIntent.expected_attempt_ids")


@dataclass(frozen=True, slots=True)
class LocalCleanupAckEvidence:
    """10-field domain-complete cleanup ack evidence (rejects ``none_present``)."""

    obligation_id: _k.OperationId
    task_id: _k.TaskId
    cleanup_revision: _k.Revision
    machine_name: _k.MachineName
    proof_kind: CleanupProofKind
    receipt_id: str
    receipt_digest: _k.Digest
    cleaned_acquisition_ids: tuple[_k.AcquisitionId, ...]
    verified_attempt_ids: tuple[_k.AttemptId, ...]
    completed_at: str

    def __post_init__(self) -> None:
        _require_exact(self.obligation_id, _k.OperationId, "LocalCleanupAckEvidence.obligation_id")
        _require_exact(self.task_id, _k.TaskId, "LocalCleanupAckEvidence.task_id")
        _require_exact(self.cleanup_revision, _k.Revision, "LocalCleanupAckEvidence.cleanup_revision")
        _require_exact(self.machine_name, _k.MachineName, "LocalCleanupAckEvidence.machine_name")
        _require_literal(
            self.proof_kind,
            _CLEANUP_PROOF_KINDS,
            "LocalCleanupAckEvidence.proof_kind",
            code="invalid_cleanup_proof_kind",
        )
        _require_receipt_id(self.receipt_id, "LocalCleanupAckEvidence.receipt_id")
        _require_exact(self.receipt_digest, _k.Digest, "LocalCleanupAckEvidence.receipt_digest")
        _require_tuple_of(
            self.cleaned_acquisition_ids, _k.AcquisitionId, "LocalCleanupAckEvidence.cleaned_acquisition_ids"
        )
        _require_tuple_of(self.verified_attempt_ids, _k.AttemptId, "LocalCleanupAckEvidence.verified_attempt_ids")
        _require_utc(self.completed_at, "LocalCleanupAckEvidence.completed_at")
        _require_attempts_for_task(
            self.verified_attempt_ids, self.task_id, "LocalCleanupAckEvidence.verified_attempt_ids"
        )


def compute_absence_attestation_digest(
    *,
    runtime_id: _k.RuntimeId,
    binding_generation: _k.Incarnation,
    project_id: _k.ProjectId,
    task_id: _k.TaskId,
    verified_attempt_ids: Sequence[_k.AttemptId],
    cold_census_verified: bool,
) -> _k.Digest:
    """Compute canonical 64-hex ``Digest`` for a ``LocalAbsenceAttestation``."""
    for val, expected, name in (
        (runtime_id, _k.RuntimeId, "runtime_id"),
        (binding_generation, _k.Incarnation, "binding_generation"),
        (project_id, _k.ProjectId, "project_id"),
        (task_id, _k.TaskId, "task_id"),
    ):
        if type(val) is not expected:
            raise _k.ValidationError("type_mismatch", f"{name} must be {expected.__name__}.")
    _k.require_strict_bool(cold_census_verified, "cold_census_verified")
    if isinstance(verified_attempt_ids, (str, bytes)) or not isinstance(verified_attempt_ids, Sequence):
        raise _k.ValidationError("type_mismatch", "verified_attempt_ids must be a sequence of AttemptId.")
    seen: set[str] = set()
    for aid in verified_attempt_ids:
        if type(aid) is not _k.AttemptId:
            raise _k.ValidationError("type_mismatch", "verified_attempt_ids entries must be AttemptId.")
        if aid.task_id != task_id:
            raise _k.ValidationError("attempt_task_mismatch", f"{aid.value} does not belong to task {task_id.value}.")
        seen.add(aid.value)
    return _k.Digest(
        canonical_json_digest(
            {
                "proof_kind": "verified_no_local_residue",
                "runtime_id": runtime_id.value,
                "binding_generation": binding_generation.value,
                "project_id": project_id.value,
                "task_id": task_id.value,
                "verified_attempt_ids": sorted(seen),
                "cold_census_verified": cold_census_verified,
            }
        )
    )


@dataclass(frozen=True, slots=True)
class LocalAbsenceAttestation:
    """Digested attestation that historical attempt evidence is absent."""

    proof_kind: Literal["verified_no_local_residue"]
    receipt_id: str
    receipt_digest: _k.Digest
    runtime_id: _k.RuntimeId
    binding_generation: _k.Incarnation
    verified_attempt_ids: tuple[_k.AttemptId, ...]
    cold_census_verified: bool

    def __post_init__(self) -> None:
        _require_literal(
            self.proof_kind,
            _ABSENCE_PROOF_KINDS,
            "LocalAbsenceAttestation.proof_kind",
            code="invalid_cleanup_proof_kind",
        )
        _require_receipt_id(self.receipt_id, "LocalAbsenceAttestation.receipt_id")
        _require_exact(self.receipt_digest, _k.Digest, "LocalAbsenceAttestation.receipt_digest")
        _require_exact(self.runtime_id, _k.RuntimeId, "LocalAbsenceAttestation.runtime_id")
        _require_exact(self.binding_generation, _k.Incarnation, "LocalAbsenceAttestation.binding_generation")
        _require_tuple_of(self.verified_attempt_ids, _k.AttemptId, "LocalAbsenceAttestation.verified_attempt_ids")
        _require_exact(self.cold_census_verified, bool, "LocalAbsenceAttestation.cold_census_verified")

    def verify_digest(self, *, project_id: _k.ProjectId, task_id: _k.TaskId) -> bool:
        expected = compute_absence_attestation_digest(
            runtime_id=self.runtime_id,
            binding_generation=self.binding_generation,
            project_id=project_id,
            task_id=task_id,
            verified_attempt_ids=self.verified_attempt_ids,
            cold_census_verified=self.cold_census_verified,
        )
        return self.receipt_digest == expected

    def to_ack_evidence(
        self,
        *,
        obligation_id: _k.OperationId,
        project_id: _k.ProjectId,
        task_id: _k.TaskId,
        cleanup_revision: _k.Revision,
        machine_name: _k.MachineName,
        completed_at: str,
    ) -> LocalCleanupAckEvidence:
        if not self.cold_census_verified:
            raise _k.ValidationError("cold_census_not_verified", "cold_census_verified must be True.")
        if not self.verify_digest(project_id=project_id, task_id=task_id):
            raise _k.ValidationError(
                "absence_attestation_digest_mismatch",
                "LocalAbsenceAttestation.receipt_digest does not match canonical attestation payload.",
            )
        args = (obligation_id, task_id, cleanup_revision, machine_name, self.proof_kind)
        return LocalCleanupAckEvidence(
            *args, self.receipt_id, self.receipt_digest, (), self.verified_attempt_ids, completed_at
        )


@dataclass(frozen=True, slots=True)
class CleanupReadyForAck:
    evidence: LocalCleanupAckEvidence | LocalAbsenceAttestation


@dataclass(frozen=True, slots=True)
class CleanupPendingProgress:
    detail: str = ""
    remaining_acquisition_ids: tuple[_k.AcquisitionId, ...] = ()


@dataclass(frozen=True, slots=True)
class CleanupDeferredLockBusy:
    lock_name: str
    reason: _k.ReasonRef | None = None


@dataclass(frozen=True, slots=True)
class BlockedOrphanEvidence:
    attempt_ids: tuple[_k.AttemptId, ...]
    reason: _k.ReasonRef


@dataclass(frozen=True, slots=True)
class BlockedWriterActive:
    attempt_ids: tuple[_k.AttemptId, ...]
    reason: _k.ReasonRef


LocalCleanupStepOutcome: TypeAlias = (
    CleanupReadyForAck | CleanupPendingProgress | CleanupDeferredLockBusy | BlockedOrphanEvidence | BlockedWriterActive
)


@dataclass(frozen=True, slots=True)
class CensusStatus:
    census_complete: bool
    total_records: int
    hot_count: int
    drain_shared_count: int
    cleanup_count: int
    orphan_evidence_dirs: tuple[str, ...] = ()
    corrupt_files: tuple[str, ...] = ()
    backpressure_active: bool = False
    capacity_uncertain: bool = False
    deferred_lock_busy: bool = False


@dataclass(frozen=True, slots=True)
class SafetyStepResult:
    probed_count: int = 0
    signals_advanced: int = 0
    deferred_lock_busy: int = 0
    budget_exhausted: bool = False


@dataclass(frozen=True, slots=True)
class ReconcileStepResult:
    completions_applied: int = 0
    stale_completions_dropped: int = 0
    transitions_submitted: int = 0
    sync_requests_submitted: int = 0
    cleanups_advanced: int = 0
    deferred_lock_busy: int = 0
    budget_exhausted: bool = False


@dataclass(frozen=True, slots=True)
class ExecutionQuiescenceSummary:
    quiescent: bool
    total_records: int
    hot_count: int
    exit_awaiting_shared_count: int
    shared_settled_count: int
    cleanup_receipt_issued_count: int
    pending_handoff_count: int
    launch_unverifiable_count: int = 0
    state_counts: Mapping[str, int] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        _require_exact(self.quiescent, bool, "ExecutionQuiescenceSummary.quiescent")
        _k.require_strict_int(self.total_records, "ExecutionQuiescenceSummary.total_records", min_value=0)
        _k.require_strict_int(self.hot_count, "ExecutionQuiescenceSummary.hot_count", min_value=0)
        _k.require_strict_int(
            self.exit_awaiting_shared_count, "ExecutionQuiescenceSummary.exit_awaiting_shared_count", min_value=0
        )
        _k.require_strict_int(self.shared_settled_count, "ExecutionQuiescenceSummary.shared_settled_count", min_value=0)
        _k.require_strict_int(
            self.cleanup_receipt_issued_count,
            "ExecutionQuiescenceSummary.cleanup_receipt_issued_count",
            min_value=0,
        )
        _k.require_strict_int(
            self.pending_handoff_count, "ExecutionQuiescenceSummary.pending_handoff_count", min_value=0
        )
        _k.require_strict_int(
            self.launch_unverifiable_count, "ExecutionQuiescenceSummary.launch_unverifiable_count", min_value=0
        )
        if not isinstance(self.state_counts, Mapping):
            raise _k.ValidationError(
                "type_mismatch",
                f"ExecutionQuiescenceSummary.state_counts must be a Mapping, got {type(self.state_counts).__name__}.",
            )
        for key in self.state_counts:
            if type(key) is not str or not key:
                raise _k.ValidationError(
                    "type_mismatch",
                    "ExecutionQuiescenceSummary.state_counts keys must be non-empty str.",
                )
        copied: dict[str, int] = {
            key: _k.require_strict_int(
                self.state_counts[key], f"ExecutionQuiescenceSummary.state_counts[{key!r}]", min_value=0
            )
            for key in sorted(self.state_counts)
        }
        object.__setattr__(self, "state_counts", MappingProxyType(copied))


@dataclass(frozen=True, slots=True)
class DrainSettledResult:
    cleanups_advanced: int = 0
    retired_count: int = 0
    skipped_active_count: int = 0
    deferred_lock_busy: int = 0
    budget_exhausted: bool = False


SyncRequest: TypeAlias = (
    SyncRunningRequest
    | CloseUnconsumedLaunchRequest
    | CommitTerminationSignalRequest
    | CommitTerminalRequest
    | ObserveAttemptRequest
    | AckReleaseDueRequest
    | ReconcileTxRequest
)

_STATIC_SYNC_OP_KINDS: dict[type[Any], str] = {
    CloseUnconsumedLaunchRequest: "close_unconsumed_launch",
    CommitTerminationSignalRequest: "commit_termination_signal",
    ObserveAttemptRequest: "observe_attempt",
    AckReleaseDueRequest: "ack_release_due",
    ReconcileTxRequest: "reconcile_tx",
}


def sync_operation_key_for_request(req: SyncRequest) -> SyncOperationKey:
    """Construct the single canonical semantic ``SyncOperationKey`` shared by execution and agent."""
    if isinstance(req, SyncRunningRequest):
        return SyncOperationKey(req.sync_kind, req.acquisition_id, req.attempt_id)
    if isinstance(req, CommitTerminalRequest):
        if req.expire_prelaunch:
            kind = "expire_prelaunch"
        elif req.is_historical:
            kind = "historical_terminal"
        else:
            kind = "commit_terminal"
        return SyncOperationKey(kind, req.acquisition_id, req.attempt_id)
    op_kind = _STATIC_SYNC_OP_KINDS.get(type(req))
    if op_kind is None:
        raise _k.ValidationError("unsupported_sync_request", f"Unsupported sync request: {type(req).__name__}.")
    tx_id = req.original_tx_id if isinstance(req, ReconcileTxRequest) else None
    did = req.decision_id.value if isinstance(req, CommitTerminationSignalRequest) else None
    return SyncOperationKey(op_kind, req.acquisition_id, req.attempt_id, tx_id, did)


class DiagnosticSink(Protocol):
    """Exact 3-method diagnostic/telemetry callback boundary."""

    def record_fault(
        self, fault_code: str, reason: _k.ReasonRef, *, details: Mapping[str, Any] | None = None
    ) -> None: ...
    def resolve_fault(self, fault_code: str, *, detail: str = "") -> None: ...
    def report_authority_quiescent(self, summary: ExecutionQuiescenceSummary) -> None: ...


__all__ = (
    "AckReleaseDueRequest",
    "BlockedOrphanEvidence",
    "BlockedWriterActive",
    "CensusStatus",
    "CleanupDeferredLockBusy",
    "CleanupPendingProgress",
    "CleanupProofKind",
    "CleanupReadyForAck",
    "CloseUnconsumedLaunchRequest",
    "CommitTerminalRequest",
    "CommitTerminationSignalRequest",
    "CompletedTransitionEvent",
    "DiagnosticSink",
    "DrainSettledResult",
    "ExecutionQuiescenceSummary",
    "ExecutionSyncResult",
    "ExecutionSyncSink",
    "LocalAbsenceAttestation",
    "LocalCleanupAckEvidence",
    "LocalCleanupIntent",
    "LocalCleanupStepOutcome",
    "ObserveAttemptRequest",
    "ReconcileStepResult",
    "ReconcileTxRequest",
    "ResponsibilitySink",
    "SafetyStepResult",
    "SyncOperationKey",
    "SyncRequest",
    "SyncRunningKind",
    "SyncRunningRequest",
    "SyncTicket",
    "TerminationSignalKind",
    "TransitionAppliedImmediate",
    "TransitionRejectedImmediate",
    "TransitionSubmitOutcome",
    "TransitionSubmitted",
    "compute_absence_attestation_digest",
    "sync_operation_key_for_request",
)
