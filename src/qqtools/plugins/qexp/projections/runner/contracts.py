"""Frozen obligation-runner contracts for ``qexp.projections.runner``.

Re-exports ``kernel`` budget/scope types and ``project.OutboxTailProof`` verbatim
without redefinition. Never imports ``machine/``, ``execution/``, or ``isolation/``.
"""

from __future__ import annotations

import functools
import types
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import Any, Final, Literal, Protocol, Union, get_args, get_origin, get_type_hints

from ... import kernel, project
from ... import storage as _storage
from ...kernel import BudgetReservation, ObligationKey, ProgressScope, WaitScope, WorkBudget, WorkBudgetState
from ...project import OutboxTailProof
from ...project.obligations import OutboxScanCursor
from .. import coverage as _cov

SharedProofKind = Literal["task_terminal", "task_tombstone", "cleanup_operation"]
CleanupProofKind = Literal["cleanup_receipt", "verified_no_local_residue"]
LocalCleanupStepStatus = Literal["ready_to_ack", "in_progress", "blocked", "intervention"]
AuditSeverity = Literal["info", "warning", "error", "critical"]
AuditOutcome = Literal["completed", "partial", "blocked"]

_INTENT_KEYS: Final = frozenset(
    "obligation_id task_id cleanup_revision required_local_machine expected_attempt_ids "
    "shared_proof_kind shared_proof_ref shared_proof_digest".split()
)
_ACK_KEYS: Final = frozenset(
    "obligation_id task_id cleanup_revision machine_name proof_kind receipt_id "
    "receipt_digest cleaned_acquisition_ids verified_attempt_ids completed_at".split()
)
_class_hints = functools.lru_cache(maxsize=32)(get_type_hints)


def _matches(value: Any, hint: Any) -> bool:
    if hint is Any:
        return True
    origin = get_origin(hint)
    if origin in (types.UnionType, Union):
        return any(_matches(value, arm) for arm in get_args(hint))
    if origin is Literal:
        return value in get_args(hint)
    if origin is tuple:
        args = get_args(hint)
        return type(value) is tuple and (
            len(args) != 2 or args[1] is not Ellipsis or all(_matches(i, args[0]) for i in value)
        )
    if hint is type(None):
        return value is None
    if hint is Path:
        return isinstance(value, Path)
    return type(value) is hint if isinstance(hint, type) else True


def _check_fields(obj: object) -> None:
    label = type(obj).__name__
    hints = _class_hints(type(obj))
    for item in fields(obj):  # type: ignore[arg-type]
        name, val = item.name, getattr(obj, item.name)
        hint = hints.get(name, Any)
        if not _matches(val, hint):
            code = "invalid_cleanup_proof_kind" if name == "proof_kind" else f"invalid_{name}"
            raise kernel.ValidationError(code, f"{label}.{name} failed type check for {hint!r}, got {val!r}.")


def _req_attempts(values: tuple[kernel.AttemptId, ...], task_id: kernel.TaskId) -> None:
    for aid in values:
        if aid.task_id != task_id:
            raise kernel.ValidationError("attempt_task_mismatch", f"{aid.value!r} not in {task_id.value}.")


def _check_expected(verified: tuple[kernel.AttemptId, ...], expected: Sequence[kernel.AttemptId] | None) -> None:
    if expected is not None and (missing := frozenset(expected) - frozenset(verified)):
        raise kernel.ValidationError(
            "incomplete_verified_attempt_ids",
            f"Missing verified attempts: {sorted(a.value for a in missing)}.",
        )


def _encode(value: Any) -> Any:
    if isinstance(value, (tuple, list)):
        return [_encode(item) for item in value]
    return value.value if hasattr(value, "value") else value


def _to_dict(obj: object) -> dict[str, Any]:
    return {item.name: _encode(getattr(obj, item.name)) for item in fields(obj)}  # type: ignore[arg-type]


def _parse_seq(raw: object, name: str, parser: Callable[[Any], Any]) -> tuple[Any, ...]:
    if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, Sequence):
        raise kernel.ValidationError(f"invalid_{name}", f"{name} must be a sequence.")
    return tuple(parser(item) for item in raw)


def _parse_attempt(item: object) -> kernel.AttemptId:
    return item if type(item) is kernel.AttemptId else kernel.AttemptId.parse(item)


def _parse_acq(item: object) -> kernel.AcquisitionId:
    return item if type(item) is kernel.AcquisitionId else kernel.AcquisitionId(item)


def _strict_keys(data: Mapping[str, Any], keys: frozenset[str], record_type: str) -> Mapping[str, Any]:
    try:
        return _storage.require_mapping_exact_keys(data, keys, record_type=record_type)
    except _storage.StrictJsonError as exc:
        raise kernel.ValidationError(f"invalid_{record_type}", str(exc)) from exc


def is_outbox_idle_clear(proof: OutboxTailProof) -> bool:
    """Return the sole exit-gate predicate: ``not more and not idle_blocking``."""
    if type(proof) is not OutboxTailProof:
        raise kernel.ValidationError("invalid_proof", "proof must be OutboxTailProof.")
    return (not proof.more) and (not proof.idle_blocking)


@dataclass(frozen=True, slots=True)
class LocalCleanupIntent:
    """Exact 8-field cleanup intent isomorphic to ``isolation.contracts.LocalCleanupIntent``."""

    obligation_id: kernel.OperationId
    task_id: kernel.TaskId
    cleanup_revision: kernel.Revision
    required_local_machine: kernel.MachineName
    expected_attempt_ids: tuple[kernel.AttemptId, ...]
    shared_proof_kind: SharedProofKind
    shared_proof_ref: str
    shared_proof_digest: kernel.Digest

    def __post_init__(self) -> None:
        _check_fields(self)
        _req_attempts(self.expected_attempt_ids, self.task_id)
        kernel.require_bounded_utf8(self.shared_proof_ref, "shared_proof_ref", max_bytes=256, allow_empty=False)

    def to_dict(self) -> dict[str, Any]:
        return _to_dict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LocalCleanupIntent:
        p = _strict_keys(data, _INTENT_KEYS, "local_cleanup_intent")
        attempts = _parse_seq(p["expected_attempt_ids"], "expected_attempt_ids", _parse_attempt)
        return cls(
            kernel.OperationId(p["obligation_id"]),
            kernel.TaskId(p["task_id"]),
            kernel.Revision(p["cleanup_revision"]),
            kernel.MachineName(p["required_local_machine"]),
            attempts,
            p["shared_proof_kind"],
            p["shared_proof_ref"],
            kernel.Digest(p["shared_proof_digest"]),
        )


@dataclass(frozen=True, slots=True)
class LocalCleanupAckEvidence:
    """10-field domain-complete cleanup ack evidence; strictly rejects ``none_present``."""

    obligation_id: kernel.OperationId
    task_id: kernel.TaskId
    cleanup_revision: kernel.Revision
    machine_name: kernel.MachineName
    proof_kind: CleanupProofKind
    receipt_id: str
    receipt_digest: kernel.Digest
    cleaned_acquisition_ids: tuple[kernel.AcquisitionId, ...]
    verified_attempt_ids: tuple[kernel.AttemptId, ...]
    completed_at: str

    def __post_init__(self) -> None:
        _check_fields(self)
        rid = kernel.require_bounded_utf8(self.receipt_id, "receipt_id", max_bytes=128, allow_empty=False)
        if "\x00" in rid or not rid.strip():
            raise kernel.ValidationError("invalid_receipt_id", "receipt_id must be non-blank and NUL-free.")
        _req_attempts(self.verified_attempt_ids, self.task_id)
        kernel.parse_utc_strict(self.completed_at)

    @classmethod
    def from_wire_fields(
        cls,
        *,
        obligation_id: kernel.OperationId,
        task_id: kernel.TaskId,
        cleanup_revision: kernel.Revision,
        machine_name: kernel.MachineName,
        proof_kind: str,
        receipt_id: str,
        receipt_digest: kernel.Digest,
        cleaned_acquisition_ids: Sequence[kernel.AcquisitionId],
        verified_attempt_ids: Sequence[kernel.AttemptId],
        completed_at: str,
        expected_attempt_ids: Sequence[kernel.AttemptId] | None = None,
    ) -> LocalCleanupAckEvidence:
        """Build domain evidence from pinned authority fields plus the 6 wire fields."""
        acqs = _parse_seq(cleaned_acquisition_ids, "cleaned_acquisition_ids", _parse_acq)
        attempts = _parse_seq(verified_attempt_ids, "verified_attempt_ids", _parse_attempt)
        head = (obligation_id, task_id, cleanup_revision, machine_name, proof_kind, receipt_id)
        evidence = cls(*head, receipt_digest, acqs, attempts, completed_at)  # type: ignore[arg-type]
        _check_expected(evidence.verified_attempt_ids, expected_attempt_ids)
        return evidence

    def to_cleanup_ack_request(
        self, *, expected_attempt_ids: Sequence[kernel.AttemptId] | None = None
    ) -> project.CleanupAckRequest:
        """Convert 1-to-1 into ``project.CleanupAckRequest`` after optional coverage validation."""
        _check_expected(self.verified_attempt_ids, expected_attempt_ids)
        return project.CleanupAckRequest(
            self.obligation_id,
            self.task_id,
            self.machine_name,
            self.proof_kind,
            self.receipt_id,
            self.receipt_digest,
            frozenset(self.verified_attempt_ids),
            self.completed_at,
        )

    def to_dict(self) -> dict[str, Any]:
        return _to_dict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LocalCleanupAckEvidence:
        p = _strict_keys(data, _ACK_KEYS, "local_cleanup_ack_evidence")
        acqs = _parse_seq(p["cleaned_acquisition_ids"], "cleaned_acquisition_ids", _parse_acq)
        attempts = _parse_seq(p["verified_attempt_ids"], "verified_attempt_ids", _parse_attempt)
        return cls(
            kernel.OperationId(p["obligation_id"]),
            kernel.TaskId(p["task_id"]),
            kernel.Revision(p["cleanup_revision"]),
            kernel.MachineName(p["machine_name"]),
            p["proof_kind"],
            p["receipt_id"],
            kernel.Digest(p["receipt_digest"]),
            acqs,
            attempts,
            p["completed_at"],
        )


@dataclass(frozen=True, slots=True)
class LocalCleanupStepResult:
    """Result returned by ``LocalCleanupPort.advance_local_cleanup``."""

    status: LocalCleanupStepStatus
    ack_evidence: LocalCleanupAckEvidence | None = None
    detail: str = ""
    reason: kernel.ReasonRef | None = None

    def __post_init__(self) -> None:
        _check_fields(self)
        if self.status == "ready_to_ack" and self.ack_evidence is None:
            raise kernel.ValidationError("missing_ack_evidence", "ready_to_ack requires ack_evidence.")


class LocalCleanupPort(Protocol):
    """Port injectable only by offline CLI after releasing all shared locks."""

    def advance_local_cleanup(
        self,
        operation_id: kernel.OperationId,
        task_id: kernel.TaskId,
        *,
        machine_name: kernel.MachineName,
        expected_attempt_ids: tuple[kernel.AttemptId, ...],
        max_local_ops: int,
    ) -> LocalCleanupStepResult: ...


@dataclass(frozen=True, slots=True)
class RunnerContext:
    """Stateless execution context injected into ``ObligationRunner`` steps."""

    project_id: kernel.ProjectId
    layout: project.ProjectLayout
    local_machine_name: kernel.MachineName
    store: project.ProjectStore
    reader: project.ProjectTruthReader
    now_utc: Callable[[], datetime]
    local_eligibility_path: Path | None = None
    locks: _storage.LockHierarchy | None = None
    draining_only: bool = False
    mutation_fence: _storage.MutationFence | None = None
    coverage_verifier: _cov.CoverageVerifier | None = None

    def __post_init__(self) -> None:
        _check_fields(self)
        if not callable(self.now_utc):
            raise kernel.ValidationError("invalid_now_utc", "now_utc must be callable.")


@dataclass(frozen=True, slots=True)
class OutboxScanContinuation:
    """Resumable outbox scan state carried across bounded worker invocations."""

    cursor: OutboxScanCursor
    now_utc: datetime
    deferrals_digest: str = ""

    def __post_init__(self) -> None:
        _check_fields(self)
        if self.now_utc.tzinfo is None:
            raise kernel.ValidationError("invalid_now_utc", "OutboxScanContinuation.now_utc must be UTC-aware.")


@dataclass(frozen=True, slots=True)
class ObligationStepReport:
    """Structured report emitted by one bounded ``ObligationRunner.advance_step`` call."""

    obligation_id: kernel.OperationId | None
    progress_scope: ProgressScope
    wait_scope: WaitScope
    tail_proof: OutboxTailProof
    next_cursor: str | None = None
    next_due_at: str | None = None
    local_cleanup_intent: LocalCleanupIntent | None = None
    expected_key: ObligationKey | None = None
    obligation_kind: str | None = None
    reason: kernel.ReasonRef | None = None
    items_processed: int = 0
    shared_write_committed: bool = False
    shared_write_effect: kernel.EffectStatus = kernel.EffectStatus.PROVEN_NO_EFFECT
    select_continuation: OutboxScanContinuation | None = None
    tail_continuation: OutboxScanContinuation | None = None

    def __post_init__(self) -> None:
        _check_fields(self)
        if self.next_due_at is not None:
            kernel.parse_utc_strict(self.next_due_at)
        kernel.require_strict_int(self.items_processed, "items_processed", min_value=0)

    @property
    def idle_clear(self) -> bool:
        """Whether ``tail_proof`` satisfies the exit-gate predicate."""
        return is_outbox_idle_clear(self.tail_proof)


@dataclass(frozen=True, slots=True)
class AuditFinding:
    """Single finding emitted by ``FullAuditCoordinator`` or ``ProjectAuditEngine``."""

    phase: str
    severity: AuditSeverity
    code: str
    message: str
    target_id: str | None = None
    reason: kernel.ReasonRef | None = None

    def __post_init__(self) -> None:
        _check_fields(self)
        kernel.require_identifier(self.phase, "phase")
        kernel.require_bounded_utf8(self.code, "code", max_bytes=128, allow_empty=False)
        kernel.require_bounded_utf8(self.message, "message", max_bytes=1024, allow_empty=False)


@dataclass(frozen=True, slots=True)
class AuditReport:
    """Bounded audit result carrying explicit coverage metadata, findings, and verdict."""

    project_id: kernel.ProjectId
    healthy: bool
    coverage: _cov.CoverageEnvelope
    findings: tuple[AuditFinding, ...] = ()
    phases_completed: tuple[str, ...] = ()
    incomplete: bool = False
    next_cursor: str | None = None
    audit_id: str | None = None
    current_phase: str | None = None
    blocked_count: int = 0
    findings_omitted: int = 0
    budget_state: WorkBudgetState | None = None
    next_due_at: str | None = None
    outcome: AuditOutcome | None = None

    def __post_init__(self) -> None:
        _check_fields(self)
        if self.audit_id is not None:
            kernel.require_bounded_utf8(self.audit_id, "audit_id", max_bytes=128, allow_empty=False)
        if self.current_phase is not None:
            kernel.require_identifier(self.current_phase, "current_phase")
        kernel.require_strict_int(self.blocked_count, "blocked_count", min_value=0)
        kernel.require_strict_int(self.findings_omitted, "findings_omitted", min_value=0)
        if self.next_due_at is not None:
            kernel.parse_utc_strict(self.next_due_at)
        if self.outcome == "completed" and (self.incomplete or not self.healthy or self.blocked_count > 0):
            raise kernel.ValidationError(
                "invalid_outcome",
                "outcome='completed' requires incomplete=False, healthy=True, and blocked_count=0.",
            )
        if self.outcome == "partial" and (not self.incomplete or self.blocked_count > 0):
            raise kernel.ValidationError(
                "invalid_outcome",
                "outcome='partial' requires incomplete=True and blocked_count=0.",
            )
        if self.outcome == "blocked" and self.healthy:
            raise kernel.ValidationError(
                "invalid_outcome",
                "outcome='blocked' requires healthy=False.",
            )


__all__ = (
    "AuditFinding",
    "AuditOutcome",
    "AuditReport",
    "AuditSeverity",
    "BudgetReservation",
    "CleanupProofKind",
    "LocalCleanupAckEvidence",
    "LocalCleanupIntent",
    "LocalCleanupPort",
    "LocalCleanupStepResult",
    "LocalCleanupStepStatus",
    "ObligationKey",
    "ObligationStepReport",
    "OutboxScanContinuation",
    "OutboxTailProof",
    "ProgressScope",
    "RunnerContext",
    "SharedProofKind",
    "WaitScope",
    "WorkBudget",
    "WorkBudgetState",
    "is_outbox_idle_clear",
)
