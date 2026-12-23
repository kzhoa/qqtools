"""Pure execution proof verification and deterministic digest builders.

Zero disk or process I/O. Reuses ``storage.codec.{canonical_json_digest,
freeze_json_value}`` and ``machine`` value types. Zero imports from
``project/``, ``isolation/``, ``projections/``, ``agent/``, or ``app/``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any

from ..kernel import (
    AcquisitionId,
    AttemptId,
    Digest,
    FencingToken,
    Incarnation,
    LaunchClaimant,
    ProjectId,
    ReasonRef,
    TaskId,
    ValidationError,
    require_bounded_utf8,
)
from ..machine import CleanupReceipt, LocalResponsibilityRecord, LocalResponsibilityState
from ..storage.codec import canonical_json_digest, freeze_json_value
from ..storage.errors import StrictJsonError
from .errors import EXECUTION_REASON_NAMESPACE
from .evidence import ExitRecord, IntentPendingRecord, LaunchAbortedRecord, LaunchIntentRecord, RegistrationRecord
from .ports import compute_absence_attestation_digest

_S = LocalResponsibilityState
_RELEASED_STATES = frozenset({_S.EXIT_AWAITING_SHARED, _S.SHARED_SETTLED, _S.CLEANUP_RECEIPT_ISSUED})
_STARTED_OR_LATER = frozenset({_S.TERMINATING, *_RELEASED_STATES})
_PRE_EXIT_STARTED = frozenset({_S.LAUNCH_INTENT, _S.LIVE, _S.TERMINATING})
_UNSTARTED_ALLOWED = frozenset({_S.AUTH_PENDING, _S.LAUNCH_INTENT})


class ProofCheckVerdict(StrEnum):
    """Three-state classification for execution evidence and proof checks."""

    CONVERGED = "converged"
    REPAIRABLE = "repairable"
    INVALID = "invalid"


@dataclass(frozen=True, slots=True)
class ProofVerification:
    """Immutable outcome of a pure execution proof verification check."""

    verdict: ProofCheckVerdict
    digest: Digest | None = None
    reason: ReasonRef | None = None
    details: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if type(self.verdict) is not ProofCheckVerdict:
            raise ValidationError("type_mismatch", "ProofVerification.verdict must be ProofCheckVerdict.")
        if self.digest is not None and type(self.digest) is not Digest:
            raise ValidationError("type_mismatch", "ProofVerification.digest must be Digest or None.")
        if self.reason is not None and type(self.reason) is not ReasonRef:
            raise ValidationError("type_mismatch", "ProofVerification.reason must be ReasonRef or None.")
        if self.verdict is not ProofCheckVerdict.CONVERGED and self.reason is None:
            raise ValidationError("missing_reason", f"ProofVerification({self.verdict.value}) requires ReasonRef.")
        if not isinstance(self.details, Mapping):
            raise ValidationError("type_mismatch", "ProofVerification.details must be a Mapping.")
        try:
            frozen = freeze_json_value(self.details, field_name="ProofVerification.details")
        except StrictJsonError as exc:
            raise ValidationError("invalid_details", f"ProofVerification.details: {exc}") from exc
        object.__setattr__(self, "details", frozen)


def _outcome(verdict: ProofCheckVerdict, code: str | None, digest: Digest | None, **details: Any) -> ProofVerification:
    reason = None if code is None else ReasonRef(EXECUTION_REASON_NAMESPACE, code)
    return ProofVerification(verdict=verdict, digest=digest, reason=reason, details=details)


def _converged(digest: Digest | None = None, **details: Any) -> ProofVerification:
    return _outcome(ProofCheckVerdict.CONVERGED, None, digest, **details)


def _repairable(code: str, digest: Digest | None = None, **details: Any) -> ProofVerification:
    return _outcome(ProofCheckVerdict.REPAIRABLE, code, digest, **details)


def _invalid(code: str, digest: Digest | None = None, **details: Any) -> ProofVerification:
    return _outcome(ProofCheckVerdict.INVALID, code, digest, **details)


def _req(value: object, expected: type[Any], name: str) -> Any:
    if type(value) is not expected:
        raise ValidationError("type_mismatch", f"{name} must be {expected.__name__}.")
    return value


def _digest_dict(data: Mapping[str, Any]) -> Digest:
    return Digest(canonical_json_digest(data))


def _record_mismatches(record: LocalResponsibilityRecord, evidence: Any, *, check_number: bool = True) -> list[str]:
    ident = record.identity
    pairs: list[tuple[str, Any, Any]] = [
        ("project_id", evidence.project_id, ident.project_id),
        ("task_id", evidence.task_id, ident.task_id),
        ("acquisition_id", evidence.acquisition_id, record.acquisition_id),
    ]
    if ident.attempt_id is not None:
        pairs.append(("attempt_id", evidence.attempt_id, ident.attempt_id))
    if check_number and ident.attempt_number is not None:
        pairs.append(("attempt_number", evidence.attempt_number, ident.attempt_number))
    if ident.fencing_token is not None:
        pairs.append(("fencing_token", evidence.fencing_token, ident.fencing_token))
    if record.execution.launch_id is not None:
        pairs.append(("launch_id", evidence.launch_id, record.execution.launch_id))
    claimant = record.execution.launch_claimant
    if claimant is not None and evidence.runner_nonce is not None:
        pairs.append(("runner_nonce", evidence.runner_nonce, claimant.runner_nonce))
    return [name for name, actual, expected in pairs if actual != expected]


def _claimant_mismatches(record: LocalResponsibilityRecord, claimant: LaunchClaimant) -> list[str]:
    ident = record.identity
    pairs: list[tuple[str, Any, Any]] = [
        ("runtime_id", claimant.runtime_id, ident.runtime_id),
        ("project_id", claimant.project_id, ident.project_id),
        ("binding_gen", claimant.binding_gen, ident.binding_generation),
        ("acquisition_id", claimant.acquisition_id, record.acquisition_id),
        ("task_id", claimant.attempt_id.task_id, ident.task_id),
    ]
    if ident.attempt_id is not None:
        pairs.append(("attempt_id", claimant.attempt_id, ident.attempt_id))
    if ident.attempt_number is not None:
        pairs.append(("attempt_number", claimant.attempt_id.attempt_number, ident.attempt_number))
    if ident.fencing_token is not None:
        pairs.append(("fencing_token", claimant.fencing_token, ident.fencing_token))
    if record.execution.launch_id is not None:
        pairs.append(("launch_id", claimant.launch_id, record.execution.launch_id))
    if record.execution.launch_claimant is not None:
        pairs.append(("launch_claimant", claimant, record.execution.launch_claimant))
    return [name for name, actual, expected in pairs if actual != expected]


def _scope_mismatches(claimant: LaunchClaimant, reg: RegistrationRecord) -> list[str]:
    pi = reg.process_identity
    pairs = (
        ("launch_id", reg.launch_id, claimant.launch_id),
        ("runner_nonce", reg.runner_nonce, claimant.runner_nonce),
        ("host_id", pi.host_id, claimant.host_id),
        ("boot_id", pi.boot_id, claimant.boot_id),
        ("pid_ns", pi.pid_ns, claimant.pid_ns),
        ("wrapper_pid", pi.wrapper_pid, claimant.wrapper_pid),
        ("wrapper_start_ticks", pi.wrapper_start_ticks, claimant.wrapper_start_ticks),
    )
    return [name for name, actual, expected in pairs if actual != expected]


# ---------------------------------------------------------------------------
# Deterministic digest builders
# ---------------------------------------------------------------------------


def compute_termination_decision_id(
    *,
    project_id: ProjectId,
    binding_gen: Incarnation,
    acquisition_id: AcquisitionId,
    task_id: TaskId,
    attempt_id: AttemptId,
    fencing_token: FencingToken,
    cause: str,
) -> str:
    """Compute canonical ``term-<48-hex>`` ID for a ``TerminationDecision``."""
    for value, expected, name in (
        (project_id, ProjectId, "project_id"),
        (binding_gen, Incarnation, "binding_gen"),
        (acquisition_id, AcquisitionId, "acquisition_id"),
        (task_id, TaskId, "task_id"),
        (attempt_id, AttemptId, "attempt_id"),
        (fencing_token, FencingToken, "fencing_token"),
    ):
        _req(value, expected, name)
    if attempt_id.task_id != task_id:
        raise ValidationError("attempt_task_mismatch", "attempt_id must belong to task_id.")
    require_bounded_utf8(cause, "cause", max_bytes=4_096, allow_empty=False, reject_control=False)
    digest = canonical_json_digest(
        {
            "project_id": project_id.value,
            "binding_gen": binding_gen.value,
            "acquisition_id": acquisition_id.value,
            "task_id": task_id.value,
            "attempt_id": attempt_id.value,
            "fencing_token": fencing_token.value,
            "cause": cause,
        }
    )
    return f"term-{digest[:48]}"


# ---------------------------------------------------------------------------
# Pure proof verifiers
# ---------------------------------------------------------------------------


def verify_running_proof(
    record: LocalResponsibilityRecord,
    registration: RegistrationRecord | None,
) -> ProofVerification:
    """Verify ``registration.json`` consistency against a responsibility record."""
    _req(record, LocalResponsibilityRecord, "record")
    if registration is None:
        if record.state is _S.LIVE:
            return _invalid("missing_registration", state=record.state.value)
        return _repairable("registration_pending", state=record.state.value)
    _req(registration, RegistrationRecord, "registration")

    digest = _digest_dict(registration.to_dict())
    mismatches = _record_mismatches(record, registration)
    if registration.machine_name != record.identity.machine_name:
        mismatches.append("machine_name")
    if record.execution.launch_claimant is not None:
        mismatches.extend(_scope_mismatches(record.execution.launch_claimant, registration))
    if mismatches:
        return _invalid("registration_identity_mismatch", digest=digest, mismatches=sorted(set(mismatches)))

    state = record.state
    if state is _S.LIVE:
        if record.execution.process_identity != registration.process_identity:
            return _invalid("process_identity_mismatch", digest=digest)
        if record.execution.process_created_at != registration.process_created_at:
            return _invalid("process_created_at_mismatch", digest=digest)
        return _converged(digest=digest, state=state.value)
    if state is _S.LAUNCH_INTENT:
        return _repairable("mark_live_required", digest=digest, state=state.value)
    if state in _STARTED_OR_LATER:
        if (
            record.execution.process_identity is not None
            and record.execution.process_identity != registration.process_identity
        ):
            return _invalid("process_identity_mismatch", digest=digest)
        return _converged(digest=digest, state=state.value)
    return _invalid("unexpected_registration_for_state", digest=digest, state=state.value)


def _exit_mismatches(
    record: LocalResponsibilityRecord,
    registration: RegistrationRecord | None,
    exit_record: ExitRecord,
) -> list[str]:
    mismatches = _record_mismatches(record, exit_record)
    if (
        record.execution.process_identity is not None
        and record.execution.process_identity != exit_record.process_identity
    ):
        mismatches.append("record.process_identity")
    if registration is not None:
        mismatches.extend(f"registration.{name}" for name in _record_mismatches(record, registration))
        for field_name in ("launch_id", "runner_nonce", "process_identity"):
            if getattr(registration, field_name) != getattr(exit_record, field_name):
                mismatches.append(f"registration.{field_name}")
    return sorted(set(mismatches))


def _check_released_exit_proof(record: LocalResponsibilityRecord, digest: Digest) -> ProofVerification | None:
    proof = record.execution.local_exit_proof
    if proof is None:
        return _invalid("missing_exit_digest", digest=digest)
    if proof.get("unstarted_closed") is True:
        return _invalid("exit_conflicts_with_unstarted_close", digest=digest)
    if "exit_digest" not in proof:
        return _invalid("missing_exit_digest", digest=digest)
    if proof["exit_digest"] != digest.value:
        return _invalid("exit_digest_mismatch", digest=digest)
    return None


def verify_exit_proof(
    record: LocalResponsibilityRecord,
    registration: RegistrationRecord | None,
    exit_record: ExitRecord | None,
) -> ProofVerification:
    """Verify ``exit.json`` consistency against responsibility record and registration."""
    _req(record, LocalResponsibilityRecord, "record")
    if registration is not None:
        _req(registration, RegistrationRecord, "registration")
    if exit_record is None:
        if record.state in _RELEASED_STATES and record.execution.process_identity is not None:
            return _invalid("missing_exit_record", state=record.state.value)
        return _repairable("exit_record_pending", state=record.state.value)
    _req(exit_record, ExitRecord, "exit_record")

    digest = _digest_dict(exit_record.to_dict())
    mismatches = _exit_mismatches(record, registration, exit_record)
    if mismatches:
        return _invalid("exit_identity_mismatch", digest=digest, mismatches=mismatches)

    state = record.state
    if state in _PRE_EXIT_STARTED:
        return _repairable("mark_local_exited_required", digest=digest, state=state.value)
    if state in _RELEASED_STATES:
        if record.execution.process_identity is None:
            return _invalid("missing_process_identity", digest=digest, state=state.value)
        conflict = _check_released_exit_proof(record, digest)
        if conflict is not None:
            return conflict
        return _converged(digest=digest, state=state.value, observed_exit_code=exit_record.observed_exit_code)
    return _invalid("unexpected_exit_for_state", digest=digest, state=state.value)


def verify_unstarted_close_proof(
    record: LocalResponsibilityRecord,
    aborted_record: LaunchAbortedRecord | None,
) -> ProofVerification:
    """Verify ``launch_aborted.json`` tombstone consistency for unstarted closure."""
    _req(record, LocalResponsibilityRecord, "record")
    if aborted_record is None:
        return _repairable("aborted_record_pending", state=record.state.value)
    _req(aborted_record, LaunchAbortedRecord, "aborted_record")

    digest = _digest_dict(aborted_record.to_dict())
    if record.execution.process_identity is not None:
        return _invalid("aborted_conflicts_with_started_process", digest=digest)
    if record.state is _S.LAUNCH_UNVERIFIABLE:
        return _invalid("launch_unverifiable_cannot_close_unstarted", digest=digest)
    mismatches = _record_mismatches(record, aborted_record, check_number=False)
    if mismatches:
        return _invalid("aborted_identity_mismatch", digest=digest, mismatches=sorted(set(mismatches)))

    state = record.state
    if state in _UNSTARTED_ALLOWED:
        return _repairable("mark_unstarted_closed_required", digest=digest, abort_status=aborted_record.status)
    if state in _RELEASED_STATES:
        proof = record.execution.local_exit_proof
        if proof is None or proof.get("unstarted_closed") is not True:
            return _invalid("missing_unstarted_closed_marker", digest=digest)
        if "aborted_digest" not in proof:
            return _invalid("missing_aborted_digest", digest=digest)
        if proof["aborted_digest"] != digest.value:
            return _invalid("aborted_digest_mismatch", digest=digest)
        return _converged(digest=digest, abort_status=aborted_record.status)
    return _invalid("unexpected_aborted_for_state", digest=digest, state=state.value)


def verify_historical_terminal_proof(
    record: LocalResponsibilityRecord,
    exit_record: ExitRecord | None,
) -> ProofVerification:
    """Verify exit proof for a superseded (``detached_historical=True``) attempt."""
    _req(record, LocalResponsibilityRecord, "record")
    if not record.execution.detached_historical:
        return _invalid("not_detached_historical", state=record.state.value)
    if exit_record is None:
        if record.state in _RELEASED_STATES:
            return _invalid("missing_historical_exit_record", state=record.state.value)
        return _repairable("historical_exit_pending", state=record.state.value)
    _req(exit_record, ExitRecord, "exit_record")

    digest = _digest_dict(exit_record.to_dict())
    mismatches = _exit_mismatches(record, None, exit_record)
    if mismatches:
        return _invalid("historical_exit_identity_mismatch", digest=digest, mismatches=mismatches)

    state = record.state
    if state in (_S.LIVE, _S.TERMINATING):
        return _repairable("historical_local_exit_required", digest=digest, state=state.value)
    if state is _S.EXIT_AWAITING_SHARED:
        conflict = _check_released_exit_proof(record, digest)
        return conflict or _repairable("historical_shared_settlement_required", digest=digest, state=state.value)
    if state in (_S.SHARED_SETTLED, _S.CLEANUP_RECEIPT_ISSUED):
        conflict = _check_released_exit_proof(record, digest)
        if conflict is not None:
            return conflict
        if record.settlement.shared_proof_kind != "historical_terminal":
            return _invalid(
                "historical_shared_proof_kind_mismatch",
                digest=digest,
                actual_kind=record.settlement.shared_proof_kind,
            )
        return _converged(digest=digest, state=state.value)
    return _invalid("unexpected_historical_state", digest=digest, state=state.value)


def verify_release_due_proof(
    record: LocalResponsibilityRecord,
    shared_release_due: Mapping[str, Any],
) -> ProofVerification:
    """Verify shared ``ReleaseDue`` payload identity and acknowledgement state."""
    _req(record, LocalResponsibilityRecord, "record")
    if not isinstance(shared_release_due, Mapping):
        return _invalid("release_due_not_mapping")
    try:
        frozen = freeze_json_value(shared_release_due, field_name="shared_release_due")
    except StrictJsonError as exc:
        return _invalid("release_due_invalid_json", error=str(exc))

    required = ("project_id", "task_id", "attempt_id", "acquisition_id", "fencing_token", "effect_id")
    missing = [key for key in required if key not in frozen]
    if missing:
        return _invalid("release_due_missing_fields", missing=missing)

    digest = _digest_dict(frozen)
    ident = record.identity
    mismatches: list[str] = []
    if frozen["project_id"] != ident.project_id.value:
        mismatches.append("project_id")
    if frozen["task_id"] != ident.task_id.value:
        mismatches.append("task_id")
    if ident.attempt_id is not None and frozen["attempt_id"] != ident.attempt_id.value:
        mismatches.append("attempt_id")
    if frozen["acquisition_id"] != record.acquisition_id.value:
        mismatches.append("acquisition_id")
    raw_token = frozen["fencing_token"]
    if type(raw_token) is not int:
        mismatches.append("fencing_token_type")
    elif ident.fencing_token is not None and raw_token != ident.fencing_token.value:
        mismatches.append("fencing_token")
    effect_id = frozen["effect_id"]
    if (
        type(effect_id) is not str
        or not effect_id
        or (
            record.settlement.release_due_effect_id is not None and effect_id != record.settlement.release_due_effect_id
        )
    ):
        mismatches.append("effect_id")
    if "acked" in frozen and type(frozen["acked"]) is not bool:
        mismatches.append("acked_type")
    if mismatches:
        return _invalid("release_due_identity_mismatch", digest=digest, mismatches=sorted(set(mismatches)))
    if record.state not in _RELEASED_STATES:
        return _invalid("release_due_invalid_state", digest=digest, state=record.state.value)
    if frozen.get("acked") is True:
        return _converged(digest=digest, effect_id=effect_id)
    return _repairable("ack_release_due_required", digest=digest, effect_id=effect_id)


def verify_cleanup_receipt_proof(
    record: LocalResponsibilityRecord,
    receipt: CleanupReceipt | None,
) -> ProofVerification:
    """Verify ``CleanupReceipt`` binding, writer quiescence, and stored digest."""
    _req(record, LocalResponsibilityRecord, "record")
    if receipt is None:
        if record.state is _S.CLEANUP_RECEIPT_ISSUED:
            return _invalid("missing_cleanup_receipt", state=record.state.value)
        if record.state is _S.SHARED_SETTLED:
            return _repairable("cleanup_receipt_pending", state=record.state.value)
        return _invalid("cleanup_receipt_not_allowed_in_state", state=record.state.value)
    _req(receipt, CleanupReceipt, "receipt")

    digest = receipt.digest()
    ident = record.identity
    pairs = (
        ("acquisition_id", receipt.acquisition_id, record.acquisition_id),
        ("runtime_id", receipt.runtime_id, ident.runtime_id),
        ("project_id", receipt.project_id, ident.project_id),
        ("binding_generation", receipt.binding_generation, ident.binding_generation),
        ("task_id", receipt.task_id, ident.task_id),
        ("attempt_id", receipt.attempt_id, ident.attempt_id),
        ("attempt_number", receipt.attempt_number, ident.attempt_number),
        ("fencing_token", receipt.fencing_token, ident.fencing_token),
    )
    mismatches = [name for name, actual, expected in pairs if actual != expected]
    if not receipt.writers_quiescent_proof.is_quiescent:
        mismatches.append("writers_not_quiescent")
    settlement = record.settlement
    if settlement.shared_proof_digest is not None:
        for field_name in ("shared_proof_kind", "shared_proof_ref", "shared_proof_digest"):
            if getattr(receipt, field_name) != getattr(settlement, field_name):
                mismatches.append(field_name)
    if mismatches:
        return _invalid("cleanup_receipt_mismatch", digest=digest, mismatches=sorted(set(mismatches)))

    if record.state is _S.CLEANUP_RECEIPT_ISSUED:
        stored = record.cleanup_receipt
        if stored is None or stored != receipt or stored.digest() != digest:
            return _invalid("stored_cleanup_receipt_mismatch", digest=digest)
        return _converged(digest=digest, receipt_id=receipt.receipt_id)
    if record.state is _S.SHARED_SETTLED:
        return _repairable("issue_cleanup_receipt_required", digest=digest, receipt_id=receipt.receipt_id)
    return _invalid("cleanup_receipt_not_allowed_in_state", digest=digest, state=record.state.value)


def classify_evidence_consistency(
    record: LocalResponsibilityRecord,
    *,
    intent_pending: IntentPendingRecord | None = None,
    launch_aborted: LaunchAbortedRecord | None = None,
    intent: LaunchIntentRecord | None = None,
    registration: RegistrationRecord | None = None,
    exit_record: ExitRecord | None = None,
) -> ProofVerification:
    """Classify cross-file consistency across all 5 immutable evidence records."""
    _req(record, LocalResponsibilityRecord, "record")
    items = (
        ("intent_pending", intent_pending, IntentPendingRecord),
        ("launch_aborted", launch_aborted, LaunchAbortedRecord),
        ("intent", intent, LaunchIntentRecord),
        ("registration", registration, RegistrationRecord),
        ("exit", exit_record, ExitRecord),
    )
    present_digests: dict[str, str] = {}
    for name, item, expected in items:
        if item is not None:
            _req(item, expected, name)
            present_digests[name] = canonical_json_digest(item.to_dict())
    bundle_digest = _digest_dict(present_digests)

    if launch_aborted is not None and intent is not None:
        return _invalid("launch_aborted_conflicts_with_intent", digest=bundle_digest)
    if launch_aborted is not None and (registration is not None or exit_record is not None):
        return _invalid("launch_aborted_conflicts_with_started_evidence", digest=bundle_digest)
    if exit_record is not None and registration is None:
        return _invalid("exit_without_registration", digest=bundle_digest)
    if registration is not None and intent is None:
        return _invalid("registration_without_intent", digest=bundle_digest)

    mismatches: list[str] = []
    if intent_pending is not None:
        mismatches.extend(f"intent_pending.{m}" for m in _claimant_mismatches(record, intent_pending.claimant))
    if intent is not None:
        mismatches.extend(f"intent.{m}" for m in _claimant_mismatches(record, intent.claimant))
        if intent_pending is not None and intent.claimant != intent_pending.claimant:
            mismatches.append("intent.claimant_vs_pending")
    if launch_aborted is not None:
        aborted_check = verify_unstarted_close_proof(record, launch_aborted)
        if aborted_check.verdict is ProofCheckVerdict.INVALID and aborted_check.reason is not None:
            return _invalid(aborted_check.reason.code, digest=bundle_digest, **aborted_check.details)
        if intent_pending is not None:
            if launch_aborted.launch_id != intent_pending.claimant.launch_id:
                mismatches.append("launch_aborted.launch_id_vs_pending")
            if (
                launch_aborted.runner_nonce is not None
                and launch_aborted.runner_nonce != intent_pending.claimant.runner_nonce
            ):
                mismatches.append("launch_aborted.runner_nonce_vs_pending")
    if registration is not None:
        reg_check = verify_running_proof(record, registration)
        if reg_check.verdict is ProofCheckVerdict.INVALID and reg_check.reason is not None:
            return _invalid(reg_check.reason.code, digest=bundle_digest, **reg_check.details)
        if intent_pending is not None:
            mismatches.extend(
                f"registration_vs_pending.{m}" for m in _scope_mismatches(intent_pending.claimant, registration)
            )
        if intent is not None:
            mismatches.extend(f"registration_vs_intent.{m}" for m in _scope_mismatches(intent.claimant, registration))
            for field_name in ("assigned_gpus", "is_cpu_only", "command", "working_directory"):
                if getattr(registration, field_name) != getattr(intent, field_name):
                    mismatches.append(f"registration_vs_intent.{field_name}")
    if exit_record is not None:
        exit_check = verify_exit_proof(record, registration, exit_record)
        if exit_check.verdict is ProofCheckVerdict.INVALID and exit_check.reason is not None:
            return _invalid(exit_check.reason.code, digest=bundle_digest, **exit_check.details)
    if mismatches:
        return _invalid("evidence_cross_field_mismatch", digest=bundle_digest, mismatches=sorted(set(mismatches)))

    state = record.state
    if state is _S.LIVE and registration is None:
        return _invalid("missing_registration_for_live", digest=bundle_digest)
    if state in _UNSTARTED_ALLOWED and launch_aborted is not None:
        return _repairable("mark_unstarted_closed_required", digest=bundle_digest)
    if state in _PRE_EXIT_STARTED and exit_record is not None:
        return _repairable("mark_local_exited_required", digest=bundle_digest)
    if state is _S.LAUNCH_INTENT and registration is not None:
        return _repairable("mark_live_required", digest=bundle_digest)
    return _converged(digest=bundle_digest, present_files=sorted(present_digests))


__all__ = (
    "ProofCheckVerdict",
    "ProofVerification",
    "classify_evidence_consistency",
    "compute_absence_attestation_digest",
    "compute_termination_decision_id",
    "verify_cleanup_receipt_proof",
    "verify_exit_proof",
    "verify_historical_terminal_proof",
    "verify_release_due_proof",
    "verify_running_proof",
    "verify_unstarted_close_proof",
)
