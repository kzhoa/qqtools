"""Dual-mode transaction reconciliation and sealing service for ``qexp.project``.

Tier 3C service owning ``resolve_or_seal_tx`` (``mode="execution_reconcile"`` and
``mode="scope_fence_seal"``). Intentionally excludes ``route_resolution()``, which
lives exclusively in ``machine/responsibilities.py``.
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final, Literal

from .. import kernel, storage
from .events import ProjectReasonCode, project_reason
from .layout import ProjectLayout
from .locks import ProjectLockManager
from .task_cell import TaskActor, TaskAggregate, TaskCellStore, TxDecisionRecord
from .tx import ProjectTx

ReconcileMode = Literal["execution_reconcile", "scope_fence_seal"]

_VALID_MODES: Final[frozenset[str]] = frozenset({"execution_reconcile", "scope_fence_seal"})
_MAX_CAS_ATTEMPTS: Final[int] = 8
_MAX_DISPOSITION_BYTES: Final[int] = 256
_EXECUTION_RECONCILE_ANY_CAPS: Final[kernel.PrincipalCapabilities] = (
    kernel.PrincipalCapabilities.PUBLISH_EXECUTION_STATE | kernel.PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP
)
_SCOPE_FENCE_SEAL_CAPS: Final[kernel.PrincipalCapabilities] = kernel.PrincipalCapabilities.ADVANCE_OBLIGATION

_SEALED_DISPOSITIONS: Final[dict[kernel.TxSubjectKind, str]] = {
    kernel.TxSubjectKind.COMMIT_CLAIM: "claim_not_committed_provisional_releasable",
    kernel.TxSubjectKind.AUTHORIZE_LAUNCH: "launch_not_authorized_claim_still_held_do_not_release_gpu",
    kernel.TxSubjectKind.TERMINATION_SIGNAL: "termination_signal_not_recorded_retain_process_and_evidence",
    kernel.TxSubjectKind.TERMINAL_ATTEMPT: "terminal_attempt_not_committed_retain_process_and_evidence",
    kernel.TxSubjectKind.HISTORICAL_TERMINAL: "historical_terminal_not_committed_retain_process_and_evidence",
    kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION: "task_workload_mutation_not_committed",
}
_COMMITTED_DISPOSITIONS: Final[dict[kernel.TxSubjectKind, str]] = {
    kernel.TxSubjectKind.COMMIT_CLAIM: "claim_committed",
    kernel.TxSubjectKind.AUTHORIZE_LAUNCH: "launch_authorized",
    kernel.TxSubjectKind.TERMINATION_SIGNAL: "termination_signal_committed",
    kernel.TxSubjectKind.TERMINAL_ATTEMPT: "terminal_attempt_committed",
    kernel.TxSubjectKind.HISTORICAL_TERMINAL: "historical_terminal_committed",
    kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION: "task_workload_mutation_committed",
}

_TASK_CLEANED_DISPOSITION: Final[str] = "task_cleaned_tombstone_present_verify_and_settle"
_TASK_CLEANED_INDETERMINATE_DISPOSITION: Final[str] = "task_cleaned_tombstone_indeterminate_hold_and_reconcile"
_TASK_ABSENT_DISPOSITION: Final[str] = "task_absent_without_tombstone_hold_and_reconcile"
_INDETERMINATE_DISPOSITION: Final[str] = "indeterminate_hold_and_reconcile"
_STALE_FENCED_DISPOSITION: Final[str] = "stale_fenced_hold_and_reconcile"
_IDENTITY_MISMATCH_DISPOSITION: Final[str] = "decision_identity_mismatch"


def _require_type(name: str, value: object, expected: type[Any], *, optional: bool = False) -> None:
    if optional and value is None:
        return
    if type(value) is not expected:
        raise kernel.ValidationError(f"invalid_{name}", f"{name} must be {expected.__name__}.")


def _normalize_utc(value: datetime | str | None) -> str:
    if value is None:
        return kernel.format_utc_seconds(datetime.now(timezone.utc))
    if type(value) is datetime and value.tzinfo is timezone.utc:
        return kernel.format_utc_seconds(value)
    if type(value) is str and kernel.is_valid_utc_timestamp(value):
        return value
    raise kernel.ValidationError("invalid_updated_at", f"updated_at must be strict UTC datetime or str, got {value!r}.")


def _require_reconcile_capability(actor: kernel.VerifiedActor, mode: ReconcileMode) -> None:
    _require_type("actor", actor, kernel.VerifiedActor)
    if mode == "scope_fence_seal":
        actor.require(_SCOPE_FENCE_SEAL_CAPS, operation="resolve_or_seal_tx:scope_fence_seal")
        return
    if (actor.capabilities.value & _EXECUTION_RECONCILE_ANY_CAPS.value) == 0:
        raise kernel.CapabilityDeniedError(
            principal=actor.principal,
            delegator=actor.delegator,
            required=_EXECUTION_RECONCILE_ANY_CAPS,
            granted=actor.capabilities,
            operation="resolve_or_seal_tx:execution_reconcile",
        )


def _resolve_input_digest(req: ReconcileTxRequest) -> kernel.Digest:
    if req.input_digest is not None:
        return req.input_digest
    return kernel.Digest(
        storage.canonical_json_digest(
            {
                "kind": "reconcile_seal_input",
                "mode": req.mode,
                "task_id": req.task_id.value,
                "tx_id": req.tx_id.value,
                "subject_kind": req.subject_kind.value,
                "attempt_id": None if req.attempt_id is None else req.attempt_id.value,
                "acquisition_id": None if req.acquisition_id is None else req.acquisition_id.value,
            }
        )
    )


def _decision_disposition(record: TxDecisionRecord) -> str:
    stored = record.summary.get("current_disposition")
    if type(stored) is str and stored:
        return stored
    if record.outcome == "committed":
        return _COMMITTED_DISPOSITIONS[record.subject_kind]
    return _SEALED_DISPOSITIONS[record.subject_kind]


def _seal_summary(req: ReconcileTxRequest, disposition: str) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "mode": req.mode,
        "current_disposition": disposition,
    }
    if req.attempt_id is not None:
        summary["attempt_id"] = req.attempt_id.value
    if req.acquisition_id is not None:
        summary["acquisition_id"] = req.acquisition_id.value
    return summary


def _extract_reason(exc: BaseException, default: ProjectReasonCode) -> kernel.ReasonRef:
    if isinstance(exc, kernel.QexpError) and exc.reason is not None:
        return exc.reason
    return project_reason(default)


def _extract_stored_identities(
    req: ReconcileTxRequest,
    record: TxDecisionRecord,
) -> tuple[kernel.AttemptId | None, kernel.AcquisitionId | None, bool]:
    """Extract persisted ``attempt_id`` and ``acquisition_id`` from ``record.summary``.

    Returns ``(stored_attempt_id, stored_acquisition_id, valid)`` where ``valid=False``
    indicates a corrupt or cross-task stored identity that must fail closed as ``UNKNOWN``.
    """
    stored_attempt_id: kernel.AttemptId | None = None
    stored_acquisition_id: kernel.AcquisitionId | None = None
    valid = True

    if "attempt_id" in record.summary and record.summary["attempt_id"] is not None:
        raw_attempt = record.summary["attempt_id"]
        if type(raw_attempt) is not str:
            valid = False
        else:
            try:
                parsed_attempt = kernel.AttemptId.parse(raw_attempt)
            except kernel.ValidationError:
                valid = False
            else:
                if parsed_attempt.task_id != req.task_id:
                    valid = False
                else:
                    stored_attempt_id = parsed_attempt

    if "acquisition_id" in record.summary and record.summary["acquisition_id"] is not None:
        raw_acq = record.summary["acquisition_id"]
        if type(raw_acq) is not str:
            valid = False
        else:
            try:
                stored_acquisition_id = kernel.AcquisitionId(raw_acq)
            except kernel.ValidationError:
                valid = False

    return stored_attempt_id, stored_acquisition_id, valid


def _resolution_from_decision(req: ReconcileTxRequest, record: TxDecisionRecord) -> Resolution:
    if record.outcome == "committed":
        decision = kernel.TxDecisionStatus.COMMITTED
        effect_status = kernel.EffectStatus.COMMITTED
    else:
        decision = kernel.TxDecisionStatus.SEALED_REJECTED
        effect_status = kernel.EffectStatus.PROVEN_NO_EFFECT

    stored_attempt_id, stored_acquisition_id, identities_valid = _extract_stored_identities(req, record)
    attempt_conflict = (
        req.attempt_id is not None and stored_attempt_id is not None and req.attempt_id != stored_attempt_id
    )
    acquisition_conflict = (
        req.acquisition_id is not None
        and stored_acquisition_id is not None
        and req.acquisition_id != stored_acquisition_id
    )
    if not identities_valid or attempt_conflict or acquisition_conflict:
        return Resolution(
            subject_kind=record.subject_kind,
            task_id=req.task_id,
            tx_id=req.tx_id,
            decision=decision,
            authority_status=kernel.AuthorityStatus.CURRENT,
            effect_status=kernel.EffectStatus.UNKNOWN,
            attempt_id=stored_attempt_id,
            acquisition_id=stored_acquisition_id,
            input_digest=record.input_digest,
            current_disposition=_IDENTITY_MISMATCH_DISPOSITION,
            reason=project_reason(ProjectReasonCode.TX_INDETERMINATE),
            winner_rev=kernel.Revision(record.rev),
            decision_record=record,
        )

    resolved_attempt_id = stored_attempt_id if stored_attempt_id is not None else req.attempt_id
    resolved_acquisition_id = stored_acquisition_id if stored_acquisition_id is not None else req.acquisition_id
    return Resolution(
        subject_kind=record.subject_kind,
        task_id=req.task_id,
        tx_id=req.tx_id,
        decision=decision,
        authority_status=kernel.AuthorityStatus.CURRENT,
        effect_status=effect_status,
        attempt_id=resolved_attempt_id,
        acquisition_id=resolved_acquisition_id,
        input_digest=record.input_digest,
        current_disposition=_decision_disposition(record),
        reason=None,
        winner_rev=kernel.Revision(record.rev),
        decision_record=record,
    )


def _unknown_resolution(
    req: ReconcileTxRequest,
    *,
    reason: kernel.ReasonRef,
    disposition: str = _INDETERMINATE_DISPOSITION,
    decision: kernel.TxDecisionStatus = kernel.TxDecisionStatus.COMMITTED,
    authority_status: kernel.AuthorityStatus = kernel.AuthorityStatus.CURRENT,
) -> Resolution:
    return Resolution(
        subject_kind=req.subject_kind,
        task_id=req.task_id,
        tx_id=req.tx_id,
        decision=decision,
        authority_status=authority_status,
        effect_status=kernel.EffectStatus.UNKNOWN,
        attempt_id=req.attempt_id,
        acquisition_id=req.acquisition_id,
        input_digest=req.input_digest,
        current_disposition=disposition,
        reason=reason,
    )


class _ResolvedEarly(Exception):
    def __init__(self, resolution: Resolution) -> None:
        super().__init__("reconcile resolved without write")
        self.resolution = resolution


@dataclass(frozen=True, slots=True)
class ReconcileTxRequest:
    """Request to durably resolve or CAS-seal a potentially in-flight task transaction."""

    task_id: kernel.TaskId
    tx_id: kernel.TxId
    subject_kind: kernel.TxSubjectKind
    mode: ReconcileMode = "execution_reconcile"
    input_digest: kernel.Digest | None = None
    attempt_id: kernel.AttemptId | None = None
    acquisition_id: kernel.AcquisitionId | None = None

    def __post_init__(self) -> None:
        _require_type("task_id", self.task_id, kernel.TaskId)
        _require_type("tx_id", self.tx_id, kernel.TxId)
        _require_type("subject_kind", self.subject_kind, kernel.TxSubjectKind)
        if type(self.mode) is not str or self.mode not in _VALID_MODES:
            raise kernel.ValidationError("invalid_reconcile_mode", f"Invalid reconcile mode: {self.mode!r}.")
        _require_type("input_digest", self.input_digest, kernel.Digest, optional=True)
        _require_type("attempt_id", self.attempt_id, kernel.AttemptId, optional=True)
        if self.attempt_id is not None and self.attempt_id.task_id != self.task_id:
            raise kernel.ValidationError(
                "attempt_task_mismatch",
                "ReconcileTxRequest.attempt_id.task_id must match ReconcileTxRequest.task_id.",
            )
        _require_type("acquisition_id", self.acquisition_id, kernel.AcquisitionId, optional=True)


@dataclass(frozen=True, slots=True)
class Resolution:
    """Durable reconciliation outcome aligned with ``machine.route_resolution()``."""

    subject_kind: kernel.TxSubjectKind
    task_id: kernel.TaskId
    tx_id: kernel.TxId
    decision: kernel.TxDecisionStatus
    authority_status: kernel.AuthorityStatus
    effect_status: kernel.EffectStatus
    attempt_id: kernel.AttemptId | None = None
    acquisition_id: kernel.AcquisitionId | None = None
    input_digest: kernel.Digest | None = None
    current_disposition: str = ""
    reason: kernel.ReasonRef | None = None
    winner_rev: kernel.Revision | None = None
    decision_record: TxDecisionRecord | None = None

    def __post_init__(self) -> None:
        _require_type("subject_kind", self.subject_kind, kernel.TxSubjectKind)
        _require_type("task_id", self.task_id, kernel.TaskId)
        _require_type("tx_id", self.tx_id, kernel.TxId)
        _require_type("decision", self.decision, kernel.TxDecisionStatus)
        _require_type("authority_status", self.authority_status, kernel.AuthorityStatus)
        _require_type("effect_status", self.effect_status, kernel.EffectStatus)
        _require_type("attempt_id", self.attempt_id, kernel.AttemptId, optional=True)
        if self.attempt_id is not None and self.attempt_id.task_id != self.task_id:
            raise kernel.ValidationError(
                "attempt_task_mismatch",
                "Resolution.attempt_id.task_id must match Resolution.task_id.",
            )
        _require_type("acquisition_id", self.acquisition_id, kernel.AcquisitionId, optional=True)
        _require_type("input_digest", self.input_digest, kernel.Digest, optional=True)
        kernel.require_bounded_utf8(
            self.current_disposition,
            "current_disposition",
            max_bytes=_MAX_DISPOSITION_BYTES,
            allow_empty=True,
        )
        _require_type("reason", self.reason, kernel.ReasonRef, optional=True)
        _require_type("winner_rev", self.winner_rev, kernel.Revision, optional=True)
        _require_type("decision_record", self.decision_record, TxDecisionRecord, optional=True)


class ReconcileService:
    """Dual-mode reconciliation and CAS sealing service for Format-7 Task cells."""

    def __init__(
        self,
        layout: ProjectLayout | Path,
        *,
        project_id: kernel.ProjectId | str,
        storage: storage.DurableStore,
        locks: ProjectLockManager | None = None,
        task_store: TaskCellStore | None = None,
        project_tx: ProjectTx | None = None,
        require_class_a_for_multiwriter: bool = False,
    ) -> None:
        self._layout = layout if type(layout) is ProjectLayout else ProjectLayout(layout)
        self._project_id = project_id if type(project_id) is kernel.ProjectId else kernel.ProjectId(project_id)
        self._storage = storage
        self._locks = (
            locks
            if locks is not None
            else (project_tx.locks if project_tx is not None else ProjectLockManager(self._layout))
        )
        self._tasks = (
            task_store
            if task_store is not None
            else TaskCellStore(self._layout, storage=self._storage, locks=self._locks)
        )
        self._tx = (
            project_tx
            if project_tx is not None
            else ProjectTx(
                self._layout,
                project_id=self._project_id,
                storage=self._storage,
                locks=self._locks,
                require_class_a_for_multiwriter=require_class_a_for_multiwriter,
            )
        )
        self._require_class_a = require_class_a_for_multiwriter

    def _check_tombstone(self, req: ReconcileTxRequest) -> Resolution | None:
        try:
            present = self._tasks.has_tombstone(req.task_id)
        except (
            storage.IoBoundaryViolationError,
            storage.ReadOnlyViolationError,
            storage.LockOrderViolationError,
        ):
            raise
        except (OSError, storage.StorageError, kernel.FailClosedError, kernel.ValidationError) as exc:
            return _unknown_resolution(
                req,
                reason=_extract_reason(exc, ProjectReasonCode.DURABILITY_UNKNOWN),
                disposition=_TASK_CLEANED_INDETERMINATE_DISPOSITION,
                decision=kernel.TxDecisionStatus.TASK_CLEANED,
            )
        if not present:
            return None
        try:
            tombstone = self._tasks.read_tombstone(req.task_id, ensure_durable=True)
        except (
            storage.IoBoundaryViolationError,
            storage.ReadOnlyViolationError,
            storage.LockOrderViolationError,
        ):
            raise
        except (OSError, storage.StorageError, kernel.FailClosedError, kernel.ValidationError) as exc:
            return _unknown_resolution(
                req,
                reason=_extract_reason(exc, ProjectReasonCode.DURABILITY_UNKNOWN),
                disposition=_TASK_CLEANED_INDETERMINATE_DISPOSITION,
                decision=kernel.TxDecisionStatus.TASK_CLEANED,
            )
        if tombstone is None:
            return _unknown_resolution(
                req,
                reason=project_reason(ProjectReasonCode.DURABILITY_UNKNOWN),
                disposition=_TASK_CLEANED_INDETERMINATE_DISPOSITION,
                decision=kernel.TxDecisionStatus.TASK_CLEANED,
            )
        # Tombstone is a durably committed shared decision; route_resolution() yields
        # VerifyTombstoneAndSettleAction when decision=TASK_CLEANED and effect!=UNKNOWN.
        return Resolution(
            subject_kind=req.subject_kind,
            task_id=req.task_id,
            tx_id=req.tx_id,
            decision=kernel.TxDecisionStatus.TASK_CLEANED,
            authority_status=kernel.AuthorityStatus.CURRENT,
            effect_status=kernel.EffectStatus.COMMITTED,
            attempt_id=req.attempt_id,
            acquisition_id=req.acquisition_id,
            input_digest=req.input_digest,
            current_disposition=_TASK_CLEANED_DISPOSITION,
            reason=project_reason(ProjectReasonCode.TASK_CLEANED),
            winner_rev=tombstone.final_task_rev,
        )

    def _seal_attempt(
        self,
        req: ReconcileTxRequest,
        *,
        expected_rev: kernel.Revision,
        resolved_digest: kernel.Digest,
        disposition: str,
        actor: kernel.VerifiedActor,
        updated_at: str,
        fence: storage.MutationFence | None,
    ) -> Resolution | None:
        commit_nonce = kernel.Nonce(secrets.token_hex(16))

        def _build_update(current_agg: TaskAggregate | None) -> tuple[TaskAggregate, Any, tuple[()]]:
            tombstone_res = self._check_tombstone(req)
            if tombstone_res is not None:
                raise _ResolvedEarly(tombstone_res)
            if current_agg is None:
                raise _ResolvedEarly(
                    _unknown_resolution(
                        req,
                        reason=project_reason(ProjectReasonCode.TASK_NOT_FOUND),
                        disposition=_TASK_ABSENT_DISPOSITION,
                    )
                )
            existing = self._tasks.lookup_tx_decision(
                req.task_id,
                req.tx_id,
                snapshot=current_agg,
                ensure_durable=True,
            )
            if existing is not None:
                raise _ResolvedEarly(_resolution_from_decision(req, existing))
            assert current_agg.rev is not None
            seal_record = TxDecisionRecord(
                tx_id=req.tx_id,
                subject_kind=req.subject_kind,
                op_kind=f"seal_{req.subject_kind.value}",
                outcome="sealed_rejected",
                commit_nonce=commit_nonce.value,
                input_digest=resolved_digest,
                rev=current_agg.rev.value + 1,
                summary=_seal_summary(req, disposition),
            )
            bounded, pre_commit_writes = self._tasks.prepare_overflows(
                current_agg,
                tx_id=req.tx_id,
                add_decisions=(seal_record,),
                updated_at=updated_at,
                actor=TaskActor.from_verified(actor),
            )
            return bounded, pre_commit_writes, ()

        # scope_touches=() guarantees zero SCOPE_ROOT(80)/SCOPE_SHARD(81) locks;
        # ProjectTx acquires only SCHEMA(10, SH) -> [PROJECT_CONFIG(69, SH)] -> TASK(50, EX).
        result = self._tasks.publish_task_via_tx(
            self._tx,
            req.task_id,
            expected_rev=kernel.ExpectedRevision(expected_rev),
            tx_id=req.tx_id,
            build_update=_build_update,
            scope_touches=(),
            actor=actor,
            updated_at=updated_at,
            commit_nonce=commit_nonce,
            mutation_fence=fence,
            require_class_a=self._require_class_a,
        )
        if result.outcome == "lost":
            return None
        if result.outcome == "unknown":
            return _unknown_resolution(
                req,
                reason=result.unknown_reason or project_reason(ProjectReasonCode.TX_INDETERMINATE),
            )
        if result.snapshot is None or result.decision is None:
            return _unknown_resolution(
                req,
                reason=project_reason(ProjectReasonCode.DURABILITY_UNKNOWN),
            )
        return _resolution_from_decision(req, result.decision)

    def resolve_or_seal_tx(
        self,
        req: ReconcileTxRequest,
        *,
        actor: kernel.VerifiedActor,
        fence: storage.MutationFence | None = None,
        updated_at: datetime | str | None = None,
    ) -> Resolution:
        """Resolve an established decision, detect tombstones, or CAS-seal ``sealed_rejected``."""
        _require_type("req", req, ReconcileTxRequest)
        _require_type("fence", fence, storage.MutationFence, optional=True)
        _require_reconcile_capability(actor, req.mode)
        resolved_updated_at = _normalize_utc(updated_at)
        self._locks.assert_stack_empty()

        # Step 1: Check immutable tombstone first (never fabricate PROVEN_NO_EFFECT).
        tombstone_res = self._check_tombstone(req)
        if tombstone_res is not None:
            return tombstone_res

        resolved_digest = _resolve_input_digest(req)
        disposition = _SEALED_DISPOSITIONS[req.subject_kind]

        for _attempt in range(_MAX_CAS_ATTEMPTS):
            try:
                # Step 2: Authoritative durable read + hot/cold tx_decisions lookup.
                current = self._tasks.read_task(req.task_id, ensure_durable=True)
                if current is None:
                    tombstone_res = self._check_tombstone(req)
                    if tombstone_res is not None:
                        return tombstone_res
                    # Without a tombstone, absence cannot prove a lagged writer won't create v1.
                    return _unknown_resolution(
                        req,
                        reason=project_reason(ProjectReasonCode.TASK_NOT_FOUND),
                        disposition=_TASK_ABSENT_DISPOSITION,
                    )
                existing = self._tasks.lookup_tx_decision(
                    req.task_id,
                    req.tx_id,
                    snapshot=current,
                    ensure_durable=True,
                )
                if existing is not None:
                    return _resolution_from_decision(req, existing)

                # Step 3: CAS-seal sealed_rejected under SCHEMA(10, SH) -> [69(SH)] -> TASK(50, EX).
                assert current.rev is not None
                sealed = self._seal_attempt(
                    req,
                    expected_rev=current.rev,
                    resolved_digest=resolved_digest,
                    disposition=disposition,
                    actor=actor,
                    updated_at=resolved_updated_at,
                    fence=fence,
                )
                if sealed is not None:
                    return sealed
            except _ResolvedEarly as resolved:
                return resolved.resolution
            except storage.MutationFenceError as exc:
                return _unknown_resolution(
                    req,
                    reason=_extract_reason(exc, ProjectReasonCode.TX_INDETERMINATE),
                    disposition=_STALE_FENCED_DISPOSITION,
                    authority_status=kernel.AuthorityStatus.STALE_FENCED,
                )
            except (
                storage.IoBoundaryViolationError,
                storage.ReadOnlyViolationError,
                storage.LockOrderViolationError,
            ):
                raise
            except kernel.ConflictError as exc:
                if exc.code == "tx_decision_already_exists":
                    continue
                return _unknown_resolution(
                    req,
                    reason=_extract_reason(exc, ProjectReasonCode.CAS_CONFLICT),
                )
            except (OSError, storage.StorageError, kernel.FailClosedError, kernel.ValidationError) as exc:
                return _unknown_resolution(
                    req,
                    reason=_extract_reason(exc, ProjectReasonCode.DURABILITY_UNKNOWN),
                )

        return _unknown_resolution(
            req,
            reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
        )


__all__ = (
    "ReconcileMode",
    "ReconcileService",
    "ReconcileTxRequest",
    "Resolution",
)
