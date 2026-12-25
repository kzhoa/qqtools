"""Unified Format-7 ``.qexp`` transaction engine for ``qexp.project``.

Owns ``TxCommitResult`` and ``ProjectTx`` (replacing legacy ``mutation_coordinator.py``).
Declares ZERO lock-rank ``IntEnum`` constants; delegates ordering and execution to
``ProjectLockManager``, ``ScopeFenceStore``, ``ProjectConfigStore``, and ``VersionedCasCell``.
"""

from __future__ import annotations

import logging
import secrets
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final, Generic, Literal, TypeVar, get_args

from ..kernel import (
    ConflictError,
    ExpectedRevision,
    FailClosedError,
    Incarnation,
    Nonce,
    ProjectId,
    ReasonRef,
    Revision,
    TxId,
    ValidationError,
    VerifiedActor,
    format_utc_seconds,
    is_valid_utc_timestamp,
    require_strict_bool,
)
from ..storage import (
    CellReadEmpty,
    CellReadIndeterminate,
    CellReadPresent,
    CellSnapshot,
    DurableStore,
    IoBoundaryViolationError,
    LockOrderViolationError,
    Lost,
    MutationFence,
    ReadOnlyViolationError,
    Unknown,
    VersionedCasCell,
    WinnerProof,
    Won,
    canonical_json_bytes,
    fenced_mutations,
    sha256_bytes,
)
from .config import ProjectConfigStore
from .events import (
    NULL_PROJECTION_SINK,
    DomainEvent,
    ProjectionSink,
    ProjectReasonCode,
    project_reason,
    write_activity_hint_monotonic,
)
from .layout import ProjectLayout
from .locks import LockSpec, ProjectLockManager
from .scope_fence import ScopeFenceStore, ScopeTouch

_LOGGER = logging.getLogger(__name__)
_T = TypeVar("_T")
_TxOutcome = Literal["won", "lost", "unknown"]
_VALID_OUTCOMES: Final[frozenset[str]] = frozenset({"won", "lost", "unknown"})
_DOMAIN_EVENT_TYPES: Final[tuple[type[object], ...]] = get_args(DomainEvent)


def _require_type(name: str, value: object, expected: type[Any], *, optional: bool = False) -> None:
    if optional and value is None:
        return
    if type(value) is not expected:
        raise ValidationError(f"invalid_{name}", f"{name} must be {expected.__name__}, got {type(value).__name__}.")


def _validate_events(raw_events: object) -> tuple[DomainEvent, ...]:
    if isinstance(raw_events, (str, bytes, bytearray)) or not isinstance(raw_events, Sequence):
        raise ValidationError("invalid_domain_events", "events must be a sequence of DomainEvent instances.")
    events = tuple(raw_events)
    if any(type(event) not in _DOMAIN_EVENT_TYPES for event in events):
        raise ValidationError("invalid_domain_events", "All events entries must be DomainEvent instances.")
    return events


def _normalize_timestamp(value: datetime | str | None) -> str:
    if value is None:
        return format_utc_seconds(datetime.now(timezone.utc))
    if type(value) is datetime and value.tzinfo is timezone.utc:
        return format_utc_seconds(value)
    if type(value) is str and is_valid_utc_timestamp(value):
        return value
    raise ValidationError("invalid_updated_at", f"updated_at must be strict UTC datetime or str, got {value!r}.")


def _normalize_token(
    value: Nonce | Incarnation | str | None,
    wrapper: type[Nonce] | type[Incarnation],
    name: str,
    *,
    generate: bool = False,
) -> str | None:
    if value is None:
        return secrets.token_hex(16) if generate else None
    if type(value) is wrapper:
        return value.value
    if type(value) is str and value and "\x00" not in value:
        return value
    raise ValidationError(f"invalid_{name}", f"{name} must be a {wrapper.__name__}, non-empty str, or None.")


def _safe_tx_id(raw: str) -> TxId | None:
    try:
        return TxId(raw)
    except ValidationError:
        return None


def _touch_semantics(touch: ScopeTouch) -> tuple[Any, ...]:
    return (
        touch.entity_kind,
        touch.subject_kind,
        touch.subject_id,
        touch.min_source_rev,
        touch.expected_graph_rev,
        touch.op_kind,
        touch.permanent_delete,
        dict(touch.domain_meta_updates or {}),
    )


def _coalesce_scope_touches(touches: Sequence[ScopeTouch], tx_id: TxId) -> tuple[ScopeTouch, ...]:
    """Validate and coalesce duplicate ``(scope_key, tx_id)`` touches before acquiring any lock."""
    if isinstance(touches, (str, bytes, bytearray)) or not isinstance(touches, Sequence):
        raise ValidationError("invalid_scope_touches", "scope_touches must be a sequence of ScopeTouch.")
    seen: dict[object, ScopeTouch] = {}
    for touch in touches:
        _require_type("scope_touch", touch, ScopeTouch)
        existing = seen.get(touch.scope_key)
        if existing is None:
            seen[touch.scope_key] = touch
        elif _touch_semantics(existing) != _touch_semantics(touch):
            raise ConflictError(
                "scope_tx_intent_conflict",
                f"Conflicting duplicate ScopeTouch for ({touch.scope_key.value}, {tx_id.value}).",
            )
    return tuple(seen.values())


def _plan_lock_specs(
    lock_manager: ProjectLockManager,
    caller_specs: Sequence[LockSpec],
    touches: tuple[ScopeTouch, ...],
    *,
    include_project_config: bool,
) -> tuple[LockSpec, ...]:
    """Build one lock plan with ``SCHEMA(10, SH)``, optional ``PROJECT_CONFIG(69, SH)``, and ``80/81(EX)``."""
    if isinstance(caller_specs, (str, bytes, bytearray)) or not isinstance(caller_specs, Sequence):
        raise ValidationError("invalid_locks", "locks must be a sequence of LockSpec.")
    validated: list[LockSpec] = []
    for spec in caller_specs:
        _require_type("lock_spec", spec, LockSpec)
        validated.append(spec)

    by_path: dict[str, LockSpec] = {}
    for spec in validated:
        by_path.setdefault(spec.key.canonical_path, spec)

    planned: list[LockSpec] = []
    schema_key = lock_manager.schema_key()
    if schema_key.canonical_path not in by_path:
        planned.append(LockSpec(schema_key, mode="shared", create=False))
    planned.extend(validated)

    if include_project_config:
        config_key = lock_manager.project_config_key()
        if config_key.canonical_path not in by_path:
            config_spec = LockSpec(config_key, mode="shared", create=False)
            by_path[config_key.canonical_path] = config_spec
            planned.append(config_spec)

    for touch in touches:
        scope_lock_key = lock_manager.scope_key(touch.scope_key)
        existing = by_path.get(scope_lock_key.canonical_path)
        if existing is not None:
            if existing.mode != "exclusive":
                raise LockOrderViolationError(f"scope_fence_write_requires_exclusive: {scope_lock_key.canonical_path}")
            continue
        scope_spec = LockSpec(scope_lock_key, mode="exclusive")
        by_path[scope_lock_key.canonical_path] = scope_spec
        planned.append(scope_spec)

    return tuple(planned)


def _map_unknown_reason(unknown: Unknown) -> ReasonRef:
    reason_lower = unknown.reason.lower()
    if "durab" in reason_lower or "fsync" in reason_lower:
        return project_reason(ProjectReasonCode.DURABILITY_UNKNOWN)
    if unknown.stage == "verify_unknown" or "causal_verification" in reason_lower:
        return project_reason(ProjectReasonCode.CAUSAL_VERIFICATION_INDETERMINATE)
    return project_reason(ProjectReasonCode.TX_INDETERMINATE)


def _ensure_all_acquired(acquisitions: tuple[Any, ...]) -> None:
    failed = next((item for item in acquisitions if not item.acquired), None)
    if failed is None:
        return
    contended = failed.reason == "contended"
    code = "lock_contended" if contended else "lock_unavailable"
    reason = ProjectReasonCode.LOCK_CONTENDED if contended else ProjectReasonCode.TX_INDETERMINATE
    raise FailClosedError(code, f"Lock {failed.reason}: {failed.key.canonical_path}", reason=project_reason(reason))


def _read_verified_snapshot(
    cell: VersionedCasCell,
    proof: WinnerProof,
    payload: Mapping[str, Any],
) -> tuple[CellSnapshot | None, ReasonRef | None]:
    """Re-read the committed version and verify all ``WinnerProof`` and payload-digest fields."""
    try:
        committed_read = cell.read_version(proof.rev, ensure_durable=False)
    except Exception as exc:
        _LOGGER.warning("Post-Won snapshot re-read raised for rev=%d tx_id=%s: %s", proof.rev, proof.tx_id, exc)
        return None, project_reason(ProjectReasonCode.DURABILITY_UNKNOWN)
    if isinstance(committed_read, CellReadEmpty):
        _LOGGER.debug("Post-Won snapshot missing for rev=%d tx_id=%s.", proof.rev, proof.tx_id)
        return None, project_reason(ProjectReasonCode.TX_INDETERMINATE)
    if not isinstance(committed_read, CellReadPresent):
        reason = committed_read.reason if isinstance(committed_read, CellReadIndeterminate) else str(committed_read)
        _LOGGER.warning("Post-Won snapshot indeterminate for rev=%d tx_id=%s: %s", proof.rev, proof.tx_id, reason)
        return None, project_reason(ProjectReasonCode.DURABILITY_UNKNOWN)
    snapshot = committed_read.snapshot
    try:
        expected_digest = sha256_bytes(canonical_json_bytes(payload, record_type="cas_cell_payload"))
    except Exception as exc:
        _LOGGER.warning("Post-Won digest check failed for rev=%d tx_id=%s: %s", proof.rev, proof.tx_id, exc)
        return None, project_reason(ProjectReasonCode.INVARIANT_VIOLATION)
    if (
        snapshot.rev != proof.rev
        or snapshot.cell_incarnation != proof.cell_incarnation
        or snapshot.tx_id != proof.tx_id
        or snapshot.commit_nonce != proof.commit_nonce
        or snapshot.payload_sha256 != expected_digest
    ):
        _LOGGER.warning("Post-Won snapshot mismatch against WinnerProof for rev=%d tx_id=%s.", proof.rev, proof.tx_id)
        return None, project_reason(ProjectReasonCode.INVARIANT_VIOLATION)
    return snapshot, None


@dataclass(frozen=True, slots=True)
class TxCommitResult(Generic[_T]):
    """Immutable outcome returned by ``ProjectTx`` transactions."""

    outcome: _TxOutcome
    value: _T | None
    proof: WinnerProof | None = None
    winner_rev: Revision | None = None
    winner_tx_id: TxId | None = None
    unknown_reason: ReasonRef | None = None
    events: tuple[DomainEvent, ...] = ()
    snapshot_unavailable_reason: ReasonRef | None = None

    def __post_init__(self) -> None:
        if type(self.outcome) is not str or self.outcome not in _VALID_OUTCOMES:
            raise ValidationError("invalid_tx_outcome", f"Invalid outcome: {self.outcome!r}.")
        _require_type("proof", self.proof, WinnerProof, optional=True)
        _require_type("winner_rev", self.winner_rev, Revision, optional=True)
        _require_type("winner_tx_id", self.winner_tx_id, TxId, optional=True)
        _require_type("unknown_reason", self.unknown_reason, ReasonRef, optional=True)
        _require_type("snapshot_unavailable_reason", self.snapshot_unavailable_reason, ReasonRef, optional=True)
        object.__setattr__(self, "events", _validate_events(self.events))


class ProjectTx:
    """Unified ``.qexp`` transaction engine coordinating fences, locks, scopes, CAS, and sinks."""

    def __init__(
        self,
        layout: ProjectLayout | Path,
        *,
        project_id: ProjectId | str,
        storage: DurableStore,
        locks: ProjectLockManager | None = None,
        scope_fences: ScopeFenceStore | None = None,
        config_store: ProjectConfigStore | None = None,
        projection_sink: ProjectionSink = NULL_PROJECTION_SINK,
        require_class_a_for_multiwriter: bool = False,
    ) -> None:
        self._layout = layout if type(layout) is ProjectLayout else ProjectLayout(layout)
        self._project_id = project_id if type(project_id) is ProjectId else ProjectId(project_id)
        self._storage = storage
        self._locks = locks if locks is not None else ProjectLockManager(self._layout)
        self._scope_fences = (
            scope_fences
            if scope_fences is not None
            else ScopeFenceStore(self._layout, project_id=self._project_id, storage=self._storage, locks=self._locks)
        )
        self._config_store = (
            config_store
            if config_store is not None
            else ProjectConfigStore(self._layout, storage=self._storage, locks=self._locks)
        )
        self._projection_sink = projection_sink
        self._require_class_a_for_multiwriter = require_strict_bool(
            require_class_a_for_multiwriter, "require_class_a_for_multiwriter"
        )

    @property
    def layout(self) -> ProjectLayout:
        return self._layout

    @property
    def project_id(self) -> ProjectId:
        return self._project_id

    @property
    def locks(self) -> ProjectLockManager:
        return self._locks

    @property
    def scope_fences(self) -> ScopeFenceStore:
        return self._scope_fences

    @property
    def config_store(self) -> ProjectConfigStore:
        return self._config_store

    @property
    def projection_sink(self) -> ProjectionSink:
        return self._projection_sink

    @property
    def require_class_a_for_multiwriter(self) -> bool:
        return self._require_class_a_for_multiwriter

    def _prepare_common(
        self,
        *,
        locks: Sequence[LockSpec],
        scope_touches: Sequence[ScopeTouch],
        tx_id: TxId,
        actor: VerifiedActor | None,
        updated_at: datetime | str | None,
        mutation_fence: MutationFence | None,
        require_class_a: bool | None,
    ) -> tuple[tuple[ScopeTouch, ...], tuple[LockSpec, ...], str, bool]:
        self._locks.assert_stack_empty()
        _require_type("tx_id", tx_id, TxId)
        _require_type("actor", actor, VerifiedActor, optional=True)
        _require_type("mutation_fence", mutation_fence, MutationFence, optional=True)
        resolved_updated_at = _normalize_timestamp(updated_at)
        coalesced = _coalesce_scope_touches(scope_touches, tx_id)
        effective_class_a = (
            self._require_class_a_for_multiwriter
            if require_class_a is None
            else require_strict_bool(require_class_a, "require_class_a")
        )
        planned = _plan_lock_specs(self._locks, locks, coalesced, include_project_config=effective_class_a)
        return coalesced, planned, resolved_updated_at, effective_class_a

    def _enter_tx_locks(
        self,
        stack: ExitStack,
        planned: tuple[LockSpec, ...],
        *,
        mutation_fence: MutationFence | None,
        effective_class_a: bool,
    ) -> None:
        stack.enter_context(fenced_mutations(mutation_fence))
        if effective_class_a:
            self._config_store.require_multiwriter_qualified()
        acquisitions = stack.enter_context(self._locks.acquire_specs(planned))
        _ensure_all_acquired(acquisitions)
        if effective_class_a:
            self._config_store.require_multiwriter_qualified()

    def _mark_scope_fences(
        self, touches: tuple[ScopeTouch, ...], *, tx_id: TxId, updated_at: str, actor: VerifiedActor | None
    ) -> None:
        for touch in touches:
            self._scope_fences.mark_pending_pre_write(
                touch,
                tx_id=tx_id,
                updated_at=updated_at,
                actor=actor,
                bump_on_existing=True,
            )

    def dispatch_committed_events(
        self,
        events: Sequence[DomainEvent],
        *,
        tx_id: TxId,
        updated_at: datetime | str,
        emit_hint_on_empty: bool = False,
    ) -> None:
        """Invoke projection sink and advisory activity hint strictly outside all locks.

        Swallows and logs sink/hint failures so committed durable truth is never altered.
        """
        self._locks.assert_stack_empty()
        _require_type("tx_id", tx_id, TxId)
        event_tuple = _validate_events(events)
        resolved_updated_at = _normalize_timestamp(updated_at)
        if not event_tuple and not emit_hint_on_empty:
            return
        if event_tuple:
            try:
                self._projection_sink.on_committed_events(event_tuple)
            except (LockOrderViolationError, IoBoundaryViolationError, ReadOnlyViolationError):
                raise
            except Exception:
                _LOGGER.exception("ProjectionSink failed for tx_id=%s; committed truth preserved.", tx_id.value)
        try:
            write_activity_hint_monotonic(
                self._layout.shared_root,
                storage=self._storage,
                tx_id=tx_id,
                updated_at=resolved_updated_at,
                domain_events=event_tuple,
            )
        except (LockOrderViolationError, IoBoundaryViolationError, ReadOnlyViolationError):
            raise
        except Exception:
            _LOGGER.exception("Activity hint update failed for tx_id=%s; committed truth preserved.", tx_id.value)

    def _dispatch_post_commit(
        self,
        result: TxCommitResult[Any],
        *,
        tx_id: TxId,
        updated_at: str,
    ) -> None:
        if result.outcome != "won":
            return
        self.dispatch_committed_events(
            result.events,
            tx_id=tx_id,
            updated_at=updated_at,
            emit_hint_on_empty=True,
        )

    def _publish_cell(
        self,
        cell: VersionedCasCell,
        current_snapshot: CellSnapshot | None,
        current_rev: Revision,
        payload: Mapping[str, Any],
        events: tuple[DomainEvent, ...],
        *,
        tx_id: TxId,
        commit_nonce: str,
        expected_incarnation: str | None,
        causal_chain_verifier: Callable[[int, str, str], bool] | None,
    ) -> TxCommitResult[CellSnapshot]:
        target_rev = current_rev.value + 1
        verifier = (
            causal_chain_verifier
            if causal_chain_verifier is not None
            else (lambda head_rev, _tx, nonce: cell.verify_hash_chain_membership(head_rev, target_rev, nonce))
        )
        cas_outcome = cell.cas_publish(
            current_rev.value,
            payload,
            tx_id=tx_id.value,
            commit_nonce=commit_nonce,
            causal_chain_verifier=verifier,
            expected_incarnation=expected_incarnation,
            base_snapshot=current_snapshot,
        )
        if isinstance(cas_outcome, Won):
            committed_snapshot, unavailable_reason = _read_verified_snapshot(cell, cas_outcome.proof, payload)
            return TxCommitResult(
                outcome="won",
                value=committed_snapshot,
                proof=cas_outcome.proof,
                winner_rev=Revision(cas_outcome.proof.rev),
                winner_tx_id=tx_id,
                events=events,
                snapshot_unavailable_reason=unavailable_reason,
            )
        if isinstance(cas_outcome, Lost):
            return TxCommitResult(
                outcome="lost",
                value=None,
                winner_rev=Revision(cas_outcome.winner_rev),
                winner_tx_id=_safe_tx_id(cas_outcome.winner_tx_id),
            )
        return TxCommitResult(
            outcome="unknown",
            value=None,
            unknown_reason=_map_unknown_reason(cas_outcome),
        )

    def _execute_cell_body(
        self,
        cell: VersionedCasCell,
        expected_rev: ExpectedRevision,
        coalesced: tuple[ScopeTouch, ...],
        build_payload: Callable[[CellSnapshot | None], tuple[Mapping[str, Any], Sequence[DomainEvent]]],
        pre_commit_writes: Callable[[], None] | None,
        *,
        tx_id: TxId,
        resolved_updated_at: str,
        resolved_nonce: str,
        resolved_incarnation: str | None,
        causal_chain_verifier: Callable[[int, str, str], bool] | None,
        actor: VerifiedActor | None,
    ) -> TxCommitResult[CellSnapshot]:
        read_result = cell.read_latest(ensure_durable=True)
        if isinstance(read_result, CellReadIndeterminate):
            return TxCommitResult(
                outcome="unknown", value=None, unknown_reason=project_reason(ProjectReasonCode.DURABILITY_UNKNOWN)
            )
        current_snapshot = read_result.snapshot if isinstance(read_result, CellReadPresent) else None
        current_rev = Revision(0) if current_snapshot is None else Revision(current_snapshot.rev)
        if not expected_rev.matches(current_rev):
            winner_tx = _safe_tx_id(current_snapshot.tx_id) if current_snapshot is not None else None
            return TxCommitResult(outcome="lost", value=None, winner_rev=current_rev, winner_tx_id=winner_tx)
        payload, raw_events = build_payload(current_snapshot)
        if not isinstance(payload, Mapping):
            raise ValidationError("invalid_payload", "build_payload must return a Mapping payload.")
        events = _validate_events(raw_events)
        self._mark_scope_fences(coalesced, tx_id=tx_id, updated_at=resolved_updated_at, actor=actor)
        if pre_commit_writes is not None:
            pre_commit_writes()
        return self._publish_cell(
            cell,
            current_snapshot,
            current_rev,
            payload,
            events,
            tx_id=tx_id,
            commit_nonce=resolved_nonce,
            expected_incarnation=resolved_incarnation,
            causal_chain_verifier=causal_chain_verifier,
        )

    def run_cell_tx(
        self,
        *,
        locks: Sequence[LockSpec],
        scope_touches: Sequence[ScopeTouch],
        cell: VersionedCasCell,
        expected_rev: ExpectedRevision,
        tx_id: TxId,
        build_payload: Callable[[CellSnapshot | None], tuple[Mapping[str, Any], Sequence[DomainEvent]]],
        pre_commit_writes: Callable[[], None] | None = None,
        causal_chain_verifier: Callable[[int, str, str], bool] | None = None,
        expected_incarnation: Incarnation | str | None = None,
        commit_nonce: Nonce | str | None = None,
        actor: VerifiedActor | None = None,
        updated_at: datetime | str | None = None,
        mutation_fence: MutationFence | None = None,
        require_class_a: bool | None = None,
    ) -> TxCommitResult[CellSnapshot]:
        """Run a fenced, scope-prefenced single-``VersionedCasCell`` transaction."""
        _require_type("cell", cell, VersionedCasCell)
        _require_type("expected_rev", expected_rev, ExpectedRevision)
        if not callable(build_payload):
            raise ValidationError("invalid_build_payload", "build_payload must be callable.")
        if pre_commit_writes is not None and not callable(pre_commit_writes):
            raise ValidationError("invalid_pre_commit_writes", "pre_commit_writes must be callable or None.")
        if causal_chain_verifier is not None and not callable(causal_chain_verifier):
            raise ValidationError("invalid_causal_chain_verifier", "causal_chain_verifier must be callable or None.")
        resolved_nonce = _normalize_token(commit_nonce, Nonce, "commit_nonce", generate=True)
        assert resolved_nonce is not None
        resolved_incarnation = _normalize_token(expected_incarnation, Incarnation, "incarnation")
        coalesced, planned, resolved_updated_at, effective_class_a = self._prepare_common(
            locks=locks,
            scope_touches=scope_touches,
            tx_id=tx_id,
            actor=actor,
            updated_at=updated_at,
            mutation_fence=mutation_fence,
            require_class_a=require_class_a,
        )
        with ExitStack() as stack:
            self._enter_tx_locks(stack, planned, mutation_fence=mutation_fence, effective_class_a=effective_class_a)
            if cell.lock_key is not None:
                self._locks.assert_held(cell.lock_key, min_mode="exclusive")
            result = self._execute_cell_body(
                cell,
                expected_rev,
                coalesced,
                build_payload,
                pre_commit_writes,
                tx_id=tx_id,
                resolved_updated_at=resolved_updated_at,
                resolved_nonce=resolved_nonce,
                resolved_incarnation=resolved_incarnation,
                causal_chain_verifier=causal_chain_verifier,
                actor=actor,
            )
        self._locks.assert_stack_empty()
        self._dispatch_post_commit(result, tx_id=tx_id, updated_at=resolved_updated_at)
        return result

    def run_locked_tx(
        self,
        *,
        locks: Sequence[LockSpec],
        scope_touches: Sequence[ScopeTouch] = (),
        tx_id: TxId,
        action: Callable[[], tuple[_T, Sequence[DomainEvent]] | TxCommitResult[_T]],
        pre_mark_check: Callable[[], None] | None = None,
        actor: VerifiedActor | None = None,
        updated_at: datetime | str | None = None,
        mutation_fence: MutationFence | None = None,
        require_class_a: bool | None = None,
    ) -> TxCommitResult[_T]:
        """Run a multi-step shared transaction with the same fence, lock, scope, and post-commit contract."""
        if not callable(action):
            raise ValidationError("invalid_tx_action", "action must be callable.")
        if pre_mark_check is not None and not callable(pre_mark_check):
            raise ValidationError("invalid_pre_mark_check", "pre_mark_check must be callable or None.")
        coalesced, planned, resolved_updated_at, effective_class_a = self._prepare_common(
            locks=locks,
            scope_touches=scope_touches,
            tx_id=tx_id,
            actor=actor,
            updated_at=updated_at,
            mutation_fence=mutation_fence,
            require_class_a=require_class_a,
        )

        result: TxCommitResult[_T]
        with ExitStack() as stack:
            self._enter_tx_locks(stack, planned, mutation_fence=mutation_fence, effective_class_a=effective_class_a)
            if pre_mark_check is not None:
                pre_mark_check()
            self._mark_scope_fences(coalesced, tx_id=tx_id, updated_at=resolved_updated_at, actor=actor)
            action_outcome = action()
            if isinstance(action_outcome, TxCommitResult):
                result = action_outcome
            elif type(action_outcome) is tuple and len(action_outcome) == 2:
                value, raw_events = action_outcome
                result = TxCommitResult(
                    outcome="won",
                    value=value,
                    winner_tx_id=tx_id,
                    events=_validate_events(raw_events),
                )
            else:
                raise ValidationError(
                    "invalid_tx_action_result",
                    "action must return (value, events) or TxCommitResult.",
                )

        self._locks.assert_stack_empty()
        self._dispatch_post_commit(result, tx_id=tx_id, updated_at=resolved_updated_at)
        return result


__all__ = (
    "ProjectTx",
    "TxCommitResult",
)
