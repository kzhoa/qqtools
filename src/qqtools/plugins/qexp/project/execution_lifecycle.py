"""Shared execution lifecycle transitions for co-located Format-7 Task cells.

Owns ``SyncRunning``, ``CommitTerminationSignal``, ``CommitTerminal``,
``CommitHistoricalTerminal``, ``ExpirePrelaunchClaim``, ``Supersede``,
``retry_task``, ``cancel_task`` / ``cancel_task_in_tx``, and ``ack_release_due``.
Declares zero lock ranks and never imports ``execution_claim`` or ``cleanup``.
"""

from __future__ import annotations

import hashlib
import re
import secrets
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal, NoReturn

from .. import kernel, storage
from ._common import empty_mapping as _empty_mapping
from ._common import fail_closed as _fail
from ._common import freeze_json as _freeze_json
from ._common import normalize_utc as _normalize_utc
from ._common import require_type as _require_type
from ._common import thaw_json as _thaw_json_value
from .events import (
    NULL_PROJECTION_SINK,
    DomainEvent,
    ProjectionSink,
    ProjectReasonCode,
    TaskUpsertedEvent,
    project_reason,
)
from .format import FORMAT_VERSION
from .gather import GatherStore
from .group_cell import GroupCellStore
from .layout import (
    ATTEMPT_ARCHIVE_MAX_BYTES,
    CLAIM_ARCHIVE_MAX_BYTES,
    DECISION_COLD_MAX_BYTES,
    ProjectLayout,
    observation_shard_scope_key,
    ready_owner_scope_key,
)
from .lease import (
    LeasePolicyStore,
    archive_clock_observation,
    claim_holder_matches_actor,
    is_live_agent_actor,
    read_task_lease,
)
from .locks import LockSpec, ProjectLockManager
from .scope_fence import ScopeTouch
from .task_cell import (
    DetachedAttemptEntry,
    PageChainRoot,
    ReleaseDueRecord,
    TaskActiveClaim,
    TaskActor,
    TaskAggregate,
    TaskArchiveRef,
    TaskCellStore,
    TaskCurrentAttempt,
    TaskPublishResult,
    TxDecisionRecord,
    resolve_archive_terminal_phase,
)
from .tx import ProjectTx

TerminalTaskPhase = Literal["succeeded", "failed", "cancelled"]
SupersedeTargetPhase = Literal["queued", "cancelled"]
TerminationTarget = Literal["active", "detached"]

_TERMINAL_PHASES: Final[frozenset[str]] = frozenset({"succeeded", "failed", "cancelled"})
_RETRYABLE_PHASES: Final[frozenset[str]] = frozenset({"failed"})
_SUPERSEDE_TARGETS: Final[frozenset[str]] = frozenset({"queued", "cancelled"})
_SYNC_ALLOWED_ATTEMPT_PHASES: Final[frozenset[str]] = frozenset({"starting", "running"})
_POST_LAUNCH_ATTEMPT_PHASES: Final[frozenset[str]] = frozenset({"starting", "running"})

_TERMINAL_CAPABILITIES: Final[kernel.PrincipalCapabilities] = (
    kernel.PrincipalCapabilities.PUBLISH_EXECUTION_STATE | kernel.PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP
)
_EXPIRE_CAPABILITIES: Final[kernel.PrincipalCapabilities] = (
    kernel.PrincipalCapabilities.PUBLISH_EXECUTION_STATE | kernel.PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP
)
_CANCEL_IN_TX_CAPABILITIES: Final[kernel.PrincipalCapabilities] = (
    kernel.PrincipalCapabilities.MUTATE_QUEUE_CONTROL | kernel.PrincipalCapabilities.ADVANCE_OBLIGATION
)


def _require_any_capability(
    actor: kernel.VerifiedActor,
    allowed: kernel.PrincipalCapabilities,
    *,
    operation: str,
) -> None:
    if not (actor.capabilities & allowed):
        raise kernel.CapabilityDeniedError(
            principal=actor.principal,
            delegator=actor.delegator,
            required=allowed,
            granted=actor.capabilities,
            operation=operation,
        )


def _noop() -> None:
    return None


def _normalize_optional_utc(value: datetime | str | None, name: str) -> str | None:
    return None if value is None else _normalize_utc(value, name)


def _freeze_json_value(value: object, name: str) -> Any:
    return _freeze_json(value, name, sort_keys=False)


def _freeze_metadata(value: object, name: str = "metadata") -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or any(type(key) is not str for key in value):
        raise kernel.ValidationError(f"invalid_{name}", f"{name} must be a string-keyed Mapping.")
    frozen = _freeze_json_value(value, name)
    storage.canonical_json_bytes(_thaw_json_value(frozen), record_type=name)
    return frozen


def _generate_tx_id(prefix: str) -> kernel.TxId:
    return kernel.TxId(f"{prefix}_{secrets.token_hex(12)}")


def _tx_hash(tx_id: kernel.TxId) -> str:
    return hashlib.sha256(tx_id.value.encode("utf-8")).hexdigest()[:16]


def _canonical_input_digest(op_kind: str, payload: Mapping[str, Any]) -> kernel.Digest:
    return kernel.Digest(storage.canonical_json_digest({"op_kind": op_kind, "payload": _thaw_json_value(payload)}))


def _ready_owner(task: TaskAggregate) -> kernel.ScopeKey:
    return ready_owner_scope_key(task.placement, group_name=task.group_name)


def _scope_touches(
    task: TaskAggregate,
    *,
    min_source_rev: int,
    subject_kind: kernel.TxSubjectKind | None,
    op_kind: str,
    include_ready: bool,
    include_obs: bool = True,
) -> tuple[ScopeTouch, ...]:
    touches: list[ScopeTouch] = []
    if include_ready:
        touches.append(
            ScopeTouch(
                scope_key=_ready_owner(task),
                entity_kind="task",
                subject_id=task.task_id.value,
                min_source_rev=min_source_rev,
                op_kind=op_kind,
                subject_kind=subject_kind,
            )
        )
    if include_obs:
        touches.append(
            ScopeTouch(
                scope_key=observation_shard_scope_key(task.task_id),
                entity_kind="task",
                subject_id=task.task_id.value,
                min_source_rev=min_source_rev,
                op_kind=op_kind,
                subject_kind=subject_kind,
            )
        )
    return tuple(touches)


def _upserted_event(
    snapshot: TaskAggregate,
    *,
    task_rev: kernel.Revision,
    cell_incarnation: kernel.Incarnation | None,
    tx_id: kernel.TxId,
    entered_terminal: bool,
) -> TaskUpsertedEvent:
    owner = _ready_owner(snapshot)
    stamped = replace(snapshot, rev=task_rev, cell_incarnation=cell_incarnation)
    return TaskUpsertedEvent(
        task_id=snapshot.task_id,
        task_rev=task_rev,
        tx_id=tx_id,
        previous_ready_owner=owner,
        current_ready_owner=owner,
        entered_terminal=entered_terminal,
        snapshot=stamped,
    )


def _build_release_due(
    task: TaskAggregate,
    claim: TaskActiveClaim,
    *,
    reason: str,
    tx_id: kernel.TxId,
    source_rev: int,
    effect_id: str | None = None,
) -> ReleaseDueRecord:
    if effect_id is None:
        raw_key = f"{task.task_id.value}:{claim.attempt_id.value}:{claim.fencing_token.value}:{tx_id.value}:{reason}"
        resolved_effect_id = f"rel_{hashlib.sha256(raw_key.encode('utf-8')).hexdigest()[:16]}"
    else:
        resolved_effect_id = kernel.require_identifier(effect_id, "effect_id")
    payload_digest = kernel.Digest(
        storage.canonical_json_digest(
            {
                "effect_id": resolved_effect_id,
                "task_id": task.task_id.value,
                "acquisition_id": claim.acquisition_id.value,
                "machine_name": claim.machine_name.value,
                "attempt_id": claim.attempt_id.value,
                "fencing_token": claim.fencing_token.value,
                "reason": reason,
                "source_tx_id": tx_id.value,
                "source_rev": source_rev,
            }
        )
    )
    return ReleaseDueRecord(
        effect_id=resolved_effect_id,
        acquisition_id=claim.acquisition_id,
        machine_name=claim.machine_name,
        attempt_id=claim.attempt_id,
        fencing_token=claim.fencing_token,
        reason=reason,
        source_tx_id=tx_id,
        source_rev=source_rev,
        payload_digest=payload_digest,
    )


def _build_claim_archive_payload(
    task: TaskAggregate,
    claim: TaskActiveClaim,
    *,
    tx_id: kernel.TxId,
    archived_at: str,
    reason: str,
    launch_consumed: bool | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_format": FORMAT_VERSION,
        "kind": "claim_archive",
        "task_id": task.task_id.value,
        "attempt_id": claim.attempt_id.value,
        "fencing_token": claim.fencing_token.value,
        "machine_name": claim.machine_name.value,
        "acquisition_id": claim.acquisition_id.value,
        "tx_id": tx_id.value,
        "archived_at": archived_at,
        "reason": reason,
        "claim": claim.to_dict(),
    }
    if launch_consumed is not None:
        payload["launch_consumed"] = launch_consumed
        payload["launch_was_unconsumed"] = not launch_consumed
    if extra:
        payload["extra"] = _thaw_json_value(extra)
    storage.canonical_json_bytes(payload, max_bytes=CLAIM_ARCHIVE_MAX_BYTES, record_type="claim_archive")
    return payload


def _build_attempt_archive_payload(
    task: TaskAggregate,
    *,
    attempt_id: kernel.AttemptId,
    attempt_number: int,
    phase: str,
    tx_id: kernel.TxId,
    archived_at: str,
    final: bool,
    claim: TaskActiveClaim | None = None,
    attempt: TaskCurrentAttempt | None = None,
    detached: DetachedAttemptEntry | None = None,
    reason: str | None = None,
    exit_code: int | None = None,
    signal: int | None = None,
    termination_result: str | None = None,
    process_identity: kernel.ProcessIdentity | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    resolved_pid = (
        process_identity if process_identity is not None else (None if attempt is None else attempt.process_identity)
    )
    payload: dict[str, Any] = {
        "schema_format": FORMAT_VERSION,
        "kind": "attempt_archive",
        "final": final,
        "task_id": task.task_id.value,
        "attempt_id": attempt_id.value,
        "attempt_number": attempt_number,
        "phase": phase,
        "tx_id": tx_id.value,
        "archived_at": archived_at,
        "machine_name": claim.machine_name.value
        if claim is not None
        else (None if detached is None else detached.machine_name.value),
        "acquisition_id": claim.acquisition_id.value
        if claim is not None
        else (None if detached is None else detached.acquisition_id.value),
        "fencing_token": claim.fencing_token.value
        if claim is not None
        else (None if detached is None else detached.fencing_token.value),
        "launch_id": (None if attempt is None or attempt.launch_id is None else attempt.launch_id.value)
        if detached is None
        else (None if detached.launch_id is None else detached.launch_id.value),
        "launch_consumed": None if attempt is None else attempt.launch_consumed,
        "launch_was_unconsumed": None if attempt is None else (not attempt.launch_consumed),
        "process_identity": None if resolved_pid is None else resolved_pid.to_mapping(),
        "timestamps": dict(attempt.timestamps) if attempt is not None else {},
        "assigned_gpus": list(claim.assigned_gpus) if claim is not None else [],
        "assigned_cpus": claim.assigned_cpus if claim is not None else 0,
        "reason": reason,
        "exit_code": exit_code,
        "signal": signal,
        "termination_result": termination_result,
        "metadata": _thaw_json_value(metadata) if metadata else {},
    }
    storage.canonical_json_bytes(payload, max_bytes=ATTEMPT_ARCHIVE_MAX_BYTES, record_type="attempt_archive")
    return payload


def _validate_terminal_fields(
    task_id: kernel.TaskId,
    attempt_id: kernel.AttemptId,
    fencing_token: kernel.FencingToken,
    terminal_phase: str,
    exit_code: int | None,
    signal: int | None,
    termination_result: str | None,
    reason: str | None,
    process_identity: kernel.ProcessIdentity | None,
    tx_id: kernel.TxId | None,
    expected_rev: kernel.ExpectedRevision | None,
    completed_at: datetime | str | None,
) -> str | None:
    _require_type("task_id", task_id, kernel.TaskId)
    _require_type("attempt_id", attempt_id, kernel.AttemptId)
    _require_type("fencing_token", fencing_token, kernel.FencingToken)
    if attempt_id.task_id != task_id:
        raise kernel.ValidationError("attempt_task_mismatch", "attempt_id does not belong to task_id.")
    if type(terminal_phase) is not str or terminal_phase not in _TERMINAL_PHASES:
        raise kernel.ValidationError("invalid_terminal_phase", f"Invalid terminal phase: {terminal_phase!r}.")
    if exit_code is not None:
        kernel.require_strict_int(exit_code, "exit_code")
    if signal is not None:
        kernel.require_strict_int(signal, "signal")
    if termination_result is not None:
        kernel.require_bounded_utf8(termination_result, "termination_result", max_bytes=128)
    if reason is not None:
        kernel.require_bounded_utf8(reason, "reason", max_bytes=256)
    _require_type("process_identity", process_identity, kernel.ProcessIdentity, optional=True)
    _require_type("tx_id", tx_id, kernel.TxId, optional=True)
    _require_type("expected_rev", expected_rev, kernel.ExpectedRevision, optional=True)
    return _normalize_optional_utc(completed_at, "completed_at")


def _process_identity_matches_claimant(
    identity: kernel.ProcessIdentity,
    claimant: kernel.LaunchClaimant,
) -> bool:
    return (
        identity.host_id == claimant.host_id
        and identity.boot_id == claimant.boot_id
        and identity.pid_ns == claimant.pid_ns
        and identity.wrapper_pid == claimant.wrapper_pid
        and identity.wrapper_start_ticks == claimant.wrapper_start_ticks
    )


def _normalize_expected_rev(expected_rev: kernel.ExpectedRevision | int | None) -> kernel.ExpectedRevision | None:
    if expected_rev is None:
        return None
    if type(expected_rev) is kernel.ExpectedRevision:
        return expected_rev
    return kernel.ExpectedRevision(
        kernel.Revision(kernel.require_strict_int(expected_rev, "expected_rev", min_value=0))
    )


def _check_expected_rev_and_phase(
    task_id: kernel.TaskId,
    agg: TaskAggregate,
    expected_rev: kernel.ExpectedRevision | None,
    expected_phase: str | None,
    *,
    under_lock: bool = False,
) -> None:
    if expected_rev is not None and agg.rev != expected_rev.value:
        msg = (
            f"Task {task_id.value!r} revision drifted under lock."
            if under_lock
            else f"Task {task_id.value!r} revision drifted (expected={expected_rev.value.value}, actual={agg.rev.value if agg.rev else None})."
        )
        raise kernel.ConflictError("concurrent_state_drift", msg)
    if expected_phase is not None and agg.phase != expected_phase:
        msg = (
            f"Task {task_id.value!r} phase drifted under lock."
            if under_lock
            else f"Task {task_id.value!r} phase drifted (expected={expected_phase!r}, actual={agg.phase!r})."
        )
        raise kernel.ConflictError("concurrent_state_drift", msg)


def _unwrap_task_publish(res: TaskPublishResult, task_id: kernel.TaskId, op_name: str) -> TaskAggregate:
    if res.outcome in {"won", "replayed"} and res.task is not None:
        return res.task
    if res.outcome == "lost":
        raise kernel.ConflictError(
            f"{op_name}_cas_lost", f"{op_name.capitalize()} CAS lost for task {task_id.value!r}."
        )
    _fail(
        f"{op_name}_indeterminate",
        f"{op_name.capitalize()} outcome indeterminate for task {task_id.value!r}.",
        ProjectReasonCode.TX_INDETERMINATE,
    )


def _is_matching_ack_decision(record: TxDecisionRecord, effect_id: str) -> bool:
    return (
        record.outcome == "committed"
        and record.op_kind == "ack_release_due"
        and record.summary.get("effect_id") == effect_id
    )


class _NoopTaskHit(Exception):
    def __init__(self, task: TaskAggregate) -> None:
        super().__init__("no-op task transition")
        self.task = task


class _AckAbsentHit(Exception):
    def __init__(self, task: TaskAggregate, prior_ack: TxDecisionRecord | None) -> None:
        super().__init__("release_due absent")
        self.task = task
        self.prior_ack = prior_ack


# ---------------------------------------------------------------------------
# Public request and outcome records
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SyncRunningRequest:
    """Request to mark a consumed launch attempt as ``running`` with process identity."""

    task_id: kernel.TaskId
    attempt_id: kernel.AttemptId
    fencing_token: kernel.FencingToken
    process_identity: kernel.ProcessIdentity
    launch_claimant: kernel.LaunchClaimant | None = None
    tx_id: kernel.TxId | None = None
    expected_rev: kernel.ExpectedRevision | None = None
    running_at: datetime | str | None = None
    metadata: Mapping[str, Any] = field(default_factory=_empty_mapping)

    def __post_init__(self) -> None:
        _require_type("task_id", self.task_id, kernel.TaskId)
        _require_type("attempt_id", self.attempt_id, kernel.AttemptId)
        _require_type("fencing_token", self.fencing_token, kernel.FencingToken)
        _require_type("process_identity", self.process_identity, kernel.ProcessIdentity)
        _require_type("launch_claimant", self.launch_claimant, kernel.LaunchClaimant, optional=True)
        _require_type("tx_id", self.tx_id, kernel.TxId, optional=True)
        _require_type("expected_rev", self.expected_rev, kernel.ExpectedRevision, optional=True)
        if self.attempt_id.task_id != self.task_id:
            raise kernel.ValidationError("attempt_task_mismatch", "attempt_id does not belong to task_id.")
        object.__setattr__(self, "running_at", _normalize_optional_utc(self.running_at, "running_at"))
        object.__setattr__(self, "metadata", _freeze_metadata(self.metadata))


@dataclass(frozen=True, slots=True)
class SyncRunningOutcome:
    """Result of ``ExecutionLifecycleService.sync_running_attempt``."""

    status: Literal["committed", "replayed", "lost", "unknown"]
    task: TaskAggregate | None = None
    decision: TxDecisionRecord | None = None
    winner_rev: kernel.Revision | None = None
    winner_tx_id: kernel.TxId | None = None
    reason: kernel.ReasonRef | None = None


@dataclass(frozen=True, slots=True)
class CommitTerminationRequest:
    """Request to durably record termination-signal evidence on an active or detached attempt."""

    task_id: kernel.TaskId
    attempt_id: kernel.AttemptId
    fencing_token: kernel.FencingToken
    decision_id: str
    signal_digest: kernel.Digest
    process_identity: kernel.ProcessIdentity
    tx_id: kernel.TxId | None = None
    expected_rev: kernel.ExpectedRevision | None = None
    recorded_at: datetime | str | None = None
    signal: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=_empty_mapping)

    def __post_init__(self) -> None:
        _require_type("task_id", self.task_id, kernel.TaskId)
        _require_type("attempt_id", self.attempt_id, kernel.AttemptId)
        _require_type("fencing_token", self.fencing_token, kernel.FencingToken)
        kernel.require_identifier(self.decision_id, "decision_id")
        _require_type("signal_digest", self.signal_digest, kernel.Digest)
        _require_type("process_identity", self.process_identity, kernel.ProcessIdentity)
        _require_type("tx_id", self.tx_id, kernel.TxId, optional=True)
        _require_type("expected_rev", self.expected_rev, kernel.ExpectedRevision, optional=True)
        if self.attempt_id.task_id != self.task_id:
            raise kernel.ValidationError("attempt_task_mismatch", "attempt_id does not belong to task_id.")
        if self.signal is not None:
            kernel.require_strict_int(self.signal, "signal")
        object.__setattr__(self, "recorded_at", _normalize_optional_utc(self.recorded_at, "recorded_at"))
        object.__setattr__(self, "metadata", _freeze_metadata(self.metadata))


@dataclass(frozen=True, slots=True)
class CommitTerminationOutcome:
    """Result of ``ExecutionLifecycleService.commit_termination_signal``."""

    status: Literal["committed", "replayed", "lost", "unknown"]
    target: TerminationTarget | None = None
    task: TaskAggregate | None = None
    decision: TxDecisionRecord | None = None
    winner_rev: kernel.Revision | None = None
    winner_tx_id: kernel.TxId | None = None
    reason: kernel.ReasonRef | None = None


@dataclass(frozen=True, slots=True)
class CommitTerminalRequest:
    """Request to commit a terminal outcome for the currently active attempt."""

    task_id: kernel.TaskId
    attempt_id: kernel.AttemptId
    fencing_token: kernel.FencingToken
    terminal_phase: TerminalTaskPhase
    tx_id: kernel.TxId | None = None
    expected_rev: kernel.ExpectedRevision | None = None
    completed_at: datetime | str | None = None
    exit_code: int | None = None
    signal: int | None = None
    termination_result: str | None = None
    reason: str | None = None
    process_identity: kernel.ProcessIdentity | None = None
    metadata: Mapping[str, Any] = field(default_factory=_empty_mapping)

    def __post_init__(self) -> None:
        normalized = _validate_terminal_fields(
            self.task_id,
            self.attempt_id,
            self.fencing_token,
            self.terminal_phase,
            self.exit_code,
            self.signal,
            self.termination_result,
            self.reason,
            self.process_identity,
            self.tx_id,
            self.expected_rev,
            self.completed_at,
        )
        object.__setattr__(self, "completed_at", normalized)
        object.__setattr__(self, "metadata", _freeze_metadata(self.metadata))


@dataclass(frozen=True, slots=True)
class CommitHistoricalTerminalRequest:
    """Request to settle a superseded live attempt stored in ``detached_live_attempts``."""

    task_id: kernel.TaskId
    attempt_id: kernel.AttemptId
    fencing_token: kernel.FencingToken
    terminal_phase: TerminalTaskPhase
    tx_id: kernel.TxId | None = None
    expected_rev: kernel.ExpectedRevision | None = None
    completed_at: datetime | str | None = None
    exit_code: int | None = None
    signal: int | None = None
    termination_result: str | None = None
    reason: str | None = None
    process_identity: kernel.ProcessIdentity | None = None
    metadata: Mapping[str, Any] = field(default_factory=_empty_mapping)

    def __post_init__(self) -> None:
        normalized = _validate_terminal_fields(
            self.task_id,
            self.attempt_id,
            self.fencing_token,
            self.terminal_phase,
            self.exit_code,
            self.signal,
            self.termination_result,
            self.reason,
            self.process_identity,
            self.tx_id,
            self.expected_rev,
            self.completed_at,
        )
        object.__setattr__(self, "completed_at", normalized)
        object.__setattr__(self, "metadata", _freeze_metadata(self.metadata))


@dataclass(frozen=True, slots=True)
class CommitTerminalOutcome:
    """Result of ``commit_terminal`` or ``commit_historical_terminal``."""

    status: Literal["committed", "replayed", "lost", "unknown"]
    task: TaskAggregate | None = None
    decision: TxDecisionRecord | None = None
    archive_ref: TaskArchiveRef | None = None
    final_archive_ref: str | None = None
    winner_rev: kernel.Revision | None = None
    winner_tx_id: kernel.TxId | None = None
    reason: kernel.ReasonRef | None = None


@dataclass(frozen=True, slots=True)
class ExpirePrelaunchRequest:
    """Request to reclaim an expired pre-launch ``bounded_lease`` claim."""

    task_id: kernel.TaskId
    attempt_id: kernel.AttemptId
    fencing_token: kernel.FencingToken
    tx_id: kernel.TxId | None = None
    expected_rev: kernel.ExpectedRevision | None = None
    expired_at: datetime | str | None = None
    now_monotonic: float | None = None
    reason: str = "lease_expired_before_launch"
    effect_id: str | None = None

    def __post_init__(self) -> None:
        _require_type("task_id", self.task_id, kernel.TaskId)
        _require_type("attempt_id", self.attempt_id, kernel.AttemptId)
        _require_type("fencing_token", self.fencing_token, kernel.FencingToken)
        _require_type("tx_id", self.tx_id, kernel.TxId, optional=True)
        _require_type("expected_rev", self.expected_rev, kernel.ExpectedRevision, optional=True)
        if self.attempt_id.task_id != self.task_id:
            raise kernel.ValidationError("attempt_task_mismatch", "attempt_id does not belong to task_id.")
        object.__setattr__(self, "expired_at", _normalize_optional_utc(self.expired_at, "expired_at"))
        if self.now_monotonic is not None:
            mono = kernel.require_finite_float(self.now_monotonic, "now_monotonic", min_value=0.0)
            object.__setattr__(self, "now_monotonic", mono)
        kernel.require_bounded_utf8(self.reason, "reason", max_bytes=256)
        if self.effect_id is not None:
            kernel.require_identifier(self.effect_id, "effect_id")


@dataclass(frozen=True, slots=True)
class ExpireClaimOutcome:
    """Result of ``ExecutionLifecycleService.expire_prelaunch_claim``."""

    status: Literal["expired", "replayed", "lost", "unknown"]
    task: TaskAggregate | None = None
    decision: TxDecisionRecord | None = None
    release_due: ReleaseDueRecord | None = None
    clock_observation_path: str | None = None
    winner_rev: kernel.Revision | None = None
    winner_tx_id: kernel.TxId | None = None
    reason: kernel.ReasonRef | None = None


@dataclass(frozen=True, slots=True)
class SupersedeRequest:
    """Request to explicitly supersede a holder-bound ``starting``/``running`` attempt."""

    task_id: kernel.TaskId
    expected_attempt_id: kernel.AttemptId
    expected_fencing_token: kernel.FencingToken
    tx_id: kernel.TxId | None = None
    expected_rev: kernel.ExpectedRevision | None = None
    target_phase: SupersedeTargetPhase = "queued"
    new_queue_rank: int | None = None
    reason: str = "explicit_supersede"
    updated_at: datetime | str | None = None
    effect_id: str | None = None

    def __post_init__(self) -> None:
        _require_type("task_id", self.task_id, kernel.TaskId)
        _require_type("expected_attempt_id", self.expected_attempt_id, kernel.AttemptId)
        _require_type("expected_fencing_token", self.expected_fencing_token, kernel.FencingToken)
        _require_type("tx_id", self.tx_id, kernel.TxId, optional=True)
        _require_type("expected_rev", self.expected_rev, kernel.ExpectedRevision, optional=True)
        if self.expected_attempt_id.task_id != self.task_id:
            raise kernel.ValidationError("attempt_task_mismatch", "expected_attempt_id does not belong to task_id.")
        if type(self.target_phase) is not str or self.target_phase not in _SUPERSEDE_TARGETS:
            raise kernel.ValidationError("invalid_target_phase", f"Invalid target_phase: {self.target_phase!r}.")
        if self.new_queue_rank is not None:
            kernel.require_strict_int(self.new_queue_rank, "new_queue_rank")
        kernel.require_bounded_utf8(self.reason, "reason", max_bytes=256)
        object.__setattr__(self, "updated_at", _normalize_optional_utc(self.updated_at, "updated_at"))
        if self.effect_id is not None:
            kernel.require_identifier(self.effect_id, "effect_id")


@dataclass(frozen=True, slots=True)
class SupersedeOutcome:
    """Result of ``ExecutionLifecycleService.supersede_active_attempt``."""

    status: Literal["superseded", "replayed", "lost", "unknown"]
    launch_was_unconsumed: bool | None = None
    task: TaskAggregate | None = None
    decision: TxDecisionRecord | None = None
    release_due: ReleaseDueRecord | None = None
    detached_entry: DetachedAttemptEntry | None = None
    winner_rev: kernel.Revision | None = None
    winner_tx_id: kernel.TxId | None = None
    reason: kernel.ReasonRef | None = None


@dataclass(frozen=True, slots=True)
class AckReleaseOutcome:
    """Result of ``ExecutionLifecycleService.ack_release_due``."""

    status: Literal["acked", "already_acked", "not_found", "lost", "unknown"]
    task_id: kernel.TaskId
    effect_id: str
    task: TaskAggregate | None = None
    decision: TxDecisionRecord | None = None
    winner_rev: kernel.Revision | None = None
    winner_tx_id: kernel.TxId | None = None
    reason: kernel.ReasonRef | None = None


# ---------------------------------------------------------------------------
# Service implementation
# ---------------------------------------------------------------------------


class ExecutionLifecycleService:
    """Shared execution lifecycle transitions on co-located Format-7 Task cells."""

    def __init__(
        self,
        layout: ProjectLayout | Path,
        *,
        project_id: kernel.ProjectId | str,
        storage: storage.DurableStore,
        locks: ProjectLockManager | None = None,
        task_store: TaskCellStore | None = None,
        lease_policy_store: LeasePolicyStore | None = None,
        project_tx: ProjectTx | None = None,
        projection_sink: ProjectionSink = NULL_PROJECTION_SINK,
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
        self._lease_policy_store = (
            lease_policy_store
            if lease_policy_store is not None
            else LeasePolicyStore(self._layout, storage=self._storage, locks=self._locks)
        )
        self._tx = (
            project_tx
            if project_tx is not None
            else ProjectTx(
                self._layout,
                project_id=self._project_id,
                storage=self._storage,
                locks=self._locks,
                projection_sink=projection_sink,
                require_class_a_for_multiwriter=require_class_a_for_multiwriter,
            )
        )

    def _require_task_head(
        self,
        task_id: kernel.TaskId,
        *,
        expected_rev: kernel.ExpectedRevision | None,
    ) -> tuple[TaskAggregate, kernel.ExpectedRevision]:
        if self._tasks.has_tombstone(task_id):
            _fail("task_cleaned", f"Task {task_id.value!r} has been cleaned.", ProjectReasonCode.TASK_CLEANED)
        head = self._tasks.read_task(task_id, ensure_durable=True)
        if head is None or head.rev is None:
            _fail("task_not_found", f"Task {task_id.value!r} not found.", ProjectReasonCode.TASK_NOT_FOUND)
        return head, expected_rev if expected_rev is not None else kernel.ExpectedRevision(head.rev)

    def _require_current(self, current: TaskAggregate | None, task_id: kernel.TaskId) -> tuple[TaskAggregate, int]:
        if self._tasks.has_tombstone(task_id):
            _fail("task_cleaned", f"Task {task_id.value!r} has been cleaned.", ProjectReasonCode.TASK_CLEANED)
        if current is None or current.rev is None:
            _fail("task_not_found", f"Task {task_id.value!r} not found.", ProjectReasonCode.TASK_NOT_FOUND)
        return current, current.rev.value + 1

    def _publish(
        self,
        task_id: kernel.TaskId,
        *,
        expected_rev: kernel.ExpectedRevision,
        tx_id: kernel.TxId,
        commit_nonce: str,
        subject_kind: kernel.TxSubjectKind,
        input_digest: kernel.Digest,
        scope_touches: Sequence[ScopeTouch],
        build_update: Callable[[TaskAggregate | None], tuple[TaskAggregate, Callable[[], None], Sequence[DomainEvent]]],
        actor: kernel.VerifiedActor,
        updated_at: str,
        fence: storage.MutationFence | None,
        extra_locks: Sequence[LockSpec] = (),
    ) -> TaskPublishResult:
        return self._tasks.publish_task_via_tx(
            self._tx,
            task_id,
            expected_rev=expected_rev,
            tx_id=tx_id,
            build_update=build_update,
            scope_touches=scope_touches,
            extra_locks=extra_locks,
            actor=actor,
            updated_at=updated_at,
            commit_nonce=commit_nonce,
            mutation_fence=fence,
            expected_subject_kind=subject_kind,
            expected_input_digest=input_digest,
        )

    def _replay_archive_ref(self, decision: TxDecisionRecord | None) -> TaskArchiveRef | None:
        if decision is None:
            return None
        summary = decision.summary
        attempt_ref = summary.get("archive_attempt_ref")
        claim_ref = summary.get("archive_claim_ref")
        digest = summary.get("archive_digest")
        if type(attempt_ref) is str and type(claim_ref) is str and type(digest) is str:
            return TaskArchiveRef(attempt_ref=attempt_ref, claim_ref=claim_ref, digest=kernel.Digest(digest))
        return None

    def _make_archive_pre_commit(
        self,
        task_id: kernel.TaskId,
        claim: TaskActiveClaim,
        tx_id: kernel.TxId,
        attempt_payload: Mapping[str, Any],
        claim_payload: Mapping[str, Any],
        overflow_pre_commit: Callable[[], None],
        *,
        fence: storage.MutationFence | None,
        before_archive: Callable[[], None] | None = None,
    ) -> Callable[[], None]:
        def _pre_commit() -> None:
            if before_archive is not None:
                before_archive()
            self._tasks.write_archive_pair(
                task_id,
                claim.attempt_number,
                claim.fencing_token,
                tx_id,
                attempt_payload,
                claim_payload,
                mutation_fence=fence,
            )
            overflow_pre_commit()

        return _pre_commit

    def _find_prior_ack_decision(self, head: TaskAggregate, effect_id: str) -> TxDecisionRecord | None:
        """Scan hot and cold-indexed durable ``tx_decisions`` for a committed ACK of ``effect_id``."""
        for rec in head.tx_decisions.hot.values():
            if _is_matching_ack_decision(rec, effect_id):
                return rec
        root = head.tx_decisions.cold_index_root
        if head.tx_decisions.cold_count == 0 or root is None:
            return None
        if head.cell_incarnation is None or head.rev is None:
            _fail(
                "tx_decision_index_unavailable",
                "Task head missing cell_incarnation/rev while cold decisions exist.",
                ProjectReasonCode.DURABILITY_UNKNOWN,
            )
        entries = self._tasks.collect_verified_cold_index_entries(head.task_id, root, ensure_durable=True)
        for entry_tx, entry_sha in entries:
            try:
                record = self._tasks.read_verified_cold_decision(
                    head, entry_tx, expected_sha256=entry_sha, ensure_durable=True
                )
            except (storage.IoBoundaryViolationError, storage.ReadOnlyViolationError, kernel.FailClosedError):
                raise
            except (storage.StorageError, OSError, kernel.ValidationError, ValueError, TypeError) as exc:
                raise kernel.FailClosedError(
                    "tx_decision_index_unavailable",
                    f"Unavailable or corrupt cold decision {entry_tx.value!r}: {exc}",
                    reason=project_reason(ProjectReasonCode.DURABILITY_UNKNOWN),
                ) from exc
            if _is_matching_ack_decision(record, effect_id):
                return record
        return None

    def sync_running_attempt(
        self,
        req: SyncRunningRequest,
        *,
        actor: kernel.VerifiedActor,
        fence: storage.MutationFence | None = None,
    ) -> SyncRunningOutcome:
        """Transition a launch-consumed active attempt to ``running`` with process identity."""
        _require_type("req", req, SyncRunningRequest)
        _require_type("actor", actor, kernel.VerifiedActor)
        _require_type("fence", fence, storage.MutationFence, optional=True)
        actor.require(kernel.PrincipalCapabilities.PUBLISH_EXECUTION_STATE, operation="sync_running_attempt")

        tx_id = req.tx_id if req.tx_id is not None else _generate_tx_id("sync_running")
        commit_nonce = secrets.token_hex(16)
        now_str = _normalize_utc(req.running_at, "running_at")
        input_digest = _canonical_input_digest(
            "sync_running",
            {
                "task_id": req.task_id.value,
                "attempt_id": req.attempt_id.value,
                "fencing_token": req.fencing_token.value,
                "process_identity": req.process_identity.to_mapping(),
                "launch_claimant": None if req.launch_claimant is None else req.launch_claimant.to_mapping(),
                "running_at": req.running_at,
                "metadata": req.metadata,
            },
        )
        head, expected_rev = self._require_task_head(req.task_id, expected_rev=req.expected_rev)
        touches = _scope_touches(
            head,
            min_source_rev=head.rev.value + 1,  # type: ignore[union-attr]
            subject_kind=kernel.TxSubjectKind.TERMINAL_ATTEMPT,
            op_kind="sync_running",
            include_ready=(head.phase == "queued"),
        )

        def _build(current: TaskAggregate | None) -> tuple[TaskAggregate, Callable[[], None], Sequence[DomainEvent]]:
            agg, target_rev = self._require_current(current, req.task_id)
            claim = agg.active_claim
            attempt = agg.current_attempt
            if claim is None or attempt is None:
                raise kernel.ConflictError("no_active_attempt", f"Task {req.task_id.value!r} has no active attempt.")
            if claim.attempt_id != req.attempt_id or attempt.attempt_id != req.attempt_id:
                raise kernel.ConflictError("attempt_id_mismatch", "Active attempt_id does not match request.")
            if claim.fencing_token != req.fencing_token:
                raise kernel.ConflictError("fencing_token_mismatch", "Active fencing_token does not match request.")
            if is_live_agent_actor(actor) and not claim_holder_matches_actor(claim, actor):
                raise kernel.ConflictError(
                    "claim_holder_mismatch",
                    "LIVE_AGENT actor does not match active claim holder.",
                )
            if not attempt.launch_consumed:
                raise kernel.ConflictError("launch_not_consumed", "Cannot sync running before launch is consumed.")
            if attempt.launch_claimant is None:
                raise kernel.ConflictError(
                    "missing_launch_claimant", "Active attempt has no winning launch_claimant recorded."
                )
            if attempt.phase not in _SYNC_ALLOWED_ATTEMPT_PHASES:
                raise kernel.ConflictError(
                    "invalid_attempt_phase", f"Cannot sync running from phase {attempt.phase!r}."
                )
            if claim.authority_mode is not kernel.AuthorityMode.HOLDER_BOUND:
                raise kernel.ConflictError("claim_not_holder_bound", "Running attempt requires holder_bound claim.")
            if req.launch_claimant is not None and attempt.launch_claimant != req.launch_claimant:
                raise kernel.ConflictError("launch_claimant_mismatch", "launch_claimant does not match active attempt.")
            if not _process_identity_matches_claimant(req.process_identity, attempt.launch_claimant):
                raise kernel.ConflictError(
                    "process_identity_claimant_mismatch",
                    "process_identity does not match winning launch_claimant.",
                )
            if attempt.process_identity is not None and not attempt.process_identity.matches(req.process_identity):
                raise kernel.ConflictError(
                    "process_identity_mismatch", "process_identity does not match active attempt."
                )

            timestamps = dict(attempt.timestamps)
            timestamps.setdefault("running_at", now_str)
            new_attempt = replace(
                attempt, phase="running", process_identity=req.process_identity, timestamps=timestamps
            )
            phase_changed_at = agg.phase_changed_at if agg.phase == "running" else now_str
            decision = TxDecisionRecord(
                tx_id=tx_id,
                subject_kind=kernel.TxSubjectKind.TERMINAL_ATTEMPT,
                op_kind="sync_running",
                outcome="committed",
                commit_nonce=commit_nonce,
                input_digest=input_digest,
                rev=target_rev,
                summary={
                    "attempt_id": req.attempt_id.value,
                    "fencing_token": req.fencing_token.value,
                    "process_group_id": req.process_identity.process_group_id,
                },
            )
            next_agg, pre_commit = self._tasks.prepare_overflows(
                agg,
                tx_id=tx_id,
                add_decisions=(decision,),
                updated_at=now_str,
                phase="running",
                phase_changed_at=phase_changed_at,
                current_attempt=new_attempt,
                actor=TaskActor.from_verified(actor),
            )
            event = _upserted_event(
                next_agg,
                task_rev=kernel.Revision(target_rev),
                cell_incarnation=agg.cell_incarnation,
                tx_id=tx_id,
                entered_terminal=False,
            )
            return next_agg, pre_commit, (event,)

        res = self._publish(
            req.task_id,
            expected_rev=expected_rev,
            tx_id=tx_id,
            commit_nonce=commit_nonce,
            subject_kind=kernel.TxSubjectKind.TERMINAL_ATTEMPT,
            input_digest=input_digest,
            scope_touches=touches,
            build_update=_build,
            actor=actor,
            updated_at=now_str,
            fence=fence,
        )
        status: Literal["committed", "replayed", "lost", "unknown"] = (
            "committed" if res.outcome == "won" else res.outcome
        )
        return SyncRunningOutcome(
            status=status,
            task=res.task,
            decision=res.decision,
            winner_rev=res.winner_rev,
            winner_tx_id=res.winner_tx_id,
            reason=res.unknown_reason,
        )

    def commit_termination_signal(
        self,
        req: CommitTerminationRequest,
        *,
        actor: kernel.VerifiedActor,
        fence: storage.MutationFence | None = None,
    ) -> CommitTerminationOutcome:
        """Record durable termination-signal evidence on an active live attempt.

        Hard invariant (#9): checks ONLY ``PrincipalCapabilities.PUBLISH_EXECUTION_STATE``
        and never requires ``PrincipalCapabilities.SEND_SIGNAL``.
        """
        _require_type("req", req, CommitTerminationRequest)
        _require_type("actor", actor, kernel.VerifiedActor)
        _require_type("fence", fence, storage.MutationFence, optional=True)
        actor.require(kernel.PrincipalCapabilities.PUBLISH_EXECUTION_STATE, operation="commit_termination_signal")

        tx_id = req.tx_id if req.tx_id is not None else _generate_tx_id("term_sig")
        commit_nonce = secrets.token_hex(16)
        now_str = _normalize_utc(req.recorded_at, "recorded_at")
        input_digest = _canonical_input_digest(
            "termination_signal",
            {
                "task_id": req.task_id.value,
                "attempt_id": req.attempt_id.value,
                "fencing_token": req.fencing_token.value,
                "decision_id": req.decision_id,
                "signal_digest": req.signal_digest.value,
                "process_identity": req.process_identity.to_mapping(),
                "recorded_at": req.recorded_at,
                "signal": req.signal,
                "metadata": req.metadata,
            },
        )
        head, expected_rev = self._require_task_head(req.task_id, expected_rev=req.expected_rev)
        touches = _scope_touches(
            head,
            min_source_rev=head.rev.value + 1,  # type: ignore[union-attr]
            subject_kind=kernel.TxSubjectKind.TERMINATION_SIGNAL,
            op_kind="termination_signal",
            include_ready=False,
        )
        target_holder: list[TerminationTarget | None] = [None]

        def _build(current: TaskAggregate | None) -> tuple[TaskAggregate, Callable[[], None], Sequence[DomainEvent]]:
            agg, target_rev = self._require_current(current, req.task_id)
            claim = agg.active_claim
            attempt = agg.current_attempt
            if claim is not None and claim.attempt_id == req.attempt_id:
                if claim.fencing_token != req.fencing_token:
                    raise kernel.ConflictError("fencing_token_mismatch", "Active fencing_token does not match request.")
                if is_live_agent_actor(actor) and not claim_holder_matches_actor(claim, actor):
                    raise kernel.ConflictError(
                        "claim_holder_mismatch",
                        "LIVE_AGENT actor does not match active claim holder.",
                    )
                if attempt is None or attempt.attempt_id != req.attempt_id:
                    raise kernel.ConflictError("no_active_attempt", "Active attempt record is missing or mismatched.")
                if attempt.phase != "running":
                    raise kernel.ConflictError(
                        "invalid_attempt_phase",
                        f"Active attempt must be in 'running' phase for termination signal, got {attempt.phase!r}.",
                    )
                if attempt.process_identity is None or not attempt.process_identity.matches(req.process_identity):
                    raise kernel.ConflictError(
                        "process_identity_mismatch", "process_identity does not match active running attempt."
                    )
                term_record: dict[str, Any] = {
                    "decision_id": req.decision_id,
                    "fencing_token": req.fencing_token.value,
                    "digest": req.signal_digest.value,
                    "recorded_at": now_str,
                }
                if req.signal is not None:
                    term_record["signal"] = req.signal
                new_claim = replace(claim, termination_decision=term_record)
                target_holder[0] = "active"
                decision = TxDecisionRecord(
                    tx_id=tx_id,
                    subject_kind=kernel.TxSubjectKind.TERMINATION_SIGNAL,
                    op_kind="termination_signal",
                    outcome="committed",
                    commit_nonce=commit_nonce,
                    input_digest=input_digest,
                    rev=target_rev,
                    summary={
                        "attempt_id": req.attempt_id.value,
                        "fencing_token": req.fencing_token.value,
                        "decision_id": req.decision_id,
                        "digest": req.signal_digest.value,
                        "target": "active",
                    },
                )
                next_agg, pre_commit = self._tasks.prepare_overflows(
                    agg,
                    tx_id=tx_id,
                    add_decisions=(decision,),
                    updated_at=now_str,
                    active_claim=new_claim,
                    actor=TaskActor.from_verified(actor),
                )
            else:
                detached_entries = self._tasks.iter_detached_live_attempts(
                    req.task_id, snapshot=agg, ensure_durable=True
                )
                matched = next((entry for entry in detached_entries if entry.attempt_id == req.attempt_id), None)
                if matched is None:
                    raise kernel.ConflictError(
                        "attempt_not_found", f"Attempt {req.attempt_id.value!r} not found as active or detached."
                    )
                if matched.fencing_token != req.fencing_token:
                    raise kernel.ConflictError(
                        "fencing_token_mismatch", "Detached fencing_token does not match request."
                    )
                raise kernel.ConflictError(
                    "attempt_superseded",
                    f"Attempt {req.attempt_id.value!r} was superseded into detached_live_attempts; "
                    "ordinary termination signal is refused.",
                )
            event = _upserted_event(
                next_agg,
                task_rev=kernel.Revision(target_rev),
                cell_incarnation=agg.cell_incarnation,
                tx_id=tx_id,
                entered_terminal=False,
            )
            return next_agg, pre_commit, (event,)

        res = self._publish(
            req.task_id,
            expected_rev=expected_rev,
            tx_id=tx_id,
            commit_nonce=commit_nonce,
            subject_kind=kernel.TxSubjectKind.TERMINATION_SIGNAL,
            input_digest=input_digest,
            scope_touches=touches,
            build_update=_build,
            actor=actor,
            updated_at=now_str,
            fence=fence,
        )
        resolved_target = target_holder[0]
        if resolved_target is None and res.decision is not None:
            raw_target = res.decision.summary.get("target")
            if raw_target in {"active", "detached"}:
                resolved_target = raw_target
        status: Literal["committed", "replayed", "lost", "unknown"] = (
            "committed" if res.outcome == "won" else res.outcome
        )
        return CommitTerminationOutcome(
            status=status,
            target=resolved_target,
            task=res.task,
            decision=res.decision,
            winner_rev=res.winner_rev,
            winner_tx_id=res.winner_tx_id,
            reason=res.unknown_reason,
        )

    def commit_terminal(
        self,
        req: CommitTerminalRequest,
        *,
        actor: kernel.VerifiedActor,
        fence: storage.MutationFence | None = None,
    ) -> CommitTerminalOutcome:
        """Archive and commit a terminal state for the active attempt."""
        _require_type("req", req, CommitTerminalRequest)
        _require_type("actor", actor, kernel.VerifiedActor)
        _require_type("fence", fence, storage.MutationFence, optional=True)
        _require_any_capability(actor, _TERMINAL_CAPABILITIES, operation="commit_terminal")

        tx_id = req.tx_id if req.tx_id is not None else _generate_tx_id("terminal")
        commit_nonce = secrets.token_hex(16)
        now_str = _normalize_utc(req.completed_at, "completed_at")
        input_digest = _canonical_input_digest(
            "terminal_attempt",
            {
                "task_id": req.task_id.value,
                "attempt_id": req.attempt_id.value,
                "fencing_token": req.fencing_token.value,
                "terminal_phase": req.terminal_phase,
                "completed_at": req.completed_at,
                "exit_code": req.exit_code,
                "signal": req.signal,
                "termination_result": req.termination_result,
                "reason": req.reason,
                "process_identity": None if req.process_identity is None else req.process_identity.to_mapping(),
                "metadata": req.metadata,
            },
        )
        head, expected_rev = self._require_task_head(req.task_id, expected_rev=req.expected_rev)
        touches = _scope_touches(
            head,
            min_source_rev=head.rev.value + 1,  # type: ignore[union-attr]
            subject_kind=kernel.TxSubjectKind.TERMINAL_ATTEMPT,
            op_kind="terminal_attempt",
            include_ready=True,
        )
        archive_holder: list[TaskArchiveRef | None] = [None]

        def _build(current: TaskAggregate | None) -> tuple[TaskAggregate, Callable[[], None], Sequence[DomainEvent]]:
            agg, target_rev = self._require_current(current, req.task_id)
            claim = agg.active_claim
            attempt = agg.current_attempt
            if claim is None:
                raise kernel.ConflictError("no_active_claim", f"Task {req.task_id.value!r} has no active claim.")
            if claim.attempt_id != req.attempt_id:
                raise kernel.ConflictError("attempt_id_mismatch", "Active attempt_id does not match request.")
            if claim.fencing_token != req.fencing_token:
                raise kernel.ConflictError("fencing_token_mismatch", "Active fencing_token does not match request.")
            if is_live_agent_actor(actor) and not claim_holder_matches_actor(claim, actor):
                raise kernel.ConflictError(
                    "claim_holder_mismatch",
                    "LIVE_AGENT actor does not match active claim holder.",
                )
            if attempt is not None and attempt.attempt_id != req.attempt_id:
                raise kernel.ConflictError("attempt_id_mismatch", "Current attempt_id does not match request.")
            if (
                req.process_identity is not None
                and attempt is not None
                and attempt.process_identity is not None
                and not attempt.process_identity.matches(req.process_identity)
            ):
                raise kernel.ConflictError(
                    "process_identity_mismatch", "process_identity does not match active attempt."
                )

            attempt_payload = _build_attempt_archive_payload(
                agg,
                attempt_id=claim.attempt_id,
                attempt_number=claim.attempt_number,
                phase=req.terminal_phase,
                tx_id=tx_id,
                archived_at=now_str,
                final=False,
                claim=claim,
                attempt=attempt,
                reason=req.reason,
                exit_code=req.exit_code,
                signal=req.signal,
                termination_result=req.termination_result,
                process_identity=req.process_identity,
                metadata=req.metadata,
            )
            claim_payload = _build_claim_archive_payload(
                agg,
                claim,
                tx_id=tx_id,
                archived_at=now_str,
                reason=req.reason or f"terminal_{req.terminal_phase}",
                launch_consumed=attempt.launch_consumed,
                extra={"terminal_phase": req.terminal_phase},
            )
            archive_ref = TaskCellStore.build_archive_pair_ref(
                req.task_id, claim.attempt_number, claim.fencing_token, tx_id, attempt_payload, claim_payload
            )
            archive_holder[0] = archive_ref
            decision = TxDecisionRecord(
                tx_id=tx_id,
                subject_kind=kernel.TxSubjectKind.TERMINAL_ATTEMPT,
                op_kind="terminal_attempt",
                outcome="committed",
                commit_nonce=commit_nonce,
                input_digest=input_digest,
                rev=target_rev,
                summary={
                    "attempt_id": claim.attempt_id.value,
                    "fencing_token": claim.fencing_token.value,
                    "terminal_phase": req.terminal_phase,
                    "launch_was_unconsumed": not attempt.launch_consumed,
                    "archive_attempt_ref": archive_ref.attempt_ref,
                    "archive_claim_ref": archive_ref.claim_ref,
                    "archive_digest": archive_ref.digest.value,
                },
            )
            next_agg, overflow_pre_commit = self._tasks.prepare_overflows(
                agg,
                tx_id=tx_id,
                add_decisions=(decision,),
                updated_at=now_str,
                phase=req.terminal_phase,
                phase_reason=req.reason,
                phase_changed_at=now_str,
                active_claim=None,
                current_attempt=None,
                last_archive_ref=archive_ref,
                actor=TaskActor.from_verified(actor),
            )

            _pre_commit = self._make_archive_pre_commit(
                req.task_id,
                claim,
                tx_id,
                attempt_payload,
                claim_payload,
                overflow_pre_commit,
                fence=fence,
            )

            event = _upserted_event(
                next_agg,
                task_rev=kernel.Revision(target_rev),
                cell_incarnation=agg.cell_incarnation,
                tx_id=tx_id,
                entered_terminal=True,
            )
            return next_agg, _pre_commit, (event,)

        res = self._publish(
            req.task_id,
            expected_rev=expected_rev,
            tx_id=tx_id,
            commit_nonce=commit_nonce,
            subject_kind=kernel.TxSubjectKind.TERMINAL_ATTEMPT,
            input_digest=input_digest,
            scope_touches=touches,
            build_update=_build,
            actor=actor,
            updated_at=now_str,
            fence=fence,
        )
        resolved_ref = (
            archive_holder[0]
            if res.outcome == "won"
            else (self._replay_archive_ref(res.decision) if res.outcome == "replayed" else None)
        )
        status: Literal["committed", "replayed", "lost", "unknown"] = (
            "committed" if res.outcome == "won" else res.outcome
        )
        return CommitTerminalOutcome(
            status=status,
            task=res.task,
            decision=res.decision,
            archive_ref=resolved_ref,
            winner_rev=res.winner_rev,
            winner_tx_id=res.winner_tx_id,
            reason=res.unknown_reason,
        )

    def commit_historical_terminal(
        self,
        req: CommitHistoricalTerminalRequest,
        *,
        actor: kernel.VerifiedActor,
        fence: storage.MutationFence | None = None,
    ) -> CommitTerminalOutcome:
        """Settle a superseded attempt from ``detached_live_attempts`` without disturbing current state."""
        _require_type("req", req, CommitHistoricalTerminalRequest)
        _require_type("actor", actor, kernel.VerifiedActor)
        _require_type("fence", fence, storage.MutationFence, optional=True)
        _require_any_capability(actor, _TERMINAL_CAPABILITIES, operation="commit_historical_terminal")

        tx_id = req.tx_id if req.tx_id is not None else _generate_tx_id("hist_term")
        commit_nonce = secrets.token_hex(16)
        now_str = _normalize_utc(req.completed_at, "completed_at")
        input_digest = _canonical_input_digest(
            "historical_terminal",
            {
                "task_id": req.task_id.value,
                "attempt_id": req.attempt_id.value,
                "fencing_token": req.fencing_token.value,
                "terminal_phase": req.terminal_phase,
                "completed_at": req.completed_at,
                "exit_code": req.exit_code,
                "signal": req.signal,
                "termination_result": req.termination_result,
                "reason": req.reason,
                "process_identity": None if req.process_identity is None else req.process_identity.to_mapping(),
                "metadata": req.metadata,
            },
        )
        head, expected_rev = self._require_task_head(req.task_id, expected_rev=req.expected_rev)
        touches = _scope_touches(
            head,
            min_source_rev=head.rev.value + 1,  # type: ignore[union-attr]
            subject_kind=kernel.TxSubjectKind.HISTORICAL_TERMINAL,
            op_kind="historical_terminal",
            include_ready=False,
        )
        final_ref_holder: list[str | None] = [None]

        def _build(current: TaskAggregate | None) -> tuple[TaskAggregate, Callable[[], None], Sequence[DomainEvent]]:
            agg, target_rev = self._require_current(current, req.task_id)
            detached_entries = self._tasks.iter_detached_live_attempts(req.task_id, snapshot=agg, ensure_durable=True)
            matched = next((entry for entry in detached_entries if entry.attempt_id == req.attempt_id), None)
            if matched is None:
                raise kernel.ConflictError(
                    "detached_attempt_not_found",
                    f"Detached attempt {req.attempt_id.value!r} not found in hot or cold detached pages.",
                )
            if matched.fencing_token != req.fencing_token:
                raise kernel.ConflictError("fencing_token_mismatch", "Detached fencing_token does not match request.")

            attempt_payload = _build_attempt_archive_payload(
                agg,
                attempt_id=matched.attempt_id,
                attempt_number=matched.attempt_number,
                phase=req.terminal_phase,
                tx_id=tx_id,
                archived_at=now_str,
                final=True,
                detached=matched,
                reason=req.reason,
                exit_code=req.exit_code,
                signal=req.signal,
                termination_result=req.termination_result,
                process_identity=req.process_identity,
                metadata=req.metadata,
            )
            final_rel = f"attempts/{req.task_id.value}/{matched.attempt_number}.final.{_tx_hash(tx_id)}.json"
            final_ref_holder[0] = final_rel
            decision = TxDecisionRecord(
                tx_id=tx_id,
                subject_kind=kernel.TxSubjectKind.HISTORICAL_TERMINAL,
                op_kind="historical_terminal",
                outcome="committed",
                commit_nonce=commit_nonce,
                input_digest=input_digest,
                rev=target_rev,
                summary={
                    "attempt_id": matched.attempt_id.value,
                    "fencing_token": matched.fencing_token.value,
                    "terminal_phase": req.terminal_phase,
                    "final_archive_ref": final_rel,
                },
            )
            next_agg, overflow_pre_commit = self._tasks.prepare_overflows(
                agg,
                tx_id=tx_id,
                add_decisions=(decision,),
                settle_detached_attempt_ids=(matched.attempt_id,),
                updated_at=now_str,
                actor=TaskActor.from_verified(actor),
            )

            def _pre_commit() -> None:
                self._tasks.write_attempt_archive(
                    req.task_id,
                    matched.attempt_number,
                    tx_id,
                    attempt_payload,
                    final=True,
                    mutation_fence=fence,
                )
                overflow_pre_commit()

            event = _upserted_event(
                next_agg,
                task_rev=kernel.Revision(target_rev),
                cell_incarnation=agg.cell_incarnation,
                tx_id=tx_id,
                entered_terminal=False,
            )
            return next_agg, _pre_commit, (event,)

        res = self._publish(
            req.task_id,
            expected_rev=expected_rev,
            tx_id=tx_id,
            commit_nonce=commit_nonce,
            subject_kind=kernel.TxSubjectKind.HISTORICAL_TERMINAL,
            input_digest=input_digest,
            scope_touches=touches,
            build_update=_build,
            actor=actor,
            updated_at=now_str,
            fence=fence,
        )
        resolved_final: str | None = None
        if res.outcome == "won":
            resolved_final = final_ref_holder[0]
        elif res.outcome == "replayed" and res.decision is not None:
            raw_ref = res.decision.summary.get("final_archive_ref")
            if type(raw_ref) is str:
                resolved_final = raw_ref
        status: Literal["committed", "replayed", "lost", "unknown"] = (
            "committed" if res.outcome == "won" else res.outcome
        )
        return CommitTerminalOutcome(
            status=status,
            task=res.task,
            decision=res.decision,
            final_archive_ref=resolved_final,
            winner_rev=res.winner_rev,
            winner_tx_id=res.winner_tx_id,
            reason=res.unknown_reason,
        )

    def expire_prelaunch_claim(
        self,
        req: ExpirePrelaunchRequest,
        *,
        reclaimer_clock: kernel.ClockObservation | None = None,
        actor: kernel.VerifiedActor,
        fence: storage.MutationFence | None = None,
    ) -> ExpireClaimOutcome:
        """Reclaim an expired pre-launch ``bounded_lease`` claim or close a same-holder pre-launch claim."""
        _require_type("req", req, ExpirePrelaunchRequest)
        _require_type("reclaimer_clock", reclaimer_clock, kernel.ClockObservation, optional=True)
        _require_type("actor", actor, kernel.VerifiedActor)
        _require_type("fence", fence, storage.MutationFence, optional=True)
        _require_any_capability(actor, _EXPIRE_CAPABILITIES, operation="expire_prelaunch_claim")

        tx_id = req.tx_id if req.tx_id is not None else _generate_tx_id("expire_prelaunch")
        commit_nonce = secrets.token_hex(16)
        now_utc = (
            kernel.parse_utc_strict(req.expired_at)
            if req.expired_at is not None
            else (
                reclaimer_clock.observed_at
                if reclaimer_clock is not None
                else kernel.parse_utc_strict(_normalize_utc(None, "expired_at"))
            )
        )
        now_str = kernel.format_utc_seconds(now_utc)
        input_digest = _canonical_input_digest(
            "expire_prelaunch",
            {
                "task_id": req.task_id.value,
                "attempt_id": req.attempt_id.value,
                "fencing_token": req.fencing_token.value,
                "expired_at": req.expired_at,
                "now_monotonic": req.now_monotonic,
                "reclaimer_observation_id": None if reclaimer_clock is None else reclaimer_clock.observation_id,
                "reason": req.reason,
                "effect_id": req.effect_id,
            },
        )
        lease_policy = self._lease_policy_store.read_lease_policy()
        head, expected_rev = self._require_task_head(req.task_id, expected_rev=req.expected_rev)
        touches = _scope_touches(
            head,
            min_source_rev=head.rev.value + 1,  # type: ignore[union-attr]
            subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
            op_kind="expire_prelaunch",
            include_ready=True,
        )
        obs_path = (
            None
            if reclaimer_clock is None
            else str(
                self._layout.machine_clock_observations_dir(actor.machine_name)
                / f"{reclaimer_clock.observation_id}.json"
            )
        )
        release_holder: list[ReleaseDueRecord | None] = [None]

        def _build(current: TaskAggregate | None) -> tuple[TaskAggregate, Callable[[], None], Sequence[DomainEvent]]:
            agg, target_rev = self._require_current(current, req.task_id)
            claim = agg.active_claim
            attempt = agg.current_attempt
            if claim is None:
                raise kernel.ConflictError("no_active_claim", f"Task {req.task_id.value!r} has no active claim.")
            if claim.attempt_id != req.attempt_id:
                raise kernel.ConflictError("attempt_id_mismatch", "Active attempt_id does not match request.")
            if claim.fencing_token != req.fencing_token:
                raise kernel.ConflictError("fencing_token_mismatch", "Active fencing_token does not match request.")
            if attempt is not None and (
                attempt.phase in _POST_LAUNCH_ATTEMPT_PHASES or attempt.launch_consumed or attempt.launch_id is not None
            ):
                raise kernel.ConflictError(
                    "claim_already_holder_bound",
                    "Cannot expire a holder_bound claim once launch is authorized or consumed.",
                )
            is_same_holder = (
                claim.machine_name == actor.machine_name
                and claim.runtime_id == actor.runtime_id
                and claim.registration_generation == actor.registration_generation
            )
            if claim.authority_mode is kernel.AuthorityMode.HOLDER_BOUND and not is_same_holder:
                raise kernel.ConflictError(
                    "claim_already_holder_bound", "Cannot expire another holder's holder_bound claim."
                )

            is_holder_prelaunch_close = is_same_holder and (
                claim.authority_mode is kernel.AuthorityMode.HOLDER_BOUND or req.reason == "authorize_launch_rejected"
            )
            # Same-holder recovery closing its own unlaunched expired bounded_lease does not need
            # cross-machine NTP proof against itself, but MUST still verify the lease record exists
            # and satisfies conservative same-holder expiry (now_utc >= expires_at + holder_bound).
            is_same_holder_local_expiry = (
                is_same_holder and req.reason == "prelaunch_lease_expired" and reclaimer_clock is None
            )

            lease_rec: Any = None
            reclaimer_bound: float | None = None
            if not is_holder_prelaunch_close:
                if not is_same_holder_local_expiry:
                    eval_mono = req.now_monotonic if req.now_monotonic is not None else time.monotonic()
                    if reclaimer_clock is None:
                        raise kernel.ConflictError(
                            "reclaimer_clock_unhealthy",
                            "Reclaimer clock observation is required for bounded_lease expiry.",
                        )
                    if reclaimer_clock.provider not in lease_policy.clock_provider_priority:
                        raise kernel.ConflictError(
                            "reclaimer_clock_provider_disallowed",
                            f"Reclaimer clock provider {reclaimer_clock.provider.value!r} is not permitted by lease policy.",
                        )
                    obs_age = eval_mono - reclaimer_clock.monotonic_observed_at
                    if obs_age < 0.0:
                        raise kernel.ConflictError(
                            "clock_monotonic_regression", "now_monotonic precedes reclaimer clock observation."
                        )
                    if obs_age > lease_policy.clock_observation_max_age_seconds:
                        raise kernel.ConflictError(
                            "reclaimer_clock_stale", "Reclaimer clock observation exceeds max age policy."
                        )
                    effective_margin = max(
                        reclaimer_clock.provider_margin_seconds,
                        lease_policy.clock_provider_margin_seconds,
                    )
                    reclaimer_bound = (
                        reclaimer_clock.observed_bound_seconds
                        + obs_age * reclaimer_clock.max_drift_rate
                        + effective_margin
                    )
                    if reclaimer_bound > lease_policy.max_clock_skew_seconds:
                        raise kernel.ConflictError(
                            "reclaimer_clock_unhealthy", "Reclaimer clock error bound exceeds lease policy limit."
                        )

                lease_rec = read_task_lease(
                    self._layout,
                    storage=self._storage,
                    task_id=req.task_id,
                    fencing_token=req.fencing_token,
                )
                if lease_rec is None:
                    _fail(
                        "task_lease_missing",
                        f"Missing lease.{req.fencing_token.value}.json for task {req.task_id.value!r}.",
                        ProjectReasonCode.DURABILITY_UNKNOWN,
                    )
                if (
                    lease_rec.attempt_id != claim.attempt_id
                    or lease_rec.fencing_token != claim.fencing_token
                    or lease_rec.machine_name != claim.machine_name
                ):
                    raise kernel.ConflictError("lease_identity_mismatch", "Lease file does not match active claim.")
                if lease_rec.clock_error_bound_seconds > lease_policy.max_clock_skew_seconds:
                    raise kernel.ConflictError(
                        "holder_clock_bound_invalid", "Holder lease clock bound exceeds lease policy limit."
                    )

                expires_at = kernel.parse_utc_strict(lease_rec.lease_expires_at)
                eff_reclaimer_bound = 0.0 if reclaimer_bound is None else reclaimer_bound
                if not kernel.can_reclaim_prelaunch_lease(
                    expires_at,
                    lease_rec.clock_error_bound_seconds,
                    eff_reclaimer_bound,
                    now_utc=now_utc,
                ):
                    allowed_at = kernel.reclaim_allowed_at(
                        expires_at, lease_rec.clock_error_bound_seconds, eff_reclaimer_bound
                    )
                    raise kernel.ConflictError(
                        "lease_not_expired",
                        f"Lease cannot be reclaimed before {kernel.format_utc_seconds(allowed_at)} (now={now_str}).",
                    )

            cancel_requested = bool(agg.control.terminate_running or agg.control.cancellation_requested_at is not None)
            target_phase: Literal["queued", "cancelled"] = "cancelled" if cancel_requested else "queued"
            release_due = _build_release_due(
                agg,
                claim,
                reason=req.reason,
                tx_id=tx_id,
                source_rev=target_rev,
                effect_id=req.effect_id,
            )
            release_holder[0] = release_due
            attempt_payload = _build_attempt_archive_payload(
                agg,
                attempt_id=claim.attempt_id,
                attempt_number=claim.attempt_number,
                phase="cancelled",
                tx_id=tx_id,
                archived_at=now_str,
                final=cancel_requested,
                claim=claim,
                attempt=attempt,
                reason=req.reason,
            )
            claim_extra: dict[str, Any] = (
                {
                    "lease_expires_at": lease_rec.lease_expires_at,
                    "holder_bound_seconds": lease_rec.clock_error_bound_seconds,
                    "reclaimer_observation_id": reclaimer_clock.observation_id,
                    "reclaimer_bound_seconds": reclaimer_bound,
                }
                if lease_rec is not None and reclaimer_clock is not None
                else {
                    "holder_prelaunch_close": True,
                    "authority_mode": claim.authority_mode.value,
                    "target_phase": target_phase,
                }
            )
            claim_payload = _build_claim_archive_payload(
                agg,
                claim,
                tx_id=tx_id,
                archived_at=now_str,
                reason=req.reason,
                launch_consumed=False,
                extra=claim_extra,
            )
            archive_ref = TaskCellStore.build_archive_pair_ref(
                req.task_id, claim.attempt_number, claim.fencing_token, tx_id, attempt_payload, claim_payload
            )
            next_epoch = max(agg.fencing_epoch, claim.fencing_token.value) + 1
            decision_summary: dict[str, Any] = {
                "attempt_id": claim.attempt_id.value,
                "fencing_token": claim.fencing_token.value,
                "effect_id": release_due.effect_id,
                "final_archive_ref": archive_ref.attempt_ref,
                "archive_digest": archive_ref.digest.value,
                "terminal_phase": target_phase,
            }
            if reclaimer_clock is not None:
                decision_summary["reclaimer_observation_id"] = reclaimer_clock.observation_id
            decision = TxDecisionRecord(
                tx_id=tx_id,
                subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
                op_kind="expire_prelaunch",
                outcome="committed",
                commit_nonce=commit_nonce,
                input_digest=input_digest,
                rev=target_rev,
                summary=decision_summary,
            )
            new_scheduling = replace(agg.scheduling, ready_generation=agg.scheduling.ready_generation + 1)
            next_agg, overflow_pre_commit = self._tasks.prepare_overflows(
                agg,
                tx_id=tx_id,
                add_decisions=(decision,),
                add_releases=(release_due,),
                updated_at=now_str,
                phase=target_phase,
                phase_reason=req.reason,
                phase_changed_at=now_str,
                scheduling=new_scheduling,
                fencing_epoch=next_epoch,
                active_claim=None,
                current_attempt=None,
                last_archive_ref=archive_ref,
                actor=TaskActor.from_verified(actor),
            )

            before_archive_cb = (
                None
                if reclaimer_clock is None
                else lambda: archive_clock_observation(
                    self._layout,
                    storage=self._storage,
                    machine_name=actor.machine_name,
                    observation_id=reclaimer_clock.observation_id,
                    observation=reclaimer_clock,
                    mutation_fence=fence,
                )
            )
            _pre_commit = self._make_archive_pre_commit(
                req.task_id,
                claim,
                tx_id,
                attempt_payload,
                claim_payload,
                overflow_pre_commit,
                fence=fence,
                before_archive=before_archive_cb,
            )

            event = _upserted_event(
                next_agg,
                task_rev=kernel.Revision(target_rev),
                cell_incarnation=agg.cell_incarnation,
                tx_id=tx_id,
                entered_terminal=cancel_requested,
            )
            return next_agg, _pre_commit, (event,)

        res = self._publish(
            req.task_id,
            expected_rev=expected_rev,
            tx_id=tx_id,
            commit_nonce=commit_nonce,
            subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
            input_digest=input_digest,
            scope_touches=touches,
            build_update=_build,
            actor=actor,
            updated_at=now_str,
            fence=fence,
        )
        resolved_release: ReleaseDueRecord | None = None
        resolved_obs_path: str | None = None
        if res.outcome == "won":
            resolved_release = release_holder[0]
            resolved_obs_path = obs_path
        elif res.outcome == "replayed" and res.decision is not None:
            eid = res.decision.summary.get("effect_id")
            if type(eid) is str and res.task is not None:
                resolved_release = self._tasks.read_release_due(
                    req.task_id, eid, snapshot=res.task, ensure_durable=False
                )
            obs_id = res.decision.summary.get("reclaimer_observation_id")
            if type(obs_id) is str:
                resolved_obs_path = str(
                    self._layout.machine_clock_observations_dir(actor.machine_name) / f"{obs_id}.json"
                )
        status: Literal["expired", "replayed", "lost", "unknown"] = "expired" if res.outcome == "won" else res.outcome
        return ExpireClaimOutcome(
            status=status,
            task=res.task,
            decision=res.decision,
            release_due=resolved_release,
            clock_observation_path=resolved_obs_path,
            winner_rev=res.winner_rev,
            winner_tx_id=res.winner_tx_id,
            reason=res.unknown_reason,
        )

    def supersede_active_attempt(
        self,
        req: SupersedeRequest,
        *,
        actor: kernel.VerifiedActor,
        updated_at: datetime | str | None = None,
        fence: storage.MutationFence | None = None,
    ) -> SupersedeOutcome:
        """Explicitly supersede the active attempt into ``queued`` or ``cancelled``."""
        _require_type("req", req, SupersedeRequest)
        _require_type("actor", actor, kernel.VerifiedActor)
        _require_type("fence", fence, storage.MutationFence, optional=True)
        has_queue_ctrl = kernel.PrincipalCapabilities.MUTATE_QUEUE_CONTROL in actor.capabilities
        has_obligation = kernel.PrincipalCapabilities.ADVANCE_OBLIGATION in actor.capabilities
        if not (has_queue_ctrl or has_obligation):
            actor.require(kernel.PrincipalCapabilities.MUTATE_QUEUE_CONTROL, operation="supersede_active_attempt")

        tx_id = req.tx_id if req.tx_id is not None else _generate_tx_id("supersede")
        commit_nonce = secrets.token_hex(16)
        now_str = _normalize_utc(updated_at if updated_at is not None else req.updated_at, "updated_at")
        input_digest = _canonical_input_digest(
            "supersede",
            {
                "task_id": req.task_id.value,
                "expected_attempt_id": req.expected_attempt_id.value,
                "expected_fencing_token": req.expected_fencing_token.value,
                "target_phase": req.target_phase,
                "new_queue_rank": req.new_queue_rank,
                "reason": req.reason,
                "updated_at": req.updated_at,
                "effect_id": req.effect_id,
            },
        )
        head, expected_rev = self._require_task_head(req.task_id, expected_rev=req.expected_rev)
        touches = _scope_touches(
            head,
            min_source_rev=head.rev.value + 1,  # type: ignore[union-attr]
            subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
            op_kind="supersede",
            include_ready=True,
        )
        unconsumed_flag: bool | None = None
        pending_release: ReleaseDueRecord | None = None
        pending_detached: DetachedAttemptEntry | None = None
        extra_locks: tuple[LockSpec, ...] = (
            (LockSpec(self._locks.group_key(head.group_name), mode="exclusive"),) if head.group_name is not None else ()
        )

        def _build(current: TaskAggregate | None) -> tuple[TaskAggregate, Callable[[], None], Sequence[DomainEvent]]:
            nonlocal unconsumed_flag, pending_release, pending_detached
            agg, target_rev = self._require_current(current, req.task_id)
            claim = agg.active_claim
            attempt = agg.current_attempt
            if claim is None:
                raise kernel.ConflictError("no_active_claim", f"Task {req.task_id.value!r} has no active claim.")
            if attempt is None:
                raise kernel.ConflictError("no_active_attempt", f"Task {req.task_id.value!r} has no active attempt.")
            if claim.attempt_id != req.expected_attempt_id or attempt.attempt_id != req.expected_attempt_id:
                raise kernel.ConflictError("attempt_id_mismatch", "Active attempt_id does not match request.")
            if claim.fencing_token != req.expected_fencing_token:
                raise kernel.ConflictError("fencing_token_mismatch", "Active fencing_token does not match request.")
            if claim.authority_mode is not kernel.AuthorityMode.HOLDER_BOUND:
                raise kernel.ConflictError(
                    "claim_not_holder_bound",
                    "Pre-launch bounded_lease claims must use expire_prelaunch_claim, not supersede_active_attempt.",
                )
            if attempt.phase not in _POST_LAUNCH_ATTEMPT_PHASES:
                raise kernel.ConflictError(
                    "invalid_attempt_phase",
                    f"Cannot supersede attempt in phase {attempt.phase!r}; expected 'starting' or 'running'.",
                )
            if claim.termination_decision is not None:
                raise kernel.ConflictError(
                    "termination_already_acknowledged",
                    "Cannot supersede an attempt whose termination has already been acknowledged.",
                )
            if agg.control.cleanup_pending or agg.control.cleanup_op_id is not None:
                raise kernel.ConflictError(
                    "cleanup_active",
                    f"Cannot supersede task {req.task_id.value!r} while cleanup is active.",
                )
            if agg.group_name is not None:
                if agg.group_name != head.group_name:
                    raise kernel.ConflictError(
                        "group_changed",
                        f"Task {req.task_id.value!r} group changed during supersede.",
                    )
                grp = GroupCellStore(self._layout, storage=self._storage, locks=self._locks).read_group(
                    agg.group_name, ensure_durable=True
                )
                worker = None if grp is None else grp.worker_set.get(claim.machine_name.value)
                if worker is not None and (
                    worker.state in {"draining", "removing"} or worker.removal_obligation_id is not None
                ):
                    raise kernel.ConflictError(
                        "worker_removal_active",
                        f"Cannot supersede attempt on worker {claim.machine_name.value!r} while removal is active.",
                    )
            if req.target_phase == "queued" and (
                agg.control.cancellation_requested_at is not None
                or agg.control.cancellation_op_id is not None
                or agg.control.terminate_running
            ):
                raise kernel.ConflictError(
                    "cancellation_pending",
                    "Cannot supersede into 'queued' while cancellation or termination intent is pending; use cancel --supersede-attempt.",
                )

            launch_consumed = attempt.launch_consumed
            unconsumed = not launch_consumed
            unconsumed_flag = unconsumed
            next_epoch = max(agg.fencing_epoch, claim.fencing_token.value) + 1

            attempt_payload = _build_attempt_archive_payload(
                agg,
                attempt_id=claim.attempt_id,
                attempt_number=claim.attempt_number,
                phase="cancelled",
                tx_id=tx_id,
                archived_at=now_str,
                final=False,
                claim=claim,
                attempt=attempt,
                reason=req.reason,
            )
            claim_payload = _build_claim_archive_payload(
                agg,
                claim,
                tx_id=tx_id,
                archived_at=now_str,
                reason=req.reason,
                launch_consumed=not unconsumed,
                extra={"launch_was_unconsumed": unconsumed, "target_phase": req.target_phase},
            )
            archive_ref = TaskCellStore.build_archive_pair_ref(
                req.task_id, claim.attempt_number, claim.fencing_token, tx_id, attempt_payload, claim_payload
            )

            add_releases: tuple[ReleaseDueRecord, ...] = ()
            add_detached: tuple[DetachedAttemptEntry, ...] = ()
            summary: dict[str, Any] = {
                "attempt_id": claim.attempt_id.value,
                "fencing_token": claim.fencing_token.value,
                "launch_was_unconsumed": unconsumed,
                "target_phase": req.target_phase,
                "archive_attempt_ref": archive_ref.attempt_ref,
                "archive_claim_ref": archive_ref.claim_ref,
                "archive_digest": archive_ref.digest.value,
            }
            if unconsumed:
                release_due = _build_release_due(
                    agg,
                    claim,
                    reason=req.reason,
                    tx_id=tx_id,
                    source_rev=target_rev,
                    effect_id=req.effect_id,
                )
                pending_release = release_due
                add_releases = (release_due,)
                summary["effect_id"] = release_due.effect_id
            else:
                detached_entry = DetachedAttemptEntry(
                    attempt_id=claim.attempt_id,
                    attempt_number=claim.attempt_number,
                    fencing_token=claim.fencing_token,
                    machine_name=claim.machine_name,
                    acquisition_id=claim.acquisition_id,
                    launch_id=None if attempt is None else attempt.launch_id,
                    superseded_tx_id=tx_id,
                    superseded_at=now_str,
                    settled_ref=None,
                )
                pending_detached = detached_entry
                add_detached = (detached_entry,)

            decision = TxDecisionRecord(
                tx_id=tx_id,
                subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
                op_kind="supersede",
                outcome="committed",
                commit_nonce=commit_nonce,
                input_digest=input_digest,
                rev=target_rev,
                summary=summary,
            )
            new_scheduling = replace(
                agg.scheduling,
                ready_generation=agg.scheduling.ready_generation + 1,
                queue_rank=agg.scheduling.queue_rank if req.new_queue_rank is None else req.new_queue_rank,
            )
            next_agg, overflow_pre_commit = self._tasks.prepare_overflows(
                agg,
                tx_id=tx_id,
                add_decisions=(decision,),
                add_detached=add_detached,
                add_releases=add_releases,
                updated_at=now_str,
                phase=req.target_phase,
                phase_reason=req.reason,
                phase_changed_at=now_str,
                scheduling=new_scheduling,
                fencing_epoch=next_epoch,
                active_claim=None,
                current_attempt=None,
                last_archive_ref=archive_ref,
                actor=TaskActor.from_verified(actor),
            )

            _pre_commit = self._make_archive_pre_commit(
                req.task_id,
                claim,
                tx_id,
                attempt_payload,
                claim_payload,
                overflow_pre_commit,
                fence=fence,
            )

            event = _upserted_event(
                next_agg,
                task_rev=kernel.Revision(target_rev),
                cell_incarnation=agg.cell_incarnation,
                tx_id=tx_id,
                entered_terminal=(req.target_phase == "cancelled"),
            )
            return next_agg, _pre_commit, (event,)

        res = self._publish(
            req.task_id,
            expected_rev=expected_rev,
            tx_id=tx_id,
            commit_nonce=commit_nonce,
            subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
            input_digest=input_digest,
            scope_touches=touches,
            build_update=_build,
            actor=actor,
            updated_at=now_str,
            fence=fence,
            extra_locks=extra_locks,
        )
        unconsumed_val: bool | None = None
        resolved_release: ReleaseDueRecord | None = None
        resolved_detached: DetachedAttemptEntry | None = None
        if res.outcome == "won":
            unconsumed_val = unconsumed_flag
            resolved_release = pending_release
            resolved_detached = pending_detached
        elif res.outcome == "replayed" and res.decision is not None:
            raw_flag = res.decision.summary.get("launch_was_unconsumed")
            if type(raw_flag) is bool:
                unconsumed_val = raw_flag
            if res.task is not None:
                if unconsumed_val is True:
                    eid = res.decision.summary.get("effect_id")
                    if type(eid) is str:
                        resolved_release = self._tasks.read_release_due(
                            req.task_id, eid, snapshot=res.task, ensure_durable=False
                        )
                elif unconsumed_val is False:
                    detached_entries = self._tasks.iter_detached_live_attempts(
                        req.task_id, snapshot=res.task, ensure_durable=True
                    )
                    resolved_detached = next(
                        (entry for entry in detached_entries if entry.superseded_tx_id == res.decision.tx_id),
                        None,
                    )
        status: Literal["superseded", "replayed", "lost", "unknown"] = (
            "superseded" if res.outcome == "won" else res.outcome
        )
        return SupersedeOutcome(
            status=status,
            launch_was_unconsumed=unconsumed_val,
            task=res.task,
            decision=res.decision,
            release_due=resolved_release,
            detached_entry=resolved_detached,
            winner_rev=res.winner_rev,
            winner_tx_id=res.winner_tx_id,
            reason=res.unknown_reason,
        )

    def retry_task(
        self,
        task_id: kernel.TaskId,
        *,
        actor: kernel.VerifiedActor,
        expected_rev: kernel.ExpectedRevision | int | None = None,
        expected_phase: str | None = None,
        expected_failed_attempt_id: kernel.AttemptId | str | None = None,
        expected_group_name: kernel.GroupName | str | None = None,
        tx_id: kernel.TxId | None = None,
        updated_at: datetime | str | None = None,
        fence: storage.MutationFence | None = None,
    ) -> TaskAggregate:
        """Re-queue a terminal ``failed`` task after validating its winning archive pair."""
        _require_type("task_id", task_id, kernel.TaskId)
        _require_type("actor", actor, kernel.VerifiedActor)
        _require_type("tx_id", tx_id, kernel.TxId, optional=True)
        _require_type("fence", fence, storage.MutationFence, optional=True)
        actor.require(kernel.PrincipalCapabilities.MUTATE_QUEUE_CONTROL, operation="retry_task")
        exp_rev_obj = _normalize_expected_rev(expected_rev)
        exp_failed_aid = (
            None
            if expected_failed_attempt_id is None
            else (
                expected_failed_attempt_id
                if type(expected_failed_attempt_id) is kernel.AttemptId
                else kernel.AttemptId.parse(expected_failed_attempt_id)
            )
        )
        exp_group = (
            None
            if expected_group_name is None
            else (
                expected_group_name
                if type(expected_group_name) is kernel.GroupName
                else kernel.GroupName(expected_group_name)
            )
        )

        resolved_tx_id = tx_id if tx_id is not None else _generate_tx_id("retry")
        commit_nonce = secrets.token_hex(16)
        now_str = _normalize_utc(updated_at, "updated_at")
        input_digest = _canonical_input_digest("retry", {"task_id": task_id.value})
        head, resolved_exp_rev = self._require_task_head(task_id, expected_rev=exp_rev_obj)

        def _check_replay_decision(existing: TxDecisionRecord) -> None:
            if (
                existing.subject_kind is not kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION
                or existing.op_kind != "retry"
                or existing.input_digest != input_digest
            ):
                raise kernel.ConflictError(
                    "tx_decision_already_exists",
                    f"Decision already exists for tx_id={resolved_tx_id.value!r}.",
                )
            if exp_failed_aid is not None:
                recorded_aid = existing.summary.get("failed_attempt_id")
                if recorded_aid != exp_failed_aid.value:
                    raise kernel.ConflictError(
                        "failed_attempt_mismatch",
                        f"Replayed retry for {task_id.value!r} recorded failed_attempt_id {recorded_aid!r}, expected {exp_failed_aid.value!r}.",
                    )

        if tx_id is not None:
            existing_replay = self._tasks.lookup_tx_decision(
                task_id, resolved_tx_id, snapshot=head, ensure_durable=True
            )
            if existing_replay is not None:
                _check_replay_decision(existing_replay)
                return head

        _check_expected_rev_and_phase(task_id, head, resolved_exp_rev, expected_phase)
        if exp_group is not None and head.group_name != exp_group:
            raise kernel.ConflictError(
                "group_membership_mismatch",
                f"Task {task_id.value!r} belongs to group {head.group_name!r}, expected {exp_group.value!r}.",
            )
        lock_group = head.group_name if head.group_name is not None else exp_group
        extra_locks: tuple[LockSpec, ...] = (
            (LockSpec(self._locks.group_key(lock_group), mode="exclusive"),) if lock_group is not None else ()
        )
        touches = _scope_touches(
            head,
            min_source_rev=head.rev.value + 1,  # type: ignore[union-attr]
            subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
            op_kind="retry",
            include_ready=True,
        )

        def _build(current: TaskAggregate | None) -> tuple[TaskAggregate, Callable[[], None], Sequence[DomainEvent]]:
            agg, target_rev = self._require_current(current, task_id)
            _check_expected_rev_and_phase(task_id, agg, exp_rev_obj, expected_phase, under_lock=True)
            if agg.group_name != head.group_name:
                raise kernel.ConflictError(
                    "group_membership_mismatch",
                    f"Task {task_id.value!r} group changed from {head.group_name!r} to {agg.group_name!r}.",
                )
            if exp_group is not None and agg.group_name != exp_group:
                raise kernel.ConflictError(
                    "group_membership_mismatch",
                    f"Task {task_id.value!r} belongs to group {agg.group_name!r}, expected {exp_group.value!r}.",
                )
            if agg.group_name is not None:
                grp = GroupCellStore(self._layout, storage=self._storage, locks=self._locks).read_group(
                    agg.group_name, ensure_durable=True
                )
                if grp is None:
                    raise kernel.ConflictError(
                        "group_not_found",
                        f"Group {agg.group_name.value!r} does not exist for task {task_id.value!r}.",
                    )
            if agg.control.cleanup_pending:
                raise kernel.ConflictError("task_cleanup_pending", f"Task {task_id.value!r} is pending cleanup.")
            if agg.phase not in _RETRYABLE_PHASES:
                raise kernel.ConflictError(
                    "task_not_retryable", f"Task {task_id.value!r} in phase {agg.phase!r} cannot be retried."
                )
            if agg.active_claim is not None or agg.current_attempt is not None:
                raise kernel.ConflictError("task_has_active_attempt", f"Task {task_id.value!r} still has active state.")
            if agg.detached_live_attempts.total_live_count != 0:
                raise kernel.ConflictError(
                    "detached_live_attempts_present",
                    f"Task {task_id.value!r} still has {agg.detached_live_attempts.total_live_count} "
                    "detached live attempt(s).",
                )

            verified = self._tasks.verify_winning_archive_pair(agg, ensure_durable=True)
            att = verified.attempt_data
            clm = verified.claim_data
            att_task_id = att.get("task_id")
            clm_task_id = clm.get("task_id")
            att_id = att.get("attempt_id")
            clm_att_id = clm.get("attempt_id")
            att_token = att.get("fencing_token")
            clm_token = clm.get("fencing_token")
            att_num = att.get("attempt_number")
            if type(att_num) is not int or att_num < 1:
                raise kernel.FailClosedError(
                    "archive_pair_mismatch",
                    f"Winning archive attempt_number {att_num!r} is invalid for {task_id.value!r}.",
                    reason=project_reason(ProjectReasonCode.DURABILITY_UNKNOWN),
                )
            expected_att_id = kernel.AttemptId(task_id, att_num).value
            if (
                att_task_id != task_id.value
                or clm_task_id != task_id.value
                or type(att_id) is not str
                or att_id != expected_att_id
                or att_id != clm_att_id
                or type(att_token) is not int
                or att_token < 1
                or type(clm_token) is not int
                or clm_token < 1
                or att_token != clm_token
            ):
                raise kernel.FailClosedError(
                    "archive_pair_mismatch",
                    f"Winning archive pair identity mismatch for {task_id.value!r}.",
                    reason=project_reason(ProjectReasonCode.DURABILITY_UNKNOWN),
                )
            expected_attempt_number = agg.next_attempt_number - 1
            if att_num != expected_attempt_number:
                raise kernel.FailClosedError(
                    "archive_attempt_stale",
                    f"Winning archive attempt_number {att_num!r} does not match latest attempt {expected_attempt_number} for {task_id.value!r}.",
                    reason=project_reason(ProjectReasonCode.DURABILITY_UNKNOWN),
                )
            archived_phase = resolve_archive_terminal_phase(att)
            if archived_phase != "failed":
                raise kernel.FailClosedError(
                    "archive_phase_not_failed",
                    f"Winning archive terminal phase for {task_id.value!r} is {archived_phase!r}, expected 'failed'.",
                    reason=project_reason(ProjectReasonCode.DURABILITY_UNKNOWN),
                )
            if exp_failed_aid is not None and att_id != exp_failed_aid.value:
                raise kernel.ConflictError(
                    "failed_attempt_mismatch",
                    f"Task {task_id.value!r} latest failed attempt is {att_id!r}, expected {exp_failed_aid.value!r}.",
                )

            new_control = replace(
                agg.control,
                cancellation_requested_at=None,
                cancellation_op_id=None,
                terminate_running=False,
            )
            new_scheduling = replace(agg.scheduling, ready_generation=agg.scheduling.ready_generation + 1)
            decision = TxDecisionRecord(
                tx_id=resolved_tx_id,
                subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
                op_kind="retry",
                outcome="committed",
                commit_nonce=commit_nonce,
                input_digest=input_digest,
                rev=target_rev,
                summary={"previous_phase": agg.phase, "failed_attempt_id": att_id},
            )
            next_agg, pre_commit = self._tasks.prepare_overflows(
                agg,
                tx_id=resolved_tx_id,
                add_decisions=(decision,),
                updated_at=now_str,
                phase="queued",
                phase_reason=None,
                phase_changed_at=now_str,
                control=new_control,
                scheduling=new_scheduling,
                actor=TaskActor.from_verified(actor),
            )
            event = _upserted_event(
                next_agg,
                task_rev=kernel.Revision(target_rev),
                cell_incarnation=agg.cell_incarnation,
                tx_id=resolved_tx_id,
                entered_terminal=False,
            )
            return next_agg, pre_commit, (event,)

        res = self._publish(
            task_id,
            expected_rev=resolved_exp_rev,
            tx_id=resolved_tx_id,
            commit_nonce=commit_nonce,
            subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
            input_digest=input_digest,
            scope_touches=touches,
            build_update=_build,
            actor=actor,
            updated_at=now_str,
            fence=fence,
            extra_locks=extra_locks,
        )
        if res.outcome == "replayed" and res.decision is not None:
            _check_replay_decision(res.decision)
        return _unwrap_task_publish(res, task_id, "retry")

    def cancel_task_in_tx(
        self,
        current_task: TaskAggregate,
        *,
        terminate_running: bool,
        tx_id: kernel.TxId,
        op_id: kernel.OperationId | None = None,
        updated_at: datetime | str,
        actor: kernel.VerifiedActor,
        commit_nonce: str | None = None,
    ) -> tuple[TaskAggregate, Callable[[], None], tuple[DomainEvent, ...], bool]:
        """Compute a cancellation update for an already-locked Task (reused by ``group_control``).

        Never revokes an active claim or clears ``launch_id`` when ``active_claim`` is set.
        Returns ``(next_task, pre_commit_writes, events, changed)``.
        """
        _require_type("current_task", current_task, TaskAggregate)
        kernel.require_strict_bool(terminate_running, "terminate_running")
        _require_type("tx_id", tx_id, kernel.TxId)
        _require_type("op_id", op_id, kernel.OperationId, optional=True)
        _require_type("actor", actor, kernel.VerifiedActor)
        _require_any_capability(actor, _CANCEL_IN_TX_CAPABILITIES, operation="cancel_task_in_tx")
        if current_task.rev is None:
            raise kernel.ValidationError("unpublished_task", "cancel_task_in_tx requires a published TaskAggregate.")
        now_str = _normalize_utc(updated_at, "updated_at")
        input_digest = _canonical_input_digest(
            "cancel",
            {
                "task_id": current_task.task_id.value,
                "terminate_running": terminate_running,
                "op_id": None if op_id is None else op_id.value,
            },
        )
        existing = self._tasks.lookup_tx_decision(
            current_task.task_id, tx_id, snapshot=current_task, ensure_durable=False
        )
        if existing is not None:
            if (
                existing.subject_kind is kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION
                and existing.input_digest == input_digest
            ):
                return current_task, _noop, (), False
            raise kernel.ConflictError(
                "tx_decision_already_exists", f"Decision already exists for tx_id={tx_id.value!r}."
            )

        if current_task.phase in _TERMINAL_PHASES:
            return current_task, _noop, (), False

        resolved_nonce = (
            secrets.token_hex(16)
            if commit_nonce is None
            else kernel.require_bounded_utf8(commit_nonce, "commit_nonce", max_bytes=128)
        )
        target_rev = current_task.rev.value + 1
        effective_terminate = current_task.control.terminate_running or terminate_running
        requested_at = (
            current_task.control.cancellation_requested_at
            if current_task.control.cancellation_requested_at is not None
            else now_str
        )
        effective_op_id = op_id if op_id is not None else current_task.control.cancellation_op_id
        new_control = replace(
            current_task.control,
            cancellation_requested_at=requested_at,
            cancellation_op_id=effective_op_id,
            terminate_running=effective_terminate,
        )

        immediate_cancel = current_task.active_claim is None and current_task.current_attempt is None
        decision = TxDecisionRecord(
            tx_id=tx_id,
            subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
            op_kind="cancel",
            outcome="committed",
            commit_nonce=resolved_nonce,
            input_digest=input_digest,
            rev=target_rev,
            summary={
                "terminate_running": effective_terminate,
                "immediate_cancel": immediate_cancel,
            },
        )
        if immediate_cancel:
            next_sched = (
                replace(
                    current_task.scheduling,
                    gather=None,
                    ready_generation=current_task.scheduling.ready_generation + 1,
                )
                if current_task.scheduling.gather is not None
                else current_task.scheduling
            )
            next_agg, pre_commit = self._tasks.prepare_overflows(
                current_task,
                tx_id=tx_id,
                add_decisions=(decision,),
                updated_at=now_str,
                phase="cancelled",
                phase_reason="cancelled",
                phase_changed_at=now_str,
                scheduling=next_sched,
                control=new_control,
                actor=TaskActor.from_verified(actor),
            )
            event = _upserted_event(
                next_agg,
                task_rev=kernel.Revision(target_rev),
                cell_incarnation=current_task.cell_incarnation,
                tx_id=tx_id,
                entered_terminal=True,
            )
            return next_agg, pre_commit, (event,), True

        # Active claim present (claimed/starting/running): record intent only; never revoke active_claim or launch_id.
        next_agg, pre_commit = self._tasks.prepare_overflows(
            current_task,
            tx_id=tx_id,
            add_decisions=(decision,),
            updated_at=now_str,
            control=new_control,
            actor=TaskActor.from_verified(actor),
        )
        event = _upserted_event(
            next_agg,
            task_rev=kernel.Revision(target_rev),
            cell_incarnation=current_task.cell_incarnation,
            tx_id=tx_id,
            entered_terminal=False,
        )
        return next_agg, pre_commit, (event,), True

    def cancel_task(
        self,
        task_id: kernel.TaskId,
        *,
        terminate_running: bool,
        actor: kernel.VerifiedActor,
        expected_rev: kernel.ExpectedRevision | int | None = None,
        expected_phase: str | None = None,
        op_id: kernel.OperationId | None = None,
        tx_id: kernel.TxId | None = None,
        updated_at: datetime | str | None = None,
        fence: storage.MutationFence | None = None,
    ) -> TaskAggregate:
        """Cancel a queued task immediately or record cancellation intent on an active attempt."""
        _require_type("task_id", task_id, kernel.TaskId)
        kernel.require_strict_bool(terminate_running, "terminate_running")
        _require_type("actor", actor, kernel.VerifiedActor)
        _require_type("op_id", op_id, kernel.OperationId, optional=True)
        _require_type("tx_id", tx_id, kernel.TxId, optional=True)
        _require_type("fence", fence, storage.MutationFence, optional=True)
        actor.require(kernel.PrincipalCapabilities.MUTATE_QUEUE_CONTROL, operation="cancel_task")
        exp_rev_obj = _normalize_expected_rev(expected_rev)

        resolved_tx_id = tx_id if tx_id is not None else _generate_tx_id("cancel")
        commit_nonce = secrets.token_hex(16)
        now_str = _normalize_utc(updated_at, "updated_at")
        input_digest = _canonical_input_digest(
            "cancel",
            {
                "task_id": task_id.value,
                "terminate_running": terminate_running,
                "op_id": None if op_id is None else op_id.value,
            },
        )
        head, resolved_exp_rev = self._require_task_head(task_id, expected_rev=exp_rev_obj)
        _check_expected_rev_and_phase(task_id, head, resolved_exp_rev, expected_phase)
        if head.phase in _TERMINAL_PHASES:
            return head
        touches = _scope_touches(
            head,
            min_source_rev=head.rev.value + 1,  # type: ignore[union-attr]
            subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
            op_kind="cancel",
            include_ready=True,
        )

        released_gather: kernel.GatherBinding | None = None

        def _build(current: TaskAggregate | None) -> tuple[TaskAggregate, Callable[[], None], Sequence[DomainEvent]]:
            nonlocal released_gather
            agg, _target_rev = self._require_current(current, task_id)
            _check_expected_rev_and_phase(task_id, agg, exp_rev_obj, expected_phase, under_lock=True)
            released_gather = agg.scheduling.gather
            next_agg, pre_commit, events, changed = self.cancel_task_in_tx(
                agg,
                terminate_running=terminate_running,
                tx_id=resolved_tx_id,
                op_id=op_id,
                updated_at=now_str,
                actor=actor,
                commit_nonce=commit_nonce,
            )
            if not changed:
                raise _NoopTaskHit(next_agg)
            return next_agg, pre_commit, events

        try:
            res = self._publish(
                task_id,
                expected_rev=resolved_exp_rev,
                tx_id=resolved_tx_id,
                commit_nonce=commit_nonce,
                subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
                input_digest=input_digest,
                scope_touches=touches,
                build_update=_build,
                actor=actor,
                updated_at=now_str,
                fence=fence,
            )
        except _NoopTaskHit as hit:
            return hit.task
        cancelled_task = _unwrap_task_publish(res, task_id, "cancel")
        if (
            released_gather is not None
            and cancelled_task.phase == "cancelled"
            and cancelled_task.scheduling.gather is None
        ):
            GatherStore(
                self._layout,
                project_id=self._project_id,
                storage=self._storage,
                locks=self._locks,
                task_store=self._tasks,
                project_tx=self._tx,
            ).release_task_gather_binding(
                task_id,
                released_gather,
                actor=actor,
                updated_at=now_str,
                mutation_fence=fence,
            )
        return cancelled_task

    def ack_release_due(
        self,
        task_id: kernel.TaskId,
        effect_id: str,
        *,
        actor: kernel.VerifiedActor,
        tx_id: kernel.TxId | None = None,
        updated_at: datetime | str | None = None,
        fence: storage.MutationFence | None = None,
    ) -> AckReleaseOutcome:
        """Idempotently acknowledge and remove a ``ReleaseDueRecord`` from hot or cold pages."""
        _require_type("task_id", task_id, kernel.TaskId)
        kernel.require_identifier(effect_id, "effect_id")
        _require_type("actor", actor, kernel.VerifiedActor)
        _require_type("tx_id", tx_id, kernel.TxId, optional=True)
        _require_type("fence", fence, storage.MutationFence, optional=True)
        _require_any_capability(actor, _TERMINAL_CAPABILITIES, operation="ack_release_due")

        resolved_tx_id = tx_id if tx_id is not None else _generate_tx_id("ack_rel")
        commit_nonce = secrets.token_hex(16)
        now_str = _normalize_utc(updated_at, "updated_at")
        input_digest = _canonical_input_digest("ack_release_due", {"task_id": task_id.value, "effect_id": effect_id})
        head, expected_rev = self._require_task_head(task_id, expected_rev=None)
        if tx_id is not None:
            existing = self._tasks.lookup_tx_decision(task_id, tx_id, snapshot=head, ensure_durable=True)
            if existing is not None:
                if (
                    existing.subject_kind is kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION
                    and existing.input_digest == input_digest
                    and _is_matching_ack_decision(existing, effect_id)
                ):
                    return AckReleaseOutcome(
                        status="already_acked",
                        task_id=task_id,
                        effect_id=effect_id,
                        task=head,
                        decision=existing,
                        winner_rev=kernel.Revision(existing.rev),
                        winner_tx_id=existing.tx_id,
                    )
                raise kernel.ConflictError(
                    "tx_decision_already_exists", f"Decision already exists for tx_id={tx_id.value!r}."
                )

        pending = self._tasks.iter_pending_releases(task_id, snapshot=head, ensure_durable=True)
        if all(item.effect_id != effect_id for item in pending):
            prior_ack = self._find_prior_ack_decision(head, effect_id)
            if prior_ack is not None:
                return AckReleaseOutcome(
                    status="already_acked",
                    task_id=task_id,
                    effect_id=effect_id,
                    task=head,
                    decision=prior_ack,
                    winner_rev=kernel.Revision(prior_ack.rev),
                    winner_tx_id=prior_ack.tx_id,
                )
            return AckReleaseOutcome(status="not_found", task_id=task_id, effect_id=effect_id, task=head)

        touches = _scope_touches(
            head,
            min_source_rev=head.rev.value + 1,  # type: ignore[union-attr]
            subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
            op_kind="ack_release_due",
            include_ready=False,
        )

        def _build(current: TaskAggregate | None) -> tuple[TaskAggregate, Callable[[], None], Sequence[DomainEvent]]:
            agg, target_rev = self._require_current(current, task_id)
            current_pending = self._tasks.iter_pending_releases(task_id, snapshot=agg, ensure_durable=True)
            matched_release = next((item for item in current_pending if item.effect_id == effect_id), None)
            if matched_release is None:
                raise _AckAbsentHit(agg, self._find_prior_ack_decision(agg, effect_id))
            decision = TxDecisionRecord(
                tx_id=resolved_tx_id,
                subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
                op_kind="ack_release_due",
                outcome="committed",
                commit_nonce=commit_nonce,
                input_digest=input_digest,
                rev=target_rev,
                summary={
                    "effect_id": effect_id,
                    "attempt_id": matched_release.attempt_id.value,
                    "fencing_token": matched_release.fencing_token.value,
                    "acquisition_id": matched_release.acquisition_id.value,
                },
            )
            next_agg, pre_commit = self._tasks.prepare_overflows(
                agg,
                tx_id=resolved_tx_id,
                add_decisions=(decision,),
                ack_release_effect_ids=(effect_id,),
                updated_at=now_str,
                actor=TaskActor.from_verified(actor),
            )
            event = _upserted_event(
                next_agg,
                task_rev=kernel.Revision(target_rev),
                cell_incarnation=agg.cell_incarnation,
                tx_id=resolved_tx_id,
                entered_terminal=False,
            )
            return next_agg, pre_commit, (event,)

        try:
            res = self._publish(
                task_id,
                expected_rev=expected_rev,
                tx_id=resolved_tx_id,
                commit_nonce=commit_nonce,
                subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
                input_digest=input_digest,
                scope_touches=touches,
                build_update=_build,
                actor=actor,
                updated_at=now_str,
                fence=fence,
            )
        except _AckAbsentHit as hit:
            if hit.prior_ack is not None:
                return AckReleaseOutcome(
                    status="already_acked",
                    task_id=task_id,
                    effect_id=effect_id,
                    task=hit.task,
                    decision=hit.prior_ack,
                    winner_rev=kernel.Revision(hit.prior_ack.rev),
                    winner_tx_id=hit.prior_ack.tx_id,
                )
            return AckReleaseOutcome(status="not_found", task_id=task_id, effect_id=effect_id, task=hit.task)

        if res.outcome == "won":
            return AckReleaseOutcome(
                status="acked",
                task_id=task_id,
                effect_id=effect_id,
                task=res.task,
                decision=res.decision,
                winner_rev=res.winner_rev,
                winner_tx_id=res.winner_tx_id,
            )
        if res.outcome == "replayed":
            if res.decision is None or not _is_matching_ack_decision(res.decision, effect_id):
                raise kernel.ConflictError(
                    "tx_decision_already_exists",
                    f"Existing decision for tx_id={resolved_tx_id.value!r} is not a committed ACK for {effect_id!r}.",
                )
            return AckReleaseOutcome(
                status="already_acked",
                task_id=task_id,
                effect_id=effect_id,
                task=res.task,
                decision=res.decision,
                winner_rev=res.winner_rev,
                winner_tx_id=res.winner_tx_id,
            )
        return AckReleaseOutcome(
            status=res.outcome,
            task_id=task_id,
            effect_id=effect_id,
            winner_rev=res.winner_rev,
            winner_tx_id=res.winner_tx_id,
            reason=res.unknown_reason,
        )


__all__ = (
    "AckReleaseOutcome",
    "CommitHistoricalTerminalRequest",
    "CommitTerminalOutcome",
    "CommitTerminalRequest",
    "CommitTerminationOutcome",
    "CommitTerminationRequest",
    "ExecutionLifecycleService",
    "ExpireClaimOutcome",
    "ExpirePrelaunchRequest",
    "SupersedeOutcome",
    "SupersedeRequest",
    "SyncRunningOutcome",
    "SyncRunningRequest",
)
