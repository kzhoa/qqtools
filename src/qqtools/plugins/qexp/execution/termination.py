"""Monotonic per-attempt termination decisions and ``ATTEMPT_CONTROL(60)`` signal stepping.

Owns the sole ``LOCAL:60 ATTEMPT_CONTROL`` lock-rank declaration. Imports only
stdlib, ``..kernel``, ``..storage``, and ``.{errors, evidence, process_probe, proofs}``.
"""

from __future__ import annotations

import os
import re
import signal
import stat
import time
from collections.abc import Callable, Iterator, Mapping, MutableMapping
from contextlib import contextmanager
from dataclasses import dataclass, fields, replace
from datetime import datetime, timedelta, timezone
from enum import IntEnum, StrEnum
from pathlib import Path
from typing import Any, Final, Literal, TypeAlias, get_args

from .. import kernel
from ..storage import errors as storage_errors
from ..storage.codec import canonical_json_bytes, require_mapping_exact_keys
from ..storage.locks import LockAcquisition, LockHierarchy, LockKey
from ..storage.os_env import SignalOutcome, signal_process_group
from ..storage.store import DurableStore, open_directory_nofollow
from .errors import EXECUTION_REASON_NAMESPACE, EvidenceCorruptError, ExecutionError, ExecutionReasonCode
from .evidence import termination_dir
from .process_probe import ProbeVerdict, ProcessProbeResult, probe_termination_identity
from .proofs import compute_termination_decision_id

TERMINATION_SCHEMA_VERSION: Final[int] = 2
TERMINATION_MAX_BYTES: Final[int] = 65_536
DEFAULT_SIGTERM_GRACE_SECONDS: Final[float] = 10.0

_MAX_CAUSE_BYTES: Final[int] = 4_096
_MAX_SIGNAL_ATTEMPTS: Final[int] = 128
_FORBIDDEN_ADMISSION_RANK: Final[int] = 40
_DECISION_ID_RE: Final[re.Pattern[str]] = re.compile(r"^term-[0-9a-f]{48}\Z", re.ASCII)
_TEMP_FILE_RE: Final[re.Pattern[str]] = re.compile(r"^\.term-[0-9a-f]{48}\.json\.[0-9a-f]{32}\.tmp\Z", re.ASCII)
_SIGNAL_NAMES: Final[frozenset[str]] = frozenset({"SIGTERM", "SIGKILL"})
_SIGNAL_OUTCOMES: Final[frozenset[str]] = frozenset(get_args(SignalOutcome))
_IO_CORRUPT_ERRORS: Final[tuple[type[BaseException], ...]] = (
    storage_errors.SymlinkRejectedError,
    storage_errors.InvalidFileTypeError,
    storage_errors.RecordSizeError,
    storage_errors.StrictJsonError,
    UnicodeDecodeError,
)
SignalStepStatus: TypeAlias = Literal[
    "sigterm_sent",
    "sigkill_sent",
    "waiting_grace",
    "confirmed",
    "superseded",
    "deferred_lock_busy",
    "deferred_uncommitted",
    "deferred_unknown_probe",
    "invalid",
]
_STEP_STATUSES: Final[frozenset[str]] = frozenset(get_args(SignalStepStatus))
_OPT_TS: Final[tuple[str, ...]] = ("sigterm_sent_at", "sigkill_sent_at", "confirmed_at", "superseded_at")
_EVENT_TS_FIELDS: Final[tuple[str, ...]] = (*_OPT_TS, "shared_committed_at")
_NO_SIGNAL_FIELDS: Final[tuple[str, ...]] = (*_OPT_TS, "signal_attempts")
_DEFAULT_SIGTERM_DEADLINES: dict[tuple[Any, ...], float] = {}


class LocalAttemptControlLockRank(IntEnum):
    """Authoritative local lock-rank declaration for per-attempt termination control."""

    ATTEMPT_CONTROL = 60


class TerminationState(StrEnum):
    """Monotonic state machine for a persisted termination decision."""

    PENDING = "pending"
    SIGNAL_COMMITTED = "signal_committed"
    SIGTERM_SENT = "sigterm_sent"
    SIGKILL_SENT = "sigkill_sent"
    CONFIRMED = "confirmed"
    SUPERSEDED = "superseded"


class SharedCommitmentState(StrEnum):
    """Shared-authority commit gate required before delivering OS signals."""

    PENDING = "pending"
    COMMITTED = "committed"


_STATE_RULES: Final[dict[TerminationState, tuple[bool, tuple[str, ...], tuple[str, ...]]]] = {
    TerminationState.PENDING: (False, (), _NO_SIGNAL_FIELDS),
    TerminationState.SIGNAL_COMMITTED: (True, (), _NO_SIGNAL_FIELDS),
    TerminationState.SIGTERM_SENT: (True, ("sigterm_sent_at", "signal_attempts"), _OPT_TS[1:]),
    TerminationState.SIGKILL_SENT: (True, (*_OPT_TS[:2], "signal_attempts"), _OPT_TS[2:]),
    TerminationState.CONFIRMED: (True, ("confirmed_at",), ("superseded_at",)),
    TerminationState.SUPERSEDED: (False, ("superseded_at",), (*_OPT_TS[:3], "signal_attempts")),
}


def _reason(code: str) -> kernel.ReasonRef:
    return kernel.ReasonRef(EXECUTION_REASON_NAMESPACE, code)


def _require_type(value: object, expected: type[Any], field_name: str) -> Any:
    if type(value) is not expected:
        raise kernel.ValidationError("type_mismatch", f"{field_name} must be {expected.__name__}.")
    return value


def _validate_decision_id(decision_id: object) -> str:
    if type(decision_id) is not str or _DECISION_ID_RE.match(decision_id) is None:
        raise kernel.ValidationError("invalid_decision_id", f"decision_id must match term-<48-hex>: {decision_id!r}.")
    return decision_id


def _corrupt(message: str, exc: BaseException | None = None) -> EvidenceCorruptError:
    return EvidenceCorruptError(
        ExecutionReasonCode.EVIDENCE_CORRUPT.value,
        message if exc is None else f"{message}: {exc}",
        reason=ExecutionReasonCode.EVIDENCE_CORRUPT.to_ref(),
    )


def _monotonic_ts(candidate_utc: str, floor_utc: str) -> str:
    return candidate_utc if kernel.parse_utc_strict(candidate_utc) >= kernel.parse_utc_strict(floor_utc) else floor_utc


def _require_order(later: str, earlier: str, label: str) -> None:
    if kernel.parse_utc_strict(later) < kernel.parse_utc_strict(earlier):
        raise kernel.ValidationError("non_monotonic_timestamp", f"{label} violates monotonic order.")


@dataclass(frozen=True, slots=True)
class SignalAttemptRecord:
    """Immutable record of one OS signal delivery attempt."""

    signal_name: Literal["SIGTERM", "SIGKILL"]
    sent_at: str
    outcome: str
    reason: str | None = None

    def __post_init__(self) -> None:
        if type(self.signal_name) is not str or self.signal_name not in _SIGNAL_NAMES:
            raise kernel.ValidationError("invalid_signal_name", f"invalid signal_name: {self.signal_name!r}.")
        kernel.parse_utc_strict(self.sent_at)
        if type(self.outcome) is not str or self.outcome not in _SIGNAL_OUTCOMES:
            raise kernel.ValidationError("invalid_signal_outcome", f"invalid signal outcome: {self.outcome!r}.")
        if self.reason is not None:
            kernel.require_bounded_utf8(self.reason, "reason", max_bytes=_MAX_CAUSE_BYTES, reject_control=False)

    def to_dict(self) -> dict[str, Any]:
        return {item.name: getattr(self, item.name) for item in fields(self)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SignalAttemptRecord:
        m = require_mapping_exact_keys(data, tuple(f.name for f in fields(cls)), record_type="signal_attempt")
        return cls(**m)


def _parse_enum(enum_cls: type[TerminationState] | type[SharedCommitmentState], value: object, name: str) -> Any:
    if type(value) is not str:
        raise kernel.ValidationError("expected_str", f"{name} must be str.")
    try:
        return enum_cls(value)
    except ValueError as exc:
        raise kernel.ValidationError("invalid_enum_value", str(exc)) from exc


def _serialize_field(val: Any) -> Any:
    if isinstance(val, kernel.ProcessIdentity):
        return val.to_mapping()
    if isinstance(val, tuple):
        return [rec.to_dict() for rec in val]
    return val.value if hasattr(val, "value") else val


_FIELD_SPECS: Final[dict[str, tuple[type[Any], Callable[[Any], Any]]]] = {
    "project_id": (kernel.ProjectId, kernel.ProjectId),
    "binding_gen": (kernel.Incarnation, kernel.Incarnation),
    "acquisition_id": (kernel.AcquisitionId, kernel.AcquisitionId),
    "task_id": (kernel.TaskId, kernel.TaskId),
    "attempt_id": (kernel.AttemptId, kernel.AttemptId.parse),
    "fencing_token": (kernel.FencingToken, kernel.FencingToken),
    "process_identity": (kernel.ProcessIdentity, kernel.ProcessIdentity.from_mapping),
    "state": (TerminationState, lambda v: _parse_enum(TerminationState, v, "state")),
    "shared_commitment": (SharedCommitmentState, lambda v: _parse_enum(SharedCommitmentState, v, "shared_commitment")),
}


def _first_delivered(attempts: tuple[SignalAttemptRecord, ...], sig_name: str, sent_at: str | None) -> int:
    if sent_at is None:
        if any(item.signal_name == sig_name for item in attempts):
            raise kernel.ValidationError("invalid_termination_state", f"{sig_name} record requires timestamp.")
        return -1
    hits = [(i, r.sent_at) for i, r in enumerate(attempts) if r.signal_name == sig_name and r.outcome == "delivered"]
    if not hits or kernel.parse_utc_strict(hits[0][1]) != kernel.parse_utc_strict(sent_at):
        raise kernel.ValidationError("invalid_termination_state", f"delivered {sig_name} must match timestamp.")
    return hits[0][0]


def _validate_state_invariants(decision: TerminationDecision) -> None:
    committed = decision.shared_commitment is SharedCommitmentState.COMMITTED
    if committed != (decision.shared_committed_at is not None):
        raise kernel.ValidationError("invalid_shared_commitment", "shared_committed_at must match shared_commitment.")
    must_commit, required, forbidden = _STATE_RULES[decision.state]
    if (
        committed != must_commit
        or any(not getattr(decision, n) for n in required)
        or any(getattr(decision, n) for n in forbidden)
    ):
        raise kernel.ValidationError("invalid_termination_state", f"invalid fields for {decision.state.value!r}.")
    for later, earlier, label in (
        (decision.shared_committed_at, decision.created_at, "shared_committed_at"),
        (decision.sigterm_sent_at, decision.shared_committed_at, "sigterm_sent_at"),
        (decision.sigkill_sent_at, decision.sigterm_sent_at, "sigkill_sent_at"),
        (decision.superseded_at, decision.created_at, "superseded_at"),
    ):
        if later is not None and earlier is not None:
            _require_order(later, earlier, label)
    prev_ts = decision.shared_committed_at or decision.created_at
    for rec in decision.signal_attempts:
        _require_order(rec.sent_at, prev_ts, "signal_attempts.sent_at")
        _require_order(decision.updated_at, rec.sent_at, "updated_at")
        prev_ts = rec.sent_at
    if decision.state is TerminationState.CONFIRMED:
        _require_order(decision.confirmed_at or "", prev_ts, "confirmed_at")
    term_idx = _first_delivered(decision.signal_attempts, "SIGTERM", decision.sigterm_sent_at)
    kill_idx = _first_delivered(decision.signal_attempts, "SIGKILL", decision.sigkill_sent_at)
    if kill_idx >= 0 and (term_idx < 0 or term_idx >= kill_idx):
        raise kernel.ValidationError("invalid_termination_state", "delivered SIGKILL must follow delivered SIGTERM.")
    if decision.sigterm_sent_at is not None and decision.sigkill_sent_at is not None:
        dt = kernel.parse_utc_strict(decision.sigkill_sent_at) - kernel.parse_utc_strict(decision.sigterm_sent_at)
        if dt.total_seconds() < decision.grace_seconds:
            raise kernel.ValidationError("invalid_termination_state", "sigkill_sent_at precedes SIGTERM grace period.")


@dataclass(frozen=True, slots=True)
class TerminationDecision:
    """Mutable-on-disk, monotonic per-attempt termination decision (``schema_version=2``)."""

    decision_id: str
    project_id: kernel.ProjectId
    binding_gen: kernel.Incarnation
    acquisition_id: kernel.AcquisitionId
    task_id: kernel.TaskId
    attempt_id: kernel.AttemptId
    fencing_token: kernel.FencingToken
    cause: str
    process_identity: kernel.ProcessIdentity
    state: TerminationState
    shared_commitment: SharedCommitmentState
    grace_seconds: float
    created_at: str
    updated_at: str
    sigterm_sent_at: str | None = None
    sigkill_sent_at: str | None = None
    confirmed_at: str | None = None
    superseded_at: str | None = None
    shared_committed_at: str | None = None
    signal_attempts: tuple[SignalAttemptRecord, ...] = ()
    schema_version: int = TERMINATION_SCHEMA_VERSION
    kind: Literal["termination_decision"] = "termination_decision"

    def __post_init__(self) -> None:
        if kernel.require_strict_int(self.schema_version, "schema_version") != TERMINATION_SCHEMA_VERSION:
            raise kernel.ValidationError("unsupported_schema_version", f"expected {TERMINATION_SCHEMA_VERSION}.")
        if type(self.kind) is not str or self.kind != "termination_decision":
            raise kernel.ValidationError("invalid_termination_kind", f"unexpected kind: {self.kind!r}.")
        _validate_decision_id(self.decision_id)
        for name, (expected, _) in _FIELD_SPECS.items():
            _require_type(getattr(self, name), expected, name)
        if self.attempt_id.task_id != self.task_id:
            raise kernel.ValidationError("attempt_task_mismatch", "attempt_id must belong to task_id.")
        kernel.require_bounded_utf8(self.cause, "cause", max_bytes=_MAX_CAUSE_BYTES, reject_control=False)
        expected_id = compute_termination_decision_id(
            project_id=self.project_id,
            binding_gen=self.binding_gen,
            acquisition_id=self.acquisition_id,
            task_id=self.task_id,
            attempt_id=self.attempt_id,
            fencing_token=self.fencing_token,
            cause=self.cause,
        )
        if self.decision_id != expected_id:
            raise kernel.ValidationError("decision_id_mismatch", f"expected {expected_id!r}, got {self.decision_id!r}.")
        object.__setattr__(
            self, "grace_seconds", kernel.require_finite_float(self.grace_seconds, "grace_seconds", min_value=0.0)
        )
        _require_order(self.updated_at, self.created_at, "updated_at")
        for field_name in _EVENT_TS_FIELDS:
            if (ts := getattr(self, field_name)) is not None:
                _require_order(self.updated_at, ts, field_name)
        if type(self.signal_attempts) is not tuple or len(self.signal_attempts) > _MAX_SIGNAL_ATTEMPTS:
            raise kernel.ValidationError("invalid_signal_attempts", "signal_attempts must be a bounded tuple.")
        for item in self.signal_attempts:
            _require_type(item, SignalAttemptRecord, "signal_attempts[]")
        _validate_state_invariants(self)

    def to_dict(self) -> dict[str, Any]:
        return {item.name: _serialize_field(getattr(self, item.name)) for item in fields(self)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TerminationDecision:
        try:
            m = require_mapping_exact_keys(data, tuple(f.name for f in fields(cls)), record_type="termination_decision")
            raw_attempts = m["signal_attempts"]
            if type(raw_attempts) is not list:
                raise kernel.ValidationError("expected_list", "signal_attempts must be a JSON list.")
            parsed = {k: _FIELD_SPECS[k][1](v) if k in _FIELD_SPECS else v for k, v in m.items()}
            parsed["signal_attempts"] = tuple(SignalAttemptRecord.from_dict(item) for item in raw_attempts)
            return cls(**parsed)
        except (kernel.ValidationError, storage_errors.StrictJsonError, storage_errors.RecordSizeError) as exc:
            raise _corrupt("invalid termination_decision record", exc) from exc


@dataclass(frozen=True, slots=True)
class SignalStepOutcome:
    """Result of one ``step_termination_signal`` evaluation."""

    status: SignalStepStatus
    decision: TerminationDecision | None
    reason: kernel.ReasonRef | None = None

    def __post_init__(self) -> None:
        if type(self.status) is not str or self.status not in _STEP_STATUSES:
            raise kernel.ValidationError("invalid_step_status", f"unexpected status: {self.status!r}.")
        if self.decision is not None:
            _require_type(self.decision, TerminationDecision, "decision")
        if self.reason is not None:
            _require_type(self.reason, kernel.ReasonRef, "reason")


def attempt_control_lock_path(machine_root: Path, project_id: kernel.ProjectId, attempt_id: kernel.AttemptId) -> Path:
    """Return ``<machine_root>/locks/attempt-control-<project_id>-<attempt_id>.lock``."""
    if not isinstance(machine_root, Path):
        raise kernel.ValidationError("invalid_path", "machine_root must be a Path.")
    _require_type(project_id, kernel.ProjectId, "project_id")
    _require_type(attempt_id, kernel.AttemptId, "attempt_id")
    return machine_root / "locks" / f"attempt-control-{project_id.value}-{attempt_id.value}.lock"


def attempt_control_lock_key(machine_root: Path, project_id: kernel.ProjectId, attempt_id: kernel.AttemptId) -> LockKey:
    """Return the local ``LockKey`` at rank ``ATTEMPT_CONTROL(60)``."""
    path = attempt_control_lock_path(machine_root, project_id, attempt_id)
    return LockKey(domain="local", rank=int(LocalAttemptControlLockRank.ATTEMPT_CONTROL), path=path)


def termination_decision_path(
    machine_root: Path, project_id: kernel.ProjectId, attempt_id: kernel.AttemptId, decision_id: str
) -> Path:
    """Return validated path ``<termination_dir>/<decision_id>.json``."""
    return termination_dir(machine_root, project_id, attempt_id) / f"{_validate_decision_id(decision_id)}.json"


def _verify_location(
    decision: TerminationDecision, project_id: kernel.ProjectId, attempt_id: kernel.AttemptId, decision_id: str
) -> None:
    if (decision.project_id, decision.attempt_id, decision.decision_id) != (project_id, attempt_id, decision_id):
        raise _corrupt(f"termination decision identity mismatch at {project_id.value}/{attempt_id.value}/{decision_id}")


def _persist(path: Path, decision: TerminationDecision, storage: DurableStore) -> TerminationDecision:
    storage.atomic_replace_json(path, decision.to_dict(), max_bytes=TERMINATION_MAX_BYTES)
    return decision


def _confirm(
    path: Path, decision: TerminationDecision, now_utc: str, storage: DurableStore, reason: kernel.ReasonRef | None
) -> SignalStepOutcome:
    ts = _monotonic_ts(now_utc, decision.updated_at)
    confirmed = replace(decision, state=TerminationState.CONFIRMED, confirmed_at=ts, updated_at=ts)
    return SignalStepOutcome("confirmed", _persist(path, confirmed, storage), reason)


@contextmanager
def _acquire_control_lock(
    locks: LockHierarchy, root: Path, project_id: kernel.ProjectId, attempt_id: kernel.AttemptId, *, blocking: bool
) -> Iterator[LockAcquisition]:
    if any(k.domain == "local" and k.rank == _FORBIDDEN_ADMISSION_RANK for k, _ in locks.held_locks()):
        raise storage_errors.LockOrderViolationError("bidirectional_lock_forbidden: local rank 40 -> 60 is forbidden")
    with locks.exclusive(attempt_control_lock_key(root, project_id, attempt_id), blocking=blocking, create=True) as acq:
        yield acq


def _update_under_lock(
    machine_root: Path,
    project_id: kernel.ProjectId,
    attempt_id: kernel.AttemptId,
    decision_id: str,
    event_ts: str,
    locks: LockHierarchy,
    storage: DurableStore,
    blocking: bool,
    transition: Callable[[TerminationDecision, str], TerminationDecision | None],
) -> TerminationDecision | None:
    kernel.parse_utc_strict(event_ts)
    path = termination_decision_path(machine_root, project_id, attempt_id, decision_id)
    with _acquire_control_lock(locks, machine_root, project_id, attempt_id, blocking=blocking) as acq:
        if not acq.acquired:
            return None
        decision = read_termination_decision(path, storage=storage)
        _verify_location(decision, project_id, attempt_id, decision_id)
        updated = transition(decision, _monotonic_ts(event_ts, decision.updated_at))
        return decision if updated is None else _persist(path, updated, storage)


def read_termination_decision(path: Path, *, storage: DurableStore) -> TerminationDecision:
    """Read and strictly validate a persisted ``TerminationDecision`` file."""
    if not isinstance(path, Path):
        raise kernel.ValidationError("invalid_path", "path must be a Path.")
    try:
        raw = storage.read_json_limited(path, max_bytes=TERMINATION_MAX_BYTES, record_type="termination_decision")
    except _IO_CORRUPT_ERRORS as exc:
        raise _corrupt(f"failed to read termination decision {path}", exc) from exc
    decision = TerminationDecision.from_dict(raw)
    if path.name != f"{decision.decision_id}.json":
        raise _corrupt(f"termination filename {path.name!r} does not match {decision.decision_id!r}")
    return decision


def list_termination_decisions(
    machine_root: Path, project_id: kernel.ProjectId, attempt_id: kernel.AttemptId, *, storage: DurableStore
) -> tuple[TerminationDecision, ...]:
    """Scan ``termination/`` safely with ``O_NOFOLLOW`` and return sorted decisions."""
    t_dir = termination_dir(machine_root, project_id, attempt_id)
    decisions: list[TerminationDecision] = []
    try:
        with open_directory_nofollow(t_dir) as dir_fd, os.scandir(dir_fd) as entries:
            for entry in entries:
                name = entry.name
                if _TEMP_FILE_RE.match(name) is not None:
                    try:
                        st = entry.stat(follow_symlinks=False)
                    except FileNotFoundError:
                        continue
                    if stat.S_ISREG(st.st_mode):
                        continue
                if not name.endswith(".json") or _DECISION_ID_RE.match(name[:-5]) is None:
                    raise _corrupt(f"unexpected entry in termination directory: {name!r}")
                raw = storage.read_json_limited_at(
                    dir_fd, name, max_bytes=TERMINATION_MAX_BYTES, record_type="termination_decision"
                )
                decision = TerminationDecision.from_dict(raw)
                _verify_location(decision, project_id, attempt_id, name[:-5])
                decisions.append(decision)
    except FileNotFoundError:
        return ()
    except _IO_CORRUPT_ERRORS as exc:
        raise _corrupt(f"failed to scan termination directory {t_dir}", exc) from exc
    decisions.sort(key=lambda item: (kernel.parse_utc_strict(item.created_at), item.decision_id))
    return tuple(decisions)


def create_or_load_termination_decision(
    machine_root: Path,
    *,
    project_id: kernel.ProjectId,
    binding_gen: kernel.Incarnation,
    acquisition_id: kernel.AcquisitionId,
    task_id: kernel.TaskId,
    attempt_id: kernel.AttemptId,
    fencing_token: kernel.FencingToken,
    cause: str,
    process_identity: kernel.ProcessIdentity,
    grace_seconds: float = DEFAULT_SIGTERM_GRACE_SECONDS,
    now_utc: str | None = None,
    locks: LockHierarchy,
    storage: DurableStore,
    blocking: bool = False,
) -> tuple[TerminationDecision | None, bool]:
    """Create or idempotently load a termination decision under ``ATTEMPT_CONTROL(60)``."""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ") if now_utc is None else now_utc
    id_args: dict[str, Any] = {
        "project_id": project_id,
        "binding_gen": binding_gen,
        "acquisition_id": acquisition_id,
        "task_id": task_id,
        "attempt_id": attempt_id,
        "fencing_token": fencing_token,
        "cause": cause,
    }
    decision_id = compute_termination_decision_id(**id_args)
    if process_identity.wrapper_pid is None or process_identity.wrapper_start_ticks is None:
        raise kernel.ValidationError(
            "wrapper_identity_missing",
            "wrapper_pid and wrapper_start_ticks are required for termination decisions.",
        )
    candidate = TerminationDecision(
        decision_id=decision_id,
        process_identity=process_identity,
        state=TerminationState.PENDING,
        shared_commitment=SharedCommitmentState.PENDING,
        grace_seconds=grace_seconds,
        created_at=ts,
        updated_at=ts,
        **id_args,
    )
    path = termination_decision_path(machine_root, project_id, attempt_id, decision_id)
    with _acquire_control_lock(locks, machine_root, project_id, attempt_id, blocking=blocking) as acq:
        if not acq.acquired:
            return None, False
        try:
            existing = read_termination_decision(path, storage=storage)
        except FileNotFoundError:
            storage.ensure_directory(path.parent, sync_parent=True)
            storage.create_if_absent_json(path, candidate.to_dict(), max_bytes=TERMINATION_MAX_BYTES)
            return candidate, True
        _verify_location(existing, project_id, attempt_id, decision_id)
        if (existing.process_identity, existing.grace_seconds) != (candidate.process_identity, candidate.grace_seconds):
            raise ExecutionError("termination_decision_conflict", f"decision {decision_id} conflicts.")
        return existing, False


def mark_termination_shared_committed(
    machine_root: Path,
    *,
    project_id: kernel.ProjectId,
    attempt_id: kernel.AttemptId,
    decision_id: str,
    committed_at: str,
    locks: LockHierarchy,
    storage: DurableStore,
    blocking: bool = False,
) -> TerminationDecision | None:
    """Monotonically advance ``pending -> signal_committed`` once shared ``#9`` commits."""

    def _apply(d: TerminationDecision, ts: str) -> TerminationDecision | None:
        if d.state is TerminationState.SUPERSEDED:
            raise ExecutionError("termination_state_conflict", f"cannot commit superseded decision {decision_id}.")
        if d.shared_commitment is SharedCommitmentState.COMMITTED:
            return None
        return replace(
            d,
            state=TerminationState.SIGNAL_COMMITTED,
            shared_commitment=SharedCommitmentState.COMMITTED,
            shared_committed_at=ts,
            updated_at=ts,
        )

    return _update_under_lock(
        machine_root, project_id, attempt_id, decision_id, committed_at, locks, storage, blocking, _apply
    )


def mark_termination_superseded(
    machine_root: Path,
    *,
    project_id: kernel.ProjectId,
    attempt_id: kernel.AttemptId,
    decision_id: str,
    superseded_at: str,
    locks: LockHierarchy,
    storage: DurableStore,
    blocking: bool = False,
) -> TerminationDecision | None:
    """Bypass an uncommitted ``pending`` decision to ``superseded`` on natural exit."""

    def _apply(d: TerminationDecision, ts: str) -> TerminationDecision | None:
        if d.state is TerminationState.SUPERSEDED:
            return None
        if d.state is not TerminationState.PENDING:
            raise ExecutionError("termination_state_conflict", f"cannot supersede decision {decision_id}.")
        return replace(d, state=TerminationState.SUPERSEDED, superseded_at=ts, updated_at=ts)

    return _update_under_lock(
        machine_root, project_id, attempt_id, decision_id, superseded_at, locks, storage, blocking, _apply
    )


def step_termination_signal(
    machine_root: Path,
    *,
    project_id: kernel.ProjectId,
    attempt_id: kernel.AttemptId,
    decision_id: str,
    now_utc: str,
    locks: LockHierarchy,
    storage: DurableStore,
    blocking: bool = False,
    probe_fn: Callable[[kernel.ProcessIdentity], ProcessProbeResult] = probe_termination_identity,
    signal_fn: Callable[[int, int], SignalOutcome] = signal_process_group,
    now_mono: float | None = None,
    sigterm_deadlines: MutableMapping[tuple[kernel.ProjectId, kernel.AttemptId, str], float] | None = None,
) -> SignalStepOutcome:
    """Advance one termination decision under ``ATTEMPT_CONTROL(60)`` with strict identity probing."""
    kernel.parse_utc_strict(now_utc)
    mono = time.monotonic() if now_mono is None else kernel.require_finite_float(now_mono, "now_mono")
    if sigterm_deadlines is not None:
        deadlines: MutableMapping[Any, float] = sigterm_deadlines
        dkey: Any = (project_id, attempt_id, decision_id)
    else:
        deadlines = _DEFAULT_SIGTERM_DEADLINES
        dkey = (os.path.normpath(os.fspath(machine_root)), project_id, attempt_id, decision_id)
    path = termination_decision_path(machine_root, project_id, attempt_id, decision_id)
    with _acquire_control_lock(locks, machine_root, project_id, attempt_id, blocking=blocking) as acq:
        if not acq.acquired:
            return SignalStepOutcome("deferred_lock_busy", None, _reason("attempt_control_lock_busy"))
        try:
            decision = read_termination_decision(path, storage=storage)
            _verify_location(decision, project_id, attempt_id, decision_id)
        except FileNotFoundError:
            return SignalStepOutcome("invalid", None, _reason("termination_decision_missing"))
        except EvidenceCorruptError as exc:
            return SignalStepOutcome("invalid", None, exc.reason)

        if decision.state in (TerminationState.CONFIRMED, TerminationState.SUPERSEDED):
            deadlines.pop(dkey, None)
            return SignalStepOutcome(decision.state.value, decision)  # type: ignore[arg-type]
        if (
            decision.shared_commitment is not SharedCommitmentState.COMMITTED
            or decision.state is TerminationState.PENDING
        ):
            return SignalStepOutcome("deferred_uncommitted", decision, _reason("termination_signal_uncommitted"))

        pi = decision.process_identity
        if pi.wrapper_pid is None or pi.wrapper_start_ticks is None:
            return SignalStepOutcome("invalid", decision, _reason("wrapper_identity_missing"))

        probe = probe_fn(pi)
        if type(probe) is not ProcessProbeResult:
            return SignalStepOutcome("invalid", decision, _reason("probe_result_invalid"))
        if probe.verdict is ProbeVerdict.ABSENT:
            deadlines.pop(dkey, None)
            return _confirm(path, decision, now_utc, storage, probe.reason)
        if probe.verdict is ProbeVerdict.UNKNOWN:
            return SignalStepOutcome("deferred_unknown_probe", decision, probe.reason)

        if decision.state is TerminationState.SIGTERM_SENT:
            deadline = deadlines.get(dkey)
            if deadline is None:
                deadlines[dkey] = mono + decision.grace_seconds
                return SignalStepOutcome("waiting_grace", decision)
            if mono < deadline:
                return SignalStepOutcome("waiting_grace", decision)
        signum = signal.SIGTERM if decision.state is TerminationState.SIGNAL_COMMITTED else signal.SIGKILL
        outcome = signal_fn(pi.process_group_id, int(signum))
        if outcome not in _SIGNAL_OUTCOMES:
            return SignalStepOutcome("invalid", decision, _reason("signal_outcome_invalid"))
        if outcome == "absent_or_mismatch":
            recheck = probe_fn(pi)
            if type(recheck) is ProcessProbeResult and recheck.verdict is ProbeVerdict.ABSENT:
                deadlines.pop(dkey, None)
                return _confirm(path, decision, now_utc, storage, recheck.reason)
            return SignalStepOutcome("deferred_unknown_probe", decision, _reason("signal_absent_or_mismatch"))
        if outcome != "delivered":
            return SignalStepOutcome("invalid", decision, _reason(f"signal_{outcome}"))

        ts = _monotonic_ts(now_utc, decision.updated_at)
        is_term = signum is signal.SIGTERM
        if not is_term and decision.sigterm_sent_at is not None:
            min_kill_dt = kernel.parse_utc_strict(decision.sigterm_sent_at) + timedelta(seconds=decision.grace_seconds)
            ts = _monotonic_ts(ts, min_kill_dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ"))
        sig_name: Literal["SIGTERM", "SIGKILL"] = "SIGTERM" if is_term else "SIGKILL"
        status: SignalStepStatus = "sigterm_sent" if is_term else "sigkill_sent"
        next_state = TerminationState.SIGTERM_SENT if is_term else TerminationState.SIGKILL_SENT
        ts_field = (
            {"sigterm_sent_at": ts}
            if is_term
            else {
                "sigkill_sent_at": ts if decision.state is TerminationState.SIGTERM_SENT else decision.sigkill_sent_at
            }
        )
        if len(decision.signal_attempts) < _MAX_SIGNAL_ATTEMPTS:
            rec = SignalAttemptRecord(signal_name=sig_name, sent_at=ts, outcome=outcome)
            with_rec = replace(
                decision, state=next_state, updated_at=ts, signal_attempts=(*decision.signal_attempts, rec), **ts_field
            )
            if (
                len(canonical_json_bytes(with_rec.to_dict(), record_type="termination_decision"))
                <= TERMINATION_MAX_BYTES
            ):
                persisted = _persist(path, with_rec, storage)
                if is_term:
                    deadlines[dkey] = mono + decision.grace_seconds
                return SignalStepOutcome(status, persisted)
        if decision.state is not TerminationState.SIGKILL_SENT:
            raise ExecutionError("termination_record_too_large", f"cannot record {sig_name} within byte limit.")
        return SignalStepOutcome(status, _persist(path, replace(decision, updated_at=ts), storage))


__all__ = (
    "DEFAULT_SIGTERM_GRACE_SECONDS",
    "TERMINATION_MAX_BYTES",
    "TERMINATION_SCHEMA_VERSION",
    "LocalAttemptControlLockRank",
    "SharedCommitmentState",
    "SignalAttemptRecord",
    "SignalStepOutcome",
    "SignalStepStatus",
    "TerminationDecision",
    "TerminationState",
    "attempt_control_lock_key",
    "attempt_control_lock_path",
    "create_or_load_termination_decision",
    "list_termination_decisions",
    "mark_termination_shared_committed",
    "mark_termination_superseded",
    "read_termination_decision",
    "step_termination_signal",
    "termination_decision_path",
)
