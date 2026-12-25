"""Bounded local ``progress.json`` mailbox reader with int64 overflow latching.

Pure L3 leaf: imports only stdlib, ``..kernel``, ``..storage``, and ``.telemetry``.
Never imports ``app``, ``app.progress``, ``isolation``, ``execution``, ``project``,
``projections``, or ``machine``.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final, TypeAlias

from qqtools.qexp._wire_v3 import validate_payload_v3

from .. import kernel as _k
from .. import storage as _s
from ..storage.codec import freeze_json_value
from .telemetry import AgentReasonCode, FaultStore, agent_reason

PROGRESS_SEQ_STRIDE: Final[int] = 1_000_000_000
MAX_SIGNED_INT64: Final[int] = (1 << 63) - 1
PROGRESS_MAILBOX_SDK_MAX_BYTES: Final[int] = 8_192
PROGRESS_MAILBOX_READ_MAX_BYTES: Final[int] = PROGRESS_MAILBOX_SDK_MAX_BYTES
PROGRESS_BATCH_LIMIT: Final[int] = 4
PROGRESS_MAILBOX_FILENAME: Final[str] = "progress.json"
_MAILBOX_MAX_JSON_DEPTH: Final[int] = 16

AttemptKey: TypeAlias = tuple[_k.ProjectId, _k.AttemptId]
_ISOLATED_ERRORS = (
    OSError,
    _s.SymlinkRejectedError,
    _s.RecordSizeError,
    _s.InvalidFileTypeError,
    _s.StrictJsonError,
    _k.ValidationError,
)


def _default_utc_now() -> str:
    return _k.format_utc_seconds(datetime.now(timezone.utc))


def _check_ref_ids(project_id: object, task_id: object, attempt_id: object, token: object) -> None:
    ok = (type(project_id), type(task_id), type(attempt_id), type(token)) == (
        _k.ProjectId,
        _k.TaskId,
        _k.AttemptId,
        _k.FencingToken,
    )
    if not ok:
        raise _k.ValidationError("invalid_attempt_ref", "Invalid ProjectId/TaskId/AttemptId/FencingToken.")
    if attempt_id.task_id != task_id:
        raise _k.ValidationError("attempt_task_mismatch", "attempt_id must belong to task_id.")


def compute_progress_seq(startup_sequence: int, local_seq: int) -> int | None:
    """Return ``startup_sequence * 1_000_000_000 + local_seq`` or ``None`` on overflow/invalid input."""
    if type(startup_sequence) is not int or type(local_seq) is not int:
        return None
    if startup_sequence < 1 or local_seq < 0 or local_seq >= PROGRESS_SEQ_STRIDE:
        return None
    seq = startup_sequence * PROGRESS_SEQ_STRIDE + local_seq
    return None if seq > MAX_SIGNED_INT64 else seq


@dataclass(frozen=True, slots=True)
class LiveAttemptRef:
    """Reference to a live attempt whose local ``progress.json`` mailbox may be polled."""

    project_id: _k.ProjectId
    task_id: _k.TaskId
    attempt_id: _k.AttemptId
    fencing_token: _k.FencingToken
    mailbox_path: Path | None = None

    def __post_init__(self) -> None:
        _check_ref_ids(self.project_id, self.task_id, self.attempt_id, self.fencing_token)
        if self.mailbox_path is not None and not isinstance(self.mailbox_path, Path):
            raise _k.ValidationError("invalid_mailbox_path", "mailbox_path must be Path | None.")

    @property
    def attempt_key(self) -> AttemptKey:
        return (self.project_id, self.attempt_id)


@dataclass(frozen=True, slots=True)
class ProgressSample:
    """Validated monotonic progress sample read from a local ``progress.json``."""

    project_id: _k.ProjectId
    task_id: _k.TaskId
    attempt_id: _k.AttemptId
    fencing_token: _k.FencingToken
    progress_seq: int
    payload: Mapping[str, Any]
    local_seq: int
    observed_at: str
    mtime_ns: int = 0

    def __post_init__(self) -> None:
        _check_ref_ids(self.project_id, self.task_id, self.attempt_id, self.fencing_token)
        _k.require_strict_int(self.progress_seq, "progress_seq", min_value=0, max_value=MAX_SIGNED_INT64)
        _k.require_strict_int(self.local_seq, "local_seq", min_value=0, max_value=PROGRESS_SEQ_STRIDE - 1)
        _k.require_strict_int(self.mtime_ns, "mtime_ns", min_value=0)
        if type(self.observed_at) is not str or not self.observed_at:
            raise _k.ValidationError("invalid_observed_at", "observed_at must be a non-empty str.")
        try:
            frozen = freeze_json_value(self.payload, field_name="ProgressSample.payload")
        except _s.StrictJsonError as exc:
            raise _k.ValidationError("invalid_payload", f"ProgressSample.payload: {exc}") from exc
        object.__setattr__(self, "payload", frozen)


class ProgressMailboxReader:
    """Fair round-robin reader for ``progress.json`` mailboxes (``O_NOFOLLOW``, ``<= 8 KiB``)."""

    def __init__(
        self,
        paths: Any = None,
        *,
        startup_sequence: int,
        fault_store: FaultStore | None = None,
        store: _s.DurableStore | None = None,
        clock: Callable[[], str] | None = None,
    ) -> None:
        _k.require_strict_int(startup_sequence, "startup_sequence", min_value=1)
        if fault_store is not None and not isinstance(fault_store, FaultStore):
            raise _k.ValidationError("invalid_fault_store", "fault_store must be FaultStore | None.")
        if store is not None and not isinstance(store, _s.DurableStore):
            raise _k.ValidationError("invalid_durable_store", "store must be DurableStore | None.")
        if clock is not None and not callable(clock):
            raise _k.ValidationError("invalid_clock", "clock must be callable or None.")
        self._paths = paths
        self.startup_sequence = startup_sequence
        self._fault_store = fault_store
        self._codec = _s.StrictJsonCodec(max_depth=_MAILBOX_MAX_JSON_DEPTH)
        self._store = _s.DurableStore(codec=self._codec) if store is None else store
        self._clock = _default_utc_now if clock is None else clock
        self._cursor = 0
        self._last_local_seq: dict[AttemptKey, int] = {}
        self.halted_overflow_attempts: set[AttemptKey] = set()
        self.overflow_reasons: dict[AttemptKey, _k.ReasonRef] = {}
        self.last_errors: dict[AttemptKey, str] = {}

    @property
    def halted_overflow(self) -> bool:
        return bool(self.halted_overflow_attempts)

    def is_halted_overflow(self, key: AttemptKey | _k.ProjectId, attempt_id: _k.AttemptId | None = None) -> bool:
        return self._normalize_key(key, attempt_id) in self.halted_overflow_attempts

    def poll_batch(
        self, live_attempts: Sequence[LiveAttemptRef], *, limit: int = PROGRESS_BATCH_LIMIT
    ) -> tuple[ProgressSample, ...]:
        """Poll up to ``min(limit, PROGRESS_BATCH_LIMIT)`` attempts in fair round-robin order."""
        _k.require_strict_int(limit, "limit", min_value=1)
        count = len(live_attempts)
        if count == 0:
            return ()
        effective = min(limit, PROGRESS_BATCH_LIMIT, count)
        start = self._cursor % count
        self._cursor = (start + effective) % count
        observed_at = self._clock()
        samples: list[ProgressSample] = []
        for offset in range(effective):
            sample = self._poll_one(live_attempts[(start + offset) % count], observed_at=observed_at)
            if sample is not None:
                samples.append(sample)
        return tuple(samples)

    def forget_attempt(self, key: AttemptKey | _k.ProjectId, attempt_id: _k.AttemptId | None = None) -> None:
        """Clear per-attempt cursor, dedup, overflow latch, and error state."""
        resolved = self._normalize_key(key, attempt_id)
        for mapping in (self._last_local_seq, self.overflow_reasons, self.last_errors):
            mapping.pop(resolved, None)
        self.halted_overflow_attempts.discard(resolved)

    @staticmethod
    def _normalize_key(key: AttemptKey | _k.ProjectId, attempt_id: _k.AttemptId | None) -> AttemptKey:
        if attempt_id is not None and type(key) is _k.ProjectId and type(attempt_id) is _k.AttemptId:
            return (key, attempt_id)
        if type(key) is tuple and len(key) == 2 and type(key[0]) is _k.ProjectId and type(key[1]) is _k.AttemptId:
            return key
        raise _k.ValidationError("invalid_attempt_key", "Expected AttemptKey tuple or (ProjectId, AttemptId).")

    def _resolve_mailbox_path(self, ref: LiveAttemptRef) -> Path:
        if ref.mailbox_path is not None:
            return ref.mailbox_path
        attempt_dir_fn = getattr(self._paths, "attempt_evidence_dir", None)
        if callable(attempt_dir_fn):
            return Path(attempt_dir_fn(ref.project_id, ref.attempt_id)) / PROGRESS_MAILBOX_FILENAME
        root = getattr(self._paths, "root", None)
        if isinstance(root, Path):
            return root / "evidence" / ref.project_id.value / ref.attempt_id.value / PROGRESS_MAILBOX_FILENAME
        if isinstance(self._paths, Path):
            return self._paths / "evidence" / ref.project_id.value / ref.attempt_id.value / PROGRESS_MAILBOX_FILENAME
        raise _k.ValidationError("missing_mailbox_path", f"No mailbox path configured for {ref.attempt_id.value}.")

    def _latch_overflow(self, ref: LiveAttemptRef, local_seq: int, *, observed_at: str) -> None:
        key = ref.attempt_key
        reason = agent_reason(AgentReasonCode.PROGRESS_SEQ_OVERFLOW)
        self.halted_overflow_attempts.add(key)
        self.overflow_reasons[key] = reason
        self.last_errors[key] = reason.code
        if self._fault_store is not None:
            self._fault_store.record(
                code=AgentReasonCode.PROGRESS_SEQ_OVERFLOW,
                subject_key=f"{ref.project_id.value}:{ref.attempt_id.value}",
                source_revision=self.startup_sequence,
                observed_at=observed_at,
                details={"startup_sequence": self.startup_sequence, "local_seq": local_seq},
            )

    def _poll_one(self, ref: LiveAttemptRef, *, observed_at: str) -> ProgressSample | None:
        key = ref.attempt_key
        if key in self.halted_overflow_attempts:
            return None
        try:
            path = self._resolve_mailbox_path(ref)
            raw = self._store.read_bytes_limited(
                path, max_bytes=PROGRESS_MAILBOX_READ_MAX_BYTES, record_type="progress"
            )
            obj = self._codec.decode_object(raw, max_bytes=PROGRESS_MAILBOX_READ_MAX_BYTES, record_type="progress")
        except _ISOLATED_ERRORS as exc:
            self.last_errors[key] = type(exc).__name__
            return None
        raw_seq = obj.get("local_seq")
        if type(raw_seq) is not int or raw_seq < 0:
            self.last_errors[key] = "invalid_local_seq"
            return None
        if (progress_seq := compute_progress_seq(self.startup_sequence, raw_seq)) is None:
            self._latch_overflow(ref, raw_seq, observed_at=observed_at)
            return None
        try:
            normalized = validate_payload_v3(obj)
        except (ValueError, TypeError, OverflowError):
            self.last_errors[key] = "invalid_progress_v3"
            return None
        if (prev := self._last_local_seq.get(key)) is not None and raw_seq <= prev:
            return None
        try:
            mtime_ns = max(0, os.lstat(path).st_mtime_ns)
        except OSError:
            mtime_ns = 0
        self._last_local_seq[key] = raw_seq
        self.last_errors.pop(key, None)
        ids = (ref.project_id, ref.task_id, ref.attempt_id, ref.fencing_token)
        return ProgressSample(*ids, progress_seq, normalized, raw_seq, observed_at, mtime_ns)


__all__ = (
    "MAX_SIGNED_INT64",
    "PROGRESS_BATCH_LIMIT",
    "PROGRESS_MAILBOX_FILENAME",
    "PROGRESS_MAILBOX_READ_MAX_BYTES",
    "PROGRESS_MAILBOX_SDK_MAX_BYTES",
    "PROGRESS_SEQ_STRIDE",
    "AttemptKey",
    "LiveAttemptRef",
    "ProgressMailboxReader",
    "ProgressSample",
    "compute_progress_seq",
)
