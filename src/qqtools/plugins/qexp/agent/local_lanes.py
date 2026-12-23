"""Non-blocking local asynchronous write lanes for ``qexp.agent``.

Owns exactly two dedicated daemon worker threads with zero access to reactor
memory:
1. ``TelemetryWriter`` (``qexp-telemetry-writer``): 1-slot coalesced droppable
   writer enforcing strict monotonic ``sample_seq`` per channel, bounded
   rotating log writes, coverage-loss tracking, and bounded ``close()``.
2. ``LocalCommitLane`` (``qexp-local-commit-lane``): 1-thread serial durable CAS
   lane over ``machine.CapacityLedger`` forcing ``blocking=False``, at most one
   in-flight commit per ``CommitKey``, self-pipe wakeup, stall detection, and
   bounded ``stop()``.
"""

from __future__ import annotations

import copy
import errno
import os
import stat
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final, Literal

from ..isolation import BindingKey
from ..kernel import (
    AcquisitionId,
    BootId,
    Digest,
    Epoch,
    ExpectedRevision,
    InstanceId,
    OperationId,
    PrincipalCapabilities,
    ReasonRef,
    RequestId,
    Revision,
    TxId,
    ValidationError,
    require_finite_float,
    require_strict_bool,
    require_strict_int,
)
from ..machine import (
    BorrowGrant,
    BusyLockYield,
    CapacityLedger,
    GateCasConflict,
    GateNotFound,
    HandoffFenceSnapshot,
    IdleInstanceId,
    MachinePaths,
    OfferCasConflict,
    OfferNotFound,
    OfferReleased,
    PreemptibleActivated,
    PreemptibleActivateRejected,
    PreemptibleActivateRequest,
    PreemptiblePrepareCommitted,
    PreemptiblePrepareRejected,
    PreemptiblePrepareRequest,
    PreemptibleRetryReceipt,
    PreemptibleSendResult,
    PreemptibleTransitionCommitted,
    PreemptibleTransitionRejected,
    ProvisionalReserveRequest,
    RecordUnlinked,
    ReservationMatch,
    ReservedProvisional,
    ReserveRejected,
    ResponsibilityTransition,
    SendGateCommitted,
    TransitionApplied,
    TransitionCasConflict,
    TransitionNotFound,
    WaitingForIdleExit,
)
from ..storage import (
    MutationFence,
    MutationFenceError,
    RecordSizeError,
    StrictJsonError,
    atomic_replace_json,
    ensure_directory,
    fenced_mutations,
    read_json_limited,
)
from .state import CommitKey, DegradedAdmissionState, IdleCommitKey, InFlightLocalCommit, LocalCommitKind
from .telemetry import FAULTS_MAX_BYTES, HEALTH_MAX_BYTES, INSTANCE_MAX_BYTES, AgentReasonCode, agent_reason

TelemetryChannel = Literal["faults", "health", "instance", "idle_status", "log"]
SnapshotChannel = Literal["faults", "health", "instance", "idle_status"]
LocalCommitOutcome = Literal["committed", "conflict", "rejected", "busy_yield", "error"]
PreemptibleRevokeResult = Literal["definitely_unsent", "potentially_sent"]

IDLE_STATUS_MAX_BYTES: Final[int] = 65_536
_STATUS_SEQ_STRIDE: Final[int] = 1_000_000_000
_MAX_INT64: Final[int] = (1 << 63) - 1
_SNAPSHOT_CHANNELS: Final[tuple[SnapshotChannel, ...]] = ("faults", "health", "instance", "idle_status")
_MAX_LOG_QUEUE_ITEMS: Final[int] = 1_024
_MAX_LOG_QUEUE_BYTES: Final[int] = 1_048_576
_LOG_OPEN_FLAGS: Final[int] = (
    os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
)
_DEFAULT_LOG_MAX_BYTES: Final[int] = 10 * 1024 * 1024

_CHANNEL_COMMIT_COND = threading.Condition(threading.Lock())
_ACTIVE_WRITER_GEN: dict[Path, int] = {}
_CHANNEL_COMMITTED_SEQ: dict[Path, int] = {}
_CHANNEL_IN_REPLACE: dict[Path, int] = {}
_NEXT_WRITER_GEN: int = 0


def _lexical_path_key(path: Path) -> Path:
    return Path(os.path.normpath(os.fspath(path)))


def _make_wake_pipe() -> tuple[int, int]:
    if hasattr(os, "pipe2"):
        return os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
    r_fd, w_fd = os.pipe()
    os.set_blocking(r_fd, False)
    os.set_blocking(w_fd, False)
    os.set_inheritable(r_fd, False)
    os.set_inheritable(w_fd, False)
    return r_fd, w_fd


def _write_all_fd(fd: int, data: bytes) -> None:
    view = memoryview(data)
    offset = 0
    total = len(view)
    while offset < total:
        written = os.write(fd, view[offset:])
        if written <= 0:
            raise OSError(errno.EIO, f"os.write returned {written} before finishing {total} bytes")
        offset += written


def _bounded_log_line(line: str, max_bytes: int) -> bytes:
    encoded = (line if line.endswith("\n") else f"{line}\n").encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return encoded
    if max_bytes <= 1:
        return b"\n"
    return encoded[: max_bytes - 1] + b"\n"


def compose_monotonic_status_seq(startup_sequence: int, local_seq: int) -> int:
    """Compose a cross-restart monotonic signed-64-bit sequence for ``idle_status``."""
    require_strict_int(startup_sequence, "startup_sequence", min_value=1)
    require_strict_int(local_seq, "local_seq", min_value=1, max_value=_STATUS_SEQ_STRIDE - 1)
    seq = startup_sequence * _STATUS_SEQ_STRIDE + local_seq
    if seq > _MAX_INT64:
        raise ValidationError("status_seq_overflow", f"Composed status seq {seq} exceeds signed 64-bit range.")
    return seq


_GateState = Literal["open", "definitely_unsent", "sent", "uncertain"]


class PreemptibleGoGate:
    """One-shot volatile gate serializing ``try_revoke()`` with lock-held ``send_go()``."""

    def __init__(self, write_fd: int) -> None:
        require_strict_int(write_fd, "write_fd", min_value=0)
        os.set_blocking(write_fd, False)
        os.set_inheritable(write_fd, False)
        self._fd: int | None = write_fd
        self._lock = threading.Lock()
        self._state: _GateState = "open"

    def _close_fd_locked(self) -> None:
        fd, self._fd = self._fd, None
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass

    def try_revoke(self) -> PreemptibleRevokeResult:
        """Non-blocking revocation; contention or possible send returns ``'potentially_sent'``."""
        if not self._lock.acquire(blocking=False):
            return "potentially_sent"
        try:
            if self._state == "open":
                self._close_fd_locked()
                self._state = "definitely_unsent"
                return "definitely_unsent"
            if self._state == "definitely_unsent":
                return "definitely_unsent"
            return "potentially_sent"
        finally:
            self._lock.release()

    def send_go(self, *, deadline_mono: float | None = None) -> PreemptibleSendResult:
        """Non-blocking single ``b'G'`` byte write; contention fails closed as ``'uncertain'``."""
        if deadline_mono is not None:
            require_finite_float(deadline_mono, "deadline_mono", min_value=0.0)
        if not self._lock.acquire(blocking=False):
            return PreemptibleSendResult("uncertain", "gate_lock_contended")
        try:
            if self._state == "definitely_unsent":
                return PreemptibleSendResult("definitely_unsent", "revoked_before_go")
            if self._state in ("sent", "uncertain"):
                return PreemptibleSendResult("uncertain", "already_attempted")
            if deadline_mono is not None and time.monotonic() >= deadline_mono:
                self._close_fd_locked()
                self._state = "definitely_unsent"
                return PreemptibleSendResult("definitely_unsent", "deadline_expired_before_go")
            fd = self._fd
            if fd is None:
                self._state = "definitely_unsent"
                return PreemptibleSendResult("definitely_unsent", "fd_closed_before_go")
            try:
                written = os.write(fd, b"G")
            except (BlockingIOError, BrokenPipeError) as exc:
                self._close_fd_locked()
                self._state = "definitely_unsent"
                return PreemptibleSendResult("definitely_unsent", f"write_{type(exc).__name__}")
            except OSError as exc:
                self._close_fd_locked()
                self._state = "uncertain"
                return PreemptibleSendResult("uncertain", f"os_error_{exc.errno}")
            self._close_fd_locked()
            if written == 1:
                self._state = "sent"
                return PreemptibleSendResult("sent")
            self._state = "definitely_unsent"
            return PreemptibleSendResult("definitely_unsent", "short_write_zero")
        finally:
            self._lock.release()

    def close(self) -> None:
        """Idempotently close the gate pipe fd without downgrading ``'sent'`` or ``'uncertain'``."""
        with self._lock:
            self._close_fd_locked()
            if self._state == "open":
                self._state = "definitely_unsent"


class TelemetryWriter:
    """Single-slot coalesced droppable telemetry writer with strict monotonic ``sample_seq``."""

    def __init__(
        self,
        paths: MachinePaths,
        *,
        log_path: Path | None = None,
        log_max_bytes: int = _DEFAULT_LOG_MAX_BYTES,
        wake_callback: Callable[[], None] | None = None,
    ) -> None:
        if not isinstance(paths, MachinePaths):
            raise ValidationError("invalid_machine_paths", f"Expected MachinePaths, got {type(paths).__name__}.")
        if log_path is not None and not isinstance(log_path, Path):
            raise ValidationError("invalid_log_path", f"Expected Path | None, got {type(log_path).__name__}.")
        require_strict_int(log_max_bytes, "log_max_bytes", min_value=1)
        if wake_callback is not None and not callable(wake_callback):
            raise ValidationError("invalid_wake_callback", "wake_callback must be callable or None.")

        self._paths = paths
        self._diag_key = _lexical_path_key(paths.diagnostics_dir)
        self._targets: dict[SnapshotChannel, tuple[Path, int]] = {
            "faults": (paths.diagnostics_faults_file, FAULTS_MAX_BYTES),
            "health": (paths.diagnostics_health_file, HEALTH_MAX_BYTES),
            "instance": (paths.diagnostics_instance_file, INSTANCE_MAX_BYTES),
            "idle_status": (paths.idle_job_status_file, IDLE_STATUS_MAX_BYTES),
        }
        self._target_keys: dict[SnapshotChannel, Path] = {
            ch: _lexical_path_key(target_path) for ch, (target_path, _) in self._targets.items()
        }
        self._log_path = log_path
        self._log_max_bytes = log_max_bytes
        self._wake_callback = wake_callback

        self._cond = threading.Condition(threading.Lock())
        self._pending: dict[SnapshotChannel, tuple[int, dict[str, Any]]] = {}
        self._in_flight_seq: dict[SnapshotChannel, int] = {}
        self._last_published_seq: dict[SnapshotChannel, int] = {}
        self._next_channel_idx = 0
        self._consecutive_snapshots = 0
        self._log_queue: deque[bytes] = deque()
        self._log_queue_bytes = 0
        self._coverage_loss_count = 0
        self._coverage_loss_channels: set[str] = set()
        self._stop = False
        self._retired = False

        global _NEXT_WRITER_GEN
        with _CHANNEL_COMMIT_COND:
            _NEXT_WRITER_GEN += 1
            self._generation = _NEXT_WRITER_GEN
            _ACTIVE_WRITER_GEN[self._diag_key] = self._generation
            _CHANNEL_COMMIT_COND.notify_all()

        self._thread = threading.Thread(
            target=self._run,
            name="qexp-telemetry-writer",
            daemon=True,
        )
        self._thread.start()

    def publish_coalesced(
        self,
        channel: SnapshotChannel,
        sample_seq: int,
        snapshot: Mapping[str, Any],
    ) -> None:
        """Non-blocking O(1) slot update rejecting stale or non-monotonic ``sample_seq``."""
        if channel not in self._targets:
            raise ValidationError(
                "invalid_telemetry_channel",
                f"Expected snapshot channel in {_SNAPSHOT_CHANNELS}, got {channel!r}.",
            )
        require_strict_int(sample_seq, "sample_seq", min_value=1)
        if not isinstance(snapshot, Mapping):
            raise ValidationError("invalid_snapshot", f"snapshot must be a Mapping, got {type(snapshot).__name__}.")
        if channel == "idle_status":
            if "idle_job_status" not in snapshot:
                raise ValidationError(
                    "missing_idle_job_status",
                    "idle_status snapshot requires an 'idle_job_status' mapping envelope.",
                )
            inner = snapshot["idle_job_status"]
            if not isinstance(inner, Mapping):
                raise ValidationError("invalid_idle_job_status", f"Expected Mapping, got {type(inner).__name__}.")
            if "sample_seq" in inner:
                raise ValidationError("idle_job_status_writer_metadata_forbidden", "sample_seq forbidden in inner.")
            copied = copy.deepcopy(dict(snapshot))
        else:
            copied = dict(snapshot)
        if "sample_seq" in copied:
            snap_seq = copied["sample_seq"]
            if type(snap_seq) is not int or snap_seq != sample_seq:
                raise ValidationError(
                    "sample_seq_mismatch",
                    "snapshot sample_seq disagrees with publish sample_seq",
                )
        else:
            copied["sample_seq"] = sample_seq

        with self._cond:
            if self._stop:
                return
            last_pub = self._last_published_seq.get(channel, 0)
            in_flight = self._in_flight_seq.get(channel, 0)
            if sample_seq <= last_pub or sample_seq <= in_flight:
                return
            existing = self._pending.get(channel)
            if existing is not None:
                pending_seq, _ = existing
                if sample_seq <= pending_seq:
                    return
                self._coverage_loss_count += 1
                self._coverage_loss_channels.add(channel)
            self._pending[channel] = (sample_seq, copied)
            self._cond.notify()

    def append_log(self, line: str) -> None:
        """Append a log line into the bounded non-blocking writer buffer."""
        if type(line) is not str:
            raise ValidationError("invalid_log_line", f"line must be str, got {type(line).__name__}.")
        if self._log_path is None:
            return
        encoded = _bounded_log_line(line, self._log_max_bytes)

        with self._cond:
            if self._stop:
                return
            if len(encoded) > _MAX_LOG_QUEUE_BYTES:
                self._coverage_loss_count += 1
                self._coverage_loss_channels.add("log")
                return
            dropped = False
            while self._log_queue and (
                len(self._log_queue) >= _MAX_LOG_QUEUE_ITEMS
                or self._log_queue_bytes + len(encoded) > _MAX_LOG_QUEUE_BYTES
            ):
                removed = self._log_queue.popleft()
                self._log_queue_bytes -= len(removed)
                dropped = True
            if dropped:
                self._coverage_loss_count += 1
                self._coverage_loss_channels.add("log")
            self._log_queue.append(encoded)
            self._log_queue_bytes += len(encoded)
            self._cond.notify()

    def coverage_loss_snapshot(self) -> tuple[int, frozenset[str]]:
        """Return ``(coverage_loss_count, coverage_loss_channels)``."""
        with self._cond:
            return (self._coverage_loss_count, frozenset(self._coverage_loss_channels))

    def has_pending_snapshots(self, channels: tuple[SnapshotChannel, ...] | None = None) -> bool:
        """Return True when any specified telemetry snapshot channel holds an unpopped pending write."""
        with self._cond:
            if channels is None:
                return bool(self._pending)
            return any(ch in self._pending for ch in channels)

    def flush_channel(
        self,
        channel: SnapshotChannel,
        target_seq: int,
        *,
        budget_s: float,
    ) -> tuple[float, bool]:
        """Wait up to ``budget_s`` for ``channel`` to publish ``>= target_seq``."""
        deadline = time.monotonic() + max(0.0, budget_s)
        while self._thread.is_alive():
            with self._cond:
                pending = self._pending.get(channel)
                in_flight = self._in_flight_seq.get(channel, 0)
                published = self._last_published_seq.get(channel, 0)
            if published >= target_seq or (pending is None and in_flight < target_seq):
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                break
            time.sleep(min(0.005, remaining))
        with self._cond:
            published = self._last_published_seq.get(channel, 0)
        return max(0.0, deadline - time.monotonic()), published >= target_seq

    def close(self, *, timeout_s: float = 0.3) -> bool:
        """Signal shutdown and join bounded to ``timeout_s``; returns ``False`` if still blocked on I/O."""
        timeout = require_finite_float(timeout_s, "timeout_s", min_value=0.0)
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        with _CHANNEL_COMMIT_COND:
            self._retired = True
            _CHANNEL_COMMIT_COND.notify_all()
        self._thread.join(timeout=timeout)
        return not self._thread.is_alive()

    def _is_retired(self) -> bool:
        with _CHANNEL_COMMIT_COND:
            return self._retired

    def _notify_wake(self) -> None:
        cb = self._wake_callback
        if cb is None:
            return
        try:
            cb()
        except Exception:
            pass

    def _pop_next_locked(
        self,
    ) -> tuple[Literal["snapshot"], tuple[SnapshotChannel, int, dict[str, Any]]] | tuple[Literal["log"], bytes] | None:
        count = len(_SNAPSHOT_CHANNELS)
        if self._log_queue and self._consecutive_snapshots >= count:
            self._consecutive_snapshots = 0
            line = self._log_queue.popleft()
            self._log_queue_bytes -= len(line)
            return ("log", line)
        for offset in range(count):
            idx = (self._next_channel_idx + offset) % count
            channel = _SNAPSHOT_CHANNELS[idx]
            pending = self._pending.pop(channel, None)
            if pending is not None:
                seq, payload = pending
                self._next_channel_idx = (idx + 1) % count
                if seq <= self._last_published_seq.get(channel, -1):
                    continue
                self._in_flight_seq[channel] = seq
                self._consecutive_snapshots += 1
                return ("snapshot", (channel, seq, payload))
        if self._log_queue:
            self._consecutive_snapshots = 0
            line = self._log_queue.popleft()
            self._log_queue_bytes -= len(line)
            return ("log", line)
        self._consecutive_snapshots = 0
        return None

    def _run(self) -> None:
        while True:
            with self._cond:
                if self._stop:
                    return
                item = self._pop_next_locked()
                if item is None:
                    self._cond.wait()
                    continue
            if item[0] == "snapshot":
                channel, seq, payload = item[1]
                self._write_snapshot(channel, seq, payload)
            else:
                self._write_log_line(item[1])

    def read_max_disk_sample_seq(self) -> int:
        """Best-effort maximum persisted ``sample_seq`` across telemetry files (never raises)."""
        highest = 0
        for target_path, max_bytes in self._targets.values():
            try:
                highest = max(highest, self._read_disk_sample_seq(target_path, max_bytes))
            except Exception:  # noqa: BLE001 — droppable telemetry must never block startup.
                continue
        return highest

    def _read_disk_sample_seq(self, target_path: Path, max_bytes: int) -> int:
        try:
            existing = read_json_limited(
                target_path,
                max_bytes=max_bytes,
                record_type="telemetry_snapshot",
            )
        except (FileNotFoundError, StrictJsonError, RecordSizeError):
            return 0
        raw_seq = existing.get("sample_seq")
        return raw_seq if type(raw_seq) is int and raw_seq >= 0 else 0

    def _write_snapshot(self, channel: SnapshotChannel, seq: int, payload: dict[str, Any]) -> None:
        target_path, max_bytes = self._targets[channel]
        target_key = self._target_keys[channel]
        failed = False
        post_fsync = False
        entered_replace = False

        def _check_writer_and_seq_locked() -> None:
            if self._retired or _ACTIVE_WRITER_GEN.get(self._diag_key) != self._generation:
                raise MutationFenceError("stale_telemetry_writer")
            if seq <= _CHANNEL_COMMITTED_SEQ.get(target_key, 0):
                raise MutationFenceError("stale_telemetry_sequence")

        def _dec_in_replace_locked() -> None:
            nonlocal entered_replace
            remaining = _CHANNEL_IN_REPLACE.get(target_key, 0) - 1
            if remaining > 0:
                _CHANNEL_IN_REPLACE[target_key] = remaining
            else:
                _CHANNEL_IN_REPLACE.pop(target_key, None)
            entered_replace = False
            _CHANNEL_COMMIT_COND.notify_all()

        def _verify_before_replace() -> None:
            nonlocal entered_replace
            if post_fsync and not entered_replace and self._read_disk_sample_seq(target_path, max_bytes) >= seq:
                raise MutationFenceError("stale_telemetry_sequence")
            with _CHANNEL_COMMIT_COND:
                _check_writer_and_seq_locked()
                if post_fsync and not entered_replace:
                    while _CHANNEL_IN_REPLACE.get(target_key, 0) > 0:
                        _check_writer_and_seq_locked()
                        _CHANNEL_COMMIT_COND.wait()
                    _check_writer_and_seq_locked()
                    _CHANNEL_IN_REPLACE[target_key] = _CHANNEL_IN_REPLACE.get(target_key, 0) + 1
                    entered_replace = True

        def _observe_step(step: str) -> None:
            nonlocal post_fsync
            if step == "before_replace":
                post_fsync = True
            elif step == "after_replace":
                with _CHANNEL_COMMIT_COND:
                    if seq > _CHANNEL_COMMITTED_SEQ.get(target_key, 0):
                        _CHANNEL_COMMITTED_SEQ[target_key] = seq
                    if entered_replace:
                        _dec_in_replace_locked()

        try:
            with _CHANNEL_COMMIT_COND:
                _check_writer_and_seq_locked()
            with fenced_mutations(MutationFence(self._paths.root, _verify_before_replace)):
                if channel == "idle_status":
                    ensure_directory(target_path.parent, mode=0o755)
                if self._read_disk_sample_seq(target_path, max_bytes) >= seq:
                    raise MutationFenceError("stale_telemetry_sequence")
                atomic_replace_json(
                    target_path,
                    payload,
                    max_bytes=max_bytes,
                    mode=0o644,
                    io_step_observer=_observe_step,
                )
        except Exception:
            failed = True
        finally:
            if entered_replace:
                with _CHANNEL_COMMIT_COND:
                    _dec_in_replace_locked()
        if not failed:
            with _CHANNEL_COMMIT_COND:
                if seq > _CHANNEL_COMMITTED_SEQ.get(target_key, 0):
                    _CHANNEL_COMMITTED_SEQ[target_key] = seq
        with self._cond:
            if self._in_flight_seq.get(channel) == seq:
                del self._in_flight_seq[channel]
            if failed:
                self._coverage_loss_count += 1
                self._coverage_loss_channels.add(channel)
            else:
                prev = self._last_published_seq.get(channel, 0)
                if seq > prev:
                    self._last_published_seq[channel] = seq
        if failed and not self._is_retired():
            self._notify_wake()

    def _open_regular_log_fd(self, log_path: Path) -> tuple[int, os.stat_result]:
        fd = os.open(log_path, _LOG_OPEN_FLAGS, 0o600)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise OSError(errno.EINVAL, f"log path is not a regular file: {log_path}")
            return fd, st
        except Exception:
            os.close(fd)
            raise

    def _write_log_line(self, line_bytes: bytes) -> None:
        log_path = self._log_path
        if log_path is None:
            return
        failed = False
        fd: int | None = None
        try:
            ensure_directory(log_path.parent, mode=0o700)
            fd, st = self._open_regular_log_fd(log_path)
            if st.st_size > 0 and st.st_size + len(line_bytes) > self._log_max_bytes:
                os.close(fd)
                fd = None
                rotated = log_path.with_name(f"{log_path.name}.1")
                os.replace(log_path, rotated)
                fd, _ = self._open_regular_log_fd(log_path)
            _write_all_fd(fd, line_bytes)
        except Exception:
            failed = True
        finally:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
        if failed:
            with self._cond:
                self._coverage_loss_count += 1
                self._coverage_loss_channels.add("log")
            self._notify_wake()


@dataclass(frozen=True, slots=True)
class LocalCommitOp:
    """Immutable serial CAS operation executed against ``CapacityLedger`` with ``blocking=False``."""

    kind: LocalCommitKind
    fn: Callable[[CapacityLedger], Any]
    admission_fn: Callable[[CapacityLedger, float | None], Any] | None = None
    cancel_on_cutoff: Callable[[], None] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, LocalCommitKind):
            raise ValidationError("invalid_commit_kind", f"Expected LocalCommitKind, got {type(self.kind).__name__}.")
        if not callable(self.fn):
            raise ValidationError("invalid_commit_fn", "LocalCommitOp.fn must be callable.")
        if self.admission_fn is not None and not callable(self.admission_fn):
            raise ValidationError("invalid_admission_fn", "LocalCommitOp.admission_fn must be callable or None.")
        if self.cancel_on_cutoff is not None and not callable(self.cancel_on_cutoff):
            raise ValidationError(
                "invalid_cancel_on_cutoff",
                "LocalCommitOp.cancel_on_cutoff must be callable or None.",
            )

    @classmethod
    def reserve_provisional(
        cls,
        req: ProvisionalReserveRequest,
        *,
        capabilities: PrincipalCapabilities,
        borrow_grant: BorrowGrant | None = None,
    ) -> LocalCommitOp:
        """Build a non-blocking ``CapacityLedger.reserve_provisional`` operation."""
        return cls(
            kind=LocalCommitKind.RESERVE_PROVISIONAL,
            fn=lambda ledger: ledger.reserve_provisional(
                req,
                capabilities=capabilities,
                borrow_grant=borrow_grant,
                blocking=False,
            ),
        )

    @classmethod
    def commit_send_gate(
        cls,
        acquisition_id: AcquisitionId,
        expected_rev: ExpectedRevision,
        *,
        capabilities: PrincipalCapabilities,
        tx_id: TxId,
        epoch: Epoch,
        request_id: RequestId,
    ) -> LocalCommitOp:
        """Build a non-blocking ``CapacityLedger.commit_send_gate`` operation."""
        return cls(
            kind=LocalCommitKind.COMMIT_SEND_GATE,
            fn=lambda ledger: ledger.commit_send_gate(
                acquisition_id,
                expected_rev,
                capabilities=capabilities,
                tx_id=tx_id,
                epoch=epoch,
                request_id=request_id,
                blocking=False,
            ),
        )

    @classmethod
    def release_unprepared_offer(
        cls,
        acquisition_id: AcquisitionId,
        expected_rev: ExpectedRevision,
        *,
        capabilities: PrincipalCapabilities,
        expected: ReservationMatch,
    ) -> LocalCommitOp:
        """Build a non-blocking ``CapacityLedger.release_unprepared_offer`` operation."""
        return cls(
            kind=LocalCommitKind.RELEASE_UNPREPARED_OFFER,
            fn=lambda ledger: ledger.release_unprepared_offer(
                acquisition_id,
                expected_rev,
                capabilities=capabilities,
                expected=expected,
                blocking=False,
            ),
        )

    @classmethod
    def apply_transition(
        cls,
        acquisition_id: AcquisitionId,
        expected_rev: ExpectedRevision,
        transition: ResponsibilityTransition,
        *,
        capabilities: PrincipalCapabilities,
    ) -> LocalCommitOp:
        """Build a non-blocking ``CapacityLedger.apply_transition`` operation."""
        return cls(
            kind=LocalCommitKind.APPLY_TRANSITION,
            fn=lambda ledger: ledger.apply_transition(
                acquisition_id,
                expected_rev,
                transition,
                capabilities=capabilities,
                blocking=False,
            ),
        )

    @classmethod
    def begin_preemptible_lease(
        cls,
        req: PreemptiblePrepareRequest,
        *,
        capabilities: PrincipalCapabilities,
        handoff_check: Callable[[], HandoffFenceSnapshot | None],
        visible_gpu_ids: tuple[int, ...] | None = None,
    ) -> LocalCommitOp:
        """Build a non-blocking ``CapacityLedger.begin_preemptible_lease`` operation."""
        return cls(
            kind=LocalCommitKind.BEGIN_PREEMPTIBLE_LEASE,
            fn=lambda lg: lg.begin_preemptible_lease(
                req,
                capabilities=capabilities,
                handoff_check=handoff_check,
                visible_gpu_ids=visible_gpu_ids,
                blocking=False,
            ),
        )

    @classmethod
    def activate_preemptible_lease_and_send(
        cls,
        req: PreemptibleActivateRequest,
        *,
        capabilities: PrincipalCapabilities,
        handoff_check: Callable[[], HandoffFenceSnapshot | None],
        send_go: Callable[[], PreemptibleSendResult],
        visible_gpu_ids: tuple[int, ...] | None = None,
    ) -> LocalCommitOp:
        """Build a non-blocking ``CapacityLedger.activate_preemptible_lease_and_send`` operation."""
        gate: PreemptibleGoGate | None = None
        if isinstance(send_go, PreemptibleGoGate):
            gate = send_go
        else:
            owner_obj = getattr(send_go, "__self__", None)
            if isinstance(owner_obj, PreemptibleGoGate):
                gate = owner_obj

        def _execute_activate(ledger: CapacityLedger, admission_deadline_mono: float | None) -> Any:
            effective_req = (
                req
                if admission_deadline_mono is None
                else replace(req, expires_mono=min(req.expires_mono, admission_deadline_mono))
            )

            def _guarded_send() -> PreemptibleSendResult:
                if gate is not None:
                    return gate.send_go(deadline_mono=effective_req.expires_mono)
                if admission_deadline_mono is not None and time.monotonic() >= effective_req.expires_mono:
                    return PreemptibleSendResult("definitely_unsent", "deadline_expired_before_go")
                return send_go()

            keep_gate_open = False
            try:
                result = ledger.activate_preemptible_lease_and_send(
                    effective_req,
                    capabilities=capabilities,
                    handoff_check=handoff_check,
                    send_go=_guarded_send,
                    visible_gpu_ids=visible_gpu_ids,
                    blocking=False,
                )
                if isinstance(result, BusyLockYield):
                    keep_gate_open = True
                return result
            finally:
                if gate is not None and not keep_gate_open:
                    gate.close()

        return cls(
            kind=LocalCommitKind.ACTIVATE_PREEMPTIBLE_LEASE_AND_SEND,
            fn=lambda lg: _execute_activate(lg, None),
            admission_fn=_execute_activate,
            cancel_on_cutoff=gate.close if gate is not None else None,
        )

    @classmethod
    def confirm_preemptible_lease_running(
        cls,
        idle_instance_id: IdleInstanceId,
        *,
        expected_record_rev: ExpectedRevision,
        command_started_at: str,
        command_witness_digest: Digest,
        capabilities: PrincipalCapabilities,
    ) -> LocalCommitOp:
        """Build a non-blocking ``CapacityLedger.confirm_preemptible_lease_running`` operation."""
        return cls(
            kind=LocalCommitKind.CONFIRM_PREEMPTIBLE_LEASE_RUNNING,
            fn=lambda lg: lg.confirm_preemptible_lease_running(
                idle_instance_id,
                expected_record_rev=expected_record_rev,
                command_started_at=command_started_at,
                command_witness_digest=command_witness_digest,
                capabilities=capabilities,
                blocking=False,
            ),
        )

    @classmethod
    def request_preemptible_stop(
        cls,
        idle_instance_id: IdleInstanceId,
        *,
        reason: ReasonRef,
        requester: str,
        grace_deadline_mono: float | None,
        grace_deadline_boot_id: BootId,
        capabilities: PrincipalCapabilities,
    ) -> LocalCommitOp:
        """Build a non-blocking ``CapacityLedger.request_preemptible_stop`` operation."""
        return cls(
            kind=LocalCommitKind.REQUEST_PREEMPTIBLE_STOP,
            fn=lambda lg: lg.request_preemptible_stop(
                idle_instance_id,
                reason=reason,
                requester=requester,
                grace_deadline_mono=grace_deadline_mono,
                grace_deadline_boot_id=grace_deadline_boot_id,
                capabilities=capabilities,
                blocking=False,
            ),
        )

    @classmethod
    def release_preemptible_lease(
        cls,
        idle_instance_id: IdleInstanceId,
        *,
        expected_record_rev: ExpectedRevision,
        exit_receipt: Mapping[str, object],
        retry_receipt: PreemptibleRetryReceipt,
        capabilities: PrincipalCapabilities,
    ) -> LocalCommitOp:
        """Build a non-blocking ``CapacityLedger.release_preemptible_lease`` operation."""
        return cls(
            kind=LocalCommitKind.RELEASE_PREEMPTIBLE_LEASE,
            fn=lambda lg: lg.release_preemptible_lease(
                idle_instance_id,
                expected_record_rev=expected_record_rev,
                exit_receipt=exit_receipt,
                retry_receipt=retry_receipt,
                capabilities=capabilities,
                blocking=False,
            ),
        )


@dataclass(frozen=True, slots=True)
class LocalCommitCompletion:
    """Immutable completion record emitted by ``LocalCommitLane`` without mutating reactor state."""

    commit_key: CommitKey
    expected_rev: ExpectedRevision | None
    op_id: OperationId
    owner_instance_id: InstanceId
    executor_epoch: Epoch
    registry_revision: Revision
    binding_key: BindingKey | None
    kind: LocalCommitKind
    outcome: LocalCommitOutcome
    new_rev: Revision | None
    tx_id: TxId | None = None
    request_id: RequestId | None = None
    payload: Any = None
    reason: ReasonRef | None = None


def _classify_ledger_result(result: Any) -> tuple[LocalCommitOutcome, Revision | None, Any, ReasonRef | None]:
    if isinstance(result, BusyLockYield):
        return ("busy_yield", None, result, result.reason)
    if isinstance(result, (ReservedProvisional, SendGateCommitted, TransitionApplied)):
        return ("committed", Revision(result.record.rev), result, None)
    if isinstance(result, OfferReleased):
        return ("committed", Revision(result.released_rev), result, None)
    if isinstance(result, RecordUnlinked):
        return ("committed", Revision(result.unlinked_rev), result, None)
    if isinstance(
        result,
        (
            PreemptiblePrepareCommitted,
            PreemptibleActivated,
            PreemptibleTransitionCommitted,
        ),
    ):
        return ("committed", result.slot.record_rev, result, None)
    if isinstance(result, (GateCasConflict, OfferCasConflict, TransitionCasConflict)):
        return ("conflict", None, result, result.reason)
    if isinstance(result, PreemptibleActivateRejected):
        return ("rejected", None, result, result.blocking_reasons[0] if result.blocking_reasons else None)
    if isinstance(
        result,
        (
            WaitingForIdleExit,
            ReserveRejected,
            PreemptiblePrepareRejected,
            PreemptibleTransitionRejected,
        ),
    ):
        return ("rejected", None, result, result.reason)
    if isinstance(result, (GateNotFound, OfferNotFound, TransitionNotFound)):
        return ("rejected", None, result, None)
    if type(result) is bool:
        return ("committed" if result else "rejected", None, result, None)
    return ("error", None, result, None)


@dataclass(frozen=True, slots=True)
class AdmissionDecision:
    """Result of gating a new-admission commit on ``LocalCommitLane`` degraded state.

    ``admitted`` reports whether the degraded-state gate allowed the request
    (``False`` only when suppressed by ``no_new_admission``); ``enqueued``
    reports whether ``LocalCommitLane.submit()`` accepted it into the queue.
    """

    admitted: bool
    enqueued: bool
    suppressed_reason: ReasonRef | None
    degraded_state: DegradedAdmissionState

    def __post_init__(self) -> None:
        require_strict_bool(self.admitted, "admitted")
        require_strict_bool(self.enqueued, "enqueued")
        if self.suppressed_reason is not None and type(self.suppressed_reason) is not ReasonRef:
            raise ValidationError(
                "invalid_suppressed_reason",
                f"suppressed_reason must be ReasonRef | None, got {type(self.suppressed_reason).__name__}.",
            )
        if not isinstance(self.degraded_state, DegradedAdmissionState):
            raise ValidationError(
                "invalid_degraded_state",
                f"degraded_state must be DegradedAdmissionState, got {type(self.degraded_state).__name__}.",
            )
        if self.enqueued and not self.admitted:
            raise ValidationError(
                "invalid_admission_decision",
                "enqueued cannot be True when admitted is False.",
            )
        if self.admitted and self.suppressed_reason is not None:
            raise ValidationError(
                "invalid_admission_decision",
                "suppressed_reason must be None when admitted is True.",
            )


class LocalCommitLane:
    """Single-thread serial durable CAS lane over ``CapacityLedger`` with self-pipe wakeup."""

    def __init__(self, ledger: CapacityLedger, *, slow_threshold_s: float = 1.0) -> None:
        if not isinstance(ledger, CapacityLedger):
            raise ValidationError("invalid_capacity_ledger", f"Expected CapacityLedger, got {type(ledger).__name__}.")
        self._slow_threshold_s = require_finite_float(slow_threshold_s, "slow_threshold_s", min_value=0.0)
        if self._slow_threshold_s <= 0.0:
            raise ValidationError("invalid_slow_threshold_s", "slow_threshold_s must be > 0.")

        self._ledger = ledger
        self._cond = threading.Condition(threading.RLock())
        self._queue: deque[tuple[InFlightLocalCommit, LocalCommitOp, float | None]] = deque()
        self._in_flight: dict[CommitKey, InFlightLocalCommit] = {}
        self._completions: deque[LocalCommitCompletion] = deque()
        self._stop = False

        self._pipe_lock = threading.Lock()
        r_fd, w_fd = _make_wake_pipe()
        self._wake_read_fd: int | None = r_fd
        self._wake_write_fd: int | None = w_fd

        self._thread = threading.Thread(
            target=self._run,
            name="qexp-local-commit-lane",
            daemon=True,
        )
        self._thread.start()

    @property
    def ledger(self) -> CapacityLedger:
        """Return the ``CapacityLedger`` bound to this commit lane."""
        return self._ledger

    def pending_count(self) -> int:
        """Return count of in-flight, queued, and undrained completion entries."""
        with self._cond:
            return len(self._in_flight) + len(self._queue) + len(self._completions)

    def wake_fd(self) -> int:
        """Return the non-blocking read end of the self-pipe for ``select.poll()``."""
        with self._pipe_lock:
            if self._wake_read_fd is None:
                raise RuntimeError("LocalCommitLane wake pipe is closed.")
            return self._wake_read_fd

    def clear_wake(self) -> None:
        """Drain pending wakeup bytes from the non-blocking self-pipe."""
        with self._pipe_lock:
            r_fd = self._wake_read_fd
            if r_fd is None:
                return
            while True:
                try:
                    chunk = os.read(r_fd, 4_096)
                except BlockingIOError:
                    return
                except OSError:
                    return
                if not chunk:
                    return

    def _signal_wake(self) -> None:
        with self._pipe_lock:
            w_fd = self._wake_write_fd
            if w_fd is None:
                return
            try:
                os.write(w_fd, b"\x01")
            except (BlockingIOError, OSError):
                return

    def _close_wake_pipe(self) -> None:
        with self._pipe_lock:
            r_fd = self._wake_read_fd
            w_fd = self._wake_write_fd
            self._wake_read_fd = None
            self._wake_write_fd = None
        for fd in (r_fd, w_fd):
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass

    def submit(
        self,
        commit_key: CommitKey,
        expected_rev: ExpectedRevision | None,
        *,
        op_id: OperationId,
        owner_instance_id: InstanceId,
        executor_epoch: Epoch,
        registry_revision: Revision,
        binding_key: BindingKey | None,
        op: LocalCommitOp,
        tx_id: TxId | None = None,
        request_id: RequestId | None = None,
        now_mono: float | None = None,
    ) -> bool:
        """Enqueue ``op`` non-blockingly; returns ``False`` if ``commit_key`` is already in flight or stopped."""
        if not isinstance(op, LocalCommitOp):
            raise ValidationError("invalid_commit_op", f"Expected LocalCommitOp, got {type(op).__name__}.")
        submitted = time.monotonic() if now_mono is None else require_finite_float(now_mono, "now_mono", min_value=0.0)
        entry = InFlightLocalCommit(
            commit_key=commit_key,
            expected_rev=expected_rev,
            op_id=op_id,
            owner_instance_id=owner_instance_id,
            executor_epoch=executor_epoch,
            registry_revision=registry_revision,
            binding_key=binding_key,
            kind=op.kind,
            submitted_mono=submitted,
            tx_id=tx_id,
            request_id=request_id,
        )
        with self._cond:
            if self._stop or commit_key in self._in_flight:
                return False
            self._in_flight[commit_key] = entry
            self._queue.append((entry, op, None))
            self._cond.notify()
            return True

    def admit_new_work(
        self,
        commit_key: CommitKey,
        expected_rev: ExpectedRevision | None,
        *,
        op_id: OperationId,
        owner_instance_id: InstanceId,
        executor_epoch: Epoch,
        registry_revision: Revision,
        binding_key: BindingKey | None,
        op: LocalCommitOp,
        tx_id: TxId | None = None,
        request_id: RequestId | None = None,
        now_mono: float | None = None,
        slow_threshold_s: float | None = None,
    ) -> AdmissionDecision:
        """Gate new-admission commits on degraded lane health before calling ``submit()``.

        Holds ``self._cond`` across degraded evaluation and queue insertion so
        admission suppression has no TOCTOU race. Non-admission reconciliation,
        settlement, and cleanup callers should use ``submit()`` directly so they
        remain unaffected by ``no_new_admission``.
        """
        if not isinstance(op, LocalCommitOp):
            raise ValidationError("invalid_commit_op", f"Expected LocalCommitOp, got {type(op).__name__}.")
        explicit_now = None if now_mono is None else require_finite_float(now_mono, "now_mono", min_value=0.0)
        with self._cond:
            submitted = time.monotonic() if explicit_now is None else explicit_now
            degraded = self.evaluate_degraded_state(now_mono=submitted, slow_threshold_s=slow_threshold_s)
            if degraded.active:
                return AdmissionDecision(
                    admitted=False,
                    enqueued=False,
                    suppressed_reason=degraded.reason,
                    degraded_state=degraded,
                )
            threshold = self._slow_threshold_s if slow_threshold_s is None else slow_threshold_s
            enqueued = self.submit(
                commit_key,
                expected_rev,
                op_id=op_id,
                owner_instance_id=owner_instance_id,
                executor_epoch=executor_epoch,
                registry_revision=registry_revision,
                binding_key=binding_key,
                op=op,
                tx_id=tx_id,
                request_id=request_id,
                now_mono=submitted,
            )
            if enqueued and self._queue:
                last_entry, last_op, _ = self._queue[-1]
                if last_entry.op_id == op_id and last_entry.commit_key == commit_key:
                    self._queue[-1] = (last_entry, last_op, submitted + threshold)
            return AdmissionDecision(
                admitted=True,
                enqueued=enqueued,
                suppressed_reason=None,
                degraded_state=degraded,
            )

    def drain_completions(self) -> tuple[LocalCommitCompletion, ...]:
        """Clear self-pipe before draining queued completions to prevent lost wakeups."""
        self.clear_wake()
        with self._cond:
            if not self._completions:
                return ()
            drained = tuple(self._completions)
            self._completions.clear()
            return drained

    def in_flight_oldest_age(self, now_mono: float | None = None) -> float:
        """Return elapsed seconds of the oldest in-flight commit, or ``0.0`` when idle."""
        now = time.monotonic() if now_mono is None else require_finite_float(now_mono, "now_mono", min_value=0.0)
        with self._cond:
            if not self._in_flight:
                return 0.0
            oldest_mono = min(item.submitted_mono for item in self._in_flight.values())
        return max(0.0, now - oldest_mono)

    def evaluate_degraded_state(
        self,
        *,
        now_mono: float | None = None,
        slow_threshold_s: float | None = None,
    ) -> DegradedAdmissionState:
        """Return active ``DegradedAdmissionState`` when oldest in-flight commit meets ``slow_threshold_s``."""
        if slow_threshold_s is None:
            threshold = self._slow_threshold_s
        else:
            threshold = require_finite_float(slow_threshold_s, "slow_threshold_s", min_value=0.0)
            if threshold <= 0.0:
                raise ValidationError("invalid_slow_threshold_s", "slow_threshold_s must be > 0.")
        now = time.monotonic() if now_mono is None else require_finite_float(now_mono, "now_mono", min_value=0.0)
        with self._cond:
            if not self._in_flight:
                return DegradedAdmissionState(active=False)
            oldest = min(self._in_flight.values(), key=lambda item: item.submitted_mono)
        age = max(0.0, now - oldest.submitted_mono)
        if age >= threshold:
            return DegradedAdmissionState(
                active=True,
                reason=agent_reason(AgentReasonCode.LOCAL_COMMIT_LANE_STALLED),
                since_mono=oldest.submitted_mono,
                stalled_op_id=oldest.op_id,
            )
        return DegradedAdmissionState(active=False)

    def stop(self, *, join_timeout_s: float = 0.5) -> bool:
        """Stop worker bounded to ``join_timeout_s`` and close wake pipe safely without hanging."""
        timeout = require_finite_float(join_timeout_s, "join_timeout_s", min_value=0.0)
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        self._thread.join(timeout=timeout)
        exited = not self._thread.is_alive()
        self._close_wake_pipe()
        return exited

    def _run(self) -> None:
        while True:
            with self._cond:
                if self._stop:
                    return
                if not self._queue:
                    self._cond.wait()
                    continue
                entry, op, admission_deadline_mono = self._queue.popleft()
            if admission_deadline_mono is not None and (
                time.monotonic() >= admission_deadline_mono or self.evaluate_degraded_state().active
            ):
                if op.cancel_on_cutoff is not None:
                    try:
                        op.cancel_on_cutoff()
                    except Exception:
                        pass
                completion = LocalCommitCompletion(
                    commit_key=entry.commit_key,
                    expected_rev=entry.expected_rev,
                    op_id=entry.op_id,
                    owner_instance_id=entry.owner_instance_id,
                    executor_epoch=entry.executor_epoch,
                    registry_revision=entry.registry_revision,
                    binding_key=entry.binding_key,
                    kind=entry.kind,
                    outcome="rejected",
                    new_rev=None,
                    tx_id=entry.tx_id,
                    request_id=entry.request_id,
                    payload=None,
                    reason=agent_reason(AgentReasonCode.LOCAL_COMMIT_LANE_STALLED),
                )
            else:
                completion = self._execute_op(entry, op, admission_deadline_mono)
            with self._cond:
                self._completions.append(completion)
                self._in_flight.pop(entry.commit_key, None)
            self._signal_wake()

    def _execute_op(
        self,
        entry: InFlightLocalCommit,
        op: LocalCommitOp,
        admission_deadline_mono: float | None = None,
    ) -> LocalCommitCompletion:
        try:
            result = (
                op.admission_fn(self._ledger, admission_deadline_mono)
                if op.admission_fn is not None
                else op.fn(self._ledger)
            )
            outcome, new_rev, payload, reason = _classify_ledger_result(result)
        except Exception as exc:
            raw_reason = getattr(exc, "reason", None)
            reason = raw_reason if isinstance(raw_reason, ReasonRef) else None
            outcome = "error"
            new_rev = None
            payload = exc
        return LocalCommitCompletion(
            commit_key=entry.commit_key,
            expected_rev=entry.expected_rev,
            op_id=entry.op_id,
            owner_instance_id=entry.owner_instance_id,
            executor_epoch=entry.executor_epoch,
            registry_revision=entry.registry_revision,
            binding_key=entry.binding_key,
            kind=entry.kind,
            outcome=outcome,
            new_rev=new_rev,
            tx_id=entry.tx_id,
            request_id=entry.request_id,
            payload=payload,
            reason=reason,
        )


__all__ = (
    "IDLE_STATUS_MAX_BYTES",
    "AdmissionDecision",
    "LocalCommitCompletion",
    "LocalCommitLane",
    "LocalCommitOp",
    "LocalCommitOutcome",
    "PreemptibleGoGate",
    "PreemptibleRevokeResult",
    "SnapshotChannel",
    "TelemetryChannel",
    "TelemetryWriter",
    "compose_monotonic_status_seq",
)
