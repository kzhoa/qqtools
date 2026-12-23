"""Non-blocking detached runner launcher, zombie reaper, and O(1) handoff fence.

Supervisor-domain execution module: allowed imports are Python stdlib,
``..kernel``, ``..machine`` (``HandoffFenceSnapshot`` only), and ``.errors``.
Zero imports from ``project/``, ``isolation/``, ``projections/``, ``agent/``,
``app/``, ``entry/``, ``ports.py``, or ``runner_port.py``.
"""

from __future__ import annotations

import subprocess
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

from ..kernel import (
    PRINCIPAL_CAPABILITY_CEILINGS,
    AcquisitionId,
    AttemptId,
    CapabilityDeniedError,
    FencingToken,
    LaunchId,
    PrincipalCapabilities,
    PrincipalKind,
    ProjectId,
    TaskId,
    ValidationError,
    require_finite_float,
    require_strict_bool,
    require_strict_int,
)
from ..machine import HandoffFenceSnapshot
from .errors import ExecutionError

MIN_LAUNCH_HANDOFF_TIMEOUT_SECONDS: Final[float] = 1.0
MAX_LAUNCH_HANDOFF_TIMEOUT_SECONDS: Final[float] = 300.0

_DEFAULT_HANDOFF_TIMEOUT_SECONDS: Final[float] = 30.0
_DEFAULT_MAX_COMPLETED_HANDLES: Final[int] = 1024
_REAPER_THREAD_NAME: Final[str] = "qexp-runner-reaper"
_REAPER_POLL_INTERVAL_SECONDS: Final[float] = 0.05


class LaunchHandoffState(StrEnum):
    """Lifecycle states of a launched runner handoff entry."""

    PENDING = "pending"
    HANDED_OFF = "handed_off"
    EXITED = "exited"
    TIMED_OUT = "timed_out"


def _require_exact_type(value: object, expected_type: type[Any], field_name: str) -> Any:
    if type(value) is not expected_type:
        raise ValidationError(
            "type_mismatch", f"{field_name} must be {expected_type.__name__}, got {type(value).__name__}."
        )
    return value


def _validate_utf8_no_nul(value: object, field_name: str, *, allow_empty: bool) -> str:
    if type(value) is not str:
        raise ValidationError("expected_str", f"{field_name} must be a str, got {type(value).__name__}.")
    if not allow_empty and not value:
        raise ValidationError("empty_string", f"{field_name} must not be empty.")
    if "\x00" in value:
        raise ValidationError("nul_byte_forbidden", f"{field_name} must not contain NUL bytes.")
    try:
        value.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise ValidationError("invalid_utf8", f"{field_name} must be valid UTF-8.") from exc
    return value


def _validate_argv(argv: object) -> tuple[str, ...]:
    if type(argv) is not tuple or not argv:
        raise ValidationError("invalid_argv", "argv must be a non-empty tuple of strings.")
    validated: list[str] = []
    for index, item in enumerate(argv):
        validated.append(_validate_utf8_no_nul(item, f"argv[{index}]", allow_empty=index > 0))
    return tuple(validated)


def _freeze_env(env: object) -> Mapping[str, str] | None:
    if env is None:
        return None
    if not isinstance(env, Mapping):
        raise ValidationError(
            "invalid_env",
            f"env must be a Mapping[str, str] or None, got {type(env).__name__}.",
        )
    frozen: dict[str, str] = {}
    for key, value in env.items():
        clean_key = _validate_utf8_no_nul(key, "env key", allow_empty=False)
        if "=" in clean_key:
            raise ValidationError("invalid_env_key", f"env key must not contain '=': {clean_key!r}.")
        clean_value = _validate_utf8_no_nul(value, f"env[{clean_key!r}]", allow_empty=True)
        frozen[clean_key] = clean_value
    return MappingProxyType(frozen)


def _infer_principal_kind(capabilities: PrincipalCapabilities) -> PrincipalKind:
    for kind, ceiling in PRINCIPAL_CAPABILITY_CEILINGS.items():
        if capabilities == ceiling:
            return kind
    for kind in (PrincipalKind.CLI_DRAIN, PrincipalKind.RUNNER, PrincipalKind.CLI, PrincipalKind.WORKER):
        if (capabilities.value & ~PRINCIPAL_CAPABILITY_CEILINGS[kind].value) == 0:
            return kind
    return PrincipalKind.LIVE_AGENT


@dataclass(frozen=True, slots=True)
class LaunchTicket:
    """Validated immutable ticket authorizing a detached runner launch."""

    project_id: ProjectId
    task_id: TaskId
    attempt_id: AttemptId
    acquisition_id: AcquisitionId
    fencing_token: FencingToken
    launch_id: LaunchId
    argv: tuple[str, ...]
    working_directory: Path
    env: Mapping[str, str] | None = None
    handoff_timeout_seconds: float = _DEFAULT_HANDOFF_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        _require_exact_type(self.project_id, ProjectId, "project_id")
        _require_exact_type(self.task_id, TaskId, "task_id")
        _require_exact_type(self.attempt_id, AttemptId, "attempt_id")
        if self.attempt_id.task_id != self.task_id:
            raise ValidationError("attempt_task_mismatch", "attempt_id.task_id must match task_id.")
        _require_exact_type(self.acquisition_id, AcquisitionId, "acquisition_id")
        _require_exact_type(self.fencing_token, FencingToken, "fencing_token")
        _require_exact_type(self.launch_id, LaunchId, "launch_id")
        object.__setattr__(self, "argv", _validate_argv(self.argv))
        if not isinstance(self.working_directory, Path):
            raise ValidationError(
                "invalid_working_directory",
                f"working_directory must be a Path, got {type(self.working_directory).__name__}.",
            )
        _validate_utf8_no_nul(str(self.working_directory), "working_directory", allow_empty=False)
        object.__setattr__(self, "env", _freeze_env(self.env))
        timeout = require_finite_float(
            self.handoff_timeout_seconds,
            "handoff_timeout_seconds",
            min_value=MIN_LAUNCH_HANDOFF_TIMEOUT_SECONDS,
            max_value=MAX_LAUNCH_HANDOFF_TIMEOUT_SECONDS,
        )
        object.__setattr__(self, "handoff_timeout_seconds", timeout)


@dataclass(frozen=True, slots=True)
class LaunchHandle:
    """Immutable snapshot of a launched runner and its handoff state."""

    launch_id: LaunchId
    acquisition_id: AcquisitionId
    project_id: ProjectId
    task_id: TaskId
    attempt_id: AttemptId
    pid: int
    started_mono: float
    deadline_mono: float
    state: LaunchHandoffState
    exit_code: int | None = None

    def __post_init__(self) -> None:
        _require_exact_type(self.launch_id, LaunchId, "launch_id")
        _require_exact_type(self.acquisition_id, AcquisitionId, "acquisition_id")
        _require_exact_type(self.project_id, ProjectId, "project_id")
        _require_exact_type(self.task_id, TaskId, "task_id")
        _require_exact_type(self.attempt_id, AttemptId, "attempt_id")
        if self.attempt_id.task_id != self.task_id:
            raise ValidationError(
                "attempt_task_mismatch",
                "attempt_id.task_id must match task_id.",
            )
        require_strict_int(self.pid, "pid", min_value=1)
        started = require_finite_float(self.started_mono, "started_mono")
        deadline = require_finite_float(self.deadline_mono, "deadline_mono")
        if deadline < started:
            raise ValidationError(
                "invalid_deadline",
                "deadline_mono must be >= started_mono.",
            )
        object.__setattr__(self, "started_mono", started)
        object.__setattr__(self, "deadline_mono", deadline)
        _require_exact_type(self.state, LaunchHandoffState, "state")
        if self.exit_code is not None:
            require_strict_int(self.exit_code, "exit_code")

    @property
    def is_pending(self) -> bool:
        """Return True iff this launch is still awaiting handoff."""
        return self.state is LaunchHandoffState.PENDING

    def is_overdue(self, now_mono: float) -> bool:
        """Return True iff this handle is still pending at or past ``deadline_mono``."""
        now = require_finite_float(now_mono, "now_mono")
        return self.state is LaunchHandoffState.PENDING and now >= self.deadline_mono


class LaunchHandoffTracker:
    """Thread-safe tracker for active pending launch handoffs.

    ``snapshot()`` performs a lock-free, O(1), zero-disk-I/O read of an
    atomically replaced immutable ``HandoffFenceSnapshot``.
    """

    def __init__(self, *, max_completed_handles: int = _DEFAULT_MAX_COMPLETED_HANDLES) -> None:
        self._max_completed_handles = require_strict_int(
            max_completed_handles,
            "max_completed_handles",
            min_value=1,
        )
        self._lock = threading.Lock()
        self._pending: dict[AcquisitionId, LaunchHandle] = {}
        self._completed: dict[AcquisitionId, LaunchHandle] = {}
        self._membership_rev = 0
        self._snapshot = HandoffFenceSnapshot(membership_rev=0, pending_count=0)

    def _publish_snapshot_locked(self) -> None:
        self._snapshot = HandoffFenceSnapshot(
            membership_rev=self._membership_rev,
            pending_count=len(self._pending),
        )

    def _store_completed_locked(self, handle: LaunchHandle) -> None:
        acq_id = handle.acquisition_id
        self._completed.pop(acq_id, None)
        self._completed[acq_id] = handle
        while len(self._completed) > self._max_completed_handles:
            oldest_key = next(iter(self._completed))
            del self._completed[oldest_key]

    @property
    def handoff_membership_rev(self) -> int:
        """Return the current monotonically increasing handoff membership revision."""
        return self._snapshot.membership_rev

    def snapshot(self) -> HandoffFenceSnapshot:
        """Return an O(1), lock-free, non-blocking ``HandoffFenceSnapshot``."""
        return self._snapshot

    def register_handoff(self, handle: LaunchHandle) -> LaunchHandle:
        """Insert a pending handoff handle and advance ``handoff_membership_rev``."""
        _require_exact_type(handle, LaunchHandle, "handle")
        if handle.state is not LaunchHandoffState.PENDING:
            raise ValidationError(
                "invalid_handoff_state",
                f"register_handoff requires PENDING state, got {handle.state.value!r}.",
            )
        with self._lock:
            if handle.acquisition_id in self._pending:
                raise ExecutionError(
                    "duplicate_pending_handoff",
                    f"acquisition {handle.acquisition_id.value!r} already has a pending handoff.",
                )
            self._completed.pop(handle.acquisition_id, None)
            self._pending[handle.acquisition_id] = handle
            self._membership_rev += 1
            self._publish_snapshot_locked()
        return handle

    def mark_handed_off(self, acquisition_id: AcquisitionId) -> LaunchHandle | None:
        """Remove a pending handoff after runner handoff completes."""
        _require_exact_type(acquisition_id, AcquisitionId, "acquisition_id")
        with self._lock:
            existing = self._pending.pop(acquisition_id, None)
            if existing is None:
                return self._completed.get(acquisition_id)
            updated = replace(existing, state=LaunchHandoffState.HANDED_OFF)
            self._store_completed_locked(updated)
            self._membership_rev += 1
            self._publish_snapshot_locked()
            return updated

    def mark_exited(
        self,
        acquisition_id: AcquisitionId,
        exit_code: int,
        *,
        expected_launch_id: LaunchId | None = None,
    ) -> LaunchHandle | None:
        """Record process exit status, optionally guarding against launch reuse."""
        _require_exact_type(acquisition_id, AcquisitionId, "acquisition_id")
        code = require_strict_int(exit_code, "exit_code")
        if expected_launch_id is not None:
            _require_exact_type(expected_launch_id, LaunchId, "expected_launch_id")
        with self._lock:
            pending_handle = self._pending.get(acquisition_id)
            if pending_handle is not None:
                if expected_launch_id is not None and pending_handle.launch_id != expected_launch_id:
                    return None
                del self._pending[acquisition_id]
                updated = replace(pending_handle, state=LaunchHandoffState.EXITED, exit_code=code)
                self._store_completed_locked(updated)
                self._membership_rev += 1
                self._publish_snapshot_locked()
                return updated
            completed_handle = self._completed.get(acquisition_id)
            if completed_handle is None:
                return None
            if expected_launch_id is not None and completed_handle.launch_id != expected_launch_id:
                return None
            if completed_handle.state is LaunchHandoffState.EXITED:
                return completed_handle
            updated = replace(completed_handle, state=LaunchHandoffState.EXITED, exit_code=code)
            self._store_completed_locked(updated)
            return updated

    def expire_overdue(self, now_mono: float) -> tuple[LaunchHandle, ...]:
        """Remove and mark ``TIMED_OUT`` all pending handoffs with ``deadline_mono <= now_mono``."""
        now = require_finite_float(now_mono, "now_mono")
        with self._lock:
            overdue_ids = [acq_id for acq_id, handle in self._pending.items() if now >= handle.deadline_mono]
            if not overdue_ids:
                return ()
            expired: list[LaunchHandle] = []
            for acq_id in overdue_ids:
                handle = self._pending.pop(acq_id)
                updated = replace(handle, state=LaunchHandoffState.TIMED_OUT)
                self._store_completed_locked(updated)
                self._membership_rev += 1
                expired.append(updated)
            self._publish_snapshot_locked()
            return tuple(expired)

    def pending_handles(self) -> tuple[LaunchHandle, ...]:
        """Return a snapshot tuple of all currently pending launch handles."""
        with self._lock:
            return tuple(self._pending.values())

    def get_handle(self, acquisition_id: AcquisitionId) -> LaunchHandle | None:
        """Return the latest known handle for ``acquisition_id``, if retained."""
        _require_exact_type(acquisition_id, AcquisitionId, "acquisition_id")
        with self._lock:
            handle = self._pending.get(acquisition_id)
            if handle is not None:
                return handle
            return self._completed.get(acquisition_id)


class DetachedRunnerLauncher:
    """Spawns detached runner processes and reaps zombies without owning business state."""

    def __init__(
        self,
        *,
        popen_factory: Callable[..., Any] = subprocess.Popen,
        monotonic_fn: Callable[[], float] = time.monotonic,
        start_reaper: bool = True,
        max_completed_handles: int = _DEFAULT_MAX_COMPLETED_HANDLES,
    ) -> None:
        if not callable(popen_factory):
            raise ValidationError("invalid_popen_factory", "popen_factory must be callable.")
        if not callable(monotonic_fn):
            raise ValidationError("invalid_monotonic_fn", "monotonic_fn must be callable.")
        require_strict_bool(start_reaper, "start_reaper")
        self._popen_factory = popen_factory
        self._monotonic_fn = monotonic_fn
        self._tracker = LaunchHandoffTracker(max_completed_handles=max_completed_handles)
        self._lock = threading.Lock()
        self._state_changed = threading.Condition(self._lock)
        self._processes: dict[AcquisitionId, tuple[LaunchId, Any]] = {}
        self._inflight: set[AcquisitionId] = set()
        self._closed = False
        self._reaper_thread: threading.Thread | None = None
        if start_reaper:
            thread = threading.Thread(target=self._reaper_loop, name=_REAPER_THREAD_NAME, daemon=True)
            self._reaper_thread = thread
            thread.start()

    def initiate(self, ticket: LaunchTicket, *, capabilities: PrincipalCapabilities) -> LaunchHandle:
        """Spawn a detached runner process and register its pending handoff handle."""
        _require_exact_type(capabilities, PrincipalCapabilities, "capabilities")
        if PrincipalCapabilities.SPAWN_RUNNER not in capabilities:
            raise CapabilityDeniedError(
                principal=_infer_principal_kind(capabilities),
                delegator=None,
                required=PrincipalCapabilities.SPAWN_RUNNER,
                granted=capabilities,
                operation="DetachedRunnerLauncher.initiate",
            )
        _require_exact_type(ticket, LaunchTicket, "ticket")
        acq_id = ticket.acquisition_id

        with self._lock:
            if self._closed:
                raise ExecutionError("launcher_closed", "DetachedRunnerLauncher is closed.")
            if acq_id in self._inflight or acq_id in self._processes:
                raise ExecutionError("duplicate_launch", f"acquisition {acq_id.value!r} is already active.")
            existing = self._tracker.get_handle(acq_id)
            if existing is not None and existing.is_pending:
                raise ExecutionError("duplicate_pending_handoff", f"acquisition {acq_id.value!r} is already pending.")
            self._inflight.add(acq_id)

        try:
            popen_kwargs: dict[str, Any] = {
                "cwd": ticket.working_directory,
                "stdin": subprocess.DEVNULL,
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL,
                "close_fds": True,
                "start_new_session": True,
                "shell": False,
            }
            if ticket.env is not None:
                popen_kwargs["env"] = dict(ticket.env)

            try:
                proc = self._popen_factory(list(ticket.argv), **popen_kwargs)
            except OSError as exc:
                raise ExecutionError(
                    "spawn_failed",
                    f"failed to spawn detached runner for acquisition {acq_id.value!r}: {exc}",
                    details={
                        "acquisition_id": acq_id.value,
                        "launch_id": ticket.launch_id.value,
                        "errno": exc.errno,
                    },
                ) from exc

            pid = require_strict_int(getattr(proc, "pid", None), "proc.pid", min_value=1)
            started_mono = require_finite_float(self._monotonic_fn(), "started_mono")
            handle = LaunchHandle(
                launch_id=ticket.launch_id,
                acquisition_id=acq_id,
                project_id=ticket.project_id,
                task_id=ticket.task_id,
                attempt_id=ticket.attempt_id,
                pid=pid,
                started_mono=started_mono,
                deadline_mono=started_mono + ticket.handoff_timeout_seconds,
                state=LaunchHandoffState.PENDING,
                exit_code=None,
            )
            with self._lock:
                self._tracker.register_handoff(handle)
                self._processes[acq_id] = (handle.launch_id, proc)
                self._state_changed.notify_all()
            return handle
        finally:
            with self._lock:
                self._inflight.discard(acq_id)
                self._state_changed.notify_all()

    def handoff_tracker(self) -> LaunchHandoffTracker:
        """Return the underlying thread-safe ``LaunchHandoffTracker``."""
        return self._tracker

    def handoff_membership_snapshot(self) -> HandoffFenceSnapshot:
        """Return an O(1), thread-safe, zero-disk-I/O, non-blocking ``HandoffFenceSnapshot``."""
        return self._tracker.snapshot()

    def reap_now(self) -> int:
        """Poll all tracked spawned processes once non-blockingly and record any exits."""
        with self._lock:
            items = [(acq_id, entry[0], entry[1]) for acq_id, entry in self._processes.items()]
        reaped = 0
        for acq_id, launch_id, proc in items:
            exit_code = proc.poll()
            if exit_code is None:
                continue
            code = require_strict_int(exit_code, "exit_code")
            with self._lock:
                current = self._processes.get(acq_id)
                if current is None or current[0] != launch_id or current[1] is not proc:
                    continue
                del self._processes[acq_id]
                self._tracker.mark_exited(acq_id, code, expected_launch_id=launch_id)
                self._state_changed.notify_all()
            reaped += 1
        return reaped

    def _reaper_loop(self) -> None:
        while True:
            self.reap_now()
            with self._lock:
                if self._closed and not self._processes and not self._inflight:
                    self._reaper_thread = None
                    self._state_changed.notify_all()
                    return
                self._state_changed.wait(timeout=_REAPER_POLL_INTERVAL_SECONDS)

    def close(self, *, timeout_seconds: float = 0.5) -> None:
        """Close admission and let the reaper exit once tracked/in-flight children drain."""
        timeout = require_finite_float(timeout_seconds, "timeout_seconds", min_value=0.0)
        deadline = time.monotonic() + timeout
        with self._lock:
            self._closed = True
            self._state_changed.notify_all()
            while self._inflight:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                self._state_changed.wait(timeout=remaining)
        self.reap_now()
        with self._lock:
            thread = self._reaper_thread
            should_join = not self._processes and not self._inflight
        if should_join and thread is not None and thread is not threading.current_thread():
            remaining = max(0.0, deadline - time.monotonic())
            thread.join(timeout=remaining)


__all__ = (
    "MAX_LAUNCH_HANDOFF_TIMEOUT_SECONDS",
    "MIN_LAUNCH_HANDOFF_TIMEOUT_SECONDS",
    "DetachedRunnerLauncher",
    "LaunchHandle",
    "LaunchHandoffState",
    "LaunchHandoffTracker",
    "LaunchTicket",
)
