"""Single-active daemon lifecycle orchestrator for ``qexp.agent``.

Owns ``LOCAL:10 SCHEDULER_AUTHORITY`` (``locks/scheduler.lock``), drives the
Rank ``10 -> 15`` startup handshake and ``on_demand`` idle exit gate against
``machine.AgentLifecycleStore``, multiplexes POSIX ``SIGTERM``/``SIGINT``/``SIGHUP``
through an async-signal-safe self-pipe, and executes graded monotonic shutdown
with zero redundant ``fence_epoch()`` calls and zero unbounded waits.
"""

from __future__ import annotations

import contextlib
import os
import secrets
import select
import signal
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import IntEnum
from pathlib import Path
from types import FrameType, MappingProxyType
from typing import Any, Final, Protocol

from qqtools.version import __version__ as _QQTOOLS_VERSION

from .. import execution, isolation, kernel, machine, storage
from ..machine.config import DEFAULT_LOG_MAX_BYTES as _DEFAULT_LOG_MAX_BYTES
from . import telemetry
from .dispatch import DispatchCoordinator
from .idle_controller import IdleController
from .local_lanes import LocalCommitLane, TelemetryWriter
from .local_probes import GpuProbeSlot, IdleReadSlot
from .progress_mailbox import LiveAttemptRef, ProgressMailboxReader
from .reactor import AgentReactor
from .state import ReactorState
from .sync_adapter import AgentExecutionSyncSink, AgentResponsibilitySink
from .working_set import IdleExitProof, WorkingSetManager

MAX_SHUTDOWN_PORT_BUDGET_S: Final[float] = 3.0
_DEFAULT_LOCAL_CAPS: Final[kernel.PrincipalCapabilities] = (
    kernel.PrincipalCapabilities.MUTATE_CAPACITY
    | kernel.PrincipalCapabilities.SPAWN_RUNNER
    | kernel.PrincipalCapabilities.SEND_SIGNAL
    | kernel.PrincipalCapabilities.CLEANUP_RECEIPT
    | kernel.PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP
)
_DEFAULT_SHARED_CAPS: Final[kernel.PrincipalCapabilities] = kernel.effective_capabilities(
    kernel.PrincipalKind.WORKER, delegator=kernel.PrincipalKind.LIVE_AGENT
)
_VALID_CAPTURE_MODES: Final[frozenset[str]] = frozenset({"detached", "foreground_managed_only"})
_SIG_BYTES: Final[dict[int, bytes]] = {
    int(signal.SIGTERM): b"T",
    int(signal.SIGINT): b"I",
    int(signal.SIGHUP): b"H",
}
_BYTE_TO_SIG: Final[dict[int, tuple[int, str | None]]] = {
    ord("T"): (int(signal.SIGTERM), "signal_term"),
    ord("I"): (int(signal.SIGINT), "signal_int"),
    ord("H"): (int(signal.SIGHUP), None),
}
_PROBE_CLOSE_TIMEOUT_S: Final[float] = 0.2
_IDLE_POLL_SLICE_MS: Final[int] = 50
_LIFECYCLE_STOP_MAX_BUDGET_S: Final[float] = 0.25
_LIFECYCLE_STOP_RETRY_SLEEP_S: Final[float] = 0.01
_CLEAN_STEP_OUTCOMES: Final[frozenset[str]] = frozenset({"ok", "skipped", "stopped", "complete"})
_POSITIVE_FLOATS: Final = (
    "loop_interval_s",
    "shutdown_port_budget_s",
    "stop_epoch_budget_s",
    "local_commit_slow_threshold_s",
)
_NONNEG_FLOATS: Final = (
    "normal_drain_budget_s",
    "idle_shutdown_cleanup_allowance_s",
    "local_commit_stop_timeout_s",
    "telemetry_close_timeout_s",
)


class LocalSchedulerAuthorityLockRank(IntEnum):
    """Local lock rank owned exclusively by ``agent/daemon.py``."""

    SCHEDULER_AUTHORITY = 10


class PeriodicHook(Protocol):
    """Optional periodic hook invoked by ``AgentReactor`` during Phase 2."""

    def __call__(self, now_mono: float) -> None: ...


def _port_submit_failure_reason(exc: BaseException) -> kernel.ReasonRef:
    raw = "".join(ch if (ch.isascii() and ch.isalnum()) or ch == "_" else "_" for ch in type(exc).__name__.lower())
    normalized = "_".join(part for part in raw.split("_") if part)
    code = f"port_submit_{normalized}"[:64] if normalized else "deferred_port_submit_failed"
    return kernel.ReasonRef("agent", code)


def _run_step(steps: dict[str, Any], name: str, fn: Callable[[], Any]) -> None:
    try:
        fn()
        steps[name] = "ok"
    except Exception as exc:  # noqa: BLE001 — continue graded shutdown.
        steps[name] = f"error:{type(exc).__name__}"


def _stop_label(stopped: bool) -> str:
    return "stopped" if stopped else "detached_timeout"


def _drain_lane_into_idle(idle_ctrl: IdleController, commit_lane: LocalCommitLane | None) -> None:
    if commit_lane is None:
        return
    for completion in commit_lane.drain_completions():
        with contextlib.suppress(Exception):
            idle_ctrl.ingest_completion(completion)


def _is_handover_active(handover: machine.LifecycleHandover, boot_id: kernel.BootId) -> bool:
    if handover.activator_boot_id != boot_id:
        return True
    status = storage.os_env.observe_exact_process(
        handover.activator_pid,
        handover.activator_start_ticks,
        expected_boot_id=boot_id.value,
    )
    return status.state not in ("exited_absent", "exited_zombie", "exited_reused")


def _cleanup_outcome(primary_exc: str | None, *, idle_ok: bool, steps: Mapping[str, Any]) -> str:
    if primary_exc is not None:
        return "failed"
    if idle_ok and all(value in _CLEAN_STEP_OUTCOMES for value in steps.values()):
        return "ok"
    return "degraded"


def _flush_instance_snapshot(writer: TelemetryWriter, target_seq: int | None, *, budget_s: float) -> tuple[float, bool]:
    deadline = time.monotonic() + max(0.0, budget_s)
    if target_seq is None:
        return max(0.0, deadline - time.monotonic()), False
    if not isinstance(writer, TelemetryWriter):
        return max(0.0, deadline - time.monotonic()), True
    return writer.flush_channel("instance", target_seq, budget_s=budget_s)


def _require_pos(value: object, field_name: str) -> float:
    parsed = kernel.require_finite_float(value, field_name, min_value=0.0)
    if parsed <= 0.0:
        raise kernel.ValidationError(f"invalid_{field_name}", f"{field_name} must be > 0, got {parsed!r}.")
    return parsed


@dataclass(frozen=True, slots=True)
class AgentDaemonConfig:
    """Immutable daemon lifecycle and bounded shutdown budget configuration."""

    runtime_root: Path
    loop_interval_s: float = 5.0
    available_gpus: tuple[int, ...] | None = None
    instance_id: kernel.InstanceId | None = None
    shutdown_port_budget_s: float = 3.0
    normal_drain_budget_s: float = 0.5
    stop_epoch_budget_s: float = 2.0
    idle_shutdown_cleanup_allowance_s: float = 2.0
    local_commit_slow_threshold_s: float = 1.0
    local_commit_stop_timeout_s: float = 0.5
    telemetry_close_timeout_s: float = 0.5
    agent_version: str = _QQTOOLS_VERSION
    log_path: str | Path | None = None
    log_max_bytes: int | None = None
    capture_mode: telemetry.LogCaptureMode = "detached"
    install_signal_handlers: bool = True
    periodic_hooks: tuple[PeriodicHook, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.runtime_root, Path):
            raise kernel.ValidationError("invalid_runtime_root", "runtime_root must be a Path.")
        if self.available_gpus is not None:
            object.__setattr__(self, "available_gpus", kernel.canonical_gpu_ids(self.available_gpus, allow_empty=True))
        if self.instance_id is not None and type(self.instance_id) is not kernel.InstanceId:
            raise kernel.ValidationError("invalid_instance_id", "instance_id must be InstanceId | None.")
        for name in _POSITIVE_FLOATS:
            object.__setattr__(self, name, _require_pos(getattr(self, name), name))
        for name in _NONNEG_FLOATS:
            object.__setattr__(self, name, kernel.require_finite_float(getattr(self, name), name, min_value=0.0))
        port_budget = self.shutdown_port_budget_s
        if port_budget > MAX_SHUTDOWN_PORT_BUDGET_S:
            raise kernel.ValidationError(
                "invalid_shutdown_port_budget_s", f"shutdown_port_budget_s must be <= {MAX_SHUTDOWN_PORT_BUDGET_S}."
            )
        if self.normal_drain_budget_s + self.stop_epoch_budget_s > port_budget:
            raise kernel.ValidationError(
                "invalid_shutdown_budgets",
                "normal_drain_budget_s + stop_epoch_budget_s must be <= shutdown_port_budget_s.",
            )
        if type(self.agent_version) is not str or not self.agent_version:
            raise kernel.ValidationError("invalid_agent_version", "agent_version must be a non-empty str.")
        if self.log_path is not None:
            if not isinstance(self.log_path, (str, Path)):
                raise kernel.ValidationError("invalid_log_path", "log_path must be str | Path | None.")
            raw_log = os.fspath(self.log_path)
            if not raw_log or "\x00" in raw_log:
                raise kernel.ValidationError("invalid_log_path", "log_path must be non-empty and NUL-free.")
        if self.log_max_bytes is not None:
            kernel.require_strict_int(self.log_max_bytes, "log_max_bytes", min_value=1)
        if self.capture_mode not in _VALID_CAPTURE_MODES:
            raise kernel.ValidationError("invalid_capture_mode", f"Invalid capture_mode: {self.capture_mode!r}.")
        kernel.require_strict_bool(self.install_signal_handlers, "install_signal_handlers")
        if type(self.periodic_hooks) is not tuple or any(not callable(hook) for hook in self.periodic_hooks):
            raise kernel.ValidationError("invalid_periodic_hooks", "periodic_hooks must be a tuple of callables.")

    @property
    def log_path_str(self) -> str | None:
        return None if self.log_path is None else os.fspath(self.log_path)

    @property
    def log_path_obj(self) -> Path | None:
        return None if self.log_path is None else Path(self.log_path)


@dataclass(frozen=True, slots=True)
class AgentRunResult:
    """Immutable outcome summary returned by ``AgentDaemon.run()`` / ``run_forever()``."""

    instance_id: kernel.InstanceId
    startup_sequence: int | None
    admitted: bool
    stop_reason: str | None
    handled_signal: int | None
    idle_exit_committed: bool
    idle_cleanup_complete: bool
    idle_cleanup_blocked_reason: str | None
    shutdown_duration_seconds: float
    port_shutdown_duration_seconds: float
    primary_exception: str | None
    cleanup_steps: Mapping[str, Any]
    ticks_executed: int
    sighup_count: int = 0

    def __post_init__(self) -> None:
        if type(self.instance_id) is not kernel.InstanceId:
            raise kernel.ValidationError("invalid_instance_id", "instance_id must be InstanceId.")
        if self.startup_sequence is not None:
            kernel.require_strict_int(self.startup_sequence, "startup_sequence", min_value=1)
        for flag in ("admitted", "idle_exit_committed", "idle_cleanup_complete"):
            kernel.require_strict_bool(getattr(self, flag), flag)
        kernel.require_strict_int(self.ticks_executed, "ticks_executed", min_value=0)
        kernel.require_strict_int(self.sighup_count, "sighup_count", min_value=0)
        object.__setattr__(self, "cleanup_steps", MappingProxyType(dict(self.cleanup_steps)))


@dataclass(slots=True)
class _RuntimeHandles:
    commit_lane: LocalCommitLane | None = None
    telemetry_writer: TelemetryWriter | None = None
    gpu_probe_slot: GpuProbeSlot | None = None
    idle_read_slot: IdleReadSlot | None = None
    idle_controller: IdleController | None = None
    reactor: AgentReactor | None = None
    working_set: WorkingSetManager | None = None
    fault_store: telemetry.FaultStore | None = None


class AgentDaemon:
    """Single-active daemon orchestrating Rank 10, lifecycle Rank 15, signals, and shutdown."""

    def __init__(
        self,
        config: AgentDaemonConfig,
        *,
        paths: machine.MachinePaths,
        identity: machine.MachineIdentity,
        config_store: machine.MachineConfigStore,
        registry: machine.ProjectRegistry,
        lifecycle_store: machine.AgentLifecycleStore,
        capacity: machine.CapacityLedger,
        gpu_policy_store: machine.GpuPolicyStore,
        external_vram: machine.ExternalVramObserver,
        port: isolation.ProjectPort,
        supervisor: execution.AttemptSupervisor | None = None,
        idle_controller: IdleController | None = None,
        launcher: execution.DetachedRunnerLauncher | None = None,
        commit_lane: LocalCommitLane | None = None,
        telemetry_writer: TelemetryWriter | None = None,
        execution_sync_sink: AgentExecutionSyncSink | None = None,
        responsibility_sink: AgentResponsibilitySink | None = None,
        idle_controller_factory: Callable[[int, LocalCommitLane], IdleController] | None = None,
        wake_turn_loader: Callable[[], int | None] | None = None,
        live_attempts_loader: Callable[[], Sequence[LiveAttemptRef]] | None = None,
        runner_argv_builder: Callable[..., tuple[str, ...]] | None = None,
        local_capabilities: kernel.PrincipalCapabilities = _DEFAULT_LOCAL_CAPS,
        shared_capabilities: kernel.PrincipalCapabilities = _DEFAULT_SHARED_CAPS,
        machine_name: kernel.MachineName | None = None,
        runtime_generation: int | None = None,
        clock_mono: Callable[[], float] = time.monotonic,
        clock_wall: Callable[[], float] = time.time,
        clock_utc_fn: Callable[[], str] | None = None,
    ) -> None:
        if type(config) is not AgentDaemonConfig:
            raise kernel.ValidationError("invalid_daemon_config", "config must be AgentDaemonConfig.")
        if not isinstance(paths, machine.MachinePaths) or not isinstance(lifecycle_store, machine.AgentLifecycleStore):
            raise kernel.ValidationError("invalid_daemon_args", "Expected MachinePaths and AgentLifecycleStore.")
        if not isinstance(capacity, machine.CapacityLedger):
            raise kernel.ValidationError("invalid_capacity", "capacity must be CapacityLedger.")
        if runtime_generation is not None:
            kernel.require_strict_int(runtime_generation, "runtime_generation", min_value=1)
        self._config = config
        self._paths = paths
        self._identity = identity
        self._config_store = config_store
        self._registry = registry
        self._lifecycle_store = lifecycle_store
        self._capacity = capacity
        self._gpu_policy_store = gpu_policy_store
        self._external_vram = external_vram
        self._port = port
        self._supervisor = supervisor
        self._launcher = launcher
        self._injected_idle_controller = idle_controller
        self._injected_commit_lane = commit_lane
        self._injected_telemetry_writer = telemetry_writer
        self._execution_sync_sink = execution_sync_sink
        self._responsibility_sink = responsibility_sink
        self._idle_controller_factory = idle_controller_factory
        self._wake_turn_loader = wake_turn_loader
        self._live_attempts_loader = live_attempts_loader
        self._runner_argv_builder = runner_argv_builder
        self._local_capabilities = local_capabilities
        self._shared_capabilities = shared_capabilities
        self._machine_name = machine_name
        self._requested_runtime_generation = runtime_generation
        self._clock_mono = clock_mono
        self._clock_wall = clock_wall
        self._clock_utc = clock_utc_fn
        self._instance_id = config.instance_id or kernel.InstanceId(secrets.token_hex(16))
        self._lock_hierarchy = storage.LockHierarchy()
        self._pipe_lock = threading.Lock()
        self._sig_r_fd: int | None = None
        self._sig_w_fd: int | None = None
        self._running = False
        self._lifecycle_activated = False
        self._idle_exit_committed = False
        self._startup_sequence: int | None = None
        self._handled_signal: int | None = None
        self._stop_reason: str | None = None
        self._started_at: str | None = None
        self._state: ReactorState | None = None
        self._sighup_count = 0
        self._effective_log_max_bytes: int | None = config.log_max_bytes
        self._handles = _RuntimeHandles()

    @property
    def instance_id(self) -> kernel.InstanceId:
        return self._instance_id

    @property
    def startup_sequence(self) -> int | None:
        return self._startup_sequence

    @property
    def idle_exit_committed(self) -> bool:
        return self._idle_exit_committed

    @property
    def sighup_count(self) -> int:
        return self._sighup_count

    @property
    def state(self) -> ReactorState | None:
        return self._state

    def _scheduler_lock_key(self) -> storage.LockKey:
        rank = int(LocalSchedulerAuthorityLockRank.SCHEDULER_AUTHORITY)
        return storage.LockKey("local", rank, self._paths.scheduler_lock)

    def _utc_now(self) -> str:
        if self._clock_utc is not None:
            return self._clock_utc()
        return kernel.format_utc_seconds(datetime.fromtimestamp(self._clock_wall(), tz=timezone.utc))

    def _build_result(
        self,
        *,
        admitted: bool,
        stop_reason: str | None,
        cleanup_steps: Mapping[str, Any],
        idle_ok: bool = True,
        idle_blocked: str | None = None,
        total_dur: float = 0.0,
        port_dur: float = 0.0,
        primary_exc: str | None = None,
        ticks: int = 0,
    ) -> AgentRunResult:
        return AgentRunResult(
            instance_id=self._instance_id,
            startup_sequence=self._startup_sequence,
            admitted=admitted,
            stop_reason=stop_reason,
            handled_signal=self._handled_signal if admitted else None,
            idle_exit_committed=self._idle_exit_committed if admitted else False,
            idle_cleanup_complete=idle_ok,
            idle_cleanup_blocked_reason=idle_blocked,
            shutdown_duration_seconds=total_dur,
            port_shutdown_duration_seconds=port_dur,
            primary_exception=primary_exc,
            cleanup_steps=cleanup_steps,
            ticks_executed=ticks,
            sighup_count=self._sighup_count,
        )

    def _open_signal_pipe(self) -> int:
        r_fd, w_fd = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
        with self._pipe_lock:
            self._sig_r_fd, self._sig_w_fd = r_fd, w_fd
        return r_fd

    def _close_signal_pipe(self) -> None:
        with self._pipe_lock:
            fds = (self._sig_r_fd, self._sig_w_fd)
            self._sig_r_fd = self._sig_w_fd = None
        for fd in fds:
            if fd is not None:
                with contextlib.suppress(OSError):
                    os.close(fd)

    def _install_signal_handlers(self) -> dict[int, Any]:
        if not self._config.install_signal_handlers:
            return {}
        saved: dict[int, Any] = {}

        def _handler(signum: int, _frame: FrameType | None) -> None:
            payload = _SIG_BYTES.get(signum)
            w_fd = self._sig_w_fd
            if payload is not None and w_fd is not None:
                with contextlib.suppress(OSError):
                    os.write(w_fd, payload)

        try:
            for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                saved[int(sig)] = signal.getsignal(sig)
                signal.signal(sig, _handler)
        except ValueError:
            self._restore_signal_handlers(saved)
            return {}
        return saved

    def _restore_signal_handlers(self, saved: Mapping[int, Any]) -> None:
        for sig_num, prev in saved.items():
            with contextlib.suppress(OSError, ValueError):
                signal.signal(sig_num, prev)

    def _drain_signal_pipe(self) -> None:
        with self._pipe_lock:
            r_fd = self._sig_r_fd
        if r_fd is None:
            return
        raw = bytearray()
        with contextlib.suppress(BlockingIOError, OSError):
            while chunk := os.read(r_fd, 256):
                raw.extend(chunk)
        for byte in raw:
            decoded = _BYTE_TO_SIG.get(byte)
            if decoded is None:
                continue
            signum, reason = decoded
            if reason is None:
                self._sighup_count += 1
            elif self._handled_signal is None:
                self._handled_signal, self._stop_reason = signum, reason
                if self._state is not None:
                    self._state.stop_requested_signal, self._state.stop_reason = signum, reason

    def _on_signal_pipe_ready(self, fd: int) -> None:
        if fd == self._sig_r_fd:
            self._drain_signal_pipe()

    def request_stop(self, signum: int = signal.SIGTERM, *, reason: str = "requested_stop") -> None:
        """Request non-blocking daemon termination via the self-pipe when running."""
        sig_int = int(signum)
        if self._handled_signal is None:
            self._handled_signal, self._stop_reason = sig_int, reason
        if self._state is not None:
            self._state.stop_requested_signal, self._state.stop_reason = sig_int, reason
        with self._pipe_lock:
            w_fd = self._sig_w_fd
        if w_fd is not None:
            with contextlib.suppress(BlockingIOError, OSError):
                os.write(w_fd, _SIG_BYTES.get(sig_int, b"T"))

    def _advance_lifecycle_to_active(
        self,
        *,
        runtime_id: kernel.RuntimeId,
        owner: machine.LifecycleOwner,
        registry_revision: kernel.Revision,
    ) -> machine.LifecycleHandoffRecord | str:
        """Atomically advance Rank 15 lifecycle to ``ACTIVE`` while holding Rank 10."""
        timestamp = self._utc_now()
        rejection_reason: str | None = None
        entered_starting = False

        def _make_active(current: machine.LifecycleHandoffRecord) -> machine.LifecycleHandoffRecord:
            return replace(
                current,
                state="ACTIVE",
                registry_revision=registry_revision,
                exiting_from_wake_turn=None,
                owner=owner,
                owner_exited=False,
                handover=None,
                updated_at=timestamp,
            )

        def _enter_or_adopt(
            current: machine.LifecycleHandoffRecord | None,
        ) -> machine.LifecycleHandoffRecord | None:
            nonlocal rejection_reason, entered_starting
            if current is not None:
                if current.state == "STARTING" and current.owner is not None:
                    if current.owner.instance_id != self._instance_id:
                        rejection_reason = "lifecycle_owner_mismatch"
                        return None
                    return _make_active(current)
                if current.handover is not None and _is_handover_active(current.handover, owner.boot_id):
                    rejection_reason = "lifecycle_handover_active"
                    return None
                next_seq, next_wake = current.startup_sequence + 1, current.local_wake_turn
            else:
                next_seq, next_wake = 1, 0
            entered_starting = True
            return machine.LifecycleHandoffRecord(
                schema_version=2,
                state="STARTING",
                runtime_id=runtime_id,
                startup_sequence=next_seq,
                registry_revision=registry_revision,
                exiting_from_wake_turn=None,
                owner=owner,
                owner_exited=False,
                handover=None,
                updated_at=timestamp,
                local_wake_turn=next_wake,
            )

        first = self._lifecycle_store.locked_update(_enter_or_adopt, blocking=True)
        if isinstance(first, machine.BusyLockYield):
            return "lifecycle_lock_busy"
        if rejection_reason is not None or first is None:
            return rejection_reason or "lifecycle_owner_mismatch"
        if not entered_starting:
            return first

        activate_mismatch = False

        def _activate(
            current: machine.LifecycleHandoffRecord | None,
        ) -> machine.LifecycleHandoffRecord | None:
            nonlocal activate_mismatch
            if (
                current is None
                or current.state != "STARTING"
                or current.handover is not None
                or current.owner is None
                or current.owner.instance_id != self._instance_id
            ):
                activate_mismatch = True
                return None
            return _make_active(current)

        second = self._lifecycle_store.locked_update(_activate, blocking=True)
        if isinstance(second, machine.BusyLockYield):
            return "lifecycle_lock_busy"
        return "lifecycle_owner_mismatch" if (activate_mismatch or second is None) else second

    def _mark_lifecycle_stopped(self, steps: dict[str, Any], *, budget_s: float) -> None:
        if not self._lifecycle_activated:
            return
        timestamp = self._utc_now()
        deadline = time.monotonic() + max(0.0, budget_s)

        def _stop(current: machine.LifecycleHandoffRecord | None) -> machine.LifecycleHandoffRecord | None:
            if current is None or (current.owner is not None and current.owner.instance_id != self._instance_id):
                return None
            if current.state == "STOPPED" and current.owner_exited:
                return None
            return replace(
                current, state="STOPPED", exiting_from_wake_turn=None, owner_exited=True, updated_at=timestamp
            )

        while True:
            try:
                updated = self._lifecycle_store.locked_update(_stop, blocking=False)
            except Exception as exc:  # noqa: BLE001 — preserve cleanup diagnostics.
                steps["lifecycle_stopped"] = f"error:{type(exc).__name__}"
                return
            if not isinstance(updated, machine.BusyLockYield):
                steps["lifecycle_stopped"] = "ok"
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                steps["lifecycle_stopped"] = "busy_lock_timeout"
                return
            time.sleep(min(_LIFECYCLE_STOP_RETRY_SLEEP_S, remaining))

    def try_commit_idle_exit(self, proof: IdleExitProof) -> bool:
        """Atomically commit ``ACTIVE -> EXITING(owner_exited=False)`` under Rank 10 -> 15 (``LOCK_NB``)."""
        st = self._state
        if not isinstance(proof, IdleExitProof) or not proof.can_exit or st is None:
            return False
        if self._idle_exit_committed or self._handled_signal is not None or st.stop_requested_signal is not None:
            return False
        if proof.instance_id is None or proof.instance_id != self._instance_id:
            return False
        if proof.registry_revision is None or proof.registry_revision != st.registry_revision:
            return False
        if proof.executor_epoch not in (None, st.executor_epoch):
            return False
        self._lock_hierarchy.assert_held(self._scheduler_lock_key(), min_mode="exclusive")
        observed_wake: int | None = None
        wake_mismatch = False

        def _commit(current: machine.LifecycleHandoffRecord | None) -> machine.LifecycleHandoffRecord | None:
            nonlocal observed_wake, wake_mismatch
            if current is None or current.state != "ACTIVE" or current.handover is not None or current.owner_exited:
                return None
            if current.owner is None or current.owner.instance_id != proof.instance_id:
                return None
            live_registry_rev = self._registry.load_uncached().revision
            if live_registry_rev != proof.registry_revision or current.registry_revision > proof.registry_revision:
                return None
            authoritative_wake = current.local_wake_turn
            if self._wake_turn_loader is not None and (loaded := self._wake_turn_loader()) is not None:
                authoritative_wake = max(authoritative_wake, loaded)
            observed_wake = authoritative_wake
            if authoritative_wake != proof.local_wake_turn or proof.local_wake_turn != st.local_wake_turn:
                wake_mismatch = True
                return None
            return replace(
                current,
                state="EXITING",
                registry_revision=proof.registry_revision,
                exiting_from_wake_turn=proof.local_wake_turn,
                owner_exited=False,
                handover=None,
                updated_at=self._utc_now(),
            )

        reg_lock = storage.LockKey("local", int(machine.LocalRegistryLockRank.REGISTRY), self._paths.registry_lock)
        updated = self._lifecycle_store.locked_update(_commit, blocking=False, extra_shared_locks=(reg_lock,))
        if isinstance(updated, machine.BusyLockYield):
            return False
        if updated is None:
            if wake_mismatch:
                st.idle_since_mono = None
                affected: Sequence[isolation.BindingKey] = ()
                ws = self._handles.working_set
                prev_ws_wake = ws.local_wake_turn if ws is not None else st.local_wake_turn
                if observed_wake is not None and (observed_wake > st.local_wake_turn or observed_wake > prev_ws_wake):
                    if ws is not None:
                        with contextlib.suppress(kernel.ValidationError):
                            affected = ws.invalidate_on_wake_turn(observed_wake)
                    st.local_wake_turn = max(st.local_wake_turn, observed_wake)
                if self._handles.reactor is not None:
                    self._handles.reactor.reset_idle_exit_tracking(affected, now_mono=self._clock_mono())
            return False
        self._idle_exit_committed = True
        self._stop_reason = st.stop_reason = "idle_exit"
        return True

    def _assemble_runtime(
        self,
        runtime_id: kernel.RuntimeId,
        host_id: kernel.HostId,
        boot_id: kernel.BootId,
        pid: int,
        start_ticks: int,
        executor_epoch: kernel.Epoch,
        startup_sequence: int,
        lifecycle_wake_turn: int,
        agent_cfg: machine.AgentConfig | None,
        registry_snap: machine.RegistrySnapshot,
        sig_r_fd: int,
    ) -> AgentReactor:
        cfg = self._config
        handles = _RuntimeHandles()
        self._handles = handles

        def _wake_reactor() -> None:
            if handles.reactor is not None:
                handles.reactor.wake()

        effective_log_max_bytes = (
            cfg.log_max_bytes
            if cfg.log_max_bytes is not None
            else (agent_cfg.log_max_bytes if agent_cfg is not None else _DEFAULT_LOG_MAX_BYTES)
        )
        self._effective_log_max_bytes = effective_log_max_bytes
        lane = self._injected_commit_lane or LocalCommitLane(
            self._capacity, slow_threshold_s=cfg.local_commit_slow_threshold_s
        )
        handles.commit_lane = lane
        writer = self._injected_telemetry_writer or TelemetryWriter(
            self._paths,
            log_path=cfg.log_path_obj,
            log_max_bytes=effective_log_max_bytes,
            wake_callback=_wake_reactor,
        )
        handles.telemetry_writer = writer
        writer.append_log(
            f"{self._utc_now()} agent starting instance={self._instance_id.value} "
            f"pid={pid} mode={agent_cfg.agent_mode if agent_cfg is not None else 'on_demand'}"
        )
        gpu_slot = GpuProbeSlot(self._gpu_policy_store, self._external_vram, wake_callback=_wake_reactor)
        handles.gpu_probe_slot = gpu_slot
        idle_slot = IdleReadSlot(wake_callback=_wake_reactor)
        handles.idle_read_slot = idle_slot
        faults = telemetry.FaultStore()
        handles.fault_store = faults

        loaded_wake = self._wake_turn_loader() if self._wake_turn_loader is not None else None
        base_sample_seq = writer.read_max_disk_sample_seq() if isinstance(writer, TelemetryWriter) else 0
        st = ReactorState(
            runtime_id=runtime_id,
            instance_id=self._instance_id,
            startup_sequence=startup_sequence,
            host_id=host_id,
            boot_id=boot_id,
            pid=pid,
            start_ticks=start_ticks,
            executor_epoch=executor_epoch,
            registry_revision=registry_snap.revision,
            local_wake_turn=max(lifecycle_wake_turn, 0 if loaded_wake is None else loaded_wake),
            policy_rev_requested=agent_cfg.revision if agent_cfg is not None else kernel.Revision(0),
            policy_rev_acknowledged=agent_cfg.revision if agent_cfg is not None else None,
            agent_mode=agent_cfg.agent_mode if agent_cfg is not None else "on_demand",
            loop_interval_s=agent_cfg.loop_interval_s if agent_cfg is not None else cfg.loop_interval_s,
            sample_seq=base_sample_seq,
        )
        self._state = st
        ws = WorkingSetManager(state=st)
        handles.working_set = ws
        prog = ProgressMailboxReader(
            self._paths, startup_sequence=startup_sequence, fault_store=faults, clock=self._utc_now
        )
        machine_name = self._machine_name or (agent_cfg.machine_name if agent_cfg is not None else None)
        coordinator = DispatchCoordinator(
            st,
            self._port,
            lane,
            ledger=self._capacity,
            launcher=self._launcher,
            supervisor=self._supervisor,
            progress_reader=prog,
            fault_store=faults,
            machine_name=machine_name,
            runtime_root=self._paths.root,
            available_gpus=cfg.available_gpus,
            runner_argv_builder=self._runner_argv_builder,
            local_capabilities=self._local_capabilities,
            shared_capabilities=self._shared_capabilities,
            clock_mono=self._clock_mono,
            clock_utc_fn=self._clock_utc,
        )
        idle_ctrl = self._injected_idle_controller
        handles.idle_controller = idle_ctrl
        if idle_ctrl is None and self._idle_controller_factory is not None:
            idle_ctrl = self._idle_controller_factory(startup_sequence, lane)
            handles.idle_controller = idle_ctrl
        if isinstance(idle_ctrl, IdleController) and getattr(idle_ctrl, "_writer", None) is None and writer is not None:
            idle_ctrl.set_telemetry_writer(writer)

        exec_sync_sink = self._execution_sync_sink
        if exec_sync_sink is None and self._supervisor is not None:
            candidate = getattr(self._supervisor, "_sync_sink", None)
            if isinstance(candidate, AgentExecutionSyncSink):
                exec_sync_sink = candidate
        if isinstance(exec_sync_sink, AgentExecutionSyncSink):
            exec_sync_sink.set_submitter(coordinator.queue_external_port_request)
            coordinator.set_external_submit_failure_callback(
                lambda req, exc, sink=exec_sync_sink: sink.fail_submission(req, _port_submit_failure_reason(exc))
            )
        if self._supervisor is not None:
            self._supervisor.set_active_claim_checker(coordinator.is_claim_in_flight)
        resp_sink = self._responsibility_sink
        if resp_sink is None and self._supervisor is not None:
            candidate = getattr(self._supervisor, "_responsibilities", None)
            if isinstance(candidate, AgentResponsibilitySink):
                resp_sink = candidate
        if resp_sink is not None:
            resp_sink.update_authority(executor_epoch=executor_epoch, registry_revision=registry_snap.revision)

        reactor = AgentReactor(
            st,
            self._port,
            lane,
            coordinator,
            working_set=ws,
            supervisor=self._supervisor,
            launcher=self._launcher,
            idle_controller=idle_ctrl,
            execution_sync_sink=exec_sync_sink,
            responsibility_sink=resp_sink,
            gpu_probe_slot=gpu_slot,
            idle_read_slot=idle_slot,
            telemetry_writer=writer,
            fault_store=faults,
            registry=self._registry,
            config_store=self._config_store,
            lifecycle_store=self._lifecycle_store,
            wake_turn_loader=self._wake_turn_loader,
            live_attempts_loader=self._live_attempts_loader,
            on_idle_exit=self.try_commit_idle_exit,
            on_external_wake=self._on_signal_pipe_ready,
            periodic_hooks=cfg.periodic_hooks,
            external_wakeup_fds=(sig_r_fd,),
            agent_version=cfg.agent_version,
            log_path=cfg.log_path_str,
            log_max_bytes=effective_log_max_bytes,
            capture_mode=cfg.capture_mode,
            clock_mono=self._clock_mono,
            clock_wall=self._clock_wall,
            clock_utc_fn=self._clock_utc,
        )
        handles.reactor = reactor
        return reactor

    def _publish_instance(
        self,
        phase: telemetry.InstancePhase,
        *,
        primary_exc: str | None,
        steps: Mapping[str, Any],
        cleanup_outcome: str | None = None,
    ) -> int | None:
        writer, st, seq_no = self._handles.telemetry_writer, self._state, self._startup_sequence
        if writer is None or st is None or seq_no is None:
            return None
        st.sample_seq += 1
        with contextlib.suppress(Exception):
            payload = telemetry.build_instance_payload(
                runtime_id=st.runtime_id,
                instance_id=self._instance_id,
                sample_seq=st.sample_seq,
                startup_sequence=seq_no,
                agent_version=self._config.agent_version,
                boot_id=st.boot_id,
                pid=st.pid,
                start_ticks=st.start_ticks,
                started_at=self._started_at or self._utc_now(),
                phase=phase,
                admitted=not st.admission_degraded.active,
                configured_agent_mode=st.agent_mode,
                observed_agent_mode=st.agent_mode,
                policy_revision_requested=st.policy_rev_requested.value,
                policy_revision_acknowledged=st.policy_rev_acknowledged.value if st.policy_rev_acknowledged else None,
                registry_revision=st.registry_revision.value if st.registry_revision is not None else None,
                ready=phase == "active" and st.cold_census_complete and not st.admission_degraded.active,
                waiting_for_first_registration=not st.has_consumed_binding,
                capture_mode=self._config.capture_mode,
                log_path=self._config.log_path_str,
                effective_log_max_bytes=self._effective_log_max_bytes,
                stop_reason=self._stop_reason or st.stop_reason,
                handled_signal=self._handled_signal,
                primary_exception=primary_exc,
                cleanup_outcome=cleanup_outcome,
                cleanup_steps=steps,
                persisted_at=self._utc_now(),
            )
            writer.publish_coalesced("instance", st.sample_seq, payload)
            return st.sample_seq
        return None

    def _shutdown_port(self, steps: dict[str, Any]) -> float:
        cfg, port_start = self._config, self._clock_mono()
        deadline = port_start + cfg.shutdown_port_budget_s

        def _drain() -> None:
            grace = min(cfg.normal_drain_budget_s, max(0.0, deadline - self._clock_mono()))
            self._port.drain_normal_epoch(grace_seconds=grace)

        _run_step(steps, "port_drain", _drain)
        remaining = deadline - self._clock_mono()
        if remaining > 0.0:
            stop_budget = min(cfg.stop_epoch_budget_s, remaining)

            def _stop_epoch() -> None:
                self._port.begin_stop_epoch(budget_seconds=stop_budget)
                self._port.end_stop_epoch()

            _run_step(steps, "port_stop_epoch", _stop_epoch)
        else:
            steps["port_stop_epoch"] = "skipped_budget_exhausted"
        _run_step(steps, "port_close", self._port.close)
        return max(0.0, self._clock_mono() - port_start)

    def _cleanup_active_idle(
        self, idle_ctrl: IdleController, commit_lane: LocalCommitLane | None, steps: dict[str, Any]
    ) -> tuple[bool, str | None]:
        now, allowance = self._clock_mono(), self._config.idle_shutdown_cleanup_allowance_s
        stop_deadline = idle_ctrl.active_stop_deadline_mono()
        cleanup_deadline = max(now + allowance, (stop_deadline + allowance) if stop_deadline is not None else 0.0)
        complete, blocked_reason = True, None
        while idle_ctrl.has_active_lease():
            _drain_lane_into_idle(idle_ctrl, commit_lane)
            with contextlib.suppress(Exception):
                idle_ctrl.tick(
                    training_signal="busy",
                    config=None,
                    gpu_probe=None,
                    idle_read=None,
                    admission_allowed=False,
                    now_mono=self._clock_mono(),
                    now_wall=self._clock_wall(),
                )
            if not idle_ctrl.has_active_lease():
                break
            remaining = cleanup_deadline - self._clock_mono()
            if remaining <= 0.0:
                complete, blocked_reason = False, f"idle_cleanup_timeout:{idle_ctrl.state().reason}"
                break
            poller, registered = select.poll(), False
            sources = list(idle_ctrl.poll_fds())
            if commit_lane is not None:
                sources.append((commit_lane.wake_fd(), select.POLLIN))
            for fd, mask in sources:
                if fd >= 0:
                    with contextlib.suppress(OSError, ValueError):
                        poller.register(fd, mask)
                        registered = True
            wait_ms = max(1, min(_IDLE_POLL_SLICE_MS, int(remaining * 1000.0)))
            if registered:
                with contextlib.suppress(InterruptedError, OSError):
                    poller.poll(wait_ms)
            else:
                time.sleep(wait_ms / 1000.0)
        steps["idle_cleanup"] = "complete" if complete else blocked_reason
        return complete, blocked_reason

    def _shutdown(self, *, primary_exc: str | None) -> tuple[bool, str | None, float, float, dict[str, Any]]:
        cfg, handles, steps, shutdown_start = self._config, self._handles, dict[str, Any](), self._clock_mono()
        self._drain_signal_pipe()
        idle_ctrl, commit_lane = handles.idle_controller or self._injected_idle_controller, handles.commit_lane
        if idle_ctrl is not None:
            _run_step(steps, "idle_revoke", lambda: idle_ctrl.begin_shutdown(now_mono=self._clock_mono()))
            _drain_lane_into_idle(idle_ctrl, commit_lane)
        port_duration = self._shutdown_port(steps)
        idle_ran, idle_ok, idle_blocked = False, True, None
        if idle_ctrl is not None and idle_ctrl.has_active_lease():
            idle_ran = True
            idle_ok, idle_blocked = self._cleanup_active_idle(idle_ctrl, commit_lane, steps)
        if idle_ctrl is not None:
            _run_step(steps, "idle_controller_close", idle_ctrl.close)

        def _bounded(default_s: float) -> float:
            if idle_ran:
                return default_s
            return min(default_s, max(0.0, cfg.shutdown_port_budget_s - (self._clock_mono() - shutdown_start)))

        if commit_lane is not None:
            steps["commit_lane_stop"] = _stop_label(
                commit_lane.stop(join_timeout_s=_bounded(cfg.local_commit_stop_timeout_s))
            )
        if handles.gpu_probe_slot is not None:
            steps["gpu_probe_close"] = _stop_label(
                handles.gpu_probe_slot.close(timeout_s=_bounded(_PROBE_CLOSE_TIMEOUT_S))
            )
        if handles.idle_read_slot is not None:
            steps["idle_read_close"] = _stop_label(
                handles.idle_read_slot.close(timeout_s=_bounded(_PROBE_CLOSE_TIMEOUT_S))
            )
        if self._launcher is not None:
            _run_step(
                steps, "launcher_close", lambda: self._launcher.close(timeout_seconds=_bounded(_PROBE_CLOSE_TIMEOUT_S))
            )
        self._mark_lifecycle_stopped(steps, budget_s=_bounded(_LIFECYCLE_STOP_MAX_BUDGET_S))
        if handles.telemetry_writer is not None:
            outcome = _cleanup_outcome(primary_exc, idle_ok=idle_ok, steps=steps)
            handles.telemetry_writer.append_log(
                f"{self._utc_now()} agent stopping instance={self._instance_id.value} "
                f"outcome={outcome} primary_exc={primary_exc or 'none'}"
            )
            published_seq = self._publish_instance(
                "stopped", primary_exc=primary_exc, steps=steps, cleanup_outcome=outcome
            )
            remaining_close, flushed = _flush_instance_snapshot(
                handles.telemetry_writer, published_seq, budget_s=_bounded(cfg.telemetry_close_timeout_s)
            )
            if not flushed:
                steps["terminal_instance_flush"] = (
                    "publish_failed" if published_seq is None else "discarded_or_timed_out"
                )
            steps["telemetry_close"] = _stop_label(handles.telemetry_writer.close(timeout_s=remaining_close))
        if handles.reactor is not None:
            _run_step(steps, "reactor_close", handles.reactor.close)
        return idle_ok, idle_blocked, max(0.0, self._clock_mono() - shutdown_start), port_duration, steps

    def run(self, *, stop_event: threading.Event | None = None, max_ticks: int | None = None) -> AgentRunResult:
        """Acquire Rank 10, execute handshake/reactor loop, and run graded shutdown."""
        if self._running:
            raise kernel.ValidationError("daemon_already_running", "AgentDaemon.run() is not re-entrant.")
        self._running = True
        try:
            with self._lock_hierarchy.exclusive(self._scheduler_lock_key(), blocking=False, create=True) as acq:
                if not acq.acquired:
                    return self._build_result(
                        admitted=False, stop_reason="scheduler_lock_held", cleanup_steps={"scheduler_lock": "busy"}
                    )
                return self._run_with_scheduler_lock(stop_event=stop_event, max_ticks=max_ticks)
        finally:
            self._running = False

    def _run_with_scheduler_lock(self, *, stop_event: threading.Event | None, max_ticks: int | None) -> AgentRunResult:
        saved_handlers: dict[int, Any] = {}
        primary_exc: str | None = None
        ticks = 0
        try:
            ident, cur_gen = self._identity.load_readonly(), self._identity.load_current_generation_readonly()
            if ident is None or cur_gen is None:
                return self._build_result(
                    admitted=False, stop_reason="machine_identity_missing", cleanup_steps={"identity": "missing"}
                )
            if cur_gen.runtime_id != ident.runtime_id:
                return self._build_result(
                    admitted=False, stop_reason="runtime_id_mismatch", cleanup_steps={"identity": "mismatch"}
                )
            host_id = kernel.HostId(storage.os_env.read_host_machine_id())
            boot_id, pid = kernel.BootId(storage.os_env.read_boot_id()), os.getpid()
            proc_obs = storage.os_env.observe_process_identity(pid)
            if proc_obs.state != "present" or proc_obs.stat is None:
                return self._build_result(
                    admitted=False,
                    stop_reason="process_identity_unavailable",
                    cleanup_steps={"process": str(proc_obs.reason)},
                )
            start_ticks = proc_obs.stat.start_time_ticks
            reg_snap, agent_cfg = self._registry.load_snapshot(), self._config_store.load_readonly()
            self._started_at = self._utc_now()
            sig_r_fd = self._open_signal_pipe()
            saved_handlers = self._install_signal_handlers()
            owner = machine.LifecycleOwner(self._instance_id, boot_id, pid, start_ticks)
            active = self._advance_lifecycle_to_active(
                runtime_id=ident.runtime_id, owner=owner, registry_revision=reg_snap.revision
            )
            if isinstance(active, str):
                self._restore_signal_handlers(saved_handlers)
                self._close_signal_pipe()
                return self._build_result(admitted=False, stop_reason=active, cleanup_steps={"lifecycle": active})
            self._startup_sequence, self._lifecycle_activated = active.startup_sequence, True
            lease_init = self._capacity.initialize_preemptible_lease_slot(
                runtime_generation=self._requested_runtime_generation,
                capabilities=self._local_capabilities,
                blocking=True,
            )
            if isinstance(lease_init, machine.BusyLockYield):
                self._stop_reason = "preemptible_lease_init_busy"
                return self._finish_after_shutdown(primary_exc=None, ticks=0, saved_handlers=saved_handlers)
            executor_epoch = self._port.begin_epoch()
            reactor = self._assemble_runtime(
                ident.runtime_id,
                host_id,
                boot_id,
                pid,
                start_ticks,
                executor_epoch,
                active.startup_sequence,
                active.local_wake_turn,
                agent_cfg,
                reg_snap,
                sig_r_fd,
            )
            self._publish_instance("active", primary_exc=None, steps={})
            start_seq = reactor.tick_sequence
            reactor.run_loop(stop_event=stop_event, max_ticks=max_ticks)
            ticks = max(0, reactor.tick_sequence - start_seq)
            if self._stop_reason is None:
                state_reason = self._state.stop_reason if self._state is not None else None
                fallback = (
                    "stop_event" if (stop_event and stop_event.is_set()) else ("max_ticks" if max_ticks else None)
                )
                self._stop_reason = state_reason or fallback
        except Exception as exc:  # noqa: BLE001 — record primary failure and run graded shutdown.
            primary_exc, self._stop_reason = f"{type(exc).__name__}: {exc}", self._stop_reason or "exception"
        return self._finish_after_shutdown(primary_exc=primary_exc, ticks=ticks, saved_handlers=saved_handlers)

    def _finish_after_shutdown(
        self, *, primary_exc: str | None, ticks: int, saved_handlers: Mapping[int, Any]
    ) -> AgentRunResult:
        try:
            idle_ok, idle_blocked, total_dur, port_dur, steps = self._shutdown(primary_exc=primary_exc)
        finally:
            self._restore_signal_handlers(saved_handlers)
            self._close_signal_pipe()
        return self._build_result(
            admitted=True,
            stop_reason=self._stop_reason,
            cleanup_steps=steps,
            idle_ok=idle_ok,
            idle_blocked=idle_blocked,
            total_dur=total_dur,
            port_dur=port_dur,
            primary_exc=primary_exc,
            ticks=ticks,
        )

    def run_forever(self) -> AgentRunResult:
        """Run the daemon until a stop signal or committed ``on_demand`` idle exit."""
        return self.run()


__all__ = (
    "AgentDaemon",
    "AgentDaemonConfig",
    "AgentRunResult",
    "LocalSchedulerAuthorityLockRank",
    "PeriodicHook",
)
