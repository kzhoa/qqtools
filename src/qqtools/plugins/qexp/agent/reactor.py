"""Single-writer event-driven 6-phase ``AgentReactor`` for ``qexp.agent``.

Exclusively calls ``ProjectPort.poll()`` and ``LocalCommitLane.drain_completions()`` with per-source isolation.
"""

from __future__ import annotations

import contextlib
import math
import os
import select
import selectors
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Final, Literal, TypeVar

from qqtools.version import __version__ as _QQTOOLS_VERSION

from .. import execution as _ex
from .. import isolation as _iso
from .. import kernel as _k
from .. import machine as _m
from .. import storage as _s
from . import dispatch as _dp
from . import idle_controller as _ic
from . import local_lanes as _ll
from . import local_probes as _lp
from . import progress_mailbox as _pm
from . import state as _st
from . import sync_adapter as _sa
from . import telemetry as _tm
from . import working_set as _ws

_T = TypeVar("_T")
LOCAL_CLEANUP_DEFERRAL_SECONDS: Final[float] = 5.0
_STALE_MULT: Final[float] = 3.0
_CAP_HELD: Final[frozenset[str]] = frozenset(st.value for st in _m.CAPACITY_HELD_STATES)
_IDLE_ACTIVE: Final[frozenset[str]] = frozenset({"preparing", "spawning", "armed", "stopping"})
_OBS_ERRS: Final[tuple[str, ...]] = (
    "phase0_gpu_probe:",
    "phase3_idle_config:",
    "quiescence_summary:",
    "handoff_snapshot:",
)
_HB_ENQ_ERRS: Final[tuple[str, ...]] = (
    "port_submit:PublishMachineSnapshot:",
    "port_submit:ValidateAndRenewRegistration:",
    "collect_snapshots:",
    "collect_renewals:",
    "port_health:",
    "port_in_flight:",
    "arbiter_select:",
)
_UNVERIFIED_LEASE: Final = _m.PreemptibleLeaseObservation(
    present=False,
    valid=False,
    slot=None,
    reason=_k.ReasonRef("agent", "idle_lease_unverified"),
    matches_bound_generation=None,
)
_OB_ADV: Final = _iso.OperationKind.ADVANCE_OBLIGATION_STEP
_OB_OBS: Final = _iso.OperationKind.OBSERVE_SCOPE_STATE
_OB_CAND: Final = _iso.OperationKind.OBSERVE_CANDIDATES
_MAX_CONSECUTIVE_YIELD_ADV: Final[int] = 4
_ADV_WAIT_BACKOFF_SECONDS: Final[float] = 1.0
_SCOPE_MAINT_BACKLOG_INTERVAL_S: Final[float] = 10.0
_SCOPE_MAINT_IDLE_INTERVAL_S: Final[float] = 300.0


def _format_utc(wall_s: float) -> str:
    return _k.format_utc_seconds(datetime.fromtimestamp(wall_s, tz=timezone.utc))


def _guarded(errs: list[str], label: str, fn: Callable[[], _T], default: _T) -> _T:
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001 — per-source isolation prevents cross-phase cascade.
        errs.append(f"{label}:{type(exc).__name__}")
        return default


def _close_fds(*fds: int | None) -> None:
    for fd in fds:
        if fd is not None:
            with contextlib.suppress(OSError):
                os.close(fd)


def _snapshot_item_dict(item: _dp.SnapshotProgressionItem) -> dict[str, Any]:
    binding_key = item.binding_key
    request_id = item.request_id
    return {
        "project_id": binding_key.project_id.value,
        "stage": item.stage,
        "overdue": item.overdue,
        "binding_generation": binding_key.binding_gen.value,
        "publication_sequence": item.publication_sequence,
        "request_id": request_id.value if request_id is not None else None,
        "consecutive_failures": item.consecutive_failures,
        "worker_elapsed_seconds": item.worker_elapsed_seconds,
        "reason_code": item.reason_code,
        "effective_stale_after_seconds": item.effective_stale_after_seconds,
    }


def _gpu_probe_dict(probe: _lp.GpuProbeSnapshot | None) -> dict[str, Any]:
    ext = probe.external_vram if probe is not None else None
    per_gpu_mib = {str(gpu): usage for gpu, usage in sorted(ext.per_gpu_external_mib.items())} if ext else {}
    return {
        "status": probe.status if probe is not None else "unknown",
        "observed_at": probe.observed_at if probe is not None else None,
        "visible_gpu_ids": list(probe.visible_gpu_ids) if probe is not None else [],
        "external_busy_gpu_ids": list(probe.external_busy_gpu_ids) if probe is not None else [],
        "idle_excluded_gpu_ids": list(probe.idle_excluded_gpu_ids) if probe is not None else [],
        "accounting_mode": ext.accounting_mode if ext is not None else "unavailable",
        "per_gpu_external_mib": per_gpu_mib,
    }


@dataclass(slots=True)
class _LaneHealthTracker:
    seq: int = 0
    fails: int = 0
    max_fails: int = 0
    ok_at: str | None = None
    ok_mono: float | None = None
    err_at: str | None = None
    err_mono: float | None = None
    last_err: str | None = None

    def record(self, ok: bool, now: float, at: str, err: str) -> None:
        self.seq += 1
        if ok:
            self.fails = 0
            self.ok_at = at
            self.ok_mono = now
            self.last_err = None
        else:
            self.fails += 1
            self.err_at = at
            self.err_mono = now
            self.last_err = err
            self.max_fails = max(self.max_fails, self.fails)

    def classify(self, now: float, stale_after_s: float) -> _tm.LaneHealthState:
        last_completed = self.ok_mono if self.ok_mono is not None else self.err_mono
        failure_started = self.err_mono if self.fails > 0 else None
        return _tm.classify_lane_health(
            cycle_sequence=self.seq,
            consecutive_failures=self.fails,
            now_mono=now,
            stale_after_seconds=stale_after_s,
            last_completed_mono=last_completed,
            last_success_mono=self.ok_mono,
            failure_started_mono=failure_started,
        )

    def to_dict(self, state: _tm.LaneHealthState, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        result: dict[str, Any] = {
            "state": state,
            "cycle_sequence": self.seq,
            "last_success_at": self.ok_at,
            "last_failure_at": self.err_at,
            "consecutive_failures": self.fails,
            "last_failure": self.last_err,
        }
        if extra is not None:
            result.update(extra)
        return result


@dataclass(frozen=True, slots=True)
class ReactorTickOutcome:
    """Immutable per-tick summary returned by ``AgentReactor.run_once()``."""

    sample_seq: int
    now_mono: float
    safety_steps: int = 0
    safety_result: _ex.SafetyStepResult | None = None
    port_events_consumed: int = 0
    local_completions_consumed: int = 0
    dispatch_summary: _dp.DispatchTickSummary | None = None
    reconcile_result: _ex.ReconcileStepResult | None = None
    idle_outcome: _ic.IdleControllerState | None = None
    degraded_admission_active: bool = False
    idle_exit_proof: _ws.IdleExitProof | None = None
    idle_exit_committed: bool = False
    duration_seconds: float = 0.0
    errors: tuple[str, ...] = ()


def _gpu_probe_snapshot_changed(
    prev: _lp.GpuProbeSnapshot | None,
    curr: _lp.GpuProbeSnapshot,
) -> bool:
    if prev is None:
        return True
    prev_status = None if prev.gpu_view is None else prev.gpu_view.discovery_status
    curr_status = None if curr.gpu_view is None else curr.gpu_view.discovery_status
    return (
        prev.status != curr.status
        or prev_status != curr_status
        or prev.visible_gpu_ids != curr.visible_gpu_ids
        or prev.draining_gpu_ids != curr.draining_gpu_ids
        or prev.external_busy_gpu_ids != curr.external_busy_gpu_ids
        or prev.policy_revision != curr.policy_revision
    )


class AgentReactor:
    """Single-writer 6-phase reactor multiplexing port, lane, idle, and wakeup FDs."""

    def __init__(
        self,
        state: _st.ReactorState,
        port: _iso.ProjectPort,
        commit_lane: _ll.LocalCommitLane,
        dispatch: _dp.DispatchCoordinator,
        *,
        working_set: _ws.WorkingSetManager | None = None,
        supervisor: _ex.AttemptSupervisor | None = None,
        launcher: _ex.DetachedRunnerLauncher | None = None,
        idle_controller: _ic.IdleController | None = None,
        execution_sync_sink: _sa.AgentExecutionSyncSink | None = None,
        responsibility_sink: _sa.AgentResponsibilitySink | None = None,
        gpu_probe_slot: _lp.GpuProbeSlot | None = None,
        idle_read_slot: _lp.IdleReadSlot | None = None,
        telemetry_writer: _ll.TelemetryWriter | None = None,
        fault_store: _tm.FaultStore | None = None,
        registry: _m.ProjectRegistry | None = None,
        registry_loader: Callable[[], _m.RegistrySnapshot] | None = None,
        config_store: _m.MachineConfigStore | None = None,
        lifecycle_store: _m.AgentLifecycleStore | None = None,
        wake_turn_loader: Callable[[], int | None] | None = None,
        live_attempts_loader: Callable[[], Sequence[_pm.LiveAttemptRef]] | None = None,
        on_idle_exit: Callable[[_ws.IdleExitProof], bool] | None = None,
        on_external_wake: Callable[[int], None] | None = None,
        periodic_hooks: Sequence[Callable[[float], None]] = (),
        external_wakeup_fds: Sequence[int] = (),
        agent_version: str = _QQTOOLS_VERSION,
        log_path: str | None = None,
        log_max_bytes: int | None = None,
        capture_mode: _tm.LogCaptureMode = "detached",
        max_port_events: int = 64,
        cleanup_deferral_seconds: float | None = None,
        phase_budget_ms: int = 50,
        clock_mono: Callable[[], float] = time.monotonic,
        clock_wall: Callable[[], float] = time.time,
        clock_utc_fn: Callable[[], str] | None = None,
    ) -> None:
        if type(state) is not _st.ReactorState or not isinstance(commit_lane, _ll.LocalCommitLane):
            raise _k.ValidationError("invalid_reactor_args", "Expected ReactorState and LocalCommitLane.")
        if not isinstance(dispatch, _dp.DispatchCoordinator):
            raise _k.ValidationError("invalid_dispatch", "dispatch must be DispatchCoordinator.")
        _k.require_strict_int(max_port_events, "max_port_events", min_value=1)
        _k.require_strict_int(phase_budget_ms, "phase_budget_ms", min_value=1)
        if cleanup_deferral_seconds is None:
            resolved_deferral = float(dispatch.cleanup_deferral_seconds)
        else:
            resolved_deferral = _k.require_finite_float(
                cleanup_deferral_seconds, "cleanup_deferral_seconds", min_value=0.0
            )
            dispatch.cleanup_deferral_seconds = resolved_deferral
        if not callable(clock_mono) or not callable(clock_wall):
            raise _k.ValidationError("invalid_clock", "clock_mono and clock_wall must be callable.")
        optional_callbacks = (
            clock_utc_fn,
            registry_loader,
            wake_turn_loader,
            live_attempts_loader,
            on_idle_exit,
            on_external_wake,
        )
        if any(cb is not None and not callable(cb) for cb in optional_callbacks):
            raise _k.ValidationError("invalid_callback", "Optional callbacks must be callable or None.")
        for fd in external_wakeup_fds:
            _k.require_strict_int(fd, "external_wakeup_fd", min_value=0)

        self._state = state
        self._port = port
        self._commit_lane = commit_lane
        self._dispatch = dispatch
        self._working_set = working_set if working_set is not None else _ws.WorkingSetManager(state=state)
        self._supervisor = supervisor
        self._launcher = launcher
        self._idle_controller = idle_controller
        self._exec_sync_sink = execution_sync_sink
        self._resp_sink = responsibility_sink
        self._gpu_probe_slot = gpu_probe_slot
        self._idle_read_slot = idle_read_slot
        self._telemetry_writer = telemetry_writer
        self._fault_store = fault_store or _tm.FaultStore()
        self._registry = registry
        self._registry_loader = registry_loader
        self._config_store = config_store
        self._lifecycle_store = lifecycle_store
        self._wake_turn_loader = wake_turn_loader
        self._live_attempts_loader = live_attempts_loader
        self._on_idle_exit = on_idle_exit
        self._on_external_wake = on_external_wake
        self._periodic_hooks = tuple(periodic_hooks)
        self._external_wakeup_fds = tuple(external_wakeup_fds)
        self._agent_version = agent_version
        self._log_path = log_path
        self._log_max_bytes = log_max_bytes
        self._capture_mode = capture_mode
        self._max_port_events = max_port_events
        self._phase_budget_ms = phase_budget_ms
        self._cleanup_deferral_s = resolved_deferral
        self._clock_mono = clock_mono
        self._clock_wall = clock_wall
        self._clock_utc = clock_utc_fn

        self._pipe_lock = threading.Lock()
        r_fd, w_fd = os.pipe2(os.O_NONBLOCK | os.O_CLOEXEC)
        self._wake_r_fd: int | None = r_fd
        self._wake_w_fd: int | None = w_fd
        self._closed = False
        self._idle_exit_committed = False
        self._lane_deg = False
        self._census_overflow = False
        self._idle_adopted_ok = False
        self._started_at = self._utc_now(self._clock_wall())
        self._tick_seq = 0
        self._hb = _LaneHealthTracker()
        self._auth = _LaneHealthTracker()
        self._last_done_mono: float | None = None
        self._last_done_at: str | None = None
        self._last_dur_s = 0.0
        self._idle_read_seq = 0
        self._deg_rev = 0
        self._deg_ep: tuple[str, int] | None = None
        self._tick_wall_s: float | None = None
        self._exit_tuple: tuple[_k.Revision | None, _k.Epoch, int] | None = None
        self._deferred_telemetry_at: float | None = None
        self._has_live_attempts: bool = False
        self._last_gpu_mono = -math.inf
        self._last_ir_mono = -math.inf
        self._ir_recv_mono: float | None = None
        self._ir_inflight_mono: float | None = None
        self._primary_demand: dict[_iso.BindingKey, set[Literal["gpu", "cpu"]]] = {}
        self._confirmed_primary_demand: dict[_iso.BindingKey, set[Literal["gpu", "cpu"]]] = {}
        self._pending_gather_maint: dict[_iso.BindingKey, str] = {}
        self._adv_req_gather_maint: dict[_k.RequestId, str] = {}
        self._obs_req_lanes: dict[_k.RequestId, Literal["gpu", "cpu"]] = {}
        self._obs_req_scopes: dict[_k.RequestId, str] = {}
        self._obs_continuations: dict[
            tuple[_iso.BindingKey, str, Literal["gpu", "cpu"] | None],
            tuple[str, _k.Digest | None],
        ] = {}
        self._external_vram_policy: str = _k.ExternalVramPolicy.PREFER_CLEAN.value
        self._external_vram_threshold_mib: int = _m.DEFAULT_EXTERNAL_VRAM_THRESHOLD_MIB
        self._req_turns: dict[_k.RequestId, tuple[_k.Revision | None, int]] = {}
        self._capacity_epoch: int = 0
        self._req_cap_epochs: dict[_k.RequestId, int] = {}
        self._last_res_obs_mono: dict[_iso.BindingKey, float] = {}
        self._cand_req_lanes: dict[_k.RequestId, Literal["gpu", "cpu"]] = {}
        self._cand_req_roles: dict[_k.RequestId, Literal["primary", "borrow"]] = {}
        self._cand_req_caps: dict[_k.RequestId, tuple[tuple[int, ...], int]] = {}
        self._exhausted_lanes: dict[_iso.BindingKey, tuple[_k.Digest | None, set[Literal["gpu", "cpu"]]]] = {}
        self._borrow_exhausted_lanes: dict[_iso.BindingKey, tuple[_k.Digest | None, set[Literal["gpu", "cpu"]]]] = {}
        self._cap_blocked_lanes: dict[
            tuple[_iso.BindingKey, Literal["gpu", "cpu"]], tuple[_k.Digest | None, tuple[int, ...], int, float]
        ] = {}
        self._cand_unverified_backoff: dict[tuple[_iso.BindingKey, Literal["gpu", "cpu"]], float] = {}
        self._cand_yield_for_adv: set[_iso.BindingKey] = set()
        self._adv_priority_pending: set[_iso.BindingKey] = set()
        self._adv_consecutive_yields: dict[_iso.BindingKey, int] = {}
        self._cand_consecutive_when_adv_needed: dict[_iso.BindingKey, int] = {}
        self._adv_wait_backoff_until: dict[_iso.BindingKey, float] = {}
        self._last_cand_lane: dict[_iso.BindingKey, Literal["gpu", "cpu"]] = {}
        self._cand_continuations: dict[
            tuple[_iso.BindingKey, Literal["gpu", "cpu"]], tuple[_k.OperationId, str, _k.Digest | None]
        ] = {}
        self._pending_cold_probes: dict[_iso.BindingKey, _k.RequestId] = {}
        self._obs_backoff_until: dict[_iso.BindingKey, float] = {}
        self._obs_fail_count: dict[_iso.BindingKey, int] = {}
        self._prev_free_cap: tuple[tuple[int, ...], int] | None = None
        self._scope_maint_next_mono: dict[_iso.BindingKey, float] = {}

        self._lane_deg = self._dispatch.take_degraded_latch_ownership(self._latch_degraded_from_dispatch)
        self._dispatch.set_primary_demand_predicate(self._has_primary_demand_for_lane)
        if self._idle_controller is not None and not self._dispatch.has_idle_preemption_callback():
            idle_ctrl = self._idle_controller

            def _preempt_idle(waiting: _m.WaitingForIdleExit) -> None:
                idle_ctrl.request_preemption(waiting.reason, now_mono=self._clock_mono())

            self._dispatch.set_idle_preemption_callback(_preempt_idle)

    def _utc_now(self, wall_s: float) -> str:
        return self._clock_utc() if self._clock_utc is not None else _format_utc(wall_s)

    def _budget(self, items: int = 16, ops: int = 64) -> _k.WorkBudget:
        return _k.WorkBudget(
            _k.WorkBudgetPolicy(items_limit=items, operations_limit=ops, soft_deadline_ms=self._phase_budget_ms),
            clock_ns=time.monotonic_ns,
        )

    @property
    def tick_sequence(self) -> int:
        """Total number of completed reactor ticks."""
        return self._tick_seq

    @property
    def wake_fd(self) -> int | None:
        """Read end of owned wakeup self-pipe, or ``None`` after ``close()``."""
        with self._pipe_lock:
            return self._wake_r_fd

    @property
    def idle_exit_committed(self) -> bool:
        """True once ``on_idle_exit`` has committed an ``on_demand`` exit."""
        return self._idle_exit_committed

    def reset_idle_exit_tracking(
        self,
        invalidated_bindings: Sequence[_iso.BindingKey] = (),
        *,
        now_mono: float | None = None,
    ) -> None:
        """Clear cached idle-exit tracking and reset proofs for invalidated bindings."""
        self._exit_tuple = None
        if invalidated_bindings:
            now = self._clock_mono() if now_mono is None else now_mono
            for binding_key in invalidated_bindings:
                self._reset_binding_proofs(binding_key, now)

    def wake(self) -> None:
        """Thread-safe non-blocking wakeup of ``select.poll()`` via the owned self-pipe."""
        with self._pipe_lock:
            if (w_fd := self._wake_w_fd) is not None:
                with contextlib.suppress(BlockingIOError, OSError):
                    os.write(w_fd, b"\x01")

    def _drain_wake(self) -> None:
        with self._pipe_lock:
            if (r_fd := self._wake_r_fd) is None:
                return
            with contextlib.suppress(BlockingIOError, OSError):
                while os.read(r_fd, 4_096):
                    pass

    def close(self) -> None:
        """Idempotently close the owned wakeup self-pipe (never closes external FDs)."""
        with self._pipe_lock:
            if self._closed:
                return
            self._closed = True
            r_fd, w_fd = self._wake_r_fd, self._wake_w_fd
            self._wake_r_fd = None
            self._wake_w_fd = None
        _close_fds(r_fd, w_fd)

    def _pending_local_commits(self) -> int:
        lane_pending = self._commit_lane.pending_count()
        dispatch_pending = int(self._dispatch.has_pending_local_work())
        idle_pending = (
            int(self._idle_controller.has_pending_commit())
            if isinstance(self._idle_controller, _ic.IdleController)
            else 0
        )
        return max(len(self._state.in_flight_commits), lane_pending) + dispatch_pending + idle_pending

    def _collect_poll_interests(self, errs: list[str]) -> dict[int, int]:
        out: dict[int, int] = {}

        def _add(fd: int, mask: int) -> None:
            if type(fd) is int and fd >= 0 and mask:
                out[fd] = out.get(fd, 0) | mask

        with self._pipe_lock:
            _add(self._wake_r_fd if self._wake_r_fd is not None else -1, select.POLLIN)
        for fd in self._external_wakeup_fds:
            _add(fd, select.POLLIN)
        _add(_guarded(errs, "poll_commit_lane", self._commit_lane.wake_fd, -1), select.POLLIN)
        port_interests = _guarded(errs, "poll_port", self._port.poll_interests, ())
        idle_interests = (
            _guarded(errs, "poll_idle", self._idle_controller.poll_fds, ()) if self._idle_controller is not None else ()
        )
        for fd, sel_mask in port_interests:
            if type(sel_mask) is int:
                poll_mask = 0
                if sel_mask & selectors.EVENT_READ:
                    poll_mask |= select.POLLIN
                if sel_mask & selectors.EVENT_WRITE:
                    poll_mask |= select.POLLOUT
                poll_mask |= sel_mask & ~(selectors.EVENT_READ | selectors.EVENT_WRITE)
                _add(fd, poll_mask)
        for fd, mask in idle_interests:
            _add(fd, mask)
        return out

    def _compute_next_timeout_s(self, now: float) -> float:
        st = self._state
        due = now + st.loop_interval_s
        if st.idle_since_mono is not None and st.agent_mode == "on_demand" and self._on_idle_exit is not None:
            idle_due = st.idle_since_mono + st.loop_interval_s
            if idle_due > now:
                due = min(due, idle_due)
        for backoff_until in self._obs_backoff_until.values():
            if backoff_until > now:
                due = min(due, backoff_until)
        for adv_until in self._adv_wait_backoff_until.values():
            if adv_until > now:
                due = min(due, adv_until)
        if st.agent_mode == "daemon":
            for maint_due in self._scope_maint_next_mono.values():
                if maint_due > now:
                    due = min(due, maint_due)
        if self._deferred_telemetry_at is not None and self._deferred_telemetry_at > now:
            due = min(due, self._deferred_telemetry_at)
        if self._has_live_attempts:
            due = min(due, now + 1.0)
        for cleanup in st.pending_local_cleanups.values():
            if cleanup.stage == "receipt_committed":
                due = min(due, now + 0.05)
            elif cleanup.stage != "ack_in_flight":
                due = min(due, cleanup.defer_until_mono, now + self._cleanup_deferral_s)
        if st.admission_degraded.active or self._pending_local_commits() > 0:
            due = min(due, now + (0.25 if st.admission_degraded.active else 0.1))
        if self._idle_controller is not None:
            idle_state = _guarded([], "idle_to", self._idle_controller.state, None)
            if idle_state is not None:
                if idle_state.next_retry_mono is not None:
                    due = min(due, idle_state.next_retry_mono)
                if idle_state.phase in _IDLE_ACTIVE:
                    due = min(due, now + 0.1)
        return max(0.0, due - now)

    def _poll_wait(self, timeout_s: float) -> list[tuple[int, int]]:
        poller = select.poll()
        registered = False
        for fd, mask in self._collect_poll_interests([]).items():
            try:
                poller.register(fd, mask)
                registered = True
            except (OSError, ValueError):
                continue
        if not registered:
            return []
        try:
            events = poller.poll(max(0, int(math.ceil(max(0.0, timeout_s) * 1000.0))))
        except InterruptedError:
            return []
        wake_r = self.wake_fd
        external_fds = set(self._external_wakeup_fds)
        for fd, _ in events:
            if wake_r is not None and fd == wake_r:
                self._drain_wake()
            elif fd in external_fds and self._on_external_wake is not None:
                cb = self._on_external_wake

                def _invoke_external_wake(target_fd: int = fd) -> None:
                    cb(target_fd)

                _guarded([], "external_wake", _invoke_external_wake, None)
        return events

    def _is_stale_proof_ev(self, ev: _iso.PortEvent[Any]) -> bool:
        if ev.operation_kind not in (_OB_OBS, _OB_ADV):
            return False
        recorded = self._req_turns.pop(ev.request_id, None)
        req_cap_epochs = getattr(self, "_req_cap_epochs", None)
        req_cap_epoch = req_cap_epochs.pop(ev.request_id, None) if req_cap_epochs is not None else None
        st = self._state
        current = (st.registry_revision, st.local_wake_turn)
        if (
            ev.operation_kind is _OB_OBS
            and req_cap_epoch is not None
            and req_cap_epoch != getattr(self, "_capacity_epoch", 0)
        ):
            return True
        return (recorded is not None and recorded != current) or ev.registry_revision != st.registry_revision

    def _invalidate_cold_probe(self, binding_key: _iso.BindingKey, now: float) -> None:
        self._pending_cold_probes.pop(binding_key, None)
        entry = self._working_set.get_binding_state(binding_key.project_id)
        if entry is not None:
            entry.primary_emptiness_proof = None
            entry.scope_vector_digest = None
            self._working_set.mark_lane_state(
                binding_key.project_id,
                _st.QuiescenceLane.SCHEDULER,
                "unknown",
                now_mono=now,
            )

    def _pop_or_get_obs_cursor(
        self,
        binding_key: _iso.BindingKey,
        scope_kind: str,
        lane: Literal["gpu", "cpu"] | None,
        current_digest: _k.Digest | None,
    ) -> tuple[str | None, _k.Digest | None]:
        obs_cont = self._obs_continuations.get((binding_key, scope_kind, lane))
        if obs_cont is None:
            return None, current_digest
        cursor, saved_digest = obs_cont
        return cursor, saved_digest

    def _clear_obs_continuations(self, binding_key: _iso.BindingKey) -> None:
        stale_keys = [k for k in self._obs_continuations if k[0] == binding_key]
        for k in stale_keys:
            self._obs_continuations.pop(k, None)

    def _clear_binding_scan_state(self, binding_key: _iso.BindingKey) -> None:
        self._exhausted_lanes.pop(binding_key, None)
        self._borrow_exhausted_lanes.pop(binding_key, None)
        self._cap_blocked_lanes.pop((binding_key, "gpu"), None)
        self._cap_blocked_lanes.pop((binding_key, "cpu"), None)
        self._cand_unverified_backoff.pop((binding_key, "gpu"), None)
        self._cand_unverified_backoff.pop((binding_key, "cpu"), None)
        self._cand_yield_for_adv.discard(binding_key)
        self._cand_continuations.pop((binding_key, "gpu"), None)
        self._cand_continuations.pop((binding_key, "cpu"), None)
        self._clear_obs_continuations(binding_key)

    def _wake_scheduler_for_binding(
        self, binding_key: _iso.BindingKey, now: float, *, reset_active_lane: bool = False
    ) -> None:
        self._clear_binding_scan_state(binding_key)
        self._obs_backoff_until.pop(binding_key, None)
        self._obs_fail_count.pop(binding_key, None)
        entry = self._working_set.get_binding_state(binding_key.project_id)
        if entry is None:
            return
        sched = entry.lane_states.get(_st.QuiescenceLane.SCHEDULER)
        if reset_active_lane or entry.residency == "dormant" or (sched is not None and sched.state == "quiescent"):
            self._last_res_obs_mono.pop(binding_key, None)
            self._working_set.mark_lane_state(
                binding_key.project_id,
                _st.QuiescenceLane.SCHEDULER,
                "unknown",
                now_mono=now,
            )

    def _invalidate_primary_emptiness_for_capacity(
        self, now: float, *, free_gpu_count: int, free_cpu_count: int
    ) -> None:
        self._capacity_epoch += 1
        st = self._state
        for binding_key, entry in st.bindings.items():
            if not entry.binding.enabled:
                continue
            proof = entry.primary_emptiness_proof
            if proof is not None:
                lane = proof.lane if proof.lane is not None else _k.Lane.GPU
                if not _dp.primary_emptiness_proof_valid(
                    entry,
                    registry_revision=st.registry_revision,
                    local_wake_turn=st.local_wake_turn,
                    lane=lane,
                    free_gpu_count=free_gpu_count,
                    free_cpu_count=free_cpu_count,
                ):
                    entry.primary_emptiness_proof = None
            self._wake_scheduler_for_binding(binding_key, now)

    def _check_observe_outbox_revision(
        self,
        entry: _st.BindingRuntimeState,
        pid: _k.ProjectId,
        payload: Any,
        now: float,
    ) -> None:
        if not entry.outbox_tail_confirmed:
            return
        obs_outbox_rev = payload.outbox_revision if isinstance(payload, _iso.ObserveScopeStateResponsePayload) else None
        if type(obs_outbox_rev) is not int or entry.outbox_revision is None or obs_outbox_rev != entry.outbox_revision:
            entry.outbox_tail_confirmed = False
            entry.outbox_revision = None
            self._adv_wait_backoff_until.pop(entry.binding_key, None)
            if (
                isinstance(payload, _iso.ObserveScopeStateResponsePayload)
                and payload.verdict is not _k.ProofVerdict.UNVERIFIED
            ):
                self._adv_priority_pending.add(entry.binding_key)
            self._working_set.mark_lane_state(
                pid,
                _st.QuiescenceLane.OBLIGATIONS,
                "active",
                outbox_more=True,
                now_mono=now,
            )

    def _wake_scheduler_all_enabled(self, now: float, *, reset_active_lane: bool = False) -> None:
        for binding_key, entry in self._state.bindings.items():
            if entry.binding.enabled:
                self._wake_scheduler_for_binding(binding_key, now, reset_active_lane=reset_active_lane)

    def _record_gather_maint(
        self,
        binding_key: _iso.BindingKey,
        pid: _k.ProjectId,
        entry: _st.BindingRuntimeState,
        raw_maint: Any,
        now: float,
    ) -> None:
        if raw_maint is None:
            return
        maint_tid = (
            raw_maint.value
            if isinstance(raw_maint, _k.TaskId)
            else (raw_maint if type(raw_maint) is str and raw_maint else None)
        )
        if maint_tid is None:
            return
        self._pending_gather_maint[binding_key] = maint_tid
        entry.outbox_tail_confirmed = False
        self._working_set.mark_lane_state(
            pid,
            _st.QuiescenceLane.OBLIGATIONS,
            "active",
            outbox_more=True,
            now_mono=now,
        )

    def _observe_ws(self, ev: _iso.PortEvent[Any], now: float) -> None:
        pid = ev.binding_key.project_id
        payload = ev.payload
        binding_key = ev.binding_key
        entry = self._working_set.get_binding_state(pid)
        was_cold_probe = (
            ev.operation_kind is _OB_OBS
            and binding_key in self._pending_cold_probes
            and self._pending_cold_probes[binding_key] == ev.request_id
        )
        if was_cold_probe:
            self._pending_cold_probes.pop(binding_key, None)
        if entry is None or ev.authority_status is not _k.AuthorityStatus.CURRENT:
            if was_cold_probe and entry is not None:
                entry.primary_emptiness_proof = None
                entry.scope_vector_digest = None
                self._working_set.mark_lane_state(pid, _st.QuiescenceLane.SCHEDULER, "unknown", now_mono=now)
            if ev.operation_kind is _OB_ADV:
                self._adv_req_gather_maint.pop(ev.request_id, None)
            if ev.operation_kind is _OB_CAND:
                lane = self._cand_req_lanes.pop(ev.request_id, None)
                self._cand_req_roles.pop(ev.request_id, None)
                self._cand_req_caps.pop(ev.request_id, None)
                if lane is not None:
                    self._cand_continuations.pop((binding_key, lane), None)
                    self._cand_unverified_backoff.pop((binding_key, lane), None)
            if ev.operation_kind is _OB_OBS:
                obs_lane = self._obs_req_lanes.pop(ev.request_id, None)
                obs_scope = self._obs_req_scopes.pop(ev.request_id, None)
                if obs_scope is not None:
                    self._obs_continuations.pop((binding_key, obs_scope, obs_lane), None)
                else:
                    self._clear_obs_continuations(binding_key)
            return
        if ev.operation_kind is _iso.OperationKind.PUBLISH_MACHINE_SNAPSHOT:
            if ev.effect_status is _k.EffectStatus.COMMITTED:
                self._cap_blocked_lanes.pop((binding_key, "gpu"), None)
                self._cap_blocked_lanes.pop((binding_key, "cpu"), None)
            return
        if ev.operation_kind is _OB_ADV and isinstance(payload, _iso.AdvanceObligationStepResponsePayload):
            req_maint_id = self._adv_req_gather_maint.pop(ev.request_id, None)
            adv_settled = not payload.more and payload.wait_scope not in (
                _k.WaitScope.BUDGET_EXHAUSTED,
                _k.WaitScope.LOCK_CONTENDED,
                _k.WaitScope.RETRY_BACKOFF,
            )
            if adv_settled and payload.obligation_id is None and payload.local_cleanup_intent is None:
                keep_fast = (
                    ev.effect_status is _k.EffectStatus.COMMITTED or payload.progress_scope is _k.ProgressScope.LOCAL
                )
                maint_delay = _SCOPE_MAINT_BACKLOG_INTERVAL_S if keep_fast else _SCOPE_MAINT_IDLE_INTERVAL_S
                self._scope_maint_next_mono[binding_key] = now + maint_delay
            if adv_settled:
                self._cand_yield_for_adv.discard(binding_key)
                self._adv_priority_pending.discard(binding_key)
                self._adv_consecutive_yields.pop(binding_key, None)
                self._cand_consecutive_when_adv_needed.pop(binding_key, None)
                self._adv_wait_backoff_until.pop(binding_key, None)
                self._cand_unverified_backoff.pop((binding_key, "gpu"), None)
                self._cand_unverified_backoff.pop((binding_key, "cpu"), None)
            elif (
                payload.wait_scope in (_k.WaitScope.RETRY_BACKOFF, _k.WaitScope.LOCK_CONTENDED)
                and payload.progress_scope is _k.ProgressScope.NONE
                and payload.local_cleanup_intent is None
            ):
                self._cand_yield_for_adv.discard(binding_key)
                self._adv_priority_pending.discard(binding_key)
                self._adv_consecutive_yields.pop(binding_key, None)
                self._adv_wait_backoff_until[binding_key] = now + min(
                    _ADV_WAIT_BACKOFF_SECONDS, self._state.loop_interval_s
                )
            else:
                self._adv_wait_backoff_until.pop(binding_key, None)
            if (
                req_maint_id is not None
                and self._pending_gather_maint.get(binding_key) == req_maint_id
                and payload.obligation_id is None
                and adv_settled
            ):
                self._pending_gather_maint.pop(binding_key, None)
            has_pending_gather = binding_key in self._pending_gather_maint
            if has_pending_gather:
                entry.outbox_tail_confirmed = False
            locally_blocked = _dp.obligation_is_locally_blocked(payload)
            ob_state: _st.LaneQuiescenceState = (
                "quiescent" if (not payload.more and not locally_blocked and not has_pending_gather) else "active"
            )
            self._working_set.mark_lane_state(
                pid,
                _st.QuiescenceLane.OBLIGATIONS,
                ob_state,
                outbox_more=(payload.more or has_pending_gather),
                idle_blocking=locally_blocked,
                now_mono=now,
            )
            return
        if ev.operation_kind is _OB_CAND and isinstance(payload, _iso.ObserveCandidatesResponsePayload):
            lane = self._cand_req_lanes.pop(ev.request_id, None)
            role = self._cand_req_roles.pop(ev.request_id, "primary")
            req_cap = self._cand_req_caps.pop(ev.request_id, None)
            self._record_gather_maint(binding_key, pid, entry, payload.gather_maintenance_task_id, now)
            has_maint_hint = (
                payload.gather_maintenance_task_id is not None or payload.gather_maintenance_reason is not None
            )
            if has_maint_hint:
                self._cand_yield_for_adv.add(binding_key)
                if payload.gather_maintenance_task_id is None:
                    entry.outbox_tail_confirmed = False
                    self._working_set.mark_lane_state(
                        pid,
                        _st.QuiescenceLane.OBLIGATIONS,
                        "active",
                        outbox_more=True,
                        now_mono=now,
                    )
            if (
                payload.verdict is _k.ProofVerdict.INCOMPLETE
                and payload.more
                and payload.continuation_cursor is not None
                and lane is not None
            ):
                self._cand_continuations[(binding_key, lane)] = (
                    payload.round_id,
                    payload.continuation_cursor,
                    payload.scope_vector_digest or entry.scope_vector_digest,
                )
            else:
                if lane is not None:
                    self._cand_continuations.pop((binding_key, lane), None)
                if payload.verdict is _k.ProofVerdict.VERIFIED and not payload.candidate_task_ids and lane is not None:
                    cur_dig = entry.scope_vector_digest
                    target_map = self._borrow_exhausted_lanes if role == "borrow" else self._exhausted_lanes
                    prev_dig, ex_set = target_map.get(binding_key, (None, set()))
                    if prev_dig != cur_dig:
                        ex_set = set()
                    ex_set.add(lane)
                    target_map[binding_key] = (cur_dig, ex_set)
                    self._cap_blocked_lanes.pop((binding_key, lane), None)
                    self._cand_unverified_backoff.pop((binding_key, lane), None)
                elif (
                    payload.verdict is _k.ProofVerdict.UNVERIFIED
                    and ev.reason is not None
                    and ev.reason.code == "no_free_capacity"
                    and lane is not None
                    and req_cap is not None
                ):
                    self._cap_blocked_lanes[(binding_key, lane)] = (
                        entry.scope_vector_digest,
                        req_cap[0],
                        req_cap[1],
                        now + self._state.loop_interval_s,
                    )
                elif payload.verdict is _k.ProofVerdict.UNVERIFIED:
                    if lane is not None:
                        self._cand_unverified_backoff[(binding_key, lane)] = now + self._state.loop_interval_s
                    if not entry.outbox_tail_confirmed or binding_key in self._pending_gather_maint or has_maint_hint:
                        self._cand_yield_for_adv.add(binding_key)
                elif payload.candidate_task_ids and lane is not None:
                    self._cap_blocked_lanes.pop((binding_key, lane), None)
                    self._cand_unverified_backoff.pop((binding_key, lane), None)
            return
        if ev.operation_kind is _iso.OperationKind.COMMIT_TERMINAL_ATTEMPT:
            if ev.effect_status is _k.EffectStatus.COMMITTED:
                self._wake_scheduler_for_binding(binding_key, now)
            return
        obs_lane = self._obs_req_lanes.pop(ev.request_id, None)
        obs_scope = self._obs_req_scopes.pop(ev.request_id, None)
        if (
            ev.operation_kind is _OB_OBS
            and isinstance(payload, _iso.ObserveScopeStateResponsePayload)
            and payload.scope_kind != "attempt"
        ):
            if payload.scope_kind == "primary_demand" and obs_lane is None:
                return  # A late response cannot clear demand or mint an unscoped proof.
            raw_obs_maint = getattr(payload, "gather_maintenance_task_id", None)
            self._record_gather_maint(binding_key, pid, entry, raw_obs_maint, now)
            if raw_obs_maint is not None:
                self._cand_yield_for_adv.add(binding_key)
            if (
                ev.effect_status in (_k.EffectStatus.COMMITTED, _k.EffectStatus.PROVEN_NO_EFFECT)
                and payload.verdict is _k.ProofVerdict.INCOMPLETE
                and payload.more
                and payload.continuation_cursor is not None
            ):
                entry.primary_emptiness_proof = None
                self._obs_continuations[(binding_key, payload.scope_kind, obs_lane)] = (
                    payload.continuation_cursor,
                    payload.scope_vector_digest,
                )
                self._obs_backoff_until.pop(binding_key, None)
                self._obs_fail_count.pop(binding_key, None)
                self._check_observe_outbox_revision(entry, pid, payload, now)
                return
        if not (
            ev.operation_kind is _OB_OBS
            and ev.effect_status in (_k.EffectStatus.COMMITTED, _k.EffectStatus.PROVEN_NO_EFFECT)
            and isinstance(payload, _iso.ObserveScopeStateResponsePayload)
            and payload.scope_kind != "attempt"
            and payload.verdict is _k.ProofVerdict.VERIFIED
            and payload.scope_vector_digest is not None
        ):
            if ev.operation_kind is _OB_OBS and (
                not isinstance(payload, _iso.ObserveScopeStateResponsePayload) or payload.scope_kind != "attempt"
            ):
                entry.primary_emptiness_proof = None
                entry.scope_vector_digest = None
                self._clear_obs_continuations(binding_key)
                self._check_observe_outbox_revision(entry, pid, payload, now)
                fails = self._obs_fail_count.get(binding_key, 0) + 1
                self._obs_fail_count[binding_key] = fails
                delay = min(self._state.loop_interval_s, 0.5 * (2 ** min(fails - 1, 4)))
                self._obs_backoff_until[binding_key] = now + delay
            if was_cold_probe:
                entry.primary_emptiness_proof = None
                entry.scope_vector_digest = None
                self._working_set.mark_lane_state(pid, _st.QuiescenceLane.SCHEDULER, "unknown", now_mono=now)
            return
        self._obs_continuations.pop((binding_key, obs_scope or payload.scope_kind, obs_lane), None)
        self._obs_backoff_until.pop(binding_key, None)
        self._obs_fail_count.pop(binding_key, None)
        self._cand_unverified_backoff.pop((binding_key, "gpu"), None)
        self._cand_unverified_backoff.pop((binding_key, "cpu"), None)
        digest = payload.scope_vector_digest
        if entry.scope_vector_digest != digest:
            prev_digest = entry.scope_vector_digest
            self._clear_binding_scan_state(binding_key)
            self._confirmed_primary_demand.pop(binding_key, None)
            entry.primary_emptiness_proof = None
            if self._state.agent_mode == "daemon" and prev_digest is not None and digest is not None:
                hint_due = now + _SCOPE_MAINT_BACKLOG_INTERVAL_S
                if self._scope_maint_next_mono.get(binding_key, 0.0) > hint_due:
                    self._scope_maint_next_mono[binding_key] = hint_due
        is_quiescent = (
            payload.scope_kind != "primary_demand" and payload.quiescent is True and payload.has_demand is not True
        )
        if was_cold_probe and not is_quiescent:
            self._working_set.mark_lane_state(pid, _st.QuiescenceLane.SCHEDULER, "unknown", now_mono=now)
        if payload.has_demand is True:
            if obs_lane is None:
                self._primary_demand.setdefault(binding_key, set()).update(("gpu", "cpu"))
            else:
                self._primary_demand.setdefault(binding_key, set()).add(obs_lane)
                self._confirmed_primary_demand.setdefault(binding_key, set()).add(obs_lane)
            entry.primary_emptiness_proof = None
        elif payload.has_demand is False or is_quiescent:
            if obs_lane is None:
                self._primary_demand.pop(binding_key, None)
                self._confirmed_primary_demand.pop(binding_key, None)
            else:
                lanes = self._primary_demand.get(binding_key)
                if lanes is not None:
                    lanes.discard(obs_lane)
                    if not lanes:
                        self._primary_demand.pop(binding_key, None)
                confirmed = self._confirmed_primary_demand.get(binding_key)
                if confirmed is not None:
                    confirmed.discard(obs_lane)
                    if not confirmed:
                        self._confirmed_primary_demand.pop(binding_key, None)
            if (
                payload.has_demand is False
                and payload.scope_kind == "primary_demand"
                and self._state.registry_revision is not None
            ):
                assert obs_lane is not None
                entry.scope_vector_digest = digest
                entry.primary_emptiness_proof = _st.PrimaryEmptinessProof(
                    binding_key=binding_key,
                    registry_revision=self._state.registry_revision,
                    local_wake_turn=self._state.local_wake_turn,
                    scope_vector_digest=digest,
                    observed_mono=now,
                    lane=_k.Lane(obs_lane),
                    min_aggregation_needed=payload.min_aggregation_needed,
                    free_gpu_count=payload.sampled_free_gpu_count,
                    free_cpu_count=payload.sampled_free_cpu_count,
                )
        self._check_observe_outbox_revision(entry, pid, payload, now)
        fallback_state: _st.LaneQuiescenceState = "unknown" if payload.scope_kind == "primary_demand" else "active"
        sched_state: _st.LaneQuiescenceState = (
            "quiescent" if is_quiescent else ("active" if payload.has_demand is True else fallback_state)
        )
        self._working_set.mark_lane_state(
            pid,
            _st.QuiescenceLane.SCHEDULER,
            sched_state,
            scope_vector_digest=digest,
            now_mono=now,
        )

    def _latch_degraded_from_dispatch(self, deg: _st.DegradedAdmissionState) -> None:
        wall_s = self._tick_wall_s if self._tick_wall_s is not None else self._clock_wall()
        self._latch_degraded(deg, wall_s=wall_s)

    def _latch_degraded(self, deg: _st.DegradedAdmissionState, *, wall_s: float) -> None:
        cur = self._state.admission_degraded
        if deg.active:
            was_degraded = self._lane_deg
            self._lane_deg = True
            cur.active = True
            cur.reason = deg.reason
            cur.since_mono = deg.since_mono
            cur.stalled_op_id = deg.stalled_op_id
            if not was_degraded or self._deg_ep is None:
                self._deg_rev += 1
                details = {"stalled_op_id": deg.stalled_op_id.value if deg.stalled_op_id is not None else None}
                rec = self._fault_store.record(
                    code=_tm.AgentReasonCode.LOCAL_COMMIT_LANE_STALLED,
                    subject_key="local_commit_lane",
                    source_revision=self._deg_rev,
                    observed_at=self._utc_now(wall_s),
                    details=details,
                )
                if rec is not None:
                    self._deg_ep = (rec.episode_id, rec.observation_rev)
        elif self._lane_deg:
            cur.active = False
            cur.reason = None
            cur.since_mono = None
            cur.stalled_op_id = None
            self._lane_deg = False
            if self._deg_ep is not None:
                self._deg_rev += 1
                resolved = self._fault_store.resolve(
                    episode_id=self._deg_ep[0],
                    code=_tm.AgentReasonCode.LOCAL_COMMIT_LANE_STALLED,
                    subject_key="local_commit_lane",
                    expected_observation_rev=self._deg_ep[1],
                    source_revision=self._deg_rev,
                    resolved_at=self._utc_now(wall_s),
                )
                if resolved:
                    self._deg_ep = None

    def _has_primary_demand_for_lane(self, lane: str) -> bool:
        return any(lane in lanes for lanes in self._primary_demand.values())

    def _has_confirmed_primary_demand_for_lane(self, lane: str) -> bool:
        return any(lane in lanes for lanes in self._confirmed_primary_demand.values())

    def _poll_probes(self, now: float, errs: list[str]) -> None:
        max_age = _lp.gpu_probe_max_age_s(self._state.loop_interval_s)
        if (gpu_slot := self._gpu_probe_slot) is not None:

            def _run_gpu_probe() -> None:
                prev_probe = self._state.gpu_probe
                if (snap := gpu_slot.drain_latest(now_mono=now, max_age_s=max_age)) is not None:
                    self._state.gpu_probe = snap
                    if _gpu_probe_snapshot_changed(prev_probe, snap):
                        self._dispatch.mark_snapshots_due(now_mono=now)
                elif self._state.gpu_probe is not None:
                    self._state.gpu_probe = self._state.gpu_probe.expired(now_mono=now, max_age_s=max_age)
                if not gpu_slot.is_busy() and (now - self._last_gpu_mono) >= self._state.loop_interval_s:
                    held_gpus = self._dispatch.held_gpu_ids()
                    gpu_slot.submit(
                        _lp.GpuProbeRequest(
                            self._state.runtime_id,
                            reserved_gpu_ids=held_gpus,
                            external_vram_policy=self._external_vram_policy,
                            external_vram_threshold_mib=self._external_vram_threshold_mib,
                            requested_mono=now,
                        )
                    )
                    self._last_gpu_mono = now

            _guarded(errs, "phase0_gpu_probe", _run_gpu_probe, None)
        elif self._state.gpu_probe is not None:
            self._state.gpu_probe = self._state.gpu_probe.expired(now_mono=now, max_age_s=max_age)

        if (idle_slot := self._idle_read_slot) is not None:

            def _run_idle_read() -> None:
                self._step_idle_read(idle_slot, now)

            _guarded(errs, "phase0_idle_read", _run_idle_read, None)

    def _step_idle_read(self, idle_slot: _lp.IdleReadSlot, now: float) -> None:
        drained = idle_slot.drain_latest()
        inflight_mono = self._ir_inflight_mono
        if drained is not None and isinstance(drained[1], _lp.IdleReadSnapshot):
            self._state.idle_read = drained[1]
            self._ir_recv_mono = now
            self._ir_inflight_mono = None
        elif inflight_mono is not None and (
            not idle_slot.is_busy() or (now - inflight_mono) > _lp.IDLE_READ_DEFAULT_TIMEOUT_S
        ):
            self._state.idle_read = _lp.IdleReadSnapshot.unknown(
                seq=self._idle_read_seq,
                observed_mono=now,
                timed_out=True,
                error_reason=_k.ReasonRef("agent", "idle_read_timeout"),
            )
            self._ir_recv_mono = now
            self._ir_inflight_mono = inflight_mono if idle_slot.is_busy() else None

        if idle_slot.is_busy() or (now - self._last_ir_mono) < min(self._state.loop_interval_s, 1.0):
            return
        self._idle_read_seq += 1
        seq = self._idle_read_seq
        config_store = self._config_store
        error_reason = _k.ReasonRef("agent", "idle_read_error")
        ledger = (
            self._idle_controller.ledger
            if isinstance(self._idle_controller, _ic.IdleController)
            else self._commit_lane.ledger
        )

        def _read_idle_state() -> _lp.IdleReadSnapshot:
            try:
                cfg = config_store.load_idle_job_config_readonly() if config_store is not None else None
                obs = ledger.observe_preemptible_lease_readonly()
                return _lp.IdleReadSnapshot(seq, time.monotonic(), cfg, obs)
            except Exception:  # noqa: BLE001 — isolated read error fails closed.
                return _lp.IdleReadSnapshot.unknown(seq=seq, observed_mono=time.monotonic(), error_reason=error_reason)

        if idle_slot.submit(_read_idle_state, timeout_s=_lp.IDLE_READ_DEFAULT_TIMEOUT_S):
            self._last_ir_mono = now
            self._ir_inflight_mono = now

    def _phase0(self, now: float, wall_s: float, errs: list[str]) -> tuple[_ex.SafetyStepResult | None, int, int]:
        sup = self._supervisor
        dispatch = self._dispatch
        idle_ctrl = self._idle_controller

        def _step_safety() -> _ex.SafetyStepResult:
            assert sup is not None
            return sup.step_local_safety_path(self._budget())

        safety_result = _guarded(errs, "phase0_safety", _step_safety, None) if sup is not None else None

        def _poll_port() -> Sequence[_iso.PortEvent[Any]]:
            return self._port.poll(now_mono=now, max_events=self._max_port_events)

        events = _guarded(errs, "phase0_port_poll", _poll_port, ())
        for ev in events:
            stale = self._is_stale_proof_ev(ev)
            binding_entry = (
                self._state.bindings.get(ev.binding_key) if (stale and ev.operation_kind is _OB_ADV) else None
            )
            saved_outbox = (
                (binding_entry.outbox_tail_confirmed, binding_entry.pending_obligations_blocking_idle)
                if binding_entry is not None
                else None
            )

            def _ingest_dispatch_event(event: _iso.PortEvent[Any] = ev) -> bool:
                return dispatch.ingest_port_event(event, now_mono=now)

            consumed = _guarded(errs, "phase0_dispatch_event", _ingest_dispatch_event, False)
            sync_consumed = False
            if not consumed and (sync_sink := self._exec_sync_sink) is not None:

                def _ingest_sync_event(
                    event: _iso.PortEvent[Any] = ev,
                    sink: _sa.AgentExecutionSyncSink = sync_sink,
                ) -> bool:
                    return sink.ingest_event(event)

                sync_consumed = _guarded(errs, "phase0_sync_event", _ingest_sync_event, False)
            if saved_outbox is not None and binding_entry is not None:
                binding_entry.outbox_tail_confirmed, binding_entry.pending_obligations_blocking_idle = saved_outbox
            if not stale and not (sync_consumed and ev.operation_kind is _OB_OBS):

                def _observe_event(event: _iso.PortEvent[Any] = ev) -> None:
                    self._observe_ws(event, now)

                _guarded(errs, "phase0_ws_event", _observe_event, None)

        completions = _guarded(errs, "phase0_lane_drain", self._commit_lane.drain_completions, ())
        for comp in completions:
            handled = False
            if idle_ctrl is not None:

                def _ingest_idle_comp(
                    completion: _ll.LocalCommitCompletion = comp,
                    controller: _ic.IdleController = idle_ctrl,
                ) -> bool:
                    return controller.ingest_completion(completion)

                handled = _guarded(errs, "phase0_idle_comp", _ingest_idle_comp, False)
            if not handled:

                def _ingest_dispatch_comp(completion: _ll.LocalCommitCompletion = comp) -> bool:
                    return dispatch.ingest_local_completion(completion, now_mono=now)

                handled = _guarded(errs, "phase0_dispatch_comp", _ingest_dispatch_comp, False)
            if not handled and (resp_sink := self._resp_sink) is not None:

                def _ingest_resp_comp(
                    completion: _ll.LocalCommitCompletion = comp,
                    sink: _sa.AgentResponsibilitySink = resp_sink,
                ) -> bool:
                    return sink.ingest_completion(completion)

                _guarded(errs, "phase0_resp_comp", _ingest_resp_comp, False)

        def _eval_degraded() -> None:
            self._latch_degraded(self._commit_lane.evaluate_degraded_state(now_mono=now), wall_s=wall_s)

        _guarded(errs, "phase0_degraded_eval", _eval_degraded, None)
        self._poll_probes(now, errs)
        return (safety_result, len(events), len(completions))

    def _reset_binding_proofs(self, binding_key: _iso.BindingKey, now: float) -> None:
        entry = self._state.bindings.get(binding_key)
        if entry is None:
            return
        entry.scope_vector_digest = None
        entry.primary_emptiness_proof = None
        entry.outbox_tail_confirmed = False
        entry.outbox_revision = None
        entry.pending_obligations_blocking_idle = True
        entry.initially_reconciled = False
        self._primary_demand.pop(binding_key, None)
        self._confirmed_primary_demand.pop(binding_key, None)
        self._pending_gather_maint.pop(binding_key, None)
        self._last_res_obs_mono.pop(binding_key, None)
        self._obs_backoff_until.pop(binding_key, None)
        self._obs_fail_count.pop(binding_key, None)
        self._adv_priority_pending.discard(binding_key)
        self._adv_consecutive_yields.pop(binding_key, None)
        self._cand_consecutive_when_adv_needed.pop(binding_key, None)
        self._adv_wait_backoff_until.pop(binding_key, None)
        self._scope_maint_next_mono.pop(binding_key, None)
        self._clear_binding_scan_state(binding_key)
        self._pending_cold_probes.pop(binding_key, None)
        ws = self._working_set
        pid = binding_key.project_id
        for lane in (_st.QuiescenceLane.SCHEDULER, _st.QuiescenceLane.AUTHORITY, _st.QuiescenceLane.PUBLICATION):
            ws.mark_lane_state(pid, lane, "unknown", now_mono=now)
        ws.mark_lane_state(
            pid,
            _st.QuiescenceLane.OBLIGATIONS,
            "unknown",
            outbox_more=True,
            idle_blocking=True,
            now_mono=now,
        )

    def _stamp_turns(self) -> None:
        turn = (self._state.registry_revision, self._state.local_wake_turn)
        for req in self._dispatch.pending_and_inflight_port_requests():
            if req.operation_kind in (_OB_OBS, _OB_ADV):
                self._req_turns.setdefault(req.request_id, turn)
            if req.operation_kind is _OB_OBS:
                self._req_cap_epochs.setdefault(req.request_id, self._capacity_epoch)

    def _phase1(self, now: float, errs: list[str]) -> bool:
        hb_ok = True
        st = self._state  # ZERO Rank 40 here (cold_start_census runs in Phase 2).
        self._stamp_turns()
        if self._config_store is not None:
            err_count_before = len(errs)
            cfg = _guarded(errs, "phase1_config", self._config_store.load_readonly, None)
            if cfg is not None:
                st.agent_mode = cfg.agent_mode
                st.loop_interval_s = cfg.loop_interval_s
                st.policy_rev_requested = cfg.revision
                st.policy_rev_acknowledged = cfg.revision
                if (
                    self._external_vram_policy != cfg.external_vram_policy
                    or self._external_vram_threshold_mib != cfg.external_vram_threshold_mib
                ):
                    self._external_vram_policy = cfg.external_vram_policy
                    self._external_vram_threshold_mib = cfg.external_vram_threshold_mib
                    self._last_gpu_mono = -math.inf
            hb_ok = len(errs) == err_count_before

        if self._registry_loader is not None or self._registry is not None:
            try:
                if self._registry_loader is not None:
                    snap = self._registry_loader()
                else:
                    assert self._registry is not None
                    snap = self._registry.load_snapshot()
                prev_rev = st.registry_revision
                ws = self._working_set
                invalidated = set(
                    ws.sync_registry_bindings(snap.bindings, registry_revision=snap.revision, now_mono=now)
                )
                st.has_consumed_binding = st.has_consumed_binding or any(b.enabled for b in snap.bindings)
                if prev_rev is not None and prev_rev != snap.revision:
                    invalidated |= set(st.bindings)
                for binding_key in invalidated & set(st.bindings):
                    self._reset_binding_proofs(binding_key, now)
                if prev_rev != snap.revision and self._resp_sink is not None:
                    self._resp_sink.update_authority(
                        executor_epoch=st.executor_epoch,
                        registry_revision=snap.revision,
                    )
                for stale_key in set(self._primary_demand) - set(st.bindings):
                    self._primary_demand.pop(stale_key, None)
                for stale_key in set(self._confirmed_primary_demand) - set(st.bindings):
                    self._confirmed_primary_demand.pop(stale_key, None)
                for stale_key in set(self._pending_gather_maint) - set(st.bindings):
                    self._pending_gather_maint.pop(stale_key, None)
                for stale_key in set(self._last_res_obs_mono) - set(st.bindings):
                    self._last_res_obs_mono.pop(stale_key, None)
                for stale_key in set(self._adv_priority_pending) - set(st.bindings):
                    self._adv_priority_pending.discard(stale_key)
                for stale_key in set(self._adv_consecutive_yields) - set(st.bindings):
                    self._adv_consecutive_yields.pop(stale_key, None)
                for stale_key in set(self._cand_consecutive_when_adv_needed) - set(st.bindings):
                    self._cand_consecutive_when_adv_needed.pop(stale_key, None)
                for stale_key in set(self._adv_wait_backoff_until) - set(st.bindings):
                    self._adv_wait_backoff_until.pop(stale_key, None)
                for stale_key in set(self._scope_maint_next_mono) - set(st.bindings):
                    self._scope_maint_next_mono.pop(stale_key, None)
            except Exception as exc:  # noqa: BLE001 — registry failure isolated.
                hb_ok = False
                errs.append(f"phase1_registry:{type(exc).__name__}")

        wakes: list[int | None] = [st.local_wake_turn]
        if self._lifecycle_store is not None:
            lifecycle = _guarded(errs, "phase1_lifecycle", self._lifecycle_store.read_lifecycle_readonly, None)
            if lifecycle is not None:
                wakes.extend((lifecycle.local_wake_turn, lifecycle.exiting_from_wake_turn))
        if self._wake_turn_loader is not None:
            wakes.append(_guarded(errs, "phase1_wake_turn", self._wake_turn_loader, None))
        max_wake_turn = max(turn for turn in wakes if turn is not None)
        if max_wake_turn > self._working_set.local_wake_turn:

            def _invalidate_wake() -> tuple[_iso.BindingKey, ...]:
                return self._working_set.invalidate_on_wake_turn(max_wake_turn)

            affected = _guarded(errs, "phase1_wake_sync", _invalidate_wake, ())
            for binding_key in affected:
                self._reset_binding_proofs(binding_key, now)
        return hb_ok

    def _sync_lanes_and_dormancy(self, now: float, errs: list[str]) -> bool:
        st = self._state
        sup = self._supervisor
        dispatch = self._dispatch
        ws = self._working_set
        reconcile_bindings = dispatch.claim_reconcile_binding_keys()
        active_claim_bindings = dispatch.active_claim_binding_keys()
        cleanup_bindings = {key.binding_key for key in st.pending_local_cleanups}
        has_enabled = False
        all_dormant = True

        for binding_key, entry in st.bindings.items():
            pid = binding_key.project_id
            if sup is not None and (entry.binding.enabled or st.cold_census_complete):
                label = "q_b" if entry.binding.enabled else "q_b_disabled"
                exec_summary = _guarded(
                    errs,
                    label,
                    lambda project_id=pid, supervisor=sup: supervisor.quiescence_summary(project_id=project_id),
                    None,
                )
            else:
                exec_summary = None
            if not entry.binding.enabled:
                has_local_blocker = (
                    binding_key in cleanup_bindings
                    or binding_key in reconcile_bindings
                    or binding_key in active_claim_bindings
                )
                if sup is not None and (
                    not st.cold_census_complete or exec_summary is None or not exec_summary.quiescent
                ):
                    has_local_blocker = True
                entry.pending_obligations_blocking_idle = has_local_blocker
                continue
            has_enabled = True

            if (
                st.cold_census_complete
                and entry.scope_vector_digest is not None
                and binding_key not in cleanup_bindings
                and binding_key not in reconcile_bindings
            ):
                if sup is None or sup.is_startup_complete:
                    entry.initially_reconciled = True

            renewal = dispatch.renewal_health(binding_key)
            renewal_status = renewal.status if renewal is not None else None
            pub_quiescent = (
                entry.snapshot_instance_id == st.instance_id
                and not entry.snapshot_overdue
                and renewal_status == "renewed"
            )
            pub_active = entry.snapshot_overdue or renewal_status in (
                "unknown",
                "backed_off",
                "owner_occupied",
                "in_flight",
            )
            pub_state: _st.LaneQuiescenceState = (
                "quiescent" if pub_quiescent else ("active" if pub_active else "unknown")
            )
            ws.mark_lane_state(pid, _st.QuiescenceLane.PUBLICATION, pub_state, now_mono=now)

            if binding_key in cleanup_bindings:
                ws.mark_lane_state(pid, _st.QuiescenceLane.OBLIGATIONS, "active", idle_blocking=True, now_mono=now)

            auth_quiescent = (
                entry.initially_reconciled
                and exec_summary is not None
                and exec_summary.quiescent
                and binding_key not in cleanup_bindings
                and binding_key not in reconcile_bindings
            )
            auth_active = (
                binding_key in cleanup_bindings
                or binding_key in reconcile_bindings
                or bool(exec_summary is not None and not exec_summary.quiescent)
            )
            auth_state: _st.LaneQuiescenceState = (
                "quiescent" if auth_quiescent else ("active" if auth_active else "unknown")
            )
            ws.mark_lane_state(pid, _st.QuiescenceLane.AUTHORITY, auth_state, now_mono=now)

            if binding_key in active_claim_bindings or binding_key in self._primary_demand or entry.retained_candidates:
                ws.mark_lane_state(pid, _st.QuiescenceLane.SCHEDULER, "active", now_mono=now)

            lanes_quiescent = all(
                (lane_state := entry.lane_states.get(lane)) is not None and lane_state.state == "quiescent"
                for lane in _ws.ALL_QUIESCENCE_LANES
            )
            digest = entry.scope_vector_digest
            ready_for_dormant = (
                entry.residency == "resident" and digest is not None and entry.outbox_tail_confirmed and lanes_quiescent
            )
            if ready_for_dormant and not entry.pending_obligations_blocking_idle:
                ws.try_transition_dormant(
                    pid,
                    local_wake_turn=st.local_wake_turn,
                    scope_vector_digest=digest,
                    now_mono=now,
                    outbox_more=False,
                    idle_blocking=False,
                    binding_gen=entry.binding_gen,
                    registry_revision=st.registry_revision,
                )
            all_dormant = all_dormant and ws.has_valid_proof(pid)
        return has_enabled and all_dormant

    def _enqueue_cold_probes(self, now: float, errs: list[str]) -> None:
        st = self._state
        dispatch = self._dispatch
        busy = _guarded(errs, "cold_probe_busy", self._port.in_flight_bindings, frozenset())
        queued_obs = dispatch.queued_binding_keys_for_op(_OB_OBS)
        queued_scheduler_obs = (
            dispatch.queued_observe_binding_keys(scope_kinds=frozenset({"scope_fence", "primary_demand"})) & queued_obs
            if hasattr(dispatch, "queued_observe_binding_keys")
            else queued_obs
        )
        queued_adv = set(dispatch.queued_binding_keys_for_op(_OB_ADV))
        queued_cand = set(dispatch.queued_binding_keys_for_op(_OB_CAND))
        active_claims = dispatch.active_claim_binding_keys()
        can_select = dispatch.can_observe_candidates() and not st.admission_degraded.active
        free_gpus, free_cpus = dispatch.free_local_capacity() if can_select else ((), 0)
        if can_select:
            prev_cap = self._prev_free_cap
            self._prev_free_cap = (free_gpus, free_cpus)
            if prev_cap is not None and (len(set(free_gpus) - set(prev_cap[0])) > 0 or free_cpus > prev_cap[1]):
                self._invalidate_primary_emptiness_for_capacity(
                    now, free_gpu_count=len(free_gpus), free_cpu_count=free_cpus
                )

        def _enqueue(
            label: str, binding_key: _iso.BindingKey, op: _iso.OperationKind, payload: Any
        ) -> _iso.PortRequest[Any] | None:
            req = dispatch.build_port_request(binding_key, op, payload)
            if op is _OB_OBS:
                self._req_cap_epochs[req.request_id] = self._capacity_epoch

            def _do_queue() -> _iso.PortRequest[Any]:
                dispatch.queue_port_request(req)
                return req

            return _guarded(errs, label, _do_queue, None)

        free_lanes_all: list[Literal["gpu", "cpu"]] = []
        if free_gpus:
            free_lanes_all.append("gpu")
        if free_cpus > 0:
            free_lanes_all.append("cpu")
        borrow_lanes_needed: list[Literal["gpu", "cpu"]] = []
        free_borrow_lanes = [ln for ln in free_lanes_all if not self._has_confirmed_primary_demand_for_lane(ln)]
        if can_select and free_borrow_lanes:
            for b_key, b_entry in st.bindings.items():
                if not b_entry.binding.enabled or b_entry.residency != "resident":
                    continue
                ex_dig, ex_set = self._exhausted_lanes.get(b_key, (None, set()))
                if ex_dig != b_entry.scope_vector_digest:
                    ex_set = set()
                bex_dig, bex_set = self._borrow_exhausted_lanes.get(b_key, (None, set()))
                if bex_dig != b_entry.scope_vector_digest:
                    bex_set = set()
                b_primary = [ln for ln in free_lanes_all if ln not in ex_set]
                if b_primary:
                    continue
                for ln in free_borrow_lanes:
                    if ln in ex_set and ln not in bex_set and ln not in borrow_lanes_needed:
                        borrow_lanes_needed.append(ln)
        for req_prop in dispatch.pending_reserve_requests():
            if req_prop.admission_role == "borrow" and req_prop.lane not in borrow_lanes_needed:
                borrow_lanes_needed.append(req_prop.lane)
        primary_demand_lane: Literal["gpu", "cpu"] | None = borrow_lanes_needed[0] if borrow_lanes_needed else None

        primary_demand_targets: set[_iso.BindingKey] = set()
        if primary_demand_lane is not None and st.registry_revision is not None:
            target_lane_enum = _k.Lane(primary_demand_lane)
            cand_pending_bindings = {
                r.binding_key for r in dispatch.pending_and_inflight_port_requests() if r.operation_kind is _OB_CAND
            }
            for b_key, b_entry in st.bindings.items():
                if (
                    not b_entry.binding.enabled
                    or b_key in busy
                    or b_key in queued_scheduler_obs
                    or b_key in queued_cand
                ):
                    continue
                if b_key in cand_pending_bindings or now < self._obs_backoff_until.get(b_key, 0.0):
                    continue
                if not _dp.primary_emptiness_proof_valid(
                    b_entry,
                    registry_revision=st.registry_revision,
                    local_wake_turn=st.local_wake_turn,
                    lane=target_lane_enum,
                    free_gpu_count=len(free_gpus),
                    free_cpu_count=free_cpus,
                ):
                    primary_demand_targets.add(b_key)

        dormant_targets = self._working_set.pick_dormant_cold_probes(
            now,
            mode=st.agent_mode,
            limit=_ws.DORMANT_COLD_PROBES_PER_CYCLE,
            exclude=busy | queued_scheduler_obs | primary_demand_targets,
        )
        for binding_key in dormant_targets:
            if (entry := st.bindings.get(binding_key)) is not None:
                obs_cursor, obs_digest = self._pop_or_get_obs_cursor(
                    binding_key, "scope_fence", None, entry.scope_vector_digest
                )
                obs_payload = _iso.ObserveScopeStateRequestPayload(
                    "scope_fence",
                    expected_vector_digest=obs_digest,
                    continuation_cursor=obs_cursor,
                )
                req = _enqueue("cold_probe_enqueue", binding_key, _OB_OBS, obs_payload)
                if req is not None:
                    self._last_res_obs_mono[binding_key] = now
                    self._obs_req_scopes[req.request_id] = "scope_fence"
                    self._pending_cold_probes[binding_key] = req.request_id
                    queued_scheduler_obs = set(queued_scheduler_obs) | {binding_key}

        cleanup_bindings = {key.binding_key for key in st.pending_local_cleanups}
        ready_ack_bindings = {
            key.binding_key
            for key, pending in st.pending_local_cleanups.items()
            if pending.stage == "receipt_committed" and now >= pending.defer_until_mono
        }
        deferred_bindings = cleanup_bindings | dispatch.deferred_cleanup_binding_keys(now)
        for binding_key, entry in st.bindings.items():
            if not entry.binding.enabled or entry.residency != "resident" or binding_key in busy:
                continue
            pub_ok = entry.snapshot_instance_id == st.instance_id and not entry.snapshot_overdue
            renewal = dispatch.renewal_health(binding_key)
            if not (pub_ok and renewal is not None and renewal.status == "renewed"):
                continue
            sched_lane = entry.lane_states.get(_st.QuiescenceLane.SCHEDULER)
            age = now - self._last_res_obs_mono.get(binding_key, -math.inf)
            obs_backed_off = now < self._obs_backoff_until.get(binding_key, 0.0)
            need_initial_obs = not obs_backed_off and (
                entry.scope_vector_digest is None or sched_lane is None or sched_lane.state == "unknown"
            )
            free_lanes: list[Literal["gpu", "cpu"]] = []
            if free_gpus:
                free_lanes.append("gpu")
            if free_cpus > 0:
                free_lanes.append("cpu")
            ex_dig, ex_set = self._exhausted_lanes.get(binding_key, (None, set()))
            if ex_dig != entry.scope_vector_digest:
                ex_set = set()
            bex_dig, bex_set = self._borrow_exhausted_lanes.get(binding_key, (None, set()))
            if bex_dig != entry.scope_vector_digest:
                bex_set = set()
            cap_sig = (entry.scope_vector_digest, free_gpus, free_cpus)
            cap_blocked: set[Literal["gpu", "cpu"]] = set()
            for ln in free_lanes:
                blocked = self._cap_blocked_lanes.get((binding_key, ln))
                if blocked is not None:
                    if (blocked[0], blocked[1], blocked[2]) == cap_sig and now < blocked[3]:
                        cap_blocked.add(ln)
                    else:
                        self._cap_blocked_lanes.pop((binding_key, ln), None)
                unverified_until = self._cand_unverified_backoff.get((binding_key, ln))
                if unverified_until is not None:
                    if now < unverified_until:
                        cap_blocked.add(ln)
                    else:
                        self._cand_unverified_backoff.pop((binding_key, ln), None)
            eligible_primary_lanes = [ln for ln in free_lanes if ln not in ex_set and ln not in cap_blocked]
            eligible_borrow_lanes = [
                ln
                for ln in free_lanes
                if ln in ex_set
                and ln not in bex_set
                and ln not in cap_blocked
                and not self._has_primary_demand_for_lane(ln)
            ]
            eligible_lanes = eligible_primary_lanes or eligible_borrow_lanes
            cand_role: Literal["primary", "borrow"] = "primary" if eligible_primary_lanes else "borrow"
            adv_backed_off = now < self._adv_wait_backoff_until.get(binding_key, 0.0)
            need_adv = (
                not entry.outbox_tail_confirmed
                and not adv_backed_off
                and binding_key not in deferred_bindings
                and binding_key not in queued_adv
            )
            has_scope_cont = (binding_key, "scope_fence", None) in self._obs_continuations
            yield_to_adv = (
                need_adv
                and not has_scope_cont
                and (binding_key in self._cand_yield_for_adv or binding_key in self._adv_priority_pending)
            )
            want_candidates = (
                can_select
                and not yield_to_adv
                and not has_scope_cont
                and entry.scope_vector_digest is not None
                and sched_lane is not None
                and sched_lane.state == "active"
                and binding_key not in queued_cand
                and binding_key not in active_claims
                and bool(eligible_lanes)
            )
            overdue_exhausted_refresh = (
                not obs_backed_off
                and sched_lane is not None
                and sched_lane.state == "active"
                and (bool(ex_set) or bool(bex_set) or bool(cap_blocked))
                and age >= st.loop_interval_s
            )
            need_refresh_obs = (
                not obs_backed_off
                and sched_lane is not None
                and (
                    sched_lane.state == "active"
                    or (
                        sched_lane.state == "quiescent"
                        and binding_key not in primary_demand_targets
                        and binding_key not in ready_ack_bindings
                    )
                )
                and (age >= st.loop_interval_s or has_scope_cont)
            )

            def _enqueue_adv() -> None:
                maint_task_id = self._pending_gather_maint.get(binding_key)
                req = _enqueue(
                    "res_adv_enqueue",
                    binding_key,
                    _OB_ADV,
                    _iso.AdvanceObligationStepRequestPayload(
                        None,
                        None,
                        None,
                        None,
                        gather_maintenance_task_id=maint_task_id,
                        outbox_continuation=dispatch.get_outbox_continuation(binding_key),
                    ),
                )
                if req is not None:
                    self._adv_priority_pending.discard(binding_key)
                    self._cand_consecutive_when_adv_needed.pop(binding_key, None)
                    if maint_task_id is not None:
                        self._adv_req_gather_maint[req.request_id] = maint_task_id

            if yield_to_adv:
                was_cand_yield = binding_key in self._cand_yield_for_adv
                _enqueue_adv()
                if was_cand_yield:
                    streak = self._adv_consecutive_yields.get(binding_key, 0) + 1
                    if streak >= _MAX_CONSECUTIVE_YIELD_ADV:
                        self._adv_consecutive_yields.pop(binding_key, None)
                        self._cand_yield_for_adv.discard(binding_key)
                    else:
                        self._adv_consecutive_yields[binding_key] = streak
            elif (
                need_initial_obs or overdue_exhausted_refresh or has_scope_cont
            ) and binding_key not in queued_scheduler_obs:
                self._adv_consecutive_yields.pop(binding_key, None)
                self._last_res_obs_mono[binding_key] = now
                if overdue_exhausted_refresh:
                    self._exhausted_lanes.pop(binding_key, None)
                    self._borrow_exhausted_lanes.pop(binding_key, None)
                    self._cap_blocked_lanes.pop((binding_key, "gpu"), None)
                    self._cap_blocked_lanes.pop((binding_key, "cpu"), None)
                    self._cand_unverified_backoff.pop((binding_key, "gpu"), None)
                    self._cand_unverified_backoff.pop((binding_key, "cpu"), None)
                obs_cursor, obs_digest = self._pop_or_get_obs_cursor(
                    binding_key, "scope_fence", None, entry.scope_vector_digest
                )
                obs_payload = _iso.ObserveScopeStateRequestPayload(
                    "scope_fence",
                    expected_vector_digest=obs_digest,
                    continuation_cursor=obs_cursor,
                )
                req = _enqueue("res_obs_enqueue", binding_key, _OB_OBS, obs_payload)
                if req is not None:
                    self._obs_req_scopes[req.request_id] = "scope_fence"
                    queued_scheduler_obs = set(queued_scheduler_obs) | {binding_key}
                    if need_adv:
                        self._cand_yield_for_adv.add(binding_key)
            elif want_candidates:
                self._adv_consecutive_yields.pop(binding_key, None)
                last_lane = self._last_cand_lane.get(binding_key)
                if len(eligible_lanes) > 1 and last_lane in eligible_lanes:
                    lane_choice = eligible_lanes[(eligible_lanes.index(last_lane) + 1) % len(eligible_lanes)]
                else:
                    lane_choice = eligible_lanes[0]
                cont = self._cand_continuations.get((binding_key, lane_choice))
                if cont is not None and cont[2] == entry.scope_vector_digest:
                    round_id, cursor = cont[0], cont[1]
                else:
                    self._cand_continuations.pop((binding_key, lane_choice), None)
                    round_id = _k.OperationId(f"rnd-{self._tick_seq}-{lane_choice}-{binding_key.project_id.value}")
                    cursor = None
                cand_payload = _iso.ObserveCandidatesRequestPayload(
                    lane=lane_choice,
                    admission_role=cand_role,
                    round_id=round_id,
                    max_candidates=16,
                    continuation_cursor=cursor,
                )
                req = _enqueue("res_cand_enqueue", binding_key, _OB_CAND, cand_payload)
                if req is not None:
                    queued_cand.add(binding_key)
                    self._cand_req_lanes[req.request_id] = lane_choice
                    self._cand_req_roles[req.request_id] = cand_role
                    self._cand_req_caps[req.request_id] = (free_gpus, free_cpus)
                    self._last_cand_lane[binding_key] = lane_choice
                    if need_adv:
                        c_streak = self._cand_consecutive_when_adv_needed.get(binding_key, 0) + 1
                        if c_streak >= _MAX_CONSECUTIVE_YIELD_ADV:
                            self._cand_consecutive_when_adv_needed.pop(binding_key, None)
                            self._cand_yield_for_adv.add(binding_key)
                        else:
                            self._cand_consecutive_when_adv_needed[binding_key] = c_streak
                    else:
                        self._cand_consecutive_when_adv_needed.pop(binding_key, None)
            elif need_refresh_obs and binding_key not in queued_scheduler_obs:
                self._adv_consecutive_yields.pop(binding_key, None)
                self._last_res_obs_mono[binding_key] = now
                self._exhausted_lanes.pop(binding_key, None)
                self._borrow_exhausted_lanes.pop(binding_key, None)
                self._cap_blocked_lanes.pop((binding_key, "gpu"), None)
                self._cap_blocked_lanes.pop((binding_key, "cpu"), None)
                self._cand_unverified_backoff.pop((binding_key, "gpu"), None)
                self._cand_unverified_backoff.pop((binding_key, "cpu"), None)
                obs_payload = _iso.ObserveScopeStateRequestPayload(
                    "scope_fence",
                    expected_vector_digest=entry.scope_vector_digest,
                )
                req = _enqueue("res_obs_enqueue", binding_key, _OB_OBS, obs_payload)
                if req is not None:
                    self._obs_req_scopes[req.request_id] = "scope_fence"
                    queued_scheduler_obs = set(queued_scheduler_obs) | {binding_key}
                    if need_adv:
                        self._cand_yield_for_adv.add(binding_key)
            elif need_adv and not has_scope_cont:
                _enqueue_adv()
        if st.agent_mode == "daemon" and not st.admission_degraded.active:
            maint_candidates: list[_iso.BindingKey] = []
            for b_key, b_entry in st.bindings.items():
                if (
                    not b_entry.binding.enabled
                    or not b_entry.outbox_tail_confirmed
                    or b_key in busy
                    or b_key in queued_adv
                    or b_key in queued_scheduler_obs
                    or b_key in queued_cand
                    or b_key in active_claims
                    or b_key in deferred_bindings
                    or b_key in primary_demand_targets
                    or now < self._adv_wait_backoff_until.get(b_key, 0.0)
                ):
                    continue
                pub_ok = b_entry.snapshot_instance_id == st.instance_id and not b_entry.snapshot_overdue
                renewal = dispatch.renewal_health(b_key)
                if not (pub_ok and renewal is not None and renewal.status == "renewed"):
                    continue
                due_at = self._scope_maint_next_mono.get(b_key)
                if due_at is None:
                    self._scope_maint_next_mono[b_key] = now + _SCOPE_MAINT_BACKLOG_INTERVAL_S
                    continue
                if now >= due_at:
                    maint_candidates.append(b_key)
            if maint_candidates:
                chosen = min(
                    maint_candidates,
                    key=lambda bk: (self._scope_maint_next_mono[bk], bk.project_id.value),
                )
                req = _enqueue(
                    "scope_maint_adv_enqueue",
                    chosen,
                    _OB_ADV,
                    _iso.AdvanceObligationStepRequestPayload(
                        None,
                        None,
                        None,
                        None,
                        outbox_continuation=dispatch.get_outbox_continuation(chosen),
                    ),
                )
                if req is not None:
                    self._scope_maint_next_mono[chosen] = now + _SCOPE_MAINT_IDLE_INTERVAL_S
        if primary_demand_lane is not None and st.registry_revision is not None:
            target_lane_enum = _k.Lane(primary_demand_lane)
            for b_key, b_entry in st.bindings.items():
                if (
                    not b_entry.binding.enabled
                    or b_key in busy
                    or b_key in queued_scheduler_obs
                    or b_key in queued_cand
                ):
                    continue
                if now < self._obs_backoff_until.get(b_key, 0.0):
                    continue
                if not _dp.primary_emptiness_proof_valid(
                    b_entry,
                    registry_revision=st.registry_revision,
                    local_wake_turn=st.local_wake_turn,
                    lane=target_lane_enum,
                    free_gpu_count=len(free_gpus),
                    free_cpu_count=free_cpus,
                ) and b_key not in {
                    r.binding_key for r in dispatch.pending_and_inflight_port_requests() if r.operation_kind is _OB_CAND
                }:
                    pd_cursor, pd_digest = self._pop_or_get_obs_cursor(
                        b_key, "primary_demand", primary_demand_lane, b_entry.scope_vector_digest
                    )
                    obs_payload = _iso.ObserveScopeStateRequestPayload(
                        "primary_demand",
                        scope_keys=(primary_demand_lane,),
                        expected_vector_digest=pd_digest,
                        continuation_cursor=pd_cursor,
                    )
                    req = _enqueue("primary_demand_obs_enqueue", b_key, _OB_OBS, obs_payload)
                    if req is not None:
                        self._obs_req_lanes[req.request_id] = primary_demand_lane
                        self._obs_req_scopes[req.request_id] = "primary_demand"
                        queued_scheduler_obs = set(queued_scheduler_obs) | {b_key}

    def _phase2(
        self, now: float, wall_s: float, errs: list[str]
    ) -> tuple[_dp.DispatchTickSummary | None, _ex.ReconcileStepResult | None, bool]:
        st = self._state
        sup = self._supervisor
        if sup is not None:
            if not sup.is_startup_complete and not st.admission_degraded.active:
                try:
                    census = sup.cold_start_census(self._budget(64, 128))
                    st.responsibility_count = census.total_records
                    if census.backpressure_active and not self._census_overflow:
                        self._census_overflow = True
                        self._fault_store.record(
                            code=_tm.AgentReasonCode.RESPONSIBILITY_CENSUS_OVERFLOW,
                            subject_key="responsibility_census",
                            source_revision=census.total_records,
                            observed_at=self._utc_now(wall_s),
                            details={"total_records": census.total_records},
                        )
                except Exception as exc:  # noqa: BLE001 — census failure isolated.
                    errs.append(f"phase2_census:{type(exc).__name__}")
            st.cold_census_complete = sup.is_startup_complete

        def _sync_lanes() -> bool:
            return self._sync_lanes_and_dormancy(now, errs)

        def _enqueue_probes() -> None:
            self._enqueue_cold_probes(now, errs)

        all_dormant = _guarded(errs, "phase2_lanes", _sync_lanes, False)
        _guarded(errs, "phase2_cold_probes", _enqueue_probes, None)

        dispatch = self._dispatch
        if sup is not None and dispatch.can_observe_candidates() and not st.admission_degraded.active:
            by_pid = {
                bk.project_id: bk
                for bk, entry in st.bindings.items()
                if entry.binding.enabled
                and entry.snapshot_instance_id == st.instance_id
                and not entry.snapshot_overdue
                and (rh := dispatch.renewal_health(bk)) is not None
                and rh.status == "renewed"
            }
            for acq_id, pid, task_rev in _guarded(errs, "phase2_preauth_resume", sup.preauth_resumable_claims, ()):
                if (bk := by_pid.get(pid)) is not None:
                    _guarded(
                        errs,
                        "phase2_preauth_resume_one",
                        lambda a=acq_id, b=bk, r=task_rev: dispatch.resume_preauth_claim(a, b, task_rev=r),
                        False,
                    )
        live_attempts = (
            _guarded(errs, "phase2_live_attempts", self._live_attempts_loader, ())
            if self._live_attempts_loader is not None
            else ()
        )
        self._has_live_attempts = bool(live_attempts)
        renewals_due = any(
            (rh := dispatch.renewal_health(binding_key)) is None
            or rh.last_renewed_mono is None
            or (now - rh.last_renewed_mono) >= st.loop_interval_s
            for binding_key, entry in st.bindings.items()
            if entry.binding.enabled
        )
        suppress_background = st.agent_mode == "on_demand" and all_dormant
        self._stamp_turns()

        def _run_dispatch() -> _dp.DispatchTickSummary:
            return dispatch.run_tick(
                now_mono=now,
                live_attempts=live_attempts,
                enable_renewals=renewals_due and not suppress_background,
                enable_snapshots=not suppress_background,
            )

        summary = _guarded(errs, "phase2_dispatch", _run_dispatch, None)
        live_request_ids = dispatch.live_port_request_ids()
        self._req_turns = {req_id: turn for req_id, turn in self._req_turns.items() if req_id in live_request_ids}
        if hasattr(self, "_req_cap_epochs"):
            self._req_cap_epochs = {
                req_id: ep for req_id, ep in self._req_cap_epochs.items() if req_id in live_request_ids
            }
        self._obs_req_lanes = {
            req_id: lane for req_id, lane in self._obs_req_lanes.items() if req_id in live_request_ids
        }
        self._obs_req_scopes = {
            req_id: scope for req_id, scope in self._obs_req_scopes.items() if req_id in live_request_ids
        }
        self._cand_req_lanes = {
            req_id: lane for req_id, lane in self._cand_req_lanes.items() if req_id in live_request_ids
        }
        self._cand_req_roles = {
            req_id: role for req_id, role in self._cand_req_roles.items() if req_id in live_request_ids
        }
        self._cand_req_caps = {req_id: cap for req_id, cap in self._cand_req_caps.items() if req_id in live_request_ids}
        self._adv_req_gather_maint = {
            req_id: tid for req_id, tid in self._adv_req_gather_maint.items() if req_id in live_request_ids
        }
        dropped_cold = [bk for bk, req_id in list(self._pending_cold_probes.items()) if req_id not in live_request_ids]
        for bk in dropped_cold:
            self._invalidate_cold_probe(bk, now)
        hb_ok = not any(err.startswith("phase2_dispatch:") for err in errs)
        if summary is not None:
            errs.extend(summary.errors)
            hb_ok = not any(err.startswith(_HB_ENQ_ERRS) for err in summary.errors)

        def _run_reconcile() -> _ex.ReconcileStepResult:
            assert sup is not None
            return sup.step_sync_and_reconcile(
                self._budget(),
                emit_shared=True,
                allow_local_commits=not st.admission_degraded.active,
            )

        reconcile_result = _guarded(errs, "phase2_reconcile", _run_reconcile, None) if sup is not None else None
        if reconcile_result is not None and (
            reconcile_result.completions_applied or reconcile_result.cleanups_advanced
        ):
            _guarded(errs, "phase2_lanes_post", _sync_lanes, False)
        for idx, hook in enumerate(self._periodic_hooks):

            def _run_hook(fn: Callable[[float], None] = hook) -> None:
                fn(now)

            _guarded(errs, f"phase2_hook_{idx}", _run_hook, None)
        return (summary, reconcile_result, hb_ok)

    def _phase3(
        self,
        now: float,
        wall_s: float,
        exec_summary: _ex.ExecutionQuiescenceSummary | None,
        handoff: _m.HandoffFenceSnapshot | None,
        errs: list[str],
    ) -> _ic.IdleControllerState | None:
        idle_ctrl = self._idle_controller
        if idle_ctrl is None:
            return None
        idle_read = self._state.idle_read
        idle_read_ok = (
            idle_read is not None
            and not idle_read.timed_out
            and not idle_read.error_reason
            and idle_read.lease_observation is not None
        )
        if self._idle_read_slot is not None:
            if not self._idle_adopted_ok:
                if not idle_read_ok:
                    return None
                self._idle_adopted_ok = True
            cfg = idle_read.config if idle_read_ok and idle_read is not None else None
        else:
            config_store = self._config_store
            cfg = (
                _guarded(errs, "phase3_idle_config", config_store.load_idle_job_config_readonly, None)
                if config_store is not None
                else None
            )
        try:
            st = self._state
            capacity_held = (
                sum(count for state_name, count in exec_summary.state_counts.items() if state_name in _CAP_HELD)
                if exec_summary is not None
                else 0
            )
            enabled_entries = [entry for entry in st.bindings.values() if entry.binding.enabled]
            reserve_requests = self._dispatch.grant_backed_reserve_requests()
            retained_candidates = tuple(
                candidate for entry in enabled_entries for candidate in entry.retained_candidates.values()
            )
            has_primary = bool(self._primary_demand) or any(
                item.admission_role == "primary" for item in (*reserve_requests, *retained_candidates)
            )
            has_borrow = bool(st.active_borrow_grants) or any(
                item.admission_role == "borrow" for item in reserve_requests
            )
            registry_converged = st.registry_revision is not None and not any(
                err.startswith("phase1_registry:") for err in errs
            )
            backpressure = bool(self._supervisor is not None and self._supervisor.admission_backpressure)
            gpu_unknown = st.gpu_probe is None or st.gpu_probe.is_unknown
            local_unknown = (not st.cold_census_complete) or backpressure
            observation_error = next((err for err in errs if err.startswith(_OBS_ERRS)), None)
            unreconciled_count = sum(1 for entry in enabled_entries if not entry.initially_reconciled)

            training_signal = self._working_set.compute_training_signal(
                cold_census_complete=st.cold_census_complete,
                handoff_snapshot=handoff,
                capacity_held_count=capacity_held,
                has_primary_demand=has_primary,
                has_active_borrow_demand=has_borrow,
                has_trainable_candidates=any(item.admission_role == "primary" for item in retained_candidates),
                now_mono=now,
                registry_converged=registry_converged,
                gpu_probe_unknown=gpu_unknown,
                local_capacity_unknown=local_unknown,
                observation_error=observation_error,
                admission_degraded=st.admission_degraded.active,
                unreconciled_enabled_binding_count=unreconciled_count,
            )
            idle_signal: _ic.TrainingSignal = "quiet" if training_signal.state == "idle" else training_signal.state
            return idle_ctrl.tick(
                training_signal=idle_signal,
                config=cfg,
                gpu_probe=st.gpu_probe,
                idle_read=st.idle_read,
                agent_mode=st.agent_mode,
                agent_config_revision=st.policy_rev_requested,
                executor_epoch=st.executor_epoch,
                registry_revision=st.registry_revision,
                admission_allowed=not st.admission_degraded.active,
                now_mono=now,
                now_wall=wall_s,
            )
        except Exception as exc:  # noqa: BLE001 — idle tick failure isolated.
            errs.append(f"phase3_idle_tick:{type(exc).__name__}")
            return None

    def _build_health(self, now: float, cov_loss: int, errs: list[str]) -> dict[str, Any]:
        st = self._state
        stale_after_s = _STALE_MULT * st.loop_interval_s
        hb_state = self._hb.classify(now, stale_after_s)
        auth_state = self._auth.classify(now, stale_after_s)
        reactor_state = _tm.classify_lane_health(
            cycle_sequence=self._tick_seq,
            consecutive_failures=0,
            now_mono=now,
            stale_after_seconds=stale_after_s,
            last_completed_mono=self._last_done_mono,
            last_success_mono=self._last_done_mono,
        )

        def _query_snapshot_summary() -> tuple[int, int, tuple[_dp.SnapshotProgressionItem, ...]]:
            return self._dispatch.snapshot_progression_summary(now_mono=now)

        snap_total, snap_overdue, snap_top = _guarded(errs, "phase4_snap_summary", _query_snapshot_summary, (0, 0, ()))
        is_degraded = (
            st.admission_degraded.active
            or snap_overdue > 0
            or cov_loss > 0
            or bool(self._fault_store.active)
            or hb_state in ("degraded", "retrying")
            or auth_state in ("degraded", "retrying")
        )
        if "stalled" in (hb_state, auth_state, reactor_state):
            top_state: _tm.LaneHealthState = "stalled"
        elif is_degraded:
            top_state = "degraded"
        elif hb_state == "healthy" and reactor_state == "healthy":
            top_state = "healthy"
        else:
            top_state = reactor_state

        def _query_oldest_age() -> float:
            return self._commit_lane.in_flight_oldest_age(now)

        oldest_age = _guarded([], "phase4_oldest_age", _query_oldest_age, 0.0)
        items = [_snapshot_item_dict(item) for item in snap_top]
        binding_count = len(st.bindings)
        ws = self._working_set
        hb_extra: dict[str, Any] = {
            "last_cycle_completed_at": self._hb.ok_at or self._hb.err_at,
            "diagnostic_coverage_loss_count": cov_loss,
            "diagnostic_coverage_degraded": cov_loss > 0,
        }
        unknown_bindings = sum(
            1 for entry in st.bindings.values() if entry.binding.enabled and not entry.scope_vector_digest
        )
        working_set_dict = {
            "resident_bindings": ws.resident_count,
            "dormant_bindings": ws.dormant_count,
            "unknown_bindings": unknown_bindings,
            "cold_probes": ws.cold_probe_count,
            "activations": ws.activation_count,
        }
        degraded_reason = st.admission_degraded.reason.code if st.admission_degraded.reason is not None else None
        reactor_dict: dict[str, Any] = {
            "state": reactor_state,
            "tick_sequence": self._tick_seq,
            "working_set": working_set_dict,
            "last_completed_mono": self._last_done_mono,
            "last_completed_at": self._last_done_at,
            "last_tick_duration_seconds": self._last_dur_s,
            "local_commit_in_flight": self._pending_local_commits(),
            "admission_mode": "degraded" if st.admission_degraded.active else "normal",
            "local_commit_oldest_age_seconds": oldest_age,
            "no_new_admission_reason": degraded_reason,
            "stale_completion_count": st.admission_degraded.stale_completion_count,
        }
        proc_dict = {
            "boot_id": st.boot_id.value,
            "pid": st.pid,
            "start_ticks": st.start_ticks,
            "clock_domain": _tm.CLOCK_DOMAIN_MONOTONIC,
        }
        snapshot_prog = {
            "total": snap_total,
            "omitted_count": max(0, snap_total - len(items)),
            "overdue_count": snap_overdue,
            "items": items,
        }
        payload: dict[str, Any] = {
            "process": proc_dict,
            "state": top_state,
            "interval_seconds": st.loop_interval_s,
            "effective_stale_after_seconds": stale_after_s,
            "heartbeat": self._hb.to_dict(hb_state, hb_extra),
            "authority": self._auth.to_dict(auth_state),
            "reactor": reactor_dict,
            "snapshot_progression": snapshot_prog,
            "registration_renewals": {"total": binding_count, "omitted_count": binding_count, "items": []},
            "gpu_probe": _gpu_probe_dict(st.gpu_probe),
        }
        while len(_s.canonical_json_bytes(payload, record_type="control_plane_health")) > _tm.HEALTH_MAX_BYTES:
            if not items:
                raise ValueError("health section exceeds its byte budget")
            items.pop()
            snapshot_prog["omitted_count"] = max(0, snap_total - len(items))
        return payload

    def _phase4(self, now: float, wall_s: float, dur_s: float, hb_ok: bool, auth_ok: bool, errs: list[str]) -> int:
        st = self._state
        at = self._utc_now(wall_s)
        self._tick_seq += 1
        self._last_done_mono = now
        self._last_done_at = at
        self._last_dur_s = max(0.0, dur_s)
        self._hb.record(hb_ok, now, at, errs[-1] if errs else "heartbeat_error")
        self._auth.record(auth_ok, now, at, "authority_reconcile_error")

        writer = self._telemetry_writer
        if writer is None:
            st.sample_seq += 1
            return st.sample_seq
        is_exiting = bool(self._idle_exit_committed or st.stop_requested_signal)
        has_pending_fn = getattr(writer, "has_pending_snapshots", None)
        if (
            st.sample_seq > 0
            and hb_ok
            and auth_ok
            and not errs
            and not is_exiting
            and callable(has_pending_fn)
            and has_pending_fn(("telemetry", "instance"))
        ):
            self._deferred_telemetry_at = now + 0.05
            return st.sample_seq
        self._deferred_telemetry_at = None
        st.sample_seq += 1
        seq = st.sample_seq
        cov_loss, _ = _guarded(errs, "phase4_cov_loss", writer.coverage_loss_snapshot, (0, frozenset()))

        health_payload = _guarded(errs, "phase4_build_health", lambda: self._build_health(now, cov_loss, errs), None)
        faults = _guarded(errs, "phase4_build_faults", lambda: self._fault_store.to_payload(), None)
        sample = {
            "schema_version": _tm.TELEMETRY_SCHEMA_VERSION,
            "kind": "agent_telemetry",
            "runtime_id": st.runtime_id.value,
            "instance_id": st.instance_id.value,
            "sample_seq": seq,
            "persisted_at": at,
            "health": health_payload,
            "faults": faults,
        }
        _guarded(errs, "phase4_publish_telemetry", lambda: writer.publish_coalesced("telemetry", seq, sample), None)

        phase: _tm.InstancePhase = "exiting" if (self._idle_exit_committed or st.stop_requested_signal) else "active"
        terminal_summary: dict[str, Any] = {
            "state": health_payload["state"] if health_payload is not None else "unknown",
            "coverage_loss_count": cov_loss,
            "last_heartbeat_success_at": self._hb.ok_at,
            "last_heartbeat_failure_at": self._hb.err_at,
            "max_consecutive_heartbeat_failures": self._hb.max_fails,
        }
        ack_policy_rev = st.policy_rev_acknowledged.value if st.policy_rev_acknowledged is not None else None
        reg_rev = st.registry_revision.value if st.registry_revision is not None else None
        is_ready = bool(st.cold_census_complete and st.has_consumed_binding and not st.admission_degraded.active)

        def _publish_instance() -> None:
            instance_payload = _tm.build_instance_payload(
                runtime_id=st.runtime_id,
                instance_id=st.instance_id,
                sample_seq=seq,
                startup_sequence=st.startup_sequence,
                agent_version=self._agent_version,
                boot_id=st.boot_id,
                pid=st.pid,
                start_ticks=st.start_ticks,
                started_at=self._started_at,
                phase=phase,
                admitted=not st.admission_degraded.active,
                configured_agent_mode=st.agent_mode,
                observed_agent_mode=st.agent_mode,
                policy_revision_requested=st.policy_rev_requested.value,
                policy_revision_acknowledged=ack_policy_rev,
                registry_revision=reg_rev,
                ready=is_ready,
                waiting_for_first_registration=not st.has_consumed_binding,
                capture_mode=self._capture_mode,
                log_path=self._log_path,
                effective_log_max_bytes=self._log_max_bytes,
                stop_reason=st.stop_reason,
                handled_signal=st.stop_requested_signal,
                terminal_control_plane_summary=terminal_summary,
                persisted_at=at,
            )
            writer.publish_coalesced("instance", seq, instance_payload)

        _guarded(errs, "phase4_publish_instance", _publish_instance, None)
        return seq

    def _phase5_lease_obs(self, now: float) -> _m.PreemptibleLeaseObservation | None:
        idle_read = self._state.idle_read
        need_observation = self._idle_read_slot is not None or self._idle_controller is not None
        if idle_read is None:
            return _UNVERIFIED_LEASE if need_observation else None
        inflight_mono = self._ir_inflight_mono
        overdue = inflight_mono is not None and (now - inflight_mono) > _lp.IDLE_READ_DEFAULT_TIMEOUT_S
        max_age = _STALE_MULT * max(self._state.loop_interval_s, 1.0)
        is_fresh = self._ir_recv_mono is None or (now - self._ir_recv_mono) <= max_age
        is_bad = (
            overdue
            or idle_read.timed_out
            or bool(idle_read.error_reason)
            or idle_read.lease_observation is None
            or not is_fresh
        )
        return _UNVERIFIED_LEASE if is_bad else idle_read.lease_observation

    def _phase5(
        self,
        now: float,
        exec_summary: _ex.ExecutionQuiescenceSummary | None,
        handoff: _m.HandoffFenceSnapshot | None,
        errs: list[str],
    ) -> tuple[_ws.IdleExitProof | None, bool]:
        st = self._state
        if st.agent_mode != "on_demand":
            st.idle_since_mono = None
            self._exit_tuple = None
            return (None, False)
        port_busy = _guarded(errs, "phase5_port_unfinished", self._port.has_unfinished_work, True)
        if self._pending_cold_probes:
            port_busy = True
        try:
            in_flight_count = self._pending_local_commits()
            lease_obs = self._phase5_lease_obs(now)
            proof = self._working_set.collect_idle_exit_proof(
                cold_census_complete=st.cold_census_complete,
                execution_quiescence=exec_summary,
                pending_local_cleanups=st.pending_local_cleanups,
                handoff_snapshot=handoff,
                in_flight_local_commit_count=in_flight_count,
                port_has_unfinished_work=port_busy,
                preemptible_lease=lease_obs,
                admission_degraded=st.admission_degraded.active,
                machine_timers=st.machine_timers,
                instance_id=st.instance_id,
                executor_epoch=st.executor_epoch,
                expected_registry_revision=st.registry_revision,
                expected_local_wake_turn=st.local_wake_turn,
                pending_wake=False,
                now_mono=now,
            )
            if self._idle_controller is not None and self._idle_controller.has_active_lease():
                proof = replace(
                    proof,
                    no_active_preemptible_lease=False,
                    can_exit=False,
                    blocking_reasons=(*proof.blocking_reasons, "idle_controller_active_lease"),
                )
        except Exception as exc:  # noqa: BLE001 — exit proof errors fail closed.
            errs.append(f"phase5_idle_exit_proof:{type(exc).__name__}")
            st.idle_since_mono = None
            self._exit_tuple = None
            return (None, False)

        if not proof.can_exit or not st.has_consumed_binding:
            st.idle_since_mono = None
            self._exit_tuple = None
            return (proof, False)

        cur_tuple = (st.registry_revision, st.executor_epoch, st.local_wake_turn)
        if st.idle_since_mono is None or self._exit_tuple != cur_tuple:
            st.idle_since_mono = now
            self._exit_tuple = cur_tuple
            return (proof, False)

        if now - st.idle_since_mono < st.loop_interval_s or self._on_idle_exit is None:
            return (proof, False)

        on_idle_exit = self._on_idle_exit

        def _commit_exit() -> bool:
            return on_idle_exit(proof)

        if bool(_guarded(errs, "phase5_on_idle_exit", _commit_exit, False)):
            self._idle_exit_committed = True
            return (proof, True)
        st.idle_since_mono = None
        self._exit_tuple = None
        return (proof, False)

    def _opt_mono(self, val: float | None, name: str, default: Callable[[], float]) -> float:
        return default() if val is None else _k.require_finite_float(val, name, min_value=0.0)

    def run_once(self, *, now_mono: float | None = None, now_wall: float | None = None) -> ReactorTickOutcome:
        """Execute one strict 6-phase single-writer reactor tick."""
        now = self._opt_mono(now_mono, "now_mono", self._clock_mono)
        wall_s = self._opt_mono(now_wall, "now_wall", self._clock_wall)
        t0 = self._clock_mono()
        errs: list[str] = []
        self._tick_wall_s = wall_s
        try:
            safety_result, port_events, local_comps = self._phase0(now, wall_s, errs)
            p1_hb = self._phase1(now, errs)
            disp_summary, reconcile_result, p2_hb = self._phase2(now, wall_s, errs)
            sup = self._supervisor
            launcher = self._launcher

            def _query_exec_quiescence() -> _ex.ExecutionQuiescenceSummary:
                assert sup is not None
                return sup.quiescence_summary(project_id=None)

            exec_summary = (
                _guarded(errs, "quiescence_summary", _query_exec_quiescence, None) if sup is not None else None
            )
            handoff = (
                _guarded(errs, "handoff_snapshot", launcher.handoff_membership_snapshot, None)
                if launcher is not None
                else None
            )
            idle_outcome = self._phase3(now, wall_s, exec_summary, handoff, errs)
            duration_s = max(0.0, self._clock_mono() - t0)
            auth_ok = not any(err.startswith("phase2_reconcile:") for err in errs)
            sample_seq = self._phase4(now, wall_s, duration_s, p1_hb and p2_hb, auth_ok, errs)
            proof, committed = self._phase5(now, exec_summary, handoff, errs)
            safety_steps = (
                (safety_result.probed_count + safety_result.signals_advanced) if safety_result is not None else 0
            )
            return ReactorTickOutcome(
                sample_seq=sample_seq,
                now_mono=now,
                safety_steps=safety_steps,
                safety_result=safety_result,
                port_events_consumed=port_events,
                local_completions_consumed=local_comps,
                dispatch_summary=disp_summary,
                reconcile_result=reconcile_result,
                idle_outcome=idle_outcome,
                degraded_admission_active=self._state.admission_degraded.active,
                idle_exit_proof=proof,
                idle_exit_committed=committed,
                duration_seconds=duration_s,
                errors=tuple(errs),
            )
        finally:
            self._tick_wall_s = None

    def run_loop(
        self, *, stop_event: threading.Event | None = None, max_ticks: int | None = None
    ) -> ReactorTickOutcome | None:
        """Run the event-driven ``select.poll()`` loop until stopped or idle exit commits."""
        if max_ticks is not None:
            _k.require_strict_int(max_ticks, "max_ticks", min_value=1)
        last: ReactorTickOutcome | None = None
        ticks = 0
        while not (
            (stop_event is not None and stop_event.is_set())
            or self._state.stop_requested_signal
            or self._idle_exit_committed
        ):
            last = self.run_once(now_mono=self._clock_mono(), now_wall=self._clock_wall())
            ticks += 1
            stopped = bool((stop_event is not None and stop_event.is_set()) or self._state.stop_requested_signal)
            if last.idle_exit_committed or (max_ticks is not None and ticks >= max_ticks) or stopped:
                break
            self._poll_wait(self._compute_next_timeout_s(self._clock_mono()))
        return last


__all__ = ("LOCAL_CLEANUP_DEFERRAL_SECONDS", "AgentReactor", "ReactorTickOutcome")
