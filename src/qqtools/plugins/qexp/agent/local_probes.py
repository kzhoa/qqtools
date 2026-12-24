"""Physically isolated single-slot read-only local probe lanes for ``qexp.agent``.

Two independent daemon threads (never sharing a slot, lock, or ``ReactorState``):
- ``GpuProbeSlot`` (``qexp-gpu-probe``): GPU policy + external VRAM probe via
  ``machine.ExternalVramObserver`` (excludes only verified preemptible Idle lease
  PIDs from ``ARMED`` onward, preserving other external GPU processes).
- ``IdleReadSlot`` (``qexp-idle-read``): independent 50 ms single-slot read-only
  lane discarding late results after timeout so stale reads never leak forward.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Final, Literal, TypeVar

from ..kernel import (
    ReasonRef,
    Revision,
    RuntimeId,
    ValidationError,
    canonical_gpu_ids,
    format_utc_seconds,
    require_finite_float,
    require_strict_bool,
    require_strict_int,
)
from ..machine import (
    DEFAULT_EXTERNAL_VRAM_THRESHOLD_MIB,
    ExternalVramObserver,
    ExternalVramSnapshot,
    GpuPolicyStore,
    GpuPolicyView,
    GpuReservationContext,
    IdleJobConfig,
    PreemptibleLeaseObservation,
)

_T = TypeVar("_T")
GPU_PROBE_THREAD_NAME: Final[str] = "qexp-gpu-probe"
IDLE_READ_THREAD_NAME: Final[str] = "qexp-idle-read"
IDLE_READ_DEFAULT_TIMEOUT_S: Final[float] = 0.050
GPU_PROBE_STALE_MULTIPLIER: Final[float] = 3.0
GpuProbeStatus = Literal["available", "empty", "unknown"]
_GPU_PROBE_STATUSES: Final[tuple[str, ...]] = ("available", "empty", "unknown")


def gpu_probe_max_age_s(loop_interval_s: float) -> float:
    """Return the maximum age in seconds before a cached GPU probe snapshot expires."""
    return GPU_PROBE_STALE_MULTIPLIER * max(loop_interval_s, 5.0)


def _require_mono(value: object, name: str) -> float:
    return require_finite_float(value, name, min_value=0.0)


def _require_opt_typed(value: object, expected: type[Any], name: str) -> None:
    if value is not None and type(value) is not expected:
        raise ValidationError(f"invalid_{name}", f"{name} must be {expected.__name__} | None.")


def _require_nonempty_str(value: object, name: str) -> None:
    if type(value) is not str or not value:
        raise ValidationError(f"invalid_{name}", f"{name} must be a non-empty str.")


def _external_busy_gpus(snapshot: ExternalVramSnapshot | None, threshold_mib: int) -> tuple[int, ...]:
    if snapshot is None or snapshot.status == "unavailable" or snapshot.accounting_mode == "unavailable":
        return ()
    return tuple(
        sorted(
            gid
            for gid, used in snapshot.per_gpu_external_mib.items()
            if (used > 0 if threshold_mib == 0 else used >= threshold_mib)
        )
    )


class _SingleSlotDaemon:
    """Private per-slot worker owning its own Lock, Condition, and daemon Thread."""

    def __init__(self, thread_name: str, run_fn: Callable[[Any], Any], wake_cb: Callable[[], None] | None) -> None:
        if wake_cb is not None and not callable(wake_cb):
            raise ValidationError("invalid_wake_callback", "wake_callback must be callable or None.")
        self._run_fn = run_fn
        self._wake_cb = wake_cb
        self._cond = threading.Condition(threading.Lock())
        self._pending: tuple[int, Any, float | None] | None = None
        self._latest: tuple[int, Any] | None = None
        self._busy = False
        self._stop = False
        self._next_seq = 0
        self._min_accepted_seq = 0
        self._active_seq: int | None = None
        self._thread = threading.Thread(target=self._loop, name=thread_name, daemon=True)
        self._thread.start()

    def is_busy(self) -> bool:
        with self._cond:
            return self._busy

    def _enqueue_locked(self, item: Any, deadline_mono: float | None) -> int | None:
        if self._stop or self._busy or (deadline_mono is not None and deadline_mono <= time.monotonic()):
            return None
        self._next_seq += 1
        seq = self._next_seq
        self._active_seq, self._busy, self._pending = seq, True, (seq, item, deadline_mono)
        self._cond.notify()
        return seq

    def submit(self, item: Any, *, deadline_mono: float | None = None) -> bool:
        with self._cond:
            return self._enqueue_locked(item, deadline_mono) is not None

    def call_before(self, item: Any, deadline_mono: float) -> tuple[bool, Any]:
        with self._cond:
            seq = self._enqueue_locked(item, deadline_mono)
            if seq is None:
                return False, None
            while True:
                if self._latest is not None and self._latest[0] == seq:
                    (_, val), self._latest = self._latest, None
                    self._min_accepted_seq = max(self._min_accepted_seq, seq)
                    return True, val
                if self._stop or self._active_seq != seq:
                    return False, None
                remaining = deadline_mono - time.monotonic()
                if remaining <= 0.0:
                    self._min_accepted_seq = max(self._min_accepted_seq, seq)
                    self._active_seq = None
                    return False, None
                self._cond.wait(timeout=remaining)

    def drain_latest(self) -> tuple[int, Any] | None:
        with self._cond:
            item, self._latest = self._latest, None
            if item is not None:
                self._min_accepted_seq = max(self._min_accepted_seq, item[0])
            return item

    def close(self, *, timeout_s: float = 0.2) -> bool:
        timeout = _require_mono(timeout_s, "timeout_s")
        with self._cond:
            self._stop, self._pending, self._active_seq, self._latest = True, None, None, None
            self._cond.notify_all()
        self._thread.join(timeout=timeout)
        return not self._thread.is_alive()

    def _loop(self) -> None:
        while True:
            with self._cond:
                while self._pending is None and not self._stop:
                    self._cond.wait()
                if self._stop:
                    self._busy = False
                    return
                seq, item, deadline = self._pending
                self._pending = None
            try:
                value, failed = self._run_fn(item), False
            except Exception:  # noqa: BLE001 — isolated slot failures never crash the worker.
                value, failed = None, True
            finished = time.monotonic()
            wake = False
            with self._cond:
                self._busy = False
                in_time = deadline is None or finished <= deadline
                is_current = not self._stop and seq == self._active_seq and seq > self._min_accepted_seq and in_time
                if self._active_seq == seq:
                    self._active_seq = None
                if is_current and not failed:
                    self._latest, wake = (seq, value), True
                self._cond.notify_all()
            if wake and self._wake_cb is not None:
                try:
                    self._wake_cb()
                except Exception:
                    pass


@dataclass(frozen=True, slots=True)
class GpuProbeRequest:
    """Immutable request executed by ``GpuProbeSlot``."""

    runtime_id: RuntimeId
    reserved_gpu_ids: tuple[int, ...] = ()
    external_vram_policy: str = "prefer-clean"
    external_vram_threshold_mib: int = DEFAULT_EXTERNAL_VRAM_THRESHOLD_MIB
    env_override: str | None = None
    deadline_mono: float | None = None
    requested_mono: float = 0.0

    def __post_init__(self) -> None:
        if type(self.runtime_id) is not RuntimeId:
            raise ValidationError("invalid_runtime_id", "runtime_id must be RuntimeId.")
        object.__setattr__(self, "reserved_gpu_ids", canonical_gpu_ids(self.reserved_gpu_ids, allow_empty=True))
        _require_nonempty_str(self.external_vram_policy, "external_vram_policy")
        require_strict_int(self.external_vram_threshold_mib, "external_vram_threshold_mib", min_value=0)
        _require_opt_typed(self.env_override, str, "env_override")
        if self.deadline_mono is not None:
            object.__setattr__(self, "deadline_mono", _require_mono(self.deadline_mono, "deadline_mono"))
        object.__setattr__(self, "requested_mono", _require_mono(self.requested_mono, "requested_mono"))


@dataclass(frozen=True, slots=True)
class GpuProbeSnapshot:
    """Immutable GPU policy and external VRAM probe result."""

    status: GpuProbeStatus
    observed_mono: float
    observed_at: str | None
    visible_gpu_ids: tuple[int, ...]
    draining_gpu_ids: tuple[int, ...]
    external_busy_gpu_ids: tuple[int, ...]
    idle_excluded_gpu_ids: tuple[int, ...]
    external_vram_policy: str
    policy_revision: Revision | None
    gpu_context: GpuReservationContext | None = None
    gpu_view: GpuPolicyView | None = None
    external_vram: ExternalVramSnapshot | None = None
    reason: ReasonRef | None = None
    external_vram_threshold_mib: int = DEFAULT_EXTERNAL_VRAM_THRESHOLD_MIB

    def __post_init__(self) -> None:
        if self.status not in _GPU_PROBE_STATUSES:
            raise ValidationError("invalid_gpu_probe_status", f"Invalid status: {self.status!r}.")
        object.__setattr__(self, "observed_mono", _require_mono(self.observed_mono, "observed_mono"))
        _require_opt_typed(self.observed_at, str, "observed_at")
        for fname in ("visible_gpu_ids", "draining_gpu_ids", "external_busy_gpu_ids", "idle_excluded_gpu_ids"):
            object.__setattr__(self, fname, canonical_gpu_ids(getattr(self, fname), allow_empty=True))
        _require_nonempty_str(self.external_vram_policy, "external_vram_policy")
        require_strict_int(self.external_vram_threshold_mib, "external_vram_threshold_mib", min_value=0)
        for fname, typ in (
            ("policy_revision", Revision),
            ("gpu_context", GpuReservationContext),
            ("gpu_view", GpuPolicyView),
            ("external_vram", ExternalVramSnapshot),
            ("reason", ReasonRef),
        ):
            _require_opt_typed(getattr(self, fname), typ, fname)

    @property
    def is_unknown(self) -> bool:
        return self.status == "unknown"

    def is_fresh(self, *, now_mono: float, max_age_s: float) -> bool:
        """Return True iff this snapshot is still within ``max_age_s`` of ``now_mono``."""
        now, max_age = _require_mono(now_mono, "now_mono"), _require_mono(max_age_s, "max_age_s")
        return now - self.observed_mono <= max_age

    def expired(self, *, now_mono: float, max_age_s: float) -> GpuProbeSnapshot:
        """Return this snapshot if fresh (or already unknown), otherwise an ``unknown`` stale snapshot."""
        if self.is_unknown or self.is_fresh(now_mono=now_mono, max_age_s=max_age_s):
            return self
        return GpuProbeSnapshot.unknown(
            observed_mono=self.observed_mono,
            observed_at=self.observed_at,
            external_vram_policy=self.external_vram_policy,
            external_vram_threshold_mib=self.external_vram_threshold_mib,
            policy_revision=self.policy_revision,
            reason=ReasonRef(namespace="agent", code="gpu_probe_stale"),
        )

    @classmethod
    def unknown(
        cls,
        *,
        observed_mono: float = 0.0,
        observed_at: str | None = None,
        external_vram_policy: str = "prefer-clean",
        external_vram_threshold_mib: int = DEFAULT_EXTERNAL_VRAM_THRESHOLD_MIB,
        policy_revision: Revision | None = None,
        reason: ReasonRef | None = None,
    ) -> GpuProbeSnapshot:
        """Build a fail-closed unknown GPU probe snapshot."""
        return cls(
            "unknown",
            observed_mono,
            observed_at,
            (),
            (),
            (),
            (),
            external_vram_policy,
            policy_revision,
            reason=reason,
            external_vram_threshold_mib=external_vram_threshold_mib,
        )


class GpuProbeSlot:
    """Single-slot read-only GPU/NVML probe thread (``qexp-gpu-probe``)."""

    def __init__(
        self,
        gpu_policy_store: GpuPolicyStore | None = None,
        external_vram_observer: ExternalVramObserver | None = None,
        *,
        probe_fn: Callable[[GpuProbeRequest], GpuProbeSnapshot] | None = None,
        wake_callback: Callable[[], None] | None = None,
    ) -> None:
        if probe_fn is not None and not callable(probe_fn):
            raise ValidationError("invalid_probe_fn", "probe_fn must be callable or None.")
        self._gpu_policy_store = gpu_policy_store
        self._external_vram_observer = external_vram_observer
        self._probe_fn = probe_fn
        self._worker = _SingleSlotDaemon(GPU_PROBE_THREAD_NAME, self._execute, wake_callback)

    def is_busy(self) -> bool:
        return self._worker.is_busy()

    def submit(self, req: GpuProbeRequest) -> bool:
        """Submit a probe if idle; drops and returns ``False`` when busy or closed."""
        if type(req) is not GpuProbeRequest:
            raise ValidationError("invalid_gpu_probe_request", "Expected GpuProbeRequest.")
        return self._worker.submit(req)

    def trigger(self, req: GpuProbeRequest) -> bool:
        return self.submit(req)

    def drain_latest(self, *, now_mono: float, max_age_s: float) -> GpuProbeSnapshot | None:
        """Consume the latest completed snapshot, downgrading stale results to ``unknown``."""
        now, max_age = _require_mono(now_mono, "now_mono"), _require_mono(max_age_s, "max_age_s")
        item = self._worker.drain_latest()
        if item is None:
            return None
        snap: GpuProbeSnapshot = item[1]
        return snap.expired(now_mono=now, max_age_s=max_age)

    def close(self, *, timeout_s: float = 0.2) -> bool:
        return self._worker.close(timeout_s=timeout_s)

    def _unknown(
        self, req: GpuProbeRequest, code: str, *, mono: float | None = None, rev: Revision | None = None
    ) -> GpuProbeSnapshot:
        return GpuProbeSnapshot.unknown(
            observed_mono=time.monotonic() if mono is None else mono,
            observed_at=format_utc_seconds(datetime.now(timezone.utc)),
            external_vram_policy=req.external_vram_policy,
            external_vram_threshold_mib=req.external_vram_threshold_mib,
            policy_revision=rev,
            reason=ReasonRef(namespace="agent", code=code),
        )

    def _probe_store(self, req: GpuProbeRequest) -> GpuProbeSnapshot:
        assert self._gpu_policy_store is not None
        ctx, view = self._gpu_policy_store.discover_and_resolve(
            env_override=req.env_override, reserved_gpu_ids=req.reserved_gpu_ids
        )
        visible = view.visible_gpu_ids or ()
        obs = self._external_vram_observer
        ext = (
            obs.probe(visible, reserved_gpu_ids=req.reserved_gpu_ids, runtime_id=req.runtime_id)
            if obs is not None and view.visible_gpu_ids is not None
            else None
        )
        status: GpuProbeStatus = view.visible_status if view.visible_status in ("available", "empty") else "unknown"
        reason = ReasonRef("agent", view.visible_reason) if status == "unknown" and view.visible_reason else None
        return GpuProbeSnapshot(
            status=status,
            observed_mono=time.monotonic(),
            observed_at=format_utc_seconds(datetime.now(timezone.utc)),
            visible_gpu_ids=visible,
            draining_gpu_ids=view.draining_gpu_ids,
            external_busy_gpu_ids=_external_busy_gpus(ext, req.external_vram_threshold_mib),
            idle_excluded_gpu_ids=() if ext is None else ext.excluded_idle_gpu_ids,
            external_vram_policy=req.external_vram_policy,
            policy_revision=view.revision,
            gpu_context=ctx,
            gpu_view=view,
            external_vram=ext,
            reason=reason,
            external_vram_threshold_mib=req.external_vram_threshold_mib,
        )

    def _execute(self, req: GpuProbeRequest) -> GpuProbeSnapshot:
        try:
            if self._probe_fn is not None:
                snap = self._probe_fn(req)
                if type(snap) is not GpuProbeSnapshot:
                    raise ValidationError("invalid_gpu_probe_snapshot", "probe_fn must return GpuProbeSnapshot.")
            elif self._gpu_policy_store is None:
                return self._unknown(req, "gpu_probe_unavailable")
            else:
                snap = self._probe_store(req)
        except Exception as exc:  # noqa: BLE001 — probe failures always fail closed as unknown.
            return self._unknown(req, f"gpu_probe_{type(exc).__name__.lower()}")
        done = time.monotonic()
        if req.deadline_mono is not None and done > req.deadline_mono:
            return self._unknown(req, "gpu_probe_timeout", mono=done, rev=snap.policy_revision)
        return snap


@dataclass(frozen=True, slots=True)
class IdleReadSnapshot:
    """Frozen snapshot produced by the independent 50 ms ``IdleReadSlot``."""

    seq: int
    observed_mono: float
    config: IdleJobConfig | None = None
    lease_observation: PreemptibleLeaseObservation | None = None
    timed_out: bool = False
    error_reason: ReasonRef | None = None

    def __post_init__(self) -> None:
        require_strict_int(self.seq, "seq", min_value=0)
        object.__setattr__(self, "observed_mono", _require_mono(self.observed_mono, "observed_mono"))
        _require_opt_typed(self.config, IdleJobConfig, "config")
        _require_opt_typed(self.lease_observation, PreemptibleLeaseObservation, "lease_observation")
        require_strict_bool(self.timed_out, "timed_out")
        _require_opt_typed(self.error_reason, ReasonRef, "error_reason")

    @classmethod
    def unknown(
        cls, *, seq: int = 0, observed_mono: float = 0.0, timed_out: bool = False, error_reason: ReasonRef | None = None
    ) -> IdleReadSnapshot:
        return cls(seq=seq, observed_mono=observed_mono, timed_out=timed_out, error_reason=error_reason)


class IdleReadSlot:
    """Independent 50 ms single-slot read-only daemon thread (``qexp-idle-read``)."""

    def __init__(self, *, wake_callback: Callable[[], None] | None = None) -> None:
        self._worker = _SingleSlotDaemon(IDLE_READ_THREAD_NAME, lambda fn: fn(), wake_callback)

    def is_busy(self) -> bool:
        return self._worker.is_busy()

    def _deadline(self, deadline_mono: float | None, timeout_s: float) -> float:
        return (
            _require_mono(deadline_mono, "deadline_mono")
            if deadline_mono is not None
            else time.monotonic() + _require_mono(timeout_s, "timeout_s")
        )

    def submit(
        self, read_fn: Callable[[], _T], *, deadline_mono: float | None = None, timeout_s: float = 0.050
    ) -> bool:
        if not callable(read_fn):
            raise ValidationError("invalid_read_fn", "read_fn must be callable.")
        return self._worker.submit(read_fn, deadline_mono=self._deadline(deadline_mono, timeout_s))

    def read_before(
        self, read_fn: Callable[[], _T], *, deadline_mono: float | None = None, timeout_s: float = 0.050
    ) -> _T | None:
        if not callable(read_fn):
            raise ValidationError("invalid_read_fn", "read_fn must be callable.")
        ok, value = self._worker.call_before(read_fn, self._deadline(deadline_mono, timeout_s))
        return value if ok else None

    def drain_latest(self) -> tuple[int, Any] | None:
        return self._worker.drain_latest()

    def close(self, *, timeout_s: float = 0.2) -> bool:
        return self._worker.close(timeout_s=timeout_s)


__all__ = (
    "GPU_PROBE_THREAD_NAME",
    "IDLE_READ_DEFAULT_TIMEOUT_S",
    "IDLE_READ_THREAD_NAME",
    "GpuProbeRequest",
    "GpuProbeSlot",
    "GpuProbeSnapshot",
    "GpuProbeStatus",
    "IdleReadSlot",
    "IdleReadSnapshot",
)
