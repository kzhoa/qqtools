"""Local Agent daemon activation, handover race coordination, and safe stop.

All lifecycle mutations go through ``machine.AgentLifecycleStore`` under
``locks/agent_lifecycle.lock`` (Rank 15). Process liveness and signaling use
``storage.os_env`` exact-identity probes and TOCTOU-verified ``pidfd`` calls.
"""

from __future__ import annotations

import inspect
import os
import secrets
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final, Literal

from ... import _pkg
from ...agent.telemetry import TelemetryReader, VerifiedProcessIdentity
from ...kernel import (
    BootId,
    FailClosedError,
    InstanceId,
    ReasonRef,
    RequestId,
    Revision,
    RuntimeId,
    ValidationError,
    format_utc_seconds,
    require_finite_float,
)
from ...machine import (
    AgentLifecycleStore,
    BusyLockYield,
    LifecycleHandoffRecord,
    LifecycleHandover,
    LifecycleOwner,
    MachineConfigStore,
    MachineError,
    MachineIdentity,
    MachinePaths,
    ProjectRegistry,
)
from ...storage import ExactProcessStatus, StorageError, os_env, probe_lock_held

ActivationOutcome = Literal["started", "already_running", "handed_over", "failed"]
StopAgentOutcome = Literal["stopped", "already_stopped", "timeout", "failed"]
_Liveness = Literal["alive", "dead", "unknown"]

_DEAD_STATES: Final[frozenset[str]] = frozenset(
    {"exited_absent", "exited_zombie", "exited_reused", "rebooted", "foreign_host", "foreign_namespace"}
)
_WAIT_SLICE_CAP_SECONDS: Final[float] = 0.05
_LIFECYCLE_ERRORS = (FailClosedError, MachineError, StorageError, OSError)


@dataclass(frozen=True, slots=True)
class ActivationResult:
    """Outcome returned by local Agent start, ensure-active, and restart helpers."""

    outcome: ActivationOutcome
    instance_id: str | None = None
    pid: int | None = None
    reason: ReasonRef | None = None
    detail: str = ""


@dataclass(frozen=True, slots=True)
class StopAgentResult:
    """Outcome returned by :func:`stop_local_agent`."""

    outcome: StopAgentOutcome
    pid: int | None = None
    reason: ReasonRef | None = None
    detail: str = ""


@dataclass(frozen=True, slots=True)
class _PhaseStep:
    action: Literal["done", "wait_exit", "wait_starting", "wait_handover", "spawn"]
    result: ActivationResult | None = None
    expected_owner: LifecycleOwner | None = None
    was_exiting_handover: bool = False


def _reason(code: str) -> ReasonRef:
    return ReasonRef("activation", code)


def _utc_now() -> str:
    return format_utc_seconds(datetime.now(timezone.utc))


def _failed(code: str, detail: str = "", *, instance_id: str | None = None, pid: int | None = None) -> ActivationResult:
    return ActivationResult(outcome="failed", instance_id=instance_id, pid=pid, reason=_reason(code), detail=detail)


def _running(owner: LifecycleOwner, *, detail: str = "") -> ActivationResult:
    return ActivationResult(
        outcome="already_running", instance_id=owner.instance_id.value, pid=owner.pid, detail=detail
    )


def _validate_positive(value: object, name: str) -> float:
    parsed = require_finite_float(value, name, min_value=0.0)
    if parsed <= 0.0:
        raise ValidationError(f"invalid_{name}", f"{name} must be > 0, got {parsed!r}.")
    return parsed


def _probe_liveness(pid: int, start_ticks: int, boot_id: BootId) -> tuple[_Liveness, ExactProcessStatus]:
    status = os_env.observe_exact_process(pid, start_ticks, expected_boot_id=boot_id.value)
    if status.state == "alive":
        return "alive", status
    if status.state in _DEAD_STATES:
        return "dead", status
    return "unknown", status


def _owner_liveness(owner: LifecycleOwner | None) -> tuple[_Liveness, ExactProcessStatus | None]:
    return ("dead", None) if owner is None else _probe_liveness(owner.pid, owner.start_ticks, owner.boot_id)


def _handover_liveness(handover: LifecycleHandover) -> _Liveness:
    return _probe_liveness(handover.activator_pid, handover.activator_start_ticks, handover.activator_boot_id)[0]


def _scheduler_lock_held(paths: MachinePaths) -> bool:
    return probe_lock_held(paths.scheduler_lock) == "held"


def _build_activator_handover(request_id: RequestId) -> LifecycleHandover:
    scope = os_env.current_process_scope()
    obs = os_env.observe_process_identity(os.getpid())
    if obs.state != "present" or obs.stat is None:
        raise RuntimeError(f"Unable to observe activator process identity: {obs.reason or obs.state}")
    uid = os.getuid() if hasattr(os, "getuid") else "local"
    return LifecycleHandover(
        activator_principal=f"cli:{uid}",
        activation_request_id=request_id,
        activator_boot_id=BootId(scope.boot_id),
        activator_pid=obs.stat.pid,
        activator_start_ticks=obs.stat.start_time_ticks,
        claimed_at=_utc_now(),
    )


def _to_stopped(current: LifecycleHandoffRecord, *, handover: LifecycleHandover | None) -> LifecycleHandoffRecord:
    return replace(
        current,
        state="STOPPED",
        exiting_from_wake_turn=None,
        owner=None,
        owner_exited=True,
        handover=handover,
        updated_at=_utc_now(),
        local_wake_turn=current.local_wake_turn + (1 if handover is not None else 0),
    )


def _default_spawn_agent(paths: MachinePaths, *, instance_id: InstanceId) -> subprocess.Popen[Any]:
    log_path = paths.root / "logs" / "agent.log"
    argv = [
        sys.executable,
        "-m",
        _pkg.module_path("entry.agent"),
        "--runtime-root",
        os.fspath(paths.root),
        "--instance-id",
        instance_id.value,
        "--log-path",
        os.fspath(log_path),
    ]
    return subprocess.Popen(
        argv,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
        start_new_session=True,
    )


def _extract_pid(handle: subprocess.Popen[Any] | int) -> int:
    pid = handle if type(handle) is int else getattr(handle, "pid", None)
    if type(pid) is not int or pid < 1:
        raise ValueError(f"spawn_agent must return a Popen or positive int PID, got {handle!r}.")
    return pid


def _call_injected_spawn(
    spawn_agent: Callable[..., subprocess.Popen[Any] | int],
    paths: MachinePaths,
    instance_id: InstanceId,
) -> subprocess.Popen[Any] | int:
    sig = inspect.signature(spawn_agent)
    params = list(sig.parameters.values())
    if "instance_id" in sig.parameters:
        param = sig.parameters["instance_id"]
        if param.kind is inspect.Parameter.POSITIONAL_ONLY:
            return spawn_agent(paths, instance_id)
        return spawn_agent(paths, instance_id=instance_id)
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
        return spawn_agent(paths, instance_id=instance_id)
    pos_count = sum(
        1 for p in params if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    )
    if any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params) or pos_count >= 2:
        return spawn_agent(paths, instance_id)
    return spawn_agent(paths)


def _telemetry_failure_detail(paths: MachinePaths, owner: LifecycleOwner) -> str:
    try:
        verified = VerifiedProcessIdentity(owner.boot_id, owner.pid, owner.start_ticks)
        snap = TelemetryReader(paths.root).read_snapshot(
            verified_process=verified, expected_instance_id=owner.instance_id
        )
    except Exception:
        return ""
    if snap.instance is None:
        return ""
    for key in ("primary_exception", "stop_reason"):
        value = snap.instance.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def _resolve_runtime_info(
    paths: MachinePaths, existing: LifecycleHandoffRecord | None
) -> tuple[RuntimeId | None, Revision]:
    identity = MachineIdentity(paths).load_readonly()
    reg_rev = ProjectRegistry(paths).load_snapshot().revision
    if identity is not None:
        return identity.runtime_id, reg_rev
    return (existing.runtime_id, existing.registry_revision) if existing is not None else (None, reg_rev)


def _sleep_slice(deadline: float, poll_interval_seconds: float) -> None:
    remaining = deadline - time.monotonic()
    if remaining > 0.0:
        time.sleep(min(poll_interval_seconds, _WAIT_SLICE_CAP_SECONDS, remaining))


def _clear_owned_handover(store: AgentLifecycleStore, request_id: RequestId) -> None:
    def _mut(cur: LifecycleHandoffRecord | None) -> LifecycleHandoffRecord | None:
        if cur is None or cur.handover is None or cur.handover.activation_request_id != request_id:
            return None
        return replace(cur, handover=None, updated_at=_utc_now())

    try:
        store.locked_update(_mut, blocking=True)
    except _LIFECYCLE_ERRORS:
        return


def _claim_or_inspect(
    store: AgentLifecycleStore,
    paths: MachinePaths,
    request_id: RequestId,
    runtime_id_hint: RuntimeId | None,
    registry_rev: Revision,
    my_handover: LifecycleHandover,
) -> _PhaseStep:
    box: list[_PhaseStep] = []

    def _mut(cur: LifecycleHandoffRecord | None) -> LifecycleHandoffRecord | None:
        if cur is None:
            if runtime_id_hint is None:
                box.append(
                    _PhaseStep("done", _failed("machine_not_initialized", f"Missing identity under {paths.root}."))
                )
                return None
            box.append(_PhaseStep("spawn"))
            return LifecycleHandoffRecord(
                schema_version=2,
                state="STOPPED",
                runtime_id=runtime_id_hint,
                startup_sequence=1,
                registry_revision=registry_rev,
                exiting_from_wake_turn=None,
                owner=None,
                owner_exited=True,
                handover=my_handover,
                updated_at=_utc_now(),
                local_wake_turn=1,
            )

        if cur.state == "ACTIVE":
            live, status = _owner_liveness(cur.owner)
            if live == "alive" and cur.owner is not None:
                box.append(_PhaseStep("done", _running(cur.owner)))
                return replace(cur, updated_at=_utc_now(), local_wake_turn=cur.local_wake_turn + 1)
            if live == "unknown" and cur.owner is not None:
                detail = str(status.reason if status and status.reason else "unknown")
                box.append(
                    _PhaseStep(
                        "done",
                        _failed(
                            "process_probe_unknown", detail, instance_id=cur.owner.instance_id.value, pid=cur.owner.pid
                        ),
                    )
                )
                return None
            action: Literal["spawn", "wait_exit"] = "wait_exit" if _scheduler_lock_held(paths) else "spawn"
            box.append(_PhaseStep(action, expected_owner=cur.owner))
            return _to_stopped(cur, handover=my_handover)

        if cur.state == "EXITING":
            if cur.handover is not None and cur.handover.activation_request_id != request_id:
                if _handover_liveness(cur.handover) != "dead":
                    box.append(_PhaseStep("wait_handover", expected_owner=cur.owner))
                    return None
            owner_live, _ = _owner_liveness(cur.owner)
            owner_done = cur.owner_exited or owner_live == "dead"
            action = "spawn" if (owner_done and not _scheduler_lock_held(paths)) else "wait_exit"
            box.append(_PhaseStep(action, expected_owner=cur.owner, was_exiting_handover=True))
            return replace(cur, handover=my_handover, updated_at=_utc_now(), local_wake_turn=cur.local_wake_turn + 1)

        if cur.state == "STARTING":
            live, status = _owner_liveness(cur.owner)
            if live == "alive" and cur.owner is not None:
                box.append(_PhaseStep("wait_starting", expected_owner=cur.owner))
                return None
            if live == "unknown" and cur.owner is not None:
                detail = str(status.reason if status and status.reason else "unknown")
                box.append(
                    _PhaseStep(
                        "done",
                        _failed(
                            "process_probe_unknown", detail, instance_id=cur.owner.instance_id.value, pid=cur.owner.pid
                        ),
                    )
                )
                return None
            action = "wait_exit" if _scheduler_lock_held(paths) else "spawn"
            box.append(_PhaseStep(action, expected_owner=cur.owner))
            return _to_stopped(cur, handover=my_handover)

        if cur.handover is not None and cur.handover.activation_request_id != request_id:
            if _handover_liveness(cur.handover) != "dead":
                box.append(_PhaseStep("wait_handover", expected_owner=cur.owner))
                return None
        action = "wait_exit" if _scheduler_lock_held(paths) else "spawn"
        box.append(_PhaseStep(action, expected_owner=cur.owner))
        return _to_stopped(cur, handover=my_handover)

    if isinstance(store.locked_update(_mut, blocking=True), BusyLockYield):
        return _PhaseStep("done", _failed("lifecycle_lock_busy", "agent_lifecycle.lock is busy."))
    return box[0]


def _wait_for_exiting_owner(
    store: AgentLifecycleStore, paths: MachinePaths, request_id: RequestId, deadline: float, poll: float
) -> Literal["ready", "recheck", "timeout"] | ActivationResult:
    while time.monotonic() < deadline:
        rec = store.read_lifecycle_readonly()
        if rec is None:
            return "recheck"
        if rec.state == "ACTIVE":
            return (
                _running(rec.owner)
                if (rec.owner is not None and _owner_liveness(rec.owner)[0] == "alive")
                else "recheck"
            )
        if rec.handover is None or rec.handover.activation_request_id != request_id:
            return "recheck"
        owner_done = rec.owner_exited or rec.owner is None or _owner_liveness(rec.owner)[0] == "dead"
        if owner_done and not _scheduler_lock_held(paths):
            return "ready"
        _sleep_slice(deadline, poll)
    _clear_owned_handover(store, request_id)
    return "timeout"


def _wait_for_active(
    store: AgentLifecycleStore,
    paths: MachinePaths,
    deadline: float,
    poll: float,
    *,
    expected_instance_id: InstanceId | None,
    success_outcome: ActivationOutcome,
    detail: str = "",
) -> ActivationResult | Literal["recheck"]:
    while time.monotonic() < deadline:
        rec = store.read_lifecycle_readonly()
        if rec is None:
            return "recheck"
        if rec.state == "ACTIVE" and rec.owner is not None:
            if _owner_liveness(rec.owner)[0] != "alive":
                return "recheck"
            if expected_instance_id is not None and rec.owner.instance_id != expected_instance_id:
                return _running(rec.owner, detail=detail)
            return ActivationResult(success_outcome, rec.owner.instance_id.value, rec.owner.pid, detail=detail)
        if rec.state == "STARTING" and rec.owner is not None and _owner_liveness(rec.owner)[0] == "dead":
            if expected_instance_id is not None and rec.owner.instance_id == expected_instance_id:
                extra = _telemetry_failure_detail(paths, rec.owner)
                return _failed(
                    "agent_exited_during_startup",
                    extra or f"Agent PID {rec.owner.pid} exited before becoming ACTIVE.",
                    instance_id=rec.owner.instance_id.value,
                    pid=rec.owner.pid,
                )
            return "recheck"
        if rec.state == "STOPPED":
            if expected_instance_id is not None:
                return _failed(
                    "agent_stopped_during_startup", "Agent returned to STOPPED.", instance_id=expected_instance_id.value
                )
            if rec.handover is None or _handover_liveness(rec.handover) == "dead":
                return "recheck"
        elif rec.state == "EXITING" and (rec.handover is None or _handover_liveness(rec.handover) == "dead"):
            return "recheck"
        _sleep_slice(deadline, poll)
    exp_str = None if expected_instance_id is None else expected_instance_id.value
    return _failed("startup_timeout", "Timed out waiting for local Agent to become ACTIVE.", instance_id=exp_str)


def _record_starting_owner(
    cur: LifecycleHandoffRecord, child_pid: int, new_id: InstanceId, registry_rev: Revision
) -> tuple[LifecycleHandoffRecord, ActivationResult | None]:
    obs = os_env.observe_process_identity(child_pid)
    if obs.state != "present" or obs.stat is None:
        detail = f"Spawned PID {child_pid} exited immediately ({obs.reason or obs.state})."
        return _to_stopped(cur, handover=None), _failed("spawn_failed", detail, instance_id=new_id.value, pid=child_pid)
    boot_id = BootId(os_env.current_process_scope().boot_id)
    owner = LifecycleOwner(new_id, boot_id, child_pid, obs.stat.start_time_ticks)
    nxt = replace(
        cur,
        state="STARTING",
        startup_sequence=cur.startup_sequence + 1,
        registry_revision=registry_rev,
        exiting_from_wake_turn=None,
        owner=owner,
        owner_exited=False,
        handover=None,
        updated_at=_utc_now(),
    )
    return nxt, None


def _spawn_locked(
    store: AgentLifecycleStore,
    paths: MachinePaths,
    request_id: RequestId,
    registry_rev: Revision,
    spawn_agent: Callable[[MachinePaths], subprocess.Popen[Any] | int] | None,
) -> tuple[Literal["proceed", "recheck", "done"], InstanceId | None, int | None, ActivationResult | None]:
    """Spawn default or injected agent under Rank 15 and publish ``STARTING(handover=None)`` atomically."""
    box: list[tuple[Literal["proceed", "recheck", "done"], InstanceId | None, int | None, ActivationResult | None]] = []

    def _mut(cur: LifecycleHandoffRecord | None) -> LifecycleHandoffRecord | None:
        if cur is None or cur.handover is None or cur.handover.activation_request_id != request_id:
            if cur is not None and cur.state == "ACTIVE" and cur.owner is not None:
                if _owner_liveness(cur.owner)[0] == "alive":
                    box.append(("done", cur.owner.instance_id, cur.owner.pid, _running(cur.owner)))
                    return replace(cur, updated_at=_utc_now(), local_wake_turn=cur.local_wake_turn + 1)
            box.append(("recheck", None, None, None))
            return None
        owner_blocked = cur.state == "EXITING" and not cur.owner_exited and _owner_liveness(cur.owner)[0] != "dead"
        if owner_blocked or _scheduler_lock_held(paths):
            box.append(("recheck", None, None, None))
            return None
        new_id = InstanceId(secrets.token_hex(16))
        if spawn_agent is None:
            try:
                MachineConfigStore(paths).load_readonly()
            except MachineError as exc:
                box.append(("done", None, None, _failed(exc.code, str(exc))))
                return _to_stopped(cur, handover=None)
        try:
            handle = (
                _default_spawn_agent(paths, instance_id=new_id)
                if spawn_agent is None
                else _call_injected_spawn(spawn_agent, paths, new_id)
            )
            child_pid = _extract_pid(handle)
        except Exception as exc:
            box.append(("done", None, None, _failed("spawn_failed", f"{type(exc).__name__}: {exc}")))
            return _to_stopped(cur, handover=None)
        nxt, err = _record_starting_owner(cur, child_pid, new_id, registry_rev)
        box.append(("done", new_id, child_pid, err) if err is not None else ("proceed", new_id, child_pid, None))
        return nxt

    if isinstance(store.locked_update(_mut, blocking=True), BusyLockYield):
        return ("done", None, None, _failed("lifecycle_lock_busy", "agent_lifecycle.lock is busy."))
    return box[0]


def _await_active_after_spawn(
    store: AgentLifecycleStore,
    paths: MachinePaths,
    deadline: float,
    poll: float,
    *,
    expected_instance_id: InstanceId | None,
    success_outcome: ActivationOutcome,
    spawned_pid: int | None,
) -> ActivationResult:
    while time.monotonic() < deadline:
        waited = _wait_for_active(
            store,
            paths,
            deadline,
            poll,
            expected_instance_id=expected_instance_id,
            success_outcome=success_outcome,
        )
        if waited != "recheck":
            if waited.outcome == "failed" and waited.pid is None and spawned_pid is not None:
                return replace(waited, pid=spawned_pid)
            return waited
        _sleep_slice(deadline, poll)
    exp_str = None if expected_instance_id is None else expected_instance_id.value
    return _failed(
        "startup_timeout", "Timed out waiting for spawned Agent to become ACTIVE.", instance_id=exp_str, pid=spawned_pid
    )


def ensure_local_agent_active(
    runtime_root: Path,
    *,
    timeout_seconds: float = 15.0,
    allow_volatile_for_test: bool = False,
    spawn_agent: Callable[[MachinePaths], subprocess.Popen[Any] | int] | None = None,
    poll_interval_seconds: float = 0.05,
) -> ActivationResult:
    """Ensure a local Agent daemon is active, safely coordinating ``EXITING`` handovers."""
    timeout = _validate_positive(timeout_seconds, "timeout_seconds")
    poll = _validate_positive(poll_interval_seconds, "poll_interval_seconds")
    deadline = time.monotonic() + timeout
    try:
        paths = MachinePaths.resolve(runtime_root, allow_volatile_for_test=allow_volatile_for_test)
        store = AgentLifecycleStore(paths)
        runtime_id_hint, registry_rev = _resolve_runtime_info(paths, store.read_lifecycle_readonly())
        request_id = RequestId(f"act-{secrets.token_hex(12)}")
        my_handover = _build_activator_handover(request_id)
    except (ValidationError, RuntimeError, *_LIFECYCLE_ERRORS) as exc:
        return _failed("activation_init_failed", str(exc))

    was_handover = False
    while time.monotonic() < deadline:
        try:
            step = _claim_or_inspect(store, paths, request_id, runtime_id_hint, registry_rev, my_handover)
        except _LIFECYCLE_ERRORS as exc:
            return _failed("lifecycle_error", str(exc))
        if step.action == "done" and step.result is not None:
            return step.result
        was_handover = was_handover or step.was_exiting_handover

        try:
            if step.action in ("wait_handover", "wait_starting"):
                is_ho = step.action == "wait_handover"
                exp_id = None if (is_ho or step.expected_owner is None) else step.expected_owner.instance_id
                tag = "attached_to_existing_handover" if is_ho else "awaited_starting_owner"
                waited = _wait_for_active(
                    store,
                    paths,
                    deadline,
                    poll,
                    expected_instance_id=exp_id,
                    success_outcome="already_running",
                    detail=tag,
                )
                if waited == "recheck":
                    continue
                return waited

            if step.action == "wait_exit":
                exit_state = _wait_for_exiting_owner(store, paths, request_id, deadline, poll)
                if isinstance(exit_state, ActivationResult):
                    return exit_state
                if exit_state == "recheck":
                    continue
                if exit_state == "timeout":
                    old_pid = None if step.expected_owner is None else step.expected_owner.pid
                    return _failed(
                        "exiting_owner_timeout", "Timed out waiting for EXITING owner / scheduler.lock.", pid=old_pid
                    )

            success_outcome: ActivationOutcome = "handed_over" if was_handover else "started"
            state, new_id, child_pid, immediate = _spawn_locked(store, paths, request_id, registry_rev, spawn_agent)
            if state == "recheck":
                continue
            if state == "done" and immediate is not None:
                return immediate
            return _await_active_after_spawn(
                store,
                paths,
                deadline,
                poll,
                expected_instance_id=new_id,
                success_outcome=success_outcome,
                spawned_pid=child_pid,
            )
        except _LIFECYCLE_ERRORS as exc:
            _clear_owned_handover(store, request_id)
            return _failed("lifecycle_error", str(exc))

    _clear_owned_handover(store, request_id)
    return _failed("activation_timeout", f"Timed out activating local Agent within {timeout}s.")


def start_local_agent(
    runtime_root: Path,
    *,
    timeout_seconds: float = 15.0,
    allow_volatile_for_test: bool = False,
    spawn_agent: Callable[[MachinePaths], subprocess.Popen[Any] | int] | None = None,
    poll_interval_seconds: float = 0.05,
) -> ActivationResult:
    """Start the local Agent daemon if not already running (idempotent with handover safety)."""
    return ensure_local_agent_active(
        runtime_root,
        timeout_seconds=timeout_seconds,
        allow_volatile_for_test=allow_volatile_for_test,
        spawn_agent=spawn_agent,
        poll_interval_seconds=poll_interval_seconds,
    )


def stop_local_agent(
    runtime_root: Path,
    *,
    timeout_seconds: float = 15.0,
    allow_volatile_for_test: bool = False,
    poll_interval_seconds: float = 0.05,
) -> StopAgentResult:
    """Stop a verified live local Agent owner via TOCTOU-safe ``pidfd`` ``SIGTERM``."""
    timeout = _validate_positive(timeout_seconds, "timeout_seconds")
    poll = _validate_positive(poll_interval_seconds, "poll_interval_seconds")
    deadline = time.monotonic() + timeout
    try:
        paths = MachinePaths.resolve(runtime_root, allow_volatile_for_test=allow_volatile_for_test)
        record = AgentLifecycleStore(paths).read_lifecycle_readonly()
    except (ValidationError, *_LIFECYCLE_ERRORS) as exc:
        return StopAgentResult("failed", reason=_reason("lifecycle_error"), detail=str(exc))

    if record is None or record.owner is None or record.owner_exited or record.state == "STOPPED":
        return StopAgentResult(
            "already_stopped", pid=None if record is None or record.owner is None else record.owner.pid
        )

    owner = record.owner
    live, status = _owner_liveness(owner)
    if live == "dead":
        code = "exited_absent" if status is None else status.state
        return StopAgentResult(
            "already_stopped", owner.pid, _reason(code), f"Owner PID {owner.pid} not alive ({code})."
        )
    if live == "unknown":
        detail = str(status.reason if status and status.reason else "unknown")
        return StopAgentResult("failed", owner.pid, _reason("process_probe_unknown"), detail)

    sig = os_env.signal_exact_process(
        owner.pid, owner.start_ticks, signal.SIGTERM, expected_boot_id=owner.boot_id.value
    )
    if sig == "absent_or_mismatch":
        return StopAgentResult("already_stopped", owner.pid, _reason("exited_before_signal"))
    if sig != "delivered":
        return StopAgentResult("failed", owner.pid, _reason("signal_failed"), f"signal_exact_process={sig!r}")

    while time.monotonic() < deadline:
        if _owner_liveness(owner)[0] == "dead":
            return StopAgentResult("stopped", owner.pid)
        _sleep_slice(deadline, poll)
    return StopAgentResult("timeout", owner.pid, _reason("stop_timeout"), f"PID {owner.pid} alive after {timeout}s.")


def restart_local_agent(
    runtime_root: Path,
    *,
    timeout_seconds: float = 15.0,
    allow_volatile_for_test: bool = False,
    spawn_agent: Callable[[MachinePaths], subprocess.Popen[Any] | int] | None = None,
    poll_interval_seconds: float = 0.05,
) -> ActivationResult:
    """Stop any live local Agent owner, then start a fresh instance within the remaining budget."""
    timeout = _validate_positive(timeout_seconds, "timeout_seconds")
    poll = _validate_positive(poll_interval_seconds, "poll_interval_seconds")
    deadline = time.monotonic() + timeout
    stopped = stop_local_agent(
        runtime_root,
        timeout_seconds=timeout,
        allow_volatile_for_test=allow_volatile_for_test,
        poll_interval_seconds=poll,
    )
    if stopped.outcome not in ("stopped", "already_stopped"):
        return ActivationResult(
            "failed", pid=stopped.pid, reason=stopped.reason or _reason("stop_failed"), detail=stopped.detail
        )
    remaining = deadline - time.monotonic()
    if remaining <= 0.0:
        return _failed("restart_timeout", "Timeout budget exhausted after stopping local Agent.", pid=stopped.pid)
    return start_local_agent(
        runtime_root,
        timeout_seconds=remaining,
        allow_volatile_for_test=allow_volatile_for_test,
        spawn_agent=spawn_agent,
        poll_interval_seconds=poll,
    )


__all__ = (
    "ActivationOutcome",
    "ActivationResult",
    "StopAgentOutcome",
    "StopAgentResult",
    "ensure_local_agent_active",
    "restart_local_agent",
    "start_local_agent",
    "stop_local_agent",
)
