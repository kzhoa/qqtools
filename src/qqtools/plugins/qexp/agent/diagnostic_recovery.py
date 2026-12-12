"""Machine-local orchestration for advisory scheduler diagnostic recovery."""

from __future__ import annotations

import os
import stat
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Event
from typing import Any

from ..runtime.locks import exclusive
from ..runtime.store import atomic_replace, read_json_limited, require_json_size
from .context import MachineRuntime
from .helpers import _MAX_REPAIR_STATUS_BYTES, _REPAIR_IDENTITY_FILE, _status_file_witness
from .intake_evidence import (
    _COUNT_FIELDS,
    _MAX_REPORT_BYTES,
    _READ_ERRORS,
    _REASON_CODE,
    _RECOVERY_STATES,
    _REPORT_NAME,
    _ActiveIdentity,
    _is_count,
    _is_utc_timestamp,
    _machine_command,
    _pid_start_time_ticks,
    _read_bounded_json,
    _report,
    _report_is_valid,
    _scope,
    _verify_live_agent_status,
    diagnostics_repair_command,
    read_scheduler_recovery,
)
from .scheduler_diagnostics import SchedulerDiagnosticStore


def _verified_agent(runtime: MachineRuntime, runtime_id: str) -> _ActiveIdentity | None:
    try:
        if runtime.observe_instance_id() != runtime_id:
            return None
        status_path = runtime.paths["agent"] / "status.json"
        info = status_path.lstat()
        if not stat.S_ISREG(info.st_mode):
            return None
        if info.st_size > _MAX_REPAIR_STATUS_BYTES:
            record = _read_bounded_json(status_path.with_name(_REPAIR_IDENTITY_FILE))
            if record.get("status_witness") != _status_file_witness(status_path.lstat()):
                return None
        else:
            record = read_json_limited(status_path, max_bytes=_MAX_REPAIR_STATUS_BYTES, record_type="machine_agent")
        return _verify_live_agent_status(runtime.paths["pid"], record.get("machine_agent"), runtime_id)
    except _READ_ERRORS:
        return None


def _blocked(reason: str) -> dict[str, Any]:
    return {
        "state": "blocked",
        "reason": reason,
        **dict.fromkeys(_COUNT_FIELDS),
        "retired": 0,
        "pending_transition": False,
        "reconciled_pending": False,
        "backup_path": None,
        "backup_verified": False,
    }


def _repair_store(
    runtime: MachineRuntime,
    *,
    runtime_id: str,
    owner: Callable[[], str | None],
    apply: bool,
    automatic: bool = False,
    mutation_allowed: Callable[[], bool] | None = None,
    expected_revision: int | None = None,
) -> dict[str, Any]:
    try:
        return SchedulerDiagnosticStore(runtime).repair(
            runtime_id=runtime_id,
            owner=owner,
            apply=apply,
            automatic=automatic,
            mutation_allowed=mutation_allowed,
            expected_revision=expected_revision,
        )
    except PermissionError:
        return _blocked("permission_denied")
    except _READ_ERRORS:
        return _blocked("store_unavailable")


def repair_scheduler_diagnostics(
    runtime: MachineRuntime,
    *,
    apply: bool,
    expected_owner: tuple[str, str] | None = None,
    expected_revision: int | None = None,
) -> dict[str, Any]:
    """Inspect or repair the local scheduler diagnostic store under live ownership."""

    def repair() -> dict[str, Any]:
        try:
            runtime_id = runtime.observe_instance_id()
        except _READ_ERRORS:
            return _blocked("ownership_unverified")

        identity = _verified_agent(runtime, runtime_id)
        if expected_owner is not None and (identity is None or expected_owner != (runtime_id, identity[1])):
            return _blocked("ownership_unverified")

        def owner() -> str | None:
            if identity is None or _verified_agent(runtime, runtime_id) != identity:
                return None
            return identity[1]

        if not apply:
            result = _repair_store(runtime, runtime_id=runtime_id, owner=owner, apply=False)
            if result["state"] == "idle" and identity is None:
                result.update(state="blocked", reason="ownership_unverified")
            return result

        with exclusive(_report_lock_path(runtime), blocking=False) as acquired:
            if not acquired:
                return _blocked("lock_unavailable")
            result = _repair_store(
                runtime, runtime_id=runtime_id, owner=owner, apply=True, expected_revision=expected_revision
            )
            if result["reason"] == "repair_plan_changed":
                return result
            if owner() is None:
                if result["state"] == "idle":
                    result.update(state="blocked", reason="ownership_unverified")
                return result
            instance_id = identity[1]
            report = _advance_report(runtime, runtime_id=runtime_id, instance_id=instance_id, result=result)
            if not _write_report(runtime, report):
                result["progress_report_unavailable"] = True
            return result

    if apply:
        try:
            with runtime.agent_lifecycle_guard(blocking=False) as acquired:
                result = repair() if acquired else _blocked("lock_unavailable")
        except PermissionError:
            result = _blocked("permission_denied")
        except _READ_ERRORS:
            result = _blocked("store_unavailable")
    else:
        result = repair()

    remaining = ("deferred", "pending_transition") if apply else ("eligible", "deferred", "pending_transition")
    apply_needed: bool | None = any(result.get(key) for key in remaining)
    next_action = None
    if result["state"] == "blocked":
        if not apply_needed:
            apply_needed = None
        if not apply and result["reason"] == "ownership_unverified":
            next_action = _machine_command(runtime, ["agent", "status"])
        else:
            next_action = diagnostics_repair_command(runtime)
    elif apply_needed:
        next_action = diagnostics_repair_command(runtime, apply=not apply)
    return {
        **result,
        **_scope(runtime),
        "action": "diagnostics_repair",
        "apply_needed": apply_needed,
        "next_action": next_action,
    }


def _report_lock_path(runtime: MachineRuntime) -> Path:
    return runtime.paths["locks"] / "scheduler-recovery.lock"


def _utc_timestamp(now: datetime) -> str:
    return now.isoformat().replace("+00:00", "Z")


def _advance_report(
    runtime: MachineRuntime,
    *,
    runtime_id: str,
    instance_id: str,
    result: dict[str, Any],
    next_check_at: str | None = None,
    unpublished_retired: int = 0,
    unpublished_progress_at: str | None = None,
) -> dict[str, Any]:
    previous = read_scheduler_recovery(runtime, instance_id=instance_id)
    progress_at = unpublished_progress_at or previous["last_progress_at"]
    if result["retired"] or result.get("reconciled_pending"):
        progress_at = _utc_timestamp(datetime.now(timezone.utc))
    state = result["state"]
    if state == "idle" and progress_at is not None:
        state = "awaiting_observation"
    counts = {
        **result,
        **{key: previous[key] for key in _COUNT_FIELDS if result.get(key) is None},
    }
    return _report(
        runtime_id=runtime_id,
        instance_id=instance_id,
        state=state,
        result=counts,
        retired=previous["retired"] + unpublished_retired + result["retired"],
        last_progress_at=progress_at,
        next_check_at=next_check_at,
    )


def _write_report(runtime: MachineRuntime, report: dict[str, Any], *, stop_event: Event | None = None) -> bool:
    def require_running(_witness: os.stat_result) -> None:
        if stop_event is not None and stop_event.is_set():
            raise OSError("scheduler recovery stopped")

    try:
        require_json_size(report, max_bytes=_MAX_REPORT_BYTES, record_type="scheduler_recovery")
        return atomic_replace(runtime.paths["agent"] / _REPORT_NAME, report, before_replace=require_running) is not None
    except _READ_ERRORS:
        return False


def publish_scheduler_recovery_start_failure(runtime: MachineRuntime, *, runtime_id: str, instance_id: str) -> None:
    """Expose a maintenance startup failure where the normal diagnostic store need not be writable."""
    result = _blocked("maintenance_unavailable")
    _write_report(runtime, _report(runtime_id=runtime_id, instance_id=instance_id, state="blocked", result=result))


def maintain_scheduler_diagnostics(
    runtime: MachineRuntime,
    *,
    identity: _ActiveIdentity,
    runtime_id: str,
    stop_event: Event,
) -> None:
    """Drain bounded repair batches while this lifecycle instance owns the agent."""
    instance_id = identity[1]

    def owner() -> str | None:
        if stop_event.is_set():
            return None
        current_identity = _verified_agent(runtime, runtime_id)
        return instance_id if current_identity == identity and not stop_event.is_set() else None

    _maintain_recovery(runtime, instance_id, runtime_id, stop_event, owner)

    # The existing machine-local maintenance thread can now service immutable history.
    from .scheduler_history_compaction import compact

    store = SchedulerDiagnosticStore(runtime)
    while not stop_event.is_set():
        try:
            progressed = compact(store, lambda: owner() == instance_id)
        except _READ_ERRORS:
            progressed = False
        stop_event.wait(1.0 if progressed else 60.0)


def _maintain_recovery(
    runtime: MachineRuntime, instance_id: str, runtime_id: str, stop_event: Event, owner: Callable[[], str | None]
) -> None:
    blocked_delay = 1.0
    lock_misses = 0
    unpublished_retired = 0
    unpublished_progress_at = None
    while not stop_event.is_set():
        delay = 0.25
        try:
            with exclusive(_report_lock_path(runtime), blocking=False) as acquired:
                if acquired:
                    result = _repair_store(
                        runtime,
                        runtime_id=runtime_id,
                        owner=owner,
                        apply=True,
                        automatic=True,
                        mutation_allowed=lambda: not stop_event.is_set(),
                    )
                    if stop_event.is_set():
                        return
                    next_check_at = None
                    delay = 0.05
                    if result["state"] == "blocked" and result["reason"] == "lock_unavailable":
                        lock_misses += 1
                        delay = 0.25
                        if lock_misses < 5:
                            result["state"] = "pending"
                    else:
                        lock_misses = 0
                        if result["state"] == "blocked":
                            delay = blocked_delay
                            blocked_delay = min(30.0, blocked_delay * 2)
                        else:
                            blocked_delay = 1.0
                    if result["state"] == "blocked":
                        next_check_at = _utc_timestamp(datetime.now(timezone.utc) + timedelta(seconds=delay))
                    report = _advance_report(
                        runtime,
                        runtime_id=runtime_id,
                        instance_id=instance_id,
                        result=result,
                        next_check_at=next_check_at,
                        unpublished_retired=unpublished_retired,
                        unpublished_progress_at=unpublished_progress_at,
                    )
                    if report["state"] == "pending" and report["last_progress_at"] is not None:
                        report["state"] = "progressing"
                    if _write_report(runtime, report, stop_event=stop_event):
                        unpublished_progress_at = None
                        unpublished_retired = 0
                        if report["state"] == "awaiting_observation":
                            runtime.request_recovery_snapshots(report["last_progress_at"])
                            return
                        if report["state"] == "idle":
                            return
                    else:
                        unpublished_retired += result["retired"]
                        unpublished_progress_at = report["last_progress_at"]
                        delay = max(delay, 1.0)
        except _READ_ERRORS as exc:
            delay = blocked_delay
            blocked_delay = min(30.0, blocked_delay * 2)
            reason = "permission_denied" if isinstance(exc, PermissionError) else "store_unavailable"
            report = _advance_report(
                runtime,
                runtime_id=runtime_id,
                instance_id=instance_id,
                result=_blocked(reason),
                next_check_at=_utc_timestamp(datetime.now(timezone.utc) + timedelta(seconds=delay)),
                unpublished_retired=unpublished_retired,
                unpublished_progress_at=unpublished_progress_at,
            )
            if _write_report(runtime, report, stop_event=stop_event):
                unpublished_progress_at = None
                unpublished_retired = 0
        stop_event.wait(delay)
