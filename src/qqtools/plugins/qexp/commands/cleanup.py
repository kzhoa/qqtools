"""Cleanup command workflows for qexp."""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from contextlib import ExitStack, contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ..agent.context import cleanup_capture_roots
from ..config_types import RootConfig
from ..runtime.cleanup_maintenance import (
    _cleanup_known_attempt,
    _dependency_references,
    _finalize_cleanup_operation,
    _machine_project_id,
    _reservation_matches_task,
    drain_local_cleanup_handoff,
    reconcile_cleanup_acknowledgements_locked,
    resolve_cleanup_handoff_authority,
)
from ..runtime.cleanup_waivers import (
    WAIVED_REASON_UNREGISTERED_MACHINE,
    apply_unregistered_machine_waivers,
    can_apply_unregistered_waiver,
    preview_automatic_cleanup_waivers,
    resolve_automatic_cleanup_waivers,
    validate_unregistered_machine_waiver,
)
from ..runtime.dependency_projection import ProjectionUnavailable, mark_degraded, projected_dependents
from ..runtime.group_namespace import read_group
from ..runtime.locks import dependency_lock, group_lock, schema_writer_lock, sorted_group_locks, task_lock, task_locks
from ..runtime.maintenance_hooks import maintenance_hooks
from ..runtime.operation_store import (
    active_operation_path,
    iter_active_operation_paths,
    locate_operation_path,
    write_active_operation,
)
from ..runtime.paths import local_paths, shared_paths, task_path
from ..runtime.placement import base_placement
from ..runtime.progress import cleanup_local_progress
from ..runtime.progress_cleanup_v3 import cleanup_local_progress_v3
from ..runtime.progress_v2 import cleanup_local_progress_v2
from ..runtime.records import RECORD_SCHEMA_VERSION, AttemptRecord, TaskRecord, new_id, utc_now
from ..runtime.responsibility_capture import CaptureBusy, capture_cleanup_guard, cleanup_runtime_guard
from ..runtime.responsibility_store import Conflict
from ..runtime.store import atomic_replace, iter_json, persisted_json_bytes, read_json
from ..runtime.tasks import load_task, save_task


def _clean_blockers(cfg: RootConfig, task: TaskRecord, *, reservation_runtime_root: Path | None = None) -> list[str]:
    reservation_runtime_root = reservation_runtime_root or cfg.runtime_root
    machine_project_id = _machine_project_id(cfg, reservation_runtime_root)
    blockers: list[str] = []
    if task.state["projection"] not in {"succeeded", "failed", "cancelled"}:
        blockers.append(f"task_state:{task.state['projection']}")
    if task.claim_control.get("active_claim"):
        blockers.append("active_claim")
    paths = shared_paths(cfg.shared_root)
    control_paths = {path.stem: path for path in iter_json(paths["group_control"])}
    control_paths.update((path.stem, path) for path in iter_json(paths["group_control_active"]))
    for operation_id in sorted(control_paths):
        try:
            operation = read_json(control_paths[operation_id])
        except FileNotFoundError:
            # A control operation for another Group can be archived after enumeration.
            operation = read_json(locate_operation_path(cfg, "group_control", operation_id))
        control = operation.get("group_control", {})
        if control.get("group_name") != task.group_name:
            continue
        if control.get("operation_type") == "cancel" and task.group_name:
            try:
                barriers = read_group(cfg.shared_root, task.group_name)["group"].get("cancellation_barriers", [])
            except FileNotFoundError:
                barriers = []
            if not any(item.get("operation_id") == control.get("operation_id") for item in barriers):
                blockers.append(f"group_control_barrier_missing:{control.get('operation_id')}")
                continue
            # Cleanup retains the Task outcome while the Group publishes its receipt.
            if task.state["projection"] == "cancelled":
                continue
        if control.get("state") == "completed":
            continue
        high_watermark = control.get("membership_high_watermark")
        if high_watermark is not None and (task.group_membership_sequence or 0) <= high_watermark:
            blockers.append(f"group_control:{control.get('operation_id')}")
    for manifest_path in iter_json(cfg.runtime_root / "processes"):
        process = read_json(manifest_path).get("process", {})
        if process.get("task_id") != task.task_id:
            continue
        if process.get("observed_state") not in {"exited", "missing", "quarantined"}:
            blockers.append(f"local_process:{process.get('attempt_id')}")
    for state in ("active", "provisional", "cpu_active", "cpu_provisional"):
        for reservation_path in iter_json(local_paths(reservation_runtime_root)[state]):
            reservation = read_json(reservation_path).get("reservation", {})
            if _reservation_matches_task(reservation, task.task_id, machine_project_id):
                blockers.append(f"local_{state}_reservation:{reservation.get('reservation_id')}")
    return blockers


def _cleanup_required_machines(cfg: RootConfig, task: TaskRecord) -> list[str]:
    machines = {cfg.machine_name, *base_placement(task).machines}
    attempts_dir = shared_paths(cfg.shared_root)["attempts"] / task.task_id
    for path in iter_json(attempts_dir):
        attempt = AttemptRecord.from_dict_for_task(read_json(path), task=task)
        machines.add(attempt.machine_name)
    return sorted(machine for machine in machines if machine)


@contextmanager
def _cleanup_start_locks(cfg: RootConfig, task: TaskRecord):
    """Acquire the dependency fence and the applicable complete lock set."""
    with schema_writer_lock(cfg, require_narrow=True):
        with dependency_lock(cfg.shared_root):
            try:
                dependents = projected_dependents(cfg, task.task_id)
            except ProjectionUnavailable as exc:
                try:
                    mark_degraded(cfg, f"cleanup projection validation failed: {exc}")
                except (OSError, ProjectionUnavailable, TypeError, ValueError):
                    pass
                raise
            groups = {task.group_name} if task.group_name else set()
            task_ids = {task.task_id}
            for dependent_id in dependents:
                dependent = load_task(cfg, dependent_id)
                task_ids.add(dependent.task_id)
                if dependent.group_name:
                    groups.add(dependent.group_name)
            with sorted_group_locks(cfg.shared_root, groups):
                with task_locks(cfg.shared_root, sorted(task_ids)):
                    yield


def _extract_waived_machines(acknowledgements: Mapping[str, Any]) -> dict[str, str]:
    waived: dict[str, str] = {}
    for machine, entry in sorted(acknowledgements.items()):
        if isinstance(entry, Mapping) and entry.get("waived") is True:
            reason = entry.get("waived_reason")
            waived[str(machine)] = str(reason) if isinstance(reason, str) and reason else "waived"
    return waived


def _start_cleanup_operation(
    cfg: RootConfig,
    task: TaskRecord,
    *,
    waived_unregistered_machines: Iterable[str] = (),
) -> dict[str, Any]:
    from ..events import write_event

    references = _dependency_references(cfg, task)
    if references:
        raise ValueError(f"Task {task.task_id!r} cannot be cleaned while referenced by: {', '.join(references)}")
    operation_path = locate_operation_path(cfg, "cleanup", task.task_id)
    if operation_path.exists():
        operation = read_json(operation_path)
        cleanup = operation.get("cleanup", {})
        if cleanup.get("state") != "completed":
            if task.group_name:
                from ..runtime.group_discovery.discovery import publish_group_locator_for_transition

                # refresh maintenance discovery before
                # repairing Task cleanup ownership from an existing operation.
                publish_group_locator_for_transition(cfg, task.group_name, "maintenance", "metadata_cleanup")
            reconcile_cleanup_acknowledgements_locked(
                cfg,
                operation_path,
                operation,
                waived_unregistered_machines=waived_unregistered_machines,
                task=task,
                write_operation=atomic_replace,
            )
        return operation
    now = utc_now()
    required = _cleanup_required_machines(cfg, task)
    acknowledgements: dict[str, Any] = {}
    resolve_automatic_cleanup_waivers(cfg, required, acknowledgements, now=now)
    apply_unregistered_machine_waivers(cfg, required, acknowledgements, waived_unregistered_machines, now=now)
    pending = sorted(set(required) - set(acknowledgements))
    operation = {
        "meta": {
            "schema_version": RECORD_SCHEMA_VERSION,
            "revision": 1,
            "created_at": now,
            "updated_at": now,
            "updated_by": {"actor_type": "cli", "machine_name": cfg.machine_name, "process_id": str(os.getpid())},
        },
        "cleanup": {
            "operation_id": new_id(),
            "task_id": task.task_id,
            "state": "preparing",
            "group_name": task.group_name,
            "submission_operation_id": task.submission_operation_id,
            "terminal_state": task.state["projection"],
            "created_at": now,
            "required_machines": required,
            "acknowledgements": acknowledgements,
            "pending_machines": pending,
            "completed_at": None,
        },
    }
    if len(persisted_json_bytes(operation)) > 1_048_576:
        raise Conflict("cleanup_operation_oversized")
    operation_path = active_operation_path(cfg, "cleanup", task.task_id)
    if task.group_name:
        from ..runtime.group_discovery.discovery import publish_group_locator_for_transition

        # the maintenance locator precedes cleanup's first
        # durable operation or Task-side ownership effect.
        publish_group_locator_for_transition(cfg, task.group_name, "maintenance", "metadata_cleanup")
    from ..runtime.group_activity import record_group_task_activity

    with record_group_task_activity(cfg, task, cleanup_id=operation["cleanup"]["operation_id"], cleanup_start=True):
        write_active_operation(cfg, "cleanup", task.task_id, operation)
        task.control["cleanup_operation_id"] = operation["cleanup"]["operation_id"]
        task.control["cleanup_state"] = "preparing"
        task.meta["revision"] += 1
        task.meta["updated_at"] = now
        save_task(cfg, task)
    write_event(
        cfg,
        "task_cleanup_started",
        task_id=task.task_id,
        details={
            "operation_id": operation["cleanup"]["operation_id"],
            "group_name": task.group_name,
            "submission_operation_id": task.submission_operation_id,
            "terminal_state": task.state["projection"],
        },
    )
    return operation


def _cleanup_local_resources(
    cfg: RootConfig, cleanup: dict, *, reservation_runtime_root: Path | None = None
) -> tuple[list[str], list[str]]:
    with capture_cleanup_guard(cfg.runtime_root) as can_cleanup:
        if not can_cleanup:
            return [], ["writer_capture_pending"]
        return _cleanup_local_resources_guarded(cfg, cleanup, reservation_runtime_root=reservation_runtime_root)


def _cleanup_local_resources_guarded(
    cfg: RootConfig, cleanup: dict, *, reservation_runtime_root: Path | None = None
) -> tuple[list[str], list[str]]:
    from ..agent.context import resolve_execution_context
    from ..runtime.resources.reservations import release
    from ..runtime.responsibility_task_cleanup import cleanup_unmatched_task_evidence

    task_id = cleanup["task_id"]
    reservation_runtime_root = reservation_runtime_root or resolve_execution_context(cfg).reservation_root
    machine_project_id = _machine_project_id(cfg, reservation_runtime_root)
    removed: list[str] = []
    blockers: list[str] = []
    attempt_ids: set[str] = set()
    known_attempts: dict[str, AttemptRecord] = {}
    t_path = task_path(cfg.shared_root, task_id)
    owner_task = TaskRecord.from_dict(read_json(t_path)) if t_path.exists() else None
    for path in iter_json(shared_paths(cfg.shared_root)["attempts"] / task_id):
        attempt = AttemptRecord.from_dict_for_task(read_json(path), task=owner_task)
        if attempt.task_id != task_id:
            raise ValueError(f"Attempt {attempt.attempt_id!r} belongs to another Task")
        attempt_ids.add(attempt.attempt_id)
        known_attempts[attempt.attempt_id] = attempt
        if attempt.machine_name == cfg.machine_name:
            deleted, pending = _cleanup_known_attempt(cfg, attempt)
            removed.extend(deleted)
            blockers.extend(pending)
    if blockers:
        return removed, blockers
    deleted, pending, unmatched_ids = cleanup_unmatched_task_evidence(cfg, cleanup, known_attempts)
    removed.extend(deleted)
    blockers.extend(pending)
    attempt_ids.update(unmatched_ids)
    if blockers:
        return removed, blockers
    paths = local_paths(reservation_runtime_root)
    for state in ("active", "provisional", "cpu_active", "cpu_provisional"):
        for reservation_path in list(iter_json(paths[state])):
            reservation = read_json(reservation_path).get("reservation", {})
            if not _reservation_matches_task(reservation, task_id, machine_project_id):
                continue
            release(reservation_runtime_root, reservation["reservation_id"], "task_cleanup")
            removed.append(str(reservation_path))
    for log_path in sorted((cfg.runtime_root / "logs").glob(f"{task_id}-*.log")):
        log_path.unlink(missing_ok=True)
        removed.append(str(log_path))
    removed.extend(cleanup_local_progress_v3(cfg, task_id, attempt_ids))
    removed.extend(cleanup_local_progress_v2(cfg, task_id, attempt_ids))
    removed.extend(cleanup_local_progress(cfg, task_id, attempt_ids))
    return removed, []


def _finalize_cleanup_if_ready(cfg: RootConfig, operation_path: Path) -> list[str]:
    operation = read_json(operation_path)
    cleanup = operation.get("cleanup", {})
    task_id = cleanup.get("task_id")
    if not task_id:
        return []

    def finalize_under_task_lock() -> list[str]:
        operation = read_json(operation_path)
        cleanup = operation["cleanup"]
        if cleanup.get("state") not in {"preparing", "waiting_ack"}:
            return []
        rec = reconcile_cleanup_acknowledgements_locked(
            cfg, operation_path, operation, sync_task=False, write_operation=atomic_replace
        )
        if rec["pending_machines"]:
            return []
        return _finalize_cleanup_operation(cfg, operation)

    try:
        task = load_task(cfg, task_id)
        with _cleanup_start_locks(cfg, task):
            return finalize_under_task_lock()
    except FileNotFoundError:
        group_name = cleanup.get("group_name")
        with schema_writer_lock(cfg, require_narrow=True):
            with dependency_lock(cfg.shared_root):
                try:
                    mark_degraded(cfg, "cleanup target Task missing during finalization")
                except (OSError, ProjectionUnavailable, TypeError, ValueError):
                    pass
                groups = [group_name] if group_name else []
                with sorted_group_locks(cfg.shared_root, groups):
                    with task_locks(cfg.shared_root, [task_id]):
                        return finalize_under_task_lock()
    except ProjectionUnavailable:
        return []


def _validate_waived_unregistered_machines(
    cfg: RootConfig,
    machines: Iterable[str],
    *,
    param_name: str,
) -> list[str]:
    if isinstance(machines, (str, bytes)):
        raise ValueError(f"{param_name} must be a sequence of machine names.")
    seen_waivers: set[str] = set()
    for raw_machine in machines:
        if isinstance(raw_machine, str) and raw_machine.strip() in seen_waivers:
            continue
        canonical = validate_unregistered_machine_waiver(cfg, raw_machine)
        seen_waivers.add(canonical)
    return sorted(seen_waivers)


def reconcile_cleanup_operations(
    cfg: RootConfig,
    *,
    reservation_runtime_root: Path | None = None,
    limit: int = 64,
    cursor: dict[str, Any] | None = None,
    waived_unregistered_machines: Iterable[str] = (),
    waiver_task_ids: set[str] | frozenset[str] | None = None,
) -> list[dict[str, Any]]:
    """Clean machine-local resources and finalize fully acknowledged cleanup operations."""
    if type(limit) is not int or limit <= 0:
        raise ValueError("limit must be a positive integer.")
    validated_waivers = _validate_waived_unregistered_machines(
        cfg,
        waived_unregistered_machines,
        param_name="waived_unregistered_machines",
    )
    return _reconcile_cleanup_operations_guarded(
        cfg,
        reservation_runtime_root=reservation_runtime_root,
        limit=limit,
        cursor=cursor,
        waived_unregistered_machines=validated_waivers,
        waiver_task_ids=waiver_task_ids,
    )


_MAX_SYNC_HANDOFF_SLICES = 256


def _cursor_result(
    op_id: str | None,
    task_id: str | None,
    cleanup: dict[str, Any] | None,
    removed: list[str],
    blockers: list[str],
) -> dict[str, Any]:
    return {
        "operation_id": op_id,
        "task_id": task_id,
        "state": cleanup.get("state", "completed") if cleanup else "waiting_ack",
        "pending_machines": cleanup.get("pending_machines", []) if cleanup else [],
        "waived_machines": _extract_waived_machines(cleanup.get("acknowledgements", {})) if cleanup else {},
        "removed": removed,
        "blockers": blockers,
    }


def _drain_local_handoff_sync(
    cfg: RootConfig,
    operation_id: str,
    *,
    cleanup: dict[str, Any] | None = None,
    reservation_runtime_root: Path | None = None,
) -> tuple[list[str], list[str]]:
    removed: list[str] = []
    for _ in range(_MAX_SYNC_HANDOFF_SLICES):
        handoff = drain_local_cleanup_handoff(
            cfg,
            operation_id,
            cleanup=cleanup,
            reservation_runtime_root=reservation_runtime_root,
            unlink_cursor=True,
        )
        removed.extend(handoff.get("removed", []))
        state = handoff.get("state")
        if state == "completed":
            return removed, []
        if state != "in_progress":
            return removed, [str(handoff.get("reason") or "local_cleanup_handoff_pending")]
    return removed, ["local_cleanup_handoff_pending"]


def _reconcile_cleanup_operations_guarded(
    cfg: RootConfig,
    *,
    reservation_runtime_root: Path | None = None,
    limit: int = 64,
    cursor: dict[str, Any] | None = None,
    waived_unregistered_machines: Iterable[str] = (),
    waiver_task_ids: set[str] | frozenset[str] | None = None,
) -> list[dict[str, Any]]:
    # Validate managed binding / capture roots before guarding the local runtime
    # partition so removed bindings still fail closed instead of looking busy.
    capture_roots = cleanup_capture_roots(cfg, reservation_runtime_root)
    runtime_root = Path(cfg.runtime_root)
    if not runtime_root.parent.is_dir():
        return [_cursor_result(None, None, None, [], ["writer_capture_pending"])]
    try:
        with cleanup_runtime_guard(runtime_root):
            if not runtime_root.is_dir():
                return [_cursor_result(None, None, None, [], ["writer_capture_pending"])]
            with maintenance_hooks(capture_roots_resolver=cleanup_capture_roots):
                return _reconcile_cleanup_operations(
                    cfg,
                    capture_roots,
                    reservation_runtime_root=reservation_runtime_root,
                    limit=limit,
                    cursor=cursor,
                    waived_unregistered_machines=waived_unregistered_machines,
                    waiver_task_ids=waiver_task_ids,
                )
    except CaptureBusy:
        return [_cursor_result(None, None, None, [], ["writer_capture_pending"])]


def _reconcile_cleanup_operations(
    cfg: RootConfig,
    capture_roots: list[Path],
    *,
    reservation_runtime_root: Path | None,
    limit: int,
    cursor: dict[str, Any] | None = None,
    waived_unregistered_machines: Iterable[str] = (),
    waiver_task_ids: set[str] | frozenset[str] | None = None,
) -> list[dict[str, Any]]:
    if isinstance(waived_unregistered_machines, (str, bytes)):
        raise ValueError("waived_unregistered_machines must be a sequence of machine names.")
    waived_unregistered = tuple(waived_unregistered_machines)
    results: list[dict[str, Any]] = []
    operation_paths = list(iter_active_operation_paths(cfg, "cleanup", limit=limit, cursor=cursor))
    for operation_path in operation_paths:
        operation = read_json(operation_path)
        cleanup = operation.get("cleanup", {})
        if cleanup.get("state") not in {"preparing", "waiting_ack"}:
            continue
        task_id = cleanup.get("task_id")
        if not task_id:
            continue
        result = {
            "operation_id": cleanup.get("operation_id"),
            "task_id": task_id,
            "state": cleanup.get("state", "waiting_ack"),
            "pending_machines": cleanup.get("pending_machines", []),
            "waived_machines": _extract_waived_machines(cleanup.get("acknowledgements", {})),
            "removed": [],
            "blockers": [],
        }
        with capture_cleanup_guard(*capture_roots) as can_cleanup:
            with schema_writer_lock(cfg, blocking=False, require_narrow=True) as has_schema_lock:
                if not has_schema_lock:
                    result["blockers"] = ["schema_lock_busy"]
                    results.append(result)
                    continue
                task_file = task_path(cfg.shared_root, task_id)
                task = load_task(cfg, task_id) if task_file.exists() else None
                with ExitStack() as stack:
                    if task and task.group_name:
                        has_group_lock = stack.enter_context(
                            group_lock(cfg.shared_root, task.group_name, blocking=False)
                        )
                        if not has_group_lock:
                            result["blockers"] = ["group_lock_busy"]
                            results.append(result)
                            continue
                    has_task_lock = stack.enter_context(task_lock(cfg.shared_root, task_id, blocking=False))
                    if not has_task_lock:
                        result["blockers"] = ["task_lock_busy"]
                        results.append(result)
                        continue
                    operation = read_json(operation_path)
                    cleanup = operation["cleanup"]
                    if cleanup.get("state") not in {"preparing", "waiting_ack"}:
                        continue
                    required = set(cleanup.get("required_machines", []))
                    acknowledgements = cleanup.setdefault("acknowledgements", {})
                    removed: list[str] = []
                    blockers: list[str] = [] if can_cleanup else ["writer_capture_pending"]
                    needs_local_ack = (
                        can_cleanup and cfg.machine_name in required and cfg.machine_name not in acknowledgements
                    )
                    if needs_local_ack:
                        removed, blockers = _cleanup_local_resources(
                            cfg, cleanup, reservation_runtime_root=reservation_runtime_root
                        )
                    if can_cleanup and not blockers:
                        handoff_removed, handoff_blockers = _drain_local_handoff_sync(
                            cfg,
                            cleanup["operation_id"],
                            cleanup=cleanup,
                            reservation_runtime_root=reservation_runtime_root,
                        )
                        removed.extend(handoff_removed)
                        blockers.extend(handoff_blockers)
                    now = utc_now()
                    local_ack = (
                        (cfg.machine_name, {"acknowledged_at": now, "removed": removed})
                        if needs_local_ack and not blockers
                        else None
                    )
                    waivers = (
                        waived_unregistered
                        if waived_unregistered and (waiver_task_ids is None or task_id in waiver_task_ids)
                        else None
                    )
                    rec = reconcile_cleanup_acknowledgements_locked(
                        cfg,
                        operation_path,
                        operation,
                        waived_unregistered_machines=waivers,
                        now=now,
                        local_ack=local_ack,
                        target_state="waiting_ack",
                        write_operation=atomic_replace,
                    )
                    result = {
                        "operation_id": cleanup["operation_id"],
                        "task_id": task_id,
                        "state": cleanup["state"],
                        "pending_machines": rec["pending_machines"],
                        "waived_machines": _extract_waived_machines(acknowledgements),
                        "removed": removed,
                        "blockers": blockers,
                    }
            if can_cleanup and not result["pending_machines"]:
                result["removed"].extend(_finalize_cleanup_if_ready(cfg, operation_path))
                finalized_path = locate_operation_path(cfg, "cleanup", task_id)
                finalized = read_json(finalized_path).get("cleanup", {})
                result["state"] = finalized.get("state", result["state"])
                result["pending_machines"] = finalized.get("pending_machines", [])
                if isinstance(finalized_acks := finalized.get("acknowledgements"), Mapping):
                    result["waived_machines"] = _extract_waived_machines(finalized_acks)
            results.append(result)
    results.extend(_drain_archived_local_cleanup_cursors(cfg, reservation_runtime_root=reservation_runtime_root))
    return results


def _drain_archived_local_cleanup_cursors(
    cfg: RootConfig,
    *,
    task_id: str | None = None,
    reservation_runtime_root: Path | None = None,
) -> list[dict[str, Any]]:
    cursor_dir = cfg.runtime_root / "maintenance-cursors"
    if not cursor_dir.is_dir():
        return []
    results: list[dict[str, Any]] = []
    for cursor_path in sorted(cursor_dir.glob("cleanup-local-*.json")):
        op_id = cursor_path.stem.removeprefix("cleanup-local-")
        try:
            raw = read_json(cursor_path)
        except FileNotFoundError:
            continue
        except (ValueError, TypeError, OSError):
            raw = None
        archived_cleanup, err, is_live = resolve_cleanup_handoff_authority(
            cfg, op_id, raw if isinstance(raw, dict) else None, reservation_runtime_root=reservation_runtime_root
        )
        resolved_tid = archived_cleanup.get("task_id") if isinstance(archived_cleanup, dict) else None
        if (task_id is not None and resolved_tid != task_id) or is_live:
            continue
        if err is not None and raw is not None:
            results.append(_cursor_result(op_id, resolved_tid or task_id, archived_cleanup, [], [err]))
            continue
        removed, blockers = _drain_local_handoff_sync(
            cfg, op_id, cleanup=archived_cleanup, reservation_runtime_root=reservation_runtime_root
        )
        if removed or blockers or (task_id is not None and archived_cleanup is not None):
            results.append(_cursor_result(op_id, resolved_tid or task_id, archived_cleanup, removed, blockers))
    return results


def clean(
    cfg: RootConfig,
    *,
    task_id: str | None = None,
    group: str | None = None,
    older_than_days: float = 30,
    limit: int = 100,
    dry_run: bool = False,
    max_work_items: int = 64,
    waive_unregistered_machines: Iterable[str] = (),
    reservation_runtime_root: Path | None = None,
) -> dict[str, Any]:
    """Remove terminal Task truth exactly or under a bounded retention policy."""
    if reservation_runtime_root is None:
        from ..agent.context import resolve_execution_context

        context = resolve_execution_context(cfg)
        cfg = context.local_cfg
        reservation_runtime_root = context.reservation_root
    if task_id and group:
        raise ValueError("task_id and group cannot be used together.")
    if older_than_days < 0:
        raise ValueError("older_than_days must be non-negative.")
    if limit <= 0:
        raise ValueError("limit must be positive.")
    if type(max_work_items) is not int or not 1 <= max_work_items <= 64:
        raise ValueError("max_work_items must be between 1 and 64.")
    validated_unregistered_waivers = _validate_waived_unregistered_machines(
        cfg,
        waive_unregistered_machines,
        param_name="waive_unregistered_machines",
    )
    if task_id:
        try:
            candidates = [load_task(cfg, task_id)]
        except FileNotFoundError:
            op_path = locate_operation_path(cfg, "cleanup", task_id)
            if not op_path.exists():
                raise
            op_cleanup = read_json(op_path).get("cleanup", {})
            if op_cleanup.get("state") != "completed":
                raise
            drained: list[dict[str, Any]] = []
            if not dry_run:
                cleanup_capture_roots(cfg, reservation_runtime_root)
                runtime_root = Path(cfg.runtime_root)
                busy = [
                    _cursor_result(op_cleanup.get("operation_id"), task_id, op_cleanup, [], ["writer_capture_pending"])
                ]
                if not runtime_root.parent.is_dir():
                    drained = busy
                else:
                    try:
                        with cleanup_runtime_guard(runtime_root):
                            with maintenance_hooks(capture_roots_resolver=cleanup_capture_roots):
                                drained = (
                                    busy
                                    if not runtime_root.is_dir()
                                    else _drain_archived_local_cleanup_cursors(
                                        cfg, task_id=task_id, reservation_runtime_root=reservation_runtime_root
                                    )
                                )
                    except CaptureBusy:
                        drained = busy
            removed = [path for item in drained for path in item["removed"]]
            blockers = [blocker for item in drained for blocker in item["blockers"]]
            return {
                "dry_run": dry_run,
                "deletion": "none" if dry_run else "requested",
                "deletion_performed": bool(removed),
                "candidates": [task_id],
                "removed": removed,
                "skipped": {task_id: blockers} if blockers else {},
                "removed_task_ids": [],
                "pending_task_ids": [task_id] if blockers else [],
                "skipped_task_ids": [],
                "blocked_task_ids": [task_id] if blockers else [],
                "waived_unregistered_machines": validated_unregistered_waivers,
                "operations": {task_id: drained[0]} if drained else {task_id: op_cleanup},
                "candidate_count": 1,
                "removed_count": 0,
                "pending_count": 1 if blockers else 0,
                "skipped_count": 0,
                "blocked_count": 1 if blockers else 0,
                "outcome": "blocked" if blockers else "no_change",
            }
    else:
        cutoff = datetime.now(timezone.utc) - timedelta(days=older_than_days)
        candidates = []
        for path in iter_json(shared_paths(cfg.shared_root)["tasks"]):
            task = TaskRecord.from_dict(read_json(path))
            if group and task.group_name != group:
                continue
            updated_at = datetime.fromisoformat(task.meta["updated_at"].replace("Z", "+00:00"))
            if task.state["projection"] in {"succeeded", "failed", "cancelled"} and updated_at <= cutoff:
                candidates.append(task)
        candidates.sort(key=lambda item: (item.meta["updated_at"], item.task_id))
        candidates = candidates[:limit]
    waiver_preview: dict[str, dict[str, str]] = {}
    result: dict[str, Any] = {
        "dry_run": dry_run,
        "deletion": "none" if dry_run else "requested",
        "deletion_performed": False,
        "candidates": [task.task_id for task in candidates],
        "removed": [],
        "skipped": {},
        "removed_task_ids": [],
        "pending_task_ids": [],
        "skipped_task_ids": [],
        "blocked_task_ids": [],
        "waived_unregistered_machines": validated_unregistered_waivers,
    }
    if dry_run:
        result["waiver_preview"] = waiver_preview

    eligible_candidate_ids: set[str] = set()

    def inspect_candidate(candidate: TaskRecord) -> None:
        task = load_task(cfg, candidate.task_id)
        blockers = _clean_blockers(cfg, task, reservation_runtime_root=reservation_runtime_root)
        unsafe_blockers = [
            item
            for item in blockers
            if not item.startswith(
                (
                    "local_active_reservation:",
                    "local_provisional_reservation:",
                    "local_cpu_active_reservation:",
                    "local_cpu_provisional_reservation:",
                )
            )
        ]
        if unsafe_blockers:
            result["skipped"][task.task_id] = unsafe_blockers
            result["skipped_task_ids"].append(task.task_id)
            result["blocked_task_ids"].append(task.task_id)
            return
        eligible_candidate_ids.add(task.task_id)
        if dry_run:
            existing_path = locate_operation_path(cfg, "cleanup", task.task_id)
            required_machines: Iterable[str]
            existing_acks: Mapping[str, Any]
            if existing_path.exists():
                existing_cleanup = read_json(existing_path).get("cleanup", {})
                if existing_cleanup.get("state") != "completed":
                    required_machines = existing_cleanup.get("required_machines", [])
                    acks_raw = existing_cleanup.get("acknowledgements", {})
                    existing_acks = acks_raw if isinstance(acks_raw, Mapping) else {}
                else:
                    required_machines = _cleanup_required_machines(cfg, task)
                    existing_acks = {}
            else:
                required_machines = _cleanup_required_machines(cfg, task)
                existing_acks = {}
            task_waivers = preview_automatic_cleanup_waivers(cfg, required_machines, existing_acks)
            required_set = {m for m in required_machines if isinstance(m, str) and m}
            for machine in validated_unregistered_waivers:
                if (
                    machine in required_set
                    and machine not in existing_acks
                    and machine not in task_waivers
                    and can_apply_unregistered_waiver(cfg, machine)
                ):
                    task_waivers[machine] = WAIVED_REASON_UNREGISTERED_MACHINE
            if task_waivers:
                waiver_preview[task.task_id] = dict(sorted(task_waivers.items()))
        else:
            operation = _start_cleanup_operation(
                cfg,
                task,
                waived_unregistered_machines=validated_unregistered_waivers,
            )
            cleanup_entry = dict(operation["cleanup"])
            acks = cleanup_entry.get("acknowledgements")
            cleanup_entry["waived_machines"] = _extract_waived_machines(acks) if isinstance(acks, Mapping) else {}
            result.setdefault("operations", {})[task.task_id] = cleanup_entry

    for candidate in candidates:
        try:
            with _cleanup_start_locks(cfg, candidate):
                inspect_candidate(candidate)
        except ProjectionUnavailable as exc:
            result["skipped"][candidate.task_id] = [f"task_dependency_projection_unavailable:{exc}"]
            result["skipped_task_ids"].append(candidate.task_id)
            result["blocked_task_ids"].append(candidate.task_id)
    if not dry_run:
        for reconciliation in _reconcile_cleanup_operations_guarded(
            cfg,
            reservation_runtime_root=reservation_runtime_root,
            waived_unregistered_machines=validated_unregistered_waivers,
            waiver_task_ids=eligible_candidate_ids,
        ):
            if reconciliation["task_id"] in result["candidates"]:
                result["removed"].extend(reconciliation["removed"])
                result.setdefault("operations", {})[reconciliation["task_id"]] = reconciliation
    operations = result.get("operations", {})
    if isinstance(operations, dict):
        for candidate_id, operation in operations.items():
            if not isinstance(operation, dict):
                continue
            state = operation.get("state")
            if state == "completed":
                result["removed_task_ids"].append(str(candidate_id))
            elif state == "blocked":
                result["blocked_task_ids"].append(str(candidate_id))
            else:
                result["pending_task_ids"].append(str(candidate_id))
    result["removed_task_ids"] = sorted(set(result["removed_task_ids"]))
    result["pending_task_ids"] = sorted(
        set(result["pending_task_ids"]) - set(result["removed_task_ids"]) - set(result["blocked_task_ids"])
    )
    result["skipped_task_ids"] = sorted(set(result["skipped_task_ids"]))
    result["blocked_task_ids"] = sorted(set(result["blocked_task_ids"]))
    result["candidate_count"] = len(result["candidates"])
    result["removed_count"] = len(result["removed_task_ids"])
    result["pending_count"] = len(result["pending_task_ids"])
    result["skipped_count"] = len(result["skipped_task_ids"])
    result["blocked_count"] = len(result["blocked_task_ids"])
    result["deletion_performed"] = bool(result["removed"] or result["removed_task_ids"])
    if dry_run:
        result["outcome"] = "preview"
    elif result["blocked_task_ids"]:
        result["outcome"] = "blocked"
    elif result["pending_task_ids"]:
        result["outcome"] = "waiting"
    elif result["removed_task_ids"]:
        result["outcome"] = "completed"
    else:
        result["outcome"] = "no_change"
    if task_id and result["skipped"] and not dry_run:
        blockers = result["skipped"][task_id]
        raise ValueError(f"Task {task_id!r} cannot be cleaned: {', '.join(blockers)}")
    return result
