"""Group command workflows for qexp."""

from __future__ import annotations

import errno
import json
import os
import stat
from collections.abc import Callable, Iterable, Iterator
from contextlib import nullcontext
from itertools import islice
from pathlib import Path
from typing import Any, Literal

from ..config_types import RootConfig
from ..layout import is_group_ready_members_root
from ..lifecycle import (
    TerminalCommitResult,
    TerminalTransition,
    commit_terminal_transition_locked,
    dispatch_task_lifecycle_hooks_noexcept,
)
from ..runtime.authority_scan import validate_evidence_path
from ..runtime.claims import archive_claim
from ..runtime.directory_capture import read_directory_entry
from ..runtime.group_activity import record_group_activity, require_activity_writer, wake_group
from ..runtime.group_discovery.changes import record_task_change
from ..runtime.group_discovery.coverage import GroupCoverage
from ..runtime.group_namespace import (
    GroupNotPublished,
    group_visibility,
    has_group_authority_cutover,
    is_group_authority_isolated,
    read_group,
)
from ..runtime.locks import group_record_writer_lock, task_lock
from ..runtime.operation_store import (
    active_operation_path,
    archive_operation,
    iter_active_operation_paths,
    locate_operation_path,
    write_active_operation,
)
from ..runtime.paths import attempt_path, group_path, shared_paths, submission_path, task_path
from ..runtime.project_activation import project_activation_transaction
from ..runtime.ready import (
    primary_projection_routes_for_group,
    primary_route_update_transaction,
    retire_current_ready_generation,
    sync_primary_ready_group,
)
from ..runtime.ready.group_members import assert_group_ready_members_writable
from ..runtime.records import (
    GROUP_DISPATCH_STATES,
    SCHEMA_VERSION,
    AttemptRecord,
    TaskRecord,
    new_group,
    new_id,
    new_worker_member,
    normalize_group_record,
    utc_now,
    validate_gpu_limit,
    validate_group_name,
    validate_identifier,
)
from ..runtime.responsibility_store import DurableIO
from ..runtime.store import atomic_replace, check_mutation_fence, iter_json, read_json
from ..runtime.submission import finalize_submission_group, reconcile_submission
from ..runtime.tasks import load_task, save_task
from .group_cancel import advance_indexed_cancel, initialize_cancel_discovery
from .task import _GroupRetrySelection, has_cleanup_operation, is_cleanup_blocked, retry
from .worker_removal import (
    WORKER_REMOVE_TYPE,
    begin_worker_removal_locked,
    can_bind_worker_removal,
    reconcile_worker_removal,
)


def _finalize_pending_submission_before_group_mutation(cfg: RootConfig, name: str, path: Path) -> None:
    """Reconcile an occupying Submission before taking a Group mutation lock."""
    owner: str | None = None
    with group_record_writer_lock(cfg, name):
        path = group_path(cfg.shared_root, name)
        if not path.exists():
            return
        data = read_json(path)
        normalize_group_record(data)
        pending = data["group"].get("pending_submission_commit") or {}
        owner = data["group"].get("creation_operation_id") or pending.get("operation_id")
    if owner is None:
        return
    state = reconcile_submission(cfg, owner, abort_incomplete=True)
    if state == "blocked":
        raise RuntimeError(f"Group {name!r} is blocked by Submission operation {owner!r}.")


def group_control(
    cfg: RootConfig,
    name: str,
    action: str,
    *,
    terminate_running: bool = False,
    reservation_runtime_root: Path | None = None,
) -> dict[str, Any]:
    if action == "wake":
        return wake_group(cfg, name)
    if action not in ("pause", "resume", "cancel"):
        raise ValueError(f"unknown group action {action!r}.")

    from ..agent.context import resolve_execution_context

    reservation_runtime_root = reservation_runtime_root or resolve_execution_context(cfg).reservation_root
    path = group_path(cfg.shared_root, validate_group_name(name) or name)
    _finalize_pending_submission_before_group_mutation(cfg, name, path)
    post_commit_results = []
    with group_record_writer_lock(cfg, name):
        path = group_path(cfg.shared_root, name)
        data = read_json(path)
        group = data["group"]
        pending = group.get("pending_submission_commit")
        if pending:
            operation_path = submission_path(cfg.shared_root, pending["operation_id"])
            if not operation_path.exists() or read_json(operation_path)["submission"].get("state") != "committed":
                raise RuntimeError(f"Group {name!r} has pending submission commit {pending['operation_id']!r}.")
            raise RuntimeError(f"Group {name!r} received a concurrent submission commit; retry the mutation.")
        indexed_cancel = False
        if action == "cancel":
            require_activity_writer(cfg.shared_root)
            operation_id = new_id()
            high_watermark = group["next_membership_sequence"] - 1
            operation_path = active_operation_path(cfg, "group_control", operation_id)
            operation = {
                "meta": {
                    "schema_version": SCHEMA_VERSION,
                    "revision": 1,
                    "created_at": utc_now(),
                    "updated_at": utc_now(),
                    "updated_by": {
                        "actor_type": "cli",
                        "machine_name": cfg.machine_name,
                        "process_id": str(os.getpid()),
                    },
                },
                "group_control": {
                    "operation_id": operation_id,
                    "operation_type": "cancel",
                    "group_name": name,
                    "state": "preparing",
                    "group_revision_at_start": data["meta"]["revision"],
                    "dispatch_epoch_at_start": group["dispatch_epoch"],
                    "membership_high_watermark": high_watermark,
                    "terminate_running": terminate_running,
                    "progress": {
                        "target_tasks": 0,
                        "already_terminal": 0,
                        "queued_cancelled": 0,
                        "prelaunch_cancelled": 0,
                        "running_allowed": 0,
                        "termination_pending": 0,
                        "termination_acknowledged": 0,
                        "blocked": 0,
                    },
                    "pending_machine_acknowledgements": {},
                    "created_at": utc_now(),
                    "updated_at": utc_now(),
                    "completed_at": None,
                    "blocked_reason": None,
                },
            }
            indexed_cancel = is_group_authority_isolated(cfg.shared_root)
            if indexed_cancel:
                initialize_cancel_discovery(cfg, operation["group_control"])
                from ..runtime.group_discovery.discovery import publish_group_locator_for_transition

                # QQTOOLS-COMPAT-0017: keep cancellation discoverable before
                # publishing the operation and its Group barrier.
                publish_group_locator_for_transition(cfg, name, "control", "group_operation")
            write_active_operation(cfg, "group_control", operation_id, operation)
            group["cancellation_barriers"].append(
                {
                    "operation_id": operation_id,
                    "membership_high_watermark": high_watermark,
                    "terminate_running": terminate_running,
                    "created_at": utc_now(),
                }
            )
            data["cancellation_operation"] = operation["group_control"]
            data["meta"]["revision"] += 1
            data["meta"]["updated_at"] = utc_now()
            with record_group_activity(cfg, data, cancellation=operation_id):
                atomic_replace(path, data)
            if indexed_cancel:
                from ..runtime.group_control_step import GroupControlStep, record_effect

                step = GroupControlStep.admit(cfg, operation)
                step.runnable = True
                record_effect(operation)
            operation["group_control"]["state"] = "converging"
            operation["group_control"]["updated_at"] = utc_now()
            write_active_operation(cfg, "group_control", operation_id, operation, checkpoint=indexed_cancel)
            if indexed_cancel:
                step.settle(cfg, operation)
            if not indexed_cancel:
                for task_file in iter_json(shared_paths(cfg.shared_root)["tasks"]):
                    task = TaskRecord.from_dict(read_json(task_file))
                    if task.group_name != name or (task.group_membership_sequence or 0) > high_watermark:
                        continue
                    operation["group_control"]["progress"]["target_tasks"] += 1
                    with task_lock(cfg.shared_root, task.task_id):
                        try:
                            task = load_task(cfg, task.task_id)
                        except FileNotFoundError:
                            operation["group_control"]["progress"]["already_terminal"] += 1
                            continue
                        progress_key, terminal = _apply_group_cancel_locked(cfg, task, operation["group_control"])
                        if terminal is not None:
                            post_commit_results.append(terminal)
                        if progress_key is not None:
                            operation["group_control"]["progress"][progress_key] += 1
                        if progress_key == "termination_pending":
                            claim = task.claim_control.get("active_claim") or {}
                            machine = claim.get("machine_name") or task.placement_policy["home_machine"]
                            operation["group_control"]["pending_machine_acknowledgements"].setdefault(
                                machine, []
                            ).append(task.task_id)
                progress = operation["group_control"]["progress"]
                if progress["blocked"]:
                    operation["group_control"].update(
                        {"state": "blocked", "blocked_reason": "task_cancellation_requires_resolution"}
                    )
                elif not terminate_running or progress["termination_pending"] == 0:
                    operation["group_control"].update({"state": "completed", "completed_at": utc_now()})
                else:
                    operation["group_control"]["state"] = "waiting_ack"
                operation["group_control"]["updated_at"] = utc_now()
                atomic_replace(operation_path, operation)
                if operation["group_control"]["state"] == "completed":
                    operation_path = archive_operation(cfg, "group_control", operation_id, operation)
            data["cancellation_operation"] = operation["group_control"]
        elif action == "pause":
            group["dispatch_state"] = "paused"
            group["dispatch_epoch"] += 1
        else:
            group["dispatch_state"] = "active"
            group["dispatch_epoch"] += 1
        data["meta"]["revision"] += 1
        data["meta"]["updated_at"] = utc_now()
        if action == "cancel":
            atomic_replace(path, data)
        else:
            with (
                project_activation_transaction(cfg, "group_dispatch_change"),
                record_group_activity(cfg, data, is_dispatch_change=True),
            ):
                atomic_replace(path, data)
        result_data = data
    if indexed_cancel:
        advance_indexed_cancel(cfg, operation_path, reservation_runtime_root=reservation_runtime_root)
        result_data = read_group(cfg.shared_root, name)
        normalize_group_record(result_data)
    _dispatch_group_terminal_results(cfg, post_commit_results, reservation_runtime_root)
    return result_data


def _apply_group_cancel_locked(
    cfg: RootConfig, task: TaskRecord, control: dict[str, Any]
) -> tuple[str | None, TerminalCommitResult | None]:
    """Apply one cancellation effect under the existing Group and Task locks."""
    if is_cleanup_blocked(task) or has_cleanup_operation(cfg, task.task_id):
        return "already_terminal", None
    claim = task.claim_control.get("active_claim") or {}
    if task.state["projection"] == "queued" and not claim:
        with record_task_change(
            cfg,
            task,
            "task_cancel",
            details={"operation_id": control["operation_id"], "expected_effect": "queued_cancelled"},
        ):
            _set_group_cancel_request(cfg, task, control)
            task.state.update({"projection": "cancelled", "reason": "group_cancelled"})
            task.meta["revision"] += 1
            task.meta["updated_at"] = utc_now()
            save_task(cfg, task)
            retire_current_ready_generation(cfg, task)
        return "queued_cancelled", None
    if claim.get("launch_state") == "claimed":
        _set_group_cancel_request(cfg, task, control)
        result = commit_terminal_transition_locked(
            cfg,
            task,
            TerminalTransition(
                task.task_id,
                claim["attempt_id"],
                task.attempt_control["current_attempt_number"],
                claim["fencing_token"],
                "cancelled",
                "group_cancelled_before_launch",
                None,
                frozenset({"running"}),
                frozenset({"claimed"}),
                "active",
                allow_missing_attempt=True,
            ),
        )
        return ("prelaunch_cancelled" if result.outcome == "committed" else "blocked"), result
    if task.state["projection"] == "running":
        # Replaying an older default cancel must not downgrade a later termination.
        if not task.control.get("terminate_running") and (
            control["terminate_running"] or not task.control.get("cancellation_requested_at")
        ):
            with record_task_change(
                cfg,
                task,
                "task_cancel",
                details={"operation_id": control["operation_id"], "expected_effect": None},
            ):
                _set_group_cancel_request(cfg, task, control)
                task.meta["revision"] += 1
                task.meta["updated_at"] = utc_now()
                save_task(cfg, task)
        return ("termination_pending" if control["terminate_running"] else "running_allowed"), None
    if task.state["projection"] in {"succeeded", "failed", "cancelled"}:
        if task.state["projection"] == "cancelled":
            retire_current_ready_generation(cfg, task)
        return "already_terminal", None
    return None, None


def _set_group_cancel_request(cfg: RootConfig, task: TaskRecord, control: dict[str, Any]) -> None:
    task.control.update(
        {
            "cancellation_requested_at": utc_now(),
            "cancellation_operation_id": control["operation_id"],
            "terminate_running": control["terminate_running"],
            "requested_by": cfg.machine_name,
        }
    )


def _dispatch_group_terminal_results(
    cfg: RootConfig, results: list[TerminalCommitResult], reservation_runtime_root: Path | None = None
) -> None:
    """Release local prelaunch occupancy and notify only after authority locks."""
    for result in results:
        if result.reservation_id and result.reservation_machine_name == cfg.machine_name:
            from ..agent.context import resolve_execution_context
            from ..runtime.resources.reservations import release

            root = reservation_runtime_root or resolve_execution_context(cfg).reservation_root
            release(root, result.reservation_id, "group_cancelled_before_launch")
        if result.event:
            dispatch_task_lifecycle_hooks_noexcept(cfg, result.event)


def reconcile_group_cancel_operations(
    cfg: RootConfig,
    group_name: str | None = None,
    *,
    include_legacy: bool = True,
    reservation_runtime_root: Path | None = None,
    limit: int = 64,
    bounded_only: bool = False,
    cursor: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Replay unfinished Group control effects and reconcile their status."""
    if type(limit) is not int or limit <= 0:
        raise ValueError("limit must be a positive integer.")
    reconciled: list[dict[str, Any]] = []
    for operation_path in iter_active_operation_paths(
        cfg, "group_control", limit=limit, include_legacy=include_legacy, cursor=cursor
    ):
        operation = read_json(operation_path)
        control = operation.get("group_control", {})
        operation_type = control.get("operation_type")
        if operation_type == WORKER_REMOVE_TYPE:
            result = reconcile_worker_removal(
                cfg,
                operation_path,
                group_name,
                reservation_runtime_root=reservation_runtime_root,
            )
            if result is not None:
                reconciled.append(result)
            continue
        if operation_type == "worker_remove":
            result = _reconcile_worker_remove_operation(cfg, operation_path, operation, group_name)
            if result is not None:
                reconciled.append(result)
            continue
        if operation_type != "cancel":
            continue
        if control.get("state") not in {"preparing", "converging", "waiting_ack", "blocked"}:
            continue
        name = control.get("group_name")
        if not name or (group_name is not None and name != group_name):
            continue
        if is_group_authority_isolated(cfg.shared_root):
            result = advance_indexed_cancel(cfg, operation_path, reservation_runtime_root=reservation_runtime_root)
            if result is not None:
                reconciled.append(result)
            continue
        if bounded_only:
            reconciled.append(
                {
                    **control,
                    "state": "blocked",
                    "blocked_reason": "group_cancel_requires_indexed_reconstruction",
                }
            )
            continue
        post_commit_results = []
        with group_record_writer_lock(cfg, name):
            # The creator or another reconciler may have completed while we waited.
            if not operation_path.exists():
                continue
            operation = read_json(operation_path)
            control = operation.get("group_control", {})
            if control.get("state") not in {"preparing", "converging", "waiting_ack", "blocked"}:
                continue
            group_file = group_path(cfg.shared_root, name)
            if not group_file.exists():
                control.update({"state": "blocked", "completed_at": None, "blocked_reason": "group_missing"})
                control["updated_at"] = utc_now()
                operation["meta"]["revision"] += 1
                operation["meta"]["updated_at"] = utc_now()
                atomic_replace(operation_path, operation)
                reconciled.append(control)
                continue
            group_data = read_json(group_file)
            normalize_group_record(group_data)
            barriers = group_data["group"].get("cancellation_barriers", [])
            has_barrier = any(barrier.get("operation_id") == control["operation_id"] for barrier in barriers)
            if not has_barrier:
                control.update(
                    {
                        "state": "blocked",
                        "completed_at": None,
                        "blocked_reason": "cancellation_barrier_missing",
                        "updated_at": utc_now(),
                    }
                )
                operation["meta"]["revision"] += 1
                operation["meta"]["updated_at"] = utc_now()
                atomic_replace(operation_path, operation)
                archive_operation(cfg, "group_control", control["operation_id"], operation)
                snapshot = group_data.get("cancellation_operation") or {}
                if snapshot.get("operation_id") == control["operation_id"]:
                    group_data["cancellation_operation"] = control
                    group_data["meta"]["revision"] += 1
                    group_data["meta"]["updated_at"] = utc_now()
                    atomic_replace(group_file, group_data)
                reconciled.append(control)
                continue
            pending: dict[str, list[str]] = {}
            target_tasks = 0
            already_terminal = 0
            acknowledged = 0
            blocked = 0
            high_watermark = control["membership_high_watermark"]
            for task_file in iter_json(shared_paths(cfg.shared_root)["tasks"]):
                candidate = TaskRecord.from_dict(read_json(task_file))
                if candidate.group_name != name or (candidate.group_membership_sequence or 0) > high_watermark:
                    continue
                target_tasks += 1
                with task_lock(cfg.shared_root, candidate.task_id):
                    try:
                        task = load_task(cfg, candidate.task_id)
                    except FileNotFoundError:
                        already_terminal += 1
                        continue
                    if task.group_name != name or (task.group_membership_sequence or 0) > high_watermark:
                        target_tasks -= 1
                        continue
                    progress_key, terminal = _apply_group_cancel_locked(cfg, task, control)
                    if terminal is not None:
                        post_commit_results.append(terminal)
                    if progress_key == "blocked":
                        blocked += 1
                        continue
                if task.control.get("termination_acknowledged_at"):
                    acknowledged += 1
                    continue
                projection = task.state["projection"]
                if projection in {"succeeded", "failed", "cancelled"}:
                    already_terminal += 1
                elif control["terminate_running"] and projection == "running":
                    claim = task.claim_control.get("active_claim") or {}
                    machine = claim.get("machine_name") or task.placement_policy["home_machine"]
                    pending.setdefault(machine, []).append(task.task_id)
                elif control["terminate_running"] and projection == "blocked":
                    blocked += 1
            progress = control["progress"]
            progress.update(
                {
                    "target_tasks": target_tasks,
                    "already_terminal": already_terminal,
                    "termination_pending": sum(map(len, pending.values())),
                    "termination_acknowledged": acknowledged,
                    "blocked": blocked,
                }
            )
            control["pending_machine_acknowledgements"] = pending
            if blocked and not control["terminate_running"]:
                control.update(
                    {"state": "blocked", "completed_at": None, "blocked_reason": "orphaned_tasks_require_resolution"}
                )
            elif not control["terminate_running"]:
                control.update(
                    {
                        "state": "completed",
                        "completed_at": control.get("completed_at") or utc_now(),
                        "blocked_reason": None,
                    }
                )
            elif pending:
                control.update({"state": "waiting_ack", "completed_at": None, "blocked_reason": None})
            elif blocked:
                control.update(
                    {"state": "blocked", "completed_at": None, "blocked_reason": "orphaned_tasks_require_resolution"}
                )
            else:
                control.update({"state": "completed", "completed_at": utc_now(), "blocked_reason": None})
            control["updated_at"] = utc_now()
            operation["meta"]["revision"] += 1
            operation["meta"]["updated_at"] = utc_now()
            atomic_replace(operation_path, operation)
            if control["state"] == "completed":
                archive_operation(cfg, "group_control", control["operation_id"], operation)
            snapshot = group_data.get("cancellation_operation") or {}
            if snapshot.get("operation_id") == control["operation_id"]:
                group_data["cancellation_operation"] = control
                group_data["meta"]["revision"] += 1
                group_data["meta"]["updated_at"] = utc_now()
                atomic_replace(group_file, group_data)
            reconciled.append(control)
        _dispatch_group_terminal_results(cfg, post_commit_results, reservation_runtime_root)
    return reconciled


def advance_legacy_cancel_step(
    cfg: RootConfig,
    operation_id: str,
    cursor: dict[str, Any],
    *,
    reservation_runtime_root: Path | None = None,
) -> dict[str, Any]:
    """Advance one legacy Group-cancel Task or its final completion proof.

    The caller persists ``cursor`` in the shared full-audit descriptor.  This
    path exists only before Group authority isolation; it uses the established
    Group-then-Task lock order and never materializes the Task directory.
    """
    operation_path = locate_operation_path(cfg, "group_control", operation_id)
    if not operation_path.exists():
        return {"state": "intervention", "operation_id": operation_id, "reason": "group_cancel_operation_missing"}
    operation = read_json(operation_path)
    control = operation.get("group_control")
    if not isinstance(control, dict) or control.get("operation_id") != operation_id:
        return {"state": "intervention", "reason": "group_cancel_operation_identity_mismatch"}
    if control.get("operation_type") != "cancel":
        return {"state": "completed", "operation_id": operation_id, "cursor": {}}
    state = control.get("state")
    if state == "completed":
        return {"state": "completed", "operation_id": operation_id, "cursor": {}}
    if state == "blocked":
        return {
            "state": "intervention",
            "reason": control.get("blocked_reason") or "group_cancel_blocked",
        }
    if state not in {"preparing", "converging", "waiting_ack"}:
        return {"state": "intervention", "reason": "group_cancel_operation_state_unknown"}

    name = control.get("group_name")
    high_watermark = control.get("membership_high_watermark")
    terminate_running = control.get("terminate_running")
    if (
        not isinstance(name, str)
        or type(high_watermark) is not int
        or high_watermark < 0
        or type(terminate_running) is not bool
    ):
        return {"state": "intervention", "reason": "group_cancel_control_invalid"}

    child = dict(cursor) if isinstance(cursor, dict) else {}
    durable_child = control.get("maintenance_cursor")
    if isinstance(durable_child, dict) and durable_child.get("operation_id") == operation_id:
        # Operation truth is committed in the same write as each Task effect's
        # replay evidence. It therefore wins over a descriptor checkpoint that
        # may have been interrupted after the operation commit.
        child = dict(durable_child)
    if child.get("operation_id") != operation_id:
        child = {
            "operation_id": operation_id,
            "task_offset": 0,
            "scan_complete": False,
            "progress": {
                "target_tasks": 0,
                "already_terminal": 0,
                "queued_cancelled": 0,
                "prelaunch_cancelled": 0,
                "running_allowed": 0,
                "termination_pending": 0,
                "termination_acknowledged": 0,
                "blocked": 0,
            },
            "pending_machine_acknowledgements": {},
        }
    offset = child.get("task_offset")
    if type(offset) is not int or offset < 0:
        return {"state": "intervention", "reason": "group_cancel_child_cursor_invalid"}
    progress = child.get("progress")
    pending = child.get("pending_machine_acknowledgements")
    if (
        not isinstance(progress, dict)
        or any(
            type(progress.get(key)) is not int or progress[key] < 0
            for key in (
                "target_tasks",
                "already_terminal",
                "queued_cancelled",
                "prelaunch_cancelled",
                "running_allowed",
                "termination_pending",
                "termination_acknowledged",
                "blocked",
            )
        )
        or not isinstance(pending, dict)
        or any(
            not isinstance(machine, str)
            or not isinstance(task_ids, list)
            or any(not isinstance(task_id, str) for task_id in task_ids)
            for machine, task_ids in pending.items()
        )
    ):
        return {"state": "intervention", "reason": "group_cancel_child_progress_invalid"}

    from .group_cancel import _has_exact_barrier, _update_group_snapshot

    post_commit_results: list[TerminalCommitResult] = []
    result: dict[str, Any]
    with group_record_writer_lock(cfg, name, blocking=False) as has_group_lock:
        if not has_group_lock:
            return {"state": "waiting", "reason": "group_lock_busy", "cursor": child}
        if not operation_path.exists():
            return {"state": "completed", "operation_id": operation_id, "cursor": {}}
        operation = read_json(operation_path)
        control = operation.get("group_control", {})
        if control.get("operation_id") != operation_id or control.get("group_name") != name:
            return {"state": "intervention", "reason": "group_cancel_operation_identity_mismatch"}
        latest_child = control.get("maintenance_cursor")
        if (
            isinstance(latest_child, dict)
            and latest_child.get("operation_id") == operation_id
            and latest_child != child
        ):
            # Another reconciler committed newer replay evidence after our
            # optimistic read. Yield that evidence instead of overwriting it.
            return {"state": "running", "cursor": dict(latest_child)}
        group_file = group_path(cfg.shared_root, name)
        if not group_file.exists():
            return {"state": "intervention", "reason": "group_cancel_group_missing"}
        group_data = read_json(group_file)
        normalize_group_record(group_data)
        if not _has_exact_barrier(group_data, operation_id, high_watermark, terminate_running):
            return {"state": "intervention", "reason": "group_cancel_barrier_mismatch"}

        task_dir = shared_paths(cfg.shared_root)["tasks"]
        ack_step = child.get("scan_complete") and bool(pending)
        if ack_step:
            machine = sorted(pending)[0]
            task_ids = pending[machine]
            if not task_ids:
                pending.pop(machine, None)
                entry_name, next_offset = "", offset
                result = {"state": "running", "cursor": child}
            else:
                task_id = task_ids[0]
                with task_lock(cfg.shared_root, task_id, blocking=False) as has_task_lock:
                    if not has_task_lock:
                        result = {"state": "waiting", "reason": "task_lock_busy", "cursor": child}
                        entry_name, next_offset = "", offset
                    else:
                        try:
                            task = load_task(cfg, task_id)
                        except FileNotFoundError:
                            task = None
                        if (
                            task is None
                            or task.control.get("termination_acknowledged_at")
                            or task.state["projection"] in {"succeeded", "failed", "cancelled"}
                        ):
                            pending[machine] = task_ids[1:]
                            if not pending[machine]:
                                pending.pop(machine, None)
                            if task is not None and task.control.get("termination_acknowledged_at"):
                                child["progress"]["termination_acknowledged"] += 1
                            else:
                                child["progress"]["already_terminal"] += 1
                            entry_name, next_offset = "", offset
                            result = {"state": "running", "cursor": child}
                        else:
                            result = {
                                "state": "waiting",
                                "reason": "termination_acknowledgement_pending",
                                "cursor": child,
                            }
                            entry_name, next_offset = "", offset
        else:
            entry_name, next_offset = (
                (None, offset) if child.get("scan_complete") else read_directory_entry(task_dir, offset)
            )
        if ack_step:
            pass
        elif entry_name is None:
            child["scan_complete"] = True
            progress = child["progress"]
            control["progress"] = {
                **(control.get("progress") if isinstance(control.get("progress"), dict) else {}),
                **progress,
            }
            control["pending_machine_acknowledgements"] = pending
            if progress["blocked"]:
                control.update(
                    {"state": "blocked", "completed_at": None, "blocked_reason": "orphaned_tasks_require_resolution"}
                )
                result = {"state": "intervention", "reason": "orphaned_tasks_require_resolution"}
            elif pending:
                control.update({"state": "waiting_ack", "completed_at": None, "blocked_reason": None})
                result = {"state": "waiting", "reason": "termination_acknowledgement_pending", "cursor": child}
            else:
                control.update(
                    {
                        "state": "completed",
                        "completed_at": control.get("completed_at") or utc_now(),
                        "blocked_reason": None,
                    }
                )
                result = {"state": "completed", "operation_id": operation_id, "cursor": {}}
        else:
            child["task_offset"] = next_offset
            progress = child["progress"]
            if entry_name.endswith(".json"):
                task_id = Path(entry_name).stem
                with task_lock(cfg.shared_root, task_id, blocking=False) as has_task_lock:
                    if not has_task_lock:
                        child["task_offset"] = offset
                        result = {"state": "waiting", "reason": "task_lock_busy", "cursor": child}
                    else:
                        try:
                            task = load_task(cfg, task_id)
                        except FileNotFoundError:
                            task = None
                        if (
                            task is not None
                            and task.group_name == name
                            and (task.group_membership_sequence or 0) <= high_watermark
                        ):
                            progress = child["progress"]
                            progress["target_tasks"] += 1
                            if task.control.get("cancellation_operation_id") == operation_id:
                                reason = task.state.get("reason")
                                if task.state["projection"] == "cancelled" and reason == "group_cancelled":
                                    progress_key, terminal = "queued_cancelled", None
                                elif (
                                    task.state["projection"] == "cancelled"
                                    and reason == "group_cancelled_before_launch"
                                ):
                                    progress_key, terminal = "prelaunch_cancelled", None
                                elif task.state["projection"] == "running":
                                    progress_key = "termination_pending" if terminate_running else "running_allowed"
                                    terminal = None
                                else:
                                    progress_key, terminal = "already_terminal", None
                            else:
                                progress_key, terminal = _apply_group_cancel_locked(cfg, task, control)
                            if terminal is not None:
                                post_commit_results.append(terminal)
                            if progress_key == "termination_pending":
                                claim = task.claim_control.get("active_claim") or {}
                                if task.control.get("termination_acknowledged_at"):
                                    progress["termination_acknowledged"] += 1
                                else:
                                    machine = claim.get("machine_name") or task.placement_policy["home_machine"]
                                    pending.setdefault(machine, [])
                                    if task_id not in pending[machine]:
                                        pending[machine].append(task_id)
                            elif progress_key in progress and progress_key != "target_tasks":
                                progress[progress_key] += 1
                        result = {"state": "running", "cursor": child}
            else:
                result = {"state": "running", "cursor": child}

        control["progress"] = {
            **(control.get("progress") if isinstance(control.get("progress"), dict) else {}),
            **child["progress"],
            "termination_pending": sum(len(values) for values in pending.values()),
        }
        control["pending_machine_acknowledgements"] = pending
        control["maintenance_cursor"] = {} if result.get("state") == "completed" else child
        control["updated_at"] = utc_now()
        operation.setdefault("meta", {})["revision"] = int(operation.get("meta", {}).get("revision", 0)) + 1
        operation["meta"]["updated_at"] = control["updated_at"]
        atomic_replace(operation_path, operation)
        _update_group_snapshot(cfg, group_data, control, group_file)
        if control.get("state") == "completed":
            archive_operation(cfg, "group_control", operation_id, operation)
    _dispatch_group_terminal_results(cfg, post_commit_results, reservation_runtime_root)
    return result


def _reconcile_worker_remove_operation(
    cfg: RootConfig, operation_path: Path, operation: dict[str, Any], group_name: str | None
) -> dict[str, Any] | None:
    control = operation.get("group_control", {})
    if control.get("state") not in {"converging", "waiting_ack", "blocked"}:
        return None
    name = control.get("group_name")
    machine = control.get("machine_name")
    if not name or not machine or (group_name is not None and name != group_name):
        return None
    with group_record_writer_lock(cfg, name):
        if not operation_path.exists():
            return None
        operation = read_json(operation_path)
        control = operation.get("group_control", {})
        if control.get("state") not in {"converging", "waiting_ack", "blocked"}:
            return None
        if control.get("group_name") != name or control.get("machine_name") != machine:
            return None
        if has_group_authority_cutover(cfg.shared_root):
            control.update(
                state="blocked",
                blocked_reason="legacy_worker_incarnation_unknown",
                completed_at=None,
                updated_at=utc_now(),
            )
            operation["meta"]["revision"] += 1
            operation["meta"]["updated_at"] = utc_now()
            group_file = group_path(cfg.shared_root, name)
            if group_file.exists():
                data = read_json(group_file)
                if (data.get("worker_control") or {}).get("operation_id") == control["operation_id"]:
                    data["worker_control"] = control
                    data["meta"]["revision"] += 1
                    data["meta"]["updated_at"] = utc_now()
                    atomic_replace(group_file, data)
            archive_operation(cfg, "group_control", control["operation_id"], operation)
            return control
        group_file = group_path(cfg.shared_root, name)
        if not group_file.exists():
            return None
        group_data = read_json(group_file)
        normalize_group_record(group_data)
        workers = group_data["group"].get("worker_set", {})
        worker = workers.get(machine)
        if worker is None:
            control.update(
                {
                    "state": "completed",
                    "completed_at": control.get("completed_at") or utc_now(),
                    "updated_at": utc_now(),
                }
            )
            operation["meta"]["revision"] += 1
            operation["meta"]["updated_at"] = utc_now()
            archive_operation(cfg, "group_control", control["operation_id"], operation)
            return control
        blockers: list[str] = []
        for task_file in iter_json(shared_paths(cfg.shared_root)["tasks"]):
            task = TaskRecord.from_dict(read_json(task_file))
            if task.group_name != name:
                continue
            claim = task.claim_control.get("active_claim") or {}
            if claim.get("machine_name") == machine:
                if control.get("terminate_running"):
                    with task_lock(cfg.shared_root, task.task_id):
                        task = load_task(cfg, task.task_id)
                        current_claim = task.claim_control.get("active_claim") or {}
                        if current_claim.get("machine_name") == machine:
                            task.control.update(
                                {
                                    "cancellation_requested_at": utc_now(),
                                    "terminate_running": True,
                                    "requested_by": cfg.machine_name,
                                    "cancellation_operation_id": control["operation_id"],
                                }
                            )
                            task.meta["revision"] += 1
                            task.meta["updated_at"] = utc_now()
                            save_task(cfg, task)
                blockers.append(task.task_id)
            if task.state["projection"] == "queued" and task.placement_policy["home_machine"] == machine:
                blockers.append(task.task_id)
        control["blockers"] = sorted(set(blockers))
        if blockers:
            control.update({"state": "waiting_ack", "completed_at": None, "updated_at": utc_now()})
            operation["meta"]["revision"] += 1
            operation["meta"]["updated_at"] = utc_now()
            write_active_operation(cfg, "group_control", control["operation_id"], operation)
        else:
            if worker.get("state") != "removing":
                worker["state"] = "removing"
                worker["state_epoch"] += 1
                worker["remove_requested_at"] = worker.get("remove_requested_at") or utc_now()
                group_data["group"]["worker_set_epoch"] += 1
            control.update(
                {
                    "state": "completed",
                    "completed_at": control.get("completed_at") or utc_now(),
                    "updated_at": utc_now(),
                }
            )
            operation["meta"]["revision"] += 1
            operation["meta"]["updated_at"] = utc_now()
        snapshot = group_data.get("worker_control") or {}
        if snapshot.get("operation_id") == control["operation_id"]:
            group_data["worker_control"] = control
        group_data["meta"]["revision"] += 1
        group_data["meta"]["updated_at"] = utc_now()
        atomic_replace(group_file, group_data)
        if control["state"] == "completed":
            archive_operation(cfg, "group_control", control["operation_id"], operation)
        return control


def create_group(cfg: RootConfig, name: str, workers: list[str] | None = None) -> dict[str, Any]:
    path = group_path(cfg.shared_root, validate_group_name(name) or name)
    _finalize_pending_submission_before_group_mutation(cfg, name, path)
    with group_record_writer_lock(cfg, name):
        path = group_path(cfg.shared_root, name)
        if path.exists():
            return read_json(path)
        data = new_group(name, cfg.machine_name)
        initial_workers = [cfg.machine_name] if workers is None else list(workers)
        seen: set[str] = set()
        for machine in initial_workers:
            validate_identifier(machine, "worker_machine")
            if machine in seen:
                raise ValueError(f"group workers must not contain duplicate machine {machine!r}.")
            seen.add(machine)
            data["group"]["worker_set"][machine] = new_worker_member()
        from ..runtime.group_control_coverage import begin_empty_group

        begin_empty_group(cfg.shared_root, name)
        with record_group_activity(cfg, data):
            atomic_replace(path, data)
        return data


def show_group(cfg: RootConfig, name: str) -> dict[str, Any]:
    name = validate_group_name(name) or name
    result = read_group(cfg.shared_root, name)
    normalize_group_record(result)
    return result


def change_worker(
    cfg: RootConfig,
    group_name: str,
    machine: str,
    action: str,
    *,
    terminate_running: bool = False,
    role: str | None = None,
    gpu_limit_gpus: int | None = None,
    has_gpu_limit: bool = False,
) -> dict[str, Any]:
    validate_identifier(machine, "worker_machine")
    path = group_path(cfg.shared_root, validate_group_name(group_name) or group_name)
    _finalize_pending_submission_before_group_mutation(cfg, group_name, path)
    with group_record_writer_lock(cfg, group_name):
        path = group_path(cfg.shared_root, group_name)
        if is_group_ready_members_root(cfg):
            assert_group_ready_members_writable(cfg)
        data = read_json(path)
        normalize_group_record(data)
        pending = data["group"].get("pending_submission_commit")
        if pending:
            operation_path = submission_path(cfg.shared_root, pending["operation_id"])
            if not operation_path.exists() or read_json(operation_path)["submission"].get("state") != "committed":
                raise RuntimeError(f"Group {group_name!r} has pending submission commit {pending['operation_id']!r}.")
            raise RuntimeError(f"Group {group_name!r} received a concurrent submission commit; retry the mutation.")
        workers = data["group"]["worker_set"]
        previous_workers = {worker_name: dict(worker) for worker_name, worker in workers.items()}
        projection_routes = primary_projection_routes_for_group(cfg, group_name)
        worker_changed = True
        if has_gpu_limit:
            gpu_limit_gpus = validate_gpu_limit(gpu_limit_gpus, "gpu_limit_gpus")
        if action == "add":
            if role not in {None, "primary", "borrow"}:
                raise ValueError("role must be 'primary' or 'borrow'.")
            selected_role = role or "primary"
            current = workers.get(machine)
            if current is None:
                workers[machine] = new_worker_member(
                    scheduling_role=selected_role,
                    gpu_limit_gpus=gpu_limit_gpus,
                )
            else:
                if current["state"] == "draining":
                    raise ValueError(f"worker {machine!r} is draining; use 'resume' before adding it again.")
                if current["state"] == "removing" or current.get("removal_operation_id") is not None:
                    raise ValueError(
                        f"worker {machine!r} is being removed; wait for removal to finish instead of cancelling it."
                    )
                requested_role = role if role is not None else current["scheduling_role"]
                requested_limit = gpu_limit_gpus if has_gpu_limit else current["gpu_limit_gpus"]
                if current["scheduling_role"] != requested_role or current["gpu_limit_gpus"] != requested_limit:
                    raise ValueError(f"worker {machine!r} already exists with a different policy; use 'set'.")
                worker_changed = False

        elif machine not in workers:
            raise ValueError(f"machine {machine!r} is not a Worker Set member.")
        elif action == "set":
            if role is None and not has_gpu_limit:
                raise ValueError("machines set requires --role or --gpu-limit-gpus.")
            worker = workers[machine]
            selected_role = role or worker["scheduling_role"]
            if selected_role not in {"primary", "borrow"}:
                raise ValueError("role must be 'primary' or 'borrow'.")
            selected_limit = gpu_limit_gpus if has_gpu_limit else worker["gpu_limit_gpus"]
            selected_state = worker["state"]
            changed = (
                worker["scheduling_role"] != selected_role
                or worker["gpu_limit_gpus"] != selected_limit
                or worker["state"] != selected_state
            )
            worker_changed = changed
            worker.update(
                {
                    "scheduling_role": selected_role,
                    "gpu_limit_gpus": selected_limit,
                    "state": selected_state,
                }
            )
            if changed:
                worker["state_epoch"] += 1
        elif action == "resume":
            worker = workers[machine]
            if worker["state"] == "removing" or worker.get("removal_operation_id") is not None:
                raise ValueError(f"worker {machine!r} is being removed; wait for removal to finish before resuming it.")
            if worker["state"] == "active":
                worker_changed = False
            elif worker["state"] == "draining":
                worker["state"] = "active"
                worker_changed = True
            else:
                raise ValueError(f"worker {machine!r} has an invalid lifecycle state.")
        elif action == "drain":
            if workers[machine]["state"] == "removing":
                workers[machine].pop("removal_operation_id", None)
            workers[machine]["state"] = "draining"
            workers[machine]["state_epoch"] += 1
            workers[machine]["drain_requested_at"] = utc_now()
        elif action == "remove":
            require_activity_writer(cfg.shared_root)
            if can_bind_worker_removal(cfg):
                return begin_worker_removal_locked(cfg, data, machine, terminate_running=terminate_running)
            if has_group_authority_cutover(cfg.shared_root):
                raise RuntimeError("Group authority migration is incomplete; retry after automatic recovery")
            operation_id = new_id()
            workers[machine]["state"] = "draining"
            workers[machine]["state_epoch"] += 1
            workers[machine]["drain_requested_at"] = utc_now()
            data["group"]["worker_set_epoch"] += 1
            data["meta"]["revision"] += 1
            data["meta"]["updated_at"] = utc_now()
            operation_path = active_operation_path(cfg, "group_control", operation_id)
            operation = {
                "meta": {
                    "schema_version": SCHEMA_VERSION,
                    "revision": 1,
                    "created_at": utc_now(),
                    "updated_at": utc_now(),
                    "updated_by": {
                        "actor_type": "cli",
                        "machine_name": cfg.machine_name,
                        "process_id": str(os.getpid()),
                    },
                },
                "group_control": {
                    "operation_id": operation_id,
                    "operation_type": "worker_remove",
                    "group_name": group_name,
                    "machine_name": machine,
                    "state": "converging",
                    "terminate_running": terminate_running,
                    "blockers": [],
                    "created_at": utc_now(),
                    "updated_at": utc_now(),
                    "completed_at": None,
                },
            }
            from ..runtime.group_discovery.discovery import publish_group_locator_for_transition

            publish_group_locator_for_transition(cfg, group_name, "control", "group_operation")
            write_active_operation(cfg, "group_control", operation_id, operation)
            blockers: list[str] = []
            for task_file in iter_json(shared_paths(cfg.shared_root)["tasks"]):
                task = TaskRecord.from_dict(read_json(task_file))
                if task.group_name != group_name:
                    continue
                claim = task.claim_control.get("active_claim") or {}
                if claim.get("machine_name") == machine:
                    if terminate_running:
                        with task_lock(cfg.shared_root, task.task_id):
                            task = load_task(cfg, task.task_id)
                            current_claim = task.claim_control.get("active_claim") or {}
                            if current_claim.get("machine_name") == machine:
                                with record_task_change(cfg, task, "task_cancel"):
                                    task.control.update(
                                        {
                                            "cancellation_requested_at": utc_now(),
                                            "terminate_running": True,
                                            "requested_by": cfg.machine_name,
                                            "cancellation_operation_id": operation_id,
                                        }
                                    )
                                    task.meta["revision"] += 1
                                    task.meta["updated_at"] = utc_now()
                                    save_task(cfg, task)
                    blockers.append(task.task_id)
                if task.state["projection"] == "queued" and task.placement_policy["home_machine"] == machine:
                    blockers.append(task.task_id)
            operation["group_control"]["blockers"] = sorted(set(blockers))
            if blockers:
                operation["group_control"]["state"] = "waiting_ack"
            else:
                workers[machine]["state"] = "removing"
                workers[machine]["state_epoch"] += 1
                workers[machine]["remove_requested_at"] = utc_now()
                operation["group_control"].update({"state": "completed", "completed_at": utc_now()})
            operation["group_control"]["updated_at"] = utc_now()
            atomic_replace(operation_path, operation)
            if operation["group_control"]["state"] == "completed":
                archive_operation(cfg, "group_control", operation_id, operation)
            data["worker_control"] = operation["group_control"]
            data["meta"]["revision"] += 1
            data["meta"]["updated_at"] = utc_now()
            with (
                primary_route_update_transaction(
                    cfg, sorted(set(projection_routes + [("shared", machine), ("home", machine)]))
                ),
                record_group_activity(cfg, data, worker=machine),
            ):
                atomic_replace(path, data)
                sync_primary_ready_group(cfg, group_name, previous_workers=previous_workers)
            return data
        else:
            raise ValueError(f"unknown Worker Set action {action!r}.")
        if not worker_changed:
            return data
        data["group"]["worker_set_epoch"] += 1
        if action in {"add", "set", "resume"} and machine in workers:
            workers[machine]["state_epoch"] = data["group"]["worker_set_epoch"]
        data["meta"]["revision"] += 1
        data["meta"]["updated_at"] = utc_now()
        # Keep borrow admission closed until the candidate projection is published.
        with (
            primary_route_update_transaction(
                cfg, sorted(set(projection_routes + [("shared", machine), ("home", machine)]))
            ),
            record_group_activity(cfg, data, worker=machine),
        ):
            atomic_replace(path, data)
            sync_primary_ready_group(cfg, group_name, previous_workers=previous_workers)
        return data


def add_confirmed_primary_worker(
    cfg: RootConfig,
    group_name: str,
    machine: str,
    plan_id: str,
    *,
    approval_is_current: Callable[[], bool],
) -> Literal["applied", "stale"]:
    """Add a worker from current approval or replay the plan's ready projection."""
    validate_group_name(group_name)
    validate_identifier(machine, "worker_machine")
    validate_identifier(plan_id, "takeover_plan_id")
    root = cfg.shared_root
    with group_record_writer_lock(cfg, group_name):
        if is_group_ready_members_root(cfg):
            assert_group_ready_members_writable(cfg)
        path = group_path(root, group_name)
        if not validate_evidence_path(path, root):
            return "stale"
        original_stat = path.lstat()
        data = read_json(path)
        try:
            visible = group_visibility(root, group_name, data, should_request_repair=False)
        except GroupNotPublished:
            return "stale"
        group = data["group"]
        meta = data.get("meta")
        dispatch_state = group.get("dispatch_state")
        worker_set_epoch = group.get("worker_set_epoch")
        revision = meta.get("revision") if isinstance(meta, dict) else None
        if (
            group.get("name") != group_name
            or dispatch_state not in GROUP_DISPATCH_STATES
            or type(worker_set_epoch) is not int
            or worker_set_epoch < 0
            or type(revision) is not int
            or revision < 0
        ):
            raise RuntimeError(f"Group {group_name!r} has malformed takeover evidence.")
        pending = group.get("pending_submission_commit")
        if pending is not None:
            if not isinstance(pending, dict):
                raise RuntimeError(f"Group {group_name!r} has malformed pending Submission evidence.")
            validate_identifier(pending.get("operation_id"), "pending Submission operation ID")

        workers = group["worker_set"]
        existing = workers.get(machine)
        if existing is not None:
            if existing.get("takeover_plan_id") != plan_id:
                return "stale"
        elif pending is not None or dispatch_state == "paused" or not approval_is_current():
            return "stale"

        def require_current_group_path() -> None:
            if (
                group_path(root, group_name) != path
                or not validate_evidence_path(path, root)
                or not os.path.samestat(path.lstat(), original_stat)
            ):
                raise RuntimeError(f"Group {group_name!r} changed during the confirmed worker addition.")

        # Ready-members synchronization adds candidates for newly visible primary
        # workers. On replay the target is already in truth, but its candidates may be missing.
        previous_workers = {name: worker for name, worker in visible["group"]["worker_set"].items() if name != machine}
        projection_routes = primary_projection_routes_for_group(cfg, group_name)
        routes = sorted(set(projection_routes + [("shared", machine), ("home", machine)]))
        if existing is None:
            worker = new_worker_member(scheduling_role="primary")
            worker.update(takeover_plan_id=plan_id, state_epoch=worker_set_epoch + 1)
            workers[machine] = worker
            group["worker_set_epoch"] = worker_set_epoch + 1
            meta["revision"] = revision + 1
            meta["updated_at"] = utc_now()

        require_current_group_path()
        check_mutation_fence(path)
        activity = record_group_activity(cfg, data, worker=machine) if existing is None else nullcontext()
        with primary_route_update_transaction(cfg, routes), activity:
            if existing is None:
                written = atomic_replace(path, data, before_replace=lambda _stat: require_current_group_path())
                if written is None or not os.path.samestat(path.lstat(), written):
                    raise RuntimeError(f"Group {group_name!r} worker addition could not be verified.")
            else:
                require_current_group_path()
                DurableIO().sync_directory(path.parent, "takeover_group_replay")
            sync_primary_ready_group(cfg, group_name, previous_workers=previous_workers)
        return "applied"


# Certifying a locator revalidates its source receipt and several backing files.
# Prefer sequential Task reads unless the Project is much larger than the Group.
_TASKS_PER_CERTIFIED_RETRY_MEMBER = 64


def _read_retry_task(path: Path) -> TaskRecord | None:
    """Select the same regular Task files through both membership paths."""
    try:
        with open(path, encoding="utf-8", opener=_open_retry_task) as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                return None
            value = json.load(handle)
    except (FileNotFoundError, IsADirectoryError):
        return None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            return None
        raise
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object at {path}.")
    return TaskRecord.from_dict(value)


def _open_retry_task(path: str, flags: int) -> int:
    return os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK)


class _GroupRetryCoverageUnavailable(Exception):
    """The authoritative Task scan is needed for Group retry selection."""


def _covered_group_retry_tasks(cfg: RootConfig, name: str, high_watermark: int) -> Iterator[TaskRecord]:
    if high_watermark == 0:
        return
    try:
        # Sample names only. Large Projects stop as soon as the index is worthwhile.
        threshold = high_watermark * _TASKS_PER_CERTIFIED_RETRY_MEMBER
        with os.scandir(shared_paths(cfg.shared_root)["tasks"]) as entries:
            if next(islice(entries, threshold - 1, threshold), None) is None:
                raise _GroupRetryCoverageUnavailable
        coverage = GroupCoverage(cfg.shared_root, name)
        # Binding rejects legacy namespaces before opening the coverage lock.
        # An absent directory needs a Task scan without initializing coverage.
        if not coverage.directory.is_dir():
            raise _GroupRetryCoverageUnavailable
        status = coverage.status()
        if not status.is_complete or status.tail != high_watermark or status.prefix != high_watermark:
            raise _GroupRetryCoverageUnavailable
        for sequence in range(1, high_watermark + 1):
            member = coverage.read_member(sequence)
            if member.sequence != sequence:
                raise _GroupRetryCoverageUnavailable
            task = _read_retry_task(task_path(cfg.shared_root, member.task_id))
            if task is None:
                # Cleaned Tasks leave their certified membership locators behind.
                continue
            if (
                task.task_id != member.task_id
                or task.group_name != name
                or type(task.group_membership_sequence) is not int
                or task.group_membership_sequence != sequence
                or task.submission_operation_id != member.operation_id
            ):
                raise _GroupRetryCoverageUnavailable
            yield task
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, AttributeError) as exc:
        raise _GroupRetryCoverageUnavailable from exc


def _scan_group_retry_tasks(cfg: RootConfig) -> Iterator[TaskRecord]:
    for task_file in iter_json(shared_paths(cfg.shared_root)["tasks"]):
        task = _read_retry_task(task_file)
        if task is not None:
            yield task


def _select_group_retries(
    cfg: RootConfig, name: str, high_watermark: int, tasks: Iterable[TaskRecord]
) -> tuple[list[_GroupRetrySelection], dict[str, list[str]]]:
    selected: list[_GroupRetrySelection] = []
    skipped: dict[str, list[str]] = {"blocked": [], "orphaned": [], "other": []}
    for task in tasks:
        membership_sequence = task.group_membership_sequence
        if (
            task.group_name != name
            or type(membership_sequence) is not int
            or membership_sequence < 1
            or membership_sequence > high_watermark
        ):
            continue
        projection = task.state["projection"]
        if projection not in {"failed", "blocked"}:
            skipped["other"].append(task.task_id)
            continue
        current_attempt = None
        current_attempt_number = task.attempt_control.get("current_attempt_number")
        current_attempt_id = task.attempt_control.get("current_attempt_id")
        if type(current_attempt_number) is int and current_attempt_number > 0:
            try:
                attempt = AttemptRecord.from_dict(
                    read_json(attempt_path(cfg.shared_root, task.task_id, current_attempt_number))
                )
            except (OSError, KeyError, TypeError, ValueError):
                pass
            else:
                if (
                    attempt.task_id == task.task_id
                    and type(attempt.attempt_number) is int
                    and attempt.attempt_number == current_attempt_number
                    and current_attempt_id in (None, attempt.attempt_id)
                ):
                    current_attempt = attempt

        if projection == "blocked":
            classification = (
                "orphaned" if current_attempt is not None and current_attempt.phase == "orphaned" else "blocked"
            )
            skipped[classification].append(task.task_id)
        elif current_attempt is not None and current_attempt.phase == "failed":
            selected.append(
                _GroupRetrySelection(
                    task_id=task.task_id,
                    group_name=name,
                    membership_sequence=membership_sequence,
                    submission_operation_id=task.submission_operation_id,
                    task_revision=task.meta["revision"],
                    attempt_number=current_attempt.attempt_number,
                    attempt_id=current_attempt.attempt_id,
                    task_attempt_id=current_attempt_id,
                )
            )
        else:
            skipped["other"].append(task.task_id)
    return selected, skipped


def group_retry_failed(cfg: RootConfig, name: str) -> dict[str, Any]:
    """Retry the current failed Tasks in a Group and classify skipped work.

    Group membership is selected under the Group writer fence. Each retry
    revalidates the selected Task revision and Attempt identity under the
    retry transaction's authority locks.
    """
    name = validate_group_name(name) or name
    _finalize_pending_submission_before_group_mutation(cfg, name, group_path(cfg.shared_root, name))

    # Each entry is the authoritative snapshot at one Group revision.  The
    # snapshot keeps retry from expanding to Tasks added after selection and
    # lets a concurrent Task transition be reported as ``other``.
    retried_task_ids: list[str] = []
    with group_record_writer_lock(cfg, name):
        group_data = read_group(cfg.shared_root, name)
        normalize_group_record(group_data)
        group = group_data["group"]
        if group.get("name") != name:
            raise ValueError(f"Group record name does not match requested Group {name!r}.")
        group_revision = group_data["meta"].get("revision")
        if type(group_revision) is not int or group_revision < 1:
            raise ValueError("Group revision is invalid.")
        next_membership_sequence = group.get("next_membership_sequence")
        if type(next_membership_sequence) is not int or next_membership_sequence < 1:
            raise ValueError("Group membership sequence is invalid.")
        membership_high_watermark = next_membership_sequence - 1

        try:
            selected, skipped = _select_group_retries(
                cfg, name, membership_high_watermark, _covered_group_retry_tasks(cfg, name, membership_high_watermark)
            )
        except _GroupRetryCoverageUnavailable:
            selected, skipped = _select_group_retries(
                cfg, name, membership_high_watermark, _scan_group_retry_tasks(cfg)
            )

    for selection in sorted(selected, key=lambda item: item.task_id):
        task_id = selection.task_id
        try:
            retry(cfg, task_id, group_selection=selection)
        except (FileNotFoundError, OSError, KeyError, TypeError, ValueError, RuntimeError):
            # A concurrent transition is deliberately not reclassified as a
            # newly eligible blocked/orphaned Task.
            skipped["other"].append(task_id)
        else:
            # ``retry`` only returns after its own authoritative transition.
            # Keep the result deterministic even if the Task list was not.
            retried_task_ids.append(task_id)

    retried_task_ids.sort()
    for task_ids in skipped.values():
        task_ids.sort()

    return {
        "group": name,
        "retried_task_ids": retried_task_ids,
        "retried_count": len(retried_task_ids),
        "skipped": skipped,
    }
