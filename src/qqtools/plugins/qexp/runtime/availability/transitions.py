"""Durable Task availability transitions for queued placement controls."""

from __future__ import annotations

import os
import time
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

from ...config_types import RootConfig
from ...infrastructure.clock import ClockObservation
from ..authority_lock import authority_locks
from ..events import write_diagnostic_event
from ..group_discovery.task_change_journal import record_task_change
from ..group_namespace import read_group
from ..lease import clock_capability, new_timed_offer_proof, persist_clock_observation, timed_offer_deadline_upper
from ..locks import group_lock, schema_writer_lock, task_lock
from ..operation_store import (
    archive_operation,
    iter_active_operation_paths,
    locate_operation_path,
    operation_exists,
    write_active_operation,
)
from ..paths import shared_paths
from ..ready import (
    commit_ready_publication,
    discard_ready_generation,
    prepare_ready_transition,
    ready_task_projection_issue,
    reserve_ready_generation,
    retire_previous_ready_generation,
)
from ..records import RECORD_SCHEMA_VERSION, TaskRecord, new_id, normalize_group_record, utc_now
from ..store import atomic_replace, read_json
from ..submission_control import SubmissionControlUnavailable, read_submission_state
from ..tasks import load_task, save_task
from . import offer_deadlines

AvailabilityAction = Literal["share_now", "share_after", "keep_local", "manual_offer", "elapsed_offer"]


@dataclass(slots=True)
class AvailabilityTransitionRequest:
    action: AvailabilityAction
    task_id: str
    helper_machines: list[str] | None = None
    after_seconds: int | None = None
    reason: str = "manual"
    operation_id: str | None = None


@dataclass(slots=True)
class AvailabilityTransitionResult:
    action: AvailabilityAction
    task_id: str
    group: str | None
    home_machine: str
    eligible_helper_machines: list[str]
    effective_at: str | None
    resulting_state: str
    idempotent: bool
    operation_id: str
    message: str
    task: TaskRecord

    def to_dict(self) -> dict[str, Any]:
        values = asdict(self)
        values.pop("task")
        return values


def _operation_path(cfg: RootConfig, operation_id: str) -> Path:
    return locate_operation_path(cfg, "availability", operation_id)


def _read_operation(cfg: RootConfig, operation_id: str) -> dict[str, Any]:
    """Read an operation across an active-to-archive transition."""
    path = _operation_path(cfg, operation_id)
    try:
        return read_json(path)
    except FileNotFoundError:
        # archive_operation() publishes the archive before removing active.  A
        # path selected just before that removal can therefore disappear while
        # its terminal record remains available at the stable archive path.
        return read_json(_operation_path(cfg, operation_id))


def _operation_meta(cfg: RootConfig) -> dict[str, Any]:
    now = utc_now()
    return {
        "schema_version": RECORD_SCHEMA_VERSION,
        "revision": 1,
        "created_at": now,
        "updated_at": now,
        "updated_by": {"actor_type": "cli", "machine_name": cfg.machine_name, "process_id": str(os.getpid())},
    }


def _create_operation(
    cfg: RootConfig, request: AvailabilityTransitionRequest, *, operation_id: str | None = None
) -> tuple[str, dict[str, Any]]:
    """Load an existing operation or create it while its Task is locked."""
    operation_id = operation_id or request.operation_id or new_id()
    if operation_exists(cfg, "availability", operation_id):
        return operation_id, _read_operation(cfg, operation_id)
    now = utc_now()
    operation = {
        "meta": _operation_meta(cfg),
        "availability_operation": {
            "operation_id": operation_id,
            "operation_type": request.action,
            "task_id": request.task_id,
            "state": "prepared",
            "requested_by": cfg.machine_name,
            "reason": request.reason,
            "helper_machines": list(request.helper_machines) if request.helper_machines is not None else None,
            "after_seconds": request.after_seconds,
            "created_at": now,
            "updated_at": now,
            "completed_at": None,
            "blocked_reason": None,
            "task_revision_before": None,
            "task_revision_after": None,
            "result": None,
        },
    }
    write_active_operation(cfg, "availability", operation_id, operation)
    return operation_id, operation


def _update_operation(
    cfg: RootConfig,
    operation: dict[str, Any],
    *,
    state: str,
    blocked_reason: str | None = None,
    result: AvailabilityTransitionResult | None = None,
    revision_before: int | None = None,
    revision_after: int | None = None,
) -> None:
    control = operation["availability_operation"]
    control["state"] = state
    control["updated_at"] = utc_now()
    control["blocked_reason"] = blocked_reason
    if revision_before is not None:
        control["task_revision_before"] = revision_before
    if revision_after is not None:
        control["task_revision_after"] = revision_after
    if result is not None:
        control["result"] = result.to_dict()
    if state == "completed":
        control["completed_at"] = control["completed_at"] or utc_now()
    operation["meta"]["revision"] += 1
    operation["meta"]["updated_at"] = utc_now()
    if state == "completed":
        archive_operation(cfg, "availability", control["operation_id"], operation)
    else:
        write_active_operation(cfg, "availability", control["operation_id"], operation)


def clock_evidence(cfg: RootConfig) -> tuple[ClockObservation, datetime, float]:
    capability = clock_capability(cfg)
    if not capability.is_healthy or capability.observation is None:
        raise ValueError("timed sharing requires a healthy clock capability; use immediate share instead.")
    persist_clock_observation(cfg, capability.observation)
    return capability.observation, datetime.now(timezone.utc), time.monotonic()


def elapsed_offer_is_proven(cfg: RootConfig, task: TaskRecord) -> bool:
    proof = task.placement_runtime.get("offer_clock_evidence")
    deadline = task.placement_runtime.get("offer_eligible_at")
    if not isinstance(proof, dict) or not isinstance(deadline, str):
        return False
    try:
        observation, now, monotonic_now = clock_evidence(cfg)
    except ValueError:
        return False
    evaluator_lower = now - timedelta(seconds=observation.bound_at(monotonic_now))
    try:
        deadline_upper = timed_offer_deadline_upper(deadline, proof)
    except (TypeError, ValueError, OverflowError):
        return False
    return evaluator_lower >= deadline_upper


def _cleanup_blocked(cfg: RootConfig, task: TaskRecord) -> bool:
    return bool(
        task.control.get("cleanup_operation_id")
        or task.control.get("cleanup_state")
        or operation_exists(cfg, "cleanup", task.task_id)
    )


def _submission_committed(cfg: RootConfig, task: TaskRecord) -> bool:
    operation_id = task.submission_operation_id
    if not operation_id:
        return False
    try:
        return read_submission_state(cfg, operation_id) == "committed"
    except (FileNotFoundError, SubmissionControlUnavailable):
        return False


def _group_data(cfg: RootConfig, task: TaskRecord) -> dict[str, Any] | None:
    if not task.group_name:
        return None
    group = read_group(cfg.shared_root, task.group_name)
    normalize_group_record(group)
    return group


def _validate_elapsed_evaluator(cfg: RootConfig, task: TaskRecord, group: dict[str, Any] | None) -> None:
    """Require the evaluator to be the home or an active Group worker."""
    home = task.placement_policy["home_machine"]
    if cfg.machine_name == home:
        if group is not None:
            worker = group["group"]["worker_set"].get(home)
            if not worker or worker.get("state") not in {"active", "draining"}:
                raise ValueError(f"Task home machine {home!r} is not an active or draining Group worker.")
        return
    if group is None:
        raise ValueError(
            f"Task {task.task_id!r} is local-only because it does not belong to a Group. "
            "Submit the work to a Group to let other machines help."
        )
    worker = group["group"]["worker_set"].get(cfg.machine_name)
    if not worker or worker.get("state") != "active":
        raise ValueError(f"elapsed offer evaluator {cfg.machine_name!r} is not an active Group worker.")


def _group_cancel_blocked(group: dict[str, Any], task: TaskRecord) -> bool:
    sequence = task.group_membership_sequence or 0
    for barrier in group["group"].get("cancellation_barriers", []):
        if sequence <= barrier.get("membership_high_watermark", 0):
            return True
    return False


def _validate_common(cfg: RootConfig, task: TaskRecord, group: dict[str, Any] | None) -> None:
    if _cleanup_blocked(cfg, task):
        raise ValueError(f"Task {task.task_id!r} is being cleaned and cannot change placement.")
    if task.state["projection"] != "queued" or task.claim_control.get("active_claim"):
        raise ValueError("placement can only change while a Task is queued and unclaimed.")
    if task.control.get("cancellation_requested_at") or task.control.get("cancellation_operation_id"):
        raise ValueError("cancelled Tasks cannot change placement.")
    if not _submission_committed(cfg, task):
        raise ValueError("placement can only change after Task submission is committed.")
    if group is None:
        return
    if group["group"].get("pending_submission_commit"):
        raise ValueError(f"Group {task.group_name!r} has a pending submission commit.")
    if _group_cancel_blocked(group, task):
        raise ValueError(f"Group {task.group_name!r} is being cancelled.")
    home = task.placement_policy["home_machine"]
    worker = group["group"]["worker_set"].get(home)
    # Existing queued work must be offerable while its home drains, otherwise
    # the documented removal blocker cannot be resolved through placement.
    if not worker or worker.get("state") not in {"active", "draining"}:
        raise ValueError(f"Task home machine {home!r} is not an active or draining Group worker.")


def _normalize_helpers(
    task: TaskRecord, group: dict[str, Any] | None, helper_machines: list[str] | None
) -> str | list[str]:
    if helper_machines is None:
        return "group"
    if len(set(helper_machines)) != len(helper_machines):
        raise ValueError("shared helper machines must be unique.")
    home = task.placement_policy["home_machine"]
    if home in helper_machines:
        raise ValueError("the home machine is already eligible and cannot be listed as a helper.")
    if group is None:
        raise ValueError(
            f"Task {task.task_id!r} is local-only because it does not belong to a Group. "
            "Submit the work to a Group to let other machines help."
        )
    workers = group["group"]["worker_set"]
    invalid = [machine for machine in helper_machines if workers.get(machine, {}).get("state") != "active"]
    if invalid:
        raise ValueError(f"shared helpers are not active Group workers: {invalid}")
    return list(helper_machines) if helper_machines else "group"


def _eligible_helpers(task: TaskRecord, group: dict[str, Any] | None) -> list[str]:
    if group is None:
        return []
    home = task.placement_policy["home_machine"]
    fallback = task.placement_policy.get("fallback_constraint", "group")
    workers = group["group"]["worker_set"]
    if fallback == "group":
        return sorted(
            machine for machine, worker in workers.items() if machine != home and worker.get("state") == "active"
        )
    return sorted(
        machine for machine in fallback if machine != home and workers.get(machine, {}).get("state") == "active"
    )


def _is_same_immediate_share(task: TaskRecord, group: dict[str, Any] | None, helper_machines: list[str] | None) -> bool:
    fallback = _normalize_helpers(task, group, helper_machines)
    return (
        task.placement_policy.get("sharing_mode") == "spillover"
        and task.placement_policy.get("fallback_constraint") == fallback
        and task.placement_runtime.get("queue_scope") == "shared"
    )


def _result_message(
    action: AvailabilityAction, task: TaskRecord, group: dict[str, Any] | None, effective_at: str | None
) -> str:
    if action == "keep_local":
        return f"Task {task.task_id} is now restricted to its home machine {task.placement_policy['home_machine']}."
    if action == "share_after":
        return (
            f"Task {task.task_id} will stay on {task.placement_policy['home_machine']} until "
            f"{effective_at}, then become available to eligible Group workers."
        )
    group_name = task.group_name or ""
    suffix = ""
    if group is not None and group["group"].get("dispatch_state") == "paused":
        suffix = " The Group is paused, so workers can claim it after the Group resumes."
    return f"Task {task.task_id} is now available to eligible workers in Group {group_name}.{suffix}"


def _make_result(
    action: AvailabilityAction, task: TaskRecord, group: dict[str, Any] | None, operation_id: str, *, idempotent: bool
) -> AvailabilityTransitionResult:
    effective_at = (
        task.placement_runtime.get("offer_eligible_at")
        if action == "share_after"
        else task.placement_runtime.get("offered_at")
    )
    if action == "keep_local":
        effective_at = task.placement_runtime.get("queued_home_at")
    return AvailabilityTransitionResult(
        action=action,
        task_id=task.task_id,
        group=task.group_name,
        home_machine=task.placement_policy["home_machine"],
        eligible_helper_machines=_eligible_helpers(task, group),
        effective_at=effective_at,
        resulting_state=task.placement_runtime["queue_scope"],
        idempotent=idempotent,
        operation_id=operation_id,
        message=_result_message(action, task, group, effective_at),
        task=task,
    )


def _completed_operation_result(
    cfg: RootConfig,
    request: AvailabilityTransitionRequest,
    operation_id: str,
    operation: dict[str, Any],
    task: TaskRecord,
    group: dict[str, Any] | None,
) -> AvailabilityTransitionResult | None:
    """Return a verified idempotent result for an operation another writer completed."""
    control = operation.get("availability_operation", {})
    if control.get("state") != "completed":
        return None
    if (
        control.get("operation_id") != operation_id
        or control.get("operation_type") != request.action
        or control.get("task_id") != request.task_id
    ):
        raise ValueError("availability operation identity does not match the request.")
    result = control.get("result")
    if not isinstance(result, dict) or result.get("action") != request.action or result.get("task_id") != task.task_id:
        raise RuntimeError("completed availability operation does not match Task truth.")
    projection_issue = ready_task_projection_issue(cfg, task.task_id)
    if projection_issue is not None:
        raise RuntimeError("completed availability operation has an invalid ready marker: " + projection_issue)
    if result.get("resulting_state") != task.placement_runtime.get("queue_scope"):
        revision_after = control.get("task_revision_after")
        group_name = result.get("group")
        home_machine = result.get("home_machine")
        helper_machines = result.get("eligible_helper_machines")
        effective_at = result.get("effective_at")
        resulting_state = result.get("resulting_state")
        message = result.get("message")
        if (
            not isinstance(revision_after, int)
            or task.meta["revision"] <= revision_after
            or task.placement_runtime.get("availability_operation_id") == operation_id
            or group_name is not None
            and not isinstance(group_name, str)
            or not isinstance(home_machine, str)
            or not isinstance(helper_machines, list)
            or not all(isinstance(machine, str) for machine in helper_machines)
            or effective_at is not None
            and not isinstance(effective_at, str)
            or not isinstance(resulting_state, str)
            or not isinstance(message, str)
        ):
            raise RuntimeError("completed availability operation does not match Task truth.")
        # A later availability operation changed Task truth.  Replaying this
        # completed operation must return its historical result, never apply it
        # again over that later transition.
        return AvailabilityTransitionResult(
            action=request.action,
            task_id=task.task_id,
            group=group_name,
            home_machine=home_machine,
            eligible_helper_machines=helper_machines,
            effective_at=effective_at,
            resulting_state=resulting_state,
            idempotent=True,
            operation_id=operation_id,
            message=message,
            task=task,
        )
    return _make_result(request.action, task, group, operation_id, idempotent=True)


def _write_audit_event(
    cfg: RootConfig, result: AvailabilityTransitionResult, before: dict[str, Any], clock_proof: dict[str, Any] | None
) -> None:
    timestamp = utc_now()
    day = timestamp[:10]
    event = {
        "event_id": result.operation_id,
        "event_type": "task_availability_changed",
        "task_id": result.task_id,
        "machine_name": cfg.machine_name,
        "timestamp": timestamp,
        "details": {
            "action": result.action,
            "operation_id": result.operation_id,
            "before": before,
            "after": {
                "placement_policy": result.task.placement_policy,
                "placement_runtime": result.task.placement_runtime,
            },
            "clock_evidence": clock_proof,
        },
    }
    atomic_replace(shared_paths(cfg.shared_root)["events"] / day / f"{result.operation_id}.json", event)


def _same_delayed_share(task: TaskRecord, fallback: str | list[str], after_seconds: int | None) -> bool:
    return (
        task.placement_policy.get("sharing_mode") == "spillover"
        and task.placement_policy.get("fallback_constraint") == fallback
        and task.placement_policy.get("offer_after_seconds") == after_seconds
        and task.placement_runtime.get("queue_scope") == "home"
        and bool(task.placement_runtime.get("offer_eligible_at"))
        and bool(task.placement_runtime.get("offer_clock_evidence"))
    )


def apply_availability_transition(
    cfg: RootConfig, request: AvailabilityTransitionRequest
) -> AvailabilityTransitionResult:
    from ..project_format import is_ranked_queue_project

    if is_ranked_queue_project(cfg):
        raise ValueError(
            "Legacy task availability transitions (sharing_mode/offer_after) are retired on ranked-queue-v1 Projects. "
            "Use `qexp task placement set` instead."
        )
    if request.after_seconds is not None and request.after_seconds < 0:
        raise ValueError("Offer delay must be non-negative.")
    operation_id = request.operation_id or new_id()
    initial = load_task(cfg, request.task_id)
    lock_group = initial.group_name
    target_scope = "shared" if request.action in {"share_now", "manual_offer", "elapsed_offer"} else "home"
    ready_reference = None
    is_ready_committed = False
    operation: dict[str, Any] | None = None
    try:
        with ExitStack() as stack:
            stack.enter_context(schema_writer_lock(cfg, require_narrow=True))
            if lock_group:
                stack.enter_context(group_lock(cfg.shared_root, lock_group))
            stack.enter_context(task_lock(cfg.shared_root, request.task_id))
            task = load_task(cfg, request.task_id)
            group = _group_data(cfg, task)
            # Cross-home indexes contain advisory records from unrelated Groups.
            # Reject new unauthorized probes without creating blocked journals;
            # existing completed operations retain their replay path below.
            if request.action == "elapsed_offer" and not operation_exists(cfg, "availability", operation_id):
                _validate_elapsed_evaluator(cfg, task, group)
            operation_id, operation = _create_operation(cfg, request, operation_id=operation_id)
            completed = _completed_operation_result(cfg, request, operation_id, operation, task, group)
            if completed is not None:
                return completed
            if request.action == "elapsed_offer":
                _validate_elapsed_evaluator(cfg, task, group)
                if not elapsed_offer_is_proven(cfg, task):
                    result = _make_result(request.action, task, group, operation_id, idempotent=True)
                    offer_deadlines.sync_deadline_index(cfg, task)
                    _update_operation(cfg, operation, state="completed", result=result)
                    return result
            if request.action == "share_now" and task.group_name is None:
                raise ValueError(
                    f"Task {task.task_id!r} is local-only because it does not belong to a Group. "
                    "Submit the work to a Group to let other machines help."
                )
            if (
                request.action in {"manual_offer", "elapsed_offer"}
                and task.placement_policy["sharing_mode"] != "spillover"
            ):
                raise ValueError(
                    "Private Tasks cannot be offered to shared workers. "
                    "Use 'qexp task availability set TASK_ID --sharing spillover'."
                )
            _validate_common(cfg, task, group)
            before = {
                "placement_policy": dict(task.placement_policy),
                "placement_runtime": dict(task.placement_runtime),
            }
            revision_before = task.meta["revision"]
            idempotent = False
            clock_proof = None
            if request.action == "keep_local":
                idempotent = (
                    task.placement_policy["sharing_mode"] == "private"
                    and task.placement_runtime["queue_scope"] == "home"
                    and not task.placement_runtime.get("offer_eligible_at")
                )
                if not idempotent:
                    task.placement_policy.update(
                        {"sharing_mode": "private", "fallback_constraint": "group", "offer_after_seconds": None}
                    )
                    task.placement_runtime.update(
                        {
                            "queue_scope": "home",
                            "queued_home_at": utc_now(),
                            "offer_eligible_at": None,
                            "offer_clock_evidence": None,
                            "offered_at": None,
                            "offer_reason": None,
                            "offered_by": cfg.machine_name,
                            "availability_operation_id": operation_id,
                        }
                    )
            elif request.action == "share_after":
                if task.group_name is None:
                    raise ValueError(
                        f"Task {task.task_id!r} is local-only because it does not belong to a Group. "
                        "Submit the work to a Group to let other machines help."
                    )
                if task.placement_runtime["queue_scope"] != "home":
                    raise ValueError(
                        "--offer-after requires a home-queued Task. "
                        "Use 'qexp task availability set TASK_ID --sharing private' first."
                    )
                fallback = _normalize_helpers(task, group, request.helper_machines)
                idempotent = _same_delayed_share(task, fallback, request.after_seconds)
                if not idempotent:
                    observation, wall_now, monotonic_now = clock_evidence(cfg)
                    deadline, clock_proof = new_timed_offer_proof(
                        observation,
                        request.after_seconds or 0,
                        wall_now=wall_now,
                        monotonic_now=monotonic_now,
                    )
                    task.placement_policy.update(
                        {
                            "sharing_mode": "spillover",
                            "fallback_constraint": fallback,
                            "offer_after_seconds": request.after_seconds,
                        }
                    )
                    task.placement_runtime.update(
                        {
                            "queue_scope": "home",
                            "queued_home_at": utc_now(),
                            "offer_eligible_at": deadline,
                            "offer_clock_evidence": clock_proof,
                            "offered_at": None,
                            "offer_reason": None,
                            "offered_by": cfg.machine_name,
                            "availability_operation_id": operation_id,
                        }
                    )
            else:
                if request.action == "share_now":
                    idempotent = _is_same_immediate_share(task, group, request.helper_machines)
                    fallback = _normalize_helpers(task, group, request.helper_machines)
                    task.placement_policy["sharing_mode"] = "spillover"
                    task.placement_policy["fallback_constraint"] = fallback
                else:
                    idempotent = (
                        task.placement_runtime["queue_scope"] == "shared"
                        and task.placement_policy["sharing_mode"] == "spillover"
                    )
                if not idempotent:
                    task.placement_policy["offer_after_seconds"] = None
                    task.placement_runtime.update(
                        {
                            "queue_scope": "shared",
                            "offer_eligible_at": None,
                            "offer_clock_evidence": None,
                            "offered_at": utc_now(),
                            "offer_reason": request.reason,
                            "offered_by": cfg.machine_name,
                            "availability_operation_id": operation_id,
                        }
                    )
            if not idempotent:
                reserved_generation = task.ready_generation + 1
                with record_task_change(
                    cfg,
                    task,
                    "availability",
                    details={
                        "reserved_generation": reserved_generation,
                        "availability_operation_id": operation_id,
                    },
                ):
                    try:
                        ready_reference = reserve_ready_generation(
                            cfg,
                            task.task_id,
                            reserved_generation,
                            target_scope,
                            task.placement_policy["home_machine"],
                        )
                    except RuntimeError as exc:
                        if "already has an in-progress writer" not in str(exc):
                            raise
                        task = load_task(cfg, request.task_id)
                        group = _group_data(cfg, task)
                        operation = _read_operation(cfg, operation_id)
                        completed = _completed_operation_result(cfg, request, operation_id, operation, task, group)
                        if completed is None:
                            raise
                        return completed
                    old_generation, _ = prepare_ready_transition(
                        cfg,
                        task,
                        f"availability_{request.action}",
                        reference=ready_reference,
                    )
                    task.meta["revision"] += 1
                    task.meta["updated_at"] = utc_now()
                    save_task(cfg, task)
                    is_ready_committed = True
                    commit_ready_publication(cfg, task)
                    retire_previous_ready_generation(cfg, old_generation, task)
            offer_deadlines.sync_deadline_index(cfg, task)
            result = _make_result(request.action, task, group, operation_id, idempotent=idempotent)
            _write_audit_event(cfg, result, before, clock_proof)
            _update_operation(
                cfg,
                operation,
                state="completed",
                result=result,
                revision_before=revision_before,
                revision_after=task.meta["revision"],
            )
            return result
    except Exception as exc:
        if operation is None:
            raise
        if operation.get("availability_operation", {}).get("state") == "completed":
            raise
        try:
            current = load_task(cfg, request.task_id)
            if current.placement_runtime.get("availability_operation_id") == operation_id:
                control = operation["availability_operation"]
                control["state"] = "prepared"
                control["blocked_reason"] = None
                control["updated_at"] = utc_now()
                operation["meta"]["revision"] += 1
                operation["meta"]["updated_at"] = utc_now()
                atomic_replace(_operation_path(cfg, operation_id), operation)
            else:
                _update_operation(cfg, operation, state="blocked", blocked_reason=str(exc))
        except Exception:
            _update_operation(cfg, operation, state="blocked", blocked_reason=str(exc))
        raise
    finally:
        if ready_reference is not None and not is_ready_committed:
            # A Task rename may have committed before its durability call raised.
            # Re-read authoritative truth under the full writer fence before deleting
            # a reserved generation; uncertain reads retain the marker for recovery.
            try:
                with authority_locks(cfg, initial):
                    try:
                        current_task = load_task(cfg, request.task_id)
                    except FileNotFoundError:
                        current_task = None
                    if current_task is None or current_task.ready_generation != ready_reference.generation:
                        discard_ready_generation(cfg, ready_reference.task_id, ready_reference.generation)
            except (OSError, KeyError, TypeError, ValueError, RuntimeError):
                pass


def reconcile_availability_operations(
    cfg: RootConfig,
    *,
    limit: int = 64,
    cursor: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    if type(limit) is not int or limit <= 0:
        raise ValueError("limit must be a positive integer.")
    reconciled: list[dict[str, Any]] = []
    for path in iter_active_operation_paths(cfg, "availability", limit=limit, cursor=cursor):
        control: dict[str, Any] = {}
        try:
            operation = _read_operation(cfg, path.stem)
            control = operation.get("availability_operation", {})
            if control.get("state") not in {"prepared", "blocked"}:
                continue
            if control.get("state") == "blocked" and control.get("blocked_reason"):
                # Keep unresolved blocked truth in the active lane until a
                # durable maintenance intervention/retirement protocol owns
                # its handoff. Archiving here creates a crash window in which
                # neither active discovery nor the audit descriptor records it.
                reconciled.append(
                    {
                        "operation_id": control["operation_id"],
                        "state": "blocked",
                        "blocked_reason": control["blocked_reason"],
                    }
                )
                continue
            request = AvailabilityTransitionRequest(
                action=control["operation_type"],
                task_id=control["task_id"],
                helper_machines=control.get("helper_machines"),
                after_seconds=control.get("after_seconds"),
                reason=control.get("reason") or "manual",
                operation_id=control["operation_id"],
            )
            result = apply_availability_transition(cfg, request)
            reconciled.append(result.to_dict())
        except Exception as exc:
            operation_id = control.get("operation_id") or path.stem
            write_diagnostic_event(
                cfg,
                "availability_operation_reconcile_failed",
                task_id=control.get("task_id"),
                details={
                    "operation_id": operation_id,
                    "reason": str(exc),
                },
            )
            reconciled.append(
                {
                    "operation_id": operation_id,
                    "state": "blocked",
                    "blocked_reason": "availability_reconcile_failed",
                }
            )
    return reconciled
