"""Unified transactional supersession for active holder_bound Attempts."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from ..config_types import RootConfig
from .admission_contexts import LockedMutationContext, WriteHandle
from .authority_lock import authority_locks
from .claims import archive_claim
from .gather import unlink_gather_slot_if_matches
from .group_discovery.changes import record_task_change
from .locks import gather_slot_lock
from .mutation_cleanup import clear_after_attempt
from .mutation_contracts import PublicationOutcome, TaskTransitionKind, TruthOutcome
from .mutation_coordinator import MutationCoordinator, TruthCommitSession, TruthWriteStep
from .operation_store import has_cleanup_operation, is_cleanup_blocked
from .paths import attempt_path
from .rank_authority import allocate_back
from .ready_v3 import ReadyV3StorageError, task_is_ready_v3_indexable
from .records import AttemptRecord, TaskRecord, utc_now, validate_identifier
from .scheduling_mutations import reorder_task_rank, reset_task_for_retry, retire_task_scheduling
from .store import atomic_replace, read_json
from .supersession import (
    has_supersession_annotation,
    inspect_supersession_event,
    resolve_supersession_receipt,
    supersession_annotation,
    supersession_operation_id,
    supersession_target_state,
)
from .tasks import load_task, save_task
from .terminal_commit import TaskLifecycleEvent, _duration_ms
from .terminal_evidence import canonical_attempt_number

SUPERSESSION_WARNING = (
    "The old process may still be running and may continue external output writes; duplicate execution is possible."
)


def _supersession_observation(attempt: AttemptRecord) -> dict[str, Any]:
    """Keep a bounded summary of the Attempt evidence visible at supersession."""
    process = attempt.process
    result = attempt.result
    timestamps = attempt.timestamps
    return {
        "phase": attempt.phase,
        "process": {
            key: process.get(key)
            for key in (
                "wrapper_pid",
                "wrapper_start_time_ticks",
                "process_group_id",
                "process_group_start_time_ticks",
            )
        },
        "result": {key: result.get(key) for key in ("exit_code", "signal", "category", "reason")},
        "timestamps": {
            key: timestamps.get(key)
            for key in (
                "launch_authorized_at",
                "process_created_at",
                "running_at",
                "orphaned_at",
                "recovered_at",
                "finished_at",
            )
        },
    }


def _validate_active_supersession(
    task: TaskRecord,
    requested_attempt_id: str,
    attempt: AttemptRecord,
    *,
    target_state: Literal["queued", "cancelled"],
) -> tuple[int, int]:
    """Validate the exact active durable ownership eligible for supersession."""
    if task.state.get("projection") != "running":
        raise ValueError("attempt supersession requires a running Task.")
    current_id = task.attempt_control.get("current_attempt_id")
    current_number = task.attempt_control.get("current_attempt_number")
    if current_id != requested_attempt_id:
        raise ValueError("--supersede-attempt must match the current Attempt ID.")
    if type(current_number) is not int or current_number < 1:
        raise ValueError("Task has no valid current Attempt number for supersession.")
    claim = task.claim_control.get("active_claim")
    if not isinstance(claim, dict):
        raise ValueError("attempt supersession requires an exact current active claim.")
    if claim.get("attempt_id") != requested_attempt_id:
        raise ValueError("--supersede-attempt must match the current active claim Attempt ID.")
    if claim.get("attempt_number") != current_number:
        raise ValueError("active claim and current Attempt number conflict.")
    if attempt.task_id != task.task_id or attempt.attempt_id != requested_attempt_id:
        raise ValueError("current Attempt identity does not match --supersede-attempt.")
    if attempt.attempt_number != current_number:
        raise ValueError("current Attempt number does not match the active claim.")
    if attempt.phase not in {"starting", "running"}:
        if attempt.phase == "claimed":
            raise ValueError("pre-launch claimed Attempts cannot be superseded.")
        raise ValueError(f"Attempt phase {attempt.phase!r} cannot be superseded.")
    if claim.get("authority_mode") != "holder_bound" or attempt.authority_mode != "holder_bound":
        raise ValueError("attempt supersession requires holder_bound ownership on the claim and Attempt.")
    token = claim.get("fencing_token")
    if type(token) is not int or token < 1:
        raise ValueError("active claim has an invalid fencing token.")
    if attempt.current_fencing_token != token:
        raise ValueError("active claim and Attempt fencing tokens conflict.")
    machine_name = claim.get("machine_name")
    if not isinstance(machine_name, str) or not machine_name or attempt.machine_name != machine_name:
        raise ValueError("active claim and Attempt machine identities conflict.")
    reservation_id = claim.get("reservation_id")
    if not isinstance(reservation_id, str) or not reservation_id or attempt.reservation_id != reservation_id:
        raise ValueError("active claim and Attempt reservation identities conflict.")
    if claim.get("claim_id") not in {None, requested_attempt_id}:
        raise ValueError("active claim identity evidence conflicts with the current Attempt.")
    if claim.get("launch_state") not in {"starting", "running"}:
        raise ValueError("active claim is not in a starting or running launch state.")
    launch_id = claim.get("launch_id")
    if not isinstance(launch_id, str) or not launch_id:
        raise ValueError("active claim is missing its durable launch identity.")
    ownership_transition = claim.get("ownership_transition")
    if ownership_transition is not None:
        if not isinstance(ownership_transition, dict):
            raise ValueError("active claim ownership transition evidence is malformed.")
        if any(
            ownership_transition.get(field) != expected
            for field, expected in (
                ("task_id", task.task_id),
                ("attempt_id", requested_attempt_id),
                ("attempt_number", current_number),
                ("fencing_token", token),
                ("machine_name", machine_name),
                ("reservation_id", reservation_id),
                ("launch_id", launch_id),
                ("target_authority_mode", "holder_bound"),
            )
        ):
            raise ValueError("active claim ownership transition identity conflicts with the Attempt.")
        if not isinstance(ownership_transition.get("source_active_lease_evidence"), dict):
            raise ValueError("active claim ownership transition lease evidence is malformed.")
    authorization = attempt.authorization
    if not isinstance(authorization, dict):
        raise ValueError("Attempt authorization evidence is malformed.")
    if authorization.get("launch_id") != launch_id:
        raise ValueError("active claim and Attempt launch identities conflict.")
    lease = attempt.lease
    if not isinstance(lease, dict) or lease.get("expires_at") is not None or lease.get("clock_evidence") is not None:
        raise ValueError("holder_bound Attempt contains conflicting lease evidence.")
    if any(
        claim.get(key) is not None
        for key in ("clock_error_bound_seconds", "clock_provider", "clock_observation_id", "lease_expires_at")
    ):
        raise ValueError("holder_bound claim contains conflicting lease evidence.")
    if authorization.get("ownership_superseded") is not None:
        raise ValueError("active Attempt already contains conflicting supersession evidence.")
    if (
        not isinstance(attempt.process, dict)
        or not isinstance(attempt.result, dict)
        or not isinstance(attempt.timestamps, dict)
    ):
        raise ValueError("Attempt observation evidence is malformed.")
    if not isinstance(attempt.termination, dict):
        raise ValueError("Attempt termination evidence is malformed.")
    if (
        not isinstance(attempt.token_history, list)
        or any(type(value) is not int or value < 1 for value in attempt.token_history)
        or token not in attempt.token_history
    ):
        raise ValueError("Attempt token history is malformed or conflicts with the active claim.")
    if not {"expires_at", "clock_evidence"}.issubset(lease):
        raise ValueError("holder_bound Attempt lease evidence is incomplete.")
    if any(attempt.result.get(key) is not None for key in ("exit_code", "signal", "category", "reason")):
        raise ValueError("active Attempt contains conflicting terminal result evidence.")
    if target_state == "queued":
        has_cancel_intent = (
            task.control.get("cancellation_requested_at") is not None
            or task.control.get("cancellation_operation_id") is not None
            or task.control.get("terminate_running") is True
        )
        if has_cancel_intent:
            raise ValueError(
                "Task has unresolved cancellation or termination control. "
                f"Run 'qexp cancel {task.task_id} --supersede-attempt {requested_attempt_id}' instead."
            )
        if any(
            attempt.termination.get(key) is not None
            for key in ("requested_by_operation_id", "requested_at", "acknowledged_at", "result")
        ):
            raise ValueError("Attempt has unresolved termination evidence.")
        if any(
            claim.get(key) is not None
            for key in ("termination_decision_id", "termination_decision_token", "termination_committed_at")
        ):
            raise ValueError("active claim has unresolved termination evidence.")
        if any(
            task.control.get(key) is not None and task.control.get(key) is not False
            for key in (
                "termination_acknowledged_at",
                "termination_result",
                "removal_operation_id",
                "removal_state",
            )
        ):
            raise ValueError("Task has unresolved cancellation or termination control.")
    else:
        if any(attempt.termination.get(key) is not None for key in ("acknowledged_at", "result")):
            raise ValueError("Attempt already has acknowledged termination evidence.")
        if any(
            task.control.get(key) is not None and task.control.get(key) is not False
            for key in ("termination_acknowledged_at", "termination_result", "removal_operation_id", "removal_state")
        ):
            raise ValueError("Task has acknowledged termination or active removal control.")
    fencing_epoch = task.claim_control.get("fencing_epoch")
    if type(fencing_epoch) is not int or fencing_epoch != token:
        raise ValueError("Task fencing epoch conflicts with the active Attempt.")
    attempt_revision = attempt.meta.get("revision") if isinstance(attempt.meta, dict) else None
    if type(attempt_revision) is not int or attempt_revision < 0:
        raise ValueError("Attempt metadata revision is malformed.")
    return current_number, token


def _project_supersession_annotation(cfg: RootConfig, task_id: str, receipt: dict[str, Any]) -> None:
    """Atomically add only the matching ownership annotation to historical truth."""
    path = attempt_path(cfg.shared_root, task_id, receipt["attempt_number"])
    try:
        stored = read_json(path)
    except FileNotFoundError as exc:
        raise ValueError("historical Attempt is missing; cannot repair supersession evidence.") from exc
    try:
        attempt = AttemptRecord.from_dict(stored)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError("historical Attempt is malformed; cannot repair supersession evidence.") from exc
    if has_supersession_annotation(attempt, task_id, receipt):
        return
    attempt.authorization["supersession_receipt"] = dict(receipt)
    attempt.authorization["ownership_superseded"] = supersession_annotation(receipt)
    if not isinstance(attempt.meta, dict) or type(attempt.meta.get("revision")) is not int:
        raise ValueError("historical Attempt metadata is malformed.")
    attempt.meta["revision"] += 1
    attempt.meta["updated_at"] = utc_now()
    if atomic_replace(path, attempt.to_dict()) is None:
        raise OSError("historical Attempt supersession projection durability is unknown.")


def _emit_supersession_event(cfg: RootConfig, receipt: dict[str, Any]) -> None:
    """Publish one deterministic audit event and repair it idempotently on replay."""
    path, event, exists = inspect_supersession_event(cfg.shared_root, receipt)
    if exists:
        return
    if atomic_replace(path, event) is None:
        raise OSError("supersession audit event durability is unknown.")


def queue_retry_locked(
    cfg: RootConfig,
    before: TaskRecord,
    *,
    orphan: AttemptRecord | None = None,
    receipt: dict[str, Any] | None = None,
    on_before_commit: Callable[[], None] | None = None,
    wrap_committed_index_error: Callable[[Exception], Exception] | None = None,
) -> TaskRecord:
    """Prepare and commit one queued retry successor under the original authority locks."""
    task = TaskRecord.from_dict(before.to_dict())
    task.claim_control["active_claim"] = None
    task.attempt_control["current_attempt_id"] = None
    task.control.update(
        cancellation_requested_at=None,
        cancellation_operation_id=None,
        terminate_running=False,
        requested_by=None,
        termination_acknowledged_at=None,
        termination_result=None,
    )
    reason = None
    if receipt is not None:
        task.attempt_control["last_supersession"] = receipt
        reason = "attempt_superseded_by_retry"
    elif orphan is not None:
        reason = "orphan_superseded_by_retry"
    if reason is not None:
        task.claim_control["fencing_epoch"] += 1
    task.state = {"projection": "queued", "reason": reason}
    reset_task_for_retry(task)
    details = {"reserved_generation": task.ready_generation, "placement": task.placement}
    if receipt is not None:
        details.update({key: receipt[key] for key in ("operation_id", "attempt_id", "attempt_number", "fencing_token")})
        details["transition"] = reason

    locked_ctx = LockedMutationContext(cfg, lock_scope=(f"task:{task.task_id}",))
    coordinator = MutationCoordinator(cfg)
    plan = coordinator.plan_transition(
        WriteHandle(cfg), TaskTransitionKind.ORDINARY_QUEUE_CONTROL, current_tasks=[task]
    )

    def commit(session: TruthCommitSession) -> None:
        fence = locked_ctx.fence.before_write if locked_ctx.fence is not None else None
        (rank,) = session.perform_write("allocate_rank_back", lambda: allocate_back(cfg, count=1, mutation_fence=fence))
        reorder_task_rank(task, rank, bump_ready_generation=False)
        task.meta["revision"] += 1
        task.meta["updated_at"] = utc_now()
        session.perform_write("save_task", lambda: save_task(cfg, task))

    prepared = coordinator.prepare_locked(locked_ctx, plan, planned_after_tasks=[task])
    commit_started = False
    try:
        details["ready_v3_op_id"] = prepared.op_id
        with record_task_change(cfg, before, "retry", details=details):
            if receipt is not None:
                archive_claim(cfg, task.task_id, before.claim_control["active_claim"], "attempt_superseded_by_retry")
            elif on_before_commit is not None:
                on_before_commit()
            commit_started = True
            truth = coordinator.commit_truth(locked_ctx, prepared, commit_fn=commit)
            publication = coordinator.publish_locked(locked_ctx, prepared, truth)
            _, clear_error = coordinator.clear_intent(locked_ctx, prepared.op_id, truth.outcome, publication.outcome)
            if truth.error is not None:
                raise truth.error
            index_error = publication.error if publication.error is not None else clear_error
            if index_error is not None:
                if (
                    truth.outcome is TruthOutcome.COMMITTED
                    and wrap_committed_index_error is not None
                    and isinstance(index_error, (OSError, ReadyV3StorageError))
                ):
                    raise wrap_committed_index_error(index_error) from index_error
                raise index_error
    finally:
        if not commit_started:
            coordinator.clear_intent(
                locked_ctx, prepared.op_id, TruthOutcome.DEFINITELY_NOT_COMMITTED, PublicationOutcome.NOT_PUBLISHED
            )
    return task


def _cancel_superseded_locked(
    cfg: RootConfig,
    before: TaskRecord,
    attempt: AttemptRecord,
    receipt: dict[str, Any],
) -> tuple[TaskRecord, TaskLifecycleEvent]:
    """Commit Task cancellation superseding an active holder_bound Attempt under authority locks."""
    task = TaskRecord.from_dict(before.to_dict())
    task.claim_control["active_claim"] = None
    task.claim_control["fencing_epoch"] += 1
    task.attempt_control["current_attempt_id"] = None
    task.attempt_control["last_supersession"] = receipt
    task.control["terminate_running"] = False
    if not task.control.get("cancellation_requested_at"):
        task.control["cancellation_requested_at"] = receipt["timestamp"]
    if not task.control.get("requested_by"):
        task.control["requested_by"] = cfg.machine_name
    task.control["termination_acknowledged_at"] = None
    task.control["termination_result"] = None
    task.state = {"projection": "cancelled", "reason": "attempt_superseded_by_cancel"}
    retire_task_scheduling(task)
    task.meta["revision"] += 1
    task.meta["updated_at"] = receipt["timestamp"]

    details = {
        "terminate_running": False,
        "expected_effect": "task_cancel",
        "transition": "attempt_superseded_by_cancel",
        **{key: receipt[key] for key in ("operation_id", "attempt_id", "attempt_number", "fencing_token")},
    }
    with record_task_change(cfg, before, "task_cancel", details=details):
        archive_claim(cfg, task.task_id, before.claim_control["active_claim"], "attempt_superseded_by_cancel")
        if task_is_ready_v3_indexable(before) or task.state["projection"] == "cancelled":
            locked_ctx = LockedMutationContext(cfg, lock_scope=(f"task:{task.task_id}",))
            coordinator = MutationCoordinator(cfg)
            plan = coordinator.plan_transition(
                WriteHandle(cfg),
                TaskTransitionKind.QUEUED_CANCELLATION,
                previous_tasks=[before],
                current_tasks=[task],
                expected_ready_gen={task.task_id: before.ready_generation},
            )
            prepared = coordinator.prepare_locked(
                locked_ctx,
                plan,
                before_tasks=[before],
                planned_after_tasks=[task],
            )
            truth_result = None
            publication_result = None
            clear_error = None
            try:
                truth_result = coordinator.commit_truth(
                    locked_ctx,
                    prepared,
                    write_steps=[TruthWriteStep("save_task", lambda: save_task(cfg, task))],
                )
                publication_result = coordinator.publish_locked(locked_ctx, prepared, truth_result)
            finally:
                clear_error = clear_after_attempt(coordinator, locked_ctx, prepared, truth_result, publication_result)
            if truth_result.error is not None:
                raise truth_result.error
            if publication_result is not None and publication_result.error is not None:
                raise publication_result.error
            if clear_error is not None:
                raise clear_error
        else:
            save_task(cfg, task)
    pre_gather = before.gather_state
    if isinstance(pre_gather, dict) and task.gather_state is None:
        target_machine = pre_gather.get("target_machine")
        gather_id = pre_gather.get("gather_id")
        generation = pre_gather.get("generation")
        if (
            isinstance(target_machine, str)
            and isinstance(gather_id, str)
            and type(generation) is int
            and generation >= 1
        ):
            with gather_slot_lock(cfg.shared_root, target_machine):
                unlink_gather_slot_if_matches(
                    cfg.shared_root,
                    target_machine,
                    gather_id=gather_id,
                    generation=generation,
                    task_id=task.task_id,
                )

    execution_started_at = attempt.timestamps.get("process_created_at") or attempt.timestamps.get("running_at")
    project_id = None
    try:
        project_id = read_json(cfg.shared_root / "project" / "identity.json")["project"]["project_id"]
    except (OSError, KeyError, TypeError, ValueError):
        pass
    event = TaskLifecycleEvent(
        event_type="task_terminal",
        task_id=task.task_id,
        attempt_id=attempt.attempt_id,
        attempt_number=attempt.attempt_number,
        previous_task_phase="running",
        phase="cancelled",
        reason="attempt_superseded_by_cancel",
        exit_code=None,
        execution_machine_name=attempt.machine_name,
        dispatching_machine_name=cfg.machine_name,
        finished_at=receipt["timestamp"],
        task_revision=task.meta["revision"],
        execution_started_at=execution_started_at,
        duration_ms=_duration_ms(execution_started_at, receipt["timestamp"]),
        project_id=project_id,
        project=str(cfg.project_root),
        task_name=task.name,
    )
    return task, event


def supersede_active_attempt(
    cfg: RootConfig,
    task_id: str,
    requested_attempt_id: str,
    *,
    target_state: Literal["queued", "cancelled"] = "queued",
) -> tuple[TaskRecord, TaskLifecycleEvent | None]:
    """Explicitly revoke one active holder_bound Attempt and transition the Task."""
    if target_state not in {"queued", "cancelled"}:
        raise ValueError(f"Unsupported supersession target_state: {target_state!r}.")
    validate_identifier(requested_attempt_id, "supersede_attempt")
    initial = load_task(cfg, task_id)
    with authority_locks(cfg, initial):
        task = load_task(cfg, task_id)
        saved = task.attempt_control.get("last_supersession")
        receipt = resolve_supersession_receipt(cfg.shared_root, task_id, requested_attempt_id, saved)
        if receipt is None:
            owner, _, _ = requested_attempt_id.rpartition("-attempt-")
            number = canonical_attempt_number(owner, requested_attempt_id)
            if number is not None:
                try:
                    historical = AttemptRecord.from_dict(read_json(attempt_path(cfg.shared_root, task_id, number)))
                except FileNotFoundError:
                    historical = None
                if historical is not None and historical.attempt_id == requested_attempt_id:
                    saved = historical.authorization.get("supersession_receipt")
                    if isinstance(saved, dict):
                        receipt = resolve_supersession_receipt(cfg.shared_root, task_id, requested_attempt_id, saved)
        active_claim = task.claim_control.get("active_claim")
        if receipt is not None:
            committed_target = supersession_target_state(receipt)
            if committed_target != target_state:
                raise ValueError(
                    f"Attempt {requested_attempt_id!r} was already superseded with target state {committed_target!r}."
                )
            if isinstance(active_claim, dict) and active_claim.get("attempt_id") == requested_attempt_id:
                raise ValueError("Task supersession receipt conflicts with an active claim for the same Attempt.")
            _project_supersession_annotation(cfg, task_id, receipt)
            _emit_supersession_event(cfg, receipt)
            task.attempt_control["last_supersession"] = receipt
            return task, None

        action = "retried" if target_state == "queued" else "cancelled"
        if is_cleanup_blocked(task) or has_cleanup_operation(cfg, task.task_id):
            raise ValueError(f"Task {task.task_id!r} is being cleaned and cannot be {action}.")
        previous = task.attempt_control.get("last_supersession")
        if isinstance(previous, dict):
            resolve_supersession_receipt(cfg.shared_root, task_id, previous["attempt_id"], previous)
            _project_supersession_annotation(cfg, task_id, previous)
            _emit_supersession_event(cfg, previous)
        current_number = task.attempt_control.get("current_attempt_number")
        if type(current_number) is not int or current_number < 1:
            raise ValueError("Task has no current Attempt to supersede.")
        try:
            current = AttemptRecord.from_dict(read_json(attempt_path(cfg.shared_root, task_id, current_number)))
        except FileNotFoundError as exc:
            raise ValueError("current Attempt is missing; supersession cannot proceed.") from exc
        except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ValueError("current Attempt is malformed; supersession cannot proceed.") from exc
        attempt_number, fencing_token = _validate_active_supersession(
            task, requested_attempt_id, current, target_state=target_state
        )
        source_revision = task.meta.get("revision")
        if type(source_revision) is not int or source_revision < 0:
            raise ValueError("Task metadata revision is malformed.")

        rechecked_task = load_task(cfg, task_id)
        if rechecked_task.meta.get("revision") != source_revision:
            raise ValueError("Task changed while preparing attempt supersession.")
        rechecked_number = rechecked_task.attempt_control.get("current_attempt_number")
        if rechecked_number != attempt_number or rechecked_task.ready_generation != task.ready_generation:
            raise ValueError("Task Attempt identity changed while preparing supersession.")
        try:
            rechecked = AttemptRecord.from_dict(read_json(attempt_path(cfg.shared_root, task_id, rechecked_number)))
        except FileNotFoundError as exc:
            raise ValueError("current Attempt disappeared while preparing supersession.") from exc
        except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ValueError("current Attempt became malformed while preparing supersession.") from exc
        _validate_active_supersession(rechecked_task, requested_attempt_id, rechecked, target_state=target_state)
        if (
            rechecked.current_fencing_token != fencing_token
            or rechecked.machine_name != current.machine_name
            or rechecked.reservation_id != current.reservation_id
        ):
            raise ValueError("Attempt identity changed while preparing supersession.")
        task = rechecked_task
        current = rechecked
        timestamp = utc_now()
        operation_id = supersession_operation_id(task_id, requested_attempt_id, fencing_token, source_revision)
        receipt: dict[str, Any] = {
            "operation_id": operation_id,
            "task_id": task_id,
            "operator_machine": cfg.machine_name,
            "timestamp": timestamp,
            "source_task_revision": source_revision,
            "old_machine": current.machine_name,
            "attempt_id": requested_attempt_id,
            "attempt_number": attempt_number,
            "fencing_token": fencing_token,
            "reservation_id": current.reservation_id,
            "last_observation": _supersession_observation(current),
            "observation_uncertain": True,
            "duplicate_risk_acknowledged": True,
            "terminate_old_process": False,
            "target_state": target_state,
        }
        event: TaskLifecycleEvent | None = None
        if target_state == "queued":
            committed = queue_retry_locked(cfg, task, receipt=receipt)
        else:
            committed, event = _cancel_superseded_locked(cfg, task, current, receipt)
        _project_supersession_annotation(cfg, task_id, receipt)
        _emit_supersession_event(cfg, receipt)
        return committed, event
