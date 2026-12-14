"""In-place unclaimed Task queue controls for ranked-queue-v1 Projects."""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Iterable, Literal

from ..config_types import RootConfig
from .admission_contexts import LockedMutationContext, WriteHandle
from .gather import (
    GATHER_SLOT_SCHEMA_VERSION,
    GatherSlotRecord,
    allocate_gather_generation,
    new_gather_id,
    read_gather_slot,
    unlink_gather_slot_if_matches,
    validate_gather_target_capability,
    write_gather_slot,
)
from .locks import gather_slot_lock, schema_writer_lock, sorted_group_task_locks, task_writer_lock
from .mutation_contracts import PublicationOutcome, TaskTransitionKind, TruthOutcome
from .mutation_coordinator import (
    MutationCoordinator,
    PreparedTransition,
    PublicationResult,
    TruthCommitResult,
    TruthWriteStep,
)
from .paths import shared_paths
from .placement import TaskPlacement, base_placement
from .project_format import validate_project_format
from .rank_authority import allocate_back, allocate_front
from .records import TaskRecord, utc_now, validate_identifier
from .scheduling_mutations import (
    GatherOverlay,
    clear_gather_overlay,
    pause_task_scheduling,
    reorder_task_rank,
    resume_task_scheduling,
    set_gather_overlay,
    update_task_placement,
)
from .store import read_json
from .tasks import load_task, save_task


class _PrepareRejectedError(RuntimeError):
    """Internal signal that MutationCoordinator.prepare_locked rejected the transition."""


def _execute_queue_control_transition(
    cfg: RootConfig,
    previous: TaskRecord,
    after: TaskRecord,
    *,
    context_factory: Callable[[PreparedTransition], AbstractContextManager[Any]] | None = None,
) -> None:
    """Run an ORDINARY_QUEUE_CONTROL transition through MutationCoordinator."""
    handle = WriteHandle(cfg)
    locked_ctx = LockedMutationContext(cfg, lock_scope=(f"task:{after.task_id}",))
    coordinator = MutationCoordinator(cfg)
    plan = coordinator.plan_transition(
        handle,
        TaskTransitionKind.ORDINARY_QUEUE_CONTROL,
        previous_tasks=[previous],
        current_tasks=[after],
    )
    try:
        prepared = coordinator.prepare_locked(
            locked_ctx,
            plan,
            before_tasks=[previous],
            planned_after_tasks=[after],
        )
    except RuntimeError as exc:
        raise _PrepareRejectedError(str(exc)) from exc

    truth_result: TruthCommitResult | None = None
    publication_result: PublicationResult | None = None
    clear_error: BaseException | None = None
    commit_started = False
    try:
        ctx = context_factory(prepared) if context_factory is not None else nullcontext()
        with ctx:
            commit_started = True
            truth_result = coordinator.commit_truth(
                locked_ctx,
                prepared,
                write_steps=[TruthWriteStep("save_task", lambda: save_task(cfg, after))],
            )
            if truth_result.error is not None:
                raise truth_result.error
            publication_result = coordinator.publish_locked(locked_ctx, prepared, truth_result)
            if publication_result.error is not None:
                raise publication_result.error
    finally:
        if truth_result is None:
            coordinator.clear_intent(
                locked_ctx,
                prepared.op_id,
                TruthOutcome.OUTCOME_UNKNOWN if commit_started else TruthOutcome.DEFINITELY_NOT_COMMITTED,
                PublicationOutcome.UNKNOWN if commit_started else PublicationOutcome.NOT_PUBLISHED,
            )
        else:
            if publication_result is not None:
                pub_outcome = publication_result.outcome
            elif truth_result.outcome is TruthOutcome.DEFINITELY_NOT_COMMITTED:
                pub_outcome = PublicationOutcome.NOT_PUBLISHED
            else:
                pub_outcome = PublicationOutcome.UNKNOWN
            _cleared, clear_error = coordinator.clear_intent(
                locked_ctx,
                prepared.op_id,
                truth_result.outcome,
                pub_outcome,
            )

    if truth_result.error is not None:
        raise truth_result.error
    if publication_result is not None and publication_result.error is not None:
        raise publication_result.error
    if clear_error is not None:
        raise clear_error


def _require_ranked_project(cfg: object) -> None:
    validate_project_format(cfg)


def _ordered_unique(task_ids: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for tid in task_ids:
        if tid not in seen:
            seen.add(tid)
            ordered.append(tid)
    return ordered


def _is_unclaimed_queued(task: TaskRecord) -> bool:
    return (
        task.state.get("projection") == "queued"
        and task.claim_control.get("active_claim") is None
        and task.control.get("cancellation_requested_at") is None
    )


def inspect_task_submission_visibility(
    cfg: object,
    task: TaskRecord,
    *,
    require_operation_id: bool = False,
) -> tuple[bool, str | None]:
    """Verify durable committed Submission visibility for *task* (P1-6 / S9).

    Returns ``(True, "committed")`` (or ``(True, None)`` for synthetic operation-less
    Tasks when ``require_operation_id=False``), ``(False, state)`` when the Submission
    is in a known uncommitted state, and raises ``ObservationError`` (exit 6) when
    submission evidence is missing, corrupt, or unreadable.
    """
    from .observation.api import ObservationError
    from .submission_control import read_submission_state

    operation_id = task.submission_operation_id
    if not operation_id:
        if require_operation_id:
            raise ObservationError(
                "submission_unavailable",
                f"Failed to observe Submission for Task {task.task_id!r}: missing submission_operation_id.",
                6,
            )
        return True, None
    try:
        state = read_submission_state(cfg, operation_id, should_request_repair=False)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        raise ObservationError(
            "submission_unavailable",
            f"Failed to observe Submission {operation_id!r} for Task {task.task_id!r}: {exc}",
            6,
        ) from exc
    if state == "committed":
        return True, "committed"
    return False, state


def _envelope(
    action: str,
    *,
    dry_run: bool,
    accepted: list[dict[str, Any]],
    skipped: list[dict[str, Any]],
    failed: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "action": action,
        "dry_run": dry_run,
        "accepted": accepted,
        "skipped": skipped,
        "failed": failed,
        "counts": {
            "accepted": len(accepted),
            "skipped": len(skipped),
            "failed": len(failed),
        },
    }


def _guard_matches(task: TaskRecord, expected_states: dict[str, tuple[int, int, int] | None] | None) -> bool:
    if expected_states is None:
        return True
    if task.task_id not in expected_states:
        return False
    expected = expected_states[task.task_id]
    if expected is None:
        return False
    exp_rev, exp_next_att, exp_fence = expected
    return (
        int(task.meta.get("revision", -1)) == exp_rev
        and int(task.attempt_control.get("next_attempt_number", -1)) == exp_next_att
        and int(task.claim_control.get("fencing_epoch", -1)) == exp_fence
    )


def validate_ranked_placement_targets(
    cfg: object,
    task: TaskRecord,
    *,
    mode: str,
    machines: list[str],
    should_request_repair: bool = True,
) -> tuple[str, str] | None:
    """Shared ranked placement + resource eligibility validator across standalone and grouped Tasks (S11)."""
    from .group_namespace import read_group
    from .paths import machine_path
    from .submission_plan import SubmissionTargetInvalid, _validate_target_machine_record

    if task.group_name is None:
        if mode == "group":
            return "standalone_cannot_use_group_pool", "Standalone ungrouped Tasks cannot use --group-pool."
        for machine in machines:
            if machine != getattr(cfg, "machine_name", None) or machine_path(cfg.shared_root, machine).exists():
                try:
                    _validate_target_machine_record(cfg, machine)
                except (SubmissionTargetInvalid, RuntimeError) as exc:
                    return "invalid_target_worker", str(exc)
        return None

    try:
        gdoc = read_group(cfg.shared_root, task.group_name, should_request_repair=should_request_repair)
    except FileNotFoundError:
        return "invalid_group_worker", f"Group {task.group_name!r} does not exist."
    except (OSError, ValueError) as exc:
        return "invalid_group_worker", f"Cannot read Group {task.group_name!r}: {exc}"
    group = gdoc.get("group") if isinstance(gdoc, dict) else None
    worker_set = group.get("worker_set") if isinstance(group, dict) else None
    if not isinstance(worker_set, dict):
        return "invalid_group_worker", f"Group {task.group_name!r} has invalid worker_set."

    is_gpu = task.spec.lane == "gpu"
    req_gpus = task.spec.requested_gpus if is_gpu else 0
    if mode == "group":
        active_workers = [(m, w) for m, w in worker_set.items() if isinstance(w, dict) and w.get("state") == "active"]
        if not active_workers:
            return "invalid_group_worker", f"Group {task.group_name!r} has no active workers."
        if is_gpu and not any(
            w.get("gpu_limit_gpus") is None or req_gpus <= int(w["gpu_limit_gpus"]) for _m, w in active_workers
        ):
            return (
                "worker_gpu_limit_exceeded",
                f"No active worker in Group {task.group_name!r} permits {req_gpus} GPU(s).",
            )
        return None

    eligible_targets = 0
    for machine in machines:
        member = worker_set.get(machine)
        if not isinstance(member, dict) or member.get("state") != "active":
            return (
                "invalid_group_worker",
                f"Worker {machine!r} is not an active member of Group {task.group_name!r}.",
            )
        limit = member.get("gpu_limit_gpus") if is_gpu else None
        if limit is None or req_gpus <= int(limit):
            eligible_targets += 1
    if eligible_targets == 0:
        return (
            "worker_gpu_limit_exceeded",
            f"None of target workers {machines!r} in Group {task.group_name!r} permit {req_gpus} GPU(s).",
        )
    return None


def move_tasks(
    cfg: object,
    task_ids: Iterable[str],
    *,
    position: Literal["front", "back"],
    dry_run: bool = False,
    expected_states: dict[str, tuple[int, int, int] | None] | None = None,
    require_submission_id: bool = False,
) -> dict[str, Any]:
    """Move unclaimed queued Tasks to the front or back as an ordered rank block."""
    _require_ranked_project(cfg)
    if position not in {"front", "back"}:
        raise ValueError("position must be 'front' or 'back'.")
    ordered_ids = _ordered_unique(task_ids)
    accepted: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []

    # Freeze target set and pre-validate movable unclaimed Tasks
    movable: list[tuple[str, str | None]] = []
    for tid in ordered_ids:
        try:
            task = load_task(cfg, tid)
        except (FileNotFoundError, OSError, ValueError) as exc:
            failed.append({"task_id": tid, "reason": "not_found", "message": str(exc)})
            continue
        is_committed, sub_state = inspect_task_submission_visibility(
            cfg, task, require_operation_id=require_submission_id
        )
        if not is_committed:
            failed.append(
                {
                    "task_id": tid,
                    "reason": "submission_not_committed",
                    "message": f"Task submission is in state {sub_state!r}; only committed Tasks can be moved.",
                }
            )
            continue
        if not _guard_matches(task, expected_states):
            failed.append(
                {
                    "task_id": tid,
                    "reason": "state_changed",
                    "message": "Task state changed after target selection.",
                }
            )
            continue
        if not task.is_ranked_queue:
            failed.append({"task_id": tid, "reason": "not_ranked_task", "message": "Task is not ranked-queue-v1."})
            continue
        if not _is_unclaimed_queued(task):
            failed.append(
                {
                    "task_id": tid,
                    "reason": "not_unclaimed_queued",
                    "message": f"Task is in phase {task.state.get('projection')!r}; only unclaimed queued Tasks can be moved.",
                }
            )
            continue
        movable.append((tid, task.group_name))

    if not movable:
        return _envelope(f"task_move_{position}", dry_run=dry_run, accepted=accepted, skipped=skipped, failed=failed)

    if dry_run:
        for tid, _group in movable:
            accepted.append({"task_id": tid, "position": position, "dry_run": True})
        return _envelope(f"task_move_{position}", dry_run=True, accepted=accepted, skipped=skipped, failed=failed)

    from .locks import schema_writer_lock

    with schema_writer_lock(cfg):
        ranks = allocate_front(cfg, len(movable)) if position == "front" else allocate_back(cfg, len(movable))

        for (tid, group_name), new_rank in zip(movable, ranks, strict=True):
            with task_writer_lock(cfg, tid, group_name):
                try:
                    task = load_task(cfg, tid)
                except (FileNotFoundError, OSError, ValueError) as exc:
                    failed.append({"task_id": tid, "reason": "not_found", "message": str(exc)})
                    continue
                is_committed, sub_state = inspect_task_submission_visibility(
                    cfg, task, require_operation_id=require_submission_id
                )
                if not is_committed:
                    failed.append(
                        {
                            "task_id": tid,
                            "reason": "submission_not_committed",
                            "message": f"Task submission is in state {sub_state!r}; only committed Tasks can be moved.",
                        }
                    )
                    continue
                if not _guard_matches(task, expected_states):
                    failed.append(
                        {
                            "task_id": tid,
                            "reason": "state_changed",
                            "message": "Task state changed after target selection.",
                        }
                    )
                    continue
                if not _is_unclaimed_queued(task) or not task.is_ranked_queue or task.scheduling is None:
                    failed.append(
                        {
                            "task_id": tid,
                            "reason": "not_unclaimed_queued",
                            "message": "Task became non-queued or claimed before move committed.",
                        }
                    )
                    continue
                previous = TaskRecord.from_dict(task.to_dict())
                old_rank = previous.queue_rank
                reorder_task_rank(task, new_rank)
                task.meta["revision"] += 1
                task.meta["updated_at"] = utc_now()
                _execute_queue_control_transition(cfg, previous, task)
                accepted.append(
                    {
                        "task_id": tid,
                        "position": position,
                        "previous_rank": old_rank,
                        "queue_rank": new_rank,
                    }
                )

    return _envelope(f"task_move_{position}", dry_run=False, accepted=accepted, skipped=skipped, failed=failed)


def pause_tasks(
    cfg: object,
    task_ids: Iterable[str],
    *,
    dry_run: bool = False,
    expected_states: dict[str, tuple[int, int, int] | None] | None = None,
    require_submission_id: bool = False,
) -> dict[str, Any]:
    """Pause unclaimed queued Tasks in-place (preserving queue_rank; never pauses running processes)."""
    _require_ranked_project(cfg)
    ordered_ids = _ordered_unique(task_ids)
    accepted: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []

    for tid in ordered_ids:
        try:
            initial = load_task(cfg, tid)
        except (FileNotFoundError, OSError, ValueError) as exc:
            failed.append({"task_id": tid, "reason": "not_found", "message": str(exc)})
            continue
        if dry_run:
            is_committed, sub_state = inspect_task_submission_visibility(
                cfg, initial, require_operation_id=require_submission_id
            )
            if not is_committed:
                failed.append(
                    {
                        "task_id": tid,
                        "reason": "submission_not_committed",
                        "message": f"Task submission is in state {sub_state!r}; only committed Tasks can be paused.",
                    }
                )
            elif not _guard_matches(initial, expected_states):
                failed.append(
                    {
                        "task_id": tid,
                        "reason": "state_changed",
                        "message": "Task state changed after target selection.",
                    }
                )
            elif not initial.is_ranked_queue or not _is_unclaimed_queued(initial):
                failed.append(
                    {
                        "task_id": tid,
                        "reason": "not_unclaimed_queued",
                        "message": "Only unclaimed queued Tasks can be paused.",
                    }
                )
            elif initial.is_paused:
                skipped.append({"task_id": tid, "reason": "already_paused"})
            else:
                accepted.append({"task_id": tid, "queue_rank": initial.queue_rank, "dry_run": True})
            continue

        with task_writer_lock(cfg, tid, initial.group_name):
            try:
                task = load_task(cfg, tid)
            except (FileNotFoundError, OSError, ValueError) as exc:
                failed.append({"task_id": tid, "reason": "not_found", "message": str(exc)})
                continue
            is_committed, sub_state = inspect_task_submission_visibility(
                cfg, task, require_operation_id=require_submission_id
            )
            if not is_committed:
                failed.append(
                    {
                        "task_id": tid,
                        "reason": "submission_not_committed",
                        "message": f"Task submission is in state {sub_state!r}; only committed Tasks can be paused.",
                    }
                )
                continue
            if not task.is_ranked_queue or task.scheduling is None or not _is_unclaimed_queued(task):
                failed.append(
                    {
                        "task_id": tid,
                        "reason": "not_unclaimed_queued",
                        "message": "Only unclaimed queued Tasks can be paused.",
                    }
                )
                continue
            if not _guard_matches(task, expected_states):
                failed.append(
                    {
                        "task_id": tid,
                        "reason": "state_changed",
                        "message": "Task state changed after target selection.",
                    }
                )
                continue
            if task.is_paused:
                skipped.append({"task_id": tid, "reason": "already_paused"})
                continue
            previous = TaskRecord.from_dict(task.to_dict())
            now = utc_now()
            overlay = GatherOverlay.from_dict(previous.gather_state) if previous.gather_state is not None else None
            pause_task_scheduling(task, paused_at=now)
            task.meta["revision"] += 1
            task.meta["updated_at"] = now
            with gather_slot_lock(cfg.shared_root, overlay.target_machine) if overlay is not None else nullcontext():
                _execute_queue_control_transition(cfg, previous, task)
                if overlay is not None:
                    unlink_gather_slot_if_matches(
                        cfg.shared_root,
                        overlay.target_machine,
                        gather_id=overlay.gather_id,
                        generation=overlay.generation,
                        task_id=tid,
                    )
            accepted.append({"task_id": tid, "queue_rank": task.queue_rank, "paused_at": now})

    return _envelope("task_pause", dry_run=dry_run, accepted=accepted, skipped=skipped, failed=failed)


def resume_tasks(
    cfg: object,
    task_ids: Iterable[str],
    *,
    dry_run: bool = False,
    expected_states: dict[str, tuple[int, int, int] | None] | None = None,
    require_submission_id: bool = False,
) -> dict[str, Any]:
    """Resume paused unclaimed queued Tasks in-place (preserving queue_rank)."""
    _require_ranked_project(cfg)
    ordered_ids = _ordered_unique(task_ids)
    accepted: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []

    for tid in ordered_ids:
        try:
            initial = load_task(cfg, tid)
        except (FileNotFoundError, OSError, ValueError) as exc:
            failed.append({"task_id": tid, "reason": "not_found", "message": str(exc)})
            continue
        if dry_run:
            is_committed, sub_state = inspect_task_submission_visibility(
                cfg, initial, require_operation_id=require_submission_id
            )
            if not is_committed:
                failed.append(
                    {
                        "task_id": tid,
                        "reason": "submission_not_committed",
                        "message": f"Task submission is in state {sub_state!r}; only committed Tasks can be resumed.",
                    }
                )
            elif not _guard_matches(initial, expected_states):
                failed.append(
                    {
                        "task_id": tid,
                        "reason": "state_changed",
                        "message": "Task state changed after target selection.",
                    }
                )
            elif not initial.is_ranked_queue or not _is_unclaimed_queued(initial):
                failed.append(
                    {
                        "task_id": tid,
                        "reason": "not_unclaimed_queued",
                        "message": "Only unclaimed queued Tasks can be resumed.",
                    }
                )
            elif not initial.is_paused:
                skipped.append({"task_id": tid, "reason": "not_paused"})
            else:
                accepted.append({"task_id": tid, "queue_rank": initial.queue_rank, "dry_run": True})
            continue

        with task_writer_lock(cfg, tid, initial.group_name):
            try:
                task = load_task(cfg, tid)
            except (FileNotFoundError, OSError, ValueError) as exc:
                failed.append({"task_id": tid, "reason": "not_found", "message": str(exc)})
                continue
            is_committed, sub_state = inspect_task_submission_visibility(
                cfg, task, require_operation_id=require_submission_id
            )
            if not is_committed:
                failed.append(
                    {
                        "task_id": tid,
                        "reason": "submission_not_committed",
                        "message": f"Task submission is in state {sub_state!r}; only committed Tasks can be resumed.",
                    }
                )
                continue
            if not task.is_ranked_queue or task.scheduling is None or not _is_unclaimed_queued(task):
                failed.append(
                    {
                        "task_id": tid,
                        "reason": "not_unclaimed_queued",
                        "message": "Only unclaimed queued Tasks can be resumed.",
                    }
                )
                continue
            if not _guard_matches(task, expected_states):
                failed.append(
                    {
                        "task_id": tid,
                        "reason": "state_changed",
                        "message": "Task state changed after target selection.",
                    }
                )
                continue
            if not task.is_paused:
                skipped.append({"task_id": tid, "reason": "not_paused"})
                continue
            previous = TaskRecord.from_dict(task.to_dict())
            now = utc_now()
            resume_task_scheduling(task)
            task.meta["revision"] += 1
            task.meta["updated_at"] = now
            try:
                _execute_queue_control_transition(cfg, previous, task)
            except _PrepareRejectedError as exc:
                failed.append({"task_id": tid, "reason": "subset_cap_exceeded", "message": str(exc)})
                continue
            accepted.append({"task_id": tid, "queue_rank": task.queue_rank})

    return _envelope("task_resume", dry_run=dry_run, accepted=accepted, skipped=skipped, failed=failed)


def set_task_placement(
    cfg: object,
    task_ids: Iterable[str],
    *,
    mode: Literal["group", "machines"],
    machines: Iterable[str] | None = None,
    dry_run: bool = False,
    expected_states: dict[str, tuple[int, int, int] | None] | None = None,
    require_submission_id: bool = False,
) -> dict[str, Any]:
    """Retarget unclaimed queued Tasks without altering Task ID, dependencies, or queue_rank."""
    _require_ranked_project(cfg)
    if mode not in {"group", "machines"}:
        raise ValueError("placement mode must be 'group' or 'machines'.")
    normalized_machines: list[str] = []
    if mode == "machines":
        raw_list = [validate_identifier(m, "worker") for m in (machines or [])]
        normalized_machines = sorted(set(raw_list))
        if not normalized_machines:
            raise ValueError("At least one --worker must be specified for machine placement.")
    elif machines:
        raise ValueError("--group-pool cannot be combined with --worker.")

    new_placement = TaskPlacement(mode=mode, machines=tuple(normalized_machines)).to_dict()
    ordered_ids = _ordered_unique(task_ids)
    accepted: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []

    for tid in ordered_ids:
        try:
            initial = load_task(cfg, tid)
        except (FileNotFoundError, OSError, ValueError) as exc:
            failed.append({"task_id": tid, "reason": "not_found", "message": str(exc)})
            continue
        if dry_run:
            is_committed, sub_state = inspect_task_submission_visibility(
                cfg, initial, require_operation_id=require_submission_id
            )
            if not is_committed:
                failed.append(
                    {
                        "task_id": tid,
                        "reason": "submission_not_committed",
                        "message": f"Task submission is in state {sub_state!r}; only committed Tasks can change placement.",
                    }
                )
            elif not _guard_matches(initial, expected_states):
                failed.append(
                    {
                        "task_id": tid,
                        "reason": "state_changed",
                        "message": "Task state changed after target selection.",
                    }
                )
            elif not initial.is_ranked_queue or not _is_unclaimed_queued(initial):
                failed.append(
                    {
                        "task_id": tid,
                        "reason": "not_unclaimed_queued",
                        "message": "Only unclaimed queued Tasks can change placement.",
                    }
                )
            elif (
                placement_err := validate_ranked_placement_targets(
                    cfg, initial, mode=mode, machines=normalized_machines, should_request_repair=False
                )
            ) is not None:
                failed.append({"task_id": tid, "reason": placement_err[0], "message": placement_err[1]})
            elif initial.placement == new_placement:
                skipped.append({"task_id": tid, "reason": "placement_unchanged"})
            else:
                accepted.append(
                    {"task_id": tid, "queue_rank": initial.queue_rank, "placement": new_placement, "dry_run": True}
                )
            continue

        with task_writer_lock(cfg, tid, initial.group_name):
            try:
                task = load_task(cfg, tid)
            except (FileNotFoundError, OSError, ValueError) as exc:
                failed.append({"task_id": tid, "reason": "not_found", "message": str(exc)})
                continue
            is_committed, sub_state = inspect_task_submission_visibility(
                cfg, task, require_operation_id=require_submission_id
            )
            if not is_committed:
                failed.append(
                    {
                        "task_id": tid,
                        "reason": "submission_not_committed",
                        "message": f"Task submission is in state {sub_state!r}; only committed Tasks can change placement.",
                    }
                )
                continue
            if not _guard_matches(task, expected_states):
                failed.append(
                    {
                        "task_id": tid,
                        "reason": "state_changed",
                        "message": "Task state changed after target selection.",
                    }
                )
                continue
            if not task.is_ranked_queue or not _is_unclaimed_queued(task):
                failed.append(
                    {
                        "task_id": tid,
                        "reason": "not_unclaimed_queued",
                        "message": "Only unclaimed queued Tasks can change placement.",
                    }
                )
                continue
            placement_err = validate_ranked_placement_targets(cfg, task, mode=mode, machines=normalized_machines)
            if placement_err is not None:
                failed.append({"task_id": tid, "reason": placement_err[0], "message": placement_err[1]})
                continue
            if task.placement == new_placement:
                skipped.append({"task_id": tid, "reason": "placement_unchanged"})
                continue

            previous = TaskRecord.from_dict(task.to_dict())
            now = utc_now()
            prev_overlay = GatherOverlay.from_dict(previous.gather_state) if previous.gather_state is not None else None
            released_overlay: GatherOverlay | None = None
            update_task_placement(task, new_placement, bump_ready_generation=True)
            if prev_overlay is not None and not TaskPlacement.from_dict(new_placement).allows_machine(
                prev_overlay.target_machine
            ):
                clear_gather_overlay(task, bump_ready_generation=False)
                released_overlay = prev_overlay
            task.meta["revision"] += 1
            task.meta["updated_at"] = now

            from .group_discovery.task_change_journal import record_task_change
            from .paths import group_path

            def _make_change_ctx(prepared: PreparedTransition) -> AbstractContextManager[Any]:
                if task.group_name is None or not group_path(cfg.shared_root, task.group_name).exists():
                    return nullcontext()
                has_bucket_change = bool(prepared.plan.old_bucket_keys or prepared.plan.new_buckets)
                return record_task_change(
                    cfg,
                    task,
                    "availability",
                    details={
                        "reserved_generation": task.ready_generation,
                        "placement": dict(new_placement),
                        "previous_placement": dict(previous.placement) if previous.placement else None,
                        "old_bucket_key": prepared.plan.old_bucket_keys[0] if prepared.plan.old_bucket_keys else None,
                        "ready_v3_op_id": prepared.op_id if has_bucket_change else None,
                    },
                )

            try:
                with (
                    gather_slot_lock(cfg.shared_root, released_overlay.target_machine)
                    if released_overlay is not None
                    else nullcontext()
                ):
                    _execute_queue_control_transition(cfg, previous, task, context_factory=_make_change_ctx)
                    if released_overlay is not None:
                        unlink_gather_slot_if_matches(
                            cfg.shared_root,
                            released_overlay.target_machine,
                            gather_id=released_overlay.gather_id,
                            generation=released_overlay.generation,
                            task_id=tid,
                        )
            except _PrepareRejectedError as exc:
                failed.append({"task_id": tid, "reason": "subset_cap_exceeded", "message": str(exc)})
                continue
            accepted.append({"task_id": tid, "queue_rank": task.queue_rank, "placement": dict(new_placement)})

    return _envelope("task_placement_set", dry_run=dry_run, accepted=accepted, skipped=skipped, failed=failed)


def _read_machine_gather_capacity(
    canonical_root: Path,
    machine_name: str,
) -> tuple[int, int]:
    """Return ``(c_structural, c_ext)`` from validated machine agent/gpu snapshots."""
    machine_dir = shared_paths(canonical_root)["machines"] / machine_name
    agent_doc = read_json(machine_dir / "state" / "agent.json")
    agent = agent_doc.get("agent") if isinstance(agent_doc, dict) else None
    if not isinstance(agent, dict):
        raise ValueError(f"Invalid agent snapshot for {machine_name!r}.")

    gpu_section: dict[str, Any] = {}
    gpu_path = machine_dir / "state" / "gpu.json"
    if gpu_path.exists():
        try:
            gpu_doc = read_json(gpu_path)
            if isinstance(gpu_doc, dict) and isinstance(gpu_doc.get("gpu"), dict):
                gpu_section = gpu_doc["gpu"]
        except (OSError, ValueError, TypeError):
            gpu_section = {}

    raw_policy = agent.get("gpu_policy")
    if not isinstance(raw_policy, dict) or not raw_policy:
        raw_policy = gpu_section.get("gpu_policy") if isinstance(gpu_section.get("gpu_policy"), dict) else gpu_section

    visible_raw = None
    if isinstance(raw_policy, dict) and raw_policy.get("visible_gpu_ids") is not None:
        visible_raw = raw_policy.get("visible_gpu_ids")
    elif agent.get("visible_gpu_ids") is not None:
        visible_raw = agent.get("visible_gpu_ids")
    elif gpu_section.get("visible_gpu_ids") is not None:
        visible_raw = gpu_section.get("visible_gpu_ids")

    draining_raw = (raw_policy.get("draining_gpu_ids") if isinstance(raw_policy, dict) else None) or ()
    visible_set = {int(g) for g in (visible_raw or ()) if type(g) is int and g >= 0}
    draining_set = {int(g) for g in draining_raw if type(g) is int and g >= 0}
    c_structural = len(visible_set - draining_set)

    ext = (raw_policy.get("external_vram") if isinstance(raw_policy, dict) else None) or agent.get("external_vram")
    busy_set: set[int] = set()
    if isinstance(ext, dict) and ext.get("policy") == "skip-busy" and ext.get("status") in {"available", "fresh"}:
        raw_busy = ext.get("blocked_gpu_ids")
        if raw_busy is None:
            raw_busy = ext.get("busy_gpu_ids")
        busy_set = {int(g) for g in (raw_busy or ()) if type(g) is int and g >= 0}
    c_ext = len(visible_set - draining_set - busy_set)
    return c_structural, c_ext


def _validate_arm_gather_target(
    cfg: RootConfig,
    task: TaskRecord,
    machine_name: str,
    *,
    expected_states: dict[str, tuple[int, int, int] | None] | None = None,
    require_submission_id: bool = False,
    should_request_repair: bool = True,
) -> tuple[tuple[str, str] | None, Any]:
    """Validate all arming preconditions for ``(task, machine_name)``.

    Returns ``((reason, message), None)`` on rejection or ``(None, capability_result)`` on success.
    """
    from .dependencies import _cleanup_pending, dependency_gate
    from .group_cancellation import has_active_cancellation
    from .group_namespace import read_group

    tid = task.task_id
    is_committed, sub_state = inspect_task_submission_visibility(cfg, task, require_operation_id=require_submission_id)
    if not is_committed:
        return (
            "submission_not_committed",
            f"Task submission is in state {sub_state!r}; only committed Tasks can be gathered.",
        ), None
    if not _guard_matches(task, expected_states):
        return ("state_changed", "Task state changed after target selection."), None
    if _cleanup_pending(cfg, task):
        return ("cleanup_in_progress", f"Task {tid!r} has an active cleanup operation."), None
    if not task.is_ranked_queue or task.scheduling is None or not _is_unclaimed_queued(task):
        return ("not_unclaimed_queued", "Only unclaimed queued Tasks can be gathered."), None
    if task.is_paused:
        return ("task_paused", f"Task {tid!r} is paused; resume it before gathering."), None
    if task.spec.lane != "gpu" or int(task.spec.requested_gpus or 0) < 1:
        return ("cpu_only_task", "Gather applies to GPU Tasks only (requested_gpus >= 1)."), None

    gate = dependency_gate(cfg, task)
    if not gate.is_ready:
        return (
            "dependency_not_ready",
            f"Task {tid!r} is not dependency-ready (state={gate.state!r}).",
        ), None

    if not base_placement(task).allows_machine(machine_name):
        return (
            "placement_ineligible",
            f"Task {tid!r} placement excludes {machine_name!r}; run "
            f"`qexp task placement set {tid} --worker {machine_name}` first.",
        ), None

    if task.group_name is not None:
        try:
            gdoc = read_group(cfg.shared_root, task.group_name, should_request_repair=should_request_repair)
        except FileNotFoundError:
            return ("invalid_group_worker", f"Group {task.group_name!r} does not exist."), None
        except (OSError, ValueError) as exc:
            return ("invalid_group_worker", f"Cannot read Group {task.group_name!r}: {exc}"), None

        if has_active_cancellation(cfg, task, gdoc):
            return (
                "group_cancellation_active",
                f"Group {task.group_name!r} has an active cancellation barrier covering Task {tid!r}.",
            ), None

        group_body = gdoc.get("group") if isinstance(gdoc, dict) else None
        if not isinstance(group_body, dict):
            return ("invalid_group_worker", f"Group {task.group_name!r} record is malformed."), None
        if group_body.get("dispatch_state") != "active":
            return ("group_paused", f"Group {task.group_name!r} is paused."), None

        worker_set = group_body.get("worker_set")
        worker = worker_set.get(machine_name) if isinstance(worker_set, dict) else None
        if not isinstance(worker, dict):
            return (
                "placement_ineligible",
                f"Worker {machine_name!r} is not in Group {task.group_name!r}; add the worker or update "
                f"`qexp task placement set {tid}`.",
            ), None
        if worker.get("state") != "active":
            return (
                "worker_not_active",
                f"Worker {machine_name!r} in Group {task.group_name!r} is {worker.get('state')!r}, not active.",
            ), None
        if worker.get("scheduling_role") == "borrow":
            return (
                "borrow_worker_forbidden",
                f"Worker {machine_name!r} in Group {task.group_name!r} has role 'borrow'; Gather requires 'primary'.",
            ), None
        gpu_limit = worker.get("gpu_limit_gpus")
        if gpu_limit is not None and task.spec.requested_gpus > int(gpu_limit):
            return (
                "worker_gpu_limit_exceeded",
                f"Task {tid!r} requests {task.spec.requested_gpus} GPU(s), exceeding Group Worker "
                f"{machine_name!r} limit of {int(gpu_limit)} GPU(s).",
            ), None

    cap = validate_gather_target_capability(cfg, machine_name)
    if not cap.eligible:
        return (
            cap.reason or "target_ineligible",
            cap.detail or f"Target {machine_name!r} is not Gather-eligible.",
        ), None

    try:
        c_structural, c_ext = _read_machine_gather_capacity(cfg.shared_root.resolve(), machine_name)
    except (OSError, ValueError, TypeError) as exc:
        return ("invalid_gpu_policy", f"Cannot read GPU capacity for {machine_name!r}: {exc}"), None

    req = task.spec.requested_gpus
    if req > c_structural:
        return (
            "infeasible",
            f"Task {tid!r} requests {req} GPU(s), but {machine_name!r} has {c_structural} non-draining visible GPU(s).",
        ), None
    if req > c_ext:
        return (
            "external_vram_busy",
            f"Task {tid!r} requests {req} GPU(s), but skip-busy external VRAM leaves {c_ext} usable GPU(s) on {machine_name!r}.",
        ), None

    return None, cap


def arm_task_gather(
    cfg: RootConfig,
    task_id: str,
    machine_name: str,
    *,
    dry_run: bool = False,
    expected_states: dict[str, tuple[int, int, int] | None] | None = None,
    require_submission_id: bool = False,
    max_retries: int = 5,
) -> dict[str, Any]:
    """Arm a non-destructive single-Machine Gather overlay for ``task_id`` on ``machine_name``."""
    _require_ranked_project(cfg)
    validate_identifier(machine_name, "machine_name")
    canonical_root = cfg.shared_root.resolve()
    accepted: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []

    if dry_run:
        try:
            task = load_task(cfg, task_id)
        except (FileNotFoundError, OSError, ValueError) as exc:
            failed.append(
                {"task_id": task_id, "machine_name": machine_name, "reason": "not_found", "message": str(exc)}
            )
            return _envelope("task_gather", dry_run=True, accepted=accepted, skipped=skipped, failed=failed)

        try:
            slot = read_gather_slot(canonical_root, machine_name)
        except (OSError, ValueError, TypeError) as exc:
            failed.append(
                {
                    "task_id": task_id,
                    "machine_name": machine_name,
                    "reason": "gather_slot_corrupt",
                    "message": str(exc),
                }
            )
            return _envelope("task_gather", dry_run=True, accepted=accepted, skipped=skipped, failed=failed)

        if not _guard_matches(task, expected_states):
            failed.append(
                {
                    "task_id": task_id,
                    "machine_name": machine_name,
                    "reason": "state_changed",
                    "message": "Task state changed after target selection.",
                }
            )
            return _envelope("task_gather", dry_run=True, accepted=accepted, skipped=skipped, failed=failed)

        if task.gather_state is not None:
            if task.gather_target != machine_name:
                failed.append(
                    {
                        "task_id": task_id,
                        "machine_name": machine_name,
                        "reason": "task_already_gathered",
                        "target_machine": task.gather_target,
                        "message": f"Task {task_id!r} is already gathered on {task.gather_target!r}.",
                    }
                )
                return _envelope("task_gather", dry_run=True, accepted=accepted, skipped=skipped, failed=failed)
            if (
                slot is not None
                and slot.state == "active"
                and slot.task_id == task_id
                and slot.matches_overlay(task.gather_state)
            ):
                skipped.append(
                    {
                        "task_id": task_id,
                        "machine_name": machine_name,
                        "reason": "already_gathered",
                        "gather_id": slot.gather_id,
                        "generation": slot.generation,
                    }
                )
                return _envelope("task_gather", dry_run=True, accepted=accepted, skipped=skipped, failed=failed)

        err, _cap = _validate_arm_gather_target(
            cfg,
            task,
            machine_name,
            expected_states=expected_states,
            require_submission_id=require_submission_id,
            should_request_repair=False,
        )
        if err is not None:
            failed.append({"task_id": task_id, "machine_name": machine_name, "reason": err[0], "message": err[1]})
            return _envelope("task_gather", dry_run=True, accepted=accepted, skipped=skipped, failed=failed)

        if task.gather_state is not None:
            failed.append(
                {
                    "task_id": task_id,
                    "machine_name": machine_name,
                    "reason": "gather_slot_inconsistent",
                    "message": f"Task {task_id!r} Gather overlay on {machine_name!r} requires non-dry-run reconciliation.",
                }
            )
            return _envelope("task_gather", dry_run=True, accepted=accepted, skipped=skipped, failed=failed)

        if slot is not None and slot.task_id != task_id:
            occupant_active = False
            try:
                other = load_task(cfg, slot.task_id)
                occupant_active = other.gather_target == machine_name and slot.matches_overlay(other.gather_state)
            except FileNotFoundError:
                occupant_active = False
            except (OSError, ValueError, TypeError) as exc:
                failed.append(
                    {
                        "task_id": task_id,
                        "machine_name": machine_name,
                        "reason": "gather_occupant_unreadable",
                        "active_task_id": slot.task_id,
                        "message": f"Cannot verify Gather slot occupant Task {slot.task_id!r}: {exc}",
                    }
                )
                return _envelope("task_gather", dry_run=True, accepted=accepted, skipped=skipped, failed=failed)
            if occupant_active:
                failed.append(
                    {
                        "task_id": task_id,
                        "machine_name": machine_name,
                        "reason": "machine_already_gathered",
                        "active_task_id": slot.task_id,
                        "message": f"Machine {machine_name!r} already has an active Gather for Task {slot.task_id!r}.",
                    }
                )
                return _envelope("task_gather", dry_run=True, accepted=accepted, skipped=skipped, failed=failed)

        accepted.append(
            {
                "task_id": task_id,
                "machine_name": machine_name,
                "requested_gpus": task.spec.requested_gpus,
                "queue_rank": task.queue_rank,
                "dry_run": True,
            }
        )
        return _envelope("task_gather", dry_run=True, accepted=accepted, skipped=skipped, failed=failed)

    from .dependencies import resolve_affected_dependency_locks

    for _attempt in range(max(1, max_retries)):
        try:
            pre_task = load_task(cfg, task_id)
        except (FileNotFoundError, OSError, ValueError) as exc:
            failed.append(
                {"task_id": task_id, "machine_name": machine_name, "reason": "not_found", "message": str(exc)}
            )
            return _envelope("task_gather", dry_run=False, accepted=accepted, skipped=skipped, failed=failed)

        try:
            pre_slot = read_gather_slot(canonical_root, machine_name)
        except (OSError, ValueError, TypeError) as exc:
            failed.append(
                {
                    "task_id": task_id,
                    "machine_name": machine_name,
                    "reason": "gather_slot_corrupt",
                    "message": str(exc),
                }
            )
            return _envelope("task_gather", dry_run=False, accepted=accepted, skipped=skipped, failed=failed)

        lock_candidates = [pre_task]
        unreadable_occupant_ids: set[str] = set()
        if pre_slot is not None and pre_slot.task_id != task_id:
            try:
                lock_candidates.append(load_task(cfg, pre_slot.task_id))
            except FileNotFoundError:
                pass
            except (OSError, ValueError, TypeError):
                unreadable_occupant_ids.add(pre_slot.task_id)
        lock_groups, lock_tasks = resolve_affected_dependency_locks(cfg, lock_candidates)
        if unreadable_occupant_ids:
            lock_tasks = sorted(set(lock_tasks) | unreadable_occupant_ids)

        retry_needed = False
        with schema_writer_lock(cfg, require_narrow=True):
            with sorted_group_task_locks(canonical_root, lock_groups, lock_tasks):
                with gather_slot_lock(canonical_root, machine_name):
                    try:
                        task = load_task(cfg, task_id)
                    except (FileNotFoundError, OSError, ValueError) as exc:
                        failed.append(
                            {
                                "task_id": task_id,
                                "machine_name": machine_name,
                                "reason": "not_found",
                                "message": str(exc),
                            }
                        )
                        return _envelope(
                            "task_gather", dry_run=False, accepted=accepted, skipped=skipped, failed=failed
                        )

                    try:
                        slot = read_gather_slot(canonical_root, machine_name)
                    except (OSError, ValueError, TypeError) as exc:
                        failed.append(
                            {
                                "task_id": task_id,
                                "machine_name": machine_name,
                                "reason": "gather_slot_corrupt",
                                "message": str(exc),
                            }
                        )
                        return _envelope(
                            "task_gather", dry_run=False, accepted=accepted, skipped=skipped, failed=failed
                        )

                    req_groups, req_tasks = resolve_affected_dependency_locks(cfg, [task])
                    if not set(req_groups).issubset(lock_groups) or not set(req_tasks).issubset(lock_tasks):
                        retry_needed = True
                    elif slot is not None and slot.task_id != task_id and slot.task_id not in lock_tasks:
                        retry_needed = True

                    if retry_needed:
                        continue

                    if not _guard_matches(task, expected_states):
                        failed.append(
                            {
                                "task_id": task_id,
                                "machine_name": machine_name,
                                "reason": "state_changed",
                                "message": "Task state changed after target selection.",
                            }
                        )
                        return _envelope(
                            "task_gather", dry_run=False, accepted=accepted, skipped=skipped, failed=failed
                        )

                    if task.gather_state is not None:
                        if task.gather_target != machine_name:
                            failed.append(
                                {
                                    "task_id": task_id,
                                    "machine_name": machine_name,
                                    "reason": "task_already_gathered",
                                    "target_machine": task.gather_target,
                                    "message": f"Task {task_id!r} is already gathered on {task.gather_target!r}.",
                                }
                            )
                            return _envelope(
                                "task_gather", dry_run=False, accepted=accepted, skipped=skipped, failed=failed
                            )

                        existing_overlay = GatherOverlay.from_dict(task.gather_state)
                        if (
                            slot is not None
                            and slot.task_id == task_id
                            and slot.matches_overlay(existing_overlay)
                            and slot.state == "active"
                        ):
                            skipped.append(
                                {
                                    "task_id": task_id,
                                    "machine_name": machine_name,
                                    "reason": "already_gathered",
                                    "gather_id": slot.gather_id,
                                    "generation": slot.generation,
                                }
                            )
                            return _envelope(
                                "task_gather", dry_run=False, accepted=accepted, skipped=skipped, failed=failed
                            )

                    err, cap = _validate_arm_gather_target(
                        cfg,
                        task,
                        machine_name,
                        expected_states=expected_states,
                        require_submission_id=require_submission_id,
                    )
                    if err is not None:
                        failed.append(
                            {
                                "task_id": task_id,
                                "machine_name": machine_name,
                                "reason": err[0],
                                "message": err[1],
                            }
                        )
                        return _envelope(
                            "task_gather", dry_run=False, accepted=accepted, skipped=skipped, failed=failed
                        )

                    if task.gather_state is not None:
                        if task.gather_target != machine_name:
                            failed.append(
                                {
                                    "task_id": task_id,
                                    "machine_name": machine_name,
                                    "reason": "task_already_gathered",
                                    "target_machine": task.gather_target,
                                    "message": f"Task {task_id!r} is already gathered on {task.gather_target!r}.",
                                }
                            )
                            return _envelope(
                                "task_gather", dry_run=False, accepted=accepted, skipped=skipped, failed=failed
                            )

                        overlay = GatherOverlay.from_dict(task.gather_state)
                        if slot is not None and slot.task_id == task_id and slot.matches_overlay(overlay):
                            if slot.state == "active":
                                skipped.append(
                                    {
                                        "task_id": task_id,
                                        "machine_name": machine_name,
                                        "reason": "already_gathered",
                                        "gather_id": slot.gather_id,
                                        "generation": slot.generation,
                                    }
                                )
                                return _envelope(
                                    "task_gather", dry_run=False, accepted=accepted, skipped=skipped, failed=failed
                                )
                            active_slot = replace(slot, state="active")
                            write_gather_slot(canonical_root, active_slot)
                            accepted.append(
                                {
                                    "task_id": task_id,
                                    "machine_name": machine_name,
                                    "gather_id": active_slot.gather_id,
                                    "generation": active_slot.generation,
                                    "requested_gpus": task.spec.requested_gpus,
                                    "queue_rank": task.queue_rank,
                                }
                            )
                            return _envelope(
                                "task_gather", dry_run=False, accepted=accepted, skipped=skipped, failed=failed
                            )

                        if slot is None:
                            recovered_slot = GatherSlotRecord(
                                schema_version=GATHER_SLOT_SCHEMA_VERSION,
                                state="active",
                                project_id=cap.project_id,
                                machine_name=machine_name,
                                registration_generation=cap.registration_generation,
                                task_id=task_id,
                                group_name=task.group_name,
                                requested_gpus=task.spec.requested_gpus,
                                gather_id=overlay.gather_id,
                                generation=overlay.generation,
                                created_at=utc_now(),
                                created_by_machine=cfg.machine_name,
                            )
                            write_gather_slot(canonical_root, recovered_slot)
                            accepted.append(
                                {
                                    "task_id": task_id,
                                    "machine_name": machine_name,
                                    "gather_id": recovered_slot.gather_id,
                                    "generation": recovered_slot.generation,
                                    "requested_gpus": task.spec.requested_gpus,
                                    "queue_rank": task.queue_rank,
                                }
                            )
                            return _envelope(
                                "task_gather", dry_run=False, accepted=accepted, skipped=skipped, failed=failed
                            )

                        failed.append(
                            {
                                "task_id": task_id,
                                "machine_name": machine_name,
                                "reason": "machine_already_gathered",
                                "active_task_id": slot.task_id,
                                "message": f"Machine {machine_name!r} slot does not match Task {task_id!r}.",
                            }
                        )
                        return _envelope(
                            "task_gather", dry_run=False, accepted=accepted, skipped=skipped, failed=failed
                        )

                    # task.gather_state is None: check if slot has an active occupant or stale record.
                    if slot is not None:
                        if slot.task_id == task_id:
                            unlink_gather_slot_if_matches(
                                canonical_root,
                                machine_name,
                                gather_id=slot.gather_id,
                                generation=slot.generation,
                                task_id=slot.task_id,
                            )
                        else:
                            occupant_active = False
                            try:
                                other_task = load_task(cfg, slot.task_id)
                                occupant_active = other_task.gather_target == machine_name and slot.matches_overlay(
                                    other_task.gather_state
                                )
                            except FileNotFoundError:
                                occupant_active = False
                            except (OSError, ValueError, TypeError) as exc:
                                failed.append(
                                    {
                                        "task_id": task_id,
                                        "machine_name": machine_name,
                                        "reason": "gather_occupant_unreadable",
                                        "active_task_id": slot.task_id,
                                        "message": f"Cannot verify Gather slot occupant Task {slot.task_id!r}: {exc}",
                                    }
                                )
                                return _envelope(
                                    "task_gather", dry_run=False, accepted=accepted, skipped=skipped, failed=failed
                                )

                            if occupant_active:
                                failed.append(
                                    {
                                        "task_id": task_id,
                                        "machine_name": machine_name,
                                        "reason": "machine_already_gathered",
                                        "active_task_id": slot.task_id,
                                        "message": (
                                            f"Machine {machine_name!r} already has an active Gather "
                                            f"for Task {slot.task_id!r}."
                                        ),
                                    }
                                )
                                return _envelope(
                                    "task_gather", dry_run=False, accepted=accepted, skipped=skipped, failed=failed
                                )
                            unlink_gather_slot_if_matches(
                                canonical_root,
                                machine_name,
                                gather_id=slot.gather_id,
                                generation=slot.generation,
                                task_id=slot.task_id,
                            )

                    generation = allocate_gather_generation(canonical_root, machine_name)
                    gather_id = new_gather_id()
                    now = utc_now()
                    arming_slot = GatherSlotRecord(
                        schema_version=GATHER_SLOT_SCHEMA_VERSION,
                        state="arming",
                        project_id=cap.project_id,
                        machine_name=machine_name,
                        registration_generation=cap.registration_generation,
                        task_id=task_id,
                        group_name=task.group_name,
                        requested_gpus=task.spec.requested_gpus,
                        gather_id=gather_id,
                        generation=generation,
                        created_at=now,
                        created_by_machine=cfg.machine_name,
                    )
                    write_gather_slot(canonical_root, arming_slot)

                    previous = TaskRecord.from_dict(task.to_dict())
                    set_gather_overlay(task, arming_slot.to_overlay())
                    task.meta["revision"] += 1
                    task.meta["updated_at"] = now
                    try:
                        _execute_queue_control_transition(cfg, previous, task)
                    except _PrepareRejectedError as exc:
                        unlink_gather_slot_if_matches(
                            canonical_root,
                            machine_name,
                            gather_id=gather_id,
                            generation=generation,
                            task_id=task_id,
                        )
                        failed.append(
                            {
                                "task_id": task_id,
                                "machine_name": machine_name,
                                "reason": "prepare_rejected",
                                "message": str(exc),
                            }
                        )
                        return _envelope(
                            "task_gather", dry_run=False, accepted=accepted, skipped=skipped, failed=failed
                        )

                    active_slot = replace(arming_slot, state="active")
                    write_gather_slot(canonical_root, active_slot)
                    accepted.append(
                        {
                            "task_id": task_id,
                            "machine_name": machine_name,
                            "gather_id": gather_id,
                            "generation": generation,
                            "requested_gpus": task.spec.requested_gpus,
                            "queue_rank": task.queue_rank,
                        }
                    )
                    return _envelope("task_gather", dry_run=False, accepted=accepted, skipped=skipped, failed=failed)

    failed.append(
        {
            "task_id": task_id,
            "machine_name": machine_name,
            "reason": "concurrent_gather_contention",
            "message": f"Exceeded {max_retries} attempts acquiring consistent Gather locks for {machine_name!r}.",
        }
    )
    return _envelope("task_gather", dry_run=False, accepted=accepted, skipped=skipped, failed=failed)


def ungather_task(
    cfg: RootConfig,
    task_id: str,
    *,
    dry_run: bool = False,
    expected_states: dict[str, tuple[int, int, int] | None] | None = None,
    require_submission_id: bool = False,
) -> dict[str, Any]:
    """Release an active Gather overlay from ``task_id`` (authority-first + conditional unlink)."""
    _require_ranked_project(cfg)
    canonical_root = cfg.shared_root.resolve()
    accepted: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []

    try:
        initial = load_task(cfg, task_id)
    except (FileNotFoundError, OSError, ValueError) as exc:
        failed.append({"task_id": task_id, "reason": "not_found", "message": str(exc)})
        return _envelope("task_ungather", dry_run=dry_run, accepted=accepted, skipped=skipped, failed=failed)

    if dry_run:
        is_committed, sub_state = inspect_task_submission_visibility(
            cfg, initial, require_operation_id=require_submission_id
        )
        if not is_committed:
            failed.append(
                {
                    "task_id": task_id,
                    "reason": "submission_not_committed",
                    "message": f"Task submission is in state {sub_state!r}; only committed Tasks can be ungathered.",
                }
            )
        elif not _guard_matches(initial, expected_states):
            failed.append(
                {
                    "task_id": task_id,
                    "reason": "state_changed",
                    "message": "Task state changed after target selection.",
                }
            )
        elif not initial.is_ranked_queue or not _is_unclaimed_queued(initial):
            failed.append(
                {
                    "task_id": task_id,
                    "reason": "not_unclaimed_queued",
                    "message": "Only unclaimed queued Tasks can be ungathered.",
                }
            )
        elif initial.gather_state is None:
            skipped.append({"task_id": task_id, "reason": "not_gathered"})
        else:
            accepted.append(
                {
                    "task_id": task_id,
                    "machine_name": initial.gather_target,
                    "gather_id": initial.gather_state.get("gather_id"),
                    "generation": initial.gather_state.get("generation"),
                    "queue_rank": initial.queue_rank,
                    "dry_run": True,
                }
            )
        return _envelope("task_ungather", dry_run=True, accepted=accepted, skipped=skipped, failed=failed)

    with task_writer_lock(cfg, task_id, initial.group_name):
        try:
            task = load_task(cfg, task_id)
        except (FileNotFoundError, OSError, ValueError) as exc:
            failed.append({"task_id": task_id, "reason": "not_found", "message": str(exc)})
            return _envelope("task_ungather", dry_run=False, accepted=accepted, skipped=skipped, failed=failed)

        is_committed, sub_state = inspect_task_submission_visibility(
            cfg, task, require_operation_id=require_submission_id
        )
        if not is_committed:
            failed.append(
                {
                    "task_id": task_id,
                    "reason": "submission_not_committed",
                    "message": f"Task submission is in state {sub_state!r}; only committed Tasks can be ungathered.",
                }
            )
            return _envelope("task_ungather", dry_run=False, accepted=accepted, skipped=skipped, failed=failed)
        if not _guard_matches(task, expected_states):
            failed.append(
                {
                    "task_id": task_id,
                    "reason": "state_changed",
                    "message": "Task state changed after target selection.",
                }
            )
            return _envelope("task_ungather", dry_run=False, accepted=accepted, skipped=skipped, failed=failed)
        if not task.is_ranked_queue or task.scheduling is None or not _is_unclaimed_queued(task):
            failed.append(
                {
                    "task_id": task_id,
                    "reason": "not_unclaimed_queued",
                    "message": "Only unclaimed queued Tasks can be ungathered.",
                }
            )
            return _envelope("task_ungather", dry_run=False, accepted=accepted, skipped=skipped, failed=failed)
        if task.gather_state is None:
            skipped.append({"task_id": task_id, "reason": "not_gathered"})
            return _envelope("task_ungather", dry_run=False, accepted=accepted, skipped=skipped, failed=failed)

        overlay = GatherOverlay.from_dict(task.gather_state)
        previous = TaskRecord.from_dict(task.to_dict())
        now = utc_now()
        clear_gather_overlay(task)
        task.meta["revision"] += 1
        task.meta["updated_at"] = now
        with gather_slot_lock(canonical_root, overlay.target_machine):
            _execute_queue_control_transition(cfg, previous, task)
            unlink_gather_slot_if_matches(
                canonical_root,
                overlay.target_machine,
                gather_id=overlay.gather_id,
                generation=overlay.generation,
                task_id=task_id,
            )
        accepted.append(
            {
                "task_id": task_id,
                "machine_name": overlay.target_machine,
                "gather_id": overlay.gather_id,
                "generation": overlay.generation,
                "queue_rank": task.queue_rank,
            }
        )
    return _envelope("task_ungather", dry_run=False, accepted=accepted, skipped=skipped, failed=failed)


def release_group_gathers_locked(
    cfg: RootConfig,
    group_name: str,
    *,
    machines: Iterable[str] | None = None,
    task_predicate: Callable[[TaskRecord, GatherSlotRecord], bool] | None = None,
) -> list[dict[str, Any]]:
    """Bounded release of active Gather overlays for ``group_name`` under held schema + Group locks."""
    from .group_namespace import read_group
    from .locks import gather_slot_locks, task_locks
    from .scheduling_mutations import retire_task_scheduling

    canonical_root = cfg.shared_root.resolve()
    if machines is None:
        try:
            gdoc = read_group(canonical_root, group_name, should_request_repair=False)
        except (FileNotFoundError, OSError, ValueError, TypeError):
            return []
        group_body = gdoc.get("group") if isinstance(gdoc, dict) else None
        worker_set = group_body.get("worker_set") if isinstance(group_body, dict) else None
        if not isinstance(worker_set, dict):
            return []
        target_machines = sorted(m for m in worker_set.keys() if m)
    else:
        target_machines = sorted({m for m in machines if m})

    candidates: list[GatherSlotRecord] = []
    for machine in target_machines:
        try:
            slot = read_gather_slot(canonical_root, machine)
        except (OSError, ValueError, TypeError):
            continue
        if slot is not None and slot.group_name == group_name:
            candidates.append(slot)

    if not candidates:
        return []

    released: list[dict[str, Any]] = []
    lock_task_ids = sorted({slot.task_id for slot in candidates})
    lock_machines = sorted({slot.machine_name for slot in candidates})
    with task_locks(canonical_root, lock_task_ids):
        with gather_slot_locks(canonical_root, lock_machines):
            for machine, tid in sorted({(slot.machine_name, slot.task_id) for slot in candidates}):
                try:
                    slot = read_gather_slot(canonical_root, machine)
                except (OSError, ValueError, TypeError):
                    continue
                if slot is None or slot.task_id != tid or slot.group_name != group_name:
                    continue
                try:
                    task = load_task(cfg, tid)
                except FileNotFoundError:
                    unlink_gather_slot_if_matches(
                        canonical_root,
                        machine,
                        gather_id=slot.gather_id,
                        generation=slot.generation,
                        task_id=tid,
                    )
                    continue
                except (OSError, ValueError):
                    continue

                if task.group_name != group_name:
                    continue
                if (
                    task.gather_state is None
                    or task.gather_target != machine
                    or not slot.matches_overlay(task.gather_state)
                ):
                    unlink_gather_slot_if_matches(
                        canonical_root,
                        machine,
                        gather_id=slot.gather_id,
                        generation=slot.generation,
                        task_id=tid,
                    )
                    continue
                if task_predicate is not None and not task_predicate(task, slot):
                    continue

                overlay = GatherOverlay.from_dict(task.gather_state)
                previous = TaskRecord.from_dict(task.to_dict())
                now = utc_now()
                if task.is_ranked_queue and task.state.get("projection") == "queued":
                    clear_gather_overlay(task)
                    task.meta["revision"] += 1
                    task.meta["updated_at"] = now
                    _execute_queue_control_transition(cfg, previous, task)
                else:
                    retire_task_scheduling(task, clear_gather=True)
                    task.meta["revision"] += 1
                    task.meta["updated_at"] = now
                    save_task(cfg, task)
                unlink_gather_slot_if_matches(
                    canonical_root,
                    machine,
                    gather_id=overlay.gather_id,
                    generation=overlay.generation,
                    task_id=tid,
                )
                released.append(
                    {
                        "task_id": tid,
                        "machine_name": machine,
                        "gather_id": overlay.gather_id,
                        "generation": overlay.generation,
                    }
                )
    return released


__all__ = [
    "arm_task_gather",
    "inspect_task_submission_visibility",
    "move_tasks",
    "pause_tasks",
    "release_group_gathers_locked",
    "resume_tasks",
    "set_task_placement",
    "ungather_task",
]
