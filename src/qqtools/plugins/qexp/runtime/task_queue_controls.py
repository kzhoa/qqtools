"""In-place unclaimed Task queue controls for ranked-queue-v1 Projects."""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from typing import Any, Callable, Iterable, Literal

from ..config_types import RootConfig
from .admission_contexts import LockedMutationContext, WriteHandle
from .locks import task_writer_lock
from .mutation_contracts import PublicationOutcome, TaskTransitionKind, TruthOutcome
from .mutation_coordinator import (
    MutationCoordinator,
    PreparedTransition,
    PublicationResult,
    TruthCommitResult,
    TruthWriteStep,
)
from .placement import TaskPlacement
from .project_format import validate_project_format
from .rank_authority import allocate_back, allocate_front
from .records import TaskRecord, utc_now, validate_identifier
from .scheduling_mutations import (
    pause_task_scheduling,
    reorder_task_rank,
    resume_task_scheduling,
    update_task_placement,
)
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
        gdoc = read_group(cfg.shared_root, task.group_name)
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
            pause_task_scheduling(task, paused_at=now)
            task.meta["revision"] += 1
            task.meta["updated_at"] = now
            _execute_queue_control_transition(cfg, previous, task)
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
                    cfg, initial, mode=mode, machines=normalized_machines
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
            update_task_placement(task, new_placement)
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
                _execute_queue_control_transition(cfg, previous, task, context_factory=_make_change_ctx)
            except _PrepareRejectedError as exc:
                failed.append({"task_id": tid, "reason": "subset_cap_exceeded", "message": str(exc)})
                continue
            accepted.append({"task_id": tid, "queue_rank": task.queue_rank, "placement": dict(new_placement)})

    return _envelope("task_placement_set", dry_run=dry_run, accepted=accepted, skipped=skipped, failed=failed)


__all__ = [
    "inspect_task_submission_visibility",
    "move_tasks",
    "pause_tasks",
    "resume_tasks",
    "set_task_placement",
]
