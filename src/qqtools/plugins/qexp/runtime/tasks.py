"""Typed Task record persistence helpers."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Callable

from .paths import task_path
from .project_format import validate_project_format
from .records import TASK_ID_PATTERN, TaskRecord, utc_now
from .store import atomic_replace, fenced_mutations, read_json, sync_directory_fenced
from .work_budget import diagnostic_increment, diagnostic_span


def load_task(cfg: object, task_id: str) -> TaskRecord:
    with diagnostic_span("task_json_read"):
        diagnostic_increment("task_json_read.records")
        value = read_json(task_path(cfg.shared_root, task_id))
        return TaskRecord.from_dict(value)


def _load_previous_task_for_fast_path(path: object, task_id: str) -> TaskRecord | None:
    if not isinstance(task_id, str) or TASK_ID_PATTERN.fullmatch(task_id) is None:
        return None
    try:
        previous = TaskRecord.from_dict(read_json(path))
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        return None
    if previous.task_id != task_id:
        return None
    return previous


def _observation_membership_unchanged(previous: TaskRecord | None, current: TaskRecord) -> bool:
    if previous is None:
        return False
    phase_changed_at = previous.state.get("phase_changed_at")
    if not isinstance(phase_changed_at, str) or not phase_changed_at:
        return False
    return (
        previous.state.get("projection") == current.state.get("projection")
        and previous.group_name == current.group_name
        and previous.name == current.name
    )


def save_task(
    cfg: object,
    task: TaskRecord,
    *,
    mutation_fence: Callable[[], None] | None = None,
) -> None:
    from .observation.projection import publish_task
    from .project_activation import project_activation_transaction
    from .ready import assert_ready_writer_compatible
    from .ready.index import task_should_have_ready_marker

    assert_ready_writer_compatible(cfg)
    validate_project_format(cfg)
    path = task_path(cfg.shared_root, task.task_id)

    def write_truth(previous: TaskRecord | None) -> None:
        phase = task.state["projection"]
        reason = None
        if phase == "succeeded":
            reason = "dependency_satisfied"
        elif task.ready_generation > 0 and task_should_have_ready_marker(task):
            reason = "task_ready"
        activation = (
            project_activation_transaction(cfg, reason, before_write=mutation_fence)
            if reason is not None
            else nullcontext()
        )
        with activation:
            phase_changed_at = (
                previous.state["phase_changed_at"]
                if previous is not None and previous.state["projection"] == phase
                else utc_now()
            )
            value = task.to_dict()
            value["task"]["state"] = {**task.state, "phase_changed_at": phase_changed_at}
            atomic_replace(
                path,
                value,
                before_replace=(lambda _stat: mutation_fence()) if mutation_fence is not None else None,
            )
            task.state["phase_changed_at"] = phase_changed_at

    with fenced_mutations(cfg.shared_root, mutation_fence):
        previous = _load_previous_task_for_fast_path(path, task.task_id)
        if _observation_membership_unchanged(previous, task):
            write_truth(previous)
            return
        publish_task(cfg, task, write_truth)


def _unlink_task_truth(cfg: object, task_id: str) -> None:
    path = task_path(cfg.shared_root, task_id)
    path.unlink(missing_ok=True)
    sync_directory_fenced(path.parent)


def delete_task(
    cfg: object,
    task_id: str,
    *,
    permanent: bool = False,
    submission_operation_id: str | None = None,
) -> None:
    """Durably delete Task truth and retire its observation memberships."""
    from .observation.projection import delete_task_truth
    from .ready import assert_ready_writer_compatible

    assert_ready_writer_compatible(cfg)
    delete_task_truth(
        cfg,
        task_id,
        lambda: _unlink_task_truth(cfg, task_id),
        permanent=permanent,
        submission_operation_id=submission_operation_id,
    )
