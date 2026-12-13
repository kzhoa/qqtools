"""Typed Task record persistence helpers."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Callable

from .locks import is_ranked_queue_held, is_schema_writer_lock_held
from .paths import task_path
from .project_format import RANKED_QUEUE_CAPABILITY, is_ranked_queue_project, validate_project_format
from .records import TaskRecord, utc_now, validate_task_record_for_project
from .store import atomic_replace, fenced_mutations, read_json, sync_directory_fenced
from .work_budget import diagnostic_increment, diagnostic_span


def load_task(cfg: object, task_id: str, *, validate_context: bool = True) -> TaskRecord:
    with diagnostic_span("task_json_read"):
        diagnostic_increment("task_json_read.records")
        ranked: bool | None = None
        if validate_context:
            held_ranked = is_ranked_queue_held(cfg)
            if held_ranked is not None:
                ranked = held_ranked
            else:
                schema_path = cfg.shared_root / "schema" / "version.json"
                if schema_path.exists():
                    schema = validate_project_format(cfg)
                    ranked = RANKED_QUEUE_CAPABILITY in schema.get("required_capabilities", [])
        value = read_json(task_path(cfg.shared_root, task_id))
        record = TaskRecord.from_dict(value)
        if ranked is not None:
            validate_task_record_for_project(record, ranked_queue=ranked)
        return record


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


def _ranked_task_should_emit_ready_activation(task: TaskRecord) -> bool:
    return (
        task.state.get("projection") == "queued"
        and not task.is_paused
        and not task.control.get("cancellation_requested_at")
        and task.claim_control.get("active_claim") is None
    )


def save_task(
    cfg: object,
    task: TaskRecord,
    *,
    mutation_fence: Callable[[], None] | None = None,
) -> None:
    from .observation import projection as observation_projection
    from .project_activation import project_activation_transaction
    from .ready import assert_ready_writer_compatible
    from .ready.index import task_should_have_ready_marker

    held_ranked = is_ranked_queue_held(cfg)
    if held_ranked is not None:
        ranked = held_ranked
    else:
        schema = validate_project_format(cfg)
        ranked = RANKED_QUEUE_CAPABILITY in schema.get("required_capabilities", [])
        if not ranked:
            assert_ready_writer_compatible(cfg)
    validate_task_record_for_project(task, ranked_queue=ranked)
    path = task_path(cfg.shared_root, task.task_id)

    def write_truth(previous: TaskRecord | None) -> None:
        phase = task.state["projection"]
        reason = None
        if phase == "succeeded":
            reason = "dependency_satisfied"
        elif task.ready_generation > 0 and (
            _ranked_task_should_emit_ready_activation(task) if ranked else task_should_have_ready_marker(task)
        ):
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
                verify_inode=False,
            )
            task.state["phase_changed_at"] = phase_changed_at

    with fenced_mutations(cfg.shared_root, mutation_fence):
        observation_projection._validate_task_id(task.task_id)
        previous = observation_projection._load_previous_task(cfg, task.task_id)
        if _observation_membership_unchanged(previous, task):
            write_truth(previous)
            return
        with observation_projection._preloaded_previous_task_scope(cfg, task.task_id, previous):
            observation_projection.publish_task(cfg, task, write_truth)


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

    held_ranked = is_ranked_queue_held(cfg)
    if held_ranked is not None:
        ranked = held_ranked
    else:
        schema = validate_project_format(cfg)
        ranked = RANKED_QUEUE_CAPABILITY in schema.get("required_capabilities", [])
    if not ranked:
        assert_ready_writer_compatible(cfg)
    delete_task_truth(
        cfg,
        task_id,
        lambda: _unlink_task_truth(cfg, task_id),
        permanent=permanent,
        submission_operation_id=submission_operation_id,
    )
