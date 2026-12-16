"""Worker eligibility shared by admission, scheduling and observation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from .records import TaskRecord


def fits_worker_gpu_limit(requested: int, limit: int | None, *, used: int = 0) -> bool:
    """Compare candidate width with a Worker's inclusive quota on the supplied evidence."""
    return limit is None or used + requested <= limit


def ranked_worker_error(
    mode: str, machines: list[str], workers: Mapping[str, Any], requested: int
) -> tuple[str, str | None] | None:
    """Require every pin to be active, but only one target to fit the Task."""
    targets = workers if mode == "group" else machines
    if not targets and mode == "group":
        return "invalid_group_worker", None
    for machine in machines:
        if mode != "group" and machine not in workers:
            return "invalid_group_worker", machine

    for machine in targets:
        worker = workers[machine]
        if not requested or not isinstance(worker, Mapping):
            return None
        limit = worker.get("gpu_limit_gpus")
        if fits_worker_gpu_limit(requested, int(limit) if limit is not None else None):
            return None
    return "worker_gpu_limit_exceeded", None


def dispatch_blocker(
    task: TaskRecord,
    group: Mapping[str, Any] | None,
    machine: str,
) -> Literal["blocked", "worker_width"] | None:
    """Evaluate dispatch-time eligibility accounting for pause, Group/Worker state, placement, and Gather."""
    from .placement import task_machine_matches

    if task.is_paused:
        return "blocked"
    if task.state.get("projection") != "queued":
        return "blocked"
    if task.control.get("cancellation_requested_at") is not None:
        return "blocked"
    if task.claim_control.get("active_claim") is not None:
        return "blocked"
    if not task_machine_matches(task, machine):
        return "blocked"
    if group is not None:
        inner = group.get("group")
        group_body = inner if isinstance(inner, Mapping) else group
        if group_body.get("dispatch_state") != "active":
            return "blocked"
        workers = group_body.get("worker_set")
        if not isinstance(workers, Mapping):
            return "blocked"
        worker = workers.get(machine)
        if not isinstance(worker, Mapping) or worker.get("state") != "active":
            return "blocked"
        limit = worker.get("gpu_limit_gpus")
        width = task.spec.requested_gpus
        if width and limit is not None and not fits_worker_gpu_limit(width, int(limit)):
            return "worker_width"
    return None
