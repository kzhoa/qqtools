"""Fork B+ TaskPlacement domain helpers and eligibility queries."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from .records import RANKED_PLACEMENT_MODES, TaskRecord, validate_identifier


@dataclass(frozen=True, slots=True)
class TaskPlacement:
    """Canonical Fork B+ durable placement intent independent of temporary overlays."""

    mode: Literal["group", "machines"]
    machines: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.mode not in RANKED_PLACEMENT_MODES:
            raise ValueError("TaskPlacement.mode must be 'group' or 'machines'.")
        if not isinstance(self.machines, tuple):
            raise ValueError("TaskPlacement.machines must be a tuple of machine names.")
        if self.mode == "group":
            if self.machines:
                raise ValueError("TaskPlacement.machines must be empty when mode is 'group'.")
            return
        if not self.machines:
            raise ValueError("TaskPlacement.machines must be non-empty when mode is 'machines'.")
        normalized = tuple(sorted(validate_identifier(item, "placement.machines") for item in self.machines))
        if normalized != self.machines or len(set(normalized)) != len(normalized):
            raise ValueError("TaskPlacement.machines must contain unique sorted machine names.")

    def allows_machine(self, machine: str) -> bool:
        if self.mode == "group":
            return True
        return machine in self.machines

    def to_dict(self) -> dict[str, Any]:
        return {"mode": self.mode, "machines": list(self.machines)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TaskPlacement":
        if not isinstance(data, Mapping):
            raise ValueError("TaskPlacement must be a mapping.")
        mode = data.get("mode")
        raw_machines = data.get("machines", ())
        if not isinstance(raw_machines, (list, tuple)):
            raise ValueError("TaskPlacement.machines must be a list or tuple.")
        machines = tuple(sorted({validate_identifier(str(m), "placement.machines") for m in raw_machines}))
        return cls(mode=mode, machines=machines)  # type: ignore[arg-type]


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


def base_placement(task: TaskRecord) -> TaskPlacement:
    """Return the Task's durable placement intent, ignoring temporary overlays (Gather)."""
    if task.placement is None:
        raise ValueError(f"Task {task.task_id!r} lacks canonical placement metadata.")
    return TaskPlacement(
        mode=task.placement["mode"],
        machines=tuple(task.placement.get("machines") or ()),
    )


def task_gather_blocks_machine(task: TaskRecord, machine: str) -> bool:
    """Return True iff task has an active Gather overlay targeting a different machine."""
    target = task.gather_target
    return target is not None and target != machine


def task_machine_matches(task: TaskRecord, machine: str) -> bool:
    """Return whether placement policy (including active Gather overlays) permits this machine."""
    if task_gather_blocks_machine(task, machine):
        return False
    return base_placement(task).allows_machine(machine)


def dispatch_blocker(
    task: TaskRecord,
    group: Mapping[str, Any] | None,
    machine: str,
) -> Literal["blocked", "worker_width"] | None:
    """Evaluate dispatch-time eligibility accounting for pause, Group/Worker state, placement, and Gather."""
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


def effective_dispatch_eligibility(
    task: TaskRecord,
    group: Mapping[str, Any] | None,
    machine: str,
) -> bool:
    """Return whether all effective dispatch constraints permit this Machine."""
    return dispatch_blocker(task, group, machine) is None


def post_transition_eligibility(
    task: TaskRecord,
    group_after_change: Mapping[str, Any],
    *,
    exclude_machine: str | None = None,
) -> bool:
    """Evaluate whether durable base placement has at least one eligible active Worker after transition.

    Deliberately ignores temporary Gather overlays so worker-removal stranding analysis
    cannot be misled by an in-flight Gather targeting another machine.
    """
    inner = group_after_change.get("group")
    group_body = inner if isinstance(inner, Mapping) else group_after_change
    workers = group_body.get("worker_set")
    if not isinstance(workers, Mapping):
        return False
    placement = base_placement(task)
    width = task.spec.requested_gpus
    for name, worker in workers.items():
        if exclude_machine is not None and name == exclude_machine:
            continue
        if not isinstance(worker, Mapping) or worker.get("state") != "active":
            continue
        if not placement.allows_machine(name):
            continue
        limit = worker.get("gpu_limit_gpus")
        if not width or limit is None or fits_worker_gpu_limit(width, int(limit)):
            return True
    return False
