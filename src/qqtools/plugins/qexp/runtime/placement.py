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


def effective_dispatch_eligibility(
    task: TaskRecord,
    group: Mapping[str, Any] | None,
    machine: str,
) -> bool:
    """Evaluate dispatch-time eligibility accounting for pause, Group/Worker state, placement, and Gather."""
    if task.is_paused:
        return False
    if task.state.get("projection") != "queued":
        return False
    if task.control.get("cancellation_requested_at") is not None:
        return False
    if task.claim_control.get("active_claim") is not None:
        return False
    if group is not None:
        inner = group.get("group")
        group_body = inner if isinstance(inner, Mapping) else group
        if group_body.get("dispatch_state") != "active":
            return False
        workers = group_body.get("worker_set")
        if not isinstance(workers, Mapping):
            return False
        worker = workers.get(machine)
        if not isinstance(worker, Mapping) or worker.get("state") != "active":
            return False
        gpu_limit = worker.get("gpu_limit_gpus")
        if task.spec.lane == "gpu" and gpu_limit is not None and task.spec.requested_gpus > int(gpu_limit):
            return False
    return task_machine_matches(task, machine)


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
    for name, worker in workers.items():
        if exclude_machine is not None and name == exclude_machine:
            continue
        if not isinstance(worker, Mapping) or worker.get("state") != "active":
            continue
        if not placement.allows_machine(name):
            continue
        gpu_limit = worker.get("gpu_limit_gpus")
        if (
            task.spec.lane == "gpu"
            and task.spec.requested_gpus
            and gpu_limit is not None
            and int(gpu_limit) < task.spec.requested_gpus
        ):
            continue
        return True
    return False
