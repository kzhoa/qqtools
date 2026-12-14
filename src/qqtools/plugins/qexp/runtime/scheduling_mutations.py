"""Controlled, typed helpers for constructing and updating ranked-queue-v1 scheduling state."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from .placement import TaskPlacement, base_placement
from .records import TaskRecord, utc_now, validate_identifier


@dataclass(frozen=True, slots=True)
class GatherOverlay:
    """Canonical temporary Gather overlay stored inside TaskRecord.scheduling['gather']."""

    gather_id: str
    target_machine: str
    generation: int

    def __post_init__(self) -> None:
        if not isinstance(self.gather_id, str) or not self.gather_id:
            raise ValueError("GatherOverlay.gather_id must be a non-empty string.")
        validate_identifier(self.target_machine, "scheduling.gather.target_machine")
        if type(self.generation) is not int or self.generation < 1:
            raise ValueError("GatherOverlay.generation must be a positive integer.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "gather_id": self.gather_id,
            "target_machine": self.target_machine,
            "generation": self.generation,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GatherOverlay":
        if not isinstance(data, Mapping) or set(data) != {"gather_id", "target_machine", "generation"}:
            raise ValueError("GatherOverlay must have exact fields {'gather_id', 'target_machine', 'generation'}.")
        return cls(
            gather_id=data["gather_id"],
            target_machine=data["target_machine"],
            generation=data["generation"],
        )


@dataclass(frozen=True, slots=True)
class RankedSchedulingState:
    """Canonical in-memory representation of ranked-queue-v1 TaskRecord.scheduling."""

    queue_rank: int
    paused: bool = False
    paused_at: str | None = None
    gather: GatherOverlay | None = None

    def __post_init__(self) -> None:
        if type(self.queue_rank) is not int:
            raise ValueError("RankedSchedulingState.queue_rank must be an integer.")
        if type(self.paused) is not bool:
            raise ValueError("RankedSchedulingState.paused must be a boolean.")
        if self.paused:
            if not isinstance(self.paused_at, str) or not self.paused_at:
                raise ValueError("RankedSchedulingState.paused_at must be a non-empty timestamp when paused is True.")
        elif self.paused_at is not None:
            raise ValueError("RankedSchedulingState.paused_at must be None when paused is False.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "queue_rank": self.queue_rank,
            "paused": self.paused,
            "paused_at": self.paused_at,
            "gather": self.gather.to_dict() if self.gather is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RankedSchedulingState":
        if not isinstance(data, Mapping) or set(data) != {"queue_rank", "paused", "paused_at", "gather"}:
            raise ValueError(
                "RankedSchedulingState must have exact fields {'queue_rank', 'paused', 'paused_at', 'gather'}."
            )
        raw_gather = data["gather"]
        gather = GatherOverlay.from_dict(raw_gather) if raw_gather is not None else None
        return cls(
            queue_rank=data["queue_rank"],
            paused=data["paused"],
            paused_at=data["paused_at"],
            gather=gather,
        )

    @classmethod
    def from_task(cls, task: TaskRecord) -> "RankedSchedulingState | None":
        """Return canonical scheduling state, or None for historical terminal TaskRecords."""
        if task.scheduling is None:
            return None
        return cls.from_dict(task.scheduling)


def _coerce_placement(
    placement: TaskPlacement | Mapping[str, Any],
    *,
    group_name: str | None,
) -> TaskPlacement:
    canonical = placement if isinstance(placement, TaskPlacement) else TaskPlacement.from_dict(placement)
    if canonical.mode == "group" and group_name is None:
        raise ValueError("standalone ungrouped tasks cannot use group placement mode.")
    return canonical


def _coerce_gather(gather: GatherOverlay | Mapping[str, Any] | None) -> GatherOverlay | None:
    if gather is None or isinstance(gather, GatherOverlay):
        return gather
    return GatherOverlay.from_dict(gather)


def _require_ranked_scheduling(task: TaskRecord) -> RankedSchedulingState:
    current = RankedSchedulingState.from_task(task)
    if current is None:
        raise ValueError(f"Task {task.task_id!r} lacks ranked scheduling state (terminal historical record).")
    return current


def build_placement(
    mode: Literal["group", "machines"],
    machines: Sequence[str] = (),
    *,
    group_name: str | None = None,
) -> dict[str, Any]:
    """Construct a canonical ranked-queue-v1 placement dict."""
    normalized_machines = tuple(sorted({validate_identifier(str(m), "placement.machines") for m in machines}))
    canonical = _coerce_placement(TaskPlacement(mode=mode, machines=normalized_machines), group_name=group_name)
    return canonical.to_dict()


def build_scheduling(
    queue_rank: int,
    *,
    paused: bool = False,
    paused_at: str | None = None,
    gather: GatherOverlay | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a canonical ranked-queue-v1 scheduling dict."""
    resolved_paused_at = (paused_at or utc_now()) if paused else None
    state = RankedSchedulingState(
        queue_rank=queue_rank,
        paused=paused,
        paused_at=resolved_paused_at,
        gather=_coerce_gather(gather),
    )
    return state.to_dict()


def pause_task_scheduling(task: TaskRecord, *, paused_at: str | None = None) -> int:
    """Pause a ranked Task in-place, preserving queue_rank, clearing gather, and bumping ready_generation."""
    current = _require_ranked_scheduling(task)
    timestamp = paused_at or utc_now()
    task.scheduling = RankedSchedulingState(
        queue_rank=current.queue_rank,
        paused=True,
        paused_at=timestamp,
        gather=None,
    ).to_dict()
    task.state["reason"] = "task_paused"
    task.ready_generation += 1
    return task.ready_generation


def resume_task_scheduling(task: TaskRecord) -> int:
    """Resume a paused ranked Task in-place, preserving queue_rank and bumping ready_generation."""
    current = _require_ranked_scheduling(task)
    task.scheduling = RankedSchedulingState(
        queue_rank=current.queue_rank,
        paused=False,
        paused_at=None,
        gather=current.gather,
    ).to_dict()
    if task.state.get("reason") == "task_paused":
        task.state["reason"] = None
    task.ready_generation += 1
    return task.ready_generation


def update_task_placement(
    task: TaskRecord,
    placement: TaskPlacement | Mapping[str, Any],
    *,
    bump_ready_generation: bool = True,
) -> int:
    """Update a Task's durable base placement, optionally bumping ready_generation."""
    canonical = _coerce_placement(placement, group_name=task.group_name)
    task.placement = canonical.to_dict()
    if bump_ready_generation:
        task.ready_generation += 1
    return task.ready_generation


def reorder_task_rank(
    task: TaskRecord,
    new_rank: int,
    *,
    bump_ready_generation: bool = True,
) -> int:
    """Update a ranked Task's queue_rank while preserving pause and Gather overlay state."""
    current = _require_ranked_scheduling(task)
    task.scheduling = RankedSchedulingState(
        queue_rank=new_rank,
        paused=current.paused,
        paused_at=current.paused_at,
        gather=current.gather,
    ).to_dict()
    if bump_ready_generation:
        task.ready_generation += 1
    return task.ready_generation


def reset_task_for_retry(
    task: TaskRecord,
    *,
    queue_rank: int = 0,
    placement: TaskPlacement | Mapping[str, Any] | None = None,
    bump_ready_generation: bool = True,
) -> int:
    """Reset placement/scheduling for retry or PrelaunchRequeue, clearing pause and Gather overlays."""
    target_placement = (
        _coerce_placement(placement, group_name=task.group_name) if placement is not None else base_placement(task)
    )
    task.placement = target_placement.to_dict()
    task.scheduling = RankedSchedulingState(
        queue_rank=queue_rank,
        paused=False,
        paused_at=None,
        gather=None,
    ).to_dict()
    if bump_ready_generation:
        task.ready_generation += 1
    return task.ready_generation


def set_gather_overlay(
    task: TaskRecord,
    gather: GatherOverlay | Mapping[str, Any],
    *,
    bump_ready_generation: bool = True,
) -> int:
    """Attach or update a temporary Gather overlay on a ranked Task without altering base placement."""
    current = _require_ranked_scheduling(task)
    overlay = _coerce_gather(gather)
    if overlay is None:
        raise ValueError("gather overlay cannot be None when calling set_gather_overlay.")
    task.scheduling = RankedSchedulingState(
        queue_rank=current.queue_rank,
        paused=current.paused,
        paused_at=current.paused_at,
        gather=overlay,
    ).to_dict()
    if bump_ready_generation:
        task.ready_generation += 1
    return task.ready_generation


def clear_gather_overlay(task: TaskRecord, *, bump_ready_generation: bool = True) -> int:
    """Clear any temporary Gather overlay on a ranked Task without altering base placement."""
    current = _require_ranked_scheduling(task)
    task.scheduling = RankedSchedulingState(
        queue_rank=current.queue_rank,
        paused=current.paused,
        paused_at=current.paused_at,
        gather=None,
    ).to_dict()
    if bump_ready_generation:
        task.ready_generation += 1
    return task.ready_generation


def retire_task_scheduling(task: TaskRecord, *, clear_gather: bool = True) -> int:
    """Retire scheduling state for cancel/terminal transitions without bumping ready_generation.

    Preserves historical terminal `scheduling=None` records untouched.
    """
    current = RankedSchedulingState.from_task(task)
    if current is None:
        return task.ready_generation
    task.scheduling = RankedSchedulingState(
        queue_rank=current.queue_rank,
        paused=False,
        paused_at=None,
        gather=None if clear_gather else current.gather,
    ).to_dict()
    return task.ready_generation
