"""Placement policy helpers (legacy cursor_v1 and ranked-queue-v1 Fork B+)."""

from __future__ import annotations

from typing import Any

from .records import TaskRecord


def offer_due(task: Any) -> bool:
    """Return whether a home agent should evaluate a persisted elapsed-offer proof."""
    if getattr(task, "is_ranked_queue", False):
        return False
    return bool(
        task.placement_runtime.get("offer_eligible_at")
        and task.placement_runtime.get("offer_clock_evidence")
        and task.placement_runtime["queue_scope"] == "home"
    )


def task_gather_blocks_machine(task: TaskRecord, machine: str) -> bool:
    """Return True iff task has an active Phase 3 gather targeting a different machine."""
    gather = task.gather_state
    if not isinstance(gather, dict):
        return False
    target = gather.get("target_machine")
    return target is not None and target != machine


def task_machine_matches(task: TaskRecord, machine: str) -> bool:
    """Return whether placement policy permits this machine for a task."""
    if task.is_ranked_queue:
        if task_gather_blocks_machine(task, machine):
            return False
        assert task.placement is not None
        if task.placement["mode"] == "group":
            return True
        return machine in task.placement["machines"]
    assert task.placement_policy is not None and task.placement_runtime is not None
    is_home_machine = task.placement_policy["home_machine"] == machine
    if task.placement_runtime["queue_scope"] == "home":
        return is_home_machine
    if is_home_machine:
        return True
    fallback = task.placement_policy["fallback_constraint"]
    return fallback == "group" or machine in fallback
