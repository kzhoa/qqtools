"""Home-first placement policy helpers."""

from __future__ import annotations

from typing import Any

from .records import TaskRecord


def offer_due(task: Any) -> bool:
    """Return whether a home agent should evaluate a persisted elapsed-offer proof."""
    return bool(
        task.placement_runtime.get("offer_eligible_at")
        and task.placement_runtime.get("offer_clock_evidence")
        and task.placement_runtime["queue_scope"] == "home"
    )


def task_machine_matches(task: TaskRecord, machine: str) -> bool:
    """Return whether placement policy permits this machine for a task."""
    is_home_machine = task.placement_policy["home_machine"] == machine
    if task.placement_runtime["queue_scope"] == "home":
        return is_home_machine
    if is_home_machine:
        return True
    fallback = task.placement_policy["fallback_constraint"]
    return fallback == "group" or machine in fallback
