"""Pure scheduling and admission policies.

These functions operate on already loaded records and have no persistence or
runtime dependencies, so they can be imported by orchestration layers safely.
"""

from __future__ import annotations

from typing import Any

from ..runtime.placement import task_machine_matches as task_machine_matches
from ..runtime.records import TaskRecord, normalize_group_record


def group_allows(group: dict[str, Any], task: TaskRecord, machine: str) -> bool:
    """Return whether *machine* may receive *task* from a group."""
    normalize_group_record(group)
    return group_worker_allows(group["group"], task, machine)


def group_worker_allows(group: dict[str, Any], task: TaskRecord, machine: str) -> bool:
    """Apply placement to one Worker in an already normalized Group."""
    if group["dispatch_state"] != "active":
        return False
    worker = group["worker_set"].get(machine)
    if not worker or worker["state"] != "active":
        return False
    return task_machine_matches(task, machine)
