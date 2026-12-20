"""Pure scheduling and admission policies.

These functions operate on already loaded records and have no persistence or
runtime dependencies, so they can be imported by orchestration layers safely.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..runtime.placement import task_machine_matches as task_machine_matches
from ..runtime.records import TaskRecord, normalize_group_record
from ..runtime.worker_eligibility import fits_worker_gpu_limit
from .attempt_invariants import is_cleanup_pending_on_task


def task_local_scheduling_block(
    task: TaskRecord, *, has_cleanup_op: bool = False, check_paused: bool = False
) -> str | None:
    """Return a canonical block reason from already-loaded Task fields, or None."""
    if task.state.get("projection") != "queued":
        return "not_queued"
    if task.claim_control.get("active_claim"):
        return "active_claim"
    if is_cleanup_pending_on_task(task) or has_cleanup_op:
        return "cleanup_in_progress"
    if task.control.get("cancellation_requested_at"):
        return "cancellation_pending"
    if check_paused and task.is_paused:
        return "task_paused"
    return None


def group_allows(group: dict[str, Any], task: TaskRecord, machine: str) -> bool:
    """Return whether *machine* may receive *task* from a group."""
    normalize_group_record(group)
    return group_worker_allows(group["group"], task, machine)


def group_worker_allows(group: Mapping[str, Any], task: TaskRecord, machine: str) -> bool:
    """Apply placement to one Worker in an already normalized Group."""
    return group_worker_admits(group, machine_name=machine, task=task)


def group_worker_admits(
    group: Mapping[str, Any],
    *,
    machine_name: str,
    task: TaskRecord | None = None,
    admission_role: str | None = None,
    requested_gpus: int = 0,
    used_gpus: int = 0,
    check_gpu_limit: bool = False,
) -> bool:
    """Return whether an already-normalized Group body admits a worker, role, and GPU limit."""
    if group.get("dispatch_state") != "active":
        return False
    worker = group["worker_set"].get(machine_name)
    if not worker or worker.get("state") != "active":
        return False
    if task is not None and not task_machine_matches(task, machine_name):
        return False
    if admission_role is not None and worker.get("scheduling_role") != admission_role:
        return False
    if check_gpu_limit:
        limit = worker.get("gpu_limit_gpus")
        if limit is not None and not fits_worker_gpu_limit(requested_gpus, int(limit), used=used_gpus):
            return False
    return True


def validate_candidate_group_worker(
    group_doc: Mapping[str, Any],
    evidence: Mapping[str, Any],
    *,
    machine_name: str,
    admission_role: str,
    check_group_revision: bool = True,
    requested_gpus: int = 0,
    used_gpus: int = 0,
    check_gpu_limit: bool = False,
    task: TaskRecord | None = None,
    role_precedes_group_epochs: bool = False,
) -> str | None:
    """Validate Group/Worker epochs, role, and GPU limit for a locked candidate."""
    group = group_doc["group"]
    if task is not None and not group_worker_allows(group, task, machine_name):
        return "group_changed"
    group_meta = group_doc.get("meta")
    header_bad = (
        not isinstance(group_meta, Mapping)
        or (check_group_revision and group_meta.get("revision") != evidence.get("group_revision"))
        or group.get("dispatch_epoch") != evidence.get("group_dispatch_epoch")
        or group.get("worker_set_epoch") != evidence.get("group_worker_set_epoch")
    )
    worker = group["worker_set"].get(machine_name)
    role_bad = worker is None or worker.get("state") != "active" or worker.get("scheduling_role") != admission_role
    if role_precedes_group_epochs and role_bad:
        return "admission_role_changed"
    if header_bad:
        return "group_changed"
    if role_bad:
        return "admission_role_changed"
    assert worker is not None
    if (
        worker.get("state_epoch", 0) != evidence.get("worker_state_epoch")
        or worker.get("scheduling_role") != evidence.get("worker_scheduling_role")
        or worker.get("gpu_limit_gpus") != evidence.get("gpu_limit_gpus")
    ):
        return "group_changed"
    if check_gpu_limit:
        limit = worker.get("gpu_limit_gpus")
        if limit is not None and not fits_worker_gpu_limit(requested_gpus, int(limit), used=used_gpus):
            return "group_gpu_limit_reached"
    return None
