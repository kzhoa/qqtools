"""Test-only scheduling & isolated-dispatch helpers for staging attempts and running turns."""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, ContextManager, Iterator

from qqtools.plugins.qexp.agent.context import MachineRuntime
from qqtools.plugins.qexp.agent.dispatch_loop import dispatch_machine_cycle_locked
from qqtools.plugins.qexp.agent.project_io.executor import ProjectIOExecutor
from qqtools.plugins.qexp.config_types import RootConfig
from qqtools.plugins.qexp.domain.attempt_invariants import bounded_lease_is_current, valid_utc_timestamp
from qqtools.plugins.qexp.domain.policies import group_allows
from qqtools.plugins.qexp.gpu_policy import GpuReservationPolicy
from qqtools.plugins.qexp.infrastructure.clock import clock_evidence as _clock_evidence
from qqtools.plugins.qexp.lifecycle import dispatch_task_lifecycle_hooks_noexcept
from qqtools.plugins.qexp.runtime.attempt_logs import claim_log_admission, log_admission_status
from qqtools.plugins.qexp.runtime.authority_lock import authority_locks
from qqtools.plugins.qexp.runtime.claims import archive_claim
from qqtools.plugins.qexp.runtime.dependencies import dependency_gate
from qqtools.plugins.qexp.runtime.durable_ownership import OwnershipTransitionConflict
from qqtools.plugins.qexp.runtime.group_cancellation import has_active_cancellation
from qqtools.plugins.qexp.runtime.group_discovery.changes import record_task_change
from qqtools.plugins.qexp.runtime.group_namespace import read_group
from qqtools.plugins.qexp.runtime.lease import clock_capability, load_lease_policy, persist_clock_observation
from qqtools.plugins.qexp.runtime.operation_store import operation_exists
from qqtools.plugins.qexp.runtime.paths import attempt_path
from qqtools.plugins.qexp.runtime.ready_v3 import (
    apply_task_ready_v3_update,
    bucket_address_for_task,
    read_ready_v3_state,
    task_is_ready_v3_indexable,
    write_dirty_marker,
)
from qqtools.plugins.qexp.runtime.records import AttemptRecord, TaskRecord, normalize_group_record, utc_now
from qqtools.plugins.qexp.runtime.resources.cpu_lane import attach_cpu, release_cpu, reserve_cpu
from qqtools.plugins.qexp.runtime.resources.reservations import attach, release, reserve, reserve_admitted
from qqtools.plugins.qexp.runtime.store import atomic_replace, read_json
from qqtools.plugins.qexp.runtime.tasks import load_task, save_task
from qqtools.plugins.qexp.scheduling.offline_authority import (
    _cancel_prelaunch_locked,
    _has_active_launch_reservation,
    _release_task_reservation,
    _reservation_root,
)
from qqtools.plugins.qexp.scheduling.project_io_transitions import _persist_starting_pair_locked, is_task_claim_eligible


@contextmanager
def attached_project_io_executor(runtime: MachineRuntime) -> Iterator[ProjectIOExecutor]:
    """Attach a ProjectIOExecutor for isolated dispatch tests and clean up on exit."""
    executor = ProjectIOExecutor(runtime)
    executor.begin_epoch()
    runtime.project_io_executor = executor
    try:
        yield executor
    finally:
        coordinator = getattr(runtime, "attempt_supervision_coordinator", None)
        if coordinator is not None:
            coordinator.close()
        executor.shutdown()
        runtime.project_io_executor = None
        runtime.project_io_controller = None
        runtime.attempt_supervision_coordinator = None


def run_isolated_dispatch_until(
    runtime: MachineRuntime,
    predicate: Callable[[list[dict[str, Any]]], bool],
    *,
    available_gpus: list[int] | None = None,
    executor: Any = None,
    supervise: bool = False,
    publish_snapshots: bool = False,
    timeout: float = 30.0,
) -> list[dict[str, Any]]:
    """Run isolated dispatch cycles until *predicate(results)* is satisfied or *timeout* elapses."""
    deadline = time.monotonic() + timeout
    last_results: list[dict[str, Any]] = []
    while time.monotonic() < deadline:
        last_results = dispatch_machine_cycle_locked(
            runtime,
            available_gpus=available_gpus,
            executor=executor,
            supervise=supervise,
            publish_snapshots=publish_snapshots,
        )
        if predicate(last_results):
            return last_results
        time.sleep(0.02)
    raise AssertionError(f"isolated dispatch condition did not converge within {timeout}s; last={last_results!r}")


def _release_claim_locked(
    cfg: RootConfig,
    task: TaskRecord,
    token: int,
    reason: str,
    *,
    reservation_runtime_root: Path | None = None,
) -> None:
    claim = task.claim_control.get("active_claim") or {}
    if claim.get("fencing_token") != token:
        return
    with record_task_change(
        cfg,
        task,
        "claim_loss",
        details={
            "expected_attempt_id": claim.get("attempt_id"),
            "expected_fencing_token": token,
            "transition": "claim_materialization_failed",
            "reason": reason,
        },
    ):
        archive_claim(cfg, task.task_id, claim, reason)
        task.claim_control["active_claim"] = None
        task.attempt_control["current_attempt_id"] = None
        task.state.update({"projection": "queued", "reason": reason})
        task.meta["revision"] += 1
        task.meta["updated_at"] = utc_now()
        save_task(cfg, task)
    reservation_root = reservation_runtime_root or cfg.runtime_root
    if task.spec.is_cpu_only:
        release_cpu(reservation_root, claim["reservation_id"], reason)
    else:
        release(reservation_root, claim["reservation_id"], reason)


def claim_task(
    cfg: RootConfig,
    task_id: str,
    assigned_gpus: list[int],
    *,
    lease_seconds: int | None = None,
    reservation_runtime_root: Path | None = None,
    project_id: str | None = None,
    admission_role: str | None = None,
    gpu_policy: GpuReservationPolicy | None = None,
) -> AttemptRecord | None:
    """Test fixture helper: reserve local capacity and materialize a claimed Attempt."""
    if log_admission_status(cfg.shared_root)["state"] != "ready":
        return None
    task = load_task(cfg, task_id)
    if task.is_paused or not is_task_claim_eligible(cfg, task):
        return None
    policy = load_lease_policy(cfg)
    capability = clock_capability(cfg, policy)
    authority_mode = "bounded_lease" if capability.is_healthy else "holder_bound"
    evidence = None
    if capability.observation:
        persist_clock_observation(cfg, capability.observation)
        evidence = _clock_evidence(capability.observation)
    reservation_runtime_root = _reservation_root(cfg, reservation_runtime_root)
    if lease_seconds is None:
        lease_seconds = policy.ttl_seconds

    with authority_locks(cfg, task), claim_log_admission(cfg.shared_root) as ready:
        if not ready:
            return None
        task = load_task(cfg, task_id)
        if task.is_paused or not is_task_claim_eligible(cfg, task):
            return None
        if not dependency_gate(cfg, task).is_ready:
            return None
        group: dict[str, Any] | None = None
        worker: dict[str, Any] | None = None
        if task.group_name:
            group = read_group(cfg.shared_root, task.group_name)
            normalize_group_record(group)
            worker = group["group"]["worker_set"].get(cfg.machine_name)
            if worker is None:
                return None
            if admission_role is not None and worker["scheduling_role"] != admission_role:
                return None
        attempt_number = task.attempt_control["next_attempt_number"]
        attempt_id = f"{task.task_id}-attempt-{attempt_number}"
        token = task.claim_control["fencing_epoch"] + 1
        if task.spec.is_cpu_only:
            reservation = reserve_cpu(
                reservation_runtime_root,
                task_id,
                task.spec.requested_cpus or 0,
                attempt_id=attempt_id,
                fencing_token=token,
                project_id=project_id,
                shared_root=str(cfg.shared_root),
                machine_name=cfg.machine_name,
                group_name=task.group_name,
            )
        elif group is not None and worker is not None:
            reservation = reserve_admitted(
                reservation_runtime_root,
                task_id,
                assigned_gpus,
                project_id=project_id or "",
                group_name=task.group_name or "",
                machine_name=cfg.machine_name,
                gpu_limit_gpus=worker["gpu_limit_gpus"],
                worker_scheduling_role=worker["scheduling_role"],
                group_worker_set_epoch=group["group"]["worker_set_epoch"],
                worker_state_epoch=worker["state_epoch"],
                attempt_id=attempt_id,
                fencing_token=token,
                shared_root=str(cfg.shared_root),
                admitted_as_borrow=worker["scheduling_role"] == "borrow",
                gpu_policy=gpu_policy,
            )
        else:
            reservation = reserve(
                reservation_runtime_root,
                task_id,
                assigned_gpus,
                attempt_id=attempt_id,
                fencing_token=token,
                project_id=project_id,
                shared_root=str(cfg.shared_root),
                machine_name=cfg.machine_name,
                gpu_policy=gpu_policy,
            )
        attempt = AttemptRecord.claimed(
            task,
            cfg.machine_name,
            reservation["reservation"].get("gpu_ids", []),
            reservation["reservation"]["reservation_id"],
            token,
            authority_mode=authority_mode,
            clock_evidence=evidence,
            lease_seconds=lease_seconds,
            attempt_id=attempt_id,
        )
        claim: dict[str, Any] = {
            "claim_id": attempt_id,
            "attempt_id": attempt_id,
            "attempt_number": attempt_number,
            "machine_name": cfg.machine_name,
            "reservation_id": attempt.reservation_id,
            "queue_origin": "ranked_v3",
            "fencing_token": token,
            "claimed_at": utc_now(),
            "authority_mode": authority_mode,
            "clock_error_bound_seconds": (evidence or {}).get("clock_error_bound_seconds"),
            "clock_provider": (evidence or {}).get("provider"),
            "clock_observation_id": (evidence or {}).get("observation_id"),
            "lease_expires_at": attempt.lease["expires_at"],
            "launch_state": "claimed",
            "launch_authorized_at": None,
            "group_dispatch_epoch": None,
            "group_worker_set_epoch": None,
        }
        if task.group_name and group is not None and worker is not None:
            claim["group_dispatch_epoch"] = group["group"]["dispatch_epoch"]
            claim["group_worker_set_epoch"] = group["group"]["worker_set_epoch"]
            claim["worker_state_epoch"] = worker["state_epoch"]
            claim["worker_scheduling_role"] = worker["scheduling_role"]
            claim["gpu_limit_gpus"] = worker["gpu_limit_gpus"]
            claim["admitted_as_borrow"] = worker["scheduling_role"] == "borrow"
            attempt.authorization["group_dispatch_epoch"] = group["group"]["dispatch_epoch"]
            attempt.authorization["group_worker_set_epoch"] = group["group"]["worker_set_epoch"]
            attempt.authorization["worker_state_epoch"] = worker["state_epoch"]
            attempt.authorization["worker_scheduling_role"] = worker["scheduling_role"]
            attempt.authorization["gpu_limit_gpus"] = worker["gpu_limit_gpus"]
            attempt.authorization["admitted_as_borrow"] = worker["scheduling_role"] == "borrow"
        pre_claim_snapshot = TaskRecord.from_dict(task.to_dict())
        rv3_state = read_ready_v3_state(cfg)
        rv3_active = rv3_state is not None and rv3_state.get("state") == "active"
        dirty_op_id: str | None = None
        if rv3_active and task_is_ready_v3_indexable(pre_claim_snapshot):
            dirty_op_id = write_dirty_marker(
                cfg,
                task_ids=[task.task_id],
                old_bucket_keys=[bucket_address_for_task(pre_claim_snapshot).bucket_key],
                new_bucket_keys=[],
                expected_ready_gen={task.task_id: task.ready_generation},
            )
        with record_task_change(
            cfg,
            task,
            "claim",
            details={
                "attempt_id": attempt_id,
                "attempt_number": attempt_number,
                "fencing_token": token,
            },
        ):
            task.claim_control.update({"fencing_epoch": token, "active_claim": claim})
            task.attempt_control.update(
                {
                    "current_attempt_id": attempt_id,
                    "current_attempt_number": attempt_number,
                    "next_attempt_number": attempt_number + 1,
                }
            )
            task.state["projection"] = "running"
            task.meta["revision"] += 1
            task.meta["updated_at"] = utc_now()
            save_task(cfg, task)
            try:
                atomic_replace(attempt_path(cfg.shared_root, task_id, attempt_number), attempt.to_dict())
                if task.spec.is_cpu_only:
                    attach_cpu(reservation_runtime_root, attempt.reservation_id, attempt.attempt_id, token)
                else:
                    attach(reservation_runtime_root, attempt.reservation_id, attempt.attempt_id, token)
            except Exception:
                _release_claim_locked(
                    cfg,
                    task,
                    token,
                    "attempt_materialization_failed",
                    reservation_runtime_root=reservation_runtime_root,
                )
                if rv3_active:
                    apply_task_ready_v3_update(
                        cfg,
                        previous_task=pre_claim_snapshot,
                        current_task=task,
                        op_id=dirty_op_id,
                        delete_marker=True,
                    )
                raise
            if rv3_active:
                apply_task_ready_v3_update(
                    cfg,
                    previous_task=pre_claim_snapshot,
                    current_task=task,
                    op_id=dirty_op_id,
                    delete_marker=True,
                )
            return attempt


def authorize_launch(
    cfg: RootConfig,
    task_id: str,
    attempt_id: str,
    fencing_token: int,
    *,
    reservation_runtime_root: Path | None = None,
    write_guard: Callable[[], ContextManager[bool]] | None = None,
) -> bool:
    """Test fixture helper: authorize a claimed Attempt into ``starting`` state."""
    reservation_runtime_root = _reservation_root(cfg, reservation_runtime_root)
    task = load_task(cfg, task_id)
    if task.task_id != task_id:
        return False
    cancel_result = None

    @contextmanager
    def _authority_write_guard() -> Iterator[bool]:
        if write_guard is None:
            yield True
            return
        with write_guard() as is_eligible:
            yield is_eligible

    with _authority_write_guard() as is_eligible:
        if not is_eligible:
            return False
        with authority_locks(cfg, task):
            task = load_task(cfg, task_id)
            if task.task_id != task_id:
                return False
            claim = task.claim_control.get("active_claim") or {}
            if claim.get("machine_name") != cfg.machine_name:
                return False
            if claim.get("authority_mode") not in {"bounded_lease", "holder_bound"}:
                return False
            if claim.get("attempt_id") != attempt_id or claim.get("fencing_token") != fencing_token:
                return False
            attempt_number = task.attempt_control.get("current_attempt_number")
            if type(attempt_number) is not int:
                return False
            try:
                attempt = AttemptRecord.from_dict(read_json(attempt_path(cfg.shared_root, task_id, attempt_number)))
            except (FileNotFoundError, KeyError, ValueError):
                return False
            if (
                attempt.task_id != task_id
                or type(attempt.attempt_number) is not int
                or attempt.attempt_number != attempt_number
                or attempt.attempt_id != attempt_id
                or attempt.current_fencing_token != fencing_token
                or attempt.machine_name != cfg.machine_name
            ):
                return False
            if claim.get("launch_state") == "starting":
                launch_id = claim.get("launch_id")
                authorized_at = claim.get("launch_authorized_at")
                if not isinstance(launch_id, str) or not launch_id or not valid_utc_timestamp(authorized_at):
                    return False
                try:
                    _persist_starting_pair_locked(
                        cfg,
                        task,
                        attempt,
                        launch_id=launch_id,
                        authorized_at=authorized_at,
                        launch_handoff_timeout_seconds=claim.get("launch_handoff_timeout_seconds"),
                    )
                except (OwnershipTransitionConflict, TypeError, ValueError):
                    return False
                return True
            if attempt.authority_mode != claim.get("authority_mode"):
                return False
            if claim.get("authority_mode") == "bounded_lease":
                if not clock_capability(cfg).is_healthy or not bounded_lease_is_current(claim, attempt):
                    return False
            if task.control.get("cleanup_operation_id") or task.control.get("cleanup_state"):
                return False
            if operation_exists(cfg, "cleanup", task.task_id):
                return False
            if (
                claim.get("launch_state") != "claimed"
                or attempt.phase != "claimed"
                or task.control.get("cancellation_requested_at")
            ):
                cancel_result = _cancel_prelaunch_locked(cfg, task, "launch_gate_lost")
            elif not _has_active_launch_reservation(task, claim, reservation_runtime_root):
                cancel_result = _cancel_prelaunch_locked(cfg, task, "launch_reservation_lost")
            elif task.group_name:
                group = read_group(cfg.shared_root, task.group_name)
                if has_active_cancellation(cfg, task, group):
                    cancel_result = _cancel_prelaunch_locked(cfg, task, "group_cancelled_before_launch")
                elif not group_allows(group, task, cfg.machine_name):
                    cancel_result = _cancel_prelaunch_locked(cfg, task, "worker_or_dispatch_changed")
                else:
                    claim["group_dispatch_epoch"] = group["group"]["dispatch_epoch"]
                    claim["group_worker_set_epoch"] = group["group"]["worker_set_epoch"]
            if cancel_result is None:
                authorized_at = utc_now()
                launch_id = uuid.uuid4().hex
                with record_task_change(
                    cfg,
                    task,
                    "launch",
                    details={
                        "attempt_id": attempt_id,
                        "attempt_number": attempt_number,
                        "fencing_token": fencing_token,
                        "launch_id": launch_id,
                    },
                ):
                    try:
                        _persist_starting_pair_locked(
                            cfg,
                            task,
                            attempt,
                            launch_id=launch_id,
                            authorized_at=authorized_at,
                        )
                    except OwnershipTransitionConflict:
                        return False
    if cancel_result is not None:
        if cancel_result.reservation_id and cancel_result.reservation_machine_name == cfg.machine_name:
            _release_task_reservation(
                task,
                reservation_runtime_root,
                cancel_result.reservation_id,
                cancel_result.reason or "cancelled",
            )
        if cancel_result.event:
            dispatch_task_lifecycle_hooks_noexcept(cfg, cancel_result.event)
        return False
    return True
