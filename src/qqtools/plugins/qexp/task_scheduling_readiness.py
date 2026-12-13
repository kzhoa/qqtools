"""Read-only explanations for queued Tasks on their current placement route."""

from __future__ import annotations

import shlex
from datetime import datetime, timezone
from typing import Any

from .agent.machine_snapshot_publication_health import observation_freshness
from .config_types import RootConfig
from .domain.policies import group_worker_allows, task_machine_matches
from .layout import project_id
from .runtime.dependencies import DependencyGate, dependency_gate
from .runtime.group_cancellation import has_active_cancellation
from .runtime.group_namespace import group_visibility, read_group_raw
from .runtime.home_machine_eligibility import home_machine_gap
from .runtime.operation_store import operation_exists
from .runtime.paths import machine_path
from .runtime.project_readiness import read_project_readiness
from .runtime.records import TaskRecord, validate_identifier
from .runtime.submission_control import read_control_record, read_submission_state

_MAX_MACHINE_OBSERVATIONS = 32
_MAX_TASK_OBSERVATIONS = 50
_MAX_RESOURCE_RECORD_BYTES = 256 * 1024
_READ_ERRORS = (AttributeError, KeyError, OSError, RecursionError, RuntimeError, TypeError, ValueError)


def project_recovery_action(project: str, runtime_root: str, machine_name: str, *, is_recovering: bool) -> str:
    command = shlex.join(["qexp", "admin", "rebind", project, "--machine-runtime-root", runtime_root])
    purpose = "see the current recovery step" if is_recovering else "preview recovery"
    return (
        f"Have the Project administrator run `{command}` on Machine {machine_name} to {purpose}. "
        "See docs/qexp-project-recovery.md."
    )


def _observe_gpu_counts(cfg: RootConfig, machine: str, generation: str | None) -> tuple[int, int] | None:
    """Read a fresh, matching heartbeat and GPU snapshot pair."""
    state = machine_path(cfg.shared_root, machine).parent / "state"
    try:
        agent = read_control_record(state / "agent.json", _MAX_RESOURCE_RECORD_BYTES)["agent"]
        gpu = read_control_record(state / "gpu.json", _MAX_RESOURCE_RECORD_BYTES)["gpu"]
        if agent["machine_name"] != machine or gpu["machine_name"] != machine:
            return None
        observed_at = gpu["observed_at"]
        if (
            not generation
            or agent.get("registration_generation") != generation
            or gpu.get("registration_generation") != generation
        ):
            return None
        if agent["observed_state"] not in {"active", "idle"} or agent["heartbeat_at"] != observed_at:
            return None
        if observation_freshness(
            observed_at, agent["heartbeat_interval_seconds"], now=datetime.now(timezone.utc), intervals=3
        ) != "fresh" or gpu.get("visible_status") not in {"available", "empty"}:
            return None
        visible, free, draining = (
            gpu["visible_gpu_ids"],
            gpu["free_gpu_ids"],
            gpu.get("draining_gpu_ids", []),
        )
        for ids in (visible, free, draining):
            if not isinstance(ids, list) or any(type(gpu_id) is not int or gpu_id < 0 for gpu_id in ids):
                return None
        available = set(visible) - set(draining)
        return len(available), len(available.intersection(free))
    except _READ_ERRORS:
        return None


class TaskSchedulingObserver:
    """Reuse advisory Project and resource evidence in one status or submission query."""

    def __init__(self, cfg: RootConfig) -> None:
        self.cfg = cfg
        self.project = {
            "path": str(getattr(cfg, "project_root", cfg.shared_root.parent)),
            "project_id": project_id(cfg.shared_root),
        }
        self._groups: dict[tuple[str, str | None], dict[str, Any]] = {}
        self._submissions: dict[str, str] = {}
        self._readiness: dict[str, dict[str, Any]] = {}
        self._gpu_counts: dict[str, tuple[int, int] | None] = {}
        self._home_gaps: dict[str, str | None] = {}
        self._observed_tasks = 0

    def inspect_submission(self, tasks: list[TaskRecord]) -> list[dict[str, Any]]:
        from .runtime.tasks import load_task

        observations = []
        for index, task in enumerate(tasks):
            base = {
                "task_id": task.task_id,
                "project": self.project,
                "queue_scope": "ranked_v3" if task.is_ranked_queue else task.placement_runtime.get("queue_scope"),
                "candidates": [],
                **({"placement": dict(task.placement)} if task.is_ranked_queue and task.placement else {}),
            }
            if index >= _MAX_TASK_OBSERVATIONS:
                observations.append(
                    _explain(
                        base,
                        "unknown",
                        "observation_limit",
                        "Inspect this Task individually to verify scheduling readiness.",
                    )
                )
                continue
            try:
                current = load_task(self.cfg, task.task_id)
                if current is not None:
                    observation = self.inspect(current, is_committed=True)
                    if observation is not None:
                        observations.append(observation)
                    continue
            except _READ_ERRORS:
                pass
            observations.append(
                _explain(
                    base, "unknown", "scheduling_evidence_unavailable", "Scheduling evidence could not be verified."
                )
            )
        return observations

    def inspect(
        self, task: TaskRecord, *, gate: DependencyGate | None = None, is_committed: bool = False
    ) -> dict[str, Any] | None:
        """Explain a queued Task's wait using the same placement and dependency gates as dispatch."""
        if task.state["projection"] != "queued" or task.claim_control.get("active_claim"):
            return None
        base = {
            "task_id": task.task_id,
            "project": self.project,
            "queue_scope": "ranked_v3" if task.is_ranked_queue else task.placement_runtime.get("queue_scope"),
            "candidates": [],
            **({"placement": dict(task.placement)} if task.is_ranked_queue and task.placement else {}),
        }
        if self._observed_tasks >= _MAX_TASK_OBSERVATIONS:
            return _explain(
                base, "unknown", "observation_limit", "Inspect this Task individually to verify scheduling readiness."
            )
        self._observed_tasks += 1
        try:
            return self._inspect_queued(task, base, gate=gate, is_committed=is_committed)
        except _READ_ERRORS:
            return _explain(
                base, "unknown", "scheduling_evidence_unavailable", "Scheduling evidence could not be verified."
            )

    def _inspect_queued(
        self, task: TaskRecord, base: dict[str, Any], *, gate: DependencyGate | None, is_committed: bool
    ) -> dict[str, Any]:
        if (
            task.control.get("cleanup_operation_id")
            or task.control.get("cleanup_state")
            or operation_exists(self.cfg, "cleanup", task.task_id)
        ):
            return _explain(base, "waiting", "cleanup_in_progress", "Task cleanup prevents scheduling.")
        if task.control.get("cancellation_requested_at"):
            return _explain(base, "waiting", "cancellation_pending", "Task cancellation prevents scheduling.")
        if task.is_ranked_queue and task.is_paused:
            return _explain(
                base,
                "waiting",
                "task_paused",
                "Task is paused in queue; resume with `qexp task resume`.",
            )
        if not is_committed and not self._is_submission_committed(task):
            return _explain(base, "unknown", "submission_unconfirmed", "A committed submission could not be verified.")
        if gate is None and len(task.depends_on_task_ids) > _MAX_MACHINE_OBSERVATIONS:
            return _explain(
                base,
                "unknown",
                "dependency_observation_limit",
                "Inspect Task details to verify all prerequisite Tasks.",
            )
        gate = gate if gate is not None else dependency_gate(self.cfg, task)
        if not gate.is_ready:
            return self._explain_dependency_gate(base, gate)
        return self._observe_candidates(task, base)

    def _is_submission_committed(self, task: TaskRecord) -> bool:
        operation_id = task.submission_operation_id
        if not operation_id:
            return False
        if operation_id not in self._submissions:
            self._submissions[operation_id] = read_submission_state(self.cfg, operation_id, should_request_repair=False)
        return self._submissions[operation_id] == "committed"

    def _explain_dependency_gate(self, base: dict[str, Any], gate: DependencyGate) -> dict[str, Any]:
        base["dependency_gate"] = {"state": gate.state, "reasons": list(gate.reasons)}
        if gate.state == "waiting":
            return _explain(base, "waiting", "dependencies_waiting", "Waiting for prerequisite Tasks to succeed.")
        return _explain(
            base,
            "waiting",
            f"dependencies_{gate.state}",
            "Prerequisite Tasks prevent scheduling.",
            role="Task owner",
            action="Review the dependency gate and the listed prerequisite Tasks.",
        )

    def _observe_candidates(self, task: TaskRecord, base: dict[str, Any]) -> dict[str, Any]:
        if task.is_ranked_queue:
            assert task.placement is not None
            if task.group_name is None:
                candidates = {m: None for m in task.placement["machines"] if task_machine_matches(task, m)}
            else:
                group_name = task.group_name
                cache_key = (group_name, None)
                if cache_key not in self._groups:
                    raw = read_group_raw(self.cfg.shared_root, group_name)
                    workers = raw["group"]["worker_set"]
                    if len(workers) > _MAX_MACHINE_OBSERVATIONS:
                        return _explain(
                            base,
                            "unknown",
                            "observation_limit",
                            "Complete Worker placement exceeds this query's observation budget.",
                        )
                    self._groups[cache_key] = group_visibility(
                        self.cfg.shared_root, group_name, raw, should_request_repair=False
                    )
                group = self._groups[cache_key]
                if group["group"].get("name") != group_name:
                    raise ValueError("Group identity mismatch.")
                dispatch = group["group"].get("dispatch_state")
                if dispatch not in {"active", "paused"}:
                    raise ValueError("Group dispatch state is invalid.")
                if dispatch == "paused":
                    return _explain(
                        base,
                        "waiting",
                        "group_dispatch_paused",
                        "Group dispatch is paused.",
                        role="Group maintainer",
                        action="Check the Group's dispatch state.",
                    )
                if len(group["group"].get("cancellation_barriers", [])) > _MAX_MACHINE_OBSERVATIONS:
                    return _explain(
                        base,
                        "unknown",
                        "observation_limit",
                        "The Group cancellation history exceeds the scheduling observation budget.",
                    )
                if has_active_cancellation(self.cfg, task, group):
                    return _explain(
                        base, "waiting", "group_cancellation", "A Group cancellation gate prevents scheduling."
                    )
                candidates = {
                    machine: worker
                    for machine, worker in group["group"]["worker_set"].items()
                    if group_worker_allows(group["group"], task, machine)
                }
            if not candidates:
                return _explain(
                    base, "waiting", "no_eligible_worker", "No active eligible Worker matches Task placement."
                )
        else:
            home = task.placement_policy["home_machine"]
            if task.group_name is None:
                candidates = {home: None} if task_machine_matches(task, home) else {}
            else:
                group_name = task.group_name
                cache_key = (group_name, home if task.placement_runtime["queue_scope"] == "home" else None)
                if cache_key not in self._groups:
                    raw = read_group_raw(self.cfg.shared_root, group_name)
                    workers = raw["group"]["worker_set"]
                    if cache_key[1] is not None:
                        raw["group"]["worker_set"] = {home: workers[home]} if home in workers else {}
                    elif len(workers) > _MAX_MACHINE_OBSERVATIONS:
                        return _explain(
                            base,
                            "unknown",
                            "observation_limit",
                            "Complete Worker placement exceeds this query's observation budget.",
                        )
                    self._groups[cache_key] = group_visibility(
                        self.cfg.shared_root, group_name, raw, should_request_repair=False
                    )
                group = self._groups[cache_key]
                if group["group"].get("name") != group_name:
                    raise ValueError("Group identity mismatch.")
                dispatch = group["group"]["dispatch_state"]
                if dispatch not in {"active", "paused"}:
                    raise ValueError("Group dispatch state is invalid.")
                if dispatch == "paused":
                    return _explain(
                        base,
                        "waiting",
                        "group_dispatch_paused",
                        "Group dispatch is paused.",
                        role="Group maintainer",
                        action="Check the Group's dispatch state.",
                    )
                if len(group["group"].get("cancellation_barriers", [])) > _MAX_MACHINE_OBSERVATIONS:
                    return _explain(
                        base,
                        "unknown",
                        "observation_limit",
                        "The Group cancellation history exceeds the scheduling observation budget.",
                    )
                if has_active_cancellation(self.cfg, task, group):
                    return _explain(
                        base, "waiting", "group_cancellation", "A Group cancellation gate prevents scheduling."
                    )
                candidates = self._group_candidates(group["group"], task, home)
            if not candidates:
                return _explain(
                    base,
                    "waiting",
                    "no_matching_machines",
                    "No active Machine matches the Task's current placement and Worker limits.",
                    role="Task owner",
                    action="Review Task placement, requested resources, and Group Worker configuration.",
                )

            if task.placement_runtime["queue_scope"] == "home" and set(candidates) == {home}:
                if home not in self._home_gaps:
                    self._home_gaps[home] = home_machine_gap(self.cfg, home)
                gap = self._home_gaps[home]
                if gap is not None:
                    return _explain(
                        base,
                        "blocked",
                        "home_machine_ineligible",
                        f"The Task's {gap}.",
                        role="Task owner",
                        action=(
                            f"Start or re-register the agent on {home}, or cancel the Task and resubmit it with "
                            "--home-machine current."
                        ),
                    )
        for machine, worker in candidates.items():
            if len(base["candidates"]) >= _MAX_MACHINE_OBSERVATIONS:
                break
            base["candidates"].append(self._observe_candidate(task, machine, worker))
        return self._summarize_candidates(base, len(candidates))

    def _group_candidates(self, group: dict[str, Any], task: TaskRecord, home: str) -> dict[str, dict[str, Any]]:
        workers = group["worker_set"]
        scope = task.placement_runtime["queue_scope"]
        names = (home,) if scope == "home" else workers
        candidates = {}
        for machine in names:
            if not group_worker_allows(group, task, machine):
                continue
            worker = workers[machine]
            limit = worker.get("gpu_limit_gpus")
            if limit is None or task.spec.requested_gpus <= limit:
                candidates[machine] = worker
        return candidates

    def _observe_candidate(self, task: TaskRecord, machine: str, worker: dict[str, Any] | None) -> dict[str, Any]:
        validate_identifier(machine, "machine_name")
        if machine not in self._readiness and len(self._readiness) < _MAX_MACHINE_OBSERVATIONS:
            self._readiness[machine] = read_project_readiness(self.cfg, machine)
        readiness = self._readiness.get(machine, {"status": "unknown", "reason": "observation_limit"})
        resource_status = "unknown"
        if readiness["status"] == "ready" and not task.spec.is_cpu_only:
            if machine not in self._gpu_counts:
                self._gpu_counts[machine] = _observe_gpu_counts(
                    self.cfg, machine, readiness.get("registration_generation")
                )
            counts = self._gpu_counts[machine]
            if counts is not None:
                visible, free = counts
                if task.spec.requested_gpus > visible:
                    resource_status = "request_exceeds_observed_capacity"
                elif task.spec.requested_gpus > free:
                    resource_status = "observed_capacity_busy"
                else:
                    resource_status = "observed_capacity_available"
        return {
            "machine_name": machine,
            "placement": "home" if task.placement_policy["home_machine"] == machine else "shared",
            "worker_role": worker.get("scheduling_role") if worker else None,
            "worker_gpu_limit": worker.get("gpu_limit_gpus") if worker else None,
            "project_readiness": readiness,
            "resource_status": resource_status,
        }

    def _summarize_candidates(self, base: dict[str, Any], total: int) -> dict[str, Any]:
        candidates = base["candidates"]
        base["candidate_count"] = total
        undersized = [item for item in candidates if item["resource_status"] == "request_exceeds_observed_capacity"]
        if len(undersized) == total:
            return _explain(
                base,
                "waiting",
                "observed_capacity_too_small",
                f"The Task exceeds observed GPU capacity on {_machine_names(undersized)}.",
                role="Task owner",
                action="Review requested GPUs and Machine capacity.",
            )
        remaining = [item for item in candidates if item["resource_status"] != "request_exceeds_observed_capacity"]
        ready = _candidates_with_status(remaining, "ready")
        blocked = _candidates_with_status(remaining, "blocked")
        recovering = _candidates_with_status(remaining, "recovering")
        has_unknown = len(undersized) + len(ready) + len(blocked) + len(recovering) < total
        project = self.project["project_id"]
        capacity_note = (
            f" The Task exceeds observed GPU capacity on {_machine_names(undersized)}." if undersized else ""
        )
        if ready:
            return _explain_ready_candidates(base, ready, blocked, has_unknown)
        if has_unknown:
            message = "Project intake has not been verified for all matching Machines."
            if blocked:
                message = f"{_machine_names(blocked)} cannot accept work for Project {project}. {message}"
            return _explain(
                base,
                "unknown",
                "candidate_readiness_unknown",
                message + capacity_note,
                action="Check Task details for candidate evidence.",
            )
        if recovering:
            is_verifying = any(item["project_readiness"]["reason"] == "recovery_verifying" for item in recovering)
            return _explain(
                base,
                "recovering",
                "project_intake_recovering",
                f"Project {project} intake is recovering on {_machine_names(recovering)}.{capacity_note}",
                role=None if is_verifying else "Project administrator",
                action=(
                    "Wait for the agent to verify Project intake."
                    if is_verifying
                    else " ".join(
                        project_recovery_action(
                            project, item["project_readiness"]["runtime_root"], item["machine_name"], is_recovering=True
                        )
                        for item in recovering
                    )
                ),
            )
        names = _machine_names(blocked)
        if total == 1:
            names = f"the only matching Machine, {names},"
        return _explain(
            base,
            "blocked",
            "project_intake_blocked",
            f"For Project {project}, {names} cannot accept work because the registration generation was retired.{capacity_note}",
            role="Project administrator",
            action=" ".join(
                project_recovery_action(
                    project, item["project_readiness"]["runtime_root"], item["machine_name"], is_recovering=False
                )
                for item in blocked
            ),
        )


def _explain_ready_candidates(
    base: dict[str, Any], ready: list[dict[str, Any]], blocked: list[dict[str, Any]], has_unknown: bool
) -> dict[str, Any]:
    names = _machine_names(ready)
    message = f"Project intake verified on {names}."
    if blocked:
        message += f" Intake blocked on {_machine_names(blocked)}."
    capacity = {item["resource_status"] for item in ready}
    if capacity == {"observed_capacity_busy"}:
        if has_unknown:
            return _explain(
                base,
                "unknown",
                "candidate_readiness_unknown",
                f"{message} Observed GPUs are insufficient there. Other candidate intake is unverified.",
                action="Check Task details for candidate evidence.",
            )
        return _explain(
            base,
            "waiting",
            "resources_busy",
            f"{message} Observed free GPUs are insufficient.",
            action="Wait for GPU capacity to become available.",
        )
    return _explain(
        base,
        "ready",
        "candidate_intake_verified",
        message,
        action="Wait for the scheduler to check capacity and placement.",
    )


def _candidates_with_status(candidates: list[dict[str, Any]], status: str) -> list[dict[str, Any]]:
    return [item for item in candidates if item["project_readiness"].get("status") == status]


def _machine_names(candidates: list[dict[str, Any]]) -> str:
    return ", ".join(item["machine_name"] for item in candidates)


def _explain(
    base: dict[str, Any], status: str, reason: str, message: str, *, role: str | None = None, action: str | None = None
) -> dict[str, Any]:
    return {
        **base,
        "status": status,
        "reason": reason,
        "message": message,
        "is_intervention_required": role is not None,
        "responsible_role": role,
        "next_action": action,
    }
