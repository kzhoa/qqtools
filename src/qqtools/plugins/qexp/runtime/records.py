"""Validated records for the schema-6 qexp runtime."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import secrets
import uuid
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

RECORD_SCHEMA_VERSION = 6
SCHEMA_VERSION = RECORD_SCHEMA_VERSION
TASK_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")
MACHINE_PATTERN = TASK_ID_PATTERN
GROUP_PATTERN = TASK_ID_PATTERN

TASK_PHASES = ("queued", "running", "succeeded", "failed", "cancelled", "blocked")
ATTEMPT_PHASES = ("claimed", "starting", "running", "succeeded", "failed", "cancelled")
QUEUE_SCOPES = ("home", "shared")
SHARING_MODES = ("private", "spillover")
RANKED_PLACEMENT_MODES = ("group", "machines")
TERMINAL_TASK_PHASES = frozenset({"succeeded", "failed", "cancelled"})
GROUP_DISPATCH_STATES = ("active", "paused")
WORKER_STATES = ("active", "draining", "removing")
WORKER_ROLES = ("primary", "borrow")
SUBMISSION_STATES = ("preparing", "committing", "committed", "aborted", "blocked")
AUTHORITY_MODES = ("bounded_lease", "holder_bound")

_ALLOW_HISTORICAL_ORPHANED_READ: ContextVar[bool] = ContextVar(
    "_allow_historical_orphaned_read",
    default=False,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _validate_task_phase_changed_at(value: object) -> None:
    message = "task state phase_changed_at must be a UTC timestamp in YYYY-MM-DDTHH:MM:SSZ format."
    if not isinstance(value, str) or not value.endswith("Z"):
        raise ValueError(message)
    try:
        timestamp = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(message) from exc
    if timestamp.isoformat(timespec="seconds") != f"{value[:-1]}+00:00":
        raise ValueError(message)


def new_id() -> str:
    return uuid.uuid4().hex[:16]


TASK_ID_ALPHABET = "0123456789abcdefghjkmnpqrstvwxyz"
COMPACT_TASK_ID_PATTERN = re.compile(f"[{TASK_ID_ALPHABET}]{{12}}")


def new_task_id() -> str:
    """Generate a random 60-bit Project Task identifier."""
    return "".join(secrets.choice(TASK_ID_ALPHABET) for _ in range(12))


def validate_identifier(value: str, label: str) -> str:
    if not isinstance(value, str) or not value or not TASK_ID_PATTERN.fullmatch(value):
        raise ValueError(f"{label} must contain only letters, digits, '.', '_' and '-'.")
    return value


def validate_group_name(value: str | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value or len(value) > 64 or not GROUP_PATTERN.fullmatch(value):
        raise ValueError("group must be a non-empty identifier of at most 64 characters.")
    if value[0] in ".-" or value in {"experiments", "qqtools_internal"}:
        raise ValueError(f"group name {value!r} is reserved or invalid.")
    return value


def _meta(machine: str, revision: int = 1, created_at: str | None = None) -> dict[str, Any]:
    now = created_at or utc_now()
    return {
        "schema_version": RECORD_SCHEMA_VERSION,
        "revision": revision,
        "created_at": now,
        "updated_at": now,
        "updated_by": {"actor_type": "cli", "machine_name": machine, "process_id": str(uuid.uuid4())},
    }


def _check_meta(data: dict[str, Any]) -> None:
    required = {"schema_version", "revision", "created_at", "updated_at", "updated_by"}
    if set(data) != required:
        raise ValueError("record meta has missing or unknown fields.")
    if data["schema_version"] != RECORD_SCHEMA_VERSION or not isinstance(data["revision"], int):
        raise ValueError("record schema version or revision is invalid.")


@dataclass(slots=True)
class TaskSpec:
    command: list[str]
    working_directory: str
    requested_gpus: int
    requested_cpus: int | None = None
    lane: str = "gpu"

    def __post_init__(self) -> None:
        if not self.command or any(not isinstance(item, str) for item in self.command):
            raise ValueError("command must be a non-empty list of strings.")
        if not self.working_directory.startswith("/"):
            raise ValueError("working_directory must be absolute.")
        if self.lane == "gpu":
            if type(self.requested_gpus) is not int or self.requested_gpus <= 0:
                raise ValueError("GPU lane requested_gpus must be a positive integer.")
            if self.requested_cpus is not None:
                raise ValueError("GPU lane cannot contain requested_cpus.")
        elif self.lane == "cpu":
            if self.requested_gpus != 0:
                raise ValueError("CPU lane requested_gpus must be zero.")
            if type(self.requested_cpus) is not int or self.requested_cpus < 1:
                raise ValueError("CPU lane requested_cpus must be a positive integer.")
        else:
            raise ValueError("TaskSpec lane must be 'gpu' or 'cpu'.")

    def to_dict(self) -> dict[str, Any]:
        value = {"command": list(self.command), "working_directory": self.working_directory}
        if self.lane == "gpu":
            value.update({"lane": "gpu", "requested_gpus": self.requested_gpus})
        else:
            value.update({"lane": "cpu", "requested_cpus": self.requested_cpus})
        return value

    @property
    def is_cpu_only(self) -> bool:
        return self.lane == "cpu"


def _validate_ranked_placement(placement: object, *, group_name: str | None) -> None:
    if not isinstance(placement, dict) or set(placement) != {"mode", "machines"}:
        raise ValueError("ranked task placement must have exact fields {'mode', 'machines'}.")
    mode = placement["mode"]
    machines = placement["machines"]
    if mode not in RANKED_PLACEMENT_MODES:
        raise ValueError("ranked task placement.mode must be 'group' or 'machines'.")
    if not isinstance(machines, list):
        raise ValueError("ranked task placement.machines must be a list.")
    if mode == "group":
        if group_name is None:
            raise ValueError("standalone ungrouped tasks cannot use group placement mode.")
        if machines:
            raise ValueError("ranked task placement.machines must be empty when mode is 'group'.")
        return
    if not machines:
        raise ValueError("ranked task placement.machines must be non-empty when mode is 'machines'.")
    normalized = sorted(validate_identifier(item, "placement.machines") for item in machines)
    if normalized != machines or len(set(normalized)) != len(normalized):
        raise ValueError("ranked task placement.machines must contain unique sorted machine names.")


def _validate_ranked_scheduling(scheduling: object) -> None:
    if not isinstance(scheduling, dict) or set(scheduling) != {"queue_rank", "paused", "paused_at", "gather"}:
        raise ValueError(
            "ranked task scheduling must have exact fields {'queue_rank', 'paused', 'paused_at', 'gather'}."
        )
    if type(scheduling["queue_rank"]) is not int:
        raise ValueError("ranked task scheduling.queue_rank must be an integer.")
    if type(scheduling["paused"]) is not bool:
        raise ValueError("ranked task scheduling.paused must be a boolean.")
    paused_at = scheduling["paused_at"]
    if scheduling["paused"]:
        _validate_task_phase_changed_at(paused_at)
    elif paused_at is not None:
        raise ValueError("ranked task scheduling.paused_at must be null when paused is false.")
    gather = scheduling["gather"]
    if gather is not None:
        if not isinstance(gather, dict) or set(gather) != {"gather_id", "target_machine", "generation"}:
            raise ValueError(
                "ranked task scheduling.gather must have exact fields {'gather_id', 'target_machine', 'generation'}."
            )
        if not isinstance(gather["gather_id"], str) or not gather["gather_id"]:
            raise ValueError("ranked task scheduling.gather.gather_id must be a non-empty string.")
        validate_identifier(gather["target_machine"], "scheduling.gather.target_machine")
        if type(gather["generation"]) is not int or gather["generation"] < 1:
            raise ValueError("ranked task scheduling.gather.generation must be a positive integer.")


def _validate_legacy_placement_fields(placement_policy: object, placement_runtime: object) -> None:
    if not isinstance(placement_policy, dict) or not isinstance(placement_runtime, dict):
        raise ValueError("legacy task record must include both placement_policy and placement_runtime.")
    if placement_policy.get("sharing_mode") not in SHARING_MODES:
        raise ValueError("task sharing_mode is invalid.")
    validate_identifier(placement_policy.get("home_machine"), "placement_policy.home_machine")
    if placement_policy["sharing_mode"] == "private" and placement_runtime.get("queue_scope") == "shared":
        raise ValueError("private tasks cannot enter the shared queue.")
    proof = placement_runtime.get("offer_clock_evidence")
    if proof is not None:
        required = {"creator_observation", "deadline_monotonic_at"}
        observation_fields = {
            "observation_id",
            "provider",
            "observed_at",
            "monotonic_observed_at",
            "boot_id",
            "lower_error_seconds",
            "upper_error_seconds",
            "max_drift_rate",
            "provider_margin_seconds",
        }
        observation = proof.get("creator_observation") if isinstance(proof, dict) else None
        if (
            not isinstance(proof, dict)
            or set(proof) != required
            or not isinstance(observation, dict)
            or set(observation) != observation_fields
            or not isinstance(proof["deadline_monotonic_at"], (int, float))
        ):
            raise ValueError("timed offer clock proof is invalid.")


def _normalize_legacy_placement_to_ranked(
    placement_policy: dict[str, Any],
    *,
    group_name: str | None,
) -> dict[str, Any]:
    home = validate_identifier(placement_policy.get("home_machine"), "placement_policy.home_machine")
    if group_name is not None and placement_policy.get("sharing_mode") == "spillover":
        fallback = placement_policy.get("fallback_constraint", "group")
        if fallback == "group":
            return {"mode": "group", "machines": []}
        if isinstance(fallback, (list, tuple)):
            machines = sorted(
                {home, *(validate_identifier(item, "placement_policy.fallback_constraint") for item in fallback)}
            )
            return {"mode": "machines", "machines": machines}
    return {"mode": "machines", "machines": [home]}


def validate_task_record_for_project(task: "TaskRecord", *, ranked_queue: bool) -> None:
    """Enforce context-aware closed-union TaskRecord shape rules for a Project."""
    if not ranked_queue:
        if task.is_ranked_queue:
            raise ValueError(f"Task {task.task_id!r} uses ranked-queue-v1 shape inside a legacy cursor_v1 Project.")
        return
    if not task.is_ranked_queue and task.state.get("projection") not in TERMINAL_TASK_PHASES:
        raise ValueError(
            f"Task {task.task_id!r} uses legacy cursor_v1 non-terminal shape inside an active ranked-queue-v1 Project."
        )


@dataclass(slots=True)
class TaskRecord:
    task_id: str
    group_name: str | None
    group_membership_sequence: int | None
    submission_operation_id: str | None
    name: str | None
    depends_on_task_ids: list[str]
    ready_generation: int
    spec: TaskSpec
    placement_policy: dict[str, Any] | None
    placement_runtime: dict[str, Any] | None
    state: dict[str, Any]
    control: dict[str, Any]
    attempt_control: dict[str, Any]
    claim_control: dict[str, Any]
    meta: dict[str, Any]
    placement: dict[str, Any] | None = None
    scheduling: dict[str, Any] | None = None

    @property
    def is_ranked_queue(self) -> bool:
        return self.placement is not None and self.scheduling is not None

    @property
    def is_paused(self) -> bool:
        return bool(self.scheduling and self.scheduling.get("paused"))

    @property
    def queue_rank(self) -> int | None:
        return self.scheduling["queue_rank"] if self.scheduling is not None else None

    @property
    def gather_state(self) -> dict[str, Any] | None:
        return self.scheduling.get("gather") if self.scheduling is not None else None

    @property
    def gather_target(self) -> str | None:
        gather = self.gather_state
        if not isinstance(gather, dict):
            return None
        target = gather.get("target_machine")
        return target if isinstance(target, str) and target else None

    def __post_init__(self) -> None:
        validate_identifier(self.task_id, "task_id")
        validate_group_name(self.group_name)
        if not isinstance(self.depends_on_task_ids, list):
            raise ValueError("task depends_on_task_ids must be a list.")
        normalized_dependencies = sorted(
            validate_identifier(item, "depends_on_task_ids") for item in self.depends_on_task_ids
        )
        if normalized_dependencies != self.depends_on_task_ids or len(set(normalized_dependencies)) != len(
            normalized_dependencies
        ):
            raise ValueError("task depends_on_task_ids must contain unique sorted task IDs.")
        if self.task_id in self.depends_on_task_ids:
            raise ValueError("task cannot depend on itself.")
        _check_meta(self.meta)
        if type(self.ready_generation) is not int or self.ready_generation < 0:
            raise ValueError("task ready_generation must be a non-negative integer.")
        if self.state.get("projection") not in TASK_PHASES:
            raise ValueError("task state projection is invalid.")
        _validate_task_phase_changed_at(self.state.get("phase_changed_at"))

        has_legacy_policy = self.placement_policy is not None
        has_legacy_runtime = self.placement_runtime is not None
        has_ranked_placement = self.placement is not None
        has_ranked_scheduling = self.scheduling is not None
        has_any_legacy = has_legacy_policy or has_legacy_runtime
        has_any_ranked = has_ranked_placement or has_ranked_scheduling

        if has_any_legacy and has_any_ranked:
            raise ValueError(
                "mixed-shape task record cannot combine legacy placement_policy/runtime with ranked placement/scheduling."
            )
        if has_any_ranked:
            if not has_ranked_placement:
                raise ValueError("ranked task record must include both placement and scheduling.")
            _validate_ranked_placement(self.placement, group_name=self.group_name)
            if has_ranked_scheduling:
                _validate_ranked_scheduling(self.scheduling)
            elif self.state.get("projection") not in TERMINAL_TASK_PHASES:
                raise ValueError("ranked task record must include both placement and scheduling.")
        elif has_any_legacy:
            if not (has_legacy_policy and has_legacy_runtime):
                raise ValueError("legacy task record must include both placement_policy and placement_runtime.")
            _validate_legacy_placement_fields(self.placement_policy, self.placement_runtime)
        else:
            raise ValueError(
                "task record must provide either legacy placement_policy/runtime or ranked placement/scheduling."
            )

        claim = self.claim_control.get("active_claim")
        if claim is not None:
            if not isinstance(claim, dict) or claim.get("authority_mode") not in {"bounded_lease", "holder_bound"}:
                raise ValueError("active claim authority mode is invalid.")
            if claim["authority_mode"] == "bounded_lease":
                required = {"clock_error_bound_seconds", "clock_provider", "clock_observation_id", "lease_expires_at"}
                if not required.issubset(claim):
                    raise ValueError("bounded lease claim lacks clock evidence.")
            elif any(
                claim.get(key) is not None
                for key in ("clock_error_bound_seconds", "clock_provider", "clock_observation_id", "lease_expires_at")
            ):
                raise ValueError("holder-bound claim cannot contain lease evidence.")

    @classmethod
    def new_ranked(
        cls,
        *,
        task_id: str,
        machine: str,
        spec: TaskSpec,
        queue_rank: int,
        group_name: str | None = None,
        name: str | None = None,
        placement_mode: str | None = None,
        placement_machines: list[str] | None = None,
        operation_id: str | None = None,
        depends_on_task_ids: list[str] | None = None,
        paused: bool = False,
        paused_at: str | None = None,
        gather: dict[str, Any] | None = None,
    ) -> "TaskRecord":
        validate_identifier(task_id, "task_id")
        validate_identifier(machine, "machine_name")
        validate_group_name(group_name)
        now = utc_now()
        if placement_mode is None:
            if group_name is not None:
                resolved_mode = "group"
                resolved_machines: list[str] = []
            else:
                resolved_mode = "machines"
                resolved_machines = [machine]
        else:
            resolved_mode = placement_mode
            if resolved_mode == "group":
                resolved_machines = []
            else:
                resolved_machines = sorted(set(placement_machines or [machine]))
        return cls(
            task_id=task_id,
            group_name=group_name,
            group_membership_sequence=None,
            submission_operation_id=operation_id,
            name=name,
            depends_on_task_ids=sorted(depends_on_task_ids or []),
            ready_generation=0,
            spec=spec,
            placement_policy=None,
            placement_runtime=None,
            placement={"mode": resolved_mode, "machines": resolved_machines},
            scheduling={
                "queue_rank": queue_rank,
                "paused": paused,
                "paused_at": (paused_at or now) if paused else None,
                "gather": gather,
            },
            state={"projection": "queued", "reason": "task_paused" if paused else None, "phase_changed_at": now},
            control={
                "cancellation_requested_at": None,
                "cancellation_operation_id": None,
                "terminate_running": False,
                "requested_by": None,
                "termination_acknowledged_at": None,
                "termination_result": None,
                "cleanup_operation_id": None,
                "cleanup_state": None,
            },
            attempt_control={"next_attempt_number": 1, "current_attempt_id": None, "current_attempt_number": None},
            claim_control={"fencing_epoch": 0, "active_claim": None},
            meta=_meta(machine),
        )

    def to_dict(self) -> dict[str, Any]:
        if self.placement is None:
            raise ValueError("TaskRecord.to_dict() requires canonical Fork B+ placement.")
        body: dict[str, Any] = {
            "task_id": self.task_id,
            "group_name": self.group_name,
            "group_membership_sequence": self.group_membership_sequence,
            "submission_operation_id": self.submission_operation_id,
            "name": self.name,
            "depends_on_task_ids": list(self.depends_on_task_ids),
            "ready_generation": self.ready_generation,
            "spec": self.spec.to_dict(),
            "placement": self.placement,
            "scheduling": self.scheduling,
            "state": self.state,
            "control": self.control,
            "attempt_control": self.attempt_control,
            "claim_control": self.claim_control,
        }
        return {"meta": self.meta, "task": body}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TaskRecord":
        if not isinstance(data, dict) or set(data) != {"meta", "task"}:
            raise ValueError("task document must contain exact top-level keys {'meta', 'task'}.")
        task = data["task"]
        if not isinstance(task, dict):
            raise ValueError("task document 'task' section must be an object.")
        common_keys = {
            "task_id",
            "group_name",
            "group_membership_sequence",
            "submission_operation_id",
            "name",
            "depends_on_task_ids",
            "ready_generation",
            "spec",
            "state",
            "control",
            "attempt_control",
            "claim_control",
        }
        legacy_keys = {"placement_policy", "placement_runtime"}
        ranked_keys = {"placement", "scheduling"}
        extra_keys = set(task) - common_keys
        state_doc = task.get("state")
        projection = state_doc.get("projection") if isinstance(state_doc, dict) else None
        if extra_keys == legacy_keys:
            if projection in TERMINAL_TASK_PHASES:
                _validate_legacy_placement_fields(task["placement_policy"], task["placement_runtime"])
                placement_policy = None
                placement_runtime = None
                placement = _normalize_legacy_placement_to_ranked(
                    task["placement_policy"],
                    group_name=task.get("group_name"),
                )
                scheduling = None
            else:
                raise ValueError(
                    f"Non-terminal legacy cursor_v1 TaskRecord {task.get('task_id')!r} is rejected; "
                    "activate ranked-queue-v1 before reading/writing live Tasks."
                )
        elif extra_keys == ranked_keys:
            placement_policy = None
            placement_runtime = None
            placement = task["placement"]
            scheduling = task["scheduling"]
        else:
            raise ValueError(f"task record has invalid or mixed placement/scheduling fields: {sorted(extra_keys)!r}.")
        raw_deps = task.get("depends_on_task_ids")
        if "depends_on_task_ids" not in task or type(raw_deps) is not list:
            raise ValueError("task depends_on_task_ids must be a list.")
        spec_value = dict(task["spec"])
        lane = spec_value.pop("lane")
        if lane == "cpu":
            spec_value.setdefault("requested_gpus", 0)
        return cls(
            meta=copy.deepcopy(data["meta"]),
            task_id=task["task_id"],
            group_name=task.get("group_name"),
            group_membership_sequence=task.get("group_membership_sequence"),
            submission_operation_id=task.get("submission_operation_id"),
            name=task.get("name"),
            depends_on_task_ids=copy.deepcopy(raw_deps),
            ready_generation=task.get("ready_generation", 0),
            spec=TaskSpec(lane=lane, **copy.deepcopy(spec_value)),
            placement_policy=copy.deepcopy(placement_policy),
            placement_runtime=copy.deepcopy(placement_runtime),
            placement=copy.deepcopy(placement),
            scheduling=copy.deepcopy(scheduling),
            state=copy.deepcopy(task["state"]),
            control=copy.deepcopy(task["control"]),
            attempt_control=copy.deepcopy(task["attempt_control"]),
            claim_control=copy.deepcopy(task["claim_control"]),
        )


@dataclass(slots=True)
class AttemptRecord:
    attempt_id: str
    task_id: str
    attempt_number: int
    phase: str
    machine_name: str
    assigned_gpus: list[int]
    reservation_id: str
    current_fencing_token: int
    token_history: list[int]
    lease: dict[str, Any]
    authority_mode: str | None
    authorization: dict[str, Any]
    process: dict[str, Any]
    termination: dict[str, Any]
    timestamps: dict[str, Any]
    result: dict[str, Any]
    meta: dict[str, Any]

    def __post_init__(self) -> None:
        validate_identifier(self.attempt_id, "attempt_id")
        validate_identifier(self.task_id, "task_id")
        validate_identifier(self.machine_name, "machine_name")
        allow_historical = self.phase == "orphaned" and _ALLOW_HISTORICAL_ORPHANED_READ.get()
        if self.phase not in ATTEMPT_PHASES and not allow_historical:
            raise ValueError(f"Unsupported Attempt phase: {self.phase!r}.")
        if self.authority_mode is None:
            if self.phase not in {"succeeded", "failed", "cancelled"}:
                raise ValueError("Only a terminal Attempt may have no execution authority.")
        elif self.authority_mode not in AUTHORITY_MODES:
            raise ValueError("attempt authority mode is invalid.")
        _check_meta(self.meta)

    @classmethod
    def claimed(
        cls,
        task: TaskRecord,
        machine: str,
        gpus: list[int],
        reservation_id: str,
        token: int,
        *,
        authority_mode: str,
        clock_evidence: dict[str, Any] | None,
        lease_seconds: int = 60,
        attempt_id: str | None = None,
    ) -> "AttemptRecord":
        attempt_id = attempt_id or new_id()
        now = utc_now()
        expires = (
            None
            if authority_mode == "holder_bound"
            else (datetime.now(timezone.utc) + timedelta(seconds=lease_seconds))
            .replace(microsecond=0)
            .isoformat()
            .replace("+00:00", "Z")
        )
        return cls(
            attempt_id,
            task.task_id,
            task.attempt_control["next_attempt_number"],
            "claimed",
            machine,
            list(gpus),
            reservation_id,
            token,
            [token],
            {"claimed_at": now, "renewed_at": now, "expires_at": expires, "clock_evidence": clock_evidence},
            authority_mode,
            {"group_name": task.group_name, "group_dispatch_epoch": None, "group_worker_set_epoch": None},
            {
                "wrapper_pid": None,
                "wrapper_start_time_ticks": None,
                "process_group_id": None,
                "process_group_start_time_ticks": None,
                "local_process_manifest": "",
                "log_references": [],
                "standard_log_layout": "shared-task-attempt-v1",
            },
            {"requested_by_operation_id": None, "requested_at": None, "acknowledged_at": None, "result": None},
            {
                "launch_authorized_at": None,
                "process_created_at": None,
                "running_at": None,
                "recovered_at": None,
                "finished_at": None,
            },
            {"exit_code": None, "signal": None, "category": None, "reason": None},
            _meta(machine),
        )

    def to_dict(self) -> dict[str, Any]:
        if self.phase not in ATTEMPT_PHASES:
            raise ValueError(f"Unsupported Attempt phase for write: {self.phase!r}.")
        values = {
            key: getattr(self, key)
            for key in (
                "attempt_id",
                "task_id",
                "attempt_number",
                "phase",
                "machine_name",
                "assigned_gpus",
                "reservation_id",
                "current_fencing_token",
                "token_history",
                "lease",
                "authority_mode",
                "authorization",
                "process",
                "termination",
                "timestamps",
                "result",
            )
        }
        timestamps = values["timestamps"]
        if isinstance(timestamps, dict) and "orphaned_at" in timestamps and timestamps["orphaned_at"] is None:
            values["timestamps"] = {k: v for k, v in timestamps.items() if k != "orphaned_at"}
        return {"meta": self.meta, "attempt": values}

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, allow_historical_orphaned: bool = False) -> "AttemptRecord":
        value = dict(data["attempt"])
        if allow_historical_orphaned and value.get("phase") == "orphaned":
            token = _ALLOW_HISTORICAL_ORPHANED_READ.set(True)
            try:
                return cls(meta=data["meta"], **value)
            finally:
                _ALLOW_HISTORICAL_ORPHANED_READ.reset(token)
        return cls(meta=data["meta"], **value)

    @classmethod
    def from_dict_for_task(cls, data: dict[str, Any], *, task: TaskRecord | None) -> "AttemptRecord":
        """Decode an Attempt with Task-aware historical ``orphaned`` tolerance.

        A persisted ``orphaned`` Attempt is readable read-only only when it is
        NOT ``task.attempt_control["current_attempt_id"]`` (or when ``task`` is
        ``None`` after Task deletion). Active/current ``orphaned`` Attempts
        always fail closed.
        """
        attempt = cls.from_dict(data, allow_historical_orphaned=True)
        if attempt.phase == "orphaned" and task is not None:
            if attempt.attempt_id == task.attempt_control.get("current_attempt_id"):
                raise ValueError(f"Active current Attempt {attempt.attempt_id!r} has retired phase 'orphaned'.")
        return attempt


def validate_gpu_limit(value: Any, label: str = "gpu_limit_gpus") -> int | None:
    """Validate and return a Group Worker GPU limit."""
    if value is None:
        return None
    if type(value) is not int or value <= 0:
        raise ValueError(f"{label} must be a positive integer or null.")
    return value


def normalize_worker_member(worker: dict[str, Any], *, machine: str = "worker") -> dict[str, Any]:
    """Validate one canonical persisted Worker member."""
    if not isinstance(worker, dict):
        raise ValueError(f"{machine!r} Worker record must be a mapping.")
    required = {"state", "scheduling_role", "gpu_limit_gpus"}
    missing = sorted(required - set(worker))
    if missing:
        raise ValueError(f"{machine!r} Worker is missing required fields: {', '.join(missing)}.")
    state = worker["state"]
    role = worker["scheduling_role"]
    if role not in WORKER_ROLES:
        raise ValueError(f"{machine!r} Worker scheduling_role is invalid.")
    if state not in {"active", "draining", "removing"}:
        raise ValueError(f"{machine!r} Worker state is invalid.")
    if "borrow_limit_gpus" in worker:
        raise ValueError(f"{machine!r} Worker has obsolete borrow_limit_gpus.")
    worker["gpu_limit_gpus"] = validate_gpu_limit(worker["gpu_limit_gpus"], f"{machine}.gpu_limit_gpus")
    return worker


def normalize_group_record(data: dict[str, Any]) -> dict[str, Any]:
    """Validate canonical Group fields without writing historical defaults."""
    group = data.get("group")
    if not isinstance(group, dict) or not isinstance(group.get("worker_set"), dict):
        raise ValueError("Group Worker Set is malformed.")
    # Historical Group records predate submission-owned publication.  A read
    # projection may normalize the absent additive field, but callers must
    # explicitly persist it before relying on provenance.
    group.setdefault("creation_operation_id", None)
    creation_operation_id = group["creation_operation_id"]
    if creation_operation_id is not None:
        validate_identifier(creation_operation_id, "creation_operation_id")
    for machine, worker in group["worker_set"].items():
        normalize_worker_member(worker, machine=str(machine))
    return data


def new_group(name: str, machine: str, *, creation_operation_id: str | None = None) -> dict[str, Any]:
    validate_group_name(name)
    if creation_operation_id is not None:
        validate_identifier(creation_operation_id, "creation_operation_id")
    return {
        "meta": _meta(machine),
        "group": {
            "name": name,
            "creation_operation_id": creation_operation_id,
            "dispatch_state": "active",
            "dispatch_epoch": 0,
            "worker_set_epoch": 0,
            "next_membership_sequence": 1,
            "pending_submission_commit": None,
            "worker_set": {},
            "cancellation_barriers": [],
        },
    }


def new_worker_member(
    *, scheduling_role: str = "primary", gpu_limit_gpus: int | None = None, added_by_operation: str | None = None
) -> dict[str, Any]:
    if scheduling_role not in WORKER_ROLES:
        raise ValueError("scheduling_role must be 'primary' or 'borrow'.")
    gpu_limit_gpus = validate_gpu_limit(gpu_limit_gpus)
    return {
        "state": "active",
        "scheduling_role": scheduling_role,
        "gpu_limit_gpus": gpu_limit_gpus,
        "state_epoch": 0,
        "added_at": utc_now(),
        "added_by_operation": added_by_operation,
        "drain_requested_at": None,
        "remove_requested_at": None,
        "terminate_running": False,
    }


def new_submission(
    *,
    operation_id: str,
    kind: str,
    key: str,
    raw_digest: str,
    machine: str,
    target_group: str | None,
    resolved_context: dict[str, Any],
) -> dict[str, Any]:
    return {
        "meta": _meta(machine),
        "submission": {
            "operation_id": operation_id,
            "kind": kind,
            "idempotency_key": key,
            "raw_request_digest": raw_digest,
            "resolved_context_digest": hashlib.sha256(
                json.dumps(resolved_context, sort_keys=True).encode()
            ).hexdigest(),
            "original_submitting_machine": machine,
            "target_group": target_group,
            "state": "preparing",
            "resolved_context": resolved_context,
            "commit_plan": {"group_membership_sequences": None, "pending_group_revision": None},
            "staged_task_count": len(resolved_context["task_ids"]),
            "committed_at": None,
            "failure_reason": None,
            "failure_diagnostic": None,
        },
    }
