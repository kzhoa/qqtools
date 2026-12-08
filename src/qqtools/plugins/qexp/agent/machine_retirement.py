"""Preview and confirm Project-side retirement of an expired machine generation."""

from __future__ import annotations

import hashlib
import json
import stat
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ..config_types import RootConfig
from ..layout import save_machine_registration, validate_root_contract
from ..lease import lease_policy_lock_path, load_lease_policy, parse_utc
from ..runtime.locks import exclusive, machine_lock, schema_lock
from ..runtime.paths import attempt_path, shared_paths
from ..runtime.records import AttemptRecord, TaskRecord, utc_now, validate_identifier
from ..runtime.registration_protocol import (
    MAX_REGISTRATION_RECORD_BYTES,
    assert_name_unreserved,
    reservation_path,
    validate_registration,
)
from ..runtime.store import read_json, require_json_size
from ..runtime.takeover_registration import _RegistrationScope
from .config import validate_agent_name
from .context import MachineRuntime
from .inventory import canonical_shared_root
from .project_io_terminal import _has_superseded_ownership
from .project_takeover import _observe_binding, _observe_project_id, _observe_registration


def _directory_stamp(path: Path) -> tuple[int, int, int]:
    st = path.lstat()
    if not stat.S_ISDIR(st.st_mode):
        raise ValueError(f"Invalid ownership evidence directory: {path}")
    return st.st_dev, st.st_ino, st.st_ctime_ns


def _ownership(cfg: RootConfig):
    """Capture atomic-record directory revisions before enumerating their entries."""
    paths = shared_paths(cfg.shared_root)
    stamps = {}

    def entries(directory):
        stamps[directory] = _directory_stamp(directory)
        return directory.iterdir()

    directories = {directory.name: directory for directory in entries(paths["attempts"])}
    blockers = []
    for path in entries(paths["tasks"]):
        if not stat.S_ISREG(path.lstat().st_mode):
            raise ValueError(f"Invalid Task evidence: {path}")
        task = TaskRecord.from_dict(read_json(path))
        if path.name != f"{task.task_id}.json":
            raise ValueError(f"Task identity differs from {path}")
        attempts = {}
        directory = directories.pop(task.task_id, None)
        for file in entries(directory) if directory is not None else ():
            if not stat.S_ISREG(file.lstat().st_mode):
                raise ValueError(f"Invalid Attempt evidence: {file}")
            attempt = AttemptRecord.from_dict(read_json(file))
            if (
                type(attempt.attempt_number) is not int
                or attempt.attempt_number < 1
                or file != attempt_path(cfg.shared_root, attempt.task_id, attempt.attempt_number)
            ):
                raise ValueError(f"Attempt identity differs from {file}")
            attempts[attempt.attempt_number] = attempt
            if attempt.machine_name != cfg.machine_name or attempt.phase in {"succeeded", "failed", "cancelled"}:
                continue
            if attempt.phase == "orphaned" and (
                task.claim_control["active_claim"] is None
                and task.claim_control["fencing_epoch"] > attempt.current_fencing_token
                and (
                    task.state["reason"] in {"cancelled_by_user", "orphan_superseded_by_retry"}
                    or (task.attempt_control["current_attempt_number"] or 0) > attempt.attempt_number
                )
            ):
                continue
            if not _has_superseded_ownership(cfg, task, attempt):
                blockers.append(attempt.attempt_id)
        _validate_task_ownership(task, attempts)
    for directory in directories.values():
        if any(entries(directory)):
            raise ValueError(f"Attempt without a corresponding Task: {directory}")
    return stamps, sorted(set(blockers))


def _validate_task_ownership(task: TaskRecord, attempts: dict[int, AttemptRecord]) -> None:
    number = task.attempt_control["current_attempt_number"]
    if number is not None and type(number) is not int:
        raise ValueError(f"Invalid Attempt number for Task {task.task_id}")
    current = attempts.get(number)
    attempt_id = task.attempt_control["current_attempt_id"]
    claim = task.claim_control["active_claim"]
    phase = task.state["projection"]
    next_number = task.attempt_control["next_attempt_number"]
    if (
        type(next_number) is not int
        or next_number < 1
        or (number is None and (next_number != 1 or attempts))
        or len(attempts) != next_number - 1
        or max(attempts, default=0) >= next_number
        or (number is not None and next_number != number + 1)
    ):
        raise ValueError(f"Inconsistent Attempt sequence for Task {task.task_id}")
    if number is not None and (number < 1 or current is None):
        raise ValueError(f"Missing or inconsistent Attempt for Task {task.task_id}")
    if attempt_id is not None and (current is None or current.attempt_id != attempt_id):
        raise ValueError(f"Missing or inconsistent Attempt for Task {task.task_id}")
    if claim is not None:
        if (
            current is None
            or attempt_id != current.attempt_id
            or phase != "running"
            or current.phase not in {"claimed", "starting", "running", "orphaned"}
            or (
                current.machine_name,
                current.attempt_id,
                current.attempt_number,
                current.current_fencing_token,
                current.reservation_id,
            )
            != (
                claim["machine_name"],
                claim["attempt_id"],
                claim["attempt_number"],
                claim["fencing_token"],
                claim["reservation_id"],
            )
        ):
            raise ValueError(f"Inconsistent claim for Task {task.task_id}")
    elif phase == "running":
        raise ValueError(f"Running Task {task.task_id} has no active claim")


def retire_machine(runtime: MachineRuntime, path: str, machine: str, plan_id: str | None) -> dict:
    """Preview or commit an expired peer retirement using the confirmed inventory."""
    root = canonical_shared_root(Path(path).expanduser())
    name = validate_agent_name(machine)
    validate_identifier(name, "machine_name")
    if name == "." or "\x00" in name:
        raise ValueError("Invalid target machine name")
    cfg = RootConfig.from_canonical_paths(root, root.parent, name, runtime.root)
    scope = _RegistrationScope(root, [cfg], reservation_path(cfg).parent)
    validate_root_contract(cfg)
    project_id = _observe_project_id(root)
    runtime_id = runtime.observe_instance_id()
    stamps, blockers = _ownership(cfg)
    inventory_digest = hashlib.sha256(
        json.dumps(sorted((str(directory), stamp) for directory, stamp in stamps.items())).encode()
    ).hexdigest()
    with (
        runtime.registry_guard(),
        exclusive(shared_paths(root)["locks"] / "registrations.lock"),
        machine_lock(root, name),
    ):
        with schema_lock(root, blocking=False) as acquired, exclusive(lease_policy_lock_path(cfg)):
            if not acquired:
                raise RuntimeError("Project schema is busy. Retry retirement.")
            scope.record_acquired_locks()
            scope.check_current()
            if _observe_project_id(root) != project_id:
                raise RuntimeError("Project identity changed.")
            validate_root_contract(cfg)
            binding = _observe_binding(runtime, root, project_id, runtime_id)
            if binding is None or binding.machine_name == name:
                raise RuntimeError(
                    "Select a peer of the invoking Project binding. Use project remove for the local machine."
                )
            actor = _observe_registration(binding.root_config(), project_id)
            if (
                actor is None
                or actor["state"] != "eligible"
                or (actor["generation"], actor["runtime_instance_id"], actor["runtime_root"])
                != (binding.registration_generation, runtime_id, str(runtime.root))
            ):
                raise RuntimeError("The invoking Project binding no longer owns its registration.")
            assert_name_unreserved(cfg)
            record = _observe_registration(cfg, project_id)
            if record is None or record["state"] != "eligible" or record["runtime_instance_id"] == runtime_id:
                raise RuntimeError("Retirement requires an existing peer registration in eligible state.")
            expiry = parse_utc(record["eligibility_expires_at"])
            skew = timedelta(seconds=load_lease_policy(cfg).max_clock_skew_seconds)
            if datetime.now(timezone.utc) <= expiry + skew:
                raise RuntimeError("The target lease has not expired beyond the clock skew allowance.")
            if any(_directory_stamp(directory) != stamp for directory, stamp in stamps.items()):
                raise RuntimeError("Task or Attempt evidence changed during inspection. Retry retirement.")
            witness = [
                project_id,
                str(root),
                binding.machine_name,
                runtime_id,
                record,
                binding.registration_generation,
                inventory_digest,
            ]
            fingerprint = hashlib.sha256(json.dumps(witness, sort_keys=True).encode()).hexdigest()
            result = {
                "action": "machine_retirement",
                "status": "blocked" if blockers else "preview",
                "machine_name": name,
                "project_id": project_id,
                "shared_root": str(root),
                "generation": record["generation"],
                "eligibility_expires_at": record["eligibility_expires_at"],
                "unresolved_work": blockers,
                "plan_id": None if blockers else fingerprint,
            }
            if plan_id is not None:
                if blockers or plan_id != fingerprint:
                    raise RuntimeError("Retirement plan is stale or ownership is unresolved. Preview again.")
                retired = {
                    **record,
                    "state": "retired",
                    "retired_at": utc_now(),
                    "retired_by_machine": binding.machine_name,
                    "retired_reason": "operator_retired_expired_peer",
                    "retired_generation": record["generation"],
                }
                validate_registration(retired, project_id, cfg)
                require_json_size(
                    {"registration": retired}, max_bytes=MAX_REGISTRATION_RECORD_BYTES, record_type="registration"
                )
                scope.check_current()
                save_machine_registration(cfg, {"registration": retired})
                result["status"] = "retired"
            return result
