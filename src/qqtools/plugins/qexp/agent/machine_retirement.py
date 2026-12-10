"""Preview and confirm Project-side retirement of an expired machine generation."""

from __future__ import annotations

import hashlib
import json
import stat
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ..config_types import RootConfig
from ..infrastructure.clock import parse_utc
from ..layout import save_machine_registration, validate_root_contract
from ..runtime.authority_scan import validate_evidence_path
from ..runtime.lease import lease_policy_lock_path, load_lease_policy
from ..runtime.locks import exclusive, machine_lock, schema_lock
from ..runtime.paths import attempt_path, lock_path, shared_paths
from ..runtime.records import AttemptRecord, TaskRecord, utc_now, validate_identifier
from ..runtime.registration_protocol import (
    MAX_REGISTRATION_RECORD_BYTES,
    _read_protocol_record,
    assert_name_unreserved,
    read_registration_document,
    validate_registration,
)
from ..runtime.store import read_json, require_json_size
from .bindings import ProjectBinding
from .config import validate_agent_name
from .context import MachineRuntime
from .inventory import canonical_shared_root
from .project_io.supervision.terminal_convergence import _has_superseded_ownership


def _directory_identity(path: Path) -> tuple[int, int]:
    metadata = path.lstat()
    if not stat.S_ISDIR(metadata.st_mode):
        raise RuntimeError(f"Project directory is redirected or unavailable: {path}")
    return metadata.st_dev, metadata.st_ino


class _RetirementScope:
    """Verify that the retirement write stays within the Project directories we locked."""

    def __init__(self, root: Path, cfg: RootConfig) -> None:
        self.root = root
        paths = shared_paths(root)
        required = (
            root,
            paths["locks"],
            paths["locks"] / "machines",
            paths["project"],
            paths["schema"],
            paths["machines"],
            paths["machines"] / cfg.machine_name,
        )
        if root.resolve(strict=True) != root:
            raise RuntimeError("Project root is redirected during retirement.")
        try:
            self.directories = {path: _directory_identity(path) for path in required}
        except FileNotFoundError as exc:
            raise RuntimeError(f"Project directory is missing: {exc.filename}") from exc
        self.lock_paths = (
            lock_path(root, "schema"),
            paths["locks"] / "registrations.lock",
            lock_path(root, "machines", cfg.machine_name),
        )
        self.locks = {path: self._lock_identity(path) for path in self.lock_paths}

    def _lock_identity(self, path: Path) -> tuple[int, int] | None:
        if not validate_evidence_path(path, self.root):
            return None
        metadata = path.lstat()
        return metadata.st_dev, metadata.st_ino

    def record_acquired_locks(self) -> None:
        for path, expected in self.locks.items():
            current = self._lock_identity(path)
            if current is None or (expected is not None and expected != current):
                raise RuntimeError("Project registration lock identity changed.")
            self.locks[path] = current

    def check_current(self) -> None:
        try:
            changed = self.root.resolve(strict=True) != self.root or any(
                _directory_identity(path) != identity for path, identity in self.directories.items()
            )
        except FileNotFoundError:
            changed = True
        if changed:
            raise RuntimeError("Project directories changed during retirement.")
        if any(self._lock_identity(path) != identity for path, identity in self.locks.items()):
            raise RuntimeError("Project registration lock identity changed.")


def _observe_project_id(root: Path) -> str:
    path = shared_paths(root)["project"] / "identity.json"
    try:
        envelope = _read_protocol_record(path)
    except (OSError, RuntimeError) as exc:
        raise RuntimeError(f"Project identity cannot be read at {path}: {exc}") from exc
    record = envelope.get("project") if envelope is not None else None
    stable_id = record.get("project_id") if isinstance(record, dict) else None
    if (
        not isinstance(stable_id, str)
        or not stable_id
        or stable_id == "."
        or any(token in stable_id for token in ("/", "\\", "..", "\x00"))
        or record.get("shared_root") != str(root)
    ):
        raise RuntimeError(f"Project identity does not match the selected Project at {path}.")
    return stable_id


def _observe_binding(
    runtime: MachineRuntime, root: Path, selected_project_id: str, runtime_id: str
) -> ProjectBinding | None:
    _, bindings = runtime.load_registry_uncached()
    matches = [
        binding for binding in bindings if binding.project_id == selected_project_id or binding.shared_root == root
    ]
    if not matches:
        return None
    if len(matches) != 1:
        raise RuntimeError("Local registry has multiple bindings matching the selected Project.")
    binding = matches[0]
    if (
        binding.project_id != selected_project_id
        or binding.shared_root != root
        or binding.runtime_instance_id != runtime_id
        or binding.runtime_root not in {None, str(runtime.root)}
        or not binding.registration_generation
        or binding.machine_name == "."
        or "\x00" in binding.machine_name
    ):
        raise RuntimeError("Local registry binding does not match the selected Project and machine runtime.")
    return binding


def _observe_registration(cfg: RootConfig, selected_project_id: str) -> dict | None:
    try:
        envelope = read_registration_document(cfg)
        if envelope is None:
            return None
        record = envelope.get("registration")
        validate_registration(record, selected_project_id, cfg)
        runtime_root = record["runtime_root"]
        runtime_path = Path(runtime_root)
        if (
            runtime_path.anchor != "/"
            or ".." in runtime_path.parts
            or "\x00" in runtime_root
            or str(runtime_path) != runtime_root
        ):
            raise RuntimeError("registration runtime_root is not a canonical absolute path.")
    except (OSError, RuntimeError, TypeError) as exc:
        raise RuntimeError(f"Project registration for {cfg.machine_name!r} cannot be read or validated: {exc}") from exc
    return record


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
    scope = _RetirementScope(root, cfg)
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
