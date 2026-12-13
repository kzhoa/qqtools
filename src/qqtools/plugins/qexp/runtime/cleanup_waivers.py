"""Lock-free L1-compatible cleanup acknowledgement waivers for retired, superseded, and unregistered peers."""

from __future__ import annotations

import stat
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from ..config_types import RootConfig
from .paths import attempt_path, shared_paths
from .records import AttemptRecord, TaskRecord, utc_now, validate_identifier
from .registration_authority import registration_state
from .registration_protocol import assert_name_unreserved, read_registration_document
from .store import read_json
from .supersession import has_supersession_annotation, resolve_supersession_receipt

WAIVED_REASON_MACHINE_RETIRED = "machine_retired"
WAIVED_REASON_MACHINE_SUPERSEDED = "machine_superseded"
WAIVED_REASON_UNREGISTERED_MACHINE = "operator_waived_unregistered_machine"

VALID_WAIVED_REASONS = frozenset(
    {
        WAIVED_REASON_MACHINE_RETIRED,
        WAIVED_REASON_MACHINE_SUPERSEDED,
        WAIVED_REASON_UNREGISTERED_MACHINE,
    }
)

_RETIRED_PROVENANCE_FIELDS = ("retired_at", "retired_generation")
_SUPERSEDED_PROVENANCE_FIELDS = (
    "superseded_at",
    "superseded_by_machine",
    "superseded_generation",
    "superseded_by_generation",
)


def _validate_machine_name(machine_name: str) -> str:
    """Validate and normalize a logical machine identifier without upward agent imports."""
    if not isinstance(machine_name, str) or not machine_name.strip():
        raise ValueError("machine_name must be a non-empty string.")
    value = machine_name.strip()
    if "/" in value or "\\" in value or ".." in value or "\x00" in value or value == ".":
        raise ValueError(f"Invalid target machine name: {machine_name!r}.")
    validate_identifier(value, "machine_name")
    return value


def _validate_utc_timestamp_string(now: str | None) -> str:
    if now is None:
        return utc_now()
    if not isinstance(now, str) or not now.strip():
        raise ValueError("Acknowledgement timestamp must be a non-empty UTC string.")
    return now


def build_waived_acknowledgement(
    actor_machine: str,
    *,
    reason: str,
    now: str | None = None,
    registration: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an L1-compatible ``acknowledgements[machine]`` entry for a waived peer."""
    actor = _validate_machine_name(actor_machine)
    if reason not in VALID_WAIVED_REASONS:
        raise ValueError(f"Unsupported cleanup waiver reason: {reason!r}.")
    timestamp = _validate_utc_timestamp_string(now)
    entry: dict[str, Any] = {
        "acknowledged_at": timestamp,
        "removed": [],
        "waived": True,
        "waived_reason": reason,
        "waived_by_machine": actor,
    }
    if isinstance(registration, Mapping):
        if reason == WAIVED_REASON_MACHINE_RETIRED:
            for field in _RETIRED_PROVENANCE_FIELDS:
                value = registration.get(field)
                if isinstance(value, str) and value:
                    entry[field] = value
        elif reason == WAIVED_REASON_MACHINE_SUPERSEDED:
            for field in _SUPERSEDED_PROVENANCE_FIELDS:
                value = registration.get(field)
                if isinstance(value, str) and value:
                    entry[field] = value
    return entry


def _observe_auto_waiver_registration(cfg: RootConfig, machine_name: str) -> tuple[str, dict[str, Any]] | None:
    """Inspect a peer's ``registration.json`` lock-free; fail closed unless retired or superseded."""
    if not isinstance(machine_name, str) or not machine_name or machine_name == cfg.machine_name:
        return None
    try:
        name = _validate_machine_name(machine_name)
        if name != machine_name or name == cfg.machine_name:
            return None
        target = RootConfig.from_canonical_paths(cfg.shared_root, cfg.project_root, name, cfg.runtime_root)
        document = read_registration_document(target)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError):
        return None
    if document is None:
        return None
    record = document.get("registration")
    if not isinstance(record, dict):
        return None
    state = registration_state(record)
    if state == "retired":
        return WAIVED_REASON_MACHINE_RETIRED, record
    if state == "superseded":
        return WAIVED_REASON_MACHINE_SUPERSEDED, record
    return None


def preview_automatic_cleanup_waivers(
    cfg: RootConfig,
    required_machines: Iterable[str],
    acknowledgements: Mapping[str, Any],
) -> dict[str, str]:
    """Return ``{machine_name: waived_reason}`` for unacknowledged peers eligible for automatic waiver."""
    preview: dict[str, str] = {}
    candidates = sorted({machine for machine in required_machines if isinstance(machine, str) and machine})
    for machine in candidates:
        if machine == cfg.machine_name or machine in acknowledgements:
            continue
        observed = _observe_auto_waiver_registration(cfg, machine)
        if observed is not None:
            reason, _ = observed
            preview[machine] = reason
    return preview


def resolve_automatic_cleanup_waivers(
    cfg: RootConfig,
    required_machines: Iterable[str],
    acknowledgements: dict[str, Any],
    *,
    now: str | None = None,
) -> list[str]:
    """Populate ``acknowledgements`` in place for newly auto-waived retired/superseded peers."""
    timestamp: str | None = _validate_utc_timestamp_string(now) if now is not None else None
    waived: list[str] = []
    candidates = sorted({machine for machine in required_machines if isinstance(machine, str) and machine})
    for machine in candidates:
        if machine == cfg.machine_name or machine in acknowledgements:
            continue
        observed = _observe_auto_waiver_registration(cfg, machine)
        if observed is None:
            continue
        reason, record = observed
        if timestamp is None:
            timestamp = utc_now()
        acknowledgements[machine] = build_waived_acknowledgement(
            cfg.machine_name,
            reason=reason,
            now=timestamp,
            registration=record,
        )
        waived.append(machine)
    return waived


def _directory_stamp(path: Path) -> tuple[int, int, int]:
    metadata = path.lstat()
    if not stat.S_ISDIR(metadata.st_mode):
        raise ValueError(f"Invalid ownership evidence directory: {path}")
    return metadata.st_dev, metadata.st_ino, metadata.st_ctime_ns


def _has_superseded_ownership(cfg: RootConfig, task: TaskRecord, attempt: AttemptRecord) -> bool:
    """Prove historical ownership supersession from committed shared receipts."""
    receipt = task.attempt_control.get("last_supersession")
    has_task_receipt = isinstance(receipt, dict) and receipt.get("attempt_id") == attempt.attempt_id
    if not has_task_receipt:
        if not isinstance(attempt.authorization, dict):
            return False
        receipt = attempt.authorization.get("supersession_receipt")
    try:
        resolved = resolve_supersession_receipt(cfg.shared_root, task.task_id, attempt.attempt_id, receipt)
        if resolved is None:
            return False
        if not has_supersession_annotation(attempt, task.task_id, resolved) and not has_task_receipt:
            return False
    except ValueError:
        return False
    return (
        task.attempt_control.get("current_attempt_id") != attempt.attempt_id
        and (task.claim_control.get("active_claim") or {}).get("attempt_id") != attempt.attempt_id
        and task.claim_control.get("fencing_epoch", 0) > attempt.current_fencing_token
    )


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


def _shared_machine_ownership_blockers(target: RootConfig) -> list[str]:
    """Scan shared Tasks and Attempts for unresolved ownership by ``target.machine_name``."""
    paths = shared_paths(target.shared_root)
    stamps: dict[Path, tuple[int, int, int]] = {}

    def entries(directory: Path) -> Iterable[Path]:
        stamps[directory] = _directory_stamp(directory)
        return directory.iterdir()

    directories = {directory.name: directory for directory in entries(paths["attempts"])}
    blockers: list[str] = []
    for path in entries(paths["tasks"]):
        if not stat.S_ISREG(path.lstat().st_mode):
            raise ValueError(f"Invalid Task evidence: {path}")
        task = TaskRecord.from_dict(read_json(path))
        if path.name != f"{task.task_id}.json":
            raise ValueError(f"Task identity differs from {path}")
        attempts: dict[int, AttemptRecord] = {}
        directory = directories.pop(task.task_id, None)
        for file in entries(directory) if directory is not None else ():
            if not stat.S_ISREG(file.lstat().st_mode):
                raise ValueError(f"Invalid Attempt evidence: {file}")
            attempt = AttemptRecord.from_dict(read_json(file))
            if (
                type(attempt.attempt_number) is not int
                or attempt.attempt_number < 1
                or file != attempt_path(target.shared_root, attempt.task_id, attempt.attempt_number)
            ):
                raise ValueError(f"Attempt identity differs from {file}")
            attempts[attempt.attempt_number] = attempt
            if attempt.machine_name != target.machine_name or attempt.phase in {"succeeded", "failed", "cancelled"}:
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
            if not _has_superseded_ownership(target, task, attempt):
                blockers.append(attempt.attempt_id)
        _validate_task_ownership(task, attempts)
    for directory in directories.values():
        if any(entries(directory)):
            raise ValueError(f"Attempt without a corresponding Task: {directory}")
    if any(_directory_stamp(directory) != stamp for directory, stamp in stamps.items()):
        raise ValueError("Task or Attempt evidence changed during ownership inspection; retry cleanup.")
    return sorted(set(blockers))


def validate_unregistered_machine_waiver(cfg: RootConfig, machine_name: str) -> str:
    """Validate preconditions for ``--waive-unregistered-machine`` and return canonical machine name."""
    name = _validate_machine_name(machine_name)
    if name == cfg.machine_name:
        raise ValueError(
            f"Cannot waive local machine {name!r}; the invoking machine must clean its own local resources."
        )
    target = RootConfig.from_canonical_paths(cfg.shared_root, cfg.project_root, name, cfg.runtime_root)
    try:
        document = read_registration_document(target)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
        raise ValueError(
            f"Project registration for machine {name!r} cannot be read or validated and cannot be waived: {exc}"
        ) from exc
    if document is not None:
        record = document.get("registration")
        state = registration_state(record) if isinstance(record, dict) else "invalid"
        if state in {"eligible", "expired"}:
            raise ValueError(
                f"Machine {name!r} has a Project registration in {state!r} state; "
                "use 'qexp admin retire' instead of '--waive-unregistered-machine'."
            )
        if state in {"retired", "superseded"}:
            raise ValueError(
                f"Machine {name!r} has a {state!r} Project registration and is already automatically waived."
            )
        raise ValueError(f"Machine {name!r} has an invalid Project registration record and cannot be waived.")
    try:
        assert_name_unreserved(target)
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        raise ValueError(f"Machine {name!r} cannot be waived: {exc}") from exc
    try:
        blockers = _shared_machine_ownership_blockers(target)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
        raise ValueError(f"Ownership check failed for unregistered machine {name!r}: {exc}") from exc
    if blockers:
        raise ValueError(
            f"Unregistered machine {name!r} has unresolved shared Attempts and cannot be waived: {', '.join(blockers)}."
        )
    return name


def can_apply_unregistered_waiver(cfg: RootConfig, machine_name: str) -> bool:
    """Lock-free re-verification under ``task_lock`` before writing an unregistered-machine waiver."""
    try:
        name = _validate_machine_name(machine_name)
    except ValueError:
        return False
    if name == cfg.machine_name or name != machine_name:
        return False
    try:
        target = RootConfig.from_canonical_paths(cfg.shared_root, cfg.project_root, name, cfg.runtime_root)
        if read_registration_document(target) is not None:
            return False
        assert_name_unreserved(target)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError):
        return False
    return True


def apply_unregistered_machine_waivers(
    cfg: RootConfig,
    required_machines: Iterable[str],
    acknowledgements: dict[str, Any],
    waived_unregistered: Iterable[str],
    *,
    now: str | None = None,
) -> list[str]:
    """Lock-free apply operator-confirmed unregistered-machine waivers under ``task_lock``."""
    if isinstance(waived_unregistered, (str, bytes)):
        raise ValueError("waived_unregistered must be a sequence of machine names.")
    if isinstance(required_machines, (str, bytes)):
        raise ValueError("required_machines must be a sequence of machine names.")
    timestamp: str | None = _validate_utc_timestamp_string(now) if now is not None else None
    required_set = {machine for machine in required_machines if isinstance(machine, str) and machine}
    requested: set[str] = set()
    for item in waived_unregistered:
        try:
            requested.add(_validate_machine_name(item))
        except ValueError:
            continue
    waived: list[str] = []
    for machine in sorted(required_set & requested):
        if machine in acknowledgements:
            continue
        if not can_apply_unregistered_waiver(cfg, machine):
            continue
        if timestamp is None:
            timestamp = utc_now()
        acknowledgements[machine] = build_waived_acknowledgement(
            cfg.machine_name,
            reason=WAIVED_REASON_UNREGISTERED_MACHINE,
            now=timestamp,
        )
        waived.append(machine)
    return waived


__all__ = [
    "VALID_WAIVED_REASONS",
    "WAIVED_REASON_MACHINE_RETIRED",
    "WAIVED_REASON_MACHINE_SUPERSEDED",
    "WAIVED_REASON_UNREGISTERED_MACHINE",
    "apply_unregistered_machine_waivers",
    "build_waived_acknowledgement",
    "can_apply_unregistered_waiver",
    "preview_automatic_cleanup_waivers",
    "resolve_automatic_cleanup_waivers",
    "validate_unregistered_machine_waiver",
]
