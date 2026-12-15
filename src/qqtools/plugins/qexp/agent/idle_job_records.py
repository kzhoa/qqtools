"""Validation and bounded reads for the durable Idle Job instance records."""

from __future__ import annotations

import math
import re
import socket
import stat
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..runtime.store import read_json_limited
from .idle_job_status import utc_epoch
from .idle_launch_permit import validate_idle_launch_permit_socket

IDLE_JOB_PROTOCOL_VERSION = 1
IDLE_JOB_PREPARED_INTENT_VERSION = 2
MAX_IDLE_JOB_RECORD_BYTES = 65_536
MAX_IDLE_JOB_STOP_REASON_BYTES = 1_024

INSTANCE_IDENTITY_FIELDS = ("runtime_id", "instance_id", "boot_id")
PREPARED_OWNER_IDENTITY_FIELDS = (*INSTANCE_IDENTITY_FIELDS, "parent_pid", "parent_start_ticks")
_INSTANCE_ID_PATTERN = re.compile(r"[0-9a-f]{32}\Z")
_EXIT_FIELDS = frozenset({"version", "runtime_id", "instance_id", "boot_id", "returncode", "reason", "exited_at"})


def read_instance_record(instance_dir: Path, name: str) -> dict[str, Any]:
    """Read an envelope, preserving a missing file and all read errors."""
    path = instance_dir / f"{name}.json"
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"Idle Job {name} must be a regular file")
    return read_json_limited(
        path,
        max_bytes=MAX_IDLE_JOB_RECORD_BYTES,
        record_type=f"idle_job_{name}",
    )


def safe_instance_id(value: object) -> bool:
    return isinstance(value, str) and _INSTANCE_ID_PATTERN.fullmatch(value) is not None


def bounded_text(value: object, field: str, *, max_bytes: int, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty and not value):
        raise ValueError(f"{field} must be a non-empty string")
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{field} must be valid UTF-8") from exc
    if len(encoded) > max_bytes:
        raise ValueError(f"{field} exceeds its {max_bytes}-byte limit")
    if "\x00" in value:
        raise ValueError(f"{field} must not contain NUL")
    return value


def positive_int(value: object, field: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{field} must be a positive integer")
    return value


def nonnegative_int(value: object, field: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{field} must be a non-negative integer")
    return value


def timeout(value: object, field: str = "stop_timeout_seconds") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite positive number")
    result = float(value)
    if not math.isfinite(result) or result <= 0 or result > 86_400:
        raise ValueError(f"{field} must be a finite positive number no greater than 86400")
    return result


def _boot_id_value(value: object, field: str = "boot_id") -> str:
    value = bounded_text(value, field, max_bytes=64)
    try:
        parsed = uuid.UUID(value)
    except ValueError as exc:
        raise ValueError(f"{field} must be a UUID") from exc
    canonical = str(parsed)
    if value != canonical:
        raise ValueError(f"{field} must be a canonical UUID")
    return canonical


def validate_command(command: object, field: str = "command") -> tuple[str, ...]:
    if type(command) is not tuple or not command:
        raise ValueError(f"{field} must be a non-empty tuple")
    result: list[str] = []
    for index, argument in enumerate(command):
        result.append(bounded_text(argument, f"{field}[{index}]", max_bytes=32_768, allow_empty=index > 0))
    return tuple(result)


def validate_gpu_ids(gpu_ids: object, field: str = "gpu_ids") -> tuple[int, ...]:
    if type(gpu_ids) is not tuple:
        raise ValueError(f"{field} must be a tuple")
    result: list[int] = []
    for index, gpu_id in enumerate(gpu_ids):
        if type(gpu_id) is not int or gpu_id < 0:
            raise ValueError(f"{field}[{index}] must be a non-negative integer")
        result.append(gpu_id)
    return tuple(result)


def validate_working_directory(value: object, field: str = "working_directory") -> Path:
    if not isinstance(value, (str, Path)):
        raise ValueError(f"{field} must be a path")
    path = Path(value)
    if not path.is_absolute():
        raise ValueError(f"{field} must be absolute")
    return path


def _validate_intent(intent: object) -> dict[str, Any]:
    if not isinstance(intent, dict):
        raise ValueError("idle_job_intent must be an object")
    required = {
        "version",
        "runtime_id",
        "instance_id",
        "command",
        "working_directory",
        "gpu_ids",
        "stop_timeout_seconds",
        "parent_pid",
        "parent_start_ticks",
        "boot_id",
    }
    if set(intent) != required:
        raise ValueError("idle_job_intent has an unsupported or missing field")
    version = intent["version"]
    if type(version) is not int or version not in (IDLE_JOB_PROTOCOL_VERSION, IDLE_JOB_PREPARED_INTENT_VERSION):
        raise ValueError("idle_job_intent version is unsupported")
    runtime_id = bounded_text(intent["runtime_id"], "runtime_id", max_bytes=1_024)
    instance_id = bounded_text(intent["instance_id"], "instance_id", max_bytes=1_024)
    command_value = intent["command"]
    if type(command_value) is not list or not command_value:
        raise ValueError("intent command must be a non-empty list")
    command = tuple(
        bounded_text(argument, f"command[{index}]", max_bytes=32_768, allow_empty=index > 0)
        for index, argument in enumerate(command_value)
    )
    working_directory = validate_working_directory(intent["working_directory"])
    gpu_value = intent["gpu_ids"]
    if type(gpu_value) is not list:
        raise ValueError("intent gpu_ids must be a list")
    gpu_ids = tuple(nonnegative_int(gpu_id, f"gpu_ids[{index}]") for index, gpu_id in enumerate(gpu_value))
    return {
        "version": version,
        "runtime_id": runtime_id,
        "instance_id": instance_id,
        "command": command,
        "working_directory": working_directory,
        "gpu_ids": gpu_ids,
        "stop_timeout_seconds": timeout(intent["stop_timeout_seconds"]),
        "parent_pid": positive_int(intent["parent_pid"], "parent_pid"),
        "parent_start_ticks": nonnegative_int(intent["parent_start_ticks"], "parent_start_ticks"),
        "boot_id": _boot_id_value(intent["boot_id"]),
    }


def read_intent(instance_dir: Path) -> dict[str, Any]:
    envelope = read_instance_record(instance_dir, "intent")
    return _validate_intent(envelope.get("idle_job_intent"))


def validate_intent_permit(intent: dict[str, Any], endpoint: socket.socket | None) -> None:
    if intent["version"] == IDLE_JOB_PREPARED_INTENT_VERSION:
        if endpoint is None:
            raise ValueError("idle job intent version 2 requires a launch permit socket")
        validate_idle_launch_permit_socket(endpoint)
    elif endpoint is not None:
        raise ValueError("idle job intent version 1 cannot use a launch permit socket")


def intent_matches_owner(intent: dict[str, Any], owner: dict[str, Any]) -> bool:
    return (
        intent["version"] == owner["version"]
        and all(intent[key] == owner[key] for key in PREPARED_OWNER_IDENTITY_FIELDS)
        and intent["gpu_ids"] == tuple(owner["gpu_ids"])
    )


def validate_process_record(process: object) -> dict[str, Any]:
    if not isinstance(process, dict):
        raise ValueError("idle_job_process must be an object")
    required = {
        "version",
        "runtime_id",
        "instance_id",
        "boot_id",
        "supervisor_pid",
        "supervisor_start_ticks",
        "pid",
        "start_time_ticks",
        "process_group_id",
        "started_at",
    }
    if not required.issubset(process):
        raise ValueError("idle_job_process is missing an identity field")
    if type(process["version"]) is not int or process["version"] != IDLE_JOB_PROTOCOL_VERSION:
        raise ValueError("idle_job_process version is unsupported")
    bounded_text(process["runtime_id"], "idle_job_process.runtime_id", max_bytes=1_024)
    bounded_text(process["instance_id"], "idle_job_process.instance_id", max_bytes=1_024)
    _boot_id_value(process["boot_id"], "idle_job_process.boot_id")
    positive_int(process["supervisor_pid"], "idle_job_process.supervisor_pid")
    nonnegative_int(process["supervisor_start_ticks"], "idle_job_process.supervisor_start_ticks")
    pid = positive_int(process["pid"], "idle_job_process.pid")
    nonnegative_int(process["start_time_ticks"], "idle_job_process.start_time_ticks")
    if process["process_group_id"] != pid:
        raise ValueError("idle_job_process process group must be led by the guardian")
    positive_int(process["process_group_id"], "idle_job_process.process_group_id")
    bounded_text(process["started_at"], "idle_job_process.started_at", max_bytes=128)
    if "command_started" in process and type(process["command_started"]) is not bool:
        raise ValueError("idle_job_process.command_started must be a boolean")
    return process


def read_process_record(instance_dir: Path) -> dict[str, Any] | None:
    try:
        envelope = read_instance_record(instance_dir, "process")
    except FileNotFoundError:
        return None
    process = envelope.get("idle_job_process")
    return validate_process_record(process)


def validate_supervisor_record(record: object) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise ValueError("idle_job_supervisor must be an object")
    required = {"version", "runtime_id", "instance_id", "boot_id", "pid", "start_time_ticks"}
    if not required.issubset(record):
        raise ValueError("idle_job_supervisor is missing an identity field")
    if type(record["version"]) is not int or record["version"] != IDLE_JOB_PROTOCOL_VERSION:
        raise ValueError("idle_job_supervisor version is unsupported")
    bounded_text(record["runtime_id"], "idle_job_supervisor.runtime_id", max_bytes=1_024)
    bounded_text(record["instance_id"], "idle_job_supervisor.instance_id", max_bytes=1_024)
    _boot_id_value(record["boot_id"], "idle_job_supervisor.boot_id")
    positive_int(record["pid"], "idle_job_supervisor.pid")
    nonnegative_int(record["start_time_ticks"], "idle_job_supervisor.start_time_ticks")
    return record


def read_supervisor_record(instance_dir: Path) -> dict[str, Any]:
    envelope = read_instance_record(instance_dir, "supervisor")
    return validate_supervisor_record(envelope.get("idle_job_supervisor"))


def read_exit_record(path: Path) -> dict[str, Any] | None:
    try:
        envelope = read_instance_record(path, "exit")
    except FileNotFoundError:
        return None
    raw = envelope.get("idle_job_exit")
    if not isinstance(raw, dict) or set(raw) != _EXIT_FIELDS:
        raise ValueError("Idle Job exit record is malformed")
    if type(raw["version"]) is not int or raw["version"] != 1:
        raise ValueError("Idle Job exit record version is invalid")
    if not isinstance(raw["runtime_id"], str) or not raw["runtime_id"]:
        raise ValueError("Idle Job exit runtime_id is invalid")
    bounded_text(raw["instance_id"], "idle_job_exit.instance_id", max_bytes=1_024)
    if not isinstance(raw["boot_id"], str) or not raw["boot_id"]:
        raise ValueError("Idle Job exit boot_id is invalid")
    if raw["returncode"] is not None and type(raw["returncode"]) is not int:
        raise ValueError("Idle Job exit returncode is invalid")
    if not isinstance(raw["reason"], str) or not raw["reason"]:
        raise ValueError("Idle Job exit reason is invalid")
    if utc_epoch(raw["exited_at"]) is None:
        raise ValueError("Idle Job exit exited_at is invalid")
    return dict(raw)


def read_stop_reason(instance_dir: Path) -> str | None:
    try:
        envelope = read_instance_record(instance_dir, "stop")
    except FileNotFoundError:
        return None
    except (OSError, ValueError, TypeError, KeyError):
        return "invalid_stop_request"
    reason = envelope.get("reason")
    if not isinstance(reason, str):
        return "invalid_stop_request"
    try:
        return bounded_text(reason, "stop reason", max_bytes=MAX_IDLE_JOB_STOP_REASON_BYTES)
    except ValueError:
        return "invalid_stop_request"


def helper_utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
