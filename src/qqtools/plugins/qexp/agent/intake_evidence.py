"""Lightweight read-only local evidence helpers for machine intake and status."""

from __future__ import annotations

import os
import re
import shlex
import stat
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from stat import S_ISREG
from typing import TYPE_CHECKING, Any

from ..config_types import validate_agent_version
from ..runtime.store import read_json_limited, read_regular_json_limited
from .identity import _effective_runtime_id, decode_identity_record
from .machine_snapshot_publication_health import observation_freshness, observation_timestamp

if TYPE_CHECKING:
    from .context import MachineRuntime

DEFAULT_START_TIMEOUT_SECONDS = 30.0
_SNAPSHOT_RECEIPT_BYTES = 4096

_REPORT_NAME = "scheduler-recovery.json"
_MAX_REPORT_BYTES = 4096
_RECOVERY_STATES = {"pending", "progressing", "awaiting_observation", "blocked", "idle"}
_COUNT_FIELDS = ("eligible", "deferred", "retained_current", "retained_uncertain")
_REASON_CODE = re.compile(r"[a-z][a-z0-9_]{0,63}")
_READ_ERRORS = (OSError, RuntimeError, ValueError, TypeError)
_ActiveIdentity = tuple[int, str, int]


def _strict_pid_start_time_ticks(pid: int) -> int | None:
    """Return None only for an absent process or a zombie."""
    try:
        record = (Path("/proc") / str(pid) / "stat").read_text(encoding="utf-8")
    except (FileNotFoundError, ProcessLookupError):
        return None
    prefix, separator, tail = record.rpartition(")")
    fields = tail.split()
    if not separator or not prefix.startswith(f"{pid} (") or len(fields) < 20 or not fields[19].isdecimal():
        raise ValueError(f"malformed process identity for pid {pid}")
    return None if fields[0] == "Z" else int(fields[19])


def _pid_start_time_ticks(pid: int | None) -> int | None:
    """Return Linux process start ticks, used to reject a reused PID."""
    if not pid:
        return None
    try:
        return _strict_pid_start_time_ticks(pid)
    except (OSError, ValueError):
        return None


def _verify_live_agent_status(pid_path: Path, status: Any, runtime_id: str) -> _ActiveIdentity | None:
    """Verify a decoded machine_agent status payload against the local PID file and /proc start ticks."""
    if (
        not isinstance(status, dict)
        or not isinstance(runtime_id, str)
        or not runtime_id
        or status.get("state") != "active"
        or status.get("runtime_id") != runtime_id
    ):
        return None
    instance_id = status.get("instance_id")
    start_ticks = status.get("pid_start_time_ticks")
    raw_pid = status.get("pid")
    if not isinstance(instance_id, str) or not instance_id or type(raw_pid) is not int or type(start_ticks) is not int:
        return None
    try:
        if not S_ISREG(pid_path.lstat().st_mode):
            return None
        with pid_path.open("rb") as handle:
            pid_record = handle.read(32)
        if len(pid_record) >= 32:
            return None
        pid = int(pid_record)
    except (OSError, ValueError):
        return None
    if raw_pid != pid or _pid_start_time_ticks(pid) != start_ticks:
        return None
    return pid, instance_id, start_ticks


@dataclass(frozen=True, slots=True)
class LocalAgentEvidence:
    """Bounded, lock-free local observation of the machine agent process."""

    state: str
    process: dict[str, Any]
    pid: int | None = None
    instance_id: str | None = None
    agent_version: str | None = None


def read_local_agent_evidence(
    runtime: MachineRuntime,
    runtime_id: str,
    *,
    max_bytes: int = 1024 * 1024,
) -> LocalAgentEvidence:
    """Read and identity-verify local machine-agent status without locks or shared-FS I/O."""
    try:
        envelope = read_regular_json_limited(runtime.paths["agent"] / "status.json", max_bytes=max_bytes)
        data = envelope["machine_agent"]
    except FileNotFoundError:
        if not runtime.paths["pid"].exists():
            return LocalAgentEvidence(state="stopped", process={})
        return LocalAgentEvidence(state="unknown", process={})
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        return LocalAgentEvidence(state="unknown", process={})
    if not isinstance(data, dict):
        return LocalAgentEvidence(state="unknown", process={})
    if data.get("state") == "stopped" and not runtime.paths["pid"].exists():
        return LocalAgentEvidence(state="stopped", process={})
    verified = _verify_live_agent_status(runtime.paths["pid"], data, runtime_id)
    if verified is None:
        return LocalAgentEvidence(state="unknown", process={})
    pid, instance_id, _ticks = verified
    return LocalAgentEvidence(
        state="running",
        process=data,
        pid=pid,
        instance_id=instance_id,
        agent_version=validate_agent_version(data.get("agent_version")),
    )


def local_agent_presentation(
    evidence: LocalAgentEvidence | None,
    *,
    cli_version: str | None,
) -> dict[str, Any]:
    """Build non-JSON presentation metadata from one verified local-agent observation."""
    validated_cli = validate_agent_version(cli_version)
    if evidence is None or evidence.state != "running":
        return {
            "pid": None,
            "cli_version": validated_cli,
            "agent_version": None,
            "version_mismatch": None,
        }
    agent_ver = evidence.agent_version
    mismatch = (validated_cli != agent_ver) if (validated_cli is not None and agent_ver is not None) else None
    return {
        "pid": evidence.pid,
        "cli_version": validated_cli,
        "agent_version": agent_ver,
        "version_mismatch": mismatch,
    }


def _dormant_snapshot_floor(process: dict[str, Any], project_id: str, *, now: datetime) -> datetime | None:
    """Return the minimum valid snapshot timestamp for an enabled dormant project."""
    dormant = process.get("dormant_project_ids")
    if not isinstance(dormant, list) or project_id not in dormant:
        return None
    started = observation_timestamp(process.get("started_at"))
    if started is None or started > now:
        return None
    return started


def _observe_snapshot_receipt(
    path: Path,
    *,
    runtime_id: str,
    instance_id: str,
    generation: str,
    now: datetime,
    dormant_floor: datetime | None = None,
) -> tuple[str | None, int | None]:
    """Read a snapshot observation receipt once and return ``(reason, age_seconds)``."""
    try:
        if path.parent.is_symlink() or path.parent.parent.is_symlink() or not S_ISREG(path.lstat().st_mode):
            return "snapshot_observation_unavailable", None
        receipt = read_json_limited(path, max_bytes=_SNAPSHOT_RECEIPT_BYTES, record_type="snapshot_observation").get(
            "snapshot_observation"
        )
    except (OSError, ValueError, RecursionError):
        return "snapshot_observation_unavailable", None
    if not isinstance(receipt, dict):
        return "snapshot_observation_unavailable", None
    if (
        receipt.get("runtime_id") != runtime_id
        or receipt.get("agent_instance_id") != instance_id
        or receipt.get("registration_generation") != generation
    ):
        return "snapshot_observation_identity_mismatch", None
    freshness = observation_freshness(
        receipt.get("snapshot_at"), receipt.get("heartbeat_interval_seconds"), now=now, intervals=3
    )
    reason = {"unknown": "snapshot_observation_invalid", "stale": "snapshot_observation_expired"}.get(freshness)
    if reason != "snapshot_observation_expired":
        return reason, None
    try:
        stamp = observation_timestamp(receipt.get("snapshot_at"))
        if stamp is None or stamp > now:
            return reason, None
        if dormant_floor is not None and stamp >= dormant_floor:
            return None, None
        return reason, max(0, int((now - stamp).total_seconds()))
    except (TypeError, OverflowError):
        return reason, None


def _machine_command(runtime: MachineRuntime, command: list[str]) -> str:
    root = str(runtime.root)
    if root.isprintable():
        return shlex.join(["qexp", "--machine-runtime-root", root, *command])

    # The suffix keeps command substitution from stripping trailing newlines.
    encoded_root = "".join(f"\\0{byte:03o}" for byte in os.fsencode(root))
    return (
        f"(qexp_runtime_root=$(printf '%b' '{encoded_root}_'); "
        f'qexp --machine-runtime-root "${{qexp_runtime_root%_}}" {shlex.join(command)})'
    )


def diagnostics_repair_command(runtime: MachineRuntime, *, apply: bool = False) -> str:
    """Build a copyable repair command tied to this MachineRuntime."""
    return _machine_command(runtime, ["agent", "diagnostics", "repair", "--apply" if apply else "--dry-run"])


def _scope(runtime: MachineRuntime) -> dict[str, Any]:
    return {"schema_version": 1, "scope": "machine_runtime", "machine_runtime_root": str(runtime.root)}


def _read_bounded_json(path: Path) -> dict[str, Any]:
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError("expected a regular local JSON record")
    return read_json_limited(path, max_bytes=_MAX_REPORT_BYTES, record_type="scheduler_recovery")


def _is_utc_timestamp(value: object) -> bool:
    if not isinstance(value, str) or len(value) > 40 or not value.endswith("Z"):
        return False
    try:
        timestamp = datetime.fromisoformat(value)
    except ValueError:
        return False
    return timestamp.utcoffset() == timedelta(0)


def _is_count(value: object) -> bool:
    return type(value) is int and value >= 0


def _report_is_valid(report: dict[str, Any]) -> bool:
    state = report.get("state")
    reason = report.get("reason")
    return (
        type(report.get("schema_version")) is int
        and report["schema_version"] == 1
        and isinstance(state, str)
        and state in _RECOVERY_STATES
        and (reason is None or (isinstance(reason, str) and _REASON_CODE.fullmatch(reason) is not None))
        and _is_count(report.get("retired"))
        and all(report.get(key) is None or _is_count(report[key]) for key in _COUNT_FIELDS)
        and type(report.get("pending_transition")) is bool
        and all(
            report.get(key) is None or _is_utc_timestamp(report[key]) for key in ("last_progress_at", "next_check_at")
        )
        and (report.get("next_check_at") is None or state == "blocked")
    )


def _report(
    *,
    runtime_id: str | None,
    instance_id: str | None,
    state: str,
    result: dict[str, Any] | None = None,
    retired: int = 0,
    last_progress_at: str | None = None,
    next_check_at: str | None = None,
) -> dict[str, Any]:
    result = result or {}
    return {
        "schema_version": 1,
        "runtime_id": runtime_id,
        "agent_instance_id": instance_id,
        "state": state,
        "reason": result.get("reason"),
        "retired": retired,
        **{key: result.get(key) for key in _COUNT_FIELDS},
        "pending_transition": bool(result.get("pending_transition")),
        "last_progress_at": last_progress_at,
        "next_check_at": next_check_at,
    }


def read_scheduler_recovery(
    runtime: MachineRuntime,
    *,
    instance_id: str | None,
    runtime_id: str | None = None,
    read_json: Callable[[Path], dict | None] | None = None,
) -> dict[str, Any]:
    """Read bounded recovery evidence for the specified live agent instance."""
    reader = _read_bounded_json if read_json is None else read_json
    fallback = _report(runtime_id=runtime_id, instance_id=instance_id, state="pending" if instance_id else "idle")
    report = fallback
    if instance_id:
        try:
            resolved_runtime_id = runtime_id
            if resolved_runtime_id is None:
                raw_identity = reader(runtime.paths["identity"])
                identity = decode_identity_record(raw_identity) if isinstance(raw_identity, dict) else None
                if identity is not None:
                    resolved_runtime_id = _effective_runtime_id(identity["instance_id"], identity.get("runtime_id"))
            if resolved_runtime_id is not None:
                fallback["runtime_id"] = resolved_runtime_id
                raw = reader(runtime.paths["agent"] / _REPORT_NAME)
                if (
                    isinstance(raw, dict)
                    and raw.keys() >= fallback.keys()
                    and raw.get("runtime_id") == resolved_runtime_id
                    and raw.get("agent_instance_id") == instance_id
                    and _report_is_valid(raw)
                ):
                    report = {key: raw.get(key) for key in fallback}
        except _READ_ERRORS:
            pass
    return {
        **report,
        **_scope(runtime),
        "next_action": diagnostics_repair_command(runtime) if report["state"] == "blocked" else None,
    }
