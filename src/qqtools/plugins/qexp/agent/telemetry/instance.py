"""Instance telemetry payload builder and private log directory verifier.

Pure L0 leaf: imports only stdlib + ``kernel`` + ``storage``.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final, Literal

from ...kernel import BootId, InstanceId, RuntimeId, ValidationError, require_strict_bool, require_strict_int
from ...storage.codec import canonical_json_bytes
from ...storage.store import open_directory_nofollow

INSTANCE_SCHEMA_VERSION: Final[int] = 2
INSTANCE_MAX_BYTES: Final[int] = 32_768

InstancePhase = Literal["starting", "active", "exiting", "stopped"]
LogCaptureMode = Literal["detached", "foreground_managed_only"]
LogCaptureHealth = Literal["healthy", "degraded", "unavailable"]

_VALID_PHASES: frozenset[str] = frozenset({"starting", "active", "exiting", "stopped"})
_VALID_CAPTURE_MODES: frozenset[str] = frozenset({"detached", "foreground_managed_only"})
_VALID_CAPTURE_HEALTHS: frozenset[str] = frozenset({"healthy", "degraded", "unavailable"})


def verify_private_log_dir(log_dir: Path) -> None:
    """Verify ``log_dir`` is a non-symlink directory owned by euid with mode ``0o700``.

    Uses anchored ``O_NOFOLLOW | O_DIRECTORY`` open via ``storage.store`` without
    modifying the filesystem or calling ``Path.resolve()``.
    """
    with open_directory_nofollow(Path(log_dir), require_private=True):
        return


def _unwrap_str_id(value: RuntimeId | InstanceId | BootId | str, name: str) -> str:
    if isinstance(value, (RuntimeId, InstanceId, BootId)):
        return value.value
    if type(value) is not str or not value:
        raise ValidationError(f"invalid_{name}", f"{name} must be a non-empty str or kernel ID, got {value!r}")
    return value


def _require_optional_int(value: int | None, name: str, *, min_value: int = 0) -> int | None:
    if value is None:
        return None
    return require_strict_int(value, name, min_value=min_value)


def _require_optional_str(value: str | None, name: str) -> str | None:
    if value is None:
        return None
    if type(value) is not str:
        raise ValidationError(f"invalid_{name}", f"{name} must be str | None, got {type(value).__name__}")
    return value


def build_instance_payload(
    *,
    runtime_id: RuntimeId | str,
    instance_id: InstanceId | str,
    sample_seq: int,
    startup_sequence: int,
    agent_version: str,
    boot_id: BootId | str,
    pid: int,
    start_ticks: int,
    started_at: str,
    phase: InstancePhase,
    admitted: bool,
    configured_agent_mode: str,
    observed_agent_mode: str,
    policy_revision_requested: int,
    policy_revision_acknowledged: int | None,
    registry_revision: int | None,
    ready: bool,
    waiting_for_first_registration: bool,
    capture_mode: LogCaptureMode = "detached",
    capture_health: LogCaptureHealth = "healthy",
    capture_error: str | None = None,
    log_path: str | None = None,
    effective_log_max_bytes: int | None = None,
    stop_reason: str | None = None,
    handled_signal: int | None = None,
    primary_exception: str | None = None,
    cleanup_outcome: str | None = None,
    cleanup_steps: Mapping[str, Any] | None = None,
    terminal_control_plane_summary: Mapping[str, Any] | None = None,
    persisted_at: str,
) -> dict[str, Any]:
    """Build a schema-v2 ``diagnostics/instance.json`` payload bounded to ``32 KiB``."""
    require_strict_int(sample_seq, "sample_seq", min_value=0)
    require_strict_int(startup_sequence, "startup_sequence", min_value=1)
    require_strict_int(pid, "pid", min_value=1)
    require_strict_int(start_ticks, "start_ticks", min_value=0)
    require_strict_int(policy_revision_requested, "policy_revision_requested", min_value=0)
    _require_optional_int(policy_revision_acknowledged, "policy_revision_acknowledged", min_value=0)
    _require_optional_int(registry_revision, "registry_revision", min_value=0)
    _require_optional_int(effective_log_max_bytes, "effective_log_max_bytes", min_value=1)
    _require_optional_int(handled_signal, "handled_signal", min_value=1)
    require_strict_bool(admitted, "admitted")
    require_strict_bool(ready, "ready")
    require_strict_bool(waiting_for_first_registration, "waiting_for_first_registration")

    if phase not in _VALID_PHASES:
        raise ValidationError("invalid_instance_phase", f"Invalid instance phase: {phase!r}")
    if capture_mode not in _VALID_CAPTURE_MODES:
        raise ValidationError("invalid_capture_mode", f"Invalid log capture_mode: {capture_mode!r}")
    if capture_health not in _VALID_CAPTURE_HEALTHS:
        raise ValidationError("invalid_capture_health", f"Invalid log capture_health: {capture_health!r}")
    if type(agent_version) is not str or not agent_version:
        raise ValidationError("invalid_agent_version", f"agent_version must be non-empty str, got {agent_version!r}")
    if type(started_at) is not str:
        raise ValidationError("invalid_started_at", f"started_at must be str, got {type(started_at).__name__}")
    if type(persisted_at) is not str:
        raise ValidationError("invalid_persisted_at", f"persisted_at must be str, got {type(persisted_at).__name__}")
    if type(configured_agent_mode) is not str or not configured_agent_mode:
        raise ValidationError("invalid_configured_agent_mode", "configured_agent_mode must be non-empty str")
    if type(observed_agent_mode) is not str or not observed_agent_mode:
        raise ValidationError("invalid_observed_agent_mode", "observed_agent_mode must be non-empty str")

    _require_optional_str(capture_error, "capture_error")
    _require_optional_str(log_path, "log_path")
    _require_optional_str(stop_reason, "stop_reason")
    _require_optional_str(primary_exception, "primary_exception")
    _require_optional_str(cleanup_outcome, "cleanup_outcome")

    steps_dict: dict[str, Any] = dict(cleanup_steps) if cleanup_steps is not None else {}
    summary_dict: dict[str, Any] = (
        dict(terminal_control_plane_summary)
        if terminal_control_plane_summary is not None
        else {
            "state": "unknown",
            "last_heartbeat_success_at": None,
            "last_heartbeat_failure_at": None,
            "max_consecutive_heartbeat_failures": 0,
            "coverage_loss_count": 0,
        }
    )

    payload: dict[str, Any] = {
        "schema_version": INSTANCE_SCHEMA_VERSION,
        "kind": "agent_instance",
        "runtime_id": _unwrap_str_id(runtime_id, "runtime_id"),
        "instance_id": _unwrap_str_id(instance_id, "instance_id"),
        "sample_seq": sample_seq,
        "startup_sequence": startup_sequence,
        "agent_version": agent_version,
        "process": {
            "boot_id": _unwrap_str_id(boot_id, "boot_id"),
            "pid": pid,
            "start_ticks": start_ticks,
            "started_at": started_at,
        },
        "phase": phase,
        "admitted": admitted,
        "configured_agent_mode": configured_agent_mode,
        "observed_agent_mode": observed_agent_mode,
        "policy_revision_requested": policy_revision_requested,
        "policy_revision_acknowledged": policy_revision_acknowledged,
        "registry_revision": registry_revision,
        "ready": ready,
        "waiting_for_first_registration": waiting_for_first_registration,
        "log": {
            "capture_mode": capture_mode,
            "capture_health": capture_health,
            "capture_error": capture_error,
            "log_path": log_path,
            "effective_log_max_bytes": effective_log_max_bytes,
        },
        "stop_reason": stop_reason,
        "handled_signal": handled_signal,
        "primary_exception": primary_exception,
        "cleanup_outcome": cleanup_outcome,
        "cleanup_steps": steps_dict,
        "terminal_control_plane_summary": summary_dict,
        "persisted_at": persisted_at,
    }

    canonical_json_bytes(payload, max_bytes=INSTANCE_MAX_BYTES, record_type="agent_instance")
    return payload


__all__ = (
    "INSTANCE_MAX_BYTES",
    "INSTANCE_SCHEMA_VERSION",
    "InstancePhase",
    "LogCaptureHealth",
    "LogCaptureMode",
    "build_instance_payload",
    "verify_private_log_dir",
)
