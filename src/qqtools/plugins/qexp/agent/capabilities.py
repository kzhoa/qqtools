"""Read-only machine capability health assessment (Phase 1: idle_job)."""

from __future__ import annotations

import os
import stat
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..infrastructure.filesystem import open_directory_nofollow

if TYPE_CHECKING:
    from .context import MachineRuntime

_OWNERSHIP_OR_CLEANUP_FAULTS = frozenset(
    {
        "malformed_ownership",
        "foreign_ownership",
        "foreign_boot",
        "unsupported_owner",
        "ownership_unverified",
        "ownership_uncertain",
        "ownership_changed",
        "ownership_reconciliation_failed",
        "ownership_update_failed",
        "cleanup_uncertain",
        "foreign_instance",
        "foreign_intent",
        "foreign_process",
        "malformed_process",
        "process_unregistered",
        "unexpected_command_start",
        "disabled_with_active_owner",
    }
)

_HEALTHY_WAITING_REASONS = frozenset(
    {
        "idle_delay",
        "busy",
        "gpu_reserved",
        "preparing",
        "partition_scan_pending",
        "ownership_released",
        "config_changed",
        "gpu_changed",
        "demand_changed",
    }
)

_MAX_REASON_LEN = 128
_MAX_GPU_IDS = 256


def ownership_present_or_uncertain(root: Path) -> bool:
    """Return whether idle-job ownership exists or the idle-job state cannot be ruled clean."""
    idle_root = root / "idle-job"
    try:
        with open_directory_nofollow(idle_root) as dir_fd:
            try:
                os.lstat("ownership.json", dir_fd=dir_fd)
            except FileNotFoundError:
                return False
            except OSError:
                return True
            return True
    except FileNotFoundError:
        return False
    except OSError:
        return True


def _bounded_str(value: object, *, limit: int = _MAX_REASON_LEN) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    return value[:limit]


def _int_list(value: object) -> list[int] | None:
    if not isinstance(value, list) or len(value) > _MAX_GPU_IDS:
        return None
    if not all(type(item) is int for item in value):
        return None
    return list(value)


def _build_idle_job_detail(
    observed: Mapping[str, Any],
    *,
    state_override: str | None = None,
    may_block: bool = False,
    include_exit_reason: bool = False,
) -> dict[str, Any]:
    state = state_override or _bounded_str(observed.get("state")) or "unknown"
    raw_failures = observed.get("failure_count")
    failure_count = raw_failures if type(raw_failures) is int and raw_failures >= 0 else 0
    detail: dict[str, Any] = {
        "state": state,
        "supervision_active": observed.get("supervision_active") is True,
        "failure_count": failure_count,
    }
    exit_reason = _bounded_str(observed.get("last_exit_reason"))
    if exit_reason is not None or include_exit_reason:
        detail["last_exit_reason"] = exit_reason
    if (configured := _int_list(observed.get("configured_gpu_ids"))) is not None:
        detail["configured_gpu_ids"] = configured
    if (resolved := _int_list(observed.get("resolved_gpu_ids"))) is not None:
        detail["resolved_gpu_ids"] = resolved
    demand_detail = observed.get("demand_detail")
    if isinstance(demand_detail, Mapping):
        if (demand_code := _bounded_str(demand_detail.get("code"))) is not None:
            detail["demand_code"] = demand_code
        if type(demand_detail.get("live")) is bool:
            detail["demand_live"] = demand_detail["live"]
        if (demand_reason := _bounded_str(demand_detail.get("reason"))) is not None:
            detail["demand_reason"] = demand_reason
        raw_projects = demand_detail.get("projects")
        if isinstance(raw_projects, list):
            project_ids: list[str] = []
            for entry in raw_projects[:3]:
                if isinstance(entry, Mapping):
                    pid = _bounded_str(entry.get("project_id"), limit=256)
                    if pid is not None and pid not in project_ids:
                        project_ids.append(pid)
            if project_ids:
                detail["demand_project_ids"] = project_ids
                raw_count = demand_detail.get("project_count")
                if type(raw_count) is int and raw_count >= len(project_ids):
                    detail["demand_project_count"] = raw_count
    interval_detail = observed.get("interval_detail")
    if isinstance(interval_detail, Mapping):
        last_reset = interval_detail.get("last_reset")
        if isinstance(last_reset, Mapping):
            if (reset_check := _bounded_str(last_reset.get("check"))) is not None:
                detail["last_reset_check"] = reset_check
                if (reset_at := _bounded_str(last_reset.get("reset_at"))) is not None:
                    detail["last_reset_at"] = reset_at
    if may_block:
        detail["training_admission_impact"] = "may_block"
    return detail


def _idle_job_reason_text(
    status: str,
    code: str,
    detail: Mapping[str, Any],
) -> str:
    if status == "disabled":
        return "Idle job is disabled."
    if status == "healthy":
        healthy_reasons = {
            "running": "Idle job is running.",
            "stopping": "Idle job is stopping for training or reconfiguration.",
            "idle_delay": "Idle job is waiting for the configured idle delay.",
            "busy": "Idle job is paused while training is active.",
            "gpu_reserved": "Idle job is paused while training holds GPUs.",
            "demand_changed": "Idle job is paused while training demand updates.",
            "preparing": "Idle job is preparing to launch.",
            "partition_scan_pending": "Idle job is waiting for local project demand checks.",
            "ownership_released": "Idle job is resetting after cleanup.",
            "config_changed": "Idle job is applying updated configuration.",
            "gpu_changed": "Idle job is applying updated GPU selection.",
        }
        return healthy_reasons.get(code, "Idle job is healthy.")
    if status == "degraded":
        if code == "backoff":
            count = detail.get("failure_count", 0)
            if count == 1:
                return "Idle job is waiting to retry after 1 failure."
            if count > 1:
                return f"Idle job is waiting to retry after {count} failures."
            return "Idle job is waiting to retry."
        if detail.get("state") == "stopping":
            return "Idle job is stopping because training demand could not be confirmed."
        return "Idle job cannot confirm whether training is idle."
    if status == "unknown":
        unknown_reasons = {
            "agent_stopped": "Idle job is enabled, but the agent is stopped.",
            "agent_unverified": "Idle job status cannot be verified without a verified agent process.",
            "awaiting_supervision": "Idle job is waiting for the agent to initialize supervision.",
            "partition_scan_pending": "Idle job partition check has not been refreshed by the active agent.",
            "disabled_with_active_owner": "Idle job is disabled in configuration while an active instance remains.",
        }
        return unknown_reasons.get(code, "Idle job state could not be verified.")
    blocked_reasons = {
        "foreign_ownership": "Idle job ownership belongs to another machine setup.",
        "foreign_boot": "Idle job ownership remains from a previous system boot.",
        "foreign_status": "Idle job status record belongs to another machine setup.",
        "malformed_ownership": "Idle job ownership record is invalid or unreadable.",
        "unsupported_owner": "Idle job ownership version is unsupported.",
        "ownership_unverified": "Idle job ownership could not be verified.",
        "agent_unavailable": (
            "Idle job was stopping, but the agent is not running."
            if detail.get("state") == "stopping"
            else "Idle job has active supervision state, but the agent is not running."
        ),
        "malformed_status": "Idle job status record is invalid or unreadable.",
        "status_unavailable": "Idle job status could not be read.",
        "config_or_state_unavailable": "Idle job configuration or retry state is invalid or unreadable.",
        "config_invalid": "Idle job configuration is invalid.",
        "invalid_configuration": "Idle job configuration is invalid.",
        "gpu_policy_unavailable": "Idle job cannot resolve allowed GPUs.",
        "gpu_inventory_unavailable": "Idle job cannot resolve allowed GPUs.",
    }
    if code in blocked_reasons:
        return blocked_reasons[code]
    if code in _OWNERSHIP_OR_CLEANUP_FAULTS:
        return "Idle job cleanup or process ownership is uncertain."
    return "Idle job is blocked and needs inspection."


def classify_idle_job_capability(
    observed: Mapping[str, Any],
    *,
    agent_state: str,
    agent_verified: bool,
    ownership_uncertain: bool,
    identity_available: bool = True,
    config_enabled: bool | None = None,
    status_fresh: bool | None = None,
) -> dict[str, Any]:
    """Classify local Idle Job observations into a bounded capability summary."""
    raw_state = _bounded_str(observed.get("state")) or "unknown"
    raw_reason = _bounded_str(observed.get("reason")) or "unknown"
    supervision_active = observed.get("supervision_active") is True

    if not identity_available and ownership_uncertain:
        status = "blocked"
        code = raw_reason if raw_reason in {"malformed_ownership", "unsupported_owner"} else "ownership_unverified"
        requires_action = True
        may_block = True
    elif raw_state == "blocked" or (raw_state == "stopping" and raw_reason == "agent_unavailable"):
        status = "blocked"
        code = raw_reason
        requires_action = True
        may_block = (
            code in _OWNERSHIP_OR_CLEANUP_FAULTS
            or ownership_uncertain
            or (raw_state == "stopping" and code == "agent_unavailable")
        )
    elif raw_state == "disabled" and ownership_uncertain:
        status = "blocked"
        code = "ownership_unverified"
        requires_action = True
        may_block = True
    elif raw_state == "disabled":
        status = "disabled"
        code = "disabled"
        requires_action = False
        may_block = False
    elif agent_state == "stopped":
        status = "unknown"
        code = "agent_stopped"
        requires_action = False
        may_block = ownership_uncertain
    elif not agent_verified:
        status = "unknown"
        code = "agent_unverified"
        requires_action = False
        may_block = ownership_uncertain
    elif config_enabled is False and ownership_uncertain and raw_state == "running":
        status = "unknown"
        code = "disabled_with_active_owner"
        requires_action = False
        may_block = True
    elif raw_state == "waiting" and raw_reason == "awaiting_supervision":
        status = "unknown"
        code = "awaiting_supervision"
        requires_action = False
        may_block = False
    elif raw_state in {"waiting", "stopping"} and raw_reason == "unknown_demand":
        status = "degraded"
        code = "unknown_demand"
        requires_action = False
        may_block = False
    elif raw_state == "backoff":
        status = "degraded"
        code = "backoff"
        requires_action = False
        may_block = False
    elif raw_state in {"running", "stopping"}:
        status = "healthy"
        code = raw_state
        requires_action = False
        may_block = False
    elif raw_state == "waiting":
        if not supervision_active:
            status = "unknown"
            code = "awaiting_supervision"
        elif raw_reason == "preparing":
            status = "healthy"
            code = "preparing"
        elif status_fresh is False:
            status = "unknown"
            code = "partition_scan_pending" if raw_reason == "partition_scan_pending" else "awaiting_supervision"
        elif raw_reason == "partition_scan_pending" and status_fresh is not True:
            status = "unknown"
            code = "partition_scan_pending"
        elif raw_reason in _HEALTHY_WAITING_REASONS:
            status = "healthy"
            code = raw_reason
        else:
            status = "unknown"
            code = raw_reason
        requires_action = False
        may_block = False
    else:
        status = "unknown"
        code = raw_reason
        requires_action = False
        may_block = ownership_uncertain

    detail = _build_idle_job_detail(
        observed,
        state_override=raw_state,
        may_block=may_block,
        include_exit_reason=code == "backoff",
    )
    return {
        "status": status,
        "code": code,
        "reason": _idle_job_reason_text(status, code, detail),
        "requires_action": requires_action,
        "next_action": None,
        "detail": detail,
    }


def assess_machine_capabilities(
    runtime: MachineRuntime,
    *,
    runtime_id: str | None,
    agent_state: str,
    process: Mapping[str, Any] | None,
    identity_available: bool,
) -> dict[str, Any]:
    """Assess optional machine capabilities without mutating or blocking core intake."""
    try:
        ownership_uncertain = ownership_present_or_uncertain(runtime.root)
    except Exception:
        ownership_uncertain = True

    try:
        from .idle_job_status import observe_idle_job_status

        agent_instance_id = (
            process.get("instance_id")
            if agent_state == "running" and isinstance(process, Mapping) and isinstance(process.get("instance_id"), str)
            else None
        )
        agent_verified = agent_state == "running" and agent_instance_id is not None
        observed, meta = observe_idle_job_status(
            runtime,
            runtime_id=runtime_id,
            agent_verified=agent_verified,
            agent_instance_id=agent_instance_id,
            identity_available=identity_available,
            include_meta=True,
        )
        idle_job = classify_idle_job_capability(
            observed,
            agent_state=agent_state,
            agent_verified=agent_verified,
            ownership_uncertain=ownership_uncertain,
            identity_available=identity_available,
            config_enabled=meta.get("config_enabled"),
            status_fresh=meta.get("status_fresh"),
        )
    except Exception:
        if ownership_uncertain:
            detail: dict[str, Any] = {
                "state": "blocked",
                "supervision_active": False,
                "failure_count": 0,
                "training_admission_impact": "may_block",
            }
            idle_job = {
                "status": "blocked",
                "code": "status_unavailable",
                "reason": "Idle job status could not be read.",
                "requires_action": True,
                "next_action": None,
                "detail": detail,
            }
        else:
            idle_job = {
                "status": "unknown",
                "code": "capability_unavailable",
                "reason": "Idle job state could not be verified.",
                "requires_action": False,
                "next_action": None,
                "detail": {
                    "state": "unknown",
                    "supervision_active": False,
                    "failure_count": 0,
                },
            }
    return {"idle_job": idle_job}
