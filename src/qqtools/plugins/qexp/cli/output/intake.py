"""Human and JSON output contracts for machine-local checks."""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any

from .core import OutputContract, OutputKind
from .primitives import (
    _mapping,
    _required,
    _required_bool,
    _required_int,
    _required_mapping,
    _required_sequence,
    _sanitize,
)

_CAPABILITY_STATUSES = frozenset({"disabled", "healthy", "degraded", "blocked", "unknown"})
_ALLOWED_DETAIL_KEYS = frozenset(
    {
        "state",
        "supervision_active",
        "failure_count",
        "last_exit_reason",
        "configured_gpu_ids",
        "resolved_gpu_ids",
        "demand_code",
        "demand_live",
        "training_admission_impact",
    }
)
_MAX_DETAIL_TEXT = 128
_MAX_DETAIL_GPUS = 256
_HEALTHY_LABELS = {
    "running": "running",
    "stopping": "stopping",
    "preparing": "preparing",
    "idle_delay": "waiting for idle delay",
    "busy": "paused for training",
    "gpu_reserved": "paused for training",
    "demand_changed": "paused for training",
}
_DEMAND_MESSAGES = {
    "dispatch_cycle_incomplete": "Waiting for the dispatch cycle to finish.",
    "enablement_unready": "Waiting for project enablement to finish.",
    "bindings_unknown": "Waiting for valid project registrations.",
    "launch_handoff_pending": "Waiting for pending training launches to finish.",
    "upgrade_evidence_unknown": "Waiting for project upgrade evidence before checking training.",
    "upgrade_blocks_idle": "A project upgrade blocks the idle check.",
    "recovery_enrollment_pending": "Waiting for project recovery enrollment to finish.",
    "maintenance_retry_pending": "Waiting for pending project maintenance to retry.",
    "partition_unknown": "Waiting for the unregistered project partition scan.",
    "recovery_unknown": "Waiting for project recovery evidence.",
    "authority_unready": "Waiting for project scheduling to become ready.",
    "demand_census_unknown": "Waiting for the training-demand check.",
    "executor_unready": "Waiting for the project background executor to become ready.",
    "gpu_policy_unknown": "Waiting for GPU policy and visibility evidence.",
    "cpu_policy_unknown": "Waiting for CPU policy evidence.",
    "observation_failed": "Waiting after a training-demand check failed.",
}


def _validate_gpu_id_list(value: Any, label: str, *, minimum: int) -> None:
    if not isinstance(value, list) or len(value) > _MAX_DETAIL_GPUS:
        raise ValueError(f"{label} must be a bounded list of GPU IDs")
    for item in value:
        if type(item) is not int or item < minimum:
            raise ValueError(f"{label} contains an invalid GPU ID: {item!r}")


def validate_capabilities(report: Mapping[str, Any], label: str) -> None:
    """Validate the additive capabilities envelope on status and doctor payloads."""
    capabilities = _required_mapping(report, "capabilities", label)
    idle_job = _required_mapping(capabilities, "idle_job", f"{label}.capabilities")
    detail_label = f"{label}.capabilities.idle_job.detail"
    status = _required(idle_job, "status", f"{label}.capabilities.idle_job")
    if status not in _CAPABILITY_STATUSES:
        raise ValueError(f"Invalid idle_job capability status: {status!r}")
    for key in ("code", "reason"):
        item = _required(idle_job, key, f"{label}.capabilities.idle_job")
        if not isinstance(item, str) or not item:
            raise TypeError(f"{label}.capabilities.idle_job.{key} must be a non-empty string")
    _required_bool(idle_job, "requires_action", f"{label}.capabilities.idle_job")
    next_cmd = _required(idle_job, "next_action", f"{label}.capabilities.idle_job")
    if next_cmd is not None and not isinstance(next_cmd, str):
        raise TypeError(f"{label}.capabilities.idle_job.next_action must be a string or null")
    detail = _required_mapping(idle_job, "detail", f"{label}.capabilities.idle_job")
    unexpected = set(detail) - _ALLOWED_DETAIL_KEYS
    if unexpected:
        raise ValueError(f"Unexpected keys in {detail_label}: {', '.join(sorted(unexpected))}")
    state = _required(detail, "state", detail_label)
    if not isinstance(state, str) or not state or len(state) > _MAX_DETAIL_TEXT:
        raise ValueError(f"{detail_label}.state must be a bounded non-empty string")
    _required_bool(detail, "supervision_active", detail_label)
    failures = _required_int(detail, "failure_count", detail_label)
    if failures < 0:
        raise ValueError(f"{detail_label}.failure_count must be non-negative")
    if "last_exit_reason" in detail and detail["last_exit_reason"] is not None:
        exit_reason = detail["last_exit_reason"]
        if not isinstance(exit_reason, str) or not exit_reason or len(exit_reason) > _MAX_DETAIL_TEXT:
            raise ValueError(f"{detail_label}.last_exit_reason must be a bounded non-empty string or null")
    if "configured_gpu_ids" in detail:
        _validate_gpu_id_list(detail["configured_gpu_ids"], f"{detail_label}.configured_gpu_ids", minimum=-1)
    if "resolved_gpu_ids" in detail:
        _validate_gpu_id_list(detail["resolved_gpu_ids"], f"{detail_label}.resolved_gpu_ids", minimum=0)
    if "demand_code" in detail:
        demand_code = detail["demand_code"]
        if not isinstance(demand_code, str) or not demand_code or len(demand_code) > _MAX_DETAIL_TEXT:
            raise ValueError(f"{detail_label}.demand_code must be a bounded non-empty string")
    if "demand_live" in detail and type(detail["demand_live"]) is not bool:
        raise TypeError(f"{detail_label}.demand_live must be a boolean")
    if "training_admission_impact" in detail and detail["training_admission_impact"] != "may_block":
        raise ValueError(f"Invalid training_admission_impact: {detail['training_admission_impact']!r}")


def idle_job_healthy_label(idle_cap: Mapping[str, Any]) -> str:
    return _HEALTHY_LABELS.get(str(idle_cap.get("code") or ""), "waiting")


def idle_job_unhealthy_lines(
    idle_cap: Mapping[str, Any],
    *,
    prefix: str = "Idle job",
    top_level_next_action: str | None = None,
    suppressed_next_actions: Collection[str] = (),
    include_next_action: bool = True,
) -> list[str]:
    """Format Tier-1/2 human lines for degraded, blocked, or unknown Idle Job health."""
    status = str(idle_cap.get("status") or "unknown")
    code = str(idle_cap.get("code") or "unknown")
    detail = idle_cap.get("detail") if isinstance(idle_cap.get("detail"), Mapping) else {}
    reason = _sanitize(idle_cap.get("reason"))
    lines: list[str] = []
    if status == "blocked":
        lines.append(f"{prefix} Blocked · {reason}")
    elif status == "degraded":
        suffix = ""
        if code == "backoff" and isinstance(detail.get("last_exit_reason"), str) and detail["last_exit_reason"]:
            suffix = f" ({_sanitize(detail['last_exit_reason'].replace('_', ' '))})"
        lines.append(f"{prefix} Degraded · {reason}{suffix}")
        if code == "unknown_demand" and isinstance(detail.get("demand_code"), str):
            msg = _DEMAND_MESSAGES.get(detail["demand_code"], "Waiting to confirm whether training is idle.")
            if detail.get("demand_live") is False:
                msg = f"Last observed: {msg}"
            lines.append(f"  {msg}")
    else:
        lines.append(f"{prefix} Unknown · {reason}")
    if detail.get("training_admission_impact") == "may_block":
        lines.append("Warning: training admission may be blocked until idle job cleanup is resolved.")
    cap_next = idle_cap.get("next_action")
    if (
        include_next_action
        and isinstance(cap_next, str)
        and cap_next
        and cap_next != top_level_next_action
        and cap_next not in suppressed_next_actions
    ):
        lines.append(f"  Next: {_sanitize(cap_next)}")
    return lines


def _validate(value):
    report = _mapping(value, "machine assessment")
    if report.get("scope") not in {"machine", "project"} or report.get("intake") not in {
        "ready",
        "degraded",
        "starting",
        "unknown",
        "inactive",
        "blocked",
    }:
        raise ValueError("Invalid intake assessment")
    _required_bool(report, "requires_action", "assessment")
    for key in ("projects", "issues"):
        _required_sequence(report, key, "assessment")
    if report.get("kind") == "machine_doctor":
        if "project" in report or "check" in report:
            raise ValueError("machine_doctor must not include null project or check fields")
    if report["scope"] == "project":
        _mapping(report["project"], "project")
    if report.get("check") is not None:
        _required_bool(report["check"], "passed", "check")
    validate_capabilities(report, "assessment")


def _render(report, presentation):
    machine = _sanitize(report["machine"] or "Local machine")
    current = report.get("project")
    check = report.get("check")
    projects = report["projects"]
    enabled = [p for p in projects if p["enabled"]]
    name_counts = Counter(Path(p["path"]).name for p in projects)

    def name(p):
        base = Path(p["path"]).name
        return _sanitize(p["path"] if name_counts[base] > 1 else base)

    target = current if report["scope"] == "project" else report
    target_label = name(current) if report["scope"] == "project" else machine
    ready_with_action = not check and target["intake"] == "ready" and target["requires_action"]
    idle_cap = report.get("capabilities", {}).get("idle_job", {})
    idle_status = idle_cap.get("status")
    idle_detail = idle_cap.get("detail") if isinstance(idle_cap.get("detail"), Mapping) else {}
    may_block = idle_detail.get("training_admission_impact") == "may_block"
    lines = []
    if check:
        check_target = f"{name(current)} on {machine}" if report["scope"] == "project" else machine
        lines.extend(
            [
                f"{report['scope'].capitalize()} check: {'PASSED' if check['passed'] else 'FAILED'} · {check_target}",
                check["reason"],
            ]
        )
    else:
        lines.append(f"Machine  {machine} · {report['reason']}")
        if current:
            lines.append(f"Project  {name(current)} · {current['reason']}")
        if ready_with_action:
            lines.append("Action required")
        lines.append(f"Agent    {report['agent'].capitalize()}")
        if report.get("heartbeat_age_seconds") is not None:
            lines[-1] += f" · heartbeat {report['heartbeat_age_seconds']}s ago"
        if report.get("gpus"):
            lines.append(f"GPUs     {report['gpus']['visible']} visible to the agent (not a free GPU count)")
        if report["roster_known"]:
            lines.append(
                f"Projects {sum(p['intake'] == 'ready' for p in enabled)} ready · {len(enabled)} enabled · {len(projects) - len(enabled)} disabled"
            )
        if report["scope"] == "machine" and idle_status == "healthy":
            lines.append(f"Idle job Healthy ({idle_job_healthy_label(idle_cap)})")
    if target["requires_action"] and not check and not ready_with_action:
        lines.append("Action required")
    for issue in report["issues"]:
        lines.append(_sanitize(issue["message"]))
        if issue.get("path"):
            lines.append("File: " + _sanitize(issue["path"]))
        if issue.get("impact"):
            lines.append(_sanitize(issue["impact"]))
        lines.append(_sanitize(issue["guidance"]))
    if report["scope"] == "machine":
        affected = [
            p
            for p in projects
            if (
                (p["enabled"] and report["agent"] == "running" and p["intake"] not in {"starting", "ready"})
                or (not p["enabled"] and p["requires_action"] and not report["issues"])
            )
            and (check or p != current)
        ]
        for p in affected[:3]:
            lines.append(f"{name(p)}: {p['reason']}")
        if len(affected) > 3:
            lines.append(f"And {len(affected) - 3} other projects need attention.")
    if target["intake"] == "unknown":
        if target["recovery"] in {"waiting", "retrying"} and not target["requires_action"]:
            lines.append(f"Waiting for fresh scheduling observations. Do not rely on {target_label} until verified.")
        else:
            lines.append(f"Do not rely on {target_label} for new work until verified.")
    elif target["intake"] == "starting":
        lines.append("Checking project readiness. No action needed yet.")
    elif report["roster_known"] and not projects and not report["issues"] and not check:
        lines.append("To join an existing project, run qexp up from its directory.")
    elif report["roster_known"] and projects and not enabled and not report["issues"] and not check:
        lines.append("This machine is not accepting new tasks.")
    if report.get("repair", {}).get("status") not in {None, "not_requested"}:
        lines.append("Repair: " + _sanitize(report["repair"]["status"].replace("_", " ")))
        if report["repair"].get("reason"):
            lines.append(_sanitize(report["repair"]["reason"]))
    if idle_status in {"degraded", "blocked", "unknown"}:
        show_unhealthy = (
            may_block if check else (report["scope"] == "machine" or may_block or bool(presentation.get("details")))
        )
        if show_unhealthy:
            lines.extend(
                idle_job_unhealthy_lines(
                    idle_cap,
                    top_level_next_action=report.get("next_action"),
                    include_next_action=not check,
                )
            )
    if presentation.get("details"):
        lines.append("Machine runtime: " + _sanitize(report["machine_runtime_root"]))
        lines.append("Recovery: " + target["recovery"].replace("_", " "))
        if idle_status == "disabled":
            lines.append("Idle job: disabled")
        elif idle_status == "healthy" and report["scope"] == "project":
            lines.append(f"Idle job: healthy ({idle_job_healthy_label(idle_cap)})")
        for p in projects:
            lines.append(f"  {_sanitize(p['path'])}: {p['reason']}")
    if report.get("next_action"):
        label = _sanitize(str(presentation.get("next_action_label") or "Next"))
        lines.append(f"{label}: {_sanitize(report['next_action'])}")
    return "\n".join(lines)


CONTRACTS = {
    kind: OutputContract(validator=_validate, renderer=_render)
    for kind in (OutputKind.MACHINE_STATUS, OutputKind.MACHINE_DOCTOR)
}
