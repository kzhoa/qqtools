"""Human and JSON output contracts for machine-local checks."""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any

from ...config_types import validate_agent_version
from .components import (
    agent_hero_line,
    cue_line,
    format_display_paths,
    rail_indent,
    status_led,
    style_num,
    version_mismatch_cue_lines,
    wrap_joined_segments,
)
from .core import OutputContract, OutputKind
from .primitives import (
    _mapping,
    _required,
    _required_bool,
    _required_int,
    _required_mapping,
    _required_sequence,
    _sanitize,
    format_runtime_action,
    is_ascii_mode,
)
from .style import GREEN, RED, style_bold, style_dim, style_lines, style_text, style_warning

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
        "demand_reason",
        "demand_project_ids",
        "demand_project_count",
        "last_reset_check",
        "last_reset_at",
        "training_admission_impact",
    }
)
_MAX_DETAIL_TEXT = 128
_MAX_DETAIL_PROJECT_ID = 256
_MAX_DETAIL_PROJECTS = 3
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
    if "demand_reason" in detail:
        demand_reason = detail["demand_reason"]
        if not isinstance(demand_reason, str) or not demand_reason or len(demand_reason) > _MAX_DETAIL_TEXT:
            raise ValueError(f"{detail_label}.demand_reason must be a bounded non-empty string")
    if "demand_project_ids" in detail:
        project_ids = detail["demand_project_ids"]
        if not isinstance(project_ids, list) or len(project_ids) > _MAX_DETAIL_PROJECTS:
            raise ValueError(f"{detail_label}.demand_project_ids must be a bounded list of project IDs")
        for pid in project_ids:
            if not isinstance(pid, str) or not pid or len(pid) > _MAX_DETAIL_PROJECT_ID:
                raise ValueError(f"{detail_label}.demand_project_ids contains an invalid project ID: {pid!r}")
    if "demand_project_count" in detail:
        project_count = detail["demand_project_count"]
        if type(project_count) is not int or project_count < 0:
            raise ValueError(f"{detail_label}.demand_project_count must be a non-negative integer")
    for reset_key in ("last_reset_check", "last_reset_at"):
        if reset_key in detail:
            reset_value = detail[reset_key]
            if not isinstance(reset_value, str) or not reset_value or len(reset_value) > _MAX_DETAIL_TEXT:
                raise ValueError(f"{detail_label}.{reset_key} must be a bounded non-empty string")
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
    project_names: Mapping[str, str] | None = None,
    color: bool = False,
    ascii_mode: bool = True,
) -> list[str]:
    """Format Tier-1/2 human lines for degraded, blocked, or unknown Idle Job health."""
    status = str(idle_cap.get("status") or "unknown")
    code = str(idle_cap.get("code") or "unknown")
    detail = idle_cap.get("detail") if isinstance(idle_cap.get("detail"), Mapping) else {}
    reason = _sanitize(idle_cap.get("reason"))
    names_map = project_names or {}
    lines: list[str] = []
    dot = status_led(status, color=color, ascii_mode=ascii_mode)
    bold_prefix = style_bold(prefix, color=color)
    sep = style_dim(" · ", color=color)
    if status == "blocked":
        lines.append(f"{dot}{bold_prefix}{sep}Blocked{sep}{reason}")
    elif status == "degraded":
        suffix = ""
        if code == "backoff" and isinstance(detail.get("last_exit_reason"), str) and detail["last_exit_reason"]:
            suffix = f" ({_sanitize(detail['last_exit_reason'].replace('_', ' '))})"
        lines.append(f"{dot}{bold_prefix}{sep}Degraded{sep}{reason}{suffix}")
        if code == "unknown_demand" and isinstance(detail.get("demand_code"), str):
            msg = _DEMAND_MESSAGES.get(detail["demand_code"], "Waiting to confirm whether training is idle.")
            if isinstance(detail.get("demand_reason"), str) and detail["demand_reason"]:
                msg = f"{msg.rstrip('.')} ({_sanitize(detail['demand_reason'].replace('_', ' '))})."
            if detail.get("demand_live") is False:
                msg = f"Last observed: {msg}"
            lines.append(f"  {msg}")
            raw_pids = detail.get("demand_project_ids")
            if isinstance(raw_pids, list) and raw_pids:
                resolved = [_sanitize(names_map.get(pid, pid)) for pid in raw_pids if isinstance(pid, str) and pid]
                if resolved:
                    total_count = detail.get("demand_project_count")
                    if type(total_count) is int and total_count > len(resolved):
                        lines.append(
                            f"  Blocking projects ({len(resolved)} of {total_count} shown): {', '.join(resolved)}"
                        )
                    else:
                        lines.append(f"  Blocking projects: {', '.join(resolved)}")
        if isinstance(detail.get("last_reset_check"), str) and detail["last_reset_check"]:
            reset_text = _sanitize(detail["last_reset_check"].replace("_", " "))
            reset_at = detail.get("last_reset_at")
            if isinstance(reset_at, str) and reset_at:
                lines.append(f"  Last idle reset: {reset_text} at {_sanitize(reset_at)}")
            else:
                lines.append(f"  Last idle reset: {reset_text}")
    else:
        lines.append(f"{dot}{bold_prefix}{sep}Unknown{sep}{reason}")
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
    color = bool(presentation.get("color", False))
    ascii_mode = is_ascii_mode(presentation)
    details = bool(presentation.get("details"))
    width = int(presentation.get("terminal_width") or 120)
    indent = rail_indent(color=color, ascii_mode=ascii_mode)
    machine = _sanitize(report["machine"] or "Local machine")
    current = report.get("project")
    check = report.get("check")
    projects = report["projects"]
    enabled = [p for p in projects if p["enabled"]]
    name_counts = Counter(Path(p["path"]).name for p in projects)
    colliding_paths = [p["path"] for p in projects if name_counts[Path(p["path"]).name] > 1]
    elided_collisions: dict[str, str] = {}
    if colliding_paths and color and not details:
        path_budget = max(32, width - 36)
        elided_list = format_display_paths(colliding_paths, max_width=path_budget, ascii_mode=ascii_mode)
        elided_collisions = dict(zip(colliding_paths, elided_list, strict=True))

    def name(p):
        base = Path(p["path"]).name
        if name_counts[base] > 1:
            return _sanitize(elided_collisions.get(p["path"], p["path"]))
        return _sanitize(base)

    target = current if report["scope"] == "project" else report
    target_label = name(current) if report["scope"] == "project" else machine
    ready_with_action = not check and target["intake"] == "ready" and target["requires_action"]
    idle_cap = report.get("capabilities", {}).get("idle_job", {})
    idle_status = idle_cap.get("status")
    idle_detail = idle_cap.get("detail") if isinstance(idle_cap.get("detail"), Mapping) else {}
    may_block = idle_detail.get("training_admission_impact") == "may_block"
    sep = style_dim(" · ", color=color)
    lines = []
    if check:
        check_target = f"{name(current)} on {machine}" if report["scope"] == "project" else machine
        verdict = (
            style_text("PASSED", GREEN, color=color) if check["passed"] else style_text("FAILED", RED, color=color)
        )
        scope_label = f"{report['scope'].capitalize()} check:"
        lines.extend(
            [
                f"{style_bold(scope_label, color=color)} {verdict}{sep}{check_target}",
                check["reason"],
            ]
        )
    else:
        machine_dot = status_led(report["intake"], color=color, ascii_mode=ascii_mode)
        lines.append(f"{machine_dot}{style_bold('Machine', color=color)} {machine}{sep}{_sanitize(report['reason'])}")
        if current:
            proj_dot = status_led(current["intake"], color=color, ascii_mode=ascii_mode)
            lines.append(
                f"{proj_dot}{style_bold('Project', color=color)} {name(current)}{sep}{_sanitize(current['reason'])}"
            )
        if ready_with_action:
            lines.append(cue_line("Action required", tone="advisory", color=color, ascii_mode=ascii_mode))

        agent_state = str(report["agent"])
        local_agent = presentation.get("local_agent")
        local_agent_map = local_agent if isinstance(local_agent, Mapping) else {}
        agent_version = (
            validate_agent_version(local_agent_map.get("agent_version")) if agent_state == "running" else None
        )
        cli_version = validate_agent_version(local_agent_map.get("cli_version"))
        agent_pid = (
            local_agent_map.get("pid") if type(local_agent_map.get("pid")) is int and agent_state == "running" else None
        )
        has_version_info = "cli_version" in local_agent_map or "agent_version" in local_agent_map
        version_mismatch = (
            agent_state == "running"
            and local_agent_map.get("version_mismatch") is True
            and cli_version is not None
            and agent_version is not None
        )
        agent_line = agent_hero_line(
            agent_state,
            subject="Agent",
            version=agent_version,
            pid=agent_pid,
            unknown_version=bool(agent_state == "running" and agent_version is None and has_version_info),
            color=color,
            ascii_mode=ascii_mode,
        )
        if report.get("heartbeat_age_seconds") is not None:
            agent_line += style_dim(f" · heartbeat {report['heartbeat_age_seconds']}s ago", color=color)
        lines.append(agent_line)
        if version_mismatch and cli_version is not None:
            restart_scope = (
                {**presentation, "machine_runtime_root": report["machine_runtime_root"]}
                if report.get("machine_runtime_root") is not None
                else presentation
            )
            restart_cmd = format_runtime_action(("agent", "restart"), restart_scope)
            lines.extend(
                version_mismatch_cue_lines(
                    cli_version,
                    restart_cmd=restart_cmd,
                    width=width,
                    color=color,
                    ascii_mode=ascii_mode,
                )
            )

        context_parts: list[str] = []
        if report.get("gpus"):
            gpu_count = style_num(report["gpus"]["visible"], color=color)
            caveat = style_dim("(not a free GPU count)", color=color)
            context_parts.append(f"{gpu_count} visible GPUs {caveat}")
        if report["roster_known"]:
            ready_count = sum(p["intake"] == "ready" for p in enabled)
            disabled_count = len(projects) - len(enabled)
            if enabled:
                ratio = style_num(f"{ready_count}/{len(enabled)}", color=color)
                proj_summary = f"{ratio} projects ready"
                if disabled_count:
                    proj_summary += f" ({style_num(disabled_count, color=color)} disabled)"
            elif disabled_count:
                proj_summary = (
                    f"{style_num(disabled_count, color=color)} "
                    f"{'project' if disabled_count == 1 else 'projects'} disabled"
                )
            else:
                proj_summary = f"{style_num(0, color=color)} projects registered"
            context_parts.append(proj_summary)
        lines.extend(wrap_joined_segments(context_parts, width=width, color=color, prefix=indent))

        if report["scope"] == "machine" and idle_status == "healthy":
            healthy_label = idle_job_healthy_label(idle_cap)
            if (
                idle_cap.get("code") == "idle_delay"
                and isinstance(idle_detail.get("last_reset_check"), str)
                and idle_detail["last_reset_check"]
            ):
                reset_text = _sanitize(idle_detail["last_reset_check"].replace("_", " "))
                healthy_label = f"{healthy_label} · last reset: {reset_text}"
            idle_dot = status_led("healthy", color=color, ascii_mode=ascii_mode)
            lines.append(f"{idle_dot}{style_bold('Idle job', color=color)}{sep}Healthy ({healthy_label})")
    if target["requires_action"] and not check and not ready_with_action:
        lines.append(cue_line("Action required", tone="advisory", color=color, ascii_mode=ascii_mode))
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
            project_names = {
                p["project_id"]: name(p) for p in projects if isinstance(p.get("project_id"), str) and p["project_id"]
            }
            lines.extend(
                idle_job_unhealthy_lines(
                    idle_cap,
                    top_level_next_action=report.get("next_action"),
                    include_next_action=not check,
                    project_names=project_names,
                    color=color,
                    ascii_mode=ascii_mode,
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
    return style_lines("\n".join(lines), color=color)


CONTRACTS = {
    kind: OutputContract(validator=_validate, renderer=_render)
    for kind in (OutputKind.MACHINE_STATUS, OutputKind.MACHINE_DOCTOR)
}
