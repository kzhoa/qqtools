"""Finite Porcelain output for Project lifecycle commands."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .components import cue_line, format_display_path, status_led, style_num
from .core import OutputContract, OutputKind
from .intake import idle_job_healthy_label, idle_job_unhealthy_lines, validate_capabilities
from .primitives import (
    _mapping,
    _required,
    _required_bool,
    _required_int,
    _required_mapping,
    _required_sequence,
    _sanitize,
    is_ascii_mode,
)
from .setup import adoption_claim_cues
from .style import style_bold, style_dim, style_key_value_line


def _validate_up(payload: Any) -> None:
    label = "up payload"
    value = _mapping(payload, label)
    for key in ("action", "status", "project_id", "project", "machine_name", "next_action"):
        if not isinstance(_required(value, key, label), str):
            raise TypeError(f"{label}.{key} must be a string")
    if value["action"] != "up" or value["status"] not in {"ready", "timeout"}:
        raise ValueError("invalid Project activation result")
    _required_bool(value, "agent_started", label)
    for key in ("steps", "projects", "affected_projects"):
        _required_sequence(value, key, label)


def _render_up(result: Mapping[str, Any], _presentation: Mapping[str, object]) -> str:
    color = bool(_presentation.get("color", False))
    ascii_mode = is_ascii_mode(_presentation)
    details = bool(_presentation.get("details"))
    width = int(_presentation.get("terminal_width") or 120)
    project = _sanitize(result["project"])
    display_project = (
        format_display_path(project, max_width=max(36, width - 36), ascii_mode=ascii_mode)
        if (color and not details)
        else project
    )
    machine = _sanitize(result["machine_name"])
    sep = style_dim(" · ", color=color)
    if result["status"] == "ready":
        dot = status_led("ready", color=color, ascii_mode=ascii_mode)
        lines = [f"{dot}{style_bold('Project', color=color)} {display_project}{sep}ready on {machine}"]
    else:
        dot = status_led("degraded", color=color, ascii_mode=ascii_mode)
        lines = [f"{dot}{style_bold('Project', color=color)} {display_project}{sep}timed out on {machine}"]
        lines.append(
            "This request started the local agent."
            if result["agent_started"]
            else "The local agent was already running."
        )
        project_reasons = [row["reason"] for row in result["projects"] if row.get("reason")]
        reason = next(iter(project_reasons), result.get("reason"))
        if reason:
            lines.append(f"Readiness: {_sanitize(reason).replace('_', ' ')}.")
    for row in result["affected_projects"]:
        path = _sanitize(row["path"])
        reason = _sanitize(row["reason"]).replace("_", " ")
        lines.append(
            cue_line(
                f"Other Project {path}: {reason}. Idle Job follows local training dispatch.",
                tone="advisory",
                color=color,
                ascii_mode=ascii_mode,
            )
        )
    lines.extend(adoption_claim_cues(result, str(result["project"]), _presentation, color=color, ascii_mode=ascii_mode))
    lines.append(style_dim(f"Next: {result['next_action']}", color=color))
    return "\n".join(lines)


def _validate_down(payload: Any) -> None:
    label = "down payload"
    value = _mapping(payload, label)
    for key in ("action", "status", "project_id", "project", "machine_name", "next_action"):
        if not isinstance(_required(value, key, label), str):
            raise TypeError(f"{label}.{key} must be a string")
    if value["action"] != "down" or value["status"] not in {"disabled", "draining", "unavailable", "timeout"}:
        raise ValueError("invalid Project drain result")
    _required_bool(value, "enabled", label)
    _required_bool(value, "maintenance", label)
    _required_int(value, "enabled_project_count", label)
    drain = _required_mapping(value, "drain", label)
    _required_mapping(drain, "counts", "drain")
    _required_mapping(drain, "examples", "drain")
    _required_bool(drain, "inspection_complete", "drain")
    _required_sequence(drain, "blockers", "drain")
    _required_sequence(drain, "errors", "drain")
    agent_stop = _required_mapping(value, "agent_stop", label)
    if _required(agent_stop, "status", "agent_stop") not in {"stopped", "already_stopped", "not_requested", "blocked"}:
        raise ValueError("invalid machine agent stop result")
    _required_sequence(agent_stop, "blockers", "agent_stop")


def _drain_evidence_lines(drain: Mapping[str, Any]) -> list[str]:
    labels = {
        "active": "active GPU reservations",
        "provisional": "provisional GPU reservations",
        "cpu_active": "active CPU reservations",
        "cpu_provisional": "provisional CPU reservations",
    }
    lines = []
    for kind, count in drain["counts"].items():
        if not count:
            continue
        label = labels.get(kind, kind.replace("_", " "))
        examples = []
        for item in drain["examples"].get(kind, ()):
            if isinstance(item, Mapping):
                identity = (
                    item.get("task_name") or item.get("task_id") or item.get("attempt_id") or item.get("reservation_id")
                )
                if identity is not None:
                    resource = ""
                    if item.get("gpu_ids"):
                        resource = " GPU " + ",".join(str(gpu) for gpu in item["gpu_ids"])
                    elif item.get("gpu_id") is not None:
                        resource = f" GPU {item['gpu_id']}"
                    elif item.get("cpu_slots") is not None:
                        resource = f" CPU slots {item['cpu_slots']}"
                    examples.append(_sanitize(str(identity) + resource))
            elif item:
                examples.append(_sanitize(item))
        suffix = f" ({', '.join(dict.fromkeys(examples))})" if examples else ""
        lines.append(f"  {count} {_sanitize(label)}{suffix}")
    for error in drain["errors"][:3]:
        lines.append(f"  {_sanitize(error)}")
    if not lines:
        lines.extend(f"  {_sanitize(item)}" for item in drain.get("blockers", ())[:5])
    return lines


def _render_down(result: Mapping[str, Any], _presentation: Mapping[str, object]) -> str:
    color = bool(_presentation.get("color", False))
    ascii_mode = is_ascii_mode(_presentation)
    details = bool(_presentation.get("details"))
    width = int(_presentation.get("terminal_width") or 120)
    project = _sanitize(result["project"])
    display_project = (
        format_display_path(project, max_width=max(36, width - 36), ascii_mode=ascii_mode)
        if (color and not details)
        else project
    )
    machine = _sanitize(result["machine_name"])
    sep = style_dim(" · ", color=color)
    dot = status_led("disabled", color=color, ascii_mode=ascii_mode)
    lines = [
        f"{dot}{style_bold('Project', color=color)} {display_project}{sep}{style_dim('disabled', color=color)} on {machine}"
    ]
    status = result["status"]
    if status == "draining":
        lines.append(cue_line("Local work is still draining.", tone="advisory", color=color, ascii_mode=ascii_mode))
    elif status == "timeout":
        lines.append(
            cue_line("Timed out waiting for the local drain.", tone="advisory", color=color, ascii_mode=ascii_mode)
        )
    elif status == "unavailable":
        lines.append(
            cue_line("The local drain could not be verified.", tone="blocking", color=color, ascii_mode=ascii_mode)
        )
    if result["reason"]:
        lines.append(_sanitize(result["reason"]))
    if status != "disabled":
        lines.extend(_drain_evidence_lines(result["drain"]))
    count = result["enabled_project_count"]
    lines.append(f"{style_num(count, color=color)} {'Project' if count == 1 else 'Projects'} enabled on this machine.")
    if result["maintenance"]:
        lines.append("All local Projects are drained and the agent is stopped.")
    agent_stop = result["agent_stop"]
    if agent_stop["status"] == "stopped":
        lines.append("Local agent stopped.")
    elif agent_stop["status"] == "already_stopped":
        lines.append("Local agent is already stopped.")
    elif agent_stop["status"] == "blocked":
        reason = _sanitize(agent_stop["reason"]).replace("_", " ")
        lines.append(
            cue_line(f"Local agent stop blocked by {reason}.", tone="advisory", color=color, ascii_mode=ascii_mode)
        )
        lines.extend(f"  {_sanitize(item)}" for item in agent_stop["blockers"][:5])
    lines.append(style_dim(f"Next: {result['next_action']}", color=color))
    return "\n".join(lines)


def _validate_doctor(payload: Any) -> None:
    label = "doctor payload"
    value = _mapping(payload, label)
    if _required(value, "action", label) != "doctor" or _required(value, "status", label) not in {
        "healthy",
        "maintenance",
        "blocked",
        "repaired",
    }:
        raise ValueError("invalid Project diagnosis result")
    if not isinstance(_required(value, "project", label), str):
        raise TypeError(f"{label}.project must be a string")
    for key in ("findings", "affected_projects", "remediation"):
        _required_sequence(value, key, label)
    _required_bool(value, "maintenance", label)
    _required_mapping(value, "repair", label)
    validate_capabilities(value, label)


def _render_doctor(result: Mapping[str, Any], _presentation: Mapping[str, object]) -> str:
    color = bool(_presentation.get("color", False))
    ascii_mode = is_ascii_mode(_presentation)
    details = bool(_presentation.get("details"))
    width = int(_presentation.get("terminal_width") or 120)
    project = _sanitize(result["project"])
    display_project = (
        format_display_path(project, max_width=max(36, width - 36), ascii_mode=ascii_mode)
        if (color and not details)
        else project
    )
    sep = style_dim(" · ", color=color)
    project_label = f"{style_bold('Project', color=color)} {display_project}"
    heading = {
        "maintenance": f"{status_led('inactive', color=color, ascii_mode=ascii_mode)}{project_label}{sep}in clean maintenance",
        "healthy": f"{status_led('healthy', color=color, ascii_mode=ascii_mode)}{project_label}{sep}healthy",
        "blocked": f"{status_led('degraded', color=color, ascii_mode=ascii_mode)}{project_label}{sep}needs attention",
        "repaired": f"{status_led('completed', color=color, ascii_mode=ascii_mode)}{project_label}{sep}repair completed",
    }
    lines = [heading[result["status"]]]
    if details:
        lines.append("Machine runtime: " + _sanitize(result["machine_runtime_root"]))
        lines.append("Registration: " + _sanitize(result["registration_state"]))
    count = result["enabled_project_count"]
    if count is not None:
        lines.append(
            f"{style_num(count, color=color)} {'Project' if count == 1 else 'Projects'} enabled on this machine."
        )
    if result["agent_state"] != "unknown":
        agent_state = str(result["agent_state"])
        agent_dot = status_led(agent_state, color=color, ascii_mode=ascii_mode)
        agent_word = style_dim(agent_state, color=color) if agent_state == "stopped" else agent_state
        lines.append(f"{agent_dot}{style_bold('Local agent', color=color)}{sep}{agent_word}")
    drain = result["drain"]
    if drain and (drain["state"] in {"draining", "unavailable"} or result["schema_version"] == 6):
        lines.extend(_drain_evidence_lines(drain))
    for item in result["findings"]:
        lines.extend(
            (
                cue_line(_sanitize(item["message"]), tone="advisory", color=color, ascii_mode=ascii_mode),
                _sanitize(item["disposition"]),
            )
        )
        if item["command"]:
            label = "If retired" if item["code"] == "optional_disable" else "Next"
            lines.append(style_dim(f"{label}: {item['command']}", color=color))
    for item in result["affected_projects"]:
        lines.append(
            cue_line(
                f"Other Project {_sanitize(item['project'])} is unavailable ({_sanitize(item['reason'])}).",
                tone="advisory",
                color=color,
                ascii_mode=ascii_mode,
            )
        )
    for item in result.get("optional_actions") or ():
        lines.append(style_dim(f"{_sanitize(item['label'])}: {item['command']}", color=color))
    repair = result["repair"]
    if repair["status"] == "confirmation_required":
        lines.append("Repair requires confirmation in an interactive human session.")
    elif repair["status"] in {"unavailable", "declined", "failed", "timeout"}:
        lines.append(
            cue_line(f"Repair {_sanitize(repair['status'])}.", tone="blocking", color=color, ascii_mode=ascii_mode)
        )
        if repair.get("reason"):
            lines.append(_sanitize(repair["reason"]))
        if repair.get("cause"):
            lines.append(_sanitize(repair["cause"]))
    idle_cap = result.get("capabilities", {}).get("idle_job", {})
    idle_status = idle_cap.get("status")
    if idle_status in {"degraded", "blocked", "unknown"}:
        suppressed = {item["command"] for item in result["findings"] if item.get("command")}
        for line in idle_job_unhealthy_lines(
            idle_cap,
            prefix="Machine idle job",
            top_level_next_action=result.get("next_action"),
            suppressed_next_actions=suppressed,
            include_next_action=True,
            color=color,
            ascii_mode=ascii_mode,
        ):
            if line.startswith("Warning:"):
                lines.append(style_key_value_line(line, color=color))
            elif line.lstrip().startswith("Next:"):
                lines.append(style_dim(line.strip(), color=color))
            else:
                lines.append(line)
    elif _presentation.get("details"):
        if idle_status == "disabled":
            lines.append("Idle job: disabled")
        elif idle_status == "healthy":
            lines.append(f"Idle job: healthy ({idle_job_healthy_label(idle_cap)})")
    return "\n".join(lines)


CONTRACTS: dict[OutputKind, OutputContract] = {
    OutputKind.PROJECT_UP: OutputContract(validator=_validate_up, renderer=_render_up),
    OutputKind.PROJECT_DOWN: OutputContract(validator=_validate_down, renderer=_render_down),
    OutputKind.PROJECT_DOCTOR: OutputContract(validator=_validate_doctor, renderer=_render_doctor),
}
