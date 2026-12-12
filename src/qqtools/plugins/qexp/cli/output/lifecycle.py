"""Finite Porcelain output for Project lifecycle commands."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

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
)
from .style import GREEN, style_bold, style_dim, style_error, style_state, style_text, style_warning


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
    project = _sanitize(result["project"])
    machine = _sanitize(result["machine_name"])
    if result["status"] == "ready":
        lines = [
            f"Project {style_bold(project, color=color)} is {style_text('ready', GREEN, color=color)} on {style_bold(machine, color=color)}."
        ]
    else:
        lines = [style_warning(f"Timed out waiting for Project {project} on {machine}.", color=color)]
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
            style_warning(
                f"Other Project {path}: {reason}. The Idle Job waits until demand from every enabled Project is known.",
                color=color,
            )
        )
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
    project = _sanitize(result["project"])
    machine = _sanitize(result["machine_name"])
    lines = [
        f"Project {style_bold(project, color=color)} is {style_state('disabled', color=color)} on {style_bold(machine, color=color)}."
    ]
    status = result["status"]
    if status == "draining":
        lines.append(style_warning("Local work is still draining.", color=color))
    elif status == "timeout":
        lines.append(style_warning("Timed out waiting for the local drain.", color=color))
    elif status == "unavailable":
        lines.append(style_error("The local drain could not be verified.", color=color))
    if result["reason"]:
        lines.append(_sanitize(result["reason"]))
    if status != "disabled":
        lines.extend(_drain_evidence_lines(result["drain"]))
    count = result["enabled_project_count"]
    lines.append(f"{count} {'Project' if count == 1 else 'Projects'} enabled on this machine.")
    if result["maintenance"]:
        lines.append("All local Projects are drained and the agent is stopped.")
    agent_stop = result["agent_stop"]
    if agent_stop["status"] == "stopped":
        lines.append("Local agent stopped.")
    elif agent_stop["status"] == "already_stopped":
        lines.append("Local agent is already stopped.")
    elif agent_stop["status"] == "blocked":
        reason = _sanitize(agent_stop["reason"]).replace("_", " ")
        lines.append(style_warning(f"Local agent stop blocked by {reason}.", color=color))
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
    project = _sanitize(result["project"])
    styled_project = style_bold(project, color=color)
    heading = {
        "maintenance": f"Project {styled_project} is in clean maintenance.",
        "healthy": f"Project {styled_project} is {style_text('healthy', GREEN, color=color)}.",
        "blocked": style_warning(f"Project {project} needs attention.", color=color),
        "repaired": f"Project {styled_project} repair {style_text('completed', GREEN, color=color)}.",
    }
    lines = [heading[result["status"]]]
    if _presentation.get("details"):
        lines.append("Machine runtime: " + _sanitize(result["machine_runtime_root"]))
        lines.append("Registration: " + _sanitize(result["registration_state"]))
    count = result["enabled_project_count"]
    if count is not None:
        lines.append(f"{count} {'Project' if count == 1 else 'Projects'} enabled on this machine.")
    if result["agent_state"] != "unknown":
        lines.append(f"Local agent is {style_state(str(result['agent_state']), color=color)}.")
    drain = result["drain"]
    if drain and (drain["state"] in {"draining", "unavailable"} or result["schema_version"] == 6):
        lines.extend(_drain_evidence_lines(drain))
    for item in result["findings"]:
        lines.extend((style_warning(_sanitize(item["message"]), color=color), _sanitize(item["disposition"])))
        if item["command"]:
            label = "If retired" if item["code"] == "optional_disable" else "Next"
            lines.append(style_dim(f"{label}: {item['command']}", color=color))
    for item in result["affected_projects"]:
        lines.append(
            style_warning(
                f"Other Project {_sanitize(item['project'])} is unavailable ({_sanitize(item['reason'])}).",
                color=color,
            )
        )
    for item in result.get("optional_actions") or ():
        lines.append(style_dim(f"{_sanitize(item['label'])}: {item['command']}", color=color))
    repair = result["repair"]
    if repair["status"] == "confirmation_required":
        lines.append("Repair requires confirmation in an interactive human session.")
    elif repair["status"] in {"unavailable", "declined", "failed", "timeout"}:
        lines.append(style_error(f"Repair {_sanitize(repair['status'])}.", color=color))
        if repair.get("reason"):
            lines.append(_sanitize(repair["reason"]))
        if repair.get("cause"):
            lines.append(_sanitize(repair["cause"]))
    idle_cap = result.get("capabilities", {}).get("idle_job", {})
    idle_status = idle_cap.get("status")
    if idle_status in {"degraded", "blocked", "unknown"}:
        suppressed = {item["command"] for item in result["findings"] if item.get("command")}
        for index, line in enumerate(
            idle_job_unhealthy_lines(
                idle_cap,
                prefix="Machine idle job",
                top_level_next_action=result.get("next_action"),
                suppressed_next_actions=suppressed,
                include_next_action=True,
            )
        ):
            if index == 0 or line.startswith("Warning:"):
                lines.append(style_warning(line, color=color))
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
