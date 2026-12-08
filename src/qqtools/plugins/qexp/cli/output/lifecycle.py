"""Finite Porcelain output for Project lifecycle commands."""

from __future__ import annotations

from collections.abc import Mapping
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
    project = _sanitize(result["project"])
    machine = _sanitize(result["machine_name"])
    if result["status"] == "ready":
        lines = [f"Project {project} is ready on {machine}."]
    else:
        lines = [f"Timed out waiting for Project {project} on {machine}."]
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
            f"Other Project {path}: {reason}. The Idle Job waits until demand from every enabled Project is known."
        )
    lines.append(f"Next: {result['next_action']}")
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
    project = _sanitize(result["project"])
    machine = _sanitize(result["machine_name"])
    lines = [f"Project {project} is disabled on {machine}."]
    status = result["status"]
    if status == "draining":
        lines.append("Local work is still draining.")
    elif status == "timeout":
        lines.append("Timed out waiting for the local drain.")
    elif status == "unavailable":
        lines.append("The local drain could not be verified.")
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
        lines.append(f"Local agent stop blocked by {reason}.")
        lines.extend(f"  {_sanitize(item)}" for item in agent_stop["blockers"][:5])
    lines.append(f"Next: {result['next_action']}")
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


def _render_doctor(result: Mapping[str, Any], _presentation: Mapping[str, object]) -> str:
    project = _sanitize(result["project"])
    heading = {
        "maintenance": f"Project {project} is in clean maintenance.",
        "healthy": f"Project {project} is healthy.",
        "blocked": f"Project {project} needs attention.",
        "repaired": f"Project {project} repair completed.",
    }
    lines = [heading[result["status"]]]
    count = result["enabled_project_count"]
    if count is not None:
        lines.append(f"{count} {'Project' if count == 1 else 'Projects'} enabled on this machine.")
    if result["agent_state"] != "unknown":
        lines.append(f"Local agent is {result['agent_state']}.")
    drain = result["drain"]
    if drain and (drain["state"] in {"draining", "unavailable"} or result["schema_version"] == 6):
        lines.extend(_drain_evidence_lines(drain))
    for item in result["findings"]:
        lines.extend((_sanitize(item["message"]), _sanitize(item["disposition"])))
        if item["command"]:
            lines.append(f"Next: {item['command']}")
    for item in result["affected_projects"]:
        lines.append(f"Other Project {_sanitize(item['project'])} is unavailable ({_sanitize(item['reason'])}).")
    repair = result["repair"]
    if repair["status"] == "confirmation_required":
        lines.append("Repair requires confirmation in an interactive human session.")
    elif repair["status"] in {"unavailable", "declined", "failed", "timeout"}:
        lines.append(f"Repair {_sanitize(repair['status'])}.")
        if repair.get("reason"):
            lines.append(_sanitize(repair["reason"]))
        if repair.get("cause"):
            lines.append(_sanitize(repair["cause"]))
    return "\n".join(lines)


CONTRACTS: dict[OutputKind, OutputContract] = {
    OutputKind.PROJECT_UP: OutputContract(validator=_validate_up, renderer=_render_up),
    OutputKind.PROJECT_DOWN: OutputContract(validator=_validate_down, renderer=_render_down),
    OutputKind.PROJECT_DOCTOR: OutputContract(validator=_validate_doctor, renderer=_render_doctor),
}
