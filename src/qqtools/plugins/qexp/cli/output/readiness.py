"""Human presentation of advisory Project and queued Task readiness."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..project_presentation import encode_display_text

_PROJECT_REASON = {
    "activation_consumer_generation_retired": "Project activation consumer registration generation retired",
    "scheduling_path_verified": "Project intake was verified at the last observation",
    "recovery_waiting_precheck": "Waiting for the offline recovery precheck",
    "recovery_precheck_failed": "The offline recovery precheck failed",
    "recovery_waiting_enable": "Waiting for administrator enable confirmation",
    "recovery_waiting_agent": "Enabled and waiting for agent startup",
    "recovery_verifying": "Enabled and verifying Project intake",
}


def _human_reason(value: object) -> str | None:
    if isinstance(value, str):
        return _PROJECT_REASON.get(value, encode_display_text(value).replace("_", " "))
    return None


def project_readiness_fields(value: Mapping[str, Any]) -> tuple[tuple[str, Any], ...]:
    """Format Project intake separately from machine and resource observations."""
    fields = (
        ("Project scheduling readiness", value.get("status")),
        ("Reason", _human_reason(value.get("reason"))),
        ("First detected", value.get("first_detected_at")),
        ("Last confirmed", value.get("last_confirmed_at")),
        ("Responsible role", value.get("responsible_role")),
        ("Next action", value.get("next_action")),
    )
    last_known = value.get("last_known")
    if isinstance(last_known, Mapping):
        return (
            *fields,
            ("Last known readiness", last_known.get("status")),
            ("Last known reason", _human_reason(last_known.get("reason"))),
            ("Last known confirmation", last_known.get("last_confirmed_at")),
        )
    return fields


def task_readiness_fields(value: Mapping[str, Any]) -> tuple[tuple[str, Any], ...]:
    """Return the queued Task's impact, ownership and next action."""
    project = value.get("project")
    project_id = project.get("project_id") if isinstance(project, Mapping) else None
    status = value.get("status")
    return (
        ("Scheduling readiness", status),
        ("Project ID", project_id),
        ("Waiting reason", value.get("message")),
        ("Responsible role", value.get("responsible_role")),
        ("Next action", value.get("next_action")),
        (
            "Task",
            f"{value['task_id']} remains queued. No resubmission is needed."
            if status in {"blocked", "recovering"}
            else None,
        ),
    )


def task_confirmation_fields(value: Mapping[str, Any]) -> tuple[tuple[str, Any], ...]:
    """Show when affected candidate bindings were last confirmed."""
    fields: list[tuple[str, Any]] = []
    for candidate in value.get("candidates", ()):
        readiness = candidate["project_readiness"]
        status = readiness.get("status")
        last_known = readiness.get("last_known")
        machine = candidate["machine_name"]
        if status in {"blocked", "recovering"}:
            fields.extend(
                (
                    (f"{machine} reason", _human_reason(readiness.get("reason"))),
                    (f"{machine} first detected", readiness.get("first_detected_at")),
                    (f"{machine} last confirmed", readiness.get("last_confirmed_at")),
                )
            )
        elif status == "unknown" and isinstance(last_known, Mapping) and last_known.get("status") == "blocked":
            fields.extend(
                (
                    (f"{machine} last known reason", _human_reason(last_known.get("reason"))),
                    (f"{machine} last known confirmation", last_known.get("last_confirmed_at")),
                )
            )
    return tuple(fields)


def candidate_readiness_fields(value: Mapping[str, Any]) -> tuple[tuple[str, Any], ...]:
    """Return the Machine and evidence behind one placement decision."""
    readiness = value["project_readiness"]
    return (
        ("Machine", value.get("machine_name")),
        ("Placement", value.get("placement")),
        ("Worker role", value.get("worker_role")),
        ("Worker GPU limit", value.get("worker_gpu_limit")),
        ("Resource observation", _human_reason(value.get("resource_status"))),
        *project_readiness_fields(readiness),
        ("Registration generation", readiness.get("registration_generation")),
        ("Published", readiness.get("published_at")),
        ("Fault event ID", readiness.get("fault_event_id")),
    )
