"""Pure machine-observation output contracts."""

from __future__ import annotations

import shlex
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from textwrap import fill
from typing import Any

from ..project_presentation import encode_display_text
from .components import format_project_header
from .core import OutputContract, OutputKind
from .primitives import (
    _details,
    _display_width,
    _format_duration,
    _mapping,
    _parse_iso_timestamp,
    _required,
    _required_bool,
    _required_mapping,
    _section,
    _sequence,
    _table,
    _value,
    format_runtime_action,
    format_shell_command,
    is_ascii_mode,
)
from .readiness import project_readiness_fields
from .style import style_bold, style_dim, style_lines, style_padded_state, style_state, style_warning

_STATUS_FINDING_SAMPLE_LIMIT = 16
_STATUS_WARNING_LIMIT = 16
_PRELAUNCH_RESERVATION_TEXT = {
    "waiting_for_launch": "reserved, waiting for launch",
    "clock_safety_window": "reserved after lease expiry until the clock safety window closes",
    "eligible_for_recovery": "reserved, awaiting expired claim recovery",
    "cleanup_pending": "reserved, awaiting local cleanup",
}


def _render_machines(result: Any, presentation: Mapping[str, object]) -> str:
    machines = result["machines"] if isinstance(result, Mapping) else result
    rows = []
    attention = []
    now = datetime.now(timezone.utc)
    for item in machines:
        name = item["machine"]["machine_name"]
        observation = item["state"]
        freshness = observation.get("freshness")
        state = {"fresh": "online"}.get(freshness, freshness or "—")
        observed = "current" if freshness == "fresh" else item.get("reason") or "—"
        agent_record = observation.get("agent", {})
        heartbeat = _parse_iso_timestamp(agent_record.get("agent", agent_record).get("heartbeat_at"))
        if freshness != "fresh":
            if heartbeat is not None:
                age = _format_duration(max(0, (now - heartbeat).total_seconds()))
                observed = f"last seen {age} ago"
            elif freshness in {"stale", "stopped", "missing"}:
                observed = "resource observation is not current"
        if freshness in {"stale", "stopped"}:
            attention.append((name, state))
        gpus, draining, ext_vram = "—", None, None
        has_normalized_fields = any(
            k in observation
            for k in ("resource_freshness", "capacity_known", "resource_availability", "normalized_resources")
        )
        resource_known = (
            freshness == "fresh"
            and observation.get("resource_freshness", "fresh") == "fresh"
            and observation.get("capacity_known", True) is True
        )
        if resource_known:
            norm = observation.get("normalized_resources")
            if isinstance(norm, Mapping):
                gpus = f"{norm['unreserved_gpu_count']}/{norm['visible_gpu_count']} unreserved"
                draining = norm.get("draining_gpu_ids")
                ext = norm.get("external_vram")
            elif not has_normalized_fields:
                gpu_record = observation.get("gpu", {})
                gpu = gpu_record.get("gpu", gpu_record)
                if gpu.get("visible_status") in {None, "available", "empty"}:
                    free = gpu.get("free_gpu_ids", gpu.get("unreserved"))
                    visible = gpu.get("visible_gpu_ids")
                    draining = gpu.get("gpu_policy", {}).get("draining_gpu_ids")
                    if free is not None:
                        capacity = f"{len(free)}/{len(visible)}" if visible is not None else str(len(free))
                        gpus = f"{capacity} unreserved"
                    ext = gpu.get("external_vram")
                    if not isinstance(ext, Mapping):
                        ext = gpu.get("gpu_policy", {}).get("external_vram")
                else:
                    ext = None
            else:
                ext = None
            if isinstance(ext, Mapping):
                policy = ext.get("policy") or "prefer-clean"
                threshold = ext.get("threshold_mib")
                busy = ext.get("busy_gpu_ids") or ()
                telemetry_ok = (
                    bool(ext["telemetry_available"])
                    if "telemetry_available" in ext
                    else ext.get("status") == "available"
                )
                if not telemetry_ok:
                    ext_vram = f"unavailable · {policy}"
                elif busy:
                    thr_text = f" (>={threshold} MiB)" if threshold is not None else ""
                    ext_vram = f"{len(busy)} busy{thr_text} · {policy}"
                elif policy == "ignore":
                    ext_vram = "ignored"
                else:
                    ext_vram = f"clean · {policy}"
        rows.append((name, state, observed, gpus, draining, ext_vram))
    headers = ("Machine", "State", "Freshness", "GPUs")
    col_limits: tuple[int | None, ...] = (None, None, 35, None)
    has_draining = any(row[4] for row in rows)
    has_ext = any(row[5] is not None for row in rows)
    if has_draining:
        headers += ("Draining",)
        col_limits += (12,)
    if has_ext:
        headers += ("External VRAM",)
        col_limits += (38,)
    rows = [row[:4] + ((row[4],) if has_draining else ()) + ((row[5],) if has_ext else ()) for row in rows]
    color = bool(presentation.get("color", False))
    cell_styler = (
        (lambda col, raw, padded: style_padded_state(raw, _display_width(padded), color=True) if col == 1 else padded)
        if color
        else None
    )
    divider_styler = (lambda line: style_dim(line, color=True)) if color else None
    table_options = {
        "empty_message": "No Machines.",
        "column_limits": col_limits,
        "value_formatter": lambda value: encode_display_text(_value(value)) if value is not None else "—",
        "cell_styler": cell_styler,
        "divider_styler": divider_styler,
    }
    plain_listing = _table(
        headers,
        rows,
        empty_message="No Machines.",
        column_limits=col_limits,
        value_formatter=lambda value: encode_display_text(_value(value)) if value is not None else "—",
    )
    if max(map(_display_width, plain_listing.splitlines())) > presentation.get("terminal_width", 120):
        listing = _table(headers, rows, card_width=80, **table_options)
    else:
        listing = _table(headers, rows, **table_options)
    width = int(presentation.get("terminal_width") or 120)
    project = presentation.get("project_path")
    project_line = presentation.get("project_line")
    ascii_mode = is_ascii_mode(presentation)
    details = bool(presentation.get("details"))
    if isinstance(project_line, str) and project_line:
        lines = [
            format_project_header(
                project_line, width=width, color=color, wrap=color, ascii_mode=ascii_mode, elide=not details
            ),
            "",
        ]
    elif isinstance(project, str):
        lines = [
            format_project_header(
                f"Project: {encode_display_text(project)}",
                width=width,
                color=color,
                wrap=color,
                ascii_mode=ascii_mode,
                elide=not details,
            ),
            "",
        ]
    else:
        lines = []
    lines.append(listing)
    if attention:
        name, state = attention[0]
        subject = "1 machine needs" if len(attention) == 1 else f"{len(attention)} machines need"
        lines.extend(("", style_warning(f"{subject} attention ({encode_display_text(name)} is {state}).", color=color)))
        if isinstance(project, str):
            command = format_runtime_action(("machine", "show", name, "--project", project), presentation)
            lines.append(style_dim(f"Next: {command}", color=color))
    return "\n".join(lines)


def _validate_machine(result: Any, label: str) -> None:
    value = _mapping(result, label)
    machine = _required_mapping(value, "machine", label)
    _required(machine, "machine_name", f"{label}.machine")
    _required_mapping(value, "state", label)


def _validate_machines(result: Any) -> None:
    machines = _sequence(result, "machines payload")
    for index, item in enumerate(machines):
        _validate_machine(item, f"machines payload[{index}]")


def _status_reason(value: Any) -> str | None:
    """Format one stable status reason without rendering arbitrary payload data."""
    if isinstance(value, str) and value:
        if value == "record_missing":
            return "no status record"
        if value == "record_unreadable":
            return "status record unreadable"
        if value == "borrow_blocked_unresolved_primary":
            return "borrowing was blocked because primary demand could not be verified"
        return value.replace("_", " ")
    return None


def _scheduler_scope(identity: Mapping[str, Any]) -> str | None:
    scope: list[str] = []
    project_id = identity.get("project_id")
    attempt_id = identity.get("attempt_id")
    if isinstance(project_id, str) and project_id:
        scope.append(f"Project {project_id}")
    if isinstance(attempt_id, str) and attempt_id:
        scope.append(f"Attempt {attempt_id}")
    scope_type = identity.get("scope_type")
    if not scope and isinstance(scope_type, str) and scope_type:
        scope.append(f"scope {scope_type}")
    return "; ".join(scope) if scope else None


def _scheduler_finding_text(item: Any, *, details: bool = True) -> str | None:
    if not isinstance(item, Mapping):
        return None
    identity = item.get("identity")
    if not isinstance(identity, Mapping):
        return None
    reason_code = identity.get("reason_code")
    reason = _status_reason(reason_code) if isinstance(reason_code, str) else None
    if reason is None:
        return None
    fields = [reason]
    scope = _scheduler_scope(identity if details else {**identity, "project_id": None})
    if scope:
        fields.append(scope)
    observed_at = item.get("last_observed_at") or item.get("observed_at") or item.get("first_observed_at")
    if isinstance(observed_at, str) and observed_at:
        fields.append(f"observed {observed_at}")
    return " — ".join(fields)


def _status_age(seconds: object) -> str | None:
    return f"{seconds:.0f} seconds" if type(seconds) in {int, float} else None


def _status_command(command: str | None, presentation: Mapping[str, object]) -> str | None:
    if command and command.startswith("qexp "):
        return format_runtime_action(shlex.split(command)[1:], presentation)
    return command


def _render_prelaunch_claim(
    claim: Mapping[str, Any], primary_command: str | None, presentation: Mapping[str, object]
) -> str:
    gpu_ids = claim.get("gpu_ids") or []
    if gpu_ids:
        capacity = "GPU" if len(gpu_ids) == 1 else "GPUs"
        capacity += " " + ", ".join(str(gpu_id) for gpu_id in gpu_ids)
    else:
        capacity = "Capacity"
    reason = claim.get("reason")
    reservation = _PRELAUNCH_RESERVATION_TEXT.get(reason, "reserved")
    owner = claim.get("owner_state")
    guidance = None
    if reason == "cleanup_pending" and owner == "unavailable":
        guidance = "Capacity remains unavailable until the owning MachineRuntime commits release."
    elif reason == "eligible_for_recovery" and owner == "unavailable":
        guidance = "Recovery is waiting for the owning MachineRuntime."
    project_outcome = _status_reason(claim.get("project_outcome"))
    machine_outcome = _status_reason(claim.get("machine_outcome"))
    evidence = _section(
        f"{capacity} {reservation}",
        (
            ("Task", claim.get("task_id")),
            ("Attempt", claim.get("attempt_id")),
            ("Attempt phase", _status_reason(claim.get("attempt_phase"))),
            ("Reservation", claim.get("reservation_id")),
            ("Owning MachineRuntime", claim.get("runtime_id")),
            ("Owner", _status_reason(owner)),
            ("Claim age", _status_age(claim.get("age_seconds"))),
            ("Safe reconciliation time", claim.get("safe_at")),
            ("Time past safe reconciliation", _status_age(claim.get("overdue_seconds"))),
            ("Launch evidence", _status_reason(claim.get("launch_evidence")) or claim.get("launch_evidence")),
            ("Project outcome", project_outcome),
            ("Machine outcome", machine_outcome),
            ("Reason", _status_reason(reason)),
            ("Guidance", guidance),
        ),
    )
    action = claim.get("recovery_action")
    if action is not None and action["command"] != primary_command:
        command = format_runtime_action(shlex.split(action["command"])[1:], presentation)
        evidence += f"\nNext: {command}\n{action['explanation']}"
    return evidence


def _render_snapshot_warning(warning: Mapping[str, Any], presentation: Mapping[str, object]) -> str:
    details_enabled = bool(presentation.get("details"))
    machine = encode_display_text(warning["machine_name"])
    failures = warning.get("consecutive_failures")
    failure_reason = _status_reason(warning.get("publication_failure_reason"))
    details = _section(
        "Project snapshot publication overdue",
        (
            ("Binding", f"{machine}, generation {warning['registration_generation']}" if details_enabled else machine),
            ("Last successful publication", warning.get("last_success_at") or "unknown"),
            ("Publication age", _status_age(warning.get("age_seconds"))),
            ("Publication stage", _status_reason(warning.get("publication_stage"))),
            ("Consecutive publication failures", failures),
            ("Publication failure", failure_reason if failures else None),
            ("Scheduling impact", warning.get("scheduling_impact")),
        ),
    )
    command = warning.get("diagnostics_command")
    if isinstance(command, str):
        details += f"\nOptional diagnostics (read-only): {_status_command(command, presentation)}"
    return details


def _style_status_line(line: str, *, color: bool) -> str:
    if not color:
        return line
    if line.startswith("Project: "):
        return f"{style_bold('Project:', color=True)} {line[len('Project: ') :]}"
    for prefix in ("Agent: ", "Task index: ", "Project snapshot: ", "Diagnostic coverage: ", "Local binding: "):
        if line.startswith(prefix):
            rest = line[len(prefix) :]
            head, sep, tail = rest.partition(" ")
            styled = style_state(head, color=True)
            if styled != head:
                return f"{prefix}{styled}{sep}{tail}"
    return line


def _render_status(result: Mapping[str, Any], presentation: Mapping[str, object]) -> str:
    color = bool(presentation.get("color", False))
    project = result.get("project", {})
    participation = result.get("local_participation", {})
    agent = result.get("local_agent", {})
    observation = result.get("task_observation", {})
    participation_state = participation.get("state") if isinstance(participation, Mapping) else participation
    agent_state = agent.get("state") if isinstance(agent, Mapping) else agent
    configured_mode = agent.get("configured_mode") if isinstance(agent, Mapping) else None
    observed_mode = agent.get("observed_mode") if isinstance(agent, Mapping) else None
    task_state = observation.get("state") if isinstance(observation, Mapping) else observation
    task_reason = observation.get("reason") if isinstance(observation, Mapping) else None
    warnings = result.get("warnings")
    warnings = warnings if isinstance(warnings, Sequence) and not isinstance(warnings, (str, bytes)) else ()
    scheduler = result.get("scheduler_diagnostics")
    scheduler = scheduler if isinstance(scheduler, Mapping) else None
    readiness = result.get("scheduling_readiness")
    heartbeat = agent.get("heartbeat", {}) if isinstance(agent, Mapping) else {}
    snapshot = result.get("project_snapshot", {})
    snapshot_warning = result.get("project_snapshot_warning")
    coverage = readiness.get("diagnostic_coverage", {}) if isinstance(readiness, Mapping) else {}
    recovery = result.get("diagnostic_recovery")
    has_primary_action = "primary_action" in result
    primary = result.get("primary_action")
    primary_command = primary["command"] if primary is not None else None

    width = int(presentation.get("terminal_width") or 120)
    project_line = presentation.get("project_line")
    implicit = presentation.get("implicit_project") is True and isinstance(project_line, str)
    if implicit:
        project_header = project_line
    else:
        project_path = project.get("path") if isinstance(project, Mapping) else project
        project_header = f"Project: {encode_display_text(str(project_path))}"
    enrollment = {
        "registered": "registered",
        "inventory_only": "inventory entry without a local binding",
        "unregistered": "not registered",
        "unavailable": "unknown (check the local registry and inventory)",
    }.get(participation_state, participation_state)
    ascii_mode = is_ascii_mode(presentation)
    details = bool(presentation.get("details"))
    lines = [
        format_project_header(
            project_header, width=width, color=color, wrap=color, ascii_mode=ascii_mode, elide=not details
        ),
        f"Local enrollment: {enrollment}",
    ]
    binding_impact = None
    binding = participation.get("binding") if isinstance(participation, Mapping) else None
    if participation_state == "registered" and isinstance(participation, Mapping) and "binding" in participation:
        if binding is None:
            lines.append("Local binding: unverified (identity and registration could not be matched)")
            binding_impact = "Local admission eligibility could not be established."
        else:
            name = encode_display_text(binding["machine_name"])
            binding_state = "enabled" if binding["enabled"] else "disabled"
            binding_labels = [binding_state]
            if binding["write_eligibility"] == "expired":
                binding_labels.append("registration expired")
            lines[0] += f" (bound as {name} · {' · '.join(binding_labels)})"
            if not binding["enabled"] or binding["write_eligibility"] == "expired":
                binding_impact = "This binding cannot admit new Tasks locally."

    is_mode_conflict = bool(configured_mode and observed_mode and configured_mode != observed_mode)
    if has_primary_action:
        upgrade = result.get("upgrade")
        impact = None
        if (
            participation_state == "registered"
            and isinstance(upgrade, Mapping)
            and upgrade.get("state") == "repair_required"
        ):
            admission_blocked = upgrade.get("admission_blocked")
            if admission_blocked is True:
                impact = "The Project upgrade blocks new training until repaired."
            elif admission_blocked is False:
                impact = "The migration needs repair. Its admission check reports unblocked."
            else:
                impact = "The Project upgrade needs repair. Its effect on admission is unknown."
        elif participation_state in {"unregistered", "inventory_only"}:
            impact = "Local admission requires Project enrollment on this runtime."
        elif participation_state == "unavailable":
            impact = "Local enrollment and admission eligibility could not be verified."
        elif binding_impact is not None:
            impact = binding_impact
        elif agent_state == "stopped":
            impact = "The local agent is stopped."
        elif agent_state == "unavailable":
            impact = "Scheduling by the local agent could not be verified."
        elif is_mode_conflict:
            impact = "The reported agent mode differs from the configured scheduling mode."
        elif heartbeat.get("freshness") in {"stale", "unknown"}:
            impact = "Current local agent scheduling could not be verified."
        elif isinstance(recovery, Mapping) and recovery.get("state") == "blocked":
            impact = "Blocked diagnostic recovery leaves local scheduling evidence incomplete."
        elif snapshot_warning is None and snapshot.get("freshness") in {"stale", "unknown"}:
            impact = "A current Project scheduling snapshot is unavailable."
        elif coverage.get("state") in {"incomplete", "unknown"} or (
            scheduler is not None and scheduler.get("status") == "unavailable"
        ):
            impact = "Diagnostic coverage is incomplete for local scheduling."
        elif scheduler and (scheduler.get("active_count") or scheduler.get("active_findings")):
            impact = "Scheduling diagnostics report active findings for this Project."
        elif task_state != "active" or task_reason:
            impact = "The Task observation index cannot provide a current overview."
        if impact is not None:
            lines.append(impact)
        if binding_impact is not None and binding_impact != impact:
            lines.append(binding_impact)

    agent_reason = _status_reason(agent.get("reason")) if isinstance(agent, Mapping) else None
    if has_primary_action:
        agent_state_text = "running" if agent_state == "active" else agent_state or "—"
        host_name = agent.get("machine_name") if isinstance(agent, Mapping) else None
        host = f" on {encode_display_text(host_name)}" if host_name else ""
        freshness = heartbeat.get("freshness")
        heartbeat_text = f" (heartbeat {freshness})" if freshness else ""
        evidence = [f"Agent: {agent_state_text}{host}{heartbeat_text}"]
        if agent_reason:
            evidence.append(f"  {agent_reason}")
    else:
        evidence = [f"Local agent: {agent_state}" + (f" ({agent_reason})" if agent_reason else "")]
    if not isinstance(readiness, Mapping) and isinstance(agent, Mapping) and agent.get("observed_at"):
        evidence.append(f"Agent observed: {agent['observed_at']}")
    if configured_mode != observed_mode:
        if configured_mode:
            evidence.append(f"Configured agent mode: {configured_mode}")
        if observed_mode:
            evidence.append(f"Observed agent mode: {observed_mode}")
    if task_state != "active" or task_reason:
        reason = _status_reason(task_reason)
        evidence.append(f"Task observation index: {task_state}" + (f" ({reason})" if reason else ""))
    elif has_primary_action:
        evidence.append("Task index: ready")

    if isinstance(readiness, Mapping):
        coverage_state = coverage.get("state")
        scheduling_evidence = _details(
            (
                ("Machine heartbeat", heartbeat.get("freshness") if not has_primary_action else None),
                (
                    "Heartbeat observed at",
                    heartbeat.get("observed_at") if heartbeat.get("freshness") == "stale" else None,
                ),
                ("Project snapshot", "current" if snapshot.get("freshness") == "fresh" else snapshot.get("freshness")),
                (
                    "Snapshot observed at",
                    snapshot.get("observed_at")
                    if snapshot_warning is None and snapshot.get("freshness") == "stale"
                    else None,
                ),
                (
                    "Diagnostic coverage",
                    "complete (no active findings)"
                    if coverage_state == "complete"
                    and scheduler
                    and scheduler.get("active_count") == 0
                    and not (
                        isinstance(result.get("maintenance_blockers"), Mapping)
                        and (
                            result["maintenance_blockers"].get("items")
                            or result["maintenance_blockers"].get("coverage") in {"partial", "unavailable"}
                        )
                    )
                    else coverage_state,
                ),
                ("Scheduling evidence", readiness.get("state") if presentation.get("details") else None),
            )
        )
        if scheduling_evidence:
            evidence.append(scheduling_evidence)
    if primary is None:
        sections = ["\n".join([*lines, *evidence])]
        if (
            has_primary_action
            and binding
            and binding["enabled"]
            and binding["write_eligibility"] == "eligible"
            and agent_state == "active"
            and heartbeat.get("freshness") == "fresh"
            and snapshot.get("freshness") == "fresh"
            and task_state == "active"
            and not task_reason
            and coverage.get("state") == "complete"
            and scheduler
            and scheduler.get("active_count") == 0
        ):
            command = format_runtime_action(("ps", "--project", project["path"]), presentation)
            sections.append(f"Next: {command}")
    else:
        argv = shlex.split(primary["command"])
        explanation = primary["explanation"]
        if argv[0] == "qexp" and argv[-2:] == ["agent", "status"]:
            if agent_state == "stopped" and binding is not None and binding["enabled"] and not binding_impact:
                argv[-1] = "start"
                explanation = "Start the local agent so it can schedule tasks."
            elif snapshot_warning is not None:
                argv.append("--details")
                explanation = "Inspect why this project's scheduling snapshot is overdue."
        displayed_command = (
            format_runtime_action(argv[1:], presentation) if argv[0] == "qexp" else format_shell_command(argv)
        )
        explanation = fill(explanation, width=80, break_long_words=False, break_on_hyphens=False)
        sections = ["\n".join([*lines, *evidence]), f"Next: {displayed_command}\n{explanation}"]
    sections.extend(
        _render_prelaunch_claim(claim, primary_command, presentation) for claim in result.get("prelaunch_claims", ())
    )
    if snapshot_warning is not None:
        sections.append(_render_snapshot_warning(snapshot_warning, presentation))

    repair_preview = None
    if isinstance(recovery, Mapping) and recovery.get("state") in {
        "pending",
        "progressing",
        "blocked",
        "awaiting_observation",
    }:
        recovery_state = recovery["state"]
        runtime_root = recovery.get("machine_runtime_root")
        if recovery_state == "blocked":
            repair_preview = recovery.get("next_action")
        recovery_detail = {
            "pending": "Recovery progress is unverified.",
            "progressing": "Recovery is underway. No recovery command needs repeating.",
            "awaiting_observation": "Fresh Project evidence is needed to verify recovery.",
        }.get(recovery_state)
        sections.append(
            _section(
                "Machine scheduler diagnostic recovery",
                (
                    ("Machine runtime", encode_display_text(runtime_root) if isinstance(runtime_root, str) else None),
                    ("State", recovery_state.replace("_", " ")),
                    ("Reason", _status_reason(recovery.get("reason"))),
                    ("Last progress", recovery.get("last_progress_at")),
                    ("Next check", recovery.get("next_check_at")),
                    (
                        "Read-only preview",
                        _status_command(repair_preview, presentation) if repair_preview != primary_command else None,
                    ),
                    ("Guidance", recovery_detail),
                ),
            )
        )

    diagnostic_fields: list[tuple[str, Any]] = []
    scheduler_material = scheduler is not None and (
        scheduler.get("status") != "available"
        or scheduler.get("coverage") != "complete"
        or scheduler.get("reason")
        or scheduler.get("active_count") not in (None, 0)
        or scheduler.get("active_findings")
        or scheduler.get("truncated")
    )
    if scheduler_material and scheduler is not None:
        diagnostic_fields.extend(
            (
                ("State", scheduler.get("status")),
                ("Coverage", scheduler.get("coverage")),
                ("Observed", scheduler.get("observed_at")),
                ("Reason", _status_reason(scheduler.get("reason"))),
            )
        )
        active_count = scheduler.get("active_count")
        samples = scheduler.get("active_findings")
        bounded_samples = (
            samples[:_STATUS_FINDING_SAMPLE_LIMIT]
            if isinstance(samples, Sequence) and not isinstance(samples, (str, bytes))
            else ()
        )
        if snapshot_warning is not None:
            bounded_samples = [
                item
                for item in bounded_samples
                if not (
                    isinstance(item, Mapping)
                    and not presentation.get("details")
                    and isinstance(identity := item.get("identity"), Mapping)
                    and presentation.get("snapshot_warning_instance") is not None
                    and identity.get("target_id") == presentation["snapshot_warning_instance"]
                    and identity.get("reason_code") == "project_snapshot_overdue"
                    and all(
                        snapshot_warning.get(key) and snapshot_warning[key] == identity.get(key)
                        for key in ("project_id", "runtime_id", "registration_generation")
                    )
                )
            ]
        if scheduler.get("status") != "unavailable" or active_count is not None:
            diagnostic_fields.append(("Active findings", active_count))
            diagnostic_fields.append(("Displayed findings", len(bounded_samples)))
        for index, item in enumerate(bounded_samples, 1):
            finding = _scheduler_finding_text(item, details=bool(presentation.get("details")))
            if finding:
                diagnostic_fields.append((f"Finding {index}", finding))
        if scheduler.get("truncated") is True:
            diagnostic_fields.append(("Samples truncated", "yes"))
    if diagnostic_fields:
        sections.append(_section("Scheduling diagnostics", tuple(diagnostic_fields)))
    maintenance = result.get("maintenance_blockers")
    if isinstance(maintenance, Mapping):
        maint_items = maintenance.get("items")
        has_items = (
            isinstance(maint_items, Sequence) and not isinstance(maint_items, (str, bytes)) and bool(maint_items)
        )
        maint_rows: list[tuple[str, Any]] = []
        freshness = maintenance.get("freshness")
        coverage = maintenance.get("coverage")
        observed_at = maintenance.get("observed_at")
        if freshness == "stale":
            maint_rows.append(
                (
                    "Freshness",
                    f"stale (observed {observed_at})" if isinstance(observed_at, str) and observed_at else "stale",
                )
            )
        if coverage in {"partial", "unavailable"}:
            maint_rows.append(("Coverage", coverage))
        if has_items:
            for index, item in enumerate(maint_items[:8], 1):
                if not isinstance(item, Mapping):
                    continue
                kind = encode_display_text(str(item.get("kind") or "unknown"))
                target_id = encode_display_text(str(item.get("target_id") or "unknown"))
                state = encode_display_text(str(item.get("state") or "unknown"))
                parts = [state]
                retries = item.get("retry_count")
                if type(retries) is int and retries > 0:
                    parts.append(f"retries={retries}")
                f_type = item.get("failure_type")
                f_code = item.get("failure_code")
                if isinstance(f_type, str) and f_type and isinstance(f_code, str) and f_code:
                    parts.append(f"{encode_display_text(f_type)}: {encode_display_text(f_code)}")
                elif isinstance(f_code, str) and f_code:
                    parts.append(encode_display_text(f_code))
                maint_rows.append((f"Item {index}", f"{kind} target={target_id} ({', '.join(parts)})"))
            omitted = maintenance.get("omitted_count")
            if type(omitted) is int and omitted > 0:
                maint_rows.append(("Omitted", f"{omitted} additional maintenance items"))
        elif coverage == "unavailable":
            maint_rows.append(("Detail", "maintenance blocker snapshot inspection is unavailable"))
        elif coverage == "partial":
            maint_rows.append(("Detail", "maintenance blocker snapshot coverage is partial"))
        if maint_rows:
            sections.append(_section("Maintenance blockers", tuple(maint_rows)))
    warning_rows = tuple(
        ("Warning", warning) for warning in warnings[:_STATUS_WARNING_LIMIT] if isinstance(warning, str)
    )
    if warning_rows:
        sections.append(_section("Warnings", warning_rows))

    if not has_primary_action:
        actions = [
            _status_command(action, presentation) for action in result["next_actions"] if action != repair_preview
        ]
        if actions:
            labels = ["Run"] * len(actions)
            if participation_state in {"unregistered", "inventory_only"}:
                labels[0] = "To run Tasks on this machine"
            sections.append(_section("Next actions", tuple(zip(labels, actions, strict=True))))
    rendered = "\n\n".join(section for section in sections if section)
    if not color:
        return rendered
    return "\n".join(_style_status_line(line, color=True) for line in style_lines(rendered, color=True).splitlines())


def _render_machine_show(result: Mapping[str, Any], _presentation: Mapping[str, object]) -> str:
    color = bool(_presentation.get("color", False))
    declaration = result.get("declaration")
    agent = result.get("agent")
    gpu = result.get("gpu")
    summary = result.get("summary")
    readiness = result.get("scheduling_readiness")

    intake = ()
    if isinstance(readiness, Mapping):
        stamp = _parse_iso_timestamp(readiness.get("last_confirmed_at"))
        age = _status_age(max(0, (datetime.now(timezone.utc) - stamp).total_seconds())) if stamp else None
        intake = (
            ("Last observed project intake", readiness.get("status")),
            ("Observation age", age or "unknown"),
            ("Current machine health", "Not verified from this Project."),
        ) + project_readiness_fields(readiness)[1:]

    def section(label: str, value: Any, keys: Sequence[str], available: str) -> tuple[tuple[str, Any], ...]:
        if not isinstance(value, Mapping) or not value:
            return ((label, "unavailable"),)
        return (
            (label, available),
            *((key.replace("_", " ").capitalize(), value.get(key)) for key in keys),
        )

    return style_lines(
        _details(
            (
                ("Machine", result.get("machine_name")),
                ("Project", result.get("project")),
                ("Complete", result.get("complete")),
            ),
            section("Declaration", declaration, ("machine_name", "agent_mode", "runtime_id"), "declared"),
            intake,
            section("Agent", agent, ("observed_state", "heartbeat_at", "heartbeat_interval_seconds"), "observed"),
            section("GPU", gpu, ("visible_gpu_ids", "reserved_gpu_ids", "free_gpu_ids"), "observed"),
            section("Summary", summary, ("agent_state", "task_count", "machine_reservations"), "observed"),
            (("Warnings", result.get("warnings")),),
        ),
        color=color,
    )


def _validate_status(result: Any) -> None:
    value = _mapping(result, "status payload")
    for key in ("project", "local_participation", "local_agent", "task_observation", "next_actions"):
        _required(value, key, "status payload")
    participation = value["local_participation"]
    if isinstance(participation, Mapping):
        reason = participation.get("binding_reason")
        if reason is not None and (not isinstance(reason, str) or not reason):
            raise ValueError("status payload.local_participation.binding_reason must be a non-empty string or null")
        if participation.get("binding") is not None:
            label = "status payload.local_participation.binding"
            binding = _mapping(participation["binding"], label)
            for key in ("machine_name", "registration_generation"):
                text = _required(binding, key, label)
                if not isinstance(text, str) or not text:
                    raise ValueError(f"{label}.{key} must be a non-empty string")
            _required_bool(binding, "enabled", label)
            if _required(binding, "write_eligibility", label) not in ("eligible", "expired"):
                raise ValueError(f"{label}.write_eligibility must be eligible or expired")
    if "scheduler_diagnostics" in value:
        _mapping(value["scheduler_diagnostics"], "status payload.scheduler_diagnostics")
    if "prelaunch_claims" in value:
        label = "status payload.prelaunch_claims"
        for index, item in enumerate(_sequence(value["prelaunch_claims"], label)):
            item_label = f"{label}[{index}]"
            _required_bool(_mapping(item, item_label), "actionable", item_label)
    if value.get("project_snapshot_warning") is not None:
        label = "status payload.project_snapshot_warning"
        warning = _mapping(value["project_snapshot_warning"], label)
        for key in ("machine_name", "registration_generation", "scheduling_impact", "diagnostics_command"):
            text = _required(warning, key, label)
            if not isinstance(text, str) or not text:
                raise ValueError(f"{label}.{key} must be a non-empty string")
    if value.get("primary_action") is not None:
        label = "status payload.primary_action"
        primary = _mapping(value["primary_action"], label)
        for key in ("command", "explanation"):
            text = _required(primary, key, label)
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"{label}.{key} must be a non-empty string")
    if value.get("maintenance_blockers") is not None:
        label = "status payload.maintenance_blockers"
        blockers = _mapping(value["maintenance_blockers"], label)
        for key in ("total", "omitted_count"):
            count = _required(blockers, key, label)
            if type(count) is not int or count < 0:
                raise TypeError(f"{label}.{key} must be a nonnegative integer")
        if (
            "observed_at" in blockers
            and blockers["observed_at"] is not None
            and not isinstance(blockers["observed_at"], str)
        ):
            raise TypeError(f"{label}.observed_at must be a string or null")
        if "freshness" in blockers and blockers["freshness"] not in {"fresh", "stale"}:
            raise ValueError(f"{label}.freshness must be 'fresh' or 'stale'")
        if "coverage" in blockers and blockers["coverage"] not in {"complete", "partial", "unavailable"}:
            raise ValueError(f"{label}.coverage must be 'complete', 'partial', or 'unavailable'")
        if "truncated" in blockers and type(blockers["truncated"]) is not bool:
            raise TypeError(f"{label}.truncated must be a boolean")
        items = _sequence(blockers.get("items"), f"{label}.items")
        for index, raw in enumerate(items):
            item_label = f"{label}.items[{index}]"
            item = _mapping(raw, item_label)
            for key in ("project_id", "kind", "target_id", "state"):
                text = _required(item, key, item_label)
                if not isinstance(text, str) or not text:
                    raise TypeError(f"{item_label}.{key} must be a non-empty string")
            retries = _required(item, "retry_count", item_label)
            if type(retries) is not int or retries < 0:
                raise TypeError(f"{item_label}.retry_count must be a nonnegative integer")
            if (
                "work_generation" in item
                and item["work_generation"] is not None
                and not isinstance(item["work_generation"], str)
            ):
                raise TypeError(f"{item_label}.work_generation must be a string or null")


def _validate_machine_show(result: Any) -> None:
    value = _mapping(result, "machine-show payload")
    for key in ("machine_name", "project", "declaration", "warnings", "complete"):
        _required(value, key, "machine-show payload")
    if "scheduling_readiness" in value:
        _mapping(value["scheduling_readiness"], "machine-show payload.scheduling_readiness")


def _validate_identity_diagnosis(result: Any) -> None:
    value = _mapping(result, "machine identity diagnosis payload")
    for key in (
        "outcome",
        "reason",
        "runtime_root",
        "selection_source",
        "affected_file",
        "evidence_sources",
        "checks",
        "planned_changes",
        "next_action",
        "configuration_scope",
    ):
        _required(value, key, "machine identity diagnosis payload")
    if value["outcome"] not in {"healthy", "blocked", "failed"}:
        raise ValueError("machine identity diagnosis outcome must be healthy, blocked, or failed.")
    if not isinstance(value["evidence_sources"], list) or not all(
        isinstance(source, str) for source in value["evidence_sources"]
    ):
        raise TypeError("machine identity diagnosis evidence_sources must be a list of strings.")
    if not isinstance(value["planned_changes"], list):
        raise TypeError("machine identity diagnosis planned_changes must be a list.")
    for index, item in enumerate(_sequence(value["checks"], "machine identity diagnosis checks")):
        check = _mapping(item, f"machine identity diagnosis checks[{index}]")
        for key in ("name", "status", "detail"):
            _required(check, key, f"machine identity diagnosis checks[{index}]")


def _render_identity_diagnosis(result: Mapping[str, Any], _presentation: Mapping[str, object]) -> str:
    checks = [f"{item['name']}: {item['status']} — {item['detail']}" for item in result["checks"]]
    return _details(
        (
            ("Outcome", result["outcome"]),
            ("Reason", result["reason"]),
            ("Runtime root", result["runtime_root"]),
            ("Selection source", result["selection_source"]),
            ("Affected file", result["affected_file"]),
            ("Replacement phase", result.get("replacement_phase")),
            ("Replacement target", result.get("replacement_target")),
            ("Configuration", "not checked"),
        ),
        (("Evidence sources", result["evidence_sources"]),),
        (("Checks", checks),),
        (("Planned changes", result["planned_changes"] or "none"),),
        (("Next action", result["next_action"]),),
    )


CONTRACTS = {
    OutputKind.MACHINES: OutputContract(_validate_machines, _render_machines),
    OutputKind.STATUS: OutputContract(_validate_status, _render_status),
    OutputKind.MACHINE_SHOW: OutputContract(_validate_machine_show, _render_machine_show),
    OutputKind.MACHINE_IDENTITY_DIAGNOSIS: OutputContract(_validate_identity_diagnosis, _render_identity_diagnosis),
}

__all__ = ["CONTRACTS"]
