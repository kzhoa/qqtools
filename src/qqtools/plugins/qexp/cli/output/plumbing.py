"""Pure Plumbing-family output contracts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

from .core import OutputContract, OutputKind
from .primitives import (
    _EM_DASH,
    _display_width,
    _format_bounded_list,
    _format_duration,
    _mapping,
    _parse_iso_timestamp,
    _present,
    _required,
    _required_bool,
    _required_int,
    _required_mapping,
    _required_sequence,
    _sanitize,
    _section,
    _sequence,
    _table,
    format_continuation,
    format_next,
    format_runtime_action,
    name_mismatch_repair_lines,
)
from .style import style_dim, style_key_value_line, style_lines, style_padded_state


def _opt(value: object) -> object:
    if not _present(value):
        return value
    if isinstance(value, str):
        return _sanitize(value, empty=_EM_DASH)
    return value


def _attempt_resources(item: Mapping[str, Any]) -> str:
    if item.get("lane") == "cpu":
        cpus = item.get("requested_cpus")
        return f"{cpus} CPU" if cpus is not None else "CPU"
    gpus = item.get("assigned_gpus")
    if isinstance(gpus, Sequence) and not isinstance(gpus, (str, bytes, bytearray)):
        if gpus:
            return f"GPU {','.join(_sanitize(gpu) for gpu in gpus)}"
        return "0 GPU"
    return _EM_DASH


def _attempt_elapsed(item: Mapping[str, Any], *, now: datetime | None = None) -> str:
    start = None
    for key in ("running_at", "process_created_at", "launch_authorized_at", "claimed_at"):
        start = _parse_iso_timestamp(item.get(key))
        if start is not None:
            break
    if start is None:
        return _EM_DASH
    end = _parse_iso_timestamp(item.get("finished_at"))
    if end is None:
        if item.get("phase") not in {"claimed", "starting", "running", "orphaned"}:
            return _EM_DASH
        end = now if now is not None else datetime.now(timezone.utc)
    delta = (end - start).total_seconds()
    return _format_duration(delta if delta >= 0 else None)


def _validate_resolve(result: Any) -> None:
    value = _mapping(result, "resolve payload")
    if _required_int(value, "schema_version", "resolve payload") != 1:
        raise ValueError("resolve payload.schema_version must be 1")
    machine_runtime = _required_mapping(value, "machine_runtime", "resolve payload")
    for key in ("machine_runtime_root", "initialized", "identity_state"):
        _required(machine_runtime, key, "resolve payload.machine_runtime")
    _required_bool(machine_runtime, "initialized", "resolve payload.machine_runtime")
    if value.get("project") is not None:
        project = _mapping(value["project"], "resolve payload.project")
        for key in ("project_root", "shared_root", "project_id", "selection_source"):
            _required(project, key, "resolve payload.project")
    else:
        _required(value, "project", "resolve payload")
    if value.get("target") is not None:
        target = _mapping(value["target"], "resolve payload.target")
        for key in ("query", "status", "match_kind", "task_id", "candidates", "complete"):
            _required(target, key, "resolve payload.target")
        _required_bool(target, "complete", "resolve payload.target")
        _sequence(target["candidates"], "resolve payload.target.candidates")
    else:
        _required(value, "target", "resolve payload")


def _render_resolve(result: Mapping[str, Any], presentation: Mapping[str, object]) -> str:
    color = bool(presentation.get("color", False))
    machine = result["machine_runtime"]
    sections = [
        _section(
            "MachineRuntime",
            (
                ("Root", _opt(machine.get("machine_runtime_root"))),
                ("State", _opt(machine.get("identity_state"))),
                ("Machine", _opt(machine.get("machine_name"))),
                ("Runtime ID", _opt(machine.get("runtime_id"))),
                ("Error", _opt(machine.get("identity_error"))),
            ),
        )
    ]
    project = result.get("project")
    if isinstance(project, Mapping):
        sections.append(
            _section(
                "Project",
                (
                    ("Root", _opt(project.get("project_root"))),
                    ("Shared root", _opt(project.get("shared_root"))),
                    ("Project ID", _opt(project.get("project_id"))),
                    ("Source", _opt(project.get("selection_source"))),
                ),
            )
        )
    else:
        sections.append(_section("Project", (("State", "none"),)))
    target = result.get("target")
    if isinstance(target, Mapping):
        candidates = target.get("candidates") or ()
        sections.append(
            _section(
                "Target",
                (
                    ("Query", _opt(target.get("query"))),
                    ("State", _opt(target.get("status"))),
                    ("Match kind", _opt(target.get("match_kind"))),
                    ("Task ID", _opt(target.get("task_id"))),
                    ("Candidates", _format_bounded_list(candidates, limit=10) if candidates else None),
                    ("Complete", target.get("complete")),
                ),
            )
        )
    return style_lines("\n\n".join(section for section in sections if section), color=color)


def _validate_attempt_summary(item: Any, label: str) -> Mapping[str, Any]:
    attempt = _mapping(item, label)
    for key in (
        "task_id",
        "attempt_number",
        "attempt_id",
        "phase",
        "machine_name",
        "lane",
        "assigned_gpus",
        "reservation_id",
        "authority_mode",
        "current_fencing_token",
        "log_path",
        "show_command",
    ):
        _required(attempt, key, label)
    _required_int(attempt, "attempt_number", label)
    _sequence(attempt["assigned_gpus"], f"{label}.assigned_gpus")
    return attempt


def _validate_task_attempts(result: Any) -> None:
    value = _mapping(result, "task-attempts payload")
    if _required_int(value, "schema_version", "task-attempts payload") != 1:
        raise ValueError("task-attempts payload.schema_version must be 1")
    for key in ("task_id", "project_root", "next_cursor", "total_observed", "truncated"):
        _required(value, key, "task-attempts payload")
    items = _required_sequence(value, "items", "task-attempts payload")
    for index, item in enumerate(items):
        _validate_attempt_summary(item, f"task-attempts payload.items[{index}]")


def _render_task_attempts(result: Mapping[str, Any], presentation: Mapping[str, object]) -> str:
    color = bool(presentation.get("color", False))
    obs_now = _parse_iso_timestamp(presentation.get("observation_time"))
    items = result["items"]
    rows = []
    for item in items:
        rows.append(
            (
                f"#{item['attempt_number']}",
                item["attempt_id"],
                item["phase"],
                item["machine_name"],
                _attempt_resources(item),
                item.get("wrapper_pid"),
                item.get("exit_code"),
                _attempt_elapsed(item, now=obs_now),
            )
        )
    cell_styler = (
        (lambda col, raw, padded: style_padded_state(raw, _display_width(padded), color=True) if col == 2 else padded)
        if color
        else None
    )
    divider_styler = (lambda line: style_dim(line, color=True)) if color else None
    table = _table(
        ("#", "Attempt ID", "State", "Machine", "Res", "PID", "Exit", "Elapsed"),
        rows,
        empty_message=f"No Attempts recorded for Task {_sanitize(result['task_id'])}.",
        value_formatter=lambda value: _sanitize(value, empty=_EM_DASH),
        cell_styler=cell_styler,
        divider_styler=divider_styler,
    )
    lines = [table]
    if items:
        task_id = result["task_id"]
        operand = ("--", task_id) if task_id.startswith("-") else (task_id,)
        lines.append(
            format_next(
                [("task", "attempt", "show", *operand, str(items[0]["attempt_number"]))],
                current=("task", "attempts", *operand),
                presentation=presentation,
                project=result.get("project_root"),
            )
        )
    command = presentation.get("continuation_command")
    if command is not None:
        lines.append(style_key_value_line(format_continuation(command), color=color))
    return "\n".join(lines)


def _validate_task_attempt_show(result: Any) -> None:
    attempt = _validate_attempt_summary(result, "task-attempt-show payload")
    if _required_int(attempt, "schema_version", "task-attempt-show payload") != 1:
        raise ValueError("task-attempt-show payload.schema_version must be 1")
    for key in ("lease", "authorization", "process", "termination", "timestamps", "result", "meta"):
        _required_mapping(attempt, key, "task-attempt-show payload")


def _render_task_attempt_show(result: Mapping[str, Any], presentation: Mapping[str, object]) -> str:
    color = bool(presentation.get("color", False))
    obs_now = _parse_iso_timestamp(presentation.get("observation_time"))
    sections = [
        _section(
            "Attempt",
            (
                ("Task ID", _opt(result.get("task_id"))),
                ("Attempt number", result.get("attempt_number")),
                ("Attempt ID", _opt(result.get("attempt_id"))),
                ("State", _opt(result.get("phase"))),
                ("Machine", _opt(result.get("machine_name"))),
                ("Resources", _attempt_resources(result)),
                ("Elapsed", _attempt_elapsed(result, now=obs_now)),
            ),
        ),
        _section(
            "Ownership & Fencing",
            (
                ("Reservation ID", _opt(result.get("reservation_id"))),
                ("Authority mode", _opt(result.get("authority_mode"))),
                ("Fencing token", result.get("current_fencing_token")),
                (
                    "Token history",
                    _format_bounded_list(result.get("token_history") or (), limit=10)
                    if result.get("token_history")
                    else None,
                ),
            ),
        ),
        _section(
            "Process & Logs",
            (
                ("Wrapper PID", result.get("wrapper_pid")),
                ("Process group", result.get("process_group_id")),
                ("TMUX reference", _opt(result.get("tmux_reference"))),
                ("Log path", _opt(result.get("log_path"))),
            ),
        ),
        _section(
            "Timestamps & Result",
            (
                ("Claimed at", _opt(result.get("claimed_at"))),
                ("Launch authorized", _opt(result.get("launch_authorized_at"))),
                ("Process created", _opt(result.get("process_created_at"))),
                ("Running at", _opt(result.get("running_at"))),
                ("Orphaned at", _opt(result.get("orphaned_at"))),
                ("Recovered at", _opt(result.get("recovered_at"))),
                ("Finished at", _opt(result.get("finished_at"))),
                ("Exit code", result.get("exit_code")),
                ("Signal", _opt(result.get("signal"))),
                ("Result category", _opt(result.get("result_category"))),
                ("Result reason", _opt(result.get("result_reason"))),
            ),
        ),
    ]
    return style_lines("\n\n".join(section for section in sections if section), color=color)


def _validate_task_log_read(result: Any) -> None:
    value = _mapping(result, "task-log-read payload")
    if _required_int(value, "schema_version", "task-log-read payload") != 1:
        raise ValueError("task-log-read payload.schema_version must be 1")
    for key in (
        "task_id",
        "attempt_number",
        "attempt_id",
        "log_path",
        "offset",
        "bytes_read",
        "next_offset",
        "file_size",
        "eof",
        "content",
    ):
        _required(value, key, "task-log-read payload")
    _required_int(value, "bytes_read", "task-log-read payload")
    _required_int(value, "next_offset", "task-log-read payload")
    _required_bool(value, "eof", "task-log-read payload")
    if not isinstance(value["content"], str):
        raise TypeError("task-log-read payload.content must be a string")


def _render_task_log_read(result: Mapping[str, Any], presentation: Mapping[str, object]) -> str:
    color = bool(presentation.get("color", False))
    lines = [
        _section(
            "Log Slice",
            (
                ("Task ID", _opt(result.get("task_id"))),
                ("Attempt", f"#{result.get('attempt_number')} ({_sanitize(result.get('attempt_id'))})"),
                ("Log path", _opt(result.get("log_path"))),
                ("Range", f"{result.get('offset')}..{result.get('next_offset')} ({result.get('bytes_read')} bytes)"),
                ("EOF", result.get("eof")),
            ),
        )
    ]
    content = result.get("content", "")
    if content:
        lines.append(content.rstrip("\n"))
    command = presentation.get("continuation_command")
    if command is not None:
        lines.append(style_key_value_line(f"Continue with: {_sanitize(command)}", color=color))
    return "\n\n".join(item for item in lines if item)


def _validate_agent_reservations(result: Any) -> None:
    value = _mapping(result, "agent-reservations payload")
    if _required_int(value, "schema_version", "agent-reservations payload") != 1:
        raise ValueError("agent-reservations payload.schema_version must be 1")
    for key in ("machine_name", "machine_runtime_root", "runtime_id"):
        _required(value, key, "agent-reservations payload")
    _required_mapping(value, "gpu_policy", "agent-reservations payload")
    _required_mapping(value, "cpu_lane", "agent-reservations payload")
    _required_mapping(value, "counts", "agent-reservations payload")
    reservations = _required_sequence(value, "reservations", "agent-reservations payload")
    for index, item in enumerate(reservations):
        entry = _mapping(item, f"agent-reservations payload.reservations[{index}]")
        for key in ("reservation_id", "lane", "state", "task_id", "attempt_id"):
            _required(entry, key, f"agent-reservations payload.reservations[{index}]")


def _render_agent_reservations(result: Mapping[str, Any], presentation: Mapping[str, object]) -> str:
    color = bool(presentation.get("color", False))
    gpu_policy = result["gpu_policy"]
    cpu_lane = result["cpu_lane"]
    counts = result["counts"]
    summary = _section(
        "Machine Reservations",
        (
            ("Machine", _opt(result.get("machine_name"))),
            ("Runtime root", _opt(result.get("machine_runtime_root"))),
            ("Visible GPUs", _format_bounded_list(gpu_policy.get("visible_gpu_ids") or (), limit=16)),
            ("Reserved GPUs", _format_bounded_list(gpu_policy.get("reserved_gpu_ids") or (), limit=16)),
            (
                "Draining GPUs",
                _format_bounded_list(gpu_policy.get("draining_gpu_ids") or (), limit=16)
                if gpu_policy.get("draining_gpu_ids")
                else None,
            ),
            (
                "CPU lane",
                f"{cpu_lane.get('reserved_slots')}/{cpu_lane.get('capacity')} reserved ({cpu_lane.get('free_slots')} free)",
            ),
            (
                "Counts",
                f"active={counts.get('active')}, provisional={counts.get('provisional')}, draining={counts.get('draining')}",
            ),
        ),
    )
    rows = []
    for item in result["reservations"]:
        res_text = (
            f"{item.get('cpu_slots')} CPU"
            if item.get("lane") == "cpu"
            else f"GPU {','.join(_sanitize(gpu) for gpu in (item.get('gpu_ids') or ()))}"
        )
        expiry = item.get("safe_reconciliation_at") or item.get("expires_at")
        rows.append(
            (
                item.get("reservation_id"),
                item.get("lane"),
                item.get("state"),
                res_text,
                item.get("task_id"),
                item.get("attempt_id"),
                expiry,
            )
        )
    cell_styler = (
        (lambda col, raw, padded: style_padded_state(raw, _display_width(padded), color=True) if col == 2 else padded)
        if color
        else None
    )
    divider_styler = (lambda line: style_dim(line, color=True)) if color else None
    table = _table(
        ("Reservation", "Lane", "State", "Resources", "Task", "Attempt", "Expires / Safe At"),
        rows,
        empty_message="No active, provisional, or draining reservations.",
        value_formatter=lambda value: _sanitize(value, empty=_EM_DASH),
        cell_styler=cell_styler,
        divider_styler=divider_styler,
    )
    return "\n\n".join((summary, table))


def _validate_ready_inspect(result: Any) -> None:
    value = _mapping(result, "ready-inspect payload")
    if _required_int(value, "schema_version", "ready-inspect payload") != 1:
        raise ValueError("ready-inspect payload.schema_version must be 1")
    for key in ("project_root", "shared_root", "project_id"):
        _required(value, key, "ready-inspect payload")
    _required_bool(value, "healthy", "ready-inspect payload")
    _required_mapping(value, "ready_index", "ready-inspect payload")
    _required_mapping(value, "primary_ready_index", "ready-inspect payload")
    _required_mapping(value, "observation_index", "ready-inspect payload")
    _required_sequence(value, "route_cursors", "ready-inspect payload")
    _required_bool(value, "cursors_truncated", "ready-inspect payload")
    _required_int(value, "total_cursor_files", "ready-inspect payload")


def _render_ready_inspect(result: Mapping[str, Any], presentation: Mapping[str, object]) -> str:
    color = bool(presentation.get("color", False))
    ready_index = result["ready_index"]
    primary = result["primary_ready_index"]
    obs = result["observation_index"]
    build = ready_index.get("build") if isinstance(ready_index.get("build"), Mapping) else {}
    degraded_reasons = ready_index.get("degraded_reasons") or ()
    sections = [
        _section(
            "Ready Index",
            (
                ("Project", _opt(result.get("project_root"))),
                ("Project ID", _opt(result.get("project_id"))),
                ("State", _opt(ready_index.get("state"))),
                ("Healthy", result.get("healthy")),
                ("Revision", ready_index.get("revision")),
                ("Writer capability", _opt(ready_index.get("writer_capability"))),
                ("Build ID", _opt(build.get("build_id"))),
                ("Build phase", _opt(build.get("phase"))),
                ("Degraded reasons", _format_bounded_list(degraded_reasons, limit=5) if degraded_reasons else None),
            ),
        ),
        _section(
            "Projections",
            (
                ("Primary ready state", _opt(primary.get("state"))),
                ("Primary build ID", _opt(primary.get("completed_build_id"))),
                ("Observation state", _opt(obs.get("state"))),
                ("Observation dirty", obs.get("dirty")),
                ("Observation generation", _opt(obs.get("generation"))),
            ),
        ),
    ]
    rows = []
    for cursor in result["route_cursors"]:
        rows.append(
            (
                cursor.get("machine_name") or cursor.get("file"),
                cursor.get("queue_scope"),
                cursor.get("catalog_page"),
                cursor.get("partition"),
                cursor.get("after_name"),
                cursor.get("revision"),
                cursor.get("state"),
            )
        )
    divider_styler = (lambda line: style_dim(line, color=True)) if color else None
    cursor_table = _table(
        ("Machine", "Scope", "Page", "Partition", "After", "Revision", "Status"),
        rows,
        empty_message="No route cursors.",
        value_formatter=lambda value: _sanitize(value, empty=_EM_DASH),
        divider_styler=divider_styler,
    )
    rendered = style_lines("\n\n".join(section for section in sections if section), color=color)
    parts = [rendered, cursor_table]
    if result.get("cursors_truncated"):
        parts.append(
            style_key_value_line(
                f"Note: showing {len(result['route_cursors'])} of {result['total_cursor_files']} cursor files.",
                color=color,
            )
        )
    return "\n\n".join(parts)


def _validate_project_binding(result: Any) -> None:
    value = _mapping(result, "project-binding payload")
    if _required_int(value, "schema_version", "project-binding payload") != 1:
        raise ValueError("project-binding payload.schema_version must be 1")
    for key in ("machine_runtime_root", "machine_name", "runtime_id", "project_id", "project_root", "shared_root"):
        _required(value, key, "project-binding payload")
    _required_mapping(value, "local_registry", "project-binding payload")
    _required_mapping(value, "local_inventory", "project-binding payload")
    _required_mapping(value, "shared_registration", "project-binding payload")
    convergence = _required_mapping(value, "convergence", "project-binding payload")
    _required(convergence, "status", "project-binding payload.convergence")
    _required_bool(convergence, "write_eligible", "project-binding payload.convergence")
    _required_sequence(convergence, "reasons", "project-binding payload.convergence")


def _render_project_binding(result: Mapping[str, Any], presentation: Mapping[str, object]) -> str:
    project = result["project_root"]
    reg = result["local_registry"]
    shared = result["shared_registration"]
    conv = result["convergence"]
    status = conv["status"]
    expired = shared.get("write_eligibility") == "expired"
    fields = [f"bound as {_sanitize(reg['machine_name'])}"] if reg.get("machine_name") else []
    if reg.get("enabled") is True:
        fields.append("enabled")
    elif reg.get("enabled") is False:
        fields.append("disabled")
    label = {
        "expired": "registration expired",
        "name_mismatch": "machine name mismatch",
        "runtime_mismatch": "registration ownership mismatch",
        "generation_mismatch": "registration generation mismatch",
        "conflict": "conflicting binding records",
        "inaccessible": "Project storage inaccessible",
        "registration_only": "shared registration only",
        "registry_only": "local binding records incomplete",
        "inventory_only": "local inventory only",
        "disabled": "binding inactive",
        "unregistered": "not enrolled",
    }.get(status, status)
    if status != "disabled" or not expired:
        fields.append(label)
    if expired and status != "expired":
        fields.append("registration expired")
    fields.append("write eligible" if conv["write_eligible"] else "writes unavailable")

    lines = [f"Project: {_sanitize(project)} ({' · '.join(fields)})"]
    scope = {**presentation, "machine_runtime_root": result["machine_runtime_root"]}
    mismatch = result.get("name_mismatch")
    if isinstance(mismatch, Mapping):
        lines.append(f"Blocked: {_sanitize(mismatch.get('message'))}")
        lines.extend(name_mismatch_repair_lines(mismatch, indent="  "))
    elif conv["write_eligible"]:
        lines.append(f"Next: {format_runtime_action(('ps', '-p', project), scope)}")
    elif status == "expired":
        # The producer reports expired only after verifying ownership and generation.
        lines.append("  Renew this binding before scheduling new work.")
        lines.append(f"Next: {format_runtime_action(('up', project, '--yes'), scope)}")
    elif status in {"runtime_mismatch", "generation_mismatch", "registration_only"}:
        lines.append("  Verify the registration owner and generation before changing this binding.")
    elif status == "conflict":
        lines.append("  Compare the binding records and resolve the conflict before making changes.")
    inspect = format_runtime_action(("project", "binding", project, "--json"), scope)
    lines.append(f"Next: {inspect}")
    return "\n".join(lines)


CONTRACTS = {
    OutputKind.RESOLVE: OutputContract(_validate_resolve, _render_resolve),
    OutputKind.TASK_ATTEMPTS: OutputContract(_validate_task_attempts, _render_task_attempts),
    OutputKind.TASK_ATTEMPT_SHOW: OutputContract(_validate_task_attempt_show, _render_task_attempt_show),
    OutputKind.TASK_LOG_READ: OutputContract(_validate_task_log_read, _render_task_log_read),
    OutputKind.AGENT_RESERVATIONS: OutputContract(_validate_agent_reservations, _render_agent_reservations),
    OutputKind.READY_INSPECT: OutputContract(_validate_ready_inspect, _render_ready_inspect),
    OutputKind.PROJECT_BINDING: OutputContract(_validate_project_binding, _render_project_binding),
}

__all__ = ["CONTRACTS"]
