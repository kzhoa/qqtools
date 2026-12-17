"""Pure Task-family output contracts."""

from __future__ import annotations

import shlex
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

from ...progress_format import format_progress_compact, format_progress_details, select_progress_observation
from ...progress_selection import selected_progress_observation
from .components import format_progress_bar, spinner_glyph, status_led, status_marker_glyph
from .core import OutputContract, OutputKind
from .porcelain import format_ownership_label
from .primitives import (
    _EM_DASH,
    _details,
    _display_width,
    _format_bounded_list,
    _format_duration,
    _mapping,
    _operation,
    _parse_iso_timestamp,
    _present,
    _required,
    _required_bool,
    _required_mapping,
    _required_sequence,
    _sanitize,
    _section,
    _sequence,
    _table,
    _truncate_text,
    _value,
    format_continuation,
    format_next,
    is_ascii_mode,
    task_action,
)
from .readiness import candidate_readiness_fields, task_confirmation_fields, task_readiness_fields
from .style import (
    CYAN,
    style_continuation,
    style_dim,
    style_key_value_line,
    style_lines,
    style_padded_state,
    style_state,
    style_text,
)
from .task_list import _prelaunch_summary
from .task_list import render_task_list as _render_selected_task_list
from .task_list import render_task_page as _render_selected_task_page


def _sanitize_optional(value: object) -> object:
    if not _present(value):
        return value
    if isinstance(value, str):
        return _sanitize(value, empty=_EM_DASH)
    return value


def _attempt_elapsed_seconds(attempt: Mapping[str, Any], *, now: datetime | None = None) -> float | None:
    timestamps = attempt.get("timestamps")
    if not isinstance(timestamps, Mapping):
        timestamps = {}
    lease = attempt.get("lease")
    if not isinstance(lease, Mapping):
        lease = {}
    start: datetime | None = None
    for candidate in (
        timestamps.get("running_at"),
        timestamps.get("process_created_at"),
        timestamps.get("launch_authorized_at"),
        lease.get("claimed_at"),
    ):
        start = _parse_iso_timestamp(candidate)
        if start is not None:
            break
    if start is None:
        return None
    end = _parse_iso_timestamp(timestamps.get("finished_at"))
    if end is None:
        if attempt.get("phase") not in {"claimed", "starting", "running", "orphaned"}:
            return None
        end = now if now is not None else datetime.now(timezone.utc)
    delta = (end - start).total_seconds()
    return delta if delta >= 0 else None


def _format_placement_display(placement: object, *, detailed: bool = False) -> str | None:
    if not isinstance(placement, Mapping):
        return None
    mode = placement.get("mode")
    if mode == "group":
        return "group-pool" if detailed else "group"
    if mode == "machines":
        machines = placement.get("machines")
        if isinstance(machines, Sequence) and not isinstance(machines, (str, bytes, bytearray)) and machines:
            return ",".join(_sanitize(item) for item in machines)
    return None


def _task_rows(tasks: Sequence[Mapping[str, Any]]) -> list[tuple[Any, ...]]:
    include_rank = any(item.get("queue_rank") is not None for item in tasks)
    include_paused = any(bool(item.get("paused")) for item in tasks)
    include_machine = any(item.get("claim_machine") not in {None, ""} for item in tasks)
    include_dependency = any(
        item.get("dependency_state") not in {None, "", "ready"} or item.get("depends_on_task_ids") for item in tasks
    )
    include_reason = any(item.get("reason") not in {None, ""} for item in tasks)
    rows: list[tuple[Any, ...]] = []
    for item in tasks:
        row: list[Any] = [
            item.get("task_id"),
            item.get("name"),
            item.get("phase"),
            item.get("gpus"),
            item.get("group"),
            _format_placement_display(item.get("placement")),
        ]
        if include_rank:
            row.append(item.get("queue_rank"))
        if include_paused:
            row.append("yes" if item.get("paused") else "no")
        if include_machine:
            row.append(item.get("claim_machine"))
        if include_dependency:
            dependency_state = _sanitize(item.get("dependency_state"), empty=_EM_DASH)
            dependencies = item.get("depends_on_task_ids") or []
            row.append(
                dependency_state
                if not dependencies
                else f"{dependency_state}: {_format_bounded_list(dependencies, limit=5)}"
            )
        if include_reason:
            row.append(item.get("reason"))
        rows.append(tuple(row))
    return rows


def _render_task_table(
    tasks: Sequence[Mapping[str, Any]], *, color: bool = False, terminal_width: int | None = None
) -> str:
    include_rank = any(item.get("queue_rank") is not None for item in tasks)
    include_paused = any(bool(item.get("paused")) for item in tasks)
    include_machine = any(item.get("claim_machine") not in {None, ""} for item in tasks)
    include_dependency = any(
        item.get("dependency_state") not in {None, "", "ready"} or item.get("depends_on_task_ids") for item in tasks
    )
    include_reason = any(item.get("reason") not in {None, ""} for item in tasks)
    headers = ["Task ID", "Name", "State", "GPUs", "Group", "Placement"]
    if include_rank:
        headers.append("Rank")
    if include_paused:
        headers.append("Paused")
    if include_machine:
        headers.append("Machine")
    if include_dependency:
        headers.append("Dependency")
    if include_reason:
        headers.append("Reason")
    cell_styler = (
        (lambda col, raw, padded: style_padded_state(raw, _display_width(padded), color=True) if col == 2 else padded)
        if color
        else None
    )
    divider_styler = (lambda line: style_dim(line, color=True)) if color else None
    return _table(
        headers,
        _task_rows(tasks),
        column_limits=(None, 36, None, None, 24),
        card_width=terminal_width,
        empty_message="No Tasks.",
        value_formatter=lambda value: _sanitize(value, empty=_EM_DASH),
        cell_styler=cell_styler,
        divider_styler=divider_styler,
    )


def _render_task_list(result: Any, presentation: Mapping[str, object]) -> str:
    if isinstance(presentation.get("fields"), tuple):
        return _render_selected_task_list(result, presentation)
    return _render_task_table(
        result, color=bool(presentation.get("color", False)), terminal_width=presentation.get("terminal_width")
    )


def _render_task_page(result: Mapping[str, Any], presentation: Mapping[str, object]) -> str:
    if isinstance(presentation.get("fields"), tuple):
        return _render_selected_task_page(result, presentation)
    color = bool(presentation.get("color", False))
    width = int(presentation.get("terminal_width") or 120)
    if not result["items"] and result.get("next_cursor") is not None:
        rendered = "No matches in this page; more candidates remain."
    else:
        rendered = _render_task_table(result["items"], color=color, terminal_width=presentation.get("terminal_width"))
    stop_reason = result["stop_reason"]
    lines = [rendered]
    if result.get("next_cursor") is not None or stop_reason not in {"exhausted", "complete", "completed"}:
        lines.append(style_key_value_line(f"Stop reason: {_sanitize(stop_reason)}", color=color))
    elif not result["items"]:
        lines.append("End of results.")
    command = presentation.get("continuation_command")
    if command is not None:
        lines.append(style_continuation(format_continuation(command, width=width), color=color))
    return "\n".join(lines)


def _task_progress(result: Mapping[str, Any]) -> tuple[Mapping[str, Any] | None, int | None]:
    """Resolve the whole progress candidate shared by one-shot and watch output."""
    progress = result.get("progress")
    progress_extended = result.get("progress_extended")
    progress_scoped = result.get("progress_scoped")
    if "selected_progress_protocol_version" in result:
        selected_protocol = result.get("selected_progress_protocol_version")
        if type(selected_protocol) is not int or selected_protocol not in {1, 2, 3}:
            selected_protocol = None
        selected_attempt = result.get("selected_attempt")
        if not isinstance(selected_attempt, Mapping):
            task = result.get("task")
            selected_attempt = task.get("attempt_control", {}) if isinstance(task, Mapping) else {}
        attempt_id = selected_attempt.get("attempt_id", selected_attempt.get("current_attempt_id"))
        if not isinstance(attempt_id, str):
            attempt_id = None
        attempt_number = selected_attempt.get("attempt_number", selected_attempt.get("current_attempt_number"))
        if type(attempt_number) is not int:
            attempt_number = None
        return (
            selected_progress_observation(
                progress if isinstance(progress, Mapping) else None,
                progress_extended if isinstance(progress_extended, Mapping) else None,
                progress_scoped if isinstance(progress_scoped, Mapping) else None,
                selected_protocol,
                attempt_id=attempt_id,
                attempt_number=attempt_number,
            ),
            selected_protocol,
        )
    selected_version = result.get("selected_progress_version")
    if "selected_progress_version" not in result:
        selected_version = 1 if isinstance(progress, Mapping) and progress.get("status") == "available" else None
    if type(selected_version) is not int:
        selected_version = None
    return (
        select_progress_observation(
            progress if isinstance(progress, Mapping) else None,
            progress_extended if isinstance(progress_extended, Mapping) else None,
            selected_version,
        ),
        selected_version,
    )


resolve_task_progress = _task_progress


def _human_progress_fields(fields: tuple[tuple[str, object], ...]) -> tuple[tuple[str, object], ...]:
    return tuple(
        (label, f"{value:.4g}" if label.startswith("Metric ") and type(value) is float else value)
        for label, value in fields
    )


def _resolve_progress_eta_seconds(
    progress_observation: Mapping[str, Any] | None,
    presentation: Mapping[str, object],
) -> float | None:
    raw_eta = presentation.get("eta_seconds")
    if isinstance(raw_eta, (int, float)) and not isinstance(raw_eta, bool):
        return float(raw_eta)
    if isinstance(progress_observation, Mapping):
        obs_eta = progress_observation.get("eta_seconds")
        if isinstance(obs_eta, (int, float)) and not isinstance(obs_eta, bool):
            return float(obs_eta)
    return None


def _detailed_progress_fields(
    progress_observation: Mapping[str, Any] | None,
    *,
    progress_version: int | None,
    eta_seconds: float | None,
) -> tuple[tuple[str, object], ...]:
    fields = _human_progress_fields(
        format_progress_details(
            progress_observation,
            progress_version=progress_version,
            include_metrics=True,
            eta_seconds=eta_seconds,
        )
    )
    if isinstance(progress_observation, Mapping) and progress_observation.get("status") == "available":
        source = progress_observation.get("source")
        source_label = source if isinstance(source, str) and source in {"sdk", "log"} else "sdk"
        fields = fields + (("Progress source", source_label),)
    return fields


def _progress_diagnostics(result: Mapping[str, Any]) -> tuple[tuple[str, object], ...]:
    """Return frozen policy and bounded per-channel reasons for details output."""
    fields: list[tuple[str, object]] = []
    policy = result.get("reporting_policy")
    if isinstance(policy, Mapping):
        fields.extend(
            (
                ("Reporting policy", policy.get("state")),
                ("Reporting policy reason", policy.get("reason")),
            )
        )
    for label, key in (("v1", "progress"), ("v2", "progress_extended"), ("v3", "progress_scoped")):
        observation = result.get(key)
        if not isinstance(observation, Mapping) or observation.get("status") == "available":
            continue
        reason = observation.get("reason")
        if reason is not None:
            fields.append((f"Progress {label} reason", reason))
    return tuple(fields)


def _format_structured_bar_field(
    counter: Mapping[str, Any] | None,
    *,
    is_scoped: bool,
    stage: str | None = None,
    label: str | None = None,
    color: bool,
    ascii_mode: bool,
) -> str | None:
    if not isinstance(counter, Mapping):
        return None
    current = counter.get("current")
    total = counter.get("total")
    if (
        not isinstance(current, (int, float))
        or isinstance(current, bool)
        or not isinstance(total, (int, float))
        or isinstance(total, bool)
        or current < 0
        or total <= 0
    ):
        return None
    percent = 100.0 * float(current) / float(total)
    if is_scoped and type(current) is int and type(total) is int:
        rounded = (100 * current + total // 2) // total
        pct_text = "100%" if current == total else "<100%" if rounded >= 100 else f"{rounded}%"
    else:
        pct_text = f"{percent:.1f}%"
    bar = format_progress_bar(percent, color=color, ascii_mode=ascii_mode, pct_text=pct_text)
    current_str = f"{current:,}" if type(current) is int else f"{current:g}"
    total_str = f"{total:,}" if type(total) is int else f"{total:g}"
    count_str = f"{current_str}/{total_str}"
    unit = _sanitize(counter.get("unit"), empty="")
    if unit:
        count_str = f"{count_str} {unit}"
    if label and not stage:
        return f"{label}: {bar}  {count_str}"
    parts: list[str] = []
    if label:
        parts.append(f"{label}:")
    if stage:
        parts.append(style_text(stage, CYAN, color=color))
    parts.append(bar)
    parts.append(count_str)
    return "  ".join(parts)


def _extract_progress_counters(
    progress_observation: Mapping[str, Any] | None,
    *,
    progress_version: int | None,
) -> tuple[bool, Mapping[str, Any] | None, Mapping[str, Any] | None]:
    if not isinstance(progress_observation, Mapping) or progress_observation.get("status") != "available":
        return False, None, None
    payload = progress_observation.get("progress")
    if not isinstance(payload, Mapping):
        return False, None, None
    is_scoped = progress_version == 3 or isinstance(payload.get("activity"), Mapping)
    activity = payload.get("activity") if is_scoped else payload
    overall = payload.get("overall") if is_scoped else None
    return (
        is_scoped,
        activity if isinstance(activity, Mapping) else None,
        overall if isinstance(overall, Mapping) else None,
    )


def _task_resource_field(spec: Mapping[str, Any]) -> tuple[str, str]:
    if spec.get("lane") == "cpu":
        return "requested_cpus", "CPU"
    return "requested_gpus", "GPU"


def _format_task_state_display(projection: object, *, color: bool, ascii_mode: bool) -> object:
    if color and isinstance(projection, str) and projection in {"running", "succeeded", "completed"}:
        marker = status_marker_glyph(projection, ascii_mode=ascii_mode)
        return f"{marker} {projection}" if marker else projection
    return projection


def _render_task_show(result: Mapping[str, Any], presentation: Mapping[str, object]) -> str:
    task = result.get("task", result)
    spec = task.get("spec", {})
    resource_key, resource_unit = _task_resource_field(spec)
    ranked_placement = task.get("placement") if isinstance(task.get("placement"), Mapping) else None
    ranked_scheduling = task.get("scheduling") if isinstance(task.get("scheduling"), Mapping) else None
    placement_compact = _format_placement_display(ranked_placement, detailed=False)
    placement_detailed = _format_placement_display(ranked_placement, detailed=True)
    is_paused = bool(ranked_scheduling.get("paused")) if ranked_scheduling is not None else False
    state = task.get("state", {})
    control = task.get("control", {})
    attempts = result.get("attempts", ())
    submission = result.get("submission", {})
    color = bool(presentation.get("color", False))
    execution_machines = [
        f"#{attempt.get('attempt', {}).get('attempt_number')}:{_sanitize(attempt.get('attempt', {}).get('machine_name'))}"
        for attempt in attempts
    ]
    command = spec.get("command")
    if isinstance(command, Sequence) and not isinstance(command, (str, bytes)):
        command = shlex.join(str(item) for item in command)
    command_text = _sanitize(command) if _present(command) else ""
    attempt_records = [
        item.get("attempt", {})
        for item in attempts
        if isinstance(item, Mapping) and isinstance(item.get("attempt"), Mapping)
    ]
    current_attempt_id = task.get("attempt_control", {}).get("current_attempt_id")
    current_attempt = next(
        (attempt for attempt in attempt_records if attempt.get("attempt_id") == current_attempt_id),
        None,
    )
    if current_attempt is None:
        current_attempt = max(
            attempt_records,
            key=lambda attempt: attempt.get("attempt_number") if type(attempt.get("attempt_number")) is int else -1,
            default={},
        )
    obs_now = _parse_iso_timestamp(presentation.get("observation_time") or result.get("observation_time"))
    elapsed_seconds = _attempt_elapsed_seconds(current_attempt, now=obs_now) if current_attempt else None
    elapsed_text = _format_duration(elapsed_seconds) if elapsed_seconds is not None else None
    deps = task.get("depends_on_task_ids")
    deps_text = (
        _format_bounded_list(deps, limit=10)
        if isinstance(deps, Sequence) and not isinstance(deps, (str, bytes, bytearray)) and deps
        else None
    )
    raw_env_keys = submission.get("env_keys") if isinstance(submission, Mapping) else None
    has_env_keys = (
        isinstance(raw_env_keys, Sequence)
        and not isinstance(raw_env_keys, (str, bytes, bytearray))
        and bool(raw_env_keys)
    )
    env_keys_compact = _format_bounded_list(raw_env_keys, limit=8) if has_env_keys else None
    env_keys_full = _format_bounded_list(raw_env_keys, limit=len(raw_env_keys)) if has_env_keys else None
    terminal = state.get("projection") in {"succeeded", "failed", "cancelled"}
    progress_observation, progress_version = _task_progress(result)
    ascii_mode = is_ascii_mode(presentation)
    use_bar = color or not ascii_mode
    is_scoped, activity_counter, overall_counter = _extract_progress_counters(
        progress_observation,
        progress_version=progress_version,
    )
    raw_queue_pos = result.get("ranked_queue_position")
    if type(raw_queue_pos) is int:
        queue_pos_text: str | None = f"#{raw_queue_pos}"
    elif raw_queue_pos == "unknown" or (ranked_placement is not None and state.get("projection") == "queued"):
        queue_pos_text = "unknown"
    else:
        queue_pos_text = None
    if not presentation.get("details"):
        task_id = _sanitize(task.get("task_id"))
        name = _sanitize_optional(task.get("name"))
        header_title = f"{task_id} ({name})" if name else task_id
        progress = dict(format_progress_compact(progress_observation, progress_version=progress_version))
        updated = progress.get("Progress reported")
        advanced = progress.get("Progress advanced")
        phase = state.get("projection")
        stage_text = _sanitize(activity_counter.get("stage"), empty="") if activity_counter is not None else ""
        progress_bar = (
            _format_structured_bar_field(
                activity_counter,
                is_scoped=is_scoped,
                stage=stage_text or None,
                color=color,
                ascii_mode=ascii_mode,
            )
            if use_bar
            else None
        )
        progress_value = (
            progress_bar
            if progress_bar is not None
            else " · ".join(str(progress[k]) for k in ("Stage", "Progress") if progress.get(k))
        )
        overall_label = _sanitize(overall_counter.get("label"), empty="") if overall_counter is not None else ""
        overall_bar = (
            _format_structured_bar_field(
                overall_counter,
                is_scoped=True,
                label=overall_label or None,
                color=color,
                ascii_mode=ascii_mode,
            )
            if use_bar
            else None
        )
        overall_value = (
            overall_bar
            if overall_bar is not None
            else (progress.get("Overall") if progress.get("Overall") != "not provided" else None)
        )
        projection_display = _format_task_state_display(
            _sanitize_optional(state.get("projection")),
            color=color,
            ascii_mode=ascii_mode,
        )
        ownership = result.get("ownership_observation")
        ownership_text = format_ownership_label(ownership) if isinstance(ownership, Mapping) else None
        compact_lines = [
            ("Task", header_title),
            ("State", projection_display),
            ("Ownership", ownership_text),
            ("Reason", _sanitize_optional(state.get("reason"))),
            ("Resources", f"{spec[resource_key]} {resource_unit}"),
            ("Machine", _sanitize_optional(current_attempt.get("machine_name") or placement_compact)),
            ("Queue position", queue_pos_text),
            ("Paused", "yes" if is_paused else None),
            ("Elapsed", elapsed_text),
            ("Dependencies", deps_text),
            ("Group", task.get("group_name")),
            ("Env keys", env_keys_compact),
            ("Progress", progress_value),
            ("Overall", overall_value),
            ("Message", _truncate_text(_sanitize(progress["Message"]), 68)[0] if progress.get("Message") else None),
            ("Updated", updated),
            ("Advanced", advanced if advanced != updated else None),
        ]
        rendered = _details(tuple(compact_lines))
        if isinstance(ownership, Mapping) and isinstance(ownership.get("attempt_id"), str):
            actions = [
                task_action("cancel", task_id, "--supersede-attempt", ownership["attempt_id"]),
                task_action("show", task_id, "--details"),
            ]
        elif phase == "failed":
            actions = [task_action("why", task_id), task_action("retry", task_id)]
        elif phase == "cancelled":
            actions = [task_action("logs", task_id, "--tail", "50"), ("clone", task_id)]
        else:
            if phase in {"queued", "blocked"}:
                first = task_action("why", task_id)
            elif phase == "succeeded":
                first = task_action("logs", task_id, "--tail", "50")
            elif phase in {"running", "starting", "claimed"}:
                first = task_action("logs", task_id, "-f")
            else:
                first = task_action("why", task_id)
            actions = [first, task_action("show", task_id, "--details")]
        hint = format_next(
            actions,
            current=task_action("show", task_id),
            presentation=presentation,
            project=presentation.get("project_root"),
        )
        rendered = f"{rendered}\n\n{hint}"
        return style_lines(rendered, color=color)
    eta_seconds = _resolve_progress_eta_seconds(progress_observation, presentation)
    progress_fields = _detailed_progress_fields(
        progress_observation,
        progress_version=progress_version,
        eta_seconds=eta_seconds,
    )
    progress_bar = (
        _format_structured_bar_field(
            activity_counter,
            is_scoped=is_scoped,
            color=color,
            ascii_mode=ascii_mode,
        )
        if use_bar
        else None
    )
    overall_label = _sanitize(overall_counter.get("label"), empty="") if overall_counter is not None else ""
    overall_bar = (
        _format_structured_bar_field(
            overall_counter,
            is_scoped=True,
            label=overall_label or None,
            color=color,
            ascii_mode=ascii_mode,
        )
        if use_bar
        else None
    )
    if progress_bar is not None or overall_bar is not None:
        progress_fields = tuple(
            (
                label,
                progress_bar
                if label == "Progress" and progress_bar is not None
                else overall_bar
                if label == "Overall" and overall_bar is not None
                else val,
            )
            for label, val in progress_fields
        )
    diagnostics = _progress_diagnostics(result)
    sections = [
        _section(
            "Task",
            (
                ("Task ID", _sanitize_optional(task.get("task_id"))),
                ("Name", _sanitize_optional(task.get("name"))),
                (
                    "State",
                    _format_task_state_display(
                        _sanitize_optional(state.get("projection")),
                        color=color,
                        ascii_mode=ascii_mode,
                    ),
                ),
                ("Reason", _sanitize_optional(state.get("reason"))),
                ("Group", _sanitize_optional(task.get("group_name"))),
            ),
        ),
        _section(
            "Execution",
            (
                ("Original submitting machine", _sanitize_optional(submission.get("original_submitting_machine"))),
                ("Placement", placement_detailed),
                ("Queue position", queue_pos_text),
                ("Paused", "yes" if is_paused else "no"),
                ("Gather", _sanitize_optional(str((ranked_scheduling or {}).get("gather"))))
                if ranked_scheduling is not None and ranked_scheduling.get("gather") is not None
                else (None, None),
                ("Current Attempt", current_attempt.get("attempt_number") if current_attempt else None),
                ("Attempt phase", _sanitize_optional(current_attempt.get("phase")) if current_attempt else None),
                (
                    "Ownership",
                    f"unsupervised on {_sanitize(result['ownership_observation'].get('machine_name'))} ({_sanitize(result['ownership_observation'].get('status'))})"
                    if isinstance(result.get("ownership_observation"), Mapping)
                    else None,
                ),
                ("Elapsed", elapsed_text),
                ("Execution machines", execution_machines if terminal else None),
                ("Control", _sanitize_optional(control.get("cancellation_operation_id"))),
                ("Attempts", len(attempts)),
                ("Exit code", current_attempt.get("exit_code") if terminal else None),
            ),
        ),
        _section(
            "Configuration",
            (
                (f"{resource_unit}s", spec[resource_key]),
                ("Env keys", env_keys_full),
                ("Dependencies", deps_text),
                ("Dependency gate", result.get("dependency_gate")),
            ),
        ),
        _section("Progress", progress_fields),
        _section("Progress diagnostics", diagnostics),
        f"Command\n  {command_text}" if command_text else "",
    ]
    scheduling = result.get("scheduling_readiness")
    if isinstance(scheduling, Mapping):
        sections.insert(
            1, _section("Scheduling", (*task_readiness_fields(scheduling), *task_confirmation_fields(scheduling)))
        )
        if presentation.get("details"):
            sections[2:2] = [
                _section("Candidate Machine", candidate_readiness_fields(candidate))
                for candidate in scheduling.get("candidates", ())
            ]
    for reservation in result.get("prelaunch", ()):
        age = reservation.get("age_seconds")
        sections.insert(
            2,
            _section(
                "Pre-launch reservation",
                (
                    ("Capacity", _prelaunch_summary(reservation)),
                    ("Reservation ID", _sanitize_optional(reservation.get("reservation_id"))),
                    ("Attempt ID", _sanitize_optional(reservation.get("attempt_id"))),
                    ("Attempt phase", _sanitize_optional(reservation.get("attempt_phase"))),
                    ("Owning machine", _sanitize_optional(reservation.get("machine_name"))),
                    ("Owning MachineRuntime", _sanitize_optional(reservation.get("runtime_id"))),
                    ("Claim age", f"{age:.0f}s" if type(age) in {int, float} else None),
                    ("Safe reconciliation time", _sanitize_optional(reservation.get("safe_at"))),
                    ("Launch evidence", reservation.get("launch_evidence")),
                    ("Project outcome", _sanitize_optional(reservation.get("project_outcome"))),
                    ("Machine outcome", _sanitize_optional(reservation.get("machine_outcome"))),
                ),
            ),
        )
    task_id = str(task.get("task_id") or "")
    proj_root = presentation.get("project_root")
    attempt_num = current_attempt.get("attempt_number") if isinstance(current_attempt, Mapping) else None
    operand = ("--", task_id) if task_id.startswith("-") else (task_id,)
    actions = [("admin", "attempts", *operand)]
    if type(attempt_num) is int and attempt_num >= 1:
        actions.append(("admin", "attempts", *operand, str(attempt_num)))
    sections.append(
        format_next(
            actions, current=task_action("show", task_id, "--details"), presentation=presentation, project=proj_root
        )
    )
    rendered = "\n\n".join(section for section in sections if section)
    return style_lines(rendered, color=color)


def _render_task_watch(result: Mapping[str, Any], presentation: Mapping[str, object]) -> str:
    """Render one compact current Task frame without performing reads."""
    color = bool(presentation.get("color", False))
    attempt = result.get("selected_attempt")
    attempt_values = (
        (
            ("Attempt ID", _sanitize_optional(attempt.get("attempt_id"))),
            ("Attempt number", attempt.get("attempt_number")),
            ("Attempt phase", _sanitize_optional(attempt.get("phase"))),
            ("Machine", _sanitize_optional(attempt.get("machine_name"))),
        )
        if isinstance(attempt, Mapping)
        else (("Attempt", "none"),)
    )
    observation = _sanitize_optional(result.get("observation_state"))
    observation_reason = _sanitize_optional(result.get("observation_reason"))
    if presentation.get("details") and observation_reason is not None:
        observation = f"{observation} ({observation_reason})"
    elif observation_reason == "concurrent_transition":
        observation = "Waiting for the current attempt"
    elif observation == "no_report":
        observation = "No progress report yet"
    elif observation == "unavailable":
        observation = "Current progress is unavailable"
    elif not presentation.get("details"):
        observation = None
    elapsed_value = presentation.get("elapsed_seconds")
    elapsed_text = (
        _format_duration(elapsed_value)
        if isinstance(elapsed_value, (int, float)) and not isinstance(elapsed_value, bool)
        else None
    )
    progress_observation, progress_version = _task_progress(result)
    eta_seconds = _resolve_progress_eta_seconds(progress_observation, presentation)
    if presentation.get("details"):
        progress_fields = _detailed_progress_fields(
            progress_observation,
            progress_version=progress_version,
            eta_seconds=eta_seconds,
        )
    else:
        progress_fields = format_progress_compact(
            progress_observation,
            progress_version=progress_version,
            eta_seconds=eta_seconds,
        )
    diagnostics = _progress_diagnostics(result) if presentation.get("details") else ()
    project_line = presentation.get("project_line")
    project_value = None
    if isinstance(project_line, str):
        project_value = _sanitize(project_line.removeprefix("Project: "), empty=_EM_DASH)
    scheduling = result.get("scheduling_readiness")
    scheduling_fields = (
        (*task_readiness_fields(scheduling), *task_confirmation_fields(scheduling))
        if isinstance(scheduling, Mapping)
        else ()
    )
    candidate_fields = (
        [candidate_readiness_fields(candidate) for candidate in scheduling.get("candidates", ())]
        if presentation.get("details") and isinstance(scheduling, Mapping)
        else []
    )
    phase_value = _sanitize_optional(result.get("phase"))
    spinner_step = presentation.get("spinner_step")
    watch_ascii = is_ascii_mode(presentation)
    if (
        phase_value == "running"
        and bool(presentation.get("spinner_enabled"))
        and isinstance(spinner_step, int)
        and not isinstance(spinner_step, bool)
    ):
        state_display: object = f"{spinner_glyph(spinner_step, ascii_mode=watch_ascii)} running"
    elif (
        isinstance(phase_value, str)
        and phase_value in {"succeeded", "completed"}
        and bool(presentation.get("spinner_enabled"))
    ):
        marker = status_marker_glyph(phase_value, ascii_mode=watch_ascii)
        state_display = f"{marker} {phase_value}" if marker else phase_value
    else:
        state_display = phase_value
    rendered = _details(
        (
            ("Project", project_value),
            ("Task ID", _sanitize_optional(result.get("task_id"))),
            ("Name", _sanitize_optional(result.get("name"))),
            ("State", state_display),
            ("Reason", _sanitize_optional(result.get("reason"))),
            ("Elapsed", elapsed_text),
        ),
        scheduling_fields,
        attempt_values,
        (("Observation", observation),),
        progress_fields,
        diagnostics,
        *candidate_fields,
    )
    return style_lines(rendered, color=color)


def _render_prelaunch_recovery(result: Mapping[str, Any], _presentation: Mapping[str, object]) -> str:
    return _operation(
        result["action"],
        result["outcome"].replace("_", " "),
        (
            ("Task ID", result["task_id"]),
            ("Attempt ID", result.get("attempt_id")),
            ("Reservation ID", result.get("reservation_id")),
            ("GPUs", result.get("gpu_ids")),
            ("Project outcome", result["project_outcome"]),
            ("Machine outcome", result["machine_outcome"]),
            ("Reason", result["reason"]),
            ("Safe reconciliation time", result.get("safe_at")),
        ),
    )


def _render_dependencies(result: Mapping[str, Any], _presentation: Mapping[str, object]) -> str:
    return _details(tuple((str(label).replace("_", " ").capitalize(), value) for label, value in result.items()))


def _render_task_wait(result: Mapping[str, Any], presentation: Mapping[str, object]) -> str:
    color = bool(presentation.get("color", False))
    ascii_mode = is_ascii_mode(presentation)
    outcome = result.get("outcome")
    outcome_text = _sanitize(outcome)
    table = _table(
        ("Task ID", "Outcome", "Reason", "Exit code"),
        [(result.get("task_id"), outcome, result.get("reason"), result.get("task_exit_code"))],
        value_formatter=_sanitize,
    )
    if color:
        marker = (
            status_led(outcome_text, color=True, ascii_mode=ascii_mode)
            if outcome_text in {"succeeded", "completed"}
            else ""
        )
        header = f"Wait: 1 {marker}{style_state(outcome_text, color=True)}"
    else:
        header = f"Wait: 1 {outcome}"
    lines = [header, table]
    if outcome in {"timeout", "timed_out"}:
        lines.append("No mutation made.")
    if result.get("error"):
        lines.append(_details((("Error", result["error"]),)))
    return "\n\n".join(lines)


def _validate_task_wait(result: Any) -> None:
    value = _mapping(result, "task-wait payload")
    for key in (
        "schema_version",
        "task_id",
        "project",
        "selected_attempt_number",
        "selected_attempt_id",
        "outcome",
        "reason",
        "task_exit_code",
        "error",
    ):
        _required(value, key, "task-wait payload")


def _validate_task_items(items: Sequence[Any], label: str) -> None:
    for index, item in enumerate(items):
        task = _mapping(item, f"{label}[{index}]")
        for key in (
            "task_id",
            "name",
            "phase",
            "reason",
            "gpus",
            "group",
            "placement",
            "queue_rank",
            "paused",
            "current_attempt_id",
            "claim_machine",
        ):
            _required(task, key, f"{label}[{index}]")
        placement = _required_mapping(task, "placement", f"{label}[{index}]")
        if placement.get("mode") not in {"group", "machines"}:
            raise ValueError(f"{label}[{index}].placement.mode must be 'group' or 'machines'")
        _required_sequence(placement, "machines", f"{label}[{index}].placement")
        if task["queue_rank"] is not None and type(task["queue_rank"]) is not int:
            raise TypeError(f"{label}[{index}].queue_rank must be an integer or null")
        _required_bool(task, "paused", f"{label}[{index}]")
        if "depends_on_task_ids" in task or "dependency_state" in task:
            _required(task, "dependency_state", f"{label}[{index}]")
            _required_sequence(task, "depends_on_task_ids", f"{label}[{index}]")


def _validate_task_list(result: Any) -> None:
    _validate_task_items(_sequence(result, "task-list payload"), "task-list payload")


def _validate_task_page(result: Any) -> None:
    page = _mapping(result, "task-page payload")
    items = _required_sequence(page, "items", "task-page payload")
    _validate_task_items(items, "task-page payload.items")
    stop_reason = _required(page, "stop_reason", "task-page payload")
    if not isinstance(stop_reason, str):
        raise TypeError("task-page payload.stop_reason must be a string")
    cursor = _required(page, "next_cursor", "task-page payload")
    if cursor is not None and not isinstance(cursor, str):
        raise TypeError("task-page payload.next_cursor must be a string or null")


def _validate_task_show(result: Any) -> None:
    value = _mapping(result, "task-show payload")
    task = _required_mapping(value, "task", "task-show payload")
    for key in ("task_id", "name", "group_name", "depends_on_task_ids"):
        _required(task, key, "task-show payload.task")
    spec = _required_mapping(task, "spec", "task-show payload.task")
    resource_key, _ = _task_resource_field(spec)
    for key in ("command", resource_key):
        _required(spec, key, "task-show payload.task.spec")
    state = _required_mapping(task, "state", "task-show payload.task")
    for key in ("projection", "reason"):
        _required(state, key, "task-show payload.task.state")
    placement = _required_mapping(task, "placement", "task-show payload.task")
    if placement.get("mode") not in {"group", "machines"}:
        raise ValueError("task-show payload.task.placement.mode must be 'group' or 'machines'")
    _required_sequence(placement, "machines", "task-show payload.task.placement")
    raw_scheduling = _required(task, "scheduling", "task-show payload.task")
    if raw_scheduling is not None:
        sched = _mapping(raw_scheduling, "task-show payload.task.scheduling")
        if type(_required(sched, "queue_rank", "task-show payload.task.scheduling")) is not int:
            raise TypeError("task-show payload.task.scheduling.queue_rank must be an integer")
        _required_bool(sched, "paused", "task-show payload.task.scheduling")
    elif state.get("projection") not in {"succeeded", "failed", "cancelled"}:
        raise ValueError("task-show payload.task.scheduling cannot be null for non-terminal Tasks")
    control = _required_mapping(task, "control", "task-show payload.task")
    _required(control, "cancellation_operation_id", "task-show payload.task.control")
    _required_mapping(value, "dependency_gate", "task-show payload")
    if "scheduling_readiness" in value:
        _mapping(value["scheduling_readiness"], "task-show payload.scheduling_readiness")
    _required_mapping(value, "progress", "task-show payload")
    if "progress_extended" in value:
        _mapping(value["progress_extended"], "task-show payload.progress_extended")
    if "progress_scoped" in value:
        _mapping(value["progress_scoped"], "task-show payload.progress_scoped")
    selected_progress_version = value.get("selected_progress_version")
    if selected_progress_version is not None and (
        type(selected_progress_version) is not int or selected_progress_version not in {1, 2}
    ):
        raise ValueError("task-show payload.selected_progress_version must be 1, 2, or null")
    selected_progress_protocol_version = value.get("selected_progress_protocol_version")
    if selected_progress_protocol_version is not None and (
        type(selected_progress_protocol_version) is not int or selected_progress_protocol_version not in {1, 2, 3}
    ):
        raise ValueError("task-show payload.selected_progress_protocol_version must be 1, 2, 3, or null")
    if "reporting_policy" in value:
        _mapping(value["reporting_policy"], "task-show payload.reporting_policy")
    attempts = _required_sequence(value, "attempts", "task-show payload")
    for index, item in enumerate(attempts):
        attempt = _mapping(item, f"task-show payload.attempts[{index}]")
        attempt_value = _required_mapping(attempt, "attempt", f"task-show payload.attempts[{index}]")
        for key in ("attempt_number", "machine_name"):
            _required(attempt_value, key, f"task-show payload.attempts[{index}].attempt")


def _validate_task_watch(result: Any) -> None:
    """Validate the compact payload consumed by the refreshing Task view."""
    value = _mapping(result, "task-watch payload")
    for key in ("task_id", "name", "phase", "reason", "terminal", "observation_state", "observation_reason"):
        _required(value, key, "task-watch payload")
    _required(value, "revision", "task-watch payload")
    _required_bool(value, "terminal", "task-watch payload")
    _required_mapping(value, "progress", "task-watch payload")
    if "scheduling_readiness" in value:
        _mapping(value["scheduling_readiness"], "task-watch payload.scheduling_readiness")
    if "progress_extended" in value:
        _mapping(value["progress_extended"], "task-watch payload.progress_extended")
    if "progress_scoped" in value:
        _mapping(value["progress_scoped"], "task-watch payload.progress_scoped")
    selected_progress_version = value.get("selected_progress_version")
    if selected_progress_version is not None and (
        type(selected_progress_version) is not int or selected_progress_version not in {1, 2}
    ):
        raise ValueError("task-watch payload.selected_progress_version must be 1, 2, or null")
    selected_progress_protocol_version = value.get("selected_progress_protocol_version")
    if selected_progress_protocol_version is not None and (
        type(selected_progress_protocol_version) is not int or selected_progress_protocol_version not in {1, 2, 3}
    ):
        raise ValueError("task-watch payload.selected_progress_protocol_version must be 1, 2, 3, or null")
    if "reporting_policy" in value:
        _mapping(value["reporting_policy"], "task-watch payload.reporting_policy")
    attempt = _required(value, "selected_attempt", "task-watch payload")
    if attempt is not None:
        attempt_value = _mapping(attempt, "task-watch payload.selected_attempt")
        for key in ("attempt_id", "attempt_number", "phase", "machine_name", "log_path"):
            _required(attempt_value, key, "task-watch payload.selected_attempt")


def _validate_prelaunch_recovery(result: Any) -> None:
    value = _mapping(result, "pre-launch recovery payload")
    for key in ("action", "outcome", "task_id", "reason", "project_outcome", "machine_outcome", "expected_target"):
        if not isinstance(_required(value, key, "pre-launch recovery payload"), str):
            raise TypeError(f"pre-launch recovery payload.{key} must be a string")


def _validate_dependencies(result: Any) -> None:
    value = _mapping(result, "dependencies payload")
    _required(value, "task_id", "dependencies payload")
    _required_sequence(value, "depends_on_task_ids", "dependencies payload")


def _validate_task_queue_control(value: object) -> None:
    if not isinstance(value, Mapping):
        raise ValueError("task queue control payload must be a mapping.")
    for key in ("action", "dry_run", "accepted", "skipped", "failed", "counts"):
        _required(value, key, "task queue control payload")


def _render_task_gather_control(value: Mapping[str, Any], *, color: bool = False) -> str:
    import shlex

    action = value.get("action")
    prefix = "[dry-run] " if value.get("dry_run") else ""
    lines: list[str] = []
    if action == "task_gather":
        for item in value["accepted"]:
            tid = item["task_id"]
            name = item.get("task_name")
            label = f"{tid} ({name})" if name else tid
            gpus = item.get("requested_gpus", "?")
            machine = item.get("machine_name", "?")
            placement_summary = item.get("placement_summary") or "preserved"
            next_cmd = item.get("next_command") or f"qexp queue --worker {shlex.quote(str(machine))}"
            lines.append(f"{prefix}Gathering {gpus} GPUs on {machine} for {label}.")
            lines.append(
                f"Scope: protects GPU capacity in this Project and may block new borrow work on {machine}; "
                "other Projects' primary work may still use GPUs."
            )
            lines.append(f"Placement preserved: {placement_summary} — restored automatically on ungather.")
            lines.append(style_dim(f"Next: {next_cmd}", color=color))
        for item in value["skipped"]:
            tid = item["task_id"]
            name = item.get("task_name")
            label = f"{tid} ({name})" if name else tid
            machine = item.get("machine_name", "?")
            reason = item.get("reason", "already_gathered")
            lines.append(f"{prefix}Unchanged: {label} is already gathered on {machine} ({reason}).")
            if item.get("next_command"):
                lines.append(style_dim(f"Next: {item['next_command']}", color=color))
        for item in value["failed"]:
            tid = item.get("task_id", "?")
            reason = item.get("reason", "failed")
            message = item.get("message", "")
            lines.append(f"{prefix}Rejected {tid} ({reason}): {message}")
    else:
        for item in value["accepted"]:
            tid = item["task_id"]
            name = item.get("task_name")
            label = f"{tid} ({name})" if name else tid
            machine = item.get("machine_name", "?")
            placement_summary = item.get("placement_summary")
            lines.append(f"{prefix}Ungathered {label} from {machine}.")
            if placement_summary:
                lines.append(f"Placement restored: {placement_summary}.")
        for item in value["skipped"]:
            tid = item["task_id"]
            name = item.get("task_name")
            label = f"{tid} ({name})" if name else tid
            reason = item.get("reason", "not_gathered")
            lines.append(f"{prefix}Unchanged: {label} has no active Gather ({reason}).")
        for item in value["failed"]:
            tid = item.get("task_id", "?")
            reason = item.get("reason", "failed")
            message = item.get("message", "")
            lines.append(f"{prefix}Rejected {tid} ({reason}): {message}")
    return "\n".join(lines)


def _render_task_queue_control(
    value: Mapping[str, Any],
    presentation: Mapping[str, object] | None = None,
    *_args: Any,
    **_kwargs: Any,
) -> str:
    color = bool((presentation or {}).get("color", False))
    if value.get("action") in {"task_gather", "task_ungather"}:
        return _render_task_gather_control(value, color=color)
    counts = value["counts"]
    prefix = "[dry-run] " if value.get("dry_run") else ""
    lines = [
        f"{prefix}{value['action']}: accepted={counts['accepted']} skipped={counts['skipped']} failed={counts['failed']}"
    ]
    for item in value["accepted"]:
        lines.append(f"  accepted {item['task_id']}")
    for item in value["skipped"]:
        lines.append(f"  skipped {item['task_id']} ({item.get('reason', 'skipped')})")
    for item in value["failed"]:
        lines.append(f"  failed {item['task_id']} ({item.get('reason', 'failed')}: {item.get('message', '')})")
    return "\n".join(lines)


CONTRACTS = {
    OutputKind.TASK_LIST: OutputContract(_validate_task_list, _render_task_list),
    OutputKind.TASK_PAGE: OutputContract(_validate_task_page, _render_task_page),
    OutputKind.TASK_SHOW: OutputContract(_validate_task_show, _render_task_show),
    OutputKind.TASK_WATCH: OutputContract(_validate_task_watch, _render_task_watch),
    OutputKind.TASK_RECOVER_PRELAUNCH: OutputContract(_validate_prelaunch_recovery, _render_prelaunch_recovery),
    OutputKind.DEPENDENCIES: OutputContract(_validate_dependencies, _render_dependencies),
    OutputKind.TASK_QUEUE_CONTROL: OutputContract(_validate_task_queue_control, _render_task_queue_control),
    OutputKind.TASK_WAIT: OutputContract(_validate_task_wait, _render_task_wait),
}

__all__ = ["CONTRACTS"]
