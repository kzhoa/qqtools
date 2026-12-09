"""Pure Porcelain-family output contracts (`ps`, `why`, guarded bulk mutations, multi-wait)."""

from __future__ import annotations

import shlex
from collections import Counter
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
    _truncate_text,
    format_action,
    format_continuation,
    format_next,
    format_task_chip,
    name_mismatch_repair_lines,
    task_action,
)
from .style import (
    CYAN,
    GREEN,
    style_bold,
    style_dim,
    style_key_value_line,
    style_lines,
    style_padded_state,
    style_state,
    style_text,
)


def _resource_label(lane: object, gpus: object, cpus: object) -> str:
    if lane == "cpu" or (cpus not in {None, 0} and not gpus):
        count = cpus if cpus is not None else 1
        return f"{count} CPU"
    if isinstance(gpus, int):
        return f"{gpus} GPU"
    return _EM_DASH


def _row_elapsed(row: Mapping[str, Any], *, now: datetime | None = None) -> str:
    start = _parse_iso_timestamp(row.get("started_at"))
    if start is None:
        return _EM_DASH
    end = _parse_iso_timestamp(row.get("finished_at"))
    if end is None:
        if row.get("phase") not in {"running", "claimed", "starting", "orphaned"}:
            return _EM_DASH
        end = now if now is not None else datetime.now(timezone.utc)
    delta = (end - start).total_seconds()
    return _format_duration(delta if delta >= 0 else None)


def _gpu_slots_line(slots: Sequence[Mapping[str, Any]], *, color: bool = False) -> str:
    if not slots:
        return "none"
    parts = []
    for slot in slots:
        gid = slot.get("gpu_id")
        tid = slot.get("task_id")
        if _present(tid):
            chip = format_task_chip(tid)
            label = style_text(f"busy {chip}", CYAN, color=color)
        else:
            label = style_text("free", GREEN, color=color)
        parts.append(f"[{gid}: {label}]")
    return " ".join(parts)


def _machine_header_line(machine: Mapping[str, Any], *, color: bool, bound_name: str | None = None) -> str:
    host_name = machine.get("machine_name")
    m_name = _sanitize(bound_name or host_name, empty="uninitialized")
    if bound_name and host_name and bound_name != host_name:
        m_name += f" (local agent {_sanitize(host_name)})"
    agent_state = _sanitize(machine.get("agent_state"), empty="unknown")
    styled_agent = style_state(agent_state, color=color)
    if not machine.get("initialized") or machine.get("agent_state") == "unavailable":
        return f"Machine: {m_name} (agent {styled_agent}) · GPUs {_EM_DASH} · CPUs {_EM_DASH}"
    cpu = machine.get("cpu_lane") or {}
    gpus_text = _gpu_slots_line(machine.get("gpu_slots") or (), color=color)
    cpus_text = f"{cpu.get('reserved_slots', _EM_DASH)}/{cpu.get('capacity', _EM_DASH)}"
    return f"Machine: {m_name} (agent {styled_agent}) · GPUs {gpus_text} · CPUs {cpus_text}"


def _format_task_row(
    task: Mapping[str, Any],
    *,
    now: datetime,
    color: bool,
    show_state: bool = False,
    width: int = 120,
) -> str:
    tid = _sanitize(task.get("task_id"))
    name = _sanitize(task.get("name"), empty="")
    res = _resource_label(task.get("lane"), task.get("requested_gpus"), task.get("requested_cpus"))
    elapsed = _row_elapsed(task, now=now)
    phase = _sanitize(task.get("phase"))
    note = _truncate_text(_sanitize(task.get("note"), empty=""), 60)[0]
    if phase == "failed":
        code = task.get("exit_code")
        prefix = f"exit {code}" if code is not None else "failed"
        reason = _truncate_text(_sanitize(task.get("reason") or task.get("note"), empty=""), 56)[0]
        note = f"{prefix}: {reason}" if reason and reason != prefix else prefix
    elif phase == "blocked" and task.get("depends_on_task_ids"):
        note = f"waiting on {task['depends_on_task_ids'][0]}"
    elif phase == "queued" and task.get("group_dispatch_paused") is True:
        note = "group dispatch paused"
    elif phase == "queued" and not note:
        note = "waiting for capacity"
    state_width = max(10, _display_width(phase)) + 2 if show_state else 0
    metadata_width = state_width + _display_width(res)
    if elapsed != _EM_DASH:
        metadata_width = state_width + max(6, _display_width(res)) + _display_width(elapsed) + 2
    note_budget = min(25, _display_width(note) + 2) if note else 0
    name_budget = width - _display_width(tid) - metadata_width - note_budget - 5
    display_id = tid
    if name and name != tid and not tid.endswith(name) and name_budget > 1:
        display_id += f" ({_truncate_text(name, name_budget)[0]})"
    cols: list[str] = []
    if show_state:
        cols.append(style_padded_state(phase, 10, color=color))
    cols.append(f"{res:<6}")
    cols.append(f"{elapsed:<7}" if elapsed != _EM_DASH else "       ")
    metadata = "  ".join(cols).rstrip()
    main_width = _display_width(display_id) + metadata_width + 4
    main = f"  {display_id}  {metadata}"
    if main_width > width:
        main = f"  {display_id}\n    {metadata}"
        main_width = 4 + metadata_width
    if not note:
        return main
    available = width - main_width - 2
    if phase == "blocked" and task.get("depends_on_task_ids") and available < _display_width(note):
        return f"{main}\n    {note}"
    if available < 10:
        return f"{main}\n    {_truncate_text(note, width - 4)[0]}"
    return f"{main}  {_truncate_text(note, available)[0]}"


def _settled_counts_summary(counts: Mapping[str, Any], *, include_failed: bool = True) -> str:
    keys = ("succeeded", "failed", "cancelled") if include_failed else ("succeeded", "cancelled")
    parts = [f"{counts[key]} {key}" for key in keys if isinstance(counts.get(key), int) and counts[key] > 0]
    return ", ".join(parts)


def _failed_task_hints(
    task_id: str, project: str, presentation: Mapping[str, object], *, color: bool
) -> tuple[str, str]:
    why = format_action(task_action("why", task_id), presentation, project=project)
    retry = format_action(task_action("retry", task_id), presentation, project=project)
    return style_dim(f"  Next: {why}", color=color), style_dim(f"  To retry: {retry}", color=color)


def _validate_summary(result: Any) -> None:
    value = _mapping(result, "summary payload")
    if _required_int(value, "schema_version", "summary payload") != 1:
        raise ValueError("summary payload.schema_version must be 1")
    machine = _required_mapping(value, "machine", "summary payload")
    _required_bool(machine, "initialized", "summary payload.machine")
    projects = _required_sequence(value, "projects", "summary payload")
    for idx, proj in enumerate(projects):
        item = _mapping(proj, f"summary payload.projects[{idx}]")
        for key in ("project_id", "project_root", "shared_root", "status", "observed_total", "tasks"):
            _required(item, key, f"summary payload.projects[{idx}]")
        if item["status"] not in {"complete", "partial", "unavailable"}:
            raise ValueError(f"summary payload.projects[{idx}].status is invalid")
        _sequence(item["tasks"], f"summary payload.projects[{idx}].tasks")


def _render_project_summary(
    proj: Mapping[str, Any],
    *,
    machine: Mapping[str, Any],
    details: bool,
    color: bool,
    show_machine_header: bool,
    presentation: Mapping[str, object],
) -> str:
    lines: list[str] = []
    width = int(presentation.get("terminal_width") or 120)
    proj_root = _sanitize(proj.get("project_root"))
    project_header = str(presentation.get("project_line") or f"Project: {proj_root}")
    lines.append(style_bold(project_header, color=color))
    bound_name = proj.get("bound_machine_name")
    if show_machine_header:
        lines.append(_machine_header_line(machine, color=color, bound_name=bound_name))
    elif bound_name:
        lines.append(f"Machine: {_sanitize(bound_name)}")
    mismatch = proj.get("name_mismatch")
    if isinstance(mismatch, Mapping):
        lines.append(style_state(f"Blocked: {_sanitize(mismatch.get('message'))}", color=color))
        lines.extend(style_dim(line, color=color) for line in name_mismatch_repair_lines(mismatch, indent="  "))
    binding_state = proj.get("binding_state")
    if binding_state == "draining":
        count = proj["drain_blocker_count"]
        detail = "" if count is None else f" ({count} pending {'item' if count == 1 else 'items'})"
        lines.append(f"Local binding is draining{detail}.")
    elif binding_state and binding_state != "enabled":
        lines.append(f"Local binding is {binding_state}.")
    if show_machine_header:
        for lane in machine.get("borrow_blocked_lanes", ()):
            lines.append(
                f"{_sanitize(lane).upper()} borrowing was blocked because primary demand could not be verified."
            )

    status = proj.get("status")
    if status == "unavailable":
        lines.append(
            style_state(
                f"Unavailable ({_sanitize(proj.get('error'), empty='shared root inaccessible')})",
                color=color,
            )
        )
        return "\n".join(lines)

    counts = proj.get("counts") if isinstance(proj.get("counts"), Mapping) else {}
    if counts.get("queued", 0):
        free_gpu = any(slot.get("task_id") is None for slot in machine.get("gpu_slots", ()))
        free_cpu = (machine.get("cpu_lane") or {}).get("free_slots", 0) > 0
        for stall in machine.get("ready_scan_stalls", ()):
            if stall["project_id"] == proj["project_id"] and (
                stall["lane"] == "gpu" and free_gpu or stall["lane"] == "cpu" and free_cpu
            ):
                lines.append(
                    f"Ready scan stalled ({_sanitize(stall['lane'])}, {_sanitize(stall['scope'])}, {_sanitize(stall['stage'])})."
                )
    counts_exact = bool(proj.get("counts_exact", status == "complete"))
    if not counts_exact:
        state = _sanitize(proj.get("observation_state"), empty="unknown")
        body = [
            "\n".join(lines),
            f"Observation partial (index {state}; task counts unavailable).",
            style_dim(
                format_next(
                    [("ps", "--details"), ("status",)],
                    current=("ps",),
                    presentation=presentation,
                    project=proj["project_root"],
                ),
                color=color,
            ),
        ]
        return "\n\n".join(body)

    obs_now = datetime.now(timezone.utc)
    tasks = list(proj.get("tasks") or ())
    active_count = sum(int(counts.get(k, 0)) for k in ("running", "queued", "blocked"))
    total_count = sum(int(v) for v in counts.values() if isinstance(v, int))
    history_cmd = format_action(("history",), presentation, project=proj["project_root"])
    blocks: list[str] = ["\n".join(lines)]

    first_failed = next((task for task in tasks if task.get("phase") == "failed" and task.get("task_id")), None)
    if active_count > 0:
        grouped: dict[str, list[Mapping[str, Any]]] = {"running": [], "queued": [], "blocked": [], "failed": []}
        for task in tasks:
            phase = str(task.get("phase") or "")
            if phase in grouped:
                grouped[phase].append(task)
        for phase, heading in (
            ("running", "Running"),
            ("queued", "Queued"),
            ("blocked", "Blocked"),
            ("failed", "Failed"),
        ):
            items = grouped[phase]
            if not items:
                continue
            count = counts.get(phase, len(items))
            sec_lines = [style_bold(f"{heading} ({count})", color=color)]
            for item in items:
                sec_lines.append(_format_task_row(item, now=obs_now, color=color, width=width))
                if item is first_failed and not details:
                    tid = str(item.get("task_id") or "")
                    sec_lines.extend(_failed_task_hints(tid, proj["project_root"], presentation, color=color))
            blocks.append("\n".join(sec_lines))
        settled = _settled_counts_summary(counts, include_failed=(not grouped["failed"]))
        if settled:
            blocks.append(style_dim(f'{settled} · run "{history_cmd}" to view history', color=color))
    elif total_count == 0:
        blocks.append("No tasks yet.")
        run = format_action(("run",), presentation, project=proj["project_root"])
        blocks.append(f"Submit your first task with `{run} --` followed by your command.")
    else:
        recent_lines = [style_bold(f"No active tasks. Recent completed ({len(tasks)}):", color=color)]
        for item in tasks:
            recent_lines.append(_format_task_row(item, now=obs_now, color=color, show_state=True, width=width))
            if item is first_failed and not details:
                recent_lines.extend(
                    _failed_task_hints(item["task_id"], proj["project_root"], presentation, color=color)
                )
        blocks.append("\n".join(recent_lines))
        settled = _settled_counts_summary(counts, include_failed=True)
        if settled:
            blocks.append(style_dim(f'{settled} · run "{history_cmd}" to browse more', color=color))
        if first_failed is None and not details:
            blocks.append(style_dim(f"Next: {history_cmd}", color=color))

    if proj.get("continuation_command"):
        blocks.append(style_key_value_line(format_continuation(proj["continuation_command"]), color=color))
    if details:
        blocks.append(
            style_lines(
                "\n".join(
                    (
                        f"Project ID: {_sanitize(proj.get('project_id'))}",
                        f"Shared root: {_sanitize(proj.get('shared_root'))}",
                        format_next(
                            [
                                ("agent", "reservations"),
                                ("admin", "ready", "inspect", "--project", proj["project_root"]),
                            ],
                            current=("ps", "--details"),
                            presentation=presentation,
                        ),
                    )
                ),
                color=color,
            )
        )
    return "\n\n".join(blocks)


def _validate_history(result: Any) -> None:
    value = _mapping(result, "history payload")
    items = _required_sequence(value, "items", "history payload")
    for idx, item in enumerate(items):
        _mapping(item, f"history payload.items[{idx}]")
    _required(value, "consistency", "history payload")
    _required(value, "index_generation", "history payload")
    _required(value, "stop_reason", "history payload")


def _render_history(result: Mapping[str, Any], presentation: Mapping[str, object]) -> str:
    color = bool(presentation.get("color", False))
    width = int(presentation.get("terminal_width") or 120)
    proj_root = presentation.get("project_root")
    project_header = str(presentation.get("project_line") or f"Project: {_sanitize(proj_root)}")
    lines = [style_bold(project_header, color=color)]
    items = list(result.get("items") or ())
    if not items:
        if presentation.get("continuation_command"):
            lines.append("No matching tasks in this page (earlier tasks may still exist).")
            lines.append(style_dim(f"More: {presentation['continuation_command']}", color=color))
        else:
            lines.append("No completed tasks match this filter.")
        lines.append(
            style_dim(
                format_next([("ps",)], current=("history",), presentation=presentation, project=proj_root),
                color=color,
            )
        )
        return "\n".join(lines)
    obs_now = datetime.now(timezone.utc)
    body = [style_bold("Recent completed tasks (newest first):", color=color)]
    for item in items:
        body.append(_format_task_row(item, now=obs_now, color=color, show_state=True, width=width))
    blocks = ["\n".join(lines), "\n".join(body)]
    if presentation.get("continuation_command"):
        blocks.append(style_dim(f"More: {presentation['continuation_command']}", color=color))
    first = items[0]
    first_id = str(first.get("task_id") or "")
    candidates: list[tuple[str, ...]] = []
    if first_id:
        if first.get("phase") == "failed":
            candidates.append(task_action("why", first_id))
            candidates.append(task_action("retry", first_id))
        else:
            candidates.append(task_action("logs", first_id))
            candidates.append(task_action("show", first_id))
    if candidates:
        blocks.append(
            style_dim(
                format_next(candidates, current=("history",), presentation=presentation, project=proj_root),
                color=color,
            )
        )
    return "\n\n".join(blocks)


def _render_summary(result: Mapping[str, Any], presentation: Mapping[str, object]) -> str:
    color = bool(presentation.get("color", False))
    details = bool(presentation.get("details", False))
    machine = result["machine"]
    projects = list(result["projects"])
    if not projects:
        header = [
            _machine_header_line(machine, color=color),
            "No registered Projects found.",
            "To enroll an existing project from its directory:",
            style_dim(f"Next: {format_action(('project', 'register', '.'), presentation)}", color=color),
        ]
        return "\n".join(header)

    rendered = [
        _render_project_summary(
            proj,
            machine=machine,
            details=details,
            color=color,
            show_machine_header=(idx == 0),
            presentation=presentation,
        )
        for idx, proj in enumerate(projects)
    ]
    if result.get("next_cursor") and presentation.get("continuation_command"):
        rendered.append(style_key_value_line(format_continuation(presentation["continuation_command"]), color=color))
    return "\n\n".join(rendered)


def _validate_task_why(result: Any) -> None:
    value = _mapping(result, "why payload")
    if _required_int(value, "schema_version", "why payload") != 1:
        raise ValueError("why payload.schema_version must be 1")
    for key in ("project_root", "shared_root", "project_id"):
        _required(value, key, "why payload")
    _required_mapping(value, "task", "why payload")
    _required_sequence(value, "next_actions", "why payload")


def _render_task_why(result: Mapping[str, Any], presentation: Mapping[str, object]) -> str:
    color = bool(presentation.get("color", False))
    details = bool(presentation.get("details", False))
    raw_task = result["task"]
    task = raw_task.get("task", raw_task) if isinstance(raw_task.get("task"), Mapping) else raw_task
    spec = task.get("spec", {}) if isinstance(task.get("spec"), Mapping) else {}
    state = task.get("state", {}) if isinstance(task.get("state"), Mapping) else {}
    placement = task.get("placement_policy", {}) if isinstance(task.get("placement_policy"), Mapping) else {}
    task_id = str(task.get("task_id") or "")
    name = _sanitize(task.get("name"), empty=_EM_DASH)
    phase = _sanitize(state.get("projection"), empty=_EM_DASH)
    reason = _sanitize(state.get("reason"), empty="")
    attempts = raw_task.get("attempts", ()) if isinstance(raw_task.get("attempts"), Sequence) else ()
    attempt_control = task.get("attempt_control", {})
    current_id = attempt_control.get("current_attempt_id")
    current_number = attempt_control.get("current_attempt_number")
    latest_attempt = next(
        (
            record["attempt"]
            for record in attempts
            if isinstance(record, Mapping)
            and isinstance(record.get("attempt"), Mapping)
            and (
                record["attempt"].get("attempt_id") == current_id
                if current_id is not None
                else current_number is not None and record["attempt"].get("attempt_number") == current_number
            )
        ),
        {},
    )
    attempt_result = latest_attempt.get("result")
    attempt_result = attempt_result if isinstance(attempt_result, Mapping) else {}
    exit_code = attempt_result.get("exit_code")
    exit_signal = attempt_result.get("signal")
    exit_reason = _sanitize(attempt_result.get("reason"), empty="") or reason
    exit_reason = {"nonzero_exit": "The command exited with a nonzero status."}.get(exit_reason, exit_reason)
    machine = latest_attempt.get("machine_name") or placement.get("home_machine")
    cmd = spec.get("command")
    cmd_text = (
        shlex.join(str(x) for x in cmd)
        if isinstance(cmd, Sequence) and not isinstance(cmd, (str, bytes))
        else _sanitize(cmd)
    )

    state_summary = phase
    if exit_code is not None:
        state_summary = f"{phase} (exit code {exit_code} on {_sanitize(machine)})"
    elif exit_signal is not None:
        state_summary = f"{phase} (signal {exit_signal} on {_sanitize(machine)})"

    lines = [
        f"Task:     {task_id} ({name})",
        f"State:    {state_summary}",
    ]
    if exit_reason:
        lines.append(f"Reason:   {exit_reason}")
    lines.append(f"Command:  {_sanitize(cmd_text) if details else _truncate_text(_sanitize(cmd_text), 70)[0]}")
    deps = task.get("depends_on_task_ids")
    if isinstance(deps, Sequence) and not isinstance(deps, (str, bytes)) and deps:
        gate = raw_task.get("dependency_gate") or {}
        reasons = {r["task_id"]: r.get("reason") for r in gate.get("reasons", ())}
        states = [
            f"{dep} ({reasons.get(dep, 'succeeded' if gate.get('state') == 'ready' else _EM_DASH)})" for dep in deps
        ]
        lines.append(f"Depends:  {_format_bounded_list(states, limit=10)}")
    scheduling = raw_task.get("scheduling_readiness")
    if isinstance(scheduling, Mapping):
        lines.append(f"Ready:    {_sanitize(scheduling.get('summary') or scheduling.get('status'))}")
        candidates = scheduling.get("candidates")
        if isinstance(candidates, Sequence) and not isinstance(candidates, (str, bytes)):
            candidate_reasons = [
                f"{_sanitize(candidate['machine_name'])} ({_sanitize(readiness['reason'])})"
                for candidate in candidates
                if isinstance(candidate, Mapping)
                and isinstance(candidate.get("machine_name"), str)
                and isinstance(readiness := candidate.get("project_readiness"), Mapping)
                and isinstance(readiness.get("reason"), str)
            ]
            if candidate_reasons:
                lines.append(f"Intake:   {_format_bounded_list(candidate_reasons, limit=5)}")

    blocks = [style_lines("\n".join(lines), color=color)]

    log_tail = result.get("log_tail")
    if isinstance(log_tail, Sequence) and not isinstance(log_tail, (str, bytes)):
        if log_tail:
            tail_lines = [
                f"Last {len(log_tail)} lines of log:",
                *(f"  {_sanitize(line, empty='')}" for line in log_tail),
            ]
        else:
            tail_lines = ["Log is empty."]
        blocks.append("\n".join(tail_lines))
    elif result.get("log_error"):
        blocks.append(style_key_value_line(f"Log note: {_sanitize(result['log_error'])}", color=color))

    if details:
        res_info = result.get("machine_resources")
        ready_info = result.get("ready_index")
        detail_pairs = [
            ("Task ID", task_id),
            ("Project", _sanitize(result.get("project_root"))),
            (
                "Revision",
                raw_task.get("meta", {}).get("revision") if isinstance(raw_task.get("meta"), Mapping) else None,
            ),
            ("Current Attempt", latest_attempt.get("attempt_id")),
            ("Fencing token", latest_attempt.get("current_fencing_token")),
            (
                "Ready index",
                _sanitize(ready_info.get("ready_index", {}).get("state")) if isinstance(ready_info, Mapping) else None,
            ),
            (
                "Local reservations",
                res_info.get("counts", {}).get("total") if isinstance(res_info, Mapping) else None,
            ),
        ]
        blocks.append(style_lines(_section("Plumbing Diagnostics", tuple(detail_pairs)), color=color))

    show_details = task_action("show", task_id, "--details")
    logs = task_action("logs", task_id, "--tail", "100")
    if phase in {"queued", "blocked"}:
        actions = [("status",), show_details]
    elif phase == "failed":
        actions = [show_details if result.get("log_error") else logs, task_action("retry", task_id)]
    elif result.get("log_error"):
        actions = [show_details]
    else:
        actions = [show_details, logs]
    blocks.append(
        style_lines(
            format_next(
                actions,
                current=task_action("why", task_id),
                presentation=presentation,
                project=result.get("project_root"),
            ),
            color=color,
        )
    )
    return "\n\n".join(blocks)


def _validate_batch_mutation(result: Any) -> None:
    value = _mapping(result, "batch-mutation payload")
    if _required_int(value, "schema_version", "batch-mutation payload") != 1:
        raise ValueError("batch-mutation payload.schema_version must be 1")
    _required(value, "project_id", "batch-mutation payload")
    if value.get("action") not in {"cancel", "retry"}:
        raise ValueError("batch-mutation payload.action must be cancel or retry")
    for key in ("accepted", "skipped", "failed"):
        items = _required_sequence(value, key, "batch-mutation payload")
        for idx, entry in enumerate(items):
            item = _mapping(entry, f"batch-mutation payload.{key}[{idx}]")
            _required(item, "task_id", f"batch-mutation payload.{key}[{idx}]")
            _required(item, "reason", f"batch-mutation payload.{key}[{idx}]")


_MUTATION_REASON_LABELS = {
    "state_changed_since_preview": "changed since preview",
    "already_succeeded": "already succeeded",
    "already_failed": "already failed",
    "already_cancelled": "already cancelled",
    "project_identity_mismatch": "project identity mismatch",
}


def _human_mutation_reason(reason: object) -> str:
    raw = _sanitize(reason, empty=_EM_DASH)
    return _MUTATION_REASON_LABELS.get(raw, raw.replace("_", " "))


def _render_batch_mutation(result: Mapping[str, Any], presentation: Mapping[str, object]) -> str:
    color = bool(presentation.get("color", False))
    action = str(result["action"])
    past = "Cancelled" if action == "cancel" else "Retried"
    accepted = result["accepted"]
    skipped = result["skipped"]
    failed = result["failed"]
    extras = []
    if skipped:
        extras.append(f"{len(skipped)} skipped")
    if failed:
        extras.append(f"{len(failed)} failed")
    suffix = f" ({', '.join(extras)})" if extras else ""
    unit = "task" if len(accepted) == 1 else "tasks"
    summary = style_bold(f"{past} {len(accepted)} {unit}{suffix}:", color=color)
    if result.get("error"):
        return summary + "\n" + _sanitize(result["error"]["message"])
    lines = [summary]
    project = presentation.get("project_path")
    for item in accepted:
        label = style_padded_state(past.lower(), 10, color=color)
        lines.append(f"  {label} {_sanitize(item['task_id'])}")
    for item in skipped:
        label = style_padded_state("skipped", 10, color=color)
        lines.append(f"  {label} {_sanitize(item['task_id'])}   {_human_mutation_reason(item['reason'])}")
    for item in failed:
        label = style_padded_state("failed", 10, color=color)
        lines.append(f"  {label} {_sanitize(item['task_id'])}   {_human_mutation_reason(item['reason'])}")
    if len(lines) == 1:
        lines.append("  No tasks matched.")

    changed_ids = [
        str(item["task_id"])
        for item in skipped
        if item.get("reason") == "state_changed_since_preview" and item.get("task_id")
    ]
    if action == "cancel" and changed_ids:
        first_id = changed_ids[0]
        show_cmd = format_action(task_action("show", first_id), presentation, project=project)
        cancel_cmd = format_action(task_action("cancel", first_id), presentation, project=project)
        lines.append(style_dim(f"Next: {show_cmd}", color=color))
        lines.append(style_dim(f"If you still want to cancel it, run: {cancel_cmd}", color=color))
    elif action == "retry" and accepted:
        first_id = str(accepted[0]["task_id"])
        lines.append(
            style_dim(
                format_next(
                    [task_action("logs", first_id, "-f"), ("ps",)],
                    current=("retry",),
                    presentation=presentation,
                    project=project,
                ),
                color=color,
            )
        )
    else:
        lines.append(
            style_dim(
                format_next([("ps",)], current=(action,), presentation=presentation, project=project), color=color
            )
        )
    return "\n".join(lines)


def _validate_multi_wait(result: Any) -> None:
    value = _mapping(result, "multi-wait payload")
    if _required_int(value, "schema_version", "multi-wait payload") != 1:
        raise ValueError("multi-wait payload.schema_version must be 1")
    _required(value, "project_id", "multi-wait payload")
    _required_int(value, "aggregate_exit_code", "multi-wait payload")
    results = _required_sequence(value, "results", "multi-wait payload")
    for idx, entry in enumerate(results):
        item = _mapping(entry, f"multi-wait payload.results[{idx}]")
        for key in ("task_id", "outcome", "reason", "exit_code"):
            _required(item, key, f"multi-wait payload.results[{idx}]")


def _render_multi_wait(result: Mapping[str, Any], presentation: Mapping[str, object]) -> str:
    color = bool(presentation.get("color", False))
    rows = [
        (
            item.get("task_id"),
            item.get("outcome"),
            item.get("reason"),
            item.get("exit_code"),
        )
        for item in result["results"]
    ]
    cell_styler = (
        (lambda col, raw, padded: style_padded_state(raw, _display_width(padded), color=True) if col == 1 else padded)
        if color
        else None
    )
    divider_styler = (lambda line: style_dim(line, color=True)) if color else None
    table = _table(
        ("Task ID", "Outcome", "Reason", "Exit Code"),
        rows,
        empty_message="No Tasks in wait snapshot.",
        value_formatter=lambda value: _sanitize(value, empty=_EM_DASH),
        cell_styler=cell_styler,
        divider_styler=divider_styler,
    )
    footer = style_key_value_line(f"Aggregate exit code: {result['aggregate_exit_code']}", color=color)
    counts = Counter(item["outcome"] for item in result["results"])
    heading = "Wait: " + (" · ".join(f"{n} {name}" for name, n in counts.items()) or "0 Tasks")
    return "\n\n".join((heading, table, footer))


CONTRACTS: dict[OutputKind, OutputContract] = {
    OutputKind.SUMMARY: OutputContract(validator=_validate_summary, renderer=_render_summary),
    OutputKind.HISTORY: OutputContract(validator=_validate_history, renderer=_render_history),
    OutputKind.TASK_WHY: OutputContract(validator=_validate_task_why, renderer=_render_task_why),
    OutputKind.BATCH_MUTATION: OutputContract(validator=_validate_batch_mutation, renderer=_render_batch_mutation),
    OutputKind.MULTI_WAIT: OutputContract(validator=_validate_multi_wait, renderer=_render_multi_wait),
}
