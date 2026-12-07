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
    task_action,
)
from .style import style_dim, style_key_value_line, style_lines, style_padded_state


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


def _gpu_slots_line(slots: Sequence[Mapping[str, Any]]) -> str:
    if not slots:
        return "none"
    parts = []
    for slot in slots:
        gid = slot.get("gpu_id")
        tid = slot.get("task_id")
        label = format_task_chip(tid) if _present(tid) else "free"
        parts.append(f"[{gid}: {label}]")
    return " ".join(parts)


def _machine_resources(machine: Mapping[str, Any]) -> str:
    if not machine.get("initialized") or machine.get("agent_state") == "unavailable":
        return f"GPUs:    {_EM_DASH}   CPUs: {_EM_DASH}"
    cpu = machine.get("cpu_lane") or {}
    return f"GPUs:    {_gpu_slots_line(machine.get('gpu_slots') or ())}   CPUs: {cpu.get('reserved_slots', _EM_DASH)}/{cpu.get('capacity', _EM_DASH)} used"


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
    m_name = _sanitize(machine.get("machine_name"), empty="uninitialized")
    agent_state = _sanitize(machine.get("agent_state"), empty="unknown")
    proj_root = _sanitize(proj.get("project_root"))
    lines.append(style_key_value_line(str(presentation.get("project_line") or f"Project: {proj_root}"), color=color))
    if show_machine_header:
        lines.append(f"Machine: {m_name} · agent {agent_state}")
        lines.append(style_key_value_line(_machine_resources(machine), color=color))

    status = proj.get("status")
    if status == "unavailable":
        lines.append(
            style_key_value_line(
                f"Status:  unavailable ({_sanitize(proj.get('error'), empty='shared root inaccessible')})",
                color=color,
            )
        )
        return "\n".join(lines)

    counts = proj.get("counts") if isinstance(proj.get("counts"), Mapping) else {}
    if proj.get("counts_exact", status == "complete"):
        count_parts = [
            f"{key}={counts[key]}"
            for key in ("running", "queued", "blocked", "failed", "succeeded", "cancelled")
            if key in counts
        ]
        lines.append(style_key_value_line(f"Summary: {'  '.join(count_parts)}", color=color))
    else:
        state = _sanitize(proj.get("observation_state"), empty="unknown")
        lines.append(style_key_value_line(f"Status: partial (observation {state}, counts unavailable)", color=color))

    obs_now = datetime.now(timezone.utc)
    rows: list[tuple[Any, ...]] = []
    for task in proj.get("tasks") or ():
        tid = str(task.get("task_id") or "")
        note = _truncate_text(_sanitize(task.get("note")), 36)[0]
        if task.get("phase") == "failed":
            why = format_action(task_action("why", tid), presentation, project=proj["project_root"])
            code = task.get("exit_code")
            note = (f"exit {code} · " if code is not None else "") + f"run `{why}`"
        elif task.get("phase") == "blocked" and task.get("depends_on_task_ids"):
            note = f"waiting on {task['depends_on_task_ids'][0]}"
        rows.append(
            (
                _sanitize(tid),
                _sanitize(task.get("name")),
                _sanitize(task.get("phase")),
                _resource_label(task.get("lane"), task.get("requested_gpus"), task.get("requested_cpus")),
                _row_elapsed(task, now=obs_now),
                note,
            )
        )
    cell_styler = (
        (lambda col, raw, padded: style_padded_state(raw, _display_width(padded), color=True) if col == 2 else padded)
        if color
        else None
    )
    divider_styler = (lambda line: style_dim(line, color=True)) if color else None
    table = _table(
        ("ID", "NAME", "STATE", "RES", "ELAPSED", "PROGRESS / NOTE"),
        rows,
        empty_message="No Tasks." if proj.get("counts_exact", status == "complete") else "No sample available.",
        value_formatter=str,
        card_width=presentation.get("terminal_width"),
        column_limits=(None, 28, None, None, None, None),
        cell_styler=cell_styler,
        divider_styler=divider_styler,
    )
    parts = ["\n".join(lines), table]
    if proj.get("continuation_command"):
        parts.append(style_key_value_line(format_continuation(proj["continuation_command"]), color=color))
    if details:
        parts.append(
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
    return "\n\n".join(parts)


def _render_summary(result: Mapping[str, Any], presentation: Mapping[str, object]) -> str:
    color = bool(presentation.get("color", False))
    details = bool(presentation.get("details", False))
    machine = result["machine"]
    projects = list(result["projects"])
    if not projects:
        m_name = _sanitize(machine.get("machine_name"), empty="uninitialized")
        header = [
            style_key_value_line(f"Machine: {m_name} ({_sanitize(machine.get('agent_state'))})", color=color),
            style_key_value_line(_machine_resources(machine), color=color),
            "No registered Projects found.",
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
    current_id = task.get("attempt_control", {}).get("current_attempt_id")
    latest_attempt = next(
        (
            record["attempt"]
            for record in attempts
            if isinstance(record, Mapping)
            and isinstance(record.get("attempt"), Mapping)
            and record["attempt"].get("attempt_id") == current_id
        ),
        {},
    )
    exit_code = None
    if isinstance(latest_attempt.get("result"), Mapping):
        exit_code = latest_attempt["result"].get("exit_code")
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
    elif reason:
        state_summary = f"{phase} ({reason})"

    lines = [
        f"Task:     {task_id} ({name})",
        f"State:    {state_summary}",
        f"Command:  {_sanitize(cmd_text) if details else _truncate_text(_sanitize(cmd_text), 70)[0]}",
    ]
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
    elif result.get("log_error"):
        actions = [show_details]
    elif phase == "failed":
        actions = [logs, task_action("retry", task_id)]
    else:
        actions = [show_details, logs]
    blocks.append(
        style_key_value_line(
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


def _render_batch_mutation(result: Mapping[str, Any], presentation: Mapping[str, object]) -> str:
    color = bool(presentation.get("color", False))
    action = str(result["action"]).capitalize()
    accepted = result["accepted"]
    skipped = result["skipped"]
    failed = result["failed"]
    summary = f"{action}: {len(accepted)} accepted · {len(skipped)} skipped · {len(failed)} failed"
    if result.get("error"):
        return summary + "\n" + _sanitize(result["error"]["message"])
    rows = [
        *((item["task_id"], "accepted", item["reason"]) for item in accepted),
        *((item["task_id"], "skipped", item["reason"]) for item in skipped),
        *((item["task_id"], "failed", item["reason"]) for item in failed),
    ]
    cell_styler = (
        (lambda col, raw, padded: style_padded_state(raw, _display_width(padded), color=True) if col == 1 else padded)
        if color
        else None
    )
    divider_styler = (lambda line: style_dim(line, color=True)) if color else None
    table = _table(
        ("Task ID", "Outcome", "Reason"),
        rows,
        empty_message="No Tasks matched.",
        value_formatter=lambda value: _sanitize(value, empty=_EM_DASH),
        cell_styler=cell_styler,
        divider_styler=divider_styler,
    )
    return "\n\n".join((summary, table))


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
    OutputKind.TASK_WHY: OutputContract(validator=_validate_task_why, renderer=_render_task_why),
    OutputKind.BATCH_MUTATION: OutputContract(validator=_validate_batch_mutation, renderer=_render_batch_mutation),
    OutputKind.MULTI_WAIT: OutputContract(validator=_validate_multi_wait, renderer=_render_multi_wait),
}
