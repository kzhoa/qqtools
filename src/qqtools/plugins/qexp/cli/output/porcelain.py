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
    style_bold_state,
    style_dim,
    style_error,
    style_key_value_line,
    style_lines,
    style_padded_state,
    style_state,
    style_text,
    style_warning,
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


def _style_project_header(header: str, *, color: bool) -> str:
    if not color:
        return header
    if header.startswith("Project: "):
        return f"{style_bold('Project:', color=True)} {header[len('Project: ') :]}"
    return style_bold(header, color=True)


def _gpu_slot_lines(
    slots: Sequence[Mapping[str, Any]],
    *,
    color: bool = False,
    width: int = 120,
) -> list[str]:
    if not slots:
        return [f"  GPUs: {style_dim('none', color=color)}"]
    total = len(slots)
    busy_count = sum(1 for slot in slots if _present(slot.get("task_id")))
    free_count = total - busy_count
    if free_count > 0:
        free_text = style_text(f"{free_count} free", GREEN, color=color)
        summary = f"{busy_count}/{total} in use, {free_text}"
    else:
        summary = f"{busy_count}/{total} in use"
    lines = [f"  GPUs ({summary}):"]
    id_width = max(_display_width(_sanitize(slot.get("gpu_id"))) for slot in slots)
    for slot in slots:
        gid = _sanitize(slot.get("gpu_id"))
        gid_col = f"GPU {gid:<{id_width}}"
        tid = slot.get("task_id")
        ext_mib = slot.get("external_vram_mib")
        ext_busy = bool(slot.get("external_vram_busy"))
        ext_tag = ""
        if ext_busy and ext_mib is not None:
            ext_tag = f"  {style_warning(f'(external VRAM {ext_mib} MiB)', color=color)}"
        elif ext_mib is not None and isinstance(ext_mib, int) and ext_mib > 0:
            ext_tag = f"  {style_dim(f'(external VRAM {ext_mib} MiB)', color=color)}"
        if _present(tid):
            status = style_text("busy", CYAN, color=color)
            full_tid = _sanitize(tid)
            prefix_width = 4 + _display_width(gid_col) + 2 + 4 + 2
            available = width - prefix_width
            display_tid = (
                full_tid if available <= 0 or _display_width(full_tid) <= available else format_task_chip(full_tid)
            )
            lines.append(f"    {gid_col}  {status}  {display_tid}")
        else:
            status = style_text("free", GREEN, color=color)
            lines.append(f"    {gid_col}  {status}{ext_tag}")
    return lines


def _machine_header_lines(
    machine: Mapping[str, Any],
    *,
    color: bool,
    bound_name: str | None = None,
    width: int = 120,
) -> list[str]:
    host_name = machine.get("machine_name")
    m_name = _sanitize(bound_name or host_name, empty="uninitialized")
    name_display = style_bold(m_name, color=color)
    if bound_name and host_name and bound_name != host_name:
        name_display += f" (local agent {_sanitize(host_name)})"
    agent_state = _sanitize(machine.get("agent_state"), empty="unknown")
    styled_agent = style_state(agent_state, color=color)
    header = f"{style_bold('Machine:', color=color)} {name_display} (agent {styled_agent})"
    if not machine.get("initialized") or machine.get("agent_state") == "unavailable":
        return [
            header,
            f"  GPUs: {style_dim(_EM_DASH, color=color)}",
            f"  CPUs: {style_dim(_EM_DASH, color=color)}",
        ]
    cpu = machine.get("cpu_lane") or {}
    reserved = cpu.get("reserved_slots", _EM_DASH)
    capacity = cpu.get("capacity", _EM_DASH)
    cpus_text = (
        f"{reserved}/{capacity} in use" if reserved != _EM_DASH and capacity != _EM_DASH else f"{reserved}/{capacity}"
    )
    lines = [
        header,
        *_gpu_slot_lines(machine.get("gpu_slots") or (), color=color, width=width),
        f"  CPUs: {cpus_text}",
    ]
    ext = machine.get("external_vram")
    if isinstance(ext, Mapping):
        ext_policy = ext.get("policy")
        ext_thresh = ext.get("threshold_mib")
        if ext_policy and (ext_policy != "prefer-clean" or (ext_thresh is not None and ext_thresh != 1024)):
            lines.append(f"  External VRAM policy: {ext_policy} (threshold {ext_thresh} MiB)")
    return lines


def _placement_label(placement: object) -> str:
    if isinstance(placement, Mapping):
        mode = placement.get("mode")
        if mode == "group":
            return "group"
        if mode == "machines":
            machines = placement.get("machines")
            if isinstance(machines, Sequence) and not isinstance(machines, (str, bytes, bytearray)) and machines:
                return ",".join(_sanitize(item) for item in machines)
    return ""


def _style_task_note(note: str, *, phase: str, task: Mapping[str, Any], color: bool) -> str:
    if not color or not note:
        return note
    if phase == "failed":
        return style_error(note, color=True)
    if phase == "queued":
        if task.get("paused") is True or task.get("group_dispatch_paused") is True:
            return style_warning(note, color=True)
        if note == "waiting for capacity":
            return style_dim(note, color=True)
    if phase == "blocked" and note.startswith("waiting on "):
        return f"{style_dim('waiting on ', color=True)}{note[len('waiting on ') :]}"
    return note


def _format_task_row(
    task: Mapping[str, Any],
    *,
    now: datetime,
    color: bool,
    show_state: bool = False,
    width: int = 120,
    id_width: int = 0,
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
    elif phase == "queued" and task.get("paused") is True:
        note = "paused"
    elif phase == "queued" and task.get("group_dispatch_paused") is True:
        note = "group dispatch paused"
    elif phase == "queued" and not note:
        note = "waiting for capacity"
    machine_label = _sanitize(task.get("claim_machine") or _placement_label(task.get("placement")), empty="")
    group_label = f"[{_sanitize(task.get('group'))}]" if _present(task.get("group")) else ""
    state_width = max(10, _display_width(phase)) + 2 if show_state else 0
    extra_cols_width = (_display_width(machine_label) + 2 if machine_label else 0) + (
        _display_width(group_label) + 2 if group_label else 0
    )
    metadata_width = state_width + _display_width(res) + extra_cols_width
    if elapsed != _EM_DASH:
        metadata_width = state_width + max(6, _display_width(res)) + _display_width(elapsed) + 2 + extra_cols_width
    note_budget = min(25, _display_width(note) + 2) if note else 0
    name_budget = width - _display_width(tid) - metadata_width - note_budget - 5
    display_id = tid
    if name and name != tid and not tid.endswith(name) and name_budget > 1:
        display_id += f" ({_truncate_text(name, name_budget)[0]})"
    cols: list[str] = []
    if show_state:
        cols.append(style_padded_state(phase, 10, color=color))
    cols.append(f"{res:<6}")
    if machine_label:
        cols.append(machine_label)
    if group_label:
        cols.append(group_label)
    cols.append(f"{elapsed:<7}" if elapsed != _EM_DASH else "       ")
    metadata = "  ".join(cols).rstrip()
    effective_id_width = max(_display_width(display_id), id_width)
    padded_id = display_id + (" " * max(0, effective_id_width - _display_width(display_id)))
    main_width = effective_id_width + metadata_width + 4
    main = f"  {padded_id}  {metadata}"
    if main_width > width:
        main_unpadded_width = _display_width(display_id) + metadata_width + 4
        if main_unpadded_width <= width:
            main = f"  {display_id}  {metadata}"
            main_width = main_unpadded_width
        else:
            main = f"  {display_id}\n    {metadata}"
            main_width = 4 + metadata_width
    if not note:
        return main
    available = width - main_width - 2
    if phase == "blocked" and task.get("depends_on_task_ids") and available < _display_width(note):
        return f"{main}\n    {_style_task_note(note, phase=phase, task=task, color=color)}"
    if available < 10:
        truncated = _truncate_text(note, width - 4)[0]
        return f"{main}\n    {_style_task_note(truncated, phase=phase, task=task, color=color)}"
    truncated = _truncate_text(note, available)[0]
    return f"{main}  {_style_task_note(truncated, phase=phase, task=task, color=color)}"


def _aligned_id_width(tasks: Sequence[Mapping[str, Any]], *, show_state: bool, width: int) -> int:
    if len(tasks) <= 1:
        return 0
    max_width = 0
    for task in tasks:
        tid = _sanitize(task.get("task_id"))
        name = _sanitize(task.get("name"), empty="")
        display_id = tid
        if name and name != tid and not tid.endswith(name):
            display_id = f"{tid} ({name})"
        max_width = max(max_width, _display_width(display_id))
    reserved = (12 if show_state else 0) + 28
    cap = max(20, width - reserved)
    return min(max_width, cap)


def _settled_counts_summary(counts: Mapping[str, Any], *, include_failed: bool = True) -> str:
    keys = ("succeeded", "failed", "cancelled") if include_failed else ("succeeded", "cancelled")
    parts = [f"{counts[key]} {key}" for key in keys if isinstance(counts.get(key), int) and counts[key] > 0]
    return ", ".join(parts)


def _failed_task_hints(
    task_id: str, project: str, presentation: Mapping[str, object], *, color: bool
) -> tuple[str, str]:
    why = format_action(task_action("why", task_id), presentation, project=project)
    retry = format_action(task_action("retry", task_id), presentation, project=project)
    return style_dim(f"    Next: {why}", color=color), style_dim(f"    To retry: {retry}", color=color)


def _is_recent_failed_task(task: Mapping[str, Any], *, now: datetime, window_seconds: int) -> bool:
    stamp = _parse_iso_timestamp(task.get("finished_at")) or _parse_iso_timestamp(task.get("phase_changed_at"))
    if stamp is None:
        return True
    return (now - stamp).total_seconds() <= window_seconds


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
    width = int(presentation.get("terminal_width") or 120)
    proj_root = _sanitize(proj.get("project_root"))
    project_header = str(presentation.get("project_line") or f"Project: {proj_root}")
    blocks: list[str] = [_style_project_header(project_header, color=color)]

    bound_name = proj.get("bound_machine_name")
    if show_machine_header:
        blocks.append("\n".join(_machine_header_lines(machine, color=color, bound_name=bound_name, width=width)))
    elif bound_name:
        blocks.append(f"{style_bold('Machine:', color=color)} {style_bold(_sanitize(bound_name), color=color)}")
    if _present(proj.get("group_filter")):
        blocks.append(f"{style_bold('Group:', color=color)} {_sanitize(proj.get('group_filter'))}")
    local_machine_name = machine.get("machine_name")
    remote_ext_lines: list[str] = []
    for item in proj.get("machine_external_vram") or ():
        if not isinstance(item, Mapping):
            continue
        m_name = item.get("machine_name")
        if m_name == local_machine_name and show_machine_header:
            continue
        busy = item.get("busy_gpu_ids") or ()
        pol = item.get("policy")
        thr = item.get("threshold_mib")
        if not busy and pol == "prefer-clean":
            continue
        gpus_map = item.get("gpus") if isinstance(item.get("gpus"), Mapping) else {}
        readings = ", ".join(
            f"GPU {gid}: {(gpus_map.get(str(gid)) or {}).get('external_vram_mib')} MiB" for gid in busy
        )
        detail = readings if readings else "clean"
        remote_ext_lines.append(
            f"  {_sanitize(m_name)}: {detail} (policy {pol or 'prefer-clean'}, threshold {thr} MiB)"
        )
    if remote_ext_lines:
        blocks.append("\n".join([style_bold("Other machines external VRAM:", color=color), *remote_ext_lines]))

    notices: list[str] = []
    mismatch = proj.get("name_mismatch")
    if isinstance(mismatch, Mapping):
        notices.append(f"{style_error('Blocked:', color=color)} {_sanitize(mismatch.get('message'))}")
        notices.extend(style_dim(line, color=color) for line in name_mismatch_repair_lines(mismatch, indent="  "))
    binding_state = proj.get("binding_state")
    if binding_state == "draining":
        count = proj["drain_blocker_count"]
        detail = "" if count is None else f" ({count} pending {'item' if count == 1 else 'items'})"
        notices.append(style_warning(f"Local binding is draining{detail}.", color=color))
    elif binding_state and binding_state != "enabled":
        styled_state = style_state(str(binding_state), color=color)
        notices.append(f"Local binding is {styled_state}.")
    if show_machine_header:
        for lane in machine.get("borrow_blocked_lanes", ()):
            notices.append(
                style_warning(
                    f"{_sanitize(lane).upper()} borrowing was blocked because primary demand could not be verified.",
                    color=color,
                )
            )

    status = proj.get("status")
    if status == "unavailable":
        if notices:
            blocks.append("\n".join(notices))
        blocks.append(
            style_error(
                f"Unavailable ({_sanitize(proj.get('error'), empty='shared root inaccessible')})",
                color=color,
            )
        )
        return "\n\n".join(blocks)

    counts = proj.get("counts") if isinstance(proj.get("counts"), Mapping) else {}
    if counts.get("queued", 0):
        free_gpu = any(slot.get("task_id") is None for slot in machine.get("gpu_slots", ()))
        free_cpu = (machine.get("cpu_lane") or {}).get("free_slots", 0) > 0
        for stall in machine.get("ready_scan_stalls", ()):
            if stall["project_id"] == proj["project_id"] and (
                stall["lane"] == "gpu" and free_gpu or stall["lane"] == "cpu" and free_cpu
            ):
                notices.append(
                    style_warning(
                        f"Ready scan stalled ({_sanitize(stall['lane'])}, {_sanitize(stall['scope'])}, {_sanitize(stall['stage'])}).",
                        color=color,
                    )
                )
    if notices:
        blocks.append("\n".join(notices))

    counts_exact = bool(proj.get("counts_exact", status == "complete"))
    if not counts_exact:
        state = _sanitize(proj.get("observation_state"), empty="unknown")
        styled_obs_state = style_state(state, color=color)
        blocks.append(
            f"{style_warning('Observation partial', color=color)} (index {styled_obs_state}; task counts unavailable)."
        )
        blocks.append(
            style_dim(
                format_next(
                    [("ps", "--details"), ("project", "status")],
                    current=("ps",),
                    presentation=presentation,
                    project=proj["project_root"],
                ),
                color=color,
            )
        )
        return "\n\n".join(blocks)

    obs_now = datetime.now(timezone.utc)
    tasks = list(proj.get("tasks") or ())
    active_count = sum(int(counts.get(k, 0)) for k in ("running", "queued", "blocked"))
    total_count = sum(int(v) for v in counts.values() if isinstance(v, int))
    history_cmd = format_action(("history",), presentation, project=proj["project_root"])

    first_failed = next((task for task in tasks if task.get("phase") == "failed" and task.get("task_id")), None)
    if active_count > 0:
        grouped: dict[str, list[Mapping[str, Any]]] = {"running": [], "queued": [], "blocked": [], "failed": []}
        for task in tasks:
            phase = str(task.get("phase") or "")
            if phase in grouped:
                grouped[phase].append(task)
        raw_total_failed = counts.get("failed")
        total_failed = raw_total_failed if type(raw_total_failed) is int else len(grouped["failed"])
        raw_recent_failed = proj.get("recent_failed_count")
        recent_failed = raw_recent_failed if type(raw_recent_failed) is int else total_failed
        for phase, heading in (
            ("running", "Running"),
            ("queued", "Queued"),
            ("blocked", "Blocked"),
            ("failed", "Failed"),
        ):
            items = grouped[phase]
            if not items:
                continue
            if phase == "failed":
                heading_text = (
                    f"{heading} ({recent_failed} recent)"
                    if recent_failed < total_failed
                    else f"{heading} ({total_failed})"
                )
            else:
                count = counts.get(phase, len(items))
                heading_text = f"{heading} ({count})"
            sec_lines = [style_bold_state(heading_text, phase, color=color)]
            id_width = _aligned_id_width(items, show_state=False, width=width)
            for item in items:
                sec_lines.append(_format_task_row(item, now=obs_now, color=color, width=width, id_width=id_width))
                if item is first_failed and not details:
                    tid = str(item.get("task_id") or "")
                    sec_lines.extend(_failed_task_hints(tid, proj["project_root"], presentation, color=color))
            blocks.append("\n".join(sec_lines))
        settled = _settled_counts_summary(
            counts,
            include_failed=(not grouped["failed"] or total_failed > len(grouped["failed"])),
        )
        if settled:
            blocks.append(style_dim(f'{settled} · run "{history_cmd}" to view history', color=color))
    elif total_count == 0:
        blocks.append("No tasks yet.")
        run = format_action(("run",), presentation, project=proj["project_root"])
        blocks.append(f"Submit your first task with `{run} --` followed by your command.")
    else:
        raw_window = proj.get("recent_failed_window_seconds")
        recent_window_seconds = raw_window if type(raw_window) is int and raw_window >= 0 else 86400
        first_recent_failed = next(
            (
                task
                for task in tasks
                if task.get("phase") == "failed"
                and task.get("task_id")
                and _is_recent_failed_task(task, now=obs_now, window_seconds=recent_window_seconds)
            ),
            None,
        )
        show_idle_failed_hints = first_recent_failed is not None
        recent_lines = [style_bold(f"No active tasks. Recent completed ({len(tasks)}):", color=color)]
        id_width = _aligned_id_width(tasks, show_state=True, width=width)
        for item in tasks:
            recent_lines.append(
                _format_task_row(item, now=obs_now, color=color, show_state=True, width=width, id_width=id_width)
            )
            if item is first_recent_failed and not details:
                recent_lines.extend(
                    _failed_task_hints(str(item["task_id"]), proj["project_root"], presentation, color=color)
                )
        blocks.append("\n".join(recent_lines))
        settled = _settled_counts_summary(counts, include_failed=True)
        if settled:
            blocks.append(style_dim(f'{settled} · run "{history_cmd}" to browse more', color=color))
        if not show_idle_failed_hints and not details:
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
                                ("admin", "ready", "--project", proj["project_root"]),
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
    lines = [_style_project_header(project_header, color=color)]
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
    id_width = _aligned_id_width(items, show_state=True, width=width)
    for item in items:
        body.append(_format_task_row(item, now=obs_now, color=color, show_state=True, width=width, id_width=id_width))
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
    width = int(presentation.get("terminal_width") or 120)
    machine = result["machine"]
    projects = list(result["projects"])
    if not projects:
        blocks = [
            "\n".join(_machine_header_lines(machine, color=color, width=width)),
            "\n".join(
                (
                    "No registered Projects found.",
                    "To enroll an existing project from its directory:",
                    style_dim(f"Next: {format_action(('project', 'register', '.'), presentation)}", color=color),
                )
            ),
        ]
        return "\n\n".join(blocks)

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
    gather_diag = value.get("gather_diagnostics")
    if gather_diag is not None and not isinstance(gather_diag, Mapping):
        raise ValueError("why payload.gather_diagnostics must be a mapping")


def _render_task_why(result: Mapping[str, Any], presentation: Mapping[str, object]) -> str:
    color = bool(presentation.get("color", False))
    details = bool(presentation.get("details", False))
    raw_task = result["task"]
    task = raw_task.get("task", raw_task) if isinstance(raw_task.get("task"), Mapping) else raw_task
    spec = task.get("spec", {}) if isinstance(task.get("spec"), Mapping) else {}
    state = task.get("state", {}) if isinstance(task.get("state"), Mapping) else {}
    ranked_placement = task.get("placement")
    ranked_scheduling = task.get("scheduling") if isinstance(task.get("scheduling"), Mapping) else None
    placement_text = _placement_label(ranked_placement)
    queue_rank = ranked_scheduling.get("queue_rank") if ranked_scheduling is not None else None
    is_paused = bool(ranked_scheduling.get("paused")) if ranked_scheduling is not None else False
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
    machine = latest_attempt.get("machine_name") or placement_text or None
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
    if placement_text:
        lines.append(f"Placement:{' '}{placement_text}")
    if is_paused:
        lines.append("Paused:   yes")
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
    for hold in result.get("external_vram_holds") or ():
        if not isinstance(hold, Mapping):
            continue
        m_name = _sanitize(hold.get("machine_name"))
        policy = _sanitize(hold.get("policy"), empty="skip-busy")
        thr = hold.get("threshold_mib")
        vram_map = hold.get("gpu_vram_mib") if isinstance(hold.get("gpu_vram_mib"), Mapping) else {}
        gpu_desc = ", ".join(
            f"GPU {gid}={vram_map.get(gid)} MiB" if vram_map.get(gid) is not None else f"GPU {gid}"
            for gid in (hold.get("blocked_gpu_ids") or ())
        )
        lines.append(f"VRAM Hold: machine {m_name} policy {policy} skipped {gpu_desc} (threshold {thr} MiB)")

    gather_diag = result.get("gather_diagnostics")
    if isinstance(gather_diag, Mapping):
        role = gather_diag.get("role")
        if role == "target":
            g_status = _sanitize(gather_diag.get("status"))
            g_machine = _sanitize(gather_diag.get("target_machine"))
            g_detail = _sanitize(gather_diag.get("detail"), empty="")
            if g_detail:
                lines.append(f"Gather:   {g_status} ({g_detail})")
            else:
                lines.append(f"Gather:   {g_status} on {g_machine}")
            if gather_diag.get("non_target_excluded"):
                lines.append(f"Non-target exclusion: eligible only on {g_machine}")
        else:
            for held in gather_diag.get("held_by_gather") or ():
                if not isinstance(held, Mapping):
                    continue
                h_machine = _sanitize(held.get("machine_name"))
                h_target = _sanitize(held.get("held_by_task_id"))
                h_need = held.get("target_requested_gpus")
                h_usable = held.get("usable_gpus")
                if h_need is not None and h_usable is not None:
                    lines.append(
                        f"Gather Hold: machine {h_machine} held by gather target {h_target} "
                        f"(needs {h_need} GPUs, {h_usable} usable)"
                    )
                else:
                    lines.append(f"Gather Hold: machine {h_machine} held by gather target {h_target}")
            for wait in gather_diag.get("machine_waits") or ():
                if not isinstance(wait, Mapping):
                    continue
                w_reason = wait.get("reason")
                if w_reason in {"held_by_gather", "external_vram_hold"}:
                    continue
                w_machine = _sanitize(wait.get("machine_name"))
                w_detail = _sanitize(wait.get("detail"), empty="")
                lines.append(f"Wait ({w_machine}): {_sanitize(w_reason)}" + (f" ({w_detail})" if w_detail else ""))

    blocks = [style_lines("\n".join(lines), color=color)]

    log_tail = result.get("log_tail")
    if isinstance(log_tail, Sequence) and not isinstance(log_tail, (str, bytes)):
        if log_tail:
            heading = (
                f"Last Traceback ({len(log_tail)} lines):"
                if result.get("log_tail_kind") == "traceback"
                else f"Last {len(log_tail)} lines of log:"
            )
            tail_lines = [
                style_bold(heading, color=color),
                *(f"  {_sanitize(line, empty='')}" for line in log_tail),
            ]
        else:
            tail_lines = [style_dim("Log is empty.", color=color)]
        blocks.append("\n".join(tail_lines))
    elif result.get("log_error"):
        blocks.append(style_warning(f"Log note: {_sanitize(result['log_error'])}", color=color))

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
            ("Queue rank", queue_rank),
            ("Paused", "yes" if is_paused else "no"),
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
        actions = [("project", "status"), show_details]
    elif phase == "failed":
        actions = [show_details if result.get("log_error") else logs, task_action("retry", task_id)]
    elif phase == "cancelled":
        actions = [show_details if result.get("log_error") else logs, ("clone", task_id)]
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
    if "superseded_attempt_id" in value and value["superseded_attempt_id"] is not None:
        if not isinstance(value["superseded_attempt_id"], str):
            raise TypeError("batch-mutation payload.superseded_attempt_id must be a string or null")
    if "terminate_old_process" in value and value["terminate_old_process"] is not None:
        if type(value["terminate_old_process"]) is not bool:
            raise TypeError("batch-mutation payload.terminate_old_process must be a boolean or null")
    if "duplicate_execution_risk" in value and type(value["duplicate_execution_risk"]) is not bool:
        raise TypeError("batch-mutation payload.duplicate_execution_risk must be a boolean")
    if "warning" in value and value["warning"] is not None:
        if not isinstance(value["warning"], str):
            raise TypeError("batch-mutation payload.warning must be a string or null")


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
    if result.get("superseded_attempt_id"):
        lines.append(f"  Superseded Attempt: {_sanitize(result['superseded_attempt_id'])}")
    if result.get("duplicate_execution_risk") is True:
        lines.append("  Duplicate execution risk: yes")
    if result.get("warning"):
        lines.append(f"  {style_warning('Warning:', color=color)} {_sanitize(result['warning'])}")

    next_lines: list[str] = []
    changed_ids = [
        str(item["task_id"])
        for item in skipped
        if item.get("reason") == "state_changed_since_preview" and item.get("task_id")
    ]
    cancelled_ids = [
        str(item["task_id"])
        for item in skipped
        if item.get("task_id")
        and (
            item.get("reason") in {"already_cancelled", "ineligible_state_cancelled"}
            or str(item.get("reason") or "").startswith(("unsupported_evidence:", "retry_not_eligible:"))
        )
    ]
    if action == "cancel" and changed_ids:
        first_id = changed_ids[0]
        show_cmd = format_action(task_action("show", first_id), presentation, project=project)
        cancel_cmd = format_action(task_action("cancel", first_id), presentation, project=project)
        next_lines.append(style_dim(f"Next: {show_cmd}", color=color))
        next_lines.append(style_dim(f"If you still want to cancel it, run: {cancel_cmd}", color=color))
    elif action == "retry" and accepted:
        first_id = str(accepted[0]["task_id"])
        retry_actions: list[tuple[str, ...]] = (
            [task_action("logs", first_id, "-f"), ("clone", cancelled_ids[0])]
            if cancelled_ids
            else [task_action("logs", first_id, "-f"), ("ps",)]
        )
        next_lines.append(
            style_dim(
                format_next(
                    retry_actions,
                    current=("retry",),
                    presentation=presentation,
                    project=project,
                ),
                color=color,
            )
        )
    elif action == "retry" and cancelled_ids:
        next_lines.append(
            style_dim(
                format_next(
                    [("clone", cancelled_ids[0]), ("ps",)],
                    current=("retry",),
                    presentation=presentation,
                    project=project,
                ),
                color=color,
            )
        )
    else:
        next_lines.append(
            style_dim(
                format_next([("ps",)], current=(action,), presentation=presentation, project=project), color=color
            )
        )
    return "\n\n".join(("\n".join(lines), "\n".join(next_lines)))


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
