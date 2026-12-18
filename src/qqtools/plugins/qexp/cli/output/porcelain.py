"""Pure Porcelain-family output contracts (`ps`, `why`, guarded bulk mutations, multi-wait)."""

from __future__ import annotations

import re
import shlex
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any

from .components import cue_line, format_progress_bar, format_project_header, spinner_frame
from .core import OutputContract, OutputKind
from .primitives import (
    _EM_DASH,
    _display_width,
    _format_bounded_list,
    _format_duration,
    _mapping,
    _pad,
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
    is_ascii_mode,
    name_mismatch_repair_lines,
    task_action,
)
from .style import (
    CYAN,
    GREEN,
    style_bold,
    style_bold_state,
    style_continuation,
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


def _style_project_header(
    header: str,
    *,
    color: bool,
    width: int = 120,
    ascii_mode: bool = False,
    elide: bool = True,
) -> str:
    return format_project_header(header, width=width, color=color, wrap=color, ascii_mode=ascii_mode, elide=elide)


def _gpu_slot_lines(
    slots: Sequence[Mapping[str, Any]],
    *,
    color: bool = False,
    width: int = 120,
    ascii_mode: bool = False,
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
    busy_label = "busy" if ascii_mode else "● busy"
    free_label = "free" if ascii_mode else "○ free"
    busy_width = _display_width(busy_label)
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
            status = style_text(busy_label, CYAN, color=color)
            full_tid = _sanitize(tid)
            prefix_width = 4 + _display_width(gid_col) + 2 + busy_width + 2
            available = width - 1 - prefix_width
            display_tid = (
                full_tid if available <= 0 or _display_width(full_tid) <= available else format_task_chip(full_tid)
            )
            lines.append(f"    {gid_col}  {status}  {display_tid}")
        else:
            status = style_text(free_label, GREEN, color=color)
            lines.append(f"    {gid_col}  {status}{ext_tag}")
    return lines


def _machine_header_lines(
    machine: Mapping[str, Any],
    *,
    color: bool,
    bound_name: str | None = None,
    width: int = 120,
    ascii_mode: bool = False,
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
        *_gpu_slot_lines(machine.get("gpu_slots") or (), color=color, width=width, ascii_mode=ascii_mode),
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


_V3_PROGRESS_RE = re.compile(r"^(.+?) · (<100%|\d+%) · (.+?)(?: · (.+))?$")
_V12_PROGRESS_RE = re.compile(r"^(.+?) · (.+?) \((\d+(?:\.\d+)?)%\)(?: · (.+))?$")
_LEGACY_PROGRESS_RE = re.compile(r"^(.+?) \((\d+(?:\.\d+)?)%\)$")
_SECTION_GLYPHS = {
    "running": "● ",
    "queued": "◌ ",
    "blocked": "◇ ",
    "failed": "✕ ",
}


def _parse_progress_note(
    note: str,
) -> tuple[str, str, float | None, str | None, str | None, str | None]:
    """Parse a summary progress note into (kind, head, percent, pct_text, count_or_rest, rest)."""
    match = _V3_PROGRESS_RE.match(note)
    if match:
        stage, pct_text, count, rest = match.groups()
        percent = 99.9 if pct_text == "<100%" else float(pct_text[:-1])
        return ("bar", stage, percent, pct_text, count, rest)
    match = _V12_PROGRESS_RE.match(note)
    if match:
        stage, count, pct_raw, rest = match.groups()
        pct_text = "100%" if pct_raw == "100.0" else f"{pct_raw}%"
        return ("bar", stage, float(pct_raw), pct_text, count, rest)
    match = _LEGACY_PROGRESS_RE.match(note)
    if match:
        label, pct_raw = match.groups()
        pct_text = "100%" if pct_raw == "100.0" else f"{pct_raw}%"
        return ("bar_legacy", label, float(pct_raw), pct_text, None, None)
    if note == "unavailable" or note.startswith("unavailable ("):
        return ("unavailable", note, None, None, None, None)
    if " · " in note:
        stage, _, rest = note.partition(" · ")
        return ("stage_only", stage, None, None, rest, None)
    return ("plain", note, None, None, None, None)


def _cap_group_label(group_raw: str, *, width: int) -> str:
    if not group_raw:
        return ""
    label = f"[{group_raw}]"
    if width >= 100:
        return label
    cap = min(24, max(12, width // 4))
    if _display_width(label) <= cap:
        return label
    inner_cap = max(1, cap - 2)
    return f"[{_truncate_text(group_raw, inner_cap)[0]}]"


def _extract_task_note(task: Mapping[str, Any], *, phase: str) -> str:
    raw_note = _sanitize(task.get("note"), empty="")
    if phase == "failed":
        code = task.get("exit_code")
        prefix = f"exit {code}" if code is not None else "failed"
        reason = _sanitize(task.get("reason") or task.get("note"), empty="")
        return f"{prefix}: {reason}" if reason and reason != prefix else prefix
    if phase == "blocked" and task.get("depends_on_task_ids"):
        return f"waiting on {task['depends_on_task_ids'][0]}"
    if phase == "queued" and task.get("paused") is True:
        return "paused"
    if phase == "queued" and task.get("group_dispatch_paused") is True:
        return "group dispatch paused"
    if phase == "queued" and not raw_note:
        return "waiting for capacity"
    return raw_note


def _style_plain_note(note: str, *, phase: str, task: Mapping[str, Any], color: bool) -> str:
    if not color or not note:
        return note
    if phase == "failed":
        return style_error(note, color=True)
    if phase == "queued":
        if task.get("paused") is True or task.get("group_dispatch_paused") is True:
            return style_warning(note, color=True)
        if note in {"waiting for capacity", "pending (not started)"}:
            return style_dim(note, color=True)
    if phase == "blocked" and note.startswith("waiting on "):
        return f"{style_dim('waiting on ', color=True)}{note[len('waiting on ') :]}"
    return note


def _format_note_line2(
    note: str,
    *,
    phase: str,
    task: Mapping[str, Any],
    color: bool,
    ascii_mode: bool,
    width: int,
) -> str:
    conn = "->" if ascii_mode else "↳"
    styled_conn = style_dim(conn, color=color)
    budget = max(1, width - 5 - _display_width(conn) - 1)
    if phase in {"failed", "blocked", "queued"}:
        kind, head, percent, pct_text, count_or_rest, rest = ("plain", note, None, None, None, None)
    else:
        kind, head, percent, pct_text, count_or_rest, rest = _parse_progress_note(note)

    if kind == "bar" and percent is not None:
        bar = format_progress_bar(percent, color=color, ascii_mode=ascii_mode, pct_text=pct_text)
        norm_pct = "100%" if pct_text == "100.0%" else (pct_text or "")
        bar_plain_w = 10 + 2 + 1 + max(5, _display_width(norm_pct))
        stage_w = _display_width(head)
        count = count_or_rest or ""
        fixed_w = stage_w + 2 + bar_plain_w + 2 + _display_width(count)
        if fixed_w <= budget:
            styled_stage = style_text(head, CYAN, color=color)
            base = f"{styled_stage}  {bar}  {count}"
            if rest:
                rem = budget - fixed_w
                if rem >= 5:
                    rest_trunc = _truncate_text(rest, rem - 4)[0]
                    base += f"  {style_dim(f'· {rest_trunc}', color=color)}"
            return f"    {styled_conn} {base}"
        if stage_w + 2 + bar_plain_w <= budget:
            rem = budget - (stage_w + 2 + bar_plain_w + 2)
            count_trunc = _truncate_text(count, rem)[0] if rem >= 1 else ""
            styled_stage = style_text(head, CYAN, color=color)
            base = f"{styled_stage}  {bar}" + (f"  {count_trunc}" if count_trunc else "")
            return f"    {styled_conn} {base}"
        if bar_plain_w <= budget:
            return f"    {styled_conn} {bar}"
        return f"    {styled_conn} {_truncate_text(note, budget)[0]}"

    if kind == "bar_legacy" and percent is not None:
        bar = format_progress_bar(percent, color=color, ascii_mode=ascii_mode, pct_text=pct_text)
        norm_pct = "100%" if pct_text == "100.0%" else (pct_text or "")
        bar_plain_w = 10 + 2 + 1 + max(5, _display_width(norm_pct))
        if bar_plain_w + 2 + _display_width(head) <= budget:
            return f"    {styled_conn} {bar}  {head}"
        if bar_plain_w + 3 <= budget:
            label_trunc = _truncate_text(head, budget - bar_plain_w - 2)[0]
            return f"    {styled_conn} {bar}  {label_trunc}"
        if bar_plain_w <= budget:
            return f"    {styled_conn} {bar}"
        return f"    {styled_conn} {_truncate_text(note, budget)[0]}"

    if kind == "stage_only" and count_or_rest is not None:
        stage_w = _display_width(head)
        if stage_w + 2 < budget:
            rest_trunc = _truncate_text(count_or_rest, budget - stage_w - 2)[0]
            return f"    {styled_conn} {style_text(head, CYAN, color=color)}  {rest_trunc}"
        return f"    {styled_conn} {style_text(_truncate_text(head, budget)[0], CYAN, color=color)}"

    if kind == "unavailable":
        return f"    {styled_conn} {style_dim(_truncate_text(note, budget)[0], color=color)}"

    if phase == "blocked" and task.get("depends_on_task_ids"):
        return f"    {styled_conn} {_style_plain_note(note, phase=phase, task=task, color=color)}"
    truncated = _truncate_text(note, budget)[0]
    return f"    {styled_conn} {_style_plain_note(truncated, phase=phase, task=task, color=color)}"


def _render_metadata_block(
    *,
    res: str,
    res_w: int,
    machine: str,
    machine_w: int,
    group: str,
    group_w: int,
    elapsed: str,
    elapsed_w: int,
    color: bool,
    pad_trailing_elapsed: bool,
) -> str:
    parts: list[str] = [f"{res:<{res_w}}"]
    if machine_w > 0:
        parts.append(f"{machine:<{machine_w}}")
    if group_w > 0:
        padded_group = _pad(group, group_w)
        parts.append(style_dim(padded_group, color=color) if group else padded_group)
    if elapsed_w > 0:
        if elapsed:
            parts.append(style_dim(f"{elapsed:>{elapsed_w}}", color=color))
        elif pad_trailing_elapsed:
            parts.append(" " * elapsed_w)
    if not elapsed and not pad_trailing_elapsed:
        while parts and not parts[-1].strip():
            parts.pop()
    return "  ".join(parts)


def _render_task_section(
    tasks: Sequence[Mapping[str, Any]],
    *,
    now: datetime,
    color: bool,
    ascii_mode: bool,
    show_state: bool = False,
    width: int = 120,
) -> list[str]:
    if not tasks:
        return []
    prepared: list[dict[str, Any]] = []
    for task in tasks:
        tid = _sanitize(task.get("task_id"))
        name = _sanitize(task.get("name"), empty="")
        has_distinct_name = bool(name and name != tid and not tid.endswith(name))
        phase = _sanitize(task.get("phase"))
        res = _resource_label(task.get("lane"), task.get("requested_gpus"), task.get("requested_cpus"))
        raw_elapsed = _row_elapsed(task, now=now)
        elapsed = "" if raw_elapsed == _EM_DASH else raw_elapsed
        machine_label = _sanitize(task.get("claim_machine") or _placement_label(task.get("placement")), empty="")
        group_raw = _sanitize(task.get("group"), empty="") if _present(task.get("group")) else ""
        group_label = _cap_group_label(group_raw, width=width)
        note = _extract_task_note(task, phase=phase)
        parsed_kind = (
            ("plain" if phase in {"failed", "blocked", "queued"} else _parse_progress_note(note)[0]) if note else "none"
        )
        prepared.append(
            {
                "task": task,
                "tid": tid,
                "name": name,
                "has_distinct_name": has_distinct_name,
                "phase": phase,
                "res": res,
                "elapsed": elapsed,
                "machine": machine_label,
                "group": group_label,
                "note": note,
                "parsed_kind": parsed_kind,
            }
        )

    res_w = max(5, max(_display_width(r["res"]) for r in prepared))
    machine_w = max((_display_width(r["machine"]) for r in prepared), default=0)
    group_w = max((_display_width(r["group"]) for r in prepared), default=0)
    elapsed_w = max((_display_width(r["elapsed"]) for r in prepared), default=0)
    state_w = max((_display_width(r["phase"]) for r in prepared), default=0) if show_state else 0

    col_widths = [w for w in (res_w, machine_w, group_w, elapsed_w) if w > 0]
    meta_w = sum(col_widths) + 2 * (len(col_widths) - 1)
    max_tid_w = max(_display_width(r["tid"]) for r in prepared)
    prefix_w = max_tid_w + (2 + state_w if show_state else 0)
    max_line1_id_w = (width - 1) - 4 - meta_w
    name_budget = max_line1_id_w - prefix_w - 2
    meta_on_line2 = name_budget < 16

    if meta_on_line2:
        rendered_rows: list[str] = []
        for r in prepared:
            row_prefix_w = _display_width(r["tid"]) + (2 + state_w if show_state else 0)
            id_parts = [style_bold(r["tid"], color=color)]
            if show_state:
                id_parts.append(style_padded_state(r["phase"], state_w, color=color))
            if r["has_distinct_name"]:
                line1_name_budget = max(1, (width - 1) - 2 - row_prefix_w - 2)
                trunc_name, _ = _truncate_text(r["name"], line1_name_budget)
                id_parts.append(trunc_name)
            row_lines = ["  " + "  ".join(id_parts)]
            meta_str = _render_metadata_block(
                res=r["res"],
                res_w=res_w,
                machine=r["machine"],
                machine_w=machine_w,
                group=r["group"],
                group_w=group_w,
                elapsed=r["elapsed"],
                elapsed_w=elapsed_w,
                color=color,
                pad_trailing_elapsed=False,
            )
            row_lines.append(f"    {meta_str}")
            if r["note"]:
                row_lines.append(
                    _format_note_line2(
                        r["note"],
                        phase=r["phase"],
                        task=r["task"],
                        color=color,
                        ascii_mode=ascii_mode,
                        width=width,
                    )
                )
            rendered_rows.append("\n".join(row_lines))
        return rendered_rows

    for r in prepared:
        row_prefix_w = _display_width(r["tid"]) + (2 + state_w if show_state else 0)
        if r["has_distinct_name"]:
            row_name_budget = max(1, max_line1_id_w - row_prefix_w - 2)
            trunc_name, name_truncated = _truncate_text(r["name"], row_name_budget)
            r["trunc_name"] = trunc_name
            r["name_truncated"] = name_truncated
            r["actual_id_w"] = row_prefix_w + 2 + _display_width(trunc_name)
        else:
            r["trunc_name"] = ""
            r["name_truncated"] = False
            r["actual_id_w"] = row_prefix_w

    id_col_width = max(r["actual_id_w"] for r in prepared)
    can_one_line = all(
        r["parsed_kind"] in {"none", "plain"}
        and not r["name_truncated"]
        and (not r["note"] or 2 + id_col_width + 2 + meta_w + 2 + _display_width(r["note"]) <= width - 1)
        for r in prepared
    )

    rendered_rows = []
    for r in prepared:
        id_parts = [style_bold(r["tid"], color=color)]
        if show_state:
            id_parts.append(style_padded_state(r["phase"], state_w, color=color))
        if r["trunc_name"]:
            id_parts.append(r["trunc_name"])
        id_str = "  ".join(id_parts)
        pad_spaces = " " * max(0, id_col_width - r["actual_id_w"])
        padded_id = f"{id_str}{pad_spaces}"
        has_inline_note = bool(can_one_line and r["note"])
        meta_str = _render_metadata_block(
            res=r["res"],
            res_w=res_w,
            machine=r["machine"],
            machine_w=machine_w,
            group=r["group"],
            group_w=group_w,
            elapsed=r["elapsed"],
            elapsed_w=elapsed_w,
            color=color,
            pad_trailing_elapsed=has_inline_note,
        )
        line1 = f"  {padded_id}  {meta_str}"
        if has_inline_note:
            styled_note = _style_plain_note(r["note"], phase=r["phase"], task=r["task"], color=color)
            rendered_rows.append(f"{line1}  {styled_note}")
        elif r["note"]:
            line2 = _format_note_line2(
                r["note"],
                phase=r["phase"],
                task=r["task"],
                color=color,
                ascii_mode=ascii_mode,
                width=width,
            )
            rendered_rows.append(f"{line1}\n{line2}")
        else:
            rendered_rows.append(line1)
    return rendered_rows


def _settled_counts_summary(counts: Mapping[str, Any], *, include_failed: bool = True) -> str:
    keys = ("succeeded", "failed", "cancelled") if include_failed else ("succeeded", "cancelled")
    parts = [f"{counts[key]} {key}" for key in keys if isinstance(counts.get(key), int) and counts[key] > 0]
    return ", ".join(parts)


def format_ownership_label(ownership: Mapping[str, Any]) -> str:
    cancel_tag = " (cancel pending)" if ownership.get("cancellation_requested") else ""
    return f"unsupervised on {_sanitize(ownership.get('machine_name'))}{cancel_tag}"


def _ownership_cue_line(
    task_id: str,
    ownership: Mapping[str, Any],
    project: Any,
    presentation: Mapping[str, object],
    *,
    color: bool,
    ascii_mode: bool,
) -> str:
    label = format_ownership_label(ownership)
    att = ownership.get("attempt_id")
    if isinstance(att, str) and att:
        cmd = format_action(task_action("cancel", task_id, "--supersede-attempt", att), presentation, project=project)
        return cue_line(
            f"{style_dim(f'{label} — run ', color=color)}{cmd}", tone="advisory", color=color, ascii_mode=ascii_mode
        )
    return cue_line(style_dim(label, color=color), tone="advisory", color=color, ascii_mode=ascii_mode)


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
    ascii_mode = is_ascii_mode(presentation)
    details = bool(presentation.get("details"))
    proj_root = _sanitize(proj.get("project_root"))
    project_header = str(presentation.get("project_line") or f"Project: {proj_root}")
    blocks: list[str] = [
        _style_project_header(project_header, color=color, width=width, ascii_mode=ascii_mode, elide=not details)
    ]

    bound_name = proj.get("bound_machine_name")
    if show_machine_header:
        blocks.append(
            "\n".join(
                _machine_header_lines(machine, color=color, bound_name=bound_name, width=width, ascii_mode=ascii_mode)
            )
        )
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
        telemetry_unavailable = (
            not bool(item["telemetry_available"])
            if "telemetry_available" in item
            else item.get("status") not in {None, "available"}
        )
        if not busy and not telemetry_unavailable and pol == "prefer-clean":
            continue
        gpus_map = item.get("gpus") if isinstance(item.get("gpus"), Mapping) else {}
        readings = ", ".join(
            f"GPU {gid}: {(gpus_map.get(str(gid)) or {}).get('external_vram_mib')} MiB" for gid in busy
        )
        detail = (
            "unavailable"
            if telemetry_unavailable
            else (readings if readings else ("ignored" if pol == "ignore" else "clean"))
        )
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
            spinner_step = presentation.get("spinner_step")
            if phase == "running" and color and isinstance(spinner_step, int) and not isinstance(spinner_step, bool):
                glyph = spinner_frame(spinner_step, color=True, ascii_mode=ascii_mode)
                sec_lines = [f"{glyph} {style_bold_state(heading_text, phase, color=True)}"]
            else:
                if not ascii_mode:
                    heading_text = f"{_SECTION_GLYPHS.get(phase, '')}{heading_text}"
                sec_lines = [style_bold_state(heading_text, phase, color=color)]
            rendered_rows = _render_task_section(
                items,
                now=obs_now,
                color=color,
                ascii_mode=ascii_mode,
                show_state=False,
                width=width,
            )
            for item, row_text in zip(items, rendered_rows, strict=True):
                sec_lines.append(row_text)
                if phase == "running" and isinstance(item.get("ownership_observation"), Mapping):
                    sec_lines.append(
                        _ownership_cue_line(
                            str(item.get("task_id") or ""),
                            item["ownership_observation"],
                            proj["project_root"],
                            presentation,
                            color=color,
                            ascii_mode=ascii_mode,
                        )
                    )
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
        rendered_rows = _render_task_section(
            tasks,
            now=obs_now,
            color=color,
            ascii_mode=ascii_mode,
            show_state=True,
            width=width,
        )
        for item, row_text in zip(tasks, rendered_rows, strict=True):
            recent_lines.append(row_text)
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
        blocks.append(style_continuation(format_continuation(proj["continuation_command"], width=width), color=color))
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
    ascii_mode = is_ascii_mode(presentation)
    details = bool(presentation.get("details"))
    proj_root = presentation.get("project_root")
    project_header = str(presentation.get("project_line") or f"Project: {_sanitize(proj_root)}")
    lines = [_style_project_header(project_header, color=color, width=width, ascii_mode=ascii_mode, elide=not details)]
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
    body = [
        style_bold("Recent completed tasks (newest first):", color=color),
        *_render_task_section(
            items,
            now=obs_now,
            color=color,
            ascii_mode=ascii_mode,
            show_state=True,
            width=width,
        ),
    ]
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
    ascii_mode = is_ascii_mode(presentation)
    machine = result["machine"]
    projects = list(result["projects"])
    if not projects:
        blocks = [
            "\n".join(_machine_header_lines(machine, color=color, width=width, ascii_mode=ascii_mode)),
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
        rendered.append(
            style_continuation(format_continuation(presentation["continuation_command"], width=width), color=color)
        )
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
    ownership = raw_task.get("ownership_observation")
    if isinstance(ownership, Mapping):
        lines.append(f"Ownership:{' '}{format_ownership_label(ownership)}")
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
    if isinstance(ownership, Mapping) and isinstance(ownership.get("attempt_id"), str):
        actions = [task_action("cancel", task_id, "--supersede-attempt", ownership["attempt_id"]), show_details]
    elif phase in {"queued", "blocked"}:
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
        detail = (
            "   Queued. Check ready index recovery."
            if item.get("reason") == "queued_next_attempt_index_recovery"
            else ""
        )
        lines.append(f"  {label} {_sanitize(item['task_id'])}{detail}")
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
    unsupervised_cancel = next(
        (
            (str(i["task_id"]), str(i["ownership_observation"]["attempt_id"]))
            for i in accepted
            if action == "cancel"
            and i.get("task_id")
            and isinstance(i.get("ownership_observation"), Mapping)
            and isinstance(i["ownership_observation"].get("attempt_id"), str)
        ),
        None,
    )
    if action == "cancel" and changed_ids:
        first_id = changed_ids[0]
        show_cmd = format_action(task_action("show", first_id), presentation, project=project)
        cancel_cmd = format_action(task_action("cancel", first_id), presentation, project=project)
        next_lines.append(style_dim(f"Next: {show_cmd}", color=color))
        next_lines.append(style_dim(f"If you still want to cancel it, run: {cancel_cmd}", color=color))
    else:
        if unsupervised_cancel is not None:
            u_tid, u_att = unsupervised_cancel
            next_actions: list[tuple[str, ...]] = [task_action("cancel", u_tid, "--supersede-attempt", u_att), ("ps",)]
        elif action == "retry" and accepted:
            first_id = str(accepted[0]["task_id"])
            next_actions = (
                [task_action("logs", first_id, "-f"), ("clone", cancelled_ids[0])]
                if cancelled_ids
                else [task_action("logs", first_id, "-f"), ("ps",)]
            )
        elif action == "retry" and cancelled_ids:
            next_actions = [("clone", cancelled_ids[0]), ("ps",)]
        else:
            next_actions = [("ps",)]
        next_lines.append(
            style_dim(
                format_next(next_actions, current=(action,), presentation=presentation, project=project),
                color=color,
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
