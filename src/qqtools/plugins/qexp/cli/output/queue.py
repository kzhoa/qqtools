"""Pure terminal renderer and JSON validator for `qexp queue` ("小火车")."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .components import format_project_header, spinner_frame
from .core import OutputContract, OutputKind
from .primitives import (
    _EM_DASH,
    _cluster_width,
    _display_width,
    _format_duration,
    _graphemes,
    _mapping,
    _required_int,
    _required_mapping,
    _required_sequence,
    _sanitize,
    is_ascii_mode,
)
from .style import GREEN, YELLOW, style_bold, style_dim, style_text, style_warning

_DIM_MAGENTA = "\x1b[2;35m"


def _cell_width(text: str) -> int:
    return _display_width(text)


def _pad_cells(text: str, width: int) -> str:
    pad = width - _cell_width(text)
    return text + (" " * max(0, pad))


def _truncate_cells(text: str, limit: int, *, ascii_mode: bool = False) -> str:
    """Truncate non-copyable display text cleanly by Unicode cell width."""
    if limit <= 0:
        return ""
    if _cell_width(text) <= limit:
        return text
    ellipsis = "..." if ascii_mode else "…"
    ell_w = _cell_width(ellipsis)
    if limit <= ell_w:
        return ellipsis[:limit]
    target = limit - ell_w
    out: list[str] = []
    used = 0
    for cluster in _graphemes(text):
        w = _cluster_width(cluster)
        if used + w > target:
            break
        out.append(cluster)
        used += w
    return "".join(out) + ellipsis


def _suffix_elide_cells(text: str, limit: int, *, ascii_mode: bool = False) -> str:
    """Elide non-copyable GPU slot chip labels with leading `…` when needed (§5.2)."""
    if limit <= 0:
        return ""
    if _cell_width(text) <= limit:
        return text
    ellipsis = ".." if ascii_mode else "…"
    ell_w = _cell_width(ellipsis)
    if limit <= ell_w:
        return ellipsis[:limit]
    target = limit - ell_w
    kept: list[str] = []
    used = 0
    for cluster in reversed(_graphemes(text)):
        w = _cluster_width(cluster)
        if used + w > target:
            break
        kept.append(cluster)
        used += w
    kept.reverse()
    return ellipsis + "".join(kept)


def _center_cells(text: str, width: int, fill: str = " ") -> str:
    w = _cell_width(text)
    if w >= width:
        return text
    total_pad = width - w
    left = total_pad // 2
    right = total_pad - left
    return (fill * left) + text + (fill * right)


def _is_ascii_mode(presentation: Mapping[str, object]) -> bool:
    return is_ascii_mode(presentation)


def validate_queue(payload: Any) -> None:
    """Validate the canonical `schema_version: 1` payload for `qexp queue`."""
    data = _mapping(payload, "queue")
    schema_version = _required_int(data, "schema_version", "queue")
    if schema_version != 1:
        raise ValueError(f"queue.schema_version must be 1, got {schema_version!r}")
    if not isinstance(data.get("scheduling_model"), str) or not data["scheduling_model"]:
        raise ValueError("queue.scheduling_model must be a non-empty string")
    _required_sequence(data, "active_features", "queue")
    _required_mapping(data, "project", "queue")
    if not isinstance(data.get("observed_at"), str):
        raise ValueError("queue.observed_at must be a string")
    _required_mapping(data, "filters", "queue")
    completeness = data.get("completeness")
    if completeness not in {"complete", "partial"}:
        raise ValueError(f"queue.completeness must be complete or partial; got {completeness!r}")
    _required_mapping(data, "observation_budget", "queue")
    _required_mapping(data, "summary", "queue")
    _required_sequence(data, "machines", "queue")
    _required_sequence(data, "shared_pools", "queue")
    _required_sequence(data, "dependency_waiting", "queue")
    _required_sequence(data, "cpu_waiting", "queue")
    _required_sequence(data, "next_actions", "queue")


def _placement_tag(placement: object) -> str:
    if isinstance(placement, Mapping):
        mode = placement.get("mode")
        if mode == "group":
            return "group"
        if mode == "machines":
            machines = placement.get("machines")
            if isinstance(machines, Sequence) and not isinstance(machines, (str, bytes, bytearray)) and machines:
                return ",".join(_sanitize(item) for item in machines)
    return ""


def _candidate_meta_label(cand: Mapping[str, Any], *, sep: str, include_placement: bool = True) -> str:
    parts: list[str] = []
    rank = cand.get("queue_rank")
    if type(rank) is int:
        parts.append(f"#{rank}")
    if include_placement:
        ptag = _placement_tag(cand.get("placement"))
        if ptag:
            parts.append(ptag)
    return sep.join(parts)


def _machine_capacity_known(machine: Mapping[str, Any]) -> bool:
    return (
        machine.get("freshness") == "fresh"
        and machine.get("resource_freshness") == "fresh"
        and machine.get("capacity_known", True) is not False
    )


def _can_use_approach_a(
    payload: Mapping[str, Any],
    *,
    details: bool,
) -> bool:
    """Return whether guarded Approach A shared-track collapse preserves rank order safely."""
    if details:
        return False
    filters = payload.get("filters") or {}
    if filters.get("worker") is not None:
        return False
    shared_pools = payload.get("shared_pools") or []
    if not shared_pools or len(shared_pools) > 2:
        return False
    machines = payload.get("machines") or []
    machine_map = {m["machine_name"]: m for m in machines if isinstance(m, Mapping) and m.get("machine_name")}
    all_collapsed_ids = {str(t["task_id"]) for pool in shared_pools for t in (pool.get("tasks") or ())}
    for pool in shared_pools:
        eligible = list(pool.get("eligible_machines") or ())
        if len(eligible) <= 1:
            return False
        if not all(name in machine_map for name in eligible):
            return False
        pool_task_ids = [t["task_id"] for t in pool.get("tasks") or ()]
        if not pool_task_ids:
            return False
        pool_task_set = set(pool_task_ids)
        reference_sig: list[tuple[str, str, str, bool]] | None = None
        for name in eligible:
            m = machine_map[name]
            if not _machine_capacity_known(m):
                return False
            if m.get("gather") is not None:
                return False
            gpu_cands = [c for c in m.get("waiting_candidates") or () if c.get("lane") == "gpu"]
            # Collapsing shared tasks to the bottom is only rank-faithful when no uncollapsed
            # machine-pinned GPU task sits AFTER a collapsed shared task on that machine.
            seen_collapsed = False
            for c in gpu_cands:
                if str(c.get("task_id")) in all_collapsed_ids:
                    seen_collapsed = True
                elif seen_collapsed:
                    return False
            shared_cands = [c for c in gpu_cands if c.get("task_id") in pool_task_set]
            sig = [
                (
                    str(c.get("task_id")),
                    str(c.get("admission_role") or ""),
                    str(c.get("reason") or ""),
                    bool(c.get("paused")),
                )
                for c in shared_cands
            ]
            if len(sig) != len(pool_task_ids):
                return False
            if reference_sig is None:
                reference_sig = sig
            elif sig != reference_sig:
                return False
    return True


def _human_reason(
    cand: Mapping[str, Any],
    machine: Mapping[str, Any],
    *,
    compact: bool = False,
    ascii_mode: bool = False,
) -> str:
    reason = str(cand.get("reason") or "unresolved")
    req = int(cand.get("requested_gpus") or 0)
    unres = len(machine.get("unreserved_gpu_ids") or ())
    machine_name = _sanitize(machine.get("machine_name"), empty="machine")
    sep = " - " if ascii_mode else " · "

    if cand.get("paused") is True or reason == "task_paused":
        return "paused" if compact else "task paused"
    if reason == "first_observed_candidate":
        return "ready" if compact else f"ready{sep}first observed candidate"
    if reason == "queued":
        return "queued"
    if reason in {"waiting_gpus", "hol_waiting_gpus"}:
        if compact:
            return f"needs {req}{sep}{unres} unreserved" if unres > 0 else "waiting for GPUs"
        if unres == 0:
            return "waiting for unreserved GPUs"
        return f"needs {req} GPUs{sep}{unres} unreserved"
    if reason in {"waiting_cpus", "hol_waiting_cpus"}:
        return "waiting for CPUs" if compact else "waiting for unreserved CPU slots"
    if reason == "external_vram_hold":
        ext_slots = [
            str(s.get("gpu_id")) for s in machine.get("gpu_slots") or () if s.get("state") == "unreserved_external_vram"
        ]
        gpu_text = ",".join(ext_slots) if ext_slots else "?"
        return f"ext-vram on GPU {gpu_text}" if compact else f"waiting{sep}external VRAM on GPU(s) {gpu_text}"
    if reason == "infeasible_width":
        req_c = int(cand.get("requested_cpus") or 0)
        if cand.get("lane") == "cpu" or (req == 0 and req_c > 0):
            return (
                f"needs {req_c}C{sep}exceeds limit"
                if compact
                else f"needs {req_c} CPUs{sep}exceeds {machine_name} capacity/limit"
            )
        return (
            f"needs {req}G{sep}exceeds limit"
            if compact
            else f"needs {req} GPUs{sep}exceeds {machine_name} capacity/limit"
        )
    if reason == "group_gpu_limit":
        used_g = cand.get("group_used_gpus")
        limit_g = cand.get("gpu_limit_gpus")
        if type(used_g) is int and type(limit_g) is int:
            return (
                f"group GPU limit ({used_g}/{limit_g})"
                if compact
                else f"group GPU limit ({used_g}/{limit_g} on {machine_name})"
            )
        return "group GPU limit" if compact else f"group GPU limit on {machine_name}"
    if reason == "waiting_on_dependency":
        return "waiting on dependency"
    if reason == "dependency_pending":
        return "checking dependencies"
    if reason == "group_paused":
        return "group paused"
    if reason == "borrow_waiting_primary":
        return f"borrow{sep}waiting primary" if compact else f"borrow{sep}waiting for primary work"
    if reason == "held_by_gather":
        holder = _sanitize(cand.get("held_by_task_id"), empty="")
        return f"held_by_gather ({holder})" if holder else "held_by_gather"
    if reason == "machine_unavailable":
        if machine.get("freshness") != "fresh":
            state = _sanitize(machine.get("freshness"), empty="unavailable")
            return f"agent {state}"
        res_state = _sanitize(machine.get("resource_freshness"), empty="unavailable")
        return f"gpu {res_state}"
    return "observation incomplete / unresolved"


def _group_consecutive_slots(slots: Sequence[Mapping[str, Any]]) -> list[tuple[Mapping[str, Any], int]]:
    """Merge consecutive slots ONLY when they share the same non-null reservation_id."""
    if not slots:
        return []
    grouped: list[tuple[Mapping[str, Any], int]] = []
    for slot in slots:
        res_id = slot.get("reservation_id")
        state = slot.get("state")
        if (
            grouped
            and state == "reserved_this_project"
            and isinstance(res_id, str)
            and res_id
            and grouped[-1][0].get("state") == "reserved_this_project"
            and grouped[-1][0].get("reservation_id") == res_id
        ):
            prev_slot, prev_span = grouped[-1]
            grouped[-1] = (prev_slot, prev_span + 1)
        else:
            grouped.append((slot, 1))
    return grouped


def _render_slot_bar(
    slots: Sequence[Mapping[str, Any]],
    *,
    cell_width: int,
    compact_unres: bool,
    ascii_mode: bool,
    color: bool,
    highlight_ids: frozenset[str],
    resource_freshness: str = "fresh",
    capacity_known: bool = True,
) -> str:
    """Render physical GPU slots into a horizontal bar preserving non-contiguous order."""
    if not slots:
        if resource_freshness != "fresh" or not capacity_known:
            inner_w = max(2, cell_width - 2)
            return style_dim(f"[{_center_cells('?', inner_w)}]", color=color)
        return style_dim("[ no GPUs ]", color=color)

    dash = "-" if ascii_mode else "─"
    groups = _group_consecutive_slots(slots)
    chips: list[str] = []
    for slot, span in groups:
        state = str(slot.get("state") or "unknown")
        total_w = cell_width * span
        inner_w = max(2, total_w - 2)
        res_id = slot.get("reservation_id")
        is_highlighted = isinstance(res_id, str) and res_id in highlight_ids

        if state == "reserved_this_project":
            raw_label = _sanitize(slot.get("task_name") or slot.get("task_id"), empty="task")
            max_lbl = max(1, inner_w - 2) if inner_w >= 4 else inner_w
            lbl = _suffix_elide_cells(raw_label, max_lbl, ascii_mode=ascii_mode)
            if span > 1 and inner_w >= _cell_width(lbl) + 4:
                body = _center_cells(f" {lbl} ", inner_w, fill=dash)
            else:
                body = _center_cells(lbl, inner_w, fill=" ")
            chip = f"[{body}]"
            if color:
                chip = (
                    style_bold(style_text(chip, GREEN, color=True), color=True)
                    if is_highlighted
                    else style_text(chip, GREEN, color=True)
                )
        elif state == "claiming_this_project":
            lbl = _truncate_cells("claiming" if inner_w >= 8 else "clm", inner_w, ascii_mode=ascii_mode)
            chip = f"[{_center_cells(lbl, inner_w)}]"
            if color:
                chip = style_text(chip, YELLOW, color=True)
        elif state == "draining":
            lbl = _truncate_cells("draining" if inner_w >= 8 else "drn", inner_w, ascii_mode=ascii_mode)
            chip = f"[{_center_cells(lbl, inner_w)}]"
            if color:
                chip = style_warning(chip, color=True)
        elif state == "reserved_other_project":
            lbl = _truncate_cells("other-proj" if inner_w >= 10 else "other", inner_w, ascii_mode=ascii_mode)
            chip = f"[{_center_cells(lbl, inner_w)}]"
            if color:
                chip = style_text(chip, _DIM_MAGENTA, color=True)
        elif state == "reserved_unattributed":
            lbl = _truncate_cells("reserved" if inner_w >= 8 else "res", inner_w, ascii_mode=ascii_mode)
            chip = f"[{_center_cells(lbl, inner_w)}]"
            if color:
                chip = style_dim(chip, color=True)
        elif state == "unreserved_external_vram":
            lbl = _truncate_cells("ext-vram" if inner_w >= 8 else "vram", inner_w, ascii_mode=ascii_mode)
            chip = f"[{_center_cells(lbl, inner_w)}]"
            if color:
                chip = style_warning(chip, color=True)
        elif state == "unreserved":
            lbl = "--" if compact_unres or inner_w < 5 else "unres"
            chip = f"[{_center_cells(lbl, inner_w)}]"
            if color:
                chip = style_dim(chip, color=True)
        else:
            chip = f"[{_center_cells('?', inner_w)}]"
            if color:
                chip = style_dim(chip, color=True)
        chips.append(chip)
    return "".join(chips)


def _format_carriage(
    cand: Mapping[str, Any],
    *,
    ascii_mode: bool,
    show_shared_marker: bool,
    max_name_cells: int = 24,
) -> str:
    """Format one waiting carriage `[ <full_task_id> <name> <N>G ]` never truncating Task ID."""
    tid = _sanitize(cand.get("task_id"), empty="?")
    raw_name = _sanitize(cand.get("name"), empty="")
    name = _truncate_cells(raw_name, max_name_cells, ascii_mode=ascii_mode) if raw_name else ""
    req_gpus = int(cand.get("requested_gpus") or 0)
    req_cpus = int(cand.get("requested_cpus") or 0)
    width_tok = f"{req_gpus}G" if req_gpus > 0 else f"{req_cpus}C"
    shared_mark = (" <-> " if ascii_mode else " ↔ ") if show_shared_marker and cand.get("shared") else ""
    gather_mark = ("[*] " if ascii_mode else "◆ ") if cand.get("is_gather_target") else ""
    parts = [tid]
    if name and name != tid:
        parts.append(name)
    parts.append(width_tok)
    if cand.get("paused") is True:
        parts.append("paused")
    body = " ".join(parts)
    if shared_mark:
        return f"[ {gather_mark}{body}{shared_mark.rstrip()} ]"
    return f"[ {gather_mark}{body} ]"


def _visible_gpu_waiting(gpu_waiting: Sequence[Mapping[str, Any]], limit: int) -> tuple[list[Mapping[str, Any]], int]:
    if len(gpu_waiting) <= limit:
        return list(gpu_waiting), 0
    shown = list(gpu_waiting[:limit])
    if not any(c.get("is_gather_target") for c in shown):
        for cand in gpu_waiting[limit:]:
            if cand.get("is_gather_target"):
                shown.append(cand)
                break
    return shown, max(0, len(gpu_waiting) - len(shown))


def _render_gather_lines(
    machine: Mapping[str, Any],
    *,
    indent: str,
    sep: str,
    group_filter: object,
    color: bool,
) -> list[str]:
    gather = machine.get("gather")
    if not isinstance(gather, Mapping):
        return []
    req = int(gather.get("requested_gpus") or 0)
    usable = int(gather.get("usable_unreserved_gpus") or 0)
    usable_text = "capacity unresolved" if gather.get("state") == "unresolved" else f"{usable} usable"
    g_group = gather.get("group_name")
    if group_filter is not None and g_group != group_filter:
        grp_label = _sanitize(g_group, empty="other group")
        line = f"Gathering (this Project{sep}group {grp_label}){sep}needs {req} GPUs{sep}{usable_text}"
    else:
        line = f"Gathering (this Project){sep}needs {req} GPUs{sep}{usable_text}"
    out = [f"{indent}{style_warning(line, color=color)}"]
    if gather.get("has_other_project_reservations"):
        note = "Other Projects' primary work may still use unreserved capacity."
        out.append(f"{indent}{style_dim(note, color=color)}")
    return out


def _max_age_text(machines: Sequence[Mapping[str, Any]]) -> str:
    ages = [m["age_seconds"] for m in machines if isinstance(m.get("age_seconds"), int)]
    if not ages:
        return ""
    max_age = max(ages)
    return f"observed {_format_duration(max_age)} ago"


def _idle_job_badge(machine: Mapping[str, Any]) -> str:
    idle = machine.get("idle_job")
    if not isinstance(idle, Mapping) or not idle.get("observable"):
        return ""
    state = idle.get("state")
    if state not in {"running", "stopping", "blocked"}:
        return ""
    if idle.get("training_admission_impact") == "may_block":
        return f"idle-job: {state} (may block admission)"
    return f"idle-job: {state}"


def _reserved_ratio_text(machine: Mapping[str, Any]) -> str:
    if machine.get("freshness") != "fresh":
        state = _sanitize(machine.get("freshness"), empty="unknown")
        return f"agent {state}"
    if machine.get("resource_freshness") != "fresh":
        res_state = _sanitize(machine.get("resource_freshness"), empty="unknown")
        return f"gpu {res_state}"
    if machine.get("capacity_known", True) is False:
        return "gpu capacity unknown"
    vis = set(machine.get("visible_gpu_ids") or ())
    res = set(machine.get("reserved_gpu_ids") or ())
    draining = len(machine.get("draining_gpu_ids") or ())
    base = f"{len(vis & res)}/{len(vis)} reserved"
    if draining > 0:
        base += f" (+{draining} draining)"
    return base


def _render_machine_details(machine: Mapping[str, Any], *, indent: str, color: bool) -> list[str]:
    lines: list[str] = []
    vis = machine.get("visible_gpu_ids") or []
    res = machine.get("reserved_gpu_ids") or []
    unres = machine.get("unreserved_gpu_ids") or []
    drn = machine.get("draining_gpu_ids") or []
    lines.append(
        style_dim(
            f"{indent}gpus: visible={vis} reserved={res} unreserved={unres} draining={drn}",
            color=color,
        )
    )
    buckets = machine.get("matched_buckets")
    if isinstance(buckets, Sequence) and not isinstance(buckets, (str, bytes)) and buckets:
        parts = []
        for b in buckets:
            if isinstance(b, Mapping):
                bkey = _sanitize(b.get("bucket_key"), empty="?")
                parts.append(f"{bkey}(r{b.get('revision', 0)},{b.get('entry_count', 0)})")
        if parts:
            lines.append(style_dim(f"{indent}ready_v3: {', '.join(parts)}", color=color))
    warnings = machine.get("warnings") or []
    if warnings:
        lines.append(style_warning(f"{indent}warnings: {', '.join(str(w) for w in warnings)}", color=color))
    return lines


def queue_has_active_work(payload: Mapping[str, Any] | None) -> bool:
    """Return True when the selected Project has a confirmed active GPU reservation.

    Machine-wide CPU-lane occupancy in ``schema_version: 1`` aggregates all Projects and
    provisional claims, so it is intentionally excluded to prevent false-positive animation.
    """
    if not isinstance(payload, Mapping):
        return False
    for machine in payload.get("machines") or ():
        if not isinstance(machine, Mapping):
            continue
        for slot in machine.get("gpu_slots") or ():
            if isinstance(slot, Mapping) and slot.get("state") == "reserved_this_project":
                return True
    return False


def render_queue(payload: Mapping[str, Any], presentation: Mapping[str, object]) -> str:
    """Render `qexp queue` responsively for 120-col, 80-col, <70-col, ASCII, and NO_COLOR."""
    width = int(presentation.get("terminal_width") or presentation.get("width") or 120)
    color = bool(presentation.get("color", False))
    ascii_mode = _is_ascii_mode(presentation)
    details = bool(presentation.get("details", False))
    project_line = presentation.get("project_line")
    stale_banner = presentation.get("stale_banner")
    watch_interval = presentation.get("watch_interval")
    raw_highlights = presentation.get("highlight_reservation_ids") or ()
    highlight_ids = frozenset(str(item) for item in raw_highlights)

    lines: list[str] = []
    if isinstance(stale_banner, str) and stale_banner:
        lines.append(style_warning(stale_banner, color=color))

    if isinstance(project_line, str) and project_line:
        lines.append(
            format_project_header(
                project_line, width=width, color=color, wrap=color, ascii_mode=ascii_mode, elide=not details
            )
        )
    else:
        proj_path = _sanitize((payload.get("project") or {}).get("path"), empty="")
        if proj_path:
            lines.append(
                format_project_header(
                    f"Project: {proj_path}",
                    width=width,
                    color=color,
                    wrap=color,
                    ascii_mode=ascii_mode,
                    elide=not details,
                )
            )

    completeness = payload.get("completeness")
    group_filter = (payload.get("filters") or {}).get("group")
    summary = payload.get("summary") or {}
    machines: list[Mapping[str, Any]] = list(payload.get("machines") or ())
    shared_pools: list[Mapping[str, Any]] = list(payload.get("shared_pools") or ())
    dependency_waiting: list[Mapping[str, Any]] = list(payload.get("dependency_waiting") or ())
    cpu_waiting: list[Mapping[str, Any]] = list(payload.get("cpu_waiting") or ())
    next_actions: list[str] = [str(a) for a in (payload.get("next_actions") or ())]

    sep = " - " if ascii_mode else " · "
    arrow = "<==" if ascii_mode else "◀═"
    couple = "==" if ascii_mode else "══"
    front_arrow = "<" if ascii_mode else "◀"
    em_dash = "-" if ascii_mode else _EM_DASH

    # Header line.
    m_count = int(summary.get("machine_count") or 0)
    res_g = int(summary.get("reserved_visible_gpus") or 0)
    vis_g = int(summary.get("visible_gpus") or 0)
    queued_n = int(summary.get("queued_tasks") or 0)
    age_text = _max_age_text(machines)
    partial_tag = " [partial]" if completeness == "partial" else ""
    all_capacity_unknown = bool(machines) and not any(_machine_capacity_known(m) for m in machines)
    gpu_hdr_long = "GPUs unknown" if all_capacity_unknown else f"{res_g}/{vis_g} GPUs reserved"
    gpu_hdr_short = "GPUs unknown" if all_capacity_unknown else f"{res_g}/{vis_g} GPUs"

    if width >= 100:
        left_hdr = (
            f"{style_bold('QUEUE', color=color)}    "
            f"{m_count} machine{'s' if m_count != 1 else ''}{sep}"
            f"{gpu_hdr_long}{sep}{queued_n} queued{partial_tag}"
        )
        right_hdr = style_dim(age_text, color=color) if age_text else ""
        gap = max(
            2,
            width
            - _cell_width(
                f"QUEUE    {m_count} machine{'s' if m_count != 1 else ''}{sep}{gpu_hdr_long}{sep}{queued_n} queued{partial_tag}"
            )
            - _cell_width(age_text),
        )
        lines.append(f"{left_hdr}{' ' * gap}{right_hdr}".rstrip())
    elif width >= 70:
        left_plain = f"Queue{sep}{gpu_hdr_long}{sep}{queued_n} queued{partial_tag}"
        short_age = age_text.removeprefix("observed ")
        gap = max(2, width - _cell_width(left_plain) - _cell_width(short_age))
        lines.append(
            f"{style_bold('Queue', color=color)}{left_plain[5:]}{' ' * gap}{style_dim(short_age, color=color)}".rstrip()
        )
    else:
        lines.append(f"{style_bold('Queue', color=color)}{sep}{gpu_hdr_short}{sep}{queued_n} queued{partial_tag}")

    if not machines:
        lines.append("")
        lines.append("No registered machines in this Project.")
        if next_actions:
            lines.append("")
            lines.append(style_dim(f"Next:  {next_actions[0]}", color=color))
        return "\n".join(lines)

    use_approach_a = _can_use_approach_a(payload, details=details)
    collapsed_shared_ids: set[str] = set()
    if use_approach_a:
        for pool in shared_pools:
            for t in pool.get("tasks") or ():
                collapsed_shared_ids.add(str(t["task_id"]))

    max_gpus = max((len(m.get("gpu_slots") or ()) for m in machines), default=0)
    name_col = max(6, max((_cell_width(_sanitize(m.get("machine_name"), empty="")) for m in machines), default=6)) + 2

    if width >= 100:
        lines.append("")
        non_empty_id_lists = [
            [s.get("gpu_id") for s in (m.get("gpu_slots") or ())] for m in machines if m.get("gpu_slots")
        ]
        shared_physical_ids: list[Any] | None = None
        if (
            non_empty_id_lists
            and len(non_empty_id_lists) == len(machines)
            and all(ids == non_empty_id_lists[0] for ids in non_empty_id_lists)
            and 0 < len(non_empty_id_lists[0]) <= 4
        ):
            shared_physical_ids = non_empty_id_lists[0]
        if shared_physical_ids is not None:
            slot_w = 10
            gpu_hdr = "".join(_pad_cells(f"GPU {gid}", slot_w) for gid in shared_physical_ids)
            lines.append(
                style_dim(
                    f"{' ' * name_col}{gpu_hdr}  WAITING  {front_arrow} rank order (first-fit)",
                    color=color,
                )
            )
            lines.append("")
        for idx, machine in enumerate(machines):
            m_name = _sanitize(machine.get("machine_name"), empty="?")
            slots = machine.get("gpu_slots") or ()
            res_freshness = str(machine.get("resource_freshness") or "fresh")
            cap_known = machine.get("capacity_known", True) is not False
            gpu_waiting = [
                c
                for c in machine.get("waiting_candidates") or ()
                if c.get("lane") == "gpu" and str(c.get("task_id")) not in collapsed_shared_ids
            ]
            ext_blockers = list(machine.get("external_blockers") or ())
            badge = _idle_job_badge(machine)
            is_wide_host = len(slots) > 4

            if not is_wide_host:
                slot_w = 10
                if shared_physical_ids is None and slots:
                    per_hdr = "".join(_pad_cells(f"GPU {s.get('gpu_id')}", slot_w) for s in slots)
                    lines.append(style_dim(f"{' ' * name_col}{per_hdr}", color=color))
                bar = _render_slot_bar(
                    slots,
                    cell_width=slot_w,
                    compact_unres=False,
                    ascii_mode=ascii_mode,
                    color=color,
                    highlight_ids=highlight_ids,
                    resource_freshness=res_freshness,
                    capacity_known=cap_known,
                )
                bar_pad_w = max(1, max_gpus) * slot_w
                actual_bar_w = (
                    max(1, len(slots)) * slot_w
                    if slots
                    else (slot_w if (res_freshness != "fresh" or not cap_known) else _cell_width("[ no GPUs ]"))
                )
                bar_pad = " " * max(0, bar_pad_w - actual_bar_w)
                prefix = _pad_cells(m_name, name_col)
                if gpu_waiting:
                    shown_waiting, more_waiting = _visible_gpu_waiting(gpu_waiting, 3)
                    head = shown_waiting[0]
                    car = _format_carriage(head, ascii_mode=ascii_mode, show_shared_marker=not use_approach_a)
                    lines.append(f"{style_bold(prefix, color=color)}{bar}{bar_pad}  {arrow} {car}")
                    sub_indent = " " * (name_col + bar_pad_w + 2 + _cell_width(arrow) + 1)
                    meta = _candidate_meta_label(head, sep=sep)
                    reason_txt = _human_reason(head, machine, compact=False, ascii_mode=ascii_mode)
                    sub_txt = f"{meta}{sep}{reason_txt}" if meta else reason_txt
                    lines.append(f"{sub_indent}{style_dim(sub_txt, color=color)}")
                    for extra_cand in shown_waiting[1:]:
                        ecar = _format_carriage(
                            extra_cand, ascii_mode=ascii_mode, show_shared_marker=not use_approach_a
                        )
                        ereason = _human_reason(extra_cand, machine, compact=False, ascii_mode=ascii_mode)
                        emeta = _candidate_meta_label(extra_cand, sep=sep)
                        esub = f"{emeta}{sep}{ereason}" if emeta else ereason
                        lines.append(f"{sub_indent}{arrow} {ecar}  {style_dim(esub, color=color)}")
                    if more_waiting > 0:
                        lines.append(style_dim(f"{sub_indent}+{more_waiting} more queued", color=color))
                else:
                    ratio = _reserved_ratio_text(machine)
                    lines.append(f"{style_bold(prefix, color=color)}{bar}{bar_pad}  {style_dim(ratio, color=color)}")
            else:
                # > 4 GPUs/host: two-line sub-layout (§5.2.2)
                slot_w = 9
                bar = _render_slot_bar(
                    slots,
                    cell_width=slot_w,
                    compact_unres=False,
                    ascii_mode=ascii_mode,
                    color=color,
                    highlight_ids=highlight_ids,
                    resource_freshness=res_freshness,
                    capacity_known=cap_known,
                )
                ratio = _reserved_ratio_text(machine)
                prefix = _pad_cells(m_name, name_col)
                lines.append(f"{style_bold(prefix, color=color)}{bar}  {style_dim(ratio, color=color)}")
                indent = " " * name_col
                shown_waiting, more_waiting = _visible_gpu_waiting(gpu_waiting, 4)
                for cand in shown_waiting:
                    car = _format_carriage(cand, ascii_mode=ascii_mode, show_shared_marker=not use_approach_a)
                    meta = _candidate_meta_label(cand, sep=sep)
                    reason_txt = _human_reason(cand, machine, compact=False, ascii_mode=ascii_mode)
                    sub_txt = f"{meta}{sep}{reason_txt}" if meta else reason_txt
                    lines.append(f"{indent}{arrow} {car}  {style_dim(sub_txt, color=color)}")
                if more_waiting > 0:
                    lines.append(style_dim(f"{indent}+{more_waiting} more queued", color=color))

            indent = " " * name_col
            lines.extend(_render_gather_lines(machine, indent=indent, sep=sep, group_filter=group_filter, color=color))
            if badge:
                lines.append(f"{indent}{style_warning(badge, color=color)}")
            for blk in ext_blockers[:2]:
                grp = _sanitize(blk.get("group_name"), empty="ungrouped")
                blk_reason = _human_reason(blk, machine, compact=True, ascii_mode=ascii_mode)
                lines.append(
                    style_warning(
                        f"{indent}external ahead: {blk['task_id']} ({grp}, {blk.get('requested_gpus', 0)}G, {blk_reason})",
                        color=color,
                    )
                )
            if details:
                lines.extend(_render_machine_details(machine, indent=indent, color=color))
            if idx + 1 < len(machines):
                lines.append("")

    elif width >= 70:
        # 80-column wrapped waiting line (§5.2.3)
        lines.append("")
        for machine in machines:
            m_name = _sanitize(machine.get("machine_name"), empty="?")
            slots = machine.get("gpu_slots") or ()
            bar = _render_slot_bar(
                slots,
                cell_width=6,
                compact_unres=True,
                ascii_mode=ascii_mode,
                color=color,
                highlight_ids=highlight_ids,
                resource_freshness=str(machine.get("resource_freshness") or "fresh"),
                capacity_known=machine.get("capacity_known", True) is not False,
            )
            ratio = _reserved_ratio_text(machine)
            prefix = _pad_cells(m_name, max(4, name_col - 1))
            lines.append(f"{style_bold(prefix, color=color)}{bar}  {style_dim(ratio, color=color)}")
            gpu_waiting = [
                c
                for c in machine.get("waiting_candidates") or ()
                if c.get("lane") == "gpu" and str(c.get("task_id")) not in collapsed_shared_ids
            ]
            shown_waiting, more_waiting = _visible_gpu_waiting(gpu_waiting, 3)
            for cand in shown_waiting:
                car = _format_carriage(
                    cand, ascii_mode=ascii_mode, show_shared_marker=not use_approach_a, max_name_cells=16
                )
                meta = _candidate_meta_label(cand, sep=sep, include_placement=False)
                reason_txt = _human_reason(cand, machine, compact=True, ascii_mode=ascii_mode)
                sub_txt = f"{meta}{sep}{reason_txt}" if meta else reason_txt
                lines.append(f"    {arrow} {car}  {style_dim(sub_txt, color=color)}")
            if more_waiting > 0:
                lines.append(style_dim(f"    +{more_waiting} more queued", color=color))
            lines.extend(_render_gather_lines(machine, indent="    ", sep=sep, group_filter=group_filter, color=color))
            badge = _idle_job_badge(machine)
            if badge:
                lines.append(f"    {style_warning(badge, color=color)}")
            for blk in (machine.get("external_blockers") or ())[:2]:
                grp = _sanitize(blk.get("group_name"), empty="ungrouped")
                lines.append(
                    style_warning(
                        f"    external ahead: {blk['task_id']} ({grp}, {blk.get('requested_gpus', 0)}G)",
                        color=color,
                    )
                )
            if details:
                lines.extend(_render_machine_details(machine, indent="    ", color=color))

    else:
        # < 70 cols: vertical cards (§5.2.4), never truncating full Task IDs
        lines.append("")
        for idx, machine in enumerate(machines):
            m_name = _sanitize(machine.get("machine_name"), empty="?")
            slots = machine.get("gpu_slots") or ()
            bar = _render_slot_bar(
                slots,
                cell_width=5,
                compact_unres=True,
                ascii_mode=ascii_mode,
                color=color,
                highlight_ids=highlight_ids,
                resource_freshness=str(machine.get("resource_freshness") or "fresh"),
                capacity_known=machine.get("capacity_known", True) is not False,
            )
            ratio = _reserved_ratio_text(machine)
            lines.append(f"{style_bold(m_name, color=color)}  {bar}  {style_dim(ratio, color=color)}")
            gpu_waiting = [
                c
                for c in machine.get("waiting_candidates") or ()
                if c.get("lane") == "gpu" and str(c.get("task_id")) not in collapsed_shared_ids
            ]
            for num, cand in enumerate(gpu_waiting, start=1):
                tid = _sanitize(cand.get("task_id"), empty="?")
                raw_name = _sanitize(cand.get("name"), empty="")
                req_g = int(cand.get("requested_gpus") or 0)
                name_part = (
                    f" {_truncate_cells(raw_name, 16, ascii_mode=ascii_mode)}" if raw_name and raw_name != tid else ""
                )
                shared_tag = (" <-> " if ascii_mode else " ↔ ") if not use_approach_a and cand.get("shared") else ""
                gather_tag = ("[*] " if ascii_mode else "◆ ") if cand.get("is_gather_target") else ""
                meta = _candidate_meta_label(cand, sep=sep)
                reason_txt = _human_reason(cand, machine, compact=True, ascii_mode=ascii_mode)
                sub_txt = f"{meta}{sep}{reason_txt}" if meta else reason_txt
                lines.append(f"  {num}. {gather_tag}{tid}{name_part} {req_g}G{shared_tag.rstrip()}")
                lines.append(f"     {style_dim(sub_txt, color=color)}")
            lines.extend(_render_gather_lines(machine, indent="  ", sep=sep, group_filter=group_filter, color=color))
            badge = _idle_job_badge(machine)
            if badge:
                lines.append(f"  {style_warning(badge, color=color)}")
            for blk in (machine.get("external_blockers") or ())[:2]:
                lines.append(style_warning(f"  external ahead: {blk['task_id']}", color=color))
            if details:
                lines.extend(_render_machine_details(machine, indent="  ", color=color))
            if idx + 1 < len(machines):
                lines.append("")

    # Guarded Approach A Shared section (§5.1).
    if use_approach_a and shared_pools:
        lines.append("")
        for pool in shared_pools:
            el = ", ".join(str(x) for x in pool.get("eligible_machines") or ())
            lines.append(
                f"{style_bold('Shared', color=color)}{sep}{el} "
                f"{style_dim('(one machine may claim each; ordered by queue rank)', color=color)}"
            )
            tasks = list(pool.get("tasks") or ())
            shown = tasks[:2]
            cars = [
                _format_carriage(t, ascii_mode=ascii_mode, show_shared_marker=False, max_name_cells=18) for t in shown
            ]
            extra = f" +{len(tasks) - len(shown)}" if len(tasks) > len(shown) else ""
            lines.append(f"       {couple.join(cars)}{extra}")

    # CPU section (§4.2): rendered when CPU tasks exist, local reserved > 0, or --details.
    has_cpu_activity = bool(cpu_waiting) or any(
        isinstance(m.get("cpu_lane"), Mapping)
        and m["cpu_lane"].get("observable")
        and int(m["cpu_lane"].get("reserved_slots") or 0) > 0
        for m in machines
    )
    if has_cpu_activity or details:
        lines.append("")
        lines.append(style_bold("CPU", color=color))
        for machine in machines:
            m_name = _sanitize(machine.get("machine_name"), empty="?")
            cpu_lane = machine.get("cpu_lane") or {}
            if cpu_lane.get("observable"):
                cap = cpu_lane.get("capacity_slots", 0)
                used = cpu_lane.get("reserved_slots", 0)
                lines.append(f"  {_pad_cells(m_name, max(6, name_col - 2))}{used}/{cap} slots reserved")
            else:
                lines.append(f"  {_pad_cells(m_name, max(6, name_col - 2))}{em_dash}")
        for item in cpu_waiting:
            tid = _sanitize(item.get("task_id"), empty="?")
            name = _sanitize(item.get("name"), empty="")
            req_c = int(item.get("requested_cpus") or 1)
            el = ",".join(str(x) for x in item.get("eligible_machines") or ())
            meta = _candidate_meta_label(item, sep=sep, include_placement=False)
            cpu_reason = _human_reason(
                {"lane": "cpu", **item},
                {"machine_name": el or "machine"},
                compact=True,
                ascii_mode=ascii_mode,
            )
            rank_prefix = f"{meta}{sep}" if meta else ""
            lines.append(f"  {tid}  {name} ({req_c}C)  {rank_prefix}{el}{sep}{cpu_reason}")

    # Dependency waiting section.
    if dependency_waiting:
        lines.append("")
        lines.append(style_bold("Waiting on dependencies", color=color))
        for item in dependency_waiting:
            tid = _sanitize(item.get("task_id"), empty="?")
            name = _sanitize(item.get("name"), empty="")
            req_g = int(item.get("requested_gpus") or 0)
            req_c = int(item.get("requested_cpus") or 0)
            res_tok = f"{req_g}G" if req_g > 0 else f"{req_c}C"
            deps = ", ".join(str(d) for d in item.get("unmet_dependency_ids") or ())
            meta = _candidate_meta_label(item, sep=sep)
            meta_suffix = f"  [{meta}]" if meta else ""
            lines.append(f"       {tid}  {name} ({res_tok}){meta_suffix}  after {deps}")

    if details:
        obs = payload.get("observation_budget") or {}
        lines.append("")
        lines.append(
            style_dim(
                f"Observation budget: {obs.get('file_reads_consumed', 0)} reads, "
                f"{obs.get('task_hydrations_consumed', 0)} hydrations, "
                f"{obs.get('bytes_consumed', 0)} B, {obs.get('elapsed_ms', 0)} ms",
                color=color,
            )
        )

    if next_actions:
        lines.append("")
        lines.append(style_dim(f"Next:  {next_actions[0]}", color=color))

    if watch_interval is not None:
        sec_str = f"{watch_interval:g}s"
        spinner_step = presentation.get("spinner_step")
        watch_text = style_dim(f"Watching every {sec_str}{sep}Ctrl-C to stop", color=color)
        if (
            color
            and queue_has_active_work(payload)
            and isinstance(spinner_step, int)
            and not isinstance(spinner_step, bool)
        ):
            glyph = spinner_frame(spinner_step, color=True, ascii_mode=ascii_mode)
            lines.append(f"{glyph} {watch_text}")
        else:
            lines.append(watch_text)

    return "\n".join(lines)


CONTRACTS: dict[OutputKind, OutputContract] = {
    OutputKind.QUEUE: OutputContract(validate_queue, render_queue),
}

__all__ = ["CONTRACTS", "queue_has_active_work", "render_queue", "validate_queue"]
