"""Pure §6.4 human output renderers for Queue and Group views."""

from __future__ import annotations

import re
import shlex
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from .... import kernel
from ....projections.coverage.vector import CoverageState
from .components import (
    ContextLine,
    Cue,
    Hero,
    StyleContext,
    Table,
    TableColumn,
    display_width,
    pad_text,
    rail_indent,
    render_context_line,
    render_cue,
    render_hero,
    render_table,
    sanitize_text,
    truncate_middle_text,
    wrap_text,
)
from .registry import OutputKind, RenderContext, Renderer
from .views_task import (
    _coverage_cue,
    _coverage_info,
    _coverage_tag,
    _details_section,
    _get,
    _hint_cues,
    _hints,
    _is_verified,
    _join_blocks,
    _project_header,
    _project_path,
    _reason_text,
    _seq,
    _style,
    _unsupervised_cue,
    _unwrap,
    _unwrap_str,
    humanize_reason,
)

_DEP_STATUSES = frozenset({"dependencies_waiting", "dependencies_blocked"})
_MACHINE_NUM_RE = re.compile(r"^([A-Za-z_-]+?)([1-9]\d*|0)$")
_ACTIVE_GATHER_PHASES = frozenset({"ACTIVE", "ARMING"})


@dataclass(slots=True)
class _AggregatedCandidate:
    task_id: str
    name: str
    lane: str
    width: int
    queue_rank: int | None
    group_name: str | None
    owner_key: str
    any_primary: bool = False
    group_priority: str = "normal"
    expedited: bool = False
    effective_priority: str = "normal"
    priority_band: int = 2
    observations: list[tuple[str, str, str, str]] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class _QueueDisplayRow:
    rank_tok: str
    lead_tag_plain: str
    lead_tag_styled: str
    task_id: str
    name: str
    res_tok: str
    pool_tok: str
    detail: str


def _wrap_indented(text: str, indent: str, width: int, *, style_fn: Any = None) -> list[str]:
    avail = max(1, width - display_width(indent))
    wrapped = wrap_text(text, avail)
    return [f"{indent}{style_fn(line) if style_fn else line}" for line in wrapped]


def _render_info_cue(sanitized_text: str, style: StyleContext, eff_width: int) -> str:
    arrow_glyph = "\u203a" if style.unicode else "->"
    arrow = style.dim(arrow_glyph)
    lead_w = 2 + display_width(arrow_glyph) + 1
    chunks = wrap_text(sanitized_text, max(1, eff_width - lead_w))
    cont_indent = " " * lead_w
    return "\n".join(
        f"  {arrow} {style.dim(chunk)}" if idx == 0 else f"{cont_indent}{style.dim(chunk)}"
        for idx, chunk in enumerate(chunks)
    )


def _omitted_tasks_lines(
    omitted_count: int,
    lane_label: str,
    *,
    is_verified: bool,
    style: StyleContext,
    eff_width: int,
) -> list[str]:
    if omitted_count <= 0:
        return []
    obs_word = "" if is_verified else "observed "
    msg = f"... {omitted_count} more {obs_word}{lane_label} tasks (use --details or qexp task list --phase queued)"
    return _wrap_indented(msg, "  ", eff_width, style_fn=style.dim)


def _cand_reason_text(cand: Any, style: StyleContext) -> str:
    raw = _unwrap(_get(cand, "status")) or _unwrap(_get(cand, "reason"))
    reasons = [str(_unwrap(r)) for r in _seq(_get(cand, "reasons")) if _unwrap(r)]
    raw_str = str(raw).strip() if raw else ""
    if raw_str == "waiting_capacity" and any(r in {"waiting_gpus", "waiting_cpus"} for r in reasons):
        tokens = reasons
    else:
        tokens = [raw_str, *reasons] if raw_str else reasons
    seen: list[str] = []
    for tok in tokens:
        label = humanize_reason(tok)
        if label and label not in seen:
            seen.append(label)
    return style.separator.join(seen) if seen else style.placeholder()


def _dep_reason_text(cand: Any, style: StyleContext) -> str:
    sep = style.separator
    status = _unwrap_str(_get(cand, "status")) or ""
    deps = [sanitize_text(_unwrap(d)) for d in _seq(_get(cand, "blocking_dependencies")) if _unwrap(d)]
    if status == "dependencies_blocked":
        spec_reasons: list[str] = []
        for raw_r in _seq(_get(cand, "reasons")):
            tok = str(_unwrap(raw_r)).strip()
            if tok and tok.lower() != "dependencies_blocked":
                lbl = humanize_reason(tok)
                if lbl and lbl not in spec_reasons:
                    spec_reasons.append(lbl)
        reason_s = sep.join(spec_reasons)
        if reason_s and deps:
            return f"blocked ({reason_s}): {', '.join(deps)}"
        if reason_s:
            return f"blocked: {reason_s}"
        if deps:
            return f"blocked by dependencies ({', '.join(deps)})"
        return "blocked by dependencies"
    return f"after {', '.join(deps)}" if deps else _cand_reason_text(cand, style)


def _parse_rank(cand: Any) -> int | None:
    raw_rank = _unwrap(_get(cand, "queue_rank"))
    return raw_rank if isinstance(raw_rank, int) and not isinstance(raw_rank, bool) else None


def _candidate_priority(cand: Any) -> tuple[str, bool, str, int]:
    gp = _unwrap_str(_get(cand, "group_priority")) or "normal"
    exp = bool(_unwrap(_get(cand, "expedited")))
    eff = _unwrap_str(_get(cand, "effective_priority")) or kernel.effective_priority_label(gp, expedited=exp)
    band = kernel.priority_band(gp, expedited=exp)
    return gp, exp, eff, band


def _rank_sort_key(
    rank: int | None,
    tid: str,
    *,
    any_primary: bool = True,
    priority_band: int = 2,
) -> tuple[int, int, int, int, str]:
    return (0 if any_primary else 1, priority_band, 0 if rank is not None else 1, rank or 0, tid)


def _format_machine_list(
    names: Sequence[str],
    *,
    all_machine_names: Collection[str],
    dash: str,
) -> str:
    ordered = list(dict.fromkeys(names))
    tokens: list[str] = []
    idx = 0
    while idx < len(ordered):
        first = ordered[idx]
        match = _MACHINE_NUM_RE.match(first)
        if match is None:
            tokens.append(first)
            idx += 1
            continue
        prefix, num_str = match.group(1), match.group(2)
        prev_num = int(num_str)
        end = idx + 1
        while end < len(ordered):
            nxt = _MACHINE_NUM_RE.match(ordered[end])
            if nxt is None or nxt.group(1) != prefix or int(nxt.group(2)) != prev_num + 1:
                break
            prev_num += 1
            end += 1
        run = ordered[idx:end]
        collapsed = f"{run[0]}{dash}{run[-1]}"
        ascii_collapsed = f"{run[0]}-{run[-1]}"
        if len(run) >= 3 and collapsed not in all_machine_names and ascii_collapsed not in all_machine_names:
            tokens.append(collapsed)
        else:
            tokens.extend(run)
        idx = end
    return ",".join(tokens)


def _record_candidate(
    target_map: dict[str, _AggregatedCandidate],
    cand: Any,
    *,
    machine_name: str,
    rank: int | None,
    reason_text: str,
) -> None:
    raw_tid = _unwrap_str(_get(cand, "task_id"))
    tid = sanitize_text(raw_tid, empty="?")
    map_key = raw_tid if raw_tid else f"\x00missing:{len(target_map)}"
    raw_w = _unwrap(_get(cand, "width"))
    width_n = raw_w if isinstance(raw_w, int) and not isinstance(raw_w, bool) else 1
    raw_name = sanitize_text(_unwrap(_get(cand, "name")), empty="")
    name = "" if (not raw_name or raw_name == tid) else raw_name
    lane = _unwrap_str(_get(cand, "lane")) or "gpu"
    group_name = _unwrap_str(_get(cand, "group_name"))
    owner_key = _unwrap_str(_get(cand, "owner_key")) or ""
    status = _unwrap_str(_get(cand, "status")) or ""
    role = _unwrap_str(_get(cand, "role")) or ""
    is_primary = role == "primary"
    gp, exp, eff, band = _candidate_priority(cand)

    entry = target_map.get(map_key)
    if entry is None:
        entry = _AggregatedCandidate(
            task_id=tid,
            name=name,
            lane=lane,
            width=width_n,
            queue_rank=rank,
            group_name=group_name,
            owner_key=owner_key,
            any_primary=is_primary,
            group_priority=gp,
            expedited=exp,
            effective_priority=eff,
            priority_band=band,
        )
        target_map[map_key] = entry
    else:
        entry.name = entry.name or name
        if rank is not None and (entry.queue_rank is None or rank < entry.queue_rank):
            entry.queue_rank = rank
        entry.group_name = entry.group_name or group_name
        entry.owner_key = entry.owner_key or owner_key
        entry.any_primary = entry.any_primary or is_primary
        if band < entry.priority_band:
            entry.group_priority = gp
            entry.expedited = exp
            entry.effective_priority = eff
            entry.priority_band = band

    obs = (machine_name, role, status, reason_text)
    if obs not in entry.observations:
        entry.observations.append(obs)


def _gpu_cap_known(m: Any, *, is_verified: bool) -> bool:
    if not is_verified or not bool(_get(m, "capacity_known")):
        return False
    raw_gpu_known = _get(m, "gpu_capacity_known")
    return True if raw_gpu_known is None else bool(raw_gpu_known)


def _render_gpu_availability_bar(
    visible_gpus: Sequence[Any],
    usable_gpus: int,
    *,
    is_cap_known: bool,
    is_compact: bool,
    style: StyleContext,
) -> tuple[str, int]:
    """Render an honest aggregate GPU availability chip without fabricating per-device occupancy."""
    if not is_cap_known:
        plain = "[ ? ]" if is_compact else "[ ? GPUs ]"
        return style.dim(plain), display_width(plain)
    if not visible_gpus:
        plain = "[ 0 GPUs ]" if is_compact else "[ no GPUs ]"
        return style.dim(plain), display_width(plain)
    total = len(visible_gpus)
    free_n = max(0, min(total, usable_gpus))
    unavail_n = total - free_n
    ratio = f"{free_n}/{total} unreserved"
    if is_compact or total > 8:
        plain = f"[ {ratio} ]"
        colored = style.fg("green", ratio) if free_n > 0 else style.fg("yellow", ratio)
        return f"{style.dim('[')} {colored} {style.dim(']')}", display_width(plain)
    busy_ch = "■" if style.unicode else "#"
    free_ch = "□" if style.unicode else "."
    pips_plain = (busy_ch * unavail_n) + (free_ch * free_n)
    pips_styled = (style.fg("yellow", busy_ch * unavail_n) if unavail_n else "") + (
        style.fg("green", free_ch * free_n) if free_n else ""
    )
    plain = f"[ {pips_plain} {ratio} ]"
    styled = f"{style.dim('[')} {pips_styled} {style.bold(ratio)} {style.dim(']')}"
    return styled, display_width(plain)


def _render_machine_gather_lines(
    gather: Any,
    *,
    style: StyleContext,
    eff_width: int,
    rendered_recs: set[str],
) -> list[str]:
    if not isinstance(gather, Mapping):
        return []
    phase = sanitize_text(_unwrap(gather.get("phase")), empty="IDLE").upper()
    if phase == "IDLE":
        return []
    sep = style.separator
    rec = _unwrap_str(gather.get("recommendation"))
    sanitized_rec = sanitize_text(rec, empty="") if rec else ""
    should_emit_rec = bool(sanitized_rec) and sanitized_rec not in rendered_recs
    if should_emit_rec:
        rendered_recs.add(sanitized_rec)
    if phase == "UNKNOWN":
        parts = ["Gather UNKNOWN"]
        if reason := _unwrap_str(gather.get("reason")):
            if lbl := humanize_reason(reason):
                parts.append(lbl)
        if should_emit_rec:
            parts.append(sanitized_rec)
        return _wrap_indented(sep.join(parts), "    ", eff_width, style_fn=style.dim)

    glyph_plain = "◆" if style.unicode else "[*]"
    glyph_styled = style.accent(glyph_plain, color_name="yellow")
    head_parts = [f"Gather {phase}"]
    if tid := _unwrap_str(gather.get("target_task_id")):
        head_parts.append(sanitize_text(tid))
    if gpus := _unwrap(gather.get("requested_gpus")):
        head_parts.append(f"({gpus}G)")
    head_plain = " ".join(head_parts)
    if should_emit_rec and display_width(f"    {glyph_plain} {head_plain}{sep}{sanitized_rec}") <= eff_width:
        return [f"    {glyph_styled} {head_plain}{style.dim(f'{sep}{sanitized_rec}')}"]
    head_lines = (
        [f"    {glyph_styled} {head_plain}"]
        if display_width(f"    {glyph_plain} {head_plain}") <= eff_width
        else _wrap_indented(f"{glyph_plain} {head_plain}", "    ", eff_width)
    )
    if should_emit_rec:
        return [*head_lines, *_wrap_indented(sanitized_rec, "      ", eff_width, style_fn=style.dim)]
    return head_lines


def _render_machine_strip(
    per_machine_gpu: Sequence[tuple[Any, int]],
    *,
    is_verified: bool,
    style: StyleContext,
    eff_width: int,
) -> tuple[list[str], set[str], set[str]]:
    lines = [style.bold("Machines")]
    rendered_recs: set[str] = set()
    rendered_gather_machines: set[str] = set()
    is_compact = style.width < 100

    prepared: list[tuple[Any, str, str, int, str]] = []
    for m, waiting_n in per_machine_gpu:
        m_name = sanitize_text(_unwrap(_get(m, "machine_name")), empty="?")
        is_cap_known = _gpu_cap_known(m, is_verified=is_verified)
        visible = _seq(_get(m, "visible_gpus"))
        usable = int(_unwrap(_get(m, "usable_gpus", 0)) or 0)
        bar, bar_w = _render_gpu_availability_bar(
            visible,
            usable,
            is_cap_known=is_cap_known,
            is_compact=is_compact,
            style=style,
        )
        suffix = (f"{waiting_n} waiting" if is_verified else f"{waiting_n} observed") if waiting_n > 0 else ""
        prepared.append((m, m_name, bar, bar_w, suffix))

    name_col = max((display_width(name) for _, name, _, _, _ in prepared), default=0)
    bar_col = max((bar_w for _, _, _, bar_w, _ in prepared), default=0)
    can_align = all(
        (2 + name_col + 2 + bar_col + 2 + display_width(suffix) <= eff_width)
        if suffix
        else (2 + name_col + 2 + bar_w <= eff_width)
        for _, _, _, bar_w, suffix in prepared
    )

    for m, m_name, bar, bar_w, suffix in prepared:
        if can_align:
            if suffix:
                bar_pad = " " * max(0, bar_col - bar_w)
                lines.append(f"  {style.bold(pad_text(m_name, name_col))}  {bar}{bar_pad}  {style.dim(suffix)}")
            else:
                lines.append(f"  {style.bold(pad_text(m_name, name_col))}  {bar}")
        else:
            tight_w = 2 + display_width(m_name) + 2 + bar_w + (2 + display_width(suffix) if suffix else 0)
            if tight_w <= eff_width:
                tail = f"  {style.dim(suffix)}" if suffix else ""
                lines.append(f"  {style.bold(m_name)}  {bar}{tail}")
            else:
                lines.extend(_wrap_indented(m_name, "  ", eff_width, style_fn=style.bold))
                if suffix and 4 + bar_w + 2 + display_width(suffix) <= eff_width:
                    lines.append(f"    {bar}  {style.dim(suffix)}")
                else:
                    lines.append(f"    {bar}")
                    if suffix:
                        lines.extend(_wrap_indented(suffix, "    ", eff_width, style_fn=style.dim))

        gather_lines = _render_machine_gather_lines(
            _get(m, "gather"),
            style=style,
            eff_width=eff_width,
            rendered_recs=rendered_recs,
        )
        if gather_lines:
            rendered_gather_machines.add(m_name)
            lines.extend(gather_lines)

    return lines, rendered_recs, rendered_gather_machines


def _build_candidate_detail(
    item: _AggregatedCandidate,
    *,
    all_machine_names: Collection[str],
    gather_targets_by_tid: Mapping[str, Sequence[str]],
    style: StyleContext,
) -> str:
    sep = style.separator
    dash = "\u2013" if style.unicode else "-"
    parts: list[str] = []
    if item.effective_priority and item.effective_priority != "normal":
        parts.append(item.effective_priority)
    if item.group_name:
        parts.append(f"group {sanitize_text(item.group_name)}")
    if item.owner_key.startswith("machine."):
        parts.append("pinned")
    elif not item.group_name and item.owner_key == "any":
        parts.append("any")

    obs_machines = list(dict.fromkeys(m for m, _, _, _ in item.observations))
    borrow_machines = list(dict.fromkeys(m for m, role, _, _ in item.observations if role == "borrow"))
    if borrow_machines:
        if len(borrow_machines) == len(obs_machines):
            parts.append("borrow")
        else:
            parts.append(
                f"borrow on {_format_machine_list(borrow_machines, all_machine_names=all_machine_names, dash=dash)}"
            )

    reason_groups: dict[str, list[str]] = {}
    for m_name, _, _, reason_text in item.observations:
        reason_groups.setdefault(reason_text, []).append(m_name)
    if len(reason_groups) == 1:
        reason_summary = next(iter(reason_groups))
    elif len(reason_groups) > 1:
        reason_summary = "; ".join(
            f"{_format_machine_list(m_names, all_machine_names=all_machine_names, dash=dash)}: {reason}"
            for reason, m_names in reason_groups.items()
        )
    else:
        reason_summary = ""

    target_machines = gather_targets_by_tid.get(item.task_id, ())
    gather_status_machines = {m for m, _, st, _ in item.observations if st == "gather_target"}
    extra_target_machines = [m for m in target_machines if m not in gather_status_machines]
    if extra_target_machines:
        target_list = _format_machine_list(extra_target_machines, all_machine_names=all_machine_names, dash=dash)
        parts.append(f"gather target on {target_list}")

    if reason_summary:
        parts.append(reason_summary)
    return sep.join(parts)


def _build_display_row(
    item: _AggregatedCandidate,
    *,
    machine_count: int,
    all_machine_names: Collection[str],
    gather_targets_by_tid: Mapping[str, Sequence[str]],
    style: StyleContext,
    is_gpu_section: bool = False,
) -> _QueueDisplayRow:
    rank_tok = f"#{item.queue_rank}" if item.queue_rank is not None else ""
    is_gather_target = is_gpu_section and (
        any(status == "gather_target" for _, _, status, _ in item.observations)
        or bool(gather_targets_by_tid.get(item.task_id))
    )
    if is_gather_target:
        glyph_plain = "◆" if style.unicode else "[*]"
        lead_tag_plain = f"{glyph_plain} "
        lead_tag_styled = f"{style.accent(glyph_plain, color_name='yellow')} "
    else:
        lead_tag_plain = ""
        lead_tag_styled = ""
    res_tok = f"{item.width}C" if item.lane == "cpu" else f"{item.width}G"
    dash = "\u2013" if style.unicode else "-"
    obs_machines = [m for m, _, _, _ in item.observations]
    if machine_count > 1 and obs_machines:
        pool_tok = f"[{_format_machine_list(obs_machines, all_machine_names=all_machine_names, dash=dash)}]"
    else:
        pool_tok = ""
    detail = _build_candidate_detail(
        item,
        all_machine_names=all_machine_names,
        gather_targets_by_tid=gather_targets_by_tid if is_gpu_section else {},
        style=style,
    )
    return _QueueDisplayRow(
        rank_tok=rank_tok,
        lead_tag_plain=lead_tag_plain,
        lead_tag_styled=lead_tag_styled,
        task_id=item.task_id,
        name=item.name,
        res_tok=res_tok,
        pool_tok=pool_tok,
        detail=detail,
    )


@dataclass(slots=True)
class _RowLayout:
    row: _QueueDisplayRow
    left_plain: str
    left_styled: str
    right_plain: str
    right_styled: str
    is_inline: bool
    candidate_name: str


def _render_queue_rows(rows: Sequence[_QueueDisplayRow], *, style: StyleContext, eff_width: int) -> list[str]:
    if not rows:
        return []
    sep = style.separator
    raw_rank_col = max((display_width(r.rank_tok) for r in rows), default=0)
    max_lead_id_w = max((display_width(r.lead_tag_plain) + display_width(r.task_id) for r in rows), default=0)
    rank_col = raw_rank_col if (raw_rank_col > 0 and 2 + raw_rank_col + 2 + max_lead_id_w <= eff_width) else 0
    indent_w = (2 + rank_col + 2) if (rank_col > 0 and 2 + rank_col + 2 <= eff_width // 2) else 4
    meta_indent = " " * indent_w

    layouts: list[_RowLayout] = []
    for row in rows:
        if rank_col > 0:
            padded_rank = pad_text(row.rank_tok, rank_col)
            rank_plain = f"{padded_rank}  "
            rank_styled = f"{style.dim(padded_rank)}  " if row.rank_tok else rank_plain
        else:
            rank_plain = f"{row.rank_tok}  " if row.rank_tok else ""
            rank_styled = f"{style.dim(row.rank_tok)}  " if row.rank_tok else ""
        lp = f"  {rank_plain}{row.lead_tag_plain}{row.task_id}"
        ls = f"  {rank_styled}{row.lead_tag_styled}{row.task_id}"
        rp = f"  {row.res_tok}  {row.pool_tok}" if row.pool_tok else f"  {row.res_tok}"
        rs = f"  {row.res_tok}  {style.dim(row.pool_tok)}" if row.pool_tok else f"  {row.res_tok}"
        lp_w, rp_w = display_width(lp), display_width(rp)
        if not row.name:
            inline, cand_name = (lp_w + rp_w <= eff_width), ""
        else:
            name_budget = eff_width - lp_w - 2 - rp_w
            inline = name_budget >= 16
            cand_name = truncate_middle_text(row.name, name_budget, ellipsis=style.ellipsis) if inline else row.name
        layouts.append(_RowLayout(row, lp, ls, rp, rs, inline, cand_name))

    # Global section collision check across all displayed rows (inline + wrapped).
    while True:
        displayed_to_originals: dict[str, set[str]] = {}
        for item in layouts:
            if item.row.name:
                shown = item.candidate_name if item.is_inline else item.row.name
                displayed_to_originals.setdefault(shown, set()).add(item.row.name)
        has_demoted = False
        for item in layouts:
            if (
                item.is_inline
                and item.row.name
                and item.candidate_name != item.row.name
                and len(displayed_to_originals[item.candidate_name]) >= 2
            ):
                item.is_inline = False
                has_demoted = True
        if not has_demoted:
            break

    inline_name_col = max((display_width(x.candidate_name) for x in layouts if x.is_inline and x.row.name), default=0)
    can_align_inline = inline_name_col > 0 and all(
        display_width(x.left_plain) + 2 + inline_name_col + display_width(x.right_plain) <= eff_width
        for x in layouts
        if x.is_inline and x.row.name
    )

    lines: list[str] = []
    for item in layouts:
        row = item.row
        if item.is_inline:
            if row.name:
                shown = pad_text(item.candidate_name, inline_name_col) if can_align_inline else item.candidate_name
                lines.append(f"{item.left_styled}  {shown}{item.right_styled}")
            else:
                lines.append(f"{item.left_styled}{item.right_styled}")
            if row.detail:
                lines.extend(_wrap_indented(row.detail, meta_indent, eff_width, style_fn=style.dim))
            continue

        extra_meta: list[str] = []
        if display_width(item.left_plain) <= eff_width:
            base_plain, base_styled = item.left_plain, item.left_styled
        else:
            base_plain = f"  {row.lead_tag_plain}{row.task_id}"
            base_styled = f"  {row.lead_tag_styled}{row.task_id}"
            if row.rank_tok:
                extra_meta.append(row.rank_tok)

        if display_width(base_plain) + 2 + display_width(row.res_tok) <= eff_width:
            line1_plain = f"{base_plain}  {row.res_tok}"
            line1_styled = f"{base_styled}  {row.res_tok}"
            if row.pool_tok and display_width(line1_plain) + 2 + display_width(row.pool_tok) <= eff_width:
                line1_styled = f"{line1_styled}  {style.dim(row.pool_tok)}"
            elif row.pool_tok:
                extra_meta.append(row.pool_tok)
        else:
            line1_styled = base_styled
            extra_meta.append(row.res_tok)
            if row.pool_tok:
                extra_meta.append(row.pool_tok)
        lines.append(line1_styled)
        if row.name:
            lines.extend(_wrap_indented(row.name, meta_indent, eff_width))
        detail_parts = [*extra_meta, *([row.detail] if row.detail else [])]
        if detail_parts:
            lines.extend(_wrap_indented(sep.join(detail_parts), meta_indent, eff_width, style_fn=style.dim))

    return lines


def _render_paused_queued(paused_ids: Sequence[Any], style: StyleContext, eff_width: int) -> str:
    tokens = [sanitize_text(_unwrap(t)) for t in paused_ids]
    if not tokens:
        return ""
    lines: list[str] = []
    current_plain = "Paused queued:"
    current_styled = style.bold(current_plain)
    last_idx = len(tokens) - 1
    for idx, tok in enumerate(tokens):
        joiner = " " if idx == 0 else ", "
        reserve = 1 if idx < last_idx else 0
        trial_plain = f"{current_plain}{joiner}{tok}"
        if display_width(trial_plain) + reserve <= eff_width:
            current_plain = trial_plain
            current_styled = f"{current_styled}{joiner}{tok}"
        else:
            lines.append(current_styled if idx == 0 else f"{current_styled},")
            current_plain = f"  {tok}"
            current_styled = current_plain
    lines.append(current_styled)
    return "\n".join(lines)


def render_queue(payload: Any, ctx: RenderContext) -> str:
    """Render ranked queue lane view (``OutputKind.QUEUE``)."""
    style = _style(ctx)
    eff_width = max(1, style.width - 1)
    sep = style.separator
    cov_state, *_ = _coverage_info(payload)
    is_verified = _is_verified(cov_state)
    machines = _seq(_get(payload, "machines"))
    is_budget_exhausted = bool(_get(payload, "budget_exhausted"))
    paused_ids = _seq(_get(payload, "paused_queued_task_ids"))

    per_machine_gpu: list[tuple[Any, int]] = []
    machine_gpu_heads: list[str] = []
    candidates_by_key: dict[str, _AggregatedCandidate] = {}
    gather_targets_by_tid: dict[str, list[str]] = {}
    all_machine_names: set[str] = set()
    paused_set: set[str] = {t for item in paused_ids if (t := _unwrap_str(item))}
    all_task_ids: set[str] = set(paused_set)
    best_ranked: tuple[int, int, int, str] | None = None
    first_unranked_tid: str | None = None

    def _track_hint_candidate(cand: Any, rank: int | None) -> None:
        nonlocal best_ranked, first_unranked_tid
        tid = _unwrap_str(_get(cand, "task_id"))
        if not tid:
            return
        all_task_ids.add(tid)
        _, _, _, band = _candidate_priority(cand)
        is_primary = (_unwrap_str(_get(cand, "role")) or "") == "primary"
        if rank is not None:
            key = (0 if is_primary else 1, band, rank, tid)
            if best_ranked is None or key < best_ranked:
                best_ranked = key
        elif first_unranked_tid is None:
            first_unranked_tid = tid

    for m in machines:
        m_name = sanitize_text(_unwrap(_get(m, "machine_name")), empty="?")
        all_machine_names.add(m_name)
        gather = _get(m, "gather")
        if isinstance(gather, Mapping):
            g_phase = sanitize_text(_unwrap(gather.get("phase")), empty="IDLE").upper()
            g_tid = _unwrap_str(gather.get("target_task_id"))
            if g_phase in _ACTIVE_GATHER_PHASES and g_tid:
                targets = gather_targets_by_tid.setdefault(g_tid, [])
                if m_name not in targets:
                    targets.append(m_name)

        m_gpu_count = 0
        m_gpu_seen_tids: set[str] = set()
        m_head: tuple[tuple[int, int, int, int, str], str] | None = None
        for cand in _seq(_get(m, "candidates")):
            rank = _parse_rank(cand)
            _track_hint_candidate(cand, rank)
            tid = _unwrap_str(_get(cand, "task_id"))
            status = _unwrap_str(_get(cand, "status")) or ""
            lane = _unwrap_str(_get(cand, "lane")) or "gpu"
            is_dep = status in _DEP_STATUSES
            if not tid and (is_dep or lane == "cpu"):
                continue
            if not is_dep and lane != "cpu":
                if not tid or tid not in m_gpu_seen_tids:
                    if tid:
                        m_gpu_seen_tids.add(tid)
                    m_gpu_count += 1
                if tid:
                    _, _, _, band = _candidate_priority(cand)
                    role = _unwrap_str(_get(cand, "role")) or ""
                    head_key = _rank_sort_key(rank, tid, any_primary=(role == "primary"), priority_band=band)
                    if m_head is None or head_key < m_head[0]:
                        m_head = (head_key, tid)
            _record_candidate(
                candidates_by_key,
                cand,
                machine_name=m_name,
                rank=rank,
                reason_text=_dep_reason_text(cand, style) if is_dep else _cand_reason_text(cand, style),
            )
        per_machine_gpu.append((m, m_gpu_count))
        if m_head is not None:
            machine_gpu_heads.append(m_head[1])

    for group_map_key in ("lanes", "owners"):
        raw_map = _get(payload, group_map_key)
        if isinstance(raw_map, Mapping):
            for cands in raw_map.values():
                for cand in _seq(cands):
                    _track_hint_candidate(cand, _parse_rank(cand))

    gpu_items: list[tuple[str, _AggregatedCandidate]] = []
    cpu_items: list[_AggregatedCandidate] = []
    dep_items: list[_AggregatedCandidate] = []
    for map_key, item in candidates_by_key.items():
        if item.observations and all(st in _DEP_STATUSES for _, _, st, _ in item.observations):
            dep_items.append(item)
        elif item.lane == "cpu":
            cpu_items.append(item)
        else:
            gpu_items.append((map_key, item))
    raw_wb = _get(payload, "waiting_breakdown")
    if isinstance(raw_wb, Mapping):
        for tids in raw_wb.values():
            for item in _seq(tids):
                if tid := _unwrap_str(item):
                    all_task_ids.add(tid)
                    if first_unranked_tid is None:
                        first_unranked_tid = tid

    first_paused_tid = next((t for item in paused_ids if (t := _unwrap_str(item))), None)
    first_waiting_tid = best_ranked[3] if best_ranked is not None else (first_unranked_tid or first_paused_tid)

    shared_pools = _seq(_get(payload, "shared_pools"))
    pool_entries = sum(
        raw_cnt
        for p in shared_pools
        if isinstance((raw_cnt := _unwrap(_get(p, "entry_count"))), int) and not isinstance(raw_cnt, bool)
    )

    m_count = len(machines)
    unit = "machine" if m_count == 1 else "machines"
    cap_machines = [m for m in machines if _gpu_cap_known(m, is_verified=is_verified)]
    vis_total = sum(len(_seq(_get(m, "visible_gpus"))) for m in cap_machines)
    free_total = sum(
        max(0, min(len(_seq(_get(m, "visible_gpus"))), int(_unwrap(_get(m, "usable_gpus", 0)) or 0)))
        for m in cap_machines
    )
    non_paused_ids = all_task_ids - paused_set
    unmatched_pool_entries = max(0, pool_entries - len(non_paused_ids))
    queued_n = len(all_task_ids) + unmatched_pool_entries
    cov_tag = _coverage_tag(cov_state)

    if is_verified:
        hero_state = (
            "degraded" if is_budget_exhausted else ("queued" if queued_n > 0 else ("ready" if machines else "idle"))
        )
        machine_lbl = f"{m_count} {unit}"
        if not cap_machines:
            gpu_lbl = "GPUs unknown"
        elif len(cap_machines) < m_count:
            gpu_lbl = f"{free_total}/{vis_total} GPUs unreserved ({len(cap_machines)}/{m_count} machines)"
        else:
            gpu_lbl = f"{free_total}/{vis_total} GPUs unreserved"
        queued_lbl = f"{queued_n} queued"
        hero_meta: tuple[str, ...] = (gpu_lbl, queued_lbl)
    else:
        hero_state = "unverified" if cov_state == CoverageState.UNVERIFIED.value else "degraded"
        machine_lbl = f"{m_count}+ {unit}" if m_count > 0 else style.placeholder()
        queued_lbl = f"{queued_n}+ observed" if queued_n > 0 else style.placeholder()
        meta_list = [queued_lbl]
        if cov_tag and cov_state != hero_state:
            meta_list.append(cov_tag)
        hero_meta = tuple(meta_list)

    head: list[str] = []
    if proj_hdr := _project_header(payload, ctx, style, elide=True):
        head.append(proj_hdr)
    head.append(render_hero(Hero(hero_state, "Queue", scalar=machine_lbl, meta=hero_meta), style))
    if cov_cue := _coverage_cue(payload, style):
        head.append(cov_cue)
    if is_budget_exhausted:
        head.append(render_cue(Cue("Observation budget exhausted; queue view is partial", tone="advisory"), style))
    eff_agent_running = _get(payload, "agent_running")
    if eff_agent_running is None:
        eff_agent_running = ctx.local_agent_running
    if eff_agent_running is False:
        head.append(render_cue(Cue("Local agent is stopped", command="qexp agent start", tone="advisory"), style))
    idle_summary = _get(payload, "idle_summary")
    if idle_summary is not None:
        cap = sanitize_text(_get(idle_summary, "capability_status"), empty="unknown").lower()
        if cap in {"degraded", "blocked", "unknown"}:
            head.append(render_cue(Cue(f"Idle job {cap}", tone="advisory" if cap != "blocked" else "blocking"), style))
    head.extend(_hint_cues(payload, style))
    blocks: list[str | None] = ["\n".join(head)]

    rendered_recs: set[str] = set()
    rendered_gather_machines: set[str] = set()

    if machines:
        machine_lines, rendered_recs, rendered_gather_machines = _render_machine_strip(
            per_machine_gpu,
            is_verified=is_verified,
            style=style,
            eff_width=eff_width,
        )
        blocks.append("\n".join(machine_lines))
    elif is_verified:
        blocks.append(style.dim("No registered machines in this Project."))
    else:
        unavail_msg = f"Observation {cov_state} {style.dash} machine queue state unavailable."
        if display_width(unavail_msg) > eff_width:
            blocks.append("\n".join(_wrap_indented(unavail_msg, "", eff_width, style_fn=style.dim)))
        else:
            blocks.append(style.dim(unavail_msg))

    if gpu_items:
        sorted_gpu = sorted(
            gpu_items,
            key=lambda kv: _rank_sort_key(
                kv[1].queue_rank, kv[1].task_id, any_primary=kv[1].any_primary, priority_band=kv[1].priority_band
            ),
        )
        if ctx.details:
            shown_gpu = [item for _, item in sorted_gpu]
        else:
            shown_keys = {key for key, _ in sorted_gpu[:20]} | set(machine_gpu_heads)
            shown_gpu = [item for key, item in sorted_gpu if key in shown_keys]

        if is_verified:
            base_hdr = f"GPU queue ({len(sorted_gpu)})"
            hdr_suffix = "  dispatch order (first-fit)"
            gpu_hdr = (
                f"{style.bold(base_hdr)}{style.dim(hdr_suffix)}"
                if display_width(base_hdr + hdr_suffix) <= eff_width
                else style.bold(base_hdr)
            )
        else:
            gpu_hdr = style.bold(f"GPU queue ({len(sorted_gpu)} observed)")

        gpu_rows = [
            _build_display_row(
                item,
                machine_count=m_count,
                all_machine_names=all_machine_names,
                gather_targets_by_tid=gather_targets_by_tid,
                style=style,
                is_gpu_section=True,
            )
            for item in shown_gpu
        ]
        gpu_lines = [
            gpu_hdr,
            *_render_queue_rows(gpu_rows, style=style, eff_width=eff_width),
            *_omitted_tasks_lines(
                len(sorted_gpu) - len(shown_gpu), "GPU", is_verified=is_verified, style=style, eff_width=eff_width
            ),
        ]
        blocks.append("\n".join(gpu_lines))

    if cpu_items or (ctx.details and machines):
        cpu_hdr = (
            style.bold("CPU") if (is_verified or not cpu_items) else style.bold(f"CPU ({len(cpu_items)} observed)")
        )
        cpu_lines = [cpu_hdr]
        cpu_name_col = max(
            14,
            max(
                (display_width(sanitize_text(_unwrap(_get(m, "machine_name")), empty="?")) for m in machines), default=0
            )
            + 2,
        )
        for m in machines:
            m_name = sanitize_text(_unwrap(_get(m, "machine_name")), empty="?")
            is_cpu_cap_known = bool(_get(m, "capacity_known")) and is_verified
            free_cpus = _unwrap(_get(m, "free_cpus")) if is_cpu_cap_known else None
            cpu_info = f"{free_cpus} free slots" if free_cpus is not None else style.placeholder()
            if 2 + cpu_name_col + display_width(cpu_info) <= eff_width:
                cpu_lines.append(f"  {pad_text(m_name, cpu_name_col)}{cpu_info}")
            elif 2 + display_width(m_name) + 2 + display_width(cpu_info) <= eff_width:
                cpu_lines.append(f"  {m_name}  {cpu_info}")
            else:
                cpu_lines.extend(_wrap_indented(m_name, "  ", eff_width))
                cpu_lines.extend(_wrap_indented(cpu_info, "    ", eff_width, style_fn=style.dim))
        sorted_cpu = sorted(
            cpu_items,
            key=lambda item: _rank_sort_key(
                item.queue_rank, item.task_id, any_primary=item.any_primary, priority_band=item.priority_band
            ),
        )
        max_cpu_rows = len(sorted_cpu) if ctx.details else 20
        cpu_rows = [
            _build_display_row(
                item,
                machine_count=m_count,
                all_machine_names=all_machine_names,
                gather_targets_by_tid={},
                style=style,
            )
            for item in sorted_cpu[:max_cpu_rows]
        ]
        cpu_lines.extend(_render_queue_rows(cpu_rows, style=style, eff_width=eff_width))
        cpu_lines.extend(
            _omitted_tasks_lines(
                len(sorted_cpu) - max_cpu_rows, "CPU", is_verified=is_verified, style=style, eff_width=eff_width
            )
        )
        blocks.append("\n".join(cpu_lines))

    if dep_items:
        sorted_dep = sorted(
            dep_items,
            key=lambda item: _rank_sort_key(
                item.queue_rank, item.task_id, any_primary=item.any_primary, priority_band=item.priority_band
            ),
        )
        dep_rows = [
            _build_display_row(
                item,
                machine_count=m_count,
                all_machine_names=all_machine_names,
                gather_targets_by_tid={},
                style=style,
            )
            for item in sorted_dep
        ]
        dep_lines = [
            style.bold("Waiting on dependencies"),
            *_render_queue_rows(dep_rows, style=style, eff_width=eff_width),
        ]
        blocks.append("\n".join(dep_lines))

    if is_verified and unmatched_pool_entries > 0:
        pool_noun = "pool" if len(shared_pools) == 1 else "pools"
        pool_msg = (
            f"{unmatched_pool_entries} queued in {len(shared_pools)} shared {pool_noun} (no matching machine candidate)"
        )
        blocks.append(_render_info_cue(pool_msg, style, eff_width))

    if paused_ids:
        blocks.append(_render_paused_queued(paused_ids, style, eff_width))

    if recs := _seq(_get(payload, "gather_recommendations")):
        unmatched_recs: list[str] = []
        for r in recs:
            sanitized_r = sanitize_text(r, empty="")
            if sanitized_r and sanitized_r not in rendered_recs:
                rendered_recs.add(sanitized_r)
                unmatched_recs.append(sanitized_r)
        if unmatched_recs:
            blocks.append("\n".join(_render_info_cue(r, style, eff_width) for r in unmatched_recs))

    if gather_statuses := _seq(_get(payload, "gather_statuses")):
        fallback_entries = [
            g
            for g in gather_statuses
            if sanitize_text(_get(g, "machine_name", _get(g, "worker")), empty="?") not in rendered_gather_machines
        ]
        active_gathers = [
            g
            for g in fallback_entries
            if sanitize_text(_get(g, "phase", _get(g, "status", _get(g, "state"))), empty="IDLE").upper() != "IDLE"
        ]
        if active_gathers or (ctx.details and fallback_entries):
            g_parts = [
                f"{sanitize_text(_get(g, 'machine_name', _get(g, 'worker')))}: {sanitize_text(_get(g, 'phase', _get(g, 'status', _get(g, 'state'))))}"
                for g in (fallback_entries if ctx.details else active_gathers)
            ]
            if g_parts:
                gather_summary = f"Gather: {sep.join(g_parts)}"
                if display_width(gather_summary) > eff_width:
                    blocks.append("\n".join(_wrap_indented(gather_summary, "", eff_width, style_fn=style.dim)))
                else:
                    blocks.append(style.dim(gather_summary))

    if ctx.details:
        if pools := _seq(_get(payload, "shared_pools")):
            p_rows = [
                (_get(p, "bucket_name"), _get(p, "lane"), _get(p, "width"), _get(p, "entry_count")) for p in pools
            ]
            blocks.append(
                "\n".join(
                    [
                        style.bold("Shared pools:"),
                        render_table(
                            Table(
                                columns=(
                                    TableColumn("Pool", max_width=24),
                                    TableColumn("Lane", max_width=8),
                                    TableColumn("Width", max_width=8, align="right"),
                                    TableColumn("Entries", max_width=8, align="right"),
                                ),
                                rows=tuple(p_rows),
                                empty_message="No shared pools.",
                            ),
                            style,
                        ),
                    ]
                )
            )
        wb = _get(payload, "waiting_breakdown")
        if isinstance(wb, Mapping) and wb:
            wb_parts = [f"{humanize_reason(k)} {len(_seq(v))}" for k, v in sorted(wb.items()) if _seq(v)]
            if wb_parts:
                blocks.append(style.dim(f"Waiting breakdown: {sep.join(wb_parts)}"))

    hint_lines = _hints(
        OutputKind.QUEUE,
        {"task_id": first_waiting_tid, "agent_running": eff_agent_running},
        payload,
        ctx,
        style,
    )
    if hint_lines:
        blocks.append("\n".join(hint_lines))
    if ctx.details:
        blocks.append(
            _details_section(
                payload,
                (
                    ("Budget exhausted", is_budget_exhausted),
                    ("File reads", _get(payload, "file_reads")),
                    ("Task hydrations", _get(payload, "task_hydrations")),
                    ("Bytes read", _get(payload, "bytes_read")),
                ),
                style,
            )
        )
    return _join_blocks(blocks)


def _worker_rows(workers: Sequence[Any]) -> tuple[tuple[Any, ...], ...]:
    return tuple(
        (
            _unwrap(_get(w, "machine_name", _get(w, "worker"))),
            _unwrap(_get(w, "state")),
            _unwrap(_get(w, "scheduling_role", _get(w, "role"))),
            _unwrap(_get(w, "gpu_limit_gpus", _get(w, "usable_gpus"))),
            _unwrap(_get(w, "free_cpus")),
        )
        for w in workers
    )


def render_group_list(payload: Any, ctx: RenderContext) -> str:
    """Render groups table (``OutputKind.GROUP_LIST``)."""
    style = _style(ctx)
    cov_state, *_ = _coverage_info(payload)
    verified = _is_verified(cov_state)
    groups = _seq(_get(payload, "items", _get(payload, "groups", payload if isinstance(payload, Sequence) else ())))
    next_cursor = _unwrap_str(_get(payload, "next_cursor"))
    has_more = bool(_get(payload, "has_more"))
    rows = [
        (
            _unwrap(_get(g, "group_name", _get(g, "name"))),
            _unwrap(_get(g, "dispatch_state", _get(g, "state"))),
            _unwrap(_get(g, "priority")) or "normal",
            _unwrap(_get(g, "active_worker_count", _get(g, "active_workers"))) if verified else None,
            _unwrap(_get(g, "worker_count")) if verified else None,
            _unwrap(_get(g, "running", _get(g, "task_count"))) if verified else None,
            _unwrap(_get(g, "queued")) if verified else None,
            _unwrap(_get(g, "active_barriers")) if verified else None,
        )
        for g in groups
    ]
    group_col_max = min(56, max(28, style.width - 58))
    blocks: list[str | None] = [
        _coverage_cue(payload, style),
        render_table(
            Table(
                columns=(
                    TableColumn("Group", max_width=group_col_max),
                    TableColumn("State", max_width=14),
                    TableColumn("Priority", max_width=9),
                    TableColumn("Active", max_width=7, align="right"),
                    TableColumn("Workers", max_width=8, align="right"),
                    TableColumn("Running", max_width=8, align="right"),
                    TableColumn("Queued", max_width=7, align="right"),
                    TableColumn("Barriers", max_width=8, align="right"),
                ),
                rows=tuple(rows),
                empty_message="No groups found.",
                prune_empty=True,
            ),
            style,
        ),
    ]
    if next_cursor or has_more:
        hint = (
            f"More groups available (use --cursor {shlex.quote(next_cursor)})"
            if next_cursor
            else "More groups available"
        )
        cmd: str | None = None
        if next_cursor:
            parts = ["qexp", "group", "list"]
            filters = _get(payload, "filters")
            proj_val: str | None = None
            if isinstance(filters, Mapping):
                if filters.get("all_groups"):
                    parts.append("--all")
                if dispatch_val := _unwrap_str(filters.get("dispatch")):
                    parts.extend(["--dispatch", shlex.quote(dispatch_val)])
                if ws_val := _unwrap_str(filters.get("worker_state")):
                    parts.extend(["--worker-state", shlex.quote(ws_val)])
                if filters.get("attention"):
                    parts.append("--attention")
                page_size_val = filters.get("page_size")
                if type(page_size_val) is int and page_size_val != 50:
                    parts.extend(["--page-size", str(page_size_val)])
                if rt_val := _unwrap_str(filters.get("runtime_root")):
                    parts.extend(["--runtime-root", shlex.quote(rt_val)])
                if expect_machine_val := _unwrap_str(filters.get("expect_machine")):
                    parts.extend(["--expect-machine", shlex.quote(expect_machine_val)])
                proj_val = _unwrap_str(filters.get("project"))
            if not proj_val and ctx.project_path and ctx.project_source in {"explicit", "flag"}:
                proj_val = ctx.project_path
            if proj_val:
                parts.extend(["-p", shlex.quote(proj_val)])
            parts.extend(["--cursor", shlex.quote(next_cursor)])
            cmd = " ".join(parts)
        blocks.append(render_cue(Cue(hint, command=cmd, tone="info"), style))
    if ctx.details:
        blocks.append(
            _details_section(
                payload,
                (
                    ("Total count", _get(payload, "total_count")),
                    ("Has more", has_more),
                    ("Stop reason", _get(payload, "stop_reason")),
                    ("Next cursor", next_cursor),
                ),
                style,
            )
        )
    first_group = _unwrap_str(_get(groups[0], "group_name", _get(groups[0], "name"))) if groups else None
    hint_lines = _hints(OutputKind.GROUP_LIST, {"group_name": first_group}, payload, ctx, style)
    if hint_lines:
        blocks.append("\n".join(hint_lines))
    return _join_blocks(blocks)


def render_group_show(payload: Any, ctx: RenderContext) -> str:
    """Render single group view (``OutputKind.GROUP_SHOW``)."""
    style = _style(ctx)
    cov_state, *_ = _coverage_info(payload)
    verified = _is_verified(cov_state)
    raw_group_name = _unwrap_str(_get(payload, "group_name", _get(payload, "name")))
    group_name = sanitize_text(raw_group_name, empty=style.dash)
    state = sanitize_text(_unwrap(_get(payload, "dispatch_state", _get(payload, "state"))), empty="unknown")
    worker_count = _get(payload, "worker_count")
    scalar = f"{worker_count} worker" if worker_count == 1 else f"{worker_count} workers"
    priority = _unwrap_str(_get(payload, "priority"))
    meta_items = []
    if priority and priority != "normal":
        meta_items.append(f"priority {sanitize_text(priority)}")
    if _coverage_tag(cov_state):
        meta_items.append(_coverage_tag(cov_state))
    meta = tuple(meta_items)
    head = [
        render_hero(
            Hero(
                state if verified else "unknown",
                group_name,
                scalar=scalar if verified and worker_count is not None else style.placeholder(),
                meta=meta,
            ),
            style,
        )
    ]
    if cov_cue := _coverage_cue(payload, style):
        head.append(cov_cue)
    if _get(payload, "pending_submission"):
        head.append(render_cue(Cue("Pending submission commit in progress", tone="advisory"), style))
    head.extend(_hint_cues(payload, style))

    phase_counts = _get(payload, "phase_counts")
    ctx_parts: list[str] = []
    if verified and isinstance(phase_counts, Mapping):
        for k, v in sorted(phase_counts.items()):
            ctx_parts.append(f"{k} {style.placeholder(v)}")
    elif not verified:
        ctx_parts.append(f"tasks {style.placeholder()}")
    barriers = _get(payload, "active_barriers")
    if verified and isinstance(barriers, int) and barriers > 0:
        ctx_parts.append(f"barriers {barriers}")
    if ctx_parts:
        head.append(render_context_line(ContextLine(tuple(ctx_parts)), style))
    blocks: list[str | None] = ["\n".join(head)]

    if workers := _seq(_get(payload, "workers")):
        blocks.append(
            render_table(
                Table(
                    columns=(
                        TableColumn("Worker", max_width=24),
                        TableColumn("State", max_width=14),
                        TableColumn("Role", max_width=12),
                        TableColumn("GPUs", max_width=8, align="right"),
                        TableColumn("CPUs", max_width=8, align="right"),
                    ),
                    rows=_worker_rows(workers),
                    empty_message="No workers.",
                    prune_empty=True,
                ),
                style,
            )
        )
    hint_lines = _hints(OutputKind.GROUP_SHOW, {"group": raw_group_name}, payload, ctx, style)
    if hint_lines:
        blocks.append("\n".join(hint_lines))
    if ctx.details:
        blocks.append(
            _details_section(
                payload,
                (
                    ("Priority", priority),
                    ("Pending submission", _get(payload, "pending_submission")),
                    ("Active barriers", barriers),
                ),
                style,
            )
        )
    return _join_blocks(blocks)


def render_group_state_change(payload: Any, ctx: RenderContext) -> str:
    """Render group pause/resume/wake/create/set result (``OutputKind.GROUP_STATE_CHANGE``)."""
    style = _style(ctx)
    name = sanitize_text(_unwrap(_get(payload, "group_name", _get(payload, "name"))), empty="group")
    action = sanitize_text(_get(payload, "action", _get(payload, "operation")), empty="update")
    state = sanitize_text(
        _unwrap(_get(payload, "dispatch_state", _get(payload, "outcome", _get(payload, "status")))), empty="unknown"
    )
    lines = [render_hero(Hero(state, f"Group {name}", scalar=action), style)]
    priority = _unwrap_str(_get(payload, "priority"))
    applies_to = _unwrap_str(_get(payload, "applies_to"))
    if priority:
        scope_note = f" ({applies_to.replace('_', ' ')})" if applies_to else ""
        lines.append(rail_indent(f"Priority: {sanitize_text(priority)}{scope_note}", style))
    if _get(payload, "message"):
        lines.append(rail_indent(sanitize_text(_get(payload, "message")), style))
    blocks: list[str | None] = ["\n".join(lines)]
    if ctx.details:
        blocks.append(
            _details_section(
                payload,
                (
                    ("Outcome", _get(payload, "outcome")),
                    ("Priority", priority),
                    ("Applies to", applies_to),
                    ("Revision", _get(payload, "revision")),
                    ("Operation ID", _get(payload, "operation_id")),
                ),
                style,
            )
        )
    return _join_blocks(blocks)


def _render_group_batch(
    payload: Any,
    ctx: RenderContext,
    *,
    label: str,
    require_completed: bool = False,
) -> str:
    style = _style(ctx)
    name = sanitize_text(_unwrap(_get(payload, "group_name", _get(payload, "name"))), empty="group")
    applied = style.placeholder(_get(payload, "applied_count", _get(payload, "accepted_count")))
    skipped = style.placeholder(_get(payload, "skipped_count"))
    failed = style.placeholder(_get(payload, "failed_count"))
    sep = style.separator
    lines = [f"{style.bold(f'{label} ({name}):')} {applied} applied{sep}{skipped} skipped{sep}{failed} failed"]
    completion_state = _unwrap_str(_get(payload, "completion_state"))
    obligation_id = _unwrap_str(_get(payload, "obligation_id"))
    norm_completion = completion_state.strip().lower() if completion_state else None
    if norm_completion and norm_completion != "completed":
        if norm_completion == "intervention":
            msg = f"{label} requires intervention (state={norm_completion})"
            tone = "blocking"
        elif norm_completion == "waiting":
            msg = f"{label} is waiting (state={norm_completion})"
            tone = "advisory"
        elif norm_completion == "progressed":
            msg = f"{label} is incomplete (state={norm_completion})"
            tone = "advisory"
        else:
            msg = f"{label} state: {norm_completion}"
            tone = "advisory"
        if obligation_id:
            msg = f"{msg}{sep}obligation {sanitize_text(obligation_id)}"
        lines.append(render_cue(Cue(msg, tone=tone), style))
    elif obligation_id and norm_completion is None:
        lines.append(
            render_cue(Cue(f"{label} pending{sep}obligation {sanitize_text(obligation_id)}", tone="advisory"), style)
        )
    items = _seq(_get(payload, "items"))
    rows = [
        (
            _unwrap(_get(item, "task_id")),
            _unwrap(_get(item, "status")),
            _get(item, "message") or _reason_text(_get(item, "reason"), empty=style.dash),
        )
        for item in items
    ]
    applied_num = _get(payload, "applied_count", _get(payload, "accepted_count"))
    is_incomplete = (
        norm_completion != "completed"
        if require_completed
        else (
            (norm_completion is not None and norm_completion != "completed")
            or (norm_completion is None and obligation_id is not None)
        )
    )
    table_block: str | None = None
    if rows:
        table_block = render_table(
            Table(
                columns=(
                    TableColumn("Task ID", copyable_id=True),
                    TableColumn("Status", max_width=12),
                    TableColumn("Message", max_width=44),
                ),
                rows=tuple(rows),
                empty_message="No tasks matched.",
            ),
            style,
        )
    elif not (isinstance(applied_num, int) and applied_num > 0) and not is_incomplete:
        table_block = rail_indent("No tasks matched.", style)
    blocks: list[str | None] = ["\n".join(lines), table_block]
    proj_path = _project_path(payload)
    unsup_cues = [c for item in items if (c := _unsupervised_cue(item, ctx, style, project_path=proj_path))]
    if unsup_cues:
        blocks.append("\n".join(unsup_cues))
    if ctx.details:
        blocks.append(
            _details_section(
                payload,
                (
                    ("Completion state", completion_state),
                    ("Obligation ID", obligation_id),
                    ("Operation ID", _get(payload, "operation_id")),
                    ("Revision", _get(payload, "revision")),
                ),
                style,
            )
        )
    return _join_blocks(blocks)


def render_group_retry(payload: Any, ctx: RenderContext) -> str:
    """Render group retry result (``OutputKind.GROUP_RETRY``)."""
    return _render_group_batch(payload, ctx, label="Group retry")


def render_group_cancel(payload: Any, ctx: RenderContext) -> str:
    """Render group cancel result (``OutputKind.GROUP_CANCEL``)."""
    return _render_group_batch(payload, ctx, label="Group cancel", require_completed=True)


def render_group_worker_change(payload: Any, ctx: RenderContext) -> str:
    """Render group worker mutation receipt (``OutputKind.GROUP_WORKER_CHANGE``)."""
    style = _style(ctx)
    group_name = sanitize_text(_unwrap(_get(payload, "group_name", _get(payload, "name"))), empty="group")
    action = sanitize_text(_get(payload, "action", _get(payload, "operation")), empty="update")
    outcome = sanitize_text(
        _unwrap(_get(payload, "outcome", _get(payload, "status", _get(payload, "phase")))), empty="ok"
    )
    lines = [render_hero(Hero(outcome, f"Group {group_name} worker", scalar=action), style)]
    if _get(payload, "machine_name") and _get(payload, "obligation_id"):
        lines.append(
            render_context_line(
                ContextLine(
                    (
                        f"Worker {sanitize_text(_unwrap(_get(payload, 'machine_name')))}",
                        f"Obligation {sanitize_text(_unwrap(_get(payload, 'obligation_id')))}",
                    )
                ),
                style,
            )
        )
    if _get(payload, "message"):
        lines.append(rail_indent(sanitize_text(_get(payload, "message")), style))
    blocks: list[str | None] = ["\n".join(lines)]
    workers_seq = _seq(_get(payload, "workers"))
    worker_set = _get(payload, "worker_set")
    rows: list[tuple[Any, ...]] = []
    if workers_seq:
        for w in workers_seq:
            rows.append(
                (
                    _unwrap(_get(w, "machine_name", _get(w, "worker"))),
                    _unwrap(_get(w, "state")),
                    _unwrap(_get(w, "scheduling_role", _get(w, "status"))),
                    _get(w, "message") or _get(w, "gpu_limit_gpus"),
                )
            )
    elif isinstance(worker_set, Mapping) and worker_set:
        for mname, entry in sorted(worker_set.items()):
            role = _unwrap(_get(entry, "scheduling_role"))
            lim = _get(entry, "gpu_limit_gpus")
            lim_str = "unlimited" if lim is None else f"gpu_limit={lim}"
            rows.append((mname, _unwrap(_get(entry, "state")), role, lim_str))
    if rows:
        blocks.append(
            render_table(
                Table(
                    columns=(
                        TableColumn("Worker", max_width=24),
                        TableColumn("State", max_width=14),
                        TableColumn("Role", max_width=12),
                        TableColumn("Detail", max_width=36),
                    ),
                    rows=tuple(rows),
                    empty_message="No workers.",
                    prune_empty=True,
                ),
                style,
            )
        )
    if ctx.details:
        blocks.append(
            _details_section(
                payload,
                (
                    ("Total count", _get(payload, "total_count") or len(rows)),
                    ("Revision", _unwrap(_get(payload, "revision", _get(payload, "rev")))),
                    ("Obligation ID", _unwrap(_get(payload, "obligation_id"))),
                ),
                style,
            )
        )
    return _join_blocks(blocks)


def render_group_machines(payload: Any, ctx: RenderContext) -> str:
    """Render group worker machines table (``OutputKind.GROUP_MACHINES``)."""
    style = _style(ctx)
    group_name = sanitize_text(_unwrap(_get(payload, "group_name", _get(payload, "name"))), empty="group")
    workers = _seq(_get(payload, "workers", _get(payload, "machines")))
    blocks: list[str | None] = [
        style.bold(f"Group {group_name} workers:"),
        _coverage_cue(payload, style),
        render_table(
            Table(
                columns=(
                    TableColumn("Worker", max_width=24),
                    TableColumn("State", max_width=14),
                    TableColumn("Role", max_width=12),
                    TableColumn("GPUs", max_width=8, align="right"),
                    TableColumn("CPUs", max_width=8, align="right"),
                ),
                rows=_worker_rows(workers),
                empty_message="No workers configured.",
                prune_empty=True,
            ),
            style,
        ),
    ]
    if ctx.details:
        blocks.append(_details_section(payload, (("Total count", _get(payload, "total_count")),), style))
    return _join_blocks(blocks)


def render_group_progress_policy(payload: Any, ctx: RenderContext) -> str:
    """Render group live-progress policy (``OutputKind.GROUP_PROGRESS_POLICY``)."""
    style = _style(ctx)
    live = _get(payload, "live_progress")
    enabled_text = "enabled" if live is True else ("disabled" if live is False else style.placeholder(live))
    identity = _get(payload, "group_identity")
    group_name = sanitize_text(
        _unwrap_str(_get(identity, "name")) if identity is not None else _unwrap_str(_get(payload, "group_name")),
        empty="group",
    )
    lines = [render_hero(Hero(enabled_text, f"Group {group_name} progress", scalar=enabled_text), style)]
    if _get(payload, "applies_to"):
        lines.append(rail_indent(f"Applies to: {sanitize_text(_get(payload, 'applies_to'))}", style))
    if _get(payload, "diagnostic"):
        lines.append(render_cue(Cue(sanitize_text(_get(payload, "diagnostic")), tone="advisory"), style))
    blocks: list[str | None] = ["\n".join(lines)]
    if ctx.details:
        blocks.append(
            _details_section(
                payload,
                (
                    ("Revision", _get(payload, "revision")),
                    ("Source", _get(payload, "source")),
                    ("Created at", _get(identity, "created_at") if identity is not None else None),
                    (
                        "Creation operation ID",
                        _get(identity, "creation_operation_id") if identity is not None else None,
                    ),
                ),
                style,
            )
        )
    return _join_blocks(blocks)


RENDERERS: Mapping[OutputKind, Renderer] = MappingProxyType(
    {
        OutputKind.QUEUE: render_queue,
        OutputKind.GROUP_LIST: render_group_list,
        OutputKind.GROUP_SHOW: render_group_show,
        OutputKind.GROUP_STATE_CHANGE: render_group_state_change,
        OutputKind.GROUP_RETRY: render_group_retry,
        OutputKind.GROUP_CANCEL: render_group_cancel,
        OutputKind.GROUP_WORKER_CHANGE: render_group_worker_change,
        OutputKind.GROUP_MACHINES: render_group_machines,
        OutputKind.GROUP_PROGRESS_POLICY: render_group_progress_policy,
    }
)

__all__ = (
    "RENDERERS",
    "render_group_cancel",
    "render_group_list",
    "render_group_machines",
    "render_group_progress_policy",
    "render_group_retry",
    "render_group_show",
    "render_group_state_change",
    "render_group_worker_change",
    "render_queue",
)
