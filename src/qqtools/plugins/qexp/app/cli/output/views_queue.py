"""Pure §6.4 human output renderers for Queue and Group views."""

from __future__ import annotations

import shlex
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any

from ....projections.coverage.vector import CoverageState
from .components import (
    ContextLine,
    Cue,
    Hero,
    StyleContext,
    Table,
    TableColumn,
    display_width,
    format_placeholder,
    pad_text,
    rail_indent,
    render_context_line,
    render_cue,
    render_hero,
    render_table,
    sanitize_text,
    truncate_text,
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


def _wrap_indented(text: str, indent: str, width: int, *, style_fn: Any = None) -> list[str]:
    avail = max(16, width - display_width(indent))
    wrapped = wrap_text(text, avail)
    return [f"{indent}{style_fn(line) if style_fn else line}" for line in wrapped]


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


def _cand_sort_key(cand: Any) -> tuple[int, str]:
    raw_rank = _unwrap(_get(cand, "queue_rank"))
    rank = raw_rank if isinstance(raw_rank, int) and not isinstance(raw_rank, bool) else 10**9
    tid = sanitize_text(_unwrap(_get(cand, "task_id")), empty="")
    return (rank, tid)


def _cand_placement_meta(cand: Any, *, sep: str) -> str:
    parts: list[str] = []
    rank = _unwrap(_get(cand, "queue_rank"))
    if isinstance(rank, int) and not isinstance(rank, bool):
        parts.append(f"#{rank}")
    group_name = _unwrap_str(_get(cand, "group_name"))
    owner_key = _unwrap_str(_get(cand, "owner_key")) or ""
    if group_name:
        parts.append(f"group {sanitize_text(group_name)}")
    elif owner_key == "any":
        parts.append("any")
    elif owner_key.startswith("machine."):
        parts.append("pinned")
    role = _unwrap_str(_get(cand, "role"))
    if role == "borrow":
        parts.append("borrow")
    return sep.join(parts)


def _format_carriage(cand: Any, style: StyleContext, *, max_name_cells: int = 22) -> str:
    tid = sanitize_text(_unwrap(_get(cand, "task_id")), empty="?")
    name = sanitize_text(_unwrap(_get(cand, "name")), empty="")
    lane = _unwrap_str(_get(cand, "lane")) or "gpu"
    raw_w = _unwrap(_get(cand, "width"))
    width_n = raw_w if isinstance(raw_w, int) and not isinstance(raw_w, bool) else 1
    res_tok = f"{width_n}C" if lane == "cpu" else f"{width_n}G"
    gather_tag = ("◆ " if style.unicode else "[*] ") if _unwrap_str(_get(cand, "status")) == "gather_target" else ""
    name_part = ""
    if name and name != tid:
        short_name = truncate_text(name, max_name_cells, ellipsis=style.ellipsis)
        name_part = f" {short_name}"
    inner = f"{gather_tag}{tid}{name_part} {res_tok}"
    return f"{style.dim('[')} {inner} {style.dim(']')}"


def _gpu_cap_known(m: Any, *, verified: bool) -> bool:
    if not verified or not bool(_get(m, "capacity_known")):
        return False
    raw_gpu_known = _get(m, "gpu_capacity_known")
    return True if raw_gpu_known is None else bool(raw_gpu_known)


def _render_gpu_availability_bar(
    visible_gpus: Sequence[Any],
    usable_gpus: int,
    *,
    cap_known: bool,
    compact: bool,
    style: StyleContext,
) -> tuple[str, int]:
    """Render an honest aggregate GPU availability chip without fabricating per-device occupancy."""
    if not cap_known:
        plain = "[ ? ]" if compact else "[ ? GPUs ]"
        return style.dim(plain), display_width(plain)
    if not visible_gpus:
        plain = "[ 0 GPUs ]" if compact else "[ no GPUs ]"
        return style.dim(plain), display_width(plain)
    total = len(visible_gpus)
    free_n = max(0, min(total, usable_gpus))
    unavail_n = total - free_n
    ratio = f"{free_n}/{total} unreserved"
    if compact or total > 8:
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


def _render_machine_gather(gather: Any, *, indent: str, style: StyleContext) -> str | None:
    if not isinstance(gather, Mapping):
        return None
    phase = sanitize_text(_unwrap(gather.get("phase")), empty="IDLE").upper()
    if phase == "IDLE":
        return None
    glyph = style.accent("◆" if style.unicode else "[*]", color_name="yellow")
    head_parts = [f"Gather {phase}"]
    if tid := _unwrap_str(gather.get("target_task_id")):
        head_parts.append(tid)
    if gpus := _unwrap(gather.get("requested_gpus")):
        head_parts.append(f"({gpus}G)")
    line = f"{indent}{glyph} {' '.join(head_parts)}"
    if rec := _unwrap_str(gather.get("recommendation")):
        line = f"{line}{style.dim(f'{style.separator}{sanitize_text(rec)}')}"
    return line


def _render_machine_lane_wide(
    m: Any,
    gpu_waiting: Sequence[Any],
    *,
    verified: bool,
    name_col: int,
    bar_pad_w: int,
    style: StyleContext,
    details: bool,
) -> list[str]:
    sep = style.separator
    arrow = "◀═" if style.unicode else "<=="
    name = sanitize_text(_unwrap(_get(m, "machine_name")), empty="?")
    cap_known = _gpu_cap_known(m, verified=verified)
    visible = _seq(_get(m, "visible_gpus"))
    usable = int(_unwrap(_get(m, "usable_gpus", 0)) or 0)
    bar, bar_w = _render_gpu_availability_bar(visible, usable, cap_known=cap_known, compact=False, style=style)
    prefix = style.bold(pad_text(name, name_col))
    bar_pad = " " * max(0, bar_pad_w - bar_w)
    lines: list[str] = []
    if gpu_waiting:
        limit = len(gpu_waiting) if details else 3
        shown, more = gpu_waiting[:limit], max(0, len(gpu_waiting) - limit)
        arrow_indent = " " * (name_col + bar_pad_w + 2)
        sub_indent = " " * (name_col + bar_pad_w + 2 + display_width(arrow) + 1)
        for idx, cand in enumerate(shown):
            car = _format_carriage(cand, style)
            if idx == 0:
                lines.append(f"{prefix}{bar}{bar_pad}  {arrow} {car}")
            else:
                lines.append(f"{arrow_indent}{arrow} {car}")
            meta = _cand_placement_meta(cand, sep=sep)
            reason = _cand_reason_text(cand, style)
            lines.append(f"{sub_indent}{style.dim(f'{meta}{sep}{reason}' if meta else reason)}")
        if more > 0:
            lines.append(style.dim(f"{sub_indent}+{more} more queued"))
    else:
        idle_txt = "idle" if cap_known and visible else ("no GPUs" if cap_known else "capacity unknown")
        lines.append(f"{prefix}{bar}{bar_pad}  {style.dim(idle_txt)}")
    if gather_line := _render_machine_gather(_get(m, "gather"), indent=" " * name_col, style=style):
        lines.append(gather_line)
    return lines


def _render_machine_lane_compact(
    m: Any,
    gpu_waiting: Sequence[Any],
    *,
    verified: bool,
    name_col: int,
    narrow: bool,
    style: StyleContext,
    details: bool,
) -> list[str]:
    sep = style.separator
    arrow = "◀═" if style.unicode else "<=="
    name = sanitize_text(_unwrap(_get(m, "machine_name")), empty="?")
    cap_known = _gpu_cap_known(m, verified=verified)
    visible = _seq(_get(m, "visible_gpus"))
    usable = int(_unwrap(_get(m, "usable_gpus", 0)) or 0)
    bar, _ = _render_gpu_availability_bar(visible, usable, cap_known=cap_known, compact=True, style=style)
    if narrow:
        header_line = f"{style.bold(name)}  {bar}"
    else:
        header_line = f"{style.bold(pad_text(name, name_col))}{bar}"
    lines = [header_line]
    indent = "  " if narrow else "    "
    limit = len(gpu_waiting) if details else 3
    shown, more = gpu_waiting[:limit], max(0, len(gpu_waiting) - limit)
    for num, cand in enumerate(shown, start=1):
        meta = _cand_placement_meta(cand, sep=sep)
        reason = _cand_reason_text(cand, style)
        sub = f"{meta}{sep}{reason}" if meta else reason
        if narrow:
            tid = sanitize_text(_unwrap(_get(cand, "task_id")), empty="?")
            cname = sanitize_text(_unwrap(_get(cand, "name")), empty="")
            width_n = _unwrap(_get(cand, "width")) or 1
            fixed_w = display_width(f"  {num}. {tid} {width_n}G")
            name_budget = style.width - fixed_w - 1
            npart = (
                f" {truncate_text(cname, name_budget, ellipsis=style.ellipsis)}"
                if cname and cname != tid and name_budget >= 4
                else ""
            )
            lines.append(f"  {num}. {tid}{npart} {width_n}G")
            lines.extend(_wrap_indented(sub, "     ", style.width, style_fn=style.dim))
        else:
            lines.append(f"{indent}{arrow} {_format_carriage(cand, style, max_name_cells=16)}")
            sub_ind = indent + " " * (display_width(arrow) + 1)
            lines.append(f"{sub_ind}{style.dim(sub)}")
    if more > 0:
        lines.append(style.dim(f"{indent}+{more} more queued"))
    if gather_line := _render_machine_gather(_get(m, "gather"), indent=indent, style=style):
        lines.append(gather_line)
    return lines


def render_queue(payload: Any, ctx: RenderContext) -> str:
    """Render ranked queue lane view (``OutputKind.QUEUE``)."""
    style = _style(ctx)
    sep = style.separator
    cov_state, *_ = _coverage_info(payload)
    verified = _is_verified(cov_state)
    machines = _seq(_get(payload, "machines"))
    budget_exhausted = bool(_get(payload, "budget_exhausted"))
    paused_ids = _seq(_get(payload, "paused_queued_task_ids"))

    per_machine_gpu: list[tuple[Any, list[Any]]] = []
    dep_waiting_map: dict[str, Any] = {}
    cpu_waiting_map: dict[str, tuple[Any, list[tuple[str, str]]]] = {}
    paused_set: set[str] = {t for item in paused_ids if (t := _unwrap_str(item))}
    all_task_ids: set[str] = set(paused_set)
    first_waiting_tid: str | None = None

    for m in machines:
        m_name = sanitize_text(_unwrap(_get(m, "machine_name")), empty="?")
        m_gpu: list[Any] = []
        for cand in sorted(_seq(_get(m, "candidates")), key=_cand_sort_key):
            tid = _unwrap_str(_get(cand, "task_id"))
            if tid:
                all_task_ids.add(tid)
                if first_waiting_tid is None:
                    first_waiting_tid = tid
            status = _unwrap_str(_get(cand, "status")) or ""
            lane = _unwrap_str(_get(cand, "lane")) or "gpu"
            if status in _DEP_STATUSES:
                if tid and tid not in dep_waiting_map:
                    dep_waiting_map[tid] = cand
            elif lane == "cpu":
                if tid:
                    reason_str = _cand_reason_text(cand, style)
                    entry = cpu_waiting_map.setdefault(tid, (cand, []))
                    if (m_name, reason_str) not in entry[1]:
                        entry[1].append((m_name, reason_str))
            else:
                m_gpu.append(cand)
        per_machine_gpu.append((m, m_gpu))

    for group_map_key in ("lanes", "owners"):
        raw_map = _get(payload, group_map_key)
        if isinstance(raw_map, Mapping):
            for cands in raw_map.values():
                for cand in _seq(cands):
                    if tid := _unwrap_str(_get(cand, "task_id")):
                        all_task_ids.add(tid)
                        if first_waiting_tid is None:
                            first_waiting_tid = tid
    raw_wb = _get(payload, "waiting_breakdown")
    if isinstance(raw_wb, Mapping):
        for tids in raw_wb.values():
            for item in _seq(tids):
                if tid := _unwrap_str(item):
                    all_task_ids.add(tid)
                    if first_waiting_tid is None:
                        first_waiting_tid = tid

    shared_pools = _seq(_get(payload, "shared_pools"))
    pool_entries = sum(
        raw_cnt
        for p in shared_pools
        if isinstance((raw_cnt := _unwrap(_get(p, "entry_count"))), int) and not isinstance(raw_cnt, bool)
    )

    m_count = len(machines)
    unit = "machine" if m_count == 1 else "machines"
    cap_machines = [m for m in machines if _gpu_cap_known(m, verified=verified)]
    vis_total = sum(len(_seq(_get(m, "visible_gpus"))) for m in cap_machines)
    free_total = sum(
        max(0, min(len(_seq(_get(m, "visible_gpus"))), int(_unwrap(_get(m, "usable_gpus", 0)) or 0)))
        for m in cap_machines
    )
    non_paused_ids = all_task_ids - paused_set
    unmatched_pool_entries = max(0, pool_entries - len(non_paused_ids))
    queued_n = len(all_task_ids) + unmatched_pool_entries
    cov_tag = _coverage_tag(cov_state)

    if verified:
        hero_state = (
            "degraded" if budget_exhausted else ("queued" if queued_n > 0 else ("ready" if machines else "idle"))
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
    if budget_exhausted:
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

    if machines:
        name_col = (
            max(6, max(display_width(sanitize_text(_unwrap(_get(m, "machine_name")), empty="")) for m in machines)) + 2
        )
        lane_lines: list[str] = []
        if style.width >= 100:
            bar_widths = [
                _render_gpu_availability_bar(
                    _seq(_get(m, "visible_gpus")),
                    int(_unwrap(_get(m, "usable_gpus", 0)) or 0),
                    cap_known=_gpu_cap_known(m, verified=verified),
                    compact=False,
                    style=style,
                )[1]
                for m in machines
            ]
            bar_pad_w = max(bar_widths, default=10)
            front_arrow = "◀" if style.unicode else "<"
            lane_lines.append(
                style.dim(
                    f"{' ' * name_col}{pad_text('GPUs', bar_pad_w)}  WAITING  {front_arrow} rank order (first-fit)"
                )
            )
            for idx, (m, m_gpu) in enumerate(per_machine_gpu):
                lane_lines.extend(
                    _render_machine_lane_wide(
                        m,
                        m_gpu,
                        verified=verified,
                        name_col=name_col,
                        bar_pad_w=bar_pad_w,
                        style=style,
                        details=ctx.details,
                    )
                )
                if idx + 1 < len(per_machine_gpu):
                    lane_lines.append("")
        else:
            for idx, (m, m_gpu) in enumerate(per_machine_gpu):
                lane_lines.extend(
                    _render_machine_lane_compact(
                        m,
                        m_gpu,
                        verified=verified,
                        name_col=name_col,
                        narrow=style.width < 70,
                        style=style,
                        details=ctx.details,
                    )
                )
                if idx + 1 < len(per_machine_gpu):
                    lane_lines.append("")
        blocks.append("\n".join(lane_lines))
    elif verified:
        blocks.append(style.dim("No registered machines in this Project."))
    else:
        unavail_msg = f"Observation {cov_state} {style.dash} machine queue state unavailable."
        if style.width < 70 and display_width(unavail_msg) > style.width:
            blocks.append("\n".join(_wrap_indented(unavail_msg, "", style.width, style_fn=style.dim)))
        else:
            blocks.append(style.dim(unavail_msg))

    if cpu_waiting_map or (ctx.details and machines):
        cpu_lines = [style.bold("CPU")]
        for m in machines:
            m_name = sanitize_text(_unwrap(_get(m, "machine_name")), empty="?")
            cap_known = bool(_get(m, "capacity_known")) and verified
            free_cpus = _unwrap(_get(m, "free_cpus")) if cap_known else None
            cpu_info = f"{free_cpus} free slots" if free_cpus is not None else style.placeholder()
            cpu_lines.append(f"  {pad_text(m_name, 14)}{cpu_info}")
        sorted_cpu_items = sorted(cpu_waiting_map.items(), key=lambda kv: _cand_sort_key(kv[1][0]))
        max_cpu_rows = len(sorted_cpu_items) if ctx.details else 20
        for tid, (cand, mach_reasons) in sorted_cpu_items[:max_cpu_rows]:
            cname = sanitize_text(_unwrap(_get(cand, "name")), empty="")
            width_n = _unwrap(_get(cand, "width")) or 1
            meta = _cand_placement_meta(cand, sep=sep)
            distinct_reasons = {r for _, r in mach_reasons}
            if len(distinct_reasons) == 1:
                el = ",".join(m for m, _ in mach_reasons)
                reason_summary = f"{el}{sep}{next(iter(distinct_reasons))}"
            else:
                reason_summary = "; ".join(f"{m}: {r}" for m, r in mach_reasons)
            detail_part = f"{meta}{sep}{reason_summary}" if meta else reason_summary
            if style.width < 70:
                fixed_w = 2 + display_width(tid) + display_width(f" ({width_n}C)")
                name_budget = style.width - fixed_w - 2
                narrow_npart = (
                    f"  {truncate_text(cname, name_budget, ellipsis=style.ellipsis)}"
                    if cname and cname != tid and name_budget >= 4
                    else ""
                )
                cpu_lines.append(f"  {tid}{narrow_npart} ({width_n}C)")
                cpu_lines.extend(_wrap_indented(detail_part, "    ", style.width, style_fn=style.dim))
            else:
                name_cap = min(32, max(12, style.width // 3))
                shown_name = truncate_text(cname, name_cap, ellipsis=style.ellipsis) if cname and cname != tid else ""
                npart = f"  {shown_name}" if shown_name else ""
                prefix = f"  {tid}{npart} ({width_n}C)"
                detail_budget = style.width - display_width(prefix) - 2
                if detail_budget >= 16:
                    shown_detail = truncate_text(detail_part, detail_budget, ellipsis=style.ellipsis)
                    cpu_lines.append(f"{prefix}  {style.dim(shown_detail)}")
                else:
                    cpu_lines.append(prefix)
                    cpu_lines.extend(_wrap_indented(detail_part, "    ", style.width, style_fn=style.dim))
        if len(sorted_cpu_items) > max_cpu_rows:
            omitted_cpu = len(sorted_cpu_items) - max_cpu_rows
            cpu_lines.append(
                style.dim(f"  ... {omitted_cpu} more CPU tasks (use --details or qexp task list --phase queued)")
            )
        blocks.append("\n".join(cpu_lines))

    if dep_waiting_map:
        dep_lines = [style.bold("Waiting on dependencies")]
        for cand in sorted(dep_waiting_map.values(), key=_cand_sort_key):
            tid = sanitize_text(_unwrap(_get(cand, "task_id")), empty="?")
            cname = sanitize_text(_unwrap(_get(cand, "name")), empty="")
            lane = _unwrap_str(_get(cand, "lane")) or "gpu"
            width_n = _unwrap(_get(cand, "width")) or 1
            res_tok = f"{width_n}C" if lane == "cpu" else f"{width_n}G"
            meta = _cand_placement_meta(cand, sep=sep)
            meta_suffix = f"[{meta}]" if meta else ""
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
                    dep_txt = f"blocked ({reason_s}): {', '.join(deps)}"
                elif reason_s:
                    dep_txt = f"blocked: {reason_s}"
                elif deps:
                    dep_txt = f"blocked by dependencies ({', '.join(deps)})"
                else:
                    dep_txt = "blocked by dependencies"
            else:
                dep_txt = f"after {', '.join(deps)}" if deps else _cand_reason_text(cand, style)
            npart = f"  {cname}" if cname and cname != tid else ""
            if style.width < 70:
                fixed_w = 2 + display_width(tid) + display_width(f" ({res_tok})")
                name_budget = style.width - fixed_w - 2
                narrow_npart = (
                    f"  {truncate_text(cname, name_budget, ellipsis=style.ellipsis)}"
                    if cname and cname != tid and name_budget >= 4
                    else ""
                )
                dep_lines.append(f"  {tid}{narrow_npart} ({res_tok})")
                tail = f"{meta_suffix}  {dep_txt}".strip()
                dep_lines.extend(_wrap_indented(tail, "    ", style.width, style_fn=style.dim))
            else:
                meta_pad = f"  {meta_suffix}" if meta_suffix else ""
                dep_lines.append(f"  {tid}{npart} ({res_tok}){meta_pad}  {dep_txt}")
        blocks.append("\n".join(dep_lines))

    if verified and unmatched_pool_entries > 0:
        pool_noun = "pool" if len(shared_pools) == 1 else "pools"
        pool_msg = (
            f"{unmatched_pool_entries} queued in {len(shared_pools)} shared {pool_noun} (no matching machine candidate)"
        )
        if style.width < 70:
            blocks.append("\n".join(_wrap_indented(pool_msg, "  ", style.width, style_fn=style.dim)))
        else:
            blocks.append(render_cue(Cue(pool_msg, tone="info"), style))

    if paused_ids:
        paused_str = f"Paused queued: {', '.join(sanitize_text(_unwrap(t)) for t in paused_ids)}"
        if style.width < 70 and display_width(paused_str) > style.width:
            blocks.append("\n".join(_wrap_indented(paused_str, "", style.width)))
        else:
            blocks.append(f"{style.bold('Paused queued:')} {', '.join(sanitize_text(_unwrap(t)) for t in paused_ids)}")
    if recs := _seq(_get(payload, "gather_recommendations")):
        blocks.append("\n".join(render_cue(Cue(sanitize_text(r), tone="info"), style) for r in recs))

    if gather_statuses := _seq(_get(payload, "gather_statuses")):
        active_gathers = [
            g
            for g in gather_statuses
            if sanitize_text(_get(g, "phase", _get(g, "status", _get(g, "state"))), empty="IDLE").upper() != "IDLE"
        ]
        if active_gathers or ctx.details:
            g_parts = [
                f"{sanitize_text(_get(g, 'machine_name', _get(g, 'worker')))}: {sanitize_text(_get(g, 'phase', _get(g, 'status', _get(g, 'state'))))}"
                for g in (gather_statuses if ctx.details else active_gathers)
            ]
            if g_parts:
                blocks.append(style.dim(f"Gather: {sep.join(g_parts)}"))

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
                    ("Budget exhausted", budget_exhausted),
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
    meta = (_coverage_tag(cov_state),) if _coverage_tag(cov_state) else ()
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
                (("Pending submission", _get(payload, "pending_submission")), ("Active barriers", barriers)),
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
    if _get(payload, "message"):
        lines.append(rail_indent(sanitize_text(_get(payload, "message")), style))
    blocks: list[str | None] = ["\n".join(lines)]
    if ctx.details:
        blocks.append(
            _details_section(
                payload,
                (
                    ("Outcome", _get(payload, "outcome")),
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
