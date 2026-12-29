"""Pure §6.4 human output renderers for Task, Summary, History, and Submission views."""

from __future__ import annotations

import os
import re
import shlex
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any

from ....kernel.errors import ReasonRef
from ....projections.coverage.vector import CoverageState
from ...progress.format import format_progress_age, format_progress_details, format_progress_eta, format_scoped_counter
from ..parser import TASK_LIST_VIEW_PRESETS
from .components import (
    ContextLine,
    Cue,
    Hero,
    Section,
    StyleContext,
    Table,
    TableColumn,
    display_width,
    format_display_path,
    format_duration,
    format_placeholder,
    format_progress_percent,
    pad_text,
    rail_indent,
    render_context_line,
    render_cue,
    render_hero,
    render_kv_details,
    render_progress_bar,
    render_table,
    sanitize_text,
    spinner_glyph,
    truncate_text,
    wrap_text,
)
from .hints import build_next_hints, format_command_hint, render_next_hints
from .registry import OutputKind, RenderContext, Renderer, format_project_source_suffix, format_reason_ref

_ACTIVE_PHASES = frozenset({"running", "starting", "claimed"})
_PHASE_KEYS = ("running", "queued", "blocked", "failed")
_HEX_PROJECT_ID_RE = re.compile(r"^[0-9a-f]{16}$")
_HUMAN_REASON_LABELS: Mapping[str, str] = MappingProxyType(
    {
        "waiting_capacity": "waiting for capacity",
        "waiting_gpus": "waiting for GPUs",
        "waiting_cpus": "waiting for CPUs",
        "dependencies_waiting": "waiting on dependencies",
        "dependencies_blocked": "blocked by dependencies",
        "gather_blocked": "waiting for gather",
        "gather_target": "gather target",
        "group_limit": "group GPU limit reached",
        "group_limit_blocked": "group GPU limit reached",
        "unknown_capacity": "capacity unknown",
        "gpu_busy": "GPU busy",
        "cpu_busy": "CPU busy",
        "agent_missing": "agent missing",
        "agent_stopped": "agent stopped",
        "paused": "paused",
        "ineligible": "ineligible",
        "runnable": "ready",
    }
)


def humanize_reason(value: Any, *, empty: str = "\u2014") -> str:
    """Convert internal snake_case scheduling/readiness codes into readable phrases."""
    raw = sanitize_text(_unwrap(value), empty="")
    if not raw:
        return format_placeholder(None, empty=empty)
    mapped = _HUMAN_REASON_LABELS.get(raw.lower())
    if mapped is not None:
        return mapped
    if "_" in raw and " " not in raw and "/" not in raw:
        return raw.replace("_", " ")
    return raw


def _clean_project_dir(raw: str) -> str:
    stripped = raw.rstrip("/")
    if stripped.endswith("/.qexp"):
        return stripped[: -len("/.qexp")] or "/"
    if stripped == ".qexp":
        return "."
    return stripped or raw


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _unwrap(value: Any) -> Any:
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, Path):
        return os.fspath(value)
    if isinstance(value, CoverageState):
        return value.value
    if hasattr(value, "value") and not isinstance(value, Mapping):
        inner = value.value
        return _unwrap(inner) if inner is not value else value
    return value


def _unwrap_str(value: Any) -> str | None:
    raw = _unwrap(value)
    return raw if isinstance(raw, str) and raw else None


def _style(ctx: RenderContext) -> StyleContext:
    return StyleContext(color=ctx.color, unicode=ctx.unicode, width=ctx.terminal_width, is_tty=ctx.is_tty)


def _seq(value: Any) -> tuple[Any, ...]:
    if value is None or isinstance(value, (str, bytes, bytearray)):
        return ()
    return tuple(value) if isinstance(value, Sequence) else ()


def _reason_text(value: Any, *, empty: str = "\u2014") -> str:
    if value is None:
        return format_placeholder(None, empty=empty)
    if isinstance(value, ReasonRef):
        return format_reason_ref(value)
    if isinstance(value, Mapping):
        ns, code = value.get("namespace"), value.get("code")
        if isinstance(ns, str) and ns and isinstance(code, str) and code:
            return format_reason_ref(ReasonRef(namespace=ns, code=code))
    return sanitize_text(_unwrap(value), empty=empty)


def _coverage_info(payload: Any) -> tuple[str, Any, int, int, bool]:
    cov = _get(payload, "coverage")
    if cov is None:
        meta = _get(payload, "meta")
        cov = _get(meta, "coverage") if meta is not None else None
    if cov is None:
        return (CoverageState.VERIFIED.value, None, 0, 0, False)
    raw_state = _unwrap(_get(cov, "state", CoverageState.VERIFIED.value))
    state = str(raw_state).strip().lower() or CoverageState.VERIFIED.value
    return (
        state,
        _get(cov, "reason"),
        int(_get(cov, "omitted_count", 0) or 0),
        int(_get(cov, "overflow_count", 0) or 0),
        bool(_get(cov, "full_rescan_required", False)),
    )


def _is_verified(state: str) -> bool:
    return state == CoverageState.VERIFIED.value


def _coverage_tag(state: str) -> str:
    if state == CoverageState.VERIFIED.value:
        return ""
    return "(unverified)" if state == CoverageState.UNVERIFIED.value else f"({state})"


def _coverage_cue(payload: Any, style: StyleContext) -> str | None:
    state, reason, omitted, overflow, rescan = _coverage_info(payload)
    if _is_verified(state):
        return None
    parts = [f"Observation {state}"]
    if reason is not None:
        parts.append(_reason_text(reason, empty=style.dash))
    if omitted > 0:
        parts.append(f"{omitted} omitted")
    if overflow > 0:
        parts.append(f"{overflow} overflow")
    if rescan:
        parts.append("rescan required")
    tone = "blocking" if state == CoverageState.UNVERIFIED.value else "advisory"
    return render_cue(Cue(style.separator.join(parts), tone=tone), style)


def _project_path(payload: Any, ctx: RenderContext | None = None) -> str | None:
    for candidate in (
        _get(payload, "shared_root"),
        _get(payload, "project_path"),
        _get(_get(payload, "meta"), "shared_root"),
        _get(_get(payload, "project"), "shared_root"),
        _get(_get(payload, "project"), "path"),
    ):
        text = _unwrap_str(candidate)
        if text:
            return text
    if ctx is not None and ctx.project_path:
        return ctx.project_path
    return None


def _project_source(payload: Any, ctx: RenderContext | None = None) -> str | None:
    for candidate in (
        _get(payload, "project_source"),
        _get(_get(payload, "project"), "source"),
        _get(_get(payload, "meta"), "source"),
    ):
        text = _unwrap_str(candidate)
        if text:
            return text
    if ctx is not None and ctx.project_source:
        return ctx.project_source
    return None


def _payload_runtime_root(payload: Any) -> str | None:
    raw_rt = _unwrap_str(_get(payload, "runtime_root"))
    if raw_rt:
        return raw_rt
    meta = _get(payload, "meta")
    return _unwrap_str(_get(meta, "runtime_root")) if meta is not None else None


def _project_header(payload: Any, ctx: RenderContext, style: StyleContext, *, elide: bool = True) -> str | None:
    raw = _project_path(payload, ctx) or _unwrap_str(_get(payload, "project_header"))
    if not raw:
        return None
    cleaned = _clean_project_dir(raw)
    shown = (
        format_display_path(cleaned, max_width=max(20, style.width - 10), style=style, allow_elide=True)
        if elide and not ctx.details
        else sanitize_text(cleaned)
    )
    source = _project_source(payload, ctx)
    if source and (ctx.details or ctx.project_context_implicit):
        raw_rt = _payload_runtime_root(payload)
        saved_ctx_path = os.path.join(raw_rt, "cli", "saved-context.json") if raw_rt else ctx.saved_context_path
        suffix = format_project_source_suffix(
            source, project_root=cleaned, cwd=ctx.cwd, saved_context_path=saved_ctx_path
        )
        if suffix:
            return f"Project: {shown} ({suffix})"
    return f"Project: {shown}"


def _resource_label(item: Any, *, known: bool = True, empty: str = "—") -> str:
    if not known:
        return format_placeholder(None, empty=empty)
    lane = _unwrap_str(_get(item, "lane"))
    gpus = _unwrap(_get(item, "requested_gpus", _get(item, "gpus")))
    cpus = _unwrap(_get(item, "requested_cpus", _get(item, "cpus")))
    if lane == "cpu" or (isinstance(cpus, int) and cpus > 0 and not gpus):
        return f"{cpus} CPU"
    if isinstance(gpus, int) and not isinstance(gpus, bool):
        return f"{gpus} GPU"
    return format_placeholder(None, empty=empty)


def _placement_label(item: Any, *, empty: str = "—") -> str:
    mode = _unwrap_str(_get(item, "placement_mode"))
    machines = _seq(_get(item, "placement_machines"))
    raw = _get(item, "placement")
    if isinstance(raw, Mapping):
        mode = mode or _unwrap_str(raw.get("mode"))
        machines = machines or _seq(raw.get("machines"))
    if mode == "group":
        return "group"
    if machines:
        return ",".join(sanitize_text(_unwrap(m)) for m in machines)
    return format_placeholder(mode, empty=empty)


def _unsupervised_cue(
    item: Any, ctx: RenderContext, style: StyleContext, *, project_path: str | None = None
) -> str | None:
    tid = _unwrap_str(_get(item, "task_id"))
    details = _get(item, "details")
    det_map = details if isinstance(details, Mapping) else {}
    unsupervised = bool(
        _get(item, "unsupervised_claim")
        or _get(item, "unsupervised_active_claim")
        or det_map.get("unsupervised_claim")
        or det_map.get("unsupervised_active_claim")
    )
    aid = (
        _unwrap_str(_get(item, "unsupervised_attempt_id"))
        or _unwrap_str(_get(item, "attempt_id"))
        or _unwrap_str(det_map.get("unsupervised_attempt_id"))
        or _unwrap_str(det_map.get("attempt_id"))
    )
    obs = _get(item, "ownership_observation") or det_map.get("ownership_observation")
    if isinstance(obs, Mapping) and obs.get("unsupervised"):
        unsupervised = True
        has_supersede_hint = any(
            "--supersede-attempt" in (_unwrap_str(_get(h, "command")) or "") for h in _seq(_get(item, "hints"))
        )
        if not aid and (obs.get("supersede_eligible") is True or has_supersede_hint):
            aid = _unwrap_str(obs.get("attempt_id"))
    if not unsupervised:
        return None
    if tid and aid:
        args = ("--supersede-attempt", aid, "--", tid) if tid.startswith("-") else (tid, "--supersede-attempt", aid)
        cmd = format_command_hint(
            "cancel",
            *args,
            project_path=project_path or _project_path(item, ctx),
            omit_project=ctx.project_context_implicit,
        )
        return render_cue(Cue("Unsupervised active claim", command=cmd, tone="advisory"), style)
    return render_cue(Cue("Unsupervised active claim detected", tone="advisory"), style)


def _hint_cues(payload: Any, style: StyleContext) -> list[str]:
    """Surface actionable ``HintAction`` advisories (supersede-attempt / version restart / reservation unstick / name mismatch) as ``›`` cues."""
    out: list[str] = []
    for hint in _seq(_get(payload, "hints")):
        cmd = _unwrap_str(_get(hint, "command"))
        if not cmd:
            continue
        reason = _get(hint, "reason")
        reason_code = _unwrap_str(_get(reason, "code")) if reason is not None else None
        is_mismatch = reason_code == "name_mismatch"
        if (
            "--supersede-attempt" in cmd
            or "agent restart" in cmd
            or ("admin unstick" in cmd and "reservation:" in cmd)
            or is_mismatch
        ):
            label = _unwrap_str(_get(hint, "label")) or "Action required"
            out.append(render_cue(Cue(label, command=cmd, tone="blocking" if is_mismatch else "advisory"), style))
    return out


def _hero_with_spinner(hero: Hero, style: StyleContext, *, spin: bool, step: int = 0) -> str:
    """Render hero line substituting spinner for the column-0 LED (never double-prefixing)."""
    if not (spin and style.active_color):
        return render_hero(hero, style)
    sep = style.dim(style.separator)
    glyph = style.fg("green", spinner_glyph(step, style))
    segments = [f"{glyph} {style.bold(sanitize_text(hero.title))}", sanitize_text(hero.state)]
    if hero.scalar:
        segments.append(style.style_num(sanitize_text(hero.scalar)))
    segments.extend(style.dim(sanitize_text(item)) for item in hero.meta if item)
    lines = [sep.join(segments)]
    if hero.subtitle:
        lines.append(rail_indent(style.dim(sanitize_text(hero.subtitle)), style))
    return "\n".join(lines)


def _ascii_text(text: str, style: StyleContext) -> str:
    """Normalize display chrome separators/placeholders when rendering in ASCII mode."""
    if style.unicode or text.isascii():
        return text
    return text.replace(" \u00b7 ", " | ").replace("\u00b7", "|").replace("\u2014", "-").replace("\u2026", "...")


def _format_count_with_unit(cur: Any, tot: Any, unit: str | None) -> str:
    """Format a comma-grouped counter with its unit attached directly (e.g. ``25,100/48,000 step``)."""
    has_cur = isinstance(cur, int) and not isinstance(cur, bool)
    has_tot = isinstance(tot, int) and not isinstance(tot, bool) and tot >= 0
    if has_cur and has_tot:
        base = f"{cur:,}/{tot:,}"
    elif has_cur:
        base = f"{cur:,}"
    else:
        return ""
    clean_unit = sanitize_text(unit, empty="") if unit else ""
    return f"{base} {clean_unit}" if clean_unit else base


def _fit_progress_segments(
    slots: Sequence[tuple[str, int, bool]],
    *,
    sep: str,
    max_width: int | None,
    ellipsis: str,
    min_trunc: int = 10,
) -> list[str]:
    """Fit ordered ``(text, drop_rank, can_truncate)`` segments within ``max_width``.

    Segments with ``drop_rank == 0`` are protected; higher ``drop_rank`` values are dropped first.
    """
    items: list[list[Any]] = [[text, rank, trunc] for text, rank, trunc in slots if text]
    if max_width is None or not items:
        return [item[0] for item in items]
    sep_w = display_width(sep)

    def _joined_width(entries: Sequence[Sequence[Any]]) -> int:
        if not entries:
            return 0
        return sum(display_width(entry[0]) for entry in entries) + sep_w * (len(entries) - 1)

    while _joined_width(items) > max_width:
        max_rank = max((item[1] for item in items), default=0)
        if max_rank <= 0:
            break
        victim_idx = max(idx for idx, item in enumerate(items) if item[1] == max_rank)
        victim = items[victim_idx]
        if victim[2]:
            others = [item for idx, item in enumerate(items) if idx != victim_idx]
            other_w = _joined_width(others)
            rem = max_width - other_w - (sep_w if others else 0)
            if rem >= min_trunc:
                victim[0] = truncate_text(victim[0], rem, ellipsis=ellipsis)
                victim[2] = False
                continue
        items.pop(victim_idx)
    return [item[0] for item in items]


def _format_progress_absence(
    progress: Any,
    *,
    phase: str,
    attempt_count: int | None,
    policy_enabled: bool | None,
) -> tuple[str | None, str | None]:
    """Return ``(absence_label, obs_detail)`` for unavailable or missing progress."""
    prog_status = str(_unwrap(_get(progress, "status")) or "").strip().lower() if progress is not None else ""
    obs_detail = (
        (_unwrap_str(_get(progress, "observation_state")) or _unwrap_str(_get(progress, "detail")) or prog_status)
        if progress is not None
        else None
    )
    norm_obs = str(obs_detail or "").strip().lower()
    norm_phase = phase.strip().lower()
    if policy_enabled is False or prog_status == "disabled" or norm_obs == "disabled":
        return "disabled", obs_detail or "disabled"
    if norm_phase in {"queued", "blocked"} and (
        attempt_count in (0, None) or norm_obs in {"", "not_started", "pending"}
    ):
        return "Not started", obs_detail
    if norm_obs in {"no_report", "no_snapshot", "missing"}:
        if norm_phase in {"succeeded", "failed", "cancelled", "canceled"}:
            return "No report recorded", obs_detail
        if norm_phase in {"running", "claimed", "launching", "completing"}:
            return "No report yet", obs_detail
        return "No report yet", obs_detail
    if norm_obs in {"", "unavailable"}:
        if progress is None:
            if norm_phase in {"succeeded", "failed", "cancelled", "canceled"}:
                return "No report recorded", obs_detail
            if norm_phase in {"running", "claimed", "launching", "completing"}:
                return "No report yet", obs_detail
            return None, None
        return "unavailable", obs_detail
    if norm_obs == "available":
        return None, obs_detail
    return f"unavailable ({obs_detail})", obs_detail


def _progress_summary(
    progress: Any,
    style: StyleContext,
    *,
    max_width: int | None = None,
    single_line: bool = False,
) -> str:
    if progress is None:
        return style.placeholder()
    activity, overall = _get(progress, "activity"), _get(progress, "overall")
    act_map = activity if isinstance(activity, Mapping) else None
    ov_tot = overall.get("total") if isinstance(overall, Mapping) else None
    active_overall = (
        overall
        if isinstance(overall, Mapping) and isinstance(ov_tot, int) and not isinstance(ov_tot, bool) and ov_tot > 0
        else None
    )
    source = active_overall if active_overall is not None else act_map
    obs_source = (_unwrap_str(_get(progress, "source")) or "").strip().lower()

    eff_width = min(style.width, max_width + 6) if max_width is not None else style.width
    show_bar = not single_line and eff_width >= 60
    bar_width = 10 if eff_width >= 90 else 8

    head_slots: list[tuple[str, int, bool]] = []
    primary_counter = ""
    src_cur: Any = None
    src_tot: Any = None
    src_unit: str | None = None
    if isinstance(source, Mapping):
        head_label = _ascii_text(sanitize_text(source.get("stage") or source.get("label"), empty=""), style)
        src_cur, src_tot = source.get("current"), source.get("total")
        src_unit = _unwrap_str(source.get("unit"))
        has_cur = isinstance(src_cur, int) and not isinstance(src_cur, bool)
        has_pos_tot = isinstance(src_tot, int) and not isinstance(src_tot, bool) and src_tot > 0
        if has_cur and has_pos_tot:
            pct = format_progress_percent(src_cur, src_tot)
            bar_or_pct = render_progress_bar(
                src_cur,
                src_tot,
                width=bar_width,
                style=style,
                label=pct,
                label_width=4,
                show_bar=show_bar,
            )
            if head_label:
                if single_line:
                    # Put percentage first in compact table cells so right-truncation or column shrinking never drops it.
                    head_slots.append((bar_or_pct, 0, False))
                    head_slots.append((head_label, 1, True))
                else:
                    combined = (
                        f"{head_label} {bar_or_pct}" if show_bar else f"{head_label}{style.separator}{bar_or_pct}"
                    )
                    if max_width is not None and display_width(combined) > max_width:
                        head_slots.append((head_label, 0, False))
                        head_slots.append((bar_or_pct, 0, False))
                    else:
                        head_slots.append((combined, 0, False))
            else:
                head_slots.append((bar_or_pct, 0, False))
        elif head_label:
            head_slots.append((head_label, 1 if single_line else 0, single_line))
        primary_counter = _ascii_text(_format_count_with_unit(src_cur, src_tot, src_unit), style)

    eta_str = format_progress_eta(_get(progress, "eta_seconds"))
    eta_seg = f"ETA {eta_str}" if eta_str else ""

    # In single-line table cells (e.g. task list --fields progress, 36 cols), drop ETA/context before counter/label,
    # and keep the percentage itself protected at rank 0 so table truncation never erases the percentage.
    primary_rank = 2 if single_line else 0
    eta_rank = 4 if single_line else 0
    msg_rank = 3 if single_line else 1
    sub_rank = 5 if single_line else 2

    slots: list[tuple[str, int, bool]] = list(head_slots)
    if active_overall is None:
        if primary_counter:
            slots.append((primary_counter, primary_rank, False))
        raw_msg = _unwrap_str(act_map.get("message")) if act_map is not None else None
        if raw_msg:
            clean_msg = _ascii_text(sanitize_text(raw_msg), style)
            slots.append((truncate_text(clean_msg, 32, ellipsis=style.ellipsis), msg_rank, True))
        if eta_seg:
            slots.append((eta_seg, eta_rank, False))
    else:
        act_stage = _unwrap_str(act_map.get("stage")) if act_map is not None else None
        act_msg_raw = _unwrap_str(act_map.get("message")) if act_map is not None else None
        act_msg = (
            truncate_text(_ascii_text(sanitize_text(act_msg_raw), style), 32, ellipsis=style.ellipsis)
            if act_msg_raw
            else ""
        )
        act_cur = act_map.get("current") if act_map is not None else None
        act_tot = act_map.get("total") if act_map is not None else None
        act_unit = _unwrap_str(act_map.get("unit")) if act_map is not None else None
        act_has_pos_tot = isinstance(act_tot, int) and not isinstance(act_tot, bool) and act_tot > 0
        act_count = _ascii_text(_format_count_with_unit(act_cur, act_tot, act_unit), style)
        same_as_overall = (
            act_cur == src_cur and (act_tot if act_has_pos_tot else None) == src_tot and act_unit == src_unit
        )
        is_non_train = bool(act_stage and act_stage.lower() not in {"train", "training"})
        # Pull-mode epoch-estimated overall synthesizes total batches across epochs; omit it in summary
        # when epoch/batch/validation context is present so synthetic batch totals never compete visually.
        is_pull_epoch_est = obs_source == "log" and src_unit == "batch" and bool(act_count or act_msg or is_non_train)
        is_completed_copy = same_as_overall and isinstance(src_cur, int) and src_cur == src_tot

        if is_non_train and act_stage:
            if primary_counter and not is_pull_epoch_est:
                slots.append((primary_counter, sub_rank, False))
            clean_stage = _ascii_text(sanitize_text(act_stage), style)
            # Only drop a matching validation counter when pull_log copied the completed training overall on finish.
            val_count = "" if (is_pull_epoch_est and is_completed_copy) else act_count
            val_seg = f"{clean_stage} {val_count}" if val_count else clean_stage
            slots.append((val_seg, primary_rank, False))
            if act_msg:
                slots.append((act_msg, msg_rank, True))
            if eta_seg:
                slots.append((eta_seg, eta_rank, False))
        elif is_pull_epoch_est:
            if act_msg:
                slots.append((act_msg, msg_rank, True))
            if act_count and not is_completed_copy:
                slots.append((act_count, sub_rank, False))
            if eta_seg:
                slots.append((eta_seg, eta_rank, False))
        else:
            if primary_counter:
                slots.append((primary_counter, primary_rank, False))
            if act_msg:
                slots.append((act_msg, msg_rank, True))
            if act_count and not same_as_overall:
                slots.append((act_count, sub_rank, False))
            if eta_seg:
                slots.append((eta_seg, eta_rank, False))

    fitted = _fit_progress_segments(
        slots,
        sep=style.separator,
        max_width=max_width,
        ellipsis=style.ellipsis,
        min_trunc=6 if single_line else 10,
    )
    return style.separator.join(fitted) if fitted else _ascii_text(sanitize_text(_get(progress, "status")), style)


def _details_section(
    payload: Any,
    extra: Sequence[tuple[str, Any]],
    style: StyleContext,
    *,
    coverage_override: tuple[str, Any] | None = None,
) -> str:
    state, reason, omitted, overflow, rescan = _coverage_info(payload)
    if coverage_override is not None:
        state, reason = coverage_override
    fields: list[tuple[str, Any]] = [
        ("Coverage", state),
        (
            "Reason",
            _reason_text(
                reason if coverage_override is not None else (reason or _get(payload, "reason")),
                empty=style.dash,
            ),
        ),
    ]
    if omitted:
        fields.append(("Omitted count", omitted))
    if overflow:
        fields.append(("Overflow count", overflow))
    if rescan:
        fields.append(("Full rescan", "yes"))
    meta = _get(payload, "meta")
    if meta is not None:
        for label, key in (
            ("Project ID", "project_id"),
            ("Shared root", "shared_root"),
            ("Machine", "machine_name"),
            ("Observed at", "observed_at"),
        ):
            val = _unwrap(_get(meta, key))
            if val is not None:
                fields.append((label, val))
    seen_labels = {label for label, _ in fields}
    for label, value in extra:
        unwrapped = _unwrap(value)
        if unwrapped is not None and label not in seen_labels:
            fields.append((label, unwrapped))
            seen_labels.add(label)
    return render_kv_details(Section("Details", tuple(fields)), style)


def _hints(
    kind: OutputKind, state: Mapping[str, Any], payload: Any, ctx: RenderContext, style: StyleContext
) -> list[str]:
    raw_proj = _project_path(payload, ctx)
    clean_proj = _clean_project_dir(raw_proj) if raw_proj else None
    cmds = build_next_hints(
        kind,
        state,
        current_command=ctx.current_command,
        project_path=clean_proj,
        omit_project=ctx.project_context_implicit,
    )
    return render_next_hints(cmds, style=style)


def _join_blocks(blocks: Sequence[str | None]) -> str:
    return "\n\n".join(block for block in blocks if block)


_TASK_LIST_VIEW_PRESETS: Mapping[str, tuple[str, ...]] = MappingProxyType(TASK_LIST_VIEW_PRESETS)

_TASK_FIELD_ALIASES: Mapping[str, str] = MappingProxyType(
    {
        "phase": "state",
        "rank": "queue-rank",
        "dependencies": "dependency",
        "overall": "overall-progress",
    }
)


def _normalize_task_field(field_name: str) -> str:
    return _TASK_FIELD_ALIASES.get(field_name, field_name)


def _format_task_field(item: Any, field_name: str, style: StyleContext) -> Any:
    key = _normalize_task_field(field_name)
    if key == "task":
        return _unwrap(_get(item, "task_id"))
    if key == "state":
        return _unwrap(_get(item, "phase", _get(item, "state")))
    if key == "name":
        return _unwrap(_get(item, "name"))
    if key == "group":
        return _unwrap(_get(item, "group_name", _get(item, "group")))
    if key == "resources":
        return _resource_label(item)
    if key == "requested-gpus":
        return _unwrap(_get(item, "requested_gpus"))
    if key == "placement":
        phase_val = _unwrap_str(_get(item, "phase", _get(item, "state")))
        if phase_val in {"succeeded", "failed", "cancelled"}:
            return style.dash
        return _placement_label(item, empty=style.dash)
    if key == "queue-rank":
        return _unwrap(_get(item, "queue_rank"))
    if key == "location":
        # Location comes strictly from an identity-checked Attempt, never claim inference.
        return _unwrap(_get(item, "location"))
    if key == "claimed-machine":
        return _unwrap(_get(item, "claim_machine", _get(item, "claimed_machine")))
    if key == "paused":
        return "yes" if _get(item, "paused") else None
    if key == "updated":
        return _unwrap(_get(item, "phase_changed_at", _get(item, "updated_at")))
    if key == "dependency":
        deps = _seq(_get(item, "blocking_dependencies")) or _seq(_get(item, "depends_on_task_ids"))
        return ", ".join(sanitize_text(_unwrap(d)) for d in deps) if deps else None
    if key == "progress":
        prog = _get(item, "progress")
        if prog is not None:
            # Table cells pass through format_placeholder() which escapes raw ANSI sequences.
            plain_style = StyleContext(color=False, unicode=style.unicode, width=style.width, is_tty=style.is_tty)
            return _progress_summary(prog, plain_style, max_width=36, single_line=True)
        return _unwrap_str(_get(item, "progress_summary"))
    if key == "activity":
        prog = _get(item, "progress")
        if prog is None:
            return _unwrap_str(_get(item, "progress_summary"))
        act = _get(prog, "activity")
        if isinstance(act, Mapping):
            stage = _unwrap_str(act.get("stage"))
            msg = _unwrap_str(act.get("message"))
            has_counter = type(act.get("current")) is int or type(act.get("total")) is int
            if has_counter:
                counter_text = _ascii_text(format_scoped_counter(act, label=True), style)
                parts = [p for p in (stage, counter_text, _ascii_text(msg, style) if msg else None) if p]
                return style.separator.join(parts)
            parts = [p for p in (stage, _ascii_text(msg, style) if msg else None) if p]
            if parts:
                return style.separator.join(parts)
            return _ascii_text(format_scoped_counter(act, label=True), style)
        if act is not None:
            return _ascii_text(sanitize_text(_unwrap(act)), style)
        plain_style = StyleContext(color=False, unicode=style.unicode, width=style.width, is_tty=style.is_tty)
        return _progress_summary(prog, plain_style, single_line=True)
    if key == "report-age":
        prog = _get(item, "progress")
        rep = _unwrap_str(_get(prog, "reported_at")) if prog is not None else None
        if not rep:
            return None
        age = format_progress_age(rep, empty="")
        return age or None
    if key == "overall-progress":
        prog = _get(item, "progress")
        ov = _get(prog, "overall") if prog is not None else None
        if isinstance(ov, Mapping):
            return _ascii_text(format_scoped_counter(ov, label=True), style)
        if _get(item, "progress_policy_enabled") is False:
            return "Not enabled"
        if prog is not None and _unwrap_str(_get(prog, "status")) == "available":
            return "not provided"
        return "unavailable" if _get(item, "progress_policy_enabled") is True or prog is not None else None
    if key == "eta":
        prog = _get(item, "progress")
        eta = _get(prog, "eta_seconds") if prog is not None else None
        return format_progress_eta(eta) if eta is not None else None
    if key == "metrics":
        prog = _get(item, "progress")
        metrics = _get(prog, "metrics") if prog is not None else None
        if isinstance(metrics, Mapping) and metrics:
            parts = [
                f"{k}={v:.4g}" if type(v) is float else f"{k}={v}"
                for k, v in sorted(metrics.items())[:3]
                if isinstance(k, str)
            ]
            if len(metrics) > 3:
                parts.append(f"+{len(metrics) - 3}")
            return ", ".join(parts)
        return None
    if key == "reason":
        raw_r = _get(item, "reason") or _get(item, "note") or _get(item, "summary")
        if isinstance(raw_r, ReasonRef) or (isinstance(raw_r, Mapping) and "code" in raw_r):
            return _reason_text(raw_r, empty=style.dash)
        return _unwrap(raw_r)
    # Default: "note"
    note = _get(item, "note") or _get(item, "reason") or _get(item, "summary")
    if isinstance(note, ReasonRef) or (isinstance(note, Mapping) and "code" in note):
        return _reason_text(note, empty=style.dash)
    if note is None:
        deps = _seq(_get(item, "blocking_dependencies")) or _seq(_get(item, "depends_on_task_ids"))
        if deps and str(_unwrap(_get(item, "phase", _get(item, "state"))) or "").lower() in {"queued", "blocked"}:
            first_dep = sanitize_text(_unwrap(deps[0]))
            more = f" (+{len(deps) - 1})" if len(deps) > 1 else ""
            return f"after {first_dep}{more}"
        if _get(item, "paused"):
            return "paused"
        if _unwrap_str(_get(item, "progress_summary")):
            return sanitize_text(_get(item, "progress_summary"))
    return note


def _task_column_spec(field_name: str, style: StyleContext) -> TableColumn:
    group_max = min(36, max(18, style.width // 4))
    name_max = min(36, max(24, style.width // 4))
    if field_name == "phase":
        return TableColumn("Phase", max_width=12)
    specs: dict[str, TableColumn] = {
        "task": TableColumn("Task ID", copyable_id=True),
        "state": TableColumn("State", max_width=12),
        "name": TableColumn("Name", max_width=name_max),
        "group": TableColumn("Group", max_width=group_max),
        "resources": TableColumn("Res", max_width=10),
        "requested-gpus": TableColumn("GPUs", max_width=6, align="right"),
        "placement": TableColumn("Placement", no_truncate=True),
        "queue-rank": TableColumn("Rank", max_width=6, align="right"),
        "location": TableColumn("Location", max_width=20),
        "claimed-machine": TableColumn("Machine", max_width=20),
        "paused": TableColumn("Paused", max_width=6),
        "progress": TableColumn("Progress", max_width=36),
        "activity": TableColumn("Activity", no_truncate=True),
        "report-age": TableColumn("Age", max_width=28, align="right"),
        "overall-progress": TableColumn("Overall", no_truncate=True),
        "metrics": TableColumn("Metrics", max_width=32),
        "eta": TableColumn("ETA", max_width=10, align="right"),
        "dependency": TableColumn("Deps", max_width=24),
        "reason": TableColumn("Reason", max_width=48),
        "updated": TableColumn("Updated", max_width=20),
        "note": TableColumn("Note", max_width=48),
    }
    return specs.get(_normalize_task_field(field_name), TableColumn(field_name.title(), max_width=24))


def _task_table(
    items: Sequence[Any],
    style: StyleContext,
    *,
    empty_message: str,
    include_extra: bool = False,
    view: str | None = None,
    fields: Sequence[str] | None = None,
) -> str:
    if fields:
        col_names = tuple(fields)
    elif view and view in _TASK_LIST_VIEW_PRESETS:
        col_names = _TASK_LIST_VIEW_PRESETS[view]
    elif include_extra:
        col_names = _TASK_LIST_VIEW_PRESETS["default"]
    else:
        col_names = ("task", "phase", "name", "group", "resources", "note")
    columns = tuple(_task_column_spec(name, style) for name in col_names)
    rows = tuple(tuple(_format_task_field(item, name, style) for name in col_names) for item in items)
    return render_table(
        Table(
            columns=columns,
            rows=rows,
            empty_message=empty_message,
            prune_empty=not bool(fields) and view != "progress",
        ),
        style,
    )


_PS_SECTIONS: tuple[tuple[str, str, str, str], ...] = (
    ("running", "Running", "\u25cf ", "green"),
    ("queued", "Queued", "\u25cc ", "yellow"),
    ("blocked", "Blocked", "\u25c7 ", "red"),
    ("failed", "Failed", "\u2715 ", "red"),
)


def _normalize_ps_phase(raw_phase: str) -> str:
    low = raw_phase.strip().lower()
    if low in _ACTIVE_PHASES:
        return "running"
    if low in {"queued", "pending"}:
        return "queued"
    if low == "blocked":
        return "blocked"
    if low in {"failed", "error"}:
        return "failed"
    return low


def _summary_row_elapsed(item: Any, style: StyleContext) -> str:
    raw_sec = _unwrap(_get(item, "elapsed_seconds"))
    if isinstance(raw_sec, (int, float)) and not isinstance(raw_sec, bool):
        return format_duration(raw_sec, empty="")
    phase = str(_unwrap(_get(item, "phase", _get(item, "state"))) or "").lower()
    raw_start = _unwrap_str(_get(item, "process_created_at")) or _unwrap_str(_get(item, "running_at"))
    if not raw_start:
        return ""
    try:
        start_dt = datetime.fromisoformat(raw_start.replace("Z", "+00:00"))
    except ValueError:
        return ""
    raw_end = _unwrap_str(_get(item, "finished_at"))
    if raw_end:
        try:
            end_dt = datetime.fromisoformat(raw_end.replace("Z", "+00:00"))
        except ValueError:
            return ""
    else:
        if phase not in _ACTIVE_PHASES:
            return ""
        end_dt = datetime.now(timezone.utc)
    delta = (end_dt - start_dt).total_seconds()
    return format_duration(delta, empty="") if delta >= 0 else ""


def _summary_row_note(item: Any, *, phase: str, style: StyleContext, max_width: int | None = None) -> tuple[str, bool]:
    """Return ``(note_text, force_line2)`` for one borderless ``ps`` task row."""
    if phase in _ACTIVE_PHASES:
        progress = _get(item, "progress")
        if progress is not None and (not isinstance(progress, Mapping) or progress.get("status") != "unavailable"):
            rendered_prog = _progress_summary(progress, style, max_width=max_width)
            if rendered_prog and rendered_prog not in (style.dash, "unavailable"):
                return rendered_prog, True
        psumm = _unwrap_str(_get(item, "progress_summary"))
        if psumm:
            return sanitize_text(psumm, empty=""), True
    if phase == "failed":
        code = _unwrap(_get(item, "exit_code"))
        prefix = f"exit {code}" if isinstance(code, int) and not isinstance(code, bool) else "failed"
        raw_reason = _get(item, "reason") or _get(item, "note") or _get(item, "summary")
        reason_s = ""
        if raw_reason is not None:
            reason_s = (
                _reason_text(raw_reason, empty="")
                if isinstance(raw_reason, (ReasonRef, Mapping))
                else sanitize_text(_unwrap(raw_reason), empty="")
            )
        return (f"{prefix}: {reason_s}" if reason_s and reason_s != prefix else prefix), False
    raw_note = _get(item, "note") or _get(item, "reason") or _get(item, "summary")
    if raw_note is not None:
        text = (
            _reason_text(raw_note, empty="")
            if isinstance(raw_note, (ReasonRef, Mapping))
            else sanitize_text(_unwrap(raw_note), empty="")
        )
        if text:
            return text, False
    deps = _seq(_get(item, "blocking_dependencies")) or _seq(_get(item, "waiting_dependencies"))
    if deps and phase in {"queued", "blocked"}:
        first_dep = sanitize_text(_unwrap(deps[0]), empty="")
        more = f" (+{len(deps) - 1})" if len(deps) > 1 else ""
        if first_dep:
            return f"after {first_dep}{more}", False
    if _get(item, "paused"):
        return "paused", False
    if _get(item, "group_dispatch_paused"):
        return "group dispatch paused", False
    return "", False


def _style_summary_note(note: str, *, phase: str, item: Any, is_rich: bool, style: StyleContext) -> str:
    if not note or is_rich:
        return note
    if phase == "failed":
        return style.fg("red", note)
    if phase == "queued":
        if _get(item, "paused") or _get(item, "group_dispatch_paused"):
            return style.fg("yellow", note)
        if note == "waiting for capacity":
            return style.dim(note)
    if note.startswith("after "):
        return f"{style.dim('after ')}{note[len('after ') :]}"
    return style.dim(note)


def _render_summary_rows(
    items: Sequence[Any],
    style: StyleContext,
    *,
    show_state: bool = False,
    row_cues: Mapping[str, str] | None = None,
) -> list[str]:
    """Render borderless, aligned task rows matching the original ``qexp ps`` visual rhythm."""
    if not items:
        return []
    conn = "\u203a" if style.unicode else "->"
    note_max_width = max(16, style.width - (4 + display_width(conn) + 1))
    group_cap = min(28, max(10, style.width // 4))
    prepared: list[dict[str, Any]] = []
    for item in items:
        tid = sanitize_text(_unwrap(_get(item, "task_id")), empty=style.dash)
        raw_phase = sanitize_text(_unwrap(_get(item, "phase", _get(item, "state"))), empty="unknown").lower()
        name = sanitize_text(_unwrap(_get(item, "name")), empty="")
        has_distinct_name = bool(name and name != tid and not tid.endswith(name))
        res = _resource_label(item, empty="")
        machine = sanitize_text(_unwrap(_get(item, "claim_machine")), empty="")
        raw_group = sanitize_text(_unwrap(_get(item, "group_name", _get(item, "group"))), empty="")
        if raw_group:
            if group_cap is not None and display_width(f"[{raw_group}]") > group_cap:
                group_lbl = f"[{truncate_text(raw_group, max(3, group_cap - 2), ellipsis=style.ellipsis)}]"
            else:
                group_lbl = f"[{raw_group}]"
        else:
            group_lbl = ""
        elapsed = _summary_row_elapsed(item, style)
        note, is_rich = _summary_row_note(item, phase=raw_phase, style=style, max_width=note_max_width)
        prepared.append(
            {
                "item": item,
                "tid": tid,
                "phase": raw_phase,
                "name": name,
                "has_name": has_distinct_name,
                "res": res,
                "machine": machine,
                "group": group_lbl,
                "elapsed": elapsed,
                "note": note,
                "is_rich": is_rich,
            }
        )

    res_w = max((display_width(r["res"]) for r in prepared), default=0)
    mach_w = max((display_width(r["machine"]) for r in prepared), default=0)
    grp_w = max((display_width(r["group"]) for r in prepared), default=0)
    elap_w = max((display_width(r["elapsed"]) for r in prepared), default=0)
    state_w = max((display_width(r["phase"]) for r in prepared), default=0) if show_state else 0
    col_widths = [w for w in (res_w, mach_w, grp_w, elap_w) if w > 0]
    meta_w = sum(col_widths) + 2 * max(0, len(col_widths) - 1)
    max_tid_w = max(display_width(r["tid"]) for r in prepared)
    prefix_w = max_tid_w + (2 + state_w if show_state else 0)
    max_line1_id_w = (style.width - 1) - 4 - meta_w
    meta_on_line2 = style.width < 70 or (max_line1_id_w - prefix_w - 2) < 12

    def _meta_block(r: dict[str, Any], *, pad_trailing: bool) -> str:
        parts: list[str] = []
        if res_w > 0:
            parts.append(pad_text(r["res"], res_w))
        if mach_w > 0:
            parts.append(pad_text(r["machine"], mach_w))
        if grp_w > 0:
            padded_g = pad_text(r["group"], grp_w)
            parts.append(style.dim(padded_g) if r["group"] else padded_g)
        if elap_w > 0:
            if r["elapsed"]:
                parts.append(style.dim(pad_text(r["elapsed"], elap_w, align="right")))
            elif pad_trailing:
                parts.append(" " * elap_w)
        if not pad_trailing:
            while parts and not parts[-1].strip():
                parts.pop()
        return "  ".join(parts)

    def _line2_note(r: dict[str, Any]) -> list[str]:
        note = r["note"]
        if not note:
            return []
        lead_w = 4 + display_width(conn) + 1
        cont_indent = " " * lead_w
        avail = max(16, style.width - lead_w)
        if r["is_rich"]:
            if lead_w + display_width(note) <= style.width:
                return [f"    {style.dim(conn)} {note}"]
            packed: list[str] = []
            sep_w = display_width(style.separator)
            for part in note.split(style.separator):
                if display_width(part) <= avail:
                    if packed and display_width(packed[-1]) + sep_w + display_width(part) <= avail:
                        packed[-1] = f"{packed[-1]}{style.separator}{part}"
                    else:
                        packed.append(part)
                elif "\x1b[" not in part:
                    packed.extend(wrap_text(part, avail))
                else:
                    packed.append(part)
            return [
                f"    {style.dim(conn)} {chunk}" if idx == 0 else f"{cont_indent}{chunk}"
                for idx, chunk in enumerate(packed)
            ]
        wrapped = wrap_text(note, avail)
        out_l: list[str] = []
        for idx, chunk in enumerate(wrapped):
            styled_chunk = _style_summary_note(chunk, phase=r["phase"], item=r["item"], is_rich=False, style=style)
            lead = f"    {style.dim(conn)} " if idx == 0 else cont_indent
            out_l.append(f"{lead}{styled_chunk}")
        return out_l

    rendered: list[str] = []
    if meta_on_line2:
        for r in prepared:
            row_prefix_w = display_width(r["tid"]) + (2 + state_w if show_state else 0)
            id_parts = [style.bold(r["tid"])]
            if show_state:
                id_parts.append(pad_text(r["phase"], state_w))
            if r["has_name"]:
                budget = max(4, (style.width - 1) - 2 - row_prefix_w - 2)
                id_parts.append(truncate_text(r["name"], budget, ellipsis=style.ellipsis))
            lines = ["  " + "  ".join(id_parts)]
            meta_s = _meta_block(r, pad_trailing=False)
            if meta_s:
                lines.append(f"    {meta_s}")
            lines.extend(_line2_note(r))
            if row_cues and r["tid"] in row_cues:
                lines.append(row_cues[r["tid"]])
            rendered.append("\n".join(lines))
        return rendered

    for r in prepared:
        row_prefix_w = display_width(r["tid"]) + (2 + state_w if show_state else 0)
        if r["has_name"]:
            budget = max(4, max_line1_id_w - row_prefix_w - 2)
            t_name = truncate_text(r["name"], budget, ellipsis=style.ellipsis)
            r["trunc_name"] = t_name
            r["name_truncated"] = t_name != r["name"]
            r["actual_id_w"] = row_prefix_w + 2 + display_width(t_name)
        else:
            r["trunc_name"] = ""
            r["name_truncated"] = False
            r["actual_id_w"] = row_prefix_w

    id_col_w = max(r["actual_id_w"] for r in prepared)
    can_inline = all(
        (not r["is_rich"])
        and (not r["name_truncated"])
        and (
            not r["note"]
            or 2 + id_col_w + (2 + meta_w if meta_w else 0) + 2 + display_width(r["note"]) <= style.width - 1
        )
        for r in prepared
    )

    for r in prepared:
        id_parts = [style.bold(r["tid"])]
        if show_state:
            id_parts.append(pad_text(r["phase"], state_w))
        if r["trunc_name"]:
            id_parts.append(r["trunc_name"])
        padded_id = f"{'  '.join(id_parts)}{' ' * max(0, id_col_w - r['actual_id_w'])}"
        has_inline = bool(can_inline and r["note"])
        meta_s = _meta_block(r, pad_trailing=has_inline)
        line1 = f"  {padded_id}  {meta_s}" if meta_s else f"  {padded_id.rstrip()}"
        lines = []
        if has_inline:
            styled_n = _style_summary_note(r["note"], phase=r["phase"], item=r["item"], is_rich=False, style=style)
            lines.append(f"{line1}  {styled_n}")
        else:
            lines.append(line1)
            lines.extend(_line2_note(r))
        if row_cues and r["tid"] in row_cues:
            lines.append(row_cues[r["tid"]])
        rendered.append("\n".join(lines))
    return rendered


def render_summary(payload: Any, ctx: RenderContext) -> str:
    """Render ``ps`` summary (``OutputKind.SUMMARY``) in phase-grouped borderless style."""
    style = _style(ctx)
    projects = _get(payload, "projects")
    if (
        isinstance(projects, Sequence)
        and not isinstance(projects, (str, bytes))
        and _get(payload, "phase_counts") is None
    ):
        if not projects:
            total_projects = _get(payload, "total_projects")
            if isinstance(total_projects, int) and not isinstance(total_projects, bool) and total_projects > 0:
                return render_hero(Hero("idle", "Projects", scalar=f"0 shown ({total_projects} registered)"), style)
            return render_hero(Hero("idle", "Projects", scalar="0 registered"), style)
        rendered = [render_summary(item, ctx) for item in projects]
        next_cursor = _get(payload, "next_cursor")
        if _get(payload, "has_more") and next_cursor:
            cmd_parts = ["qexp", "ps", "--all"]
            group = _unwrap_str(_get(payload, "group")) or _unwrap_str(_get(payload, "group_filter"))
            if group:
                cmd_parts.extend(("--group", shlex.quote(group)))
            limit = _get(payload, "limit")
            if isinstance(limit, int) and not isinstance(limit, bool) and limit > 0:
                cmd_parts.extend(("--limit", str(limit)))
            cmd_parts.extend(("--cursor", str(next_cursor)))
            rendered.append(
                render_cue(
                    Cue("More projects available", command=" ".join(cmd_parts), tone="advisory"),
                    style,
                )
            )
        return "\n\n".join(rendered)
    cov_state, *_ = _coverage_info(payload)
    verified = _is_verified(cov_state)
    counts = _get(payload, "phase_counts")
    counts_map = counts if isinstance(counts, Mapping) else {}
    total_raw = _get(payload, "total_tasks")
    active_sample = _seq(_get(payload, "active_sample"))
    reclassified_blocked = sum(
        1
        for item in active_sample
        if _normalize_ps_phase(sanitize_text(_unwrap(_get(item, "phase", _get(item, "state"))), empty="queued"))
        == "queued"
        and str(_unwrap(_get(item, "reason")) or "").strip().lower() == "dependencies_blocked"
    )
    running_count = int(counts_map.get("running", 0) or 0) if verified else 0
    raw_queued_count = int(counts_map.get("queued", 0) or 0) if verified else 0
    raw_blocked_count = int(counts_map.get("blocked", 0) or 0) if verified else 0
    blocked_shift = min(raw_queued_count, reclassified_blocked) if verified else 0
    queued_count = raw_queued_count - blocked_shift
    blocked_count = raw_blocked_count + blocked_shift
    display_counts_map = (
        {**counts_map, "queued": queued_count, "blocked": blocked_count} if blocked_shift > 0 else counts_map
    )
    active_count = (running_count + queued_count + blocked_count) if verified else None
    failed = int(counts_map.get("failed", 0) or 0) if verified else None

    if not verified:
        hero_state = "unverified" if cov_state == CoverageState.UNVERIFIED.value else "degraded"
    elif running_count > 0:
        hero_state = "running"
    elif queued_count > 0:
        hero_state = "queued"
    elif blocked_count > 0:
        hero_state = "blocked"
    elif failed and (active_count or 0) == 0:
        hero_state = "failed"
    elif total_raw == 0:
        hero_state = "idle"
    else:
        hero_state = "healthy"

    cov_tag = _coverage_tag(cov_state)
    meta_parts = [
        p
        for p in (
            cov_tag if cov_tag and hero_state != cov_state else "",
            f"group {sanitize_text(_get(payload, 'group_filter'))}" if _get(payload, "group_filter") else "",
        )
        if p
    ]
    hero_lines: list[str] = []
    header = _project_header(payload, ctx, style, elide=True)
    if header:
        hero_lines.append(header)
    raw_proj_name = _unwrap_str(_get(payload, "project_name"))
    raw_proj_path = _project_path(payload, ctx)
    if (not raw_proj_name or _HEX_PROJECT_ID_RE.match(raw_proj_name)) and raw_proj_path:
        proj_title = Path(_clean_project_dir(raw_proj_path)).name or raw_proj_name or "Project"
    else:
        proj_title = raw_proj_name or "Project"
    scalar = f"{active_count} active" if active_count is not None else style.placeholder()
    hero_lines.append(
        render_hero(
            Hero(hero_state, proj_title, scalar=scalar, meta=tuple(meta_parts)),
            style,
        )
    )
    cov_cue = _coverage_cue(payload, style)
    if cov_cue:
        hero_lines.append(cov_cue)
    if _get(payload, "progress_evidence_stale"):
        hero_lines.append(render_cue(Cue("Progress evidence is stale", tone="advisory"), style))
    eff_agent_running = _get(payload, "agent_running")
    if eff_agent_running is None:
        eff_agent_running = ctx.local_agent_running
    if eff_agent_running is False:
        hero_lines.append(
            render_cue(
                Cue("Local agent is stopped", command=_agent_start_remediation(payload), tone="advisory"),
                style,
            )
        )
    hero_lines.extend(_hint_cues(payload, style))

    ctx_items = [
        f"{label} {int(display_counts_map.get(label, 0) or 0)}" if verified else f"{label} {style.placeholder()}"
        for label in _PHASE_KEYS
    ]
    paused_q = _get(payload, "paused_queued_count")
    if verified and isinstance(paused_q, int) and paused_q > 0:
        ctx_items.append(f"paused {paused_q}")
    hero_lines.append(render_context_line(ContextLine(tuple(ctx_items)), style))

    blocks: list[str | None] = ["\n".join(hero_lines)]
    failed_sample = _seq(_get(payload, "recent_failed_sample"))
    terminal_sample = _seq(_get(payload, "recent_terminal_sample"))
    all_sample = _seq(_get(payload, "sampled_tasks"))
    proj_path = _project_path(payload)

    row_cues: dict[str, str] = {}
    orphan_cues: list[str] = []
    seen_unsup: set[str] = set()
    for item in (*active_sample, *all_sample):
        tid = sanitize_text(_unwrap(_get(item, "task_id")), empty="")
        if tid and tid in seen_unsup:
            continue
        if cue := _unsupervised_cue(item, ctx, style, project_path=proj_path):
            if tid:
                seen_unsup.add(tid)
                row_cues[tid] = cue
            else:
                orphan_cues.append(cue)

    grouped: dict[str, list[Any]] = {"running": [], "queued": [], "blocked": [], "failed": []}
    seen_ids: set[str] = set()
    for item in active_sample:
        tid = _unwrap_str(_get(item, "task_id"))
        if tid:
            seen_ids.add(tid)
        bucket = _normalize_ps_phase(sanitize_text(_unwrap(_get(item, "phase", _get(item, "state"))), empty="queued"))
        if bucket == "queued" and str(_unwrap(_get(item, "reason")) or "").strip().lower() == "dependencies_blocked":
            bucket = "blocked"
        grouped.setdefault(bucket if bucket in grouped else "queued", []).append(item)
    is_idle = verified and (active_count == 0)
    if not is_idle:
        for item in failed_sample[:5]:
            tid = _unwrap_str(_get(item, "task_id"))
            if tid and tid in seen_ids:
                continue
            if tid:
                seen_ids.add(tid)
            grouped["failed"].append(item)

    placed_cues: set[str] = set()
    for phase_key, heading, glyph, color_name in _PS_SECTIONS:
        sec_items = grouped[phase_key]
        if not sec_items:
            continue
        sec_count = (
            int(display_counts_map.get(phase_key, len(sec_items)) or len(sec_items))
            if verified and phase_key != "failed"
            else len(sec_items)
        )
        prefix = glyph if style.unicode else ""
        heading_line = style.bold(style.fg(color_name, f"{prefix}{heading} ({sec_count})"))
        for it in sec_items:
            if t := sanitize_text(_unwrap(_get(it, "task_id")), empty=""):
                if t in row_cues:
                    placed_cues.add(t)
        sec_rows = _render_summary_rows(sec_items, style, show_state=False, row_cues=row_cues)
        blocks.append("\n".join([heading_line, *sec_rows]))

    remaining_cues = [*(v for k, v in row_cues.items() if k not in placed_cues), *orphan_cues]
    if remaining_cues:
        blocks.append("\n".join(remaining_cues))

    if not active_sample:
        if not verified:
            blocks.append(f"Observation {cov_state} {style.dash} task counts unavailable.")
        elif total_raw == 0 and not failed_sample and not terminal_sample:
            blocks.append("No tasks yet.")
        elif terminal_sample:
            recent_items = terminal_sample[:5]
            blocks.append(
                "\n".join(
                    [
                        style.bold(f"Recent completed ({len(recent_items)}):"),
                        *_render_summary_rows(recent_items, style, show_state=True),
                    ]
                )
            )
    if verified and isinstance(total_raw, int):
        settled_parts = [
            f"{counts_map[k]} {k}" for k in ("succeeded", "completed", "failed", "cancelled") if counts_map.get(k)
        ]
        if settled_parts:
            clean_proj = _clean_project_dir(proj_path) if proj_path else None
            hist_cmd = format_command_hint(
                "history",
                project_path=clean_proj,
                omit_project=bool(ctx.project_context_implicit and clean_proj),
            )
            counts_s = ", ".join(settled_parts)
            single_line = f'{counts_s}{style.separator}run "{hist_cmd}" to view history'
            if display_width(single_line) <= style.width:
                blocks.append(style.dim(single_line))
            else:
                hint_line = f'run "{hist_cmd}" to view history'
                if display_width(hint_line) <= style.width:
                    blocks.append(f"{style.dim(counts_s)}\n{style.dim(hint_line)}")
                else:
                    blocks.append(f"{style.dim(f'{counts_s}{style.separator}history:')}\n  {hist_cmd}")

    suppress_failure_hints = bool(not verified or is_idle or not failed_sample)
    focus = (
        (terminal_sample or all_sample or (None,))[0]
        if (is_idle or not verified)
        else (failed_sample or active_sample or terminal_sample or all_sample or (None,))[0]
    )
    hint_state = {
        "task_id": _unwrap_str(_get(focus, "task_id")) if focus is not None else None,
        "phase": _unwrap_str(_get(focus, "phase", _get(focus, "state"))) if focus is not None else None,
        "active_count": active_count,
        "has_history": bool(terminal_sample)
        or bool(counts_map.get("succeeded") or counts_map.get("completed") or counts_map.get("failed")),
        "agent_running": eff_agent_running,
        "suppress_failure_hints": suppress_failure_hints,
    }
    hint_lines = _hints(OutputKind.SUMMARY, hint_state, payload, ctx, style)
    if hint_lines:
        blocks.append("\n".join(hint_lines))
    if ctx.details:
        blocks.append(
            _details_section(
                payload,
                (
                    ("Total tasks", total_raw),
                    ("Paused queued", paused_q),
                    ("Group filter", _get(payload, "group_filter")),
                    ("Warnings", "; ".join(_seq(_get(payload, "warnings"))) or None),
                ),
                style,
            )
        )
    return _join_blocks(blocks)


def render_history(payload: Any, ctx: RenderContext) -> str:
    """Render paginated task history (``OutputKind.HISTORY``)."""
    style = _style(ctx)
    cov_state, *_ = _coverage_info(payload)
    verified = _is_verified(cov_state)
    items = _seq(_get(payload, "items"))
    next_cursor = _unwrap_str(_get(payload, "next_cursor"))
    lines: list[str] = []
    header = _project_header(payload, ctx, style, elide=False)
    if header:
        lines.append(header)
    cov_cue = _coverage_cue(payload, style)
    if cov_cue:
        lines.append(cov_cue)

    filters = _get(payload, "filters")
    filt_map = filters if isinstance(filters, Mapping) else {}
    hint_state = {
        "next_cursor": next_cursor,
        "phase": _unwrap_str(_get(payload, "phase_filter"))
        or _unwrap_str(_get(payload, "phase"))
        or _unwrap_str(filt_map.get("phase")),
        "group": _unwrap_str(_get(payload, "group_filter"))
        or _unwrap_str(_get(payload, "group"))
        or _unwrap_str(filt_map.get("group")),
        "page_size": _get(payload, "page_size") or filt_map.get("page_size"),
    }
    if not items and not next_cursor:
        lines.append(
            "No completed tasks match this filter."
            if verified
            else f"Observation {cov_state} {style.dash} history unavailable."
        )
        hint_lines = _hints(OutputKind.HISTORY, hint_state, payload, ctx, style)
        lines.extend(hint_lines or [style.dim("Next: qexp ps")])
        if ctx.details:
            lines.extend(
                (
                    "",
                    _details_section(
                        payload,
                        (("Scanned", _get(payload, "scanned_count")), ("Has more", _get(payload, "has_more"))),
                        style,
                    ),
                )
            )
        return "\n".join(lines)

    if not items and next_cursor:
        lines.append("No completed tasks on this page (more entries available).")
    else:
        tag = f" {_coverage_tag(cov_state)}" if _coverage_tag(cov_state) else ""
        lines.append(style.bold(f"History ({len(items)}){tag}:"))
        rows = [
            (
                _unwrap(_get(item, "task_id")),
                _unwrap(_get(item, "phase", _get(item, "state"))),
                _unwrap(_get(item, "name")),
                _unwrap(_get(item, "group_name", _get(item, "group"))),
                _unwrap(_get(item, "exit_code")),
                _unwrap(_get(item, "phase_changed_at", _get(item, "ended_at", _get(item, "finished_at")))),
            )
            for item in items
        ]
        lines.append(
            render_table(
                Table(
                    columns=(
                        TableColumn("Task ID", copyable_id=True),
                        TableColumn("Phase", max_width=12),
                        TableColumn("Name", max_width=28),
                        TableColumn("Group", max_width=18),
                        TableColumn("Exit", max_width=6, align="right"),
                        TableColumn("Ended", max_width=20),
                    ),
                    rows=tuple(rows),
                    empty_message="No completed tasks match this filter.",
                    prune_empty=True,
                ),
                style,
            )
        )
    hint_lines = _hints(OutputKind.HISTORY, hint_state, payload, ctx, style)
    if hint_lines:
        lines.extend(("", "\n".join(hint_lines)))
    if ctx.details:
        lines.extend(
            (
                "",
                _details_section(
                    payload,
                    (
                        ("Scanned", _get(payload, "scanned_count")),
                        ("Has more", _get(payload, "has_more")),
                        ("Next cursor", next_cursor),
                    ),
                    style,
                ),
            )
        )
    return "\n".join(lines)


def _render_task_show_impl(payload: Any, ctx: RenderContext, *, kind: OutputKind, watch: bool) -> str:
    style = _style(ctx)
    cov_state, *_ = _coverage_info(payload)
    obs_state = _unwrap_str(_get(payload, "observation_state")) or "available"
    data_known = _is_verified(cov_state) and obs_state == "available"
    task_id = sanitize_text(_unwrap(_get(payload, "task_id")), empty=style.dash)
    phase = sanitize_text(_unwrap(_get(payload, "phase", _get(payload, "state"))), empty="unknown")
    name = _get(payload, "name")
    group = _unwrap_str(_get(payload, "group_name", _get(payload, "group")))
    meta = [_resource_label(payload, known=data_known, empty=style.dash)]
    if group:
        meta.append(f"group {sanitize_text(group)}")
    eff_prio = _unwrap_str(_get(payload, "effective_priority"))
    if eff_prio and eff_prio != "normal":
        meta.append(sanitize_text(eff_prio))
    if _get(payload, "paused"):
        meta.append("paused")
    if _coverage_tag(cov_state):
        meta.append(_coverage_tag(cov_state))
    hero = Hero(phase, task_id, scalar=str(name) if name else None, meta=tuple(meta))
    lines = [
        _hero_with_spinner(
            hero, style, spin=watch and phase in _ACTIVE_PHASES, step=int(_get(payload, "spinner_step", 0) or 0)
        )
    ]
    for cue in (
        _coverage_cue(payload, style),
        render_cue(Cue("Progress evidence is stale", tone="advisory"), style)
        if _get(payload, "progress_evidence_stale")
        else None,
        _unsupervised_cue(payload, ctx, style),
        *_hint_cues(payload, style),
    ):
        if cue:
            lines.append(cue)
    blocking = _seq(_get(payload, "blocking_dependencies"))
    if blocking:
        lines.append(
            render_cue(
                Cue(f"Waiting on {', '.join(sanitize_text(_unwrap(d)) for d in blocking)}", tone="advisory"), style
            )
        )

    attempt_count = _get(payload, "attempt_count")
    ctx_parts = [
        f"Placement {_placement_label(payload, empty=style.dash)}",
        f"Attempts {style.placeholder(attempt_count if data_known else None)}",
    ]
    created_at = _unwrap_str(_get(payload, "created_at"))
    updated_at = _unwrap_str(_get(payload, "phase_changed_at"))
    if created_at:
        ctx_parts.append(f"Created {sanitize_text(created_at)}")
    if updated_at and updated_at != created_at:
        ctx_parts.append(f"Updated {sanitize_text(updated_at)}")
    lines.append(render_context_line(ContextLine(tuple(ctx_parts)), style))
    raw_cmd = _get(payload, "command")
    if isinstance(raw_cmd, Sequence) and not isinstance(raw_cmd, (str, bytes)) and raw_cmd:
        cmd_str = shlex.join(str(x) for x in raw_cmd)
        shown_cmd = cmd_str if ctx.details else (cmd_str[:77] + style.ellipsis if len(cmd_str) > 80 else cmd_str)
        lines.append(rail_indent(f"Command: {sanitize_text(shown_cmd)}", style))
    progress = _get(payload, "progress")
    policy_enabled = _get(payload, "progress_policy_enabled")
    if policy_enabled is None and progress is not None:
        policy_enabled = _get(progress, "policy_enabled")
    if policy_enabled is None and (spec_ref := _get(payload, "spec_ref")) is not None:
        lp = _get(spec_ref, "live_progress")
        if isinstance(lp, bool):
            policy_enabled = lp
    prog_status = str(_unwrap(_get(progress, "status")) or "").strip().lower() if progress is not None else ""
    if progress is not None and prog_status == "available":
        obs_detail = (
            _unwrap_str(_get(progress, "observation_state")) or _unwrap_str(_get(progress, "detail")) or "available"
        )
        lines.append(rail_indent(f"Progress: {_progress_summary(progress, style)}", style))
        prog_obs = {
            "status": "available",
            "observation_state": obs_detail,
            "reported_at": _unwrap_str(_get(progress, "reported_at")),
            "advanced_at": _unwrap_str(_get(progress, "advanced_at")),
            "progress": {
                "activity": _get(progress, "activity"),
                "overall": _get(progress, "overall"),
                "metrics": _get(progress, "metrics"),
                "completeness": _get(progress, "completeness"),
            },
        }
        prog_eta = _get(progress, "eta_seconds")
        detail_pairs = format_progress_details(
            prog_obs,
            include_metrics=ctx.details,
            eta_seconds=prog_eta if isinstance(prog_eta, (int, float)) else None,
        )
        for k_lbl, v_val in detail_pairs:
            if k_lbl == "Progress" or v_val is None:
                continue
            if not ctx.details and k_lbl in {
                "Progress status",
                "Progress reported",
                "Progress advanced",
                "Message",
            }:
                continue
            lines.append(rail_indent(f"{k_lbl}: {_ascii_text(sanitize_text(v_val), style)}", style))
    else:
        absence_label, obs_detail = _format_progress_absence(
            progress,
            phase=phase,
            attempt_count=attempt_count,
            policy_enabled=policy_enabled if isinstance(policy_enabled, bool) else None,
        )
        if absence_label is not None:
            lines.append(rail_indent(f"Progress: {absence_label}", style))
        if ctx.details and obs_detail:
            lines.append(rail_indent(f"Progress status: {sanitize_text(obs_detail)}", style))
    attempt = _get(payload, "current_attempt")
    if attempt is not None:
        att_parts = [
            f"Attempt #{style.placeholder(_get(attempt, 'attempt_number'))}",
            sanitize_text(_get(attempt, "phase")),
        ]
        if _get(attempt, "machine_name"):
            att_parts.append(f"machine {sanitize_text(_get(attempt, 'machine_name'))}")
        att_gpus = _seq(_get(attempt, "gpu_ids"))
        if att_gpus:
            att_parts.append(f"GPU {','.join(str(g) for g in att_gpus)}")
        elif _get(attempt, "cpu_slots") is not None:
            att_parts.append(f"CPU {_get(attempt, 'cpu_slots')}")
        if _get(attempt, "exit_code") is not None:
            att_parts.append(f"exit {_get(attempt, 'exit_code')}")
        lines.append(rail_indent(style.separator.join(att_parts), style))
        att_started = _unwrap_str(_get(attempt, "started_at"))
        att_ended = _unwrap_str(_get(attempt, "ended_at"))
        if att_started or att_ended:
            ts_parts = []
            if att_started:
                ts_parts.append(f"started {sanitize_text(att_started)}")
            if att_ended:
                ts_parts.append(f"ended {sanitize_text(att_ended)}")
            lines.append(rail_indent(style.separator.join(ts_parts), style))

    blocks: list[str | None] = ["\n".join(lines)]
    hint_state = {
        "task_id": _unwrap_str(_get(payload, "task_id")),
        "phase": phase,
        "unsupervised_claim": bool(_get(payload, "unsupervised_claim") or _get(payload, "unsupervised_active_claim")),
        "unsupervised_attempt_id": _unwrap_str(_get(payload, "unsupervised_attempt_id"))
        or _unwrap_str(_get(attempt, "attempt_id")),
    }
    hint_lines = _hints(kind, hint_state, payload, ctx, style)
    if hint_lines:
        blocks.append("\n".join(hint_lines))
    if ctx.details:
        extra: list[tuple[str, Any]] = [
            ("Observation state", obs_state),
            ("Lane", _get(payload, "lane")),
            ("Group priority", _get(payload, "group_priority")),
            ("Task expedited", _get(payload, "expedited")),
            ("Effective priority", _get(payload, "effective_priority")),
            ("Queue rank", _get(payload, "queue_rank")),
            ("Dependencies", ", ".join(sanitize_text(_unwrap(d)) for d in _seq(_get(payload, "dependencies"))) or None),
        ]
        if attempt is not None:
            extra.extend(
                (
                    ("Attempt ID", _get(attempt, "attempt_id")),
                    ("Fencing token", _get(attempt, "fencing_token")),
                    ("Launch ID", _get(attempt, "launch_id")),
                    ("Log path", _get(attempt, "log_path")),
                )
            )
        if progress is not None:
            extra.extend(
                (
                    ("Progress source", _get(progress, "source")),
                    ("Protocol version", _get(progress, "protocol_version")),
                    ("Progress detail", _get(progress, "detail")),
                )
            )
        blocks.append(_details_section(payload, extra, style))
    return _join_blocks(blocks)


def render_task_show(payload: Any, ctx: RenderContext) -> str:
    """Render single task view (``OutputKind.TASK_SHOW``)."""
    return _render_task_show_impl(payload, ctx, kind=OutputKind.TASK_SHOW, watch=False)


def render_task_watch(payload: Any, ctx: RenderContext) -> str:
    """Render live watching task view (``OutputKind.TASK_WATCH``)."""
    return _render_task_show_impl(payload, ctx, kind=OutputKind.TASK_WATCH, watch=True)


def render_task_why(payload: Any, ctx: RenderContext) -> str:
    """Render task readiness/failure diagnosis (``OutputKind.TASK_WHY``)."""
    style = _style(ctx)
    cov_state, *_ = _coverage_info(payload)
    task_id = sanitize_text(_unwrap(_get(payload, "task_id")), empty=style.dash)
    phase = sanitize_text(_unwrap(_get(payload, "phase", _get(payload, "state"))), empty="unknown")
    ready = bool(_get(payload, "ready"))
    g_state = _unwrap_str(_get(payload, "group_dispatch_state"))
    cov_tag = _coverage_tag(cov_state)
    eff_prio = _unwrap_str(_get(payload, "effective_priority"))
    meta = [
        p
        for p in (
            f"group {sanitize_text(_get(payload, 'group_name'))}" if _get(payload, "group_name") else "",
            f"group {sanitize_text(g_state)}" if g_state and g_state.lower() != "active" else "",
            sanitize_text(eff_prio) if eff_prio and eff_prio != "normal" else "",
            cov_tag if cov_tag and phase != cov_state else "",
        )
        if p
    ]
    scalar = "ready" if ready and _is_verified(cov_state) else None
    head = [render_hero(Hero(phase, task_id, scalar=scalar, meta=tuple(meta)), style)]
    for cue in (
        _coverage_cue(payload, style),
        render_cue(Cue("Progress evidence is stale", tone="advisory"), style)
        if _get(payload, "progress_evidence_stale")
        else None,
        _unsupervised_cue(payload, ctx, style),
        *_hint_cues(payload, style),
    ):
        if cue:
            head.append(cue)

    reasons = _seq(_get(payload, "reasons"))
    blocking, satisfied = _seq(_get(payload, "blocking_dependencies")), _seq(_get(payload, "satisfied_dependencies"))
    reason_keys = {str(_unwrap(r) or "").strip().lower() for r in reasons}
    only_dep_reason = bool(blocking) and reason_keys.issubset({"dependencies_waiting", "dependencies_blocked"})

    if only_dep_reason:
        dep_ids = ", ".join(sanitize_text(_unwrap(d)) for d in blocking)
        noun = "upstream dependency" if len(blocking) == 1 else "upstream dependencies"
        verb = "Blocked by" if "dependencies_blocked" in reason_keys else "Waiting on"
        head.append(rail_indent(f"{verb} {len(blocking)} {noun}: {dep_ids}", style))
    elif _get(payload, "summary"):
        summary_text = sanitize_text(_get(payload, "summary"))
        for raw_code, label in _HUMAN_REASON_LABELS.items():
            if raw_code in summary_text:
                summary_text = summary_text.replace(raw_code, label)
        head.append(rail_indent(summary_text, style))

    blocks: list[str | None] = ["\n".join(head)]
    if reasons and not only_dep_reason:
        human_reasons = [humanize_reason(r) for r in reasons]
        raw_sum = sanitize_text(_get(payload, "summary"), empty="")
        if not (len(human_reasons) == 1 and human_reasons[0] in raw_sum):
            blocks.append("\n".join([style.bold("Reasons:"), *(f"  - {r}" for r in human_reasons)]))
    if (blocking and not only_dep_reason) or satisfied:
        dep_lines = [style.bold("Dependencies:")]
        if blocking and not only_dep_reason:
            dep_lines.append(f"  Blocking: {', '.join(sanitize_text(_unwrap(d)) for d in blocking)}")
        if satisfied:
            dep_lines.append(f"  Satisfied: {', '.join(sanitize_text(_unwrap(d)) for d in satisfied)}")
        blocks.append("\n".join(dep_lines))
    last_attempt = _get(payload, "last_attempt")
    if last_attempt is not None:
        parts = [
            f"Attempt #{style.placeholder(_get(last_attempt, 'attempt_number'))}",
            sanitize_text(_get(last_attempt, "phase")),
        ]
        if _get(last_attempt, "machine_name"):
            parts.append(f"machine {sanitize_text(_get(last_attempt, 'machine_name'))}")
        if _get(last_attempt, "exit_code") is not None:
            parts.append(f"exit {_get(last_attempt, 'exit_code')}")
        blocks.append(style.separator.join(parts))
    tail = _get(payload, "failure_log_tail")
    if isinstance(tail, str) and tail:
        blocks.append("\n".join([style.bold("Log tail:"), *(f"  {sanitize_text(line)}" for line in tail.splitlines())]))
    hint_state = {
        "task_id": _unwrap_str(_get(payload, "task_id")),
        "phase": phase,
        "has_log": bool(tail) if tail is not None else bool(_get(payload, "has_log", True)),
        "blocking_dependency": _unwrap_str(blocking[0]) if blocking else None,
        "capacity_blocked": not ready and phase in {"queued", "blocked"} and not blocking,
        "unsupervised_claim": bool(_get(payload, "unsupervised_claim") or _get(payload, "unsupervised_active_claim")),
        "unsupervised_attempt_id": _unwrap_str(_get(payload, "unsupervised_attempt_id"))
        or _unwrap_str(_get(last_attempt, "attempt_id")),
    }
    hint_lines = _hints(OutputKind.TASK_WHY, hint_state, payload, ctx, style)
    if hint_lines:
        blocks.append("\n".join(hint_lines))
    if ctx.details:
        blocks.append(
            _details_section(
                payload,
                (
                    ("Ready", ready),
                    ("Group priority", _get(payload, "group_priority")),
                    ("Task expedited", _get(payload, "expedited")),
                    ("Effective priority", _get(payload, "effective_priority")),
                    ("Queue rank", _get(payload, "queue_rank")),
                    ("Attempt ID", _get(last_attempt, "attempt_id") if last_attempt is not None else None),
                    (
                        "Attempt reason",
                        _reason_text(_get(last_attempt, "reason"), empty=style.dash)
                        if last_attempt is not None
                        else None,
                    ),
                ),
                style,
            )
        )
    return _join_blocks(blocks)


def _task_list_display_options(payload: Any) -> tuple[str | None, tuple[str, ...] | None]:
    filters = _get(payload, "filters")
    filt_map = filters if isinstance(filters, Mapping) else {}
    view = _unwrap_str(_get(payload, "view")) or _unwrap_str(filt_map.get("view"))
    raw_fields = _get(payload, "fields") or filt_map.get("fields")
    fields_t = tuple(str(f) for f in raw_fields) if isinstance(raw_fields, (list, tuple)) and raw_fields else None
    return view, fields_t


def render_task_list(payload: Any, ctx: RenderContext) -> str:
    """Render task listing table (``OutputKind.TASK_LIST``)."""
    style = _style(ctx)
    items = _seq(_get(payload, "items", payload if isinstance(payload, Sequence) else ()))
    view, fields_t = _task_list_display_options(payload)
    cov_cue = _coverage_cue(payload, style)
    blocks: list[str | None] = [
        cov_cue,
        _task_table(
            items,
            style,
            empty_message="No tasks match this filter.",
            include_extra=True,
            view=view,
            fields=fields_t,
        ),
    ]
    total_matched = _get(payload, "total_matched")
    if isinstance(total_matched, int) and total_matched > len(items):
        blocks.append(
            render_cue(
                Cue(
                    f"Showing {len(items)} of {total_matched} tasks (pass --limit or --page-size/--cursor for more)",
                    tone="info",
                ),
                style,
            )
        )
    if ctx.details:
        blocks.append(
            _details_section(
                payload,
                (("Scanned", _get(payload, "scanned_count")), ("Total matched", total_matched)),
                style,
            )
        )
    return _join_blocks(blocks)


def render_task_page(payload: Any, ctx: RenderContext) -> str:
    """Render paginated task listing (``OutputKind.TASK_PAGE``)."""
    style = _style(ctx)
    items = _seq(_get(payload, "items"))
    next_cursor = _unwrap_str(_get(payload, "next_cursor"))
    view, fields_t = _task_list_display_options(payload)
    blocks: list[str | None] = [
        _coverage_cue(payload, style),
        _task_table(
            items,
            style,
            empty_message="No tasks on this page.",
            include_extra=True,
            view=view,
            fields=fields_t,
        ),
    ]
    if next_cursor or _get(payload, "has_more"):
        if next_cursor:
            filters = _get(payload, "filters")
            filt_map = filters if isinstance(filters, Mapping) else {}
            cont_args: list[str] = [f"--cursor={next_cursor}" if next_cursor.startswith("-") else "--cursor"]
            if not next_cursor.startswith("-"):
                cont_args.append(next_cursor)
            if view:
                cont_args.extend(("--view", view))
            elif fields_t:
                cont_args.extend(("--fields", ",".join(fields_t)))
            for opt_key, flag in (("phase", "--phase"), ("group", "--group"), ("name", "--name")):
                val = _unwrap_str(_get(payload, opt_key)) or _unwrap_str(filt_map.get(opt_key))
                if val:
                    if val.startswith("-"):
                        cont_args.append(f"{flag}={val}")
                    else:
                        cont_args.extend((flag, val))
            order_val = _unwrap_str(_get(payload, "order")) or _unwrap_str(filt_map.get("order"))
            if order_val and order_val != "task-id":
                cont_args.extend(("--order", order_val))
            page_size = _get(payload, "page_size")
            if page_size is None:
                page_size = filt_map.get("page_size")
            if isinstance(page_size, int) and not isinstance(page_size, bool) and page_size > 0:
                cont_args.extend(("--page-size", str(page_size)))
            raw_proj = _project_path(payload, ctx)
            clean_proj = _clean_project_dir(raw_proj) if raw_proj else None
            cont_cmd = format_command_hint(
                "task list",
                *cont_args,
                project_path=clean_proj,
                omit_project=bool(ctx.project_context_implicit and clean_proj),
            )
            blocks.append(style.dim(f"Next: {cont_cmd}"))
        else:
            blocks.append(render_cue(Cue("More tasks available", tone="info"), style))
    if ctx.details:
        blocks.append(
            _details_section(
                payload,
                (
                    ("Scanned", _get(payload, "scanned_count")),
                    ("Total matched", _get(payload, "total_matched")),
                    ("Has more", _get(payload, "has_more")),
                    ("Next cursor", next_cursor),
                ),
                style,
            )
        )
    return _join_blocks(blocks)


def render_task_wait(payload: Any, ctx: RenderContext) -> str:
    """Render single-task wait outcome (``OutputKind.TASK_WAIT``)."""
    style = _style(ctx)
    task_id = sanitize_text(_unwrap(_get(payload, "task_id")), empty=style.dash)
    phase = sanitize_text(_unwrap(_get(payload, "phase")), empty="unknown")
    terminal, timed_out = bool(_get(payload, "terminal")), bool(_get(payload, "timed_out"))
    lines = [
        render_hero(
            Hero(
                "unknown" if timed_out else (phase if terminal else "running"),
                task_id,
                scalar=format_duration(_get(payload, "elapsed_seconds"), empty=style.dash),
            ),
            style,
        )
    ]
    if cov_cue := _coverage_cue(payload, style):
        lines.append(cov_cue)
    if timed_out:
        lines.append(render_cue(Cue("Timed out waiting for task completion", tone="advisory"), style))
    if _get(payload, "exit_code") is not None:
        lines.append(rail_indent(f"Exit code: {_get(payload, 'exit_code')}", style))
    if _get(payload, "summary"):
        lines.append(rail_indent(sanitize_text(_get(payload, "summary")), style))
    hint_lines = _hints(
        OutputKind.TASK_WAIT, {"task_id": _unwrap_str(_get(payload, "task_id")), "phase": phase}, payload, ctx, style
    )
    blocks: list[str | None] = ["\n".join(lines), "\n".join(hint_lines) if hint_lines else None]
    if ctx.details:
        blocks.append(
            _details_section(
                payload,
                (("Terminal", terminal), ("Timed out", timed_out), ("Attempt ID", _get(payload, "attempt_id"))),
                style,
            )
        )
    return _join_blocks(blocks)


def render_task_queue_control(payload: Any, ctx: RenderContext) -> str:
    """Render task queue control receipt (``OutputKind.TASK_QUEUE_CONTROL``)."""
    style = _style(ctx)
    items = _seq(_get(payload, "items"))
    if items or _get(payload, "applied_count") is not None:
        # Flatten nested multi-target BatchMutationResult dicts (e.g., task placement set with multiple targets).
        flat_items: list[Any] = []
        for entry in items:
            nested = _seq(_get(entry, "items"))
            if nested:
                flat_items.extend(nested)
            else:
                flat_items.append(entry)
        op = sanitize_text(_get(payload, "operation", _get(payload, "action")), empty="update")
        item_dry_run = any(
            isinstance(_get(it, "details"), Mapping) and bool(_get(it, "details").get("dry_run")) for it in flat_items
        )
        is_dry = (
            any(_get(it, "status") == "dry_run" for it in flat_items)
            or bool(_get(payload, "dry_run"))
            or op.endswith(":dry_run")
            or item_dry_run
        )
        conflicts = _get(payload, "conflict_count")
        if conflicts is None:
            conflicts = sum(1 for it in flat_items if _get(it, "status") == "conflict")
        applied = _get(payload, "applied_count")
        skipped = _get(payload, "skipped_count")
        failed = _get(payload, "failed_count")
        previewed = sum(
            1
            for it in flat_items
            if _get(it, "status") == "dry_run"
            or (is_dry and isinstance(_get(it, "details"), Mapping) and _get(it, "details").get("eligible") is True)
        )
        skipped_eligible_previews = sum(
            1
            for it in flat_items
            if is_dry
            and _get(it, "status") == "skipped"
            and isinstance(_get(it, "details"), Mapping)
            and _get(it, "details").get("eligible") is True
        )
        if applied is None:
            applied = sum(1 for it in flat_items if _get(it, "status") == "applied")
            skipped = sum(
                1
                for it in flat_items
                if _get(it, "status") == "skipped"
                and not (
                    is_dry and isinstance(_get(it, "details"), Mapping) and _get(it, "details").get("eligible") is True
                )
            )
            failed = sum(1 for it in flat_items if _get(it, "status") in {"failed", "not_found"})
        if is_dry:
            applied = 0
            # Avoid double-counting eligible previews encoded as skipped when skipped_count came from BatchMutationResult.
            if _get(payload, "skipped_count") is not None and skipped_eligible_previews > 0:
                skipped = max(0, int(skipped or 0) - skipped_eligible_previews)
        has_issue = (failed or 0) > 0 or (conflicts or 0) > 0
        hero_state = "failed" if has_issue else ("starting" if is_dry else ("ok" if (applied or 0) > 0 else "skipped"))
        scalar = (
            "dry run"
            if is_dry
            else (f"{conflicts} conflict" if (conflicts or 0) > 0 and not applied else f"{applied} applied")
        )
        lines = [render_hero(Hero(hero_state, f"Task {op}", scalar=scalar), style)]
        parts = (
            [f"{previewed} previewed", "0 applied", f"{skipped or 0} skipped", f"{failed or 0} failed"]
            if is_dry
            else [f"{applied} applied", f"{skipped or 0} skipped", f"{failed or 0} failed"]
        )
        if conflicts:
            parts.append(f"{conflicts} conflict")
        lines.append(render_context_line(ContextLine(tuple(parts)), style))
        if _get(payload, "warning"):
            lines.append(render_cue(Cue(sanitize_text(_get(payload, "warning")), tone="advisory"), style))
        preserved_labels: list[str] = []
        payload_worker = _unwrap_str(_get(payload, "worker")) or _unwrap_str(_get(payload, "target_machine"))
        hint_worker: str | None = payload_worker
        hint_task_id: str | None = None
        fallback_task_id: str | None = None
        for it in flat_items:
            it_tid = _unwrap_str(_get(it, "task_id"))
            if fallback_task_id is None and it_tid:
                fallback_task_id = it_tid
            det = _get(it, "details")
            if not isinstance(det, Mapping):
                continue
            it_worker = (
                _unwrap_str(det.get("target_machine"))
                or _unwrap_str(det.get("worker"))
                or _unwrap_str(det.get("machine_name"))
            )
            if hint_task_id is None and it_tid and it_worker:
                hint_task_id = it_tid
                hint_worker = it_worker
            pmode = _unwrap_str(det.get("preserved_placement_mode"))
            pmachines = _seq(det.get("preserved_placement_machines"))
            if pmode == "group":
                label = "group"
            elif pmachines:
                label = ",".join(sanitize_text(_unwrap(m)) for m in pmachines)
            elif pmode:
                label = sanitize_text(pmode)
            else:
                continue
            if label not in preserved_labels:
                preserved_labels.append(label)
        if hint_task_id is None:
            hint_task_id = fallback_task_id
        if preserved_labels:
            lines.append(render_cue(Cue(f"Preserved placement: {'; '.join(preserved_labels)}", tone="info"), style))
        rows = [
            (
                _unwrap(_get(it, "task_id")),
                _unwrap(_get(it, "status")),
                _get(it, "message")
                or (_reason_text(_get(it, "reason"), empty=style.dash) if _get(it, "reason") else style.dash),
            )
            for it in flat_items
        ]
        is_gather_family = op.startswith(("gather", "ungather"))
        hint_action = "gather" if (is_gather_family and hint_worker) else op
        hint_lines = (
            _hints(
                OutputKind.TASK_QUEUE_CONTROL,
                {"action": hint_action, "worker": hint_worker, "task_id": hint_task_id},
                payload,
                ctx,
                style,
            )
            if is_gather_family
            else []
        )
        blocks: list[str | None] = [
            "\n".join(lines),
            render_table(
                Table(
                    columns=(
                        TableColumn("Task ID", copyable_id=True),
                        TableColumn("Status", max_width=12),
                        TableColumn("Message", max_width=48),
                    ),
                    rows=tuple(rows),
                    empty_message="No tasks matched.",
                ),
                style,
            )
            if rows
            else None,
            "\n".join(hint_lines) if hint_lines else None,
        ]
        return _join_blocks(blocks)
    action = sanitize_text(_get(payload, "action", _get(payload, "operation")), empty="update")
    outcome = sanitize_text(_get(payload, "outcome", _get(payload, "status")), empty="unknown")
    task_id = _unwrap_str(_get(payload, "task_id"))
    worker = _unwrap_str(_get(payload, "worker"))
    title = f"Task {action}" + (f" ({sanitize_text(task_id)})" if task_id else "")
    lines = [render_hero(Hero(outcome, title, scalar="dry run" if _get(payload, "dry_run") else None), style)]
    if worker:
        lines.append(rail_indent(f"Worker: {sanitize_text(worker)}", style))
    if _get(payload, "message"):
        lines.append(rail_indent(sanitize_text(_get(payload, "message")), style))
    hint_lines = _hints(
        OutputKind.TASK_QUEUE_CONTROL, {"action": action, "worker": worker, "task_id": task_id}, payload, ctx, style
    )
    blocks = ["\n".join(lines), "\n".join(hint_lines) if hint_lines else None]
    if ctx.details:
        blocks.append(
            _details_section(
                payload,
                (
                    ("Outcome", outcome),
                    ("Queue rank", _get(payload, "queue_rank")),
                    ("Revision", _get(payload, "revision")),
                    ("Operation ID", _get(payload, "operation_id")),
                    ("Preserved placement", _get(payload, "preserved_placement")),
                ),
                style,
            )
        )
    return _join_blocks(blocks)


def render_task_recover_prelaunch(payload: Any, ctx: RenderContext) -> str:
    """Render prelaunch observation/recovery view (``OutputKind.TASK_RECOVER_PRELAUNCH``)."""
    style = _style(ctx)
    attempt_id = _unwrap_str(_get(payload, "attempt_id"))
    task_id = _unwrap_str(_get(payload, "task_id"))
    action = _unwrap_str(_get(payload, "action"))
    outcome = _unwrap_str(_get(payload, "outcome"))
    if action is not None or outcome is not None:
        status_text = sanitize_text(outcome or _get(payload, "status"), empty="ok")
        target_label = sanitize_text(attempt_id or task_id) if (attempt_id or task_id) else "attempt"
        lines = [render_hero(Hero(status_text, f"Unstick {target_label}", scalar=action), style)]
        shared_requeued = _get(payload, "shared_requeued")
        committed_phase = _unwrap_str(_get(payload, "committed_phase"))
        local_cleanup = _unwrap_str(_get(payload, "local_reservation_cleanup"))
        if cov_cue := _coverage_cue(payload, style):
            lines.append(cov_cue)
        ctx_parts = []
        if task_id:
            ctx_parts.append(f"Task {sanitize_text(task_id)}")
        if action:
            ctx_parts.append(f"Action {sanitize_text(action)}")
        if shared_requeued is not None:
            ctx_parts.append(f"Shared requeued {'yes' if shared_requeued else 'no'}")
        if committed_phase:
            ctx_parts.append(f"Committed phase {sanitize_text(committed_phase)}")
        if local_cleanup:
            ctx_parts.append(f"Local cleanup {sanitize_text(local_cleanup)}")
        if _get(payload, "reason"):
            ctx_parts.append(f"Reason {_reason_text(_get(payload, 'reason'), empty=style.dash)}")
        if ctx_parts:
            lines.append(render_context_line(ContextLine(tuple(ctx_parts)), style))
        if local_cleanup == "pending_local_cleanup":
            lines.append(
                render_cue(
                    Cue("Local reservation cleanup pending; GPU remains occupied until cleaned", tone="advisory"),
                    style,
                )
            )
        if _get(payload, "message"):
            lines.append(rail_indent(sanitize_text(_get(payload, "message")), style))
        blocks: list[str | None] = ["\n".join(lines)]
        if ctx.details:
            blocks.append(
                _details_section(
                    payload,
                    (
                        ("Task ID", task_id),
                        ("Attempt ID", attempt_id),
                        ("Action", action),
                        ("Outcome", outcome),
                        ("Shared requeued", shared_requeued),
                        ("Committed phase", committed_phase),
                        ("Local reservation cleanup", local_cleanup),
                    ),
                    style,
                )
            )
        return _join_blocks(blocks)
    lines = [
        render_hero(
            Hero(
                sanitize_text(_get(payload, "status"), empty="unknown"),
                f"Prelaunch {sanitize_text(attempt_id)}" if attempt_id else "Prelaunch observation",
            ),
            style,
        )
    ]
    if cov_cue := _coverage_cue(payload, style):
        lines.append(cov_cue)
    ctx_parts = [f"Intent pending: {'yes' if _get(payload, 'intent_pending') else 'no'}"]
    for label, key in (("Launch aborted", "launch_aborted_status"), ("Responsibility", "responsibility_state")):
        if _get(payload, key):
            ctx_parts.append(f"{label}: {sanitize_text(_get(payload, key))}")
    lines.append(render_context_line(ContextLine(tuple(ctx_parts)), style))
    blocks = ["\n".join(lines)]
    if ctx.details:
        blocks.append(
            _details_section(payload, (("Project ID", _get(payload, "project_id")), ("Attempt ID", attempt_id)), style)
        )
    return _join_blocks(blocks)


def render_dependencies(payload: Any, ctx: RenderContext) -> str:
    """Render task dependency inspection/mutation view (``OutputKind.DEPENDENCIES``)."""
    style = _style(ctx)
    task_id = _unwrap_str(_get(payload, "task_id"))
    action = sanitize_text(_get(payload, "action", _get(payload, "operation")), empty="show")
    lines = [
        render_hero(
            Hero(
                sanitize_text(_get(payload, "status", "ok")),
                f"Dependencies {sanitize_text(task_id)}" if task_id else f"Dependencies ({action})",
            ),
            style,
        )
    ]
    if cov_cue := _coverage_cue(payload, style):
        lines.append(cov_cue)
    any_dep = False
    primary_deps = (
        _seq(_get(payload, "dependencies"))
        or _seq(_get(payload, "depends_on"))
        or _seq(_get(payload, "depends_on_task_ids"))
    )
    prev_deps = _seq(_get(payload, "previous_depends_on_task_ids"))
    if primary_deps:
        any_dep = True
        lines.append(f"  Dependencies: {', '.join(sanitize_text(_unwrap(v)) for v in primary_deps)}")
    added = _seq(_get(payload, "added"))
    removed = _seq(_get(payload, "removed"))
    if not added and not removed and _get(payload, "previous_depends_on_task_ids") is not None:
        cur_set = [sanitize_text(_unwrap(v)) for v in primary_deps]
        prev_set = [sanitize_text(_unwrap(v)) for v in prev_deps]
        added = tuple(v for v in cur_set if v not in prev_set)
        removed = tuple(v for v in prev_set if v not in cur_set)
    for label, vals in (
        ("Blocking", _seq(_get(payload, "blocking_dependencies"))),
        ("Satisfied", _seq(_get(payload, "satisfied_dependencies"))),
        ("Added", added),
        ("Removed", removed),
    ):
        if vals:
            any_dep = True
            lines.append(f"  {label}: {', '.join(sanitize_text(_unwrap(v)) for v in vals)}")
    if not any_dep:
        lines.append(rail_indent("No dependencies.", style))
    blocks: list[str | None] = ["\n".join(lines)]
    if ctx.details:
        blocks.append(_details_section(payload, (("Action", action), ("Revision", _get(payload, "revision"))), style))
    return _join_blocks(blocks)


def render_batch_mutation(payload: Any, ctx: RenderContext) -> str:
    """Render guarded batch mutation outcome (``OutputKind.BATCH_MUTATION``)."""
    style = _style(ctx)
    op = sanitize_text(_get(payload, "operation", _get(payload, "action")), empty="mutation").capitalize()
    summary_parts = [
        f"{style.placeholder(_get(payload, 'applied_count'))} applied",
        f"{style.placeholder(_get(payload, 'skipped_count'))} skipped",
        f"{style.placeholder(_get(payload, 'failed_count'))} failed",
    ]
    if (conflict := int(_get(payload, "conflict_count", 0) or 0)) > 0:
        summary_parts.append(f"{conflict} conflict")
    lines = [f"{style.bold(f'{op}:')} {style.separator.join(summary_parts)}"]
    if _get(payload, "aborted"):
        lines.append(render_cue(Cue("Batch operation aborted early", tone="blocking"), style))
    items = _seq(_get(payload, "items"))
    raw_warnings = _seq(_get(payload, "warnings"))
    has_dup_warning = False
    for raw_w in raw_warnings:
        if isinstance(raw_w, Mapping):
            w_code = str(_unwrap(raw_w.get("code")) or "").strip().lower()
            w_text = sanitize_text(_unwrap(raw_w.get("message")) or _unwrap(raw_w.get("code")), empty="")
            is_dup = w_code in {"duplicate_execution_warning", "supersede_duplicate_execution"} or (
                bool(w_code) and ("duplicate" in w_code or "supersed" in w_code)
            )
        else:
            w_text = sanitize_text(_unwrap(raw_w), empty="")
            low_w = w_text.lower()
            is_dup = "duplicate" in low_w or "external output" in low_w or "supersed" in low_w
        if not w_text:
            continue
        if is_dup:
            has_dup_warning = True
        lines.append(render_cue(Cue(w_text, tone="blocking" if is_dup else "advisory"), style))
    did_supersede = bool(
        _get(payload, "supersede_attempt")
        or _get(payload, "superseded_attempt_id")
        or any(bool(_get(item, "supersede_attempt") or _get(item, "superseded_attempt_id")) for item in items)
    )
    if did_supersede and not has_dup_warning:
        lines.append(
            render_cue(
                Cue(
                    "Superseded attempt may still be executing; duplicate execution or external output writes are possible.",
                    tone="blocking",
                ),
                style,
            )
        )
    rows = [
        (
            _unwrap(_get(item, "task_id")),
            _unwrap(_get(item, "status")),
            _get(item, "message")
            or (_reason_text(_get(item, "reason"), empty=style.dash) if _get(item, "reason") else None),
        )
        for item in items
    ]
    blocks: list[str | None] = [
        "\n".join(lines),
        render_table(
            Table(
                columns=(
                    TableColumn("Task ID", copyable_id=True),
                    TableColumn("Status", max_width=12),
                    TableColumn("Message", max_width=48),
                ),
                rows=tuple(rows),
                empty_message="No tasks targeted.",
            ),
            style,
        ),
    ]
    proj_path = _project_path(payload)
    unsup_cues = [c for item in items if (c := _unsupervised_cue(item, ctx, style, project_path=proj_path))]
    if unsup_cues:
        blocks.append("\n".join(unsup_cues))
    first_applied_id = next(
        (
            _unwrap_str(_get(item, "task_id"))
            for item in items
            if str(_unwrap(_get(item, "status")) or "").strip().lower() in {"applied", "ok", "succeeded", "accepted"}
            and _unwrap_str(_get(item, "task_id"))
        ),
        None,
    )
    first_id = first_applied_id or (_unwrap_str(_get(items[0], "task_id")) if items else None)
    hint_lines = _hints(
        OutputKind.BATCH_MUTATION,
        {
            "action": op.lower(),
            "task_id": first_id,
            "applied_count": _get(payload, "applied_count", 0),
            "skipped_count": _get(payload, "skipped_count", 0),
            "failed_count": _get(payload, "failed_count", 0),
            "conflict_count": _get(payload, "conflict_count", 0),
        },
        payload,
        ctx,
        style,
    )
    if hint_lines:
        blocks.append("\n".join(hint_lines))
    if ctx.details:
        rev_pairs = [
            f"{_unwrap(_get(item, 'task_id'))}: {_unwrap(_get(item, 'expected_rev'))}->{_unwrap(_get(item, 'new_rev'))}"
            for item in items
            if _get(item, "expected_rev") is not None or _get(item, "new_rev") is not None
        ]
        blocks.append(
            _details_section(
                payload,
                (
                    ("Requested", _get(payload, "requested_count")),
                    ("Revisions", "; ".join(rev_pairs) or None),
                    ("Summary", _get(payload, "summary") or None),
                ),
                style,
            )
        )
    return _join_blocks(blocks)


def _aggregate_wait_coverage(payload: Any, results: Sequence[Any]) -> tuple[str, Any]:
    explicit = _get(payload, "coverage")
    if explicit is not None:
        state, reason, *_ = _coverage_info(payload)
        return state, reason
    if not results:
        return CoverageState.UNVERIFIED.value, None
    worst = CoverageState.VERIFIED.value
    reason: Any = None
    rank = {
        CoverageState.VERIFIED.value: 0,
        CoverageState.PARTIAL.value: 1,
        CoverageState.INCOMPLETE.value: 2,
        CoverageState.UNVERIFIED.value: 3,
    }
    for item in results:
        cov = _get(item, "coverage")
        if cov is None:
            return CoverageState.UNVERIFIED.value, None
        st = (
            str(_unwrap(_get(cov, "state", CoverageState.UNVERIFIED.value))).strip().lower()
            or CoverageState.UNVERIFIED.value
        )
        if rank.get(st, 3) > rank[worst]:
            worst, reason = st, _get(cov, "reason")
    return worst, reason


def render_multi_wait(payload: Any, ctx: RenderContext) -> str:
    """Render aggregated multi-task wait outcome (``OutputKind.MULTI_WAIT``)."""
    style = _style(ctx)
    results = _seq(_get(payload, "results"))
    agg_state, agg_reason = _aggregate_wait_coverage(payload, results)
    tag = f" {_coverage_tag(agg_state)}" if _coverage_tag(agg_state) else ""
    parts = [
        f"{style.placeholder(_get(payload, 'succeeded_count'))} succeeded",
        f"{style.placeholder(_get(payload, 'failed_count'))} failed",
        f"{style.placeholder(_get(payload, 'cancelled_count'))} cancelled",
        f"{style.placeholder(_get(payload, 'pending_count'))} pending",
    ]
    lines = [f"{style.bold('Wait:')} {style.separator.join(parts)}{tag}"]
    if not _is_verified(agg_state):
        msg = f"Observation {agg_state}" + (
            f"{style.separator}{_reason_text(agg_reason, empty=style.dash)}" if agg_reason is not None else ""
        )
        lines.append(
            render_cue(Cue(msg, tone="blocking" if agg_state == CoverageState.UNVERIFIED.value else "advisory"), style)
        )
    if _get(payload, "timed_out"):
        lines.append(render_cue(Cue("Timed out before all tasks finished", tone="advisory"), style))
    rows = [
        (
            _unwrap(_get(r, "task_id")),
            _unwrap(_get(r, "phase")),
            format_duration(_get(r, "elapsed_seconds"), empty=style.dash),
            _unwrap(_get(r, "exit_code")),
            _get(r, "summary") or None,
        )
        for r in results
    ]
    blocks: list[str | None] = [
        "\n".join(lines),
        render_table(
            Table(
                columns=(
                    TableColumn("Task ID", copyable_id=True),
                    TableColumn("Phase", max_width=12),
                    TableColumn("Elapsed", max_width=10),
                    TableColumn("Exit", max_width=6, align="right"),
                    TableColumn("Summary", max_width=36),
                ),
                rows=tuple(rows),
                empty_message="No tasks waited on.",
                prune_empty=True,
            ),
            style,
        ),
    ]
    failed = next((r for r in results if str(_unwrap(_get(r, "phase", ""))).lower() in {"failed", "error"}), None)
    focus = failed if failed is not None else (results[0] if results else None)
    hint_state = (
        {"task_id": _unwrap_str(_get(focus, "task_id")), "phase": _unwrap_str(_get(focus, "phase"))}
        if focus is not None
        else {}
    )
    hint_lines = _hints(OutputKind.MULTI_WAIT, hint_state, payload, ctx, style)
    if hint_lines:
        blocks.append("\n".join(hint_lines))
    if ctx.details:
        blocks.append(
            _details_section(
                payload,
                (
                    ("All terminal", _get(payload, "all_terminal")),
                    ("Timed out", _get(payload, "timed_out")),
                    ("Elapsed", format_duration(_get(payload, "elapsed_seconds"), empty=style.dash)),
                ),
                style,
                coverage_override=(agg_state, agg_reason),
            )
        )
    return _join_blocks(blocks)


def _agent_start_remediation(payload: Any) -> str:
    act_map = _get(payload, "activation")
    if isinstance(act_map, Mapping):
        rem = _unwrap_str(act_map.get("remediation"))
        if rem:
            return rem
    raw_rt = _payload_runtime_root(payload)
    if raw_rt:
        default_rt = os.path.normpath(os.path.expanduser("~/.qqtools/qexp-machine"))
        actual_rt = os.path.normpath(os.path.expanduser(raw_rt))
        if actual_rt != default_rt:
            return f"qexp --runtime-root {shlex.quote(raw_rt)} agent start"
    return "qexp agent start"


def render_submission(payload: Any, ctx: RenderContext) -> str:
    """Render ``run`` / ``submit`` / ``clone`` result (``OutputKind.SUBMISSION``)."""
    style = _style(ctx)
    outcome = sanitize_text(_unwrap(_get(payload, "outcome")), empty="unknown").lower()
    task_ids = [t for item in _seq(_get(payload, "task_ids")) if (t := _unwrap_str(item))]
    group_name = _unwrap_str(_get(payload, "group_name"))
    if outcome == "preview":
        preview = _get(payload, "preview")
        tasks = _seq(_get(preview, "tasks")) if preview is not None else ()
        raw_count = _get(preview, "item_count") if preview is not None else None
        count = int(raw_count) if isinstance(raw_count, int) and not isinstance(raw_count, bool) else len(tasks)
        unit = "task" if count == 1 else "tasks"
        lines = [style.bold(f"Dry run {style.dash} {count} {unit} would be submitted (nothing written):")]
        if proj_hdr := _project_header(payload, ctx, style, elide=False):
            lines.append(f"  {proj_hdr}")
        if preview is not None and _get(preview, "target_group"):
            lines.append(f"  Group: {sanitize_text(_get(preview, 'target_group'))}")
        if preview is not None and _get(preview, "has_dependency_cycle"):
            lines.append(render_cue(Cue("Dependency cycle detected", tone="blocking"), style))
        for idx, task in enumerate(tasks, start=1):
            raw_cmd = _get(task, "command")
            cmd_text = (
                shlex.join(str(x) for x in raw_cmd)
                if isinstance(raw_cmd, Sequence) and not isinstance(raw_cmd, (str, bytes))
                else style.placeholder(raw_cmd)
            )
            sources = _get(task, "sources")
            tid_source = _unwrap_str(_get(sources, "task_id")) if sources is not None else None
            raw_tid = _unwrap_str(_get(task, "task_id"))
            task_key = _unwrap_str(_get(task, "key"))
            meta_parts: list[str] = []
            if task_key:
                meta_parts.append(f"key={sanitize_text(task_key)}")
            if tid_source == "generated" or raw_tid is None:
                meta_parts.append("id=<generated>")
            elif raw_tid:
                meta_parts.append(f"id={sanitize_text(raw_tid)}")
            meta_parts.append(_resource_label(task, empty=style.dash))
            meta_parts.append(_placement_label(task, empty=style.dash))
            lines.append(
                f"  {idx}. {sanitize_text(_get(task, 'name'), empty=style.dash)} ({style.separator.join(meta_parts)})"
            )
            lines.append(f"     cmd: {cmd_text}")
            dep_keys = [sanitize_text(_unwrap(k)) for k in _seq(_get(task, "depends_on_keys")) if _unwrap(k)]
            dep_ids = [sanitize_text(_unwrap(d)) for d in _seq(_get(task, "depends_on_task_ids")) if _unwrap(d)]
            if dep_keys or dep_ids:
                dep_parts: list[str] = []
                if dep_keys:
                    dep_parts.append(f"keys: {', '.join(dep_keys)}")
                if dep_ids:
                    dep_parts.append(f"tasks: {', '.join(dep_ids)}")
                lines.append(f"     deps: {' | '.join(dep_parts)}")
        blocks: list[str | None] = ["\n".join(lines)]
        if ctx.details:
            blocks.append(
                _details_section(
                    payload,
                    (
                        ("Mode", _get(payload, "mode")),
                        ("Outcome", outcome),
                        ("Position intent", _get(preview, "position_intent") if preview is not None else None),
                        ("Estimated pages", _get(preview, "estimated_page_count") if preview is not None else None),
                        ("Blob spills", _get(preview, "blob_spill_count") if preview is not None else None),
                        ("Semantic digest", _get(preview, "semantic_digest") if preview is not None else None),
                    ),
                    style,
                )
            )
        return _join_blocks(blocks)

    activation = _get(payload, "activation")
    act_map = activation if isinstance(activation, Mapping) else {}
    act_failed = bool(act_map.get("activation_failed")) or act_map.get("outcome") == "failed"
    agent_running = act_map.get("agent_running")
    if act_failed:
        agent_running = False
    if outcome == "committed":
        submitted_entries = [e for e in _seq(_get(payload, "submitted_tasks")) if isinstance(e, Mapping)]
        if len(task_ids) == 1:
            entry = next(
                (e for e in submitted_entries if _unwrap_str(_get(e, "task_id")) == task_ids[0]),
                submitted_entries[0] if submitted_entries else None,
            )
            single_meta: list[str] = []
            if entry is not None:
                if entry_name := _unwrap_str(_get(entry, "name")):
                    single_meta.append(sanitize_text(entry_name))
                raw_res = _get(entry, "resources")
                entry_res = (
                    _resource_label(raw_res, empty="")
                    if isinstance(raw_res, Mapping)
                    else (_unwrap_str(raw_res) or _resource_label(entry, empty=""))
                )
                if entry_res:
                    single_meta.append(sanitize_text(entry_res))
                raw_place = _get(entry, "placement")
                entry_place = (
                    _placement_label(entry, empty="")
                    if isinstance(raw_place, Mapping)
                    else (_unwrap_str(raw_place) or _placement_label(entry, empty=""))
                )
                if entry_place:
                    single_meta.append(sanitize_text(entry_place))
            if group_name:
                single_meta.append(f"group {sanitize_text(group_name)}")
            headline = f"Submitted {task_ids[0]}"
            lines = [render_hero(Hero("queued", headline, meta=tuple(single_meta)), style)]
        else:
            headline = f"Submitted {len(task_ids)} tasks"
            lines = [
                render_hero(
                    Hero("queued", headline, meta=(f"group {sanitize_text(group_name)}",) if group_name else ()), style
                )
            ]
            max_receipt_items = 12
            if submitted_entries:
                shown = submitted_entries[:max_receipt_items]
                for entry in shown:
                    ek = _unwrap_str(_get(entry, "key"))
                    etid = _unwrap_str(_get(entry, "task_id")) or style.dash
                    lines.append(
                        f"  {sanitize_text(ek)} -> {sanitize_text(etid)}" if ek else f"  {sanitize_text(etid)}"
                    )
                if len(submitted_entries) > max_receipt_items:
                    lines.append(f"  ... +{len(submitted_entries) - max_receipt_items} more")
            else:
                lines.extend(f"  {tid}" for tid in task_ids[:max_receipt_items])
                if len(task_ids) > max_receipt_items:
                    lines.append(f"  ... +{len(task_ids) - max_receipt_items} more")
        if act_failed:
            detail = _unwrap_str(act_map.get("detail")) or (
                _reason_text(act_map.get("reason"), empty=style.dash) if act_map.get("reason") else ""
            )
            cue_text = "Task is submitted; local agent activation failed" + (f" ({detail})" if detail else "")
            lines.append(
                render_cue(
                    Cue(
                        cue_text,
                        command=_unwrap_str(act_map.get("remediation")) or _agent_start_remediation(payload),
                        tone="advisory",
                    ),
                    style,
                )
            )
        elif agent_running is False:
            lines.append(
                render_cue(
                    Cue(
                        "Task is submitted; local agent is stopped",
                        command=_agent_start_remediation(payload),
                        tone="advisory",
                    ),
                    style,
                )
            )
    else:
        msg = _get(_get(payload, "error"), "message") if isinstance(_get(payload, "error"), Mapping) else None
        lines = [
            render_hero(
                Hero(
                    "blocked" if outcome == "rejected" else "unknown",
                    f"Submission {outcome}",
                    scalar=str(msg) if msg else None,
                ),
                style,
            )
        ]
        if task_ids:
            lines.append(render_cue(Cue(f"Task recorded: {', '.join(task_ids)}", tone="info"), style))
    for warn in _seq(_get(payload, "warnings")):
        lines.append(render_cue(Cue(sanitize_text(warn), tone="advisory"), style))
    blocks = ["\n".join(lines)]
    hint_lines = _hints(
        OutputKind.SUBMISSION,
        {"task_id": task_ids[0] if task_ids else None, "agent_running": agent_running},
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
                    ("Mode", _get(payload, "mode")),
                    ("Outcome", outcome),
                    ("Operation ID", _get(payload, "operation_id")),
                    ("Idempotency key", _get(payload, "idempotency_key")),
                    ("Prepared rev", _get(payload, "prepared_rev")),
                    ("Activation outcome", act_map.get("outcome")),
                ),
                style,
            )
        )
    return _join_blocks(blocks)


RENDERERS: Mapping[OutputKind, Renderer] = MappingProxyType(
    {
        OutputKind.SUMMARY: render_summary,
        OutputKind.HISTORY: render_history,
        OutputKind.TASK_SHOW: render_task_show,
        OutputKind.TASK_WATCH: render_task_watch,
        OutputKind.TASK_WHY: render_task_why,
        OutputKind.TASK_LIST: render_task_list,
        OutputKind.TASK_PAGE: render_task_page,
        OutputKind.TASK_WAIT: render_task_wait,
        OutputKind.TASK_QUEUE_CONTROL: render_task_queue_control,
        OutputKind.TASK_RECOVER_PRELAUNCH: render_task_recover_prelaunch,
        OutputKind.DEPENDENCIES: render_dependencies,
        OutputKind.BATCH_MUTATION: render_batch_mutation,
        OutputKind.MULTI_WAIT: render_multi_wait,
        OutputKind.SUBMISSION: render_submission,
    }
)

__all__ = (
    "RENDERERS",
    "render_batch_mutation",
    "render_dependencies",
    "render_history",
    "render_multi_wait",
    "render_submission",
    "render_summary",
    "render_task_list",
    "render_task_page",
    "render_task_queue_control",
    "render_task_recover_prelaunch",
    "render_task_show",
    "render_task_wait",
    "render_task_watch",
    "render_task_why",
)
