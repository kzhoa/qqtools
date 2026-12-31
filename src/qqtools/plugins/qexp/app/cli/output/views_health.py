"""Pure §6.4 human output renderers for Machine, Agent, Resource, and Doctor views."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any

from ....projections.coverage.vector import CoverageState
from .components import (
    ContextLine,
    Cue,
    Hero,
    Section,
    StyleContext,
    Table,
    TableColumn,
    format_display_path,
    format_display_paths,
    format_duration,
    format_placeholder,
    format_version_label,
    list_anchor,
    rail_indent,
    render_context_line,
    render_cue,
    render_hero,
    render_kv_details,
    render_table,
    sanitize_text,
)
from .hints import format_command_hint
from .registry import OutputKind, RenderContext, Renderer
from .views_task import (
    _clean_project_dir,
    _coverage_cue,
    _coverage_info,
    _coverage_tag,
    _details_section,
    _get,
    _hint_cues,
    _hints,
    _is_verified,
    _join_blocks,
    _reason_text,
    _seq,
    _style,
    _unsupervised_cue,
    _unwrap,
    _unwrap_str,
)

_IDLE_JOB_REMEDIATION_CMD = "qexp agent config idle-job show"


_IDLE_TIER3_RE = re.compile(
    r"\b(?:binding|binding_generation|snapshot|runtime_id|fencing_token|registration_generation|"
    r"lease|lane|revision|idempotency|scope_fence|machineruntime)\b",
    re.IGNORECASE,
)


def _humanize_idle_detail(raw_detail: Any) -> str:
    text = sanitize_text(raw_detail, empty="")
    if not text:
        return ""
    # Translate raw internal/Tier-3 error codes into readable Tier-1/2 wording.
    norm = text.replace("_", " ").lower()
    if re.search(r"\b(?:corrupt|invalid)\b", norm):
        return "configuration could not be read"
    if re.search(r"\blegacy\b", norm):
        return "unsupported legacy settings detected"
    if re.search(r"\blease\b", norm):
        return "GPU reservation is unavailable"
    if _IDLE_TIER3_RE.search(norm):
        return "idle job configuration or status needs attention"
    if "_" in text and " " not in text:
        return text.replace("_", " ")
    return text


def _extract_idle_source(payload: Any) -> Any:
    idle_src = _get(payload, "idle_summary")
    if idle_src is None:
        caps = _get(payload, "capabilities")
        idle_src = caps.get("idle_job") if isinstance(caps, Mapping) else None
    return idle_src


def _format_idle_gpus(idle_summary: Any) -> str:
    gpus = [text for g in _seq(_get(idle_summary, "resolved_gpu_ids")) if (text := sanitize_text(g, empty=""))]
    if not gpus:
        return ""
    label = "GPU" if len(gpus) == 1 else "GPUs"
    return f" ({label} {','.join(gpus)})"


def _idle_job_healthy_text(idle_summary: Any) -> str:
    lease_phase = sanitize_text(_get(idle_summary, "lease_phase"), empty="").upper()
    advisory = sanitize_text(_get(idle_summary, "advisory_state"), empty="").lower()
    gpu_suffix = _format_idle_gpus(idle_summary)
    if lease_phase in {"RUNNING", "ARMED"}:
        return f"Idle job running{gpu_suffix}"
    if lease_phase == "STOPPING":
        return f"Idle job stopping{gpu_suffix}"
    if lease_phase == "PREPARING":
        return "Idle job preparing"
    if advisory == "waiting":
        return "Idle job waiting"
    return "Idle job healthy"


def _idle_job_line(
    idle_summary: Any,
    style: StyleContext,
    *,
    compact_scope: bool = False,
    show_unconfigured: bool = False,
    as_cue: bool = False,
) -> str | None:
    if idle_summary is None:
        return None
    raw_status = _get(idle_summary, "capability_status")
    if raw_status is None:
        raw_status = _get(idle_summary, "state")
    cap = sanitize_text(raw_status, empty="unknown").lower()
    if cap == "disabled":
        if not show_unconfigured:
            return None
        configured_enabled = _get(idle_summary, "configured_enabled")
        status_word = "disabled" if configured_enabled is False else "not configured"
        if as_cue:
            return render_cue(Cue(f"Idle job {status_word}", tone="info"), style)
        return rail_indent(f"Idle job {style.dim(status_word)}", style)
    if cap == "healthy":
        healthy_text = _idle_job_healthy_text(idle_summary)
        if as_cue:
            return render_cue(Cue(healthy_text, tone="info"), style)
        return rail_indent(healthy_text, style)
    impact = _get(idle_summary, "training_admission_impact")
    if compact_scope and impact != "may_block":
        return None
    suffix = " (may block training admission)" if impact == "may_block" else ""
    detail = _humanize_idle_detail(_get(idle_summary, "detail"))
    text = f"Idle job {cap}{suffix}" + (f": {detail}" if detail else "")
    return render_cue(
        Cue(text, command=_IDLE_JOB_REMEDIATION_CMD, tone="blocking" if cap == "blocked" else "advisory"),
        style,
    )


def _idle_job_cue(idle_summary: Any, style: StyleContext, *, compact_scope: bool = False) -> str | None:
    return _idle_job_line(idle_summary, style, compact_scope=compact_scope, show_unconfigured=False, as_cue=True)


def _version_cue(payload: Any, style: StyleContext) -> str | None:
    cli_ver, agent_ver = _unwrap_str(_get(payload, "cli_version")), _unwrap_str(_get(payload, "agent_version"))
    mismatch = bool(_get(payload, "version_mismatch")) or (cli_ver and agent_ver and cli_ver != agent_ver)
    if not mismatch:
        return None
    return render_cue(
        Cue(
            f"CLI is {format_version_label(cli_ver) if cli_ver else 'current CLI'}",
            command="qexp agent restart",
            tone="advisory",
        ),
        style,
    )


def _health_cues(
    payload: Any,
    ctx: RenderContext,
    style: StyleContext,
    *,
    include_idle: bool = True,
    compact_scope: bool = False,
) -> list[str]:
    cues: list[str] = []
    for item in (_coverage_cue(payload, style), _version_cue(payload, style), _unsupervised_cue(payload, ctx, style)):
        if item:
            cues.append(item)
    if _get(payload, "progress_evidence_stale"):
        cues.append(render_cue(Cue("Progress evidence is stale", tone="advisory"), style))
    if include_idle:
        if idle_cue := _idle_job_cue(_extract_idle_source(payload), style, compact_scope=compact_scope):
            cues.append(idle_cue)
    cues.extend(_hint_cues(payload, style))
    for reason in _seq(_get(payload, "reasons")):
        cues.append(render_cue(Cue(_reason_text(reason, empty=style.dash), tone="advisory"), style))
    return cues


_CHECK_LABELS: Mapping[str, str] = MappingProxyType(
    {
        "runtime_volume": "Runtime volume",
        "identity": "Identity",
        "config": "Config",
        "lifecycle": "Agent",
        "registry": "Projects",
        "legacy_idle_markers": "Legacy idle markers",
        "capacity": "Capacity",
        "idle_job": "Idle job",
        "telemetry": "Telemetry",
        "notification_policy": "Notifications",
        "local_locks": "Local locks",
        "mount_qualification": "Mount qualification",
    }
)


def _human_check_name(raw: Any) -> str:
    key = sanitize_text(_unwrap(raw), empty="check")
    mapped = _CHECK_LABELS.get(key.lower())
    if mapped is not None:
        return mapped
    return key.replace("_", " ").capitalize()


def _check_lines(checks: Sequence[Any], style: StyleContext, *, show_detail: bool) -> list[str]:
    if not checks:
        return [style.dim("No checks recorded.")]
    glyphs = {
        "ok": ("✓", "green"),
        "healthy": ("✓", "green"),
        "pass": ("✓", "green"),
        "warn": ("!", "yellow"),
        "warning": ("!", "yellow"),
        "degraded": ("!", "yellow"),
        "fail": ("×", "red"),
        "error": ("×", "red"),
        "blocked": ("×", "red"),
    }
    lines: list[str] = []
    for item in checks:
        status = sanitize_text(_unwrap(_get(item, "status")), empty="unknown").lower()
        glyph, color_name = glyphs.get(status, ("?", "yellow"))
        raw_marker = glyph if style.unicode else f"[{status}]"
        marker = style.fg(color_name, raw_marker)
        label = _human_check_name(_get(item, "name"))
        summary = sanitize_text(_get(item, "summary"))
        is_passing = status in {"ok", "healthy", "pass"}
        body = style.dim(summary) if is_passing else summary
        lines.append(f"  {marker} {style.bold(label)}: {body}")
        if _get(item, "fix_hint"):
            lines.append(render_cue(Cue("Suggested fix", command=str(_get(item, "fix_hint")), tone="info"), style))
        if show_detail and _get(item, "detail"):
            lines.append(f"      {style.dim(sanitize_text(_get(item, 'detail')))}")
    return lines


def _honest_health_state(payload: Any, *, default_healthy: bool | None = None) -> str:
    cov_state, *_ = _coverage_info(payload)
    if not _is_verified(cov_state):
        return "unverified" if cov_state == CoverageState.UNVERIFIED.value else "unknown"
    summary_health = sanitize_text(_unwrap(_get(payload, "summary_health_state")), empty="").lower()
    if summary_health == "unknown":
        return "unknown"
    if default_healthy is True:
        return "healthy"
    if default_healthy is False:
        return "blocked"
    return summary_health or "unknown"


def render_machines(payload: Any, ctx: RenderContext) -> str:
    """Render machine list table (``OutputKind.MACHINES``)."""
    style = _style(ctx)
    cov_state, *_ = _coverage_info(payload)
    verified = _is_verified(cov_state)
    machines = _seq(_get(payload, "machines", payload if isinstance(payload, Sequence) else ()))
    rows = []
    for m in machines:
        visible = _seq(_get(m, "visible_gpus"))
        usable = _get(m, "usable_gpus", _get(m, "available_gpus")) if verified else None
        gpu_text = (
            f"{usable}/{len(visible)}" if verified and usable is not None and visible else style.placeholder(usable)
        )
        seen = _get(m, "last_seen_at") or _get(m, "last_renewed_at") or _get(m, "heartbeat_at")
        age = (
            format_duration(_get(m, "snapshot_age_seconds"), empty=style.dash)
            if _get(m, "snapshot_age_seconds") is not None
            else style.placeholder(seen)
        )
        rows.append(
            (
                _unwrap(_get(m, "machine_name", _get(m, "name"))),
                _unwrap(_get(m, "registration_status", _get(m, "status", _get(m, "state")))),
                gpu_text,
                _unwrap(_get(m, "free_cpus")) if verified else None,
                age,
            )
        )
    blocks: list[str | None] = [
        _coverage_cue(payload, style),
        render_table(
            Table(
                columns=(
                    TableColumn("Machine", max_width=24),
                    TableColumn("Status", max_width=14),
                    TableColumn("GPUs", max_width=10),
                    TableColumn("Free CPUs", max_width=10, align="right"),
                    TableColumn("Last seen", max_width=22),
                ),
                rows=tuple(rows),
                empty_message="No machines found.",
                prune_empty=False,
            ),
            style,
        ),
    ]
    if ctx.details:
        blocks.append(_details_section(payload, (("Total count", _get(payload, "total_count")),), style))
    return _join_blocks(blocks)


def render_machine_show(payload: Any, ctx: RenderContext) -> str:
    """Render single machine detail view (``OutputKind.MACHINE_SHOW``)."""
    style = _style(ctx)
    cov_state, *_ = _coverage_info(payload)
    verified = _is_verified(cov_state)
    name = sanitize_text(_unwrap(_get(payload, "machine_name", _get(payload, "name"))), empty=style.dash)
    state = sanitize_text(_unwrap(_get(payload, "registration_status")), empty="unknown") if verified else "unknown"
    visible = _seq(_get(payload, "visible_gpus"))
    usable = _get(payload, "usable_gpus")
    scalar = (
        f"{usable}/{len(visible)} GPUs"
        if verified and usable is not None and visible
        else style.placeholder(usable if verified else None)
    )
    head = [render_hero(Hero(state, f"Machine {name}", scalar=scalar), style), *_health_cues(payload, ctx, style)]
    ctx_parts = [f"Free CPUs {style.placeholder(_get(payload, 'free_cpus') if verified else None)}"]
    if _get(payload, "snapshot_age_seconds") is not None:
        ctx_parts.append(f"Age {format_duration(_get(payload, 'snapshot_age_seconds'), empty=style.dash)}")
    if groups := _seq(_get(payload, "groups")):
        ctx_parts.append(f"Groups {', '.join(sanitize_text(g) for g in groups)}")
    head.append(render_context_line(ContextLine(tuple(ctx_parts)), style))
    blocks: list[str | None] = ["\n".join(head)]
    if ctx.details:
        blocks.append(
            _details_section(
                payload,
                (
                    ("Visible GPUs", ",".join(str(g) for g in visible) if visible else None),
                    ("Agent state", _get(payload, "agent_state")),
                    ("GPU state", _get(payload, "gpu_state")),
                ),
                style,
            )
        )
    return _join_blocks(blocks)


def _dedup_coverage_meta(state: str, cov_state: str) -> tuple[str, ...]:
    tag = _coverage_tag(cov_state)
    if not tag or state.strip().lower() == cov_state.strip().lower():
        return ()
    return (tag,)


def render_machine_status(payload: Any, ctx: RenderContext) -> str:
    """Render machine health status (``OutputKind.MACHINE_STATUS``)."""
    style = _style(ctx)
    cov_state, *_ = _coverage_info(payload)
    verified = _is_verified(cov_state)
    name = sanitize_text(_unwrap(_get(payload, "machine_name")), empty="machine")
    healthy = _get(payload, "healthy")
    intake = _unwrap_str(_get(payload, "intake"))
    state = (
        sanitize_text(intake, empty="").lower()
        if intake and verified
        else _honest_health_state(payload, default_healthy=healthy if isinstance(healthy, bool) else None)
    )
    compact_scope = bool(_get(payload, "scope") == "project" or _get(payload, "check") is not None)
    meta = _dedup_coverage_meta(state, cov_state)
    head = [
        render_hero(Hero(state, f"Machine {name}", meta=meta), style),
        *_health_cues(payload, ctx, style, include_idle=False, compact_scope=compact_scope),
    ]
    held_gpus = _seq(_get(payload, "held_gpu_ids"))
    held_cpus = _get(payload, "held_cpu_slots")
    agent_txt = (
        "running"
        if _get(payload, "agent_running") is True
        else ("stopped" if _get(payload, "agent_running") is False else style.placeholder())
    )
    gpu_txt = f"{len(held_gpus)} reserved" if verified else style.placeholder()
    cpu_txt = f"{held_cpus} reserved" if verified and held_cpus is not None else style.placeholder()
    ctx_parts = [f"Agent {agent_txt}", f"GPUs {gpu_txt}", f"CPUs {cpu_txt}"]
    head.append(render_context_line(ContextLine(tuple(ctx_parts)), style))
    if idle_line := _idle_job_line(
        _extract_idle_source(payload), style, compact_scope=compact_scope, show_unconfigured=False
    ):
        head.append(idle_line)
    blocks: list[str | None] = ["\n".join(head)]

    proj_info = _get(payload, "project")
    if isinstance(proj_info, Mapping):
        raw_proj = _unwrap_str(proj_info.get("shared_root")) or _unwrap_str(proj_info.get("project_id")) or "Project"
        clean_proj = _clean_project_dir(raw_proj)
        disp_proj = format_display_path(
            clean_proj, max_width=max(20, style.width - 18), style=style, allow_elide=not ctx.details
        )
        enabled = proj_info.get("enabled")
        p_state = (
            sanitize_text(proj_info.get("intake"), empty="").lower()
            if proj_info.get("intake")
            else ("enabled" if enabled is True else ("disabled" if enabled is False else "unknown"))
        )
        p_lines = [render_hero(Hero(p_state, f"Project {disp_proj}"), style)]
        if proj_info.get("capacity_uncertain"):
            p_lines.append(render_cue(Cue("Local capacity census is uncertain", tone="advisory"), style))
        if proj_info.get("backpressure_active"):
            p_lines.append(render_cue(Cue("Local write backpressure active", tone="advisory"), style))
        p_gpus = _seq(proj_info.get("held_gpu_ids"))
        p_cpus = proj_info.get("held_cpu_slots")
        if verified:
            p_lines.append(
                render_context_line(
                    ContextLine((f"GPUs {len(p_gpus)} reserved", f"CPUs {p_cpus or 0} reserved")), style
                )
            )
        blocks.append("\n".join(p_lines))

    hint_lines = _hints(
        OutputKind.MACHINE_STATUS,
        {"agent_running": _get(payload, "agent_running"), "requires_action": state in {"blocked", "degraded"}},
        payload,
        ctx,
        style,
    )
    if next_action := _unwrap_str(_get(payload, "next_action")):
        # Suppress duplicate or compact-suppressed Idle Job remediation Next: line.
        already_shown = _IDLE_JOB_REMEDIATION_CMD in "\n".join(head)
        if next_action == _IDLE_JOB_REMEDIATION_CMD:
            idle_src = _get(payload, "idle_summary")
            if idle_src is None:
                caps = _get(payload, "capabilities")
                idle_src = caps.get("idle_job") if isinstance(caps, Mapping) else None
            idle_impact = _get(idle_src, "training_admission_impact")
            if not already_shown and (not compact_scope or idle_impact == "may_block"):
                hint_lines.append(style.dim(f"Next: {next_action}"))
        else:
            hint_lines.append(style.dim(f"Next: {next_action}"))
    if hint_lines:
        blocks.append("\n".join(hint_lines))
    if ctx.details:
        blocks.append(
            _details_section(
                payload,
                (
                    ("Runtime root", _get(payload, "runtime_root")),
                    ("Runtime ID", _get(payload, "runtime_id")),
                    ("Lifecycle state", _get(payload, "lifecycle_state")),
                    ("Agent mode", _get(payload, "agent_mode")),
                    ("Telemetry coverage", _get(payload, "telemetry_coverage")),
                ),
                style,
            )
        )
    return _join_blocks(blocks)


def _render_project_status_view(payload: Any, ctx: RenderContext, style: StyleContext) -> str:
    cov_state, *_ = _coverage_info(payload)
    verified = _is_verified(cov_state)
    raw_root = _unwrap_str(_get(payload, "shared_root"))
    clean_root = _clean_project_dir(raw_root) if raw_root else None
    disp = (
        format_display_path(clean_root, max_width=max(20, style.width - 18), style=style, allow_elide=not ctx.details)
        if clean_root
        else "Project"
    )
    mount_q = _get(payload, "mount_qualified")
    state = "unverified" if cov_state == CoverageState.UNVERIFIED.value else ("degraded" if not verified else "healthy")
    meta = _dedup_coverage_meta(state, cov_state)
    head = [render_hero(Hero(state, disp, meta=meta), style), *_health_cues(payload, ctx, style)]
    if mount_q is False:
        qm_cmd = format_command_hint(
            "admin qualify-mount", project_path=clean_root, require_explicit_project=bool(clean_root)
        )
        head.append(render_cue(Cue("Shared mount is not qualified", command=qm_cmd, tone="advisory"), style))
    counts = _get(payload, "phase_counts")
    cmap = counts if isinstance(counts, Mapping) else {}
    machines = _seq(_get(payload, "registered_machines"))
    ctx_parts = [
        f"{k} {int(cmap.get(k, 0) or 0) if verified else style.placeholder()}"
        for k in ("running", "queued", "blocked", "failed")
    ]
    ctx_parts.append(f"Machines {len(machines) if verified else style.placeholder()}")
    if mount_q is not None:
        ctx_parts.append(f"Mount {'qualified' if mount_q else 'unqualified'}")
    head.append(render_context_line(ContextLine(tuple(ctx_parts)), style))
    blocks: list[str | None] = ["\n".join(head)]
    readiness = _seq(_get(payload, "readiness"))
    if readiness:
        rows = [
            (
                _unwrap(_get(r, "task_id")),
                _unwrap(_get(r, "phase")),
                "yes" if _get(r, "ready") else "no",
                ", ".join(str(x) for x in _seq(_get(r, "reasons"))) or None,
            )
            for r in readiness
        ]
        blocks.append(
            render_table(
                Table(
                    columns=(
                        TableColumn("Task ID", copyable_id=True),
                        TableColumn("Phase", max_width=12),
                        TableColumn("Ready", max_width=6),
                        TableColumn("Reasons", max_width=36),
                    ),
                    rows=tuple(rows),
                    empty_message="No readiness entries.",
                    prune_empty=True,
                ),
                style,
            )
        )
    hint_lines = _hints(
        OutputKind.STATUS, {"requires_action": state in {"degraded", "blocked", "unverified"}}, payload, ctx, style
    )
    if hint_lines:
        blocks.append("\n".join(hint_lines))
    if ctx.details:
        blocks.append(
            _details_section(
                payload,
                (
                    ("Shared root", raw_root),
                    ("Project ID", _get(payload, "project_id")),
                    ("Schema format", _get(payload, "schema_format")),
                    ("Total tasks", _get(payload, "total_tasks") if verified else None),
                    ("Machines", ", ".join(str(m) for m in machines) or None),
                ),
                style,
            )
        )
    return _join_blocks(blocks)


def render_status(payload: Any, ctx: RenderContext) -> str:
    """Render ``qexp status`` or ``qexp project status`` hero-first verdict (``OutputKind.STATUS``)."""
    style = _style(ctx)
    if any(
        _get(payload, k) is not None for k in ("phase_counts", "registered_machines", "mount_qualified", "readiness")
    ):
        return _render_project_status_view(payload, ctx, style)
    cov_state, *_ = _coverage_info(payload)
    verified = _is_verified(cov_state)
    name = sanitize_text(_unwrap(_get(payload, "machine_name")), empty="machine")
    healthy = _get(payload, "healthy")
    intake = _get(payload, "intake")
    state = (
        sanitize_text(intake, empty="").lower()
        if intake and verified
        else _honest_health_state(payload, default_healthy=healthy if isinstance(healthy, bool) else None)
    )
    compact_scope = bool(_get(payload, "scope") == "project" or _get(payload, "check") is not None)
    meta = _dedup_coverage_meta(state, cov_state)
    head = [
        render_hero(Hero(state, f"Machine {name}", meta=meta), style),
        *_health_cues(payload, ctx, style, include_idle=False, compact_scope=compact_scope),
    ]
    held_gpus = _seq(_get(payload, "held_gpu_ids"))
    agent_txt = (
        "running"
        if _get(payload, "agent_running") is True
        else ("stopped" if _get(payload, "agent_running") is False else style.placeholder())
    )
    head.append(
        render_context_line(
            ContextLine(
                (
                    f"Agent {agent_txt}",
                    f"GPUs {len(held_gpus)} reserved" if verified else f"GPUs {style.placeholder()}",
                    f"CPUs {style.placeholder(_get(payload, 'held_cpu_slots'))} reserved"
                    if verified
                    else f"CPUs {style.placeholder()}",
                )
            ),
            style,
        )
    )
    if idle_line := _idle_job_line(
        _extract_idle_source(payload), style, compact_scope=compact_scope, show_unconfigured=False
    ):
        head.append(idle_line)
    blocks: list[str | None] = ["\n".join(head)]
    if isinstance((project_block := _get(payload, "project")), Mapping):
        p_path = _unwrap_str(project_block.get("shared_root") or project_block.get("path"))
        p_clean = _clean_project_dir(p_path) if p_path else None
        p_disp = (
            format_display_path(p_clean, max_width=max(20, style.width - 14), style=style, allow_elide=not ctx.details)
            if p_clean
            else "Project"
        )
        blocks.append(
            render_hero(
                Hero(sanitize_text(project_block.get("intake") or project_block.get("state"), empty="unknown"), p_disp),
                style,
            )
        )
    hint_lines = _hints(
        OutputKind.STATUS,
        {
            "agent_running": _get(payload, "agent_running"),
            "requires_action": state in {"blocked", "degraded"},
            "task_id": _unwrap_str(_get(payload, "task_id")),
            "unsupervised_claim": bool(
                _get(payload, "unsupervised_claim") or _get(payload, "unsupervised_active_claim")
            ),
            "unsupervised_attempt_id": _unwrap_str(_get(payload, "unsupervised_attempt_id")),
        },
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
                    ("Runtime root", _get(payload, "runtime_root")),
                    ("Runtime ID", _get(payload, "runtime_id")),
                    ("Lifecycle state", _get(payload, "lifecycle_state")),
                    ("Telemetry coverage", _get(payload, "telemetry_coverage")),
                ),
                style,
            )
        )
    return _join_blocks(blocks)


def render_agent_status(payload: Any, ctx: RenderContext) -> str:
    """Render hero-first ``qexp agent status`` view (``OutputKind.AGENT_STATUS``)."""
    style = _style(ctx)
    cov_state, cov_reason, *_ = _coverage_info(payload)
    verified = _is_verified(cov_state)
    alive = _get(payload, "process_alive")
    cov_reason_code = _unwrap_str(_get(cov_reason, "code")) if cov_reason is not None else None
    cleanly_stopped = alive is False and (verified or cov_reason_code == "telemetry_unavailable")
    state = (
        "stopped"
        if cleanly_stopped
        else (
            "unknown"
            if not verified
            else ("running" if alive is True else ("stopped" if alive is False else _honest_health_state(payload)))
        )
    )
    ver = _unwrap_str(_get(payload, "agent_version"))
    cli_ver = _unwrap_str(_get(payload, "cli_version"))
    meta: list[str] = []
    if _get(payload, "pid") is not None:
        meta.append(f"PID {_get(payload, 'pid')}")
    if (not ver or alive is False) and cli_ver:
        meta.append(f"CLI {format_version_label(cli_ver)}")
    if not cleanly_stopped and (cov_tag := _coverage_tag(cov_state)):
        meta.append(cov_tag)

    head = [
        render_hero(
            Hero(state, f"qexp agent {format_version_label(ver)}" if ver else "qexp agent", meta=tuple(meta)), style
        ),
    ]
    cues: list[str] = []
    tel_cov = sanitize_text(_get(payload, "telemetry_coverage"), empty="").lower()
    tel_advisory: str | None = None
    if alive is True:
        if tel_cov == "partial":
            tel_advisory = render_cue(
                Cue(f"Diagnostics incomplete {style.dash} some agent health data is missing", tone="advisory"),
                style,
            )
        elif tel_cov == "unavailable" and (verified or cov_reason_code == "telemetry_unavailable"):
            tel_advisory = render_cue(
                Cue(
                    "Agent diagnostics unavailable",
                    command=None if ctx.details else "qexp agent status --details",
                    tone="advisory",
                ),
                style,
            )
    suppress_cov_cue = cleanly_stopped or (
        tel_advisory is not None and cov_reason_code in {"telemetry_partial", "telemetry_unavailable"}
    )
    if not suppress_cov_cue and (cov_cue := _coverage_cue(payload, style)):
        cues.append(cov_cue)
    for item in (_version_cue(payload, style), _unsupervised_cue(payload, ctx, style)):
        if item:
            cues.append(item)
    if _get(payload, "progress_evidence_stale"):
        cues.append(render_cue(Cue("Progress evidence is stale", tone="advisory"), style))
    if tel_advisory is not None:
        cues.append(tel_advisory)
    cues.extend(_hint_cues(payload, style))
    for reason in _seq(_get(payload, "reasons")):
        cues.append(render_cue(Cue(_reason_text(reason, empty=style.dash), tone="advisory"), style))
    if isinstance((faults := _get(payload, "active_fault_count", 0)), int) and faults > 0:
        cues.append(render_cue(Cue(f"{faults} active fault(s)", tone="blocking"), style))
    if isinstance((overflow := _get(payload, "overflow_count", 0)), int) and overflow > 0:
        cues.append(render_cue(Cue(f"Diagnostic overflow ({overflow})", tone="advisory"), style))
    head.extend(cues)

    machine_name = _unwrap_str(_get(payload, "machine_name")) or _unwrap_str(
        _get(_get(payload, "meta"), "machine_name")
    )
    ctx_parts: list[str] = []
    if machine_name:
        ctx_parts.append(f"Machine {sanitize_text(machine_name)}")
    if not cleanly_stopped:
        raw_health = (
            sanitize_text(_get(payload, "summary_health_state"), empty="unknown").lower() if verified else "unknown"
        )
        if raw_health == "healthy":
            ctx_parts.append("Healthy")
        else:
            ctx_parts.append(style.state_text(raw_health, label=raw_health.capitalize()))
    if ctx_parts:
        head.append(render_context_line(ContextLine(tuple(ctx_parts)), style))
    if idle_line := _idle_job_line(_extract_idle_source(payload), style, compact_scope=False, show_unconfigured=True):
        head.append(idle_line)

    blocks: list[str | None] = ["\n".join(head)]
    if projects := _seq(_get(payload, "projects")):
        raw_paths: list[str] = []
        row_meta: list[tuple[bool, list[str]]] = []
        for p in projects:
            raw_root = _unwrap_str(_get(p, "shared_root"))
            clean_path = _clean_project_dir(raw_root) if raw_root else sanitize_text(_unwrap(_get(p, "project_id")))
            raw_paths.append(clean_path)
            enabled = bool(_get(p, "enabled", True))
            status_val = sanitize_text(_unwrap(_get(p, "status")), empty="").lower()
            has_mismatch = status_val == "name_mismatch" or isinstance(_get(p, "name_mismatch"), Mapping)
            tags: list[str] = []
            if not enabled:
                tags.append("disabled")
            if has_mismatch:
                tags.append("name mismatch")
            row_meta.append((enabled and not has_mismatch, tags))
        max_tag_w = max((len(f" ({', '.join(tags)})") if tags else 0 for _, tags in row_meta), default=0)
        shown_paths = format_display_paths(
            raw_paths,
            max_width=max(1, style.width - 4 - max_tag_w),
            style=style,
            allow_elide=not ctx.details,
        )
        proj_lines = [style.bold(f"Projects ({len(projects)}):")]
        for shown, (active, tags) in zip(shown_paths, row_meta, strict=True):
            tag_str = ", ".join(tags)
            suffix = f" {style.dim(f'({tag_str})')}" if tag_str else ""
            proj_lines.append(f"{list_anchor(active, style)}{shown}{suffix}")
        blocks.append("\n".join(proj_lines))
    else:
        roster_known = _get(payload, "roster_known")
        warnings = _seq(_get(payload, "warnings"))
        roster_unreadable = roster_known is False or any(
            sanitize_text(_unwrap(w), empty="").startswith("registry_unreadable") for w in warnings
        )
        if roster_unreadable:
            blocks.append(f"{style.bold('Projects:')} {style.dim('unavailable')}")
        elif roster_known is True:
            blocks.append(f"{style.bold('Projects:')} {style.dim('none')}")
    hint_lines = _hints(
        OutputKind.AGENT_STATUS,
        {
            "agent_running": alive,
            "version_mismatch": bool(_get(payload, "version_mismatch")),
            "requires_action": bool(faults) or bool(overflow),
        },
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
                    ("Runtime root", _get(payload, "runtime_root")),
                    ("Instance ID", _get(payload, "instance_id")),
                    ("Boot ID", _get(payload, "boot_id")),
                    ("Sample seq", _get(payload, "sample_seq")),
                    ("Lifecycle state", _get(payload, "lifecycle_state")),
                    ("Telemetry coverage", _get(payload, "telemetry_coverage")),
                    ("Lanes", _get(payload, "lanes") or None),
                ),
                style,
            )
        )
    return _join_blocks(blocks)


def render_agent_operation(payload: Any, ctx: RenderContext) -> str:
    """Render agent start/stop/restart receipt (``OutputKind.AGENT_OPERATION``)."""
    style = _style(ctx)
    state = sanitize_text(
        _get(payload, "agent_state", _get(payload, "outcome", _get(payload, "status"))), empty="unknown"
    )
    pid = _get(payload, "pid")
    lines = [
        render_hero(
            Hero(
                state,
                f"Agent {sanitize_text(_get(payload, 'action'), empty='agent')}",
                meta=(f"PID {pid}",) if pid is not None else (),
            ),
            style,
        )
    ]
    if _get(payload, "message"):
        lines.append(rail_indent(sanitize_text(_get(payload, "message")), style))
    if vcue := _version_cue(payload, style):
        lines.append(vcue)
    for warn in _seq(_get(payload, "warnings")):
        lines.append(render_cue(Cue(sanitize_text(warn), tone="advisory"), style))
    next_cmd = _get(payload, "next_action", _get(payload, "follow_up_command"))
    blocks: list[str | None] = ["\n".join(lines), style.dim(f"Next: {next_cmd}") if next_cmd else None]
    if ctx.details:
        blocks.append(
            _details_section(
                payload,
                (
                    ("Previous PID", _get(payload, "previous_pid")),
                    ("Mode", _get(payload, "configured_agent_mode", _get(payload, "agent_mode"))),
                    ("Operation reference", _get(payload, "operation_reference")),
                ),
                style,
            )
        )
    return _join_blocks(blocks)


def render_agent_config(payload: Any, ctx: RenderContext) -> str:
    """Render agent configuration view (``OutputKind.AGENT_CONFIG``)."""
    style = _style(ctx)
    # Support ConfigUpdateResult (e.g. `qexp agent name --set-to NAME`).
    if _get(payload, "key") is not None and _get(payload, "scope") is not None:
        key_name = sanitize_text(_get(payload, "key"), empty="config")
        new_val = _get(payload, "new_value")
        prev_val = _get(payload, "previous_value")
        changed = bool(_get(payload, "changed", True))
        fields = [
            ("Setting", key_name),
            ("Value", style.placeholder(_unwrap(new_val))),
            ("Status", "updated" if changed else "unchanged"),
        ]
        if prev_val is not None and prev_val != new_val:
            fields.append(("Previous", style.placeholder(_unwrap(prev_val))))
        blocks: list[str | None] = [render_kv_details(Section("Agent config", tuple(fields)), style)]
        if ctx.details:
            blocks.append(_details_section(payload, (("Source", _get(payload, "source_path")),), style))
        return _join_blocks(blocks)
    fields = tuple(
        (k, _unwrap(_get(payload, attr)))
        for k, attr in (
            ("Machine", "machine_name"),
            ("Mode", "agent_mode"),
            ("Visible GPUs", "visible_gpus"),
            ("CPU slots", "cpu_slots"),
            ("Idle job", "idle_job"),
        )
        if _get(payload, attr) is not None
    )
    blocks: list[str | None] = [
        render_kv_details(Section("Agent config", fields or (("Status", style.placeholder()),)), style)
    ]
    if ctx.details:
        blocks.append(
            _details_section(
                payload,
                (
                    ("Runtime root", _get(payload, "runtime_root")),
                    ("Revision", _get(payload, "revision")),
                    ("Source", _get(payload, "source")),
                ),
                style,
            )
        )
    return _join_blocks(blocks)


def render_agent_readiness(payload: Any, ctx: RenderContext) -> str:
    """Render agent readiness report (``OutputKind.AGENT_READINESS``)."""
    style = _style(ctx)
    ready = _get(payload, "ready")
    lines = [
        render_hero(
            Hero("ready" if ready is True else ("blocked" if ready is False else "unknown"), "Agent readiness"), style
        )
    ]
    if cov_cue := _coverage_cue(payload, style):
        lines.append(cov_cue)
    blocks: list[str | None] = ["\n".join(lines)]
    summary_rows: list[tuple[str, Any]] = []
    outcome = _get(payload, "outcome")
    if outcome is not None and outcome != "":
        summary_rows.append(("Outcome", sanitize_text(outcome)))
    pid = _get(payload, "pid")
    if pid is not None:
        summary_rows.append(("PID", pid))
    detail = _get(payload, "detail")
    if detail is not None and detail != "":
        summary_rows.append(("Detail", sanitize_text(detail)))
    if summary_rows:
        blocks.append(render_kv_details(Section("Agent", tuple(summary_rows)), style))
    if projects := _seq(_get(payload, "projects")):
        rows = [
            (
                _unwrap(_get(p, "project_id", _get(p, "shared_root"))),
                _unwrap(_get(p, "state")),
                _reason_text(_get(p, "reason"), empty=style.dash),
                (
                    "yes"
                    if _get(p, "write_eligible") is True
                    else ("no" if _get(p, "write_eligible") is False else "unknown")
                ),
            )
            for p in projects
        ]
        blocks.append(
            render_table(
                Table(
                    columns=(
                        TableColumn("Project", max_width=28),
                        TableColumn("State", max_width=14),
                        TableColumn("Reason", max_width=32),
                        TableColumn("Ready", max_width=8),
                    ),
                    rows=tuple(rows),
                    empty_message="No projects.",
                ),
                style,
            )
        )
    if ctx.details:
        blocks.append(
            _details_section(
                payload,
                (
                    ("Runtime root", _get(payload, "runtime_root")),
                    ("Instance ID", _get(payload, "instance_id")),
                ),
                style,
            )
        )
    return _join_blocks(blocks)


def render_idle_job(payload: Any, ctx: RenderContext) -> str:
    """Render idle job capability status or configuration (``OutputKind.IDLE_JOB``)."""
    style = _style(ctx)
    # Handle `agent config idle-job show` ({"config": ...}) and `set` (ConfigUpdateResult).
    if _get(payload, "capability_status") is None and (
        "config" in (payload if isinstance(payload, Mapping) else {}) or _get(payload, "new_value") is not None
    ):
        cfg = _get(payload, "config") if _get(payload, "new_value") is None else _get(payload, "new_value")
        changed = _get(payload, "changed")
        if cfg is None:
            lines = [render_hero(Hero("disabled", "Idle job config", scalar="not configured"), style)]
            return "\n".join(lines)
        enabled = bool(_get(cfg, "enabled", False))
        raw_cmd = _get(cfg, "command")
        cmd_text: str | None = None
        if isinstance(raw_cmd, str):
            sanitized = sanitize_text(raw_cmd, empty="")
            if sanitized:
                cmd_text = sanitized
        elif cmd := _seq(raw_cmd):
            cmd_text = " ".join(sanitize_text(c) for c in cmd)
        gpus = _seq(_get(cfg, "gpu_ids"))
        scalar = (
            ("updated" if changed else "unchanged") if changed is not None else ("enabled" if enabled else "disabled")
        )
        lines = [render_hero(Hero("enabled" if enabled else "disabled", "Idle job config", scalar=scalar), style)]
        kv_rows: list[tuple[str, Any]] = [("Enabled", "yes" if enabled else "no")]
        if cmd_text:
            kv_rows.append(("Command", cmd_text))
        if gpus:
            kv_rows.append(("GPUs", ",".join(str(g) for g in gpus)))
        for label, key in (
            ("Idle delay", "idle_delay_seconds"),
            ("Trigger delay", "trigger_delay_seconds"),
        ):
            if (val := _get(cfg, key)) is not None:
                kv_rows.append((label, val))
        stop_val = _get(cfg, "stop_timeout_seconds")
        if stop_val is None:
            stop_val = _get(cfg, "stop_grace_seconds")
        if stop_val is not None:
            kv_rows.append(("Stop timeout", stop_val))
        if (val := _get(cfg, "working_directory")) is not None:
            kv_rows.append(("Working dir", val))
        blocks: list[str | None] = ["\n".join(lines), render_kv_details(Section("Settings", tuple(kv_rows)), style)]
        return _join_blocks(blocks)
    lines = [render_hero(Hero(sanitize_text(_get(payload, "capability_status"), empty="unknown"), "Idle job"), style)]
    if _get(payload, "detail"):
        lines.append(rail_indent(sanitize_text(_get(payload, "detail")), style))
    ctx_parts = [f"Impact {sanitize_text(_get(payload, 'training_admission_impact'), empty='none')}"]
    if _get(payload, "lease_phase"):
        ctx_parts.append(f"Lease {sanitize_text(_get(payload, 'lease_phase'))}")
    if gpus := _seq(_get(payload, "resolved_gpu_ids")):
        ctx_parts.append(f"GPUs {','.join(str(g) for g in gpus)}")
    lines.append(render_context_line(ContextLine(tuple(ctx_parts)), style))
    lines.extend(
        render_cue(Cue(_reason_text(r, empty=style.dash), tone="blocking"), style)
        for r in _seq(_get(payload, "blocking_reasons"))
    )
    blocks: list[str | None] = ["\n".join(lines)]
    if ctx.details:
        blocks.append(
            _details_section(
                payload,
                (
                    ("Configured enabled", _get(payload, "configured_enabled")),
                    ("Advisory state", _get(payload, "advisory_state")),
                ),
                style,
            )
        )
    return _join_blocks(blocks)


def render_scheduler_diagnostics(payload: Any, ctx: RenderContext) -> str:
    """Render scheduler diagnostics view or repair receipt (``OutputKind.SCHEDULER_DIAGNOSTICS``)."""
    style = _style(ctx)
    # Handle `qexp agent diagnostics repair` dry-run and applied payloads.
    if (
        _get(payload, "dry_run") is not None
        or _get(payload, "repaired") is not None
        or _get(payload, "removed_files") is not None
        or _get(payload, "actions") is not None
    ):
        is_dry = bool(_get(payload, "dry_run", False))
        repaired = _get(payload, "repaired")
        changed = _get(payload, "changed")
        actions = _seq(_get(payload, "actions"))
        hero_state = "starting" if is_dry else ("degraded" if repaired is False else "healthy")
        title = "Agent diagnostics repair (dry run)" if is_dry else "Agent diagnostics repair"
        lines = [render_hero(Hero(hero_state, title), style)]
        active_raw = _get(payload, "active")
        active = _seq(_get(active_raw, "items")) if isinstance(active_raw, Mapping) else _seq(active_raw)
        removed = _seq(_get(payload, "removed_files"))
        if is_dry:
            lines.append(rail_indent("Reset clears active faults, fault history and lane observations.", style))
            lines.append(rail_indent(f"Active diagnostic entries: {len(active)}", style))
        elif _get(payload, "actions") is not None or changed is not None:
            is_changed = bool(changed) if changed is not None else bool(actions)
            status = "yes" if is_changed else "no"
            detail = f" ({', '.join(sanitize_text(a) for a in actions)})" if actions else ""
            lines.append(rail_indent(f"Changed: {status}{detail}", style))
        else:
            lines.append(
                rail_indent(
                    f"Repaired: {'yes' if repaired else 'no'}"
                    + (f" ({len(removed)} file(s) updated)" if removed else ""),
                    style,
                )
            )
        if _get(payload, "message"):
            lines.append(rail_indent(sanitize_text(_get(payload, "message")), style))
        return "\n".join(lines)
    head = [
        render_hero(
            Hero(
                _honest_health_state(payload),
                f"Scheduler diagnostics ({sanitize_text(_get(payload, 'mode'), empty='active')})",
            ),
            style,
        ),
        *_health_cues(payload, ctx, style),
    ]
    if _get(payload, "full_rescan_required"):
        head.append(render_cue(Cue("Full rescan required", tone="advisory"), style))
    if int(_get(payload, "overflow_count", 0) or 0) > 0:
        head.append(render_cue(Cue(f"Overflow count: {_get(payload, 'overflow_count')}", tone="advisory"), style))
    rows = []
    for item in _seq(_get(payload, "items")):
        scope = _get(item, "subject_key") or _get(item, "scope") or _get(item, "kind")
        state = _get(item, "severity") or _get(item, "state") or _get(item, "status")
        summary = (
            _get(item, "summary")
            or _get(item, "message")
            or _get(item, "detail")
            or _get(item, "resolution_reason")
            or _get(item, "code")
        )
        rows.append((_unwrap(scope), _unwrap(state), _unwrap(summary)))
    blocks: list[str | None] = [
        "\n".join(head),
        render_table(
            Table(
                columns=(
                    TableColumn("Subject", max_width=26),
                    TableColumn("Severity", max_width=12),
                    TableColumn("Summary", max_width=48),
                ),
                rows=tuple(rows),
                empty_message="No diagnostic entries.",
                prune_empty=True,
            ),
            style,
        ),
    ]
    if ctx.details:
        blocks.append(
            _details_section(
                payload,
                (
                    ("Runtime root", _get(payload, "runtime_root")),
                    ("Telemetry coverage", _get(payload, "telemetry_coverage")),
                    ("Next cursor", _get(payload, "next_cursor")),
                ),
                style,
            )
        )
    return _join_blocks(blocks)


def render_cpu_lane(payload: Any, ctx: RenderContext) -> str:
    """Render ``qexp cpus`` lane status or update receipt (``OutputKind.CPU_LANE``)."""
    style = _style(ctx)
    if (
        _get(payload, "key") is not None
        and _get(payload, "new_value") is not None
        and _get(payload, "capacity") is None
    ):
        new_val = _get(payload, "new_value")
        cap = _get(new_val, "capacity") if isinstance(new_val, Mapping) else new_val
        changed = bool(_get(payload, "changed", True))
        scalar = f"capacity {cap}" if cap is not None else style.placeholder()
        lines = [render_hero(Hero("healthy", "CPU lane", scalar=scalar), style)]
        lines.append(
            render_context_line(
                ContextLine((f"Capacity {style.placeholder(cap)}", "updated" if changed else "unchanged")),
                style,
            )
        )
        return "\n".join(lines)
    cov_state, *_ = _coverage_info(payload)
    verified = _is_verified(cov_state)
    cap, free, reserved = _get(payload, "capacity"), _get(payload, "free_slots"), _get(payload, "reserved_slots")
    if not verified:
        scalar, state = style.placeholder(), "unknown"
    elif free is not None and cap is not None:
        scalar, state = f"{free}/{cap} free", "healthy"
    elif cap is not None:
        scalar, state = f"capacity {cap}", "healthy"
    else:
        scalar, state = style.placeholder(), "unknown"
    lines = [render_hero(Hero(state, "CPU lane", scalar=scalar), style)]
    if cov_cue := _coverage_cue(payload, style):
        lines.append(cov_cue)
    ctx_parts = [f"Capacity {style.placeholder(cap) if verified else style.placeholder()}"]
    if reserved is not None or not verified:
        ctx_parts.append(f"Reserved {style.placeholder(reserved) if verified else style.placeholder()}")
    if _get(payload, "machine_name"):
        ctx_parts.append(f"Machine {sanitize_text(_get(payload, 'machine_name'))}")
    lines.append(render_context_line(ContextLine(tuple(ctx_parts)), style))
    blocks: list[str | None] = ["\n".join(lines)]
    if ctx.details:
        blocks.append(
            _details_section(
                payload,
                (
                    ("Runtime root", _get(payload, "runtime_root")),
                    ("Schema version", _get(payload, "schema_version")),
                    ("Revision", _get(payload, "revision")),
                    ("Source", _get(payload, "source")),
                ),
                style,
            )
        )
    return _join_blocks(blocks)


def render_gpu_policy(payload: Any, ctx: RenderContext) -> str:
    """Render ``qexp gpus`` policy view or update receipt (``OutputKind.GPU_POLICY``)."""
    style = _style(ctx)
    if (
        _get(payload, "key") is not None
        and _get(payload, "new_value") is not None
        and _get(payload, "visible_gpu_ids") is None
    ):
        new_val = _get(payload, "new_value")
        changed = bool(_get(payload, "changed", True))
        mode = _get(new_val, "mode") if isinstance(new_val, Mapping) else None
        raw_ids = (
            _get(
                new_val,
                "configured_gpu_ids",
                _get(new_val, "gpu_ids", _get(new_val, "visible_gpu_ids", _get(new_val, "allowed_gpu_ids"))),
            )
            if isinstance(new_val, Mapping)
            else new_val
        )
        ids = _seq(raw_ids) if not isinstance(raw_ids, (str, bytes)) else ()
        if ids:
            spec_text = ",".join(str(g) for g in ids)
        elif mode == "explicit" and raw_ids is not None and not isinstance(raw_ids, (str, bytes)):
            spec_text = "none"
        elif mode:
            spec_text = sanitize_text(mode)
        else:
            spec_text = sanitize_text(_unwrap(raw_ids), empty="all")
        lines = [
            render_hero(Hero("healthy", "GPU policy", scalar="updated" if changed else "unchanged"), style),
            render_context_line(ContextLine((f"Policy {spec_text}",)), style),
        ]
        if ctx.details:
            lines.append(_details_section(payload, (("Source", _get(payload, "source_path")),), style))
        return "\n".join(lines)
    cov_state, *_ = _coverage_info(payload)
    verified = _is_verified(cov_state)
    disc_status = _unwrap_str(_get(payload, "discovery_status"))
    vis_status = _unwrap_str(_get(payload, "visible_status"))
    raw_vis = _get(payload, "visible_gpu_ids", _get(payload, "visible_gpus"))
    inv_known = verified and raw_vis is not None and disc_status != "unavailable" and vis_status != "unavailable"
    visible = _seq(raw_vis) if inv_known else ()
    draining = _seq(_get(payload, "draining_gpu_ids"))
    scalar = f"{len(visible)} visible" if inv_known else style.placeholder()
    state = "unknown" if not inv_known else ("draining" if draining else "healthy")
    lines = [render_hero(Hero(state, "GPU policy", scalar=scalar), style)]
    if cov_cue := _coverage_cue(payload, style):
        lines.append(cov_cue)
    if not inv_known and verified:
        reason = _get(payload, "visible_reason") or _get(payload, "discovery_reason") or "inventory unavailable"
        lines.append(render_cue(Cue(f"GPU inventory unavailable: {sanitize_text(reason)}", tone="advisory"), style))
    if draining:
        lines.append(render_cue(Cue(f"Draining GPUs: {','.join(str(g) for g in draining)}", tone="advisory"), style))
    vis_text = (",".join(str(g) for g in visible) if visible else "none") if inv_known else style.placeholder()
    ctx_parts = [f"Visible {vis_text}"]
    if _get(payload, "machine_name"):
        ctx_parts.append(f"Machine {sanitize_text(_get(payload, 'machine_name'))}")
    if _get(payload, "external_vram_policy"):
        ctx_parts.append(f"External VRAM {sanitize_text(_get(payload, 'external_vram_policy'))}")
    lines.append(render_context_line(ContextLine(tuple(ctx_parts)), style))
    blocks: list[str | None] = ["\n".join(lines)]
    if ctx.details:
        blocks.append(
            _details_section(
                payload,
                (
                    ("Runtime root", _get(payload, "runtime_root")),
                    ("Mode", _get(payload, "mode")),
                    ("Discovery status", disc_status),
                    ("Visible status", vis_status),
                    ("Revision", _get(payload, "revision")),
                    ("Source", _get(payload, "source")),
                ),
                style,
            )
        )
    return _join_blocks(blocks)


def render_machine_identity_diagnosis(payload: Any, ctx: RenderContext) -> str:
    """Render machine identity diagnosis (``OutputKind.MACHINE_IDENTITY_DIAGNOSIS``)."""
    style = _style(ctx)
    lines = [
        render_hero(
            Hero(
                sanitize_text(_get(payload, "status", _get(payload, "state")), empty="unknown"),
                "Machine identity diagnosis",
            ),
            style,
        )
    ]
    if _get(payload, "summary"):
        lines.append(rail_indent(sanitize_text(_get(payload, "summary")), style))
    for check in _seq(_get(payload, "checks")):
        lines.extend(_check_lines((check,), style, show_detail=ctx.details))
    for issue in _seq(_get(payload, "issues")):
        lines.append(render_cue(Cue(sanitize_text(_unwrap(issue)), tone="blocking"), style))
    blocks: list[str | None] = ["\n".join(lines)]
    if ctx.details:
        blocks.append(
            _details_section(
                payload,
                (
                    ("Runtime root", _get(payload, "runtime_root")),
                    ("Runtime ID", _get(payload, "runtime_id")),
                    ("Expected machine", _get(payload, "expected_machine")),
                    ("Observed machine", _get(payload, "observed_machine")),
                ),
                style,
            )
        )
    return _join_blocks(blocks)


def render_agent_reservations(payload: Any, ctx: RenderContext) -> str:
    """Render local reservation census view (``OutputKind.AGENT_RESERVATIONS``)."""
    style = _style(ctx)
    cov_state, *_ = _coverage_info(payload)
    census_ok = bool(_get(payload, "census_complete")) and _is_verified(cov_state)
    cap_uncertain, backpressure = bool(_get(payload, "capacity_uncertain")), bool(_get(payload, "backpressure_active"))
    state = "unknown" if not census_ok else ("degraded" if (cap_uncertain or backpressure) else "healthy")
    total = _get(payload, "total_entries")
    head = [
        render_hero(
            Hero(
                state,
                "Reservations",
                scalar=f"{total} entries" if census_ok and total is not None else style.placeholder(),
            ),
            style,
        )
    ]
    if cov_cue := _coverage_cue(payload, style):
        head.append(cov_cue)
    if not bool(_get(payload, "census_complete")):
        head.append(render_cue(Cue("Reservation census is incomplete", tone="advisory"), style))
    if backpressure:
        head.append(render_cue(Cue("Admission backpressure is active", tone="advisory"), style))
    if cap_uncertain:
        head.append(render_cue(Cue("Local capacity could not be verified", tone="blocking"), style))
    held_gpus = _seq(_get(payload, "held_gpu_ids"))
    head.append(
        render_context_line(
            ContextLine(
                (
                    f"GPUs {','.join(str(g) for g in held_gpus) if held_gpus else ('none' if census_ok else style.placeholder())}",
                    f"CPUs {style.placeholder(_get(payload, 'held_cpu_slots')) if census_ok else style.placeholder()}",
                    f"Hot {style.placeholder(_get(payload, 'hot_count')) if census_ok else style.placeholder()}",
                    f"Drain-shared {style.placeholder(_get(payload, 'drain_shared_count')) if census_ok else style.placeholder()}",
                    f"Cleanup {style.placeholder(_get(payload, 'cleanup_count')) if census_ok else style.placeholder()}",
                )
            ),
            style,
        )
    )
    blocks: list[str | None] = ["\n".join(head)]
    by_gpu, by_cpu = _get(payload, "by_project_gpus"), _get(payload, "by_project_cpus")
    proj_keys = sorted(
        {
            *(by_gpu.keys() if isinstance(by_gpu, Mapping) else ()),
            *(by_cpu.keys() if isinstance(by_cpu, Mapping) else ()),
        }
    )
    if proj_keys:
        rows = [
            (
                p,
                ",".join(str(g) for g in _seq(by_gpu.get(p))) if isinstance(by_gpu, Mapping) and p in by_gpu else None,
                by_cpu.get(p) if isinstance(by_cpu, Mapping) else None,
            )
            for p in proj_keys
        ]
        blocks.append(
            render_table(
                Table(
                    columns=(
                        TableColumn("Project", max_width=28),
                        TableColumn("GPUs", max_width=14),
                        TableColumn("CPUs", max_width=8, align="right"),
                    ),
                    rows=tuple(rows),
                    empty_message="No project reservations.",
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
                    ("Runtime root", _get(payload, "runtime_root")),
                    ("Census complete", _get(payload, "census_complete")),
                ),
                style,
            )
        )
    return _join_blocks(blocks)


def _unwrap_doctor_envelope(payload: Any) -> tuple[Any, Any]:
    if isinstance(payload, Mapping) and "doctor" in payload:
        return payload["doctor"], payload.get("repair")
    if isinstance(payload, Mapping) and "repair" in payload:
        return payload, payload.get("repair")
    return payload, None


def _repair_block(repair: Any, style: StyleContext) -> str | None:
    if repair is None:
        return None
    if isinstance(repair, Mapping):
        fields = tuple(
            (k.replace("_", " ").capitalize(), _unwrap(v))
            for k, v in repair.items()
            if v is not None and not isinstance(v, (Mapping, list))
        )
        return render_kv_details(Section("Repair", fields or (("Status", "completed"),)), style)
    return render_kv_details(Section("Repair", (("Status", sanitize_text(repair)),)), style)


def _doctor_machine_info(doc: Any, checks: Sequence[Any]) -> tuple[str | None, bool | None]:
    m_name = _unwrap_str(_get(doc, "machine_name"))
    agent_running = _get(doc, "agent_running")
    if not isinstance(agent_running, bool):
        agent_running = None
    for chk in checks:
        cname = str(_unwrap(_get(chk, "name", ""))).lower()
        summary = str(_unwrap(_get(chk, "summary", "")))
        if m_name is None and cname == "config" and "machine=" in summary:
            tail = summary.split("machine=", 1)[1]
            cand = tail.split(",", 1)[0].strip()
            if cand:
                m_name = cand
        if agent_running is None and cname == "lifecycle":
            upper = summary.upper()
            if "STOPPED" in upper or "NOT INITIALIZED" in upper:
                agent_running = False
            elif "ACTIVE" in upper:
                agent_running = True
    return m_name, agent_running


def _optional_action_cues(doc: Any, style: StyleContext) -> list[str]:
    cues: list[str] = []
    for action in _seq(_get(doc, "optional_actions")):
        cmd = _unwrap_str(_get(action, "command"))
        summary = _unwrap_str(_get(action, "summary")) or "Optional action"
        cues.append(render_cue(Cue(summary, command=cmd, tone="info"), style))
    return cues


def _render_machine_doctor_inner(payload: Any, ctx: RenderContext, *, include_idle: bool = True) -> str:
    """Render ``qexp doctor`` machine view (``OutputKind.MACHINE_DOCTOR``)."""
    style = _style(ctx)
    doc, repair = _unwrap_doctor_envelope(payload)
    cov_state, *_ = _coverage_info(doc)
    checks = _seq(_get(doc, "checks"))
    healthy = _get(doc, "healthy")
    state = _honest_health_state(doc, default_healthy=healthy if isinstance(healthy, bool) else None)
    fails = sum(1 for c in checks if str(_unwrap(_get(c, "status", ""))).lower() in {"fail", "error", "blocked"})
    warns = sum(1 for c in checks if str(_unwrap(_get(c, "status", ""))).lower() in {"warn", "warning", "degraded"})
    issues = fails + warns
    if fails > 0 and warns > 0:
        scalar = f"{fails} failed, {warns} warnings"
    elif fails > 0:
        scalar = f"{fails} issue" if fails == 1 else f"{fails} issues"
    elif warns > 0:
        scalar = "1 warning" if warns == 1 else f"{warns} warnings"
    else:
        scalar = "0 issues" if _is_verified(cov_state) else style.placeholder()
    m_name, agent_running = _doctor_machine_info(doc, checks)
    title = f"Machine {sanitize_text(m_name)}" if m_name else "Machine doctor"
    head = [
        render_hero(Hero(state, title, scalar=scalar), style),
        *_health_cues(doc, ctx, style, include_idle=include_idle),
    ]
    blocks: list[str | None] = [
        "\n".join(head),
        "\n".join(_check_lines(checks, style, show_detail=ctx.details)),
        _repair_block(repair, style),
    ]
    if isinstance((proj_doc := _get(doc, "project")), Mapping):
        blocks.append(render_project_doctor(proj_doc, ctx))
    hint_lines = _hints(
        OutputKind.MACHINE_DOCTOR,
        {"agent_running": agent_running, "issues_count": issues, "requires_action": issues > 0},
        doc,
        ctx,
        style,
    )
    if hint_lines:
        blocks.append("\n".join(hint_lines))
    if ctx.details:
        blocks.append(_details_section(doc, (("Runtime root", _get(doc, "runtime_root")),), style))
    return _join_blocks(blocks)


def render_machine_doctor(payload: Any, ctx: RenderContext) -> str:
    """Render ``qexp doctor`` machine view (``OutputKind.MACHINE_DOCTOR``)."""
    return _render_machine_doctor_inner(payload, ctx, include_idle=True)


def render_project_doctor(payload: Any, ctx: RenderContext) -> str:
    """Render ``qexp doctor`` project view (``OutputKind.PROJECT_DOCTOR``)."""
    style = _style(ctx)
    doc, repair = _unwrap_doctor_envelope(payload)
    healthy = _get(doc, "healthy")
    checks = _seq(_get(doc, "checks"))
    state = _honest_health_state(doc, default_healthy=healthy if isinstance(healthy, bool) else None)
    raw_root = _unwrap_str(_get(doc, "shared_root"))
    proj_disp = (
        format_display_path(raw_root, max_width=max(20, style.width - 20), style=style, allow_elide=not ctx.details)
        if raw_root
        else None
    )
    head = [
        render_hero(Hero(state, "Project doctor", scalar=proj_disp), style),
        *_health_cues(doc, ctx, style, include_idle=True),
    ]
    blocks: list[str | None] = [
        "\n".join(head),
        "\n".join(_check_lines(checks, style, show_detail=ctx.details)),
        _repair_block(repair, style),
    ]
    if opt_lines := _optional_action_cues(doc, style):
        blocks.append("\n".join(opt_lines))
    if isinstance((mach_doc := _get(doc, "machine")), Mapping):
        parent_has_idle = _get(doc, "idle_summary") is not None or (
            isinstance(_get(doc, "capabilities"), Mapping) and _get(doc, "capabilities").get("idle_job") is not None
        )
        blocks.append(_render_machine_doctor_inner(mach_doc, ctx, include_idle=not parent_has_idle))
    hint_state = {
        "task_id": _unwrap_str(_get(doc, "task_id")),
        "unsupervised_claim": bool(_get(doc, "unsupervised_claim") or _get(doc, "unsupervised_active_claim")),
        "unsupervised_attempt_id": _unwrap_str(_get(doc, "unsupervised_attempt_id")),
        "requires_action": state in {"blocked", "degraded"},
    }
    hint_lines = _hints(OutputKind.PROJECT_DOCTOR, hint_state, doc, ctx, style)
    if hint_lines:
        blocks.append("\n".join(hint_lines))
    if ctx.details:
        blocks.append(
            _details_section(
                doc,
                (
                    ("Shared root", raw_root),
                    ("Project ID", _get(doc, "project_id")),
                    ("Schema format", _get(doc, "schema_format")),
                ),
                style,
            )
        )
    return _join_blocks(blocks)


RENDERERS: Mapping[OutputKind, Renderer] = MappingProxyType(
    {
        OutputKind.MACHINES: render_machines,
        OutputKind.AGENT_OPERATION: render_agent_operation,
        OutputKind.AGENT_STATUS: render_agent_status,
        OutputKind.AGENT_CONFIG: render_agent_config,
        OutputKind.AGENT_READINESS: render_agent_readiness,
        OutputKind.IDLE_JOB: render_idle_job,
        OutputKind.SCHEDULER_DIAGNOSTICS: render_scheduler_diagnostics,
        OutputKind.CPU_LANE: render_cpu_lane,
        OutputKind.GPU_POLICY: render_gpu_policy,
        OutputKind.MACHINE_IDENTITY_DIAGNOSIS: render_machine_identity_diagnosis,
        OutputKind.STATUS: render_status,
        OutputKind.MACHINE_SHOW: render_machine_show,
        OutputKind.AGENT_RESERVATIONS: render_agent_reservations,
        OutputKind.MACHINE_STATUS: render_machine_status,
        OutputKind.MACHINE_DOCTOR: render_machine_doctor,
        OutputKind.PROJECT_DOCTOR: render_project_doctor,
    }
)

__all__ = (
    "RENDERERS",
    "render_agent_config",
    "render_agent_operation",
    "render_agent_readiness",
    "render_agent_reservations",
    "render_agent_status",
    "render_cpu_lane",
    "render_gpu_policy",
    "render_idle_job",
    "render_machine_doctor",
    "render_machine_identity_diagnosis",
    "render_machine_show",
    "render_machine_status",
    "render_machines",
    "render_project_doctor",
    "render_scheduler_diagnostics",
    "render_status",
)
