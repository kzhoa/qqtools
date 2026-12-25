"""Administrative, inspection, and Format-7 upgrade renderers for ``qexp`` CLI.

Covers 14 ``OutputKind`` contracts: ``MOUNT_QUALIFICATION``, ``DOCTOR_VERIFY``,
``DOCTOR_REPAIR``, ``CLEAN``, ``OPERATION``, ``READY_INSPECT``,
``PROJECT_BINDING``, ``TASK_ATTEMPTS``, ``TASK_ATTEMPT_SHOW``,
``TASK_LOG_READ``, ``UPGRADE_REGISTRY_STATUS``, ``UPGRADE_ADVANCE``,
``UPGRADE_PROJECT``, and ``UPGRADE_REPAIR``.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import fields, is_dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

from .components import (
    ContextLine,
    Cue,
    Hero,
    Section,
    StyleContext,
    Table,
    TableColumn,
    encode_display_text,
    format_display_path,
    format_placeholder,
    rail_indent,
    render_context_line,
    render_cue,
    render_hero,
    render_kv_details,
    render_table,
)
from .hints import build_next_hints, format_command_hint, render_next_hints
from .registry import OutputKind, RenderContext, Renderer, format_reason_ref

_EM_DASH: Final[str] = "\u2014"
_FORMAT7_GUIDANCE: Final[str] = (
    "Format-7 projects require no in-place upgrade and no offline migration converter is shipped. "
    "For legacy Format 5/6 roots, follow the L3 archive-and-reinitialize cutover runbook in "
    "docs/spec/qexp/qexp_upgrade_guide.md: drain and stop v1.4 agents/workloads, archive legacy "
    ".qexp and machine runtime roots, then reinitialize with `qexp agent init` and `qexp project init`."
)


def _style(ctx: RenderContext) -> StyleContext:
    return StyleContext(color=ctx.color, unicode=ctx.unicode, width=max(40, ctx.terminal_width), is_tty=ctx.is_tty)


def _as_map(payload: Any) -> Mapping[str, Any]:
    if isinstance(payload, Mapping):
        return payload
    if is_dataclass(payload) and not isinstance(payload, type):
        return {f.name: getattr(payload, f.name) for f in fields(payload)}
    to_dict = getattr(payload, "to_dict", None)
    result = to_dict() if callable(to_dict) else None
    return result if isinstance(result, Mapping) else {}


def _is_seq(value: object) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))


def _scalar(value: object) -> str | None:
    if value is None or value == "":
        return None
    if isinstance(value, Path):
        return os.fspath(value)
    return str(value.value) if hasattr(value, "value") else str(value)


def _project_dir(value: object) -> str | None:
    raw = _scalar(value)
    return (raw.rstrip("/").removesuffix("/.qexp") or "/") if raw else None


def _reason_text(value: object, *, empty: str = _EM_DASH) -> str:
    if value is None or value == "":
        return empty
    if hasattr(value, "namespace") and hasattr(value, "code"):
        return format_reason_ref(value)
    if isinstance(value, Mapping) and "namespace" in value and "code" in value:
        return encode_display_text(f"{value['namespace']}: {str(value['code']).replace('_', ' ')}")
    return encode_display_text(str(value).replace("_", " "))


def _cov_state(data: Mapping[str, Any]) -> tuple[str | None, str | None, bool]:
    cov = data.get("coverage")
    if cov is None:
        return None, None, False
    cmap = _as_map(cov)
    reason = cmap.get("reason")
    return (
        _scalar(cmap.get("state")),
        (_reason_text(reason) if reason is not None else None),
        bool(cmap.get("full_rescan_required")),
    )


def _cov_cues(data: Mapping[str, Any], style: StyleContext, show_verified: bool = False) -> list[str]:
    state, reason_text, rescan = _cov_state(data)
    if state is None:
        return []
    low = state.lower()
    if low == "verified":
        return [rail_indent(style.dim("Coverage: verified"), style)] if show_verified else []
    detail = f"Coverage {low}"
    if reason_text and reason_text != _EM_DASH:
        detail = f"{detail}: {reason_text}"
    if rescan:
        detail = f"{detail} (full rescan required)"
    return [render_cue(Cue(text=detail, tone="blocking" if low == "unverified" else "advisory"), style)]


def _warn_cues(warnings: object, style: StyleContext) -> list[str]:
    if not _is_seq(warnings):
        return []
    return [render_cue(Cue(text=_reason_text(item)), style) for item in warnings if item]


def _kv(blocks: list[str], title: str, items: Sequence[tuple[str, Any]], style: StyleContext) -> None:
    present = tuple((label, value) for label, value in items if value is not None)
    if present:
        blocks.append(render_kv_details(Section(title=title, fields=present), style))


def _map_brief(mapping: Mapping[str, Any], *, empty: str = _EM_DASH) -> str:
    return (
        "none"
        if not mapping
        else ", ".join(
            f"{encode_display_text(str(k))}={format_placeholder(v, empty=empty)}" for k, v in mapping.items()
        )
    )


def _hint_lines(
    kind: OutputKind, state: Mapping[str, Any], ctx: RenderContext, style: StyleContext, project_path: str | None = None
) -> list[str]:
    omit = bool(ctx.project_context_implicit and project_path)
    hints = build_next_hints(
        kind, state, current_command=ctx.current_command, project_path=project_path, omit_project=omit
    )
    return render_next_hints(hints, style=style, max_hints=2)


def _attempt_res(item: Mapping[str, Any], *, empty: str = _EM_DASH) -> str:
    gpus = item.get("gpu_ids") or item.get("assigned_gpus")
    if _is_seq(gpus) and gpus:
        return f"GPU {','.join(str(g) for g in gpus)}"
    if _scalar(item.get("lane")) == "cpu":
        cpus = item.get("cpu_slots") or item.get("requested_cpus")
        return f"{cpus} CPU" if cpus is not None else "CPU"
    return empty


def render_mount_qualification(payload: Any, ctx: RenderContext) -> str:
    """Render ``MOUNT_QUALIFICATION`` with probe results, certificate info, and remediation."""
    data, style = _as_map(payload), _style(ctx)
    shared_root = _scalar(data.get("shared_root")) or style.dash
    qual_class = _scalar(data.get("qualification_class")) or "unqualified"
    qualified = data.get("qualified")
    hero_state = "ready" if qualified is True else ("degraded" if qual_class == "single_host_simulation" else "failed")
    shown = format_display_path(
        shared_root, max_width=max(28, style.width - 36), style=style, allow_elide=not ctx.details
    )
    blocks = [
        render_hero(
            Hero(
                state=hero_state,
                title=f"Mount {shown}",
                scalar=qual_class,
                subtitle=_scalar(data.get("summary")),
                meta=("qualified" if qualified is True else "unqualified",),
            ),
            style,
        )
    ]
    checks = data.get("checks")
    if _is_seq(checks) and checks:
        rows = tuple(
            (
                _scalar(_as_map(c).get("name")) or style.dash,
                "pass"
                if _as_map(c).get("passed") is True
                else (
                    "fail" if _as_map(c).get("passed") is False else (_scalar(_as_map(c).get("status")) or style.dash)
                ),
                _as_map(c).get("rounds_completed") if _as_map(c).get("rounds_completed") is not None else style.dash,
                _scalar(_as_map(c).get("detail")) or style.dash,
            )
            for c in checks
        )
        blocks.append(
            render_table(
                Table(
                    columns=(
                        TableColumn("Probe"),
                        TableColumn("Result"),
                        TableColumn("Rounds", align="right"),
                        TableColumn("Detail", max_width=None if ctx.details else 48),
                    ),
                    rows=rows,
                    prune_empty=True,
                ),
                style,
            )
        )
    if qualified is False:
        blocks.extend(_warn_cues(data.get("failure_reasons") or data.get("warnings"), style))
        blocks.append(
            render_cue(
                Cue(
                    text="Use two-endpoint probes to diagnose cross-host locking before relying on shared writes.",
                    tone="advisory",
                ),
                style,
            )
        )
    else:
        blocks.extend(_warn_cues(data.get("warnings"), style))
    if ctx.details:
        cert = _as_map(data.get("certificate")) if isinstance(data.get("certificate"), Mapping) else {}
        _kv(
            blocks,
            "Qualification Certificate",
            (
                ("Shared root", shared_root),
                ("Qualification class", qual_class),
                ("Qualified", qualified),
                ("Report path", _scalar(data.get("report_path"))),
                (
                    "Certificate digest",
                    _scalar(
                        data.get("report_digest")
                        or data.get("certificate_digest")
                        or data.get("digest")
                        or cert.get("digest")
                    ),
                ),
                (
                    "Qualified at",
                    _scalar(data.get("qualified_at") or data.get("timestamp") or cert.get("qualified_at")),
                ),
                ("Schema format", data.get("schema_format")),
            ),
            style,
        )
    blocks.extend(_hint_lines(OutputKind.MOUNT_QUALIFICATION, {}, ctx, style, project_path=_project_dir(shared_root)))
    return "\n".join(p for p in blocks if p)


def render_doctor_verify(payload: Any, ctx: RenderContext) -> str:
    """Render ``DOCTOR_VERIFY`` (read-only integrity verification)."""
    data, style = _as_map(payload), _style(ctx)
    shared_root = _scalar(data.get("shared_root"))
    cov_state, _, _ = _cov_state(data)
    verified = data.get("verified") if "verified" in data else data.get("healthy")
    findings = (
        data["findings"] if _is_seq(data.get("findings")) else (data["issues"] if _is_seq(data.get("issues")) else ())
    )
    n_issues = len(findings)
    if verified is True and cov_state in (None, "verified"):
        hero_state, label = "healthy", "verified"
    elif cov_state == "unverified":
        hero_state, label = "unverified", "unverified"
    elif n_issues == 0 and cov_state in {"partial", "incomplete"}:
        hero_state, label = "degraded", cov_state
    else:
        hero_state, label = "degraded", f"{n_issues} {'issue' if n_issues == 1 else 'issues'}"
    shown = (
        format_display_path(shared_root, max_width=max(28, style.width - 36), style=style, allow_elide=not ctx.details)
        if shared_root
        else "project"
    )
    blocks = [
        render_hero(Hero(state=hero_state, title=f"Integrity {shown}", scalar=label), style),
        *_cov_cues(data, style, ctx.details),
    ]
    if _is_seq(data.get("checks")) and data["checks"]:
        rows = []
        for raw in data["checks"]:
            chk = _as_map(raw)
            st = _scalar(chk.get("status")) or (
                "passed" if chk.get("passed") is True else ("failed" if chk.get("passed") is False else _EM_DASH)
            )
            summary = _scalar(chk.get("summary") or chk.get("detail")) or _EM_DASH
            if ctx.details and chk.get("detail") and chk.get("summary"):
                summary = f"{summary} ({_scalar(chk['detail'])})"
            if chk.get("reason") is not None:
                summary = f"{summary} [{_reason_text(chk['reason'])}]"
            rows.append((_scalar(chk.get("name")) or _EM_DASH, st, summary))
        blocks.append(
            render_table(
                Table(
                    columns=(
                        TableColumn("Check"),
                        TableColumn("Status"),
                        TableColumn("Summary", max_width=None if ctx.details else 64),
                    ),
                    rows=tuple(rows),
                ),
                style,
            )
        )
    if findings:
        frows = tuple(
            (
                _scalar(_as_map(f).get("severity")) or _EM_DASH,
                _scalar(_as_map(f).get("code") or _as_map(f).get("kind")) or _EM_DASH,
                _scalar(
                    _as_map(f).get("target_id")
                    or _as_map(f).get("id")
                    or _as_map(f).get("task_id")
                    or _as_map(f).get("path")
                )
                or _EM_DASH,
                _scalar(_as_map(f).get("message") or _as_map(f).get("summary")) or _EM_DASH,
            )
            for f in findings
        )
        blocks.append(
            render_table(
                Table(
                    columns=(
                        TableColumn("Severity"),
                        TableColumn("Code"),
                        TableColumn("Target", copyable_id=True),
                        TableColumn("Detail", max_width=None if ctx.details else 48),
                    ),
                    rows=frows,
                    prune_empty=True,
                ),
                style,
            )
        )
    blocks.extend(_warn_cues(data.get("warnings"), style))
    if ctx.details:
        _kv(
            blocks,
            "Verification Details",
            (
                ("Shared root", shared_root),
                ("Tasks checked", data.get("tasks_checked")),
                ("Findings count", n_issues),
                ("Reason", _reason_text(data["reason"]) if data.get("reason") is not None else None),
            ),
            style,
        )
    blocks.extend(
        _hint_lines(
            OutputKind.DOCTOR_VERIFY,
            {"issues_count": 0 if verified is True else n_issues},
            ctx,
            style,
            project_path=_project_dir(shared_root),
        )
    )
    return "\n".join(p for p in blocks if p)


def _is_stale_converter_text(text: str) -> bool:
    low = text.lower()
    return "external offline migration" in low or "external migration tool" in low


def render_doctor_repair(payload: Any, ctx: RenderContext) -> str:
    """Render ``DOCTOR_REPAIR`` for project or agent diagnostics repair results."""
    data, style = _as_map(payload), _style(ctx)
    shared_root, runtime_root = _scalar(data.get("shared_root")), _scalar(data.get("runtime_root"))
    outcome = _scalar(data.get("outcome"))
    blocked = data["blocked"] if _is_seq(data.get("blocked")) else ()
    blocked_count = data.get("blocked_count", len(blocked))
    if outcome == "blocked" or blocked_count:
        hero_state = "blocked"
    elif outcome == "partial" or data.get("complete") is False:
        hero_state = "degraded"
    else:
        hero_state = "completed"
    blocks = [render_hero(Hero(state=hero_state, title=f"Repair {shared_root or runtime_root or 'target'}"), style)]
    blocks.extend(_cov_cues(data, style, ctx.details))
    findings_omitted = data.get("findings_omitted")
    omitted_in_blocked = any("omitted" in str(b).lower() for b in blocked)
    show_omitted_row = bool(findings_omitted) and not omitted_in_blocked
    if "rebuilt_observation_shards" in data or "rank_repaired" in data:
        _kv(
            blocks,
            "Repair Summary",
            (
                ("Shared root", shared_root),
                ("Outcome", outcome),
                ("Phase", _scalar(data.get("phase"))),
                ("Complete", data.get("complete")),
                ("Rerun required", data.get("rerun_required")),
                ("Rank repaired", data.get("rank_repaired")),
                ("Rank max", data.get("rank_max")),
                ("Obligation steps", data.get("obligation_steps")),
                ("Obligations drained", data.get("obligations_drained")),
                ("Observation shards rebuilt", data.get("rebuilt_observation_shards")),
                ("Ready owners rebuilt", data.get("rebuilt_ready_owners")),
                ("Dependency shards rebuilt", data.get("rebuilt_dependency_shards")),
                ("Blocked count", blocked_count if "blocked_count" in data else None),
                ("Findings omitted", findings_omitted if show_omitted_row else None),
            ),
            style,
        )
    elif "actions" in data:
        acts = data.get("actions")
        _kv(
            blocks,
            "Diagnostics Repair",
            (
                ("Runtime root", runtime_root),
                ("Actions", ", ".join(str(a) for a in acts) if _is_seq(acts) and acts else "none"),
                ("Changed", data.get("changed")),
            ),
            style,
        )
    else:
        repaired = data["repaired"] if _is_seq(data.get("repaired")) else ()
        _kv(
            blocks,
            "Repair Summary",
            (
                ("Outcome", outcome),
                ("Repaired count", data.get("repaired_count", len(repaired))),
                ("Blocked count", blocked_count),
                ("Findings omitted", findings_omitted if show_omitted_row else None),
                ("Complete", data.get("complete")),
                ("Rerun required", data.get("rerun_required")),
                ("Phase", _scalar(data.get("phase"))),
                ("Next due at", _scalar(data.get("next_due_at"))),
                ("Message", _scalar(data.get("message"))),
            ),
            style,
        )
    if ctx.details:
        scope = data.get("scope")
        if isinstance(scope, Mapping) and scope:
            _kv(
                blocks,
                "Scope",
                (
                    ("Kind", _scalar(scope.get("kind"))),
                    ("Project ID", _scalar(scope.get("project_id"))),
                    ("Work generation", _scalar(scope.get("work_generation"))),
                    ("Next cursor", "available" if data.get("next_cursor") else "none"),
                ),
                style,
            )
        budget = data.get("budget")
        if isinstance(budget, Mapping) and budget:
            exhausted = budget.get("exhausted")
            reason = _scalar(budget.get("exhausted_reason"))
            _kv(
                blocks,
                "Budget",
                (
                    ("Items", f"{budget.get('items_used', 0)}/{budget.get('items_limit', 0)}"),
                    ("Operations", f"{budget.get('operations_used', 0)}/{budget.get('operations_limit', 0)}"),
                    ("Bytes", f"{budget.get('bytes_used', 0)}/{budget.get('bytes_limit', 0)}"),
                    ("Elapsed ms", budget.get("elapsed_ms")),
                    ("Soft deadline ms", budget.get("soft_deadline_ms")),
                    ("Exhausted", f"yes ({reason})" if exhausted and reason else ("yes" if exhausted else "no")),
                ),
                style,
            )
    blocks.extend(
        render_cue(Cue(text=f"Blocked: {encode_display_text(str(item))}", tone="blocking"), style) for item in blocked
    )
    blocks.extend(_warn_cues(data.get("warnings"), style))
    return "\n".join(p for p in blocks if p)


def render_clean(payload: Any, ctx: RenderContext) -> str:
    """Render ``CLEAN`` preserving full copyable task and obligation IDs."""
    data, style = _as_map(payload), _style(ctx)
    dry_run = data.get("dry_run") is True
    cov_state = data.get("coverage_state")
    candidates = list(data["candidates"]) if _is_seq(data.get("candidates")) else []
    removed = list(data.get("removed_task_ids") or data.get("removed") or ())
    pending = list(data.get("pending_task_ids") or ())
    skipped = data["skipped"] if isinstance(data.get("skipped"), Mapping) else {}
    blockers = sorted({str(t) for t in (data.get("blocked_task_ids") or ())} | {str(t) for t in skipped})
    obs = data["prepared_obligations"] if _is_seq(data.get("prepared_obligations")) else ()
    waiting_obs = list(data.get("waiting_obligations") or ())
    blocked_obs = list(data.get("blocked_obligations") or ())
    completed_obs = list(data.get("completed_obligations") or ())
    unverified = cov_state is not None and str(cov_state) != "verified"
    if dry_run:
        hero_state = "blocked" if unverified or blockers else "starting"
        hero_title = "Cleanup dry run"
    elif unverified:
        hero_state = "blocked"
        hero_title = "Cleanup incomplete"
    elif blockers or blocked_obs:
        hero_state = "blocked"
        hero_title = "Cleanup"
    elif waiting_obs or pending:
        hero_state = "waiting"
        hero_title = "Cleanup"
    elif "prepared_obligations" in data and obs and data.get("obligations_drained") is False:
        hero_state = "running"
        hero_title = "Cleanup"
    else:
        hero_state = "completed"
        hero_title = "Cleanup"

    blocks = [
        render_hero(
            Hero(
                state=hero_state,
                title=hero_title,
                scalar=_scalar(data.get("shared_root")),
            ),
            style,
        )
    ]
    if unverified:
        blocks.append(
            render_cue(
                Cue(
                    text=f"Coverage {encode_display_text(str(cov_state))}; no metadata deleted.",
                    tone="blocking",
                ),
                style,
            )
        )
    if "prepared_obligations" in data and not dry_run:
        summary_rows: list[tuple[str, Any]] = [
            ("Shared root", _scalar(data.get("shared_root"))),
            ("Prepared obligations", len(obs)),
            ("Obligation steps", data.get("obligation_steps")),
            ("Obligations drained", data.get("obligations_drained")),
        ]
        if waiting_obs or blocked_obs or completed_obs:
            summary_rows.extend(
                (
                    ("Completed", len(completed_obs)),
                    ("Waiting", len(waiting_obs)),
                    ("Blocked", len(blocked_obs)),
                )
            )
        _kv(blocks, "Summary", tuple(summary_rows), style)
        blocks.extend(rail_indent(f"obligation  {encode_display_text(str(oid))}", style) for oid in obs)
        return "\n".join(p for p in blocks if p)
    if dry_run:
        if unverified:
            eligible = []
        elif _is_seq(data.get("eligible_task_ids")):
            eligible = [str(t) for t in data["eligible_task_ids"]]
        else:
            eligible = [str(t) for t in candidates if str(t) not in blockers]
        blocks.append(rail_indent(f"{len(eligible)} eligible, {len(blockers)} blocked. No metadata deleted.", style))
        blocks.extend(rail_indent(f"eligible  {encode_display_text(t)}", style) for t in eligible)
    else:
        blocks.append(
            render_context_line(
                ContextLine(items=(f"Removed {len(removed)}", f"Pending {len(pending)}", f"Blocked {len(blockers)}")),
                style,
            )
        )
        blocks.extend(rail_indent(f"removed   {encode_display_text(str(t))}", style) for t in removed)
        blocks.extend(rail_indent(f"pending   {encode_display_text(str(t))}", style) for t in pending)
    for task_id in blockers:
        blocks.append(rail_indent(f"blocked   {encode_display_text(task_id)}", style))
        if _is_seq(skipped.get(task_id)):
            blocks.extend(rail_indent(f"  {_reason_text(r)}", style) for r in skipped[task_id])
    return "\n".join(p for p in blocks if p)


def render_operation(payload: Any, ctx: RenderContext) -> str:
    """Render ``OPERATION`` with full copyable Operation ID and structured details."""
    data, style = _as_map(payload), _style(ctx)
    op_id = _scalar(data.get("operation_id")) or style.dash
    status = _scalar(data.get("status") or data.get("state") or data.get("outcome")) or style.dash
    blocks = [
        render_hero(Hero(state=status if status != style.dash else "unknown", title=f"Operation {op_id}"), style),
        *_cov_cues(data, style, ctx.details),
    ]
    _kv(
        blocks,
        "Operation",
        (
            ("Operation ID", op_id),
            ("Kind", _scalar(data.get("kind"))),
            ("Status", status),
            ("Phase", _scalar(data.get("phase"))),
            ("Reference", _scalar(data.get("reference"))),
            ("Target", _scalar(data.get("target"))),
            ("Created at", _scalar(data.get("created_at"))),
            ("Updated at", _scalar(data.get("updated_at"))),
            ("Completed at", _scalar(data.get("completed_at"))),
            ("Error", _reason_text(data["error"], empty=style.dash) if data.get("error") is not None else None),
            ("Reason", _reason_text(data["reason"], empty=style.dash) if data.get("reason") is not None else None),
        ),
        style,
    )
    if isinstance(data.get("detail"), Mapping) and data["detail"]:
        _kv(blocks, "Detail", tuple((str(k), style.placeholder(v)) for k, v in data["detail"].items()), style)
    blocks.extend(_warn_cues(data.get("warnings"), style))
    return "\n".join(p for p in blocks if p)


def render_ready_inspect(payload: Any, ctx: RenderContext) -> str:
    """Render ``READY_INSPECT`` with coverage status, dirty scopes, and owner table."""
    data, style = _as_map(payload), _style(ctx)
    shared_root = _scalar(data.get("shared_root")) or style.dash
    cov_state, _, _ = _cov_state(data)
    owners = data["owners"] if _is_seq(data.get("owners")) else ()
    dirty = data.get("dirty_scopes")
    has_dirty = _is_seq(dirty) and len(dirty) > 0
    any_unhealthy = any(
        _as_map(o).get("healthy") is False or (_scalar(_as_map(o).get("coverage_state")) not in (None, "verified"))
        for o in owners
    )
    if cov_state == "unverified":
        ready_state = "unverified"
    elif (
        data.get("catalog_present", data.get("healthy")) is True
        and not has_dirty
        and not any_unhealthy
        and cov_state in (None, "verified")
    ):
        ready_state = "ready"
    else:
        ready_state = "degraded"
    blocks = [
        render_hero(Hero(state=ready_state, title=f"Ready index {shared_root}"), style),
        *_cov_cues(data, style, ctx.details),
    ]
    _kv(
        blocks,
        "Ready Index",
        (
            ("Shared root", shared_root),
            ("Catalog present", data.get("catalog_present")),
            ("Owner count", data.get("owner_count")),
            (
                "Dirty scopes",
                (", ".join(str(s) for s in dirty) if has_dirty else "none") if "dirty_scopes" in data else None,
            ),
            ("Reason", _reason_text(data["reason"]) if data.get("reason") is not None else None),
        ),
        style,
    )
    if owners:
        rows = []
        for raw_o in owners:
            o = _as_map(raw_o)
            owner_key = _scalar(o.get("scope_key") or o.get("owner_key") or o.get("owner")) or style.dash
            lane = _scalar(o.get("lane")) or style.dash
            buckets = o.get("bucket_count") if o.get("bucket_count") is not None else style.dash
            entries = o.get("entry_count") if o.get("entry_count") is not None else style.dash
            cov_s = _scalar(o.get("coverage_state"))
            if o.get("healthy") is False:
                state_s = f"unhealthy ({cov_s})" if cov_s and cov_s != "verified" else "unhealthy"
            elif o.get("healthy") is True:
                state_s = cov_s if cov_s and cov_s != "verified" else "healthy"
            else:
                state_s = _scalar(o.get("state") or o.get("status") or cov_s) or style.dash
            rows.append((owner_key, lane, buckets, entries, state_s))
        blocks.append(
            render_table(
                Table(
                    columns=(
                        TableColumn("Owner", copyable_id=True),
                        TableColumn("Lane"),
                        TableColumn("Buckets", align="right"),
                        TableColumn("Entries", align="right"),
                        TableColumn("State"),
                    ),
                    rows=tuple(rows),
                    prune_empty=True,
                ),
                style,
            )
        )
    blocks.extend(_warn_cues(data.get("warnings"), style))
    return "\n".join(p for p in blocks if p)


def render_project_binding(payload: Any, ctx: RenderContext) -> str:
    """Render ``PROJECT_BINDING`` comparing local registry and shared registration."""
    data, style = _as_map(payload), _style(ctx)
    consistent = data.get("consistent")
    conv = _as_map(data["convergence"]) if isinstance(data.get("convergence"), Mapping) else {}
    if consistent is True or conv.get("write_eligible") is True:
        hero_state, label = "ready", "consistent"
    elif consistent is False:
        hero_state, label = "blocked", "inconsistent"
    else:
        hero_state, label = "unknown", _scalar(conv.get("status")) or "unknown"
    blocks = [
        render_hero(
            Hero(
                state=hero_state,
                title=f"Binding {_scalar(data.get('shared_root') or data.get('project_root')) or style.dash}",
                scalar=label,
            ),
            style,
        ),
        *_cov_cues(data, style, ctx.details),
    ]
    _kv(
        blocks,
        "Binding",
        (
            ("Runtime root", _scalar(data.get("runtime_root") or data.get("machine_runtime_root"))),
            ("Project ID", _scalar(data.get("project_id"))),
            ("Shared root", _scalar(data.get("shared_root"))),
            ("Canonical root", _scalar(data.get("canonical_shared_root"))),
            ("Binding gen", _scalar(data.get("binding_gen"))),
            ("Enabled", data.get("enabled")),
            ("Consistent", consistent),
            ("Reason", _reason_text(data["reason"]) if data.get("reason") is not None else None),
        ),
        style,
    )
    for key, title in (
        ("local_state", "Local State"),
        ("local_registry", "Local State"),
        ("shared_state", "Shared State"),
        ("shared_registration", "Shared State"),
    ):
        if isinstance(data.get(key), Mapping) and data[key]:
            _kv(blocks, title, tuple((str(k), style.placeholder(v)) for k, v in data[key].items()), style)
    blocks.extend(_warn_cues(data.get("warnings"), style))
    return "\n".join(p for p in blocks if p)


def render_task_attempts(payload: Any, ctx: RenderContext) -> str:
    """Render ``TASK_ATTEMPTS`` preserving full copyable Task and Attempt IDs."""
    data, style = _as_map(payload), _style(ctx)
    task_id = _scalar(data.get("task_id")) or style.dash
    raw = data["attempts"] if _is_seq(data.get("attempts")) else (data["items"] if _is_seq(data.get("items")) else ())
    items = [_as_map(x) for x in raw]
    cov_state, cov_reason, _ = _cov_state(data)
    verified_obs = cov_state in (None, "verified")
    env_reason = data.get("reason")
    total = data.get("total_count", data.get("total_observed", len(items)))
    if verified_obs:
        if not items and env_reason is not None:
            hero_state = "stopped"
            hero_scalar = style.dash
            empty_msg = f"Attempts unavailable for task {task_id}: {_reason_text(env_reason, empty=style.dash)}."
        else:
            hero_state = "ready" if items else "stopped"
            hero_scalar = f"{total} total" if total is not None else f"{len(items)} shown"
            empty_msg = f"No attempts recorded for task {task_id}."
    else:
        hero_state = "unverified" if cov_state == "unverified" else "degraded"
        hero_scalar = f"{style.dash} ({cov_state})" if not items else f"{len(items)} observed ({cov_state})"
        eff_reason = (
            cov_reason
            if cov_reason and cov_reason != _EM_DASH
            else (_reason_text(env_reason, empty=style.dash) if env_reason is not None else "")
        )
        reason_suffix = f": {eff_reason}" if eff_reason and eff_reason not in (_EM_DASH, style.dash) else ""
        empty_msg = f"Attempts unavailable for task {task_id} ({cov_state}{reason_suffix})."
    rows = tuple(
        (
            f"#{it.get('attempt_number', style.dash)}",
            _scalar(it.get("attempt_id")) or style.dash,
            _scalar(it.get("phase")) or style.dash,
            _scalar(it.get("machine_name")) or style.dash,
            _attempt_res(it, empty=style.dash),
            it.get("exit_code") if it.get("exit_code") is not None else style.dash,
            _reason_text(it["reason"], empty=style.dash) if it.get("reason") is not None else style.dash,
        )
        for it in items
    )
    blocks = [
        render_hero(Hero(state=hero_state, title=f"Attempts for {task_id}", scalar=hero_scalar), style),
        *_cov_cues(data, style, ctx.details),
        render_table(
            Table(
                columns=(
                    TableColumn("#"),
                    TableColumn("Attempt ID", copyable_id=True),
                    TableColumn("Phase"),
                    TableColumn("Machine"),
                    TableColumn("Resources"),
                    TableColumn("Exit", align="right"),
                    TableColumn("Reason", max_width=32),
                ),
                rows=rows,
                empty_message=empty_msg,
                prune_empty=True,
            ),
            style,
        ),
        *_warn_cues(data.get("warnings"), style),
    ]
    next_cursor = _scalar(data.get("next_cursor"))
    if data.get("has_more") or next_cursor:
        cue_text = f"More attempts available (use --cursor {next_cursor})" if next_cursor else "More attempts available"
        blocks.append(render_cue(Cue(text=cue_text, tone="advisory"), style))
    proj_dir = _project_dir(data.get("project_root") or data.get("shared_root"))
    if items and items[0].get("attempt_number") is not None and task_id != style.dash:
        if proj_dir or ctx.project_context_implicit:
            cmd = format_command_hint(
                "admin attempts",
                task_id,
                str(items[0]["attempt_number"]),
                project_path=proj_dir,
                omit_project=ctx.project_context_implicit,
            )
            blocks.extend(render_next_hints((cmd,), style=style, max_hints=1))
    return "\n".join(p for p in blocks if p)


def render_task_attempt_show(payload: Any, ctx: RenderContext) -> str:
    """Render ``TASK_ATTEMPT_SHOW`` with full copyable IDs and Tier-3 execution details."""
    data, style = _as_map(payload), _style(ctx)
    attempt_id, task_id = _scalar(data.get("attempt_id")) or style.dash, _scalar(data.get("task_id")) or style.dash
    phase = _scalar(data.get("phase")) or "unknown"
    blocks = [render_hero(Hero(state=phase, title=f"Attempt {attempt_id}", meta=(f"task {task_id}",)), style)]
    _kv(
        blocks,
        "Attempt",
        (
            ("Task ID", task_id),
            ("Attempt number", data.get("attempt_number")),
            ("Attempt ID", attempt_id),
            ("Phase", phase),
            ("Machine", _scalar(data.get("machine_name"))),
            ("Lane", _scalar(data.get("lane"))),
            ("Resources", _attempt_res(data, empty=style.dash)),
            ("Started at", _scalar(data.get("started_at") or data.get("running_at"))),
            ("Ended at", _scalar(data.get("ended_at") or data.get("finished_at"))),
            ("Exit code", data.get("exit_code")),
            ("Reason", _reason_text(data["reason"], empty=style.dash) if data.get("reason") is not None else None),
        ),
        style,
    )
    _kv(
        blocks,
        "Execution & Fencing",
        (
            ("Fencing token", data.get("fencing_token", data.get("current_fencing_token"))),
            ("Launch ID", _scalar(data.get("launch_id"))),
            ("Log path", _scalar(data.get("log_path"))),
            (
                "GPU IDs",
                ",".join(str(g) for g in data["gpu_ids"]) if _is_seq(data.get("gpu_ids")) and data["gpu_ids"] else None,
            ),
            ("CPU slots", data.get("cpu_slots")),
        ),
        style,
    )
    if data.get("progress") is not None:
        pmap = _as_map(data["progress"])
        _kv(
            blocks,
            "Progress",
            (
                ("Status", _scalar(pmap.get("status"))),
                ("Source", _scalar(pmap.get("source"))),
                ("Reported at", _scalar(pmap.get("reported_at"))),
                ("ETA seconds", pmap.get("eta_seconds")),
                (
                    "Overall",
                    _map_brief(pmap["overall"], empty=style.dash) if isinstance(pmap.get("overall"), Mapping) else None,
                ),
                (
                    "Metrics",
                    _map_brief(pmap["metrics"], empty=style.dash) if isinstance(pmap.get("metrics"), Mapping) else None,
                ),
            ),
            style,
        )
    if isinstance(data.get("evidence"), Mapping) and data["evidence"]:
        _kv(blocks, "Evidence", tuple((str(k), style.placeholder(v)) for k, v in data["evidence"].items()), style)
    return "\n".join(p for p in blocks if p)


def render_task_log_read(payload: Any, ctx: RenderContext) -> str:
    """Render ``TASK_LOG_READ`` preserving full copyable IDs and honest EOF/coverage info."""
    data, style = _as_map(payload), _style(ctx)
    blocks = _cov_cues(data, style, ctx.details)
    total = data.get("total_bytes", data.get("file_size"))
    _kv(
        blocks,
        "Log Slice",
        (
            ("Task ID", _scalar(data.get("task_id")) or style.dash),
            ("Attempt ID", _scalar(data.get("attempt_id")) or style.dash),
            ("Log path", _scalar(data.get("log_path"))),
            ("Offset", data.get("offset", 0)),
            ("Bytes read", data.get("bytes_read", 0)),
            ("Total bytes", total if total is not None else style.dash),
            ("EOF", data.get("eof")),
        ),
        style,
    )
    content = data.get("content")
    blocks.append(
        content.rstrip("\n")
        if isinstance(content, str) and content
        else style.dim("No log bytes returned for this range.")
    )
    blocks.extend(_warn_cues(data.get("warnings"), style))
    return "\n\n".join(p for p in blocks if p)


def _render_upgrade_view(title: str, payload: Any, ctx: RenderContext) -> str:
    data, style = _as_map(payload), _style(ctx)
    schema_format, active, reason = data.get("schema_format"), data.get("active_upgrade"), data.get("reason")
    cov_state, _, _ = _cov_state(data)
    status = _scalar(data.get("status") or data.get("aggregate_state"))
    legacy = (
        schema_format in {5, 6}
        or data.get("legacy_format") in {5, 6}
        or getattr(reason, "code", None) in {"unsupported_project_format", "schema_version_mismatch"}
    )
    verified_format7 = schema_format == 7 and status in (None, "no_active_upgrade") and cov_state in (None, "verified")
    if legacy:
        hero_state, scalar = (
            "blocked",
            (f"legacy format {schema_format}" if schema_format in {5, 6} else "legacy format"),
        )
    elif verified_format7:
        hero_state, scalar = "ready", "Format-7 (no active upgrade)"
    elif cov_state == "unverified":
        hero_state, scalar = "unverified", status or "unverified"
    else:
        hero_state, scalar = "degraded", status or "unverified"
    cov_data = data
    raw_cov = data.get("coverage")
    if raw_cov is not None:
        cmap = dict(_as_map(raw_cov))
        cov_reason = cmap.get("reason")
        if cov_reason is not None and _is_stale_converter_text(_reason_text(cov_reason)):
            cmap["reason"] = None
            cov_data = {**data, "coverage": cmap}
    blocks = [
        render_hero(Hero(state=hero_state, title=title, scalar=scalar), style),
        *_cov_cues(cov_data, style, ctx.details),
    ]
    msg = _scalar(data.get("message"))
    if msg and _is_stale_converter_text(msg):
        msg = (
            f"Legacy Format-{schema_format} project is unsupported; no in-place upgrade is available."
            if schema_format in {5, 6}
            else "Legacy project format is unsupported; no in-place upgrade is available."
        )
    guidance = _scalar(data.get("guidance"))
    if not guidance or _is_stale_converter_text(guidance):
        guidance = _FORMAT7_GUIDANCE
    fallback_msg = (
        "No in-place upgrade is active; core runtime supports Format-7 only."
        if verified_format7
        else "Project schema format could not be verified."
    )
    blocks.append(rail_indent(encode_display_text(msg) if msg else fallback_msg, style))
    blocks.append(render_cue(Cue(text=guidance, tone="blocking" if legacy else "info"), style))
    err_text = _reason_text(data["error"]) if data.get("error") is not None else None
    if err_text and _is_stale_converter_text(err_text):
        err_text = None
    reason_text = _reason_text(reason) if reason is not None else None
    if reason_text and _is_stale_converter_text(reason_text):
        reason_text = None
    _kv(
        blocks,
        "Upgrade Details",
        (
            ("Shared root", _scalar(data.get("shared_root"))),
            ("Schema format", style.dash if schema_format is None else schema_format),
            ("Active upgrade", bool(active) if active is not None else False),
            ("Action", _scalar(data.get("action"))),
            ("Code", _scalar(data.get("code"))),
            ("Status", status),
            ("Changed", data.get("changed")),
            ("Repair ID", _scalar(data.get("repair_id"))),
            ("Target", _scalar(data.get("target"))),
            ("Error", err_text),
            ("Reason", reason_text),
        ),
        style,
    )
    raw_warnings = data.get("warnings")
    warnings = (
        [w for w in raw_warnings if not _is_stale_converter_text(str(w))] if _is_seq(raw_warnings) else raw_warnings
    )
    blocks.extend(_warn_cues(warnings, style))
    return "\n".join(p for p in blocks if p)


def render_upgrade_registry_status(payload: Any, ctx: RenderContext) -> str:
    """Render static Format-7 ``UPGRADE_REGISTRY_STATUS`` with legacy offline guidance."""
    return _render_upgrade_view("Upgrade status", payload, ctx)


def render_upgrade_advance(payload: Any, ctx: RenderContext) -> str:
    """Render static Format-7 ``UPGRADE_ADVANCE``."""
    return _render_upgrade_view("Upgrade advance", payload, ctx)


def render_upgrade_project(payload: Any, ctx: RenderContext) -> str:
    """Render static Format-7 ``UPGRADE_PROJECT``."""
    return _render_upgrade_view("Upgrade project", payload, ctx)


def render_upgrade_repair(payload: Any, ctx: RenderContext) -> str:
    """Render static Format-7 ``UPGRADE_REPAIR``."""
    return _render_upgrade_view("Upgrade repair", payload, ctx)


RENDERERS: Final[Mapping[OutputKind, Renderer]] = MappingProxyType(
    {
        OutputKind.MOUNT_QUALIFICATION: render_mount_qualification,
        OutputKind.DOCTOR_VERIFY: render_doctor_verify,
        OutputKind.DOCTOR_REPAIR: render_doctor_repair,
        OutputKind.CLEAN: render_clean,
        OutputKind.OPERATION: render_operation,
        OutputKind.READY_INSPECT: render_ready_inspect,
        OutputKind.PROJECT_BINDING: render_project_binding,
        OutputKind.TASK_ATTEMPTS: render_task_attempts,
        OutputKind.TASK_ATTEMPT_SHOW: render_task_attempt_show,
        OutputKind.TASK_LOG_READ: render_task_log_read,
        OutputKind.UPGRADE_REGISTRY_STATUS: render_upgrade_registry_status,
        OutputKind.UPGRADE_ADVANCE: render_upgrade_advance,
        OutputKind.UPGRADE_PROJECT: render_upgrade_project,
        OutputKind.UPGRADE_REPAIR: render_upgrade_repair,
    }
)

__all__ = (
    "RENDERERS",
    "render_clean",
    "render_doctor_repair",
    "render_doctor_verify",
    "render_mount_qualification",
    "render_operation",
    "render_project_binding",
    "render_ready_inspect",
    "render_task_attempt_show",
    "render_task_attempts",
    "render_task_log_read",
    "render_upgrade_advance",
    "render_upgrade_project",
    "render_upgrade_registry_status",
    "render_upgrade_repair",
)
