"""Lifecycle and setup human output renderers for ``qexp`` CLI (§6.2–§6.4).

Covers 8 ``OutputKind`` contracts: ``MACHINE_INIT``, ``PROJECT_OPERATION``,
``PROJECT_REGISTER``, ``PROJECT_LIST``, ``CONTEXT``, ``CONFIG``, ``PROJECT_UP``,
and ``PROJECT_DOWN``.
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
    display_width,
    encode_display_text,
    format_display_path,
    format_display_paths,
    format_placeholder,
    list_anchor,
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
_MASKED: Final[str] = "***"
_SAFE_TOKEN_KEYS: Final[frozenset[str]] = frozenset({"fencing_token", "current_fencing_token", "token_history"})
_ENV_SUFFIXES: Final[tuple[str, ...]] = ("_env", "_configured", "_set", "_present", "_redacted", "_enabled")
_SECRET_NEEDLES: Final[tuple[str, ...]] = (
    "secret",
    "password",
    "passwd",
    "api_key",
    "private_key",
    "webhook",
    "token",
    "authorization",
    "auth_header",
    "bearer",
)
_URL_SECRET_MARKERS: Final[tuple[str, ...]] = ("/hook/", "/webhook", "bot/v2/hook", "token=", "secret=", "sig=")
_ACRONYMS: Final[Mapping[str, str]] = MappingProxyType(
    {"gpu": "GPU", "cpu": "CPU", "id": "ID", "ids": "IDs", "ttl": "TTL", "url": "URL"}
)
_STATUS_LABELS: Final[Mapping[str, str]] = MappingProxyType(
    {"inventory_only": "saved only", "conflicting": "conflict", "name_mismatch": "name mismatch"}
)
_UP_HERO: Final[Mapping[str, str]] = MappingProxyType(
    {"ready": "ready", "planned": "starting", "partial": "degraded", "timeout": "degraded", "failed": "failed"}
)
_DOWN_HERO: Final[Mapping[str, str]] = MappingProxyType(
    {
        "stopped": "stopped",
        "disabled": "disabled",
        "drained": "ready",
        "draining": "draining",
        "partial": "draining",
        "timeout": "draining",
        "timed_out": "draining",
        "failed": "blocked",
        "unavailable": "blocked",
    }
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


def _project_dir(value: object) -> str:
    raw = _scalar(value)
    return (raw.rstrip("/").removesuffix("/.qexp") or "/") if raw else ""


def _display_path(path: str, style: StyleContext, ctx: RenderContext, offset: int = 34) -> str:
    return format_display_path(path, max_width=max(28, style.width - offset), style=style, allow_elide=not ctx.details)


def _reason_text(value: object, *, empty: str = _EM_DASH) -> str:
    if value is None or value == "":
        return empty
    if hasattr(value, "namespace") and hasattr(value, "code"):
        return format_reason_ref(value)
    return encode_display_text(str(value).replace("_", " "))


def _extract_project(data: Mapping[str, Any]) -> tuple[str | None, str | None, str | None]:
    proj = data.get("project")
    pmap = _as_map(proj) if proj is not None and not isinstance(proj, (str, Path)) else {}
    raw_path = (
        pmap.get("project_root")
        or pmap.get("shared_root")
        or data.get("project_root")
        or data.get("shared_root")
        or (proj if isinstance(proj, (str, Path)) else None)
    )
    proj_dir = _project_dir(raw_path) if raw_path else None
    pid = _scalar(pmap.get("project_id") if pmap else data.get("project_id"))
    machine = _scalar(pmap.get("machine_name") if pmap else (data.get("machine_name") or data.get("agent_name")))
    return proj_dir, pid, machine


def _hint_lines(
    kind: OutputKind,
    state: Mapping[str, Any],
    ctx: RenderContext,
    style: StyleContext,
    project_path: str | None = None,
    explicit_next: str | None = None,
) -> list[str]:
    if explicit_next:
        return render_next_hints((explicit_next,), style=style, max_hints=1)
    omit = bool(ctx.project_context_implicit and project_path)
    hints = build_next_hints(
        kind, state, current_command=ctx.current_command, project_path=project_path, omit_project=omit
    )
    return render_next_hints(hints, style=style, max_hints=2)


def _shared_root_str(*sources: Mapping[str, Any]) -> str | None:
    for src in sources:
        if not src:
            continue
        proj = src.get("project")
        if proj is not None and not isinstance(proj, (str, Path)):
            sr = _scalar(_as_map(proj).get("shared_root"))
            if sr:
                return sr
        sr = _scalar(src.get("shared_root"))
        if sr:
            return sr
    return None


def _dedup_warnings(*sources: object) -> tuple[Any, ...]:
    seen: dict[str, Any] = {}
    for src in sources:
        if not _is_seq(src):
            continue
        for item in src:
            if item:
                key = str(item)
                seen.setdefault(key, item)
    return tuple(seen.values())


def _is_claim_supersede_eligible(claim: Mapping[str, Any]) -> bool:
    tid = claim.get("task_id")
    aid = claim.get("attempt_id")
    return (
        claim.get("supersede_eligible") is True
        and isinstance(tid, str)
        and bool(tid.strip())
        and isinstance(aid, str)
        and bool(aid.strip())
    )


def _adoption_cues(data: Mapping[str, Any], style: StyleContext) -> list[str]:
    cues: list[str] = []
    nested = data.get("adoption")
    adoption = _as_map(nested) if nested is not None else {}
    claims = adoption.get("active_claims") if "active_claims" in adoption else data.get("adopted_active_claims")
    verified_raw = (
        adoption.get("active_claims_verified")
        if "active_claims_verified" in adoption
        else data.get("adopted_active_claims_verified")
    )
    status_raw = (
        adoption.get("active_claims_status")
        if "active_claims_status" in adoption
        else data.get("adopted_active_claims_status")
    )
    unverified = verified_raw is False or status_raw == "unknown"
    machine = encode_display_text(_scalar(adoption.get("machine_name") or data.get("machine_name")) or "previous")
    if _is_seq(claims) and claims:
        claim_maps = [c for c in claims if isinstance(c, Mapping)]
        ids = [encode_display_text(str(c["task_id"])) for c in claim_maps[:5] if c.get("task_id")]
        more = f" (+{len(claim_maps) - 5} more)" if len(claim_maps) > 5 else ""
        cmd = None
        eligible_claim = next((c for c in claim_maps if _is_claim_supersede_eligible(c)), None)
        if eligible_claim is not None:
            proj_dir, _, _ = _extract_project(data)
            if proj_dir is None and data.get("plan") is not None:
                proj_dir, _, _ = _extract_project(_as_map(data.get("plan")))
            tid_s = eligible_claim["task_id"]
            aid_s = eligible_claim["attempt_id"]
            aid_args: tuple[str, ...] = (
                (f"--supersede-attempt={aid_s}",) if aid_s.startswith("-") else ("--supersede-attempt", aid_s)
            )
            if tid_s.startswith("-"):
                cmd = format_command_hint("cancel", *aid_args, "--", tid_s, project_path=proj_dir)
            else:
                cmd = format_command_hint("cancel", tid_s, *aid_args, project_path=proj_dir)
        detail = f" ({', '.join(ids)}{more})" if ids else ""
        cues.append(
            render_cue(
                Cue(
                    text=f"{len(claims)} active claim(s) held by prior {machine} registration{detail}",
                    command=cmd,
                ),
                style,
            )
        )
    if unverified:
        cues.append(
            render_cue(
                Cue(text=f"Active claims on {machine} could not be fully verified (status: unknown)."),
                style,
            )
        )
    return cues


def _kv(blocks: list[str], title: str, items: Sequence[tuple[str, Any]], style: StyleContext) -> None:
    filtered = tuple((label, value) for label, value in items if value is not None)
    if filtered:
        blocks.append(render_kv_details(Section(title=title, fields=filtered), style))


def _mask(key: str, value: Any) -> Any:
    if value is None or isinstance(value, bool):
        return value
    low = key.strip().lower()
    if low not in _SAFE_TOKEN_KEYS and not low.endswith(_ENV_SUFFIXES) and any(n in low for n in _SECRET_NEEDLES):
        return _MASKED if value != "" else _EM_DASH
    if isinstance(value, str):
        vlow = value.strip().lower()
        is_secret_url = vlow.startswith(("http://", "https://")) and any(m in vlow for m in _URL_SECRET_MARKERS)
        return _MASKED if is_secret_url else value
    if isinstance(value, Mapping):
        return {str(k): _mask(str(k), v) for k, v in value.items()}
    if _is_seq(value):
        return tuple(_mask(key, item) for item in value)
    return value


def _label(key: object) -> str:
    words = [_ACRONYMS.get(w, w) for w in str(key).replace("-", "_").split("_") if w]
    if words and words[0] not in _ACRONYMS.values():
        words[0] = words[0].capitalize()
    return " ".join(words) or str(key)


def _fmt_leaf(value: Any, *, empty: str = _EM_DASH) -> str:
    if isinstance(value, Mapping):
        return (
            "none"
            if not value
            else ", ".join(f"{encode_display_text(str(k))}={_fmt_leaf(v, empty=empty)}" for k, v in value.items())
        )
    if isinstance(value, (tuple, list)):
        return "none" if not value else ", ".join(_fmt_leaf(item, empty=empty) for item in value)
    return format_placeholder(value, empty=empty)


def _config_fields(values: Mapping[str, Any], *, empty: str = _EM_DASH) -> tuple[tuple[str, Any], ...]:
    out: list[tuple[str, Any]] = []
    for raw_key, raw_val in values.items():
        key = str(raw_key)
        masked = _mask(key, raw_val)
        if isinstance(masked, Mapping) and masked:
            out.extend((f"{_label(key)}.{_label(sk)}", _fmt_leaf(sv, empty=empty)) for sk, sv in masked.items())
        else:
            out.append((_label(key), _fmt_leaf(masked, empty=empty)))
    return tuple(out)


def render_machine_init(payload: Any, ctx: RenderContext) -> str:
    """Render ``MACHINE_INIT`` with a stacked LED rail hero and setup hints."""
    data, style = _as_map(payload), _style(ctx)
    name = _scalar(data.get("machine_name") or data.get("agent_name")) or style.dash
    mode = (_scalar(data.get("agent_mode")) or "on_demand").replace("_", " ")
    replaced = data.get("action") == "reinitialized" or bool(data.get("detached")) or bool(data.get("replaced"))
    bindings = data.get("binding_count")
    lifecycle = _scalar(data.get("lifecycle_state")) or "stopped"
    subtitle = (
        "Shared project records preserved."
        if replaced
        else (
            "No project registered yet; agent not started."
            if bindings in (None, 0) and lifecycle != "running"
            else None
        )
    )
    meta = ("reinitialized", f"agent mode {mode}") if replaced else (f"agent mode {mode}",)
    blocks = [render_hero(Hero(state="ready", title=f"Machine {name}", subtitle=subtitle, meta=meta), style)]
    ctx_items = [f"Agent {lifecycle}"]
    if type(bindings) is int:
        ctx_items.append(f"Projects {bindings}")
    archive = data.get("archive_dir") or data.get("archive_path")
    if archive:
        ctx_items.append(f"Archive {encode_display_text(str(archive))}")
    blocks.append(render_context_line(ContextLine(items=tuple(ctx_items)), style))
    if _is_seq(data.get("obligations")):
        blocks.extend(
            render_cue(Cue(text=f"Unresolved obligation: {encode_display_text(str(o))}"), style)
            for o in data["obligations"]
        )
    if ctx.details:
        _kv(
            blocks,
            "Machine Identity",
            (
                ("Runtime root", _scalar(data.get("runtime_root") or data.get("machine_runtime_root"))),
                ("Runtime ID", _scalar(data.get("runtime_id") or data.get("new_runtime_id"))),
                ("Previous runtime ID", _scalar(data.get("old_runtime_id"))),
                ("Registry revision", data.get("registry_revision")),
                ("Detached", data.get("detached")),
            ),
            style,
        )
    blocks.extend(_hint_lines(OutputKind.MACHINE_INIT, {"action": "init"}, ctx, style))
    return "\n".join(p for p in blocks if p)


def render_project_operation(payload: Any, ctx: RenderContext) -> str:
    """Render ``PROJECT_OPERATION`` with a stacked LED rail hero."""
    raw_data, style = _as_map(payload), _style(ctx)
    # Unwrap nested `binding` or `result` envelopes while preserving top-level keys (e.g. `action`).
    data: dict[str, Any] = {}
    for nested_key in ("binding", "result"):
        nested = raw_data.get(nested_key)
        if nested is not None:
            nested_map = _as_map(nested)
            for k, v in nested_map.items():
                if v is not None:
                    data[k] = v
    for k, v in raw_data.items():
        if k not in ("binding", "result") and (
            v is not None
            or k in {"effective_enabled", "inventory_converged", "registry_revision", "inventory_revision"}
        ):
            data[k] = v
    proj_dir, pid, machine = _extract_project(data)
    if machine is None:
        machine = _scalar(data.get("machine_name"))
    raw_action = _scalar(data.get("action"))
    action = (
        raw_action.replace("_", " ").strip()
        if raw_action
        else (
            "enabled"
            if data.get("enabled") is True
            else "disabled"
            if data.get("enabled") is False
            else "drain"
            if "drained_attempts" in data
            else "project operation"
        )
    )
    low_act = action.lower()
    raw_phase = _scalar(data.get("phase"))
    durability_status = _scalar(data.get("durability_status") or data.get("status") or data.get("outcome"))
    is_rebind = low_act == "rebind"
    is_enable_disable = any(k in low_act for k in ("disable", "enable"))
    non_committed_statuses = {"partially_committed", "not_committed", "outcome_unknown"}
    is_non_committed = bool(is_enable_disable and durability_status in non_committed_statuses)
    status = _scalar(data.get("status") or data.get("outcome") or data.get("state"))
    if status is None:
        if is_rebind:
            status = raw_phase or "unknown"
        else:
            status = (
                "enabled"
                if data.get("enabled") is True
                else ("disabled" if data.get("enabled") is False else "completed")
            )
    low_stat = status.lower()
    requested_enabled = data.get("requested_enabled")
    effective_enabled = data.get("effective_enabled")
    if is_rebind:
        eff_phase = (raw_phase or low_stat).lower()
        if eff_phase in {"failed", "error", "blocked", "conflict"}:
            hero_state = "blocked"
        elif eff_phase == "busy":
            hero_state = "degraded"
        elif eff_phase == "confirmed":
            hero_state = "ready"
        else:
            hero_state = "starting"
    elif is_non_committed:
        if (
            durability_status == "not_committed"
            and requested_enabled is not None
            and effective_enabled != requested_enabled
        ):
            hero_state = "blocked"
        else:
            hero_state = "degraded"
    elif low_stat in {"failed", "error", "blocked", "conflict"} or (
        low_act == "retire plan" and data.get("can_retire") is False
    ):
        hero_state = "blocked"
    elif low_stat in {"outcome_unknown", "partially_committed", "partial"}:
        hero_state = "degraded"
    elif low_stat == "drained":
        hero_state = "ready"
    elif low_stat == "draining" or "drain" in low_act:
        hero_state = "draining"
    elif low_stat == "disabled" or "disable" in low_act:
        hero_state = "disabled"
    elif "remove" in low_act or low_stat in {"stopped", "removed"}:
        hero_state = "stopped"
    else:
        hero_state = "ready"
    shown = _display_path(proj_dir, style, ctx) if proj_dir else style.dash
    meta = tuple(m for m in (machine, action if action != status else None) if m)
    blocks = [render_hero(Hero(state=hero_state, title=f"Project {shown}", scalar=status, meta=meta), style)]
    if data.get("reason") is not None:
        blocks.append(rail_indent(f"Reason: {_reason_text(data.get('reason'), empty=style.dash)}", style))
    if is_non_committed:
        dur_items: list[str] = [f"durability_status={encode_display_text(str(durability_status))}"]
        if "effective_enabled" in data:
            eff_str = "unknown" if effective_enabled is None else str(effective_enabled)
            dur_items.append(f"effective_enabled={eff_str}")
        if "inventory_converged" in data and data.get("inventory_converged") is not None:
            dur_items.append(f"inventory_converged={data.get('inventory_converged')}")
        blocks.append(rail_indent("  ".join(dur_items), style))
    if status == "partially_committed":
        blocks.append(
            render_cue(Cue(text="Registry choice is effective; retry the command to finish mirror repair."), style)
        )
    elif status == "outcome_unknown":
        blocks.append(render_cue(Cue(text="Check enrollment status before repeating this request."), style))
    elif is_non_committed and durability_status == "not_committed":
        blocks.append(
            render_cue(Cue(text="Registry change was not committed; previous effective state remains in force."), style)
        )
    if "drained_attempts" in data or "remaining_attempts" in data:
        blocks.append(
            render_context_line(
                ContextLine(
                    items=(
                        f"Drained {style.placeholder(data.get('drained_attempts'))}",
                        f"Remaining {style.placeholder(data.get('remaining_attempts'))}",
                    )
                ),
                style,
            )
        )
    if _is_seq(data.get("stopped_task_ids")) and data["stopped_task_ids"]:
        blocks.append(
            rail_indent(
                f"Stopped tasks: {', '.join(encode_display_text(str(t)) for t in data['stopped_task_ids'])}", style
            )
        )
    if data.get("plan_id"):
        blocks.append(rail_indent(f"Plan ID: {encode_display_text(str(data['plan_id']))}", style))
    if "can_retire" in data:
        blocks.append(rail_indent(f"Eligible to retire: {'yes' if data.get('can_retire') else 'no'}", style))
    if _is_seq(data.get("blockers")) and data["blockers"]:
        blocks.append(
            rail_indent(f"Blockers: {', '.join(encode_display_text(str(b)) for b in data['blockers'])}", style)
        )
    if _is_seq(data.get("active_task_ids")) and data["active_task_ids"]:
        blocks.append(
            rail_indent(
                f"Active tasks: {', '.join(encode_display_text(str(t)) for t in data['active_task_ids'])}", style
            )
        )
    successor_gen = _scalar(
        data.get("successor_generation") or data.get("new_generation") or data.get("binding_generation")
    )
    if is_rebind and not ctx.details:
        rebind_parts: list[str] = []
        if data.get("operation_id"):
            rebind_parts.append(f"Operation ID: {encode_display_text(str(data['operation_id']))}")
        if raw_phase:
            rebind_parts.append(f"Phase: {encode_display_text(raw_phase)}")
        if data.get("successor_generation"):
            rebind_parts.append(f"Successor generation: {encode_display_text(str(data['successor_generation']))}")
        if rebind_parts:
            blocks.append(rail_indent("  ".join(rebind_parts), style))
    elif data.get("operation_id") and not ctx.details:
        blocks.append(rail_indent(f"Operation ID: {encode_display_text(str(data['operation_id']))}", style))
    expected_token = data.get("expected_digest") or data.get("expected")
    if expected_token:
        blocks.append(rail_indent(f"Expected token: {encode_display_text(str(expected_token))}", style))
    blocks.extend(_adoption_cues(data, style))
    blocks.extend(render_cue(Cue(text=_reason_text(item)), style) for item in _dedup_warnings(data.get("warnings")))
    if ctx.details:
        _kv(
            blocks,
            "Project Operation",
            (
                ("Project ID", pid),
                ("Shared root", _shared_root_str(data) or proj_dir),
                ("Machine", machine),
                ("Enabled", effective_enabled if is_non_committed else data.get("enabled")),
                ("Requested enabled", requested_enabled),
                ("Effective enabled", effective_enabled),
                ("Durability status", durability_status),
                ("Binding generation", successor_gen),
                ("Successor generation", _scalar(data.get("successor_generation"))),
                ("Registry revision", data.get("registry_revision")),
                ("Inventory revision", data.get("inventory_revision")),
                ("Inventory converged", data.get("inventory_converged")),
                ("Operation ID", _scalar(data.get("operation_id"))),
                ("Plan ID", _scalar(data.get("plan_id"))),
                ("Can retire", data.get("can_retire")),
                ("Lease expires at", _scalar(data.get("lease_expires_at"))),
                ("Clock observation ID", _scalar(data.get("clock_observation_id"))),
                ("Inventory digest", _scalar(data.get("inventory_digest"))),
                ("Expected digest", _scalar(data.get("expected_digest") or data.get("expected"))),
                ("Phase", raw_phase),
                ("Source", _scalar(data.get("source"))),
            ),
            style,
        )
    hint_act = "rebind" if is_rebind else next((k for k in ("init", "disable", "enable") if k in low_act), low_act)
    hint_state: dict[str, Any] = {"action": hint_act}
    if is_enable_disable and durability_status:
        hint_state["durability_status"] = durability_status
        hint_state["requested_enabled"] = requested_enabled
        hint_state["effective_enabled"] = effective_enabled
    if is_rebind:
        hint_state["phase"] = raw_phase or status
        hint_state["rebind_step"] = _scalar(data.get("rebind_step"))
        hint_state["operation_id"] = _scalar(data.get("operation_id"))
        hint_state["successor_generation"] = _scalar(data.get("successor_generation") or data.get("new_generation"))
        hint_state["expected_digest"] = _scalar(data.get("expected_digest") or data.get("expected"))
        hint_state["runtime_root"] = _scalar(data.get("runtime_root") or data.get("machine_runtime_root"))
        hint_state["project_target"] = proj_dir or ctx.project_path or pid
    blocks.extend(
        _hint_lines(
            OutputKind.PROJECT_OPERATION,
            hint_state,
            ctx,
            style,
            project_path=proj_dir or ctx.project_path,
        )
    )
    return "\n".join(p for p in blocks if p)


def _reg_status(item: Mapping[str, Any]) -> str:
    raw = _scalar(item.get("status"))
    if raw:
        return _STATUS_LABELS.get(raw, raw)
    return "enabled" if item.get("enabled") is True else ("disabled" if item.get("enabled") is False else "registered")


def render_project_register(payload: Any, ctx: RenderContext) -> str:
    """Render ``PROJECT_REGISTER`` for single binding or multi-project results."""
    data, style = _as_map(payload), _style(ctx)
    raw = data.get("projects")
    raw_failures = data.get("failures")
    if not _is_seq(raw_failures):
        raw_failures = data.get("failed") if _is_seq(data.get("failed")) else data.get("errors")
    failure_items = [
        {
            "project_id": f.get("project_id"),
            "shared_root": f.get("shared_root"),
            "machine_name": f.get("machine_name"),
            "status": "failed",
            "reason": f.get("error") or f.get("reason") or f.get("code") or "registration_failed",
        }
        for f in (_as_map(x) for x in (raw_failures if _is_seq(raw_failures) else ()))
    ]
    items = ([_as_map(x) for x in raw] if _is_seq(raw) else [data]) + failure_items
    if not items:
        failed_count = data.get("failed_count")
        if type(failed_count) is int and failed_count > 0:
            return style.bold(f"Project enrollment: 0 registered, {failed_count} failed")
        return style.dim("No project entries.")
    if len(items) == 1:
        item = items[0]
        proj_dir, pid, machine = _extract_project(item)
        status = _reg_status(item)
        hero_state = (
            "blocked"
            if status in {"conflict", "name mismatch", "failed"}
            else ("disabled" if status == "disabled" else "enabled")
        )
        shown = _display_path(proj_dir, style, ctx) if proj_dir else style.dash
        blocks = [
            render_hero(
                Hero(state=hero_state, title=f"Project {shown}", scalar=status, meta=(machine,) if machine else ()),
                style,
            )
        ]
        if item.get("reason") is not None:
            blocks.append(rail_indent(f"Reason: {_reason_text(item.get('reason'), empty=style.dash)}", style))
        blocks.extend(_adoption_cues(item, style))
        blocks.extend(render_cue(Cue(text=_reason_text(w)), style) for w in _dedup_warnings(item.get("warnings")))
        if ctx.details:
            _kv(
                blocks,
                "Registration Details",
                (
                    ("Project ID", pid),
                    ("Shared root", _scalar(item.get("shared_root")) or proj_dir),
                    ("Machine", machine),
                    ("Enabled", item.get("enabled")),
                    ("Binding generation", _scalar(item.get("binding_generation"))),
                    ("Runtime ID", _scalar(item.get("runtime_id"))),
                    ("Registry revision", data.get("revision", item.get("registry_revision"))),
                ),
                style,
            )
        blocks.extend(_hint_lines(OutputKind.PROJECT_REGISTER, {"state": status}, ctx, style, project_path=proj_dir))
        return "\n".join(p for p in blocks if p)

    raw_dirs = [_extract_project(it)[0] or style.dash for it in items]
    shown_dirs = format_display_paths(
        raw_dirs, max_width=max(24, style.width - 42), style=style, allow_elide=not ctx.details
    )
    ok = sum(1 for it in items if _reg_status(it) in {"registered", "enabled", "disabled"})
    rows = tuple(
        (d, _extract_project(it)[2] or style.dash, _reg_status(it), _reason_text(it.get("reason"), empty=style.dash))
        for it, d in zip(items, shown_dirs, strict=True)
    )
    blocks = [
        style.bold(f"Project enrollment: {ok} registered, {len(items) - ok} failed"),
        render_table(
            Table(
                columns=(
                    TableColumn("Project", copyable_id=True),
                    TableColumn("Machine"),
                    TableColumn("Status"),
                    TableColumn("Reason", max_width=36),
                ),
                rows=rows,
                prune_empty=True,
            ),
            style,
        ),
    ]
    for it in items:
        blocks.extend(_adoption_cues(it, style))
    blocks.extend(_hint_lines(OutputKind.PROJECT_LIST, {"empty": False}, ctx, style))
    return "\n".join(p for p in blocks if p)


def _list_entry(
    item: Mapping[str, Any], saved_root: str, *, empty: str = _EM_DASH
) -> tuple[Mapping[str, Any], str, str, str, bool, list[str]]:
    proj_dir, _, machine = _extract_project(item)
    raw_status, bstate = _scalar(item.get("status")), _scalar(item.get("binding_state"))
    eff = item.get("effective_enabled") if "effective_enabled" in item else item.get("enabled")
    if bstate in {"draining", "retired", "superseded", "unavailable"}:
        label = bstate
    elif raw_status in _STATUS_LABELS:
        label = _STATUS_LABELS[raw_status]
    else:
        label = "enabled" if eff is True else ("disabled" if eff is False else empty)
    active = eff is True and label not in {"conflict", "name mismatch", "retired", "superseded", "unavailable"}
    notes: list[str] = []
    if item.get("is_default") is True or (saved_root and proj_dir and os.path.normpath(proj_dir) == saved_root):
        notes.append("default context")
    if bstate == "draining" and type(item.get("drain_blocker_count")) is int:
        cnt = item["drain_blocker_count"]
        notes.append(f"{cnt} pending {'item' if cnt == 1 else 'items'}")
    if item.get("mount_available") is False:
        notes.append("mount unavailable")
        active = False
    if item.get("inventory_converged") is False:
        eff_text = "enabled" if eff is True else ("disabled" if eff is False else "unregistered")
        inv_val = item.get("inventory_enabled")
        inv_text = "enabled" if inv_val is True else ("disabled" if inv_val is False else "missing")
        notes.append(f"effective: {eff_text}, inventory: {inv_text}")
    if raw_status == "name_mismatch" or isinstance(item.get("name_mismatch"), Mapping):
        notes.append("name mismatch")
        active = False
    return item, proj_dir or empty, machine or empty, label, active, notes


def render_project_list(payload: Any, ctx: RenderContext) -> str:
    """Render ``PROJECT_LIST`` with ``list_anchor`` glyphs and collision-safe paths."""
    data = {"projects": payload} if _is_seq(payload) else _as_map(payload)
    style = _style(ctx)
    raw = data.get("projects")
    items = [_as_map(x) for x in raw] if _is_seq(raw) else []
    if not items:
        return "\n".join(
            [style.dim("No enrolled projects."), *_hint_lines(OutputKind.PROJECT_LIST, {"empty": True}, ctx, style)]
        )
    saved_root = os.path.normpath(_project_dir(data["saved_project_root"])) if data.get("saved_project_root") else ""
    entries = [_list_entry(it, saved_root, empty=style.dash) for it in items]
    first_path = next((e[1] for e in entries if e[1] != style.dash), None)
    if ctx.details:
        reg_rev = data.get("registry_revision") if "registry_revision" in data else data.get("revision")

        def _inv_cell(item: Mapping[str, Any]) -> str:
            conv = item.get("inventory_converged")
            if conv is False:
                inv_val = item.get("inventory_enabled")
                inv_text = "enabled" if inv_val is True else ("disabled" if inv_val is False else "missing")
                return f"{inv_text} (diverged)"
            if conv is True:
                return "synced"
            return style.dash

        rows = tuple(
            (
                e[1],
                _extract_project(e[0])[1] or style.dash,
                e[2],
                e[3],
                style.placeholder(e[0].get("effective_enabled", e[0].get("enabled"))),
                _inv_cell(e[0]),
                style.placeholder(e[0].get("mount_available")),
                _scalar(e[0].get("binding_generation")) or style.dash,
                ", ".join(e[5]) if e[5] else style.dash,
            )
            for e in entries
        )
        blocks = [
            style.bold(f"Enrolled projects ({len(entries)})"),
            render_context_line(
                ContextLine(
                    items=(
                        f"Registry rev {style.placeholder(reg_rev)}",
                        f"Inventory rev {style.placeholder(data.get('inventory_revision'))}",
                    ),
                    indent=False,
                ),
                style,
            ),
            render_table(
                Table(
                    columns=(
                        TableColumn("Project", copyable_id=True),
                        TableColumn("Project ID", copyable_id=True),
                        TableColumn("Machine"),
                        TableColumn("Status"),
                        TableColumn("Enabled"),
                        TableColumn("Inventory"),
                        TableColumn("Mount"),
                        TableColumn("Binding gen"),
                        TableColumn("Notes"),
                    ),
                    rows=rows,
                    prune_empty=True,
                ),
                style,
            ),
        ]
        if any(e[0].get("inventory_converged") is False for e in entries):
            blocks.append(render_cue(Cue(text="Some project inventory mirrors are still syncing."), style))
        blocks.extend(_hint_lines(OutputKind.PROJECT_LIST, {"empty": False}, ctx, style, project_path=first_path))
        return "\n".join(blocks)

    max_m = max((display_width(e[2]) for e in entries), default=0)
    max_l = max((display_width(e[3]) for e in entries), default=0)
    max_n = max((display_width(f"  ({', '.join(e[5])})") if e[5] else 0 for e in entries), default=0)
    shown_dirs = format_display_paths(
        [e[1] for e in entries],
        max_width=max(24, style.width - (11 + max_m + max_l + max_n)),
        style=style,
        allow_elide=True,
    )
    dir_w = max((display_width(p) for p in shown_dirs), default=0) if len(entries) > 1 else 0
    lines = [style.bold(f"Enrolled projects ({len(entries)}):")]
    for e, shown in zip(entries, shown_dirs, strict=True):
        note_str = style.dim(f"  ({', '.join(e[5])})") if e[5] else ""
        lines.append(
            f"{list_anchor(e[4], style)}{shown}{' ' * max(0, dir_w - display_width(shown))}   {e[2]}{' ' * max(0, max_m - display_width(e[2]))}   {style.state_text(e[3])}{note_str}"
        )
    if any(e[0].get("inventory_converged") is False for e in entries):
        lines.append(render_cue(Cue(text="Some project inventory mirrors are still syncing."), style))
    lines.extend(_hint_lines(OutputKind.PROJECT_LIST, {"empty": False}, ctx, style, project_path=first_path))
    return "\n".join(lines)


def render_context(payload: Any, ctx: RenderContext) -> str:
    """Render ``CONTEXT`` (``qexp use`` / saved default project)."""
    data, style = _as_map(payload), _style(ctx)
    proj_dir, pid, machine = _extract_project(data)
    action, changed = (_scalar(data.get("action")) or "show").lower(), data.get("changed")
    shown = _display_path(proj_dir, style, ctx) if proj_dir else ""
    if action in ("cleared", "clear"):
        is_cleared = data.get("cleared") if action == "clear" else changed
        headline = "Cleared saved default project." if is_cleared is not False else "Default project is already clear."
    elif action in ("selected", "set") and shown:
        headline = (
            f"Selected default project: {shown}"
            if changed is not False
            else f"Default project is already selected: {shown}"
        )
    else:
        headline = f"Default project: {shown}" if shown else "No default project selected."
    blocks = [headline]
    meta = tuple(
        m
        for m in (
            f"Source {_scalar(data.get('source'))}" if data.get("source") else None,
            f"Machine {machine}" if machine else None,
        )
        if m
    )
    if meta:
        blocks.append(render_context_line(ContextLine(items=meta, indent=False), style))
    if ctx.details:
        _kv(
            blocks,
            "Context Details",
            (
                ("Project ID", pid),
                ("Shared root", _scalar(data.get("shared_root")) or proj_dir),
                ("Source", _scalar(data.get("source"))),
                ("Updated at", _scalar(data.get("updated_at"))),
                ("Schema version", data.get("schema_version")),
            ),
            style,
        )
    if proj_dir:
        blocks.extend(_hint_lines(OutputKind.CONTEXT, {}, ctx, style, project_path=proj_dir))
    return "\n".join(p for p in blocks if p)


def _render_config_section(name: str, sec: Mapping[str, Any], ctx: RenderContext, style: StyleContext) -> str:
    if sec.get("status") == "error":
        err = sec.get("error")
        msg = err.get("message") if isinstance(err, Mapping) else err
        return render_kv_details(
            Section(title=f"Config: {name}", fields=(("Status", "unavailable"), ("Error", _reason_text(msg)))), style
        )
    raw = sec.get("effective_values", sec.get("values"))
    if not isinstance(raw, Mapping):
        omit = frozenset(
            {
                "section",
                "scope",
                "source",
                "applies_to",
                "provenance",
                "status",
                "action",
                "changed",
                "changed_fields",
                "retention",
            }
        )
        raw = {k: v for k, v in sec.items() if k not in omit}
    if name == "notifications" and isinstance(raw.get("effective_values"), Mapping):
        prov = raw.get("provenance") if isinstance(raw.get("provenance"), Mapping) else {}
        eff = raw["effective_values"]
        raw = eff if ctx.details else {k: v for k, v in eff.items() if prov.get(k) != "default"}
    header = tuple(
        (lbl, _scalar(sec.get(k)))
        for k, lbl in (("scope", "Scope"), ("source", "Source"), ("applies_to", "Applies to"))
        if ctx.details and sec.get(k)
    )
    body = _config_fields(raw, empty=style.dash)
    if not header and not body:
        return f"{style.bold(f'Config: {name}')}\n  {style.dim('defaults')}"
    return render_kv_details(Section(title=f"Config: {name}", fields=(*header, *body)), style)


def _render_config_update(data: Mapping[str, Any], ctx: RenderContext, style: StyleContext) -> str:
    key = _scalar(data.get("key")) or style.dash
    state = "unchanged" if data.get("changed") is False else "updated"
    blocks = [f"{style.bold(f'Config {key}')}{style.dim(style.separator)}{state}"]
    items: list[tuple[str, Any]] = [
        ("Scope", _scalar(data.get("scope")) or "config"),
        ("Previous", _fmt_leaf(_mask(key, data.get("previous_value")), empty=style.dash)),
        ("New", _fmt_leaf(_mask(key, data.get("new_value")), empty=style.dash)),
    ]
    if ctx.details and data.get("source_path"):
        items.append(("Source path", _scalar(data.get("source_path"))))
    _kv(blocks, "Update", items, style)
    blocks.extend(
        render_cue(Cue(text=_reason_text(w, empty=style.dash)), style) for w in _dedup_warnings(data.get("warnings"))
    )
    return "\n".join(p for p in blocks if p)


def render_config(payload: Any, ctx: RenderContext) -> str:
    """Render ``CONFIG`` for project, agent, and notification configs (always masking secrets)."""
    data, style = _as_map(payload), _style(ctx)
    if "key" in data and ("new_value" in data or "previous_value" in data):
        return _render_config_update(data, ctx, style)
    if isinstance(data.get("updates"), list):
        blocks = [_render_config_update(item, ctx, style) for item in data["updates"] if isinstance(item, Mapping)]
        return "\n\n".join(blocks) if blocks else style.dim("No configuration values.")
    if isinstance(data.get("sections"), Mapping):
        blocks = [
            _render_config_section(str(k), v, ctx, style)
            if isinstance(v, Mapping)
            else render_kv_details(
                Section(title=f"Config: {k}", fields=(("Value", _fmt_leaf(_mask(str(k), v), empty=style.dash)),)),
                style,
            )
            for k, v in data["sections"].items()
        ]
        if ctx.details and data.get("scope"):
            _kv(
                blocks,
                "Metadata",
                (
                    ("Action", _scalar(data.get("action"))),
                    ("Scope", _scalar(data.get("scope"))),
                    ("Complete", data.get("complete")),
                ),
                style,
            )
        return "\n\n".join(p for p in blocks if p)
    if data.get("section"):
        blocks = [_render_config_section(_scalar(data.get("section")) or "config", data, ctx, style)]
        if ctx.details and isinstance(data.get("retention"), Mapping):
            _kv(blocks, "Retention", _config_fields(data["retention"], empty=style.dash), style)
        return "\n\n".join(p for p in blocks if p)
    return (
        render_kv_details(Section(title="Configuration", fields=_config_fields(data, empty=style.dash)), style)
        if data
        else style.dim("No configuration values.")
    )


def render_project_up(payload: Any, ctx: RenderContext) -> str:
    """Render ``PROJECT_UP`` with a stacked column-0 LED rail hero."""
    data, style = _as_map(payload), _style(ctx)
    plan = _as_map(data.get("plan")) if data.get("plan") is not None else {}
    proj_dir, pid, machine = _extract_project(plan or data)
    if proj_dir is None:
        proj_dir, pid, machine = _extract_project(data)
    outcome = (_scalar(data.get("outcome") or data.get("status")) or "ready").lower()
    hero_state = _UP_HERO.get(outcome, "unknown")
    label = "timed out" if outcome == "timeout" else outcome
    shown = _display_path(proj_dir, style, ctx) if proj_dir else style.dash
    meta = tuple(m for m in (f"on {machine}" if machine else None, label if label != hero_state else None) if m)
    blocks = [render_hero(Hero(state=hero_state, title=f"Project {shown}", meta=meta), style)]
    agent_started, agent_status = data.get("agent_started"), _scalar(data.get("agent_status"))
    agent_status_norm = agent_status.lower() if agent_status else ""
    ctx_parts = [f"Machine {machine}"] if machine else []
    if agent_started is True:
        if agent_status_norm == "already_running":
            ctx_parts.append("Agent already running")
        else:
            ctx_parts.append("Agent started")
            if agent_status and agent_status_norm not in {"started", "running", "ready", "healthy"}:
                ctx_parts.append(f"Agent {agent_status}")
    elif agent_started is False:
        if agent_status_norm in {"running", "ready", "healthy", "already_running"}:
            ctx_parts.append("Agent already running")
        else:
            ctx_parts.append("Agent not started")
            if agent_status:
                ctx_parts.append(f"Agent {agent_status}")
    elif agent_status:
        ctx_parts.append(f"Agent {agent_status}")
    done_steps, plan_steps = data.get("completed_steps") or (), plan.get("steps") or data.get("steps") or ()
    if _is_seq(done_steps) and done_steps:
        ctx_parts.append(f"Completed {len(done_steps)} step(s)")
    elif outcome == "planned" and _is_seq(plan_steps) and plan_steps:
        ctx_parts.append(f"Planned {len(plan_steps)} step(s)")
    if ctx_parts:
        blocks.append(render_context_line(ContextLine(items=tuple(ctx_parts)), style))
    if outcome == "planned" and _is_seq(plan_steps):
        blocks.extend(rail_indent(f"- {encode_display_text(str(s))}", style) for s in plan_steps)
    if _is_seq(data.get("affected_projects")):
        for row in data["affected_projects"]:
            rmap = _as_map(row)
            blocks.append(
                render_cue(
                    Cue(
                        text=f"Other project {_project_dir(rmap.get('path') or rmap.get('project') or style.dash)}: {_reason_text(rmap.get('reason'), empty=style.dash)}."
                    ),
                    style,
                )
            )
    if data.get("operation_id") and not ctx.details:
        blocks.append(rail_indent(f"Operation ID: {encode_display_text(str(data['operation_id']))}", style))
    expected_token = data.get("expected_digest") or data.get("expected")
    if expected_token:
        blocks.append(rail_indent(f"Expected token: {encode_display_text(str(expected_token))}", style))
    blocks.extend(_adoption_cues(data, style))
    blocks.extend(
        render_cue(Cue(text=_reason_text(w)), style)
        for w in _dedup_warnings(plan.get("warnings"), data.get("warnings"))
    )
    if ctx.details:
        _kv(
            blocks,
            "Activation Details",
            (
                ("Project ID", pid),
                ("Shared root", _shared_root_str(plan, data) or proj_dir),
                ("Runtime root", _scalar(plan.get("runtime_root") or data.get("runtime_root"))),
                (
                    "Planned steps",
                    ", ".join(str(s) for s in plan_steps) if _is_seq(plan_steps) and plan_steps else None,
                ),
                (
                    "Completed steps",
                    ", ".join(str(s) for s in done_steps) if _is_seq(done_steps) and done_steps else None,
                ),
            ),
            style,
        )
    blocks.extend(
        _hint_lines(
            OutputKind.PROJECT_UP,
            {"state": outcome},
            ctx,
            style,
            project_path=proj_dir,
            explicit_next=_scalar(data.get("next_action")),
        )
    )
    return "\n".join(p for p in blocks if p)


def render_project_down(payload: Any, ctx: RenderContext) -> str:
    """Render ``PROJECT_DOWN`` with a stacked column-0 LED rail hero."""
    data, style = _as_map(payload), _style(ctx)
    proj_dir, pid, machine = _extract_project(data)
    outcome = (_scalar(data.get("outcome") or data.get("status")) or "disabled").lower()
    hero_state = _DOWN_HERO.get(outcome, "unknown")
    shown = _display_path(proj_dir, style, ctx) if proj_dir else style.dash
    meta = tuple(m for m in (f"on {machine}" if machine else None, outcome if outcome != hero_state else None) if m)
    blocks = [render_hero(Hero(state=hero_state, title=f"Project {shown}", meta=meta), style)]
    drain = _as_map(data.get("drain")) if data.get("drain") is not None else {}
    ctx_parts = []
    if data.get("project_disabled") is True or data.get("enabled") is False:
        ctx_parts.append("Admission disabled")
    if data.get("agent_stopped") is True:
        ctx_parts.append("Agent stopped")
    if type(data.get("enabled_project_count")) is int:
        cnt = data["enabled_project_count"]
        ctx_parts.append(f"{cnt} {'project' if cnt == 1 else 'projects'} enabled")
    for key, label in (("drained_attempts", "Drained"), ("remaining_attempts", "Remaining")):
        if key in drain:
            ctx_parts.append(f"{label} {style.placeholder(drain.get(key))}")
    if ctx_parts:
        blocks.append(render_context_line(ContextLine(items=tuple(ctx_parts)), style))
    cue_map = {
        "draining": ("Local work is still draining.", "advisory"),
        "timeout": ("Timed out waiting for the local drain.", "advisory"),
        "timed_out": ("Timed out waiting for the local drain.", "advisory"),
        "unavailable": ("The local drain could not be verified.", "blocking"),
    }
    drain_outcome = (_scalar(drain.get("outcome")) or "").lower()
    if outcome in cue_map:
        blocks.append(render_cue(Cue(text=cue_map[outcome][0], tone=cue_map[outcome][1]), style))  # type: ignore[arg-type]
    elif drain_outcome == "timed_out":
        blocks.append(render_cue(Cue(text=cue_map["timed_out"][0], tone="advisory"), style))
    if data.get("reason") is not None:
        blocks.append(rail_indent(f"Reason: {_reason_text(data.get('reason'))}", style))
    if _is_seq(drain.get("stopped_task_ids")) and drain["stopped_task_ids"]:
        blocks.append(
            rail_indent(
                f"Stopped tasks: {', '.join(encode_display_text(str(t)) for t in drain['stopped_task_ids'])}", style
            )
        )
    agent_stop = _as_map(data.get("agent_stop")) if isinstance(data.get("agent_stop"), Mapping) else {}
    if agent_stop.get("status") == "blocked":
        blocks.append(
            render_cue(Cue(text=f"Local agent stop blocked by {_reason_text(agent_stop.get('reason'))}."), style)
        )
    blocks.extend(
        render_cue(Cue(text=_reason_text(w)), style)
        for w in _dedup_warnings(drain.get("warnings"), data.get("warnings"))
    )
    if ctx.details:
        _kv(
            blocks,
            "Drain Details",
            (
                ("Project ID", pid),
                ("Shared root", _shared_root_str(data, drain) or proj_dir),
                ("Machine", machine),
                ("Project disabled", data.get("project_disabled")),
                ("Agent stopped", data.get("agent_stopped")),
                ("Drain outcome", _scalar(drain.get("outcome"))),
                ("Drained attempts", drain.get("drained_attempts")),
                ("Remaining attempts", drain.get("remaining_attempts")),
            ),
            style,
        )
    is_draining = outcome in {"draining", "partial", "timeout", "timed_out"} or drain_outcome == "timed_out"
    blocks.extend(
        _hint_lines(
            OutputKind.PROJECT_DOWN,
            {"draining": is_draining},
            ctx,
            style,
            project_path=proj_dir,
            explicit_next=_scalar(data.get("next_action")),
        )
    )
    return "\n".join(p for p in blocks if p)


RENDERERS: Final[Mapping[OutputKind, Renderer]] = MappingProxyType(
    {
        OutputKind.MACHINE_INIT: render_machine_init,
        OutputKind.PROJECT_OPERATION: render_project_operation,
        OutputKind.PROJECT_REGISTER: render_project_register,
        OutputKind.PROJECT_LIST: render_project_list,
        OutputKind.CONTEXT: render_context,
        OutputKind.CONFIG: render_config,
        OutputKind.PROJECT_UP: render_project_up,
        OutputKind.PROJECT_DOWN: render_project_down,
    }
)

__all__ = (
    "RENDERERS",
    "render_config",
    "render_context",
    "render_machine_init",
    "render_project_down",
    "render_project_list",
    "render_project_operation",
    "render_project_register",
    "render_project_up",
)
