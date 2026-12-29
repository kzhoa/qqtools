"""Thin routing handlers for all 27 Everyday CLI commands."""

from __future__ import annotations

import argparse
import io
import math
import os
import posixpath
import selectors
import shlex
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ...kernel import (
    FailClosedError,
    GroupName,
    MachineName,
    PlacementMode,
    RuntimeId,
    TaskId,
    TaskPlacement,
    ValidationError,
    format_utc_seconds,
)
from ...machine import MachineError, MachineIdentity, ProjectRegistry, RegistryError
from ...projections.coverage import CoverageState
from ...storage import StorageError
from ..commands.admin_ops import repair_agent_diagnostics, repair_project
from ..commands.context import (
    PHASE_HANDLES,
    clear_saved_context,
    cli_project_path,
    load_saved_context,
    resolve_doctor_project_root,
    resolve_target,
    save_context,
    saved_context_path,
)
from ..commands.machine_ctl import (
    notify_disable,
    notify_enable,
    notify_reset,
    notify_set,
    notify_setup,
    notify_show,
    notify_test,
    set_cpu_lane,
    set_gpu_policy,
    show_cpu_lane,
    show_gpu_policy,
)
from ..commands.manifest import build_cli_submission_request, parse_manifest_file
from ..commands.models import (
    UNSET,
    AmbiguousTargetError,
    BatchMutationResult,
    FrozenTaskTarget,
    OperationalError,
    RemediationStep,
    UsageError,
)
from ..commands.setup_lifecycle import execute_down, execute_up, plan_up
from ..commands.submission import _wrap_submission_error, clone_task, submit_tasks
from ..commands.task_ops import (
    ALLOWED_PHASE_HANDLES_BY_COMMAND,
    SUPERSEDE_DUPLICATE_WARNING,
    cancel_tasks,
    collect_frozen_targets,
    retry_tasks,
)
from ..commands.wait_logs import (
    check_finite_log_coverage,
    read_task_log_tail_lines,
    run_timed_wait_setup_isolated,
    stream_task_logs,
    wait_for_task,
    wait_for_tasks,
)
from ..progress.format import ProgressEtaTracker
from ..queries import (
    build_history_page,
    build_ps_summary,
    build_queue_view,
    build_task_why,
    inspect_current_task,
    inspect_machine_doctor,
    inspect_machine_status,
    inspect_project_doctor,
    inspect_reservations,
    inspect_task,
    list_task_attempts,
    read_task_log_range,
)
from ..queries.agent_health import _GUARD_ERRORS, _read_local_roster
from .completion import complete_tokens, render_completion_script
from .dispatch import (
    CliRuntimeContext,
    HandlerFn,
    _probe_local_agent_context,
    format_project_line,
    local_actor,
    local_machine_name,
    make_query_facade,
    make_render_context,
    resolve_machine_paths,
    resolve_project_ctx,
    resolve_runtime_root,
    runtime_root_cli_flag,
    select_project_or_path,
    write_advisory_stderr,
)
from .io_ux import ask_yes_no, is_interactive_tty, pick_ambiguous_target
from .output import CliOutput, OutputKind, render
from .parser import build_parser, selector_kind
from .watch import WatchFrame, WatchLoop

_DURATION_MULT: Mapping[str, int] = {"s": 1, "m": 60, "h": 3600, "d": 86400}
_MAX_WEBHOOK_STDIN_BYTES = 4_096
_IMPLICIT_SOURCES: frozenset[str] = frozenset(
    {"environment", "saved", "sole_registered", "cwd_ancestor", "manifest_ancestor"}
)
_BULK_HANDLES: frozenset[str] = frozenset({"@queued", "@running", "@blocked", "@active", "@failed"})
_OBS_REASON_CODES: frozenset[str] = frozenset(
    {"coverage_unverified", "observation_unavailable", "index_unavailable", "index_not_ready", "search_incomplete"}
)
_WAIT_EXIT_PRECEDENCE: Mapping[int, int] = {130: 0, 2: 1, 6: 2, 5: 3, 4: 4, 3: 5, 1: 6, 0: 7}


def _wait_item_exit_code(item: Any) -> int:
    if item.timed_out:
        return 4
    cov = item.coverage
    if cov is None or cov.state is not CoverageState.VERIFIED:
        return 6
    reason = getattr(item, "reason", None)
    if item.phase == "superseded" or (reason is not None and "supersed" in reason.code):
        return 5
    if item.phase == "blocked":
        return 3
    if item.terminal and item.phase == "succeeded":
        return 0
    return 1


def _parse_float_duration(raw: object, *, default: float | None = None, name: str = "duration") -> float | None:
    if raw is None:
        return default
    if isinstance(raw, (int, float)):
        val = float(raw)
    else:
        text = str(raw).strip()
        if not text:
            return default
        suffix = text[-1].lower()
        try:
            val = float(text[:-1]) * _DURATION_MULT[suffix] if suffix in _DURATION_MULT else float(text)
        except ValueError as exc:
            raise UsageError(f"Invalid {name} value {raw!r}.", code="invalid_duration") from exc
    if not math.isfinite(val) or val < 0:
        raise UsageError(f"{name} must be finite and non-negative, got {raw!r}.", code="invalid_duration")
    return val


def _resolve_interval(raw: object, *, default: float) -> float:
    if raw is None:
        return default
    val = _parse_float_duration(raw, default=None, name="interval")
    if val is None or val <= 0.0:
        raise UsageError(f"interval must be finite and > 0, got {raw!r}.", code="invalid_duration")
    return val


def _parse_env_pairs(pairs: Sequence[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for entry in pairs or ():
        if "=" not in entry:
            raise UsageError(f"Invalid --env entry {entry!r}; expected KEY=VALUE.", code="invalid_env")
        key, val = entry.split("=", 1)
        if not key:
            raise UsageError(f"Empty environment variable name in {entry!r}.", code="invalid_env")
        out[key] = val
    return out


def _parse_gpu_spec(raw: str) -> tuple[tuple[int, ...] | None, str]:
    text = raw.strip().lower()
    if text == "all":
        return None, "auto"
    if text == "none":
        return (), "explicit"
    parts = [item.strip() for item in text.split(",")]
    if not parts or any(not p for p in parts):
        raise UsageError(
            f"Invalid GPU spec {raw!r}; expected comma-separated integers, 'all', or 'none'.",
            code="invalid_gpu_ids",
        )
    try:
        ids = tuple(int(p, 10) for p in parts)
    except ValueError as exc:
        raise UsageError(
            f"Invalid GPU spec {raw!r}; expected comma-separated integers, 'all', or 'none'.",
            code="invalid_gpu_ids",
        ) from exc
    if any(gid < 0 for gid in ids):
        raise UsageError(
            f"Invalid GPU spec {raw!r}; GPU IDs must be non-negative integers.",
            code="invalid_gpu_ids",
        )
    if len(set(ids)) != len(ids):
        raise UsageError(
            f"Invalid GPU spec {raw!r}; duplicate GPU IDs are not allowed.",
            code="invalid_gpu_ids",
        )
    return ids, "explicit"


def _parse_workers_delta_with_raw(
    raw: str | None,
    *,
    group: str | None,
    current_machine: str | None = None,
    eligible_machines: Sequence[str] | None = None,
    allow_empty_all: bool = False,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    if raw is None:
        return {}, {}
    if group is None:
        raise UsageError("--workers requires --group.", code="workers_without_group")
    text = raw.strip()
    if text == "@all":
        raw_all: dict[str, dict[str, Any]] = {"@all": {"scheduling_role": "primary", "gpu_limit_gpus": None}}
        if not eligible_machines:
            if allow_empty_all:
                return {}, raw_all
            raise OperationalError(
                "No eligible registered machines found for --workers @all.",
                code="no_eligible_machines",
            )
        resolved_all: dict[str, dict[str, Any]] = {}
        for name in eligible_machines:
            try:
                mach = MachineName(name).value
            except ValidationError as exc:
                raise UsageError(
                    f"Invalid worker machine name {name!r}: {exc.message}", code="invalid_workers"
                ) from exc
            resolved_all[mach] = {"scheduling_role": "primary", "gpu_limit_gpus": None}
        return resolved_all, raw_all
    names = [item.strip() for item in text.split(",") if item.strip()]
    if not names:
        raise UsageError(f"Invalid --workers value {raw!r}; expected comma-separated machines or '@all'.")
    delta: dict[str, dict[str, Any]] = {}
    raw_delta: dict[str, dict[str, Any]] = {}
    has_current = False
    for name in names:
        resolved_name = current_machine if name == "current" and current_machine else name
        try:
            mach = MachineName(resolved_name).value
        except ValidationError as exc:
            raise UsageError(f"Invalid worker machine name {name!r}: {exc.message}", code="invalid_workers") from exc
        delta[mach] = {"scheduling_role": "primary", "gpu_limit_gpus": None}
        if name == "current":
            has_current = True
            raw_delta["current"] = {"scheduling_role": "primary", "gpu_limit_gpus": None}
        else:
            raw_delta[mach] = {"scheduling_role": "primary", "gpu_limit_gpus": None}
    return delta, (raw_delta if has_current else {})


def _emit_implicit_project_stderr(proj: Any, ctx: CliRuntimeContext) -> None:
    if proj.source in _IMPLICIT_SOURCES and not ctx.project_notice_emitted:
        write_advisory_stderr(
            ctx.stderr,
            format_project_line(
                _project_root_label(proj),
                proj.source,
                cwd=ctx.cwd,
                saved_context_path=saved_context_path(resolve_runtime_root(ctx)),
            ),
        )
        object.__setattr__(ctx, "project_notice_emitted", True)


def _resolve_read_target(
    selector: str,
    *,
    shared_root: Path,
    ctx: CliRuntimeContext,
    project_id: Any,
    facade: Any,
) -> str:
    obs = facade.observation_query_store(shared_root)
    try:
        res = resolve_target(
            selector,
            shared_root=shared_root,
            runtime_root=resolve_runtime_root(ctx),
            project_id=project_id,
            query_store=obs,
            storage=facade.store,
            mode="read",
        )
    except AmbiguousTargetError as exc:
        return pick_ambiguous_target(
            exc, no_input=ctx.no_input, stdin=ctx.stdin, stderr=ctx.stderr, activity=ctx.activity
        )
    assert res.task_id is not None
    return res.task_id.value


def _resolve_write_target(
    selector: str,
    *,
    shared_root: Path,
    ctx: CliRuntimeContext,
    project_id: Any,
    facade: Any,
) -> str:
    obs = facade.observation_query_store(shared_root)
    res = resolve_target(
        selector,
        shared_root=shared_root,
        runtime_root=resolve_runtime_root(ctx),
        project_id=project_id,
        query_store=obs,
        storage=facade.store,
        mode="write",
        allow_phase_handle=False,
    )
    assert res.task_id is not None
    return res.task_id.value


def _project_root_label(proj: Any) -> str:
    return str(proj.project_root)


def _watch_render(output: CliOutput, ctx: CliRuntimeContext, *, command: str, implicit: bool) -> WatchFrame:
    local_agent_running: bool | None = None
    local_machine_name_val: str | None = None
    if output.kind in {OutputKind.SUMMARY, OutputKind.QUEUE}:
        local_agent_running, local_machine_name_val = _probe_local_agent_context(ctx)
    render_ctx = make_render_context(
        ctx,
        project_context_implicit=implicit,
        current_command=command,
        project_path=output.project_header,
        project_source=output.project_source,
        local_agent_running=local_agent_running,
        local_machine_name=local_machine_name_val,
    )
    rendered = render(output, render_ctx)
    if output.kind is OutputKind.SUMMARY and output.project_header and not rendered.startswith("Project:"):
        hdr = format_project_line(
            output.project_header,
            output.project_source,
            cwd=ctx.cwd,
            saved_context_path=saved_context_path(resolve_runtime_root(ctx)),
        )
        rendered = f"{hdr}\n{rendered}" if rendered else hdr
    return WatchFrame(payload=output.payload, rendered_human=rendered, terminal=False)


def _porcelain_up(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    explicit = select_project_or_path(args.path, ctx.project_arg, cwd=ctx.cwd, env=ctx.env)
    if args.adopt_existing and explicit is None:
        raise UsageError(
            "--adopt-existing requires a single explicit project path.",
            code="invalid_adopt_scope",
        )
    if args.up_machine is not None:
        try:
            MachineName(args.up_machine)
        except ValidationError as exc:
            raise UsageError(exc.message, code="invalid_machine_name") from exc
    rt_root = resolve_runtime_root(ctx)
    target = explicit if explicit is not None else str(ctx.cwd)
    if selector_kind(target) == "path":
        target = str(cli_project_path(target, invocation_cwd=ctx.cwd, env=ctx.env, allow_parent=True))
    plan = plan_up(rt_root, target, machine_name=args.up_machine, env=ctx.env)
    if plan.init_project and not args.init:
        raise OperationalError(
            f"Project is not initialized at {plan.project.project_root}.",
            code="project_not_initialized",
            remediation=(RemediationStep("Initialize and bring up", f"qexp up --init {plan.project.project_root}"),),
        )
    if (plan.steps or args.adopt_existing) and not ctx.yes:
        steps = list(plan.steps)
        if args.adopt_existing and not steps:
            steps.append("adopt_existing")
        prompt = f"Bring up {plan.project.project_root} ({', '.join(steps)})?"
        if not ask_yes_no(
            prompt, yes=ctx.yes, no_input=ctx.no_input, stdin=ctx.stdin, stderr=ctx.stderr, activity=ctx.activity
        ):
            raise UsageError("Aborted by user.", code="cancelled_by_user")
    res = execute_up(
        rt_root,
        target,
        machine_name=args.up_machine,
        allow_supersede=bool(args.adopt_existing),
        allow_init=bool(args.init),
        expected_shared_root=plan.project.shared_root,
        expected_project_id=plan.project.project_id,
        timeout_seconds=5.0,
        env=ctx.env,
    )
    exit_code = 0 if res.outcome in {"ready", "planned"} else 1
    return CliOutput(OutputKind.PROJECT_UP, res, exit_code=exit_code, stderr_lines=res.warnings)


def _porcelain_down(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    rt_root = resolve_runtime_root(ctx)
    explicit = select_project_or_path(args.path, ctx.project_arg, cwd=ctx.cwd, env=ctx.env)
    proj = resolve_project_ctx(ctx, explicit_path=explicit) if explicit is not None else resolve_project_ctx(ctx)
    res = execute_down(rt_root, proj.shared_root, wait=bool(args.wait), stop_agent=bool(args.stop_agent), env=ctx.env)
    exit_code = 0 if res.outcome in {"stopped", "drained", "disabled"} else 1
    return CliOutput(OutputKind.PROJECT_DOWN, res, exit_code=exit_code, stderr_lines=res.warnings)


def _match_deepest_unique_binding(bindings: Sequence[Any], target_path: str) -> Any | None:
    """Lexically match ``target_path`` against the deepest unique registered Project dir."""
    norm_target = posixpath.normpath(target_path)
    best_depth = -1
    matches: list[Any] = []
    for binding in bindings:
        root_norm = posixpath.normpath(binding.shared_root)
        proj_dir = root_norm[:-6] if root_norm.endswith("/.qexp") else root_norm
        proj_prefix = proj_dir.rstrip("/") + "/"
        if norm_target == root_norm or norm_target == proj_dir or norm_target.startswith(proj_prefix):
            depth = len(proj_dir.rstrip("/").split("/"))
            if depth > best_depth:
                best_depth = depth
                matches = [binding]
            elif depth == best_depth:
                matches.append(binding)
    if len(matches) > 1:
        raise OperationalError(
            f"Path {target_path!r} matches multiple registered Projects at the same depth.",
            code="ambiguous_project",
        )
    return matches[0] if matches else None


def _resolve_local_status_binding(ctx: CliRuntimeContext, *, explicit: str | None) -> Any | None:
    try:
        paths = resolve_machine_paths(ctx)
        warnings: list[str] = []
        roster_known, bindings = _read_local_roster(paths, warnings)
    except _GUARD_ERRORS:
        raise
    except (OperationalError, OSError, ValueError):
        if explicit is not None:
            raise
        return None
    if not roster_known:
        if explicit is not None:
            raise OperationalError(
                f"Local project registry is unreadable: {'; '.join(warnings) or 'registry_unreadable'}.",
                code="registry_unreadable",
            )
        return None
    if explicit is not None:
        for binding in bindings:
            if explicit == binding.project_id.value:
                return binding
        exp_norm = posixpath.normpath(
            explicit if os.path.isabs(explicit) else os.path.join(os.fspath(ctx.cwd), explicit)
        )
        matched = _match_deepest_unique_binding(bindings, exp_norm)
        if matched is None:
            raise OperationalError(f"Project {explicit!r} is not registered locally.", code="project_not_registered")
        return matched
    return _match_deepest_unique_binding(bindings, os.fspath(ctx.cwd))


def _recent_failed_cutoff() -> str:
    return format_utc_seconds(datetime.now(timezone.utc) - timedelta(hours=24))


def _project_optional_actions(
    ctx: CliRuntimeContext,
    *,
    facade: Any,
    rt_root: Path,
    shared_root: Path,
    bindings: Sequence[Any] | None = None,
    roster_known: bool | None = None,
) -> list[dict[str, Any]]:
    if roster_known is False:
        return []
    if bindings is None or roster_known is None:
        try:
            paths = resolve_machine_paths(ctx)
            roster_known, bindings = _read_local_roster(paths, [])
        except _GUARD_ERRORS:
            raise
        except (OperationalError, MachineError, StorageError, OSError, ValueError):
            return []
    if not roster_known:
        return []
    target_norm = posixpath.normpath(os.fspath(shared_root))
    binding = next(
        (b for b in bindings if posixpath.normpath(b.shared_root) == target_norm),
        None,
    )
    if binding is None or binding.enabled:
        return []
    res_view = inspect_reservations(facade, runtime_root=rt_root)
    pid = binding.project_id.value
    has_held = bool(res_view.by_project_gpus.get(pid) or res_view.by_project_cpus.get(pid, 0))
    quoted_root = shlex.quote(binding.shared_root)
    rt_flag = runtime_root_cli_flag(ctx, rt_root=rt_root)
    if (
        has_held
        or not res_view.census_complete
        or res_view.capacity_uncertain
        or res_view.backpressure_active
        or res_view.drain_shared_count > 0
        or res_view.cleanup_count > 0
    ):
        return [
            {
                "kind": "drain_disabled_project",
                "command": f"qexp {rt_flag}down --wait {quoted_root}",
                "summary": "Wait for remaining local work to drain on this disabled Project.",
            }
        ]
    return [
        {
            "kind": "remove_disabled_project",
            "command": f"qexp {rt_flag}project remove {quoted_root}",
            "summary": "Remove this already-disabled Project binding locally.",
        }
    ]


def _doctor_status_label(healthy: bool, checks: Sequence[Any]) -> str:
    if not healthy:
        return "blocked"
    if any(getattr(c, "status", None) in {"warn", "warning", "degraded"} for c in checks):
        return "warning"
    return "healthy"


def _binding_from_status_items(view: Any, *, explicit: str | None, cwd: Path) -> Any | None:
    """Resolve binding strictly from the single roster snapshot already carried by ``view``."""
    from types import SimpleNamespace

    if not view.roster_known:
        if explicit is not None:
            raise OperationalError("Local project registry is unreadable.", code="registry_unreadable")
        return None
    raw_items = view.projects.get("items", ()) if isinstance(view.projects, Mapping) else ()
    bindings = [
        SimpleNamespace(
            project_id=SimpleNamespace(value=item["project_id"]),
            shared_root=item["shared_root"],
            binding_generation=SimpleNamespace(value=item["binding_generation"]),
            enabled=bool(item["enabled"]),
        )
        for item in raw_items
        if isinstance(item, Mapping)
    ]
    if explicit is not None:
        for binding in bindings:
            if explicit == binding.project_id.value:
                return binding
        exp_norm = posixpath.normpath(explicit if os.path.isabs(explicit) else os.path.join(os.fspath(cwd), explicit))
        matched = _match_deepest_unique_binding(bindings, exp_norm)
        if matched is None:
            raise OperationalError(f"Project {explicit!r} is not registered locally.", code="project_not_registered")
        return matched
    return _match_deepest_unique_binding(bindings, os.fspath(cwd))


def _porcelain_status(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    facade = make_query_facade(ctx, process_wide=True)
    rt_root = resolve_runtime_root(ctx)
    view = inspect_machine_status(facade, runtime_root=rt_root)
    explicit_project = ctx.project_arg is not None
    scope = "project" if explicit_project else "machine"
    binding = _binding_from_status_items(view, explicit=ctx.project_arg, cwd=ctx.cwd)
    machine_intake = view.intake
    machine_recovery = (
        dict(view.recovery)
        if isinstance(view.recovery, Mapping)
        else {"state": "unknown", "required": False, "reasons": []}
    )
    project_obj: dict[str, Any] | None = None
    proj_intake = "unknown"
    proj_requires_action = False
    proj_reason: str | None = None
    proj_recovery: dict[str, Any] = dict(machine_recovery)
    if binding is not None:
        res_view = inspect_reservations(facade, runtime_root=rt_root)
        pid = binding.project_id.value
        proj_reasons = list(machine_recovery.get("reasons", ()))
        if res_view.capacity_uncertain:
            proj_intake = "blocked"
            proj_requires_action = True
            proj_reason = "capacity_uncertain"
            if "capacity_uncertain" not in proj_reasons:
                proj_reasons.append("capacity_uncertain")
            proj_recovery = {"state": "required", "required": True, "reasons": proj_reasons}
        elif not binding.enabled:
            if machine_intake in {"blocked", "unknown", "degraded", "starting"}:
                proj_intake = machine_intake
                proj_requires_action = bool(view.requires_action)
                proj_reason = "project_disabled"
            else:
                proj_intake = "inactive"
                proj_requires_action = bool(res_view.backpressure_active)
                proj_reason = "project_disabled"
            if res_view.backpressure_active and "backpressure_active" not in proj_reasons:
                proj_reasons.append("backpressure_active")
                proj_recovery = {
                    "state": "required" if proj_recovery.get("required") else "pending",
                    "required": bool(proj_recovery.get("required")),
                    "reasons": proj_reasons,
                }
        elif res_view.backpressure_active:
            proj_intake = "blocked" if machine_intake == "blocked" else "degraded"
            proj_requires_action = True
            proj_reason = "backpressure_active"
            if "backpressure_active" not in proj_reasons:
                proj_reasons.append("backpressure_active")
            proj_recovery = {
                "state": "required" if proj_recovery.get("required") else "pending",
                "required": bool(proj_recovery.get("required")),
                "reasons": proj_reasons,
            }
        elif machine_intake in {"blocked", "unknown", "degraded", "starting", "inactive"}:
            proj_intake = machine_intake
            proj_requires_action = bool(view.requires_action)
        else:
            proj_intake = "ready"
            proj_requires_action = bool(view.requires_action)
        project_obj = {
            "project_id": pid,
            "shared_root": binding.shared_root,
            "binding_generation": binding.binding_generation.value,
            "enabled": bool(binding.enabled),
            "intake": proj_intake,
            "recovery": proj_recovery,
            "requires_action": proj_requires_action,
            "held_gpu_ids": list(res_view.by_project_gpus.get(pid, ())),
            "held_cpu_slots": res_view.by_project_cpus.get(pid, 0),
            "capacity_uncertain": res_view.capacity_uncertain,
            "backpressure_active": res_view.backpressure_active,
        }

    machine_ready = bool(machine_intake == "ready" and not view.requires_action)
    proj_ready = bool(project_obj is not None and proj_intake == "ready" and not proj_requires_action)

    exit_code = 0
    check_verdict: dict[str, Any] | None = None
    if args.check:
        ready = proj_ready if scope == "project" else machine_ready
        exit_code = 0 if ready else 1
        if ready:
            reason = "ready"
        elif scope == "project" and proj_reason is not None:
            reason = proj_reason
        elif not view.roster_known:
            reason = "registry_unreadable"
        elif view.agent_running is False:
            reason = "agent_not_running"
        elif view.lifecycle_state is not None and view.lifecycle_state != "ACTIVE":
            reason = "agent_not_active"
        elif machine_intake == "inactive":
            reason = "no_enabled_projects"
        elif view.issues:
            reason = str(view.issues[0].get("code") or f"machine_{machine_intake}")
        else:
            reason = f"machine_{machine_intake}"
        check_verdict = {"passed": ready, "reason": reason, "scope": scope}

    payload: dict[str, Any] = {
        **view.to_dict(),
        "kind": "status",
        "scope": scope,
        "check": check_verdict,
    }
    if project_obj is not None:
        payload["project"] = project_obj

    selected_intake = proj_intake if (scope == "project" and project_obj is not None) else machine_intake
    selected_requires_action = (
        proj_requires_action if (scope == "project" and project_obj is not None) else view.requires_action
    )
    idle_cap = view.capabilities.get("idle_job") if isinstance(view.capabilities, Mapping) else None
    idle_state = idle_cap.get("state") if isinstance(idle_cap, Mapping) else None
    idle_impact = idle_cap.get("training_admission_impact") if isinstance(idle_cap, Mapping) else None
    if (
        not args.check
        and selected_intake in {"ready", "inactive"}
        and not selected_requires_action
        and idle_state in {"degraded", "blocked", "unknown"}
        and (scope == "machine" or idle_impact == "may_block")
    ):
        payload["next_action"] = "qexp agent config idle-job show"

    return CliOutput(OutputKind.MACHINE_STATUS, payload, exit_code=exit_code)


def _safe_doctor_machine_context(facade: Any, rt_root: Path) -> tuple[bool, dict[str, Any]]:
    """Read optional machine capability context for explicit Project Doctor, degrading cleanly if the runtime root fails resolution."""
    try:
        mstatus = inspect_machine_status(facade, runtime_root=rt_root)
    except _GUARD_ERRORS:
        raise
    except (MachineError, ValidationError, StorageError, OSError):
        return False, {}
    return bool(mstatus.roster_known), dict(mstatus.capabilities)


def _porcelain_doctor(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    rt_root = resolve_runtime_root(ctx)
    explicit = select_project_or_path(args.path, ctx.project_arg, cwd=ctx.cwd, env=ctx.env)
    if args.fix:
        if not ctx.is_tty or ctx.no_input or not is_interactive_tty(stdin=ctx.stdin, stdout=ctx.stderr):
            raise UsageError(
                "doctor --fix requires an interactive TTY confirmation.",
                code="confirmation_required",
            )
        if explicit is None:
            if not ask_yes_no(
                "Clear local active faults, fault history and lane observations?",
                yes=False,
                no_input=ctx.no_input,
                stdin=ctx.stdin,
                stderr=ctx.stderr,
                activity=ctx.activity,
            ):
                raise UsageError("Repair aborted by user.", code="cancelled_by_user")
            repair_res = repair_agent_diagnostics(rt_root, env=ctx.env)
            facade = make_query_facade(ctx, process_wide=False)
            mview = inspect_machine_doctor(facade, runtime_root=rt_root)
            payload = {
                **mview.to_dict(),
                "kind": "machine_doctor",
                "scope": "machine",
                "status": _doctor_status_label(mview.healthy, mview.checks),
                "repair": repair_res,
            }
            return CliOutput(
                OutputKind.MACHINE_DOCTOR,
                payload,
                exit_code=0 if mview.healthy else 1,
            )
        if not ask_yes_no(
            f"Apply safe repairs for {explicit}?",
            yes=ctx.yes,
            no_input=ctx.no_input,
            stdin=ctx.stdin,
            stderr=ctx.stderr,
            activity=ctx.activity,
        ):
            raise UsageError("Repair aborted by user.", code="cancelled_by_user")
        proj = resolve_project_ctx(ctx, explicit_path=explicit, require_explicit=True, require_local_binding=True)
        actor_machine = proj.machine_name.value if proj.machine_name is not None else local_machine_name(ctx)
        repair_res = repair_project(
            proj.shared_root, actor=local_actor(ctx, machine_name=actor_machine), machine_name=actor_machine
        )
        facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=False)
        pview = inspect_project_doctor(facade, shared_root=proj.shared_root, runtime_root=rt_root)
        roster_known, capabilities = _safe_doctor_machine_context(facade, rt_root)
        opt_actions = _project_optional_actions(
            ctx,
            facade=facade,
            rt_root=rt_root,
            shared_root=proj.shared_root,
            roster_known=roster_known,
        )
        payload = {
            **pview.to_dict(),
            "kind": "project_doctor",
            "scope": "project",
            "status": _doctor_status_label(pview.healthy, pview.checks),
            "repair": repair_res,
            "optional_actions": opt_actions,
            "capabilities": capabilities,
        }
        return CliOutput(
            OutputKind.PROJECT_DOCTOR,
            payload,
            exit_code=0 if pview.healthy else 1,
            project_header=_project_root_label(proj),
            project_source=proj.source,
        )

    facade = make_query_facade(ctx, process_wide=True)
    if explicit is not None:
        diag_res = resolve_doctor_project_root(explicit_path=explicit, cwd=ctx.cwd, runtime_root=rt_root, env=ctx.env)
        assert diag_res is not None
        diag_root, diag_source = diag_res
        pview = inspect_project_doctor(facade, shared_root=diag_root, runtime_root=rt_root)
        roster_known, capabilities = _safe_doctor_machine_context(facade, rt_root)
        opt_actions = _project_optional_actions(
            ctx,
            facade=facade,
            rt_root=rt_root,
            shared_root=diag_root,
            roster_known=roster_known,
        )
        payload = {
            **pview.to_dict(),
            "kind": "project_doctor",
            "scope": "project",
            "status": _doctor_status_label(pview.healthy, pview.checks),
            "repair": None,
            "optional_actions": opt_actions,
            "capabilities": capabilities,
        }
        proj_label = os.fspath(diag_root.parent if diag_root.name == ".qexp" else diag_root)
        return CliOutput(
            OutputKind.PROJECT_DOCTOR,
            payload,
            exit_code=0 if pview.healthy else 1,
            project_header=proj_label,
            project_source=diag_source,
        )
    mview = inspect_machine_doctor(facade, runtime_root=rt_root)
    diag_res = resolve_doctor_project_root(explicit_path=None, cwd=ctx.cwd, runtime_root=rt_root, env=ctx.env)
    if diag_res is not None:
        diag_root, diag_source = diag_res
        pview = inspect_project_doctor(facade, shared_root=diag_root, runtime_root=rt_root)
        opt_actions = _project_optional_actions(
            ctx,
            facade=facade,
            rt_root=rt_root,
            shared_root=diag_root,
            roster_known=mview.roster_known,
        )
        combined_healthy = bool(mview.healthy and pview.healthy)
        mview_dict = mview.to_dict()
        pview_dict = pview.to_dict()
        use_machine_cov = pview.coverage.state is CoverageState.VERIFIED
        combined: dict[str, Any] = {
            **pview_dict,
            "healthy": combined_healthy,
            "coverage": mview_dict["coverage"] if use_machine_cov else pview_dict["coverage"],
            "reason": mview_dict["reason"] if use_machine_cov else pview_dict["reason"],
            "kind": "project_doctor",
            "scope": "project",
            "status": _doctor_status_label(combined_healthy, (*mview.checks, *pview.checks)),
            "repair": None,
            "optional_actions": opt_actions,
            "capabilities": dict(mview.capabilities),
            "intake": mview.intake,
            "recovery": dict(mview.recovery),
            "requires_action": mview.requires_action,
            "roster_known": mview.roster_known,
            "projects": dict(mview.projects),
            "issues": list(mview.issues),
            "machine": mview_dict,
        }
        proj_label = os.fspath(diag_root.parent if diag_root.name == ".qexp" else diag_root)
        return CliOutput(
            OutputKind.PROJECT_DOCTOR,
            combined,
            exit_code=0 if combined_healthy else 1,
            project_header=proj_label,
            project_source=diag_source,
        )
    payload = {
        **mview.to_dict(),
        "kind": "machine_doctor",
        "scope": "machine",
        "status": _doctor_status_label(mview.healthy, mview.checks),
        "repair": None,
    }
    return CliOutput(OutputKind.MACHINE_DOCTOR, payload, exit_code=0 if mview.healthy else 1)


def _porcelain_ps(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput | int:
    if args.all:
        paths = resolve_machine_paths(ctx)
        limit = min(16, max(1, int(args.limit or 16)))
        offset = 0
        if args.cursor is not None:
            if not str(args.cursor).isdigit():
                raise UsageError(f"Invalid --cursor {args.cursor!r}.", code="invalid_cursor")
            offset = int(str(args.cursor), 10)
        facade = make_query_facade(ctx, process_wide=True)

        def _sample_all() -> CliOutput:
            cutoff = _recent_failed_cutoff()
            snap = ProjectRegistry(paths).load_snapshot()
            page_bindings = snap.bindings[offset : offset + limit]
            projects = [
                build_ps_summary(
                    facade,
                    shared_root=Path(b.shared_root),
                    group=args.group,
                    recent_failed_since=cutoff,
                ).to_dict()
                for b in page_bindings
            ]
            next_cursor = str(offset + limit) if (offset + limit) < len(snap.bindings) else None
            payload: dict[str, Any] = {
                "projects": projects,
                "total_projects": len(snap.bindings),
                "next_cursor": next_cursor,
                "has_more": next_cursor is not None,
                "limit": limit,
            }
            if args.group is not None:
                payload["group"] = args.group
            return CliOutput(OutputKind.SUMMARY, payload)

        if args.watch:
            interval = _resolve_interval(args.interval, default=2.0)
            loop = WatchLoop(
                lambda: _watch_render(_sample_all(), ctx, command="ps", implicit=False),
                stdout=ctx.stdout,
                stderr=ctx.stderr,
                interval_seconds=interval,
                env=ctx.env,
                color=ctx.color,
                ascii_mode=not ctx.unicode,
                width=ctx.terminal_width,
            )
            return loop.run()
        return _sample_all()

    proj = resolve_project_ctx(ctx)
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=True)
    implicit = proj.source in _IMPLICIT_SOURCES

    def _sample() -> CliOutput:
        summary = build_ps_summary(
            facade,
            shared_root=proj.shared_root,
            group=args.group,
            recent_failed_since=_recent_failed_cutoff(),
        )
        return CliOutput(
            OutputKind.SUMMARY,
            summary,
            project_header=_project_root_label(proj),
            project_source=proj.source,
        )

    if args.watch:
        interval = _resolve_interval(args.interval, default=2.0)
        loop = WatchLoop(
            lambda: _watch_render(_sample(), ctx, command="ps", implicit=implicit),
            stdout=ctx.stdout,
            stderr=ctx.stderr,
            interval_seconds=interval,
            env=ctx.env,
            color=ctx.color,
            ascii_mode=not ctx.unicode,
            width=ctx.terminal_width,
        )
        return loop.run()
    return _sample()


def _porcelain_queue(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput | int:
    if args.worker is not None:
        try:
            MachineName(args.worker)
        except ValidationError as exc:
            raise UsageError(exc.message, code=exc.code or "invalid_machine_name") from exc
    proj = resolve_project_ctx(ctx)
    rt_root = resolve_runtime_root(ctx)
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=True)
    implicit = proj.source in _IMPLICIT_SOURCES

    def _sample() -> CliOutput:
        view = build_queue_view(
            facade,
            timeout_seconds=args.timeout,
            shared_root=proj.shared_root,
            runtime_root=rt_root,
            machine_name=args.worker,
            group=args.group,
        )
        return CliOutput(
            OutputKind.QUEUE,
            view,
            project_header=_project_root_label(proj),
            project_source=proj.source,
        )

    if args.watch:
        _emit_implicit_project_stderr(proj, ctx)
        interval = _resolve_interval(args.interval_seconds, default=2.0)
        loop = WatchLoop(
            lambda: _watch_render(_sample(), ctx, command="queue", implicit=implicit),
            stdout=ctx.stdout,
            stderr=ctx.stderr,
            interval_seconds=interval,
            env=ctx.env,
            color=ctx.color,
            ascii_mode=not ctx.unicode,
            width=ctx.terminal_width,
        )
        return loop.run()
    return _sample()


def _porcelain_history(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    limit = args.page_size if args.page_size is not None else 20
    if limit < 1 or limit > 1000:
        raise UsageError("--page-size must be between 1 and 1000.", code="invalid_argument")
    proj = resolve_project_ctx(ctx)
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=True)
    page = build_history_page(
        facade,
        shared_root=proj.shared_root,
        phase=args.phase,
        group=args.group,
        limit=limit,
        cursor=args.cursor,
    )
    return CliOutput(
        OutputKind.HISTORY,
        page,
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _validate_submission_cli_options(
    args: argparse.Namespace,
    ctx: CliRuntimeContext,
    *,
    is_clone: bool = False,
) -> None:
    if ctx.quiet and getattr(args, "dry_run", False):
        raise UsageError("--quiet cannot be combined with --dry-run.", code="invalid_input")
    if ctx.quiet and ctx.output_format == "json":
        raise UsageError("--quiet cannot be combined with --format json.", code="invalid_input")
    if is_clone:
        return
    manifest_file = getattr(args, "manifest_file", None)
    if manifest_file:
        if isinstance(manifest_file, (list, tuple)) and len(manifest_file) > 1:
            raise UsageError("-f/--file may only be specified once.", code="invalid_input")
        if getattr(args, "depends_on", None):
            raise UsageError(
                "--depends-on cannot be combined with --file; declare dependencies in the manifest.",
                code="invalid_input",
            )
        if getattr(args, "name", None) is not None:
            raise UsageError(
                "--name cannot be combined with --file; declare task names in the manifest.",
                code="invalid_input",
            )
        if getattr(args, "argv", None):
            raise UsageError("Positional command arguments cannot be combined with --file.", code="invalid_input")
        if getattr(args, "deps", None) is not None and not getattr(args, "only", None):
            raise UsageError("--deps requires --only.", code="invalid_input")
    else:
        if getattr(args, "only", None) is not None:
            raise UsageError("--only requires --file MANIFEST.", code="invalid_input")
        if getattr(args, "deps", None) is not None:
            raise UsageError("--deps requires --file MANIFEST and --only.", code="invalid_input")
        cmd = list(getattr(args, "argv", None) or ())
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        if not cmd:
            raise UsageError("run requires --file MANIFEST or a command to execute.", code="missing_command")


def _normalize_lane_overrides(
    cpu_flag: bool,
    gpus: int | None,
    cpus: int | None,
) -> tuple[int | object, int | None | object]:
    if gpus is not None and gpus < 0:
        raise UsageError("--gpus must be >= 0.", code="invalid_lane")
    if cpus is not None and cpus < 0:
        raise UsageError("--cpus must be >= 0.", code="invalid_lane")
    if cpu_flag:
        if gpus is not None and gpus > 0:
            raise UsageError("--cpu cannot be combined with --gpus > 0.", code="invalid_lane")
        return 0, (cpus if cpus is not None else 1)
    if gpus is not None:
        if gpus > 0 and cpus is None:
            return gpus, None
        if gpus == 0 and cpus is None:
            return 0, UNSET
        return gpus, cpus
    if cpus is not None:
        return 0, cpus
    return UNSET, UNSET


def _submission_placement(
    args: argparse.Namespace,
    *,
    group: str | None,
    current_machine: str,
) -> tuple[TaskPlacement | None, Any]:
    workers = getattr(args, "placement_workers", None)
    if workers:
        resolved: set[MachineName] = set()
        raw_names: set[str] = set()
        for w in workers:
            raw_names.add(str(w))
            target = current_machine if w == "current" else w
            try:
                resolved.add(MachineName(target))
            except ValidationError as exc:
                raise UsageError(
                    f"Invalid --worker machine name {w!r}: {exc.message}", code="invalid_placement"
                ) from exc
        place = TaskPlacement(mode=PlacementMode.MACHINES, machines=tuple(sorted(resolved, key=lambda m: m.value)))
        return place, {"mode": "machines", "machines": sorted(raw_names)}
    if group is not None:
        return TaskPlacement(mode=PlacementMode.GROUP, machines=()), {"mode": "group", "machines": []}
    return None, None


def _local_runtime_id(ctx: CliRuntimeContext) -> RuntimeId | None:
    try:
        ident = MachineIdentity(resolve_machine_paths(ctx)).load_readonly()
        if ident is not None:
            return ident.runtime_id
    except (OperationalError, ValidationError, OSError):
        pass
    return None


def _submission_interrupted(res: Any) -> bool:
    res_err = getattr(res, "error", None)
    if not isinstance(res_err, Mapping):
        return False
    if res_err.get("code") == "interrupted":
        return True
    err_details = res_err.get("details")
    return isinstance(err_details, Mapping) and bool(err_details.get("interrupted"))


def _eligible_machines_for_workers(
    raw_workers: str | None, *, facade: Any, shared_root: Path
) -> tuple[str, ...] | None:
    if raw_workers is None or raw_workers.strip() != "@all":
        return None
    return tuple(m.value for m in facade.project_reader(shared_root).list_eligible_machine_names())


def _make_deferred_all_resolver(
    *,
    group: str,
    current_machine: str,
    has_manifest_workers: bool = False,
    enforce_expected_active: bool = True,
) -> Any:
    def _resolve(store: Any, current_req: Any) -> Any:
        eligible = tuple(m.value for m in store.reader.list_eligible_machine_names())
        delta, raw_delta = _parse_workers_delta_with_raw(
            "@all",
            group=group,
            current_machine=current_machine,
            eligible_machines=eligible,
        )
        if has_manifest_workers and current_req.worker_delta:
            manifest_workers = set(current_req.worker_delta.keys())
            cli_workers = set(delta.keys())
            if cli_workers != manifest_workers:
                raise UsageError(
                    f"CLI --workers {sorted(cli_workers)} conflicts with manifest group.workers "
                    f"{sorted(manifest_workers)}.",
                    code="worker_set_mismatch",
                )
            return replace(
                current_req,
                expected_active_workers=tuple(sorted(manifest_workers)) if enforce_expected_active else None,
                raw_worker_delta=dict(current_req.worker_delta),
                raw_expected_active_workers=("@all",) if enforce_expected_active else None,
            )
        return replace(
            current_req,
            worker_delta=delta,
            expected_active_workers=tuple(sorted(delta.keys())) if enforce_expected_active else None,
            raw_worker_delta=raw_delta,
            raw_expected_active_workers=("@all",) if enforce_expected_active else None,
        )

    return _resolve


def _raise_with_submission_context(
    exc: BaseException,
    *,
    project: Any,
    group_name: str | None,
    group_source: str,
    idempotency_key: str | None,
) -> None:
    details = getattr(exc, "details", None)
    if isinstance(details, Mapping) and "submission_context" in details:
        raise exc
    raise _wrap_submission_error(
        exc,
        project=project,
        group_name=group_name,
        group_source=group_source,
        idempotency_key=idempotency_key,
    ) from exc


def _porcelain_run(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    _validate_submission_cli_options(args, ctx, is_clone=False)
    proj = resolve_project_ctx(ctx, manifest_path=args.manifest_file)
    _emit_implicit_project_stderr(proj, ctx)
    rt_root = resolve_runtime_root(ctx)
    machine = proj.machine_name.value if proj.machine_name is not None else local_machine_name(ctx)
    actor = local_actor(ctx, machine_name=machine)
    submitting_rid = _local_runtime_id(ctx)
    eff_group_for_err: str | None = args.group
    eff_group_source_for_err: str = "cli" if args.group is not None else "none"
    try:
        env_map = _parse_env_pairs(args.env_assignments)
        pos_intent = "front" if args.front else "back"
        ov_gpus, ov_cpus = _normalize_lane_overrides(bool(args.cpu), args.gpus, args.cpus)
        facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=False)

        if args.manifest_file:
            manifest_path = (
                args.manifest_file[0] if isinstance(args.manifest_file, (list, tuple)) else args.manifest_file
            )
            parsed = parse_manifest_file(
                manifest_path,
                group_name=args.group if args.group is not None else UNSET,
                requested_gpus=ov_gpus,
                requested_cpus=ov_cpus,
                working_directory=args.cwd if args.cwd is not None else UNSET,
                live_progress=args.live_progress_override if args.live_progress_override is not None else UNSET,
                expedited=True if getattr(args, "expedite", False) else UNSET,
                env_override=env_map or UNSET,
                inherit_mode=args.inherit_env or "auto",
                submission_env=ctx.env,
                submitting_runtime_id=submitting_rid,
                idempotency_key=args.idempotency_key,
                position_intent=pos_intent,
                create_group=True if args.group is not None else None,
                submitting_machine=machine,
                only=args.only,
                deps_mode=args.deps or "fail",
                project_root=proj.project_root,
                invocation_cwd=ctx.cwd,
            )
            req = parsed.request
            if getattr(args, "placement_workers", None):
                override_place, raw_place_intent = _submission_placement(
                    args, group=args.group, current_machine=machine
                )
                req = replace(
                    req,
                    items=tuple(replace(item, placement=override_place) for item in req.items),
                    raw_placement_intents=tuple(raw_place_intent for _ in req.items),
                )
            mode = "file"
        else:
            cmd = list(args.argv or ())
            if cmd and cmd[0] == "--":
                cmd = cmd[1:]
            req_gpus = 1 if ov_gpus is UNSET else int(ov_gpus)
            req_cpus = None if ov_cpus is UNSET else ov_cpus
            deps = tuple(
                _resolve_write_target(
                    d, shared_root=proj.shared_root, ctx=ctx, project_id=proj.project_id, facade=facade
                )
                for d in (args.depends_on or ())
            )
            cli_place, raw_place_intent = _submission_placement(args, group=args.group, current_machine=machine)
            parsed = build_cli_submission_request(
                cmd,
                requested_gpus=req_gpus,
                requested_cpus=req_cpus,  # type: ignore[arg-type]
                name=args.name,
                group=args.group,
                working_directory=args.cwd,
                placement=cli_place,
                depends_on_task_ids=deps,
                live_progress=args.live_progress_override,
                expedited=bool(getattr(args, "expedite", False)),
                env=env_map or None,
                inherit_mode=args.inherit_env or "auto",
                submission_env=ctx.env,
                submitting_runtime_id=submitting_rid,
                idempotency_key=args.idempotency_key,
                position_intent=pos_intent,
                create_group=bool(args.group),
                submitting_machine=machine,
                invocation_cwd=ctx.cwd,
            )
            req = replace(parsed.request, raw_placement_intents=(raw_place_intent,))
            mode = "command"

        eff_group = None if req.target_group is None else req.target_group.value
        eff_group_for_err = eff_group
        eff_group_source_for_err = getattr(parsed, "group_source", "manifest" if eff_group else "none")
        deferred_all_resolver = None
        if args.workers and args.workers.strip() == "@all" and args.idempotency_key and not args.dry_run:
            if eff_group is None:
                raise UsageError("--workers requires --group.", code="workers_without_group")
            raw_all = {"@all": {"scheduling_role": "primary", "gpu_limit_gpus": None}}
            if req.worker_delta:
                req = replace(
                    req,
                    raw_worker_delta=dict(req.worker_delta),
                    raw_expected_active_workers=("@all",),
                )
            else:
                req = replace(
                    req,
                    raw_worker_delta=raw_all,
                    raw_expected_active_workers=("@all",),
                )
            deferred_all_resolver = _make_deferred_all_resolver(
                group=eff_group,
                current_machine=machine,
                has_manifest_workers=bool(req.worker_delta),
            )
        else:
            eligible = _eligible_machines_for_workers(args.workers, facade=facade, shared_root=proj.shared_root)
            worker_delta, raw_worker_delta = _parse_workers_delta_with_raw(
                args.workers,
                group=eff_group,
                current_machine=machine,
                eligible_machines=eligible,
            )
            if worker_delta or raw_worker_delta:
                raw_expected = tuple(sorted(raw_worker_delta.keys())) if raw_worker_delta else None
                if req.worker_delta:
                    manifest_workers = set(req.worker_delta.keys())
                    cli_workers = set(worker_delta.keys())
                    if cli_workers != manifest_workers:
                        raise UsageError(
                            f"CLI --workers {sorted(cli_workers)} conflicts with manifest group.workers "
                            f"{sorted(manifest_workers)}.",
                            code="worker_set_mismatch",
                        )
                    req = replace(
                        req,
                        expected_active_workers=tuple(sorted(manifest_workers)),
                        raw_worker_delta=dict(req.worker_delta) if raw_worker_delta else req.raw_worker_delta,
                        raw_expected_active_workers=raw_expected,
                    )
                else:
                    req = replace(
                        req,
                        worker_delta=worker_delta,
                        expected_active_workers=tuple(sorted(worker_delta.keys())) if worker_delta else None,
                        raw_worker_delta=raw_worker_delta or None,
                        raw_expected_active_workers=raw_expected,
                    )
    except Exception as exc:
        _raise_with_submission_context(
            exc,
            project=proj,
            group_name=eff_group_for_err,
            group_source=eff_group_source_for_err,
            idempotency_key=args.idempotency_key,
        )

    res = submit_tasks(
        req,
        shared_root=proj.shared_root,
        actor=actor,
        runtime_root=rt_root,
        project=proj,
        project_id=proj.project_id,
        mode=mode,  # type: ignore[arg-type]
        dry_run=bool(args.dry_run),
        activate=not bool(args.no_activate),
        disclosure_stream=ctx.stderr,
        group_source=parsed.group_source,
        resolve_deferred_workers=deferred_all_resolver,
    )
    interrupted = _submission_interrupted(res)
    act_failed = bool(res.activation and res.activation.get("activation_failed"))
    exit_code = 130 if interrupted else (0 if (res.outcome in {"committed", "preview"} and not act_failed) else 1)
    return CliOutput(
        OutputKind.SUBMISSION,
        res,
        exit_code=exit_code,
        stderr_lines=res.warnings,
        project_header=_project_root_label(proj),
        project_source=proj.source,
        quiet_lines=res.task_ids,
    )


def _porcelain_clone(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    _validate_submission_cli_options(args, ctx, is_clone=True)
    proj = resolve_project_ctx(ctx)
    _emit_implicit_project_stderr(proj, ctx)
    rt_root = resolve_runtime_root(ctx)
    machine = proj.machine_name.value if proj.machine_name is not None else local_machine_name(ctx)
    actor = local_actor(ctx, machine_name=machine)
    eff_group_for_err: str | None = args.group
    eff_group_source_for_err: str = "cli" if args.group is not None else "none"
    try:
        facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=False)
        src_tid = _resolve_write_target(
            args.target, shared_root=proj.shared_root, ctx=ctx, project_id=proj.project_id, facade=facade
        )
        cmd = list(args.argv or ())
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        group_val: Any = None if args.no_group else (args.group if args.group is not None else UNSET)
        worker_delta: dict[str, dict[str, Any]] = {}
        raw_worker_delta: dict[str, dict[str, Any]] = {}
        raw_expected_active: tuple[str, ...] | None = None
        deferred_all_resolver = None
        if args.workers:
            if args.no_group:
                raise UsageError("--workers cannot be combined with --no-group.", code="workers_without_group")
            target_group_name = args.group
            if target_group_name is None:
                src_task = facade.project_reader(proj.shared_root).read_task(TaskId(src_tid), ensure_durable=False)
                if src_task is None or src_task.group_name is None:
                    raise UsageError("--workers requires a group.", code="workers_without_group")
                target_group_name = src_task.group_name.value
                eff_group_for_err = target_group_name
                eff_group_source_for_err = "inherited"
            if args.workers.strip() == "@all" and args.idempotency_key and not args.dry_run:
                raw_worker_delta = {"@all": {"scheduling_role": "primary", "gpu_limit_gpus": None}}
                raw_expected_active = None
                deferred_all_resolver = _make_deferred_all_resolver(
                    group=target_group_name,
                    current_machine=machine,
                    enforce_expected_active=False,
                )
            else:
                eligible = _eligible_machines_for_workers(args.workers, facade=facade, shared_root=proj.shared_root)
                worker_delta, raw_worker_delta = _parse_workers_delta_with_raw(
                    args.workers,
                    group=target_group_name,
                    current_machine=machine,
                    eligible_machines=eligible,
                )
                if raw_worker_delta:
                    raw_expected_active = tuple(sorted(raw_worker_delta.keys()))
        env_override: Any = UNSET
        parsed_env = _parse_env_pairs(args.env_assignments)
        if parsed_env or args.unset_env:
            reader = facade.project_reader(proj.shared_root)
            src_env = reader.read_task_env(TaskId(src_tid), ensure_durable=False)
            merged = dict(src_env.explicit_env) if src_env is not None else {}
            for key in args.unset_env or ():
                merged.pop(key, None)
            merged.update(parsed_env)
            env_override = merged
        deps: Any = UNSET
        if args.depends_on:
            deps = tuple(
                _resolve_write_target(
                    d, shared_root=proj.shared_root, ctx=ctx, project_id=proj.project_id, facade=facade
                )
                for d in args.depends_on
            )
        placement: Any = UNSET
        if getattr(args, "placement_workers", None):
            _, placement = _submission_placement(args, group=None, current_machine=machine)

        ov_gpus, ov_cpus = _normalize_lane_overrides(bool(args.cpu), args.gpus, args.cpus)
        submitting_rid = _local_runtime_id(ctx)
        res = clone_task(
            src_tid,
            shared_root=proj.shared_root,
            actor=actor,
            runtime_root=rt_root,
            project=proj,
            project_id=proj.project_id,
            command=cmd if cmd else UNSET,
            requested_gpus=ov_gpus,
            requested_cpus=ov_cpus,
            name=args.name if args.name is not None else UNSET,
            group=group_val,
            working_directory=args.cwd if args.cwd is not None else UNSET,
            cwd=ctx.cwd,
            env=env_override,
            inherit_mode=args.inherit_env if args.inherit_env is not None else UNSET,
            live_progress=args.live_progress_override if args.live_progress_override is not None else UNSET,
            depends_on_task_ids=deps,
            priority="front" if args.front else UNSET,
            expedited=bool(getattr(args, "expedite", False)),
            placement=placement,
            create_group=bool(args.group),
            worker_delta=worker_delta or None,
            raw_worker_delta=raw_worker_delta or None,
            raw_expected_active_workers=raw_expected_active,
            idempotency_key=args.idempotency_key,
            submitting_machine=machine,
            submission_env=ctx.env,
            submitting_runtime_id=submitting_rid,
            dry_run=bool(args.dry_run),
            activate=not bool(args.no_activate),
            disclosure_stream=ctx.stderr,
            resolve_deferred_workers=deferred_all_resolver,
        )
    except Exception as exc:
        _raise_with_submission_context(
            exc,
            project=proj,
            group_name=eff_group_for_err,
            group_source=eff_group_source_for_err,
            idempotency_key=args.idempotency_key,
        )
    interrupted = _submission_interrupted(res)
    act_failed = bool(res.activation and res.activation.get("activation_failed"))
    exit_code = 130 if interrupted else (0 if (res.outcome in {"committed", "preview"} and not act_failed) else 1)
    return CliOutput(
        OutputKind.SUBMISSION,
        res,
        exit_code=exit_code,
        stderr_lines=res.warnings,
        project_header=_project_root_label(proj),
        project_source=proj.source,
        quiet_lines=res.task_ids,
    )


def _write_raw_bytes(stream: Any, data: bytes) -> None:
    if not data:
        return
    buf = getattr(stream, "buffer", None)
    if buf is not None:
        buf.write(data)
        buf.flush()
    else:
        stream.write(data.decode("utf-8", errors="replace"))
        stream.flush()


def _resolve_attempt_id_for_number(facade: Any, shared_root: Path, task_id: str, attempt_number: int) -> str:
    listing = list_task_attempts(facade, task_id, shared_root=shared_root)
    match = next((item for item in listing.attempts if item.attempt_number == attempt_number), None)
    if match is None:
        raise OperationalError(f"Attempt #{attempt_number} not found for task {task_id}.", code="attempt_not_found")
    return match.attempt_id


def _porcelain_logs(args: argparse.Namespace, ctx: CliRuntimeContext) -> int:
    if args.attempt is not None and args.follow_retries:
        raise UsageError(
            "--attempt cannot be combined with --follow-retries.",
            code="conflicting_flags",
        )
    proj = resolve_project_ctx(ctx)
    _emit_implicit_project_stderr(proj, ctx)
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=True)
    tid = _resolve_read_target(
        args.target or "@last", shared_root=proj.shared_root, ctx=ctx, project_id=proj.project_id, facade=facade
    )
    attempt_id = (
        _resolve_attempt_id_for_number(facade, proj.shared_root, tid, int(args.attempt))
        if args.attempt is not None
        else None
    )
    interval = _resolve_interval(args.interval, default=0.5)
    tail_lines: int | None = None
    if args.tail is not None:
        try:
            tail_lines = int(args.tail)
        except ValueError as exc:
            raise UsageError(f"Invalid --tail value {args.tail!r}.", code="invalid_tail") from exc
        if tail_lines < 1:
            raise UsageError("--tail must be a positive integer.", code="invalid_tail")

    if not args.follow and not args.follow_retries:
        log_probe = read_task_log_range(facade, tid, attempt_id=attempt_id, max_bytes=1, shared_root=proj.shared_root)
        probe_code = log_probe.reason.code if log_probe.reason is not None else None
        if probe_code in {"log_not_found", "unsafe_log_path", "log_unreadable", "task_unreadable"}:
            ctx.stderr.write(f"qexp logs: no log available for {tid} ({probe_code}).\n")
            ctx.stderr.flush()
            return 1
        check_finite_log_coverage(log_probe, tid, stderr_stream=ctx.stderr)
        if tail_lines is not None:
            raw_tail, _ = read_task_log_tail_lines(
                tid,
                tail_lines,
                shared_root=proj.shared_root,
                attempt_id=attempt_id,
                runtime_root=resolve_runtime_root(ctx),
                stderr_stream=ctx.stderr,
                facade=facade,
            )
            _write_raw_bytes(ctx.stdout, raw_tail)
            return 0

    out_sink: Any = (
        ctx.stdout
        if (hasattr(ctx.stdout, "buffer") or isinstance(ctx.stdout, (io.RawIOBase, io.BufferedIOBase)))
        else (lambda chunk: _write_raw_bytes(ctx.stdout, chunk))
    )
    if not args.follow_retries and (not args.follow or attempt_id is not None):
        stream_task_logs(
            tid,
            shared_root=proj.shared_root,
            stdout_stream=out_sink,
            stderr_stream=ctx.stderr,
            attempt_id=attempt_id,
            runtime_root=resolve_runtime_root(ctx),
            tail_lines=tail_lines,
            follow=bool(args.follow),
            poll_interval_seconds=interval,
            facade=facade,
        )
        return 0

    last_attempt_number: int | None = None
    emitted_any = False
    while True:
        listing = list_task_attempts(facade, tid, shared_root=proj.shared_root)
        list_cov = getattr(listing, "coverage", None)
        if list_cov is not None and list_cov.state is not CoverageState.VERIFIED:
            raise OperationalError(
                f"Cannot follow logs for {tid} while attempt listing coverage is {list_cov.state.value}.",
                code="coverage_unverified",
                reason=list_cov.reason,
            )
        ordered = listing.attempts
        if last_attempt_number is None:
            view = inspect_current_task(facade, tid, shared_root=proj.shared_root, enable_pull=False)
            if getattr(view, "current_attempt", None) is None and view.phase in {"queued", "blocked"}:
                last_attempt_number = ordered[-1].attempt_number if ordered else 0
                new_atts: tuple[Any, ...] = ()
            elif ordered:
                start_att = ordered[-1]
                last_attempt_number = start_att.attempt_number
                new_atts = (start_att,)
            else:
                last_attempt_number = 0
                new_atts = ()
        else:
            new_atts = tuple(att for att in ordered if att.attempt_number > last_attempt_number)
        for att in new_atts:
            if emitted_any:
                ctx.stderr.write(f"qexp logs: === attempt #{att.attempt_number} ({att.attempt_id}) ===\n")
                ctx.stderr.flush()
            last_attempt_number = att.attempt_number
            stream_task_logs(
                tid,
                shared_root=proj.shared_root,
                stdout_stream=out_sink,
                stderr_stream=ctx.stderr,
                attempt_id=att.attempt_id,
                runtime_root=resolve_runtime_root(ctx),
                tail_lines=tail_lines,
                follow=True,
                poll_interval_seconds=interval,
                facade=facade,
            )
            emitted_any = True
        view = inspect_current_task(facade, tid, shared_root=proj.shared_root, enable_pull=False)
        if view.phase in {"cleaned", "missing"}:
            return 0 if emitted_any else 1
        if not args.follow_retries:
            if getattr(view, "current_attempt", None) is None and view.phase in {"queued", "blocked"}:
                if not new_atts:
                    time.sleep(interval)
                continue
            check_listing = list_task_attempts(facade, tid, shared_root=proj.shared_root)
            check_cov = getattr(check_listing, "coverage", None)
            if check_cov is not None and check_cov.state is not CoverageState.VERIFIED:
                raise OperationalError(
                    f"Cannot verify remaining attempts for {tid} while coverage is {check_cov.state.value}.",
                    code="coverage_unverified",
                    reason=check_cov.reason,
                )
            if not check_listing.attempts and not emitted_any and view.phase in {"starting", "running"}:
                if not new_atts:
                    time.sleep(interval)
                continue
            if any(att.attempt_number > (last_attempt_number or 0) for att in check_listing.attempts):
                continue
            return 0
        if not new_atts:
            time.sleep(interval)


def _porcelain_show(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput | int:
    proj = resolve_project_ctx(ctx)
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=True)
    implicit = proj.source in _IMPLICIT_SOURCES
    tid = _resolve_read_target(
        args.target or "@last", shared_root=proj.shared_root, ctx=ctx, project_id=proj.project_id, facade=facade
    )
    if args.watch:
        _emit_implicit_project_stderr(proj, ctx)
        interval = _resolve_interval(args.interval, default=2.0)
        eta_tracker = ProgressEtaTracker()

        def _sample() -> WatchFrame:
            view = inspect_current_task(facade, tid, shared_root=proj.shared_root)
            if view.progress is not None and view.progress.status == "available" and view.progress.eta_seconds is None:
                obs_dict: dict[str, Any] = {
                    "status": view.progress.status,
                    "reported_at": view.progress.reported_at,
                    "advanced_at": view.progress.advanced_at,
                    "progress": {
                        "activity": view.progress.activity,
                        "overall": view.progress.overall,
                        "metrics": view.progress.metrics,
                        "completeness": view.progress.completeness,
                    },
                }
                att_id = view.current_attempt.attempt_id if view.current_attempt is not None else None
                tracked_eta = eta_tracker.update(obs_dict, attempt_id=att_id, source=view.progress.source)
                if tracked_eta is not None:
                    view = replace(view, progress=replace(view.progress, eta_seconds=tracked_eta))
            out = CliOutput(
                OutputKind.TASK_WATCH,
                view,
                project_header=_project_root_label(proj),
                project_source=proj.source,
            )
            frame = _watch_render(out, ctx, command="show", implicit=implicit)
            disappeared = view.phase in {"cleaned", "missing"}
            is_term = disappeared or ((not args.follow_retries) and view.phase in {"succeeded", "failed", "cancelled"})
            rendered = frame.rendered_human
            if disappeared:
                note = f"Task {tid} is {view.phase}; stopping watch."
                rendered = f"{rendered}\n{note}" if rendered else note
            return WatchFrame(payload=frame.payload, rendered_human=rendered, terminal=is_term)

        return WatchLoop(
            _sample,
            stdout=ctx.stdout,
            stderr=ctx.stderr,
            interval_seconds=interval,
            env=ctx.env,
            color=ctx.color,
            ascii_mode=not ctx.unicode,
            width=ctx.terminal_width,
        ).run()
    view = inspect_task(facade, tid, shared_root=proj.shared_root)
    return CliOutput(
        OutputKind.TASK_SHOW,
        view,
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _porcelain_why(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx)
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=True)
    tid = _resolve_read_target(
        args.target or "@last", shared_root=proj.shared_root, ctx=ctx, project_id=proj.project_id, facade=facade
    )
    tail_lines = args.tail if args.tail is not None else 10
    tail_bytes = max(4096, tail_lines * 256)
    view = build_task_why(
        facade,
        tid,
        shared_root=proj.shared_root,
        failure_log_tail_bytes=tail_bytes,
        failure_log_tail_lines=tail_lines,
    )
    return CliOutput(
        OutputKind.TASK_WHY,
        view,
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _filter_frozen_by_group(
    frozen: tuple[FrozenTaskTarget, ...], group: str | None, *, shared_root: Path, facade: Any
) -> tuple[FrozenTaskTarget, ...]:
    if not group:
        return frozen
    target_group = GroupName(group)
    reader = facade.project_reader(shared_root)
    kept: list[FrozenTaskTarget] = []
    for item in frozen:
        task = reader.read_task(item.task_id, ensure_durable=False)
        if task is not None and task.group_name == target_group:
            kept.append(item)
    return tuple(kept)


def _batch_exit_code(res: BatchMutationResult) -> int:
    if any(item.reason is not None and item.reason.code in _OBS_REASON_CODES for item in res.items):
        return 6
    if res.aborted or res.failed_count > 0 or res.conflict_count > 0 or res.skipped_count > 0:
        return 1
    return 0


def _validate_supersede_scope(
    selectors: list[str],
    *,
    group: str | None,
    all_flag: bool,
    supersede_attempt: str | None,
) -> None:
    if supersede_attempt is None:
        return
    if all_flag or group is not None or len(selectors) != 1 or selectors[0] in _BULK_HANDLES:
        raise UsageError(
            "--supersede-attempt requires exactly one explicit Task target (no bulk handles, --group, or --all).",
            code="invalid_supersede_scope",
        )


def _emit_supersede_warning(ctx: CliRuntimeContext) -> None:
    ctx.stderr.write(f"qexp: warning: {SUPERSEDE_DUPLICATE_WARNING['message']}\n")
    ctx.stderr.flush()


def _wrap_supersede_output(res: BatchMutationResult) -> dict[str, Any]:
    return {**res.to_dict(), "warnings": [dict(SUPERSEDE_DUPLICATE_WARNING)]}


def _collect_frozen_targets_guarded(
    shared_root: Path | str,
    selectors: list[str],
    *,
    runtime_root: Path | str,
    project_id: Any,
    facade: Any,
    allowed_phase_handles: Any,
    group: str | None,
) -> Any:
    try:
        frozen = collect_frozen_targets(
            shared_root,
            selectors,
            runtime_root=runtime_root,
            project_id=project_id,
            facade=facade,
            allowed_phase_handles=allowed_phase_handles,
        )
        return _filter_frozen_by_group(frozen, group, shared_root=shared_root, facade=facade)
    except (OperationalError, StorageError, FailClosedError) as exc:
        obs_code = exc.reason.code if getattr(exc, "reason", None) is not None else getattr(exc, "code", None)
        if (
            isinstance(exc, (StorageError, FailClosedError))
            or exc.code in _OBS_REASON_CODES
            or obs_code in _OBS_REASON_CODES
            or exc.code == "task_unreadable"
        ):
            raw_details = getattr(exc, "details", None)
            details = dict(raw_details) if isinstance(raw_details, Mapping) else {}
            details["empty_items_on_observation_error"] = True
            exc_code = getattr(exc, "code", None)
            raise OperationalError(
                str(exc),
                code=exc_code if isinstance(exc_code, str) and exc_code in _OBS_REASON_CODES else "coverage_unverified",
                reason=getattr(exc, "reason", None),
                details=details,
                remediation=getattr(exc, "remediation", ()),
            ) from exc
        raise


def _porcelain_cancel(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    selectors = [sel.strip() for sel in (args.targets or ())]
    if not selectors:
        if args.all or args.group:
            selectors = ["@active"]
        else:
            raise UsageError("cancel requires at least one target, --group, or --all.", code="empty_targets")
    _validate_supersede_scope(
        selectors, group=args.group, all_flag=bool(args.all), supersede_attempt=args.supersede_attempt
    )
    proj = resolve_project_ctx(ctx, require_local_binding=True)
    _emit_implicit_project_stderr(proj, ctx)
    actor_machine = proj.machine_name.value if proj.machine_name is not None else local_machine_name(ctx)
    rt_root = resolve_runtime_root(ctx)
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=False)
    frozen = _collect_frozen_targets_guarded(
        proj.shared_root,
        selectors,
        runtime_root=rt_root,
        project_id=proj.project_id,
        facade=facade,
        allowed_phase_handles=ALLOWED_PHASE_HANDLES_BY_COMMAND["cancel"],
        group=args.group,
    )
    if not frozen:
        raise OperationalError("No matching tasks found to cancel.", code="task_not_found")
    if args.supersede_attempt is not None and len(frozen) != 1:
        raise UsageError("--supersede-attempt must match exactly one task.", code="invalid_supersede_scope")
    if args.supersede_attempt is not None:
        _emit_supersede_warning(ctx)
    bulk_scope = (
        bool(args.all) or bool(args.group) or len(selectors) > 1 or any(sel in _BULK_HANDLES for sel in selectors)
    )
    needs_confirm = (
        args.supersede_attempt is not None
        or bulk_scope
        or len(frozen) > 1
        or any(
            item.phase in {"running", "starting"} or item.attempt_id is not None or item.fencing_token is not None
            for item in frozen
        )
    )
    if needs_confirm and not ctx.yes:
        prompt = (
            f"Supersede attempt {args.supersede_attempt} on {frozen[0].task_id.value} "
            "(may cause duplicate execution and external output writes)?"
            if args.supersede_attempt is not None
            else f"Cancel {len(frozen)} task(s)?"
        )
        if not ask_yes_no(
            prompt,
            yes=ctx.yes,
            no_input=ctx.no_input,
            stdin=ctx.stdin,
            stderr=ctx.stderr,
            activity=ctx.activity,
        ):
            raise UsageError("Cancel aborted by user.", code="cancelled_by_user")
    res = cancel_tasks(
        proj.shared_root,
        frozen,
        supersede_attempt_id=args.supersede_attempt,
        actor=local_actor(ctx, machine_name=actor_machine),
        runtime_root=rt_root,
    )
    payload: Any = _wrap_supersede_output(res) if args.supersede_attempt is not None else res
    return CliOutput(
        OutputKind.BATCH_MUTATION,
        payload,
        exit_code=_batch_exit_code(res),
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _porcelain_retry(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    selectors = [sel.strip() for sel in (args.targets or ())]
    if not selectors:
        if args.group:
            selectors = ["@failed"]
        else:
            raise UsageError("retry requires at least one target or --group.", code="empty_targets")
    _validate_supersede_scope(selectors, group=args.group, all_flag=False, supersede_attempt=args.supersede_attempt)
    proj = resolve_project_ctx(ctx, require_local_binding=True)
    _emit_implicit_project_stderr(proj, ctx)
    actor_machine = proj.machine_name.value if proj.machine_name is not None else local_machine_name(ctx)
    rt_root = resolve_runtime_root(ctx)
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=False)
    frozen = _collect_frozen_targets_guarded(
        proj.shared_root,
        selectors,
        runtime_root=rt_root,
        project_id=proj.project_id,
        facade=facade,
        allowed_phase_handles=ALLOWED_PHASE_HANDLES_BY_COMMAND["retry"],
        group=args.group,
    )
    if not frozen:
        raise OperationalError("No matching tasks found to retry.", code="task_not_found")
    if args.supersede_attempt is not None and len(frozen) != 1:
        raise UsageError("--supersede-attempt must match exactly one task.", code="invalid_supersede_scope")
    if args.supersede_attempt is not None:
        _emit_supersede_warning(ctx)
    needs_confirm = args.supersede_attempt is not None or len(frozen) > 1
    if needs_confirm and not ctx.yes:
        prompt = (
            f"Supersede attempt {args.supersede_attempt} and retry {frozen[0].task_id.value} "
            "(may cause duplicate execution and external output writes)?"
            if args.supersede_attempt is not None
            else f"Retry {len(frozen)} task(s)?"
        )
        if not ask_yes_no(
            prompt,
            yes=ctx.yes,
            no_input=ctx.no_input,
            stdin=ctx.stdin,
            stderr=ctx.stderr,
            activity=ctx.activity,
        ):
            raise UsageError("Retry aborted by user.", code="cancelled_by_user")
    res = retry_tasks(
        proj.shared_root,
        frozen,
        supersede_attempt_id=args.supersede_attempt,
        actor=local_actor(ctx, machine_name=actor_machine),
        runtime_root=rt_root,
    )
    accepted_ids = tuple(item.task_id.value for item in res.items if item.status == "applied")
    payload: Any = _wrap_supersede_output(res) if args.supersede_attempt is not None else res
    return CliOutput(
        OutputKind.BATCH_MUTATION,
        payload,
        exit_code=_batch_exit_code(res),
        project_header=_project_root_label(proj),
        project_source=proj.source,
        quiet_lines=accepted_ids,
    )


def _timed_wait_timeout_output(
    *,
    targets: Sequence[str],
    group: str | None,
    elapsed: float,
    detail: str | None = None,
    project: Any | None = None,
) -> CliOutput:
    from ..commands.models import MultiWaitResult
    from ..commands.wait_logs import _timeout_result

    proj_header = None if project is None else _project_root_label(project)
    proj_source = None if project is None else project.source
    is_single = not group and len(targets) == 1 and targets[0] not in PHASE_HANDLES
    if is_single:
        res = _timeout_result(targets[0], elapsed, detail)
        return CliOutput(
            OutputKind.TASK_WAIT,
            res,
            exit_code=_wait_item_exit_code(res),
            project_header=proj_header,
            project_source=proj_source,
        )
    labels = list(targets) if targets else [f"group:{group}"]
    items = tuple(_timeout_result(label, elapsed, detail) for label in labels)
    multi = MultiWaitResult(
        results=items,
        all_terminal=False,
        timed_out=True,
        elapsed_seconds=max(0.0, elapsed),
        pending_count=len(items),
    )
    return CliOutput(
        OutputKind.MULTI_WAIT,
        multi,
        exit_code=4,
        project_header=proj_header,
        project_source=proj_source,
    )


def _pick_ambiguous_target_with_deadline(
    err: AmbiguousTargetError,
    *,
    ctx: CliRuntimeContext,
    deadline_mono: float,
) -> str | None:
    """Interactively pick a candidate within ``deadline_mono``; return ``None`` on timeout."""
    if time.monotonic() >= deadline_mono:
        return None
    if ctx.no_input or not ctx.is_tty:
        raise err
    candidates = err.candidates
    if not candidates:
        raise err
    try:
        in_fd = ctx.stdin.fileno()
    except (AttributeError, ValueError, OSError):
        # Cannot enforce a wall-clock deadline on a non-selectable stream; fail closed.
        raise err from None
    if not os.isatty(in_fd):
        raise err
    remaining = deadline_mono - time.monotonic()
    if remaining <= 0.0:
        return None
    sel = selectors.DefaultSelector()
    buf = bytearray()
    try:
        sel.register(in_fd, selectors.EVENT_READ)
        lines = [f"Multiple tasks matched {err.selector!r}:"]
        for idx, candidate in enumerate(candidates, start=1):
            meta_parts = [part for part in (candidate.name, candidate.phase, candidate.group_name) if part]
            meta = f"  ({' · '.join(meta_parts)})" if meta_parts else ""
            lines.append(f"  {idx}. {candidate.task_id.value}{meta}")
        if err.truncated:
            lines.append("  ... additional matches omitted; refine your selector if not listed.")
        ctx.stderr.write("\n".join(lines) + f"\nSelect task [1-{len(candidates)}]: ")
        ctx.stderr.flush()
        while True:
            remaining = deadline_mono - time.monotonic()
            if remaining <= 0.0:
                return None
            ready = sel.select(timeout=remaining)
            if not ready or time.monotonic() >= deadline_mono:
                return None
            chunk = os.read(in_fd, 1)
            if not chunk:
                break
            if chunk == b"\n":
                break
            buf.extend(chunk)
    finally:
        sel.close()
    raw = buf.decode("utf-8", errors="replace")
    if not buf and not raw:
        raise UsageError("Target selection cancelled on EOF.", code="selection_eof")
    choice = raw.strip()
    try:
        index = int(choice, 10)
    except ValueError as exc:
        raise UsageError(
            f"Invalid selection {choice!r}; expected integer 1-{len(candidates)}.",
            code="invalid_selection",
        ) from exc
    if not (1 <= index <= len(candidates)):
        raise UsageError(f"Selection {index} out of range 1-{len(candidates)}.", code="invalid_selection")
    return candidates[index - 1].task_id.value


def _execute_wait_and_build_output(
    *,
    proj: Any,
    rt_root: Path,
    facade: Any,
    is_single: bool,
    group: str | None,
    resolved_targets: list[str],
    missing_targets: Sequence[str],
    pinned_attempts: dict[str, str | None],
    interval: float,
    deadline_mono: float | None = None,
    started_mono: float | None = None,
    binding_key: Any | None = None,
    registry_revision: Any | None = None,
    binding_enabled: bool | None = None,
) -> CliOutput:
    from ..commands.models import MultiWaitResult, WaitResult

    proj_header = _project_root_label(proj)
    if is_single:
        tid = resolved_targets[0]
        res = wait_for_task(
            tid,
            shared_root=proj.shared_root,
            runtime_root=rt_root,
            timeout_seconds=None,
            poll_interval_seconds=interval,
            facade=facade,
            attempt_id=pinned_attempts.get(tid),
            binding_key=binding_key,
            registry_revision=registry_revision,
            binding_enabled=binding_enabled,
            deadline_mono=deadline_mono,
            started_mono=started_mono,
        )
        return CliOutput(
            OutputKind.TASK_WAIT,
            res,
            exit_code=_wait_item_exit_code(res),
            project_header=proj_header,
            project_source=proj.source,
        )

    from ...kernel import ProofVerdict, ReasonRef
    from ...projections.coverage.vector import CoverageEnvelope

    missing_items = tuple(
        WaitResult(
            mt,
            True,
            "missing",
            0.0 if started_mono is None else max(0.0, time.monotonic() - started_mono),
            False,
            None,
            None,
            CoverageEnvelope(
                state=CoverageState.VERIFIED,
                verdict=ProofVerdict.VERIFIED,
                reason=ReasonRef("task", "not_found"),
            ),
            f"Task {mt} is missing.",
        )
        for mt in missing_targets
    )
    if not group and not resolved_targets:
        elapsed = 0.0 if started_mono is None else max(0.0, time.monotonic() - started_mono)
        multi_only_missing = MultiWaitResult(
            results=missing_items,
            all_terminal=True,
            timed_out=False,
            elapsed_seconds=elapsed,
        )
        exit_code = (
            min(
                (_wait_item_exit_code(item) for item in missing_items),
                key=lambda code: _WAIT_EXIT_PRECEDENCE[code],
            )
            if missing_items
            else 0
        )
        return CliOutput(
            OutputKind.MULTI_WAIT,
            multi_only_missing,
            exit_code=exit_code,
            project_header=proj_header,
            project_source=proj.source,
        )

    multi = wait_for_tasks(
        resolved_targets,
        shared_root=proj.shared_root,
        runtime_root=rt_root,
        group=group,
        timeout_seconds=None,
        poll_interval_seconds=interval,
        facade=facade,
        pinned_attempts=pinned_attempts or None,
        binding_key=binding_key,
        registry_revision=registry_revision,
        binding_enabled=binding_enabled,
        deadline_mono=deadline_mono,
        started_mono=started_mono,
    )
    if missing_items:
        merged = (*multi.results, *missing_items)
        multi = MultiWaitResult(
            results=merged,
            all_terminal=all(item.terminal for item in merged),
            timed_out=multi.timed_out,
            elapsed_seconds=multi.elapsed_seconds,
            succeeded_count=multi.succeeded_count,
            failed_count=multi.failed_count,
            cancelled_count=multi.cancelled_count,
            pending_count=multi.pending_count,
        )
    if multi.results:
        exit_code = min(
            (_wait_item_exit_code(item) for item in multi.results),
            key=lambda code: _WAIT_EXIT_PRECEDENCE[code],
        )
    else:
        exit_code = 4 if multi.timed_out else 1
    return CliOutput(
        OutputKind.MULTI_WAIT,
        multi,
        exit_code=exit_code,
        project_header=proj_header,
        project_source=proj.source,
    )


def _porcelain_wait(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    if args.timeout is not None and not str(args.timeout).strip():
        raise UsageError("timeout must be a non-empty finite positive duration.", code="invalid_duration")
    timeout = _parse_float_duration(args.timeout, default=None, name="timeout")
    if timeout is not None and timeout <= 0.0:
        raise UsageError("timeout_seconds must be finite and > 0 when provided.", code="invalid_timeout")
    interval = _resolve_interval(args.interval, default=0.5)
    targets = list(args.targets or ())
    if not targets and not args.group:
        raise UsageError("wait requires at least one target or --group.", code="empty_targets")

    is_single = not args.group and len(targets) == 1 and targets[0] not in PHASE_HANDLES

    if timeout is not None:
        started_mono = time.monotonic()
        deadline_mono = started_mono + timeout
        rt_root = resolve_runtime_root(ctx)
        working_targets = list(targets)
        last_proj: Any | None = None

        while True:
            setup = run_timed_wait_setup_isolated(
                project_arg=ctx.project_arg,
                runtime_root=rt_root,
                cwd=ctx.cwd,
                env=ctx.env,
                targets=working_targets,
                passthrough_missing=not is_single,
                deadline_mono=deadline_mono,
            )
            if setup.project is not None:
                last_proj = setup.project
                _emit_implicit_project_stderr(last_proj, ctx)
            if setup.status == "timeout":
                return _timed_wait_timeout_output(
                    targets=working_targets,
                    group=args.group,
                    elapsed=max(0.0, time.monotonic() - started_mono),
                    detail=setup.detail,
                    project=last_proj,
                )
            if setup.status == "ambiguous":
                assert setup.ambiguous_error is not None
                picked = _pick_ambiguous_target_with_deadline(
                    setup.ambiguous_error,
                    ctx=ctx,
                    deadline_mono=deadline_mono,
                )
                if picked is None:
                    return _timed_wait_timeout_output(
                        targets=working_targets,
                        group=args.group,
                        elapsed=max(0.0, time.monotonic() - started_mono),
                        detail="timed out waiting for target selection",
                        project=last_proj,
                    )
                sel_idx = setup.ambiguous_index
                if sel_idx is None or not (0 <= sel_idx < len(working_targets)):
                    raise OperationalError(
                        f"Isolated timed-wait setup returned invalid ambiguous selector index: {sel_idx!r}.",
                        code="wait_setup_failed",
                    )
                working_targets[sel_idx] = picked
                continue
            break

        assert setup.project is not None
        proj = setup.project
        if time.monotonic() >= deadline_mono:
            return _timed_wait_timeout_output(
                targets=setup.targets or working_targets,
                group=args.group,
                elapsed=max(0.0, time.monotonic() - started_mono),
                detail="timed out after setup",
                project=proj,
            )
        facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=True)
        return _execute_wait_and_build_output(
            proj=proj,
            rt_root=rt_root,
            facade=facade,
            is_single=is_single,
            group=args.group,
            resolved_targets=list(setup.targets),
            missing_targets=setup.missing_targets,
            pinned_attempts=setup.pinned_attempts or {},
            interval=interval,
            deadline_mono=deadline_mono,
            started_mono=started_mono,
            binding_key=setup.binding_key,
            registry_revision=setup.registry_revision,
            binding_enabled=setup.binding_enabled,
        )

    rt_root = resolve_runtime_root(ctx)
    proj = resolve_project_ctx(ctx)
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=True)
    pinned_attempts: dict[str, str | None] = {}
    missing_targets: list[str] = []

    def _expand_wait_target(raw_target: str, *, passthrough_missing: bool = False) -> list[str]:
        if raw_target in PHASE_HANDLES:
            frozen = collect_frozen_targets(
                proj.shared_root,
                [raw_target],
                runtime_root=rt_root,
                project_id=proj.project_id,
                facade=facade,
                allow_phase_handle=True,
            )
            out_ids: list[str] = []
            for item in frozen:
                tid_val = item.task_id.value
                out_ids.append(tid_val)
                if item.attempt_id is not None and tid_val not in pinned_attempts:
                    pinned_attempts[tid_val] = item.attempt_id.value
            return out_ids
        try:
            return [
                _resolve_read_target(
                    raw_target, shared_root=proj.shared_root, ctx=ctx, project_id=proj.project_id, facade=facade
                )
            ]
        except Exception as exc:
            if passthrough_missing and (
                type(exc).__name__ == "NotFoundError"
                or getattr(exc, "code", None) in {"task_not_found", "target_not_found", "not_found"}
            ):
                if raw_target not in missing_targets:
                    missing_targets.append(raw_target)
                return []
            raise

    resolved_targets: list[str] = []
    seen_targets: set[str] = set()
    for t in targets:
        for tid in _expand_wait_target(t, passthrough_missing=not is_single):
            if tid not in seen_targets:
                seen_targets.add(tid)
                resolved_targets.append(tid)

    return _execute_wait_and_build_output(
        proj=proj,
        rt_root=rt_root,
        facade=facade,
        is_single=is_single,
        group=args.group,
        resolved_targets=resolved_targets,
        missing_targets=missing_targets,
        pinned_attempts=pinned_attempts,
        interval=interval,
    )


def _porcelain_gpus(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    rt_root = resolve_runtime_root(ctx)
    if args.expected_revision is not None and args.expected_revision < 0:
        raise UsageError("--expected-revision must be >= 0.", code="invalid_expected_revision")
    if args.spec is None:
        return CliOutput(OutputKind.GPU_POLICY, show_gpu_policy(rt_root, env=ctx.env))
    gpu_ids, mode = _parse_gpu_spec(args.spec)
    res = set_gpu_policy(
        rt_root,
        gpu_ids,
        mode=mode,  # type: ignore[arg-type]
        expected_revision=args.expected_revision,
        env=ctx.env,
    )
    return CliOutput(OutputKind.GPU_POLICY, res)


def _porcelain_cpus(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    rt_root = resolve_runtime_root(ctx)
    if args.capacity is None:
        return CliOutput(OutputKind.CPU_LANE, show_cpu_lane(rt_root, env=ctx.env))
    try:
        cap = int(args.capacity, 10)
    except ValueError as exc:
        raise UsageError(f"Invalid CPU capacity {args.capacity!r}; expected non-negative integer.") from exc
    if cap < 0:
        raise UsageError("CPU capacity must be >= 0.")
    return CliOutput(OutputKind.CPU_LANE, set_cpu_lane(rt_root, cap, env=ctx.env))


def _notify_scope(args: argparse.Namespace, ctx: CliRuntimeContext) -> tuple[str, str | None, Path | None]:
    if ctx.project_arg is not None and not ctx.project_arg.strip():
        raise UsageError("Explicit --project value cannot be empty.", code="invalid_project_arg")
    scope = args.scope or ("project" if ctx.project_arg is not None else "global")
    if scope == "project":
        proj = resolve_project_ctx(ctx)
        return scope, None if proj.project_id is None else proj.project_id.value, proj.shared_root
    return "global", None, None


def _read_webhook(args: argparse.Namespace, ctx: CliRuntimeContext, *, required: bool) -> tuple[str | None, str | None]:
    raw_wh = getattr(args, "webhook", None)
    if raw_wh is not None:
        return raw_wh, None
    if getattr(args, "webhook_stdin", False):
        line = ctx.stdin.readline(_MAX_WEBHOOK_STDIN_BYTES + 1)
        if len(line) > _MAX_WEBHOOK_STDIN_BYTES:
            raise UsageError("Webhook URL from stdin exceeds 4096 bytes.", code="webhook_too_large")
        stripped = line.strip()
        if not stripped:
            raise UsageError("No webhook URL provided on stdin.", code="missing_webhook")
        return stripped, None
    env_name = getattr(args, "webhook_env", None)
    if env_name is not None:
        if not env_name.strip():
            raise UsageError("Webhook environment variable name must be non-empty.", code="invalid_webhook_env")
        return None, env_name
    if required:
        raise UsageError("Provide --webhook, --webhook-stdin, or --webhook-env.", code="missing_webhook")
    return None, None


def _porcelain_notify_setup(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    scope, pid, _ = _notify_scope(args, ctx)
    webhook, webhook_env = _read_webhook(args, ctx, required=True)
    rt_root = resolve_runtime_root(ctx)
    if webhook_env is not None:
        res = notify_set(
            rt_root,
            scope=scope,
            project_id=pid,
            enabled=True,
            events=args.events or "all",
            include_failure_tail=bool(args.include_failure_tail) if args.include_failure_tail is not None else False,
            webhook_env=webhook_env,
            signing_env=args.secret_env,
            unsigned=bool(getattr(args, "unsigned", False)),
            env=ctx.env,
        )
    else:
        assert webhook is not None
        res = notify_setup(
            rt_root,
            webhook=webhook,
            scope=scope,
            project_id=pid,
            events=args.events or "all",
            include_failure_tail=bool(args.include_failure_tail) if args.include_failure_tail is not None else False,
            signing_env=None if bool(getattr(args, "unsigned", False)) else args.secret_env,
            env=ctx.env,
        )
    return CliOutput(OutputKind.CONFIG, res)


def _porcelain_notify_show(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    _, pid, _ = _notify_scope(args, ctx)
    return CliOutput(OutputKind.CONFIG, notify_show(resolve_runtime_root(ctx), project_id=pid, env=ctx.env))


def _porcelain_notify_set(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    scope, pid, _ = _notify_scope(args, ctx)
    webhook, webhook_env = _read_webhook(args, ctx, required=False)
    res = notify_set(
        resolve_runtime_root(ctx),
        scope=scope,
        project_id=pid,
        events=args.events,
        timeout_seconds=args.timeout_seconds,
        include_failure_tail=args.include_failure_tail,
        webhook=webhook,
        webhook_env=webhook_env,
        signing_env=args.secret_env,
        unsigned=bool(getattr(args, "unsigned", False)),
        env=ctx.env,
    )
    return CliOutput(OutputKind.CONFIG, res)


def _porcelain_notify_reset(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    scope, pid, _ = _notify_scope(args, ctx)
    return CliOutput(
        OutputKind.CONFIG,
        notify_reset(resolve_runtime_root(ctx), scope=scope, project_id=pid, env=ctx.env),
    )


def _porcelain_notify_test(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    _, pid, shared_root = _notify_scope(args, ctx)
    res = notify_test(
        resolve_runtime_root(ctx),
        project_id=pid,
        shared_root=shared_root,
        machine_name=local_machine_name(ctx),
        environ=ctx.env,
    )
    return CliOutput(OutputKind.CONFIG, res)


def _porcelain_notify_enable(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    scope, pid, _ = _notify_scope(args, ctx)
    return CliOutput(
        OutputKind.CONFIG,
        notify_enable(resolve_runtime_root(ctx), scope=scope, project_id=pid, env=ctx.env),
    )


def _porcelain_notify_disable(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    scope, pid, _ = _notify_scope(args, ctx)
    return CliOutput(
        OutputKind.CONFIG,
        notify_disable(resolve_runtime_root(ctx), scope=scope, project_id=pid, env=ctx.env),
    )


def _use(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    rt_root = resolve_runtime_root(ctx)
    ctx_file = saved_context_path(rt_root, env=ctx.env)
    if args.show and args.clear:
        raise UsageError("--show and --clear cannot be combined.", code="conflicting_flags")
    target = select_project_or_path(
        args.use_path, getattr(args, "project", None), cwd=ctx.cwd, env=ctx.env, paths_only=True
    )
    if args.show and target is not None:
        raise UsageError("--show cannot be combined with a project path.", code="conflicting_flags")
    if args.clear:
        if target is not None:
            raise UsageError("--clear cannot be combined with a project path.", code="conflicting_flags")
        cleared = clear_saved_context(rt_root, env=ctx.env)
        return CliOutput(
            OutputKind.CONTEXT,
            {
                "action": "clear",
                "shared_root": None,
                "project_id": None,
                "updated_at": None,
                "cleared": cleared,
                "path": str(ctx_file),
            },
        )
    if target and not args.show:
        save_context(rt_root, target, invocation_cwd=ctx.cwd, env=ctx.env)
        saved = load_saved_context(rt_root, env=ctx.env)
        assert saved is not None
        return CliOutput(
            OutputKind.CONTEXT,
            {
                "action": "set",
                "shared_root": saved.shared_root,
                "project_id": saved.project_id,
                "updated_at": saved.updated_at,
                "cleared": False,
                "path": str(ctx_file),
            },
            quiet_lines=(saved.shared_root,),
        )
    saved = load_saved_context(rt_root, env=ctx.env)
    return CliOutput(
        OutputKind.CONTEXT,
        {
            "action": "show",
            "shared_root": None if saved is None else saved.shared_root,
            "project_id": None if saved is None else saved.project_id,
            "updated_at": None if saved is None else saved.updated_at,
            "cleared": False,
            "path": str(ctx_file),
        },
        quiet_lines=() if saved is None else (saved.shared_root,),
    )


def _completion(args: argparse.Namespace, ctx: CliRuntimeContext) -> int:
    ctx.stdout.write(render_completion_script(args.shell))
    ctx.stdout.flush()
    return 0


def _complete(args: argparse.Namespace, ctx: CliRuntimeContext) -> int:
    cword = None if args.cword < 0 else args.cword
    candidates = complete_tokens(args.words, cword=cword, parser=build_parser())
    if candidates:
        ctx.stdout.write("\n".join(candidates) + "\n")
        ctx.stdout.flush()
    return 0


HANDLERS: Mapping[str, HandlerFn] = {
    "porcelain_up": _porcelain_up,
    "porcelain_down": _porcelain_down,
    "porcelain_status": _porcelain_status,
    "porcelain_doctor": _porcelain_doctor,
    "porcelain_ps": _porcelain_ps,
    "porcelain_queue": _porcelain_queue,
    "porcelain_history": _porcelain_history,
    "porcelain_run": _porcelain_run,
    "porcelain_clone": _porcelain_clone,
    "porcelain_logs": _porcelain_logs,
    "porcelain_show": _porcelain_show,
    "porcelain_why": _porcelain_why,
    "porcelain_cancel": _porcelain_cancel,
    "porcelain_retry": _porcelain_retry,
    "porcelain_wait": _porcelain_wait,
    "porcelain_gpus": _porcelain_gpus,
    "porcelain_cpus": _porcelain_cpus,
    "porcelain_notify_setup": _porcelain_notify_setup,
    "porcelain_notify_show": _porcelain_notify_show,
    "porcelain_notify_set": _porcelain_notify_set,
    "porcelain_notify_reset": _porcelain_notify_reset,
    "porcelain_notify_test": _porcelain_notify_test,
    "porcelain_notify_enable": _porcelain_notify_enable,
    "porcelain_notify_disable": _porcelain_notify_disable,
    "use": _use,
    "completion": _completion,
    "__complete": _complete,
}

__all__ = ("HANDLERS",)
