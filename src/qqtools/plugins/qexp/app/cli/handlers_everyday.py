"""Thin routing handlers for all 27 Everyday CLI commands."""

from __future__ import annotations

import argparse
import io
import os
import posixpath
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from ...kernel import GroupName, MachineName, PlacementMode, RuntimeId, TaskId, TaskPlacement, ValidationError
from ...machine import MachineIdentity, ProjectRegistry
from ...projections.coverage import CoverageState
from ..commands.admin_ops import repair_agent_diagnostics, repair_project
from ..commands.context import (
    PHASE_HANDLES,
    clear_saved_context,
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
from ..commands.setup_lifecycle import execute_down, execute_up, plan_up, register_project
from ..commands.submission import clone_task, submit_tasks
from ..commands.task_ops import ALLOWED_PHASE_HANDLES_BY_COMMAND, cancel_tasks, collect_frozen_targets, retry_tasks
from ..commands.wait_logs import read_task_log_tail_lines, stream_task_logs, wait_for_task, wait_for_tasks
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
    write_advisory_stderr,
)
from .io_ux import ask_yes_no, is_interactive_tty, pick_ambiguous_target
from .output import CliOutput, OutputKind, render
from .parser import build_parser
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
    if val < 0:
        raise UsageError(f"{name} must be non-negative, got {raw!r}.", code="invalid_duration")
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
    parts = [item.strip() for item in text.split(",") if item.strip()]
    if not parts:
        raise UsageError(f"Invalid GPU spec {raw!r}; expected comma-separated integers, 'all', or 'none'.")
    try:
        return tuple(int(p, 10) for p in parts), "explicit"
    except ValueError as exc:
        raise UsageError(f"Invalid GPU spec {raw!r}; expected comma-separated integers, 'all', or 'none'.") from exc


def _parse_workers_delta(
    raw: str | None,
    *,
    group: str | None,
    current_machine: str | None = None,
) -> dict[str, dict[str, Any]]:
    if raw is None:
        return {}
    if group is None:
        raise UsageError("--workers requires --group.", code="workers_without_group")
    text = raw.strip()
    if text == "@all":
        return {}
    names = [item.strip() for item in text.split(",") if item.strip()]
    if not names:
        raise UsageError(f"Invalid --workers value {raw!r}; expected comma-separated machines or '@all'.")
    delta: dict[str, dict[str, Any]] = {}
    for name in names:
        resolved_name = current_machine if name == "current" and current_machine else name
        try:
            mach = MachineName(resolved_name).value
        except ValidationError as exc:
            raise UsageError(f"Invalid worker machine name {name!r}: {exc.message}", code="invalid_workers") from exc
        delta[mach] = {"scheduling_role": "primary", "gpu_limit_gpus": None}
    return delta


def _emit_implicit_project_stderr(proj: Any, ctx: CliRuntimeContext) -> None:
    if proj.source in _IMPLICIT_SOURCES and not ctx.project_notice_emitted:
        write_advisory_stderr(ctx.stderr, format_project_line(_project_root_label(proj), proj.source, cwd=ctx.cwd))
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
        hdr = format_project_line(output.project_header, output.project_source, cwd=ctx.cwd)
        rendered = f"{hdr}\n{rendered}" if rendered else hdr
    return WatchFrame(payload=output.payload, rendered_human=rendered, terminal=False)


def _porcelain_up(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    if args.adopt_existing and not args.path:
        raise UsageError(
            "--adopt-existing requires a single explicit project path.",
            code="invalid_adopt_scope",
        )
    rt_root = resolve_runtime_root(ctx)
    target = args.path or ctx.project_arg or str(ctx.cwd)
    plan = plan_up(rt_root, target, machine_name=args.up_machine, env=ctx.env)
    if plan.init_project and not args.init:
        raise OperationalError(
            f"Project is not initialized at {plan.project.project_root}.",
            code="project_not_initialized",
            remediation=(RemediationStep("Initialize and bring up", f"qexp up --init {plan.project.project_root}"),),
        )
    if plan.steps and not ctx.yes:
        prompt = f"Bring up {plan.project.project_root} ({', '.join(plan.steps)})?"
        if not ask_yes_no(
            prompt, yes=ctx.yes, no_input=ctx.no_input, stdin=ctx.stdin, stderr=ctx.stderr, activity=ctx.activity
        ):
            raise UsageError("Aborted by user.", code="cancelled_by_user")
    if args.adopt_existing and plan.register_project and not plan.init_project:
        register_project(
            rt_root,
            plan.project.shared_root,
            enabled=True,
            machine_name=args.up_machine,
            allow_supersede=True,
            env=ctx.env,
        )
    res = execute_up(rt_root, target, machine_name=args.up_machine, timeout_seconds=5.0, env=ctx.env)
    exit_code = 0 if res.outcome in {"ready", "planned"} else 1
    return CliOutput(OutputKind.PROJECT_UP, res, exit_code=exit_code, stderr_lines=res.warnings)


def _porcelain_down(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    rt_root = resolve_runtime_root(ctx)
    explicit = args.path or ctx.project_arg
    proj = resolve_project_ctx(ctx, explicit_path=explicit) if explicit is not None else resolve_project_ctx(ctx)
    res = execute_down(rt_root, proj.shared_root, wait=bool(args.wait), stop_agent=bool(args.stop_agent), env=ctx.env)
    exit_code = 0 if res.outcome in {"stopped", "drained", "disabled"} else 1
    return CliOutput(OutputKind.PROJECT_DOWN, res, exit_code=exit_code, stderr_lines=res.warnings)


def _resolve_local_status_binding(ctx: CliRuntimeContext, *, explicit: str | None) -> Any | None:
    try:
        paths = resolve_machine_paths(ctx)
        snap = ProjectRegistry(paths).load_snapshot()
    except (OperationalError, OSError, ValueError):
        if explicit is not None:
            raise
        return None
    if explicit is not None:
        exp_norm = posixpath.normpath(
            explicit if os.path.isabs(explicit) else os.path.join(os.fspath(ctx.cwd), explicit)
        )
        for binding in snap.bindings:
            root_norm = posixpath.normpath(binding.shared_root)
            proj_dir = root_norm[:-6] if root_norm.endswith("/.qexp") else root_norm
            if explicit == binding.project_id.value or exp_norm in {root_norm, proj_dir}:
                return binding
        raise OperationalError(f"Project {explicit!r} is not registered locally.", code="project_not_registered")
    cwd_norm = posixpath.normpath(os.fspath(ctx.cwd))
    best: tuple[int, Any] | None = None
    for binding in snap.bindings:
        root_norm = posixpath.normpath(binding.shared_root)
        proj_dir = root_norm[:-6] if root_norm.endswith("/.qexp") else root_norm
        if cwd_norm == proj_dir or cwd_norm.startswith(proj_dir.rstrip("/") + "/"):
            score = len(proj_dir)
            if best is None or score > best[0]:
                best = (score, binding)
    return None if best is None else best[1]


def _porcelain_status(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    facade = make_query_facade(ctx, process_wide=True)
    rt_root = resolve_runtime_root(ctx)
    view = inspect_machine_status(facade, runtime_root=rt_root)
    explicit_project = ctx.project_arg is not None
    scope = "project" if explicit_project else "machine"
    binding = _resolve_local_status_binding(ctx, explicit=ctx.project_arg)
    project_obj: dict[str, Any] | None = None
    proj_ready = True
    proj_reason: str | None = None
    if binding is not None:
        res_view = inspect_reservations(facade, runtime_root=rt_root)
        pid = binding.project_id.value
        project_obj = {
            "project_id": pid,
            "shared_root": binding.shared_root,
            "binding_generation": binding.binding_generation.value,
            "enabled": binding.enabled,
            "held_gpu_ids": list(res_view.by_project_gpus.get(pid, ())),
            "held_cpu_slots": res_view.by_project_cpus.get(pid, 0),
            "capacity_uncertain": res_view.capacity_uncertain,
            "backpressure_active": res_view.backpressure_active,
        }
        proj_ready = bool(binding.enabled and not res_view.capacity_uncertain and not res_view.backpressure_active)
        if not binding.enabled:
            proj_reason = "project_disabled"
        elif res_view.capacity_uncertain:
            proj_reason = "capacity_uncertain"
        elif res_view.backpressure_active:
            proj_reason = "backpressure_active"

    machine_ready = bool(view.healthy and view.agent_running and view.lifecycle_state == "ACTIVE")
    exit_code = 0
    check_verdict: dict[str, Any] | None = None
    if args.check:
        ready = bool(machine_ready and proj_ready) if scope == "project" else machine_ready
        exit_code = 0 if ready else 1
        if ready:
            reason = "ready"
        elif not view.agent_running:
            reason = "agent_not_running"
        elif view.lifecycle_state != "ACTIVE":
            reason = "agent_not_active"
        elif scope == "project" and proj_reason is not None:
            reason = proj_reason
        elif any(getattr(r, "code", r) == "backpressure_active" for r in getattr(view, "reasons", ())):
            reason = "backpressure_active"
        elif not view.healthy:
            reason = "machine_unhealthy"
        else:
            reason = "project_not_ready"
        check_verdict = {"passed": ready, "reason": reason}

    payload: dict[str, Any] = {
        **view.to_dict(),
        "kind": "status",
        "scope": scope,
        "check": check_verdict,
    }
    if project_obj is not None:
        payload["project"] = project_obj
    return CliOutput(OutputKind.MACHINE_STATUS, payload, exit_code=exit_code)


def _porcelain_doctor(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    rt_root = resolve_runtime_root(ctx)
    explicit = args.path or ctx.project_arg
    if args.fix:
        if not ctx.is_tty or ctx.no_input or not is_interactive_tty(stdin=ctx.stdin, stdout=ctx.stderr):
            raise UsageError(
                "doctor --fix requires an interactive TTY confirmation.",
                code="confirmation_required",
            )
        if explicit is None:
            if not ask_yes_no(
                "Apply safe repairs for local machine?",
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
            return CliOutput(
                OutputKind.MACHINE_DOCTOR,
                {"doctor": mview.to_dict(), "repair": repair_res},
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
        proj = resolve_project_ctx(ctx, explicit_path=explicit, require_explicit=True)
        repair_res = repair_project(proj.shared_root, actor=local_actor(ctx), machine_name=local_machine_name(ctx))
        facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=False)
        view = inspect_project_doctor(facade, shared_root=proj.shared_root, runtime_root=rt_root)
        return CliOutput(
            OutputKind.PROJECT_DOCTOR,
            {"doctor": view.to_dict(), "repair": repair_res},
            exit_code=0 if view.healthy else 1,
            project_header=_project_root_label(proj),
            project_source=proj.source,
        )

    facade = make_query_facade(ctx, process_wide=True)
    if explicit is not None:
        diag_res = resolve_doctor_project_root(explicit_path=explicit, cwd=ctx.cwd, runtime_root=rt_root, env=ctx.env)
        assert diag_res is not None
        diag_root, diag_source = diag_res
        view = inspect_project_doctor(facade, shared_root=diag_root, runtime_root=rt_root)
        proj_label = os.fspath(diag_root.parent if diag_root.name == ".qexp" else diag_root)
        return CliOutput(
            OutputKind.PROJECT_DOCTOR,
            view,
            exit_code=0 if view.healthy else 1,
            project_header=proj_label,
            project_source=diag_source,
        )
    mview = inspect_machine_doctor(facade, runtime_root=rt_root)
    diag_res = resolve_doctor_project_root(explicit_path=None, cwd=ctx.cwd, runtime_root=rt_root, env=ctx.env)
    if diag_res is not None:
        diag_root, diag_source = diag_res
        pview = inspect_project_doctor(facade, shared_root=diag_root, runtime_root=rt_root)
        combined = {**mview.to_dict(), "project": pview.to_dict()}
        proj_label = os.fspath(diag_root.parent if diag_root.name == ".qexp" else diag_root)
        return CliOutput(
            OutputKind.MACHINE_DOCTOR,
            combined,
            exit_code=0 if (mview.healthy and pview.healthy) else 1,
            project_header=proj_label,
            project_source=diag_source,
        )
    return CliOutput(OutputKind.MACHINE_DOCTOR, mview, exit_code=0 if mview.healthy else 1)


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
            snap = ProjectRegistry(paths).load_snapshot()
            page_bindings = snap.bindings[offset : offset + limit]
            projects = [
                build_ps_summary(facade, shared_root=Path(b.shared_root), group=args.group).to_dict()
                for b in page_bindings
            ]
            next_cursor = str(offset + limit) if (offset + limit) < len(snap.bindings) else None
            return CliOutput(
                OutputKind.SUMMARY,
                {
                    "projects": projects,
                    "total_projects": len(snap.bindings),
                    "next_cursor": next_cursor,
                    "has_more": next_cursor is not None,
                },
            )

        if args.watch:
            interval = _parse_float_duration(args.interval, default=2.0, name="interval") or 2.0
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
        summary = build_ps_summary(facade, shared_root=proj.shared_root, group=args.group)
        return CliOutput(
            OutputKind.SUMMARY,
            summary,
            project_header=_project_root_label(proj),
            project_source=proj.source,
        )

    if args.watch:
        interval = _parse_float_duration(args.interval, default=2.0, name="interval") or 2.0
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
    proj = resolve_project_ctx(ctx)
    rt_root = resolve_runtime_root(ctx)
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=True)
    implicit = proj.source in _IMPLICIT_SOURCES

    def _sample() -> CliOutput:
        view = build_queue_view(
            facade,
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
        interval = _parse_float_duration(args.interval_seconds, default=2.0, name="interval") or 2.0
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
    proj = resolve_project_ctx(ctx)
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=True)
    page = build_history_page(
        facade,
        shared_root=proj.shared_root,
        phase=args.phase,
        group=args.group,
        limit=args.page_size or 20,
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


def _porcelain_run(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    _validate_submission_cli_options(args, ctx, is_clone=False)
    proj = resolve_project_ctx(ctx, manifest_path=args.manifest_file)
    _emit_implicit_project_stderr(proj, ctx)
    rt_root = resolve_runtime_root(ctx)
    machine = proj.machine_name.value if proj.machine_name is not None else local_machine_name(ctx)
    actor = local_actor(ctx, machine_name=machine)
    submitting_rid = _local_runtime_id(ctx)
    env_map = _parse_env_pairs(args.env_assignments)
    pos_intent = "front" if args.front else "back"
    ov_gpus, ov_cpus = _normalize_lane_overrides(bool(args.cpu), args.gpus, args.cpus)

    if args.manifest_file:
        manifest_path = args.manifest_file[0] if isinstance(args.manifest_file, (list, tuple)) else args.manifest_file
        parsed = parse_manifest_file(
            manifest_path,
            group_name=args.group if args.group is not None else UNSET,
            requested_gpus=ov_gpus,
            requested_cpus=ov_cpus,
            working_directory=args.cwd if args.cwd is not None else UNSET,
            live_progress=args.live_progress_override if args.live_progress_override is not None else UNSET,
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
            override_place, raw_place_intent = _submission_placement(args, group=args.group, current_machine=machine)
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
        facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=False)
        deps = tuple(
            _resolve_read_target(d, shared_root=proj.shared_root, ctx=ctx, project_id=proj.project_id, facade=facade)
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
    worker_delta = _parse_workers_delta(args.workers, group=eff_group, current_machine=machine)
    if worker_delta:
        merged_delta = dict(req.worker_delta)
        merged_delta.update(worker_delta)
        req = replace(
            req,
            worker_delta=merged_delta,
            expected_active_workers=tuple(sorted(worker_delta.keys())),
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
    )
    act_failed = bool(res.activation and res.activation.get("activation_failed"))
    exit_code = 0 if (res.outcome in {"committed", "preview"} and not act_failed) else 1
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
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=False)
    src_tid = _resolve_write_target(
        args.target, shared_root=proj.shared_root, ctx=ctx, project_id=proj.project_id, facade=facade
    )
    cmd = list(args.argv or ())
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    group_val: Any = None if args.no_group else (args.group if args.group is not None else UNSET)
    worker_delta: dict[str, dict[str, Any]] = {}
    if args.workers:
        if args.no_group:
            raise UsageError("--workers cannot be combined with --no-group.", code="workers_without_group")
        if args.group is not None:
            worker_delta = _parse_workers_delta(args.workers, group=args.group, current_machine=machine)
        else:
            src_task = facade.project_reader(proj.shared_root).read_task(TaskId(src_tid), ensure_durable=False)
            if src_task is None or src_task.group_name is None:
                raise UsageError("--workers requires a group.", code="workers_without_group")
            worker_delta = _parse_workers_delta(args.workers, group=src_task.group_name.value, current_machine=machine)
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
            _resolve_write_target(d, shared_root=proj.shared_root, ctx=ctx, project_id=proj.project_id, facade=facade)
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
        env=env_override,
        inherit_mode=args.inherit_env if args.inherit_env is not None else UNSET,
        live_progress=args.live_progress_override if args.live_progress_override is not None else UNSET,
        depends_on_task_ids=deps,
        priority="front" if args.front else UNSET,
        placement=placement,
        create_group=bool(args.group),
        worker_delta=worker_delta or None,
        idempotency_key=args.idempotency_key,
        submitting_machine=machine,
        submission_env=ctx.env,
        submitting_runtime_id=submitting_rid,
        dry_run=bool(args.dry_run),
        activate=not bool(args.no_activate),
        disclosure_stream=ctx.stderr,
    )
    act_failed = bool(res.activation and res.activation.get("activation_failed"))
    exit_code = 0 if (res.outcome in {"committed", "preview"} and not act_failed) else 1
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
    interval = _parse_float_duration(args.interval, default=0.5, name="interval") or 0.5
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
        if log_probe.reason is not None and log_probe.reason.code in {"log_not_found", "log_unreadable"}:
            ctx.stderr.write(f"qexp logs: no log available for {tid} ({log_probe.reason.code}).\n")
            ctx.stderr.flush()
            return 1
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
        interval = _parse_float_duration(args.interval, default=2.0, name="interval") or 2.0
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
                tracked_eta = eta_tracker.update(obs_dict, attempt_id=att_id)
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
    tail_bytes = max(4096, (args.tail or 10) * 256)
    view = build_task_why(facade, tid, shared_root=proj.shared_root, failure_log_tail_bytes=tail_bytes)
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


def _porcelain_cancel(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx)
    rt_root = resolve_runtime_root(ctx)
    selectors = list(args.targets or ())
    if not selectors:
        if args.all or args.group:
            selectors = ["@active"]
        else:
            raise UsageError("cancel requires at least one target, --group, or --all.", code="empty_targets")
    _validate_supersede_scope(
        selectors, group=args.group, all_flag=bool(args.all), supersede_attempt=args.supersede_attempt
    )
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=False)
    frozen = collect_frozen_targets(
        proj.shared_root,
        selectors,
        runtime_root=rt_root,
        project_id=proj.project_id,
        facade=facade,
        allowed_phase_handles=ALLOWED_PHASE_HANDLES_BY_COMMAND["cancel"],
    )
    frozen = _filter_frozen_by_group(frozen, args.group, shared_root=proj.shared_root, facade=facade)
    if not frozen:
        raise OperationalError("No matching tasks found to cancel.", code="task_not_found")
    if args.supersede_attempt is not None and len(frozen) != 1:
        raise UsageError("--supersede-attempt must match exactly one task.", code="invalid_supersede_scope")
    bulk_scope = (
        bool(args.all) or bool(args.group) or len(selectors) > 1 or any(sel in _BULK_HANDLES for sel in selectors)
    )
    needs_confirm = (
        bulk_scope
        or len(frozen) > 1
        or any(
            item.phase in {"running", "starting"} or item.attempt_id is not None or item.fencing_token is not None
            for item in frozen
        )
    )
    if needs_confirm and not ctx.yes:
        if not ask_yes_no(
            f"Cancel {len(frozen)} task(s)?",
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
        actor=local_actor(ctx),
        runtime_root=rt_root,
    )
    return CliOutput(
        OutputKind.BATCH_MUTATION,
        res,
        exit_code=_batch_exit_code(res),
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _porcelain_retry(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx)
    rt_root = resolve_runtime_root(ctx)
    selectors = list(args.targets or ())
    if not selectors:
        if args.group:
            selectors = ["@failed"]
        else:
            raise UsageError("retry requires at least one target or --group.", code="empty_targets")
    _validate_supersede_scope(selectors, group=args.group, all_flag=False, supersede_attempt=args.supersede_attempt)
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=False)
    frozen = collect_frozen_targets(
        proj.shared_root,
        selectors,
        runtime_root=rt_root,
        project_id=proj.project_id,
        facade=facade,
        allowed_phase_handles=ALLOWED_PHASE_HANDLES_BY_COMMAND["retry"],
    )
    frozen = _filter_frozen_by_group(frozen, args.group, shared_root=proj.shared_root, facade=facade)
    if not frozen:
        raise OperationalError("No matching tasks found to retry.", code="task_not_found")
    if args.supersede_attempt is not None and len(frozen) != 1:
        raise UsageError("--supersede-attempt must match exactly one task.", code="invalid_supersede_scope")
    if len(frozen) > 1 and not ctx.yes:
        if not ask_yes_no(
            f"Retry {len(frozen)} task(s)?",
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
        actor=local_actor(ctx),
        runtime_root=rt_root,
    )
    accepted_ids = tuple(item.task_id.value for item in res.items if item.status == "applied")
    return CliOutput(
        OutputKind.BATCH_MUTATION,
        res,
        exit_code=_batch_exit_code(res),
        project_header=_project_root_label(proj),
        project_source=proj.source,
        quiet_lines=accepted_ids,
    )


def _porcelain_wait(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx)
    rt_root = resolve_runtime_root(ctx)
    timeout = _parse_float_duration(args.timeout, default=None, name="timeout")
    interval = _parse_float_duration(args.interval, default=0.5, name="interval") or 0.5
    targets = list(args.targets or ())
    if not targets and not args.group:
        raise UsageError("wait requires at least one target or --group.", code="empty_targets")
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=True)

    pinned_attempts: dict[str, str | None] = {}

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
                return [raw_target]
            raise

    if not args.group and len(targets) == 1 and targets[0] not in PHASE_HANDLES:
        tid = _expand_wait_target(targets[0])[0]
        res = wait_for_task(
            tid,
            shared_root=proj.shared_root,
            runtime_root=rt_root,
            timeout_seconds=timeout,
            poll_interval_seconds=interval,
            facade=facade,
            attempt_id=pinned_attempts.get(tid),
        )
        exit_code = _wait_item_exit_code(res)
        return CliOutput(
            OutputKind.TASK_WAIT,
            res,
            exit_code=exit_code,
            project_header=_project_root_label(proj),
            project_source=proj.source,
        )

    resolved_targets: list[str] = []
    seen_targets: set[str] = set()
    for t in targets:
        for tid in _expand_wait_target(t, passthrough_missing=True):
            if tid not in seen_targets:
                seen_targets.add(tid)
                resolved_targets.append(tid)
    if not args.group and not resolved_targets:
        from ..commands.models import MultiWaitResult

        empty_multi = MultiWaitResult(
            results=(),
            all_terminal=True,
            timed_out=False,
            elapsed_seconds=0.0,
        )
        return CliOutput(
            OutputKind.MULTI_WAIT,
            empty_multi,
            exit_code=0,
            project_header=_project_root_label(proj),
            project_source=proj.source,
        )
    multi = wait_for_tasks(
        resolved_targets,
        shared_root=proj.shared_root,
        runtime_root=rt_root,
        group=args.group,
        timeout_seconds=timeout,
        poll_interval_seconds=interval,
        facade=facade,
        pinned_attempts=pinned_attempts or None,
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
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _porcelain_gpus(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    rt_root = resolve_runtime_root(ctx)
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
    scope = args.scope or ("project" if ctx.project_arg else "global")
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
    if env_name:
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
        )
    return CliOutput(OutputKind.CONFIG, res)


def _porcelain_notify_show(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    _, pid, _ = _notify_scope(args, ctx)
    return CliOutput(OutputKind.CONFIG, notify_show(resolve_runtime_root(ctx), project_id=pid))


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
    )
    return CliOutput(OutputKind.CONFIG, res)


def _porcelain_notify_reset(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    scope, pid, _ = _notify_scope(args, ctx)
    return CliOutput(OutputKind.CONFIG, notify_reset(resolve_runtime_root(ctx), scope=scope, project_id=pid))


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
    return CliOutput(OutputKind.CONFIG, notify_enable(resolve_runtime_root(ctx), scope=scope, project_id=pid))


def _porcelain_notify_disable(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    scope, pid, _ = _notify_scope(args, ctx)
    return CliOutput(OutputKind.CONFIG, notify_disable(resolve_runtime_root(ctx), scope=scope, project_id=pid))


def _use(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    rt_root = resolve_runtime_root(ctx)
    ctx_file = saved_context_path(rt_root)
    if args.show and args.clear:
        raise UsageError("--show and --clear cannot be combined.", code="conflicting_flags")
    target = args.project if hasattr(args, "project") and args.project is not None else args.use_path
    if args.clear:
        cleared = clear_saved_context(rt_root)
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
        save_context(rt_root, target, invocation_cwd=ctx.cwd)
        saved = load_saved_context(rt_root)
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
    saved = load_saved_context(rt_root)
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
