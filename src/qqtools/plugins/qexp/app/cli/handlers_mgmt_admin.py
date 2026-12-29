"""Thin routing handlers for all 72 Management and Admin CLI commands."""

from __future__ import annotations

import argparse
import os
import shlex
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ...agent.telemetry import TelemetryReader, VerifiedProcessIdentity
from ...kernel import (
    TERMINAL_TASK_PHASES,
    Digest,
    GroupName,
    Incarnation,
    MachineName,
    OperationId,
    PlacementMode,
    QexpError,
    ReasonRef,
    TaskId,
    TaskPlacement,
    ValidationError,
    format_utc_seconds,
)
from ...machine import (
    AgentLifecycleStore,
    CapacityLedger,
    MachineConfigStore,
    ProjectRegistry,
    RecoveryStore,
    SharedPrecheckOutcome,
    SharedRetirementEvidence,
    diagnose_machine_identity,
)
from ...project import GroupObservationPolicy, ProjectStore, SuccessorPrecheckRequest
from ...projections.coverage import CoverageState
from ...projections.dependencies.index import read_task_depends_on_blob
from ...storage import os_env
from ...storage.codec import canonical_json_digest
from ...storage.mount_qual import _validate_probe_run_id
from ..commands.activation import restart_local_agent, start_local_agent, stop_local_agent
from ..commands.admin_ops import (
    admin_upgrade_action,
    assess_cleanup_eligibility,
    audit_repair_project,
    clean_project,
    observe_local_clock,
    preview_retire_machine,
    qualify_mount,
    rebind_project,
    repair_agent_diagnostics,
    repair_project,
    retire_machine,
    unstick_attempt,
    validate_clean_waivers,
)
from ..commands.context import cli_project_path, load_saved_context, resolve_target
from ..commands.group_ops import (
    cancel_group_with_outcome,
    create_group,
    drain_group_worker,
    pause_group,
    remove_group_worker,
    resume_group,
    resume_group_worker,
    retry_group,
    set_group_config,
    set_group_worker,
    wake_group,
)
from ..commands.machine_ctl import (
    notify_show,
    reset_project_config,
    set_agent_config,
    set_agent_name,
    set_idle_job_config,
    set_project_config,
    show_agent_config,
    show_idle_job_config,
)
from ..commands.models import UNSET, BatchMutationResult, OperationalError, RemediationStep, UsageError
from ..commands.setup_lifecycle import (
    drain_project,
    init_agent_runtime,
    init_project,
    register_project_detailed,
    register_projects_from_pool,
    remove_project,
    set_project_enabled_outcome,
)
from ..commands.task_ops import (
    ALLOWED_PHASE_HANDLES_BY_COMMAND,
    _summarize_batch,
    collect_frozen_targets,
    edit_task_dependencies,
    expedite_tasks,
    gather_tasks,
    move_tasks,
    pause_tasks,
    resume_tasks,
    set_task_placement,
    ungather_tasks,
)
from ..progress.policy import show_progress_policy
from ..queries import (
    inspect_agent_status,
    inspect_binding,
    inspect_diagnostics,
    inspect_operation,
    inspect_project_status,
    inspect_ready_index,
    inspect_reservations,
    inspect_task,
    inspect_upgrade_status,
    list_group_workers,
    list_machines,
    list_task_attempts,
    list_tasks,
    list_tasks_page,
    machine_detail,
    read_task_log_range,
    show_group,
    show_task_attempt,
    verify_integrity,
)
from ..queries.agent_health import inspect_startup_faults
from ..queries.groups import list_groups_page
from ..queries.summary import _enrich_ps_rows
from ..queries.tasks import enrich_task_list_records
from .dispatch import (
    CliRuntimeContext,
    HandlerFn,
    local_actor,
    local_machine_name,
    make_query_facade,
    resolve_machine_paths,
    resolve_project_ctx,
    resolve_runtime_root,
    runtime_root_cli_flag,
    select_project_or_path,
)
from .output import CliOutput, OutputKind
from .output.views_task import _normalize_task_field
from .parser import TASK_LIST_FIELDS, selector_kind

_SECTION_MAP: Mapping[str, str] = {
    "lease": "lease",
    "progress": "progress",
    "launch-handoff": "launch_handoff",
    "launch_handoff": "launch_handoff",
}
_CONFIG_SECTION_OPTIONS: Mapping[str, tuple[tuple[str, str], ...]] = {
    "progress": (("interval_seconds", "--interval"),),
    "launch_handoff": (("timeout_seconds", "--timeout"),),
    "lease": (
        ("ttl_seconds", "--ttl"),
        ("renew_interval_seconds", "--renew-interval"),
        ("max_clock_skew_seconds", "--max-clock-skew"),
        ("clock_observation_max_age_seconds", "--clock-observation-max-age"),
        ("clock_provider_margin_seconds", "--clock-provider-margin"),
        ("renewal_commit_margin_seconds", "--renewal-commit-margin"),
        ("clock_provider_priority", "--clock-provider-priority"),
    ),
}
_OBS_REASON_CODES: frozenset[str] = frozenset(
    {"coverage_unverified", "observation_unavailable", "index_unavailable", "index_not_ready", "search_incomplete"}
)


def _batch_exit(res: BatchMutationResult) -> int:
    if any(item.reason is not None and item.reason.code in _OBS_REASON_CODES for item in res.items):
        return 6
    if res.aborted or res.failed_count > 0 or res.conflict_count > 0 or res.skipped_count > 0:
        return 1
    return 0


def _project_root_label(proj: Any) -> str:
    return str(proj.project_root)


def _parse_int_opt(raw: object, *, default: int, name: str, max_value: int | None = None) -> int:
    if raw is None:
        return default
    try:
        val = int(str(raw), 10)
    except ValueError as exc:
        raise UsageError(f"Invalid integer for {name}: {raw!r}.", code="invalid_integer") from exc
    if val < 1 or (max_value is not None and val > max_value):
        bound = f"between 1 and {max_value}" if max_value is not None else ">= 1"
        raise UsageError(f"{name} must be {bound}.", code="invalid_argument")
    return val


def _validate_cli_id(cls: Any, value: str) -> Any:
    try:
        return cls(value)
    except ValidationError as exc:
        raise UsageError(exc.message, code=exc.code or "invalid_argument") from exc


def _retire_plan_id(
    *,
    project_id: str,
    machine_name: str,
    generation: str,
    expected_revision: Any = None,
    inventory_digest: str | None = None,
) -> str:
    return canonical_json_digest(
        {
            "project_id": project_id,
            "machine_name": machine_name,
            "registration_generation": generation,
            "expected_revision": expected_revision,
            "inventory_digest": inventory_digest,
        }
    )[:16]


def _parse_utc_timestamp(raw: str | None) -> datetime | None:
    if not raw:
        return None
    text = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def _parse_older_than_seconds(raw: object) -> int:
    if raw is None:
        return 30 * 86400
    if isinstance(raw, int):
        return raw
    text = str(raw).strip()
    if text.endswith("d"):
        return int(text[:-1], 10) * 86400
    if text.endswith("h"):
        return int(text[:-1], 10) * 3600
    if text.endswith("m"):
        return int(text[:-1], 10) * 60
    if text.endswith("s"):
        return int(text[:-1], 10)
    return int(text, 10)


def _collect_clean_candidates(
    proj: Any, args: argparse.Namespace, ctx: CliRuntimeContext
) -> tuple[list[str], str, str | None]:
    raw_limit = getattr(args, "limit", None)
    limit = 100 if raw_limit is None else int(raw_limit)
    if limit < 1:
        raise UsageError("--limit must be >= 1.", code="invalid_argument")
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=bool(args.dry_run))
    if args.task_id is not None:
        if args.older_than is not None:
            raise UsageError(
                "--task-id and --older-than cannot be combined; omit --older-than for exact-ID cleanup.",
                code="invalid_argument",
            )
        task_id = str(args.task_id).strip()
        if not task_id:
            raise UsageError("--task-id must be a non-empty identifier.", code="invalid_argument")
        _validate_cli_id(TaskId, task_id)
        tview = inspect_task(facade, task_id, shared_root=proj.shared_root, enable_pull=False)
        cov_state = tview.coverage.state.value
        if cov_state != "verified":
            return [], cov_state, None
        return ([task_id] if tview.phase in TERMINAL_TASK_PHASES else []), cov_state, None
    older_s = _parse_older_than_seconds("30d" if args.older_than is None else args.older_than)
    now_dt = datetime.now(timezone.utc)
    cutoff_utc = format_utc_seconds(now_dt - timedelta(seconds=older_s)) if older_s > 0 else None
    obs = facade.observation_query_store(proj.shared_root)
    candidates: list[str] = []
    cov_state = "verified"
    cursor: str | None = None
    while len(candidates) < limit:
        page = obs.list_tasks(group=args.group, page_size=min(max(limit, 50), 1000), cursor=cursor)
        if page.coverage.state.value != "verified":
            cov_state = page.coverage.state.value
        for row in page.items:
            if row.phase not in TERMINAL_TASK_PHASES:
                continue
            ts = _parse_utc_timestamp(row.phase_changed_at or row.created_at)
            if older_s > 0 and ts is not None and (now_dt - ts).total_seconds() < older_s:
                continue
            candidates.append(row.task_id)
            if len(candidates) >= limit:
                break
        if not page.has_more or page.next_cursor is None:
            break
        cursor = page.next_cursor
    return candidates, cov_state, cutoff_utc


def _resolve_cli_path(raw: str, ctx: CliRuntimeContext) -> str:
    return str(cli_project_path(raw, invocation_cwd=ctx.cwd, env=ctx.env, allow_parent=True))


def _registry_selector(raw: str, ctx: CliRuntimeContext) -> str:
    if selector_kind(raw) == "bare":
        return raw
    return _resolve_cli_path(raw, ctx)


# ---------------------------------------------------------------------------
# Project (11)
# ---------------------------------------------------------------------------


def _bound_actor(ctx: CliRuntimeContext, proj: Any) -> Any:
    mach = getattr(proj, "machine_name", None)
    return local_actor(ctx, machine_name=mach.value if mach is not None else None)


def _project_init(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    if args.path is not None and not os.fspath(args.path).strip():
        raise UsageError("Explicit project path cannot be empty.", code="invalid_project_arg")
    target = _resolve_cli_path(args.path or str(ctx.cwd), ctx)
    res = init_project(target, machine_name=local_machine_name(ctx))
    return CliOutput(OutputKind.PROJECT_OPERATION, {"action": "init", "project": res.to_dict()})


def _project_register(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    rt_root = resolve_runtime_root(ctx)
    raw_targets = list(args.paths or ())
    adopt_existing = bool(args.adopt_existing)
    if adopt_existing and args.from_pool:
        raise UsageError("--adopt-existing cannot be combined with --from-pool.", code="invalid_argument")
    if adopt_existing and len(raw_targets) > 1:
        raise UsageError("--adopt-existing accepts at most one explicit project path.", code="invalid_argument")
    if args.from_pool and raw_targets:
        raise UsageError("--from-pool cannot be combined with explicit project paths.", code="invalid_argument")
    if args.from_pool:
        result = register_projects_from_pool(rt_root, env=ctx.env)
        exit_code = 1 if result.get("failed_count") else 0
        return CliOutput(OutputKind.PROJECT_REGISTER, result, exit_code=exit_code)
    for raw_target in raw_targets:
        if not os.fspath(raw_target).strip():
            raise UsageError("Explicit project path cannot be empty.", code="invalid_project_arg")
    targets = (_resolve_cli_path(p, ctx) for p in (raw_targets or [str(ctx.cwd)]))
    bindings = [
        register_project_detailed(rt_root, path, allow_supersede=adopt_existing, env=ctx.env).to_dict()
        for path in targets
    ]
    snap = ProjectRegistry(resolve_machine_paths(ctx)).load_snapshot()
    return CliOutput(
        OutputKind.PROJECT_REGISTER,
        {"projects": bindings, "registered": bindings, "count": len(bindings), "revision": snap.revision.value},
    )


def _project_list(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    paths = resolve_machine_paths(ctx)
    reg = ProjectRegistry(paths)
    snap = reg.load_uncached()
    inv = reg.load_inventory()
    cfg = MachineConfigStore(paths).load_readonly()
    configured_machine_name = cfg.machine_name if cfg is not None else None
    saved_ctx = load_saved_context(paths.root)

    inv_by_pair = {(e["project_id"], e["shared_root"]): e for e in inv["entries"]}
    inv_pids = {e["project_id"] for e in inv["entries"]}
    inv_roots = {e["shared_root"] for e in inv["entries"]}
    binding_pairs = {(b.project_id.value, b.shared_root) for b in snap.bindings}
    binding_pids = {b.project_id.value for b in snap.bindings}
    binding_roots = {b.shared_root for b in snap.bindings}

    rows: list[dict[str, Any]] = []
    for binding in snap.bindings:
        row = binding.to_dict()
        exact = inv_by_pair.get((binding.project_id.value, binding.shared_root))
        has_conflict = exact is None and (binding.project_id.value in inv_pids or binding.shared_root in inv_roots)
        row["enabled"] = exact["enabled"] if exact is not None else binding.enabled
        row["effective_enabled"] = binding.enabled
        row["inventory_enabled"] = exact["enabled"] if exact is not None else None
        row["inventory_converged"] = exact is not None and exact["enabled"] is binding.enabled
        if has_conflict:
            row["status"] = "conflicting"
        elif configured_machine_name is not None and binding.machine_name != configured_machine_name:
            row["status"] = "name_mismatch"
        else:
            row["status"] = "enabled" if binding.enabled else "disabled"
        rows.append(row)

    for entry in inv["entries"]:
        if (entry["project_id"], entry["shared_root"]) not in binding_pairs:
            collides = entry["project_id"] in binding_pids or entry["shared_root"] in binding_roots
            rows.append(
                {
                    "project_id": entry["project_id"],
                    "shared_root": entry["shared_root"],
                    "enabled": entry["enabled"],
                    "effective_enabled": None,
                    "inventory_enabled": entry["enabled"],
                    "inventory_converged": not collides,
                    "status": "conflicting" if collides else "inventory_only",
                }
            )

    payload: dict[str, Any] = {
        "projects": rows,
        "revision": snap.revision.value,
        "registry_revision": snap.revision.value,
        "inventory_revision": inv["revision"],
        "count": len(rows),
    }
    if saved_ctx is not None:
        payload["saved_project_root"] = saved_ctx.shared_root
    return CliOutput(OutputKind.PROJECT_LIST, payload)


def _project_drain(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    if not os.fspath(args.path).strip():
        raise UsageError("Explicit project path cannot be empty.", code="invalid_project_arg")
    res = drain_project(
        resolve_runtime_root(ctx),
        _resolve_cli_path(args.path, ctx),
        wait=bool(args.wait),
        timeout_seconds=args.timeout,
        require_disabled=True,
        env=ctx.env,
    )
    if res.outcome == "drained":
        exit_code = 0
    elif res.outcome in {"partial", "timed_out"}:
        exit_code = 2
    else:
        exit_code = 1
    return CliOutput(
        OutputKind.PROJECT_OPERATION,
        {"action": "drain", "result": res.to_dict()},
        exit_code=exit_code,
        stderr_lines=res.warnings,
    )


def _project_enable(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    selector = select_project_or_path(args.selector, ctx.project_arg, default=str(ctx.cwd), cwd=ctx.cwd, env=ctx.env)
    assert selector is not None
    outcome = set_project_enabled_outcome(
        resolve_runtime_root(ctx), _registry_selector(selector, ctx), True, env=ctx.env
    )
    return CliOutput(OutputKind.PROJECT_OPERATION, outcome, exit_code=0 if outcome["status"] == "committed" else 1)


def _project_disable(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    selector = select_project_or_path(args.selector, ctx.project_arg, default=str(ctx.cwd), cwd=ctx.cwd, env=ctx.env)
    assert selector is not None
    outcome = set_project_enabled_outcome(
        resolve_runtime_root(ctx), _registry_selector(selector, ctx), False, env=ctx.env
    )
    return CliOutput(OutputKind.PROJECT_OPERATION, outcome, exit_code=0 if outcome["status"] == "committed" else 1)


def _project_remove(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    result = remove_project(resolve_runtime_root(ctx), _registry_selector(args.selector, ctx), env=ctx.env)
    payload = result if isinstance(result, dict) else result.to_dict()
    return CliOutput(OutputKind.PROJECT_OPERATION, {"action": "remove", "binding": payload})


def _status(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx)
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=True)
    view = inspect_project_status(facade, shared_root=proj.shared_root)
    return CliOutput(OutputKind.STATUS, view, project_header=_project_root_label(proj), project_source=proj.source)


def _config_show(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx)
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=True)
    reader = facade.project_reader(proj.shared_root)
    section = _SECTION_MAP[args.section] if args.section else None
    payload: dict[str, Any] = {}
    errors: dict[str, str] = {}

    def _read_lease() -> dict[str, Any]:
        lease = reader.read_lease_policy()
        return {
            "ttl_seconds": lease.ttl_seconds,
            "renew_interval_seconds": lease.renew_interval_seconds,
            "max_clock_skew_seconds": lease.max_clock_skew_seconds,
            "clock_observation_max_age_seconds": lease.clock_observation_max_age_seconds,
            "clock_provider_margin_seconds": lease.clock_provider_margin_seconds,
            "renewal_commit_margin_seconds": lease.renewal_commit_margin_seconds,
            "clock_provider_priority": [p.value for p in lease.clock_provider_priority],
        }

    def _read_progress() -> dict[str, Any]:
        return show_progress_policy(facade.project_layout(proj.shared_root), store=facade.store).to_dict()

    def _read_handoff() -> dict[str, Any]:
        return reader.read_launch_handoff_policy().to_dict()

    def _read_notification() -> dict[str, Any]:
        return notify_show(resolve_runtime_root(ctx), project_id=proj.project_id.value, env=ctx.env)

    if section is not None:
        loaders = {
            "lease": _read_lease,
            "progress": _read_progress,
            "launch_handoff": _read_handoff,
        }
        payload[section] = loaders[section]()
        return CliOutput(
            OutputKind.CONFIG, payload, project_header=_project_root_label(proj), project_source=proj.source
        )

    for sec_name, loader in (
        ("lease", _read_lease),
        ("progress", _read_progress),
        ("launch_handoff", _read_handoff),
        ("notification", _read_notification),
    ):
        try:
            payload[sec_name] = loader()
        except (QexpError, OperationalError, UsageError, OSError, ValueError) as exc:
            errors[sec_name] = str(exc)
            payload[sec_name] = {"error": str(exc), "code": getattr(exc, "code", "config_error")}
    if errors:
        payload["complete"] = False
        payload["errors"] = errors
    return CliOutput(
        OutputKind.CONFIG,
        payload,
        exit_code=1 if errors else 0,
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _config_set(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    section = _SECTION_MAP[args.section]
    for other_section, opts in _CONFIG_SECTION_OPTIONS.items():
        if other_section == section:
            continue
        for attr, flag in opts:
            if getattr(args, attr, None) is not None:
                raise UsageError(
                    f"Option {flag} is not valid for project config section {section!r}.",
                    code="invalid_config_option",
                )
    values: dict[str, Any] = {}
    if section == "progress":
        if args.interval_seconds is not None:
            values["sample_interval_seconds"] = args.interval_seconds
    elif section == "launch_handoff":
        if args.timeout_seconds is not None:
            values["handoff_timeout_seconds"] = args.timeout_seconds
    else:
        for attr, _flag in _CONFIG_SECTION_OPTIONS["lease"]:
            val = getattr(args, attr, None)
            if val is None:
                continue
            if attr == "clock_provider_priority":
                items = [item.strip() for item in val.split(",") if item.strip()]
                if not items:
                    raise UsageError(
                        "--clock-provider-priority must contain at least one non-empty provider name.",
                        code="invalid_clock_provider_priority",
                    )
                values[attr] = items
            else:
                values[attr] = val
    if not values:
        raise UsageError(
            f"No configuration values provided for project config section {section!r}.",
            code="empty_config_update",
        )
    proj = resolve_project_ctx(ctx, require_local_binding=True)
    machine_name = proj.machine_name.value if proj.machine_name is not None else local_machine_name(ctx)
    res = set_project_config(proj.shared_root, section, values, machine_name=machine_name)  # type: ignore[arg-type]
    return CliOutput(OutputKind.CONFIG, res, project_header=_project_root_label(proj), project_source=proj.source)


def _config_reset(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx, require_local_binding=True)
    section = _SECTION_MAP[args.section]
    machine_name = proj.machine_name.value if proj.machine_name is not None else local_machine_name(ctx)
    res = reset_project_config(proj.shared_root, section, machine_name=machine_name)  # type: ignore[arg-type]
    return CliOutput(OutputKind.CONFIG, res, project_header=_project_root_label(proj), project_source=proj.source)


# ---------------------------------------------------------------------------
# Task (11)
# ---------------------------------------------------------------------------


def _freeze_write(
    ctx: CliRuntimeContext,
    proj: Any,
    targets: list[str],
    *,
    allow_phase_handle: bool = True,
    allowed_phase_handles: frozenset[str] | None = None,
) -> Any:
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=False)
    return collect_frozen_targets(
        proj.shared_root,
        targets,
        runtime_root=resolve_runtime_root(ctx),
        project_id=proj.project_id,
        facade=facade,
        allow_phase_handle=allow_phase_handle,
        allowed_phase_handles=allowed_phase_handles,
    )


def _task_move(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx, require_local_binding=True)
    frozen = _freeze_write(
        ctx, proj, list(args.targets), allowed_phase_handles=ALLOWED_PHASE_HANDLES_BY_COMMAND["move"]
    )
    res = move_tasks(
        proj.shared_root,
        frozen,
        position="front" if args.front else "back",
        dry_run=bool(getattr(args, "dry_run", False)),
        actor=_bound_actor(ctx, proj),
    )
    return CliOutput(
        OutputKind.TASK_QUEUE_CONTROL,
        res,
        exit_code=_batch_exit(res),
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _task_pause(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx, require_local_binding=True)
    frozen = _freeze_write(
        ctx, proj, list(args.targets), allowed_phase_handles=ALLOWED_PHASE_HANDLES_BY_COMMAND["pause"]
    )
    res = pause_tasks(
        proj.shared_root,
        frozen,
        dry_run=bool(getattr(args, "dry_run", False)),
        actor=_bound_actor(ctx, proj),
    )
    return CliOutput(
        OutputKind.TASK_QUEUE_CONTROL,
        res,
        exit_code=_batch_exit(res),
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _task_resume(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx, require_local_binding=True)
    frozen = _freeze_write(
        ctx, proj, list(args.targets), allowed_phase_handles=ALLOWED_PHASE_HANDLES_BY_COMMAND["resume"]
    )
    res = resume_tasks(
        proj.shared_root,
        frozen,
        dry_run=bool(getattr(args, "dry_run", False)),
        actor=_bound_actor(ctx, proj),
        runtime_root=resolve_runtime_root(ctx),
    )
    return CliOutput(
        OutputKind.TASK_QUEUE_CONTROL,
        res,
        exit_code=_batch_exit(res),
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _task_expedite(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx, require_local_binding=True)
    frozen = _freeze_write(
        ctx, proj, list(args.targets), allowed_phase_handles=ALLOWED_PHASE_HANDLES_BY_COMMAND["expedite"]
    )
    res = expedite_tasks(
        proj.shared_root,
        frozen,
        expedited=not bool(getattr(args, "clear", False)),
        dry_run=bool(getattr(args, "dry_run", False)),
        actor=_bound_actor(ctx, proj),
        runtime_root=resolve_runtime_root(ctx),
    )
    return CliOutput(
        OutputKind.TASK_QUEUE_CONTROL,
        res,
        exit_code=_batch_exit(res),
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _task_placement_set(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx, require_local_binding=True)
    actor = _bound_actor(ctx, proj)
    frozen = _freeze_write(
        ctx, proj, list(args.targets), allowed_phase_handles=ALLOWED_PHASE_HANDLES_BY_COMMAND["placement_set"]
    )
    if args.group_pool:
        placement = TaskPlacement(mode=PlacementMode.GROUP, machines=())
    else:
        try:
            machines = tuple(sorted({MachineName(w) for w in (args.placement_workers or ())}, key=lambda m: m.value))
        except ValidationError as exc:
            raise UsageError(f"Invalid machine name: {exc}", code="invalid_machine_name") from exc
        placement = TaskPlacement(mode=PlacementMode.MACHINES, machines=machines)
    is_dry = bool(getattr(args, "dry_run", False))
    results = [set_task_placement(proj.shared_root, item, placement, dry_run=is_dry, actor=actor) for item in frozen]
    if len(results) == 1:
        combined = results[0]
    else:
        all_items = tuple(it for r in results for it in r.items)
        combined = _summarize_batch("placement_set", all_items, aborted=any(r.aborted for r in results))
    return CliOutput(
        OutputKind.TASK_QUEUE_CONTROL,
        combined,
        exit_code=_batch_exit(combined),
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _task_gather(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx, require_local_binding=True)
    frozen = _freeze_write(ctx, proj, [args.target], allow_phase_handle=False)
    res = gather_tasks(
        proj.shared_root,
        frozen,
        machine_name=args.worker,
        dry_run=bool(args.dry_run),
        actor=_bound_actor(ctx, proj),
    )
    return CliOutput(
        OutputKind.TASK_QUEUE_CONTROL,
        res,
        exit_code=_batch_exit(res),
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _task_ungather(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx, require_local_binding=True)
    frozen = _freeze_write(ctx, proj, [args.target], allow_phase_handle=False)
    res = ungather_tasks(proj.shared_root, frozen, dry_run=bool(args.dry_run), actor=_bound_actor(ctx, proj))
    return CliOutput(
        OutputKind.TASK_QUEUE_CONTROL,
        res,
        exit_code=_batch_exit(res),
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


_ENRICH_TASK_LIST_FIELDS: frozenset[str] = frozenset(
    {
        "progress",
        "activity",
        "report-age",
        "overall",
        "overall-progress",
        "metrics",
        "eta",
        "dependencies",
        "dependency",
        "reason",
        "placement",
        "location",
    }
)


def _parse_task_list_fields(raw_fields: str | None) -> tuple[str, ...] | None:
    if raw_fields is None:
        return None
    parts = [part.strip().lower() for part in raw_fields.split(",")]
    if any(not part for part in parts):
        raise UsageError("--fields must not contain empty field names.", code="invalid_argument")
    unknown = [p for p in parts if p not in TASK_LIST_FIELDS]
    if unknown:
        raise UsageError(
            f"Unknown task list field(s): {', '.join(unknown)}. Valid fields: {', '.join(sorted(TASK_LIST_FIELDS))}.",
            code="invalid_argument",
        )
    seen_canonical: set[str] = set()
    duplicates: list[str] = []
    for p in parts:
        canon = _normalize_task_field(p)
        if canon in seen_canonical:
            duplicates.append(p)
        else:
            seen_canonical.add(canon)
    if duplicates:
        raise UsageError(
            f"Duplicate task list field(s): {', '.join(duplicates)}.",
            code="invalid_argument",
        )
    result: list[str] = ["task"]
    for p in parts:
        if p != "task":
            result.append(p)
    return tuple(result)


_VALID_TASK_LIST_PHASES: frozenset[str] = frozenset(
    ("queued", "running", "succeeded", "failed", "cancelled", "blocked")
)


def _task_list(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    phase = getattr(args, "phase", None)
    if phase is not None and phase not in _VALID_TASK_LIST_PHASES:
        raise UsageError(f"Invalid task phase filter: {phase!r}.", code="invalid_task_phase")
    view_name = getattr(args, "view", None)
    raw_fields = getattr(args, "fields", None)
    if view_name is not None and raw_fields is not None:
        raise UsageError("--view and --fields cannot be combined.", code="invalid_argument")
    if ctx.output_format == "json" and (view_name is not None or raw_fields is not None):
        raise UsageError(
            "Human views (--view/--fields) cannot be combined with --format=json.",
            code="invalid_argument",
        )
    parsed_fields = _parse_task_list_fields(raw_fields)
    order = getattr(args, "order", "task-id") or "task-id"
    needs_enrich = bool(
        (view_name in {"progress", "overall", "placement"})
        or (parsed_fields is not None and any(f in _ENRICH_TASK_LIST_FIELDS for f in parsed_fields))
    )

    include_dependencies = bool(
        parsed_fields is not None and any(f in {"dependency", "dependencies"} for f in parsed_fields)
    )

    if args.limit is not None and (args.page_size is not None or args.cursor is not None):
        raise UsageError("--limit cannot be combined with --page-size or --cursor.", code="invalid_argument")
    proj = resolve_project_ctx(ctx)
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=True)

    def _postprocess(items: tuple[Mapping[str, Any], ...]) -> tuple[Mapping[str, Any], ...]:
        if ctx.output_format == "json":
            items = enrich_task_list_records(facade, proj.shared_root, items)
        if not needs_enrich or not items:
            return items
        layout = facade.project_layout(proj.shared_root)
        reader = facade.project_reader(proj.shared_root)
        return facade.run_read_only(
            lambda: _enrich_ps_rows(
                facade,
                layout,
                reader,
                items,
                budget=[len(items)],
                include_dependencies=include_dependencies,
            )
        )

    if args.page_size is not None or args.cursor is not None:
        page_size = _parse_int_opt(args.page_size, default=50, name="page-size", max_value=1000)
        page = list_tasks_page(
            facade,
            shared_root=proj.shared_root,
            phase=args.phase,
            group=args.group,
            name=args.name,
            order=order,
            page_size=page_size,
            cursor=args.cursor,
        )
        items = _postprocess(page.items)
        extra_page: dict[str, Any] = {"page_size": page_size}
        if view_name is not None:
            extra_page["view"] = view_name
        if parsed_fields is not None:
            extra_page["fields"] = list(parsed_fields)
        for key, val in (("phase", args.phase), ("group", args.group), ("name", args.name)):
            if val is not None:
                extra_page[key] = val
        if order and order != "task-id":
            extra_page["order"] = order
        payload: Any = {**page.to_dict(), "items": list(items), **extra_page}
        return CliOutput(
            OutputKind.TASK_PAGE, payload, project_header=_project_root_label(proj), project_source=proj.source
        )
    if args.limit is None:
        limit_val = 50
    else:
        limit_val = int(args.limit)
        if limit_val < 1 or limit_val > 1000:
            raise UsageError("--limit must be between 1 and 1000.", code="invalid_argument")
    listing = list_tasks(
        facade,
        shared_root=proj.shared_root,
        phase=args.phase,
        group=args.group,
        name=args.name,
        order=order,
        limit=limit_val,
    )
    items = _postprocess(listing.items)
    if view_name is not None or parsed_fields is not None or items is not listing.items:
        filters = dict(listing.filters)
        if view_name is not None:
            filters["view"] = view_name
        if parsed_fields is not None:
            filters["fields"] = list(parsed_fields)
        payload = {**listing.to_dict(), "items": list(items), "filters": filters}
    else:
        payload = listing
    return CliOutput(
        OutputKind.TASK_LIST, payload, project_header=_project_root_label(proj), project_source=proj.source
    )


def _task_deps_show(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx)
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=True)
    obs = facade.observation_query_store(proj.shared_root)
    resolved = resolve_target(
        args.task_id,
        shared_root=proj.shared_root,
        runtime_root=resolve_runtime_root(ctx),
        project_id=proj.project_id,
        query_store=obs,
        storage=facade.store,
        mode="read",
    )
    assert resolved.task_id is not None
    reader = facade.project_reader(proj.shared_root)
    task = reader.read_task(resolved.task_id, ensure_durable=False)
    if task is None:
        raise OperationalError(f"Task {resolved.task_id.value} not found.", code="task_not_found")
    deps = [tid.value for tid in read_task_depends_on_blob(task, reader)]
    return CliOutput(
        OutputKind.DEPENDENCIES,
        {"task_id": resolved.task_id.value, "depends_on": deps},
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _task_deps_edit(mode: str, args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx, require_local_binding=True)
    rt_root = resolve_runtime_root(ctx)
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=False)
    obs = facade.observation_query_store(proj.shared_root)
    target = resolve_target(
        args.task_id,
        shared_root=proj.shared_root,
        runtime_root=rt_root,
        project_id=proj.project_id,
        query_store=obs,
        storage=facade.store,
        mode="write",
    )
    assert target.task_id is not None
    dep_ids = [
        resolve_target(
            dep,
            shared_root=proj.shared_root,
            runtime_root=rt_root,
            project_id=proj.project_id,
            query_store=obs,
            storage=facade.store,
            mode="write",
        ).task_id.value  # type: ignore[union-attr]
        for dep in (args.depends_on or ())
    ]
    decision = edit_task_dependencies(
        proj.shared_root,
        target.task_id,
        dep_ids,
        mode=mode,
        actor=_bound_actor(ctx, proj),  # type: ignore[arg-type]
    )
    return CliOutput(
        OutputKind.DEPENDENCIES, decision, project_header=_project_root_label(proj), project_source=proj.source
    )


# ---------------------------------------------------------------------------
# Group (14)
# ---------------------------------------------------------------------------


def _group_create(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx, require_local_binding=True)
    workers = (
        None
        if args.workers is None
        else {w: {"scheduling_role": "primary", "gpu_limit_gpus": None} for w in args.workers}
    )
    prio = getattr(args, "priority", None)
    create_kwargs: dict[str, Any] = {"workers": workers, "actor": _bound_actor(ctx, proj)}
    if prio is not None and prio != "normal":
        create_kwargs["priority"] = prio
    agg = create_group(proj.shared_root, args.name, **create_kwargs)
    return CliOutput(
        OutputKind.GROUP_STATE_CHANGE, agg, project_header=_project_root_label(proj), project_source=proj.source
    )


def _group_list(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx)
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=True)
    page_size = _parse_int_opt(args.page_size, default=50, name="page-size", max_value=1000)
    try:
        payload = list_groups_page(
            facade,
            shared_root=proj.shared_root,
            page_size=page_size,
            cursor=args.cursor,
            all_groups=bool(getattr(args, "all_groups", False)),
            dispatch=args.dispatch,
            worker_state=args.worker_state,
            attention=bool(getattr(args, "attention", False)),
        )
    except ValidationError as exc:
        if args.cursor is not None and exc.code == "invalid_cursor":
            raise UsageError(exc.message, code="invalid_cursor") from exc
        raise
    filters = dict(payload.get("filters") or {})
    if ctx.project_arg is not None or proj.source in {"explicit", "flag"}:
        filters["project"] = _project_root_label(proj)
    if ctx.runtime_root is not None:
        filters["runtime_root"] = str(resolve_runtime_root(ctx))
    if ctx.expected_machine is not None:
        filters["expect_machine"] = ctx.expected_machine
    payload["filters"] = filters
    return CliOutput(
        OutputKind.GROUP_LIST, payload, project_header=_project_root_label(proj), project_source=proj.source
    )


def _group_progress_payload(
    group_name: str,
    policy: GroupObservationPolicy,
    *,
    revision: Any = None,
) -> dict[str, Any]:
    live_bool = policy.effective_live_progress
    return {
        "group_name": group_name,
        "live_progress": live_bool,
        "source": policy.source,
        "progress_policy": {
            "live_progress_mode": policy.live_progress_mode,
            "live_progress": live_bool,
            "source": policy.source,
        },
        "applies_to": "new_submissions",
        "revision": revision,
    }


def _group_show(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx)
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=True)
    if args.progress:
        reader = facade.project_reader(proj.shared_root)
        group = reader.read_group(args.name, ensure_durable=False)  # type: ignore[arg-type]
        if group is None:
            raise OperationalError(f"Group {args.name!r} not found.", code="group_not_found")
        payload = _group_progress_payload(group.name.value, group.observation_policy, revision=group.rev.value)
        return CliOutput(
            OutputKind.GROUP_PROGRESS_POLICY,
            payload,
            project_header=_project_root_label(proj),
            project_source=proj.source,
        )
    view = show_group(facade, args.name, shared_root=proj.shared_root)
    failed = (
        (view.reason is not None and view.reason.code == "group_not_found")
        or view.coverage.state is CoverageState.UNVERIFIED
        or "group_unreadable" in view.warnings
    )
    return CliOutput(
        OutputKind.GROUP_SHOW,
        view,
        exit_code=1 if failed else 0,
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _group_set(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    live_choice = getattr(args, "live_progress_choice", None)
    priority = getattr(args, "priority", None)
    if live_choice is None and priority is None:
        raise UsageError(
            "Specify at least one of --priority, --live-progress, or --no-live-progress.",
            code="empty_group_config_update",
        )
    proj = resolve_project_ctx(ctx, require_local_binding=True)
    mode = None if live_choice is None else ("on" if live_choice else "off")
    agg = set_group_config(
        proj.shared_root,
        args.name,
        live_progress_mode=mode,
        priority=priority,
        actor=_bound_actor(ctx, proj),
    )
    if priority is None:
        payload = _group_progress_payload(agg.name.value, agg.observation_policy, revision=agg.rev.value)
        return CliOutput(
            OutputKind.GROUP_PROGRESS_POLICY,
            payload,
            project_header=_project_root_label(proj),
            project_source=proj.source,
        )
    state_payload: dict[str, Any] = {
        "group_name": agg.name.value,
        "action": "set",
        "dispatch_state": agg.dispatch_state,
        "priority": agg.priority.value,
        "applies_to": "existing_and_new_tasks",
        "revision": agg.rev.value,
    }
    if mode is not None:
        prog = _group_progress_payload(agg.name.value, agg.observation_policy, revision=agg.rev.value)
        state_payload.update({k: prog[k] for k in ("live_progress", "source", "progress_policy")})
        state_payload["progress_applies_to"] = prog["applies_to"]
    return CliOutput(
        OutputKind.GROUP_STATE_CHANGE,
        state_payload,
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _group_pause(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx, require_local_binding=True)
    return CliOutput(
        OutputKind.GROUP_STATE_CHANGE,
        pause_group(proj.shared_root, args.name, actor=_bound_actor(ctx, proj)),
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _group_resume(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx, require_local_binding=True)
    return CliOutput(
        OutputKind.GROUP_STATE_CHANGE,
        resume_group(
            proj.shared_root, args.name, actor=_bound_actor(ctx, proj), runtime_root=resolve_runtime_root(ctx)
        ),
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _group_cancel(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx, require_local_binding=True)
    res, completion_state, obligation_id = cancel_group_with_outcome(
        proj.shared_root,
        args.name,
        terminate_running=bool(args.all),
        actor=_bound_actor(ctx, proj),
        runtime_root=resolve_runtime_root(ctx),
    )
    payload = {
        **res.to_dict(),
        "group_name": args.name,
        "completion_state": completion_state,
        "obligation_id": obligation_id,
    }
    if completion_state in {"progressed", "waiting"}:
        exit_code = 2
    elif completion_state == "intervention":
        exit_code = 1
    else:
        exit_code = _batch_exit(res)
    return CliOutput(
        OutputKind.GROUP_CANCEL,
        payload,
        exit_code=exit_code,
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _group_retry(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx, require_local_binding=True)
    res = retry_group(
        proj.shared_root, args.name, actor=_bound_actor(ctx, proj), runtime_root=resolve_runtime_root(ctx)
    )
    payload = {**res.to_dict(), "group_name": args.name}
    return CliOutput(
        OutputKind.GROUP_RETRY,
        payload,
        exit_code=_batch_exit(res),
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _group_wake(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx, require_local_binding=True)
    res = wake_group(proj.shared_root, args.name, runtime_root=resolve_runtime_root(ctx))
    return CliOutput(
        OutputKind.GROUP_STATE_CHANGE, res, project_header=_project_root_label(proj), project_source=proj.source
    )


def _group_worker_list(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    _validate_cli_id(GroupName, args.group_name)
    proj = resolve_project_ctx(ctx)
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=True)
    return CliOutput(
        OutputKind.GROUP_MACHINES,
        list_group_workers(facade, args.group_name, shared_root=proj.shared_root),
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _group_worker_set(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx, require_local_binding=True)
    if args.gpu_limit_gpus is None:
        gpu_limit: Any = UNSET
    elif args.gpu_limit_gpus == "unlimited":
        gpu_limit = None
    else:
        gpu_limit = args.gpu_limit_gpus
    agg = set_group_worker(
        proj.shared_root,
        args.group_name,
        args.worker_machine,
        role=args.role,
        gpu_limit_gpus=gpu_limit,
        state="active" if args.should_add else None,
        actor=_bound_actor(ctx, proj),
    )
    return CliOutput(
        OutputKind.GROUP_WORKER_CHANGE, agg, project_header=_project_root_label(proj), project_source=proj.source
    )


def _group_worker_drain(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx, require_local_binding=True)
    res = drain_group_worker(proj.shared_root, args.group_name, args.worker_machine, actor=_bound_actor(ctx, proj))
    return CliOutput(
        OutputKind.GROUP_WORKER_CHANGE, res, project_header=_project_root_label(proj), project_source=proj.source
    )


def _group_worker_resume(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx, require_local_binding=True)
    agg = resume_group_worker(proj.shared_root, args.group_name, args.worker_machine, actor=_bound_actor(ctx, proj))
    return CliOutput(
        OutputKind.GROUP_WORKER_CHANGE, agg, project_header=_project_root_label(proj), project_source=proj.source
    )


def _group_worker_remove(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx, require_local_binding=True)
    agg = remove_group_worker(
        proj.shared_root,
        args.group_name,
        args.worker_machine,
        terminate_running=bool(args.all),
        actor=_bound_actor(ctx, proj),
        runtime_root=resolve_runtime_root(ctx),
    )
    return CliOutput(
        OutputKind.GROUP_WORKER_CHANGE, agg, project_header=_project_root_label(proj), project_source=proj.source
    )


# ---------------------------------------------------------------------------
# Machine (2)
# ---------------------------------------------------------------------------


def _machine_list(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx)
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=True)
    return CliOutput(
        OutputKind.MACHINES,
        list_machines(facade, shared_root=proj.shared_root),
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _machine_show(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    _validate_cli_id(MachineName, args.name)
    proj = resolve_project_ctx(ctx)
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=True)
    return CliOutput(
        OutputKind.MACHINE_SHOW,
        machine_detail(facade, args.name, shared_root=proj.shared_root),
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


# ---------------------------------------------------------------------------
# Agent (15)
# ---------------------------------------------------------------------------


def _agent_init(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    if args.init_machine is not None:
        _validate_cli_id(MachineName, args.init_machine)
    res = init_agent_runtime(
        resolve_runtime_root(ctx),
        machine_name=args.init_machine,
        agent_mode=getattr(args, "agent_mode", None),
        detach_old_runtime=bool(getattr(args, "detach_old_runtime", False)),
        confirm_replace=bool(getattr(args, "yes", False) or ctx.yes),
        env=ctx.env,
    )
    return CliOutput(OutputKind.MACHINE_INIT, res)


def _agent_start(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    rt_root = resolve_runtime_root(ctx)
    res = start_local_agent(rt_root, timeout_seconds=args.timeout)
    ok = res.outcome in {"started", "already_running", "handed_over"}
    projects: list[dict[str, Any]] = []
    try:
        snap = ProjectRegistry(resolve_machine_paths(ctx)).load_snapshot()
        blockers: dict[str, str] = {}
        unknown = "telemetry_unobserved"
        if ok and res.instance_id and any(b.enabled for b in snap.bindings):
            try:
                blockers, unknown = inspect_startup_faults(
                    make_query_facade(ctx, process_wide=True), rt_root, res.instance_id
                )
            except (OperationalError, OSError):
                unknown = "diagnostics_incomplete"
        for b in snap.bindings:
            pid = b.project_id.value
            if not b.enabled:
                state, write_eligible, reason = "disabled", False, None
            elif not ok:
                state, write_eligible, reason = "enabled", False, res.outcome
            elif pid in blockers:
                state, write_eligible, reason = "enabled", False, blockers[pid]
            else:
                state, write_eligible, reason = "enabled", True if unknown is None else None, unknown
            projects.append(
                {
                    "project_id": pid,
                    "shared_root": b.shared_root,
                    "state": state,
                    "write_eligible": write_eligible,
                    "reason": reason,
                }
            )
    except (OperationalError, OSError):
        pass
    return CliOutput(
        OutputKind.AGENT_READINESS,
        {
            "ready": ok,
            "outcome": res.outcome,
            "instance_id": res.instance_id,
            "pid": res.pid,
            "detail": res.detail,
            "projects": projects,
        },
        exit_code=0 if ok else 1,
    )


def _agent_run(args: argparse.Namespace, ctx: CliRuntimeContext) -> int:
    if ctx.agent_run_handler is None:
        raise OperationalError("Foreground agent run is only available via entry.cli.", code="agent_run_unavailable")
    argv = ["--machine-runtime-root", str(resolve_runtime_root(ctx))]
    if getattr(args, "available_gpus", None) is not None:
        argv.extend(["--available-gpus", str(args.available_gpus)])
    return int(ctx.agent_run_handler(argv))


def _agent_restart(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    res = restart_local_agent(resolve_runtime_root(ctx))
    exit_code = 0 if res.outcome in {"started", "already_running", "handed_over"} else 1
    return CliOutput(
        OutputKind.AGENT_OPERATION,
        {
            "action": "restart",
            "outcome": res.outcome,
            "instance_id": res.instance_id,
            "pid": res.pid,
            "detail": res.detail,
            "message": res.detail,
        },
        exit_code=exit_code,
    )


def _agent_status(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    facade = make_query_facade(ctx, process_wide=True)
    return CliOutput(OutputKind.AGENT_STATUS, inspect_agent_status(facade, runtime_root=resolve_runtime_root(ctx)))


def _agent_stop(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    res = stop_local_agent(resolve_runtime_root(ctx))
    exit_code = 0 if res.outcome in {"stopped", "already_stopped"} else (124 if res.outcome == "timeout" else 1)
    return CliOutput(
        OutputKind.AGENT_OPERATION,
        {"action": "stop", "outcome": res.outcome, "pid": res.pid, "detail": res.detail, "message": res.detail},
        exit_code=exit_code,
    )


def _agent_diag_active(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    facade = make_query_facade(ctx, process_wide=True)
    view = inspect_diagnostics(
        facade,
        mode="active",
        runtime_root=resolve_runtime_root(ctx),
        limit=args.limit,
        project_id=getattr(args, "project_id", None),
        reason=getattr(args, "reason", None),
        producer=getattr(args, "producer", None),
        scope=getattr(args, "scope", None),
    )
    return CliOutput(OutputKind.SCHEDULER_DIAGNOSTICS, view.to_dict())


def _agent_diag_history(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    facade = make_query_facade(ctx, process_wide=True)
    try:
        view = inspect_diagnostics(
            facade,
            mode="history",
            runtime_root=resolve_runtime_root(ctx),
            limit=args.limit,
            cursor=args.cursor,
            project_id=getattr(args, "project_id", None),
            reason=getattr(args, "reason", None),
            producer=getattr(args, "producer", None),
            scope=getattr(args, "scope", None),
        )
    except ValidationError as exc:
        if args.cursor is not None and exc.code == "invalid_cursor":
            raise UsageError(exc.message, code="invalid_cursor") from exc
        raise
    return CliOutput(OutputKind.SCHEDULER_DIAGNOSTICS, view.to_dict())


def _agent_diag_repair(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    if args.dry_run:
        facade = make_query_facade(ctx, process_wide=True)
        diag = inspect_diagnostics(facade, mode="active", runtime_root=resolve_runtime_root(ctx))
        return CliOutput(
            OutputKind.SCHEDULER_DIAGNOSTICS,
            {
                "dry_run": True,
                "active": diag.to_dict(),
                "clears": ["active_faults", "fault_history", "lane_observations"],
            },
        )
    res = repair_agent_diagnostics(resolve_runtime_root(ctx), env=ctx.env)
    return CliOutput(OutputKind.SCHEDULER_DIAGNOSTICS, res)


def _agent_name(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    rt_root = resolve_runtime_root(ctx)
    if args.set_to is not None:
        if not args.set_to.strip():
            raise UsageError("Machine name must be non-empty.", code="invalid_machine_name")
        _validate_cli_id(MachineName, args.set_to)
        return CliOutput(OutputKind.AGENT_CONFIG, set_agent_name(rt_root, args.set_to, env=ctx.env))
    cfg = MachineConfigStore(resolve_machine_paths(ctx)).load_readonly()
    return CliOutput(OutputKind.AGENT_CONFIG, {"machine_name": None if cfg is None else cfg.machine_name.value})


def _agent_reservations(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    facade = make_query_facade(ctx, process_wide=True)
    view = inspect_reservations(facade, runtime_root=resolve_runtime_root(ctx))
    payload = view.to_dict()
    payload["lane_filter"] = args.lane
    payload["project_id_filter"] = args.project_id
    if args.project_id is not None:
        gpu_map = payload.get("by_project_gpus") or {}
        cpu_map = payload.get("by_project_cpus") or {}
        match_keys = {args.project_id}
        try:
            snap = ProjectRegistry(resolve_machine_paths(ctx)).load_snapshot()
            for binding in snap.bindings:
                if args.project_id in {binding.project_id.value, binding.shared_root}:
                    match_keys.add(binding.project_id.value)
        except (OperationalError, OSError, ValueError):
            pass
        filt_gpu = {k: list(v) for k, v in gpu_map.items() if k in match_keys}
        filt_cpu = {k: int(v) for k, v in cpu_map.items() if k in match_keys}
        payload["by_project_gpus"] = filt_gpu
        payload["by_project_cpus"] = filt_cpu
        payload["held_gpu_ids"] = sorted({gid for ids in filt_gpu.values() for gid in ids})
        payload["held_cpu_slots"] = sum(filt_cpu.values())
    if args.lane == "gpu":
        payload["held_cpu_slots"] = 0
    elif args.lane == "cpu":
        payload["held_gpu_ids"] = []
    return CliOutput(OutputKind.AGENT_RESERVATIONS, payload)


def _read_live_effective_log_max_bytes(paths: Any) -> tuple[int | None, str | None]:
    """Return ``(effective_log_max_bytes, instance_id)`` from a verified active daemon, if any."""
    try:
        record = AgentLifecycleStore(paths).read_lifecycle_readonly()
        if record is None or record.state != "ACTIVE" or record.owner is None or record.owner_exited:
            return None, None
        owner = record.owner
        status = os_env.observe_exact_process(owner.pid, owner.start_ticks, expected_boot_id=owner.boot_id.value)
        if status.state != "alive":
            return None, None
        verified = VerifiedProcessIdentity(owner.boot_id, owner.pid, owner.start_ticks)
        snap = TelemetryReader(paths.root).read_snapshot(
            verified_process=verified, expected_instance_id=owner.instance_id
        )
        if not isinstance(snap.instance, Mapping):
            return None, None
        inst_id = snap.instance.get("instance_id")
        if inst_id != owner.instance_id.value:
            return None, None
        if any(reason.code == "telemetry_instance_mismatch" for reason in snap.reasons):
            return None, None
        log_section = snap.instance.get("log")
        eff = log_section.get("effective_log_max_bytes") if isinstance(log_section, Mapping) else None
        if type(eff) is not int:
            return None, None
        return eff, owner.instance_id.value
    except Exception:
        return None, None


def _agent_config_show(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    rt_root = resolve_runtime_root(ctx)
    cfg = show_agent_config(rt_root, env=ctx.env)
    if cfg is None:
        return CliOutput(OutputKind.CONFIG, {"config": None})
    payload: dict[str, Any] = {
        "config": cfg.to_dict(),
        "configured_log_max_bytes": cfg.log_max_bytes,
    }
    effective_bytes, live_instance_id = _read_live_effective_log_max_bytes(resolve_machine_paths(ctx))
    if effective_bytes is not None:
        payload["effective_log_max_bytes"] = effective_bytes
        if live_instance_id is not None:
            payload["effective_instance_id"] = live_instance_id
    return CliOutput(OutputKind.CONFIG, payload)


def _agent_config_set(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    if args.name is not None:
        if not args.name.strip():
            raise UsageError("Machine name must be non-empty.", code="invalid_machine_name")
        _validate_cli_id(MachineName, args.name)
    rt_root = resolve_runtime_root(ctx)
    ext_policy = getattr(args, "external_vram_policy", None)
    ext_threshold = getattr(args, "external_vram_threshold_mib", None)
    log_max_bytes = getattr(args, "log_max_size", None)
    has_other = (
        args.agent_mode is not None or ext_policy is not None or ext_threshold is not None or log_max_bytes is not None
    )
    results = []
    if has_other:
        results.append(
            set_agent_config(
                rt_root,
                machine_name=args.name or None,
                agent_mode=args.agent_mode,
                external_vram_policy=ext_policy,
                external_vram_threshold_mib=ext_threshold,
                log_max_bytes=log_max_bytes,
                env=ctx.env,
            ).to_dict()
        )
    elif args.name:
        results.append(set_agent_name(rt_root, args.name, env=ctx.env).to_dict())
    if not results:
        raise UsageError("Specify at least one agent config setting to update.", code="empty_config_update")
    return CliOutput(OutputKind.CONFIG, {"updates": results})


def _agent_idle_show(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    cfg = show_idle_job_config(resolve_runtime_root(ctx), env=ctx.env)
    return CliOutput(OutputKind.IDLE_JOB, {"config": None if cfg is None else cfg.to_dict()})


def _agent_idle_set(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    enabled: bool | None = True if args.enable else (False if args.disable else None)
    res = set_idle_job_config(
        resolve_runtime_root(ctx),
        enabled=enabled,
        command=args.idle_job_command,
        gpu_ids=args.gpu_ids,
        idle_delay_seconds=args.idle_delay_seconds,
        stop_timeout_seconds=args.stop_timeout_seconds,
        working_directory=(
            UNSET
            if args.working_directory is None
            else (None if args.working_directory == "" else args.working_directory)
        ),
        env=ctx.env,
    )
    return CliOutput(OutputKind.IDLE_JOB, res)


# ---------------------------------------------------------------------------
# Admin (19)
# ---------------------------------------------------------------------------


def _admin_unstick(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx, require_local_binding=True)
    proj_mach = getattr(proj, "machine_name", None)
    actor_machine = proj_mach.value if proj_mach is not None else local_machine_name(ctx)
    try:
        res = unstick_attempt(
            proj.shared_root,
            resolve_runtime_root(ctx),
            args.task_id,
            args.expected_target,
            machine_name=actor_machine,
            environ=ctx.env,
        )
    except ValidationError as exc:
        if exc.code in {"invalid_task_id", "invalid_attempt_id", "invalid_expected_target", "invalid_fencing_token"}:
            raise UsageError(exc.message, code=exc.code or "invalid_argument") from exc
        raise
    exit_code = 1 if res.get("outcome") in {"lost", "unknown"} else 0
    return CliOutput(
        OutputKind.TASK_RECOVER_PRELAUNCH,
        res,
        exit_code=exit_code,
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _admin_retire(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    _validate_cli_id(MachineName, args.project_machine)
    proj = resolve_project_ctx(ctx, explicit_path=args.path, require_explicit=True, require_local_binding=True)
    preview = preview_retire_machine(
        proj.shared_root,
        args.project_machine,
        reclaimer_clock=None,
    )
    pid_str = "" if proj.project_id is None else proj.project_id.value
    plan_id = _retire_plan_id(
        project_id=pid_str,
        machine_name=preview["machine_name"],
        generation=preview["registration_generation"],
        expected_revision=preview["expected_revision"],
        inventory_digest=preview["inventory_digest"],
    )
    if args.plan:
        return CliOutput(
            OutputKind.PROJECT_OPERATION,
            {
                "action": "retire_plan",
                "plan_id": plan_id,
                "project_id": pid_str,
                **preview,
            },
        )
    if args.apply != plan_id:
        raise OperationalError(
            f"Retire plan ID mismatch: expected {plan_id!r}, got {args.apply!r}.",
            code="plan_id_mismatch",
            details={"expected_plan_id": plan_id, "provided_plan_id": args.apply},
        )
    actor_machine = proj.machine_name.value if proj.machine_name is not None else local_machine_name(ctx)
    res = retire_machine(
        proj.shared_root,
        args.project_machine,
        expected_generation=preview["registration_generation"],
        expected_revision=preview["expected_revision"],
        expected_inventory_digest=preview["inventory_digest"],
        reason="admin_retire",
        reclaimer_clock=None,
        actor=local_actor(ctx, machine_name=actor_machine),
    )
    return CliOutput(OutputKind.PROJECT_OPERATION, {"action": "retire", "plan_id": plan_id, "result": res})


def _admin_rebind(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    selector = select_project_or_path(args.selector, ctx.project_arg, cwd=ctx.cwd, env=ctx.env)
    if selector is None:
        raise UsageError("admin rebind requires a project selector.", code="project_required")
    op_id_raw = getattr(args, "operation_id", None)
    if op_id_raw is not None:
        _validate_cli_id(OperationId, op_id_raw)
    confirm_gen_raw = getattr(args, "confirm_generation", None)
    if confirm_gen_raw is not None:
        _validate_cli_id(Incarnation, confirm_gen_raw)
    expected_raw = getattr(args, "expected", None)
    if expected_raw is not None:
        _validate_cli_id(Digest, expected_raw)
    paths = resolve_machine_paths(ctx)
    registry = ProjectRegistry(paths)
    snap = registry.load_snapshot()
    binding = registry.resolve_selector(snap, _registry_selector(selector, ctx))
    cfg = MachineConfigStore(paths).load_readonly()
    if cfg is not None and binding.machine_name != cfg.machine_name:
        rt_flag = runtime_root_cli_flag(ctx)
        raise OperationalError(
            f"Project binding machine name {binding.machine_name.value!r} does not match "
            f"configured local machine name {cfg.machine_name.value!r}.",
            code="name_mismatch",
            details={
                "binding_machine_name": binding.machine_name.value,
                "configured_machine_name": cfg.machine_name.value,
            },
            remediation=(
                RemediationStep(
                    "Rename local machine back to match the binding",
                    f"qexp {rt_flag}agent name --set-to {shlex.quote(binding.machine_name.value)}",
                ),
                RemediationStep(
                    "Or remove the mismatched binding",
                    f"qexp {rt_flag}project remove {shlex.quote(binding.project_id.value)}",
                ),
            ),
        )
    if args.confirm_generation and args.operation_id:
        op_id = OperationId(args.operation_id)
        existing_op = RecoveryStore(paths, registry, CapacityLedger(paths)).read_operation(op_id)
        if (existing_op is not None and existing_op.phase == "confirmed") or op_id in snap.confirmed_recoveries:
            res = rebind_project(
                paths.root,
                binding.project_id,
                action="confirm",
                operation_id=args.operation_id,
                confirm_generation=args.confirm_generation,
                env=ctx.env,
            )
            exit_code = 2 if res.get("status") == "busy" or res.get("phase") == "busy" else 0
            return CliOutput(
                OutputKind.PROJECT_OPERATION,
                {
                    **res,
                    "action": "rebind",
                    "rebind_step": "confirm",
                    "project": binding.shared_root,
                    "runtime_root": str(paths.root),
                    "successor_generation": str(args.confirm_generation),
                },
                exit_code=exit_code,
            )
    shared_root = Path(binding.shared_root)
    shared_proof: SharedRetirementEvidence | None = None
    pstore = ProjectStore(shared_root)
    clock = observe_local_clock(policy=pstore.reader.read_lease_policy())
    report = pstore.inspect_retirement_evidence(binding.machine_name, reclaimer_clock=clock)
    reg = report.record
    if reg is not None and reg.status == "retired":
        succ_gen = Incarnation(
            args.confirm_generation or f"gen-{canonical_json_digest({'r': reg.registration_generation.value})[:12]}"
        )
        proof_digest = Digest(
            canonical_json_digest(
                {
                    "project_id": binding.project_id.value,
                    "machine_name": reg.machine_name.value,
                    "retired_generation": reg.registration_generation.value,
                }
            )
        )
        shared_proof = SharedRetirementEvidence(
            project_id=binding.project_id,
            machine_name=reg.machine_name,
            retired_generation=reg.registration_generation,
            successor_generation=succ_gen,
            retirement_proof_digest=proof_digest,
            retired_at=reg.retired_at or format_utc_seconds(datetime.now(timezone.utc)),
            shared_root=binding.shared_root,
        )
    precheck_outcome: SharedPrecheckOutcome | None = None
    op_obj: Any = None
    if args.confirm_generation:
        action = "confirm"
    elif args.authorize_rebind:
        action = "prepare"
    elif args.operation_id:
        op = RecoveryStore(paths, registry, CapacityLedger(paths)).read_operation(OperationId(args.operation_id))
        op_obj = op
        if op is None:
            raise OperationalError(
                f"Recovery operation {args.operation_id!r} not found.",
                code="operation_not_found",
            )
        if op.project_id != binding.project_id:
            raise OperationalError(
                f"Recovery operation {args.operation_id!r} belongs to project {op.project_id.value!r}, not {binding.project_id.value!r}.",
                code="project_id_mismatch",
            )
        if op.phase == "prepared":
            action = "install_successor"
        elif op.phase == "awaiting_precheck":
            action = "record_precheck"
            if op.precheck_outcome is not None and op.precheck_outcome.passed:
                precheck_outcome = op.precheck_outcome
            else:
                precheck = pstore.precheck_successor_registration(
                    SuccessorPrecheckRequest(
                        machine_name=op.machine_name,
                        previous_generation=op.previous_generation,
                        successor_runtime_id=binding.runtime_id,
                        successor_generation=op.successor_generation,
                        shared_root=binding.shared_root,
                    )
                )
                precheck_outcome = SharedPrecheckOutcome(
                    operation_id=op.operation_id,
                    project_id=op.project_id,
                    successor_generation=op.successor_generation,
                    passed=precheck.passed,
                    precheck_digest=precheck.precheck_digest,
                    checked_at=precheck.checked_at,
                    failure_reasons=precheck.failure_reasons,
                )
        else:
            return CliOutput(
                OutputKind.PROJECT_OPERATION,
                {
                    "action": "rebind",
                    "project_id": binding.project_id.value,
                    "project": binding.shared_root,
                    "runtime_root": str(paths.root),
                    "operation_id": op.operation_id.value,
                    "phase": op.phase,
                    "successor_generation": op.successor_generation.value,
                    "status": "confirmed" if op.phase == "confirmed" else op.phase,
                },
            )
    else:
        action = "preview"
    res = rebind_project(
        paths.root,
        binding.project_id,
        action=action,  # type: ignore[arg-type]
        shared_proof=shared_proof,
        operation_id=args.operation_id,
        expected_digest=args.expected,
        precheck_outcome=precheck_outcome,
        confirm_generation=args.confirm_generation,
        env=ctx.env,
    )
    payload: dict[str, Any] = {
        **res,
        "action": "rebind",
        "rebind_step": action,
        "project": binding.shared_root,
        "runtime_root": str(paths.root),
    }
    if action == "prepare" and args.expected is not None:
        payload["expected_digest"] = str(args.expected)
    if "successor_generation" not in payload:
        if op_obj is not None:
            payload["successor_generation"] = op_obj.successor_generation.value
        elif shared_proof is not None:
            payload["successor_generation"] = shared_proof.successor_generation.value
        elif args.confirm_generation is not None:
            payload["successor_generation"] = str(args.confirm_generation)
    if res.get("status") == "busy" or res.get("phase") == "busy":
        exit_code = 2
    elif action == "record_precheck" and (res.get("precheck_passed") is False or res.get("status") == "failed"):
        exit_code = 1
    else:
        exit_code = 0
    return CliOutput(OutputKind.PROJECT_OPERATION, payload, exit_code=exit_code)


def _admin_binding(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    rt_root = resolve_runtime_root(ctx)
    explicit = select_project_or_path(args.selector, getattr(args, "project", None), cwd=ctx.cwd, env=ctx.env)
    facade = make_query_facade(ctx, process_wide=True)
    if explicit is not None:
        proj = resolve_project_ctx(ctx, explicit_path=explicit)
    else:
        try:
            proj = resolve_project_ctx(ctx)
        except (OperationalError, UsageError):
            return CliOutput(OutputKind.PROJECT_BINDING, inspect_binding(facade, runtime_root=rt_root))
    return CliOutput(
        OutputKind.PROJECT_BINDING,
        inspect_binding(facade, project_id=proj.project_id, shared_root=proj.shared_root, runtime_root=rt_root),
    )


def _admin_check(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    raw_max = getattr(args, "max_work_items", None)
    max_items = 64 if raw_max is None else int(raw_max)
    if max_items < 1 or max_items > 64:
        raise UsageError("--max-work-items must be between 1 and 64.", code="invalid_argument")
    if args.identity:
        diag = diagnose_machine_identity(resolve_machine_paths(ctx))
        payload = {"status": diag.status, "runtime_root": diag.runtime_root, "issues": list(diag.issues)[:max_items]}
        ok = diag.status == "healthy" and (not args.strict or not diag.issues)
        return CliOutput(OutputKind.MACHINE_IDENTITY_DIAGNOSIS, payload, exit_code=0 if ok else 1)
    proj = resolve_project_ctx(ctx, require_explicit=True)
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=True)
    view = verify_integrity(facade, shared_root=proj.shared_root, max_work_items=max_items)
    ok = bool(
        view.verified and (not args.strict or (not view.warnings and view.coverage.state is CoverageState.VERIFIED))
    )
    return CliOutput(
        OutputKind.DOCTOR_VERIFY,
        view,
        exit_code=0 if ok else 1,
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _admin_repair(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx, require_explicit=True, require_local_binding=True)
    proj_mach = getattr(proj, "machine_name", None)
    actor_machine = proj_mach.value if proj_mach is not None else local_machine_name(ctx)
    raw_max = getattr(args, "max_work_items", None)
    max_items = 64 if raw_max is None else int(raw_max)
    if max_items < 1 or max_items > 64:
        raise UsageError("--max-work-items must be between 1 and 64.", code="invalid_argument")
    retry_intervention = bool(getattr(args, "retry_intervention", False))
    res = audit_repair_project(
        proj.shared_root,
        machine_name=actor_machine,
        max_work_items=max_items,
        retry_intervention=retry_intervention,
        actor=_bound_actor(ctx, proj),
    )
    outcome = res.get("outcome")
    complete = bool(res.get("complete", False))
    healthy = bool(res.get("healthy", outcome == "completed"))
    has_blocked = bool(res.get("blocked_count"))
    is_blocked = outcome == "blocked" or has_blocked or (complete and not healthy)
    is_partial = outcome == "partial" or (not complete and not is_blocked)
    strict = bool(getattr(args, "strict", False))
    if is_blocked:
        ok = False
    elif is_partial:
        ok = not strict
    else:
        ok = healthy
    return CliOutput(
        OutputKind.DOCTOR_REPAIR,
        res,
        exit_code=0 if ok else 1,
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _admin_qualify_mount(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    mode = getattr(args, "mode", "single_host_simulation")
    role = getattr(args, "role", None)
    probe_run_id = getattr(args, "probe_run_id", None)
    if (role is not None or mode == "two_endpoint") and probe_run_id is not None:
        try:
            _validate_probe_run_id(probe_run_id)
        except ValueError as exc:
            raise UsageError(str(exc), code="invalid_probe_run_id") from exc
    proj = resolve_project_ctx(ctx, require_explicit=True)
    force = bool(getattr(args, "force", False))
    res = qualify_mount(
        proj.shared_root,
        runtime_root=resolve_runtime_root(ctx),
        machine_name=local_machine_name(ctx),
        actor=local_actor(ctx),
        mode=mode,
        role=role,
        probe_run_id=probe_run_id,
        rounds=getattr(args, "rounds", 32),
        barrier_timeout_seconds=getattr(args, "barrier_timeout", 30.0),
        force=force,
    )
    exit_code = 0 if (res.qualified or not res.warnings) else 1
    payload: Any = {**res.to_dict(), "forced": True} if force else res
    return CliOutput(
        OutputKind.MOUNT_QUALIFICATION,
        payload,
        exit_code=exit_code,
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _admin_clean(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    raw_max = getattr(args, "max_work_items", None)
    max_work_items = 64 if raw_max is None else int(raw_max)
    if max_work_items < 1:
        raise UsageError("--max-work-items must be >= 1.", code="invalid_argument")
    waived = [
        _validate_cli_id(MachineName, name).value for name in (getattr(args, "waive_unregistered_machines", ()) or ())
    ]
    waived_offline = [
        _validate_cli_id(MachineName, name).value for name in (getattr(args, "waive_offline_machines", ()) or ())
    ]
    proj = resolve_project_ctx(ctx, require_explicit=True, require_local_binding=not bool(args.dry_run))
    actor_machine = proj.machine_name.value if proj.machine_name is not None else local_machine_name(ctx)
    candidates, cov_state, cutoff_utc = _collect_clean_candidates(proj, args, ctx)
    if args.dry_run:
        if waived or waived_offline:
            validate_clean_waivers(
                proj.shared_root,
                task_ids=candidates if cov_state == "verified" else (),
                waive_unregistered_machines=waived,
                waive_offline_machines=waived_offline,
                machine_name=actor_machine,
                actor=_bound_actor(ctx, proj),
            )
        if cov_state == "verified" and candidates:
            if waived or waived_offline:
                eligibility = assess_cleanup_eligibility(
                    proj.shared_root,
                    task_ids=candidates,
                    waive_unregistered_machines=waived,
                    waive_offline_machines=waived_offline,
                )
            else:
                eligibility = assess_cleanup_eligibility(proj.shared_root, task_ids=candidates)
            eligible = list(eligibility.get("eligible_task_ids") or ())
            blocked_ids = list(eligibility.get("blocked_task_ids") or ())
            blocked_map = dict(eligibility.get("blocked") or {})
        else:
            eligible = []
            blocked_ids = []
            blocked_map = {}
        return CliOutput(
            OutputKind.CLEAN,
            {
                "dry_run": True,
                "shared_root": str(proj.shared_root),
                "candidates": candidates,
                "eligible_task_ids": eligible,
                "blocked_task_ids": blocked_ids,
                "skipped": blocked_map,
                "count": len(eligible),
                "coverage_state": cov_state,
                "older_than_seconds": (
                    None
                    if args.task_id is not None
                    else _parse_older_than_seconds("30d" if args.older_than is None else args.older_than)
                ),
                "waived_unregistered_machines": waived,
                "waived_offline_machines": waived_offline,
                "prepared_obligations": [],
                "obligation_steps": 0,
                "obligations_drained": False,
            },
            exit_code=6 if cov_state != "verified" else 0,
            project_header=_project_root_label(proj),
            project_source=proj.source,
        )
    if cov_state != "verified":
        return CliOutput(
            OutputKind.CLEAN,
            {
                "dry_run": False,
                "shared_root": str(proj.shared_root),
                "candidates": [],
                "count": 0,
                "coverage_state": cov_state,
                "waived_unregistered_machines": waived,
                "waived_offline_machines": waived_offline,
                "prepared_obligations": [],
                "obligation_steps": 0,
                "obligations_drained": False,
            },
            exit_code=6,
            project_header=_project_root_label(proj),
            project_source=proj.source,
        )
    res = clean_project(
        proj.shared_root,
        task_ids=candidates,
        machine_name=actor_machine,
        prepare_only=False,
        max_steps=max_work_items,
        waive_unregistered_machines=waived,
        waive_offline_machines=waived_offline,
        older_than_cutoff_utc=cutoff_utc,
        actor=_bound_actor(ctx, proj),
    )
    exit_code = 1 if res.get("blocked_obligations") else 0
    return CliOutput(
        OutputKind.CLEAN,
        res,
        exit_code=exit_code,
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _admin_operation_show(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    _validate_cli_id(OperationId, args.reference)
    proj = resolve_project_ctx(ctx, require_explicit=True)
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=True)
    return CliOutput(
        OutputKind.OPERATION,
        inspect_operation(facade, args.reference, shared_root=proj.shared_root),
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _admin_ready_inspect(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    limit = getattr(args, "limit", None)
    limit_val: int | None = None
    if limit is not None:
        limit_val = int(limit)
        if limit_val < 1 or limit_val > 200:
            raise UsageError("--limit must be between 1 and 200.", code="invalid_argument")
    proj = resolve_project_ctx(ctx, require_explicit=True)
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=True)
    view = inspect_ready_index(facade, shared_root=proj.shared_root)
    if limit_val is not None:
        d = view.to_dict()
        if isinstance(d.get("owners"), list):
            d["owners"] = d["owners"][:limit_val]
        payload: Any = d
    else:
        payload = view
    return CliOutput(
        OutputKind.READY_INSPECT,
        payload,
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _task_log_read(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    try:
        TaskId(args.task_id)
    except ValidationError as exc:
        raise UsageError(f"Invalid task ID {args.task_id!r}: {exc.message}", code="invalid_task_id") from exc
    proj = resolve_project_ctx(ctx)
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=True)
    attempt_id: str | None = None
    if args.attempt_number is not None:
        listing = list_task_attempts(facade, args.task_id, shared_root=proj.shared_root)
        match = next((item for item in listing.attempts if item.attempt_number == args.attempt_number), None)
        if match is None:
            raise OperationalError(
                f"Attempt #{args.attempt_number} not found for task {args.task_id}.", code="attempt_not_found"
            )
        attempt_id = match.attempt_id
    view = read_task_log_range(
        facade,
        args.task_id,
        attempt_id=attempt_id,
        offset=args.offset,
        max_bytes=args.max_bytes,
        shared_root=proj.shared_root,
    )
    return CliOutput(
        OutputKind.TASK_LOG_READ, view, project_header=_project_root_label(proj), project_source=proj.source
    )


def _task_attempts(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    try:
        TaskId(args.task_id)
    except ValidationError as exc:
        raise UsageError(f"Invalid task ID {args.task_id!r}: {exc.message}", code="invalid_task_id") from exc
    limit_val = 20
    if args.attempt_number is None:
        raw_limit = getattr(args, "limit", None)
        limit_val = 20 if raw_limit is None else int(raw_limit)
        if limit_val < 1 or limit_val > 100:
            raise UsageError("--limit must be between 1 and 100.", code="invalid_argument")
    proj = resolve_project_ctx(ctx)
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=True)
    if args.attempt_number is not None:
        detail = show_task_attempt(
            facade,
            args.task_id,
            attempt_number=args.attempt_number,
            shared_root=proj.shared_root,
        )
        if detail is None:
            raise OperationalError(
                f"Attempt #{args.attempt_number} not found for task {args.task_id}.",
                code="attempt_not_found",
            )
        reason = getattr(detail, "reason", None)
        if getattr(detail, "phase", None) == "unavailable" and reason is not None:
            raise OperationalError(
                f"Unable to read attempt #{args.attempt_number} for task {args.task_id}: {reason.code}.",
                code=reason.code,
            )
        return CliOutput(
            OutputKind.TASK_ATTEMPT_SHOW, detail, project_header=_project_root_label(proj), project_source=proj.source
        )
    raw_cursor = getattr(args, "cursor", None)
    try:
        listing = list_task_attempts(
            facade,
            args.task_id,
            shared_root=proj.shared_root,
            limit=limit_val,
            cursor=raw_cursor,
        )
    except ValidationError as exc:
        if raw_cursor is not None and exc.code == "invalid_cursor":
            raise UsageError(exc.message, code="invalid_cursor") from exc
        raise
    return CliOutput(
        OutputKind.TASK_ATTEMPTS,
        listing,
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _admin_upgrade_status(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    if ctx.project_arg is not None:
        shared_root = resolve_project_ctx(ctx).shared_root
        facade = make_query_facade(ctx, shared_root=shared_root, process_wide=True)
        return CliOutput(OutputKind.UPGRADE_REGISTRY_STATUS, inspect_upgrade_status(facade, shared_root=shared_root))
    return CliOutput(
        OutputKind.UPGRADE_REGISTRY_STATUS,
        {
            "active_upgrade": False,
            "code": "NoActiveUpgrade",
            "status": "no_active_upgrade",
            "schema_format": 7,
            "message": "No active upgrade; core runtime supports Format-7 only.",
            "shared_root": None,
        },
    )


def _admin_upgrade_stub(
    action: str,
    kind: OutputKind,
    *,
    require_project: bool,
    args: argparse.Namespace,
    ctx: CliRuntimeContext,
) -> CliOutput:
    shared_root = resolve_project_ctx(ctx, require_explicit=True).shared_root if require_project else None
    return CliOutput(kind, admin_upgrade_action(action, shared_root=shared_root))  # type: ignore[arg-type]


HANDLERS: Mapping[str, HandlerFn] = {
    # project (11)
    "project_init": _project_init,
    "project_register": _project_register,
    "project_list": _project_list,
    "project_drain": _project_drain,
    "project_enable": _project_enable,
    "project_disable": _project_disable,
    "project_remove": _project_remove,
    "status": _status,
    "config_show": _config_show,
    "config_set": _config_set,
    "config_reset": _config_reset,
    # task (11)
    "task_move": _task_move,
    "task_pause": _task_pause,
    "task_resume": _task_resume,
    "task_expedite": _task_expedite,
    "task_placement_set": _task_placement_set,
    "task_gather": _task_gather,
    "task_ungather": _task_ungather,
    "task_list": _task_list,
    "task_dependencies_show": _task_deps_show,
    "task_dependencies_replace": lambda a, c: _task_deps_edit("replace", a, c),
    "task_dependencies_add": lambda a, c: _task_deps_edit("add", a, c),
    "task_dependencies_remove": lambda a, c: _task_deps_edit("remove", a, c),
    # group (14)
    "group_create": _group_create,
    "group_list": _group_list,
    "group_show": _group_show,
    "group_set": _group_set,
    "group_pause": _group_pause,
    "group_resume": _group_resume,
    "group_cancel": _group_cancel,
    "group_retry": _group_retry,
    "group_wake": _group_wake,
    "group_worker_list": _group_worker_list,
    "group_worker_set": _group_worker_set,
    "group_worker_drain": _group_worker_drain,
    "group_worker_resume": _group_worker_resume,
    "group_worker_remove": _group_worker_remove,
    # machine (2)
    "machine_list": _machine_list,
    "machine_show": _machine_show,
    # agent (15)
    "init": _agent_init,
    "agent_start": _agent_start,
    "agent_run": _agent_run,
    "agent_restart": _agent_restart,
    "agent_status": _agent_status,
    "agent_stop": _agent_stop,
    "agent_diagnostics_active": _agent_diag_active,
    "agent_diagnostics_history": _agent_diag_history,
    "agent_diagnostics_repair": _agent_diag_repair,
    "agent_name": _agent_name,
    "agent_reservations": _agent_reservations,
    "agent_config_show": _agent_config_show,
    "agent_config_set": _agent_config_set,
    "agent_config_idle_job_show": _agent_idle_show,
    "agent_config_idle_job_set": _agent_idle_set,
    # admin (19)
    "task_recover_prelaunch": _admin_unstick,
    "project_machine_retire": _admin_retire,
    "project_recover": _admin_rebind,
    "project_binding": _admin_binding,
    "admin_check": _admin_check,
    "admin_repair": _admin_repair,
    "admin_qualify_mount": _admin_qualify_mount,
    "admin_clean": _admin_clean,
    "admin_operation_show": _admin_operation_show,
    "admin_ready_inspect": _admin_ready_inspect,
    "task_log_read": _task_log_read,
    "task_attempts": _task_attempts,
    "admin_upgrade_status": _admin_upgrade_status,
    "admin_upgrade_advance": lambda a, c: _admin_upgrade_stub(
        "advance", OutputKind.UPGRADE_ADVANCE, require_project=False, args=a, ctx=c
    ),
    "admin_upgrade_pause": lambda a, c: _admin_upgrade_stub(
        "pause", OutputKind.UPGRADE_PROJECT, require_project=True, args=a, ctx=c
    ),
    "admin_upgrade_plan": lambda a, c: _admin_upgrade_stub(
        "plan", OutputKind.UPGRADE_REPAIR, require_project=True, args=a, ctx=c
    ),
    "admin_upgrade_apply": lambda a, c: _admin_upgrade_stub(
        "apply", OutputKind.UPGRADE_REPAIR, require_project=True, args=a, ctx=c
    ),
    "admin_upgrade_validate": lambda a, c: _admin_upgrade_stub(
        "validate", OutputKind.UPGRADE_REPAIR, require_project=True, args=a, ctx=c
    ),
    "admin_upgrade_resume": lambda a, c: _admin_upgrade_stub(
        "resume", OutputKind.UPGRADE_PROJECT, require_project=True, args=a, ctx=c
    ),
}

__all__ = ("HANDLERS",)
