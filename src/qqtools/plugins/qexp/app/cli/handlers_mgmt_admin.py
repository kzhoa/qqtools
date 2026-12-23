"""Thin routing handlers for all 72 Management and Admin CLI commands."""

from __future__ import annotations

import argparse
import os
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ...kernel import (
    TERMINAL_TASK_PHASES,
    ClockObservation,
    ClockProviderKind,
    Digest,
    Incarnation,
    MachineName,
    PlacementMode,
    TaskPlacement,
    format_utc_seconds,
)
from ...machine import MachineConfigStore, ProjectRegistry, SharedRetirementEvidence, diagnose_machine_identity
from ...project import GroupObservationPolicy, ProjectStore
from ...projections.coverage import CoverageState
from ...projections.dependencies.index import read_task_depends_on_blob
from ...storage.codec import canonical_json_digest
from ..commands.activation import restart_local_agent, start_local_agent, stop_local_agent
from ..commands.admin_ops import (
    admin_upgrade_action,
    clean_project,
    qualify_mount,
    rebind_project,
    repair_agent_diagnostics,
    repair_project,
    retire_machine,
    unstick_attempt,
)
from ..commands.context import resolve_target
from ..commands.group_ops import (
    cancel_group,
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
    reset_project_config,
    set_agent_config,
    set_agent_name,
    set_idle_job_config,
    set_project_config,
    show_idle_job_config,
)
from ..commands.models import UNSET, BatchMutationResult, OperationalError, UsageError
from ..commands.setup_lifecycle import (
    disable_project,
    drain_project,
    enable_project,
    init_agent_runtime,
    init_project,
    register_project,
    remove_project,
)
from ..commands.task_ops import (
    collect_frozen_targets,
    edit_task_dependencies,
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
    list_groups,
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
from ..queries.summary import _enrich_ps_rows
from .dispatch import (
    CliRuntimeContext,
    HandlerFn,
    local_actor,
    local_machine_name,
    make_query_facade,
    resolve_machine_paths,
    resolve_project_ctx,
    resolve_runtime_root,
)
from .output import CliOutput, OutputKind

_SECTION_MAP: Mapping[str, str] = {
    "lease": "lease",
    "progress": "progress",
    "launch-handoff": "launch_handoff",
    "launch_handoff": "launch_handoff",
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


def _now_clock() -> ClockObservation:
    stamp = format_utc_seconds(datetime.now(timezone.utc))
    return ClockObservation(
        observed_at=stamp,
        provider=ClockProviderKind.LOCAL_WALL,
        uncertainty_seconds=0.0,
        usable_for_cross_host_fence=False,
    )


def _project_root_label(proj: Any) -> str:
    return str(proj.project_root)


def _parse_int_opt(raw: object, *, default: int, name: str) -> int:
    if raw is None:
        return default
    try:
        val = int(str(raw), 10)
    except ValueError as exc:
        raise UsageError(f"Invalid integer for {name}: {raw!r}.", code="invalid_integer") from exc
    if val < 1:
        raise UsageError(f"{name} must be >= 1.", code="invalid_integer")
    return val


def _retire_plan_id(*, project_id: str, machine_name: str, generation: str) -> str:
    return canonical_json_digest(
        {
            "project_id": project_id,
            "machine_name": machine_name,
            "registration_generation": generation,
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


def _collect_clean_candidates(proj: Any, args: argparse.Namespace, ctx: CliRuntimeContext) -> tuple[list[str], str]:
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=bool(args.dry_run))
    if args.task_id:
        tview = inspect_task(facade, args.task_id, shared_root=proj.shared_root, enable_pull=False)
        cov_state = tview.coverage.state.value
        if cov_state != "verified":
            return [], cov_state
        return ([args.task_id] if tview.phase in TERMINAL_TASK_PHASES else []), cov_state
    older_s = _parse_older_than_seconds(args.older_than)
    limit = max(1, int(args.limit or 100))
    now_dt = datetime.now(timezone.utc)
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
    return candidates, cov_state


def _resolve_cli_path(raw: str, ctx: CliRuntimeContext) -> str:
    expanded = os.path.expanduser(raw)
    if os.path.isabs(expanded):
        return os.path.normpath(expanded)
    return os.path.normpath(os.path.join(os.fspath(ctx.cwd), expanded))


# ---------------------------------------------------------------------------
# Project (11)
# ---------------------------------------------------------------------------


def _project_init(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    target = _resolve_cli_path(args.path, ctx) if args.path else str(ctx.cwd)
    res = init_project(target, machine_name=local_machine_name(ctx))
    return CliOutput(OutputKind.PROJECT_OPERATION, {"action": "init", "project": res.to_dict()})


def _project_register(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    rt_root = resolve_runtime_root(ctx)
    raw_targets = list(args.paths or ())
    if raw_targets:
        targets = [_resolve_cli_path(p, ctx) for p in raw_targets]
    elif args.from_pool:
        snap_existing = ProjectRegistry(resolve_machine_paths(ctx)).load_snapshot()
        targets = [b.shared_root for b in snap_existing.bindings]
        if not targets:
            candidates = sorted(
                str(child)
                for child in ctx.cwd.iterdir()
                if child.is_dir() and (child / ".qexp" / "schema" / "version.json").is_file()
            )
            targets = candidates
        if not targets:
            raise UsageError(
                "No projects found in local pool or current directory for --from-pool.",
                code="missing_project_path",
            )
    else:
        targets = [str(ctx.cwd)]
    bindings = [
        register_project(rt_root, path, allow_supersede=bool(args.adopt_existing), env=ctx.env).to_dict()
        for path in targets
    ]
    snap = ProjectRegistry(resolve_machine_paths(ctx)).load_snapshot()
    return CliOutput(
        OutputKind.PROJECT_REGISTER,
        {"projects": bindings, "registered": bindings, "count": len(bindings), "revision": snap.revision.value},
    )


def _project_list(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    paths = resolve_machine_paths(ctx)
    snap = ProjectRegistry(paths).load_snapshot()
    rows = [b.to_dict() for b in snap.bindings]
    return CliOutput(OutputKind.PROJECT_LIST, {"projects": rows, "revision": snap.revision.value, "count": len(rows)})


def _project_drain(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    res = drain_project(
        resolve_runtime_root(ctx),
        _resolve_cli_path(args.path, ctx),
        wait=bool(args.wait),
        timeout_seconds=args.timeout,
        env=ctx.env,
    )
    exit_code = 0 if res.outcome == "drained" else (124 if res.outcome == "timed_out" else 1)
    return CliOutput(
        OutputKind.PROJECT_OPERATION,
        {"action": "drain", "result": res.to_dict()},
        exit_code=exit_code,
        stderr_lines=res.warnings,
    )


def _project_enable(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    selector = args.selector or ctx.project_arg or str(ctx.cwd)
    binding = enable_project(resolve_runtime_root(ctx), selector, env=ctx.env)
    return CliOutput(OutputKind.PROJECT_OPERATION, {"action": "enable", "binding": binding.to_dict()})


def _project_disable(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    selector = args.selector or ctx.project_arg or str(ctx.cwd)
    binding = disable_project(resolve_runtime_root(ctx), selector, env=ctx.env)
    return CliOutput(OutputKind.PROJECT_OPERATION, {"action": "disable", "binding": binding.to_dict()})


def _project_remove(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    binding = remove_project(resolve_runtime_root(ctx), args.selector, env=ctx.env)
    return CliOutput(OutputKind.PROJECT_OPERATION, {"action": "remove", "binding": binding.to_dict()})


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
    if section in (None, "lease"):
        lease = reader.read_lease_policy()
        payload["lease"] = {
            "ttl_seconds": lease.ttl_seconds,
            "renew_interval_seconds": lease.renew_interval_seconds,
            "max_clock_skew_seconds": lease.max_clock_skew_seconds,
            "clock_observation_max_age_seconds": lease.clock_observation_max_age_seconds,
            "clock_provider_margin_seconds": lease.clock_provider_margin_seconds,
            "renewal_commit_margin_seconds": lease.renewal_commit_margin_seconds,
            "clock_provider_priority": [p.value for p in lease.clock_provider_priority],
        }
    if section in (None, "progress"):
        payload["progress"] = show_progress_policy(
            facade.project_layout(proj.shared_root), store=facade.store
        ).to_dict()
    if section in (None, "launch_handoff"):
        payload["launch_handoff"] = reader.read_launch_handoff_policy().to_dict()
    return CliOutput(OutputKind.CONFIG, payload, project_header=_project_root_label(proj), project_source=proj.source)


def _config_set(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx)
    section = _SECTION_MAP[args.section]
    values: dict[str, Any] = {}
    if section == "progress":
        if args.interval_seconds is not None:
            values["sample_interval_seconds"] = args.interval_seconds
    elif section == "launch_handoff":
        if args.timeout_seconds is not None:
            values["handoff_timeout_seconds"] = args.timeout_seconds
    else:
        for attr in (
            "ttl_seconds",
            "renew_interval_seconds",
            "max_clock_skew_seconds",
            "clock_observation_max_age_seconds",
            "clock_provider_margin_seconds",
            "renewal_commit_margin_seconds",
        ):
            val = getattr(args, attr, None)
            if val is not None:
                values[attr] = val
        if args.clock_provider_priority:
            values["clock_provider_priority"] = [
                item.strip() for item in args.clock_provider_priority.split(",") if item.strip()
            ]
    res = set_project_config(proj.shared_root, section, values, machine_name=local_machine_name(ctx))  # type: ignore[arg-type]
    return CliOutput(OutputKind.CONFIG, res, project_header=_project_root_label(proj), project_source=proj.source)


def _config_reset(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx)
    section = _SECTION_MAP[args.section]
    res = reset_project_config(proj.shared_root, section, machine_name=local_machine_name(ctx))  # type: ignore[arg-type]
    return CliOutput(OutputKind.CONFIG, res, project_header=_project_root_label(proj), project_source=proj.source)


# ---------------------------------------------------------------------------
# Task (11)
# ---------------------------------------------------------------------------


def _freeze_write(ctx: CliRuntimeContext, proj: Any, targets: list[str], *, allow_phase_handle: bool = True) -> Any:
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=False)
    return collect_frozen_targets(
        proj.shared_root,
        targets,
        runtime_root=resolve_runtime_root(ctx),
        project_id=proj.project_id,
        facade=facade,
        allow_phase_handle=allow_phase_handle,
    )


def _task_move(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx)
    frozen = _freeze_write(ctx, proj, list(args.targets))
    res = move_tasks(
        proj.shared_root,
        frozen,
        position="front" if args.front else "back",
        dry_run=bool(getattr(args, "dry_run", False)),
        actor=local_actor(ctx),
    )
    return CliOutput(
        OutputKind.TASK_QUEUE_CONTROL,
        res,
        exit_code=_batch_exit(res),
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _task_pause(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx)
    frozen = _freeze_write(ctx, proj, list(args.targets))
    res = pause_tasks(
        proj.shared_root,
        frozen,
        dry_run=bool(getattr(args, "dry_run", False)),
        actor=local_actor(ctx),
    )
    return CliOutput(
        OutputKind.TASK_QUEUE_CONTROL,
        res,
        exit_code=_batch_exit(res),
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _task_resume(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx)
    frozen = _freeze_write(ctx, proj, list(args.targets))
    res = resume_tasks(
        proj.shared_root,
        frozen,
        dry_run=bool(getattr(args, "dry_run", False)),
        actor=local_actor(ctx),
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
    proj = resolve_project_ctx(ctx)
    frozen = _freeze_write(ctx, proj, list(args.targets))
    if args.group_pool:
        placement = TaskPlacement(mode=PlacementMode.GROUP, machines=())
    else:
        machines = tuple(sorted({MachineName(w) for w in (args.placement_workers or ())}, key=lambda m: m.value))
        placement = TaskPlacement(mode=PlacementMode.MACHINES, machines=machines)
    is_dry = bool(getattr(args, "dry_run", False))
    results = [
        set_task_placement(proj.shared_root, item, placement, dry_run=is_dry, actor=local_actor(ctx)) for item in frozen
    ]
    exit_code = 1 if any(_batch_exit(r) != 0 for r in results) else 0
    payload: Any = (
        results[0] if len(results) == 1 else {"operation": "placement_set", "items": [r.to_dict() for r in results]}
    )
    return CliOutput(
        OutputKind.TASK_QUEUE_CONTROL,
        payload,
        exit_code=exit_code,
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _task_gather(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx)
    frozen = _freeze_write(ctx, proj, [args.target], allow_phase_handle=False)
    res = gather_tasks(
        proj.shared_root,
        frozen,
        machine_name=args.worker,
        dry_run=bool(args.dry_run),
        actor=local_actor(ctx),
    )
    return CliOutput(
        OutputKind.TASK_QUEUE_CONTROL,
        res,
        exit_code=_batch_exit(res),
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _task_ungather(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx)
    frozen = _freeze_write(ctx, proj, [args.target], allow_phase_handle=False)
    res = ungather_tasks(proj.shared_root, frozen, dry_run=bool(args.dry_run), actor=local_actor(ctx))
    return CliOutput(
        OutputKind.TASK_QUEUE_CONTROL,
        res,
        exit_code=_batch_exit(res),
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


_VALID_TASK_LIST_FIELDS: frozenset[str] = frozenset(
    {
        "task",
        "phase",
        "name",
        "group",
        "resources",
        "placement",
        "rank",
        "paused",
        "progress",
        "overall",
        "metrics",
        "eta",
        "dependencies",
        "reason",
        "updated",
        "note",
    }
)
_ENRICH_TASK_LIST_FIELDS: frozenset[str] = frozenset(
    {"progress", "overall", "metrics", "eta", "dependencies", "reason", "placement"}
)


def _parse_task_list_fields(raw_fields: str | None) -> tuple[str, ...] | None:
    if not raw_fields:
        return None
    parts = [part.strip().lower() for part in raw_fields.split(",") if part.strip()]
    if not parts:
        raise UsageError("--fields requires at least one field name.", code="invalid_argument")
    unknown = [p for p in parts if p not in _VALID_TASK_LIST_FIELDS]
    if unknown:
        raise UsageError(
            f"Unknown task list field(s): {', '.join(unknown)}. Valid fields: {', '.join(sorted(_VALID_TASK_LIST_FIELDS))}.",
            code="invalid_argument",
        )
    deduped: list[str] = ["task"]
    for p in parts:
        if p not in deduped:
            deduped.append(p)
    return tuple(deduped)


def _task_list(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    view_name = getattr(args, "view", None)
    raw_fields = getattr(args, "fields", None)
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

    proj = resolve_project_ctx(ctx)
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=True)

    def _postprocess(items: tuple[Mapping[str, Any], ...]) -> tuple[Mapping[str, Any], ...]:
        ordered = (
            tuple(
                sorted(
                    items,
                    key=lambda row: (
                        str(row.get("phase_changed_at") or row.get("created_at") or ""),
                        str(row.get("task_id") or ""),
                    ),
                    reverse=True,
                )
            )
            if order == "latest"
            else items
        )
        if not needs_enrich or not ordered:
            return ordered
        layout = facade.project_layout(proj.shared_root)
        reader = facade.project_reader(proj.shared_root)
        return facade.run_read_only(
            lambda: _enrich_ps_rows(facade, layout, reader, ordered, budget=[min(50, len(ordered))])
        )

    if args.page_size is not None or args.cursor is not None:
        page_size = _parse_int_opt(args.page_size, default=50, name="page-size")
        page = list_tasks_page(
            facade,
            shared_root=proj.shared_root,
            phase=args.phase,
            group=args.group,
            name=args.name,
            page_size=page_size,
            cursor=args.cursor,
        )
        items = _postprocess(page.items)
        payload: Any = (
            {
                **page.to_dict(),
                "items": list(items),
                "view": view_name,
                "fields": list(parsed_fields) if parsed_fields else None,
            }
            if (view_name is not None or parsed_fields is not None or items is not page.items)
            else page
        )
        return CliOutput(
            OutputKind.TASK_PAGE, payload, project_header=_project_root_label(proj), project_source=proj.source
        )
    listing = list_tasks(
        facade,
        shared_root=proj.shared_root,
        phase=args.phase,
        group=args.group,
        name=args.name,
        limit=args.limit or 50,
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
    proj = resolve_project_ctx(ctx)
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
    decision = edit_task_dependencies(proj.shared_root, target.task_id, dep_ids, mode=mode, actor=local_actor(ctx))  # type: ignore[arg-type]
    return CliOutput(
        OutputKind.DEPENDENCIES, decision, project_header=_project_root_label(proj), project_source=proj.source
    )


# ---------------------------------------------------------------------------
# Group (14)
# ---------------------------------------------------------------------------


def _group_create(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx)
    workers = {w: {"scheduling_role": "primary", "gpu_limit_gpus": None} for w in (args.workers or ())} or None
    agg = create_group(proj.shared_root, args.name, workers=workers, actor=local_actor(ctx))
    return CliOutput(
        OutputKind.GROUP_STATE_CHANGE, agg, project_header=_project_root_label(proj), project_source=proj.source
    )


def _group_list(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx)
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=True)
    page_size = _parse_int_opt(args.page_size, default=50, name="page-size")
    offset = 0
    if args.cursor is not None:
        if not str(args.cursor).isdigit():
            raise UsageError(f"Invalid --cursor {args.cursor!r}.", code="invalid_cursor")
        offset = int(str(args.cursor), 10)
    view = list_groups(facade, shared_root=proj.shared_root, limit=max(256, offset + page_size))
    items = list(view.groups)
    if args.dispatch:
        items = [g for g in items if g.get("dispatch_state") == args.dispatch]
    elif not getattr(args, "all_groups", False) and not args.worker_state and not args.attention:
        items = [
            g
            for g in items
            if g.get("dispatch_state") == "active"
            or int(g.get("active_worker_count") or 0) > 0
            or bool(g.get("pending_submission"))
            or int(g.get("active_barriers") or 0) > 0
        ]
    if args.worker_state:
        items = [
            g
            for g in items
            if isinstance(g.get("worker_states"), Mapping) and args.worker_state in g["worker_states"].values()
        ]
    if args.attention:
        items = [g for g in items if bool(g.get("attention") or g.get("pending_submission"))]
    page = items[offset : offset + page_size]
    next_cursor = str(offset + page_size) if (offset + page_size) < len(items) else None
    payload = {
        **view.to_dict(),
        "groups": page,
        "total_count": len(items),
        "next_cursor": next_cursor,
        "has_more": next_cursor is not None,
    }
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
    missing = view.reason is not None and view.reason.code == "group_not_found"
    return CliOutput(
        OutputKind.GROUP_SHOW,
        view,
        exit_code=1 if missing else 0,
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _group_set(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx)
    mode = "on" if args.live_progress_choice else "off"
    agg = set_group_config(proj.shared_root, args.name, live_progress_mode=mode, actor=local_actor(ctx))
    payload = _group_progress_payload(agg.name.value, agg.observation_policy, revision=agg.rev.value)
    return CliOutput(
        OutputKind.GROUP_PROGRESS_POLICY,
        payload,
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _group_pause(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx)
    return CliOutput(
        OutputKind.GROUP_STATE_CHANGE,
        pause_group(proj.shared_root, args.name, actor=local_actor(ctx)),
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _group_resume(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx)
    return CliOutput(
        OutputKind.GROUP_STATE_CHANGE,
        resume_group(proj.shared_root, args.name, actor=local_actor(ctx), runtime_root=resolve_runtime_root(ctx)),
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _group_cancel(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx)
    res = cancel_group(
        proj.shared_root,
        args.name,
        terminate_running=bool(args.all),
        actor=local_actor(ctx),
        runtime_root=resolve_runtime_root(ctx),
    )
    payload = {**res.to_dict(), "group_name": args.name}
    return CliOutput(
        OutputKind.GROUP_CANCEL,
        payload,
        exit_code=_batch_exit(res),
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _group_retry(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx)
    res = retry_group(proj.shared_root, args.name, actor=local_actor(ctx), runtime_root=resolve_runtime_root(ctx))
    payload = {**res.to_dict(), "group_name": args.name}
    return CliOutput(
        OutputKind.GROUP_RETRY,
        payload,
        exit_code=_batch_exit(res),
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _group_wake(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx)
    res = wake_group(proj.shared_root, args.name, runtime_root=resolve_runtime_root(ctx))
    return CliOutput(
        OutputKind.GROUP_STATE_CHANGE, res, project_header=_project_root_label(proj), project_source=proj.source
    )


def _group_worker_list(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx)
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=True)
    return CliOutput(
        OutputKind.GROUP_MACHINES,
        list_group_workers(facade, args.group_name, shared_root=proj.shared_root),
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _group_worker_set(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx)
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
        actor=local_actor(ctx),
    )
    return CliOutput(
        OutputKind.GROUP_WORKER_CHANGE, agg, project_header=_project_root_label(proj), project_source=proj.source
    )


def _group_worker_drain(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx)
    res = drain_group_worker(proj.shared_root, args.group_name, args.worker_machine, actor=local_actor(ctx))
    return CliOutput(
        OutputKind.GROUP_WORKER_CHANGE, res, project_header=_project_root_label(proj), project_source=proj.source
    )


def _group_worker_resume(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx)
    agg = resume_group_worker(proj.shared_root, args.group_name, args.worker_machine, actor=local_actor(ctx))
    return CliOutput(
        OutputKind.GROUP_WORKER_CHANGE, agg, project_header=_project_root_label(proj), project_source=proj.source
    )


def _group_worker_remove(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx)
    agg = remove_group_worker(
        proj.shared_root,
        args.group_name,
        args.worker_machine,
        terminate_running=bool(args.all),
        actor=local_actor(ctx),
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
    res = init_agent_runtime(
        resolve_runtime_root(ctx),
        machine_name=args.init_machine,
        agent_mode=args.agent_mode,
        detach_old_runtime=bool(getattr(args, "detach_old_runtime", False)),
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
        projects = [
            {
                "project_id": b.project_id.value,
                "shared_root": b.shared_root,
                "state": "enabled" if b.enabled else "disabled",
                "write_eligible": b.enabled,
                "reason": None,
            }
            for b in snap.bindings
        ]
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


def _filter_diag_items(items: tuple[dict[str, Any], ...], args: argparse.Namespace) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in items:
        if getattr(args, "project_id", None) and item.get("project_id") != args.project_id:
            continue
        if getattr(args, "reason", None) and item.get("code") != args.reason and item.get("reason") != args.reason:
            continue
        if getattr(args, "producer", None) and item.get("producer") != args.producer:
            continue
        if getattr(args, "scope", None) and item.get("scope") != args.scope:
            continue
        out.append(item)
    return out


def _agent_diag_active(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    facade = make_query_facade(ctx, process_wide=True)
    view = inspect_diagnostics(facade, mode="active", runtime_root=resolve_runtime_root(ctx), limit=args.limit)
    filtered = _filter_diag_items(view.items, args)
    return CliOutput(OutputKind.SCHEDULER_DIAGNOSTICS, {**view.to_dict(), "items": filtered})


def _agent_diag_history(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    facade = make_query_facade(ctx, process_wide=True)
    view = inspect_diagnostics(
        facade, mode="history", runtime_root=resolve_runtime_root(ctx), limit=args.limit, cursor=args.cursor
    )
    filtered = _filter_diag_items(view.items, args)
    return CliOutput(OutputKind.SCHEDULER_DIAGNOSTICS, {**view.to_dict(), "items": filtered})


def _agent_diag_repair(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    if args.dry_run:
        facade = make_query_facade(ctx, process_wide=True)
        diag = inspect_diagnostics(facade, mode="active", runtime_root=resolve_runtime_root(ctx))
        return CliOutput(OutputKind.SCHEDULER_DIAGNOSTICS, {"dry_run": True, "active": diag.to_dict()})
    res = repair_agent_diagnostics(resolve_runtime_root(ctx), env=ctx.env)
    return CliOutput(OutputKind.SCHEDULER_DIAGNOSTICS, res)


def _agent_name(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    rt_root = resolve_runtime_root(ctx)
    if args.set_to:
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


def _agent_config_show(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    cfg = MachineConfigStore(resolve_machine_paths(ctx)).load_readonly()
    return CliOutput(OutputKind.CONFIG, {"config": None if cfg is None else cfg.to_dict()})


def _agent_config_set(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    unsupported = [
        flag
        for attr, flag in (
            ("log_max_size", "--log-max-size"),
            ("external_vram_threshold_mib", "--external-vram-threshold-mib"),
            ("external_vram_policy", "--external-vram-policy"),
        )
        if getattr(args, attr, None) is not None
    ]
    if unsupported:
        raise UsageError(
            f"Unsupported agent config option(s) in current Format-7 AgentConfig: {', '.join(unsupported)}.",
            code="unsupported_config_option",
        )
    rt_root = resolve_runtime_root(ctx)
    results = []
    if args.name:
        results.append(set_agent_name(rt_root, args.name, env=ctx.env).to_dict())
    if args.agent_mode:
        results.append(set_agent_config(rt_root, agent_mode=args.agent_mode, env=ctx.env).to_dict())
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
        working_directory=args.working_directory,
        env=ctx.env,
    )
    return CliOutput(OutputKind.IDLE_JOB, res)


# ---------------------------------------------------------------------------
# Admin (19)
# ---------------------------------------------------------------------------


def _admin_unstick(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx)
    res = unstick_attempt(
        proj.shared_root,
        resolve_runtime_root(ctx),
        args.task_id,
        args.expected_target,
        machine_name=local_machine_name(ctx),
        actor=local_actor(ctx),
        environ=ctx.env,
    )
    return CliOutput(
        OutputKind.TASK_RECOVER_PRELAUNCH, res, project_header=_project_root_label(proj), project_source=proj.source
    )


def _admin_retire(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx, explicit_path=args.path, require_explicit=True)
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=bool(args.plan))
    reg = facade.project_reader(proj.shared_root).read_machine_registration(
        MachineName(args.project_machine), ensure_durable=False
    )
    if reg is None:
        raise OperationalError(
            f"Machine {args.project_machine!r} is not registered in this project.", code="machine_not_found"
        )
    pid_str = "" if proj.project_id is None else proj.project_id.value
    plan_id = _retire_plan_id(
        project_id=pid_str,
        machine_name=reg.machine_name.value,
        generation=reg.registration_generation.value,
    )
    if args.plan:
        return CliOutput(
            OutputKind.PROJECT_OPERATION,
            {
                "action": "retire_plan",
                "plan_id": plan_id,
                "project_id": pid_str,
                "machine_name": reg.machine_name.value,
                "registration_generation": reg.registration_generation.value,
                "status": reg.status,
            },
        )
    if args.apply != plan_id:
        raise OperationalError(
            f"Retire plan ID mismatch: expected {plan_id!r}, got {args.apply!r}.",
            code="plan_id_mismatch",
            details={"expected_plan_id": plan_id, "provided_plan_id": args.apply},
        )
    res = retire_machine(
        proj.shared_root,
        args.project_machine,
        expected_generation=reg.registration_generation,
        reason="admin_retire",
        reclaimer_clock=_now_clock(),
        actor=local_actor(ctx),
    )
    return CliOutput(OutputKind.PROJECT_OPERATION, {"action": "retire", "plan_id": plan_id, "result": res})


def _admin_rebind(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    paths = resolve_machine_paths(ctx)
    registry = ProjectRegistry(paths)
    binding = registry.resolve_selector(registry.load_snapshot(), args.selector)
    shared_root = Path(binding.shared_root)
    shared_proof: SharedRetirementEvidence | None = None
    pstore = ProjectStore(shared_root)
    report = pstore.inspect_retirement_evidence(binding.machine_name, reclaimer_clock=_now_clock())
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
    action = "confirm" if args.confirm_generation else ("prepare" if args.authorize_rebind else "preview")
    res = rebind_project(
        paths.root,
        binding.project_id,
        action=action,  # type: ignore[arg-type]
        shared_proof=shared_proof,
        operation_id=args.operation_id,
        expected_digest=args.expected,
        confirm_generation=args.confirm_generation,
        env=ctx.env,
    )
    return CliOutput(OutputKind.PROJECT_OPERATION, {"action": "rebind", "result": res})


def _admin_binding(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    rt_root = resolve_runtime_root(ctx)
    explicit = args.project if hasattr(args, "project") and args.project is not None else args.selector
    facade = make_query_facade(ctx, process_wide=True)
    if explicit is not None:
        proj = resolve_project_ctx(ctx, explicit_path=explicit)
        return CliOutput(
            OutputKind.PROJECT_BINDING,
            inspect_binding(facade, project_id=proj.project_id, shared_root=proj.shared_root, runtime_root=rt_root),
        )
    return CliOutput(OutputKind.PROJECT_BINDING, inspect_binding(facade, runtime_root=rt_root))


def _admin_check(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    max_items = int(getattr(args, "max_work_items", 64) or 64)
    if max_items < 1:
        raise UsageError("--max-work-items must be >= 1.", code="invalid_argument")
    if args.identity:
        diag = diagnose_machine_identity(resolve_machine_paths(ctx))
        payload = {"status": diag.status, "runtime_root": diag.runtime_root, "issues": list(diag.issues)[:max_items]}
        ok = diag.status == "healthy" and (not args.strict or not diag.issues)
        return CliOutput(OutputKind.MACHINE_IDENTITY_DIAGNOSIS, payload, exit_code=0 if ok else 1)
    proj = resolve_project_ctx(ctx, require_explicit=True)
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=True)
    view = verify_integrity(facade, shared_root=proj.shared_root)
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
    proj = resolve_project_ctx(ctx, require_explicit=True)
    max_items = int(getattr(args, "max_work_items", 64) or 64)
    if max_items < 1:
        raise UsageError("--max-work-items must be >= 1.", code="invalid_argument")
    res = repair_project(
        proj.shared_root,
        machine_name=local_machine_name(ctx),
        max_steps=max_items,
        rebuild_projections=True,
        actor=local_actor(ctx),
    )
    if getattr(args, "retry_intervention", False):
        res = {**res, "retry_intervention": True}
    strict_ok = not getattr(args, "strict", False) or (
        bool(res.get("obligations_drained", True)) and not res.get("warnings")
    )
    ok = bool(res.get("obligations_drained", True)) and strict_ok
    return CliOutput(
        OutputKind.DOCTOR_REPAIR,
        res,
        exit_code=0 if ok else 1,
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _admin_qualify_mount(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx, require_explicit=True)
    res = qualify_mount(
        proj.shared_root,
        runtime_root=resolve_runtime_root(ctx),
        machine_name=local_machine_name(ctx),
        actor=local_actor(ctx),
        mode=getattr(args, "mode", "single_host_simulation"),
        role=getattr(args, "role", None),
        probe_run_id=getattr(args, "probe_run_id", None),
        rounds=getattr(args, "rounds", 32),
        barrier_timeout_seconds=getattr(args, "barrier_timeout", 30.0),
    )
    exit_code = 0 if (res.qualified or not res.warnings) else 1
    payload: Any = {**res.to_dict(), "forced": True} if getattr(args, "force", False) else res
    return CliOutput(
        OutputKind.MOUNT_QUALIFICATION,
        payload,
        exit_code=exit_code,
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _admin_clean(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx, require_explicit=True)
    candidates, cov_state = _collect_clean_candidates(proj, args, ctx)
    waived = list(getattr(args, "waive_unregistered_machines", ()) or ())
    if args.dry_run:
        return CliOutput(
            OutputKind.CLEAN,
            {
                "dry_run": True,
                "shared_root": str(proj.shared_root),
                "candidates": candidates,
                "count": len(candidates),
                "coverage_state": cov_state,
                "older_than_seconds": _parse_older_than_seconds(args.older_than),
                "waived_unregistered_machines": waived,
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
                "prepared_obligations": [],
                "obligation_steps": 0,
                "obligations_drained": False,
            },
            exit_code=6,
            project_header=_project_root_label(proj),
            project_source=proj.source,
        )
    if waived:
        raise UsageError(
            "--waive-unregistered-machine is not supported by clean_project yet.",
            code="unsupported_clean_option",
        )
    res = clean_project(
        proj.shared_root,
        task_ids=candidates,
        machine_name=local_machine_name(ctx),
        prepare_only=False,
        max_steps=max(1, int(args.max_work_items)),
        actor=local_actor(ctx),
    )
    return CliOutput(OutputKind.CLEAN, res, project_header=_project_root_label(proj), project_source=proj.source)


def _admin_operation_show(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx, require_explicit=True)
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=True)
    return CliOutput(
        OutputKind.OPERATION,
        inspect_operation(facade, args.reference, shared_root=proj.shared_root),
        project_header=_project_root_label(proj),
        project_source=proj.source,
    )


def _admin_ready_inspect(args: argparse.Namespace, ctx: CliRuntimeContext) -> CliOutput:
    proj = resolve_project_ctx(ctx, require_explicit=True)
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=True)
    view = inspect_ready_index(facade, shared_root=proj.shared_root)
    limit = getattr(args, "limit", None)
    if limit is not None:
        if int(limit) < 1:
            raise UsageError("--limit must be >= 1.", code="invalid_argument")
        d = view.to_dict()
        if isinstance(d.get("owner_scopes"), list):
            d["owner_scopes"] = d["owner_scopes"][: int(limit)]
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
    proj = resolve_project_ctx(ctx)
    facade = make_query_facade(ctx, shared_root=proj.shared_root, process_wide=True)
    if args.attempt_number is not None:
        listing = list_task_attempts(facade, args.task_id, shared_root=proj.shared_root)
        match = next((item for item in listing.attempts if item.attempt_number == args.attempt_number), None)
        if match is None:
            raise OperationalError(
                f"Attempt #{args.attempt_number} not found for task {args.task_id}.",
                code="attempt_not_found",
            )
        detail = show_task_attempt(facade, args.task_id, match.attempt_id, shared_root=proj.shared_root)
        return CliOutput(
            OutputKind.TASK_ATTEMPT_SHOW, detail, project_header=_project_root_label(proj), project_source=proj.source
        )
    listing = list_task_attempts(facade, args.task_id, shared_root=proj.shared_root)
    raw_cursor = getattr(args, "cursor", None)
    raw_limit = getattr(args, "limit", None)
    if raw_cursor is not None or raw_limit is not None:
        offset = 0
        if raw_cursor is not None:
            if not str(raw_cursor).isdigit():
                raise UsageError(
                    f"Invalid --cursor {raw_cursor!r}; expected non-negative integer.", code="invalid_cursor"
                )
            offset = int(raw_cursor)
        limit_val = int(raw_limit) if raw_limit is not None else len(listing.attempts)
        if limit_val < 1:
            raise UsageError("--limit must be >= 1.", code="invalid_argument")
        d = listing.to_dict()
        atts = list(d.get("attempts") or ())
        sliced = atts[offset : offset + limit_val]
        next_cur = str(offset + limit_val) if (offset + limit_val) < len(atts) else None
        d["attempts"] = sliced
        d["next_cursor"] = next_cur
        d["has_more"] = next_cur is not None
        payload: Any = d
    else:
        payload = listing
    return CliOutput(
        OutputKind.TASK_ATTEMPTS,
        payload,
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
