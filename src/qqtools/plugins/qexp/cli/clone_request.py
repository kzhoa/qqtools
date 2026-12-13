"""Request normalization for `qexp clone`."""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from ..agent.context import ExecutionContext, MachineRuntime
from ..commands.task import reject_cleanup_blocked
from ..config_types import RootConfig
from ..layout import load_context
from ..manifest import normalize_command_submission
from ..project_resolution import resolve_submission_project
from ..runtime.dependencies import is_committed_submission_task
from ..runtime.group_namespace import GroupRecordNotFound, read_group
from ..runtime.paths import group_path, submission_path
from ..runtime.records import TaskRecord, normalize_group_record, validate_identifier
from ..runtime.store import read_json
from ..runtime.submission_plan import SubmissionTargetInvalid
from ..runtime.task_env import (
    TaskEnvError,
    extract_leading_env_and_command,
    parse_cli_env_assignment,
    validate_env_key,
    validate_explicit_env,
    validate_inherit_mode,
    validate_operation_task_env,
)
from ..runtime.tasks import load_task
from ..submission_contracts import ProjectSelection, SubmissionRequest
from ..task_live_progress import validate_live_progress_selection, warn_invalid_live_progress_selection
from .errors import CliOperationalError, CliUsageError
from .naming import derive_task_name
from .submission import SubmissionInputError, SubmissionOperationalError, resolve_submission_dependencies
from .target_resolver import resolve_target


def resolve_clone_project(
    args: argparse.Namespace,
    *,
    invocation_cwd: Path,
    on_project_resolved: Callable[[ProjectSelection], None] | None = None,
) -> ProjectSelection:
    """Resolve the target Project for `qexp clone` before loading runtime config."""
    if getattr(args, "quiet", False) and getattr(args, "format", "human") == "json":
        raise SubmissionInputError("--quiet cannot be combined with JSON output.")
    if getattr(args, "quiet", False) and getattr(args, "dry_run", False):
        raise SubmissionInputError("--quiet cannot be combined with --dry-run.")

    explicit_project = getattr(args, "project", None)
    environment_value = os.environ.get("QEXP_SHARED_ROOT")
    args._submission_resolution_started = True
    args._submission_mode = "command"
    try:
        saved_context = load_context() if explicit_project is None and environment_value is None else None
    except (OSError, TypeError, ValueError) as exc:
        raise SubmissionInputError(str(exc)) from exc
    try:
        selection = resolve_submission_project(
            explicit_project=explicit_project,
            manifest_path=None,
            invocation_cwd=invocation_cwd,
            environment_value=environment_value,
            saved_context=saved_context,
        )
    except ValueError as exc:
        raise SubmissionInputError(str(exc)) from exc
    args._submission_project_selection = selection
    args._submission_project_resolved = True
    if on_project_resolved is not None:
        on_project_resolved(selection)
    return selection


def _load_source_operation_metadata(
    cfg: RootConfig, source_task: TaskRecord
) -> tuple[dict[str, str], str, bool | None]:
    """Load task-level env and live-progress defaults under the 3-way operation rule."""
    operation_id = source_task.submission_operation_id
    if operation_id is None:
        return {}, "auto", None
    try:
        validate_identifier(operation_id, "submission_operation_id")
    except (TypeError, ValueError) as exc:
        raise SubmissionOperationalError(
            f"Source Task {source_task.task_id!r} has an invalid Submission Operation ID: {exc}"
        ) from exc

    op_path = submission_path(cfg.shared_root, operation_id)
    if not op_path.is_file():
        raise SubmissionOperationalError(
            f"Submission Operation {operation_id!r} for Task {source_task.task_id!r} is missing."
        )
    try:
        op_doc = read_json(op_path)
    except (OSError, TypeError, ValueError) as exc:
        raise SubmissionOperationalError(
            f"Submission Operation {operation_id!r} for Task {source_task.task_id!r} cannot be read: {exc}"
        ) from exc

    submission = op_doc.get("submission") if isinstance(op_doc, Mapping) else None
    if (
        not isinstance(submission, Mapping)
        or submission.get("operation_id") != operation_id
        or submission.get("state") != "committed"
    ):
        raise SubmissionOperationalError(
            f"Submission Operation {operation_id!r} for Task {source_task.task_id!r} is uncommitted or mismatched."
        )

    explicit_env: dict[str, str] = {}
    inherit_mode = "auto"
    if "task_env" in op_doc:
        try:
            validated_env = validate_operation_task_env(op_doc["task_env"])
        except TaskEnvError as exc:
            raise SubmissionOperationalError(
                f"Source Task {source_task.task_id!r} task_env metadata is invalid: {exc}"
            ) from exc
        entry = next((item for item in validated_env["tasks"] if item["task_id"] == source_task.task_id), None)
        if entry is None:
            raise SubmissionOperationalError(
                f"Submission Operation {operation_id!r} task_env has no entry for Task {source_task.task_id!r}."
            )
        explicit_env = {str(k): str(v) for k, v in entry["explicit_env"].items()}
        inherit_mode = str(entry["inherit_mode"])

    live_progress: bool | None = None
    if "live_progress_selection" in op_doc:
        context = submission.get("resolved_context")
        task_ids = context.get("task_ids") if isinstance(context, Mapping) else None
        try:
            selection = validate_live_progress_selection(
                op_doc["live_progress_selection"],
                task_ids,
                group_name=submission.get("target_group"),
            )
        except (TypeError, ValueError) as exc:
            warn_invalid_live_progress_selection(exc)
        else:
            lp_entry = next((item for item in selection["tasks"] if item["task_id"] == source_task.task_id), None)
            if lp_entry is not None:
                live_progress = lp_entry.get("requested")

    return explicit_env, inherit_mode, live_progress


def _resolve_clone_resources(args: argparse.Namespace, source_task: TaskRecord) -> tuple[int, int | None, bool, bool]:
    raw_gpus = getattr(args, "gpus", None)
    raw_cpus = getattr(args, "cpus", None)
    use_cpu_flag = bool(getattr(args, "cpu", False))
    if use_cpu_flag:
        if raw_gpus is not None and raw_gpus != 0:
            raise SubmissionInputError("--cpu cannot be combined with non-zero --gpus.")
        if raw_cpus is not None and raw_cpus != 1:
            raise SubmissionInputError("--cpu cannot be combined with --cpus other than 1.")
        return 0, 1, True, True
    if raw_cpus is not None:
        if raw_cpus <= 0:
            raise SubmissionInputError("--cpus must be a positive integer.")
        if raw_gpus is not None and raw_gpus != 0:
            raise SubmissionInputError("--cpus cannot be combined with non-zero --gpus.")
        return 0, raw_cpus, raw_gpus is not None, True
    if raw_gpus is not None:
        if raw_gpus < 0:
            raise SubmissionInputError("--gpus must be a non-negative integer.")
        if raw_gpus == 0:
            raise SubmissionInputError("--gpus 0 requires --cpus N or --cpu.")
        return raw_gpus, None, True, False
    if source_task.spec.lane == "cpu" or source_task.spec.requested_gpus == 0:
        return 0, (source_task.spec.requested_cpus or 1), False, False
    return source_task.spec.requested_gpus, None, False, False


def _sanitize_clone_placement(
    args: argparse.Namespace,
    source_task: TaskRecord,
    *,
    effective_group: str | None,
    effective_home: str,
) -> tuple[str, str | list[str], int | None]:
    if source_task.is_ranked_queue and source_task.placement is not None:
        if source_task.placement.get("mode") == "group":
            src_sharing = "spillover"
            src_fallback: str | list[str] = "group"
        else:
            src_machines = list(source_task.placement.get("machines") or [])
            if effective_group is not None and len(src_machines) > 1:
                src_sharing = "spillover"
                src_fallback = src_machines
            else:
                src_sharing = "private"
                src_fallback = "group"
        src_offer_after = None
    else:
        src_policy = source_task.placement_policy or {}
        src_sharing = str(src_policy.get("sharing_mode") or "private")
        src_fallback = src_policy.get("fallback_constraint", "group")
        src_offer_after = src_policy.get("offer_after_seconds")

    cli_group = getattr(args, "group", None)
    cli_sharing = getattr(args, "sharing", None)
    cli_offer_after = getattr(args, "offer_after_seconds", None)

    if effective_group is None:
        if cli_sharing == "spillover":
            raise SubmissionInputError("ungrouped tasks must use private placement; pass --group to use spillover.")
        if cli_offer_after is not None:
            raise SubmissionInputError("ungrouped tasks must use private placement and cannot set --offer-after.")
        return "private", "group", None

    if cli_sharing == "private":
        if cli_offer_after is not None:
            raise SubmissionInputError("--sharing private cannot be combined with --offer-after.")
        return "private", "group", None

    if cli_sharing == "spillover":
        effective_sharing = "spillover"
        # Explicit --sharing spillover without --offer-after resets to immediate sharing under D2.
        effective_offer_after = cli_offer_after
    else:
        effective_sharing = src_sharing
        if cli_offer_after is not None:
            if effective_sharing == "private":
                raise SubmissionInputError(
                    "--offer-after requires --sharing spillover (source Task uses private placement)."
                )
            effective_offer_after = cli_offer_after
        else:
            effective_offer_after = src_offer_after

    if effective_sharing == "private":
        return "private", "group", None

    if cli_group is not None and cli_group != source_task.group_name:
        effective_fallback: str | list[str] = "group"
    elif isinstance(src_fallback, list):
        filtered = [machine for machine in src_fallback if machine != effective_home]
        effective_fallback = filtered if filtered else "group"
    else:
        effective_fallback = src_fallback
    return effective_sharing, effective_fallback, effective_offer_after


def prepare_porcelain_clone_request(
    args: argparse.Namespace,
    cfg: RootConfig,
    execution_context: ExecutionContext,
    *,
    invocation_cwd: Path,
) -> SubmissionRequest:
    """Build a canonical SubmissionRequest for `qexp clone`."""
    from .porcelain_handlers import _resolve_run_workers

    if getattr(args, "quiet", False) and getattr(args, "format", "human") == "json":
        raise SubmissionInputError("--quiet cannot be combined with JSON output.")
    if getattr(args, "quiet", False) and getattr(args, "dry_run", False):
        raise SubmissionInputError("--quiet cannot be combined with --dry-run.")

    raw_cmd = list(getattr(args, "argv", None) or ())
    if raw_cmd == ["--"]:
        raise SubmissionInputError("clone requires a command after '--'.")
    if raw_cmd:
        if raw_cmd[0] == "--":
            raw_cmd = raw_cmd[1:]
        if not raw_cmd:
            raise SubmissionInputError("clone requires a command after '--'.")
        try:
            leading_env, override_command = extract_leading_env_and_command(raw_cmd)
        except ValueError as exc:
            raise SubmissionInputError(str(exc)) from exc
        command_overridden = True
    else:
        leading_env = {}
        override_command = []
        command_overridden = False

    raw_env_assignments = list(getattr(args, "env_assignments", None) or ())
    raw_unset_env = list(getattr(args, "unset_env", None) or ())
    try:
        cli_env_pairs = [parse_cli_env_assignment(raw) for raw in raw_env_assignments]
        unset_keys = [validate_env_key(key, "--unset-env") for key in raw_unset_env]
        explicit_inherit_env = (
            validate_inherit_mode(args.inherit_env, "inherit_env")
            if getattr(args, "inherit_env", None) is not None
            else None
        )
    except ValueError as exc:
        raise SubmissionInputError(str(exc)) from exc

    cli_env: dict[str, str] = {}
    for env_key, env_val in cli_env_pairs:
        cli_env[env_key] = env_val
    unset_set = set(unset_keys)
    conflict_keys = sorted((set(cli_env) | set(leading_env)) & unset_set)
    if conflict_keys:
        raise SubmissionInputError(
            f"Environment key(s) cannot be passed to both -e/--env and --unset-env: {', '.join(conflict_keys)}."
        )

    no_group = bool(getattr(args, "no_group", False))
    cli_group = getattr(args, "group", None)
    if no_group and getattr(args, "sharing", None) == "spillover":
        raise SubmissionInputError("ungrouped tasks must use private placement; pass --group to use spillover.")
    if no_group and getattr(args, "offer_after_seconds", None) is not None:
        raise SubmissionInputError("ungrouped tasks must use private placement and cannot set --offer-after.")
    if getattr(args, "sharing", None) == "private" and getattr(args, "offer_after_seconds", None) is not None:
        raise SubmissionInputError("--sharing private cannot be combined with --offer-after.")

    runtime: MachineRuntime = execution_context.machine_runtime
    try:
        source_task_id = resolve_target(
            cfg,
            runtime.root,
            args.target,
            mode="write",
            allow_interactive=False,
        )
    except CliUsageError as exc:
        raise SubmissionInputError(str(exc)) from exc
    except CliOperationalError as exc:
        raise SubmissionOperationalError(str(exc), code=exc.code) from exc

    try:
        source_task = load_task(cfg, source_task_id)
    except (FileNotFoundError, OSError, KeyError, TypeError, ValueError) as exc:
        raise SubmissionOperationalError(f"Cannot load source Task {source_task_id!r}: {exc}") from exc

    if not is_committed_submission_task(cfg, source_task):
        raise SubmissionOperationalError(
            f"Source Task {source_task_id!r} submission is not committed and cannot be cloned."
        )
    try:
        reject_cleanup_blocked(cfg, source_task, "cloned")
    except ValueError as exc:
        raise SubmissionOperationalError(str(exc)) from exc

    inherited_env, inherited_inherit_env, inherited_live_progress = _load_source_operation_metadata(cfg, source_task)

    command = override_command if command_overridden else list(source_task.spec.command)
    if getattr(args, "name", None) is not None:
        effective_name = args.name
        name_source = "cli"
    elif source_task.name is not None:
        effective_name = source_task.name
        name_source = "inherited"
    else:
        effective_name = derive_task_name(command)
        name_source = "derived"

    requested_gpus, requested_cpus, gpus_overridden, cpus_overridden = _resolve_clone_resources(args, source_task)

    if getattr(args, "cwd", None) is not None:
        raw_cwd = Path(args.cwd).expanduser()
        effective_cwd = str((invocation_cwd / raw_cwd if not raw_cwd.is_absolute() else raw_cwd).resolve())
        cwd_source = "cli"
    else:
        effective_cwd = source_task.spec.working_directory
        cwd_source = "inherited"

    selection: ProjectSelection = args._submission_project_selection

    if no_group:
        effective_group: str | None = None
        group_source = "none"
    elif cli_group is not None:
        effective_group = cli_group
        group_source = "cli"
    else:
        effective_group = source_task.group_name
        group_source = "inherited" if effective_group is not None else "none"

    requested_home = "current" if getattr(args, "home_machine", None) is None else args.home_machine
    effective_home = cfg.machine_name if requested_home == "current" else requested_home

    effective_sharing, effective_fallback, effective_offer_after = _sanitize_clone_placement(
        args,
        source_task,
        effective_group=effective_group,
        effective_home=effective_home,
    )

    raw_workers = getattr(args, "workers", None)
    if raw_workers is not None:
        workers, workers_declared = _resolve_run_workers(
            raw_workers,
            shared_root=selection.control_root,
            group_name=effective_group,
            allow_additions=True,
        )
    else:
        workers = {}
        workers_declared = False

    inherited_placement_mode: str | None = None
    inherited_placement_machines: list[str] | None = None
    if (
        source_task.is_ranked_queue
        and source_task.placement is not None
        and getattr(args, "home_machine", None) is None
        and getattr(args, "sharing", None) is None
        and not no_group
    ):
        if source_task.placement.get("mode") == "machines":
            inherited_placement_mode = "machines"
            inherited_placement_machines = list(source_task.placement.get("machines") or [])
        elif source_task.placement.get("mode") == "group" and effective_group is not None:
            inherited_placement_mode = "group"
            inherited_placement_machines = []

    dry_run_group_paused = False
    if effective_group is not None:
        existing_group_file = group_path(selection.control_root, effective_group)
        if existing_group_file.exists():
            try:
                group_doc = read_group(selection.control_root, effective_group)
                normalize_group_record(group_doc)
            except (GroupRecordNotFound, OSError, TypeError, ValueError) as exc:
                raise SubmissionOperationalError(str(exc)) from exc
            all_workers = group_doc["group"]["worker_set"]
            active_workers = {
                machine: worker for machine, worker in all_workers.items() if worker.get("state") == "active"
            }
            planned_active = set(active_workers)
            for machine in workers:
                existing_worker = all_workers.get(machine)
                if existing_worker is not None and existing_worker.get("state") != "active":
                    continue
                planned_active.add(machine)
            if inherited_placement_mode == "group":
                if not planned_active:
                    raise SubmissionTargetInvalid(
                        f"Group {effective_group!r} has no active workers for cloned group-pool Task. "
                        "Pass --workers <machine>, --group <new_group>, or --no-group."
                    )
            elif inherited_placement_mode == "machines":
                target_machines = list(inherited_placement_machines or ())
                missing_workers = [m for m in target_machines if m not in planned_active]
                if not target_machines or missing_workers:
                    sorted_active = sorted(active_workers)
                    active_desc = ", ".join(sorted_active) if sorted_active else "none"
                    hint = (
                        f"Pass --home-machine {sorted_active[0]}, --workers <machine>, --group <new_group>, or --no-group."
                        if sorted_active
                        else "Pass --workers <machine>, --group <new_group>, or --no-group."
                    )
                    raise SubmissionTargetInvalid(
                        f"Inherited placement worker(s) {missing_workers!r} are not active in Group "
                        f"{effective_group!r} (active workers: {active_desc}). {hint}"
                    )
            elif effective_home not in planned_active:
                sorted_active = sorted(active_workers)
                if sorted_active:
                    hint = (
                        f"Pass --home-machine {sorted_active[0]}, "
                        "--workers <machine>, --group <new_group>, or --no-group."
                    )
                    active_desc = ", ".join(sorted_active)
                else:
                    hint = "Pass --workers <machine>, --group <new_group>, or --no-group."
                    active_desc = "none"
                raise SubmissionTargetInvalid(
                    f"Machine {effective_home!r} is not an active worker in Group {effective_group!r} "
                    f"(active workers: {active_desc}). {hint}"
                )
            dry_run_group_paused = group_doc["group"].get("dispatch_state") == "paused"

    merged_env_dict = dict(inherited_env)
    for key in unset_set:
        merged_env_dict.pop(key, None)
    merged_env_dict.update(leading_env)
    merged_env_dict.update(cli_env)
    try:
        effective_env = validate_explicit_env(merged_env_dict, "env", allow_none=False)
    except ValueError as exc:
        raise SubmissionInputError(str(exc)) from exc

    effective_inherit_env = explicit_inherit_env if explicit_inherit_env is not None else inherited_inherit_env
    effective_live_progress = (
        args.live_progress_override if args.live_progress_override is not None else inherited_live_progress
    )

    cli_deps = getattr(args, "depends_on", None)
    resolved_deps = resolve_submission_dependencies(selection, runtime.root, cli_deps)

    try:
        item, field_sources = normalize_command_submission(
            command,
            requested_gpus=requested_gpus,
            requested_cpus=requested_cpus,
            name=effective_name,
            group=effective_group,
            working_directory=effective_cwd,
            home_machine=requested_home,
            sharing_mode=effective_sharing,
            fallback_machines=effective_fallback,
            offer_after_seconds=effective_offer_after,
            depends_on_task_ids=resolved_deps,
            live_progress_override=effective_live_progress,
            env=effective_env,
            inherit_env=effective_inherit_env,
            invocation_cwd=invocation_cwd,
            project_directory=selection.path,
        )
    except ValueError as exc:
        raise SubmissionInputError(str(exc)) from exc

    sources = dict(field_sources)
    sources["name"] = name_source
    sources["command"] = "cli" if command_overridden else "inherited"
    sources["requested_gpus"] = "cli" if gpus_overridden else "inherited"
    sources["requested_cpus"] = "cli" if cpus_overridden else ("inherited" if requested_cpus is not None else "builtin")
    sources["working_directory"] = cwd_source
    sources["home_machine"] = "cli" if getattr(args, "home_machine", None) is not None else "builtin"
    sources["sharing_mode"] = "cli" if (getattr(args, "sharing", None) is not None or no_group) else "inherited"
    src_fallback = (
        ("group" if source_task.placement.get("mode") == "group" else list(source_task.placement.get("machines") or []))
        if source_task.is_ranked_queue and source_task.placement is not None
        else (source_task.placement_policy or {}).get("fallback_constraint", "group")
    )
    sources["fallback_machines"] = (
        "cli"
        if (
            effective_sharing == "private"
            or no_group
            or (cli_group is not None and cli_group != source_task.group_name)
            or effective_fallback != src_fallback
        )
        else "inherited"
    )
    sources["offer_after_seconds"] = (
        "cli"
        if (
            getattr(args, "offer_after_seconds", None) is not None
            or getattr(args, "sharing", None) is not None
            or no_group
        )
        else ("inherited" if effective_offer_after is not None else "builtin")
    )
    sources["depends_on_task_ids"] = "cli" if cli_deps else "builtin"
    sources["live_progress"] = (
        "cli"
        if args.live_progress_override is not None
        else ("inherited" if effective_live_progress is not None else "group")
    )
    sources["env"] = "cli" if (cli_env or leading_env or unset_set) else ("inherited" if effective_env else "builtin")
    sources["inherit_env"] = (
        "cli" if explicit_inherit_env is not None else ("inherited" if effective_inherit_env != "auto" else "builtin")
    )

    if inherited_placement_mode == "machines":
        item["placement_mode"] = "machines"
        item["placement_machines"] = list(inherited_placement_machines or ())
    elif inherited_placement_mode == "group":
        item["placement_mode"] = "group"
        item["placement_machines"] = []

    request = SubmissionRequest(
        mode="command",
        specs=(item,),
        group_name=effective_group,
        group_source=group_source,  # type: ignore[arg-type]
        workers=workers,
        workers_declared=workers_declared,
        project=selection,
        invocation_cwd=invocation_cwd,
        manifest_path=None,
        idempotency_key=args.idempotency_key,
        no_activate=args.no_activate,
        dry_run=args.dry_run,
        output_format=args.format,
        quiet=args.quiet,
        field_sources=(sources,),
        group_existed=(
            group_path(selection.control_root, effective_group).exists() if effective_group is not None else None
        ),
    )

    override_parts: list[str] = []
    if getattr(args, "name", None) is not None:
        override_parts.append(f"name={effective_name}")
    if command_overridden:
        override_parts.append("command")
    if bool(getattr(args, "cpu", False)):
        override_parts.append("cpus=1 (cpu)")
    elif getattr(args, "cpus", None) is not None:
        override_parts.append(f"cpus={requested_cpus}")
    elif getattr(args, "gpus", None) is not None:
        override_parts.append(f"gpus={requested_gpus}")
    if getattr(args, "cwd", None) is not None:
        override_parts.append(f"cwd={effective_cwd}")
    if no_group:
        override_parts.append("group=none")
    elif cli_group is not None:
        override_parts.append(f"group={effective_group}")
    if raw_workers is not None:
        override_parts.append(f"workers={raw_workers}")
    if getattr(args, "home_machine", None) is not None:
        override_parts.append(f"home={effective_home}")
    src_sharing = (
        ("spillover" if source_task.placement.get("mode") == "group" else "private")
        if source_task.is_ranked_queue and source_task.placement is not None
        else str((source_task.placement_policy or {}).get("sharing_mode") or "private")
    )
    if getattr(args, "sharing", None) is not None:
        override_parts.append(f"sharing={effective_sharing}")
    elif no_group and src_sharing == "spillover":
        override_parts.append("sharing=private")
    if getattr(args, "offer_after_seconds", None) is not None:
        override_parts.append(f"offer_after={effective_offer_after}s")
    added_env_keys = sorted(set(cli_env) | set(leading_env))
    removed_env_keys = sorted(unset_set - (set(cli_env) | set(leading_env)))
    if added_env_keys or removed_env_keys:
        env_tokens = [*(f"+{key}" for key in added_env_keys), *(f"-{key}" for key in removed_env_keys)]
        override_parts.append(f"env ({', '.join(env_tokens)})")
    if explicit_inherit_env is not None:
        override_parts.append(f"inherit_env={effective_inherit_env}")
    if args.live_progress_override is not None:
        override_parts.append(f"live_progress={'on' if effective_live_progress else 'off'}")
    if cli_deps:
        override_parts.append(f"depends_on={len(resolved_deps)}")

    args._submission_project = selection.control_root
    args._submission_mode = "command"
    args._submission_request = request
    args._clone_source_task_id = source_task.task_id
    args._clone_overrides_summary = ", ".join(override_parts) if override_parts else "none"
    args._clone_dry_run_group_paused = dry_run_group_paused
    if source_task.depends_on_task_ids and not cli_deps:
        args._clone_uncopied_deps = tuple(source_task.depends_on_task_ids)
    else:
        args._clone_uncopied_deps = ()
    return request


__all__ = ["prepare_porcelain_clone_request", "resolve_clone_project"]
