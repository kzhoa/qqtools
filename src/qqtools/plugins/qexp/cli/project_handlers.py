"""Resolved-Project command handlers for qexp CLI."""

from __future__ import annotations

import argparse
import re
import shlex
import shutil
import sys
from pathlib import Path

from .. import observer
from ..activation import ensure_local_agent_active
from ..agent.context import ExecutionContext
from ..commands import cleanup
from ..commands import configuration as configuration_commands
from ..commands import group as group_commands
from ..commands import logs as log_commands
from ..commands import operation as operation_commands
from ..commands import plumbing as plumbing_commands
from ..commands import status as status_commands
from ..commands import task as task_commands
from ..config_types import RootConfig
from ..doctor import repair_metadata, resolve_verify_exit_code, verify_integrity
from ..progress_policy import validate_interval_seconds
from ..runtime import group_observation_policy
from ..runtime.group_namespace import GroupNotPublished, GroupPublicationUnavailable, GroupRecordNotFound
from ..runtime.observation.api import ObservationError
from .activity import ActivityIndicator
from .errors import CliOperationalError, CliUsageError
from .outcome import CommandOutcome
from .output import CliOutput, OutputKind


def _parse_page_size(value: str | None) -> int:
    """Parse a CLI page size so malformed values become ObservationErrors."""
    if value is None:
        return 50
    try:
        return int(value, 10)
    except (TypeError, ValueError) as exc:
        raise ObservationError("invalid_argument", "page_size must be an integer from 1 through 1000.", 2) from exc


def _task_list_presentation(
    cfg: RootConfig,
    args: argparse.Namespace,
    fields: tuple[str, ...],
) -> dict[str, object]:
    """Build pure-renderer metadata for one selected human Task list."""
    isatty = getattr(sys.stdout, "isatty", None)
    terminal_width: int | None = None
    if callable(isatty) and isatty():
        try:
            terminal_width = int(shutil.get_terminal_size().columns)
        except (AttributeError, OSError, TypeError, ValueError):
            terminal_width = 80
        if terminal_width < 1:
            terminal_width = 80
    details_command = shlex.join(["qexp", "--project", str(cfg.shared_root), "show", "TASK_ID", "--details"])
    return {
        "fields": fields,
        "terminal_width": terminal_width,
        "view": getattr(args, "view", None),
        "details_command": details_command,
    }


def _task_page_output(
    cfg: RootConfig,
    args: argparse.Namespace,
    page: dict[str, object],
    page_size: int,
) -> CliOutput[object]:
    """Render paginated task results and a shell-safe continuation command."""
    presentation: dict[str, object] = {}
    task_fields = getattr(args, "task_fields", None)
    if isinstance(task_fields, tuple):
        presentation.update(_task_list_presentation(cfg, args, task_fields))
    next_cursor = page.get("next_cursor")
    if args.format == "human" and next_cursor is not None:
        command = [
            "qexp",
            "--project",
            str(cfg.shared_root),
            "task",
            "list",
        ]
        if getattr(args, "order", "task-id") != "task-id":
            command.extend(("--order", args.order))
        view = getattr(args, "view", None)
        raw_fields = getattr(args, "fields", None)
        if view is not None:
            command.extend(("--view", view))
        elif raw_fields is not None and isinstance(task_fields, tuple):
            command.extend(("--fields", ",".join(task_fields)))
        if args.phase:
            command.extend(("--phase", args.phase))
        if args.group:
            command.extend(("--group", args.group))
        if getattr(args, "name", None) is not None:
            command.extend(("--name", args.name))
        command.extend(("--page-size", str(page_size), "--cursor", str(next_cursor)))
        presentation["continuation_command"] = shlex.join(command)
    return CliOutput(OutputKind.TASK_PAGE, page, presentation)


def _group_page_output(
    cfg: RootConfig,
    args: argparse.Namespace,
    page: dict[str, object],
    page_size: int,
) -> CliOutput[object]:
    """Render a Group page with a shell-safe continuation command."""
    presentation: dict[str, object] = {}
    next_cursor = page.get("next_cursor")
    if args.format == "human" and next_cursor is not None:
        command = ["qexp", "--project", str(cfg.shared_root)]
        if args.expect_machine is not None:
            command.extend(("--expect-machine", args.expect_machine))
        for option, path in (
            ("--runtime-root", args.runtime_root),
            ("--machine-runtime-root", args.machine_runtime_root),
        ):
            if path is not None:
                command.extend((option, str(Path(path).expanduser().resolve())))
        command.extend(("group", "list"))
        if args.all_groups:
            command.append("--all")
        if args.dispatch is not None:
            command.extend(("--dispatch", args.dispatch))
        if args.worker_state is not None:
            command.extend(("--worker-state", args.worker_state))
        if args.attention:
            command.append("--attention")
        command.extend(("--page-size", str(page_size), "--cursor", str(next_cursor)))
        presentation["continuation_command"] = shlex.join(command)
    return CliOutput(OutputKind.GROUP_LIST, page, presentation)


def _parse_progress_interval_argument(value: str) -> int | float:
    """Parse the policy value while retaining integer JSON/text output."""
    text = value.strip()
    if not text:
        raise ValueError("--interval requires a finite number of at least 1 second.")
    try:
        parsed: int | float = int(text, 10)
    except ValueError:
        try:
            parsed = float(text)
        except ValueError as exc:
            raise ValueError("--interval must be a finite number of at least 1 second.") from exc
    return validate_interval_seconds(parsed)


def _parse_continuous_interval_argument(value: str) -> int | float:
    """Parse a continuous viewer interval before any observation I/O starts."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("--interval must be a finite number of at least 1 second.")
    text = value.strip()
    try:
        parsed: int | float = int(text, 10)
    except ValueError:
        try:
            parsed = float(text)
        except ValueError as exc:
            raise ValueError("--interval must be a finite number of at least 1 second.") from exc
    try:
        return validate_interval_seconds(parsed)
    except ValueError as exc:
        raise ValueError("--interval must be a finite number of at least 1 second.") from exc


def _parse_follow_tail_argument(value: str) -> int:
    """Parse the nonnegative base-10 line count for log following."""
    if not isinstance(value, str) or re.fullmatch(r"[0-9]+", value.strip()) is None:
        raise ValueError("--tail must be a non-negative base-10 integer.")
    return int(value.strip(), 10)


def _validate_continuous_options(args: argparse.Namespace) -> None:
    """Validate continuous-only flags before resolving a project or reading Task truth."""
    handler = args.command_spec.handler
    if handler == "porcelain_show":
        if getattr(args, "follow_retries", False) and not args.watch:
            raise ValueError("--follow-retries requires --watch.")
        if args.watch:
            isatty = getattr(sys.stdout, "isatty", None)
            if not callable(isatty) or not isatty():
                raise ValueError("--watch requires terminal stdout.")
    if handler == "porcelain_ps":
        if not args.all and (args.limit is not None or args.cursor is not None):
            raise ValueError("--limit and --cursor require --all.")
        if args.limit is not None and args.limit > 16:
            raise ValueError("--limit must be an integer from 1 through 16.")
    if handler in {"porcelain_ps", "porcelain_show"} and args.interval is not None and not args.watch:
        raise ValueError("--interval requires --watch.")
    if handler == "porcelain_queue":
        raw_interval = getattr(args, "interval_seconds", None)
        if raw_interval is not None:
            if not args.watch:
                raise ValueError("--interval requires --watch.")
            try:
                parsed_interval = float(str(raw_interval).strip())
            except ValueError as exc:
                raise ValueError("--interval must be a positive finite number of seconds.") from exc
            if parsed_interval <= 0 or parsed_interval != parsed_interval or parsed_interval == float("inf"):
                raise ValueError("--interval must be a positive finite number of seconds.")
    if handler == "porcelain_logs":
        if getattr(args, "follow_retries", False) and not args.follow:
            raise ValueError("--follow-retries requires --follow.")
        if args.tail is not None:
            args.tail = _parse_follow_tail_argument(args.tail)
        if args.interval is not None:
            if not args.follow:
                raise ValueError("--interval requires --follow.")
            _parse_continuous_interval_argument(args.interval)
        if args.follow and args.attempt is not None:
            raise ValueError("--attempt cannot be combined with --follow.")


def dispatch_project(
    args: argparse.Namespace,
    cfg: RootConfig,
    execution_context: ExecutionContext,
    selection_source: str,
    *,
    project_line: str | None = None,
) -> CommandOutcome:
    """Dispatch a handler after the entry point resolved Project authority."""
    handler = args.command_spec.handler

    def get_execution_context() -> ExecutionContext:
        return execution_context

    def get_lifecycle_kwargs() -> dict[str, object]:
        return {"machine_runtime": execution_context.machine_runtime}

    if handler.startswith("config_"):
        section = getattr(args, "section", None)
        if handler == "config_show":
            result = configuration_commands.show_config(section, cfg=cfg, runtime=execution_context.machine_runtime)
        elif handler == "config_set":
            values = {
                key: value
                for key, value in {
                    "interval_seconds": args.interval_seconds,
                    "timeout_seconds": args.timeout_seconds,
                    "ttl_seconds": args.ttl_seconds,
                    "renew_interval_seconds": args.renew_interval_seconds,
                    "max_clock_skew_seconds": args.max_clock_skew_seconds,
                    "clock_observation_max_age_seconds": args.clock_observation_max_age_seconds,
                    "clock_provider_margin_seconds": args.clock_provider_margin_seconds,
                    "clock_provider_priority": args.clock_provider_priority,
                    "renewal_commit_margin_seconds": args.renewal_commit_margin_seconds,
                }.items()
                if value is not None
            }
            try:
                result = configuration_commands.set_config(
                    section,
                    cfg=cfg,
                    runtime=execution_context.machine_runtime,
                    values=values,
                )
            except ValueError as exc:
                raise CliUsageError(str(exc)) from exc
        else:
            try:
                result = configuration_commands.reset_config(
                    section,
                    cfg=cfg,
                    runtime=execution_context.machine_runtime,
                )
            except ValueError as exc:
                raise CliUsageError(str(exc)) from exc
        if handler == "config_show" and section is None and result.get("complete") is False:
            return CommandOutcome(1, CliOutput(OutputKind.CONFIG, result))
        return CommandOutcome(0, CliOutput(OutputKind.CONFIG, result))

    if handler.startswith("task_"):
        if hasattr(args, "task_id") and handler not in {"task_recover_prelaunch", "task_gather", "task_ungather"}:
            from .target_resolver import resolve_target

            args.task_id = resolve_target(cfg, execution_context.machine_runtime.root, args.task_id, mode="plumbing")
        if handler.startswith("task_dependencies_"):
            dependency_action = handler.removeprefix("task_dependencies_")
            if handler == "task_dependencies_show":
                task_value = task_commands.load_task(cfg, args.task_id)
                output = CliOutput(
                    OutputKind.DEPENDENCIES,
                    {"task_id": task_value.task_id, "depends_on_task_ids": task_value.depends_on_task_ids},
                )
            else:
                dependencies = [
                    resolve_target(cfg, execution_context.machine_runtime.root, token, mode="plumbing")
                    for token in args.depends_on or ()
                ]
                task_value = task_commands.edit_dependencies(cfg, args.task_id, dependencies, action=dependency_action)
                output = CliOutput(
                    OutputKind.DEPENDENCIES,
                    {"task_id": task_value.task_id, "depends_on_task_ids": task_value.depends_on_task_ids},
                )
            return CommandOutcome(0, output)
        elif handler == "task_recover_prelaunch":
            try:
                result = task_commands.recover_prelaunch(
                    execution_context,
                    args.task_id,
                    expected_target=args.expected_target,
                )
            except (OSError, ValueError, RuntimeError) as exc:
                raise CliOperationalError(str(exc), code="prelaunch_recovery_unavailable") from exc
            return CommandOutcome(0, CliOutput(OutputKind.TASK_RECOVER_PRELAUNCH, result))
        elif handler in {"task_move", "task_pause", "task_resume", "task_placement_set"}:
            from ..runtime.paths import shared_paths
            from ..runtime.task_queue_controls import (
                inspect_task_submission_visibility,
                move_tasks,
                pause_tasks,
                resume_tasks,
                set_task_placement,
            )
            from ..runtime.tasks import load_task
            from .target_resolver import resolve_target

            resolved_ids: list[str] = []
            expected_states: dict[str, tuple[int, int, int] | None] = {}
            for raw_target in args.targets:
                if raw_target == "@queued":
                    queued_ranked: list[tuple[int, str]] = []
                    tasks_dir = shared_paths(cfg.shared_root)["tasks"]
                    if tasks_dir.exists():
                        for entry in sorted(tasks_dir.iterdir()):
                            if not entry.is_file() or not entry.name.endswith(".json"):
                                continue
                            tid = entry.name[:-5]
                            try:
                                rec = load_task(cfg, tid)
                            except (OSError, ValueError, RuntimeError) as exc:
                                raise ObservationError(
                                    "task_unavailable",
                                    f"Failed to observe Task {tid!r} while resolving @queued: {exc}",
                                    6,
                                ) from exc
                            committed, _sub_state = inspect_task_submission_visibility(
                                cfg, rec, require_operation_id=True
                            )
                            if (
                                rec.state.get("projection") == "queued"
                                and rec.claim_control.get("active_claim") is None
                                and rec.control.get("cancellation_requested_at") is None
                                and committed
                            ):
                                rank_val = int(rec.queue_rank) if rec.queue_rank is not None else 0
                                queued_ranked.append((rank_val, tid))
                                expected_states[tid] = (
                                    int(rec.meta["revision"]),
                                    int(rec.attempt_control["next_attempt_number"]),
                                    int(rec.claim_control["fencing_epoch"]),
                                )
                    queued_ranked.sort(key=lambda item: (item[0], item[1]))
                    resolved_ids.extend(tid for _rank, tid in queued_ranked)
                elif raw_target.startswith("@") and raw_target != "@last":
                    raise CliUsageError(
                        f"Unsupported phase handle {raw_target!r} for {handler}; only @queued and @last are allowed."
                    )
                else:
                    resolved_id = resolve_target(
                        cfg,
                        execution_context.machine_runtime.root,
                        raw_target,
                        mode="write",
                    )
                    resolved_ids.append(resolved_id)
                    try:
                        rec = load_task(cfg, resolved_id)
                    except FileNotFoundError:
                        expected_states[resolved_id] = None
                    except (OSError, ValueError) as exc:
                        raise ObservationError(
                            "task_unavailable",
                            f"Failed to observe Task {resolved_id!r}: {exc}",
                            6,
                        ) from exc
                    else:
                        inspect_task_submission_visibility(cfg, rec, require_operation_id=True)
                        expected_states[resolved_id] = (
                            int(rec.meta["revision"]),
                            int(rec.attempt_control["next_attempt_number"]),
                            int(rec.claim_control["fencing_epoch"]),
                        )
            try:
                if handler == "task_move":
                    result = move_tasks(
                        cfg,
                        resolved_ids,
                        position="front" if args.front else "back",
                        dry_run=bool(args.dry_run),
                        expected_states=expected_states,
                        require_submission_id=True,
                    )
                elif handler == "task_pause":
                    result = pause_tasks(
                        cfg,
                        resolved_ids,
                        dry_run=bool(args.dry_run),
                        expected_states=expected_states,
                        require_submission_id=True,
                    )
                elif handler == "task_resume":
                    result = resume_tasks(
                        cfg,
                        resolved_ids,
                        dry_run=bool(args.dry_run),
                        expected_states=expected_states,
                        require_submission_id=True,
                    )
                else:
                    result = set_task_placement(
                        cfg,
                        resolved_ids,
                        mode="group" if args.group_pool else "machines",
                        machines=args.placement_workers,
                        dry_run=bool(args.dry_run),
                        expected_states=expected_states,
                        require_submission_id=True,
                    )
            except ObservationError:
                raise
            except (ValueError, RuntimeError) as exc:
                raise CliOperationalError(str(exc), code=handler) from exc
            exit_code = (
                1
                if (
                    result["counts"]["failed"] > 0
                    or result["counts"]["skipped"] > 0
                    or result["counts"]["accepted"] == 0
                )
                else 0
            )
            return CommandOutcome(exit_code, CliOutput(OutputKind.TASK_QUEUE_CONTROL, result))
        elif handler in {"task_gather", "task_ungather"}:
            from ..runtime.records import validate_identifier
            from ..runtime.task_queue_controls import arm_task_gather, inspect_task_submission_visibility, ungather_task
            from ..runtime.tasks import load_task
            from .target_resolver import resolve_target

            machine_name: str | None = None
            if handler == "task_gather":
                try:
                    machine_name = validate_identifier(args.worker, "machine_name")
                except ValueError as exc:
                    raise CliUsageError(str(exc)) from exc

            resolved_id = resolve_target(
                cfg,
                execution_context.machine_runtime.root,
                args.target,
                mode="write",
            )
            expected_states: dict[str, tuple[int, int, int] | None] = {}
            loaded_task = None
            try:
                loaded_task = load_task(cfg, resolved_id)
            except FileNotFoundError:
                expected_states[resolved_id] = None
            except (OSError, ValueError) as exc:
                raise ObservationError(
                    "task_unavailable",
                    f"Failed to observe Task {resolved_id!r}: {exc}",
                    6,
                ) from exc
            else:
                inspect_task_submission_visibility(cfg, loaded_task, require_operation_id=True)
                expected_states[resolved_id] = (
                    int(loaded_task.meta["revision"]),
                    int(loaded_task.attempt_control["next_attempt_number"]),
                    int(loaded_task.claim_control["fencing_epoch"]),
                )

            try:
                if handler == "task_gather":
                    assert machine_name is not None
                    result = arm_task_gather(
                        cfg,
                        resolved_id,
                        machine_name,
                        dry_run=bool(args.dry_run),
                        expected_states=expected_states,
                        require_submission_id=True,
                    )
                else:
                    result = ungather_task(
                        cfg,
                        resolved_id,
                        dry_run=bool(args.dry_run),
                        expected_states=expected_states,
                        require_submission_id=True,
                    )
            except ObservationError:
                raise
            except (ValueError, RuntimeError) as exc:
                raise CliOperationalError(str(exc), code=handler) from exc

            task_name = loaded_task.name if loaded_task is not None and loaded_task.name else None
            placement = dict(loaded_task.placement) if loaded_task is not None and loaded_task.placement else None
            placement_summary: str | None = None
            if isinstance(placement, dict):
                if placement.get("mode") == "group":
                    placement_summary = "group-pool"
                elif placement.get("mode") == "machines":
                    machines = placement.get("machines")
                    if isinstance(machines, list) and machines:
                        placement_summary = ",".join(str(m) for m in machines)
            explicit_project = getattr(args, "project", None)
            for bucket in ("accepted", "skipped"):
                for item in result.get(bucket, ()):
                    if isinstance(item, dict):
                        if task_name:
                            item.setdefault("task_name", task_name)
                        if placement_summary:
                            item.setdefault("placement_summary", placement_summary)
                        item_machine = item.get("machine_name")
                        if handler == "task_gather" and isinstance(item_machine, str) and item_machine:
                            next_cmd = f"qexp queue --worker {shlex.quote(item_machine)}"
                            if explicit_project is not None:
                                next_cmd += f" -p {shlex.quote(str(explicit_project))}"
                            item.setdefault("next_command", next_cmd)

            exit_code = (
                1
                if (
                    result["counts"]["failed"] > 0
                    or result["counts"]["skipped"] > 0
                    or result["counts"]["accepted"] == 0
                )
                else 0
            )
            return CommandOutcome(exit_code, CliOutput(OutputKind.TASK_QUEUE_CONTROL, result))
        elif handler == "task_attempts":
            attempt_number = getattr(args, "attempt_number", None)
            if attempt_number is not None:
                if getattr(args, "limit", None) is not None or getattr(args, "cursor", None) is not None:
                    raise CliUsageError("--limit and --cursor cannot be combined with an Attempt number.")
                try:
                    result = plumbing_commands.show_task_attempt(cfg, args.task_id, attempt_number)
                except FileNotFoundError as exc:
                    raise CliOperationalError(
                        str(exc),
                        code="attempt_not_found",
                        next_action=shlex.join(
                            ["qexp", "admin", "attempts", args.task_id, "--project", str(cfg.project_root)]
                        ),
                    ) from exc
                except ValueError as exc:
                    raise CliUsageError(str(exc)) from exc
                return CommandOutcome(0, CliOutput(OutputKind.TASK_ATTEMPT_SHOW, result))
            limit = 20 if getattr(args, "limit", None) is None else args.limit
            try:
                result = plumbing_commands.list_task_attempts(
                    cfg,
                    args.task_id,
                    limit=limit,
                    cursor=args.cursor,
                )
            except FileNotFoundError as exc:
                raise CliOperationalError(str(exc), code="task_not_found") from exc
            except ValueError as exc:
                raise CliUsageError(str(exc)) from exc
            presentation: dict[str, object] = {}
            if args.format == "human" and result["next_cursor"] is not None:
                presentation["continuation_command"] = shlex.join(
                    [
                        "qexp",
                        "--project",
                        str(cfg.shared_root),
                        "admin",
                        "attempts",
                        args.task_id,
                        "--limit",
                        str(limit),
                        "--cursor",
                        str(result["next_cursor"]),
                    ]
                )
            return CommandOutcome(0, CliOutput(OutputKind.TASK_ATTEMPTS, result, presentation))
        elif handler == "task_log_read":
            try:
                result = plumbing_commands.read_task_log_range(
                    cfg,
                    args.task_id,
                    offset=args.offset,
                    max_bytes=args.max_bytes,
                    attempt_number=args.attempt_number,
                )
            except (log_commands.LogUnavailableError, FileNotFoundError) as exc:
                code = exc.code if isinstance(exc, log_commands.LogUnavailableError) else "log_unavailable"
                raise CliOperationalError(
                    str(exc),
                    code=code,
                    next_action=shlex.join(["qexp", "show", args.task_id, "--project", str(cfg.project_root)]),
                ) from exc
            except ValueError as exc:
                raise CliUsageError(str(exc)) from exc
            presentation = {}
            if args.format == "human" and not result["eof"]:
                cmd = [
                    "qexp",
                    "--project",
                    str(cfg.shared_root),
                    "admin",
                    "log",
                    args.task_id,
                    "--offset",
                    str(result["next_offset"]),
                    "--bytes",
                    str(args.max_bytes),
                    "--attempt",
                    str(result["attempt_number"]),
                ]
                presentation["continuation_command"] = shlex.join(cmd)
            return CommandOutcome(0, CliOutput(OutputKind.TASK_LOG_READ, result, presentation))
        elif handler == "task_list":
            order = getattr(args, "order", "task-id")
            task_fields = getattr(args, "task_fields", None)
            if order == "latest":
                if args.limit is not None:
                    raise ObservationError(
                        "invalid_argument",
                        "--limit cannot be combined with --order latest; use --page-size and --cursor.",
                        2,
                    )
                if args.name is not None:
                    raise ObservationError(
                        "invalid_argument",
                        "--name cannot be combined with --order latest.",
                        2,
                    )
                from ..runtime.observation.api import list_history_page

                page_size = _parse_page_size(args.page_size)
                page = list_history_page(
                    cfg,
                    phase=args.phase,
                    group=args.group,
                    page_size=page_size,
                    cursor=args.cursor,
                )
                return CommandOutcome(0, _task_page_output(cfg, args, page, page_size))
            # Exact-name lookup is index-backed even when callers do not opt into
            # explicit pagination.  This keeps the daily lookup path bounded and
            # gives it the same cursor/filter integrity guarantees as a page query.
            is_paginated = args.page_size is not None or args.cursor is not None or args.name is not None
            should_observe_reservations = args.format == "json" or "location" in (task_fields or ())
            if is_paginated:
                if args.limit is not None:
                    raise ObservationError(
                        "invalid_argument",
                        "--limit conflicts with --page-size and --cursor.",
                        2,
                    )
                page_size = _parse_page_size(args.page_size)
                page = observer.list_tasks_page(
                    cfg,
                    phase=args.phase,
                    group=args.group,
                    name=args.name,
                    page_size=page_size,
                    cursor=args.cursor,
                    **({"fields": task_fields} if isinstance(task_fields, tuple) else {}),
                )
                if should_observe_reservations:
                    observer.annotate_prelaunch_rows(
                        cfg,
                        page["items"],
                        machine_runtime=execution_context.machine_runtime,
                        binding=execution_context.binding,
                    )
                return CommandOutcome(0, _task_page_output(cfg, args, page, page_size))
            else:
                limit = 50 if args.limit is None else args.limit
                list_kwargs = {"phase": args.phase, "group": args.group, "limit": limit}
                if isinstance(task_fields, tuple):
                    list_kwargs["fields"] = task_fields
                rows = [
                    item
                    for item in observer.list_tasks(cfg, **list_kwargs)
                    if args.name is None or item.get("name") == args.name
                ]
                if should_observe_reservations:
                    observer.annotate_prelaunch_rows(
                        cfg, rows, machine_runtime=execution_context.machine_runtime, binding=execution_context.binding
                    )
                return CommandOutcome(
                    0,
                    CliOutput(
                        OutputKind.TASK_LIST,
                        rows,
                        _task_list_presentation(cfg, args, task_fields) if isinstance(task_fields, tuple) else {},
                    ),
                )
        return CommandOutcome(0)
    if handler.startswith("group_"):
        if handler == "group_show" and args.progress:
            result = group_observation_policy.inspect_group_policy(cfg.shared_root, args.name)
            return CommandOutcome(0, CliOutput(OutputKind.GROUP_PROGRESS_POLICY, result))
        elif handler == "group_set":
            result = group_observation_policy.set_group_policy(
                cfg.shared_root,
                args.name,
                args.live_progress_choice,
            )
            return CommandOutcome(0, CliOutput(OutputKind.GROUP_PROGRESS_POLICY, result))
        elif handler == "group_create":
            result = group_commands.create_group(cfg, args.name, args.workers)
            kind = OutputKind.GROUP_STATE_CHANGE
            result = {"action": "create", "outcome": "completed", **result}
        elif handler == "group_list":
            page_size = _parse_page_size(args.page_size)
            try:
                result = observer.list_groups_page(
                    cfg,
                    page_size=page_size,
                    cursor=args.cursor,
                    all_groups=args.all_groups,
                    dispatch=args.dispatch,
                    worker_state=args.worker_state,
                    attention=args.attention,
                )
            except observer.GroupPageArgumentError as exc:
                raise ObservationError("invalid_argument", str(exc), 2) from exc
            except (OSError, RuntimeError, ValueError) as exc:
                raise ObservationError("index_unavailable", str(exc)) from exc
            return CommandOutcome(0, _group_page_output(cfg, args, result, page_size))
        elif handler in {"group_show", "group_wake"}:
            try:
                if handler == "group_show":
                    result = group_commands.show_group(cfg, args.name)
                    kind = OutputKind.GROUP_SHOW
                else:
                    result = {"action": "wake", "outcome": "completed", **group_commands.wake_group(cfg, args.name)}
                    kind = OutputKind.GROUP_STATE_CHANGE
            except GroupRecordNotFound as exc:
                raise CliOperationalError(f"Group {args.name!r} was not found.", code="group_not_found") from exc
            except (OSError, GroupNotPublished, GroupPublicationUnavailable) as exc:
                raise CliOperationalError(str(exc)) from exc
        elif handler == "group_retry":
            ensure_local_agent_active(cfg, reason="group-retry", **get_lifecycle_kwargs())
            result = group_commands.group_retry_failed(cfg, args.name)
            kind = OutputKind.GROUP_RETRY
            result = {
                "action": "retry",
                "outcome": "completed" if result["retried_count"] else "no_change",
                **result,
                "follow_up_command": f"qexp group show {shlex.quote(args.name)} --project {shlex.quote(str(cfg.project_root))}",
            }
        elif handler.startswith("group_worker_"):
            worker_action = handler.removeprefix("group_worker_")
            if worker_action == "set" and args.should_add:
                worker_action = "add"
            if handler == "group_worker_list":
                result = observer.list_group_machines(
                    cfg,
                    args.group_name,
                    reservation_runtime_root=execution_context.reservation_root,
                )
                return CommandOutcome(0, CliOutput(OutputKind.GROUP_MACHINES, result))
            gpu_limit_gpus = getattr(args, "gpu_limit_gpus", None)
            result = group_commands.change_worker(
                cfg,
                args.group_name,
                args.worker_machine,
                worker_action,
                terminate_running=getattr(args, "all", False),
                role=getattr(args, "role", None),
                gpu_limit_gpus=None if gpu_limit_gpus in {None, "unlimited"} else gpu_limit_gpus,
                has_gpu_limit=gpu_limit_gpus is not None,
            )
            kind = OutputKind.GROUP_WORKER_CHANGE
            result = {
                "action": worker_action,
                "outcome": "completed",
                "worker_machine": args.worker_machine,
                **result,
            }
            worker_control = result.get("worker_control") if isinstance(result, dict) else None
            group_record = result.get("group") if isinstance(result.get("group"), dict) else {}
            worker_set = group_record.get("worker_set") if isinstance(group_record.get("worker_set"), dict) else {}
            worker = worker_set.get(args.worker_machine)
            worker_is_present = isinstance(worker, dict)
            if not isinstance(worker, dict) and isinstance(worker_control, dict):
                worker = worker_control.get("worker_before")
            if isinstance(worker, dict):
                result.update(
                    {
                        "worker_state": (
                            "removed"
                            if not worker_is_present and worker_control.get("state") == "completed"
                            else worker.get("state")
                        ),
                        "scheduling_role": worker.get("scheduling_role"),
                        "gpu_limit_gpus": worker.get("gpu_limit_gpus"),
                    }
                )
            if (
                handler == "group_worker_remove"
                and isinstance(worker_control, dict)
                and isinstance(worker_control.get("discovery"), dict)
                and worker_control.get("state") in {"preparing", "converging", "waiting_ack", "blocked"}
            ):
                ensure_local_agent_active(cfg, reason="group-worker-remove", **get_lifecycle_kwargs())
                result["outcome"] = "blocked" if worker_control.get("state") == "blocked" else "waiting_ack"
                result["status"] = worker_control.get("state")
                result["reason"] = worker_control.get("blocked_reason")
            worker_control = result.get("worker_control") if isinstance(result, dict) else None
            if isinstance(worker_control, dict):
                result["blockers"] = list(worker_control.get("blockers") or [])
                pending = worker_control.get("pending_machine_acknowledgements")
                result["pending_machines"] = list(pending) if isinstance(pending, dict) else []
            worker_operation_id = worker_control.get("operation_id") if isinstance(worker_control, dict) else None
            if handler == "group_worker_remove" and worker_operation_id:
                reference = operation_commands.create_operation_reference(
                    cfg, "worker_remove", worker_operation_id, worker_operation_id
                )
                result["operation_reference"] = reference
                result["follow_up_command"] = (
                    f"qexp admin operation {reference} --project {shlex.quote(str(cfg.project_root))}"
                )
        else:
            group_action = handler.removeprefix("group_")
            context = get_execution_context()
            if handler == "group_resume":
                ensure_local_agent_active(cfg, reason="group-resume", **get_lifecycle_kwargs())
            result = group_commands.group_control(
                cfg,
                args.name,
                group_action,
                terminate_running=getattr(args, "all", False),
                reservation_runtime_root=context.reservation_root,
            )
            if handler == "group_cancel":
                control = result.get("cancellation_operation", {})
                if (
                    isinstance(control, dict)
                    and isinstance(control.get("discovery"), dict)
                    and control.get("state") in {"preparing", "converging", "waiting_ack", "blocked"}
                ):
                    ensure_local_agent_active(cfg, reason="group-cancel", **get_lifecycle_kwargs())
            kind = OutputKind.GROUP_CANCEL if handler == "group_cancel" else OutputKind.GROUP_STATE_CHANGE
            result = {"action": group_action, "outcome": "completed", **result}
            if handler == "group_cancel":
                control = result.get("cancellation_operation", {})
                pending_machines = control.get("pending_machine_acknowledgements", {})
                result.update(
                    {
                        "outcome": "blocked"
                        if control.get("state") == "blocked"
                        else "waiting_ack"
                        if control.get("state") in {"preparing", "converging", "waiting_ack"}
                        else "completed",
                        "status": control.get("state"),
                        "pending_machines": list(pending_machines.keys()) if isinstance(pending_machines, dict) else [],
                        "reason": control.get("blocked_reason"),
                    }
                )
                operation_id = control.get("operation_id") if isinstance(control, dict) else None
                if operation_id:
                    reference = operation_commands.create_operation_reference(
                        cfg, "group_cancel", operation_id, operation_id
                    )
                    result["operation_reference"] = reference
                    result["follow_up_command"] = (
                        f"qexp admin operation {reference} --project {shlex.quote(str(cfg.project_root))}"
                    )
        return CommandOutcome(0, CliOutput(kind, result))
    if handler == "status":
        with ActivityIndicator("Checking project status…", args=args, background=True):
            result, warning_instance = status_commands.observe_project_status(
                cfg,
                selection_source=selection_source,
                machine_runtime=execution_context.machine_runtime,
            )
        presentation = {"project_line": project_line, "implicit_project": True} if project_line is not None else {}
        presentation["machine_runtime_root"] = str(execution_context.machine_runtime.root)
        presentation["snapshot_warning_instance"] = warning_instance
        return CommandOutcome(0, CliOutput(OutputKind.STATUS, result, presentation))
    if handler in {"machine_list", "machine_show"}:
        if handler == "machine_list":
            with ActivityIndicator("Loading machines…", args=args, background=True):
                result = observer.list_machines(cfg)
            presentation = {
                "project_path": str(cfg.project_root),
                "machine_runtime_root": str(execution_context.machine_runtime.root),
            }
            if project_line is not None:
                presentation["project_line"] = project_line
            return CommandOutcome(0, CliOutput(OutputKind.MACHINES, result, presentation))
        else:
            result = status_commands.machine_detail(cfg, args.name)
            return CommandOutcome(0, CliOutput(OutputKind.MACHINE_SHOW, result))
    if handler in {"admin_check", "admin_repair"}:
        context = get_execution_context()
        label = "Checking project integrity…" if handler == "admin_check" else "Repairing project metadata…"
        with ActivityIndicator(label, args=args, background=True):
            if handler == "admin_check":
                result = verify_integrity(
                    context.local_cfg,
                    reservation_runtime_root=context.reservation_root,
                    project_id=context.project_id,
                    max_work_items=args.max_work_items,
                )
            else:
                from ..doctor import resolve_context_local_identity

                result = repair_metadata(
                    context.local_cfg,
                    reservation_runtime_root=context.reservation_root,
                    max_work_items=args.max_work_items,
                    retry_intervention=getattr(args, "retry_intervention", False),
                    local_identity=resolve_context_local_identity(context),
                )
        output_kind = OutputKind.DOCTOR_VERIFY if handler == "admin_check" else OutputKind.DOCTOR_REPAIR
        presentation = {
            "project_path": str(cfg.project_root),
            "machine_runtime_root": str(context.machine_runtime.root),
            "max_work_items": args.max_work_items,
            "strict": args.strict,
        }
        return CommandOutcome(
            resolve_verify_exit_code(result, strict=args.strict), CliOutput(output_kind, result, presentation)
        )
    if handler == "admin_operation_show":
        if args.project is None:
            raise CliUsageError("admin operation requires explicit --project PATH.")
        result, operation_exit = operation_commands.inspect_operation(cfg, args.reference)
        return CommandOutcome(operation_exit, CliOutput(OutputKind.OPERATION, result))
    if handler == "admin_ready_inspect":
        if args.project is None:
            raise CliUsageError("admin ready requires explicit --project PATH.")
        try:
            result = plumbing_commands.inspect_ready_index(cfg, cursor_limit=args.limit)
        except ValueError as exc:
            raise CliUsageError(str(exc)) from exc
        return CommandOutcome(0, CliOutput(OutputKind.READY_INSPECT, result))
    if handler == "admin_clean":
        context = get_execution_context()
        try:
            with ActivityIndicator("Scanning tasks for cleanup…", args=args, background=True):
                result = cleanup.clean(
                    context.local_cfg,
                    task_id=args.task_id,
                    group=args.group,
                    older_than_days=args.older_than / 86400,
                    limit=args.limit,
                    dry_run=args.dry_run,
                    max_work_items=args.max_work_items,
                    waive_unregistered_machines=args.waive_unregistered_machines,
                    reservation_runtime_root=context.reservation_root,
                )
        except ValueError as exc:
            raise CliUsageError(str(exc)) from exc
        operations = result.get("operations")
        if isinstance(operations, dict):
            for task_id, operation in operations.items():
                if not isinstance(operation, dict):
                    continue
                operation_id = operation.get("operation_id")
                if isinstance(operation_id, str):
                    reference = operation_commands.create_operation_reference(
                        cfg, "cleanup", str(task_id), operation_id
                    )
                    operation["operation_reference"] = reference
                    operation["follow_up_command"] = (
                        f"qexp admin operation {reference} --project {shlex.quote(str(cfg.project_root))}"
                    )
        age = args.older_than
        age_label = f"{age // 86400}d" if age and age % 86400 == 0 else f"{age}s"
        selection = ()
        if args.task_id is not None:
            selection = (f"--task-id={args.task_id}",) if args.task_id.startswith("-") else ("--task-id", args.task_id)
        elif args.group is not None:
            selection = (f"--group={args.group}",) if args.group.startswith("-") else ("--group", args.group)
        waive_options: list[str] = []
        for machine in result.get("waived_unregistered_machines", ()):
            machine_text = str(machine)
            if machine_text.startswith("-"):
                waive_options.append(f"--waive-unregistered-machine={machine_text}")
            else:
                waive_options.extend(("--waive-unregistered-machine", machine_text))
        presentation = {
            "project_path": str(cfg.project_root),
            "machine_runtime_root": str(context.machine_runtime.root),
            "clean_options": (*selection, "--older-than", age_label, "--limit", str(args.limit), *waive_options),
            "max_work_items": args.max_work_items,
        }
        return CommandOutcome(0, CliOutput(OutputKind.CLEAN, result, presentation))

    return CommandOutcome(0)
