"""Handlers for the flat Porcelain CLI surface."""

from __future__ import annotations

import argparse
import os
import shlex
import shutil
import sys
import time
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from .. import observer
from ..activation import ensure_local_agent_active
from ..agent.config import load_agent_config
from ..agent.context import ExecutionContext, MachineRuntime
from ..commands import logs as log_commands
from ..commands import notifications as notification_commands
from ..commands import task as task_commands
from ..commands import wait as wait_commands
from ..commands import watch as watch_commands
from ..commands.batch_mutations import (
    collect_cancel_targets,
    collect_retry_targets,
    execute_guarded_cancel,
    execute_guarded_retry,
)
from ..commands.last_pointer import TargetUnavailableError, read_last_task_id
from ..commands.queue_view import QueueFilterError, build_queue_view
from ..commands.summary import build_ps_summary, build_task_why
from ..config_types import RootConfig
from ..gpu_policy import parse_gpu_id_list, reset_gpu_policy, set_gpu_policy, show_gpu_policy
from ..layout import load_context, project_id
from ..project_resolution import resolve_submission_project
from ..runtime.group_namespace import GroupRecordNotFound, read_group
from ..runtime.observation.api import ObservationError
from ..runtime.paths import group_path, shared_paths
from ..runtime.records import TaskRecord, normalize_group_record, validate_identifier
from ..runtime.resources.cpu_lane import get_cpu_lane_policy, set_cpu_lane_capacity
from ..runtime.store import bounded_json_files, read_json
from ..runtime.task_env import (
    extract_leading_env_and_command,
    parse_cli_env_assignment,
    validate_explicit_env,
    validate_inherit_mode,
)
from ..submission_contracts import UNSET, ProjectSelection, SubmissionRequest
from .activity import ActivityIndicator, activity_enabled, format_bulk_status, format_wait_status
from .errors import CliOperationalError, CliUsageError, RemediationStep
from .interaction import ask_yes_no as _prompt_confirm
from .interaction import is_interactive_session
from .naming import derive_task_name
from .notification_handlers import _read_webhook_stdin, _webhook_input
from .outcome import CommandOutcome
from .output import CliOutput, OutputKind, render
from .output.components import SPINNER_INTERVAL_SECONDS, Spinner, StatusSpinner
from .output.primitives import _sanitize, format_action, is_ascii_mode, task_action
from .output.queue import queue_has_active_work
from .output.style import should_use_color
from .project_presentation import implicit_project_directory
from .submission import SubmissionInputError, dispatch_submission, resolve_submission_dependencies
from .target_resolver import PHASE_HANDLES, resolve_target

PORCELAIN_LOCAL_HANDLERS = frozenset({"porcelain_gpus", "porcelain_cpus"})


def _parse_positive_interval(raw: object) -> float:
    if raw is None:
        return 2.0
    try:
        value = float(str(raw).strip())
    except ValueError as exc:
        raise CliUsageError("--interval must be a positive finite number of seconds.") from exc
    if value <= 0 or value != value or value == float("inf"):
        raise CliUsageError("--interval must be a positive finite number of seconds.")
    return value


def _ps_continuation(args: argparse.Namespace, next_cursor: str | None) -> str | None:
    if not next_cursor:
        return None
    cmd = ["ps", "-a"]
    if getattr(args, "group", None):
        cmd.extend(["--group", str(args.group)])
    if getattr(args, "limit", None) is not None:
        cmd.extend(["--limit", str(args.limit)])
    cmd.extend(["--cursor", next_cursor])
    return format_action(cmd, {"machine_runtime_root": getattr(args, "machine_runtime_root", None)})


def _ps_has_running_tasks(payload: Mapping[str, Any]) -> bool:
    for proj in payload.get("projects") or ():
        if not isinstance(proj, Mapping):
            continue
        counts = proj.get("counts")
        if isinstance(counts, Mapping) and int(counts.get("running") or 0) > 0:
            return True
    return False


def _watch_ps_loop(
    args: argparse.Namespace,
    runtime: MachineRuntime,
    cfg: RootConfig | None,
    project_line: str | None = None,
    on_project_presented: Callable[[], None] | None = None,
) -> CommandOutcome:
    implicit_directory = implicit_project_directory()
    interval = _parse_positive_interval(getattr(args, "interval", None))
    all_projects = bool(getattr(args, "all", False))
    details = bool(getattr(args, "details", False))
    limit = int(getattr(args, "limit", None) or 16)
    cursor = getattr(args, "cursor", None)
    color = should_use_color(stream=sys.stdout)
    is_tty = sys.stdout.isatty() and os.environ.get("TERM") != "dumb"
    ascii_mode = is_ascii_mode({})
    spinner = Spinner(color=color, ascii_mode=ascii_mode)

    def _render_payload(payload: Mapping[str, Any], *, spinner_step: int | None) -> str:
        continuation_command = _ps_continuation(args, payload.get("next_cursor"))
        presentation: dict[str, object] = {
            "color": color,
            "details": details,
            "project_line": project_line,
            "implicit_directory": implicit_directory,
        }
        if runtime_root := getattr(args, "machine_runtime_root", None):
            presentation["machine_runtime_root"] = str(runtime_root)
        presentation["terminal_width"] = shutil.get_terminal_size(fallback=(120, 24)).columns
        if continuation_command is not None:
            presentation["continuation_command"] = continuation_command
        if spinner_step is not None:
            presentation["spinner_step"] = spinner_step
            presentation["ascii"] = ascii_mode
        return render(CliOutput(OutputKind.SUMMARY, payload, presentation), "human")

    def _poll_payload() -> Mapping[str, Any]:
        return build_ps_summary(
            runtime,
            cfg=cfg,
            all_projects=all_projects,
            limit=limit,
            cursor=cursor,
            group=getattr(args, "group", None),
        )

    rendered_first = False
    try:
        if is_tty:
            from rich.console import Console
            from rich.live import Live
            from rich.text import Text

            console = Console(file=sys.stdout, force_terminal=True)
            payload = _poll_payload()
            frame = _render_payload(payload, spinner_step=spinner.step() if color else None)
            with Live(Text.from_ansi(frame), console=console, auto_refresh=False, transient=False) as live:
                if on_project_presented is not None:
                    on_project_presented()
                rendered_first = True
                while True:
                    if (
                        color
                        and _watch_sleep is _DEFAULT_WATCH_SLEEP
                        and _ps_has_running_tasks(payload)
                        and interval > SPINNER_INTERVAL_SECONDS
                    ):
                        deadline = time.monotonic() + interval
                        while True:
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                break
                            _watch_sleep(min(SPINNER_INTERVAL_SECONDS, remaining))
                            if deadline - time.monotonic() <= 0:
                                break
                            live.update(
                                Text.from_ansi(_render_payload(payload, spinner_step=spinner.step())),
                                refresh=True,
                            )
                    else:
                        _watch_sleep(interval)
                    payload = _poll_payload()
                    live.update(
                        Text.from_ansi(_render_payload(payload, spinner_step=spinner.step() if color else None)),
                        refresh=True,
                    )
        while True:
            frame = _render_payload(_poll_payload(), spinner_step=None)
            if rendered_first:
                sys.stdout.write("\n---\n")
            sys.stdout.write(frame + "\n")
            sys.stdout.flush()
            if not rendered_first and on_project_presented is not None:
                on_project_presented()
            rendered_first = True
            _watch_sleep(interval)
    except KeyboardInterrupt:
        return CommandOutcome(130)


def _watch_sleep(interval: float) -> None:
    time.sleep(interval)


_DEFAULT_WATCH_SLEEP = _watch_sleep


def _active_project_reservation_ids(payload: dict[str, Any]) -> set[str]:
    result: set[str] = set()
    for machine in payload.get("machines") or ():
        for slot in machine.get("gpu_slots") or ():
            if slot.get("state") == "reserved_this_project":
                res_id = slot.get("reservation_id")
                if isinstance(res_id, str) and res_id:
                    result.add(res_id)
    return result


def _watch_queue_loop(
    args: argparse.Namespace,
    runtime: MachineRuntime,
    cfg: RootConfig,
    project_line: str | None = None,
    on_project_presented: Callable[[], None] | None = None,
) -> CommandOutcome:
    interval = _parse_positive_interval(getattr(args, "interval_seconds", None))
    details = bool(getattr(args, "details", False))
    color = should_use_color(stream=sys.stdout)
    is_tty = sys.stdout.isatty() and os.environ.get("TERM") != "dumb"
    selection_source = getattr(getattr(args, "_resolved_project_selection", None), "source", "cwd")
    explicit_project = str(args.project) if getattr(args, "project", None) is not None else None
    local_root = runtime.root if runtime.root.is_dir() else None

    last_good_payload: dict[str, Any] | None = None
    prev_reservation_ids: set[str] | None = None
    last_highlights: set[str] = set()
    last_stale_banner: str | None = None
    ascii_mode = is_ascii_mode({})
    spinner = Spinner(color=color, ascii_mode=ascii_mode)

    def _build_presentation(
        *,
        highlight_ids: set[str] | None = None,
        stale_banner: str | None = None,
        spinner_step: int | None = None,
    ) -> dict[str, object]:
        pres: dict[str, object] = {
            "color": color,
            "details": details,
            "project_line": project_line,
            "terminal_width": shutil.get_terminal_size(fallback=(120, 24)).columns,
        }
        if is_tty:
            pres["watch_interval"] = interval
        if highlight_ids:
            pres["highlight_reservation_ids"] = sorted(highlight_ids)
        if stale_banner:
            pres["stale_banner"] = stale_banner
        if spinner_step is not None:
            pres["spinner_step"] = spinner_step
            pres["ascii"] = ascii_mode
        return pres

    def _render_cached(*, spinner_step: int | None) -> str:
        assert last_good_payload is not None
        return render(
            CliOutput(
                OutputKind.QUEUE,
                last_good_payload,
                _build_presentation(
                    highlight_ids=last_highlights,
                    stale_banner=last_stale_banner,
                    spinner_step=spinner_step,
                ),
            ),
            "human",
        )

    def _next_frame(*, is_first: bool) -> str:
        nonlocal last_good_payload, prev_reservation_ids, last_highlights, last_stale_banner
        from ..runtime.project_format import UnsupportedFormatError

        try:
            poll_ctx = ActivityIndicator("Scanning queue…", args=args, background=True) if is_first else nullcontext()
            with poll_ctx:
                payload = build_queue_view(
                    cfg,
                    selection_source=selection_source,
                    worker=getattr(args, "worker", None),
                    group=getattr(args, "group", None),
                    local_runtime_root=local_root,
                    explicit_project=explicit_project,
                )
        except QueueFilterError as exc:
            raise CliOperationalError(str(exc), code=exc.code) from exc
        except (CliOperationalError, UnsupportedFormatError):
            raise
        except Exception as exc:
            if is_first or last_good_payload is None:
                raise CliOperationalError(str(exc), code="queue_observation_failed") from exc
            last_highlights = set()
            last_stale_banner = f"Stale view: refresh failed ({_sanitize(exc)}); retaining previous frame"
            return _render_cached(spinner_step=spinner.step() if (is_tty and color) else None)

        current_ids = _active_project_reservation_ids(payload)
        highlights = (current_ids - prev_reservation_ids) if (is_tty and prev_reservation_ids is not None) else set()
        prev_reservation_ids = current_ids
        last_good_payload = payload
        last_highlights = highlights
        last_stale_banner = None
        return _render_cached(spinner_step=spinner.step() if (is_tty and color) else None)

    rendered_first = False
    try:
        if is_tty:
            from rich.console import Console
            from rich.live import Live
            from rich.text import Text

            console = Console(file=sys.stdout, force_terminal=True)
            frame = _next_frame(is_first=True)
            with Live(Text.from_ansi(frame), console=console, auto_refresh=False, transient=False) as live:
                if on_project_presented is not None:
                    on_project_presented()
                rendered_first = True
                while True:
                    if (
                        color
                        and _watch_sleep is _DEFAULT_WATCH_SLEEP
                        and queue_has_active_work(last_good_payload)
                        and interval > SPINNER_INTERVAL_SECONDS
                    ):
                        deadline = time.monotonic() + interval
                        while True:
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                break
                            _watch_sleep(min(SPINNER_INTERVAL_SECONDS, remaining))
                            if deadline - time.monotonic() <= 0:
                                break
                            live.update(Text.from_ansi(_render_cached(spinner_step=spinner.step())), refresh=True)
                    else:
                        _watch_sleep(interval)
                    live.update(Text.from_ansi(_next_frame(is_first=False)), refresh=True)
        while True:
            frame = _next_frame(is_first=not rendered_first)
            if rendered_first:
                sys.stdout.write("\n---\n")
            sys.stdout.write(frame + "\n")
            sys.stdout.flush()
            if not rendered_first and on_project_presented is not None:
                on_project_presented()
            rendered_first = True
            _watch_sleep(interval)
    except KeyboardInterrupt:
        return CommandOutcome(130)


def _registered_project_machines(shared_root: Path) -> list[str]:
    try:
        identity = read_json(shared_root / "project" / "identity.json")["project"]
        stable_id = identity["project_id"]
        identity_root = Path(identity["shared_root"]).expanduser().resolve()
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise SubmissionInputError(f"cannot read Project identity for --workers @all: {exc}") from exc
    if not isinstance(stable_id, str) or not stable_id or identity_root != shared_root:
        raise SubmissionInputError("Project identity does not match the canonical shared root.")

    machines_dir = shared_paths(shared_root)["machines"]
    if not machines_dir.is_dir():
        return []
    names: list[str] = []
    for path in sorted(machines_dir.glob("*/machine.json")):
        try:
            record = read_json(path)
            machine = record.get("machine")
        except (OSError, TypeError, ValueError):
            continue
        if (
            isinstance(machine, dict)
            and machine.get("machine_name") == path.parent.name
            and machine.get("project_id") == stable_id
            and machine.get("shared_root") == str(shared_root)
            and machine.get("agent_runtime") == "machine"
        ):
            names.append(path.parent.name)
    return names


def _resolve_run_workers(
    raw_workers: str,
    *,
    shared_root: Path,
    group_name: str | None,
    allow_additions: bool = False,
) -> tuple[dict[str, dict[str, Any]], bool]:
    if group_name is None:
        raise SubmissionInputError("--workers requires --group (ungrouped Tasks must remain private).")
    token = raw_workers.strip()
    if not token:
        raise SubmissionInputError("--workers requires at least one machine name or @all.")
    if token == "@all":
        worker_names = _registered_project_machines(shared_root)
        if not worker_names:
            raise SubmissionInputError("no registered machines found in this Project for --workers @all.")
    else:
        parts = [part.strip() for part in token.split(",")]
        if any(not part for part in parts):
            raise SubmissionInputError("--workers must be a comma-separated list of machine names or @all.")
        worker_names = []
        seen: set[str] = set()
        for name in parts:
            try:
                validate_identifier(name, "workers")
            except ValueError as exc:
                raise SubmissionInputError(str(exc)) from exc
            if name in seen:
                raise SubmissionInputError(f"--workers must not contain duplicate machine {name!r}.")
            seen.add(name)
            worker_names.append(name)

    group_file = group_path(shared_root, group_name)
    if group_file.exists():
        try:
            group = read_group(shared_root, group_name)
            normalize_group_record(group)
        except (GroupRecordNotFound, OSError, TypeError, ValueError) as exc:
            raise SubmissionInputError(str(exc)) from exc
        all_workers = group["group"]["worker_set"]
        active_workers = {machine: worker for machine, worker in all_workers.items() if worker.get("state") == "active"}
        requested = set(worker_names)
        existing = set(active_workers)
        if not allow_additions:
            if requested != existing:
                raise SubmissionInputError(
                    f"Group {group_name!r} already exists with Worker Set {sorted(existing)}, "
                    f"which does not match --workers {sorted(requested)}."
                )
            return (
                {
                    machine: {
                        "scheduling_role": active_workers[machine].get("scheduling_role", "primary"),
                        "gpu_limit_gpus": active_workers[machine].get("gpu_limit_gpus"),
                    }
                    for machine in sorted(active_workers)
                },
                True,
            )
        resolved: dict[str, dict[str, Any]] = {}
        for machine in sorted(requested):
            existing_worker = all_workers.get(machine)
            if existing_worker is not None and existing_worker.get("state") != "active":
                raise SubmissionInputError(f"machine {machine!r} is not a claimable Group worker.")
            if machine in active_workers:
                resolved[machine] = {
                    "scheduling_role": active_workers[machine].get("scheduling_role", "primary"),
                    "gpu_limit_gpus": active_workers[machine].get("gpu_limit_gpus"),
                }
            else:
                resolved[machine] = {"scheduling_role": "primary", "gpu_limit_gpus": None}
        return resolved, True
    return (
        {machine: {"scheduling_role": "primary", "gpu_limit_gpus": None} for machine in sorted(worker_names)},
        True,
    )


def prepare_porcelain_run_request(
    args: argparse.Namespace,
    *,
    invocation_cwd: Path,
    on_project_resolved: Callable[[ProjectSelection], None] | None = None,
) -> SubmissionRequest:
    """Build a canonical SubmissionRequest for `qexp run` using submit's Project resolution."""
    from ..manifest import normalize_command_submission, parse_submission_manifest, read_submission_manifest

    if getattr(args, "manifest_file", None) and getattr(args, "argv", None):
        raise SubmissionInputError("-f/--file cannot be combined with an inline COMMAND.")

    if getattr(args, "manifest_file", None):
        mode = "file"
        command: list[str] = []
        if getattr(args, "deps", None) is not None and not getattr(args, "only", None):
            raise SubmissionInputError("--deps requires --only.")
    else:
        raw_cmd = list(getattr(args, "argv", None) or ())
        if raw_cmd and raw_cmd[0] == "--":
            raw_cmd = raw_cmd[1:]
        if not raw_cmd:
            raise SubmissionInputError("qexp run requires either -f MANIFEST or COMMAND.")
        if getattr(args, "only", None) is not None:
            raise SubmissionInputError("--only is only valid in manifest file mode (-f/--file).")
        if getattr(args, "deps", None) is not None:
            raise SubmissionInputError("--deps is only valid in manifest file mode (-f/--file) with --only.")
        mode = "command"
        command = raw_cmd

    if mode == "file":
        for value, option in (
            (args.name, "-n/--name"),
            (args.depends_on, "--depends-on"),
        ):
            if value is not None:
                raise SubmissionInputError(f"{option} is only valid in command mode.")

    if getattr(args, "quiet", False) and getattr(args, "format", "human") == "json":
        raise SubmissionInputError("--quiet cannot be combined with JSON output.")
    if getattr(args, "quiet", False) and getattr(args, "dry_run", False):
        raise SubmissionInputError("--quiet cannot be combined with --dry-run.")

    requested_gpus = getattr(args, "gpus", None)
    requested_cpus = getattr(args, "cpus", None)
    use_cpu_flag = bool(getattr(args, "cpu", False))
    if use_cpu_flag:
        if requested_gpus is not None and requested_gpus != 0:
            raise SubmissionInputError("--cpu cannot be combined with non-zero --gpus.")
        if requested_cpus is not None and requested_cpus != 1:
            raise SubmissionInputError("--cpu cannot be combined with --cpus other than 1.")
        requested_gpus = 0
        requested_cpus = 1

    manifest_path: Path | None = None
    if mode == "file":
        manifest_path = Path(args.manifest_file).expanduser()
        if not manifest_path.is_absolute():
            manifest_path = invocation_cwd / manifest_path
        manifest_path = manifest_path.resolve()

    try:
        document = read_submission_manifest(manifest_path) if manifest_path is not None else None
    except (OSError, ValueError) as exc:
        raise SubmissionInputError(str(exc)) from exc
    explicit_project = getattr(args, "project", None)
    environment_value = os.environ.get("QEXP_SHARED_ROOT")
    args._submission_resolution_started = True
    try:
        saved_context = load_context() if explicit_project is None and environment_value is None else None
    except (OSError, TypeError, ValueError) as exc:
        raise SubmissionInputError(str(exc)) from exc
    try:
        selection = resolve_submission_project(
            explicit_project=explicit_project,
            manifest_path=manifest_path,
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

    runtime_root = (
        Path(getattr(args, "machine_runtime_root", None) or "").expanduser()
        if getattr(args, "machine_runtime_root", None)
        else None
    )
    if runtime_root is None:
        runtime_root = MachineRuntime(None).root

    raw_workers = getattr(args, "workers", None)
    raw_placement_workers = getattr(args, "placement_workers", None)
    position_intent = "front" if bool(getattr(args, "front", False)) else None
    deduped_placement_workers: list[str] | None = None
    if raw_placement_workers is not None:
        from ..runtime.records import validate_identifier

        seen_w: set[str] = set()
        deduped_placement_workers = []
        for raw_w in raw_placement_workers:
            if not isinstance(raw_w, str) or not raw_w.strip():
                raise SubmissionInputError("--worker cannot be empty.")
            try:
                validated_w = validate_identifier(raw_w.strip(), "worker")
            except ValueError as exc:
                raise SubmissionInputError(str(exc)) from exc
            if validated_w not in seen_w:
                seen_w.add(validated_w)
                deduped_placement_workers.append(validated_w)
    raw_env_assignments = list(getattr(args, "env_assignments", None) or ())
    try:
        cli_env_pairs = [parse_cli_env_assignment(raw) for raw in raw_env_assignments]
        inherit_env = validate_inherit_mode(getattr(args, "inherit_env", "auto"), "inherit_env")
    except ValueError as exc:
        raise SubmissionInputError(str(exc)) from exc
    cli_env: dict[str, str] = {}
    for env_key, env_val in cli_env_pairs:
        cli_env[env_key] = env_val

    if mode == "command":
        try:
            leading_env, command = extract_leading_env_and_command(command)
            merged_command_env = validate_explicit_env({**leading_env, **cli_env}, "env", allow_none=False)
        except ValueError as exc:
            raise SubmissionInputError(str(exc)) from exc
        effective_name = args.name if args.name is not None else derive_task_name(command)
        group_name = args.group
        group_source = "cli" if group_name is not None else "none"
        if group_name is None and raw_workers is not None and deduped_placement_workers is not None:
            raise SubmissionInputError("--workers and --worker cannot both be passed for ungrouped tasks.")
        if raw_workers is not None:
            workers, workers_declared = _resolve_run_workers(
                raw_workers,
                shared_root=selection.control_root,
                group_name=group_name,
            )
        else:
            workers = {}
            workers_declared = False
        explicit_placement = (
            {"mode": "machines", "machines": sorted(deduped_placement_workers)}
            if deduped_placement_workers is not None
            else None
        )
        try:
            item, field_sources = normalize_command_submission(
                command,
                requested_gpus=1 if requested_gpus is None else requested_gpus,
                requested_cpus=requested_cpus,
                name=effective_name,
                group=group_name,
                working_directory=args.cwd,
                placement=explicit_placement,
                depends_on_task_ids=resolve_submission_dependencies(selection, runtime_root, args.depends_on),
                live_progress_override=args.live_progress_override,
                env=merged_command_env,
                inherit_env=inherit_env,
                invocation_cwd=invocation_cwd,
                project_directory=selection.path,
            )
        except ValueError as exc:
            raise SubmissionInputError(str(exc)) from exc
        default_grouped_placement = "group" if (group_name is not None and deduped_placement_workers is None) else None
        specs = (item,)
        command_sources = dict(field_sources)
        if requested_gpus is None:
            command_sources["requested_gpus"] = "builtin"
        if args.name is None:
            command_sources["name"] = "derived"
        field_sources = (command_sources,)
    else:
        try:
            validated_cli_env = validate_explicit_env(cli_env, "-e/--env", allow_none=False)
            result = parse_submission_manifest(
                manifest_path,
                document=document,
                group_name=args.group if args.group is not None else UNSET,
                live_progress_override=args.live_progress_override
                if args.live_progress_override is not None
                else UNSET,
                requested_gpus=requested_gpus if requested_gpus is not None else UNSET,
                requested_cpus=requested_cpus if requested_cpus is not None else UNSET,
                working_directory=args.cwd if args.cwd is not None else UNSET,
                env_override=validated_cli_env if validated_cli_env else UNSET,
                inherit_env=inherit_env if inherit_env != "auto" else UNSET,
                only=getattr(args, "only", None),
                deps_mode=getattr(args, "deps", None) or "fail",
                project_directory=selection.path,
                invocation_cwd=invocation_cwd,
            )
        except (OSError, ValueError) as exc:
            raise SubmissionInputError(str(exc)) from exc
        group_name = result.group_name
        group_source = result.group_source
        workers = result.workers
        workers_declared = result.workers_declared
        default_grouped_placement = None
        if raw_workers is not None:
            if workers_declared:
                raise SubmissionInputError("--workers cannot be combined with manifest group.workers.")
            workers, workers_declared = _resolve_run_workers(
                raw_workers,
                shared_root=selection.control_root,
                group_name=group_name,
            )
        if deduped_placement_workers is not None:
            raise SubmissionInputError("--worker cannot be combined with -f/--file manifest submission.")
        specs = result.specs
        field_sources = result.field_sources
        args.manifest_file = (
            str(result.manifest_file) if hasattr(result, "manifest_file") else str(result.manifest_path)
        )

    request = SubmissionRequest(
        mode=mode,
        specs=tuple(specs),
        group_name=group_name,
        group_source=group_source,
        workers=workers,
        workers_declared=workers_declared,
        project=selection,
        invocation_cwd=invocation_cwd,
        manifest_path=manifest_path,
        idempotency_key=args.idempotency_key,
        no_activate=args.no_activate,
        dry_run=args.dry_run,
        output_format=args.format,
        quiet=args.quiet,
        field_sources=tuple(field_sources),
        group_existed=(
            (selection.control_root / "groups" / f"{group_name}.json").exists() if group_name is not None else None
        ),
        position_intent=position_intent,
        default_grouped_placement=default_grouped_placement,
    )
    args._submission_project = selection.control_root
    args._submission_mode = mode
    args._submission_request = request
    return request


def dispatch_porcelain_local(handler: str, args: argparse.Namespace) -> CommandOutcome:
    """Dispatch Porcelain handlers that operate without an active Project authority."""
    runtime = MachineRuntime(getattr(args, "machine_runtime_root", None))
    if handler in PORCELAIN_LOCAL_HANDLERS:
        try:
            runtime.require_identity()
            machine_config = load_agent_config(runtime, require_initialized=True)
        except (ValueError, RuntimeError, OSError) as exc:
            raise CliOperationalError(str(exc)) from exc
    if handler == "porcelain_gpus":
        expected_revision = getattr(args, "expected_revision", None)
        spec = getattr(args, "spec", None)
        if spec is None:
            if expected_revision is not None:
                raise CliUsageError("--expected-revision cannot be combined with read-only GPU inspection.")
            with ActivityIndicator("Checking GPU inventory…", args=args, background=True):
                result = show_gpu_policy(runtime)
            action = "shown"
        elif spec == "all":
            try:
                result = reset_gpu_policy(runtime, expected_revision=expected_revision)
            except ValueError as exc:
                raise CliUsageError(str(exc)) from exc
            action = "reset"
        elif spec == "none":
            try:
                result = set_gpu_policy(runtime, (), expected_revision=expected_revision)
            except ValueError as exc:
                raise CliUsageError(str(exc)) from exc
            action = "updated"
        else:
            try:
                configured = parse_gpu_id_list(spec)
                result = set_gpu_policy(runtime, configured, expected_revision=expected_revision)
            except ValueError as exc:
                raise CliUsageError(str(exc)) from exc
            action = "updated"
        result["machine_runtime_root"] = str(runtime.root)
        result["action"] = action
        presentation = {
            "machine_name": machine_config.name,
            "can_start_agent": machine_config.agent_mode == "daemon",
        }
        return CommandOutcome(0, CliOutput(OutputKind.GPU_POLICY, result, presentation))

    if handler == "porcelain_cpus":
        capacity_argument = getattr(args, "capacity", None)
        if capacity_argument is None:
            policy = get_cpu_lane_policy(runtime.root)
            action = "shown"
        else:
            try:
                parsed = int(capacity_argument, 10)
                if parsed < 0:
                    raise ValueError("CPU capacity must be a non-negative integer.")
            except ValueError as exc:
                raise CliUsageError(str(exc)) from exc
            policy = set_cpu_lane_capacity(runtime.root, capacity=parsed)
            action = "updated"
        return CommandOutcome(
            0,
            CliOutput(
                OutputKind.CPU_LANE,
                {
                    "machine_runtime_root": str(runtime.root),
                    "cpu_lane": policy.to_dict,
                    "action": action,
                },
                {"machine_name": machine_config.name},
            ),
        )

    if handler == "porcelain_ps" and bool(getattr(args, "all", False)):
        if getattr(args, "watch", False):
            return _watch_ps_loop(args, runtime, None)
        limit = int(getattr(args, "limit", None) or 16)
        try:
            with ActivityIndicator("Loading project summaries…", args=args, background=True):
                payload = build_ps_summary(
                    runtime,
                    cfg=None,
                    all_projects=True,
                    limit=limit,
                    cursor=getattr(args, "cursor", None),
                    group=getattr(args, "group", None),
                )
        except ValueError as exc:
            raise CliUsageError(str(exc)) from exc
        continuation_command = _ps_continuation(args, payload.get("next_cursor"))
        presentation: dict[str, object] = {"details": bool(getattr(args, "details", False))}
        if continuation_command is not None:
            presentation["continuation_command"] = continuation_command
        return CommandOutcome(0, CliOutput(OutputKind.SUMMARY, payload, presentation))

    raise ValueError(f"unsupported local porcelain handler {handler!r}.")


def _resolve_read_target(
    cfg: RootConfig,
    runtime: MachineRuntime,
    selector: str | None,
    *,
    allow_interactive: bool,
) -> str:
    if selector is None:
        try:
            return read_last_task_id(runtime.root, cfg, project_id=project_id(cfg.shared_root))
        except TargetUnavailableError as exc:
            raise CliOperationalError(str(exc), code="target_unavailable", next_action="qexp ps") from exc
    return resolve_target(
        cfg,
        runtime.root,
        selector,
        mode="read",
        allow_interactive=allow_interactive,
    )


_WAIT_SELECTION_LIMIT = 200


def _indexed_wait_task_ids(
    cfg: RootConfig, *, group: str | None = None, phase: str | None = None, limit: int = _WAIT_SELECTION_LIMIT
) -> list[str]:
    page = observer.list_tasks_page(cfg, group=group, phase=phase, page_size=limit + 1, fields=())
    items = page["items"]
    selection = f"Group {group!r}" if group is not None else f"Selection '@{phase}'"
    if len(items) > limit:
        raise CliUsageError(f"{selection} exceeds {limit} Tasks; pass explicit Task IDs.")
    if page.get("next_cursor") is not None:
        raise ObservationError(
            "incomplete_wait_snapshot", f"{selection} scan budget exhausted; pass explicit Task IDs.", 6
        )
    return [item["task_id"] for item in items]


def _snapshot_group_task_ids(cfg: RootConfig, group_name: str, *, limit: int = _WAIT_SELECTION_LIMIT) -> list[str]:
    try:
        return _indexed_wait_task_ids(cfg, group=group_name, limit=limit)
    except ObservationError as exc:
        if exc.code != "index_not_ready":
            raise
        tasks_dir = shared_paths(cfg.shared_root)["tasks"]
        if not tasks_dir.is_dir():
            return []
        ids: list[str] = []
        files, truncated = bounded_json_files(tasks_dir, limit)
        if truncated:
            raise ObservationError(
                "incomplete_group_snapshot", "Group scan budget exhausted; pass explicit Task IDs.", 6
            )
        for path in files:
            try:
                task_record = TaskRecord.from_dict(read_json(path))
            except (OSError, TypeError, ValueError, KeyError) as error:
                raise ObservationError("index_unavailable", f"Cannot observe Task at {path}.", 6) from error
            if task_record.group_name == group_name:
                ids.append(task_record.task_id)
        return ids


def dispatch_porcelain_project(
    args: argparse.Namespace,
    cfg: RootConfig,
    execution_context: ExecutionContext,
    *,
    project_line: str | None = None,
    on_project_presented: Callable[[], None] | None = None,
) -> CommandOutcome:
    """Dispatch Porcelain handlers backed by one resolved Project."""
    handler = args.command_spec.handler
    runtime = execution_context.machine_runtime
    allow_interactive = is_interactive_session(args)

    if handler == "porcelain_ps":
        if getattr(args, "watch", False):
            return _watch_ps_loop(args, runtime, cfg, project_line, on_project_presented)
        try:
            with ActivityIndicator("Loading project summary…", args=args, background=True):
                payload = build_ps_summary(
                    runtime,
                    cfg=cfg,
                    all_projects=False,
                    group=getattr(args, "group", None),
                )
        except ValueError as exc:
            raise CliUsageError(str(exc)) from exc
        return CommandOutcome(
            0,
            CliOutput(
                OutputKind.SUMMARY,
                payload,
                {"project_line": project_line, "details": bool(getattr(args, "details", False))},
            ),
        )

    if handler == "porcelain_queue":
        if getattr(args, "watch", False):
            return _watch_queue_loop(args, runtime, cfg, project_line, on_project_presented)
        selection_source = getattr(getattr(args, "_resolved_project_selection", None), "source", "cwd")
        explicit_project = str(args.project) if getattr(args, "project", None) is not None else None
        local_root = runtime.root if runtime.root.is_dir() else None
        try:
            with ActivityIndicator("Scanning queue…", args=args, background=True):
                payload = build_queue_view(
                    cfg,
                    selection_source=selection_source,
                    worker=getattr(args, "worker", None),
                    group=getattr(args, "group", None),
                    local_runtime_root=local_root,
                    explicit_project=explicit_project,
                )
        except QueueFilterError as exc:
            raise CliOperationalError(str(exc), code=exc.code) from exc
        presentation: dict[str, object] = {
            "project_line": project_line,
            "details": bool(getattr(args, "details", False)),
            "terminal_width": shutil.get_terminal_size(fallback=(120, 24)).columns,
            "color": should_use_color(stream=sys.stdout),
        }
        return CommandOutcome(0, CliOutput(OutputKind.QUEUE, payload, presentation))

    if handler == "porcelain_history":
        from ..runtime.observation.api import list_history_page

        page_size = int(args.page_size) if getattr(args, "page_size", None) is not None else 20
        page = list_history_page(
            cfg,
            phase=getattr(args, "phase", None),
            group=getattr(args, "group", None),
            page_size=page_size,
            cursor=getattr(args, "cursor", None),
        )
        presentation: dict[str, object] = {
            "project_root": str(cfg.project_root),
            "project_line": project_line,
        }
        next_cursor = page.get("next_cursor")
        if next_cursor:
            cont_cmd = ["history"]
            if getattr(args, "project", None) is not None:
                cont_cmd.extend(["--project", str(cfg.project_root)])
            if getattr(args, "phase", None):
                cont_cmd.extend(["--phase", str(args.phase)])
            if getattr(args, "group", None):
                cont_cmd.extend(["--group", str(args.group)])
            if getattr(args, "page_size", None) is not None:
                cont_cmd.extend(["--page-size", str(page_size)])
            cont_cmd.extend(["--cursor", str(next_cursor)])
            presentation["continuation_command"] = format_action(
                cont_cmd, {"machine_runtime_root": getattr(args, "machine_runtime_root", None)}
            )
        return CommandOutcome(0, CliOutput(OutputKind.HISTORY, page, presentation))

    if handler in {"porcelain_run", "porcelain_clone"}:
        return dispatch_submission(args, cfg, execution_context, porcelain_run=True)

    if handler == "porcelain_logs":
        task_id = _resolve_read_target(cfg, runtime, args.target, allow_interactive=allow_interactive)
        attempt_number = getattr(args, "attempt", None)
        tail_arg = getattr(args, "tail", None)
        tail = int(tail_arg) if tail_arg is not None else (20 if args.follow else None)
        interval = _parse_positive_interval(getattr(args, "interval", None))
        try:
            if args.follow:
                if attempt_number is not None:
                    raise CliUsageError("--attempt cannot be combined with -f/--follow.")
                return CommandOutcome(
                    log_commands.follow_logs(
                        cfg,
                        task_id,
                        tail_lines=tail if tail is not None else 20,
                        interval_seconds=interval,
                        follow_retries=bool(getattr(args, "follow_retries", False)),
                        confine_reference=True,
                    )
                )
            log_commands.write_log_to_stream(
                cfg,
                task_id,
                tail_lines=tail,
                attempt_number=attempt_number,
                confine_reference=True,
            )
            return CommandOutcome(0)
        except KeyboardInterrupt:
            return CommandOutcome(130)
        except BrokenPipeError:
            return CommandOutcome(0)
        except log_commands.LogUnavailableError as exc:
            raise CliOperationalError(
                str(exc),
                code=exc.code,
                next_action=shlex.join(["qexp", "show", task_id, "--details", "--project", str(cfg.project_root)])
                if args.format == "json"
                else format_action(
                    task_action("show", task_id, "--details"),
                    presentation={
                        "implicit_directory": implicit_project_directory(),
                        "machine_runtime_root": getattr(args, "machine_runtime_root", None),
                    },
                    project=str(cfg.project_root),
                ),
            ) from exc

    if handler == "porcelain_show":
        task_id = _resolve_read_target(cfg, runtime, args.target, allow_interactive=allow_interactive)
        if args.watch:
            interval = _parse_positive_interval(args.interval)
            try:
                watch_kwargs: dict[str, Any] = {
                    "interval_seconds": interval,
                    "follow_retries": bool(getattr(args, "follow_retries", False)),
                    "details": args.details,
                    "project_line": project_line,
                    "on_first_frame_rendered": on_project_presented,
                    "stdout": sys.stdout,
                }
                if activity_enabled(args=args):
                    watch_kwargs["on_initial_poll"] = lambda: ActivityIndicator(
                        "Loading task…", args=args, background=True
                    )
                return CommandOutcome(watch_commands.watch_task(cfg, task_id, **watch_kwargs))
            except KeyboardInterrupt:
                try:
                    sys.stdout.write("\x1b[0m\n")
                    sys.stdout.flush()
                except BrokenPipeError:
                    pass
                raise
            except BrokenPipeError:
                return CommandOutcome(0)
        result = observer.inspect_task(
            cfg,
            task_id,
            machine_runtime=execution_context.machine_runtime,
            binding=execution_context.binding,
        )
        return CommandOutcome(
            0,
            CliOutput(
                OutputKind.TASK_SHOW,
                result,
                {
                    "porcelain": True,
                    "details": bool(getattr(args, "details", False)),
                    "project_root": str(cfg.project_root),
                },
            ),
        )

    if handler == "porcelain_why":
        task_id = _resolve_read_target(cfg, runtime, args.target, allow_interactive=allow_interactive)
        tail = int(args.tail) if getattr(args, "tail", None) is not None else 10
        result = build_task_why(cfg, runtime, task_id, log_tail_lines=tail)
        return CommandOutcome(
            0,
            CliOutput(OutputKind.TASK_WHY, result, {"details": bool(getattr(args, "details", False))}),
        )

    if handler == "porcelain_cancel":
        supersede_attempt = getattr(args, "supersede_attempt", None)
        if supersede_attempt is not None:
            targets = list(args.targets or ())
            if getattr(args, "group", None) is not None:
                raise CliUsageError("--group cannot be combined with --supersede-attempt.")
            if bool(getattr(args, "all", False)):
                raise CliUsageError("--all cannot be combined with --supersede-attempt.")
            if len(targets) != 1 or targets[0].strip() in PHASE_HANDLES:
                raise CliUsageError("--supersede-attempt requires exactly one explicit Task target.")
            task_id = resolve_target(
                cfg,
                runtime.root,
                targets[0],
                mode="write",
                allow_interactive=allow_interactive,
            )
            try:
                task_value = task_commands.cancel(cfg, task_id, supersede_attempt=supersede_attempt)
            except FileNotFoundError as exc:
                raise CliOperationalError(str(exc), code="task_not_found") from exc
            except ValueError as exc:
                raise CliUsageError(str(exc)) from exc
            payload = {
                "schema_version": 1,
                "project_id": project_id(cfg.shared_root),
                "action": "cancel",
                "accepted": [{"task_id": task_value.task_id, "reason": "attempt_superseded_by_cancel"}],
                "skipped": [],
                "failed": [],
                "superseded_attempt_id": supersede_attempt,
                "terminate_old_process": False,
                "duplicate_execution_risk": True,
                "warning": task_commands.SUPERSESSION_WARNING,
            }
            return CommandOutcome(0, CliOutput(OutputKind.BATCH_MUTATION, payload))
        frozen_targets, is_bulk = collect_cancel_targets(
            cfg,
            runtime.root,
            args.targets,
            all_active=bool(args.all),
            group=getattr(args, "group", None),
        )
        if not frozen_targets:
            payload = {
                "schema_version": 1,
                "project_id": project_id(cfg.shared_root),
                "action": "cancel",
                "accepted": [],
                "skipped": [],
                "failed": [],
            }
            return CommandOutcome(0, CliOutput(OutputKind.BATCH_MUTATION, payload))

        yes = bool(getattr(args, "yes", False))
        high_impact = is_bulk or any(item.is_running_or_claimed for item in frozen_targets)
        if is_bulk and not yes and not allow_interactive:
            raise CliUsageError("Bulk cancellation in non-interactive mode requires --yes.")
        if high_impact and not yes and allow_interactive:
            sys.stderr.write("Tasks selected for cancellation:\n")
            for item in frozen_targets:
                label = f" ({_sanitize(item.name)})" if item.name else ""
                sys.stderr.write(f"  {_sanitize(item.task_id)}{label} [{_sanitize(item.expected_projection)}]\n")
            running_count = sum(1 for item in frozen_targets if item.is_running_or_claimed)
            other_task_count = len(frozen_targets) - running_count
            prompt = f"Cancel {running_count} running and {other_task_count} other tasks? [y/N] "
            if not _prompt_confirm(prompt, default_yes=False):
                raise CliUsageError("Cancellation aborted by user.")
        if len(frozen_targets) > 1:
            with ActivityIndicator("Cancelling tasks…", args=args, background=True) as indicator:
                if indicator.enabled:
                    payload, code = execute_guarded_cancel(
                        cfg,
                        execution_context,
                        frozen_targets,
                        on_status=indicator.status_callback(
                            lambda ev: format_bulk_status("Cancelling tasks", ev),
                            in_memory_only=True,
                        ),
                    )
                else:
                    payload, code = execute_guarded_cancel(cfg, execution_context, frozen_targets)
        else:
            payload, code = execute_guarded_cancel(cfg, execution_context, frozen_targets)
        return CommandOutcome(code, CliOutput(OutputKind.BATCH_MUTATION, payload))

    if handler == "porcelain_retry":
        quiet = bool(getattr(args, "quiet", False))
        yes = bool(getattr(args, "yes", False))
        no_input = bool(getattr(args, "no_input", False))
        supersede_attempt = getattr(args, "supersede_attempt", None)
        if quiet and getattr(args, "format", "human") == "json":
            raise CliUsageError("--quiet cannot be combined with --format json.")
        if quiet and not (yes or no_input):
            raise CliUsageError("--quiet requires --yes or --no-input.")
        targets = list(args.targets or ())
        from ..runtime.historical_retry import HistoricalRetryError

        if supersede_attempt is not None:
            if getattr(args, "group", None) is not None:
                raise CliUsageError("--group cannot be combined with --supersede-attempt.")
            if len(targets) != 1 or targets[0].strip() in PHASE_HANDLES:
                raise CliUsageError("--supersede-attempt requires exactly one explicit Task target.")
            task_id = resolve_target(
                cfg,
                runtime.root,
                targets[0],
                mode="write",
                allow_interactive=allow_interactive,
            )

            try:
                task_value = task_commands.retry(cfg, task_id, supersede_attempt=supersede_attempt)
            except HistoricalRetryError as exc:
                raise _cancelled_retry_error(args, cfg, exc) from exc
            except FileNotFoundError as exc:
                raise CliOperationalError(str(exc), code="task_not_found") from exc
            except ValueError as exc:
                raise CliUsageError(str(exc)) from exc
            ensure_local_agent_active(cfg, reason="retry", machine_runtime=runtime)
            if quiet:
                print(task_value.task_id)
                return CommandOutcome(0)
            payload = {
                "schema_version": 1,
                "project_id": project_id(cfg.shared_root),
                "action": "retry",
                "accepted": [{"task_id": task_value.task_id, "reason": "queued_next_attempt"}],
                "skipped": [],
                "failed": [],
                "superseded_attempt_id": supersede_attempt,
                "terminate_old_process": False,
                "duplicate_execution_risk": True,
                "warning": task_commands.SUPERSESSION_WARNING,
            }
            return CommandOutcome(0, CliOutput(OutputKind.BATCH_MUTATION, payload))
        frozen_targets, is_bulk = collect_retry_targets(
            cfg,
            runtime.root,
            targets,
            group=getattr(args, "group", None),
        )
        if not frozen_targets:
            if quiet:
                return CommandOutcome(0)
            payload = {
                "schema_version": 1,
                "project_id": project_id(cfg.shared_root),
                "action": "retry",
                "accepted": [],
                "skipped": [],
                "failed": [],
            }
            return CommandOutcome(0, CliOutput(OutputKind.BATCH_MUTATION, payload))
        if not quiet and is_bulk and not yes and allow_interactive:
            sys.stderr.write("Tasks selected for retry:\n")
            for item in frozen_targets:
                label = f" ({_sanitize(item.name)})" if item.name else ""
                sys.stderr.write(f"  {_sanitize(item.task_id)}{label} [{_sanitize(item.expected_projection)}]\n")
            if not _prompt_confirm(f"Retry {len(frozen_targets)} tasks? [Y/n] ", default_yes=True):
                raise CliUsageError("Retry aborted by user.")
        try:
            if len(frozen_targets) > 1:
                with ActivityIndicator("Retrying tasks…", args=args, background=True) as indicator:
                    if indicator.enabled:
                        payload, code = execute_guarded_retry(
                            cfg,
                            frozen_targets,
                            is_bulk=is_bulk,
                            raise_single_historical_error=True,
                            on_status=indicator.status_callback(
                                lambda ev: format_bulk_status("Retrying tasks", ev),
                                in_memory_only=True,
                            ),
                        )
                    else:
                        payload, code = execute_guarded_retry(
                            cfg,
                            frozen_targets,
                            is_bulk=is_bulk,
                            raise_single_historical_error=True,
                        )
            else:
                payload, code = execute_guarded_retry(
                    cfg,
                    frozen_targets,
                    is_bulk=is_bulk,
                    raise_single_historical_error=True,
                )
        except HistoricalRetryError as exc:
            raise _cancelled_retry_error(args, cfg, exc) from exc
        if payload["accepted"]:
            ensure_local_agent_active(cfg, reason="retry", machine_runtime=runtime)
        if quiet:
            for item in payload["accepted"]:
                print(item["task_id"])
            return CommandOutcome(code)
        return CommandOutcome(code, CliOutput(OutputKind.BATCH_MUTATION, payload))

    if handler == "porcelain_wait":
        group_name = getattr(args, "group", None)
        targets = list(args.targets or ())
        if group_name and targets:
            raise CliUsageError("--group cannot be combined with positional Task targets.")
        if not group_name and not targets:
            targets = ["@last"]

        timeout_seconds = (
            wait_commands.parse_wait_timeout(args.timeout) if getattr(args, "timeout", None) is not None else None
        )
        poll_interval = _parse_positive_interval(getattr(args, "interval", None))
        is_json = getattr(args, "format", "human") == "json"

        if group_name is None and len(targets) == 1 and targets[0] not in PHASE_HANDLES:
            task_id = (
                resolve_target(cfg, runtime.root, targets[0], mode="plumbing", allow_interactive=False)
                if is_json
                else _resolve_read_target(cfg, runtime, targets[0], allow_interactive=allow_interactive)
            )
            args._resolved_wait_task_id = task_id
            task_label = _sanitize(task_id)
            with ActivityIndicator(f"Waiting for {task_label}…", args=args) as indicator:
                wait_kwargs: dict[str, Any] = {
                    "timeout_seconds": timeout_seconds,
                    "poll_interval_seconds": poll_interval,
                }
                if indicator.enabled:
                    wait_kwargs["sleep"] = indicator.sleep
                    wait_kwargs["on_status"] = indicator.status_callback(
                        lambda ev: format_wait_status(ev, label=task_label)
                    )
                result, code = wait_commands.wait_for_task(cfg, task_id, **wait_kwargs)
            return CommandOutcome(code, CliOutput(OutputKind.TASK_WAIT, result))

        resolved_ids: list[str] = []
        if group_name is not None:
            resolved_ids = _snapshot_group_task_ids(cfg, group_name)
        else:
            for selector in targets:
                token = selector.strip()
                if token in PHASE_HANDLES:
                    phase = token.removeprefix("@")
                    resolved_ids.extend(_indexed_wait_task_ids(cfg, phase=phase))
                else:
                    resolved_ids.append(
                        resolve_target(
                            cfg,
                            runtime.root,
                            token,
                            mode="plumbing" if is_json else "read",
                            allow_interactive=False if is_json else allow_interactive,
                        )
                    )
        multi_label = (
            f"group {_sanitize(group_name)}"
            if group_name is not None
            else f"{len(resolved_ids)} {'task' if len(resolved_ids) == 1 else 'tasks'}"
        )
        with ActivityIndicator(f"Waiting for {multi_label}…", args=args) as indicator:
            multi_wait_kwargs: dict[str, Any] = {
                "timeout_seconds": timeout_seconds,
                "poll_interval_seconds": poll_interval,
            }
            if indicator.enabled:
                multi_wait_kwargs["sleep"] = indicator.sleep
                multi_wait_kwargs["on_status"] = indicator.status_callback(
                    lambda ev: format_wait_status(ev, label=multi_label)
                )
            result, code = wait_commands.wait_for_targets(cfg, resolved_ids, **multi_wait_kwargs)
        return CommandOutcome(code, CliOutput(OutputKind.MULTI_WAIT, result))

    if handler.startswith("porcelain_notify_"):
        return dispatch_porcelain_notify(args, cfg=cfg, runtime=runtime)

    raise ValueError(f"unsupported project porcelain handler {handler!r}.")


def _cancelled_retry_error(args: argparse.Namespace, cfg: RootConfig, exc: Any) -> CliOperationalError:
    """Build a cancelled-retry operational error keeping JSON next_action=show and gating clone remediation."""
    show_next = shlex.join(["qexp", "show", exc.task_id, "--project", str(cfg.project_root)])
    if exc.reason not in {"retry_not_eligible", "unsupported_evidence"}:
        return CliOperationalError(str(exc), code=exc.reason, next_action=show_next)
    presentation = {
        "implicit_directory": implicit_project_directory(),
        "machine_runtime_root": getattr(args, "machine_runtime_root", None),
    }
    show_human = format_action(task_action("show", exc.task_id), presentation, project=str(cfg.project_root))
    clone_human = format_action(("clone", exc.task_id), presentation, project=str(cfg.project_root))
    return CliOperationalError(
        str(exc),
        code=exc.reason,
        next_action=show_next,
        remediation=(
            RemediationStep(summary="Inspect the cancelled Task", command=show_human),
            RemediationStep(summary="Clone into a new Task", command=clone_human),
        ),
    )


def dispatch_porcelain_notify(
    args: argparse.Namespace,
    *,
    cfg: RootConfig | None = None,
    runtime: MachineRuntime | None = None,
) -> CommandOutcome:
    """Dispatch `qexp notify <action>` with global or explicit/inferred project scope."""
    selected_runtime = runtime or MachineRuntime(getattr(args, "machine_runtime_root", None))
    try:
        selected_runtime.require_initialized()
    except (OSError, RuntimeError, ValueError) as exc:
        raise CliOperationalError(str(exc)) from exc
    action = args.command_spec.handler.removeprefix("porcelain_notify_")
    scope = getattr(args, "effective_scope", getattr(args, "scope", None) or "global")
    if scope == "project" and cfg is None:
        raise CliUsageError("Project notify scope requires a selected Project.")
    try:
        if action == "setup":
            result = notification_commands.setup_notifications(
                selected_runtime,
                scope,
                cfg=cfg if scope == "project" else None,
                webhook=_webhook_input(args),
                webhook_env=args.webhook_env,
                secret_env=args.secret_env,
                unsigned=args.unsigned,
                events=getattr(args, "events", None),
                include_failure_tail=getattr(args, "include_failure_tail", None),
            )
        elif action == "show":
            result = notification_commands.show_notifications(
                selected_runtime,
                scope,
                cfg=cfg if scope == "project" else None,
            )
        elif action == "set":
            result = notification_commands.set_notifications(
                selected_runtime,
                scope,
                cfg=cfg if scope == "project" else None,
                webhook=_read_webhook_stdin() if args.webhook_stdin else None,
                webhook_env=args.webhook_env,
                secret_env=args.secret_env,
                unsigned=args.unsigned,
                timeout_seconds=args.timeout_seconds,
                events=getattr(args, "events", None),
                include_failure_tail=getattr(args, "include_failure_tail", None),
            )
        elif action == "reset":
            result = notification_commands.reset_notifications(
                selected_runtime,
                scope,
                cfg=cfg if scope == "project" else None,
            )
        elif action == "test":
            with ActivityIndicator("Sending test notification…", args=args, background=True):
                result = notification_commands.test_notifications(
                    selected_runtime,
                    scope,
                    cfg=cfg if scope == "project" else None,
                )
        elif action == "enable":
            result = notification_commands.set_notifications(
                selected_runtime,
                scope,
                cfg=cfg if scope == "project" else None,
                enabled=True,
            )
        elif action == "disable":
            result = notification_commands.set_notifications(
                selected_runtime,
                scope,
                cfg=cfg if scope == "project" else None,
                enabled=False,
            )
        else:
            raise CliUsageError("Unknown notify operation.")
    except ValueError as exc:
        raise CliUsageError(str(exc)) from exc
    return CommandOutcome(0, CliOutput(OutputKind.CONFIG, result))


__all__ = [
    "PORCELAIN_LOCAL_HANDLERS",
    "dispatch_porcelain_local",
    "dispatch_porcelain_notify",
    "dispatch_porcelain_project",
    "is_interactive_session",
    "prepare_porcelain_run_request",
]
