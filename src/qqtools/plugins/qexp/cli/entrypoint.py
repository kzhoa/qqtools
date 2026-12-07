"""qexp CLI entry point and cross-command orchestration."""

from __future__ import annotations

import argparse
import contextvars
import json
import os
import shlex
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..agent.config import load_agent_config
from ..agent.context import ExecutionContext, MachineRuntime, ProjectBindingRequiredError
from ..agent.identity import MachineRuntimeIdentityError
from ..commands import context as context_commands
from ..commands import wait as wait_commands
from ..config_types import RootConfig
from ..layout import context_path, load_machine_record, load_machine_registration
from ..notifications import notification_runtime
from ..runtime.observation.api import ObservationError
from ..runtime.project_format import UnsupportedFormatError
from ..runtime.ready import format_failure_diagnostic
from ..task_list_fields import ENRICHED_FIELDS, resolve_task_fields
from .bootstrap import maybe_bootstrap_for_porcelain, require_project_log_readiness
from .command_spec import CommandSpec, ContextKind, OutputMode
from .errors import CliOperationalError, CliUsageError, classify_cli_error
from .local_handlers import LOCAL_HANDLERS, dispatch_local
from .notification_handlers import dispatch_notifications
from .outcome import CommandOutcome, validate_command_outcome
from .output import CliOutput, OutputKind, render
from .output.style import should_use_color
from .parser import _JsonParseError, _SubmissionParseError, _wait_arguments, build_parser, parse_error_mode
from .porcelain_handlers import (
    PORCELAIN_LOCAL_HANDLERS,
    dispatch_porcelain_local,
    dispatch_porcelain_notify,
    dispatch_porcelain_project,
    is_interactive_session,
    prepare_porcelain_run_request,
)
from .project_handlers import _validate_continuous_options, dispatch_project
from .project_presentation import ProjectPresentationState, format_project_line, implicit_project_directory
from .submission import (
    SubmissionCommandError,
    SubmissionInputError,
    _prepare_submission_request,
    _submission_error_payload,
    _submission_parse_failure_payload,
    _submission_presentation,
    dispatch_submission,
)

_ACTIVE_COMMAND_SPEC: contextvars.ContextVar[CommandSpec | None] = contextvars.ContextVar(
    "qexp_active_command_spec", default=None
)


def _emit_observation_error(error: ObservationError, output_format: str) -> int:
    """Render one stable observation error at the CLI boundary."""
    if output_format == "json":
        print(json.dumps({"error": {"code": error.code, "message": error.message}}))
    else:
        print(f"qexp: {error.message}", file=sys.stderr)
    return error.exit_code


def _emit_user_error(error: CliUsageError | CliOperationalError, output_format: str) -> int:
    classified = classify_cli_error(error)
    assert classified is not None
    if output_format == "json":
        payload: dict[str, Any] = {"code": classified.code, "message": classified.message}
        if classified.next_action is not None:
            payload["next_action"] = classified.next_action
        print(json.dumps({"error": payload}))
    else:
        print(f"qexp: {classified.message}", file=sys.stderr)
        if classified.next_action is not None:
            print(f"Next: {classified.next_action}", file=sys.stderr)
    return classified.exit_code


def _raw_wait_task_id(argv: list[str]) -> str | None:
    """Recover the wait Task ID for parser errors without running argparse again."""
    option_values = {
        "--project",
        "--expect-machine",
        "--runtime-root",
        "--machine-runtime-root",
        "--format",
        "--timeout",
    }
    cursor = 0
    while cursor < len(argv):
        token = argv[cursor]
        if token == "--":
            return None
        if token in option_values:
            cursor += 2
            continue
        if any(token.startswith(f"{option}=") for option in option_values):
            cursor += 1
            continue
        if token.startswith("-"):
            cursor += 1
            continue
        return token
    return None


def _emit_wait_error(
    *,
    task_id: str | None,
    project: object | None,
    outcome: str,
    reason: str,
    code: str,
    message: str,
    exit_code: int,
) -> int:
    """Emit the fixed task-wait schema for pre-resolution CLI failures."""
    result = wait_commands.make_wait_result(
        project=project,
        task_id=task_id,
        outcome=outcome,
        reason=reason,
        error={"code": code, "message": message},
    )
    _emit(CliOutput(OutputKind.TASK_WAIT, result), "json")
    return exit_code


def _validate_task_list_options(args: argparse.Namespace) -> None:
    """Resolve task-list presentation options before Project or domain reads."""
    if getattr(getattr(args, "command_spec", None), "handler", None) != "task_list":
        return

    view = getattr(args, "view", None)
    fields = getattr(args, "fields", None)
    output_format = getattr(args, "format", "human")
    if output_format == "json" and (view is not None or fields is not None):
        raise CliUsageError(
            "task list --view/--fields are human-only; remove presentation options for JSON, "
            "or use either a preset or explicit fields for human output."
        )
    try:
        args.task_fields = resolve_task_fields(view, fields)
    except ValueError as exc:
        raise CliUsageError(str(exc)) from exc

    task_fields = args.task_fields
    if task_fields is None:
        return
    is_indexed = any(getattr(args, option, None) is not None for option in ("page_size", "cursor", "name"))
    if is_indexed:
        if getattr(args, "limit", None) is not None:
            raise CliUsageError("--limit conflicts with --page-size, --cursor, or --name.")
        return
    if not ENRICHED_FIELDS.intersection(task_fields):
        return
    limit = 50 if getattr(args, "limit", None) is None else args.limit
    if type(limit) is not int or not 1 <= limit <= 1000:
        raise CliUsageError("enriched task list selections require --limit from 1 through 1000.")


def _emit(output: CliOutput[object], output_format: str, *, flush: bool = False) -> None:
    print(render(output, output_format), flush=flush)


def _active_mode(args: argparse.Namespace) -> OutputMode:
    """Resolve the command's stream mode from typed metadata and switches."""
    spec = args.command_spec
    handler = spec.handler
    if handler in {"porcelain_show", "porcelain_ps"}:
        return OutputMode.CONTINUOUS if bool(getattr(args, "watch", False)) else OutputMode.FINITE
    if handler == "porcelain_logs":
        return OutputMode.CONTINUOUS if bool(getattr(args, "follow", False)) else OutputMode.RAW
    if handler in {"submit", "porcelain_run"} and bool(getattr(args, "quiet", False)):
        return OutputMode.RAW
    if handler == "task_retry" and bool(getattr(args, "quiet", False)):
        return OutputMode.RAW
    if OutputMode.FINITE in spec.modes:
        return OutputMode.FINITE
    if handler in {"agent_run", "porcelain_top"}:
        return OutputMode.CONTINUOUS
    if len(spec.modes) == 1:
        return next(iter(spec.modes))
    raise RuntimeError(f"command {handler!r} has ambiguous output modes")


def _finalize_outcome(
    args: argparse.Namespace,
    outcome: CommandOutcome,
    *,
    on_presented: Callable[[], None] | None = None,
) -> int:
    """Validate and emit a handler outcome exactly once at the CLI boundary."""
    mode = _active_mode(args)
    validate_command_outcome(args.command_spec, mode, outcome)
    if mode is OutputMode.FINITE:
        output_format = getattr(args, "format", "human")
        output = outcome.output
        assert output is not None
        if output_format == "human":
            presentation = dict(output.presentation)
            if output.kind in {
                OutputKind.TASK_SHOW,
                OutputKind.TASK_WHY,
                OutputKind.SUBMISSION,
                OutputKind.SUMMARY,
                OutputKind.TASK_ATTEMPTS,
                OutputKind.STATUS,
            }:
                selection = getattr(args, "_resolved_project_selection", None)
                if (
                    selection
                    and selection.source in {"cwd", "environment", "saved"}
                    and output.kind != OutputKind.SUBMISSION
                ):
                    presentation["implicit_directory"] = str(selection.shared_root.parent)
                else:
                    presentation["implicit_directory"] = implicit_project_directory()
            if hasattr(args, "details"):
                presentation["details"] = args.details
            if output.kind in {OutputKind.SUMMARY, OutputKind.TASK_LIST, OutputKind.TASK_PAGE} and sys.stdout.isatty():
                presentation["terminal_width"] = shutil.get_terminal_size().columns
            presentation.setdefault("color", should_use_color(stream=sys.stdout, output_format=output_format))
            output = CliOutput(output.kind, output.payload, presentation)
        print(render(output, output_format), flush=on_presented is not None)
        if on_presented is not None:
            on_presented()
    return outcome.exit_code


def _machine_assertion(args: argparse.Namespace) -> str | None:
    """Return the caller's identity assertion after checking duplicate inputs."""
    flag_value = args.expect_machine
    environment_value = os.environ.get("QEXP_MACHINE")
    if flag_value is not None and environment_value is not None and flag_value != environment_value:
        raise CliUsageError(f"--expect-machine {flag_value!r} conflicts with QEXP_MACHINE {environment_value!r}.")
    return flag_value if flag_value is not None else environment_value


def _validate_machine_assertion(args: argparse.Namespace) -> None:
    """Check a machine-global assertion before a local handler can mutate state."""
    handler = args.command_spec.handler
    if handler in {
        "init",
        "project_init",
        "project_register",
        "use",
    }:
        return
    if args.command_spec.context is not ContextKind.MACHINE:
        return
    if handler.startswith("notifications_") and args.scope == "project":
        # Project-scoped notification commands verify the Project's registration name.
        return
    if args.expect_machine is None:
        # QEXP_MACHINE remains an assertion source only on the Project paths
        # where it already applied before this CLI spelling change.
        return
    assertion = _machine_assertion(args)
    assert assertion is not None
    runtime = MachineRuntime(getattr(args, "machine_runtime_root", None))
    try:
        actual = load_agent_config(runtime).name
    except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
        raise CliOperationalError(str(exc)) from exc
    if assertion != actual:
        raise CliUsageError(
            f"Machine identity assertion expected {assertion!r}, but the actual local agent identity is {actual!r}. "
            "--expect-machine is an assertion; it does not select, rename, or contact another machine."
        )


def _requires_verified_binding(args: argparse.Namespace) -> bool:
    """Use the leaf's registered context policy as the sole write classification."""
    if args.command_spec.handler.startswith("notifications_"):
        return getattr(args, "scope", "global") == "project"
    if args.command_spec.handler.startswith("porcelain_notify_"):
        return getattr(args, "effective_scope", "global") == "project"
    return args.command_spec.context is ContextKind.PROJECT_WRITE


def _resolve_cfg(
    args: argparse.Namespace,
    selection: context_commands.ProjectSelection,
    *,
    require_binding: bool,
) -> tuple[RootConfig, ExecutionContext]:
    """Build execution configuration for an already resolved Project selection."""
    assertion = _machine_assertion(args)
    machine_runtime = MachineRuntime(getattr(args, "machine_runtime_root", None))

    if require_binding:
        try:
            execution_context = machine_runtime.verified_execution_context(selection.shared_root)
        except ProjectBindingRequiredError as exc:
            if args.command_spec.handler in {"submit", "porcelain_run"} and getattr(args, "no_activate", False):
                from ..agent.identity import MachineRuntimeUninitializedError

                try:
                    machine_name = load_agent_config(machine_runtime).name
                except MachineRuntimeUninitializedError:
                    machine_name = None
                if machine_name is not None:
                    if assertion is not None and assertion != machine_name:
                        raise CliUsageError(f"Machine identity assertion expected {assertion!r}, got {machine_name!r}.")
                    cfg = context_commands.config_for_selection(
                        selection,
                        machine_name=machine_name,
                        runtime_root=machine_runtime.root,
                        require_initialized=True,
                    )
                    load_machine_record(cfg)
                    if load_machine_registration(cfg) is None:
                        return cfg, ExecutionContext(cfg, machine_runtime)
            if args.command_spec.handler in {"submit", "porcelain_run"}:
                shared_root = selection.shared_root
                blocker = str(exc).removesuffix(f"; run 'qexp project register {shared_root}'.")
                command = shlex.join(
                    [
                        "qexp",
                        "--machine-runtime-root",
                        str(machine_runtime.root),
                        "project",
                        "register",
                        str(shared_root.parent),
                    ]
                )
                raise CliUsageError(
                    f"{blocker}.\nRegister this Project on the selected machine runtime with the command below.\n{command}"
                ) from exc
            raise CliUsageError(
                f"{exc} To join this machine for the first time, run 'qexp project register <PATH>'; "
                "to restore a missing current-generation binding, run "
                "'qexp project register <PATH>'."
            ) from exc
        except (RuntimeError, ValueError, OSError) as exc:
            raise CliUsageError(str(exc)) from exc
        cfg = execution_context.cfg
        verified_machine = cfg.machine_name
        if assertion is not None and assertion != verified_machine:
            raise CliUsageError(
                f"Local project binding is {verified_machine!r}, but --expect-machine asserted {assertion!r}.\n"
                f"Use '--home-machine {assertion}' to select Task placement."
            )
        if getattr(args, "dry_run", False) or args.command_spec.handler in {
            "notifications_show",
            "notifications_test",
            "porcelain_notify_show",
            "porcelain_notify_test",
        }:
            return cfg, execution_context

        require_project_log_readiness(
            cfg.shared_root,
            machine_runtime.root,
            allow_current_log_incident=args.command_spec.handler
            in {"submit", "porcelain_run", "task_cancel", "group_cancel", "porcelain_cancel"},
        )
        return cfg, execution_context

    # Status verifies enrollment in its bounded observation pass. An identity assertion
    # still needs the existing verified execution binding.
    execution_context = None
    if args.command_spec.handler != "status" or assertion is not None:
        try:
            execution_context = machine_runtime.verified_execution_context(selection.shared_root)
        except UnsupportedFormatError:
            raise
        except (ValueError, RuntimeError):
            pass
    if execution_context is not None:
        load_machine_registration(execution_context.cfg)
        verified_machine = execution_context.cfg.machine_name
        if assertion is not None and assertion != verified_machine:
            raise CliUsageError(
                f"Local project binding is {verified_machine!r}, but --expect-machine asserted {assertion!r}."
            )
        return execution_context.cfg, execution_context

    if args.expect_machine is not None:
        raise CliUsageError(
            "--expect-machine cannot verify a Project identity without a local binding; omit the assertion for "
            "read-only observation or run 'qexp project register <PATH>' first."
        )

    # Read-only project observation must remain possible without a local binding. The sentinel is
    # never used as an authority source because this branch is not used for mutations.
    machine = assertion or "unbound"
    runtime = getattr(args, "runtime_root", None) or os.environ.get("QEXP_RUNTIME_ROOT")
    cfg = context_commands.config_for_selection(
        selection,
        machine_name=machine,
        runtime_root=runtime,
        require_initialized=True,
    )
    if args.command_spec.handler != "status":
        try:
            local_name = load_agent_config(machine_runtime).name
        except (OSError, RuntimeError, ValueError):
            pass
        else:
            local_cfg = RootConfig.from_canonical_paths(
                cfg.shared_root, cfg.project_root, local_name, machine_runtime.root
            )
            load_machine_record(local_cfg)
            load_machine_registration(local_cfg)
    return cfg, ExecutionContext(cfg, machine_runtime)


def _defer_project_presentation(args: argparse.Namespace) -> bool:
    """Return whether successful output must carry Project identity itself."""
    return (
        args.command_spec.handler in {"status", "porcelain_ps", "porcelain_top"}
        and not getattr(args, "all", False)
        and getattr(args, "format", "human") == "human"
    )


def _present_selection(
    selection: context_commands.ProjectSelection,
    args: argparse.Namespace,
    invocation_cwd: Path,
) -> tuple[ProjectPresentationState, bool]:
    """Prepare one Project line and emit it unless the output mode defers it."""
    line = format_project_line(
        selection.shared_root.parent,
        selection.source,
        invocation_cwd,
        context_path(),
    )
    presentation = ProjectPresentationState(line)
    is_deferred = _defer_project_presentation(args) and (
        args.command_spec.handler == "status" or selection.source not in {"explicit", "cli"}
    )
    if not is_deferred and selection.source not in {"explicit", "cli"}:
        print(line, file=sys.stderr, flush=True)
        presentation.mark_presented()
    return presentation, is_deferred


def _emit_deferred_fallback(
    presentation: ProjectPresentationState | None,
    *,
    is_deferred: bool,
) -> None:
    """Expose a selected Project when deferred output failed before presenting it."""
    if is_deferred and presentation is not None and not presentation.is_presented:
        print(presentation.line, file=sys.stderr, flush=True)
        presentation.mark_presented()


def _print_committed_submission_error(
    args: argparse.Namespace, payload: dict[str, object], execution_context: ExecutionContext | None
) -> None:
    runtime = (
        execution_context.machine_runtime
        if execution_context is not None
        else MachineRuntime(getattr(args, "machine_runtime_root", None))
    )
    presentation = _submission_presentation(args, runtime.root)
    print(render(CliOutput(OutputKind.SUBMISSION, payload, presentation), "human"), file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if not raw_argv:
        build_parser().print_help()
        return 0
    try:
        with parse_error_mode(raw_argv):
            args = build_parser().parse_args(raw_argv)
    except _SubmissionParseError as exc:
        payload = _submission_parse_failure_payload(raw_argv, str(exc))
        print(json.dumps(payload))
        print(f"qexp: {exc}", file=sys.stderr)
        return 2
    except _JsonParseError as exc:
        wait_args = _wait_arguments(raw_argv)
        if wait_args is not None:
            return _emit_wait_error(
                task_id=_raw_wait_task_id(wait_args),
                project=None,
                outcome="invalid_input",
                reason="invalid_input",
                code="invalid_input",
                message=str(exc),
                exit_code=2,
            )
        print(json.dumps({"error": {"code": "invalid_argument", "message": str(exc)}}))
        return 2
    execution_context: ExecutionContext | None = None
    resolved_cfg: RootConfig | None = None
    project_presentation: ProjectPresentationState | None = None
    presentation_deferred = False
    handler = args.command_spec.handler
    command_spec_token = _ACTIVE_COMMAND_SPEC.set(args.command_spec)

    def present_submission_selection(submission_selection: Any) -> None:
        nonlocal project_presentation, presentation_deferred
        selection = context_commands.ProjectSelection(
            submission_selection.control_root,
            submission_selection.source,
        )
        args._resolved_project_selection = selection
        project_presentation, presentation_deferred = _present_selection(selection, args, invocation_cwd)

    try:
        _validate_machine_assertion(args)
        _validate_task_list_options(args)
        if handler == "task_recover_prelaunch":
            from ..prelaunch_observation import parse_prelaunch_target
            from ..runtime.records import validate_identifier

            try:
                validate_identifier(args.task_id, "task_id")
                parse_prelaunch_target(args.expected_target)
            except ValueError as exc:
                raise CliUsageError(str(exc)) from exc
        explicit_format = args.explicit_format
        if explicit_format and handler == "task_attach":
            raise CliUsageError("attach opens a tmux viewer and does not support --format or --json.")
        if explicit_format and handler == "agent_run":
            raise CliUsageError("agent run is foreground debugging and does not support --format or --json.")
        if explicit_format and handler == "porcelain_logs":
            raise CliUsageError("logs writes raw application bytes and does not support --format or --json.")
        if explicit_format and handler == "porcelain_show" and args.watch:
            raise CliUsageError("show --watch cannot be combined with --format or --json; it is terminal-only.")
        if explicit_format and handler == "porcelain_ps" and bool(getattr(args, "watch", False)):
            raise CliUsageError("ps --watch cannot be combined with --format or --json; it is terminal-only.")
        if explicit_format and handler == "porcelain_top":
            raise CliUsageError("top is a continuous terminal view and does not support --format or --json.")
        try:
            _validate_continuous_options(args)
        except ValueError as exc:
            raise CliUsageError(str(exc)) from exc
        if handler == "task_wait":
            # Invocation validity is independent of Project discovery.  Check
            # it first so a bad duration cannot be mislabeled as an
            # observation failure merely because context is also unavailable.
            try:
                wait_commands.parse_wait_timeout(args.timeout)
            except ValueError as exc:
                raise CliUsageError(str(exc)) from exc
        if handler == "porcelain_wait" and getattr(args, "timeout", None) is not None:
            try:
                wait_commands.parse_wait_timeout(args.timeout)
            except ValueError as exc:
                raise CliUsageError(str(exc)) from exc
        invocation_cwd = Path.cwd().expanduser().resolve()
        if handler.startswith("porcelain_notify_"):
            explicit_project_opt = args.project is not None
            if args.scope == "global" and explicit_project_opt:
                raise CliUsageError("--scope global cannot be combined with -p/--project.")
            args.effective_scope = (
                args.scope if args.scope is not None else ("project" if explicit_project_opt else "global")
            )
            if args.effective_scope == "global":
                if is_interactive_session(args):
                    maybe_bootstrap_for_porcelain(
                        explicit_project=None,
                        runtime_root=getattr(args, "machine_runtime_root", None),
                        invocation_cwd=invocation_cwd,
                        interactive=True,
                        requires_project=False,
                    )
                return _finalize_outcome(args, dispatch_porcelain_notify(args))
        if handler.startswith("notifications_") and args.scope == "global":
            return _finalize_outcome(args, dispatch_notifications(args))
        is_local = handler in LOCAL_HANDLERS and (handler != "admin_check" or args.identity)
        if is_local:
            return _finalize_outcome(args, dispatch_local(handler, args))
        is_porcelain_local = handler in PORCELAIN_LOCAL_HANDLERS or (
            handler in {"porcelain_ps", "porcelain_top"} and bool(getattr(args, "all", False))
        )
        if is_porcelain_local:
            if is_interactive_session(args):
                maybe_bootstrap_for_porcelain(
                    explicit_project=None,
                    runtime_root=getattr(args, "machine_runtime_root", None),
                    invocation_cwd=invocation_cwd,
                    interactive=True,
                    requires_project=False,
                )
            return _finalize_outcome(args, dispatch_porcelain_local(handler, args))
        if handler in {"admin_check", "admin_repair", "admin_clean"} and args.project is None:
            raise CliUsageError(f"admin {handler.removeprefix('admin_')} requires explicit --project PATH.")
        if handler == "admin_operation_show" and getattr(args, "project", None) is None:
            raise CliUsageError("admin operation show requires explicit --project PATH.")
        if handler == "admin_ready_inspect" and getattr(args, "project", None) is None:
            raise CliUsageError("admin ready inspect requires explicit --project PATH.")
        if handler.startswith("porcelain_") and is_interactive_session(args):
            requires_proj = not (handler == "porcelain_run" and getattr(args, "manifest_file", None) is not None)
            maybe_bootstrap_for_porcelain(
                explicit_project=getattr(args, "project", None),
                runtime_root=getattr(args, "machine_runtime_root", None),
                invocation_cwd=invocation_cwd,
                interactive=True,
                requires_project=requires_proj,
            )
        if handler == "submit":
            try:
                _prepare_submission_request(
                    args,
                    raw_argv,
                    invocation_cwd=invocation_cwd,
                    on_project_resolved=present_submission_selection,
                )
            except SubmissionInputError as exc:
                raise SubmissionCommandError(exc) from exc
            submission_selection = args._submission_request.project
            selection = context_commands.ProjectSelection(
                submission_selection.control_root,
                submission_selection.source,
            )
            args._resolved_project_selection = selection
        elif handler == "porcelain_run":
            try:
                prepare_porcelain_run_request(
                    args,
                    invocation_cwd=invocation_cwd,
                    on_project_resolved=present_submission_selection,
                )
            except SubmissionInputError as exc:
                raise SubmissionCommandError(exc) from exc
            submission_selection = args._submission_request.project
            selection = context_commands.ProjectSelection(
                submission_selection.control_root,
                submission_selection.source,
            )
            args._resolved_project_selection = selection
        else:
            try:
                selection = context_commands.resolve_project(
                    getattr(args, "project", None),
                    invocation_cwd=invocation_cwd,
                )
            except context_commands.ProjectSelectionError as exc:
                raise CliUsageError(str(exc)) from exc
            args._resolved_project_selection = selection
            project_presentation, presentation_deferred = _present_selection(selection, args, invocation_cwd)
        try:
            cfg, execution_context = _resolve_cfg(
                args,
                selection,
                require_binding=_requires_verified_binding(args),
            )
        except (CliUsageError, UnsupportedFormatError) as exc:
            if handler in {"submit", "porcelain_run"}:
                raise SubmissionCommandError(SubmissionInputError(str(exc))) from exc
            raise
        resolved_cfg = cfg
        if handler == "submit":
            args._submission_cfg_resolved = True
            with notification_runtime(execution_context.machine_runtime.root):
                return _finalize_outcome(args, dispatch_submission(args, cfg, execution_context))
        if handler == "porcelain_run":
            args._submission_cfg_resolved = True
            with notification_runtime(execution_context.machine_runtime.root):
                return _finalize_outcome(args, dispatch_porcelain_project(args, cfg, execution_context))
        if handler.startswith("notifications_"):
            with notification_runtime(execution_context.machine_runtime.root):
                return _finalize_outcome(
                    args,
                    dispatch_notifications(
                        args,
                        cfg=cfg,
                        runtime=execution_context.machine_runtime,
                    ),
                )
        is_watch = handler == "porcelain_show" and args.watch
        is_implicit = selection.source not in {"explicit", "cli"}
        project_line = (
            project_presentation.line
            if project_presentation is not None and (is_watch or presentation_deferred and is_implicit)
            else None
        )
        on_project_presented = (
            project_presentation.mark_presented
            if project_presentation is not None and (is_watch or presentation_deferred)
            else None
        )
        on_finite_presented = (
            project_presentation.mark_presented if project_presentation is not None and presentation_deferred else None
        )
        with notification_runtime(execution_context.machine_runtime.root):
            if handler.startswith("porcelain_"):
                outcome = dispatch_porcelain_project(
                    args,
                    cfg,
                    execution_context,
                    project_line=project_line,
                    on_project_presented=on_project_presented,
                )
            else:
                outcome = dispatch_project(
                    args,
                    cfg,
                    execution_context,
                    selection.source,
                    project_line=project_line,
                )
            return _finalize_outcome(args, outcome, on_presented=on_finite_presented)
    except ObservationError as exc:
        _emit_deferred_fallback(project_presentation, is_deferred=presentation_deferred)
        if handler in {"porcelain_cancel", "porcelain_retry"} and resolved_cfg is not None:
            from ..layout import project_id

            payload = {
                "schema_version": 1,
                "project_id": project_id(resolved_cfg.shared_root),
                "action": handler.removeprefix("porcelain_"),
                "accepted": [],
                "skipped": [],
                "failed": [],
                "error": {"code": exc.code, "message": exc.message},
            }
            return _finalize_outcome(args, CommandOutcome(6, CliOutput(OutputKind.BATCH_MUTATION, payload)))
        if handler == "task_wait" and getattr(args, "format", "human") == "json":
            return _emit_wait_error(
                task_id=getattr(args, "task_id", None),
                project=resolved_cfg.shared_root if resolved_cfg is not None else None,
                outcome="observation_failed",
                reason="observation_failed",
                code=exc.code,
                message=exc.message,
                exit_code=6,
            )
        return _emit_observation_error(exc, getattr(args, "format", "human"))
    except (CliUsageError, CliOperationalError) as exc:
        _emit_deferred_fallback(project_presentation, is_deferred=presentation_deferred)
        if handler == "task_wait" and getattr(args, "format", "human") == "json":
            return _emit_wait_error(
                task_id=getattr(args, "task_id", None),
                project=resolved_cfg.shared_root if resolved_cfg is not None else None,
                outcome="invalid_input",
                reason="invalid_input",
                code="invalid_input",
                message=str(exc),
                exit_code=2,
            )
        return _emit_user_error(exc, getattr(args, "format", "human"))
    except SubmissionCommandError as exc:
        _emit_deferred_fallback(project_presentation, is_deferred=presentation_deferred)
        payload, exit_code = _submission_error_payload(args, exc.error)
        diagnostic_line = None
        error_value = payload.get("error")
        if isinstance(error_value, dict) and error_value.get("diagnostic") is not None:
            try:
                diagnostic_line = format_failure_diagnostic(error_value["diagnostic"])
            except (TypeError, ValueError):
                diagnostic_line = None
        if getattr(args, "quiet", False):
            for task_id in payload["task_ids"]:
                print(task_id)
            print(f"qexp: {exc}", file=sys.stderr)
        elif getattr(args, "format", "human") == "json":
            print(json.dumps(payload))
            print(f"qexp: {exc}", file=sys.stderr)
        elif payload["outcome"] == "committed":
            _print_committed_submission_error(args, payload, execution_context)
        else:
            print(f"qexp: {exc}", file=sys.stderr)
        if diagnostic_line is not None and getattr(args, "format", "human") != "json":
            print(diagnostic_line, file=sys.stderr)
        return exit_code
    except KeyboardInterrupt as exc:
        if handler in {"submit", "porcelain_run"}:
            payload, _exit_code = _submission_error_payload(args, exc)
            committed = payload["outcome"] == "committed"
            message = (
                "Submission interrupted after commit. Do not submit again."
                if committed
                else "submission interrupted; retry with the same key."
            )
            payload["error"] = {"code": "interrupted", "message": message}
            if getattr(args, "quiet", False):
                for task_id in payload["task_ids"]:
                    print(task_id)
                print(f"qexp: {message}", file=sys.stderr)
            elif getattr(args, "format", "human") == "json":
                print(json.dumps(payload))
                print(f"qexp: {message}", file=sys.stderr)
            elif committed:
                _print_committed_submission_error(args, payload, execution_context)
            else:
                print(f"qexp: {message}", file=sys.stderr)
            return 130
        if handler == "porcelain_top" or (handler in {"porcelain_show", "porcelain_ps"} and args.watch):
            _emit_deferred_fallback(project_presentation, is_deferred=presentation_deferred)
            return 130
        raise
    except (ValueError, RuntimeError, OSError) as exc:
        _emit_deferred_fallback(project_presentation, is_deferred=presentation_deferred)
        if handler == "task_wait" and getattr(args, "format", "human") == "json":
            invalid_timeout = isinstance(exc, ValueError) and "timeout" in str(exc).lower()
            return _emit_wait_error(
                task_id=getattr(args, "task_id", None),
                project=resolved_cfg.shared_root if resolved_cfg is not None else None,
                outcome="invalid_input" if invalid_timeout else "observation_failed",
                reason="invalid_input" if invalid_timeout else "project_context",
                code="invalid_input" if invalid_timeout else "project_context",
                message=str(exc),
                exit_code=2 if invalid_timeout else 6,
            )
        if handler == "task_list" and (args.page_size is not None or args.cursor is not None):
            code = "invalid_argument" if isinstance(exc, ValueError) else "index_unavailable"
            return _emit_observation_error(ObservationError(code, str(exc)), args.format)
        if isinstance(exc, (MachineRuntimeIdentityError, UnsupportedFormatError)):
            return _emit_user_error(CliOperationalError(str(exc)), getattr(args, "format", "human"))
        raise
    except Exception:
        _emit_deferred_fallback(project_presentation, is_deferred=presentation_deferred)
        raise
    finally:
        _emit_deferred_fallback(project_presentation, is_deferred=presentation_deferred)
        _ACTIVE_COMMAND_SPEC.reset(command_spec_token)
    return 0
