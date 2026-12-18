"""qexp CLI entry point and cross-command orchestration."""

from __future__ import annotations

import argparse
import contextvars
import importlib
import json
import os
import shlex
import shutil
import sys
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .command_spec import CommandSpec, ContextKind, OutputMode
from .errors import CliOperationalError, CliUsageError, classify_cli_error
from .outcome import CommandOutcome, validate_command_outcome
from .output import CliOutput, OutputKind, render
from .output.primitives import format_runtime_action, name_mismatch_repair_lines
from .output.style import should_use_color
from .parser import _JsonParseError, _SubmissionParseError, _wait_arguments
from .project_presentation import (
    ProjectPresentationState,
    format_project_line,
    implicit_project_directory,
    replayable_default_runtime_root,
)

if TYPE_CHECKING:
    from ..agent.context import ExecutionContext
    from ..commands import context as context_commands
    from ..config_types import RootConfig
    from ..runtime.observation.api import ObservationError

_LAZY_IMPORTS: dict[str, tuple[str, str | None]] = {
    "load_agent_config": ("..agent.config", "load_agent_config"),
    "name_mismatch_details": ("..agent.machine_naming", "name_mismatch_details"),
    "ExecutionContext": ("..agent.context", "ExecutionContext"),
    "MachineRuntime": ("..agent.context", "MachineRuntime"),
    "ProjectBindingRequiredError": ("..agent.context", "ProjectBindingRequiredError"),
    "MachineRuntimeIdentityError": ("..agent.identity", "MachineRuntimeIdentityError"),
    "context_commands": ("..commands.context", None),
    "wait_commands": ("..commands.wait", None),
    "RootConfig": ("..config_types", "RootConfig"),
    "context_path": ("..layout", "context_path"),
    "load_machine_record": ("..layout", "load_machine_record"),
    "load_machine_registration": ("..layout", "load_machine_registration"),
    "notification_runtime": ("..notifications", "notification_runtime"),
    "TASK_ID_PATTERN": ("..runtime.records", "TASK_ID_PATTERN"),
    "ObservationError": ("..runtime.observation.api", "ObservationError"),
    "UnsupportedFormatError": ("..runtime.project_format", "UnsupportedFormatError"),
    "ENRICHED_FIELDS": ("..task_list_fields", "ENRICHED_FIELDS"),
    "resolve_task_fields": ("..task_list_fields", "resolve_task_fields"),
    "maybe_bootstrap_for_porcelain": (".bootstrap", "maybe_bootstrap_for_porcelain"),
    "require_project_log_readiness": (".bootstrap", "require_project_log_readiness"),
    "LOCAL_HANDLERS": (".local_handlers", "LOCAL_HANDLERS"),
    "dispatch_local": (".local_handlers", "dispatch_local"),
    "PORCELAIN_LOCAL_HANDLERS": (".porcelain_handlers", "PORCELAIN_LOCAL_HANDLERS"),
    "dispatch_porcelain_local": (".porcelain_handlers", "dispatch_porcelain_local"),
    "dispatch_porcelain_notify": (".porcelain_handlers", "dispatch_porcelain_notify"),
    "dispatch_porcelain_project": (".porcelain_handlers", "dispatch_porcelain_project"),
    "dispatch_up": (".lifecycle_porcelain", "dispatch_up"),
    "dispatch_down": (".lifecycle_down", "dispatch_down"),
    "dispatch_doctor": (".lifecycle_doctor", "dispatch_doctor"),
    "is_interactive_session": (".interaction", "is_interactive_session"),
    "prepare_porcelain_clone_request": (".clone_request", "prepare_porcelain_clone_request"),
    "prepare_porcelain_run_request": (".porcelain_handlers", "prepare_porcelain_run_request"),
    "resolve_clone_project": (".clone_request", "resolve_clone_project"),
    "_validate_continuous_options": (".project_handlers", "_validate_continuous_options"),
    "dispatch_project": (".project_handlers", "dispatch_project"),
    "SubmissionCommandError": (".submission", "SubmissionCommandError"),
    "SubmissionInputError": (".submission", "SubmissionInputError"),
    "SubmissionOperationalError": (".submission", "SubmissionOperationalError"),
    "_submission_error_payload": (".submission", "_submission_error_payload"),
    "_submission_parse_failure_payload": (".submission", "_submission_parse_failure_payload"),
    "_submission_presentation": (".submission", "_submission_presentation"),
    "dispatch_submission": (".submission", "dispatch_submission"),
}

_KNOWN_LOCAL_HANDLERS = frozenset(
    {
        "init",
        "project_init",
        "project_register",
        "project_machine_retire",
        "project_recover",
        "project_list",
        "project_binding",
        "project_enable",
        "project_disable",
        "project_drain",
        "project_remove",
        "agent_start",
        "agent_run",
        "agent_name",
        "agent_status",
        "agent_reservations",
        "agent_diagnostics_active",
        "agent_diagnostics_history",
        "agent_diagnostics_repair",
        "agent_stop",
        "agent_restart",
        "agent_config_show",
        "agent_config_set",
        "agent_config_idle_job_show",
        "agent_config_idle_job_set",
        "admin_upgrade_status",
        "admin_upgrade_advance",
        "admin_upgrade_pause",
        "admin_upgrade_plan",
        "admin_upgrade_apply",
        "admin_upgrade_validate",
        "admin_upgrade_resume",
        "admin_check",
    }
)
_KNOWN_PORCELAIN_LOCAL_HANDLERS = frozenset({"porcelain_gpus", "porcelain_cpus"})


def _lazy(name: str) -> Any:
    if name in globals():
        return globals()[name]
    target = _LAZY_IMPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = importlib.import_module(module_name, __package__)
    value = module if attr_name is None else getattr(module, attr_name)
    globals()[name] = value
    return value


def __getattr__(name: str) -> Any:
    return _lazy(name)


def _dispatch_use_fast(args: argparse.Namespace) -> CommandOutcome:
    """Handle `qexp use` without loading layout, agent, or project-I/O modules."""
    use_path = getattr(args, "use_path", None)
    use_flag_project = args.project
    if use_path is not None and (use_flag_project is not None or args.show or args.clear):
        raise CliUsageError("positional PATH cannot be combined with --project, --show, or --clear.")
    use_project = use_path if use_path is not None else use_flag_project
    is_selecting = use_project is not None
    selected_count = sum((is_selecting, args.show, args.clear))
    if selected_count > 1:
        raise CliUsageError("Choose exactly one of PATH, --project, --show, or --clear.")
    if args.runtime_root is not None or args.machine_runtime_root is not None:
        raise CliUsageError(
            "qexp use accepts only --project, --show, or --clear options. A positional PATH also selects a Project."
        )
    from .. import saved_context

    if args.clear:
        changed = saved_context.clear_context()
        return CommandOutcome(
            0,
            CliOutput(OutputKind.CONTEXT, {"action": "cleared", "shared_root": None, "changed": changed}),
        )
    if args.show or selected_count == 0:
        context = saved_context.load_context()
        return CommandOutcome(
            0,
            CliOutput(OutputKind.CONTEXT, {"shared_root": context["shared_root"] if context else None}),
        )
    if not use_project:
        raise CliUsageError("use requires a non-empty --project.")
    previous = saved_context.load_context()
    normalized = _resolve_use_target(use_project, saved_context=saved_context)
    try:
        saved_context.save_context(normalized)
    except OSError as exc:
        raise CliOperationalError(
            str(exc),
            code="context_write_failed",
            next_action="Check permissions for the qexp saved-context file.",
        ) from exc
    previous_root = previous.get("shared_root") if previous is not None else None
    selected_root = str(normalized)
    return CommandOutcome(
        0,
        CliOutput(
            OutputKind.CONTEXT,
            {"action": "selected", "shared_root": selected_root, "changed": previous_root != selected_root},
        ),
    )


def _is_initialized_project_dir(shared_root: Path) -> bool:
    identity_path = shared_root / "project" / "identity.json"
    if not shared_root.is_dir() or not identity_path.is_file():
        return False
    try:
        data = json.loads(identity_path.read_text(encoding="utf-8"))
        project = data.get("project")
        return (
            isinstance(project, dict)
            and isinstance(project.get("project_id"), str)
            and bool(project["project_id"])
            and isinstance(project.get("shared_root"), str)
            and bool(project["shared_root"])
        )
    except (OSError, ValueError, TypeError, AttributeError):
        return False


def _fast_inventory_entries() -> list[tuple[str, Path]]:
    runtime_env = os.environ.get("QEXP_MACHINE_RUNTIME_ROOT")
    runtime_root = (
        Path(runtime_env).expanduser().resolve()
        if runtime_env
        else (Path.home() / ".qqtools" / "qexp-machine").resolve()
    )
    inventory_path = runtime_root / "inventory.json"
    if not inventory_path.is_file():
        return []
    try:
        data = json.loads(inventory_path.read_text(encoding="utf-8"))
        raw_entries = (data.get("inventory") or {}).get("entries")
        if not isinstance(raw_entries, list):
            return []
        entries: list[tuple[str, Path]] = []
        for item in raw_entries:
            if not isinstance(item, dict):
                continue
            pid = item.get("project_id")
            raw_root = item.get("shared_root")
            if isinstance(pid, str) and pid and isinstance(raw_root, str) and raw_root:
                entries.append((pid, Path(raw_root).expanduser().resolve()))
        return entries
    except (OSError, ValueError, TypeError, AttributeError):
        return []


def _resolve_use_target(selector: str, *, saved_context: Any) -> Path:
    normalized = saved_context.normalize_project_path(selector)
    if _is_initialized_project_dir(normalized):
        return normalized
    entries = _fast_inventory_entries()
    matches: list[tuple[str, Path]] = []
    if entries:
        by_id = [item for item in entries if item[0] == selector]
        if by_id:
            matches = by_id
        else:
            by_path = [item for item in entries if item[1] == normalized]
            if by_path:
                matches = by_path
            elif (
                selector not in {"", ".", "..", ".qexp"}
                and "/" not in selector
                and "\\" not in selector
                and not selector.startswith("~")
            ):
                matches = [item for item in entries if item[1].parent.name == selector]
        if len(matches) > 1:
            shown = sorted(matches, key=lambda item: (str(item[1]), item[0]))[:5]
            choices = ", ".join(f"{pid} ({str(root.parent)!r})" for pid, root in shown)
            remaining = len(matches) - len(shown)
            if remaining:
                choices += f", and {remaining} more"
            raise CliUsageError(
                f"machine Project inventory selector {selector!r} is ambiguous. "
                f"Select a Project by ID or full path. Candidates: {choices}."
            )
        if len(matches) == 1:
            normalized = matches[0][1]
    if not _is_initialized_project_dir(normalized):
        raise CliOperationalError(
            f"{normalized.parent} is not an initialized qexp Project.",
            code="project_not_initialized",
            next_action=shlex.join(["qexp", "project", "init", str(normalized.parent)]),
        )
    return normalized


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
        if classified.cause is not None:
            payload["cause"] = classified.cause
        if classified.remediation:
            payload["remediation"] = [asdict(step) for step in classified.remediation]
        print(json.dumps({"error": payload}))
    else:
        print(f"qexp: {classified.message}", file=sys.stderr)
        if classified.cause is not None:
            print(f"Cause: {classified.cause}", file=sys.stderr)
        if classified.remediation:
            for step in classified.remediation:
                print(f"Next: {step.command}", file=sys.stderr)
        elif classified.next_action is not None:
            print(f"Next: {classified.next_action}", file=sys.stderr)
    return classified.exit_code


def _raw_wait_task_id(argv: list[str]) -> str | None:
    """Recover a single explicit wait Task ID for parser errors without running argparse again."""
    option_values = {
        "--project",
        "-p",
        "--expect-machine",
        "--runtime-root",
        "--machine-runtime-root",
        "--format",
        "--timeout",
        "--group",
        "--interval",
    }
    positionals: list[str] = []
    after_separator = False
    cursor = 0
    while cursor < len(argv):
        token = argv[cursor]
        if not after_separator:
            if token == "--":
                after_separator = True
                cursor += 1
                continue
            if token.startswith("-p") and len(token) > 2:
                cursor += 1
                continue
            if token in option_values:
                cursor += 2
                continue
            if any(token.startswith(f"{option}=") for option in option_values):
                cursor += 1
                continue
            if token.startswith("-"):
                cursor += 1
                continue
        positionals.append(token)
        cursor += 1
    if len(positionals) != 1:
        return None
    candidate = positionals[0]
    if _lazy("TASK_ID_PATTERN").fullmatch(candidate) is None:
        return None
    return candidate


def _wait_error_task_id(args: argparse.Namespace) -> str | None:
    resolved = getattr(args, "_resolved_wait_task_id", None)
    if isinstance(resolved, str) and resolved:
        return resolved
    if getattr(args, "group", None) is not None:
        return None
    targets = list(getattr(args, "targets", ()) or ())
    if len(targets) != 1:
        return None
    candidate = targets[0]
    if _lazy("TASK_ID_PATTERN").fullmatch(candidate) is None:
        return None
    return candidate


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
    result = _lazy("wait_commands").make_wait_result(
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
        args.task_fields = _lazy("resolve_task_fields")(view, fields)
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
    if not _lazy("ENRICHED_FIELDS").intersection(task_fields):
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
    if handler in {"porcelain_show", "porcelain_ps", "porcelain_queue"}:
        return OutputMode.CONTINUOUS if bool(getattr(args, "watch", False)) else OutputMode.FINITE
    if handler == "porcelain_logs":
        return OutputMode.CONTINUOUS if bool(getattr(args, "follow", False)) else OutputMode.RAW
    if handler in {"porcelain_run", "porcelain_clone", "porcelain_retry"} and bool(getattr(args, "quiet", False)):
        return OutputMode.RAW
    if OutputMode.FINITE in spec.modes:
        return OutputMode.FINITE
    if handler == "agent_run":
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
            if runtime_root := getattr(args, "machine_runtime_root", None):
                presentation.setdefault("machine_runtime_root", str(runtime_root))
            if output.kind in {
                OutputKind.AGENT_OPERATION,
                OutputKind.AGENT_STATUS,
                OutputKind.PROJECT_BINDING,
                OutputKind.MACHINES,
                OutputKind.MACHINE_STATUS,
                OutputKind.MACHINE_DOCTOR,
                OutputKind.STATUS,
                OutputKind.GPU_POLICY,
                OutputKind.DOCTOR_VERIFY,
                OutputKind.DOCTOR_REPAIR,
                OutputKind.CLEAN,
                OutputKind.MACHINE_INIT,
            }:
                presentation["default_runtime_root"] = replayable_default_runtime_root()
                presentation["terminal_width"] = shutil.get_terminal_size(fallback=(120, 24)).columns
            if output.kind in {
                OutputKind.BATCH_MUTATION,
                OutputKind.TASK_SHOW,
                OutputKind.TASK_WHY,
                OutputKind.SUBMISSION,
                OutputKind.SUMMARY,
                OutputKind.HISTORY,
                OutputKind.TASK_ATTEMPTS,
                OutputKind.STATUS,
            }:
                selection = getattr(args, "_resolved_project_selection", None)
                if output.kind == OutputKind.BATCH_MUTATION and selection is not None:
                    presentation["project_path"] = str(selection.shared_root.parent)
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
            if output.kind in {
                OutputKind.SUMMARY,
                OutputKind.HISTORY,
                OutputKind.GROUP_LIST,
                OutputKind.SUBMISSION,
                OutputKind.QUEUE,
                OutputKind.PROJECT_LIST,
                OutputKind.PROJECT_UP,
                OutputKind.PROJECT_DOWN,
                OutputKind.PROJECT_DOCTOR,
            }:
                presentation["terminal_width"] = shutil.get_terminal_size(fallback=(120, 24)).columns
            elif output.kind in {OutputKind.TASK_LIST, OutputKind.TASK_PAGE} and sys.stdout.isatty():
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
    is_global_notify = (
        handler.startswith("porcelain_notify_") and getattr(args, "effective_scope", "global") == "global"
    )
    if args.command_spec.context is not ContextKind.MACHINE and not is_global_notify:
        return
    if args.expect_machine is None:
        # QEXP_MACHINE remains an assertion source only on the Project paths
        # where it already applied before this CLI spelling change.
        return
    assertion = _machine_assertion(args)
    assert assertion is not None
    runtime = _lazy("MachineRuntime")(getattr(args, "machine_runtime_root", None))
    try:
        actual = _lazy("load_agent_config")(runtime).name
    except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
        raise CliOperationalError(str(exc)) from exc
    if assertion != actual:
        raise CliUsageError(
            f"Machine identity assertion expected {assertion!r}, but the actual local agent identity is {actual!r}. "
            "--expect-machine is an assertion; it does not select, rename, or contact another machine."
        )


def _requires_verified_binding(args: argparse.Namespace) -> bool:
    """Use the leaf's registered context policy as the sole write classification."""
    if args.command_spec.handler.startswith("porcelain_notify_"):
        return getattr(args, "effective_scope", "global") == "project"
    return args.command_spec.context is ContextKind.PROJECT_WRITE


def _require_binding_matches_machine(machine_runtime: Any, execution_context: Any, load_agent_cfg: Any) -> None:
    """Block Project writes through a binding frozen under another machine name."""
    binding = execution_context.binding
    if binding is None:
        return
    try:
        machine_name = load_agent_cfg(machine_runtime).name
    except (OSError, RuntimeError, ValueError, TypeError, KeyError):
        # A runtime without a readable machine config has no name to compare; other checks own that state.
        return
    if binding.machine_name != machine_name:
        details = _lazy("name_mismatch_details")(
            machine_runtime.root, binding.shared_root, binding.machine_name, machine_name
        )
        repair = "\n".join(name_mismatch_repair_lines(details))
        inspect = format_runtime_action(
            ("admin", "binding", str(binding.shared_root.parent)),
            {
                "machine_runtime_root": str(machine_runtime.root),
                "default_runtime_root": replayable_default_runtime_root(),
            },
        )
        raise CliOperationalError(f"{details['message']}\n{repair}", next_action=inspect)


def _resolve_cfg(
    args: argparse.Namespace,
    selection: context_commands.ProjectSelection,
    *,
    require_binding: bool,
) -> tuple[RootConfig, ExecutionContext]:
    """Build execution configuration for an already resolved Project selection."""
    assertion = _machine_assertion(args)
    machine_runtime = _lazy("MachineRuntime")(getattr(args, "machine_runtime_root", None))
    project_binding_required = _lazy("ProjectBindingRequiredError")
    unsupported_format = _lazy("UnsupportedFormatError")
    load_agent_cfg = _lazy("load_agent_config")
    ctx_commands = _lazy("context_commands")
    load_mach_rec = _lazy("load_machine_record")
    load_mach_reg = _lazy("load_machine_registration")
    exec_ctx_cls = _lazy("ExecutionContext")
    root_cfg_cls = _lazy("RootConfig")

    if require_binding:
        try:
            execution_context = machine_runtime.verified_execution_context(selection.shared_root)
        except project_binding_required as exc:
            if args.command_spec.handler in {"porcelain_run", "porcelain_clone"} and getattr(
                args, "no_activate", False
            ):
                from ..agent.identity import MachineRuntimeUninitializedError

                try:
                    machine_name = load_agent_cfg(machine_runtime).name
                except MachineRuntimeUninitializedError:
                    machine_name = None
                if machine_name is not None:
                    if assertion is not None and assertion != machine_name:
                        raise CliUsageError(f"Machine identity assertion expected {assertion!r}, got {machine_name!r}.")
                    cfg = ctx_commands.config_for_selection(
                        selection,
                        machine_name=machine_name,
                        runtime_root=machine_runtime.root,
                        require_initialized=True,
                    )
                    load_mach_rec(cfg)
                    if load_mach_reg(cfg) is None:
                        return cfg, exec_ctx_cls(cfg, machine_runtime)
            if args.command_spec.handler in {"porcelain_run", "porcelain_clone"}:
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
        _require_binding_matches_machine(machine_runtime, execution_context, load_agent_cfg)
        if assertion is not None and assertion != verified_machine:
            raise CliUsageError(
                f"Local project binding is {verified_machine!r}, but --expect-machine asserted {assertion!r}.\n"
                f"Use '--worker {assertion}' to select Task placement."
            )
        if getattr(args, "dry_run", False) or args.command_spec.handler in {
            "porcelain_notify_show",
            "porcelain_notify_test",
        }:
            return cfg, execution_context

        _lazy("require_project_log_readiness")(
            cfg.shared_root,
            machine_runtime.root,
            allow_current_log_incident=args.command_spec.handler
            in {"porcelain_run", "porcelain_clone", "group_cancel", "porcelain_cancel"},
        )
        return cfg, execution_context

    # Status verifies enrollment in its bounded observation pass. An identity assertion
    # still needs the existing verified execution binding.
    execution_context = None
    if args.command_spec.handler not in {"status", "porcelain_queue"} or assertion is not None:
        try:
            execution_context = machine_runtime.verified_execution_context(selection.shared_root)
        except unsupported_format:
            raise
        except (ValueError, RuntimeError):
            pass
    if execution_context is not None:
        load_mach_reg(execution_context.cfg)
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
    cfg = ctx_commands.config_for_selection(
        selection,
        machine_name=machine,
        runtime_root=runtime,
        require_initialized=True,
    )
    if args.command_spec.handler not in {"status", "porcelain_queue"}:
        try:
            local_name = load_agent_cfg(machine_runtime).name
        except (OSError, RuntimeError, ValueError):
            pass
        else:
            local_cfg = root_cfg_cls.from_canonical_paths(
                cfg.shared_root, cfg.project_root, local_name, machine_runtime.root
            )
            load_mach_rec(local_cfg)
            load_mach_reg(local_cfg)
    return cfg, exec_ctx_cls(cfg, machine_runtime)


def _defer_project_presentation(args: argparse.Namespace) -> bool:
    """Return whether successful output must carry Project identity itself."""
    handler = args.command_spec.handler
    is_deferred_handler = handler in {
        "status",
        "porcelain_ps",
        "porcelain_queue",
        "porcelain_history",
        "machine_list",
    } or (handler == "porcelain_run" and bool(getattr(args, "dry_run", False)))
    return is_deferred_handler and not getattr(args, "all", False) and getattr(args, "format", "human") == "human"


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
        _lazy("context_path")(),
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
        else _lazy("MachineRuntime")(getattr(args, "machine_runtime_root", None))
    )
    presentation = _lazy("_submission_presentation")(args, runtime.root)
    print(render(CliOutput(OutputKind.SUBMISSION, payload, presentation), "human"), file=sys.stderr)


def report_parse_error(raw_argv: list[str], exc: _SubmissionParseError | _JsonParseError) -> int:
    if isinstance(exc, _SubmissionParseError):
        payload = _lazy("_submission_parse_failure_payload")(raw_argv, str(exc))
        print(json.dumps(payload))
        print(f"qexp: {exc}", file=sys.stderr)
        return 2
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


def dispatch_command(args: argparse.Namespace, raw_argv: list[str]) -> int:
    execution_context: ExecutionContext | None = None
    resolved_cfg: RootConfig | None = None
    project_presentation: ProjectPresentationState | None = None
    presentation_deferred = False
    handler = args.command_spec.handler
    command_spec_token = _ACTIVE_COMMAND_SPEC.set(args.command_spec)

    def present_submission_selection(submission_selection: Any) -> None:
        nonlocal project_presentation, presentation_deferred
        selection = _lazy("context_commands").ProjectSelection(
            submission_selection.control_root,
            submission_selection.source,
        )
        args._resolved_project_selection = selection
        project_presentation, presentation_deferred = _present_selection(selection, args, invocation_cwd)

    try:
        if handler.startswith("porcelain_notify_"):
            explicit_project_opt = getattr(args, "project", None) is not None
            if args.scope == "global" and explicit_project_opt:
                raise CliUsageError("--scope global cannot be combined with -p/--project.")
            args.effective_scope = (
                args.scope if args.scope is not None else ("project" if explicit_project_opt else "global")
            )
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
        if explicit_format and handler == "agent_run":
            raise CliUsageError("agent run is foreground debugging and does not support --format or --json.")
        if explicit_format and handler == "porcelain_logs":
            raise CliUsageError("logs writes raw application bytes and does not support --format or --json.")
        if explicit_format and handler in {"completion", "__complete"}:
            raise CliUsageError(f"{handler} writes raw output and does not support --format or --json.")
        if explicit_format and handler == "porcelain_show" and args.watch:
            raise CliUsageError("show --watch cannot be combined with --format or --json; it is terminal-only.")
        if explicit_format and handler == "porcelain_ps" and bool(getattr(args, "watch", False)):
            raise CliUsageError("ps --watch cannot be combined with --format or --json; it is terminal-only.")
        if explicit_format and handler == "porcelain_queue" and bool(getattr(args, "watch", False)):
            raise CliUsageError("queue --watch cannot be combined with --format or --json; it is terminal-only.")
        if handler in {"porcelain_show", "porcelain_ps", "porcelain_queue", "porcelain_logs"}:
            try:
                _lazy("_validate_continuous_options")(args)
            except ValueError as exc:
                raise CliUsageError(str(exc)) from exc
        if handler == "porcelain_wait" and getattr(args, "timeout", None) is not None:
            # Invocation validity is independent of Project discovery.  Check
            # it first so a bad duration cannot be mislabeled as an
            # observation failure merely because context is also unavailable.
            try:
                _lazy("wait_commands").parse_wait_timeout(args.timeout)
            except ValueError as exc:
                raise CliUsageError(str(exc)) from exc
        if handler == "porcelain_status":
            from .intake import dispatch_status

            return _finalize_outcome(args, dispatch_status(args))
        if handler == "porcelain_doctor":
            try:
                cwd = Path(os.getcwd())
            except OSError:
                cwd = None
            return _finalize_outcome(args, _lazy("dispatch_doctor")(args, invocation_cwd=cwd))
        invocation_cwd = Path.cwd().expanduser().resolve()
        if handler == "porcelain_up":
            return _finalize_outcome(args, _lazy("dispatch_up")(args, invocation_cwd=invocation_cwd))
        if handler == "porcelain_down":
            return _finalize_outcome(args, _lazy("dispatch_down")(args, invocation_cwd=invocation_cwd))
        if handler.startswith("porcelain_notify_") and args.effective_scope == "global":
            if _lazy("is_interactive_session")(args):
                _lazy("maybe_bootstrap_for_porcelain")(
                    explicit_project=None,
                    runtime_root=getattr(args, "machine_runtime_root", None),
                    invocation_cwd=invocation_cwd,
                    interactive=True,
                    requires_project=False,
                )
            return _finalize_outcome(args, _lazy("dispatch_porcelain_notify")(args))
        if handler == "use":
            return _finalize_outcome(args, _dispatch_use_fast(args))
        if handler == "completion":
            from .completion import run_completion

            return _finalize_outcome(args, CommandOutcome(run_completion(args.shell), None))
        if handler == "__complete":
            from .completion import run_complete_helper

            return _finalize_outcome(args, CommandOutcome(run_complete_helper(args), None))
        local_handlers = globals().get("LOCAL_HANDLERS", _KNOWN_LOCAL_HANDLERS)
        is_local = handler in local_handlers and (handler != "admin_check" or args.identity)
        if is_local:
            return _finalize_outcome(args, _lazy("dispatch_local")(handler, args))
        porcelain_local_handlers = globals().get("PORCELAIN_LOCAL_HANDLERS", _KNOWN_PORCELAIN_LOCAL_HANDLERS)
        is_porcelain_local = handler in porcelain_local_handlers or (
            handler == "porcelain_ps" and bool(getattr(args, "all", False))
        )
        if is_porcelain_local:
            if _lazy("is_interactive_session")(args):
                _lazy("maybe_bootstrap_for_porcelain")(
                    explicit_project=None,
                    runtime_root=getattr(args, "machine_runtime_root", None),
                    invocation_cwd=invocation_cwd,
                    interactive=True,
                    requires_project=False,
                )
            return _finalize_outcome(args, _lazy("dispatch_porcelain_local")(handler, args))
        if handler in {"admin_check", "admin_repair", "admin_clean"} and args.project is None:
            raise CliUsageError(f"admin {handler.removeprefix('admin_')} requires explicit --project PATH.")
        if handler == "admin_operation_show" and getattr(args, "project", None) is None:
            raise CliUsageError("admin operation requires explicit --project PATH.")
        if handler == "admin_ready_inspect" and getattr(args, "project", None) is None:
            raise CliUsageError("admin ready requires explicit --project PATH.")
        if handler.startswith("porcelain_") and handler != "porcelain_queue" and _lazy("is_interactive_session")(args):
            requires_proj = not (handler == "porcelain_run" and getattr(args, "manifest_file", None) is not None)
            _lazy("maybe_bootstrap_for_porcelain")(
                explicit_project=getattr(args, "project", None),
                runtime_root=getattr(args, "machine_runtime_root", None),
                invocation_cwd=invocation_cwd,
                interactive=True,
                requires_project=requires_proj,
            )
        ctx_commands = _lazy("context_commands")
        if handler in {"porcelain_run", "porcelain_clone"}:
            sub_input_err = _lazy("SubmissionInputError")
            sub_cmd_err = _lazy("SubmissionCommandError")
            try:
                if handler == "porcelain_run":
                    _lazy("prepare_porcelain_run_request")(
                        args,
                        invocation_cwd=invocation_cwd,
                        on_project_resolved=present_submission_selection,
                    )
                    submission_selection = args._submission_request.project
                else:
                    submission_selection = _lazy("resolve_clone_project")(
                        args,
                        invocation_cwd=invocation_cwd,
                        on_project_resolved=present_submission_selection,
                    )
            except sub_input_err as exc:
                raise sub_cmd_err(exc) from exc
            selection = ctx_commands.ProjectSelection(
                submission_selection.control_root,
                submission_selection.source,
            )
            args._resolved_project_selection = selection
        else:
            try:
                selection = ctx_commands.resolve_project(
                    getattr(args, "project", None),
                    invocation_cwd=invocation_cwd,
                )
            except ctx_commands.ProjectSelectionError as exc:
                raise CliUsageError(str(exc)) from exc
            args._resolved_project_selection = selection
            project_presentation, presentation_deferred = _present_selection(selection, args, invocation_cwd)
        unsupported_format = _lazy("UnsupportedFormatError")
        try:
            cfg, execution_context = _resolve_cfg(
                args,
                selection,
                require_binding=_requires_verified_binding(args),
            )
        except (CliUsageError, unsupported_format) as exc:
            if handler in {"porcelain_run", "porcelain_clone"}:
                raise _lazy("SubmissionCommandError")(_lazy("SubmissionInputError")(str(exc))) from exc
            raise
        resolved_cfg = cfg
        notif_runtime = _lazy("notification_runtime")
        if handler in {"porcelain_run", "porcelain_clone"}:
            args._submission_cfg_resolved = True
            if handler == "porcelain_clone":
                sub_input_err = _lazy("SubmissionInputError")
                sub_op_err = _lazy("SubmissionOperationalError")
                sub_cmd_err = _lazy("SubmissionCommandError")
                from ..runtime.submission_plan import SubmissionTargetInvalid
                from ..runtime.task_env import TaskEnvError

                try:
                    _lazy("prepare_porcelain_clone_request")(
                        args,
                        cfg,
                        execution_context,
                        invocation_cwd=invocation_cwd,
                    )
                except (sub_input_err, sub_op_err, SubmissionTargetInvalid, TaskEnvError) as exc:
                    raise sub_cmd_err(exc) from exc
            is_implicit = selection.source not in {"explicit", "cli"}
            if project_presentation is not None and presentation_deferred and is_implicit:
                args._deferred_project_line = project_presentation.line
            on_finite_presented = (
                project_presentation.mark_presented
                if project_presentation is not None and presentation_deferred
                else None
            )
            with notif_runtime(execution_context.machine_runtime.root):
                outcome = _lazy("dispatch_porcelain_project")(args, cfg, execution_context)
                if on_finite_presented is not None:
                    return _finalize_outcome(args, outcome, on_presented=on_finite_presented)
                return _finalize_outcome(args, outcome)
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
        with notif_runtime(execution_context.machine_runtime.root):
            if handler.startswith("porcelain_"):
                outcome = _lazy("dispatch_porcelain_project")(
                    args,
                    cfg,
                    execution_context,
                    project_line=project_line,
                    on_project_presented=on_project_presented,
                )
            else:
                outcome = _lazy("dispatch_project")(
                    args,
                    cfg,
                    execution_context,
                    selection.source,
                    project_line=project_line,
                )
            return _finalize_outcome(args, outcome, on_presented=on_finite_presented)
    except (CliUsageError, CliOperationalError) as exc:
        _emit_deferred_fallback(project_presentation, is_deferred=presentation_deferred)
        if handler == "porcelain_wait" and getattr(args, "format", "human") == "json":
            is_usage = isinstance(exc, CliUsageError)
            code = "invalid_input" if is_usage else (exc.code or "operational_error")
            outcome = "invalid_input" if is_usage else (exc.code or "operational_error")
            return _emit_wait_error(
                task_id=_wait_error_task_id(args),
                project=resolved_cfg.shared_root if resolved_cfg is not None else None,
                outcome=outcome,
                reason=outcome,
                code=code,
                message=str(exc),
                exit_code=2 if is_usage else exc.exit_code,
            )
        return _emit_user_error(exc, getattr(args, "format", "human"))
    except KeyboardInterrupt as exc:
        if handler in {"porcelain_run", "porcelain_clone"}:
            payload, _exit_code = _lazy("_submission_error_payload")(args, exc)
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
        if handler in {"porcelain_show", "porcelain_ps", "porcelain_queue"} and args.watch:
            _emit_deferred_fallback(project_presentation, is_deferred=presentation_deferred)
            return 130
        raise
    except Exception as exc:
        _emit_deferred_fallback(project_presentation, is_deferred=presentation_deferred)
        if "ObservationError" in globals() or "qqtools.plugins.qexp.runtime.observation.api" in sys.modules:
            obs_err = _lazy("ObservationError")
            if isinstance(exc, obs_err):
                if (
                    handler in {"porcelain_cancel", "porcelain_retry"}
                    and resolved_cfg is not None
                    and not getattr(args, "quiet", False)
                ):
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
                if handler == "porcelain_wait" and getattr(args, "format", "human") == "json":
                    return _emit_wait_error(
                        task_id=_wait_error_task_id(args),
                        project=resolved_cfg.shared_root if resolved_cfg is not None else None,
                        outcome="observation_failed",
                        reason="observation_failed",
                        code=exc.code,
                        message=exc.message,
                        exit_code=6,
                    )
                return _emit_observation_error(exc, getattr(args, "format", "human"))
        if "SubmissionCommandError" in globals() or "qqtools.plugins.qexp.cli.submission" in sys.modules:
            sub_cmd_err = _lazy("SubmissionCommandError")
            if isinstance(exc, sub_cmd_err):
                payload, exit_code = _lazy("_submission_error_payload")(args, exc.error)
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
                return exit_code
        if isinstance(exc, (ValueError, RuntimeError, OSError)):
            if handler == "porcelain_wait" and getattr(args, "format", "human") == "json":
                invalid_timeout = isinstance(exc, ValueError) and "timeout" in str(exc).lower()
                return _emit_wait_error(
                    task_id=_wait_error_task_id(args),
                    project=resolved_cfg.shared_root if resolved_cfg is not None else None,
                    outcome="invalid_input" if invalid_timeout else "observation_failed",
                    reason="invalid_input" if invalid_timeout else "project_context",
                    code="invalid_input" if invalid_timeout else "project_context",
                    message=str(exc),
                    exit_code=2 if invalid_timeout else 6,
                )
            if handler == "task_list" and (args.page_size is not None or args.cursor is not None):
                code = "invalid_argument" if isinstance(exc, ValueError) else "index_unavailable"
                obs_err_cls = _lazy("ObservationError")
                return _emit_observation_error(obs_err_cls(code, str(exc)), args.format)
            if isinstance(exc, (_lazy("MachineRuntimeIdentityError"), _lazy("UnsupportedFormatError"))):
                return _emit_user_error(CliOperationalError(str(exc)), getattr(args, "format", "human"))
        raise
    finally:
        _emit_deferred_fallback(project_presentation, is_deferred=presentation_deferred)
        _ACTIVE_COMMAND_SPEC.reset(command_spec_token)
    return 0
