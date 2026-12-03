"""Argparse construction and parser-only diagnostics for qexp."""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from ..agent.diagnostics import parse_log_size
from ..commands import configuration as configuration_commands
from ..commands import context as context_commands
from ..launch_policy import validate_launch_handoff_timeout_seconds
from ..runtime.records import validate_group_name
from .command_spec import CommandAudience, ContextKind, OutputMode, bind_command
from .output import OutputKind

_MACHINE_ASSERTION_OPTIONS = frozenset({"--expect-machine", "--machine"})
_ORDINARY_COMMANDS = frozenset(
    {
        "status",
        "task",
        "group",
        "machine",
        "agent",
        "notifications",
        "config",
        "admin",
        "submit",
        "resolve",
        "ps",
        "top",
        "run",
        "logs",
        "show",
        "why",
        "cancel",
        "retry",
        "wait",
        "gpus",
        "cpus",
        "notify",
    }
)
_PORCELAIN_COMMANDS_ORDER = (
    "ps",
    "top",
    "run",
    "logs",
    "show",
    "why",
    "cancel",
    "retry",
    "wait",
    "gpus",
    "cpus",
    "notify",
    "use",
)
_PLUMBING_COMMANDS_ORDER = (
    "resolve",
    "submit",
    "status",
    "task",
    "group",
    "machine",
    "agent",
    "notifications",
    "config",
    "admin",
    "init",
    "project",
)
_SETUP_HANDLERS = frozenset(
    {
        "init",
        "project_init",
        "project_register",
        "use",
        "admin_migrate_agent",
        "admin_migrate_log",
        "admin_migrate_schema6_attest",
    }
)


class _StoreMachineAssertion(argparse.Action):
    """Retain the canonical option argparse matched, including for abbreviations."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: str,
        option_string: str | None = None,
    ) -> None:
        setattr(namespace, self.dest, values)
        if option_string == "--expect-machine":
            namespace._expect_machine_explicit = True


class _SubmissionParseError(RuntimeError):
    """An argparse error that belongs to structured submission JSON output."""


class _JsonParseError(RuntimeError):
    """An argparse error that belongs to another finite JSON invocation."""


_PARSE_ERROR_TYPE: ContextVar[type[RuntimeError] | None] = ContextVar("qexp_parse_error_type", default=None)


class _QexpArgumentParser(argparse.ArgumentParser):
    """Route parse errors to the selected JSON command contract."""

    def error(self, message: str) -> None:
        error_type = _PARSE_ERROR_TYPE.get()
        if error_type is not None:
            raise error_type(message)
        super().error(message)

    def parse_args(
        self, args: list[str] | None = None, namespace: argparse.Namespace | None = None
    ) -> argparse.Namespace:
        raw = list(sys.argv[1:] if args is None else args)
        conflict = _common_option_conflict(raw)
        if conflict is not None:
            self.error(conflict)
        prefix, payload = _split_run_argv(raw)
        parse_argv = [*prefix, "--", *payload] if payload and payload[0] != "--" else raw
        parsed = super().parse_args(parse_argv, namespace)
        parsed.explicit_format = hasattr(parsed, "format") or parsed.json_flag
        if parsed.json_flag:
            parsed.format = "json"
        elif not hasattr(parsed, "format"):
            parsed.format = "human"
        setup_error = _setup_machine_assertion_error(parsed)
        if setup_error is not None:
            self.error(setup_error)
        takeover_error = _takeover_options_error(parsed)
        if takeover_error is not None:
            self.error(takeover_error)
        return _normalize_machine_assertion(parsed)


class _RootQexpArgumentParser(_QexpArgumentParser):
    """Root parser rendering Porcelain and Plumbing commands in distinct help sections."""

    def format_help(self) -> str:
        formatter = self._get_formatter()
        formatter.add_usage(self.usage, self._actions, self._mutually_exclusive_groups)
        formatter.add_text(self.description)
        regular_actions = [action for action in self._actions if not isinstance(action, argparse._SubParsersAction)]
        formatter.start_section("options")
        formatter.add_arguments(regular_actions)
        formatter.end_section()

        subparsers_action = next(
            (action for action in self._actions if isinstance(action, argparse._SubParsersAction)),
            None,
        )
        if subparsers_action is not None:
            choice_help = {item.dest: (item.help or "") for item in subparsers_action._choices_actions}
            for title, names in (
                ("Everyday Commands (Porcelain)", _PORCELAIN_COMMANDS_ORDER),
                ("Imperative, Debug & Ops Commands (Plumbing)", _PLUMBING_COMMANDS_ORDER),
            ):
                rows = [(name, choice_help[name]) for name in names if name in choice_help]
                if not rows:
                    continue
                formatter.start_section(title)
                sub_items = [
                    argparse._SubParsersAction._ChoicesPseudoAction(name, (), help_text) for name, help_text in rows
                ]
                formatter.add_arguments(sub_items)
                formatter.end_section()

        formatter.add_text(self.epilog)
        return formatter.format_help()


_COMMON_VALUE_OPTIONS = frozenset(
    {"--project", "-p", "--expect-machine", "--machine", "--runtime-root", "--machine-runtime-root", "--format"}
)
_COMMON_OPTIONS = _COMMON_VALUE_OPTIONS | frozenset({"--json"})
_RUN_VALUE_OPTIONS = _COMMON_VALUE_OPTIONS | frozenset(
    {
        "-f",
        "--file",
        "--task-id",
        "-n",
        "--name",
        "--group",
        "--gpus",
        "--cpus",
        "--cwd",
        "--home-machine",
        "--sharing",
        "--offer-after-seconds",
        "--idempotency-key",
        "--after",
    }
)
_RUN_BOOL_FLAGS = frozenset(
    {
        "--json",
        "--cpu",
        "--no-activate",
        "--dry-run",
        "-q",
        "--quiet",
        "--tmux",
        "--no-tmux",
        "--live-progress",
        "--no-live-progress",
        "--no-input",
        "-h",
        "--help",
    }
)


def _normalized_common_value(name: str, value: str) -> str:
    if name in {"--project", "-p"}:
        return str(context_commands.normalize_project_path(value))
    if name in {"--runtime-root", "--machine-runtime-root"}:
        return str(Path(value).expanduser().resolve())
    return value


def _root_command_index(argv: list[str], start: int = 0) -> int:
    """Locate the next command token after common options at a command level."""
    index = start
    while index < len(argv):
        option, equals, _ = argv[index].partition("=")
        if not option.startswith("-") or option == "--":
            break
        if option == "--json" and not equals:
            index += 1
            continue
        if option.startswith("-p") and option != "-p":
            index += 1
            continue
        if option == "-p":
            index += 1 if equals else 2
            continue
        if not option.startswith("--"):
            break
        matches = [name for name in _COMMON_VALUE_OPTIONS if name.startswith(option)]
        if option not in _COMMON_VALUE_OPTIONS and len(matches) != 1:
            break
        index += 1 if equals else 2
    return index


def _split_run_argv(argv: list[str]) -> tuple[list[str], list[str]]:
    """Split `qexp ... run ...` at `--` or the first positional executable token."""
    index = _root_command_index(argv)
    if argv[index : index + 1] != ["run"]:
        return argv, []
    cur = index + 1
    while cur < len(argv):
        tok = argv[cur]
        if tok == "--":
            return argv[:cur], argv[cur:]
        if not tok.startswith("-") or tok == "-":
            return argv[:cur], argv[cur:]
        head, eq, _ = tok.partition("=")
        if head in _RUN_BOOL_FLAGS:
            cur += 1
            continue
        if head in _RUN_VALUE_OPTIONS:
            cur += 1 if eq else 2
            continue
        cur += 1
    return argv, []


def _cli_arguments(argv: list[str]) -> list[str]:
    """Exclude the submitted application's argv from qexp option handling."""
    index = _root_command_index(argv)
    if argv[index : index + 1] == ["submit"] and "--" in argv[index + 1 :]:
        return argv[: argv.index("--", index + 1)]
    if argv[index : index + 1] == ["run"]:
        prefix, _ = _split_run_argv(argv)
        return prefix
    return argv


def _common_option_conflict(argv: list[str]) -> str | None:
    """Reject conflicting duplicate common options before argparse dispatches."""
    values: dict[str, str] = {}
    argv = _cli_arguments(argv)
    stop = len(argv)
    resource = _root_command_index(argv)
    takeover_action = stop
    if argv[resource : resource + 1] == ["project"]:
        action = _root_command_index(argv, resource + 1)
        if argv[action : action + 1] == ["takeover"]:
            takeover_action = action
    index = 0
    while index < stop:
        token = argv[index]
        name = token.split("=", 1)[0]
        if name.startswith("-p") and name != "-p":
            name, token = "-p", "-p=" + token[2:]
        if name.startswith("--") and len(name) > 2 and "--expect-machine".startswith(name):
            name = "--expect-machine"
        if name == "--json":
            previous = values.get("--format")
            if previous is not None and previous != "json":
                return f"conflicting values for --format: {previous!r} and 'json'."
            values["--format"] = "json"
            index += 1
            continue
        if name not in _COMMON_VALUE_OPTIONS:
            index += 1
            continue
        is_takeover_target = index > takeover_action and name == "--machine"
        if "=" in token:
            value = token.split("=", 1)[1]
        elif index + 1 < stop:
            value = argv[index + 1]
            index += 1
        else:
            index += 1
            continue
        normalized = _normalized_common_value(name, value)
        conflict_name = (
            "--project"
            if name in {"-p", "--project"}
            else "--expect-machine"
            if name in _MACHINE_ASSERTION_OPTIONS
            else name
        )
        if is_takeover_target:
            conflict_name = "project takeover --machine"
        previous = values.get(conflict_name)
        if previous is not None and previous != normalized:
            return f"conflicting values for {conflict_name}: {previous!r} and {value!r}."
        values[conflict_name] = normalized
        index += 1
    return None


def _setup_machine_assertion_error(args: argparse.Namespace) -> str | None:
    """Reject the ordinary assertion spelling on setup-only commands."""
    if not args._expect_machine_explicit:
        return None
    command_spec = getattr(args, "command_spec", None)
    handler = getattr(command_spec, "handler", None)
    if handler not in _SETUP_HANDLERS and not str(handler).startswith("admin_migrate_"):
        return None
    if handler == "init":
        return "qexp init accepts --machine NAME as setup naming; identity assertions are not valid here."
    if handler == "project_register":
        return (
            "qexp project register accepts --machine NAME as the registration name; identity assertions are not "
            "valid here."
        )
    if handler == "project_init":
        return "qexp project init does not accept a machine identity option."
    if handler.startswith("admin_migrate_"):
        return "qexp legacy migration accepts --machine NAME for migration identity; assertions are not valid here."
    return "qexp use does not accept a machine identity assertion."


def _takeover_options_error(args: argparse.Namespace) -> str | None:
    command_spec = getattr(args, "command_spec", None)
    if getattr(command_spec, "handler", None) != "project_takeover":
        return None
    if not args.plan:
        if args.tasks_after is not None or args.recovery_cursor is not None:
            return "--tasks-after and --recovery-cursor require --plan."
        if args.apply is None and args.add_primary_worker is not None:
            return "--add-primary-worker requires --plan or --apply."
    return None


def _normalize_machine_assertion(args: argparse.Namespace) -> argparse.Namespace:
    """Expose one assertion destination while retaining legacy handler fields."""
    if getattr(args, "command", None) not in _ORDINARY_COMMANDS:
        return args
    assertion = getattr(args, "expect_machine", None)
    if assertion is None:
        assertion = getattr(args, "machine", None)
    if assertion is not None:
        args.expect_machine = assertion
        # A few existing local handlers still consume the legacy destination.
        # Keep it synchronized while entrypoint validation uses expect_machine.
        args.machine = assertion
    return args


def _wait_arguments(argv: list[str]) -> list[str] | None:
    resource = _root_command_index(argv)
    if argv[resource : resource + 1] != ["task"]:
        return None
    action = _root_command_index(argv, resource + 1)
    if argv[action : action + 1] == ["wait"]:
        return argv[action + 1 :]
    return None


def _submission_raw_prefix(argv: list[str]) -> list[str]:
    """Return submit options before the literal command separator."""
    index = _root_command_index(argv)
    if argv[index : index + 1] != ["submit"]:
        return []
    return _cli_arguments(argv)[index + 1 :]


def _is_json_argv(argv: list[str]) -> bool:
    """Return whether a pre-payload option requests JSON diagnostics."""
    argv = _cli_arguments(argv)
    return any(
        item in {"--format=json", "--json"}
        or (item == "--format" and index + 1 < len(argv) and argv[index + 1] == "json")
        for index, item in enumerate(argv)
    )


@contextmanager
def parse_error_mode(argv: list[str]) -> Iterator[None]:
    """Share one invocation's diagnostic contract with its child parsers."""
    error_type = None
    if _is_json_argv(argv):
        index = _root_command_index(argv)
        error_type = _SubmissionParseError if argv[index : index + 1] == ["submit"] else _JsonParseError
    token = _PARSE_ERROR_TYPE.set(error_type)
    try:
        yield
    finally:
        _PARSE_ERROR_TYPE.reset(token)


def _add_output_format(parser: argparse.ArgumentParser) -> None:
    """Add leaf format options without overwriting a root-level value."""
    if "--format" not in parser._option_string_actions:
        parser.add_argument(
            "--format",
            choices=("human", "json"),
            default=argparse.SUPPRESS,
            help="Output format (human or json).",
        )
    if "--json" not in parser._option_string_actions:
        parser.add_argument(
            "--json",
            dest="json_flag",
            action="store_true",
            default=argparse.SUPPRESS,
            help="Emit finite JSON output (equivalent to --format json).",
        )


def _add_common_options(parser: argparse.ArgumentParser, *, include_format: bool = True) -> None:
    """Allow common context options at every ordinary command level."""
    if "--project" not in parser._option_string_actions and "-p" not in parser._option_string_actions:
        parser.add_argument(
            "-p",
            "--project",
            default=argparse.SUPPRESS,
            help="Project directory or its .qexp control directory.",
        )
    for option, kwargs in (
        ("--runtime-root", {"help": "Override the project-local runtime root."}),
        ("--machine-runtime-root", {"help": "Override the machine-global runtime root."}),
    ):
        if option not in parser._option_string_actions:
            parser.add_argument(option, default=argparse.SUPPRESS, **kwargs)
    command_spec = parser.get_default("command_spec")
    handler = getattr(command_spec, "handler", None)
    is_setup_handler = handler in _SETUP_HANDLERS or str(handler).startswith("admin_migrate_")
    if is_setup_handler and "--machine" not in parser._option_string_actions:
        parser.add_argument(
            "--machine",
            default=argparse.SUPPRESS,
            help="Machine name used by this setup, context, or migration command.",
        )
    if "--expect-machine" not in parser._option_string_actions and "--machine" not in parser._option_string_actions:
        parser.add_argument(
            "--expect-machine",
            "--machine",
            dest="expect_machine",
            action=_StoreMachineAssertion,
            metavar="NAME",
            default=argparse.SUPPRESS,
            help="Assert the selected local machine identity (--machine is a compatibility alias).",
        )
    # Foreground debugging intentionally has no finite structured result.
    # Keep the option absent even when this recursive helper visits the leaf.
    path = parser.prog.rsplit(" ", 2)[-2:]
    is_nonfinite_leaf = path in (["agent", "run"], ["task", "logs"], ["qexp", "top"], ["qexp", "logs"])
    if include_format and not is_nonfinite_leaf:
        _add_output_format(parser)
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for child in action.choices.values():
                _add_common_options(child, include_format=include_format)


def _idle_job_gpu_ids(value: str) -> tuple[int, ...]:
    """Parse the signed GPU selectors accepted by the Idle Job configuration."""
    if (
        not isinstance(value, str)
        or not value
        or any(re.fullmatch(r"[+-]?\d+", item) is None for item in value.split(","))
    ):
        raise argparse.ArgumentTypeError("--gpu-ids must be a comma-separated list of signed integers.")
    try:
        return tuple(int(item, 10) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--gpu-ids must be a comma-separated list of signed integers.") from exc


def _group_name(value: str) -> str:
    try:
        validate_group_name(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return value


def _positive_int(value: str) -> int:
    try:
        parsed = int(value, 10)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("value must be a positive integer.") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be a positive integer.")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    """Build the canonical qexp resource/action command tree."""
    parser = _RootQexpArgumentParser(
        prog="qexp",
        description=(
            "qexp schema-6 experiment queue. Task placement uses --home-machine NAME and does not remotely start "
            "an agent. Ordinary commands use --expect-machine NAME as an identity assertion; --machine is a "
            "compatibility alias."
        ),
        epilog=(
            "Machine setup: qexp init --machine NAME creates or replaces the local identity. Create shared truth "
            "with qexp project init PATH, then enroll it with qexp project register PATH --machine NAME. "
            "qexp use only saves local CLI fallback context."
        ),
    )
    parser.set_defaults(_expect_machine_explicit=False)
    parser.add_argument("-p", "--project", help="Project directory or its .qexp control directory.")
    parser.add_argument(
        "--expect-machine",
        action=_StoreMachineAssertion,
        metavar="NAME",
        help="Identity assertion for ordinary commands; checks the selected local machine.",
    )
    parser.add_argument(
        "--machine",
        metavar="NAME",
        help="Compatibility alias for --expect-machine on ordinary commands; setup commands use it for naming.",
    )
    parser.add_argument("--runtime-root", help="Override the project-local runtime root.")
    parser.add_argument("--machine-runtime-root", help="Override the machine-global runtime root.")
    parser.add_argument(
        "--format", choices=("human", "json"), default=argparse.SUPPRESS, help="Output format (human or json)."
    )
    parser.add_argument(
        "--json",
        dest="json_flag",
        action="store_true",
        default=False,
        help="Emit finite JSON output (equivalent to --format json).",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    init = commands.add_parser(
        "init",
        help="Initialize or replace the machine runtime.",
        description=(
            "Initialize the local machine identity and global agent policy. Use --machine NAME as the setup name; "
            "identity assertions apply only to ordinary commands. Project creation and enrollment are separate; "
            "use qexp project register PATH after creating shared truth."
        ),
    )
    init.add_argument(
        "--machine",
        dest="init_machine",
        metavar="NAME",
        help="Local machine identity to create or replace during setup.",
    )
    init.add_argument(
        "--agent-mode",
        choices=("on_demand", "daemon"),
        help="Default lifecycle mode for the local machine agent.",
    )
    init.add_argument(
        "--detach-old-runtime",
        action="store_true",
        help="Detach an existing registered runtime identity when replacing.",
    )
    init.add_argument("-y", "--yes", action="store_true", help="Confirm non-interactive initialization or replacement.")
    _add_output_format(init)
    bind_command(
        init,
        handler="init",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.MACHINE_INIT,
    )

    project = commands.add_parser(
        "project",
        help="Create shared Projects and manage local enrollment.",
        description="Project setup owns shared truth and machine enrollment.",
    )
    project_sub = project.add_subparsers(dest="project_action", required=True)
    project_init = project_sub.add_parser("init", help="Create shared Project truth without enrollment.")
    project_init.add_argument("path", nargs="?", help="Project directory path (defaults to current directory).")
    _add_output_format(project_init)
    bind_command(
        project_init,
        handler="project_init",
        context=ContextKind.SETUP,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.PROJECT_OPERATION,
    )
    project_register = project_sub.add_parser(
        "register",
        help="Enroll explicit Projects or saved inventory entries using a registration name.",
        description=(
            "Enroll explicit Projects or saved inventory entries. The --machine NAME option selects the local "
            "Project registration name; it is a setup name, not an identity assertion."
        ),
    )
    project_register.add_argument("paths", nargs="*", help="Project directories or .qexp roots to register.")
    project_register.add_argument(
        "--from-pool",
        action="store_true",
        help="Register Projects listed in the local saved inventory pool.",
    )
    project_register.add_argument(
        "--machine",
        dest="project_machine",
        metavar="NAME",
        help="Local Project registration name selected during setup.",
    )
    project_register.add_argument(
        "--name-source",
        choices=("default", "explicit"),
        help="Record whether the registration name was explicit or defaulted.",
    )
    project_register.add_argument(
        "--adopt-existing",
        action="store_true",
        help="Explicitly replace a prior ineligible Project registration for one named machine.",
    )
    project_register.add_argument(
        "--replace-current",
        action="store_true",
        help="Replace the current local Project registration name after its workload drains.",
    )
    project_register.add_argument(
        "--cancel-replacement",
        action="store_true",
        help="Cancel a pending Project registration-name replacement.",
    )
    _add_output_format(project_register)
    bind_command(
        project_register,
        handler="project_register",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.PROJECT_REGISTER,
    )
    project_takeover = project_sub.add_parser(
        "takeover",
        help="Plan or manage takeover of an existing Project machine name.",
        description="Plan, apply, cancel, or inspect a takeover of one explicit Project machine name.",
    )
    project_takeover.add_argument("path", metavar="PATH", help="Project directory or .qexp root.")
    project_takeover.add_argument(
        "--machine",
        dest="project_machine",
        required=True,
        metavar="NAME",
        help="Existing Project registration name to take over.",
    )
    project_takeover.add_argument(
        "--expect-machine",
        action=_StoreMachineAssertion,
        metavar="NAME",
        default=argparse.SUPPRESS,
        help="Assert the local MachineRuntime name independently of the takeover target.",
    )
    takeover_actions = project_takeover.add_mutually_exclusive_group(required=True)
    takeover_actions.add_argument("--plan", action="store_true", help="Show a read-only preview.")
    takeover_actions.add_argument("--apply", metavar="PLAN_ID", help="Confirm and accept a previewed takeover.")
    takeover_actions.add_argument("--cancel", metavar="PLAN_ID", help="Request cancellation before shared commit.")
    takeover_actions.add_argument("--operation-status", metavar="PLAN_ID", help="Inspect an accepted takeover.")
    project_takeover.add_argument(
        "--add-primary-worker",
        action="append",
        metavar="GROUP",
        help="Include a primary worker addition for the target machine in this Group. Repeat for each Group.",
    )
    project_takeover.add_argument("--recovery-cursor", help="Continue paging local recovery records.")
    project_takeover.add_argument("--tasks-after", metavar="TASK_ID", help="Show affected Tasks after this ID.")
    _add_output_format(project_takeover)
    bind_command(
        project_takeover,
        handler="project_takeover",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.PROJECT_TAKEOVER,
    )
    project_recover = project_sub.add_parser(
        "recover",
        help="Recover a retired Project registration on its original MachineRuntime.",
        description=(
            "Preview a retired local Project binding on the affected machine. Use the preview's operation ID and "
            "expected binding token to authorize a disabled replacement. Resume with the operation ID. When the "
            "offline precheck passes, separately confirm the exact replacement generation to enable scheduling."
        ),
    )
    project_recover.add_argument("selector", help="Registered Project ID or path.")
    project_recover.add_argument(
        "--machine-runtime-root", metavar="ROOT", default=argparse.SUPPRESS, help="Select the original MachineRuntime."
    )
    project_recover.add_argument("--operation-id", metavar="ID", help="Resume or act on this recovery operation.")
    project_recover.add_argument("--expected", metavar="TOKEN", help="Expected binding token from the preview.")
    recovery_action = project_recover.add_mutually_exclusive_group()
    recovery_action.add_argument(
        "--authorize-rebind", action="store_true", help="Authorize rebind using --operation-id and --expected."
    )
    recovery_action.add_argument(
        "--confirm-generation", metavar="GENERATION", help="Enable this prechecked generation using --operation-id."
    )
    _add_output_format(project_recover)
    bind_command(
        project_recover,
        handler="project_recover",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.PROJECT_OPERATION,
    )
    project_list = project_sub.add_parser("list", help="List local Project registrations.")
    _add_output_format(project_list)
    bind_command(
        project_list,
        handler="project_list",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.PROJECT_LIST,
    )
    for project_action in ("enable", "disable", "remove"):
        selector = project_sub.add_parser(project_action, help=f"{project_action.capitalize()} a Project registration.")
        selector.add_argument("selector", help="Registered Project ID or path.")
        _add_output_format(selector)
        bind_command(
            selector,
            handler=f"project_{project_action}",
            context=ContextKind.MACHINE,
            modes=OutputMode.FINITE,
            output_kinds=OutputKind.PROJECT_OPERATION,
        )
    project_binding = project_sub.add_parser(
        "binding",
        help="Inspect local registry, local inventory, and shared registration convergence.",
    )
    project_binding.add_argument(
        "selector",
        nargs="?",
        default=None,
        help="Optional Project ID or path (defaults to --project or discovered Project).",
    )
    project_binding.add_argument(
        "-p",
        "--project",
        dest="project",
        default=argparse.SUPPRESS,
        help="Project directory or its .qexp control directory.",
    )
    _add_output_format(project_binding)
    bind_command(
        project_binding,
        handler="project_binding",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.PROJECT_BINDING,
    )

    resolve_parser = commands.add_parser(
        "resolve",
        help="Resolve active MachineRuntime, Project, and optional target selector.",
    )
    resolve_parser.add_argument(
        "target",
        nargs="?",
        default=None,
        help="Optional Task ID, prefix, or exact Task name to resolve.",
    )
    _add_output_format(resolve_parser)
    bind_command(
        resolve_parser,
        handler="resolve",
        context=ContextKind.NONE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.RESOLVE,
    )

    ps_parser = commands.add_parser("ps", help="Show a one-screen summary of GPUs, CPUs, and active Tasks.")
    ps_parser.add_argument(
        "-a", "--all", action="store_true", help="Summarize all registered Projects on this machine."
    )
    ps_parser.add_argument("-w", "--watch", action="store_true", help="Continuously refresh the terminal overview.")
    ps_parser.add_argument(
        "--details", action="store_true", help="Include full Task IDs and Plumbing follow-up commands."
    )
    ps_parser.add_argument(
        "--limit", type=_positive_int, default=None, help="Projects per page when --all is set (1-16)."
    )
    ps_parser.add_argument("--cursor", default=None, help="Opaque continuation cursor for --all Project paging.")
    ps_parser.add_argument("--interval", default=None, help="Refresh interval in seconds when --watch is set.")
    ps_parser.add_argument("--no-input", action="store_true", help="Disable interactive TTY bootstrap prompts.")
    _add_output_format(ps_parser)
    bind_command(
        ps_parser,
        handler="porcelain_ps",
        context=ContextKind.PROJECT_READ,
        modes={OutputMode.FINITE, OutputMode.CONTINUOUS},
        output_kinds=OutputKind.SUMMARY,
    )

    top_parser = commands.add_parser("top", help="Live-refresh the machine and Project overview.")
    top_parser.add_argument("-a", "--all", action="store_true", help="Watch all registered Projects on this machine.")
    top_parser.add_argument("--interval", default=None, help="Refresh interval in seconds.")
    top_parser.add_argument("--no-input", action="store_true", help="Disable interactive TTY bootstrap prompts.")
    bind_command(
        top_parser,
        handler="porcelain_top",
        context=ContextKind.PROJECT_READ,
        modes=OutputMode.CONTINUOUS,
        output_kinds=(),
    )

    run_parser = commands.add_parser("run", help="Submit a command or manifest with inferred defaults.")
    run_parser.add_argument(
        "-p", "--project", dest="project", default=argparse.SUPPRESS, help="Project directory or .qexp root."
    )
    run_parser.add_argument("-f", "--file", dest="manifest_file", help="YAML/JSON batch submission manifest path.")
    run_parser.add_argument("--task-id", help="Explicit Task identifier (single command mode only).")
    run_parser.add_argument("-n", "--name", help="Human-readable Task name (derived from CMD if omitted).")
    run_parser.add_argument("--group", help="Group name to attach the submitted Task(s) to.")
    run_parser.add_argument("--gpus", type=int, default=None, help="Number of GPUs requested per Task.")
    run_parser.add_argument("--cpus", type=int, default=None, help="Number of CPU slots requested.")
    run_parser.add_argument("--cpu", action="store_true", help="Run on the CPU lane with 1 CPU slot and 0 GPUs.")
    run_parser.add_argument(
        "--after",
        action="append",
        default=None,
        metavar="TARGET",
        help="Upstream dependency (@last, full Task ID, or unique prefix; repeatable).",
    )
    run_parser.add_argument("--cwd", help="Working directory for the submitted Task(s).")
    run_parser.add_argument("--home-machine", default=None, help="Target home machine name for scheduling.")
    run_parser.add_argument(
        "--sharing",
        choices=("private", "spillover"),
        default=None,
        help="Placement sharing mode (private or spillover).",
    )
    run_parser.add_argument(
        "--offer-after-seconds", type=int, default=None, help="Delay before offering spillover work."
    )
    run_parser.add_argument("--idempotency-key", help="Client key to deduplicate retried submissions.")
    run_parser.add_argument("--no-activate", action="store_true", help="Submit without activating the local agent.")
    run_parser.add_argument("--dry-run", action="store_true", help="Validate and preview submission without writing.")
    run_parser.add_argument("-q", "--quiet", action="store_true", help="Print only committed Task ID(s) to stdout.")
    run_parser.add_argument("--no-input", action="store_true", help="Disable interactive TTY bootstrap prompts.")
    run_tmux = run_parser.add_mutually_exclusive_group()
    run_tmux.add_argument("--tmux", dest="tmux_override", action="store_true", help="Run in a read-only tmux pane.")
    run_tmux.add_argument(
        "--no-tmux", dest="tmux_override", action="store_false", help="Disable tmux observer wrapping."
    )
    run_parser.set_defaults(tmux_override=None)
    run_prog = run_parser.add_mutually_exclusive_group()
    run_prog.add_argument(
        "--live-progress", dest="live_progress_override", action="store_true", help="Enable live progress."
    )
    run_prog.add_argument(
        "--no-live-progress", dest="live_progress_override", action="store_false", help="Disable live progress."
    )
    run_parser.set_defaults(live_progress_override=None)
    run_parser.add_argument("argv", nargs=argparse.REMAINDER, help="Command to execute (with or without --).")
    _add_output_format(run_parser)
    bind_command(
        run_parser,
        handler="porcelain_run",
        context=ContextKind.PROJECT_WRITE,
        modes={OutputMode.FINITE, OutputMode.RAW},
        output_kinds=OutputKind.SUBMISSION,
    )

    logs_parser = commands.add_parser("logs", help="View or stream logs for @last or a target Task.")
    logs_parser.add_argument(
        "target", nargs="?", default=None, help="Task selector (@last, ID, prefix, or name; defaults to @last)."
    )
    logs_parser.add_argument("-f", "--follow", action="store_true", help="Stream live log output as it grows.")
    logs_parser.add_argument("-n", "--tail", default=None, help="Number of trailing lines to display.")
    logs_parser.add_argument("--attempt", type=_positive_int, default=None, help="Specific Attempt number (1-based).")
    logs_parser.add_argument("--interval", default=None, help="Polling interval in seconds when --follow is set.")
    logs_parser.add_argument("--no-input", action="store_true", help="Fail deterministically instead of prompting.")
    bind_command(
        logs_parser,
        handler="porcelain_logs",
        context=ContextKind.PROJECT_READ,
        modes={OutputMode.RAW, OutputMode.CONTINUOUS},
        output_kinds=(),
    )

    show_parser = commands.add_parser("show", help="Inspect one Task summary (--details for full evidence).")
    show_parser.add_argument(
        "target", nargs="?", default=None, help="Task selector (@last, ID, prefix, or name; defaults to @last)."
    )
    show_parser.add_argument(
        "--details", action="store_true", help="Show full Plumbing/control-plane evidence and commands."
    )
    show_parser.add_argument("-w", "--watch", action="store_true", help="Continuously watch this Task in the terminal.")
    show_parser.add_argument("--interval", default=None, help="Polling interval in seconds when --watch is set.")
    show_parser.add_argument("--no-input", action="store_true", help="Fail deterministically instead of prompting.")
    _add_output_format(show_parser)
    bind_command(
        show_parser,
        handler="porcelain_show",
        context=ContextKind.PROJECT_READ,
        modes={OutputMode.FINITE, OutputMode.CONTINUOUS},
        output_kinds={OutputKind.TASK_SHOW, OutputKind.TASK_WATCH},
    )

    why_parser = commands.add_parser("why", help="Diagnose why a Task is waiting, blocked, or failed.")
    why_parser.add_argument(
        "target", nargs="?", default=None, help="Task selector (@last, ID, prefix, or name; defaults to @last)."
    )
    why_parser.add_argument(
        "--details", action="store_true", help="Include full IDs, fencing/ready diagnostics, and Plumbing commands."
    )
    why_parser.add_argument("--no-input", action="store_true", help="Fail deterministically instead of prompting.")
    _add_output_format(why_parser)
    bind_command(
        why_parser,
        handler="porcelain_why",
        context=ContextKind.PROJECT_READ,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.TASK_WHY,
    )

    cancel_parser = commands.add_parser("cancel", help="Cancel one or more Tasks safely with snapshot guards.")
    cancel_parser.add_argument("targets", nargs="*", help="Task IDs, unique prefixes, @last, @running, or @queued.")
    cancel_parser.add_argument("--queued", action="store_true", help="Select all queued Tasks in this Project.")
    cancel_parser.add_argument("--all", action="store_true", help="Select all queued, running, and blocked Tasks.")
    cancel_parser.add_argument("-y", "--yes", action="store_true", help="Confirm cancellation non-interactively.")
    cancel_parser.add_argument("--no-input", action="store_true", help="Disable interactive confirmation prompts.")
    _add_output_format(cancel_parser)
    bind_command(
        cancel_parser,
        handler="porcelain_cancel",
        context=ContextKind.PROJECT_WRITE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.BATCH_MUTATION,
    )

    retry_parser = commands.add_parser("retry", help="Retry failed Tasks with or without a Group.")
    retry_parser.add_argument("targets", nargs="*", help="Task IDs, unique prefixes, @last, or @failed.")
    retry_parser.add_argument("--failed", action="store_true", help="Retry all failed Tasks in this Project.")
    retry_parser.add_argument("-y", "--yes", action="store_true", help="Confirm retry non-interactively.")
    retry_parser.add_argument("--no-input", action="store_true", help="Disable interactive confirmation prompts.")
    _add_output_format(retry_parser)
    bind_command(
        retry_parser,
        handler="porcelain_retry",
        context=ContextKind.PROJECT_WRITE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.BATCH_MUTATION,
    )

    wait_parser = commands.add_parser("wait", help="Wait for one or more Tasks or a Group snapshot to finish.")
    wait_parser.add_argument(
        "targets", nargs="*", help="Task targets (@last, @running, @queued, IDs, prefixes, or names)."
    )
    wait_parser.add_argument("--group", default=None, help="Wait for a Group snapshot captured at start.")
    wait_parser.add_argument("--timeout", default=None, help="Maximum wait duration (e.g. 30s, 5m, 1h).")
    wait_parser.add_argument("--interval", default=None, help="Polling interval in seconds.")
    wait_parser.add_argument("--no-input", action="store_true", help="Disable interactive disambiguation prompts.")
    _add_output_format(wait_parser)
    bind_command(
        wait_parser,
        handler="porcelain_wait",
        context=ContextKind.PROJECT_READ,
        modes=OutputMode.FINITE,
        output_kinds={OutputKind.TASK_WAIT, OutputKind.MULTI_WAIT},
    )

    gpus_parser = commands.add_parser("gpus", help="View or set visible GPUs on this machine.")
    gpus_parser.add_argument("spec", nargs="?", default=None, help="GPU list (e.g. 0,1), 'all', or 'none'.")
    gpus_parser.add_argument("--no-input", action="store_true", help="Disable interactive TTY bootstrap prompts.")
    _add_output_format(gpus_parser)
    bind_command(
        gpus_parser,
        handler="porcelain_gpus",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.GPU_POLICY,
    )

    cpus_parser = commands.add_parser("cpus", help="View or set CPU slot capacity on this machine.")
    cpus_parser.add_argument(
        "capacity", nargs="?", default=None, help="Non-negative integer CPU slot capacity (including 0)."
    )
    cpus_parser.add_argument("--no-input", action="store_true", help="Disable interactive TTY bootstrap prompts.")
    _add_output_format(cpus_parser)
    bind_command(
        cpus_parser,
        handler="porcelain_cpus",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.CPU_LANE,
    )

    notify_parser = commands.add_parser(
        "notify", help="Configure Feishu notifications (global default or Project scope)."
    )
    notify_sub = notify_parser.add_subparsers(dest="notify_action", required=True)
    for action_name, action_help in (
        ("setup", "Configure and enable notifications."),
        ("show", "Show current notification settings."),
        ("test", "Send a test notification."),
        ("enable", "Enable notifications."),
        ("disable", "Disable notifications."),
    ):
        sub_p = notify_sub.add_parser(action_name, help=action_help)
        sub_p.add_argument(
            "--scope",
            choices=("global", "project"),
            default=None,
            help="Notification scope (defaults to global unless -p/--project is passed).",
        )
        sub_p.add_argument("--no-input", action="store_true", help="Disable interactive prompts.")
        if action_name == "setup":
            wh_group = sub_p.add_mutually_exclusive_group()
            wh_group.add_argument("--webhook", type=str, metavar="URL", help="Notification webhook URL.")
            wh_group.add_argument("--webhook-stdin", action="store_true", help="Read webhook URL from stdin.")
            wh_group.add_argument("--webhook-env", metavar="NAME", help="Environment variable supplying webhook URL.")
            sign_group = sub_p.add_mutually_exclusive_group()
            sign_group.add_argument(
                "--secret-env", metavar="NAME", help="Environment variable supplying signing secret."
            )
            sign_group.add_argument("--unsigned", action="store_true", help="Store webhook without a signing secret.")
        _add_output_format(sub_p)
        bind_command(
            sub_p,
            handler=f"porcelain_notify_{action_name}",
            context=ContextKind.SECTION,
            modes=OutputMode.FINITE,
            output_kinds=OutputKind.CONFIG,
        )

    use = commands.add_parser(
        "use",
        help="Save or inspect fallback Project context without initialization.",
        description=(
            "Pass PATH or --project PATH to save a fallback locator, or --show/--clear to inspect or clear it. "
            "Running bare `qexp use` shows the saved fallback Project. This command does not initialize a shared root "
            "or register the project with the local machine agent."
        ),
    )
    use.add_argument(
        "use_path", nargs="?", metavar="PATH", help="Project directory or .qexp control directory to save."
    )
    use.add_argument(
        "-p", "--project", dest="use_project", help="Project directory or .qexp control directory to save."
    )
    use.add_argument("--show", action="store_true", help="Show the saved fallback Project.")
    use.add_argument("--clear", action="store_true", help="Clear the saved fallback Project.")
    _add_output_format(use)
    bind_command(
        use,
        handler="use",
        context=ContextKind.NONE,
        modes={OutputMode.FINITE, OutputMode.RAW},
        output_kinds=OutputKind.CONTEXT,
    )

    submit = commands.add_parser(
        "submit",
        help="Submit one Task using the verified local identity.",
        description=(
            "Submit one command or a manifest using the verified local identity. "
            "qexp does not remotely start the target agent."
        ),
    )
    _add_output_format(submit)
    submit.add_argument(
        "-p",
        "--project",
        dest="project",
        default=argparse.SUPPRESS,
        help="Project directory or its .qexp control directory.",
    )
    submit.add_argument("-f", "--file", dest="manifest_file", help="YAML/JSON batch submission manifest path.")
    submit.add_argument("--task-id", help="Explicit Task identifier (single command submission only).")
    submit.add_argument("--name", help="Human-readable Task name.")
    submit.add_argument("--group", help="Group name to attach the submitted Task(s) to.")
    submit.add_argument("--gpus", type=int, default=None, help="Number of GPUs requested per Task.")
    submit.add_argument("--cpus", type=int, default=None, help="Number of CPU slots requested (requires --gpus 0).")
    submit.add_argument("--cwd", help="Working directory for the submitted Task(s).")
    submit.add_argument("--home-machine", default=None, help="Target home machine name for scheduling.")
    submit.add_argument(
        "--sharing",
        choices=["private", "spillover"],
        default=None,
        help="Placement sharing mode (private or spillover).",
    )
    submit.add_argument(
        "--offer-after-seconds",
        type=int,
        default=None,
        help="Delay in seconds before offering queued spillover work.",
    )
    submit.add_argument("--idempotency-key", help="Client key to deduplicate retried submissions.")
    submit.add_argument(
        "--depends-on",
        action="append",
        default=None,
        help="Upstream Task ID dependency (repeatable).",
    )
    submit.add_argument("--no-activate", action="store_true", help="Submit without activating the local agent.")
    submit.add_argument("--dry-run", action="store_true", help="Validate and preview submission without writing.")
    submit.add_argument("-q", "--quiet", action="store_true", help="Print only committed Task ID(s) to stdout.")
    tmux_values = submit.add_mutually_exclusive_group()
    tmux_values.add_argument(
        "--tmux",
        dest="tmux_override",
        action="store_true",
        help="Run this Task inside a read-only tmux observer pane.",
    )
    tmux_values.add_argument(
        "--no-tmux",
        dest="tmux_override",
        action="store_false",
        help="Disable tmux observer wrapping for this Task.",
    )
    submit.set_defaults(tmux_override=None)
    live_progress_values = submit.add_mutually_exclusive_group()
    live_progress_values.add_argument(
        "--live-progress",
        dest="live_progress_override",
        action="store_true",
        help="Enable live progress reporting for this submission.",
    )
    live_progress_values.add_argument(
        "--no-live-progress",
        dest="live_progress_override",
        action="store_false",
        help="Disable live progress reporting for this submission.",
    )
    submit.set_defaults(live_progress_override=None)
    submit.add_argument("argv", nargs=argparse.REMAINDER, help="Command to execute (prefix with -- when needed).")
    bind_command(
        submit,
        handler="submit",
        context=ContextKind.PROJECT_WRITE,
        modes={OutputMode.FINITE, OutputMode.RAW},
        output_kinds=OutputKind.SUBMISSION,
    )

    status = commands.add_parser("status", help="Show a bounded Project overview and next actions.")
    _add_output_format(status)
    bind_command(
        status,
        handler="status",
        context=ContextKind.PROJECT_READ,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.STATUS,
    )

    task = commands.add_parser("task", help="Inspect and operate on Tasks in the selected Project.")
    task_sub = task.add_subparsers(dest="task_action", required=True)
    cancel = task_sub.add_parser("cancel", help="Cancel one Task and preserve its lifecycle identity.")
    cancel.add_argument("task_id", help="Task identifier to cancel.")
    _add_output_format(cancel)
    bind_command(
        cancel,
        handler="task_cancel",
        context=ContextKind.PROJECT_WRITE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.TASK_CANCEL,
    )
    recover_prelaunch = task_sub.add_parser(
        "recover-prelaunch",
        help="Recover an exact expired pre-launch claim or finish its reservation cleanup.",
    )
    recover_prelaunch.add_argument("task_id", metavar="TASK", help="Task identifier with expired pre-launch claim.")
    recover_prelaunch.add_argument(
        "--expected-target",
        metavar="TOKEN",
        required=True,
        help="Copy the observed target from qexp status.",
    )
    _add_output_format(recover_prelaunch)
    bind_command(
        recover_prelaunch,
        handler="task_recover_prelaunch",
        context=ContextKind.PROJECT_WRITE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.TASK_RECOVER_PRELAUNCH,
    )
    retry = task_sub.add_parser(
        "retry",
        help="Queue the next Attempt, or explicitly abandon one active Attempt without stopping it.",
    )
    retry.add_argument("task_id", help="Task identifier to retry.")
    retry.add_argument(
        "--supersede-attempt",
        metavar="ATTEMPT_ID",
        help=(
            "Abandon qexp ownership without stopping a possibly live process; "
            "this can cause duplicate execution and external output writes."
        ),
    )
    retry.add_argument("--quiet", action="store_true", help="Print only the retained Task ID.")
    _add_output_format(retry)
    bind_command(
        retry,
        handler="task_retry",
        context=ContextKind.PROJECT_WRITE,
        modes={OutputMode.FINITE, OutputMode.RAW},
        output_kinds=OutputKind.TASK_RETRY,
    )
    share = task_sub.add_parser("share", help="Enable immediate or delayed Task sharing.")
    share.add_argument("task_id", help="Task identifier to share.")
    share.add_argument("--after", help="Delay before offering work (e.g. 10m, 30s, 2h).")
    share.add_argument(
        "--with",
        dest="helper_machines",
        action="append",
        help="Allowed helper machine name(s), comma-separated or repeated.",
    )
    _add_output_format(share)
    bind_command(
        share,
        handler="task_share",
        context=ContextKind.PROJECT_WRITE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.AVAILABILITY,
    )
    unshare = task_sub.add_parser("unshare", help="Return a queued Task to private home placement.")
    unshare.add_argument("task_id", help="Task identifier to keep private on its home machine.")
    _add_output_format(unshare)
    bind_command(
        unshare,
        handler="task_unshare",
        context=ContextKind.PROJECT_WRITE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.AVAILABILITY,
    )
    offer = task_sub.add_parser("offer", help="Offer eligible spillover work immediately.")
    offer.add_argument("task_id", help="Spillover Task identifier to offer now.")
    _add_output_format(offer)
    bind_command(
        offer,
        handler="task_offer",
        context=ContextKind.PROJECT_WRITE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.AVAILABILITY,
    )
    availability = task_sub.add_parser("availability", help="Atomically update Task spillover availability settings.")
    availability_sub = availability.add_subparsers(dest="availability_action", required=True)
    availability_set = availability_sub.add_parser(
        "set",
        help="Atomically mutate sharing mode, offer delay, and fallback machines.",
    )
    availability_set.add_argument("task_id", help="Task identifier to update.")
    availability_set.add_argument(
        "--sharing",
        choices=("private", "spillover"),
        default=None,
        help="Target sharing mode (private or spillover).",
    )
    availability_offer = availability_set.add_mutually_exclusive_group()
    availability_offer.add_argument(
        "--offer-after",
        default=None,
        help="Delay before offering spillover work (e.g. 10m, 30s, 2h, 1d).",
    )
    availability_offer.add_argument(
        "--offer-now",
        action="store_true",
        help="Offer eligible spillover work immediately.",
    )
    availability_fallback = availability_set.add_mutually_exclusive_group()
    availability_fallback.add_argument(
        "--fallback-machines",
        action="append",
        default=None,
        help="Allowed helper machine name(s), comma-separated or repeated.",
    )
    availability_fallback.add_argument(
        "--fallback-group",
        action="store_true",
        help="Allow any active worker in the Task's Group as a fallback machine.",
    )
    availability_set.add_argument(
        "--no-activate",
        action="store_true",
        help="Commit availability changes without activating the local agent.",
    )
    _add_output_format(availability_set)
    bind_command(
        availability_set,
        handler="task_availability_set",
        context=ContextKind.PROJECT_WRITE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.AVAILABILITY,
    )
    attempts = task_sub.add_parser("attempts", help="List bounded Attempt records for a Task.")
    attempts.add_argument("task_id", help="Task identifier to inspect.")
    attempts.add_argument(
        "--limit",
        type=_positive_int,
        default=20,
        help="Maximum Attempts per page (1..100, default: 20).",
    )
    attempts.add_argument(
        "--cursor",
        default=None,
        help="Opaque continuation cursor from a previous Attempt page.",
    )
    _add_output_format(attempts)
    bind_command(
        attempts,
        handler="task_attempts",
        context=ContextKind.PROJECT_READ,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.TASK_ATTEMPTS,
    )
    attempt = task_sub.add_parser("attempt", help="Inspect one numbered Task Attempt record.")
    attempt_sub = attempt.add_subparsers(dest="attempt_action", required=True)
    attempt_show = attempt_sub.add_parser(
        "show",
        help="Show one Task Attempt by integer Attempt number (O(1) lookup).",
    )
    attempt_show.add_argument("task_id", help="Task identifier.")
    attempt_show.add_argument(
        "attempt_number",
        metavar="NUMBER",
        type=_positive_int,
        help="Positive integer Attempt number.",
    )
    _add_output_format(attempt_show)
    bind_command(
        attempt_show,
        handler="task_attempt_show",
        context=ContextKind.PROJECT_READ,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.TASK_ATTEMPT_SHOW,
    )
    log_read = task_sub.add_parser("log-read", help="Read a bounded byte range from a Task Attempt log.")
    log_read.add_argument("task_id", help="Task identifier.")
    log_read.add_argument("--offset", type=int, default=0, help="Byte offset to start reading from (default: 0).")
    log_read.add_argument(
        "--bytes",
        dest="max_bytes",
        type=_positive_int,
        default=65536,
        help="Maximum bytes to read (default: 65536, max: 1048576).",
    )
    log_read.add_argument(
        "--attempt",
        dest="attempt_number",
        type=_positive_int,
        default=None,
        help="Optional Attempt number (defaults to current or latest Attempt).",
    )
    _add_output_format(log_read)
    bind_command(
        log_read,
        handler="task_log_read",
        context=ContextKind.PROJECT_READ,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.TASK_LOG_READ,
    )
    listing = task_sub.add_parser(
        "list",
        help="List Tasks with bounded filters and pagination.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Examples:\n"
            "  qexp task list --group GROUP --view progress\n"
            "  qexp task list --group GROUP --view placement\n"
            "  qexp task list --phase blocked --fields state,reason,dependency\n"
            "  qexp task list --group GROUP --view overall\n\n"
            "Views (human output only):\n"
            "  progress  daily progress, activity, report age, and location\n"
            "  placement requested resources and current allocation\n"
            "  overall   declared overall counters without activity fallback\n"
            "  default   existing dynamic Task table\n\n"
            "Fields are ordered by the comma-separated --fields value; task is automatically inserted first.\n\n"
            "Fields — identity/state:\n"
            "  task             stable Task identity (name and complete ID)\n"
            "  name             Task name\n"
            "  state            Task projection\n"
            "  dependency       dependency gate and IDs\n"
            "  reason           Task-truth reason\n"
            "Fields — placement:\n"
            "  requested-gpus   requested GPU count\n"
            "  group            Group name\n"
            "  home             home machine\n"
            "  queue            queue scope\n"
            "  claimed-machine  active claim machine\n"
            "  location         selected current Attempt allocation\n"
            "Fields — progress:\n"
            "  overall-progress declared overall counter\n"
            "  activity         current stage, counter, and message\n"
            "  report-age       age since agent acceptance\n\n"
            "Views and --fields are human-only and cannot be combined with --format=json. New submissions can "
            "opt into live progress with --live-progress; this does not retrofit an existing process."
        ),
    )
    listing.add_argument("--phase", help="Filter Tasks by current lifecycle phase.")
    listing.add_argument("--group", help="Filter Tasks by Group name.")
    listing.add_argument("--name", help="Exact, case-sensitive Task name filter.")
    listing.add_argument("--limit", type=int, default=None, help="Maximum Tasks to return in non-paginated mode.")
    listing.add_argument("--page-size", default=None, help="Tasks per page, from 1 through 1000 (default: 50).")
    listing.add_argument("--cursor", default=None, help="Opaque continuation cursor from a previous Task page.")
    listing.add_argument(
        "--view",
        choices=("default", "progress", "placement", "overall"),
        default=None,
        help="Human table preset (default, progress, placement, overall).",
    )
    listing.add_argument("--fields", default=None, help="Comma-separated human fields; task is inserted first.")
    _add_output_format(listing)
    bind_command(
        listing,
        handler="task_list",
        context=ContextKind.PROJECT_READ,
        modes=OutputMode.FINITE,
        output_kinds={OutputKind.TASK_LIST, OutputKind.TASK_PAGE},
    )
    show = task_sub.add_parser(
        "show",
        help="Show one Task and its bounded Attempt history.",
        description=(
            "Show one Task. --watch performs screen refreshes; it does not change progress reporting. "
            "--follow-retries continues onto a later retry."
        ),
    )
    show.add_argument("task_id", help="Task identifier to inspect.")
    show.add_argument("-w", "--watch", action="store_true", help="Continuously refresh this Task in the terminal.")
    show.add_argument("--details", action="store_true", help="Show all available current progress metrics.")
    show.add_argument("--interval-seconds", default=None, help="Polling interval in seconds when using --watch.")
    show.add_argument(
        "--follow-retries",
        action="store_true",
        help="Keep watching after termination to follow subsequent retries.",
    )
    show.add_argument("--observer-attempt-id", default=None, help=argparse.SUPPRESS)
    _add_output_format(show)
    bind_command(
        show,
        handler="task_show",
        context=ContextKind.PROJECT_READ,
        modes={OutputMode.FINITE, OutputMode.CONTINUOUS},
        output_kinds={OutputKind.TASK_SHOW, OutputKind.TASK_WATCH},
    )
    attach = task_sub.add_parser("attach", help="Join a Task observer pane read-only without affecting training.")
    attach.add_argument("task_id", help="Task identifier to attach to.")
    bind_command(
        attach,
        handler="task_attach",
        context=ContextKind.PROJECT_READ,
        modes=OutputMode.CONTINUOUS,
        output_kinds=(),
    )
    logs = task_sub.add_parser(
        "logs",
        help="Read Task logs or explicitly follow a live byte stream.",
        description=(
            "Read finite logs or follow each Attempt and file generation. --follow-retries continues onto a later "
            "retry."
        ),
    )
    logs.add_argument("task_id", help="Task identifier whose log to read.")
    logs.add_argument("-f", "--follow", action="store_true", help="Stream live log output as it grows.")
    logs.add_argument("-n", "--tail", default=None, help="Number of trailing lines to display.")
    logs.add_argument("--interval-seconds", default=None, help="Polling interval in seconds when using --follow.")
    logs.add_argument(
        "--follow-retries",
        action="store_true",
        help="Keep following after termination onto a later retry Attempt.",
    )
    bind_command(
        logs,
        handler="task_logs",
        context=ContextKind.PROJECT_READ,
        modes={OutputMode.RAW, OutputMode.CONTINUOUS},
        output_kinds=(),
    )
    wait = task_sub.add_parser("wait", help="Wait for one selected Task lifecycle without mutating it.")
    wait.add_argument("task_id", help="Task identifier to wait on.")
    wait.add_argument("--timeout", default=None, help="Maximum wait duration (e.g. 30s, 5m, 1h).")
    _add_output_format(wait)
    bind_command(
        wait,
        handler="task_wait",
        context=ContextKind.PROJECT_READ,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.TASK_WAIT,
    )
    dependencies = task_sub.add_parser("dependencies", help="Inspect or atomically edit Task dependencies.")
    dependencies_sub = dependencies.add_subparsers(dest="dependencies_action", required=True)
    for name in ("show", "replace", "add", "remove"):
        action = dependencies_sub.add_parser(name, help=f"{name.capitalize()} Task dependencies.")
        action.add_argument("task_id", help="Target Task identifier.")
        if name != "show":
            action.add_argument(
                "--depends-on",
                action="append",
                default=[],
                help="Upstream Task ID dependency (repeatable).",
            )
        _add_output_format(action)
        bind_command(
            action,
            handler=f"task_dependencies_{name}",
            context=ContextKind.PROJECT_WRITE if name != "show" else ContextKind.PROJECT_READ,
            modes=OutputMode.FINITE,
            output_kinds=OutputKind.DEPENDENCIES,
        )

    group = commands.add_parser("group", help="Inspect Groups and control admission, dispatch, and workers.")
    group_sub = group.add_subparsers(dest="group_action", required=True)
    create = group_sub.add_parser("create", help="Create a Group and its initial Worker Set.")
    create.add_argument("name", help="Group name.")
    create.add_argument("--workers", nargs="*", default=None, help="Initial worker machine names.")
    _add_output_format(create)
    bind_command(
        create,
        handler="group_create",
        context=ContextKind.PROJECT_WRITE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.GROUP_STATE_CHANGE,
    )
    group_list = group_sub.add_parser("list", help="List one bounded page of Groups in the selected Project.")
    group_list.add_argument(
        "--all", dest="all_groups", action="store_true", help="Include published Groups outside the working set."
    )
    group_list.add_argument("--page-size", default=None, help="Groups per page, from 1 through 1000 (default: 50).")
    group_list.add_argument("--cursor", help="Opaque continuation cursor from a previous Group page.")
    group_list.add_argument("--dispatch", choices=("active", "paused"), help="Select one dispatch state.")
    group_list.add_argument(
        "--worker-state",
        choices=("active", "draining", "removing"),
        help="Select Groups containing a worker in this state.",
    )
    group_list.add_argument(
        "--attention",
        action="store_true",
        help="Select Groups with paused dispatch, non-active workers, pending submission, or a reason.",
    )
    _add_output_format(group_list)
    bind_command(
        group_list,
        handler="group_list",
        context=ContextKind.PROJECT_READ,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.GROUP_LIST,
    )
    show_group = group_sub.add_parser("show", help="Show one Group and its Worker Set.")
    show_group.add_argument("name", type=_group_name, help="Group name.")
    _add_output_format(show_group)
    bind_command(
        show_group,
        handler="group_show",
        context=ContextKind.PROJECT_READ,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.GROUP_SHOW,
    )
    group_config = group_sub.add_parser("config", help="Inspect or set Group defaults for new submissions.")
    group_config_sub = group_config.add_subparsers(dest="group_config_action", required=True)
    group_config_show = group_config_sub.add_parser("show", help="Show a Group submission policy.")
    group_config_show.add_argument("group_name", help="Target Group name.")
    group_config_show.add_argument("resource", choices=("progress",), help="Group policy resource to inspect.")
    _add_output_format(group_config_show)
    bind_command(
        group_config_show,
        handler="group_config_show",
        context=ContextKind.PROJECT_READ,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.GROUP_PROGRESS_POLICY,
    )
    group_config_set = group_config_sub.add_parser("set", help="Set a Group submission policy.")
    group_config_set.add_argument("group_name", help="Target Group name.")
    group_config_set.add_argument("resource", choices=("progress",), help="Group policy resource to configure.")
    group_live_progress = group_config_set.add_mutually_exclusive_group(required=True)
    group_live_progress.add_argument(
        "--live-progress",
        dest="live_progress_choice",
        action="store_true",
        help="Enable live progress by default for new submissions in this Group.",
    )
    group_live_progress.add_argument(
        "--no-live-progress",
        dest="live_progress_choice",
        action="store_false",
        help="Disable live progress by default for new submissions in this Group.",
    )
    group_config_set.set_defaults(live_progress_choice=None)
    _add_output_format(group_config_set)
    bind_command(
        group_config_set,
        handler="group_config_set",
        context=ContextKind.PROJECT_WRITE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.GROUP_PROGRESS_POLICY,
    )
    for name in ("pause", "resume", "cancel", "retry", "wake"):
        help_text = (
            "Return a Group to the working set." if name == "wake" else f"{name.capitalize()} Group control state."
        )
        action = group_sub.add_parser(name, help=help_text, allow_abbrev=name != "cancel")
        action.add_argument("name", type=_group_name if name == "wake" else str, help="Group name.")
        if name == "cancel":
            action.add_argument("--all", action="store_true", help="Include launch-authorized and running Tasks.")
        _add_output_format(action)
        bind_command(
            action,
            handler=f"group_{name}",
            context=ContextKind.PROJECT_WRITE,
            modes=OutputMode.FINITE,
            output_kinds=(
                OutputKind.GROUP_CANCEL
                if name == "cancel"
                else OutputKind.GROUP_RETRY
                if name == "retry"
                else OutputKind.GROUP_STATE_CHANGE
            ),
        )
    worker = group_sub.add_parser("worker", help="Manage Group Worker Set membership and lifecycle.")
    worker_sub = worker.add_subparsers(dest="worker_action", required=True)
    for name in ("list", "add", "set", "drain", "resume", "remove"):
        action = worker_sub.add_parser(name, help=f"{name.capitalize()} a Group worker.", allow_abbrev=name != "remove")
        action.add_argument("group_name", help="Target Group name.")
        if name != "list":
            action.add_argument("worker_machine", help="Worker machine name.")
        if name in {"add", "set"}:
            action.add_argument(
                "--role", choices=("primary", "borrow"), help="Worker scheduling role (primary or borrow)."
            )
            action.add_argument(
                "--gpu-limit-gpus",
                type=_gpu_limit_gpus,
                help="Per-worker concurrent GPU cap (positive integer or 'unlimited').",
            )
        if name == "remove":
            action.add_argument("--all", action="store_true", help="Terminate running work while removing.")
        _add_output_format(action)
        bind_command(
            action,
            handler=f"group_worker_{name}",
            context=ContextKind.PROJECT_WRITE if name != "list" else ContextKind.PROJECT_READ,
            modes=OutputMode.FINITE,
            output_kinds=OutputKind.GROUP_MACHINES if name == "list" else OutputKind.GROUP_WORKER_CHANGE,
        )

    machine = commands.add_parser("machine", help="Inspect declared Project machines.")
    machine_sub = machine.add_subparsers(dest="machine_action", required=True)
    machine_list = machine_sub.add_parser("list", help="List bounded machine observations.")
    _add_output_format(machine_list)
    bind_command(
        machine_list,
        handler="machine_list",
        context=ContextKind.PROJECT_READ,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.MACHINES,
    )
    machine_show = machine_sub.add_parser("show", help="Show one machine declaration and observations.")
    machine_show.add_argument("name", help="Machine name to inspect.")
    _add_output_format(machine_show)
    bind_command(
        machine_show,
        handler="machine_show",
        context=ContextKind.PROJECT_READ,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.MACHINE_SHOW,
    )

    agent = commands.add_parser("agent", help="Manage the local machine agent and its global resources.")
    agent_sub = agent.add_subparsers(dest="agent_action", required=True)
    for name in ("start", "run", "restart", "status", "stop"):
        help_text = (
            "Run the machine-wide local agent in the foreground for debugging; use qexp agent start for ordinary use."
            if name == "run"
            else f"{name.capitalize()} the machine-wide local agent."
        )
        action = agent_sub.add_parser(name, help=help_text)
        if name != "run":
            _add_output_format(action)
        if name == "run":
            bind_command(
                action,
                handler="agent_run",
                context=ContextKind.MACHINE,
                modes=OutputMode.CONTINUOUS,
                output_kinds=(),
                audience=CommandAudience.DEBUG,
            )
        else:
            bind_command(
                action,
                handler=f"agent_{name}",
                context=ContextKind.MACHINE,
                modes=OutputMode.FINITE,
                output_kinds=(
                    {OutputKind.AGENT_OPERATION, OutputKind.AGENT_READINESS}
                    if name == "start"
                    else OutputKind.AGENT_STATUS
                    if name == "status"
                    else OutputKind.AGENT_OPERATION
                ),
            )
    agent_sub.choices["start"].add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Seconds to wait for the local agent to become ready.",
    )
    agent_diagnostics = agent_sub.add_parser(
        "diagnostics", help="Inspect or repair machine-local scheduler diagnostics."
    )
    diagnostics_sub = agent_diagnostics.add_subparsers(dest="agent_diagnostics_action", required=True)
    for name in ("active", "history"):
        diagnostic = diagnostics_sub.add_parser(
            name,
            help=(
                "List current scheduler findings." if name == "active" else "List retained resolved scheduler findings."
            ),
        )
        diagnostic.add_argument("--project-id", help="Filter findings by stable Project ID.")
        if name == "active":
            diagnostic.add_argument("--reason", help="Filter active findings by reason code.")
            diagnostic.add_argument("--producer", help="Filter active findings by producer name.")
            diagnostic.add_argument("--scope", help="Filter active findings by scope.")
        diagnostic.add_argument("--limit", type=int, default=32, help="Maximum findings to return.")
        if name == "history":
            diagnostic.add_argument("--cursor", help="Opaque continuation cursor from a previous history page.")
        _add_output_format(diagnostic)
        bind_command(
            diagnostic,
            handler=f"agent_diagnostics_{name}",
            context=ContextKind.MACHINE,
            modes=OutputMode.FINITE,
            output_kinds=OutputKind.SCHEDULER_DIAGNOSTICS,
        )
    repair = diagnostics_sub.add_parser("repair", help="Preview or apply machine-local scheduler diagnostic recovery.")
    repair_mode = repair.add_mutually_exclusive_group(required=True)
    repair_mode.add_argument("--dry-run", action="store_true", help="Preview recovery without changing the store.")
    repair_mode.add_argument("--apply", action="store_true", help="Apply one bounded recovery step.")
    _add_output_format(repair)
    bind_command(
        repair,
        handler="agent_diagnostics_repair",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.SCHEDULER_DIAGNOSTICS,
    )
    agent_name = agent_sub.add_parser("name", help="Show or change the machine-global agent name.")
    agent_name.add_argument("--set-to", dest="set_to", help="New machine-global agent name.")
    _add_output_format(agent_name)
    bind_command(
        agent_name,
        handler="agent_name",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.AGENT_CONFIG,
    )
    reservations = agent_sub.add_parser(
        "reservations",
        help="Inspect active, provisional, and draining local GPU and CPU reservations.",
    )
    reservations.add_argument(
        "--lane",
        choices=("all", "gpu", "cpu"),
        default="all",
        help="Resource lane filter (all, gpu, or cpu).",
    )
    reservations.add_argument("--project-id", default=None, help="Optional stable Project ID filter.")
    _add_output_format(reservations)
    bind_command(
        reservations,
        handler="agent_reservations",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.AGENT_RESERVATIONS,
    )
    agent_config = agent_sub.add_parser("config", help="Inspect or set machine-wide agent resources.")
    agent_config_sub = agent_config.add_subparsers(dest="agent_config_resource", required=True)
    gpus = agent_config_sub.add_parser("gpus", help="Inspect or change GPU admission policy.")
    gpus_sub = gpus.add_subparsers(dest="gpu_action", required=True)
    gpu_show = gpus_sub.add_parser("show", help="Show GPU admission policy.")
    _add_output_format(gpu_show)
    bind_command(
        gpu_show,
        handler="agent_config_gpus_show",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.GPU_POLICY,
    )
    gpu_set = gpus_sub.add_parser("set", help="Set visible GPU IDs or disable GPU admission.")
    gpu_set_values = gpu_set.add_mutually_exclusive_group(required=True)
    gpu_set_values.add_argument("--visible", help="Comma-separated visible GPU indices (e.g. 0,1).")
    gpu_set_values.add_argument("--none", action="store_true", help="Disable GPU admission on this machine.")
    gpu_set.add_argument("--expected-revision", type=int, help="Expected GPU policy revision for compare-and-set.")
    _add_output_format(gpu_set)
    bind_command(
        gpu_set,
        handler="agent_config_gpus_set",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.GPU_POLICY,
    )
    gpu_reset = gpus_sub.add_parser("reset", help="Reset GPU admission policy.")
    gpu_reset.add_argument("--expected-revision", type=int, help="Expected GPU policy revision for compare-and-set.")
    _add_output_format(gpu_reset)
    bind_command(
        gpu_reset,
        handler="agent_config_gpus_reset",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.GPU_POLICY,
    )
    cpu = agent_config_sub.add_parser("cpu", help="Inspect or set machine-wide CPU lane capacity.")
    cpu_sub = cpu.add_subparsers(dest="cpu_action", required=True)
    cpu_show = cpu_sub.add_parser("show", help="Show CPU lane capacity.")
    _add_output_format(cpu_show)
    bind_command(
        cpu_show,
        handler="agent_config_cpu_show",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.CPU_LANE,
    )
    cpu_set = cpu_sub.add_parser("set", help="Set CPU lane capacity.")
    cpu_set.add_argument("--capacity", type=int, required=True, help="Total CPU task slots available for admission.")
    _add_output_format(cpu_set)
    bind_command(
        cpu_set,
        handler="agent_config_cpu_set",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.CPU_LANE,
    )
    idle_job = agent_config_sub.add_parser("idle-job", help="Inspect or configure the optional Idle Job.")
    idle_job_sub = idle_job.add_subparsers(dest="idle_job_action", required=True)
    idle_job_show = idle_job_sub.add_parser("show", help="Show the Idle Job configuration.")
    _add_output_format(idle_job_show)
    bind_command(
        idle_job_show,
        handler="agent_config_idle_job_show",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.IDLE_JOB,
    )
    idle_job_set = idle_job_sub.add_parser("set", help="Update Idle Job configuration fields.")
    idle_job_enabled = idle_job_set.add_mutually_exclusive_group()
    idle_job_enabled.add_argument("--enable", action="store_true", default=None, help="Enable the machine Idle Job.")
    idle_job_enabled.add_argument("--disable", action="store_true", default=None, help="Disable the machine Idle Job.")
    idle_job_set.add_argument("--command", dest="idle_job_command", help="Command string to run when GPUs are idle.")
    idle_job_set.add_argument(
        "--gpu-ids",
        type=_idle_job_gpu_ids,
        help="Comma-separated signed GPU IDs for Idle Job execution.",
    )
    idle_job_set.add_argument("--working-directory", help="Working directory for the Idle Job.")
    idle_job_set.add_argument(
        "--idle-delay-seconds",
        type=float,
        help="Seconds a GPU must stay idle before launching the Idle Job.",
    )
    idle_job_set.add_argument(
        "--stop-timeout-seconds",
        type=float,
        help="Seconds to wait before force-stopping an Idle Job on preemption.",
    )
    _add_output_format(idle_job_set)
    bind_command(
        idle_job_set,
        handler="agent_config_idle_job_set",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.IDLE_JOB,
    )
    idle_job_disable = idle_job_sub.add_parser("disable", help="Disable the Idle Job.")
    _add_output_format(idle_job_disable)
    bind_command(
        idle_job_disable,
        handler="agent_config_idle_job_disable",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.IDLE_JOB,
    )

    notifications = commands.add_parser(
        "notifications",
        help="Set up, inspect, test, and maintain Feishu notifications.",
        description=(
            "Convenience commands for Feishu notifications. Global scope applies to the selected MachineRuntime; "
            "select --scope project explicitly to operate on a Project. Use qexp config show/set/reset notifications "
            "for detailed configuration fields."
        ),
    )
    notifications_sub = notifications.add_subparsers(dest="notifications_action", required=True)
    notification_scope_help = "Policy scope; global applies to the selected MachineRuntime."
    notification_setup = notifications_sub.add_parser("setup", help="Set up and enable notifications.")
    notification_setup.add_argument(
        "--scope",
        choices=("global", "project"),
        default="global",
        help=notification_scope_help,
    )
    notification_webhook = notification_setup.add_mutually_exclusive_group()
    notification_webhook.add_argument("--webhook", type=str, metavar="URL", help="Notification webhook URL.")
    notification_webhook.add_argument(
        "--webhook-stdin",
        action="store_true",
        help="Read the notification webhook URL from stdin.",
    )
    notification_webhook.add_argument(
        "--webhook-env",
        metavar="NAME",
        help="Environment variable name supplying the webhook URL.",
    )
    notification_signing = notification_setup.add_mutually_exclusive_group()
    notification_signing.add_argument(
        "--secret-env",
        metavar="NAME",
        help="Environment variable name supplying the signing secret.",
    )
    notification_signing.add_argument(
        "--unsigned",
        action="store_true",
        help="Store webhook destination without a signing secret.",
    )
    _add_output_format(notification_setup)
    bind_command(
        notification_setup,
        handler="notifications_setup",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.CONFIG,
    )

    notification_show = notifications_sub.add_parser("show", help="Show notification configuration.")
    notification_show.add_argument(
        "--scope",
        choices=("global", "project"),
        default="global",
        help=notification_scope_help,
    )
    _add_output_format(notification_show)
    bind_command(
        notification_show,
        handler="notifications_show",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.CONFIG,
    )

    notification_test = notifications_sub.add_parser("test", help="Send a notification test message.")
    notification_test.add_argument(
        "--scope",
        choices=("global", "project"),
        default="global",
        help=notification_scope_help,
    )
    _add_output_format(notification_test)
    bind_command(
        notification_test,
        handler="notifications_test",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.CONFIG,
    )

    notification_set = notifications_sub.add_parser("set", help="Edit notification settings.")
    notification_set.add_argument(
        "--scope",
        choices=("global", "project"),
        default="global",
        help=notification_scope_help,
    )
    notification_enabled = notification_set.add_mutually_exclusive_group()
    notification_enabled.add_argument("--enabled", action="store_true", default=None, help="Enable notifications.")
    notification_enabled.add_argument("--disabled", action="store_true", default=None, help="Disable notifications.")
    notification_set.add_argument(
        "--webhook-env",
        metavar="NAME",
        help="Environment variable name supplying the webhook URL.",
    )
    notification_set_signing = notification_set.add_mutually_exclusive_group()
    notification_set_signing.add_argument(
        "--secret-env",
        metavar="NAME",
        help="Environment variable name supplying the signing secret.",
    )
    notification_set_signing.add_argument(
        "--unsigned",
        action="store_true",
        help="Clear signing secret requirement on the destination.",
    )
    notification_set.add_argument("--timeout-seconds", type=float, help="HTTP request timeout in seconds.")
    _add_output_format(notification_set)
    bind_command(
        notification_set,
        handler="notifications_set",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.CONFIG,
    )

    notification_reset = notifications_sub.add_parser("reset", help="Reset notification settings.")
    notification_reset.add_argument(
        "--scope",
        choices=("global", "project"),
        default="global",
        help=notification_scope_help,
    )
    _add_output_format(notification_reset)
    bind_command(
        notification_reset,
        handler="notifications_reset",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.CONFIG,
    )

    config = commands.add_parser(
        "config",
        help="Inspect or set typed Project and global agent configuration.",
    )
    config_sub = config.add_subparsers(dest="config_action", required=True)
    config_show = config_sub.add_parser("show", help="Show all Project sections or one typed section.")
    config_show.add_argument(
        "section",
        nargs="?",
        choices=configuration_commands.CONFIG_SECTIONS,
        help="Configuration section name to inspect.",
    )
    config_show.add_argument(
        "--scope",
        choices=("global", "project"),
        default="project",
        help="Configuration scope (global or project).",
    )
    _add_output_format(config_show)
    bind_command(
        config_show,
        handler="config_show",
        context=ContextKind.SECTION,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.CONFIG,
    )
    config_set = config_sub.add_parser("set", help="Set typed options in one configuration section.")
    config_set.add_argument(
        "section",
        choices=configuration_commands.CONFIG_SECTIONS,
        help="Configuration section name to update.",
    )
    config_set.add_argument(
        "--scope",
        choices=("global", "project"),
        default="project",
        help="Configuration scope (global or project).",
    )
    config_set.add_argument("--provider", help="Provider name (for notification or clock providers).")
    config_set.add_argument("--name", help="Machine or section display name.")
    config_set.add_argument(
        "--agent-mode",
        choices=("daemon", "on_demand"),
        help="Local machine agent lifecycle mode.",
    )
    config_set.add_argument(
        "--log-max-size",
        type=parse_log_size,
        help=("Set the next agent instance's log rotation trigger (not a strict cap; arbitrary output may overshoot)."),
    )
    config_boolean = config_set.add_mutually_exclusive_group()
    config_boolean.add_argument("--enabled", action="store_true", default=None, help="Enable this feature/policy.")
    config_boolean.add_argument("--disabled", action="store_true", default=None, help="Disable this feature/policy.")
    config_set.add_argument("--interval-seconds", type=float, help="Polling or heartbeat interval in seconds.")
    config_set.add_argument("--timeout-seconds", type=float, help="Operation or request timeout in seconds.")
    config_set.add_argument("--ttl-seconds", type=int, help="Claim lease time-to-live in seconds.")
    config_set.add_argument("--renew-interval-seconds", type=float, help="Lease renewal interval in seconds.")
    config_set.add_argument("--max-clock-skew-seconds", type=float, help="Maximum tolerated clock skew in seconds.")
    config_set.add_argument(
        "--clock-observation-max-age-seconds",
        type=float,
        help="Maximum acceptable age of clock observations in seconds.",
    )
    config_set.add_argument(
        "--clock-provider-margin-seconds",
        type=float,
        help="Safety margin added to clock provider bounds in seconds.",
    )
    config_set.add_argument("--clock-provider-priority", help="Ordered priority list of clock providers.")
    config_set.add_argument(
        "--renewal-commit-margin-seconds",
        type=float,
        help="Safety margin before lease expiry to commit renewals in seconds.",
    )
    config_set.add_argument("--webhook-env", help="Environment variable name supplying the webhook URL.")
    config_set.add_argument("--webhook-stdin", action="store_true", help="Read webhook URL from stdin.")
    config_set.add_argument("--secret-env", help="Environment variable name supplying the signing secret.")
    config_set.add_argument("--unset-secret-env", action="store_true", help="Clear configured signing secret.")
    _add_output_format(config_set)
    bind_command(
        config_set,
        handler="config_set",
        context=ContextKind.SECTION,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.CONFIG,
    )
    config_reset = config_sub.add_parser("reset", help="Reset one typed configuration override.")
    config_reset.add_argument(
        "section",
        choices=configuration_commands.CONFIG_SECTIONS,
        help="Configuration section name to reset.",
    )
    config_reset.add_argument(
        "--scope",
        choices=("global", "project"),
        default="project",
        help="Configuration scope (global or project).",
    )
    config_reset.add_argument("--provider", help="Provider name to reset within the section.")
    _add_output_format(config_reset)
    bind_command(
        config_reset,
        handler="config_reset",
        context=ContextKind.SECTION,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.CONFIG,
    )

    admin = commands.add_parser("admin", help="Run bounded Project maintenance and machine upgrade operations.")
    admin_sub = admin.add_subparsers(dest="admin_action", required=True)
    for name in ("check", "repair"):
        action_help = (
            "Repair bounded Project metadata or diagnose MachineRuntime identity (automatic restoration unavailable)."
            if name == "repair"
            else f"Run bounded metadata {name} checks."
        )
        action = admin_sub.add_parser(name, help=action_help)
        if name == "repair":
            action.add_argument(
                "repair_target",
                nargs="?",
                choices=("identity",),
                help="Diagnose MachineRuntime identity; automatic restoration is unavailable and --dry-run is required.",
            )
            action.add_argument("--dry-run", action="store_true", help="Preview repair or identity diagnosis safely.")
            action.add_argument(
                "--retry-intervention",
                action="store_true",
                help="Start a new captured full-audit generation after an intervention.",
            )
        action.add_argument("--strict", action="store_true", help="Exit non-zero on partial or degraded findings.")
        action.add_argument(
            "--max-work-items",
            type=int,
            default=64,
            help="Maximum bounded audit items to inspect per invocation.",
        )
        _add_output_format(action)
        bind_command(
            action,
            handler=f"admin_{name}",
            context=ContextKind.PROJECT_WRITE if name == "repair" else ContextKind.PROJECT_READ,
            modes=OutputMode.FINITE,
            output_kinds=(
                OutputKind.DOCTOR_VERIFY
                if name == "check"
                else {OutputKind.DOCTOR_REPAIR, OutputKind.MACHINE_IDENTITY_DIAGNOSIS}
            ),
        )
    clean = admin_sub.add_parser(
        "clean",
        help="Clean terminal Task metadata under bounded retention rules.",
        description="Clean retained qexp metadata while preserving experiment work directories.",
    )
    clean_scope = clean.add_mutually_exclusive_group()
    clean_scope.add_argument("--task-id", help="Clean metadata for one specific terminal Task ID.")
    clean_scope.add_argument("--group", help="Clean terminal Task metadata within one Group.")
    clean.add_argument("--older-than-days", type=int, default=30, help="Retention age threshold in days.")
    clean.add_argument("--limit", type=int, default=100, help="Maximum terminal Tasks to process in this run.")
    clean.add_argument(
        "--max-work-items",
        type=int,
        default=64,
        help="Maximum bounded cleanup work items per invocation.",
    )
    clean.add_argument("--dry-run", action="store_true", help="Preview cleanup candidates without deleting metadata.")
    _add_output_format(clean)
    bind_command(
        clean,
        handler="admin_clean",
        context=ContextKind.PROJECT_WRITE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.CLEAN,
    )
    operation = admin_sub.add_parser("operation", help="Inspect one durable asynchronous operation reference.")
    operation_sub = operation.add_subparsers(dest="operation_action", required=True)
    operation_show = operation_sub.add_parser("show", help="Inspect a Group, worker, or cleanup operation reference.")
    operation_show.add_argument("reference", help="Opaque asynchronous operation reference.")
    _add_output_format(operation_show)
    bind_command(
        operation_show,
        handler="admin_operation_show",
        context=ContextKind.PROJECT_READ,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.OPERATION,
    )
    ready = admin_sub.add_parser("ready", help="Inspect durable Ready scheduling index diagnostics.")
    ready_sub = ready.add_subparsers(dest="ready_action", required=True)
    ready_inspect = ready_sub.add_parser(
        "inspect",
        help="Inspect Ready index state, projections, and bounded route cursors.",
    )
    ready_inspect.add_argument(
        "--limit",
        type=_positive_int,
        default=50,
        help="Maximum route cursor files to inspect (1..200, default: 50).",
    )
    _add_output_format(ready_inspect)
    bind_command(
        ready_inspect,
        handler="admin_ready_inspect",
        context=ContextKind.PROJECT_READ,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.READY_INSPECT,
    )
    admin_upgrade = admin_sub.add_parser("upgrade", help="Inspect or advance machine-global Project upgrades.")
    admin_upgrade_sub = admin_upgrade.add_subparsers(dest="admin_upgrade_action", required=True)
    for name in ("status", "advance"):
        action = admin_upgrade_sub.add_parser(name, help=f"{name.capitalize()} registered Project upgrades.")
        if name == "advance":
            action.add_argument(
                "--enable-idle-job-activation-writers",
                action="store_true",
                help="Require activation-aware writers after all writers for the selected Project are upgraded.",
            )
        _add_output_format(action)
        bind_command(
            action,
            handler=f"admin_upgrade_{name}",
            context=ContextKind.MACHINE,
            modes=OutputMode.FINITE,
            output_kinds={OutputKind.UPGRADE_REGISTRY_STATUS, OutputKind.UPGRADE_ADVANCE, OutputKind.UPGRADE_PROJECT},
        )
    pause = admin_upgrade_sub.add_parser("pause", help="Pause a registered Project upgrade.")
    pause.add_argument("--reason", required=True, help="Human-readable reason for pausing the upgrade.")
    _add_output_format(pause)
    bind_command(
        pause,
        handler="admin_upgrade_pause",
        context=ContextKind.REGISTERED_PROJECT,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.UPGRADE_PROJECT,
    )
    plan = admin_upgrade_sub.add_parser("plan", help="Plan a registered Project upgrade repair.")
    plan.add_argument("--target", required=True, help="Target upgrade component or Project ID to plan repair for.")
    _add_output_format(plan)
    bind_command(
        plan,
        handler="admin_upgrade_plan",
        context=ContextKind.REGISTERED_PROJECT,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.UPGRADE_REPAIR,
    )
    for name in ("apply", "validate"):
        action = admin_upgrade_sub.add_parser(name, help=f"{name.capitalize()} a registered Project upgrade repair.")
        action.add_argument("--repair-id", required=True, help="Planned upgrade repair identifier.")
        _add_output_format(action)
        bind_command(
            action,
            handler=f"admin_upgrade_{name}",
            context=ContextKind.REGISTERED_PROJECT,
            modes=OutputMode.FINITE,
            output_kinds=OutputKind.UPGRADE_REPAIR,
        )
    resume = admin_upgrade_sub.add_parser("resume", help="Resume a registered Project upgrade.")
    _add_output_format(resume)
    bind_command(
        resume,
        handler="admin_upgrade_resume",
        context=ContextKind.REGISTERED_PROJECT,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.UPGRADE_PROJECT,
    )
    migrate = admin_sub.add_parser("migrate", help="Run explicit schema and legacy-agent migrations.")
    migrate_sub = migrate.add_subparsers(dest="migrate_action", required=True)
    schema = migrate_sub.add_parser("schema", help="Convert an explicit Project to schema 6.")
    schema.add_argument("--to-schema", type=int, required=True, help="Target schema version (must be 6).")
    _add_output_format(schema)
    bind_command(
        schema,
        handler="admin_migrate_schema",
        context=ContextKind.EXPLICIT_PROJECT,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.SCHEMA6_UPGRADE,
    )
    log = migrate_sub.add_parser(
        "log", help="Publish one authorized terminal Attempt's standard log on its execution machine."
    )
    log.add_argument("--task-id", required=True, help="Task containing the terminal Attempt.")
    log.add_argument("--attempt-number", type=int, required=True, help="Positive Attempt number in this Task.")
    _add_output_format(log)
    bind_command(
        log,
        handler="admin_migrate_log",
        context=ContextKind.EXPLICIT_PROJECT,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.SCHEMA6_UPGRADE,
    )
    schema6 = migrate_sub.add_parser("schema6", help="Run drained schema-6 capability activation.")
    schema6_sub = schema6.add_subparsers(dest="schema6_upgrade_action", required=True)
    for name in ("check", "start", "status"):
        action = schema6_sub.add_parser(name, help=f"Schema-6 upgrade {name}.")
        action.add_argument(
            "--group-ready-members", action="store_true", help="Select the historical Group member activation session."
        )
        if name != "status":
            action.add_argument(
                "--capability",
                action="append",
                dest="capabilities",
                choices=("cpu-lane-v1", "task-dependencies-v1"),
                help="Schema-6 capability to activate (repeatable).",
            )
        _add_output_format(action)
        bind_command(
            action,
            handler=f"admin_migrate_schema6_{name}",
            context=ContextKind.EXPLICIT_PROJECT,
            modes=OutputMode.FINITE,
            output_kinds=OutputKind.SCHEMA6_UPGRADE,
        )
    attest = schema6_sub.add_parser("attest", help="Attest stopped clients for schema-6 activation.")
    attest.add_argument(
        "--group-ready-members", action="store_true", help="Select the historical Group member activation session."
    )
    attest.add_argument("--activation-id", required=True, help="Schema-6 capability activation identifier.")
    attest.add_argument(
        "--confirm-clients-stopped",
        action="store_true",
        help="Confirm all older writers on the shared Project have stopped.",
    )
    _add_output_format(attest)
    bind_command(
        attest,
        handler="admin_migrate_schema6_attest",
        context=ContextKind.EXPLICIT_PROJECT,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.SCHEMA6_UPGRADE,
    )
    resume_schema6 = schema6_sub.add_parser("resume", help="Resume schema-6 activation.")
    resume_schema6.add_argument(
        "--group-ready-members", action="store_true", help="Select the historical Group member activation session."
    )
    resume_schema6.add_argument("--activation-id", required=True, help="Schema-6 capability activation identifier.")
    _add_output_format(resume_schema6)
    bind_command(
        resume_schema6,
        handler="admin_migrate_schema6_resume",
        context=ContextKind.EXPLICIT_PROJECT,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.SCHEMA6_UPGRADE,
    )
    legacy = migrate_sub.add_parser("agent", help="Migrate legacy Project agent metadata.")
    _add_output_format(legacy)
    bind_command(
        legacy,
        handler="admin_migrate_agent",
        context=ContextKind.EXPLICIT_PROJECT,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.AGENT_OPERATION,
    )

    # Add common options to every ordinary parser level so options can appear
    # before or after a command path.  Setup parsers retain their feature-owned
    # explicit options; ``use`` has its own --project selector.
    for name in _ORDINARY_COMMANDS:
        _add_common_options(commands.choices[name], include_format=True)
    _add_common_options(parser, include_format=False)
    return parser


def _parse_launch_handoff_timeout_argument(value: str) -> int | float:
    """Parse a launch timeout so malformed values become a specific ValueError."""
    text = value.strip()
    if not text:
        raise ValueError("--timeout-seconds requires a finite number from 1 through 300 seconds.")
    try:
        parsed: int | float = int(text, 10)
    except ValueError:
        try:
            parsed = float(text)
        except ValueError as exc:
            raise ValueError("--timeout-seconds must be a finite number from 1 through 300 seconds.") from exc
    return validate_launch_handoff_timeout_seconds(parsed)


def _gpu_limit_gpus(value: str) -> int | str:
    if value == "unlimited":
        return value
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("gpu-limit-gpus must be a positive integer or 'unlimited'.") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("gpu-limit-gpus must be a positive integer or 'unlimited'.")
    return parsed
