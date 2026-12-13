"""Argparse construction and parser-only diagnostics for qexp."""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

_PROJECT_CONFIG_SECTIONS: tuple[str, ...] = ("lease", "progress", "launch-handoff")


def _parse_log_size(value: str) -> int:
    from ..agent.diagnostics import parse_log_size

    return parse_log_size(value)


_ORDINARY_COMMANDS = frozenset(
    {
        "task",
        "group",
        "machine",
        "agent",
        "admin",
        "up",
        "down",
        "status",
        "doctor",
        "ps",
        "queue",
        "history",
        "run",
        "clone",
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
_EVERYDAY_COMMANDS_ORDER = (
    "up",
    "down",
    "status",
    "doctor",
    "ps",
    "queue",
    "history",
    "run",
    "clone",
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
    "completion",
)
_MANAGEMENT_COMMANDS_ORDER = (
    "project",
    "task",
    "group",
    "machine",
    "agent",
)
_ADMIN_COMMANDS_ORDER = ("admin",)
_EXPERT_GLOBAL_DESTS = frozenset({"expect_machine", "runtime_root", "machine_runtime_root"})
_SETUP_HANDLERS = frozenset(
    {
        "init",
        "project_init",
        "project_register",
        "use",
    }
)


class _SubmissionParseError(RuntimeError):
    """An argparse error that belongs to structured submission JSON output."""


class _JsonParseError(RuntimeError):
    """An argparse error that belongs to another finite JSON invocation."""


_PARSE_ERROR_TYPE: ContextVar[type[RuntimeError] | None] = ContextVar("qexp_parse_error_type", default=None)


class _QexpArgumentParser(argparse.ArgumentParser):
    """Route parse errors to the selected JSON command contract."""

    def _get_option_tuples(self, option_string: str) -> list:
        # A retired identity assertion must never select a MachineRuntime path.
        if option_string.split("=", 1)[0] in {"--machine", "--project"}:
            return []
        return super()._get_option_tuples(option_string)

    def error(self, message: str) -> None:
        error_type = _PARSE_ERROR_TYPE.get()
        if error_type is not None:
            raise error_type(message)
        super().error(message)

    def parse_args(
        self, args: list[str] | None = None, namespace: argparse.Namespace | None = None
    ) -> argparse.Namespace:
        raw = list(sys.argv[1:] if args is None else args)
        if raw == ["help", "options"]:
            raw = ["--help-all"]
        conflict = _common_option_conflict(raw)
        if conflict is not None:
            self.error(conflict)
        prefix, payload = _split_run_argv(raw)
        clone_prefix, clone_payload = _split_clone_argv(raw)
        if clone_payload:
            parse_argv = clone_prefix
        elif payload and payload[0] != "--":
            parse_argv = [*prefix, "--", *payload]
        else:
            parse_argv = raw
        parsed, unknown = super().parse_known_args(parse_argv, namespace)
        if clone_payload:
            if clone_payload == ["--"]:
                self.error("clone requires a command after '--'.")
            parsed.argv = clone_payload
        if unknown:
            self.error(f"unrecognized arguments: {' '.join(unknown)}")
        if parsed.project is not None and _ignores_project(parsed.command_spec.handler):
            self.error(f"{parsed.command} does not accept --project.")
        parsed.explicit_format = hasattr(parsed, "format") or parsed.json_flag
        if parsed.json_flag:
            parsed.format = "json"
        elif not hasattr(parsed, "format"):
            parsed.format = "human"
        setup_error = _setup_machine_assertion_error(parsed)
        if setup_error is not None:
            self.error(setup_error)
        return parsed


class _HelpAllAction(argparse.Action):
    """Print full root help including expert global options."""

    def __init__(self, option_strings, dest=argparse.SUPPRESS, default=argparse.SUPPRESS, help=None):
        super().__init__(option_strings=option_strings, dest=dest, default=default, nargs=0, help=help)

    def __call__(self, parser, namespace, values, option_string=None):
        if isinstance(parser, _RootQexpArgumentParser):
            print(parser.format_help(include_expert=True), end="")
        else:
            parser.print_help()
        parser.exit()


class _RootQexpArgumentParser(_QexpArgumentParser):
    """Root parser rendering Everyday, Management, and Admin commands in distinct help sections."""

    def format_help(self, *, include_expert: bool = False) -> str:
        formatter = self._get_formatter()
        regular_actions = [action for action in self._actions if action.dest != "command"]
        visible_actions = [action for action in regular_actions if action.dest not in _EXPERT_GLOBAL_DESTS]
        usage_actions = [
            action for action in self._actions if include_expert or action.dest not in _EXPERT_GLOBAL_DESTS
        ]
        formatter.add_usage(self.usage, usage_actions, self._mutually_exclusive_groups)
        formatter.add_text(self.description)
        formatter.start_section("options")
        formatter.add_arguments(visible_actions)
        formatter.end_section()
        if include_expert:
            expert_actions = [action for action in regular_actions if action.dest in _EXPERT_GLOBAL_DESTS]
            if expert_actions:
                formatter.start_section("Expert Global Options")
                formatter.add_arguments(expert_actions)
                formatter.end_section()

        for title, names in (
            ("Everyday Commands", _EVERYDAY_COMMANDS_ORDER),
            ("Management Commands", _MANAGEMENT_COMMANDS_ORDER),
            ("Admin & Recovery Commands", _ADMIN_COMMANDS_ORDER),
        ):
            rows = [(name, _TOP_LEVEL_HELP[name]) for name in names]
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
    {"--project", "-p", "--expect-machine", "--runtime-root", "--machine-runtime-root", "--format"}
)
_COMMON_OPTIONS = _COMMON_VALUE_OPTIONS | frozenset({"--json"})
_RUN_VALUE_OPTIONS = _COMMON_VALUE_OPTIONS | frozenset(
    {
        "-f",
        "--file",
        "--only",
        "--deps",
        "-e",
        "--env",
        "-n",
        "--name",
        "--group",
        "--workers",
        "--worker",
        "--gpus",
        "--cpus",
        "--cwd",
        "--home-machine",
        "--sharing",
        "--offer-after",
        "--idempotency-key",
        "--depends-on",
    }
)
_INTERACTION_FLAGS = {"--no-input", "-y", "--yes"}
_RUN_BOOL_FLAGS = _INTERACTION_FLAGS | frozenset(
    {
        "--json",
        "--cpu",
        "--front",
        "--no-activate",
        "--dry-run",
        "-q",
        "--quiet",
        "--live-progress",
        "--no-live-progress",
        "--no-inherit-env",
        "--inherit-local-env",
        "-h",
        "--help",
    }
)
_CLONE_VALUE_OPTIONS = _COMMON_VALUE_OPTIONS | frozenset(
    {
        "--name",
        "-e",
        "--env",
        "--unset-env",
        "--group",
        "--workers",
        "--worker",
        "--gpus",
        "--cpus",
        "--cwd",
        "--home-machine",
        "--sharing",
        "--offer-after",
        "--idempotency-key",
        "--depends-on",
    }
)


def _normalized_common_value(name: str, value: str) -> str:
    if name in {"--project", "-p"}:
        from ..commands import context as context_commands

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
        if option in (_INTERACTION_FLAGS | {"--json"}) and not equals:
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
        if tok.startswith("-e") and tok != "-e":
            cur += 1
            continue
        head, eq, _ = tok.partition("=")
        if head in _RUN_BOOL_FLAGS:
            cur += 1
            continue
        if head in _RUN_VALUE_OPTIONS:
            cur += 1 if eq else 2
            continue
        cur += 1
    return argv, []


def _split_clone_argv(argv: list[str]) -> tuple[list[str], list[str]]:
    """Split `qexp ... clone ...` at the explicit `--` command separator."""
    index = _root_command_index(argv)
    if argv[index : index + 1] != ["clone"]:
        return argv, []
    cur = index + 1
    while cur < len(argv):
        tok = argv[cur]
        if tok == "--":
            return argv[:cur], argv[cur:]
        if tok.startswith("-e") and tok != "-e":
            cur += 1
            continue
        if tok.startswith("-p") and tok != "-p":
            cur += 1
            continue
        head, eq, _ = tok.partition("=")
        if head in _CLONE_VALUE_OPTIONS:
            cur += 1 if eq else 2
            continue
        cur += 1
    return argv, []


def _cli_arguments(argv: list[str]) -> list[str]:
    """Exclude the submitted application's argv from qexp option handling."""
    index = _root_command_index(argv)
    if argv[index : index + 1] == ["run"]:
        prefix, _ = _split_run_argv(argv)
        return prefix
    if argv[index : index + 1] == ["clone"]:
        prefix, _ = _split_clone_argv(argv)
        return prefix
    return argv


def _common_option_conflict(argv: list[str]) -> str | None:
    """Reject conflicting duplicate common options before argparse dispatches."""
    values: dict[str, str] = {}
    argv = _cli_arguments(argv)
    stop = len(argv)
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
        if name not in _COMMON_VALUE_OPTIONS and name != "--machine":
            index += 1
            continue
        if "=" in token:
            value = token.split("=", 1)[1]
        elif index + 1 < stop:
            value = argv[index + 1]
            index += 1
        else:
            index += 1
            continue
        conflict_name = "--project" if name == "-p" else name
        previous = values.get(conflict_name)
        if previous is not None and previous != value:
            root = _root_command_index(argv)
            if conflict_name == "--project" and argv[root : root + 1] == ["status"]:
                return "Conflicting project selectors; pass -p PATH once."
            if _normalized_common_value(name, previous) != _normalized_common_value(name, value):
                return f"conflicting values for {conflict_name}: {previous!r} and {value!r}."
        values[conflict_name] = value
        index += 1
    return None


def _setup_machine_assertion_error(args: argparse.Namespace) -> str | None:
    """Reject the ordinary assertion spelling on setup-only commands."""
    if args.expect_machine is None:
        return None
    command_spec = getattr(args, "command_spec", None)
    handler = getattr(command_spec, "handler", None)
    if handler not in _SETUP_HANDLERS:
        return None
    if handler == "init":
        return "qexp agent init accepts --machine NAME as setup naming; identity assertions are not valid here."
    if handler == "project_register":
        return (
            "qexp project register always uses this machine's name (see `qexp agent name`); identity assertions "
            "are not valid here."
        )
    if handler == "project_init":
        return "qexp project init does not accept a machine identity option."
    return "qexp use does not accept a machine identity assertion."


def _wait_arguments(argv: list[str]) -> list[str] | None:
    index = _root_command_index(argv)
    if argv[index : index + 1] == ["wait"]:
        return argv[index + 1 :]
    return None


def _submission_raw_prefix(argv: list[str]) -> list[str]:
    """Return run/clone options before the literal command separator or command positional."""
    index = _root_command_index(argv)
    if argv[index : index + 1] not in (["run"], ["clone"]):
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
        error_type = _SubmissionParseError if argv[index : index + 1] in (["run"], ["clone"]) else _JsonParseError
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


def _ignores_project(handler: str) -> bool:
    return handler.startswith("agent_") or handler in {
        "porcelain_gpus",
        "porcelain_cpus",
        "init",
        "project_init",
        "project_list",
        "project_register",
        "project_drain",
        "project_remove",
        "project_machine_retire",
    }


def _add_common_options(parser: argparse.ArgumentParser, *, include_format: bool = True) -> None:
    """Allow common context options at every ordinary command level."""
    handler = getattr(parser.get_default("command_spec"), "handler", "")
    if (
        not (_ignores_project(handler) or parser.prog.startswith("qexp agent"))
        and "--project" not in parser._option_string_actions
        and "-p" not in parser._option_string_actions
    ):
        parser.add_argument(
            "-p",
            "--project",
            default=argparse.SUPPRESS,
            help="Project directory or its .qexp control directory.",
        )
    for option in ("--runtime-root", "--machine-runtime-root"):
        if option not in parser._option_string_actions:
            parser.add_argument(option, default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    if handler not in _SETUP_HANDLERS and "--expect-machine" not in parser._option_string_actions:
        parser.add_argument(
            "--expect-machine",
            metavar="NAME",
            default=argparse.SUPPRESS,
            help=argparse.SUPPRESS,
        )
    # Foreground debugging intentionally has no finite structured result.
    # Keep the option absent even when this recursive helper visits the leaf.
    path = parser.prog.rsplit(" ", 2)[-2:]
    is_nonfinite_leaf = path in (
        ["agent", "run"],
        ["qexp", "logs"],
        ["qexp", "completion"],
        ["qexp", "__complete"],
    )
    if include_format and not is_nonfinite_leaf:
        _add_output_format(parser)
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            descriptions = {choice.dest: choice.help for choice in action._choices_actions}
            for name, child in action.choices.items():
                if not child.description:
                    child.description = descriptions.get(name)
                _add_common_options(child, include_format=include_format)


def _duration_seconds(value: str) -> int:
    from ..commands.plumbing import parse_duration_seconds

    return parse_duration_seconds(value)


def _interval_token(value: str) -> str:
    return str(_duration_seconds(value)) if value.endswith(("s", "m", "h", "d")) else value


def _fractional_duration(value: str) -> float:
    if value.endswith(("s", "m", "h", "d")):
        return _duration_seconds(value)
    return float(value)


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
    from ..runtime.records import validate_group_name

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


_TOP_LEVEL_HELP: dict[str, str] = {
    "up": "Bring an existing Project up on this machine.",
    "down": "Disable new work and inspect the local Project drain.",
    "status": "Check whether this machine can accept new tasks.",
    "doctor": "Diagnose local problems and find safe repairs.",
    "ps": "Show a one-screen summary of GPUs, CPUs, and active Tasks.",
    "queue": "Show per-machine GPU occupancy and waiting queue order.",
    "history": "Show completed Tasks in this Project, newest first.",
    "run": "Submit a command or manifest with inferred defaults.",
    "clone": "Clone an existing Task into a new Task with optional overrides.",
    "logs": "View or stream logs for @last or a target Task.",
    "show": "Inspect one Task summary (--details for full evidence).",
    "why": "Diagnose why a Task is waiting, blocked, or failed.",
    "cancel": "Cancel one or more Tasks safely.",
    "retry": "Retry failed Tasks with or without a Group.",
    "wait": "Wait for one or more Tasks or a Group's current Tasks to finish.",
    "gpus": "View or set visible GPUs on this machine.",
    "cpus": "View or set CPU slot capacity on this machine.",
    "notify": "Configure Feishu notifications (global default or Project scope).",
    "use": "Save or inspect fallback Project context without initialization.",
    "completion": "Print shell tab-completion script for bash, zsh, or fish.",
    "project": "Create shared Projects, inspect status, configure Project policy, and manage enrollment.",
    "task": "List Tasks and manage dependencies or spillover availability.",
    "group": "Inspect Groups and control admission, dispatch, and workers.",
    "machine": "Inspect declared Project machines.",
    "agent": "Initialize and manage the local machine agent.",
    "admin": "Run Project metadata diagnostics, recovery, and upgrade operations.",
}


def _make_root_parser() -> _RootQexpArgumentParser:
    parser = _RootQexpArgumentParser(
        prog="qexp",
        description="Manage and monitor GPU/CPU experiment queues across projects.",
        epilog=(
            "Quick start: qexp agent init --machine NAME -> qexp project init PATH -> "
            "qexp project register PATH -> qexp run -- <command>. "
            "qexp use only saves local CLI context. Run `qexp help options` or `qexp --help-all` for expert global options."
        ),
    )
    parser.add_argument("--help-all", action=_HelpAllAction, help="Show all global options (also qexp help options).")
    parser.add_argument("--no-input", action="store_true", help="Disable interactive prompts.")
    parser.add_argument("-y", "--yes", action="store_true", help="Confirm supported non-interactive operations.")
    parser.add_argument("-p", "--project", help="Project directory or its .qexp control directory.")
    parser.add_argument(
        "--expect-machine",
        metavar="NAME",
        help=(
            "Verify the local identity as an identity assertion for ordinary commands "
            "(use --home-machine for task placement; does not remotely start an agent)."
        ),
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
    return parser


def build_parser(command: str | None = None) -> argparse.ArgumentParser:
    """Build the full tree for introspection, or only the requested command for dispatch."""
    from .command_parsers import _COMMAND_BUILDERS

    parser = _make_root_parser()
    visible_commands = ",".join(name for name in _COMMAND_BUILDERS if name != "__complete")
    commands = parser.add_subparsers(
        dest="command",
        required=True,
        metavar=f"{{{visible_commands}}}",
        parser_class=_QexpArgumentParser,
    )
    for name, build in _COMMAND_BUILDERS.items():
        if command is None or name == command:
            build(commands)
            if name in _ORDINARY_COMMANDS:
                _add_common_options(commands.choices[name])
    _add_common_options(parser, include_format=False)
    return parser


def build_fast_parser(raw_argv: list[str]) -> argparse.ArgumentParser:
    index = _root_command_index(raw_argv)
    if index < len(raw_argv) and (raw_argv[index] in _TOP_LEVEL_HELP or raw_argv[index] == "__complete"):
        return build_parser(raw_argv[index])
    if len(raw_argv) > 1 and raw_argv != ["help", "options"]:
        return build_parser()
    parser = _make_root_parser()
    parser.add_argument("command", choices=tuple(_TOP_LEVEL_HELP))
    return parser


def _parse_launch_handoff_timeout_argument(value: str) -> int | float:
    """Parse a launch timeout so malformed values become a specific ValueError."""
    text = value.strip()
    if not text:
        raise ValueError("--timeout requires a finite number from 1 through 300 seconds.")
    try:
        parsed: int | float = int(text, 10)
    except ValueError:
        try:
            parsed = float(text)
        except ValueError as exc:
            raise ValueError("--timeout must be a finite number from 1 through 300 seconds.") from exc
    from ..launch_policy import validate_launch_handoff_timeout_seconds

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
