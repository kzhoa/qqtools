"""Pure-stdlib declarative argparse grammar and fast-path builder for qexp."""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Final

from .spec import (
    CommandAudience,
    ContextKind,
    OutputMode,
    bind_command,
    finalize_leaf_epilogs,
    format_grouped_root_help,
    get_command_spec,
)

_PROJECT_CONFIG_SECTIONS: tuple[str, ...] = ("lease", "progress", "launch-handoff")
TASK_LIST_VIEW_PRESETS: dict[str, tuple[str, ...]] = {
    "default": ("task", "phase", "name", "group", "resources", "rank", "paused", "note"),
    "progress": ("task", "state", "overall-progress", "activity", "report-age", "location"),
    "placement": ("task", "state", "requested-gpus", "placement", "queue-rank", "paused", "location"),
    "overall": ("task", "state", "overall-progress", "location"),
}
TASK_LIST_FIELD_NAMES: tuple[str, ...] = (
    "task",
    "state",
    "phase",
    "name",
    "group",
    "resources",
    "requested-gpus",
    "placement",
    "queue-rank",
    "rank",
    "location",
    "claimed-machine",
    "paused",
    "updated",
    "dependency",
    "dependencies",
    "progress",
    "activity",
    "report-age",
    "overall-progress",
    "overall",
    "metrics",
    "eta",
    "reason",
    "note",
)
TASK_LIST_FIELDS: frozenset[str] = frozenset(TASK_LIST_FIELD_NAMES)
_DURATION_PATTERN = re.compile(r"^[0-9]+[smhd]?$", re.ASCII)
_FRACTIONAL_DURATION_PATTERN = re.compile(r"^([0-9]+(?:\.[0-9]+)?|\.[0-9]+)([smhd]?)$", re.ASCII)
_DURATION_MULTIPLIERS: dict[str, int] = {"s": 1, "m": 60, "h": 3600, "d": 86400}
_LOG_SIZE_PATTERN = re.compile(r"^([0-9]+)(K|M|G|KiB|MiB|GiB)?$", re.ASCII)
_LOG_SIZE_MULTIPLIERS: dict[str | None, int] = {
    None: 1,
    "K": 1024,
    "KiB": 1024,
    "M": 1024**2,
    "MiB": 1024**2,
    "G": 1024**3,
    "GiB": 1024**3,
}
_MIN_LOG_MAX_BYTES = 64 * 1024
_MAX_LOG_MAX_BYTES = 1024 * 1024 * 1024
_GROUP_NAME_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,64}\Z", re.ASCII)
_RESERVED_GROUP_NAMES: frozenset[str] = frozenset({"experiments", "qqtools_internal"})
_SIGNED_INT_PATTERN = re.compile(r"^[+-]?\d+\Z", re.ASCII)
_BLOCKED_ABBREV_OPTIONS: frozenset[str] = frozenset(
    {"--machine", "--project", "--format", "--json", "--runtime-root", "--machine-runtime-root"}
)
_SETUP_HANDLERS: frozenset[str] = frozenset({"init", "project_init", "project_register", "use"})
_NONFINITE_PATHS: frozenset[tuple[str, str]] = frozenset(
    {("agent", "run"), ("qexp", "logs"), ("qexp", "completion"), ("qexp", "__complete")}
)
_COMMON_VALUE_OPTIONS: frozenset[str] = frozenset(
    {"--project", "-p", "--expect-machine", "--runtime-root", "--machine-runtime-root", "--format"}
)
_INTERACTION_FLAGS: frozenset[str] = frozenset({"--no-input", "-y", "--yes"})
_CLONE_VALUE_OPTIONS: frozenset[str] = _COMMON_VALUE_OPTIONS | frozenset(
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
        "--idempotency-key",
        "--depends-on",
    }
)
_RUN_VALUE_OPTIONS: frozenset[str] = (_CLONE_VALUE_OPTIONS - {"--unset-env"}) | frozenset(
    {"-f", "--file", "--only", "--deps", "-n"}
)
_RUN_BOOL_FLAGS: frozenset[str] = _INTERACTION_FLAGS | frozenset(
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
_IGNORED_PROJECT_HANDLERS: frozenset[str] = frozenset(
    {
        "porcelain_gpus",
        "porcelain_cpus",
        "init",
        "project_init",
        "project_list",
        "project_register",
        "project_drain",
        "project_remove",
        "project_machine_retire",
        "admin_upgrade_advance",
        "completion",
        "__complete",
    }
)
_SETUP_ASSERTION_ERRORS: dict[str, str] = {
    "init": "qexp agent init accepts --machine NAME as setup naming; identity assertions are not valid here.",
    "project_register": (
        "qexp project register always uses this machine's name (see `qexp agent name`); "
        "identity assertions are not valid here."
    ),
    "project_init": "qexp project init does not accept a machine identity option.",
    "use": "qexp use does not accept a machine identity assertion.",
}


class _SubmissionParseError(RuntimeError):
    """An argparse error belonging to structured submission JSON output."""


class _JsonParseError(RuntimeError):
    """An argparse error belonging to another finite JSON invocation."""


_PARSE_ERROR_TYPE: ContextVar[type[RuntimeError] | None] = ContextVar("qexp_parse_error_type", default=None)


class _HelpAllAction(argparse.Action):
    """Print full root help including expert global options."""

    def __init__(
        self,
        option_strings: Sequence[str],
        dest: str = argparse.SUPPRESS,
        default: Any = argparse.SUPPRESS,
        help: str | None = None,
    ) -> None:
        super().__init__(option_strings=option_strings, dest=dest, default=default, nargs=0, help=help)

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        if isinstance(parser, _RootQexpArgumentParser):
            print(parser.format_help(include_expert=True), end="")
        else:
            parser.print_help()
        parser.exit()


_BOOL_SHORT_FLAGS: Final[frozenset[str]] = frozenset({"a", "h", "q", "w", "y"})
_FILE_VALUE_COMMANDS: Final[frozenset[str]] = frozenset({"run", "submit"})


def selector_kind(raw: str) -> str:
    """Classify a project selector as explicit filesystem ``path`` or ``bare`` name/id."""
    if "/" in raw or (os.altsep is not None and os.altsep in raw) or raw in {".", ".."}:
        return "path"
    return "bare"


def _check_short_cluster_for_project(token: str, *, f_is_value: bool = False) -> str | None:
    if not token.startswith("-") or token.startswith("--") or len(token) <= 2:
        return None
    if token.startswith("-p"):
        return None
    cluster = token[1:].split("=", 1)[0]
    for idx, ch in enumerate(cluster):
        if ch in _BOOL_SHORT_FLAGS or (ch == "f" and not f_is_value):
            continue
        if ch == "p":
            if idx > 0:
                return f"Clustered short option containing -p is not allowed: {token!r}; pass -p PATH separately."
            return None
        return None
    return None


def _reject_clustered_project_options(items: Sequence[str], *, stop_at_positional: bool = False) -> None:
    f_is_value = False
    if not stop_at_positional:
        root_idx = _root_command_index(items)
        cmd = items[root_idx] if root_idx < len(items) else None
        f_is_value = cmd in _FILE_VALUE_COMMANDS
    for token in items:
        if token == "--":
            return
        if stop_at_positional and not token.startswith("-"):
            return
        err = _check_short_cluster_for_project(token, f_is_value=f_is_value)
        if err is not None:
            raise ValueError(err)


def _is_root_short_bool_cluster(opt: str) -> bool:
    return len(opt) > 2 and opt.startswith("-") and not opt.startswith("--") and all(ch in {"y", "q"} for ch in opt[1:])


def _normalized_common_value(name: str, value: str) -> str:
    if name in {"--project", "-p"}:
        norm = os.path.normpath(os.path.abspath(value)).rstrip("/") or "/"
        if norm.endswith("/.qexp"):
            norm = norm[:-6] or "/"
        return norm
    if name in {"--runtime-root", "--machine-runtime-root"}:
        return os.path.normpath(os.path.abspath(os.path.expanduser(value))).rstrip("/") or "/"
    return value


def _root_command_index(argv: Sequence[str], start: int = 0) -> int:
    index = start
    while index < len(argv):
        option, equals, _ = argv[index].partition("=")
        if not option.startswith("-") or option == "--":
            break
        if (option in (_INTERACTION_FLAGS | {"--json"}) or _is_root_short_bool_cluster(option)) and not equals:
            index += 1
            continue
        if option.startswith("-p"):
            index += 1 if (option != "-p" or equals) else 2
            continue
        if not option.startswith("--"):
            break
        matches = [name for name in _COMMON_VALUE_OPTIONS if name.startswith(option)]
        if option not in _COMMON_VALUE_OPTIONS and len(matches) != 1:
            break
        index += 1 if equals else 2
    return index


def _split_run_argv(argv: Sequence[str]) -> tuple[list[str], list[str]]:
    items = list(argv)
    index = _root_command_index(items)
    if items[index : index + 1] != ["run"]:
        return items, []
    cur = index + 1
    while cur < len(items):
        tok = items[cur]
        if tok == "--" or not tok.startswith("-") or tok == "-":
            return items[:cur], items[cur:]
        if tok.startswith("-e") and tok != "-e":
            cur += 1
            continue
        head, eq, _ = tok.partition("=")
        if head in _RUN_BOOL_FLAGS:
            cur += 1
        elif head in _RUN_VALUE_OPTIONS:
            cur += 1 if eq else 2
        else:
            cur += 1
    return items, []


def _split_clone_argv(argv: Sequence[str]) -> tuple[list[str], list[str]]:
    items = list(argv)
    index = _root_command_index(items)
    if items[index : index + 1] != ["clone"]:
        return items, []
    cur = index + 1
    while cur < len(items):
        tok = items[cur]
        if tok == "--":
            return items[:cur], items[cur:]
        if (tok.startswith("-e") and tok != "-e") or (tok.startswith("-p") and tok != "-p"):
            cur += 1
            continue
        head, eq, _ = tok.partition("=")
        cur += (1 if eq else 2) if head in _CLONE_VALUE_OPTIONS else 1
    return items, []


def _split_complete_argv(argv: Sequence[str]) -> tuple[list[str], list[str]]:
    """Split ``qexp ... __complete ... -- <words...>`` so shell words stay opaque."""
    items = list(argv)
    index = _root_command_index(items)
    if items[index : index + 1] != ["__complete"]:
        return items, []
    cur = index + 1
    while cur < len(items):
        tok = items[cur]
        if tok == "--":
            return items[:cur], items[cur:]
        if tok in {"--shell", "--cword"}:
            cur += 2
        else:
            cur += 1
    return items, []


def _split_ordinary_argv(argv: Sequence[str]) -> tuple[list[str], list[str]]:
    """Split ordinary command argv at the first ``--`` end-of-options separator."""
    items = list(argv)
    try:
        sep = items.index("--")
    except ValueError:
        return items, []
    return items[:sep], items[sep:]


def _cli_arguments(argv: Sequence[str]) -> list[str]:
    items = list(argv)
    index = _root_command_index(items)
    if items[index : index + 1] == ["run"]:
        return _split_run_argv(items)[0]
    if items[index : index + 1] == ["clone"]:
        return _split_clone_argv(items)[0]
    if items[index : index + 1] == ["__complete"]:
        return _split_complete_argv(items)[0]
    return _split_ordinary_argv(items)[0]


def _common_option_conflict(argv: Sequence[str]) -> str | None:
    values: dict[str, str] = {}
    items = _cli_arguments(argv)
    index = 0
    while index < len(items):
        token = items[index]
        name = token.split("=", 1)[0]
        if name.startswith("-p") and name != "-p":
            name, token = "-p", "-p=" + token[2:]
        if name.startswith("--") and len(name) > 2:
            if "--expect-machine".startswith(name):
                name = "--expect-machine"
            elif (name.startswith("--runtime-") and "--runtime-root".startswith(name)) or (
                name.startswith("--machine-") and "--machine-runtime-root".startswith(name)
            ):
                name = "--machine-runtime-root"
            elif name in {"--runtime-root", "--machine-runtime-root"}:
                name = "--machine-runtime-root"
        if name == "--json":
            prev = values.get("--format")
            if prev is not None and prev != "json":
                return f"conflicting values for --format: {prev!r} and 'json'."
            values["--format"] = "json"
            index += 1
            continue
        if name not in _COMMON_VALUE_OPTIONS and name != "--machine":
            index += 1
            continue
        if "=" in token:
            value = token.split("=", 1)[1]
        elif index + 1 < len(items):
            value = items[index + 1]
            index += 1
        else:
            index += 1
            continue
        if name == "-p":
            key = "--project"
        elif name in {"--runtime-root", "--machine-runtime-root"}:
            key = "--machine-runtime-root"
        else:
            key = name
        prev = values.get(key)
        if prev is not None and prev != value:
            root = _root_command_index(items)
            conflict = (key == "--project" and selector_kind(prev) != selector_kind(value)) or _normalized_common_value(
                name, prev
            ) != _normalized_common_value(name, value)
            if conflict:
                if key == "--project" and items[root : root + 1] == ["status"]:
                    return "Conflicting project selectors; pass -p PATH once."
                return f"conflicting values for {key}: {prev!r} and {value!r}."
        values[key] = value
        index += 1
    return None


def _rewrite_json_alias(prefix: list[str]) -> list[str]:
    seen_format: str | None = None
    rewritten: list[str] = []
    index = 0
    while index < len(prefix):
        tok = prefix[index]
        if tok == "--json":
            if seen_format is not None and seen_format != "json":
                raise ValueError(f"conflicting values for --format: {seen_format!r} and 'json'.")
            seen_format = "json"
            rewritten.extend(["--format", "json"])
        elif tok == "--format" and index + 1 < len(prefix):
            val = prefix[index + 1]
            if seen_format is not None and seen_format != val:
                raise ValueError(f"conflicting values for --format: {seen_format!r} and {val!r}.")
            seen_format = val
            rewritten.extend([tok, val])
            index += 1
        elif tok.startswith("--format="):
            val = tok.split("=", 1)[1]
            if seen_format is not None and seen_format != val:
                raise ValueError(f"conflicting values for --format: {seen_format!r} and {val!r}.")
            seen_format = val
            rewritten.append(tok)
        else:
            rewritten.append(tok)
        index += 1
    return rewritten


def preprocess_argv(argv: Sequence[str]) -> list[str]:
    """Normalize argv: help-all rewrite, --json alias, and opaque/implicit payload splitting."""
    raw = list(argv)
    if raw == ["help", "options"]:
        return ["--help-all"]
    _reject_clustered_project_options(raw, stop_at_positional=True)
    _reject_clustered_project_options(_cli_arguments(raw), stop_at_positional=False)
    conflict = _common_option_conflict(raw)
    if conflict is not None:
        raise ValueError(conflict)
    complete_prefix, complete_payload = _split_complete_argv(raw)
    if complete_payload:
        return [*_rewrite_json_alias(complete_prefix), *complete_payload]
    run_prefix, run_payload = _split_run_argv(raw)
    clone_prefix, clone_payload = _split_clone_argv(raw)
    if clone_payload:
        return [*_rewrite_json_alias(clone_prefix), *clone_payload]
    if run_payload:
        payload = run_payload if run_payload[0] == "--" else ["--", *run_payload]
        return [*_rewrite_json_alias(run_prefix), *payload]
    ordinary_prefix, ordinary_suffix = _split_ordinary_argv(raw)
    if ordinary_suffix:
        return [*_rewrite_json_alias(ordinary_prefix), *ordinary_suffix]
    return _rewrite_json_alias(raw)


def _ignores_project(handler: str) -> bool:
    return handler.startswith("agent_") or handler in _IGNORED_PROJECT_HANDLERS


@contextmanager
def parse_error_mode(argv: Sequence[str]) -> Iterator[None]:
    """Route argparse failures to structured JSON error types when JSON output is requested."""
    prefix = _cli_arguments(argv)
    wants_json = any(
        item in {"--format=json", "--json"}
        or (item == "--format" and idx + 1 < len(prefix) and prefix[idx + 1] == "json")
        for idx, item in enumerate(prefix)
    )
    error_type: type[RuntimeError] | None = None
    if wants_json:
        root_idx = _root_command_index(argv)
        error_type = (
            _SubmissionParseError if list(argv[root_idx : root_idx + 1]) in (["run"], ["clone"]) else _JsonParseError
        )
    token = _PARSE_ERROR_TYPE.set(error_type)
    try:
        yield
    finally:
        _PARSE_ERROR_TYPE.reset(token)


class QexpArgumentParser(argparse.ArgumentParser):
    """ArgumentParser enforcing non-abbreviated ``--machine``/``--project`` and qexp argv rules."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("allow_abbrev", False)
        super().__init__(*args, **kwargs)

    def _get_option_tuples(self, option_string: str) -> list[tuple[Any, ...]]:
        head = option_string.split("=", 1)[0]
        if head in _BLOCKED_ABBREV_OPTIONS:
            return []
        if head.startswith("--") and len(head) > 2 and any(b.startswith(head) for b in _BLOCKED_ABBREV_OPTIONS):
            return []
        return [item for item in super()._get_option_tuples(option_string) if item[1] not in _BLOCKED_ABBREV_OPTIONS]

    def error(self, message: str) -> None:
        error_type = _PARSE_ERROR_TYPE.get()
        if error_type is not None:
            raise error_type(message)
        super().error(message)

    def parse_args(
        self, args: Sequence[str] | None = None, namespace: argparse.Namespace | None = None
    ) -> argparse.Namespace:
        raw = list(sys.argv[1:] if args is None else args)
        try:
            normalized = preprocess_argv(raw)
        except ValueError as exc:
            self.error(str(exc))
        raw_explicit_format = any(
            item in {"--json", "--format"} or item.startswith("--format=") for item in _cli_arguments(raw)
        )
        clone_prefix, clone_payload = _split_clone_argv(normalized)
        parsed, unknown = super().parse_known_args(clone_prefix if clone_payload else normalized, namespace)
        if clone_payload:
            if clone_payload == ["--"]:
                self.error("clone requires a command after '--'.")
            parsed.argv = clone_payload
        if unknown:
            self.error(f"unrecognized arguments: {' '.join(unknown)}")
        spec = get_command_spec(parsed)
        handler = spec.handler if spec is not None else ""
        if getattr(parsed, "project", None) is not None and _ignores_project(handler):
            self.error(f"{getattr(parsed, 'command', handler)} does not accept --project.")
        json_flag = bool(getattr(parsed, "json_flag", False))
        has_format = hasattr(parsed, "format")
        parsed.explicit_format = raw_explicit_format or has_format or json_flag
        if json_flag:
            parsed.format = "json"
        elif not has_format:
            parsed.format = "human"
        if parsed.explicit_format:
            command_label = getattr(parsed, "command", handler)
            if spec is not None and OutputMode.FINITE not in spec.modes:
                self.error(f"{command_label} does not accept --format or --json.")
            if getattr(parsed, "watch", False):
                self.error(f"{command_label} --watch does not accept --format or --json.")
        if getattr(parsed, "expect_machine", None) is not None and handler in _SETUP_ASSERTION_ERRORS:
            self.error(_SETUP_ASSERTION_ERRORS[handler])
        return parsed


class _RootQexpArgumentParser(QexpArgumentParser):
    def format_help(self, *, include_expert: bool = False) -> str:
        return format_grouped_root_help(self, include_expert=include_expert)


def _add_output_format(parser: argparse.ArgumentParser) -> None:
    if "--format" not in parser._option_string_actions:
        parser.add_argument(
            "--format", choices=("human", "json"), default=argparse.SUPPRESS, help="Output format (human or json)."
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
    spec = get_command_spec(parser)
    handler = spec.handler if spec is not None else ""
    if (
        not (_ignores_project(handler) or parser.prog.startswith("qexp agent"))
        and "--project" not in parser._option_string_actions
        and "-p" not in parser._option_string_actions
    ):
        parser.add_argument(
            "-p", "--project", default=argparse.SUPPRESS, help="Project directory or its .qexp control directory."
        )
    for opt in ("--runtime-root", "--machine-runtime-root"):
        if opt not in parser._option_string_actions:
            parser.add_argument(opt, dest="machine_runtime_root", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    if handler not in _SETUP_HANDLERS and "--expect-machine" not in parser._option_string_actions:
        parser.add_argument("--expect-machine", metavar="NAME", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    tail = parser.prog.rsplit(" ", 2)[-2:]
    if include_format and not (len(tail) == 2 and (tail[0], tail[1]) in _NONFINITE_PATHS):
        _add_output_format(parser)
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            desc = {choice.dest: choice.help for choice in action._choices_actions}
            for name, child in action.choices.items():
                if not child.description:
                    child.description = desc.get(name)
                _add_common_options(child, include_format=include_format)


def _leaf(
    sub: argparse._SubParsersAction[Any],
    name: str,
    help_text: str,
    *,
    handler: str,
    context: ContextKind,
    output_kinds: str | Iterable[str] = (),
    modes: OutputMode | Iterable[OutputMode] = OutputMode.FINITE,
    audience: CommandAudience = CommandAudience.NORMAL,
    add_format: bool = True,
    **kwargs: Any,
) -> argparse.ArgumentParser:
    parser = sub.add_parser(name, help=help_text, **kwargs)
    if add_format:
        _add_output_format(parser)
    return bind_command(
        parser, handler=handler, context=context, modes=modes, output_kinds=output_kinds, audience=audience
    )


def _add_no_input(p: argparse.ArgumentParser, help_text: str = "Disable interactive prompts.") -> None:
    p.add_argument("--no-input", action="store_true", default=argparse.SUPPRESS, help=help_text)


def _add_yes(p: argparse.ArgumentParser, help_text: str, *, short: bool = True) -> None:
    opts = ("-y", "--yes") if short else ("--yes",)
    p.add_argument(*opts, action="store_true", default=argparse.SUPPRESS, help=help_text)


def _add_details(p: argparse.ArgumentParser, help_text: str = "Show full human-readable evidence.") -> None:
    p.add_argument("--details", action="store_true", help=help_text)


def _add_dry_run(p: argparse.ArgumentParser, help_text: str = "Preview changes without mutating records.") -> None:
    p.add_argument("--dry-run", action="store_true", help=help_text)


def _add_live_progress_pair(p: argparse.ArgumentParser, dest: str, true_help: str, false_help: str) -> None:
    grp = p.add_mutually_exclusive_group()
    grp.add_argument("--live-progress", dest=dest, action="store_true", help=true_help)
    grp.add_argument("--no-live-progress", dest=dest, action="store_false", help=false_help)


def _duration_seconds(value: str) -> int:
    text = value.strip()
    if _DURATION_PATTERN.fullmatch(text) is None:
        raise argparse.ArgumentTypeError(
            "duration must be a non-negative integer optionally followed by s, m, h, or d."
        )
    return int(text[:-1], 10) * _DURATION_MULTIPLIERS[text[-1]] if text[-1] in _DURATION_MULTIPLIERS else int(text, 10)


def _fractional_duration(value: str) -> float:
    text = value.strip()
    match = _FRACTIONAL_DURATION_PATTERN.fullmatch(text)
    if match is not None:
        num = float(match.group(1))
        suffix = match.group(2)
        parsed = num * _DURATION_MULTIPLIERS[suffix] if suffix else num
    else:
        try:
            parsed = float(text)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                "duration must be a finite number of seconds optionally followed by s, m, h, or d."
            ) from exc
    if not math.isfinite(parsed):
        raise argparse.ArgumentTypeError(
            "duration must be a finite number of seconds optionally followed by s, m, h, or d."
        )
    return parsed


def _nonnegative_fractional_duration(value: str) -> float:
    parsed = _fractional_duration(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError(
            "duration must be a non-negative finite number of seconds optionally followed by s, m, h, or d."
        )
    return parsed


def _positive_fractional_duration(value: str) -> float:
    parsed = _fractional_duration(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError(
            "duration must be a positive finite number of seconds optionally followed by s, m, h, or d."
        )
    return parsed


def _positive_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("value must be a positive finite number.") from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive finite number.")
    return parsed


def _idle_job_gpu_ids(value: str) -> tuple[int, ...]:
    if not value or any(_SIGNED_INT_PATTERN.fullmatch(item) is None for item in value.split(",")):
        raise argparse.ArgumentTypeError("--gpu-ids must be a comma-separated list of signed integers.")
    return tuple(int(item, 10) for item in value.split(","))


def _group_name(value: str) -> str:
    if not value or len(value) > 64 or _GROUP_NAME_PATTERN.fullmatch(value) is None:
        raise argparse.ArgumentTypeError("group must be a non-empty identifier of at most 64 characters.")
    if value[0] in ".-" or ".." in value or value in _RESERVED_GROUP_NAMES:
        raise argparse.ArgumentTypeError(f"group name {value!r} is reserved or invalid.")
    return value


def _positive_int(value: str) -> int:
    try:
        parsed = int(value, 10)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("value must be a positive integer.") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be a positive integer.")
    return parsed


def _bounded_work_items_int(value: str) -> int:
    parsed = _positive_int(value)
    if parsed > 64:
        raise argparse.ArgumentTypeError("value must be between 1 and 64.")
    return parsed


def _non_empty_task_id(value: str) -> str:
    text = value.strip()
    if not text:
        raise argparse.ArgumentTypeError("task-id must be a non-empty identifier.")
    return text


class _SingleValueAction(argparse.Action):
    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        if getattr(namespace, self.dest, None) is not None:
            flag = option_string or "/".join(self.option_strings) or self.dest
            parser.error(f"{flag} may only be specified once.")
        setattr(namespace, self.dest, values)


def _nonnegative_int(raw: str) -> int:
    try:
        value = int(raw, 10)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid non-negative integer value: {raw!r}") from exc
    if value < 0:
        raise argparse.ArgumentTypeError("value must be >= 0")
    return value


def _parse_log_size(value: str) -> int:
    match = _LOG_SIZE_PATTERN.fullmatch(value)
    if match is None:
        raise argparse.ArgumentTypeError(
            "log size must be decimal bytes or an integer followed by K, M, G, KiB, MiB, or GiB"
        )
    size = int(match.group(1), 10) * _LOG_SIZE_MULTIPLIERS[match.group(2)]
    if not _MIN_LOG_MAX_BYTES <= size <= _MAX_LOG_MAX_BYTES:
        raise argparse.ArgumentTypeError(
            f"log size must be between {_MIN_LOG_MAX_BYTES} and {_MAX_LOG_MAX_BYTES} bytes"
        )
    return size


def _gpu_limit_gpus(value: str) -> int | str:
    if value == "unlimited":
        return value
    try:
        parsed = int(value, 10)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("gpu-limit-gpus must be a positive integer or 'unlimited'.") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("gpu-limit-gpus must be a positive integer or 'unlimited'.")
    return parsed


def _add_project_parser(commands: argparse._SubParsersAction[Any]) -> None:
    project = commands.add_parser(
        "project",
        help="Create shared Projects, inspect status, configure Project policy, and manage enrollment.",
        description="Project commands manage shared truth, configuration, status, and machine enrollment.",
    )
    sub = project.add_subparsers(dest="project_action", required=True)
    p_init = sub.add_parser("init", help="Create shared Project truth without enrollment.")
    p_init.add_argument("path", nargs="?", help="Project directory path (defaults to current directory).")
    _add_output_format(p_init)
    bind_command(
        p_init,
        handler="project_init",
        context=ContextKind.SETUP,
        modes=OutputMode.FINITE,
        output_kinds="project-operation",
    )

    reg = sub.add_parser(
        "register",
        help="Enroll explicit Projects or saved inventory entries under this machine's name.",
        description="Enroll explicit Projects or saved inventory entries under this MachineRuntime's machine name.",
    )
    reg.add_argument("paths", nargs="*", help="Project directories or .qexp roots to register.")
    reg.add_argument("--from-pool", action="store_true", help="Register Projects in the local saved inventory pool.")
    reg.add_argument(
        "--adopt-existing", action="store_true", help="Replace a prior ineligible registration for this machine."
    )
    _add_output_format(reg)
    bind_command(
        reg,
        handler="project_register",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds="project-register",
    )

    p_list = sub.add_parser("list", help="List local Project registrations.")
    _add_details(p_list, "Show registry and inventory details.")
    _add_output_format(p_list)
    bind_command(
        p_list,
        handler="project_list",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds="project-list",
    )

    drain = sub.add_parser("drain", help="Service terminal cleanup on a disabled local binding.")
    drain.add_argument("path", metavar="PATH", help="Project directory or its .qexp control directory.")
    drain.add_argument("--wait", action="store_true", help="Continue servicing cleanup until drained or timed out.")
    drain.add_argument(
        "--timeout",
        type=_nonnegative_fractional_duration,
        default=None,
        help="Maximum wait duration (e.g. 30s, 5m, 1.5s; default: 30s when --wait is set).",
    )
    _add_output_format(drain)
    bind_command(
        drain,
        handler="project_drain",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds="project-operation",
    )

    for act in ("enable", "disable", "remove"):
        sel = sub.add_parser(act, help=f"{act.capitalize()} a Project registration.")
        if act == "remove":
            sel.add_argument("selector", help="Registered Project ID or path.")
        else:
            sel.add_argument("selector", nargs="?", help="Project ID, path, or directory name.")
            _add_no_input(sel)
        if act == "enable":
            _add_yes(sel, "Confirm renewal.", short=False)
        _add_output_format(sel)
        bind_command(
            sel,
            handler=f"project_{act}",
            context=ContextKind.MACHINE,
            modes=OutputMode.FINITE,
            output_kinds="project-operation",
        )

    p_status = _leaf(
        sub,
        "status",
        "Show a bounded Project overview and next actions.",
        handler="status",
        context=ContextKind.PROJECT_READ,
        output_kinds="status",
    )
    _add_details(p_status)
    _add_common_options(p_status)

    cfg = sub.add_parser("config", help="Inspect or set typed Project configuration.")
    cfg_sub = cfg.add_subparsers(dest="config_action", required=True)
    cfg_show = _leaf(
        cfg_sub,
        "show",
        "Show all Project sections or one typed section.",
        handler="config_show",
        context=ContextKind.PROJECT_READ,
        output_kinds="config",
    )
    _add_details(cfg_show)
    cfg_show.add_argument("section", nargs="?", choices=_PROJECT_CONFIG_SECTIONS, help="Configuration section name.")

    cfg_set = _leaf(
        cfg_sub,
        "set",
        "Set typed options in one configuration section.",
        handler="config_set",
        context=ContextKind.PROJECT_WRITE,
        output_kinds="config",
    )
    cfg_set.add_argument("section", choices=_PROJECT_CONFIG_SECTIONS, help="Configuration section name to update.")
    cfg_set.add_argument(
        "--interval", dest="interval_seconds", type=_positive_fractional_duration, help="Polling interval (s)."
    )
    cfg_set.add_argument(
        "--timeout", dest="timeout_seconds", type=_positive_fractional_duration, help="Request timeout (s)."
    )
    cfg_set.add_argument("--ttl", dest="ttl_seconds", type=_duration_seconds, help="Claim lease TTL (s).")
    cfg_set.add_argument(
        "--renew-interval",
        dest="renew_interval_seconds",
        type=_positive_fractional_duration,
        help="Lease renewal interval (s).",
    )
    cfg_set.add_argument(
        "--max-clock-skew",
        dest="max_clock_skew_seconds",
        type=_nonnegative_fractional_duration,
        help="Max tolerated clock skew (s).",
    )
    cfg_set.add_argument(
        "--clock-observation-max-age",
        dest="clock_observation_max_age_seconds",
        type=_positive_fractional_duration,
        help="Max clock observation age (s).",
    )
    cfg_set.add_argument(
        "--clock-provider-margin",
        dest="clock_provider_margin_seconds",
        type=_nonnegative_fractional_duration,
        help="Clock provider margin (s).",
    )
    cfg_set.add_argument("--clock-provider-priority", help="Ordered priority list of clock providers.")
    cfg_set.add_argument(
        "--renewal-commit-margin",
        dest="renewal_commit_margin_seconds",
        type=_nonnegative_fractional_duration,
        help="Renewal commit safety margin (s).",
    )

    cfg_reset = _leaf(
        cfg_sub,
        "reset",
        "Reset one typed configuration override.",
        handler="config_reset",
        context=ContextKind.PROJECT_WRITE,
        output_kinds="config",
    )
    cfg_reset.add_argument("section", choices=_PROJECT_CONFIG_SECTIONS, help="Configuration section name to reset.")
    _add_common_options(cfg)


def _add_up_parser(commands: argparse._SubParsersAction[Any]) -> None:
    up = _leaf(
        commands,
        "up",
        "Bring a Project up on this machine (pass --init to create one).",
        handler="porcelain_up",
        context=ContextKind.SETUP,
        output_kinds="project-up",
        add_format=False,
    )
    up.add_argument("path", metavar="PATH", nargs="?", help="Project path, ID, or unique local Project name.")
    up.add_argument("--init", action="store_true", help="Initialize shared Project truth if no .qexp directory exists.")
    up.add_argument("--machine", dest="up_machine", metavar="NAME", help="Choose the Project registration name.")
    _add_yes(up, "Confirm bringing Project up.")
    _add_no_input(up, "Disable interactive confirmation.")
    up.add_argument("--adopt-existing", action="store_true", help="Authorize adoption of an inactive registration.")


def _add_down_parser(commands: argparse._SubParsersAction[Any]) -> None:
    down = _leaf(
        commands,
        "down",
        "Disable new work and inspect the local Project drain.",
        handler="porcelain_down",
        context=ContextKind.SETUP,
        output_kinds="project-down",
        add_format=False,
    )
    down.add_argument("path", metavar="PATH", nargs="?", help="Project path, ID, or unique local Project name.")
    down.add_argument("--wait", action="store_true", help="Wait up to 30 seconds for local work to drain.")
    down.add_argument(
        "--stop-agent", action="store_true", help="Stop the agent after verifying the machine is drained."
    )
    _add_yes(down, "Skip optional prompts.")
    _add_no_input(down)


def _add_status_parser(commands: argparse._SubParsersAction[Any]) -> None:
    st = _leaf(
        commands,
        "status",
        "Check whether this machine can accept new tasks.",
        handler="porcelain_status",
        context=ContextKind.MACHINE,
        output_kinds="machine-status",
        add_format=False,
    )
    st.add_argument("--check", action="store_true", help="Exit 1 unless ready without required intervention.")
    _add_details(st, "Expand local observations without probing shared directories.")


def _add_doctor_parser(commands: argparse._SubParsersAction[Any]) -> None:
    doc = _leaf(
        commands,
        "doctor",
        "Diagnose local problems and find safe repairs.",
        handler="porcelain_doctor",
        context=ContextKind.SETUP,
        output_kinds=("project-doctor", "machine-doctor"),
        add_format=False,
    )
    _add_details(doc, "Show diagnostic evidence and scope.")
    doc.add_argument("path", metavar="PATH", nargs="?", help="Project path, ID, or unique local Project name.")
    doc.add_argument("--fix", action="store_true", help="Offer a guarded repair in an interactive session.")
    _add_yes(doc, "Confirm only a repair confined to an explicitly selected Project on this terminal.")
    _add_no_input(doc, "Disable interactive repair.")


def _add_ps_parser(commands: argparse._SubParsersAction[Any]) -> None:
    ps = _leaf(
        commands,
        "ps",
        "Show a one-screen summary of GPUs, CPUs, and active Tasks.",
        handler="porcelain_ps",
        context=ContextKind.PROJECT_READ,
        modes=(OutputMode.FINITE, OutputMode.CONTINUOUS),
        output_kinds="summary",
    )
    ps.add_argument("-a", "--all", action="store_true", help="Summarize all registered Projects on this machine.")
    ps.add_argument("-w", "--watch", action="store_true", help="Continuously refresh the terminal overview.")
    _add_details(ps, "Include project metadata and extra diagnostics.")
    ps.add_argument("--group", type=_group_name, default=None, help="Filter summary by Group name.")
    ps.add_argument("--limit", type=_positive_int, default=None, help="Projects per page when --all is set (1-16).")
    ps.add_argument("--cursor", default=None, help="Opaque continuation cursor for --all Project paging.")
    ps.add_argument(
        "--interval",
        type=_positive_fractional_duration,
        default=None,
        help="Refresh interval when --watch is set.",
    )
    _add_no_input(ps, "Disable interactive TTY bootstrap prompts.")


def _add_queue_parser(commands: argparse._SubParsersAction[Any]) -> None:
    q = _leaf(
        commands,
        "queue",
        "Show per-machine GPU occupancy and waiting queue order.",
        description="Show per-machine GPU occupancy and waiting queue order.",
        handler="porcelain_queue",
        context=ContextKind.PROJECT_READ,
        modes=(OutputMode.FINITE, OutputMode.CONTINUOUS),
        output_kinds="queue",
    )
    q.add_argument(
        "--timeout",
        type=_positive_fractional_duration,
        default=2.0,
        metavar="DURATION",
        help="Time budget per queue snapshot, including each watch refresh (default: 2s).",
    )
    q.add_argument("--worker", metavar="NAME", default=None, help="Filter queue view to one registered worker.")
    q.add_argument("--group", type=_group_name, default=None, help="Filter waiting Tasks by Group name.")
    q.add_argument("-w", "--watch", action="store_true", help="Continuously refresh the terminal queue view.")
    q.add_argument(
        "--interval",
        dest="interval_seconds",
        metavar="DURATION",
        type=_positive_fractional_duration,
        default=None,
        help="Refresh interval (default: 2).",
    )
    _add_details(q, "Include routing, cursor, and raw GPU slot details in human output.")


def _add_history_parser(commands: argparse._SubParsersAction[Any]) -> None:
    h = _leaf(
        commands,
        "history",
        "Show completed Tasks in this Project, newest first.",
        handler="porcelain_history",
        context=ContextKind.PROJECT_READ,
        output_kinds="history",
    )
    h.add_argument(
        "--phase", choices=("succeeded", "failed", "cancelled"), default=None, help="Filter by terminal phase."
    )
    h.add_argument("--group", type=_group_name, default=None, help="Filter history by Group name.")
    h.add_argument("--page-size", type=_positive_int, default=None, help="Tasks per page, 1..1000 (default: 20).")
    h.add_argument("--cursor", default=None, help="Opaque continuation cursor from a previous page.")
    _add_no_input(h, "Disable interactive TTY bootstrap prompts.")


def _add_submission_options(parser: argparse.ArgumentParser, *, is_clone: bool) -> None:
    basic = parser.add_argument_group("Basic Options")
    advanced = parser.add_argument_group("Advanced Options")
    basic.add_argument(
        "-p", "--project", dest="project", default=argparse.SUPPRESS, help="Project directory or .qexp root."
    )
    if is_clone:
        basic.add_argument("--name", default=None, help="Task name (inherits source Task name if omitted).")
        basic.add_argument(
            "-e",
            "--env",
            dest="env_assignments",
            action="append",
            default=None,
            metavar="KEY=VALUE",
            help="Set/override env var.",
        )
        basic.add_argument(
            "--unset-env",
            dest="unset_env",
            action="append",
            default=None,
            metavar="KEY",
            help="Remove inherited env var.",
        )
        grp = basic.add_mutually_exclusive_group()
        grp.add_argument("--group", default=None, help="Group name to attach cloned Task to.")
        grp.add_argument("--no-group", action="store_true", help="Detach cloned Task from source Group.")
    else:
        basic.add_argument(
            "-f",
            "--file",
            dest="manifest_file",
            action=_SingleValueAction,
            default=None,
            help="YAML/JSON batch submission manifest path.",
        )
        basic.add_argument(
            "--only",
            dest="only",
            action="append",
            default=None,
            metavar="KEY_GLOB",
            help="Filter manifest Tasks by key glob.",
        )
        basic.add_argument(
            "--deps",
            dest="deps",
            choices=("fail", "include", "ignore"),
            default=None,
            help="Handle excluded depends_on_keys.",
        )
        basic.add_argument("-n", "--name", help="Human-readable Task name (derived from CMD if omitted).")
        basic.add_argument(
            "-e",
            "--env",
            dest="env_assignments",
            action="append",
            default=None,
            metavar="KEY=VALUE",
            help="Environment variable for Task.",
        )
        basic.add_argument("--group", help="Group name to attach submitted Task(s) to.")

    basic.add_argument("--workers", default=None, help="Group Worker Set (<m1,m2> or @all).")
    basic.add_argument(
        "--worker",
        dest="placement_workers",
        action="append",
        default=None,
        metavar="MACHINE",
        help="Restrict placement to MACHINE.",
    )
    basic.add_argument("--front", action="store_true", help="Place Task(s) at the front of the Project logical queue.")
    basic.add_argument("--expedite", action="store_true", help="Mark submitted Task(s) as expedited.")
    basic.add_argument("--gpus", type=int, default=None, help="Number of GPUs requested per Task.")
    basic.add_argument("--cpus", type=int, default=None, help="Number of CPU slots requested.")
    basic.add_argument("--cpu", action="store_true", help="Run on the CPU lane with 1 CPU slot and 0 GPUs.")
    basic.add_argument(
        "--depends-on", action="append", default=None, metavar="TARGET", help="Upstream dependency (repeatable)."
    )
    basic.add_argument("--cwd", default=None, help="Working directory for the Task(s).")
    _add_dry_run(basic, "Validate and preview without writing.")
    basic.add_argument("-q", "--quiet", action="store_true", help="Print only committed Task ID(s) to stdout.")

    advanced.add_argument("--idempotency-key", metavar="KEY", help="Client key to deduplicate retried submissions.")
    advanced.add_argument("--no-activate", action="store_true", help="Submit without activating the local agent.")
    _add_no_input(advanced, "Disable interactive TTY bootstrap prompts.")
    _add_live_progress_pair(advanced, "live_progress_override", "Enable live progress.", "Disable live progress.")
    env_inh = advanced.add_mutually_exclusive_group()
    env_inh.add_argument(
        "--no-inherit-env",
        dest="inherit_env",
        action="store_const",
        const="none",
        help="Skip submitter environment capture (executing agent environment remains the base).",
    )
    env_inh.add_argument(
        "--inherit-local-env",
        dest="inherit_env",
        action="store_const",
        const="local",
        help="Apply local toolchain variables remotely.",
    )
    parser.set_defaults(live_progress_override=None, inherit_env=None if is_clone else "auto")


def _add_run_parser(commands: argparse._SubParsersAction[Any]) -> None:
    p = _leaf(
        commands,
        "run",
        "Submit a command or manifest with inferred defaults.",
        description="Submit a command or manifest using the verified local identity.\nqexp does not remotely start a target agent.",
        handler="porcelain_run",
        context=ContextKind.PROJECT_WRITE,
        modes=(OutputMode.FINITE, OutputMode.RAW),
        output_kinds="submission",
    )
    _add_submission_options(p, is_clone=False)
    p.add_argument("argv", nargs=argparse.REMAINDER, help="Command to execute (with or without --).")


def _add_clone_parser(commands: argparse._SubParsersAction[Any]) -> None:
    p = _leaf(
        commands,
        "clone",
        "Clone an existing Task into a new Task with optional overrides.",
        description="Fork an existing Task into a new Task with inherited defaults.\nPass -- NEW_COMMAND... to override command.",
        handler="porcelain_clone",
        context=ContextKind.PROJECT_WRITE,
        modes=(OutputMode.FINITE, OutputMode.RAW),
        output_kinds="submission",
    )
    p.add_argument("target", metavar="TARGET", help="Source Task ID, proven-unique prefix, or @last.")
    _add_submission_options(p, is_clone=True)
    p.set_defaults(argv=[])


def _add_logs_parser(commands: argparse._SubParsersAction[Any]) -> None:
    p = _leaf(
        commands,
        "logs",
        "View or stream logs for @last or a target Task.",
        handler="porcelain_logs",
        context=ContextKind.PROJECT_READ,
        modes=(OutputMode.RAW, OutputMode.CONTINUOUS),
        add_format=False,
    )
    p.add_argument("target", nargs="?", default=None, help="Task selector (@last, ID, prefix, or name).")
    p.add_argument("-f", "--follow", action="store_true", help="Stream logs until terminal state.")
    p.add_argument("--follow-retries", action="store_true", help="Keep waiting for later retry Attempts.")
    p.add_argument("-n", "--tail", default=None, help="Number of trailing lines to display.")
    p.add_argument("--attempt", type=_positive_int, default=None, help="Specific Attempt number (1-based).")
    p.add_argument(
        "--interval",
        type=_positive_fractional_duration,
        default=None,
        help="Polling interval when --follow is set.",
    )
    _add_no_input(p, "Fail deterministically instead of prompting.")


def _add_show_parser(commands: argparse._SubParsersAction[Any]) -> None:
    p = _leaf(
        commands,
        "show",
        "Inspect one Task summary (--details for full evidence).",
        handler="porcelain_show",
        context=ContextKind.PROJECT_READ,
        modes=(OutputMode.FINITE, OutputMode.CONTINUOUS),
        output_kinds=("task-show", "task-watch"),
    )
    p.add_argument("target", nargs="?", default=None, help="Task selector (@last, ID, prefix, or name).")
    _add_details(p, "Show full task details and diagnostics.")
    p.add_argument("-w", "--watch", action="store_true", help="Watch this Task until terminal state.")
    p.add_argument("--follow-retries", action="store_true", help="Keep watching for later retry Attempts.")
    p.add_argument(
        "--interval",
        type=_positive_fractional_duration,
        default=None,
        help="Polling interval when --watch is set.",
    )
    _add_no_input(p, "Fail deterministically instead of prompting.")


def _add_why_parser(commands: argparse._SubParsersAction[Any]) -> None:
    p = _leaf(
        commands,
        "why",
        "Diagnose why a Task is waiting, blocked, or failed.",
        handler="porcelain_why",
        context=ContextKind.PROJECT_READ,
        output_kinds="task-why",
    )
    p.add_argument("target", nargs="?", default=None, help="Task selector (@last, ID, prefix, or name).")
    _add_details(p, "Include Attempt and scheduling diagnostics.")
    p.add_argument("-n", "--tail", type=_positive_int, default=None, help="Maximum log lines to show (default: 10).")
    _add_no_input(p, "Fail deterministically instead of prompting.")


def _add_cancel_parser(commands: argparse._SubParsersAction[Any]) -> None:
    p = _leaf(
        commands,
        "cancel",
        "Cancel one or more Tasks safely.",
        handler="porcelain_cancel",
        context=ContextKind.PROJECT_WRITE,
        output_kinds="batch-mutation",
    )
    p.add_argument("targets", nargs="*", help="Task IDs, unique prefixes, @last, @running, @queued, or @blocked.")
    p.add_argument("--group", type=_group_name, default=None, help="Filter cancellation by Group name.")
    p.add_argument("--all", action="store_true", help="Select all queued, running, and blocked Tasks.")
    p.add_argument(
        "--supersede-attempt", metavar="ATTEMPT_ID", help="Abandon ownership of one active Attempt and cancel."
    )
    _add_yes(p, "Confirm cancellation non-interactively.")
    _add_no_input(p, "Disable interactive confirmation prompts.")


def _add_retry_parser(commands: argparse._SubParsersAction[Any]) -> None:
    p = _leaf(
        commands,
        "retry",
        "Retry failed Tasks with or without a Group.",
        handler="porcelain_retry",
        context=ContextKind.PROJECT_WRITE,
        modes=(OutputMode.FINITE, OutputMode.RAW),
        output_kinds="batch-mutation",
    )
    p.add_argument("targets", nargs="*", help="Task IDs, unique prefixes, @last, or @failed.")
    p.add_argument("--group", type=_group_name, default=None, help="Filter retry by Group name.")
    p.add_argument("--supersede-attempt", metavar="ATTEMPT_ID", help="Abandon ownership of one active Attempt.")
    p.add_argument("-q", "--quiet", action="store_true", help="Print only accepted Task ID(s) to stdout.")
    _add_yes(p, "Confirm retry non-interactively.")
    _add_no_input(p, "Disable interactive confirmation prompts.")


def _add_wait_parser(commands: argparse._SubParsersAction[Any]) -> None:
    p = _leaf(
        commands,
        "wait",
        "Wait for one or more Tasks or a Group's current Tasks to finish.",
        handler="porcelain_wait",
        context=ContextKind.PROJECT_READ,
        output_kinds=("task-wait", "multi-wait"),
    )
    p.add_argument("targets", nargs="*", help="Task targets (@last, @running, @queued, IDs, prefixes, names).")
    p.add_argument(
        "--group", type=_group_name, default=None, help="Wait for the Group's current Tasks captured at start."
    )
    p.add_argument("--timeout", default=None, help="Maximum wait duration (e.g. 30s, 5m, 1h).")
    p.add_argument(
        "--interval",
        type=_positive_fractional_duration,
        default=None,
        help="Polling interval in seconds.",
    )
    _add_no_input(p, "Disable interactive disambiguation prompts.")


def _add_gpus_parser(commands: argparse._SubParsersAction[Any]) -> None:
    p = _leaf(
        commands,
        "gpus",
        "View or set visible GPUs on this machine.",
        handler="porcelain_gpus",
        context=ContextKind.MACHINE,
        output_kinds="gpu-policy",
    )
    _add_details(p)
    p.add_argument("spec", nargs="?", default=None, help="GPU list (e.g. 0,1), 'all', or 'none'.")
    p.add_argument("--expected-revision", type=int, default=None, help="Expected GPU policy revision for CAS edits.")
    _add_no_input(p, "Disable interactive TTY bootstrap prompts.")


def _add_cpus_parser(commands: argparse._SubParsersAction[Any]) -> None:
    p = _leaf(
        commands,
        "cpus",
        "View or set CPU slot capacity on this machine.",
        handler="porcelain_cpus",
        context=ContextKind.MACHINE,
        output_kinds="cpu-lane",
    )
    _add_details(p)
    p.add_argument("capacity", nargs="?", default=None, help="Non-negative integer CPU slot capacity (including 0).")
    _add_no_input(p, "Disable interactive TTY bootstrap prompts.")


def _add_notify_parser(commands: argparse._SubParsersAction[Any]) -> None:
    notify = commands.add_parser("notify", help="Configure Feishu notifications (global default or Project scope).")
    sub = notify.add_subparsers(dest="notify_action", required=True)
    for action_name, action_help in (
        ("setup", "Configure and enable notifications."),
        ("show", "Show current notification settings."),
        ("set", "Edit notification settings without toggling enablement."),
        ("reset", "Reset notification settings."),
        ("test", "Send a test notification."),
        ("enable", "Enable notifications."),
        ("disable", "Disable notifications."),
    ):
        p = _leaf(
            sub,
            action_name,
            action_help,
            handler=f"porcelain_notify_{action_name}",
            context=ContextKind.SECTION,
            output_kinds="config",
        )
        p.add_argument("--scope", choices=("global", "project"), default=None, help="Notification scope.")
        _add_no_input(p)
        if action_name in {"setup", "set"}:
            wh = p.add_mutually_exclusive_group()
            if action_name == "setup":
                wh.add_argument("--webhook", type=str, metavar="URL", help="Notification webhook URL.")
            wh.add_argument("--webhook-stdin", action="store_true", help="Read webhook URL from stdin.")
            wh.add_argument("--webhook-env", metavar="NAME", help="Environment variable supplying webhook URL.")
            sg = p.add_mutually_exclusive_group()
            sg.add_argument("--secret-env", metavar="NAME", help="Environment variable supplying signing secret.")
            sg.add_argument("--unsigned", action="store_true", help="Do not require a signing secret.")
            if action_name == "set":
                p.add_argument(
                    "--timeout", dest="timeout_seconds", type=_positive_fractional_duration, help="HTTP timeout (s)."
                )
            p.add_argument(
                "--on", dest="events", choices=("all", "failed", "group"), default=None, help="Event filter."
            )
            tg = p.add_mutually_exclusive_group()
            tg.add_argument(
                "--include-failure-tail",
                dest="include_failure_tail",
                action="store_true",
                default=None,
                help="Attach failure log snippet.",
            )
            tg.add_argument(
                "--no-include-failure-tail",
                dest="include_failure_tail",
                action="store_false",
                default=None,
                help="Do not attach failure log snippet.",
            )


def _add_use_parser(commands: argparse._SubParsersAction[Any]) -> None:
    use = _leaf(
        commands,
        "use",
        "Save or inspect fallback Project context without initialization.",
        description="Pass PATH or --project PATH to save a fallback locator, or --show/--clear to inspect or clear it.",
        handler="use",
        context=ContextKind.NONE,
        modes=(OutputMode.FINITE, OutputMode.RAW),
        output_kinds="context",
    )
    use.add_argument("use_path", nargs="?", metavar="PATH", help="Project directory or .qexp control directory.")
    use.add_argument(
        "-p", "--project", dest="project", default=argparse.SUPPRESS, help="Project directory or .qexp root."
    )
    use.add_argument("--show", action="store_true", help="Show the saved fallback Project.")
    use.add_argument("--clear", action="store_true", help="Clear the saved fallback Project.")


def _add_completion_parser(commands: argparse._SubParsersAction[Any]) -> None:
    p = _leaf(
        commands,
        "completion",
        "Print shell tab-completion script for bash, zsh, or fish.",
        description="Print a zero-dependency shell tab-completion script for bash, zsh, or fish.",
        handler="completion",
        context=ContextKind.NONE,
        modes=OutputMode.RAW,
        add_format=False,
    )
    p.add_argument("shell", choices=("bash", "zsh", "fish"), help="Target shell (bash, zsh, or fish).")


def _add__complete_parser(commands: argparse._SubParsersAction[Any]) -> None:
    p = _leaf(
        commands,
        "__complete",
        "Emit shell completion candidates for the current command line.",
        description="Hidden shell tab-completion helper for qexp.",
        handler="__complete",
        context=ContextKind.NONE,
        modes=OutputMode.RAW,
        audience=CommandAudience.DEBUG,
        add_format=False,
    )
    p.add_argument("--shell", choices=("bash", "zsh", "fish"), default="bash", help="Target shell format.")
    p.add_argument("--cword", type=int, default=-1, help="Zero-based index of the active word.")
    p.add_argument("words", nargs=argparse.REMAINDER, help="Command-line words to complete.")


def _add_task_parser(commands: argparse._SubParsersAction[Any]) -> None:
    task = commands.add_parser(
        "task", help="List Tasks and manage queue order, placement, pause state, or dependencies."
    )
    sub = task.add_subparsers(dest="task_action", required=True)

    move = _leaf(
        sub,
        "move",
        "Move unclaimed queued Tasks to the front or back of the logical queue.",
        handler="task_move",
        context=ContextKind.PROJECT_WRITE,
        output_kinds="task-queue-control",
    )
    move.add_argument("targets", nargs="+", metavar="TASK", help="Unclaimed queued Task ID(s) or @queued.")
    pos = move.add_mutually_exclusive_group(required=True)
    pos.add_argument("--front", action="store_true", help="Move target Task(s) to the front.")
    pos.add_argument("--back", action="store_true", help="Move target Task(s) to the back.")
    _add_dry_run(move)

    for act, help_txt in (
        ("pause", "Pause unclaimed queued Tasks only (never pauses running processes)."),
        ("resume", "Resume paused unclaimed queued Tasks in-place without changing queue rank."),
    ):
        p = _leaf(
            sub,
            act,
            help_txt,
            handler=f"task_{act}",
            context=ContextKind.PROJECT_WRITE,
            output_kinds="task-queue-control",
        )
        p.add_argument("targets", nargs="+", metavar="TASK", help="Unclaimed queued Task ID(s) or @queued.")
        _add_dry_run(p)

    exp = _leaf(
        sub,
        "expedite",
        "Set or clear the expedited flag on unclaimed queued Tasks.",
        handler="task_expedite",
        context=ContextKind.PROJECT_WRITE,
        output_kinds="task-queue-control",
    )
    exp.add_argument("targets", nargs="+", metavar="TASK", help="Unclaimed queued Task ID(s) or @last.")
    exp.add_argument("--clear", action="store_true", help="Clear the expedited flag instead of setting it.")
    _add_dry_run(exp)

    placement = sub.add_parser("placement", help="Update placement eligibility for unclaimed queued Tasks.")
    psub = placement.add_subparsers(dest="placement_action", required=True)
    pset = _leaf(
        psub,
        "set",
        "Retarget unclaimed queued Tasks without changing Task ID, dependencies, or queue rank.",
        handler="task_placement_set",
        context=ContextKind.PROJECT_WRITE,
        output_kinds="task-queue-control",
    )
    pset.add_argument("targets", nargs="+", metavar="TASK", help="Unclaimed queued Task ID(s) or @queued.")
    ptgt = pset.add_mutually_exclusive_group(required=True)
    ptgt.add_argument("--group-pool", action="store_true", help="Allow any active Worker in the Task Group.")
    ptgt.add_argument(
        "--worker",
        dest="placement_workers",
        action="append",
        default=None,
        metavar="MACHINE",
        help="Restrict to MACHINE.",
    )
    _add_dry_run(pset)

    gather = _leaf(
        sub,
        "gather",
        "Reserve a single-Machine GPU Gather overlay for an unclaimed queued Task.",
        handler="task_gather",
        context=ContextKind.PROJECT_WRITE,
        output_kinds="task-queue-control",
    )
    gather.add_argument("target", metavar="TASK_ID", help="Target unclaimed queued Task ID, unique prefix, or @last.")
    gather.add_argument(
        "--worker",
        dest="worker",
        required=True,
        action=_SingleValueAction,
        default=None,
        metavar="MACHINE",
        help="Target Worker Machine.",
    )
    _add_dry_run(gather, "Preview Gather eligibility without mutating records.")

    ungather = _leaf(
        sub,
        "ungather",
        "Release an active Gather overlay from an unclaimed queued Task.",
        handler="task_ungather",
        context=ContextKind.PROJECT_WRITE,
        output_kinds="task-queue-control",
    )
    ungather.add_argument("target", metavar="TASK_ID", help="Target unclaimed queued Task ID, unique prefix, or @last.")
    _add_dry_run(ungather, "Preview Ungather without mutating records.")

    listing = _leaf(
        sub,
        "list",
        "List Tasks with bounded filters and pagination.",
        description="Human views (--view/--fields) cannot be combined with --format=json.",
        handler="task_list",
        context=ContextKind.PROJECT_READ,
        output_kinds=("task-list", "task-page"),
    )
    listing.add_argument("--phase", help="Filter Tasks by current lifecycle phase.")
    listing.add_argument("--group", type=_group_name, help="Filter Tasks by Group name.")
    listing.add_argument("--name", help="Exact, case-sensitive Task name filter.")
    listing.add_argument(
        "--limit", type=int, default=None, help="Maximum Tasks in non-paginated mode, 1..1000 (default: 50)."
    )
    listing.add_argument("--page-size", default=None, help="Tasks per page, 1..1000 (default: 50).")
    listing.add_argument("--cursor", default=None, help="Opaque continuation cursor.")
    listing.add_argument("--order", choices=("task-id", "latest"), default="task-id", help="Ordering mode.")
    listing.add_argument("--view", choices=tuple(TASK_LIST_VIEW_PRESETS), default=None, help="Human table preset.")
    listing.add_argument(
        "--fields",
        default=None,
        help=f"Comma-separated human fields; task is inserted first. Valid: {', '.join(TASK_LIST_FIELD_NAMES)}.",
    )

    deps = sub.add_parser("dependencies", help="Inspect or atomically edit Task dependencies.")
    dsub = deps.add_subparsers(dest="dependencies_action", required=True)
    for name in ("show", "replace", "add", "remove"):
        p = _leaf(
            dsub,
            name,
            f"{name.capitalize()} Task dependencies.",
            handler=f"task_dependencies_{name}",
            context=ContextKind.PROJECT_READ if name == "show" else ContextKind.PROJECT_WRITE,
            output_kinds="dependencies",
        )
        p.add_argument("task_id", help="Target Task identifier.")
        if name != "show":
            p.add_argument(
                "--depends-on", action="append", default=[], help="Upstream Task ID, unique prefix, or @last."
            )


def _add_group_parser(commands: argparse._SubParsersAction[Any]) -> None:
    group = commands.add_parser("group", help="Inspect Groups and control admission, dispatch, and workers.")
    sub = group.add_subparsers(dest="group_action", required=True)

    create = _leaf(
        sub,
        "create",
        "Create a Group and its initial Worker Set.",
        handler="group_create",
        context=ContextKind.PROJECT_WRITE,
        output_kinds="group-state-change",
    )
    create.add_argument("name", help="Group name.")
    create.add_argument("--workers", nargs="*", default=None, help="Initial worker machine names.")
    create.add_argument(
        "--priority",
        choices=("low", "normal", "high"),
        default="normal",
        help="Scheduling priority (applies to existing and future Tasks).",
    )

    glist = _leaf(
        sub,
        "list",
        "List one bounded page of Groups in the selected Project.",
        handler="group_list",
        context=ContextKind.PROJECT_READ,
        output_kinds="group-list",
    )
    glist.add_argument(
        "--all",
        dest="all_groups",
        action="store_true",
        help="Include all published Groups (compatibility flag; bounded discovery returns published Groups).",
    )
    glist.add_argument("--page-size", default=None, help="Groups per page, 1..1000 (default: 50).")
    glist.add_argument("--cursor", help="Opaque continuation cursor.")
    glist.add_argument("--dispatch", choices=("active", "paused"), help="Select one dispatch state.")
    glist.add_argument("--worker-state", choices=("active", "draining", "removing"), help="Filter by worker state.")
    glist.add_argument("--attention", action="store_true", help="Select Groups requiring attention.")

    gshow = _leaf(
        sub,
        "show",
        "Show one Group and its Worker Set or live-progress policy.",
        handler="group_show",
        context=ContextKind.PROJECT_READ,
        output_kinds=("group-show", "group-progress-policy"),
    )
    gshow.add_argument("name", type=_group_name, help="Group name.")
    gshow.add_argument("--progress", action="store_true", help="Show live-progress policy for new submissions.")

    gset = _leaf(
        sub,
        "set",
        "Set Group scheduling priority or live-progress defaults.",
        handler="group_set",
        context=ContextKind.PROJECT_WRITE,
        output_kinds=("group-progress-policy", "group-state-change"),
    )
    gset.add_argument("name", help="Group name.")
    ggrp = gset.add_mutually_exclusive_group(required=False)
    ggrp.add_argument(
        "--live-progress",
        dest="live_progress_choice",
        action="store_true",
        help="Enable live progress by default (applies to new submissions).",
    )
    ggrp.add_argument(
        "--no-live-progress",
        dest="live_progress_choice",
        action="store_false",
        help="Disable live progress by default (applies to new submissions).",
    )
    gset.add_argument(
        "--priority",
        choices=("low", "normal", "high"),
        default=None,
        help="Scheduling priority (applies to existing and future Tasks).",
    )
    gset.set_defaults(live_progress_choice=None)

    for name in ("pause", "resume", "cancel", "retry", "wake"):
        help_txt = (
            "Record an activity hint for a Group and request local activation."
            if name == "wake"
            else f"{name.capitalize()} Group control state."
        )
        kind = "group-cancel" if name == "cancel" else "group-retry" if name == "retry" else "group-state-change"
        p = _leaf(
            sub,
            name,
            help_txt,
            handler=f"group_{name}",
            context=ContextKind.PROJECT_WRITE,
            output_kinds=kind,
            allow_abbrev=name != "cancel",
        )
        p.add_argument("name", type=_group_name if name == "wake" else str, help="Group name.")
        if name == "cancel":
            p.add_argument("--all", action="store_true", help="Include launch-authorized and running Tasks.")

    worker = sub.add_parser("worker", help="Manage Group Worker Set membership and lifecycle.")
    wsub = worker.add_subparsers(dest="worker_action", required=True)
    for name in ("list", "set", "drain", "resume", "remove"):
        p = _leaf(
            wsub,
            name,
            f"{name.capitalize()} a Group worker.",
            handler=f"group_worker_{name}",
            context=ContextKind.PROJECT_READ if name == "list" else ContextKind.PROJECT_WRITE,
            output_kinds="group-machines" if name == "list" else "group-worker-change",
            allow_abbrev=name != "remove",
        )
        p.add_argument("group_name", help="Target Group name.")
        if name != "list":
            p.add_argument("worker_machine", help="Worker machine name.")
        if name == "set":
            p.add_argument("--add", dest="should_add", action="store_true", help="Add or confirm worker policy.")
            p.add_argument("--role", choices=("primary", "borrow"), help="Worker scheduling role.")
            p.add_argument("--gpu-limit-gpus", type=_gpu_limit_gpus, help="Concurrent GPU cap or 'unlimited'.")
        if name == "remove":
            p.add_argument("--all", action="store_true", help="Terminate running work while removing.")


def _add_machine_parser(commands: argparse._SubParsersAction[Any]) -> None:
    machine = commands.add_parser("machine", help="Inspect declared Project machines.")
    sub = machine.add_subparsers(dest="machine_action", required=True)
    _leaf(
        sub,
        "list",
        "List bounded machine observations.",
        handler="machine_list",
        context=ContextKind.PROJECT_READ,
        output_kinds="machines",
    )
    mshow = _leaf(
        sub,
        "show",
        "Show one machine declaration and observations.",
        handler="machine_show",
        context=ContextKind.PROJECT_READ,
        output_kinds="machine-show",
    )
    mshow.add_argument("name", help="Machine name to inspect.")


def _add_agent_parser(commands: argparse._SubParsersAction[Any]) -> None:
    agent = commands.add_parser("agent", help="Initialize and manage the local machine agent.")
    sub = agent.add_subparsers(dest="agent_action", required=True)

    ainit = _leaf(
        sub,
        "init",
        "Initialize or replace the machine runtime.",
        description="Initialize the local machine identity and global agent policy using --machine NAME.",
        handler="init",
        context=ContextKind.MACHINE,
        output_kinds="machine-init",
    )
    ainit.add_argument("--machine", dest="init_machine", metavar="NAME", help="Local machine identity name.")
    ainit.add_argument("--agent-mode", choices=("on_demand", "daemon"), help="Default agent lifecycle mode.")
    ainit.add_argument("--detach-old-runtime", action="store_true", help="Detach existing runtime when replacing.")
    ainit.add_argument("--details", action="store_true", help="Show detailed machine identity fields.")
    _add_yes(ainit, "Confirm non-interactive initialization.")
    _add_no_input(ainit)

    for name in ("start", "run", "restart", "status", "stop"):
        if name == "run":
            arun = _leaf(
                sub,
                name,
                "Run the machine-wide local agent in the foreground for debugging.",
                handler="agent_run",
                context=ContextKind.MACHINE,
                modes=OutputMode.CONTINUOUS,
                audience=CommandAudience.DEBUG,
                add_format=False,
            )
            arun.add_argument(
                "--available-gpus",
                default=None,
                help="Explicit GPU IDs visible to this foreground agent (e.g. 0,1 or none).",
            )
            continue
        kinds: tuple[str, ...] = (
            ("agent-operation", "agent-readiness")
            if name == "start"
            else ("agent-status",)
            if name == "status"
            else ("agent-operation",)
        )
        p = _leaf(
            sub,
            name,
            f"{name.capitalize()} the machine-wide local agent.",
            handler=f"agent_{name}",
            context=ContextKind.MACHINE,
            output_kinds=kinds,
        )
        if name == "status":
            _add_details(p)
        if name == "start":
            p.add_argument(
                "--timeout", type=_positive_fractional_duration, default=30.0, help="Seconds to wait for readiness."
            )

    diag = sub.add_parser("diagnostics", help="Inspect or repair machine-local scheduler diagnostics.")
    dsub = diag.add_subparsers(dest="agent_diagnostics_action", required=True)
    for name in ("active", "history"):
        p = _leaf(
            dsub,
            name,
            "List current scheduler findings." if name == "active" else "List retained resolved findings.",
            handler=f"agent_diagnostics_{name}",
            context=ContextKind.MACHINE,
            output_kinds="scheduler-diagnostics",
        )
        p.add_argument("--project-id", help="Filter findings by stable Project ID.")
        if name == "active":
            p.add_argument("--reason", help="Filter active findings by reason code.")
            p.add_argument("--producer", help="Filter active findings by producer name.")
            p.add_argument("--scope", help="Filter active findings by scope.")
        p.add_argument("--limit", type=_positive_int, default=32, help="Maximum findings to return.")
        if name == "history":
            p.add_argument("--cursor", help="Opaque continuation cursor.")

    drep = _leaf(
        dsub,
        "repair",
        "Preview or apply machine-local scheduler diagnostic recovery.",
        handler="agent_diagnostics_repair",
        context=ContextKind.MACHINE,
        output_kinds="scheduler-diagnostics",
    )
    rmode = drep.add_mutually_exclusive_group(required=True)
    rmode.add_argument("--dry-run", action="store_true", help="Preview recovery without changing the store.")
    rmode.add_argument("--apply", action="store_true", help="Apply one bounded recovery step.")

    aname = _leaf(
        sub,
        "name",
        "Show or change the machine-global agent name.",
        handler="agent_name",
        context=ContextKind.MACHINE,
        output_kinds="agent-config",
    )
    aname.add_argument("--set-to", dest="set_to", help="New machine-global agent name.")

    res = _leaf(
        sub,
        "reservations",
        "Inspect active, provisional, and draining local reservations.",
        handler="agent_reservations",
        context=ContextKind.MACHINE,
        output_kinds="agent-reservations",
    )
    res.add_argument("--lane", choices=("all", "gpu", "cpu"), default="all", help="Resource lane filter.")
    res.add_argument("--project-id", default=None, help="Optional stable Project ID filter.")

    acfg = sub.add_parser("config", help="Inspect or set machine-wide agent configuration.")
    csub = acfg.add_subparsers(dest="agent_config_resource", required=True)
    _leaf(
        csub,
        "show",
        "Show the machine agent configuration.",
        handler="agent_config_show",
        context=ContextKind.MACHINE,
        output_kinds="config",
    )
    cset = _leaf(
        csub,
        "set",
        "Update the machine agent configuration.",
        handler="agent_config_set",
        context=ContextKind.MACHINE,
        output_kinds="config",
    )
    cset.add_argument("--name", help="Local machine agent name.")
    cset.add_argument("--agent-mode", choices=("daemon", "on_demand"), help="Local machine agent lifecycle mode.")
    cset.add_argument("--log-max-size", type=_parse_log_size, help="Next agent instance's log rotation trigger.")
    cset.add_argument(
        "--external-vram-threshold-mib",
        type=_positive_int,
        default=None,
        help="External GPU VRAM busy threshold (MiB).",
    )
    cset.add_argument(
        "--external-vram-policy",
        choices=("prefer-clean", "skip-busy", "ignore"),
        default=None,
        help="Policy for busy external VRAM.",
    )

    idle = csub.add_parser("idle-job", help="Inspect or configure the optional Idle Job.")
    isub = idle.add_subparsers(dest="idle_job_action", required=True)
    _leaf(
        isub,
        "show",
        "Show the Idle Job configuration.",
        handler="agent_config_idle_job_show",
        context=ContextKind.MACHINE,
        output_kinds="idle-job",
    )
    iset = _leaf(
        isub,
        "set",
        "Update Idle Job configuration fields.",
        handler="agent_config_idle_job_set",
        context=ContextKind.MACHINE,
        output_kinds="idle-job",
    )
    ien = iset.add_mutually_exclusive_group()
    ien.add_argument("--enabled", "--enable", dest="enable", action="store_true", default=None, help="Enable Idle Job.")
    ien.add_argument(
        "--no-enabled", "--disable", dest="disable", action="store_true", default=None, help="Disable Idle Job."
    )
    iset.add_argument("--command", dest="idle_job_command", help="Command string to run when GPUs are idle.")
    iset.add_argument("--gpu-ids", type=_idle_job_gpu_ids, help="Comma-separated signed GPU IDs for Idle Job.")
    iset.add_argument("--working-directory", help="Working directory for the Idle Job.")
    iset.add_argument(
        "--idle-delay",
        dest="idle_delay_seconds",
        type=_nonnegative_fractional_duration,
        help="Idle delay before launch (s).",
    )
    iset.add_argument(
        "--stop-timeout",
        dest="stop_timeout_seconds",
        type=_positive_fractional_duration,
        help="Preemption force-stop timeout (s).",
    )


def _add_admin_parser(commands: argparse._SubParsersAction[Any]) -> None:
    admin = commands.add_parser("admin", help="Run Project metadata diagnostics, recovery, and upgrade operations.")
    sub = admin.add_subparsers(dest="admin_action", required=True)

    unstick = _leaf(
        sub,
        "unstick",
        "Recover an expired pre-launch claim or finish reservation cleanup.",
        handler="task_recover_prelaunch",
        context=ContextKind.PROJECT_WRITE,
        output_kinds="task-recover-prelaunch",
    )
    unstick.add_argument("task_id", metavar="TASK", help="Task identifier with expired pre-launch claim.")
    unstick.add_argument(
        "--expected-target", metavar="TOKEN", required=True, help="Target token from qexp project status."
    )

    retire = _leaf(
        sub,
        "retire",
        "Retire an expired peer registration.",
        handler="project_machine_retire",
        context=ContextKind.MACHINE,
        output_kinds="project-operation",
    )
    retire.add_argument("path", metavar="PATH", help="Project directory or .qexp root.")
    retire.add_argument("--machine", dest="project_machine", metavar="NAME", required=True, help="Expired peer name.")
    rmode = retire.add_mutually_exclusive_group(required=True)
    rmode.add_argument("--plan", action="store_true", help="Inspect ownership and preview retirement.")
    rmode.add_argument("--apply", metavar="PLAN_ID", help="Confirm a previewed retirement.")

    rebind = _leaf(
        sub,
        "rebind",
        "Recover a retired Project registration on its original MachineRuntime.",
        description="Preview, authorize, and confirm a retired local Project binding replacement.",
        handler="project_recover",
        context=ContextKind.MACHINE,
        output_kinds="project-operation",
    )
    rebind.add_argument("selector", help="Registered Project ID or path.")
    rebind.add_argument("--machine-runtime-root", metavar="ROOT", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    rebind.add_argument("--operation-id", metavar="ID", help="Resume or act on this recovery operation.")
    rebind.add_argument("--expected", metavar="TOKEN", help="Expected binding token from the preview.")
    rec = rebind.add_mutually_exclusive_group()
    rec.add_argument(
        "--authorize-rebind", action="store_true", help="Authorize rebind with --operation-id and --expected."
    )
    rec.add_argument("--confirm-generation", metavar="GENERATION", help="Enable this prechecked generation.")

    binding = _leaf(
        sub,
        "binding",
        "Inspect local registry, inventory, and shared registration convergence.",
        handler="project_binding",
        context=ContextKind.MACHINE,
        output_kinds="project-binding",
    )
    binding.add_argument("selector", nargs="?", default=None, help="Optional Project ID or path.")
    binding.add_argument(
        "-p", "--project", dest="project", default=argparse.SUPPRESS, help="Project directory or .qexp root."
    )

    for name in ("check", "repair"):
        p = _leaf(
            sub,
            name,
            "Repair bounded Project shared storage metadata."
            if name == "repair"
            else "Audit Project metadata or diagnose MachineRuntime identity.",
            handler=f"admin_{name}",
            context=ContextKind.PROJECT_WRITE if name == "repair" else ContextKind.PROJECT_READ,
            output_kinds=("doctor-verify", "machine-identity-diagnosis") if name == "check" else "doctor-repair",
        )
        if name == "check":
            p.add_argument(
                "--identity", action="store_true", help="Diagnose MachineRuntime identity without selecting a Project."
            )
        else:
            p.add_argument(
                "--retry-intervention",
                action="store_true",
                help="Retry eligible intervention obligations using their saved progress, excluding worker removal.",
            )
        p.add_argument("--strict", action="store_true", help="Exit non-zero on partial or degraded findings.")
        p.add_argument(
            "--max-work-items",
            type=_bounded_work_items_int,
            default=64,
            help="Maximum bounded audit items per invocation (1-64).",
        )

    qm = _leaf(
        sub,
        "qualify-mount",
        "Probe and record Class A mount qualification evidence for one Project.",
        description="Run filesystem qualification probes against an explicit Project root and persist the result.",
        handler="admin_qualify_mount",
        context=ContextKind.PROJECT_WRITE,
        output_kinds="mount-qualification",
    )
    qm.add_argument(
        "-p", "--project", dest="project", default=argparse.SUPPRESS, help="Explicit Project directory or .qexp root."
    )
    qm.add_argument(
        "--mode",
        choices=("single_host_simulation", "two_endpoint"),
        default="single_host_simulation",
        help="Qualification mode ('two_endpoint' required for multi-writer Class A certification).",
    )
    qm.add_argument(
        "--role",
        choices=("alpha", "beta"),
        default=None,
        help="Endpoint role when --mode=two_endpoint ('alpha' on host A, 'beta' on host B).",
    )
    qm.add_argument(
        "--probe-run-id",
        default=None,
        help="Shared probe run identifier matching both endpoints for --mode=two_endpoint.",
    )
    qm.add_argument(
        "--rounds",
        type=_positive_int,
        default=32,
        help="Number of Class A verification rounds (default: 32).",
    )
    qm.add_argument(
        "--barrier-timeout",
        type=_positive_float,
        default=30.0,
        help="Cross-endpoint barrier timeout in seconds for --mode=two_endpoint (default: 30.0).",
    )
    qm.add_argument(
        "--force", "--reprobe", dest="force", action="store_true", help="Force re-probing and replace existing record."
    )
    _add_details(qm, "Show detailed probe results in human output.")

    clean = _leaf(
        sub,
        "clean",
        "Clean terminal Task metadata under bounded retention rules.",
        description="Clean retained qexp metadata while preserving experiment work directories.",
        handler="admin_clean",
        context=ContextKind.PROJECT_WRITE,
        output_kinds="clean",
    )
    cscope = clean.add_mutually_exclusive_group()
    cscope.add_argument("--task-id", type=_non_empty_task_id, help="Clean metadata for one specific terminal Task ID.")
    cscope.add_argument("--group", type=_group_name, help="Clean terminal Task metadata within one Group.")
    clean.add_argument("--older-than", type=_duration_seconds, default=None, help="Retention age (default 30d).")
    clean.add_argument("--limit", type=_positive_int, default=100, help="Maximum terminal Tasks to process.")
    clean.add_argument("--max-work-items", type=_positive_int, default=64, help="Maximum bounded cleanup work items.")
    clean.add_argument(
        "--waive-unregistered-machine",
        action="append",
        default=[],
        dest="waive_unregistered_machines",
        metavar="MACHINE",
        help="Waive cleanup ack for legacy offline machine.",
    )
    clean.add_argument(
        "--waive-offline-machine",
        action="append",
        default=[],
        dest="waive_offline_machines",
        metavar="MACHINE",
        help="Waive cleanup ack for a lease-expired registered peer without unresolved shared work.",
    )
    _add_dry_run(clean, "Preview cleanup candidates without deleting metadata.")

    op = _leaf(
        sub,
        "operation",
        "Inspect a Group, worker, or cleanup operation reference.",
        handler="admin_operation_show",
        context=ContextKind.PROJECT_READ,
        output_kinds="operation",
    )
    op.add_argument("reference", help="Opaque asynchronous operation reference.")

    ready = _leaf(
        sub,
        "ready",
        "Inspect Ready index state, projections, and bounded route cursors.",
        handler="admin_ready_inspect",
        context=ContextKind.PROJECT_READ,
        output_kinds="ready-inspect",
    )
    ready.add_argument(
        "--limit", type=_positive_int, default=50, help="Maximum route cursor files (1..200, default: 50)."
    )

    log = _leaf(
        sub,
        "log",
        "Read a bounded byte range from a Task Attempt log.",
        handler="task_log_read",
        context=ContextKind.PROJECT_READ,
        output_kinds="task-log-read",
    )
    log.add_argument("task_id", metavar="TASK", help="Task identifier.")
    log.add_argument(
        "--offset", type=_nonnegative_int, default=0, help="Byte offset to start reading from (default: 0)."
    )
    log.add_argument("--bytes", dest="max_bytes", type=_positive_int, default=65536, help="Maximum bytes to read.")
    log.add_argument(
        "--attempt", dest="attempt_number", type=_positive_int, default=None, help="Optional Attempt number."
    )

    att = _leaf(
        sub,
        "attempts",
        "List bounded Attempt records or show one Attempt.",
        handler="task_attempts",
        context=ContextKind.PROJECT_READ,
        output_kinds=("task-attempts", "task-attempt-show"),
    )
    att.add_argument("task_id", metavar="TASK", help="Task identifier to inspect.")
    att.add_argument(
        "attempt_number", metavar="N", nargs="?", type=_positive_int, default=None, help="Optional Attempt number."
    )
    att.add_argument("--limit", type=_positive_int, default=20, help="Attempts per page (1..100, default: 20).")
    att.add_argument("--cursor", default=None, help="Opaque continuation cursor.")

    upg = sub.add_parser("upgrade", help="Inspect static Format-7 upgrade status (no active rolling upgrades).")
    usub = upg.add_subparsers(dest="admin_upgrade_action", required=True)
    for name in ("status", "advance"):
        p = _leaf(
            usub,
            name,
            f"{name.capitalize()} registered Project upgrades.",
            handler=f"admin_upgrade_{name}",
            context=ContextKind.MACHINE,
            output_kinds=("upgrade-registry-status", "upgrade-advance", "upgrade-project"),
        )
        if name == "advance":
            p.add_argument("--enable-idle-job-activation-writers", action="store_true", help="Static Format-7 option.")
            p.add_argument("--enable-task-env-writers", action="store_true", help="Static Format-7 option.")
    pause = _leaf(
        usub,
        "pause",
        "Pause a registered Project upgrade (static Format-7 shell).",
        handler="admin_upgrade_pause",
        context=ContextKind.REGISTERED_PROJECT,
        output_kinds="upgrade-project",
    )
    pause.add_argument("--reason", required=True, help="Human-readable reason for pausing the upgrade.")
    plan = _leaf(
        usub,
        "plan",
        "Plan a registered Project upgrade repair (static Format-7 shell).",
        handler="admin_upgrade_plan",
        context=ContextKind.REGISTERED_PROJECT,
        output_kinds="upgrade-repair",
    )
    plan.add_argument("--target", required=True, help="Target upgrade component or Project ID.")
    for name in ("apply", "validate"):
        p = _leaf(
            usub,
            name,
            f"{name.capitalize()} a registered Project upgrade repair (static Format-7 shell).",
            handler=f"admin_upgrade_{name}",
            context=ContextKind.REGISTERED_PROJECT,
            output_kinds="upgrade-repair",
        )
        p.add_argument("--repair-id", required=True, help="Planned upgrade repair identifier.")
    _leaf(
        usub,
        "resume",
        "Resume a registered Project upgrade (static Format-7 shell).",
        handler="admin_upgrade_resume",
        context=ContextKind.REGISTERED_PROJECT,
        output_kinds="upgrade-project",
    )


_COMMAND_BUILDERS = {
    "project": _add_project_parser,
    "up": _add_up_parser,
    "down": _add_down_parser,
    "status": _add_status_parser,
    "doctor": _add_doctor_parser,
    "ps": _add_ps_parser,
    "queue": _add_queue_parser,
    "history": _add_history_parser,
    "run": _add_run_parser,
    "clone": _add_clone_parser,
    "logs": _add_logs_parser,
    "show": _add_show_parser,
    "why": _add_why_parser,
    "cancel": _add_cancel_parser,
    "retry": _add_retry_parser,
    "wait": _add_wait_parser,
    "gpus": _add_gpus_parser,
    "cpus": _add_cpus_parser,
    "notify": _add_notify_parser,
    "use": _add_use_parser,
    "completion": _add_completion_parser,
    "__complete": _add__complete_parser,
    "task": _add_task_parser,
    "group": _add_group_parser,
    "machine": _add_machine_parser,
    "agent": _add_agent_parser,
    "admin": _add_admin_parser,
}
_ORDINARY_COMMANDS: frozenset[str] = frozenset(
    name for name in _COMMAND_BUILDERS if name not in {"project", "use", "completion", "__complete"}
)


def _make_root_parser(prog: str = "qexp") -> _RootQexpArgumentParser:
    parser = _RootQexpArgumentParser(
        prog=prog,
        description="Manage and monitor GPU/CPU experiment queues across projects.",
        epilog=(
            "Quick start: qexp agent init --machine NAME -> qexp project init PATH -> "
            "qexp project register PATH -> qexp run -- <command>. "
            "qexp use only saves local CLI context. Run `qexp help options` or `qexp --help-all` for expert globals."
        ),
    )
    parser.add_argument("--help-all", action=_HelpAllAction, help="Show all global options (also qexp help options).")
    parser.add_argument("--no-input", action="store_true", help="Disable interactive prompts.")
    parser.add_argument("-y", "--yes", action="store_true", help="Confirm supported non-interactive operations.")
    parser.add_argument("-p", "--project", help="Project directory or its .qexp control directory.")
    parser.add_argument("--expect-machine", metavar="NAME", help="Assert local machine identity.")
    parser.add_argument("--runtime-root", dest="machine_runtime_root", help="Alias for --machine-runtime-root.")
    parser.add_argument("--machine-runtime-root", help="Override the machine-global runtime root.")
    parser.add_argument("--format", choices=("human", "json"), default=argparse.SUPPRESS, help="Output format.")
    parser.add_argument("--json", dest="json_flag", action="store_true", default=False, help="Emit finite JSON output.")
    return parser


def build_parser(*, prog: str = "qexp", command: str | None = None) -> argparse.ArgumentParser:
    """Build the full 99-leaf parser tree, or one top-level command subtree."""
    parser = _make_root_parser(prog=prog)
    visible = ",".join(name for name in _COMMAND_BUILDERS if name != "__complete")
    commands = parser.add_subparsers(
        dest="command", required=True, metavar=f"{{{visible}}}", parser_class=QexpArgumentParser
    )
    for name, builder in _COMMAND_BUILDERS.items():
        if command is None or name == command:
            builder(commands)
            if name in _ORDINARY_COMMANDS:
                _add_common_options(commands.choices[name])
    _add_common_options(parser, include_format=False)
    finalize_leaf_epilogs(parser)
    return parser


def build_fast_parser(prog: str = "qexp") -> argparse.ArgumentParser:
    """Build the ultra-fast pure-stdlib parser for ``use``, ``--help``/``--help-all``, and ``__complete``."""
    parser = _make_root_parser(prog=prog)
    commands = parser.add_subparsers(
        dest="command", required=True, metavar="<command>", parser_class=QexpArgumentParser
    )
    _add_use_parser(commands)
    _add__complete_parser(commands)
    _add_common_options(parser, include_format=False)
    finalize_leaf_epilogs(parser)
    return parser


__all__ = [
    "QexpArgumentParser",
    "build_fast_parser",
    "build_parser",
    "parse_error_mode",
    "preprocess_argv",
]
