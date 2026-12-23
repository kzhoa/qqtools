"""Pure-stdlib command specification records, help contract, and introspection helpers."""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Any


class OutputMode(StrEnum):
    """Supported output channel modes for a CLI command leaf."""

    FINITE = "finite"
    RAW = "raw"
    CONTINUOUS = "continuous"


class ContextKind(StrEnum):
    """Project/machine resolution context required by a CLI command leaf."""

    MACHINE = "machine"
    SETUP = "setup"
    NONE = "none"
    PROJECT_WRITE = "project-write"
    PROJECT_READ = "project-read"
    SECTION = "section"
    REGISTERED_PROJECT = "registered-project"


class CommandAudience(StrEnum):
    """Visibility classification for a CLI command leaf."""

    NORMAL = "normal"
    DEBUG = "debug"


@dataclass(frozen=True, slots=True)
class CommandSpec:
    """Static contract attached to one executable argparse leaf.

    ``output_kinds`` stores kebab-case wire strings matching ``OutputKind``
    values so ``spec.py`` and ``parser.py`` stay pure stdlib with zero
    imports from ``app.cli.output``.
    """

    handler: str
    context: ContextKind
    modes: frozenset[OutputMode]
    output_kinds: frozenset[str]
    audience: CommandAudience = CommandAudience.NORMAL


# Single executable authority for the four high-frequency visual review families
# referenced by docs/spec/qexp/qexp_cli_design.md §6.4.
CORE_COMMAND_FAMILIES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "agent_health": (
            "status",
            "doctor",
            "agent status",
            "agent start",
            "agent restart",
            "agent stop",
            "gpus",
            "cpus",
            "machine list",
        ),
        "project_lifecycle": (
            "agent init",
            "project init",
            "project register",
            "up",
            "down",
            "project status",
            "use",
        ),
        "task_observation": ("ps", "queue", "show", "why", "history", "logs"),
        "task_mutation": ("run", "clone", "cancel", "retry", "wait"),
    }
)

TOP_LEVEL_COMMAND_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Everyday Commands",
        (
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
        ),
    ),
    ("Management Commands", ("project", "task", "group", "machine", "agent")),
    ("Admin & Recovery Commands", ("admin",)),
)

TOP_LEVEL_HELP: Mapping[str, str] = MappingProxyType(
    {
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
        "task": "List Tasks and manage queue order, placement, pause state, or dependencies.",
        "group": "Inspect Groups and control admission, dispatch, and workers.",
        "machine": "Inspect declared Project machines.",
        "agent": "Initialize and manage the local machine agent.",
        "admin": "Run Project metadata diagnostics, recovery, and upgrade operations.",
    }
)

EXPERT_GLOBAL_DESTS: frozenset[str] = frozenset({"expect_machine", "runtime_root", "machine_runtime_root"})

_EXPLICIT_PROJECT_HANDLERS: frozenset[str] = frozenset(
    {"admin_repair", "admin_clean", "admin_operation_show", "admin_ready_inspect", "admin_qualify_mount"}
)

_SCOPE_BY_HANDLER: Mapping[str, tuple[str, str]] = MappingProxyType(
    {
        "init": (
            "The selected MachineRuntime.",
            "Pass an explicit --machine NAME to create or replace the local identity; no Project selection is used.",
        ),
        "project_register": (
            "The local MachineRuntime's Project registration inventory.",
            "Projects register under the MachineRuntime machine name shown by `qexp agent name`.",
        ),
        "porcelain_up": (
            "One existing Project and its local machine registration.",
            "Pass a Project path, ID, or unique local name, or select the Project with cwd or saved context. "
            "Use --yes to confirm without a prompt.",
        ),
        "project_drain": (
            "One Project binding on the selected MachineRuntime.",
            "Disable the Project on this MachineRuntime before draining.",
        ),
        "project_machine_retire": (
            "One expired peer registration in the selected Project.",
            "Preview on a registered peer machine. Resolve outstanding ownership before applying the plan.",
        ),
        "project_recover": (
            "One retired Project binding on its original MachineRuntime.",
            "Use the original MachineRuntime administrator account on the affected host with access to the local "
            "binding and shared registration. Rebind requires explicit authorization.",
        ),
        "admin_check": (
            "Selected MachineRuntime identity with --identity, or one explicit Project for metadata checks.",
            "Project metadata checks require --project PATH. Identity diagnosis requires no Project or Agent config.",
        ),
        "admin_qualify_mount": (
            "One explicitly selected Project mount.",
            "Pass --project PATH to probe and record Class A mount qualification; fallback selection is not used.",
        ),
        "porcelain_gpus": ("Machine-wide GPU or CPU capacity on this machine.", "Initialize this machine first."),
        "porcelain_cpus": ("Machine-wide GPU or CPU capacity on this machine.", "Initialize this machine first."),
        "task_recover_prelaunch": (
            "One observed Task reservation on the owning local MachineRuntime.",
            "Copy the recovery command from qexp project status for the selected Project.",
        ),
        "project_binding": (
            "Local MachineRuntime registry, local inventory, and the target Project's shared registration.",
            "Initialize the MachineRuntime first.",
        ),
    }
)

_ACTIVATION_BY_HANDLER: Mapping[str, str] = MappingProxyType(
    {
        "porcelain_run": "Activates the local agent after commit by default.\n--dry-run and --no-activate suppress it.",
        "porcelain_clone": "Activates the local agent after commit by default.\n--dry-run and --no-activate suppress it.",
        "project_recover": "Precheck is offline. Follow the returned agent commands after enable confirmation.",
        "porcelain_retry": "May activate the local machine agent when retries are accepted.",
        "porcelain_up": "Prepares the local registration and waits for this Project to be ready.",
        "agent_start": "Explicitly controls the machine-wide agent lifecycle.",
        "agent_run": "Explicitly controls the machine-wide agent lifecycle.",
        "agent_restart": "Explicitly controls the machine-wide agent lifecycle.",
        "agent_stop": "Explicitly controls the machine-wide agent lifecycle.",
        "group_retry": "May activate the local machine agent to converge accepted work.",
        "group_resume": "May activate the local machine agent to converge accepted work.",
        "group_cancel": "May activate the local machine agent to converge accepted work.",
        "group_worker_remove": "May activate the local machine agent to converge accepted work.",
    }
)

_OUTPUT_BY_HANDLER: Mapping[str, str] = MappingProxyType(
    {
        "porcelain_show": "--watch refreshes continuously and rejects --format and --json.",
        "porcelain_ps": "--watch refreshes continuously and rejects --format and --json.",
        "porcelain_queue": "--watch refreshes continuously and rejects --format and --json.",
        "porcelain_logs": "Application logs go to stdout. qexp diagnostics go to stderr.",
        "agent_run": (
            "Foreground debugging stream with no finite startup record; --format does not apply, and "
            "interrupting the agent does not signal launched runners. Ordinary background use is `qexp agent start`."
        ),
        "agent_restart": (
            "Finite process-replacement result; readiness may remain pending and is observed with `qexp agent status`."
        ),
        "status": (
            "Finite status result with configured mode, distinct observed mode, readiness evidence, and "
            "control-plane health; an active process alone does not certify heartbeat health."
        ),
        "agent_status": (
            "Finite status result with configured mode, distinct observed mode, readiness evidence, and "
            "control-plane health; an active process alone does not certify heartbeat health."
        ),
    }
)

_EXAMPLE_OVERRIDES: Mapping[str, str] = MappingProxyType(
    {
        "init": "qexp agent init --machine NAME",
        "status": "qexp project status",
        "project_register": "qexp project register PATH",
        "project_drain": "qexp project drain PATH --wait",
        "project_recover": "qexp admin rebind SELECTOR",
        "project_binding": "qexp admin binding",
        "project_machine_retire": "qexp admin retire PATH --machine NAME --plan",
        "use": "qexp use --project PATH",
        "porcelain_ps": "qexp ps",
        "porcelain_queue": "qexp queue",
        "porcelain_history": "qexp history",
        "porcelain_run": "qexp run --gpus 1 -- python train.py",
        "porcelain_clone": "qexp clone @last --gpus 2 -- python train.py",
        "porcelain_logs": "qexp logs @last -n 50",
        "porcelain_show": "qexp show @last",
        "porcelain_why": "qexp why @last",
        "porcelain_cancel": "qexp cancel @last",
        "porcelain_retry": "qexp retry @last",
        "porcelain_wait": "qexp wait @last",
        "porcelain_gpus": "qexp gpus",
        "porcelain_cpus": "qexp cpus",
        "porcelain_notify_setup": "qexp notify setup --webhook-stdin",
        "porcelain_notify_show": "qexp notify show",
        "porcelain_notify_set": "qexp notify set --timeout 5s",
        "porcelain_notify_reset": "qexp notify reset",
        "porcelain_notify_test": "qexp notify test",
        "porcelain_notify_enable": "qexp notify enable",
        "porcelain_notify_disable": "qexp notify disable",
        "task_attempts": "qexp admin attempts TASK_ID",
        "task_log_read": "qexp admin log TASK_ID",
        "agent_config_set": "qexp agent config set --agent-mode daemon",
        "group_worker_set": "qexp group worker set GROUP_NAME WORKER_MACHINE --role primary",
        "config_show": "qexp project config show",
        "config_set": "qexp project config set progress --interval 30 --project PATH",
        "config_reset": "qexp project config reset progress",
        "admin_check": "qexp admin check --identity",
        "admin_operation_show": "qexp admin operation REFERENCE",
        "admin_ready_inspect": "qexp admin ready",
        "admin_qualify_mount": "qexp admin qualify-mount --project PATH",
    }
)


def make_command_spec(
    *,
    handler: str,
    context: ContextKind,
    modes: OutputMode | Iterable[OutputMode],
    output_kinds: str | Iterable[str] = (),
    audience: CommandAudience = CommandAudience.NORMAL,
) -> CommandSpec:
    """Validate and construct one immutable ``CommandSpec``."""
    if not isinstance(context, ContextKind):
        raise TypeError("CommandSpec.context must be a ContextKind member")
    if not isinstance(audience, CommandAudience):
        raise TypeError("CommandSpec.audience must be a CommandAudience member")
    mode_set = frozenset({modes}) if isinstance(modes, OutputMode) else frozenset(modes)
    if not all(isinstance(item, OutputMode) for item in mode_set):
        raise TypeError("CommandSpec.modes must contain OutputMode members")
    kind_set = frozenset({output_kinds}) if isinstance(output_kinds, str) else frozenset(output_kinds)
    if not all(isinstance(item, str) and item for item in kind_set):
        raise TypeError("CommandSpec.output_kinds must contain non-empty wire strings")
    return CommandSpec(handler=handler, context=context, modes=mode_set, output_kinds=kind_set, audience=audience)


def _describe_scope(spec: CommandSpec) -> tuple[str, str]:
    if spec.handler.startswith("config_"):
        return (
            "The selected Project.",
            "Project configuration uses --project, QEXP_SHARED_ROOT, saved context, or cwd discovery.",
        )
    if spec.handler in _SCOPE_BY_HANDLER:
        return _SCOPE_BY_HANDLER[spec.handler]
    if spec.handler.startswith("porcelain_notify_"):
        return (
            "Global machine default or one Project, selected by --scope.",
            "Initialize this machine first (and register the Project for Project scope).",
        )
    if spec.context is ContextKind.MACHINE or spec.handler.startswith("agent_config_"):
        return ("Machine-wide.", "Initialize the MachineRuntime first.")
    if spec.handler in _EXPLICIT_PROJECT_HANDLERS:
        return (
            "One explicitly selected Project.",
            "Pass --project PATH; cwd, environment, and saved-context fallback are not accepted.",
        )
    if spec.context in {ContextKind.PROJECT_READ, ContextKind.PROJECT_WRITE, ContextKind.SECTION}:
        return (
            "The selected Project.",
            "Select a Project with --project, QEXP_SHARED_ROOT, saved context, or cwd discovery.",
        )
    if spec.context is ContextKind.REGISTERED_PROJECT:
        return (
            "One Project registered in the local MachineRuntime.",
            "Pass --project PATH after registering the Project on this machine.",
        )
    return ("Local command context.", "No implicit Project mutation is performed.")


def _build_example(parser: argparse.ArgumentParser, spec: CommandSpec) -> str:
    if spec.handler in _EXAMPLE_OVERRIDES:
        example = _EXAMPLE_OVERRIDES[spec.handler]
    else:
        parts: list[str] = [parser.prog]
        for action in parser._actions:
            if action.option_strings or action.dest in {"help", argparse.SUPPRESS}:
                continue
            if action.dest == "argv":
                parts.append("-- COMMAND [ARG...]")
            elif action.nargs not in ("*", "?", argparse.REMAINDER):
                parts.append(str(next(iter(action.choices))) if action.choices else action.dest.upper())
        mutex_required = {
            act for grp in parser._mutually_exclusive_groups if grp.required for act in grp._group_actions[:1]
        }
        for action in parser._actions:
            if not action.option_strings or action.dest == "help":
                continue
            if not action.required and action not in mutex_required:
                continue
            parts.append(action.option_strings[0])
            if action.nargs != 0:
                if action.choices:
                    parts.append(str(next(iter(action.choices))))
                elif action.type in {int, float}:
                    parts.append("1")
                else:
                    parts.append(action.metavar or action.dest.upper())
        example = " ".join(parts)
    needs_project = spec.context is ContextKind.REGISTERED_PROJECT or spec.handler in _EXPLICIT_PROJECT_HANDLERS
    if needs_project and "--project" not in example:
        example += " --project PATH"
    return example


def detailed_help(parser: argparse.ArgumentParser, spec: CommandSpec) -> str:
    """Build the §7 help disclosure block for one executable leaf parser."""
    scope, prerequisite = _describe_scope(spec)
    activation = _ACTIVATION_BY_HANDLER.get(spec.handler)
    output = _OUTPUT_BY_HANDLER.get(
        spec.handler,
        "Finite result supports --format human or --format json."
        if OutputMode.FINITE in spec.modes
        else "Continuous/raw stream; finite JSON wrapping does not apply.",
    )
    example = _build_example(parser, spec)

    if spec.handler.startswith("porcelain_") or spec.handler == "use":
        notes: list[str] = []
        if spec.handler in {"porcelain_status", "porcelain_doctor"}:
            notes.append("Saved selections from qexp use and QEXP_SHARED_ROOT are ignored. Use -p PATH explicitly.")
            notes.append(
                "Local observations only. The current Project is a summary, not the default check target."
                if spec.handler == "porcelain_status"
                else "Inspect the machine and, when recognized, the current Project. "
                "Machine repairs always require confirmation."
            )
        if spec.handler.startswith("porcelain_notify_") or spec.handler in {"porcelain_gpus", "porcelain_cpus"}:
            notes.append(prerequisite)
        if activation:
            notes.append(activation)
        if spec.handler in {"porcelain_show", "porcelain_ps", "porcelain_queue", "porcelain_logs"}:
            notes.append(output)
        return "\n".join([*notes, f"Example: {example}"])

    lines = [f"Scope: {scope}", f"Prerequisite: {prerequisite}"]
    if activation:
        lines.append(f"Activation: {activation}")
    lines.extend((f"Output: {output}", f"Example: {example}"))
    return "\n".join(lines)


def attach_command_spec(parser: argparse.ArgumentParser, spec: CommandSpec) -> argparse.ArgumentParser:
    """Attach one validated ``CommandSpec`` and §7 disclosure epilog to a leaf parser."""
    if not isinstance(spec, CommandSpec):
        raise TypeError("attach_command_spec requires a CommandSpec instance")
    parser.set_defaults(command_spec=spec)
    parser.epilog = detailed_help(parser, spec)
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    return parser


def bind_command(
    parser: argparse.ArgumentParser,
    *,
    handler: str,
    context: ContextKind,
    modes: OutputMode | Iterable[OutputMode],
    output_kinds: str | Iterable[str] = (),
    audience: CommandAudience = CommandAudience.NORMAL,
) -> argparse.ArgumentParser:
    """Construct and attach one ``CommandSpec`` to a leaf parser."""
    spec = make_command_spec(
        handler=handler,
        context=context,
        modes=modes,
        output_kinds=output_kinds,
        audience=audience,
    )
    return attach_command_spec(parser, spec)


def get_command_spec(parser_or_ns: argparse.ArgumentParser | argparse.Namespace | Any) -> CommandSpec | None:
    """Retrieve the ``CommandSpec`` attached to a parser or parsed namespace."""
    value = (
        parser_or_ns.get_default("command_spec")
        if isinstance(parser_or_ns, argparse.ArgumentParser)
        else getattr(parser_or_ns, "command_spec", None)
    )
    return value if isinstance(value, CommandSpec) else None


def format_grouped_root_help(parser: argparse.ArgumentParser, *, include_expert: bool = False) -> str:
    """Render top-level help grouped into Everyday, Management, and Admin & Recovery sections."""
    formatter = parser._get_formatter()
    regular = [action for action in parser._actions if action.dest != "command"]
    visible = [action for action in regular if action.dest not in EXPERT_GLOBAL_DESTS]
    usage = [action for action in parser._actions if include_expert or action.dest not in EXPERT_GLOBAL_DESTS]
    formatter.add_usage(parser.usage, usage, parser._mutually_exclusive_groups)
    formatter.add_text(parser.description)
    formatter.start_section("options")
    formatter.add_arguments(visible)
    formatter.end_section()
    if include_expert:
        expert = [action for action in regular if action.dest in EXPERT_GLOBAL_DESTS]
        if expert:
            formatter.start_section("Expert Global Options")
            formatter.add_arguments(expert)
            formatter.end_section()
    for title, names in TOP_LEVEL_COMMAND_GROUPS:
        formatter.start_section(title)
        formatter.add_arguments(
            [argparse._SubParsersAction._ChoicesPseudoAction(name, (), TOP_LEVEL_HELP[name]) for name in names]
        )
        formatter.end_section()
    formatter.add_text(parser.epilog)
    return formatter.format_help()


def iter_leaf_parsers(root_parser: argparse.ArgumentParser) -> dict[tuple[str, ...], argparse.ArgumentParser]:
    """Return a deterministic mapping of command token paths to every leaf parser."""
    leaves: dict[tuple[str, ...], argparse.ArgumentParser] = {}

    def _walk(node: argparse.ArgumentParser, prefix: tuple[str, ...]) -> None:
        sub_actions = [action for action in node._actions if isinstance(action, argparse._SubParsersAction)]
        if not sub_actions:
            if prefix:
                leaves[prefix] = node
            return
        for action in sub_actions:
            for name, child in action.choices.items():
                _walk(child, (*prefix, name))

    _walk(root_parser, ())
    return leaves


def finalize_leaf_epilogs(root_parser: argparse.ArgumentParser) -> None:
    """Recompute §7 disclosure epilogs after all arguments and groups are attached."""
    for leaf in iter_leaf_parsers(root_parser).values():
        spec = get_command_spec(leaf)
        if spec is not None:
            leaf.epilog = detailed_help(leaf, spec)
            leaf.formatter_class = argparse.RawDescriptionHelpFormatter


__all__ = [
    "CORE_COMMAND_FAMILIES",
    "CommandAudience",
    "CommandSpec",
    "ContextKind",
    "EXPERT_GLOBAL_DESTS",
    "OutputMode",
    "TOP_LEVEL_COMMAND_GROUPS",
    "TOP_LEVEL_HELP",
    "attach_command_spec",
    "bind_command",
    "detailed_help",
    "finalize_leaf_epilogs",
    "format_grouped_root_help",
    "get_command_spec",
    "iter_leaf_parsers",
    "make_command_spec",
]
