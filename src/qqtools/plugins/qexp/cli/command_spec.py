"""Typed command registration records used by the qexp parser."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable

from .output import OutputKind


class OutputMode(str, Enum):
    FINITE = "finite"
    RAW = "raw"
    CONTINUOUS = "continuous"


class ContextKind(str, Enum):
    MACHINE = "machine"
    SETUP = "setup"
    NONE = "none"
    PROJECT_WRITE = "project-write"
    PROJECT_READ = "project-read"
    SECTION = "section"
    REGISTERED_PROJECT = "registered-project"


class CommandAudience(str, Enum):
    NORMAL = "normal"
    DEBUG = "debug"


@dataclass(frozen=True, slots=True)
class CommandSpec:
    """Static contract attached to one parser leaf."""

    handler: str
    context: ContextKind
    modes: frozenset[OutputMode]
    output_kinds: frozenset[OutputKind]
    audience: CommandAudience = CommandAudience.NORMAL


def _as_frozenset(value: Enum | Iterable[Enum], enum_type: type[Enum]) -> frozenset[Any]:
    if isinstance(value, enum_type):
        return frozenset({value})
    values = frozenset(value)
    if not all(isinstance(item, enum_type) for item in values):
        raise TypeError(f"command metadata must use {enum_type.__name__} members")
    return values


def _detailed_help(parser: argparse.ArgumentParser, spec: CommandSpec) -> str:
    """Build the disclosure block shared by every executable leaf."""
    machine_wide = spec.context is ContextKind.MACHINE or spec.handler.startswith("agent_config_")
    explicit_project = spec.handler in {
        "admin_repair",
        "admin_clean",
        "admin_operation_show",
        "admin_ready_inspect",
    }
    if spec.handler.startswith("config_"):
        scope = "The selected Project."
        prerequisite = "Project configuration uses --project, QEXP_SHARED_ROOT, saved context, or cwd discovery."
    elif spec.handler == "init":
        scope = "The selected MachineRuntime."
        prerequisite = (
            "Pass an explicit --machine NAME to create or replace the local identity; no Project selection is used."
        )
    elif spec.handler == "project_register":
        scope = "The local MachineRuntime's Project registration inventory."
        prerequisite = "Projects register under the MachineRuntime machine name shown by `qexp agent name`."
    elif spec.handler == "porcelain_up":
        scope = "One existing Project and its local machine registration."
        prerequisite = (
            "Pass a Project path, ID, or unique local name, or select the Project with cwd or saved context. "
            "Use --yes to confirm without a prompt."
        )
    elif spec.handler == "project_drain":
        scope = "One Project binding on the selected MachineRuntime."
        prerequisite = "Disable the Project on this MachineRuntime before draining."
    elif spec.handler == "project_machine_retire":
        scope = "One expired peer registration in the selected Project."
        prerequisite = "Preview on a registered peer machine. Resolve outstanding ownership before applying the plan."
    elif spec.handler == "project_recover":
        scope = "One retired Project binding on its original MachineRuntime."
        prerequisite = (
            "Use the original MachineRuntime administrator account on the affected host with access to the local "
            "binding and shared registration. Rebind requires explicit authorization."
        )
    elif spec.handler == "admin_check":
        scope = "Selected MachineRuntime identity with --identity, or one explicit Project for metadata checks."
        prerequisite = (
            "Project metadata checks require --project PATH. "
            "Identity diagnosis requires no Project or Agent configuration."
        )
    elif spec.handler in {"porcelain_gpus", "porcelain_cpus"}:
        scope = "Machine-wide GPU or CPU capacity on this machine."
        prerequisite = "Initialize this machine first."
    elif spec.handler.startswith("porcelain_notify_"):
        scope = "Global machine default or one Project, selected by --scope."
        prerequisite = "Initialize this machine first (and register the Project for Project scope)."
    elif machine_wide:
        scope = "Machine-wide."
        prerequisite = "Initialize the MachineRuntime first."
    elif explicit_project:
        scope = "One explicitly selected Project."
        prerequisite = "Pass --project PATH; cwd, environment, and saved-context fallback are not accepted."
    elif spec.handler == "task_recover_prelaunch":
        scope = "One observed Task reservation on the owning local MachineRuntime."
        prerequisite = "Copy the recovery command from qexp project status for the selected Project."
    elif spec.handler == "project_binding":
        scope = "Local MachineRuntime registry, local inventory, and the target Project's shared registration."
        prerequisite = "Initialize the MachineRuntime first."
    elif spec.context in {ContextKind.PROJECT_READ, ContextKind.PROJECT_WRITE, ContextKind.SECTION}:
        scope = "The selected Project."
        prerequisite = "Select a Project with --project, QEXP_SHARED_ROOT, saved context, or cwd discovery."
    elif spec.context is ContextKind.REGISTERED_PROJECT:
        scope = "One Project registered in the local MachineRuntime."
        prerequisite = "Pass --project PATH after registering the Project on this machine."
    else:
        scope = "Local command context."
        prerequisite = "No implicit Project mutation is performed."

    activates = spec.handler in {
        "group_retry",
        "group_resume",
        "group_cancel",
        "group_worker_remove",
    }
    if spec.handler in {"porcelain_run", "porcelain_clone"}:
        activation = "Activates the local agent after commit by default.\n--dry-run and --no-activate suppress it."
    elif spec.handler == "project_recover":
        activation = (
            "Precheck is offline. After enable confirmation, follow the returned agent commands for this runtime."
        )
    elif spec.handler == "porcelain_retry":
        activation = "May activate the local machine agent when retries are accepted."
    elif spec.handler == "porcelain_up":
        activation = "Prepares the local registration and waits for this Project to be ready."
    elif spec.handler in {"agent_start", "agent_run", "agent_restart", "agent_stop"}:
        activation = "Explicitly controls the machine-wide agent lifecycle."
    elif activates:
        activation = "May activate the local machine agent to converge accepted work."
    else:
        activation = None
    if spec.handler == "porcelain_show":
        output = "--watch refreshes continuously and rejects --format and --json."
    elif spec.handler in {"porcelain_ps", "porcelain_queue"}:
        output = "--watch refreshes continuously and rejects --format and --json."
    elif spec.handler == "porcelain_logs":
        output = "Application logs go to stdout. qexp diagnostics go to stderr."
    elif spec.handler == "agent_run":
        output = (
            "Foreground debugging stream with no finite startup record; --format does not apply, and "
            "interrupting the agent does not signal launched runners. Ordinary background use is `qexp agent start`."
        )
    elif spec.handler == "agent_restart":
        output = (
            "Finite process-replacement result; readiness may remain pending and is observed with `qexp agent status`."
        )
    elif spec.handler in {"status", "agent_status"}:
        output = (
            "Finite status result with configured mode, distinct observed mode, readiness evidence, and "
            "control-plane health; an active process alone does not certify heartbeat health."
        )
    elif OutputMode.FINITE in spec.modes:
        output = "Finite result supports --format human or --format json."
    else:
        output = "Continuous/raw stream; finite JSON wrapping does not apply."
    positional: list[str] = []
    for action in parser._actions:
        if action.option_strings or action.dest in {"help", argparse.SUPPRESS}:
            continue
        if action.dest == "argv":
            positional.append("-- COMMAND [ARG...]")
        elif action.nargs in ("*", "?", argparse.REMAINDER):
            continue
        elif action.nargs == "+":
            positional.append(action.dest.upper())
        elif action.choices:
            positional.append(str(next(iter(action.choices))))
        else:
            positional.append(action.dest.upper())
    required_options: list[str] = []
    mutually_exclusive_actions = {
        action for group in parser._mutually_exclusive_groups if group.required for action in group._group_actions[:1]
    }
    for action in parser._actions:
        if not action.option_strings or action.dest == "help":
            continue
        if not action.required and action not in mutually_exclusive_actions:
            continue
        option = action.option_strings[0]
        required_options.append(option)
        if action.nargs != 0:
            if action.choices:
                value = str(next(iter(action.choices)))
            elif action.type in {int, float}:
                value = "1"
            else:
                value = action.metavar or action.dest.upper()
            required_options.append(value)
    example_overrides = {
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
    }
    example = example_overrides.get(spec.handler, " ".join((parser.prog, *positional, *required_options)))
    if spec.context is ContextKind.REGISTERED_PROJECT or (explicit_project and "--project" not in example):
        example += " --project PATH"
    is_everyday = spec.handler.startswith("porcelain_") or spec.handler == "use"
    if is_everyday:
        notes = []
        if spec.handler in {"porcelain_status", "porcelain_doctor"}:
            notes.append("Saved selections from qexp use and QEXP_SHARED_ROOT are ignored. Use -p PATH explicitly.")
            notes.append(
                "Local observations only. The current Project is a summary, not the default check target."
                if spec.handler == "porcelain_status"
                else "Inspect the machine and, when recognized, the current Project. Machine repairs always require confirmation."
            )
        if spec.handler.startswith("porcelain_notify_") or spec.handler in {"porcelain_gpus", "porcelain_cpus"}:
            notes.append(prerequisite)
        if activation:
            notes.append(activation)
        if spec.handler in {"porcelain_show", "porcelain_ps", "porcelain_queue", "porcelain_logs"}:
            notes.append(output)
        return "\n".join([*notes, f"Example: {example}"])
    return "\n".join(
        (
            f"Scope: {scope}",
            f"Prerequisite: {prerequisite}",
            *((f"Activation: {activation}",) if activation else ()),
            f"Output: {output}",
            f"Example: {example}",
        )
    )


def bind_command(
    parser: Any,
    *,
    handler: str,
    context: ContextKind,
    modes: OutputMode | Iterable[OutputMode],
    output_kinds: OutputKind | Iterable[OutputKind] = (),
    audience: CommandAudience = CommandAudience.NORMAL,
) -> Any:
    """Attach one typed command specification to an argparse parser."""
    if not isinstance(context, ContextKind):
        raise TypeError("command metadata context must use a ContextKind member")
    spec = CommandSpec(
        handler,
        context,
        _as_frozenset(modes, OutputMode),
        _as_frozenset(output_kinds, OutputKind),
        audience,
    )
    parser.set_defaults(command_spec=spec)
    parser.epilog = _detailed_help(parser, spec)
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    return parser


# High-frequency ("Core") user-facing commands grouped into four visual review families.
# This constant is the single executable source of truth referenced by docs/spec/qexp/qexp_cli_design.md §6.4.
CORE_COMMAND_FAMILIES: dict[str, tuple[tuple[str, ...], ...]] = {
    "agent_health": (
        ("status",),
        ("doctor",),
        ("agent", "status"),
        ("agent", "start"),
        ("agent", "restart"),
        ("agent", "stop"),
        ("gpus",),
        ("cpus",),
        ("machine", "list"),
    ),
    "project_lifecycle": (
        ("agent", "init"),
        ("project", "init"),
        ("project", "register"),
        ("up",),
        ("down",),
        ("project", "status"),
        ("use",),
    ),
    "task_observation": (
        ("ps",),
        ("queue",),
        ("show",),
        ("why",),
        ("history",),
        ("logs",),
    ),
    "task_mutation": (
        ("run",),
        ("clone",),
        ("cancel",),
        ("retry",),
        ("wait",),
    ),
}


__all__ = [
    "CORE_COMMAND_FAMILIES",
    "CommandAudience",
    "CommandSpec",
    "ContextKind",
    "OutputMode",
    "bind_command",
]
