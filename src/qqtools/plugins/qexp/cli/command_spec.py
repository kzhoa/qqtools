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
    DIAGNOSTIC = "diagnostic"


class ContextKind(str, Enum):
    MACHINE = "machine"
    SETUP = "setup"
    NONE = "none"
    PROJECT_WRITE = "project-write"
    PROJECT_READ = "project-read"
    SECTION = "section"
    REGISTERED_PROJECT = "registered-project"
    EXPLICIT_PROJECT = "explicit-project"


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
        "admin_check",
        "admin_clean",
        "admin_operation_show",
        "admin_ready_inspect",
    } or spec.handler.startswith("admin_migrate_")
    if spec.handler.startswith("config_"):
        scope = "The agent section is machine-global; other sections belong to the selected Project."
        prerequisite = (
            "Agent show/set requires an initialized MachineRuntime; Project sections use --project, "
            "QEXP_SHARED_ROOT, saved context, or cwd discovery. Agent reset is unsupported."
        )
    elif spec.handler == "init":
        scope = "The MachineRuntime selected by --machine-runtime-root."
        prerequisite = (
            "Pass an explicit --machine NAME to create or replace the local identity; no Project selection is used."
        )
    elif spec.handler == "project_register":
        scope = "The local MachineRuntime's Project registration inventory."
        prerequisite = "Pass --machine NAME to select the Project registration name; this is setup naming."
    elif spec.handler == "project_recover":
        scope = "One retired Project binding on its original MachineRuntime."
        prerequisite = (
            "Use the original MachineRuntime administrator account on the affected host with access to the local "
            "binding and shared registration. Rebind requires explicit authorization."
        )
    elif spec.handler == "admin_repair":
        scope = "Selected MachineRuntime identity for identity --dry-run; one explicit Project for metadata repair."
        prerequisite = (
            "Identity diagnosis requires --dry-run and no Project; Project metadata repair requires --project PATH."
        )
    elif spec.handler in {"porcelain_gpus", "porcelain_cpus"}:
        scope = "Machine-wide GPU or CPU capacity on this MachineRuntime."
        prerequisite = "Initialize the MachineRuntime with `qexp init --machine NAME` first."
    elif machine_wide:
        scope = "Machine-wide; --project does not narrow this operation."
        prerequisite = "Initialize the MachineRuntime with `qexp init --machine NAME` first."
    elif explicit_project:
        scope = "One explicitly selected Project."
        prerequisite = "Pass --project PATH; cwd, environment, and saved-context fallback are not accepted."
    elif spec.handler == "task_recover_prelaunch":
        scope = "One observed Task reservation on the owning local MachineRuntime."
        prerequisite = "Copy the recovery command from qexp status for the selected Project."
    elif spec.handler == "resolve":
        scope = "The selected MachineRuntime, discovered Project, and optional target selector."
        prerequisite = "No Project or MachineRuntime initialization is required unless resolving a Task target."
    elif spec.handler == "project_binding":
        scope = "Local MachineRuntime registry, local inventory, and the target Project's shared registration."
        prerequisite = "Initialize the MachineRuntime with `qexp init --machine NAME` first."
    elif spec.context in {ContextKind.PROJECT_READ, ContextKind.PROJECT_WRITE, ContextKind.SECTION}:
        scope = "The selected Project."
        prerequisite = "Select a Project with --project, QEXP_SHARED_ROOT, saved context, or cwd discovery."
    elif spec.context is ContextKind.REGISTERED_PROJECT:
        scope = "One Project registered in the local MachineRuntime."
        prerequisite = "Pass --project PATH after registering the Project on this machine."
    else:
        scope = "Local command context."
        prerequisite = "No implicit Project mutation is performed."

    if spec.handler in {"init", "project_register"}:
        identity = "Setup naming: --machine NAME identifies the local machine for this setup operation."
    elif spec.handler.startswith("admin_migrate_"):
        identity = "Migration identity: --machine NAME retains its migration-specific meaning."
    elif spec.handler in {"project_init", "use"}:
        identity = "Setup/context operation; machine identity assertions do not apply."
    elif spec.handler == "submit":
        identity = (
            "Identity assertion: optionally pass --expect-machine NAME; --machine remains a compatibility alias. "
            "--home-machine NAME selects Task placement and does not start a remote agent."
        )
    else:
        identity = "Identity assertion: optionally pass --expect-machine NAME; --machine remains a compatibility alias."

    activates = spec.handler in {
        "task_retry",
        "task_offer",
        "task_share",
        "task_unshare",
        "group_retry",
        "group_resume",
        "group_cancel",
        "group_worker_remove",
    }
    if spec.handler == "submit":
        activation = "Activates the local agent after commit by default; --dry-run and --no-activate suppress it."
    elif spec.handler == "project_recover":
        activation = (
            "Precheck is offline. After enable confirmation, follow the returned agent commands for this runtime."
        )
    elif spec.handler == "admin_migrate_agent":
        activation = "Starts or wakes the machine-wide agent after importing the legacy Project."
    elif spec.handler == "task_availability_set":
        activation = "Activates the local agent after commit unless --no-activate is passed."
    elif spec.handler == "porcelain_run":
        activation = "Activates the local agent after commit by default; --dry-run and --no-activate suppress it."
    elif spec.handler == "porcelain_retry":
        activation = "May activate the local machine agent when retries are accepted."
    elif spec.handler in {"agent_start", "agent_run", "agent_restart", "agent_stop"}:
        activation = "Explicitly controls the machine-wide agent lifecycle."
    elif activates:
        activation = "May activate the local machine agent to converge accepted work."
    else:
        activation = "Does not implicitly activate an agent unless the command result requires lifecycle convergence."
    if spec.modes == frozenset({OutputMode.DIAGNOSTIC}):
        output = "Non-executing compatibility diagnostic on stderr."
    elif spec.handler in {"task_show", "porcelain_show"}:
        output = (
            "Finite human/JSON result by default; --watch is a terminal-only continuous stream that rejects --format."
        )
    elif spec.handler == "porcelain_ps":
        output = "Finite summary supporting --format/--json by default; -w/--watch refreshes continuously."
    elif spec.handler == "porcelain_top":
        output = "Continuous terminal summary stream; --format and --json are rejected."
    elif spec.handler in {"task_logs", "porcelain_logs"}:
        output = (
            "Raw application bytes on stdout, with qexp diagnostics and stream boundaries on stderr; "
            "--format does not apply."
        )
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
        "init": "qexp init --machine NAME",
        "resolve": "qexp resolve",
        "project_register": "qexp project register PATH",
        "project_recover": "qexp project recover SELECTOR --machine-runtime-root ROOT",
        "project_binding": "qexp project binding",
        "use": "qexp use --project PATH",
        "submit": "qexp submit --project PATH -- COMMAND [ARG...]",
        "porcelain_ps": "qexp ps",
        "porcelain_top": "qexp top",
        "porcelain_run": "qexp run --gpus 1 -- python train.py",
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
        "porcelain_notify_test": "qexp notify test",
        "porcelain_notify_enable": "qexp notify enable",
        "porcelain_notify_disable": "qexp notify disable",
        "task_attempt_show": "qexp task attempt show TASK_ID 1",
        "task_availability_set": "qexp task availability set TASK_ID --sharing spillover",
        "config_set": "qexp config set progress --interval-seconds 30 --project PATH",
        "admin_repair": "qexp admin repair identity --dry-run",
        "admin_ready_inspect": "qexp admin ready inspect --project PATH",
        "admin_migrate_schema": "qexp admin migrate schema --project PATH --to-schema 6",
        "admin_migrate_schema6_attest": (
            "qexp admin migrate schema6 attest --project PATH --machine NAME "
            "--activation-id ID --confirm-clients-stopped"
        ),
        "admin_migrate_log": "qexp admin migrate log --project PATH --machine NAME --task-id TASK --attempt-number 1",
        "admin_migrate_agent": "qexp admin migrate agent --project PATH --machine NAME",
    }
    example = example_overrides.get(spec.handler, " ".join((parser.prog, *positional, *required_options)))
    if spec.context is ContextKind.REGISTERED_PROJECT or (explicit_project and "--project" not in example):
        example += " --project PATH"
    return "\n".join(
        (
            f"Scope: {scope}",
            f"Prerequisite: {prerequisite}",
            f"Identity: {identity}",
            f"Activation: {activation}",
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


__all__ = [
    "CommandAudience",
    "CommandSpec",
    "ContextKind",
    "OutputMode",
    "bind_command",
]
