"""Command-specific argument and dispatch contracts."""

from __future__ import annotations

import argparse

from .command_spec import CommandAudience, ContextKind, OutputMode, bind_command
from .output import OutputKind
from .parser import (
    _PROJECT_CONFIG_SECTIONS,
    _add_output_format,
    _duration_seconds,
    _fractional_duration,
    _gpu_limit_gpus,
    _group_name,
    _idle_job_gpu_ids,
    _interval_token,
    _parse_log_size,
    _positive_int,
)


def _nonnegative_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid non-negative integer value: {raw!r}") from exc
    if value < 0:
        raise argparse.ArgumentTypeError("value must be >= 0")
    return value


def _add_project_parser(commands: argparse._SubParsersAction) -> None:
    from .parser import _add_common_options

    project = commands.add_parser(
        "project",
        help="Create shared Projects, inspect status, configure Project policy, and manage enrollment.",
        description="Project commands manage shared truth, configuration, status, and machine enrollment.",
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
        help="Enroll explicit Projects or saved inventory entries under this machine's name.",
        description=(
            "Enroll explicit Projects or saved inventory entries under this MachineRuntime's machine name "
            "(see `qexp agent name`)."
        ),
    )
    project_register.add_argument("paths", nargs="*", help="Project directories or .qexp roots to register.")
    project_register.add_argument(
        "--from-pool",
        action="store_true",
        help="Register Projects listed in the local saved inventory pool.",
    )
    project_register.add_argument(
        "--adopt-existing",
        action="store_true",
        help="Explicitly replace a prior ineligible Project registration that uses this machine's name.",
    )
    _add_output_format(project_register)
    bind_command(
        project_register,
        handler="project_register",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.PROJECT_REGISTER,
    )
    project_list = project_sub.add_parser("list", help="List local Project registrations.")
    project_list.add_argument("--details", action="store_true", help="Show registry and inventory details.")
    _add_output_format(project_list)
    bind_command(
        project_list,
        handler="project_list",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.PROJECT_LIST,
    )
    drain = project_sub.add_parser("drain", help="Service terminal cleanup on a disabled local binding.")
    drain.add_argument("path", metavar="PATH", help="Project directory or its .qexp control directory.")
    drain.add_argument("--wait", action="store_true", help="Continue servicing cleanup until drained or timed out.")
    drain.add_argument("--timeout", type=float, default=30.0, help="Maximum seconds to wait (default: 30).")
    _add_output_format(drain)
    bind_command(
        drain,
        handler="project_drain",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.PROJECT_OPERATION,
    )
    for project_action in ("enable", "disable", "remove"):
        selector = project_sub.add_parser(project_action, help=f"{project_action.capitalize()} a Project registration.")
        if project_action == "remove":
            selector.add_argument("selector", help="Registered Project ID or path.")
        else:
            selector.add_argument(
                "selector",
                nargs="?",
                help="Project ID, path, or directory name (defaults to --project or discovered Project).",
            )
            selector.add_argument(
                "--no-input", action="store_true", default=argparse.SUPPRESS, help="Disable interactive prompts."
            )
        if project_action == "enable":
            selector.add_argument("--yes", action="store_true", default=argparse.SUPPRESS, help="Confirm renewal.")
        _add_output_format(selector)
        bind_command(
            selector,
            handler=f"project_{project_action}",
            context=ContextKind.MACHINE,
            modes=OutputMode.FINITE,
            output_kinds=OutputKind.PROJECT_OPERATION,
        )
    project_status = project_sub.add_parser("status", help="Show a bounded Project overview and next actions.")
    project_status.add_argument("--details", action="store_true", help="Show full human-readable evidence.")
    _add_output_format(project_status)
    bind_command(
        project_status,
        handler="status",
        context=ContextKind.PROJECT_READ,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.STATUS,
    )
    _add_common_options(project_status)

    project_config = project_sub.add_parser("config", help="Inspect or set typed Project configuration.")
    config_sections = _PROJECT_CONFIG_SECTIONS
    config_sub = project_config.add_subparsers(dest="config_action", required=True)
    config_show = config_sub.add_parser("show", help="Show all Project sections or one typed section.")
    config_show.add_argument("--details", action="store_true", help="Show full human-readable evidence.")
    config_show.add_argument(
        "section",
        nargs="?",
        choices=config_sections,
        help="Configuration section name to inspect.",
    )
    _add_output_format(config_show)
    bind_command(
        config_show,
        handler="config_show",
        context=ContextKind.PROJECT_READ,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.CONFIG,
    )
    config_set = config_sub.add_parser("set", help="Set typed options in one configuration section.")
    config_set.add_argument(
        "section",
        choices=config_sections,
        help="Configuration section name to update.",
    )
    config_set.add_argument(
        "--interval",
        dest="interval_seconds",
        type=_fractional_duration,
        help="Polling or heartbeat interval in seconds.",
    )
    config_set.add_argument(
        "--timeout", dest="timeout_seconds", type=_fractional_duration, help="Operation or request timeout in seconds."
    )
    config_set.add_argument(
        "--ttl", dest="ttl_seconds", type=_duration_seconds, help="Claim lease time-to-live in seconds."
    )
    config_set.add_argument(
        "--renew-interval",
        dest="renew_interval_seconds",
        type=_fractional_duration,
        help="Lease renewal interval in seconds.",
    )
    config_set.add_argument(
        "--max-clock-skew",
        dest="max_clock_skew_seconds",
        type=_fractional_duration,
        help="Maximum tolerated clock skew in seconds.",
    )
    config_set.add_argument(
        "--clock-observation-max-age",
        dest="clock_observation_max_age_seconds",
        type=_fractional_duration,
        help="Maximum acceptable age of clock observations in seconds.",
    )
    config_set.add_argument(
        "--clock-provider-margin",
        dest="clock_provider_margin_seconds",
        type=_fractional_duration,
        help="Safety margin added to clock provider bounds in seconds.",
    )
    config_set.add_argument("--clock-provider-priority", help="Ordered priority list of clock providers.")
    config_set.add_argument(
        "--renewal-commit-margin",
        dest="renewal_commit_margin_seconds",
        type=_fractional_duration,
        help="Safety margin before lease expiry to commit renewals in seconds.",
    )
    _add_output_format(config_set)
    bind_command(
        config_set,
        handler="config_set",
        context=ContextKind.PROJECT_WRITE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.CONFIG,
    )
    config_reset = config_sub.add_parser("reset", help="Reset one typed configuration override.")
    config_reset.add_argument(
        "section",
        choices=config_sections,
        help="Configuration section name to reset.",
    )
    _add_output_format(config_reset)
    bind_command(
        config_reset,
        handler="config_reset",
        context=ContextKind.PROJECT_WRITE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.CONFIG,
    )
    _add_common_options(project_config)


def _add_up_parser(commands: argparse._SubParsersAction) -> None:
    up = commands.add_parser("up", help="Bring a Project up on this machine (pass --init to create one).")
    up.add_argument("path", metavar="PATH", nargs="?", help="Project path, ID, or unique local Project name.")
    up.add_argument(
        "--init",
        action="store_true",
        help="Initialize shared Project truth if no .qexp directory exists yet.",
    )
    up.add_argument("--machine", dest="up_machine", metavar="NAME", help="Choose the Project registration name.")
    up.add_argument(
        "-y", "--yes", action="store_true", default=argparse.SUPPRESS, help="Confirm bringing this Project up."
    )
    up.add_argument(
        "--no-input", action="store_true", default=argparse.SUPPRESS, help="Disable interactive confirmation."
    )
    up.add_argument(
        "--adopt-existing",
        action="store_true",
        help="Authorize adoption of an inactive registration after its owner is verified.",
    )
    bind_command(
        up,
        handler="porcelain_up",
        context=ContextKind.SETUP,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.PROJECT_UP,
    )


def _add_down_parser(commands: argparse._SubParsersAction) -> None:
    down = commands.add_parser("down", help="Disable new work and inspect the local Project drain.")
    down.add_argument("path", metavar="PATH", nargs="?", help="Project path, ID, or unique local Project name.")
    down.add_argument("--wait", action="store_true", help="Wait up to 30 seconds for local work to drain.")
    down.add_argument(
        "--stop-agent", action="store_true", help="Stop the agent after verifying the machine is drained."
    )
    down.add_argument("-y", "--yes", action="store_true", default=argparse.SUPPRESS, help="Skip optional prompts.")
    down.add_argument("--no-input", action="store_true", default=argparse.SUPPRESS, help="Disable interactive prompts.")
    bind_command(
        down,
        handler="porcelain_down",
        context=ContextKind.SETUP,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.PROJECT_DOWN,
    )


def _add_status_parser(commands: argparse._SubParsersAction) -> None:
    status = commands.add_parser("status", help="Check whether this machine can accept new tasks.")
    status.add_argument(
        "--check",
        action="store_true",
        help="Exit 1 unless ready without required intervention. Check the machine unless -p selects a Project.",
    )
    status.add_argument(
        "--details", action="store_true", help="Expand local observations without probing shared directories."
    )
    bind_command(
        status,
        handler="porcelain_status",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.MACHINE_STATUS,
    )


def _add_doctor_parser(commands: argparse._SubParsersAction) -> None:
    doctor = commands.add_parser("doctor", help="Diagnose local problems and find safe repairs.")
    doctor.add_argument("--details", action="store_true", help="Show diagnostic evidence and scope.")
    doctor.add_argument("path", metavar="PATH", nargs="?", help="Project path, ID, or unique local Project name.")
    doctor.add_argument("--fix", action="store_true", help="Offer a guarded repair in an interactive session.")
    doctor.add_argument(
        "-y",
        "--yes",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Confirm only a repair confined to an explicitly selected Project on this terminal.",
    )
    doctor.add_argument(
        "--no-input", action="store_true", default=argparse.SUPPRESS, help="Disable interactive repair."
    )
    bind_command(
        doctor,
        handler="porcelain_doctor",
        context=ContextKind.SETUP,
        modes=OutputMode.FINITE,
        output_kinds=(OutputKind.PROJECT_DOCTOR, OutputKind.MACHINE_DOCTOR),
    )


def _add_ps_parser(commands: argparse._SubParsersAction) -> None:
    ps_parser = commands.add_parser("ps", help="Show a one-screen summary of GPUs, CPUs, and active Tasks.")
    ps_parser.add_argument(
        "-a", "--all", action="store_true", help="Summarize all registered Projects on this machine."
    )
    ps_parser.add_argument("-w", "--watch", action="store_true", help="Continuously refresh the terminal overview.")
    ps_parser.add_argument("--details", action="store_true", help="Include project metadata and extra diagnostics.")
    ps_parser.add_argument("--group", type=_group_name, default=None, help="Filter summary by Group name.")
    ps_parser.add_argument(
        "--limit", type=_positive_int, default=None, help="Projects per page when --all is set (1-16)."
    )
    ps_parser.add_argument("--cursor", default=None, help="Opaque continuation cursor for --all Project paging.")
    ps_parser.add_argument(
        "--interval", type=_interval_token, default=None, help="Refresh interval in seconds when --watch is set."
    )
    ps_parser.add_argument(
        "--no-input", action="store_true", default=argparse.SUPPRESS, help="Disable interactive TTY bootstrap prompts."
    )
    _add_output_format(ps_parser)
    bind_command(
        ps_parser,
        handler="porcelain_ps",
        context=ContextKind.PROJECT_READ,
        modes={OutputMode.FINITE, OutputMode.CONTINUOUS},
        output_kinds=OutputKind.SUMMARY,
    )


def _add_queue_parser(commands: argparse._SubParsersAction) -> None:
    queue_parser = commands.add_parser(
        "queue",
        help="Show per-machine GPU occupancy and waiting queue order.",
        description="Show per-machine GPU occupancy and waiting queue order.",
    )
    queue_parser.add_argument(
        "--worker",
        metavar="NAME",
        default=None,
        help="Filter queue view to one registered worker.",
    )
    queue_parser.add_argument(
        "--group",
        type=_group_name,
        default=None,
        help="Filter waiting Tasks by Group name.",
    )
    queue_parser.add_argument(
        "-w",
        "--watch",
        action="store_true",
        help="Continuously refresh the terminal queue view.",
    )
    queue_parser.add_argument(
        "--interval",
        dest="interval_seconds",
        metavar="DURATION",
        type=_interval_token,
        default=None,
        help="Refresh interval in seconds when --watch is set (default: 2).",
    )
    queue_parser.add_argument(
        "--details",
        action="store_true",
        help="Include routing, cursor, and raw GPU slot details in human output.",
    )
    _add_output_format(queue_parser)
    bind_command(
        queue_parser,
        handler="porcelain_queue",
        context=ContextKind.PROJECT_READ,
        modes={OutputMode.FINITE, OutputMode.CONTINUOUS},
        output_kinds=OutputKind.QUEUE,
    )


def _add_history_parser(commands: argparse._SubParsersAction) -> None:
    history_parser = commands.add_parser("history", help="Show completed Tasks in this Project, newest first.")
    history_parser.add_argument(
        "--phase",
        choices=("succeeded", "failed", "cancelled"),
        default=None,
        help="Filter history by a single terminal phase.",
    )
    history_parser.add_argument("--group", type=_group_name, default=None, help="Filter history by Group name.")
    history_parser.add_argument(
        "--page-size",
        type=_positive_int,
        default=None,
        help="Tasks per page, from 1 through 1000 (default: 20).",
    )
    history_parser.add_argument("--cursor", default=None, help="Opaque continuation cursor from a previous page.")
    history_parser.add_argument(
        "--no-input", action="store_true", default=argparse.SUPPRESS, help="Disable interactive TTY bootstrap prompts."
    )
    _add_output_format(history_parser)
    bind_command(
        history_parser,
        handler="porcelain_history",
        context=ContextKind.PROJECT_READ,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.HISTORY,
    )


def _add_run_parser(commands: argparse._SubParsersAction) -> None:
    run_parser = commands.add_parser(
        "run",
        help="Submit a command or manifest with inferred defaults.",
        description=(
            "Submit a command or manifest using the verified local identity.\n"
            "qexp does not remotely start a target agent."
        ),
    )
    run_basic = run_parser.add_argument_group("Basic Options")
    run_basic.add_argument(
        "-p", "--project", dest="project", default=argparse.SUPPRESS, help="Project directory or .qexp root."
    )
    run_basic.add_argument("-f", "--file", dest="manifest_file", help="YAML/JSON batch submission manifest path.")
    run_basic.add_argument(
        "--only",
        dest="only",
        action="append",
        default=None,
        metavar="KEY_GLOB",
        help="Filter manifest Tasks by key glob (repeatable or comma-separated; manifest mode only).",
    )
    run_basic.add_argument(
        "--deps",
        dest="deps",
        choices=("fail", "include", "ignore"),
        default=None,
        help="Handle excluded upstream depends_on_keys with --only (fail, include, or ignore).",
    )
    run_basic.add_argument("-n", "--name", help="Human-readable Task name (derived from CMD if omitted).")
    run_basic.add_argument(
        "-e",
        "--env",
        dest="env_assignments",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help="Environment variable for the Task (repeatable).",
    )
    run_basic.add_argument("--group", help="Group name to attach the submitted Task(s) to.")
    run_basic.add_argument(
        "--workers",
        default=None,
        help="Group Worker Set (<m1,m2> or @all).",
    )
    run_basic.add_argument(
        "--worker",
        dest="placement_workers",
        action="append",
        default=None,
        metavar="MACHINE",
        help="Restrict Task placement eligibility to MACHINE (repeatable; ranked-queue-v1).",
    )
    run_basic.add_argument(
        "--front",
        action="store_true",
        help="Place submitted Task(s) at the front of the Project logical queue (ranked-queue-v1).",
    )
    run_basic.add_argument("--gpus", type=int, default=None, help="Number of GPUs requested per Task.")
    run_basic.add_argument("--cpus", type=int, default=None, help="Number of CPU slots requested.")
    run_basic.add_argument("--cpu", action="store_true", help="Run on the CPU lane with 1 CPU slot and 0 GPUs.")
    run_basic.add_argument(
        "--depends-on",
        action="append",
        default=None,
        metavar="TARGET",
        help="Upstream dependency (@last, full Task ID, or unique prefix; repeatable).",
    )
    run_basic.add_argument("--cwd", help="Working directory for the submitted Task(s).")
    run_basic.add_argument("--dry-run", action="store_true", help="Validate and preview submission without writing.")
    run_basic.add_argument("-q", "--quiet", action="store_true", help="Print only committed Task ID(s) to stdout.")
    run_advanced = run_parser.add_argument_group("Advanced Options")
    run_advanced.add_argument("--home-machine", default=None, help="Target home machine name for scheduling.")
    run_advanced.add_argument(
        "--sharing",
        choices=("private", "spillover"),
        default=None,
        help="Placement sharing mode (private or spillover).",
    )
    run_advanced.add_argument(
        "--offer-after",
        dest="offer_after_seconds",
        type=_duration_seconds,
        default=None,
        help="Delay before offering spillover work.",
    )
    run_advanced.add_argument("--idempotency-key", metavar="KEY", help="Client key to deduplicate retried submissions.")
    run_advanced.add_argument("--no-activate", action="store_true", help="Submit without activating the local agent.")
    run_advanced.add_argument(
        "--no-input", action="store_true", default=argparse.SUPPRESS, help="Disable interactive TTY bootstrap prompts."
    )
    run_prog = run_advanced.add_mutually_exclusive_group()
    run_prog.add_argument(
        "--live-progress", dest="live_progress_override", action="store_true", help="Enable live progress."
    )
    run_prog.add_argument(
        "--no-live-progress", dest="live_progress_override", action="store_false", help="Disable live progress."
    )
    run_parser.set_defaults(live_progress_override=None)
    run_env_inherit = run_advanced.add_mutually_exclusive_group()
    run_env_inherit.add_argument(
        "--no-inherit-env",
        dest="inherit_env",
        action="store_const",
        const="none",
        help="Do not inherit curated submission shell variables.",
    )
    run_env_inherit.add_argument(
        "--inherit-local-env",
        dest="inherit_env",
        action="store_const",
        const="local",
        help="Apply curated local toolchain variables on remote hosts.",
    )
    run_parser.set_defaults(inherit_env="auto")
    run_parser.add_argument("argv", nargs=argparse.REMAINDER, help="Command to execute (with or without --).")
    _add_output_format(run_parser)
    bind_command(
        run_parser,
        handler="porcelain_run",
        context=ContextKind.PROJECT_WRITE,
        modes={OutputMode.FINITE, OutputMode.RAW},
        output_kinds=OutputKind.SUBMISSION,
    )


def _add_clone_parser(commands: argparse._SubParsersAction) -> None:
    clone_parser = commands.add_parser(
        "clone",
        help="Clone an existing Task into a new Task with optional overrides.",
        description=(
            "Fork an existing Task into a new Task with inherited defaults and overrides.\n"
            "Does not modify the source Task; pass -- NEW_COMMAND... to override command."
        ),
    )
    clone_parser.add_argument(
        "target",
        metavar="TARGET",
        help="Source Task ID, proven-unique prefix, or @last.",
    )
    clone_basic = clone_parser.add_argument_group("Basic Options")
    clone_basic.add_argument(
        "-p", "--project", dest="project", default=argparse.SUPPRESS, help="Project directory or .qexp root."
    )
    clone_basic.add_argument(
        "--name",
        default=None,
        help="Human-readable Task name (inherits source Task name if omitted).",
    )
    clone_basic.add_argument(
        "-e",
        "--env",
        dest="env_assignments",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help="Set or override an environment variable for the cloned Task (repeatable).",
    )
    clone_basic.add_argument(
        "--unset-env",
        dest="unset_env",
        action="append",
        default=None,
        metavar="KEY",
        help="Remove an inherited environment variable (repeatable).",
    )
    clone_group_sel = clone_basic.add_mutually_exclusive_group()
    clone_group_sel.add_argument(
        "--group", default=None, help="Group name to attach the cloned Task to (inherits source Group if omitted)."
    )
    clone_group_sel.add_argument(
        "--no-group", action="store_true", help="Detach the cloned Task from the source Task's Group."
    )
    clone_basic.add_argument("--workers", default=None, help="Group Worker Set (<m1,m2> or @all).")
    clone_basic.add_argument("--gpus", type=int, default=None, help="Number of GPUs requested for the cloned Task.")
    clone_basic.add_argument("--cpus", type=int, default=None, help="Number of CPU slots requested.")
    clone_basic.add_argument("--cpu", action="store_true", help="Run on the CPU lane with 1 CPU slot and 0 GPUs.")
    clone_basic.add_argument(
        "--depends-on",
        action="append",
        default=None,
        metavar="TARGET",
        help="Upstream dependency (@last, full Task ID, or unique prefix; repeatable; source dependencies are not copied).",
    )
    clone_basic.add_argument("--cwd", default=None, help="Working directory for the cloned Task.")
    clone_basic.add_argument("--dry-run", action="store_true", help="Validate and preview clone without writing.")
    clone_basic.add_argument("-q", "--quiet", action="store_true", help="Print only committed Task ID to stdout.")

    clone_advanced = clone_parser.add_argument_group("Advanced Options")
    clone_advanced.add_argument("--home-machine", default=None, help="Target home machine name for scheduling.")
    clone_advanced.add_argument(
        "--sharing",
        choices=("private", "spillover"),
        default=None,
        help="Placement sharing mode (private or spillover).",
    )
    clone_advanced.add_argument(
        "--offer-after",
        dest="offer_after_seconds",
        type=_duration_seconds,
        default=None,
        help="Delay before offering spillover work.",
    )
    clone_advanced.add_argument(
        "--idempotency-key", metavar="KEY", help="Client key to deduplicate retried submissions."
    )
    clone_advanced.add_argument("--no-activate", action="store_true", help="Submit without activating the local agent.")
    clone_advanced.add_argument(
        "--no-input", action="store_true", default=argparse.SUPPRESS, help="Disable interactive TTY bootstrap prompts."
    )
    clone_prog = clone_advanced.add_mutually_exclusive_group()
    clone_prog.add_argument(
        "--live-progress", dest="live_progress_override", action="store_true", help="Enable live progress."
    )
    clone_prog.add_argument(
        "--no-live-progress", dest="live_progress_override", action="store_false", help="Disable live progress."
    )
    clone_parser.set_defaults(live_progress_override=None)
    clone_env_inherit = clone_advanced.add_mutually_exclusive_group()
    clone_env_inherit.add_argument(
        "--no-inherit-env",
        dest="inherit_env",
        action="store_const",
        const="none",
        help="Do not inherit curated submission shell variables.",
    )
    clone_env_inherit.add_argument(
        "--inherit-local-env",
        dest="inherit_env",
        action="store_const",
        const="local",
        help="Apply curated local toolchain variables on remote hosts.",
    )
    clone_parser.set_defaults(inherit_env=None, argv=[])
    _add_output_format(clone_parser)
    bind_command(
        clone_parser,
        handler="porcelain_clone",
        context=ContextKind.PROJECT_WRITE,
        modes={OutputMode.FINITE, OutputMode.RAW},
        output_kinds=OutputKind.SUBMISSION,
    )


def _add_logs_parser(commands: argparse._SubParsersAction) -> None:
    logs_parser = commands.add_parser("logs", help="View or stream logs for @last or a target Task.")
    logs_parser.add_argument(
        "target", nargs="?", default=None, help="Task selector (@last, ID, prefix, or name; defaults to @last)."
    )
    logs_parser.add_argument(
        "-f",
        "--follow",
        action="store_true",
        help="Stream logs until terminal state (add --follow-retries to keep waiting for retries).",
    )
    logs_parser.add_argument(
        "--follow-retries",
        action="store_true",
        help="Keep waiting for later retry Attempts after a terminal result.",
    )
    logs_parser.add_argument("-n", "--tail", default=None, help="Number of trailing lines to display.")
    logs_parser.add_argument("--attempt", type=_positive_int, default=None, help="Specific Attempt number (1-based).")
    logs_parser.add_argument(
        "--interval", type=_interval_token, default=None, help="Polling interval in seconds when --follow is set."
    )
    logs_parser.add_argument(
        "--no-input",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Fail deterministically instead of prompting.",
    )
    bind_command(
        logs_parser,
        handler="porcelain_logs",
        context=ContextKind.PROJECT_READ,
        modes={OutputMode.RAW, OutputMode.CONTINUOUS},
        output_kinds=(),
    )


def _add_show_parser(commands: argparse._SubParsersAction) -> None:
    show_parser = commands.add_parser("show", help="Inspect one Task summary (--details for full evidence).")
    show_parser.add_argument(
        "target", nargs="?", default=None, help="Task selector (@last, ID, prefix, or name; defaults to @last)."
    )
    show_parser.add_argument("--details", action="store_true", help="Show full task details and diagnostics.")
    show_parser.add_argument(
        "-w",
        "--watch",
        action="store_true",
        help="Watch this Task until terminal state (add --follow-retries to keep waiting for retries).",
    )
    show_parser.add_argument(
        "--follow-retries",
        action="store_true",
        help="Keep watching for later retry Attempts after a terminal result.",
    )
    show_parser.add_argument(
        "--interval", type=_interval_token, default=None, help="Polling interval in seconds when --watch is set."
    )
    show_parser.add_argument(
        "--no-input",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Fail deterministically instead of prompting.",
    )
    _add_output_format(show_parser)
    bind_command(
        show_parser,
        handler="porcelain_show",
        context=ContextKind.PROJECT_READ,
        modes={OutputMode.FINITE, OutputMode.CONTINUOUS},
        output_kinds={OutputKind.TASK_SHOW, OutputKind.TASK_WATCH},
    )


def _add_why_parser(commands: argparse._SubParsersAction) -> None:
    why_parser = commands.add_parser("why", help="Diagnose why a Task is waiting, blocked, or failed.")
    why_parser.add_argument(
        "target", nargs="?", default=None, help="Task selector (@last, ID, prefix, or name; defaults to @last)."
    )
    why_parser.add_argument("--details", action="store_true", help="Include Attempt and scheduling diagnostics.")
    why_parser.add_argument(
        "-n",
        "--tail",
        type=_positive_int,
        default=None,
        help="Maximum number of log lines to show (default: 10).",
    )
    why_parser.add_argument(
        "--no-input",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Fail deterministically instead of prompting.",
    )
    _add_output_format(why_parser)
    bind_command(
        why_parser,
        handler="porcelain_why",
        context=ContextKind.PROJECT_READ,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.TASK_WHY,
    )


def _add_cancel_parser(commands: argparse._SubParsersAction) -> None:
    cancel_parser = commands.add_parser("cancel", help="Cancel one or more Tasks safely.")
    cancel_parser.add_argument(
        "targets", nargs="*", help="Task IDs, unique prefixes, @last, @running, @queued, or @blocked."
    )
    cancel_parser.add_argument("--group", type=_group_name, default=None, help="Filter cancellation by Group name.")
    cancel_parser.add_argument("--all", action="store_true", help="Select all queued, running, and blocked Tasks.")
    cancel_parser.add_argument(
        "-y", "--yes", action="store_true", default=argparse.SUPPRESS, help="Confirm cancellation non-interactively."
    )
    cancel_parser.add_argument(
        "--no-input", action="store_true", default=argparse.SUPPRESS, help="Disable interactive confirmation prompts."
    )
    _add_output_format(cancel_parser)
    bind_command(
        cancel_parser,
        handler="porcelain_cancel",
        context=ContextKind.PROJECT_WRITE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.BATCH_MUTATION,
    )


def _add_retry_parser(commands: argparse._SubParsersAction) -> None:
    retry_parser = commands.add_parser("retry", help="Retry failed Tasks with or without a Group.")
    retry_parser.add_argument("targets", nargs="*", help="Task IDs, unique prefixes, @last, or @failed.")
    retry_parser.add_argument("--group", type=_group_name, default=None, help="Filter retry by Group name.")
    retry_parser.add_argument(
        "--supersede-attempt",
        metavar="ATTEMPT_ID",
        help=(
            "Abandon qexp ownership of one active Attempt without stopping a possibly live process; "
            "this can cause duplicate execution and external output writes."
        ),
    )
    retry_parser.add_argument(
        "-q", "--quiet", action="store_true", help="Print only accepted Task ID(s) to stdout, one per line."
    )
    retry_parser.add_argument(
        "-y", "--yes", action="store_true", default=argparse.SUPPRESS, help="Confirm retry non-interactively."
    )
    retry_parser.add_argument(
        "--no-input", action="store_true", default=argparse.SUPPRESS, help="Disable interactive confirmation prompts."
    )
    _add_output_format(retry_parser)
    bind_command(
        retry_parser,
        handler="porcelain_retry",
        context=ContextKind.PROJECT_WRITE,
        modes={OutputMode.FINITE, OutputMode.RAW},
        output_kinds=OutputKind.BATCH_MUTATION,
    )


def _add_wait_parser(commands: argparse._SubParsersAction) -> None:
    wait_parser = commands.add_parser("wait", help="Wait for one or more Tasks or a Group's current Tasks to finish.")
    wait_parser.add_argument(
        "targets", nargs="*", help="Task targets (@last, @running, @queued, IDs, prefixes, or names)."
    )
    wait_parser.add_argument("--group", default=None, help="Wait for the Group's current Tasks captured at start.")
    wait_parser.add_argument("--timeout", default=None, help="Maximum wait duration (e.g. 30s, 5m, 1h).")
    wait_parser.add_argument("--interval", type=_interval_token, default=None, help="Polling interval in seconds.")
    wait_parser.add_argument(
        "--no-input", action="store_true", default=argparse.SUPPRESS, help="Disable interactive disambiguation prompts."
    )
    _add_output_format(wait_parser)
    bind_command(
        wait_parser,
        handler="porcelain_wait",
        context=ContextKind.PROJECT_READ,
        modes=OutputMode.FINITE,
        output_kinds={OutputKind.TASK_WAIT, OutputKind.MULTI_WAIT},
    )


def _add_gpus_parser(commands: argparse._SubParsersAction) -> None:
    gpus_parser = commands.add_parser("gpus", help="View or set visible GPUs on this machine.")
    gpus_parser.add_argument("--details", action="store_true", help="Show full human-readable evidence.")
    gpus_parser.add_argument("spec", nargs="?", default=None, help="GPU list (e.g. 0,1), 'all', or 'none'.")
    gpus_parser.add_argument(
        "--expected-revision",
        type=int,
        default=None,
        help="Expected GPU policy revision for compare-and-set edits.",
    )
    gpus_parser.add_argument(
        "--no-input", action="store_true", default=argparse.SUPPRESS, help="Disable interactive TTY bootstrap prompts."
    )
    _add_output_format(gpus_parser)
    bind_command(
        gpus_parser,
        handler="porcelain_gpus",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.GPU_POLICY,
    )


def _add_cpus_parser(commands: argparse._SubParsersAction) -> None:
    cpus_parser = commands.add_parser("cpus", help="View or set CPU slot capacity on this machine.")
    cpus_parser.add_argument("--details", action="store_true", help="Show full human-readable evidence.")
    cpus_parser.add_argument(
        "capacity", nargs="?", default=None, help="Non-negative integer CPU slot capacity (including 0)."
    )
    cpus_parser.add_argument(
        "--no-input", action="store_true", default=argparse.SUPPRESS, help="Disable interactive TTY bootstrap prompts."
    )
    _add_output_format(cpus_parser)
    bind_command(
        cpus_parser,
        handler="porcelain_cpus",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.CPU_LANE,
    )


def _add_notify_parser(commands: argparse._SubParsersAction) -> None:
    notify_parser = commands.add_parser(
        "notify", help="Configure Feishu notifications (global default or Project scope)."
    )
    notify_sub = notify_parser.add_subparsers(dest="notify_action", required=True)
    for action_name, action_help in (
        ("setup", "Configure and enable notifications."),
        ("show", "Show current notification settings."),
        ("set", "Edit notification settings without toggling enablement."),
        ("reset", "Reset notification settings."),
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
        sub_p.add_argument(
            "--no-input", action="store_true", default=argparse.SUPPRESS, help="Disable interactive prompts."
        )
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
            sub_p.add_argument(
                "--on",
                dest="events",
                choices=("all", "failed", "group"),
                default=None,
                help="Which lifecycle events to notify on (default: all).",
            )
            tail_group = sub_p.add_mutually_exclusive_group()
            tail_group.add_argument(
                "--include-failure-tail",
                dest="include_failure_tail",
                action="store_true",
                default=None,
                help="Attach a bounded sanitized failure Traceback/log snippet on failures.",
            )
            tail_group.add_argument(
                "--no-include-failure-tail",
                dest="include_failure_tail",
                action="store_false",
                default=None,
                help="Do not attach failure log snippets on failure notifications.",
            )
        elif action_name == "set":
            wh_group = sub_p.add_mutually_exclusive_group()
            wh_group.add_argument("--webhook-env", metavar="NAME", help="Environment variable supplying webhook URL.")
            wh_group.add_argument("--webhook-stdin", action="store_true", help="Read webhook URL from stdin.")
            sign_group = sub_p.add_mutually_exclusive_group()
            sign_group.add_argument(
                "--secret-env", metavar="NAME", help="Environment variable supplying signing secret."
            )
            sign_group.add_argument(
                "--unsigned", action="store_true", help="Clear signing secret requirement on the destination."
            )
            sub_p.add_argument(
                "--timeout", dest="timeout_seconds", type=_fractional_duration, help="HTTP request timeout in seconds."
            )
            sub_p.add_argument(
                "--on",
                dest="events",
                choices=("all", "failed", "group"),
                default=None,
                help="Which lifecycle events to notify on (default: all).",
            )
            tail_group = sub_p.add_mutually_exclusive_group()
            tail_group.add_argument(
                "--include-failure-tail",
                dest="include_failure_tail",
                action="store_true",
                default=None,
                help="Attach a bounded sanitized failure Traceback/log snippet on failures.",
            )
            tail_group.add_argument(
                "--no-include-failure-tail",
                dest="include_failure_tail",
                action="store_false",
                default=None,
                help="Do not attach failure log snippets on failure notifications.",
            )
        _add_output_format(sub_p)
        bind_command(
            sub_p,
            handler=f"porcelain_notify_{action_name}",
            context=ContextKind.SECTION,
            modes=OutputMode.FINITE,
            output_kinds=OutputKind.CONFIG,
        )


def _add_use_parser(commands: argparse._SubParsersAction) -> None:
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
        "-p",
        "--project",
        dest="project",
        default=argparse.SUPPRESS,
        help="Project directory or .qexp control directory to save.",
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


def _add_completion_parser(commands: argparse._SubParsersAction) -> None:
    comp_parser = commands.add_parser(
        "completion",
        help="Print shell tab-completion script for bash, zsh, or fish.",
        description="Print a zero-dependency shell tab-completion script for bash, zsh, or fish.",
    )
    comp_parser.add_argument(
        "shell",
        choices=("bash", "zsh", "fish"),
        help="Target shell (bash, zsh, or fish).",
    )
    bind_command(
        comp_parser,
        handler="completion",
        context=ContextKind.NONE,
        modes=OutputMode.RAW,
        output_kinds=(),
    )


def _add__complete_parser(commands: argparse._SubParsersAction) -> None:
    comp_parser = commands.add_parser(
        "__complete",
        help="Emit shell completion candidates for the current command line.",
        description="Hidden shell tab-completion helper for qexp.",
    )
    comp_parser.add_argument(
        "--shell",
        choices=("bash", "zsh", "fish"),
        default="bash",
        help="Target shell format (bash, zsh, or fish).",
    )
    comp_parser.add_argument(
        "--cword",
        type=int,
        default=-1,
        help="Zero-based index of the active word being completed.",
    )
    comp_parser.add_argument(
        "words",
        nargs=argparse.REMAINDER,
        help="Command-line words to complete.",
    )
    bind_command(
        comp_parser,
        handler="__complete",
        context=ContextKind.NONE,
        modes=OutputMode.RAW,
        output_kinds=(),
        audience=CommandAudience.DEBUG,
    )


def _add_task_parser(commands: argparse._SubParsersAction) -> None:
    task = commands.add_parser("task", help="List Tasks and manage dependencies or spillover availability.")
    task_sub = task.add_subparsers(dest="task_action", required=True)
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
    task_move = task_sub.add_parser(
        "move",
        help="Move unclaimed queued Tasks to the front or back of the logical queue.",
    )
    task_move.add_argument("targets", nargs="+", metavar="TASK", help="Unclaimed queued Task ID(s) or @queued.")
    move_pos = task_move.add_mutually_exclusive_group(required=True)
    move_pos.add_argument("--front", action="store_true", help="Move target Task(s) to the front as an ordered block.")
    move_pos.add_argument("--back", action="store_true", help="Move target Task(s) to the back as an ordered block.")
    task_move.add_argument("--dry-run", action="store_true", help="Preview changes without mutating Task records.")
    _add_output_format(task_move)
    bind_command(
        task_move,
        handler="task_move",
        context=ContextKind.PROJECT_WRITE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.TASK_QUEUE_CONTROL,
    )
    task_pause = task_sub.add_parser(
        "pause",
        help="Pause unclaimed queued Tasks only (never pauses running processes).",
    )
    task_pause.add_argument("targets", nargs="+", metavar="TASK", help="Unclaimed queued Task ID(s) or @queued.")
    task_pause.add_argument("--dry-run", action="store_true", help="Preview changes without mutating Task records.")
    _add_output_format(task_pause)
    bind_command(
        task_pause,
        handler="task_pause",
        context=ContextKind.PROJECT_WRITE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.TASK_QUEUE_CONTROL,
    )
    task_resume = task_sub.add_parser(
        "resume",
        help="Resume paused unclaimed queued Tasks in-place without changing queue rank.",
    )
    task_resume.add_argument(
        "targets", nargs="+", metavar="TASK", help="Paused unclaimed queued Task ID(s) or @queued."
    )
    task_resume.add_argument("--dry-run", action="store_true", help="Preview changes without mutating Task records.")
    _add_output_format(task_resume)
    bind_command(
        task_resume,
        handler="task_resume",
        context=ContextKind.PROJECT_WRITE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.TASK_QUEUE_CONTROL,
    )
    task_placement = task_sub.add_parser(
        "placement",
        help="Update placement eligibility for unclaimed queued Tasks.",
    )
    task_placement_sub = task_placement.add_subparsers(dest="placement_action", required=True)
    task_placement_set = task_placement_sub.add_parser(
        "set",
        help="Retarget unclaimed queued Tasks without changing Task ID, dependencies, or queue rank.",
    )
    task_placement_set.add_argument(
        "targets", nargs="+", metavar="TASK", help="Unclaimed queued Task ID(s) or @queued."
    )
    placement_target = task_placement_set.add_mutually_exclusive_group(required=True)
    placement_target.add_argument(
        "--group-pool",
        action="store_true",
        help="Allow any active Worker in the Task's Group.",
    )
    placement_target.add_argument(
        "--worker",
        dest="placement_workers",
        action="append",
        default=None,
        metavar="MACHINE",
        help="Pin or restrict Task placement to MACHINE (repeatable).",
    )
    task_placement_set.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview changes without mutating Task records.",
    )
    _add_output_format(task_placement_set)
    bind_command(
        task_placement_set,
        handler="task_placement_set",
        context=ContextKind.PROJECT_WRITE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.TASK_QUEUE_CONTROL,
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
        "--order",
        choices=("task-id", "latest"),
        default="task-id",
        help="Ordering mode (task-id ascending, or latest for merged terminal history newest-first).",
    )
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
                help="Upstream Task ID, unique prefix, or @last (repeatable).",
            )
        _add_output_format(action)
        bind_command(
            action,
            handler=f"task_dependencies_{name}",
            context=ContextKind.PROJECT_WRITE if name != "show" else ContextKind.PROJECT_READ,
            modes=OutputMode.FINITE,
            output_kinds=OutputKind.DEPENDENCIES,
        )


def _add_group_parser(commands: argparse._SubParsersAction) -> None:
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
    show_group = group_sub.add_parser("show", help="Show one Group and its Worker Set or live-progress policy.")
    show_group.add_argument("name", type=_group_name, help="Group name.")
    show_group.add_argument(
        "--progress", action="store_true", help="Show the live-progress policy for new submissions in this Group."
    )
    _add_output_format(show_group)
    bind_command(
        show_group,
        handler="group_show",
        context=ContextKind.PROJECT_READ,
        modes=OutputMode.FINITE,
        output_kinds={OutputKind.GROUP_SHOW, OutputKind.GROUP_PROGRESS_POLICY},
    )
    group_set = group_sub.add_parser("set", help="Set Group defaults for new submissions.")
    group_set.add_argument("name", help="Group name.")
    group_live_progress = group_set.add_mutually_exclusive_group(required=True)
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
    group_set.set_defaults(live_progress_choice=None)
    _add_output_format(group_set)
    bind_command(
        group_set,
        handler="group_set",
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
    for name in ("list", "set", "drain", "resume", "remove"):
        action = worker_sub.add_parser(name, help=f"{name.capitalize()} a Group worker.", allow_abbrev=name != "remove")
        action.add_argument("group_name", help="Target Group name.")
        if name != "list":
            action.add_argument("worker_machine", help="Worker machine name.")
        if name == "set":
            action.add_argument(
                "--add",
                dest="should_add",
                action="store_true",
                help="Add the worker or confirm that its existing policy matches the supplied settings.",
            )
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


def _add_machine_parser(commands: argparse._SubParsersAction) -> None:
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


def _add_agent_parser(commands: argparse._SubParsersAction) -> None:
    agent = commands.add_parser("agent", help="Initialize and manage the local machine agent.")
    agent_sub = agent.add_subparsers(dest="agent_action", required=True)
    agent_init = agent_sub.add_parser(
        "init",
        help="Initialize or replace the machine runtime.",
        description=(
            "Initialize the local machine identity and global agent policy. Use --machine NAME as the setup name; "
            "identity assertions apply only to ordinary commands. Project creation and enrollment are separate; "
            "use qexp project register PATH after creating shared truth."
        ),
    )
    agent_init.add_argument(
        "--machine",
        dest="init_machine",
        metavar="NAME",
        help="Local machine identity to create or replace during setup.",
    )
    agent_init.add_argument(
        "--agent-mode",
        choices=("on_demand", "daemon"),
        help="Default lifecycle mode for the local machine agent.",
    )
    agent_init.add_argument(
        "--detach-old-runtime",
        action="store_true",
        help="Detach an existing registered runtime identity when replacing.",
    )
    agent_init.add_argument(
        "-y",
        "--yes",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Confirm non-interactive initialization or replacement.",
    )
    agent_init.add_argument(
        "--no-input", action="store_true", default=argparse.SUPPRESS, help="Disable interactive prompts."
    )
    _add_output_format(agent_init)
    bind_command(
        agent_init,
        handler="init",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.MACHINE_INIT,
    )
    for name in ("start", "run", "restart", "status", "stop"):
        help_text = (
            "Run the machine-wide local agent in the foreground for debugging; use qexp agent start for ordinary use."
            if name == "run"
            else f"{name.capitalize()} the machine-wide local agent."
        )
        action = agent_sub.add_parser(name, help=help_text)
        if name == "status":
            action.add_argument("--details", action="store_true", help="Show full human-readable evidence.")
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
        type=_fractional_duration,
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
    agent_config = agent_sub.add_parser("config", help="Inspect or set machine-wide agent configuration.")
    agent_config_sub = agent_config.add_subparsers(dest="agent_config_resource", required=True)
    agent_config_show = agent_config_sub.add_parser("show", help="Show the machine agent configuration.")
    _add_output_format(agent_config_show)
    bind_command(
        agent_config_show,
        handler="agent_config_show",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.CONFIG,
    )
    agent_config_set = agent_config_sub.add_parser("set", help="Update the machine agent configuration.")
    agent_config_set.add_argument("--name", help="Local machine agent name.")
    agent_config_set.add_argument(
        "--agent-mode",
        choices=("daemon", "on_demand"),
        help="Local machine agent lifecycle mode.",
    )
    agent_config_set.add_argument(
        "--log-max-size",
        type=_parse_log_size,
        help="Set the next agent instance's log rotation trigger. Output may exceed this threshold.",
    )
    agent_config_set.add_argument(
        "--external-vram-threshold-mib",
        type=_nonnegative_int,
        default=None,
        help="External GPU VRAM busy threshold in MiB on this machine (default: 1024).",
    )
    agent_config_set.add_argument(
        "--external-vram-policy",
        choices=("prefer-clean", "skip-busy", "ignore"),
        default=None,
        help="How scheduling treats unreserved GPUs above the external VRAM threshold (default: prefer-clean).",
    )
    _add_output_format(agent_config_set)
    bind_command(
        agent_config_set,
        handler="agent_config_set",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.CONFIG,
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
    idle_job_enabled.add_argument(
        "--enabled", "--enable", dest="enable", action="store_true", default=None, help="Enable the machine Idle Job."
    )
    idle_job_enabled.add_argument(
        "--no-enabled",
        "--disable",
        dest="disable",
        action="store_true",
        default=None,
        help="Disable the machine Idle Job.",
    )
    idle_job_set.add_argument("--command", dest="idle_job_command", help="Command string to run when GPUs are idle.")
    idle_job_set.add_argument(
        "--gpu-ids",
        type=_idle_job_gpu_ids,
        help="Comma-separated signed GPU IDs for Idle Job execution.",
    )
    idle_job_set.add_argument("--working-directory", help="Working directory for the Idle Job.")
    idle_job_set.add_argument(
        "--idle-delay",
        dest="idle_delay_seconds",
        type=_fractional_duration,
        help="Seconds a GPU must stay idle before launching the Idle Job.",
    )
    idle_job_set.add_argument(
        "--stop-timeout",
        dest="stop_timeout_seconds",
        type=_fractional_duration,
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


def _add_admin_parser(commands: argparse._SubParsersAction) -> None:
    admin = commands.add_parser("admin", help="Run Project metadata diagnostics, recovery, and upgrade operations.")
    admin_sub = admin.add_subparsers(dest="admin_action", required=True)
    unstick = admin_sub.add_parser(
        "unstick",
        help="Recover an exact expired pre-launch claim or finish its reservation cleanup.",
    )
    unstick.add_argument("task_id", metavar="TASK", help="Task identifier with expired pre-launch claim.")
    unstick.add_argument(
        "--expected-target",
        metavar="TOKEN",
        required=True,
        help="Copy the observed target from qexp project status.",
    )
    _add_output_format(unstick)
    bind_command(
        unstick,
        handler="task_recover_prelaunch",
        context=ContextKind.PROJECT_WRITE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.TASK_RECOVER_PRELAUNCH,
    )
    retire = admin_sub.add_parser("retire", help="Retire an expired peer registration.")
    retire.add_argument("path", metavar="PATH", help="Project directory or .qexp root.")
    retire.add_argument(
        "--machine",
        dest="project_machine",
        metavar="NAME",
        required=True,
        help="Name of the expired peer registration to retire.",
    )
    retire_action = retire.add_mutually_exclusive_group(required=True)
    retire_action.add_argument("--plan", action="store_true", help="Inspect ownership and preview retirement.")
    retire_action.add_argument("--apply", metavar="PLAN_ID", help="Confirm a previewed retirement.")
    _add_output_format(retire)
    bind_command(
        retire,
        handler="project_machine_retire",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.PROJECT_OPERATION,
    )
    rebind = admin_sub.add_parser(
        "rebind",
        help="Recover a retired Project registration on its original MachineRuntime.",
        description=(
            "Preview a retired local Project binding on the affected machine. Use the preview's operation ID and "
            "expected binding token to authorize a disabled replacement. Resume with the operation ID. When the "
            "offline precheck passes, separately confirm the exact replacement generation to enable scheduling."
        ),
    )
    rebind.add_argument("selector", help="Registered Project ID or path.")
    rebind.add_argument("--machine-runtime-root", metavar="ROOT", default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    rebind.add_argument("--operation-id", metavar="ID", help="Resume or act on this recovery operation.")
    rebind.add_argument("--expected", metavar="TOKEN", help="Expected binding token from the preview.")
    recovery_action = rebind.add_mutually_exclusive_group()
    recovery_action.add_argument(
        "--authorize-rebind", action="store_true", help="Authorize rebind using --operation-id and --expected."
    )
    recovery_action.add_argument(
        "--confirm-generation", metavar="GENERATION", help="Enable this prechecked generation using --operation-id."
    )
    _add_output_format(rebind)
    bind_command(
        rebind,
        handler="project_recover",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.PROJECT_OPERATION,
    )
    binding = admin_sub.add_parser(
        "binding",
        help="Inspect local registry, local inventory, and shared registration convergence.",
    )
    binding.add_argument(
        "selector",
        nargs="?",
        default=None,
        help="Optional Project ID or path (defaults to --project or discovered Project).",
    )
    binding.add_argument(
        "-p",
        "--project",
        dest="project",
        default=argparse.SUPPRESS,
        help="Project directory or its .qexp control directory.",
    )
    _add_output_format(binding)
    bind_command(
        binding,
        handler="project_binding",
        context=ContextKind.MACHINE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.PROJECT_BINDING,
    )
    for name in ("check", "repair"):
        action_help = (
            "Repair bounded Project shared storage metadata."
            if name == "repair"
            else "Audit Project shared storage metadata or diagnose MachineRuntime identity."
        )
        action = admin_sub.add_parser(name, help=action_help)
        if name == "check":
            action.add_argument(
                "--identity",
                action="store_true",
                help="Diagnose MachineRuntime identity without writing files or selecting a Project.",
            )
        else:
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
                {OutputKind.DOCTOR_VERIFY, OutputKind.MACHINE_IDENTITY_DIAGNOSIS}
                if name == "check"
                else OutputKind.DOCTOR_REPAIR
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
    clean.add_argument(
        "--older-than",
        type=_duration_seconds,
        default="30d",
        help="Retention age (default 30d, bare numbers are seconds).",
    )
    clean.add_argument("--limit", type=int, default=100, help="Maximum terminal Tasks to process in this run.")
    clean.add_argument(
        "--max-work-items",
        type=int,
        default=64,
        help="Maximum bounded cleanup work items per invocation.",
    )
    clean.add_argument(
        "--waive-unregistered-machine",
        action="append",
        default=[],
        dest="waive_unregistered_machines",
        metavar="MACHINE",
        help="Waive cleanup acknowledgement for a legacy offline machine with no registration or active work (repeatable).",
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
    operation = admin_sub.add_parser(
        "operation",
        help="Inspect a Group, worker, or cleanup operation reference.",
    )
    operation.add_argument("reference", help="Opaque asynchronous operation reference.")
    _add_output_format(operation)
    bind_command(
        operation,
        handler="admin_operation_show",
        context=ContextKind.PROJECT_READ,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.OPERATION,
    )
    ready = admin_sub.add_parser(
        "ready",
        help="Inspect Ready index state, projections, and bounded route cursors.",
    )
    ready.add_argument(
        "--limit",
        type=_positive_int,
        default=50,
        help="Maximum route cursor files to inspect (1..200, default: 50).",
    )
    _add_output_format(ready)
    bind_command(
        ready,
        handler="admin_ready_inspect",
        context=ContextKind.PROJECT_READ,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.READY_INSPECT,
    )
    log_read = admin_sub.add_parser("log", help="Read a bounded byte range from a Task Attempt log.")
    log_read.add_argument("task_id", metavar="TASK", help="Task identifier.")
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
    attempts = admin_sub.add_parser("attempts", help="List bounded Attempt records or show one Attempt.")
    attempts.add_argument("task_id", metavar="TASK", help="Task identifier to inspect.")
    attempts.add_argument(
        "attempt_number",
        metavar="N",
        nargs="?",
        type=_positive_int,
        default=None,
        help="Optional positive integer Attempt number for direct O(1) detail lookup.",
    )
    attempts.add_argument(
        "--limit",
        type=_positive_int,
        default=None,
        help="Maximum Attempts per page when listing (1..100, default: 20).",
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
        output_kinds={OutputKind.TASK_ATTEMPTS, OutputKind.TASK_ATTEMPT_SHOW},
    )
    admin_migrate = admin_sub.add_parser(
        "migrate",
        help="Run or dry-run the 1.3.35-to-1.4.0 offline Project migration.",
        description=(
            "Inspect or apply the single-Project offline 1.3.35-to-1.4.0 format cutover. "
            "Accepts schema-6 and interrupted migration-fenced Projects directly without format-7 admission."
        ),
    )
    admin_migrate.add_argument("path", metavar="PATH", help="Target Project directory or its .qexp control directory.")
    admin_migrate.add_argument("--dry-run", action="store_true", help="Inspect readiness and blockers without writing.")
    admin_migrate.add_argument(
        "--exclusive-storage",
        action="store_true",
        help="Attest that storage permits only this migrator to write the Project until completion.",
    )
    admin_migrate.add_argument(
        "--machines-drained",
        action="store_true",
        help="Attest that every bound machine is disabled/unregistered and drained for this Project.",
    )
    _add_output_format(admin_migrate)
    bind_command(
        admin_migrate,
        handler="admin_migrate",
        context=ContextKind.NONE,
        modes=OutputMode.FINITE,
        output_kinds=OutputKind.OFFLINE_MIGRATION,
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
            action.add_argument(
                "--enable-task-env-writers",
                action="store_true",
                help="Enable task_env_v1 per-Task environment support after bound machines are upgraded.",
            )
            action.add_argument(
                "--enable-ranked-queue",
                action="store_true",
                help="Activate ranked-queue-v1 scheduling on the selected Project after verifying all active peers.",
            )
            action.add_argument(
                "--allow-offer-after",
                action="store_true",
                help="Allow activating ranked-queue-v1 even when live Tasks carry legacy offer_after > 0.",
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
