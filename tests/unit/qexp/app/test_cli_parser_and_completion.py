"""Pure unit tests for qexp_v2 app.cli.{spec,parser,completion} (zero subprocess)."""

from __future__ import annotations

import ast
import io
import shlex
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest

from qqtools.plugins.qexp.app.cli.completion import complete_tokens, render_completion_script
from qqtools.plugins.qexp.app.cli.parser import (
    QexpArgumentParser,
    build_fast_parser,
    build_parser,
    parse_error_mode,
    preprocess_argv,
)
from qqtools.plugins.qexp.app.cli.spec import (
    CORE_COMMAND_FAMILIES,
    CommandAudience,
    ContextKind,
    OutputMode,
    get_command_spec,
    iter_leaf_parsers,
)
from qqtools.plugins.qexp.storage.mount_qual import MIN_PRODUCTION_ROUNDS

_CLI_DIR = Path(__file__).resolve().parents[4] / "src" / "qqtools" / "plugins" / "qexp" / "app" / "cli"
_OWNED_CLI_FILES = ("spec.py", "parser.py", "completion.py")

# Exact 99-leaf table frozen in wave3-rm09-mapping.md §5.2:
# (path_tokens, context, modes, handler, output_kinds, audience)
_EXPECTED_99_LEAVES: tuple[
    tuple[tuple[str, ...], ContextKind, frozenset[OutputMode], str, frozenset[str], CommandAudience],
    ...,
] = (
    # Management: project (11)
    (
        ("project", "init"),
        ContextKind.SETUP,
        frozenset({OutputMode.FINITE}),
        "project_init",
        frozenset({"project-operation"}),
        CommandAudience.NORMAL,
    ),
    (
        ("project", "register"),
        ContextKind.MACHINE,
        frozenset({OutputMode.FINITE}),
        "project_register",
        frozenset({"project-register"}),
        CommandAudience.NORMAL,
    ),
    (
        ("project", "list"),
        ContextKind.MACHINE,
        frozenset({OutputMode.FINITE}),
        "project_list",
        frozenset({"project-list"}),
        CommandAudience.NORMAL,
    ),
    (
        ("project", "drain"),
        ContextKind.MACHINE,
        frozenset({OutputMode.FINITE}),
        "project_drain",
        frozenset({"project-operation"}),
        CommandAudience.NORMAL,
    ),
    (
        ("project", "enable"),
        ContextKind.MACHINE,
        frozenset({OutputMode.FINITE}),
        "project_enable",
        frozenset({"project-operation"}),
        CommandAudience.NORMAL,
    ),
    (
        ("project", "disable"),
        ContextKind.MACHINE,
        frozenset({OutputMode.FINITE}),
        "project_disable",
        frozenset({"project-operation"}),
        CommandAudience.NORMAL,
    ),
    (
        ("project", "remove"),
        ContextKind.MACHINE,
        frozenset({OutputMode.FINITE}),
        "project_remove",
        frozenset({"project-operation"}),
        CommandAudience.NORMAL,
    ),
    (
        ("project", "status"),
        ContextKind.PROJECT_READ,
        frozenset({OutputMode.FINITE}),
        "status",
        frozenset({"status"}),
        CommandAudience.NORMAL,
    ),
    (
        ("project", "config", "show"),
        ContextKind.PROJECT_READ,
        frozenset({OutputMode.FINITE}),
        "config_show",
        frozenset({"config"}),
        CommandAudience.NORMAL,
    ),
    (
        ("project", "config", "set"),
        ContextKind.PROJECT_WRITE,
        frozenset({OutputMode.FINITE}),
        "config_set",
        frozenset({"config"}),
        CommandAudience.NORMAL,
    ),
    (
        ("project", "config", "reset"),
        ContextKind.PROJECT_WRITE,
        frozenset({OutputMode.FINITE}),
        "config_reset",
        frozenset({"config"}),
        CommandAudience.NORMAL,
    ),
    # Everyday (27)
    (
        ("up",),
        ContextKind.SETUP,
        frozenset({OutputMode.FINITE}),
        "porcelain_up",
        frozenset({"project-up"}),
        CommandAudience.NORMAL,
    ),
    (
        ("down",),
        ContextKind.SETUP,
        frozenset({OutputMode.FINITE}),
        "porcelain_down",
        frozenset({"project-down"}),
        CommandAudience.NORMAL,
    ),
    (
        ("status",),
        ContextKind.MACHINE,
        frozenset({OutputMode.FINITE}),
        "porcelain_status",
        frozenset({"machine-status"}),
        CommandAudience.NORMAL,
    ),
    (
        ("doctor",),
        ContextKind.SETUP,
        frozenset({OutputMode.FINITE}),
        "porcelain_doctor",
        frozenset({"machine-doctor", "project-doctor"}),
        CommandAudience.NORMAL,
    ),
    (
        ("ps",),
        ContextKind.PROJECT_READ,
        frozenset({OutputMode.CONTINUOUS, OutputMode.FINITE}),
        "porcelain_ps",
        frozenset({"summary"}),
        CommandAudience.NORMAL,
    ),
    (
        ("queue",),
        ContextKind.PROJECT_READ,
        frozenset({OutputMode.CONTINUOUS, OutputMode.FINITE}),
        "porcelain_queue",
        frozenset({"queue"}),
        CommandAudience.NORMAL,
    ),
    (
        ("history",),
        ContextKind.PROJECT_READ,
        frozenset({OutputMode.FINITE}),
        "porcelain_history",
        frozenset({"history"}),
        CommandAudience.NORMAL,
    ),
    (
        ("run",),
        ContextKind.PROJECT_WRITE,
        frozenset({OutputMode.FINITE, OutputMode.RAW}),
        "porcelain_run",
        frozenset({"submission"}),
        CommandAudience.NORMAL,
    ),
    (
        ("clone",),
        ContextKind.PROJECT_WRITE,
        frozenset({OutputMode.FINITE, OutputMode.RAW}),
        "porcelain_clone",
        frozenset({"submission"}),
        CommandAudience.NORMAL,
    ),
    (
        ("logs",),
        ContextKind.PROJECT_READ,
        frozenset({OutputMode.CONTINUOUS, OutputMode.RAW}),
        "porcelain_logs",
        frozenset(),
        CommandAudience.NORMAL,
    ),
    (
        ("show",),
        ContextKind.PROJECT_READ,
        frozenset({OutputMode.CONTINUOUS, OutputMode.FINITE}),
        "porcelain_show",
        frozenset({"task-show", "task-watch"}),
        CommandAudience.NORMAL,
    ),
    (
        ("why",),
        ContextKind.PROJECT_READ,
        frozenset({OutputMode.FINITE}),
        "porcelain_why",
        frozenset({"task-why"}),
        CommandAudience.NORMAL,
    ),
    (
        ("cancel",),
        ContextKind.PROJECT_WRITE,
        frozenset({OutputMode.FINITE}),
        "porcelain_cancel",
        frozenset({"batch-mutation"}),
        CommandAudience.NORMAL,
    ),
    (
        ("retry",),
        ContextKind.PROJECT_WRITE,
        frozenset({OutputMode.FINITE, OutputMode.RAW}),
        "porcelain_retry",
        frozenset({"batch-mutation"}),
        CommandAudience.NORMAL,
    ),
    (
        ("wait",),
        ContextKind.PROJECT_READ,
        frozenset({OutputMode.FINITE}),
        "porcelain_wait",
        frozenset({"multi-wait", "task-wait"}),
        CommandAudience.NORMAL,
    ),
    (
        ("gpus",),
        ContextKind.MACHINE,
        frozenset({OutputMode.FINITE}),
        "porcelain_gpus",
        frozenset({"gpu-policy"}),
        CommandAudience.NORMAL,
    ),
    (
        ("cpus",),
        ContextKind.MACHINE,
        frozenset({OutputMode.FINITE}),
        "porcelain_cpus",
        frozenset({"cpu-lane"}),
        CommandAudience.NORMAL,
    ),
    (
        ("notify", "setup"),
        ContextKind.SECTION,
        frozenset({OutputMode.FINITE}),
        "porcelain_notify_setup",
        frozenset({"config"}),
        CommandAudience.NORMAL,
    ),
    (
        ("notify", "show"),
        ContextKind.SECTION,
        frozenset({OutputMode.FINITE}),
        "porcelain_notify_show",
        frozenset({"config"}),
        CommandAudience.NORMAL,
    ),
    (
        ("notify", "set"),
        ContextKind.SECTION,
        frozenset({OutputMode.FINITE}),
        "porcelain_notify_set",
        frozenset({"config"}),
        CommandAudience.NORMAL,
    ),
    (
        ("notify", "reset"),
        ContextKind.SECTION,
        frozenset({OutputMode.FINITE}),
        "porcelain_notify_reset",
        frozenset({"config"}),
        CommandAudience.NORMAL,
    ),
    (
        ("notify", "test"),
        ContextKind.SECTION,
        frozenset({OutputMode.FINITE}),
        "porcelain_notify_test",
        frozenset({"config"}),
        CommandAudience.NORMAL,
    ),
    (
        ("notify", "enable"),
        ContextKind.SECTION,
        frozenset({OutputMode.FINITE}),
        "porcelain_notify_enable",
        frozenset({"config"}),
        CommandAudience.NORMAL,
    ),
    (
        ("notify", "disable"),
        ContextKind.SECTION,
        frozenset({OutputMode.FINITE}),
        "porcelain_notify_disable",
        frozenset({"config"}),
        CommandAudience.NORMAL,
    ),
    (
        ("use",),
        ContextKind.NONE,
        frozenset({OutputMode.FINITE, OutputMode.RAW}),
        "use",
        frozenset({"context"}),
        CommandAudience.NORMAL,
    ),
    (("completion",), ContextKind.NONE, frozenset({OutputMode.RAW}), "completion", frozenset(), CommandAudience.NORMAL),
    (("__complete",), ContextKind.NONE, frozenset({OutputMode.RAW}), "__complete", frozenset(), CommandAudience.DEBUG),
    # Management: task (11)
    (
        ("task", "move"),
        ContextKind.PROJECT_WRITE,
        frozenset({OutputMode.FINITE}),
        "task_move",
        frozenset({"task-queue-control"}),
        CommandAudience.NORMAL,
    ),
    (
        ("task", "pause"),
        ContextKind.PROJECT_WRITE,
        frozenset({OutputMode.FINITE}),
        "task_pause",
        frozenset({"task-queue-control"}),
        CommandAudience.NORMAL,
    ),
    (
        ("task", "resume"),
        ContextKind.PROJECT_WRITE,
        frozenset({OutputMode.FINITE}),
        "task_resume",
        frozenset({"task-queue-control"}),
        CommandAudience.NORMAL,
    ),
    (
        ("task", "expedite"),
        ContextKind.PROJECT_WRITE,
        frozenset({OutputMode.FINITE}),
        "task_expedite",
        frozenset({"task-queue-control"}),
        CommandAudience.NORMAL,
    ),
    (
        ("task", "placement", "set"),
        ContextKind.PROJECT_WRITE,
        frozenset({OutputMode.FINITE}),
        "task_placement_set",
        frozenset({"task-queue-control"}),
        CommandAudience.NORMAL,
    ),
    (
        ("task", "gather"),
        ContextKind.PROJECT_WRITE,
        frozenset({OutputMode.FINITE}),
        "task_gather",
        frozenset({"task-queue-control"}),
        CommandAudience.NORMAL,
    ),
    (
        ("task", "ungather"),
        ContextKind.PROJECT_WRITE,
        frozenset({OutputMode.FINITE}),
        "task_ungather",
        frozenset({"task-queue-control"}),
        CommandAudience.NORMAL,
    ),
    (
        ("task", "list"),
        ContextKind.PROJECT_READ,
        frozenset({OutputMode.FINITE}),
        "task_list",
        frozenset({"task-list", "task-page"}),
        CommandAudience.NORMAL,
    ),
    (
        ("task", "dependencies", "show"),
        ContextKind.PROJECT_READ,
        frozenset({OutputMode.FINITE}),
        "task_dependencies_show",
        frozenset({"dependencies"}),
        CommandAudience.NORMAL,
    ),
    (
        ("task", "dependencies", "replace"),
        ContextKind.PROJECT_WRITE,
        frozenset({OutputMode.FINITE}),
        "task_dependencies_replace",
        frozenset({"dependencies"}),
        CommandAudience.NORMAL,
    ),
    (
        ("task", "dependencies", "add"),
        ContextKind.PROJECT_WRITE,
        frozenset({OutputMode.FINITE}),
        "task_dependencies_add",
        frozenset({"dependencies"}),
        CommandAudience.NORMAL,
    ),
    (
        ("task", "dependencies", "remove"),
        ContextKind.PROJECT_WRITE,
        frozenset({OutputMode.FINITE}),
        "task_dependencies_remove",
        frozenset({"dependencies"}),
        CommandAudience.NORMAL,
    ),
    # Management: group (14)
    (
        ("group", "create"),
        ContextKind.PROJECT_WRITE,
        frozenset({OutputMode.FINITE}),
        "group_create",
        frozenset({"group-state-change"}),
        CommandAudience.NORMAL,
    ),
    (
        ("group", "list"),
        ContextKind.PROJECT_READ,
        frozenset({OutputMode.FINITE}),
        "group_list",
        frozenset({"group-list"}),
        CommandAudience.NORMAL,
    ),
    (
        ("group", "show"),
        ContextKind.PROJECT_READ,
        frozenset({OutputMode.FINITE}),
        "group_show",
        frozenset({"group-progress-policy", "group-show"}),
        CommandAudience.NORMAL,
    ),
    (
        ("group", "set"),
        ContextKind.PROJECT_WRITE,
        frozenset({OutputMode.FINITE}),
        "group_set",
        frozenset({"group-progress-policy", "group-state-change"}),
        CommandAudience.NORMAL,
    ),
    (
        ("group", "pause"),
        ContextKind.PROJECT_WRITE,
        frozenset({OutputMode.FINITE}),
        "group_pause",
        frozenset({"group-state-change"}),
        CommandAudience.NORMAL,
    ),
    (
        ("group", "resume"),
        ContextKind.PROJECT_WRITE,
        frozenset({OutputMode.FINITE}),
        "group_resume",
        frozenset({"group-state-change"}),
        CommandAudience.NORMAL,
    ),
    (
        ("group", "cancel"),
        ContextKind.PROJECT_WRITE,
        frozenset({OutputMode.FINITE}),
        "group_cancel",
        frozenset({"group-cancel"}),
        CommandAudience.NORMAL,
    ),
    (
        ("group", "retry"),
        ContextKind.PROJECT_WRITE,
        frozenset({OutputMode.FINITE}),
        "group_retry",
        frozenset({"group-retry"}),
        CommandAudience.NORMAL,
    ),
    (
        ("group", "wake"),
        ContextKind.PROJECT_WRITE,
        frozenset({OutputMode.FINITE}),
        "group_wake",
        frozenset({"group-state-change"}),
        CommandAudience.NORMAL,
    ),
    (
        ("group", "worker", "list"),
        ContextKind.PROJECT_READ,
        frozenset({OutputMode.FINITE}),
        "group_worker_list",
        frozenset({"group-machines"}),
        CommandAudience.NORMAL,
    ),
    (
        ("group", "worker", "set"),
        ContextKind.PROJECT_WRITE,
        frozenset({OutputMode.FINITE}),
        "group_worker_set",
        frozenset({"group-worker-change"}),
        CommandAudience.NORMAL,
    ),
    (
        ("group", "worker", "drain"),
        ContextKind.PROJECT_WRITE,
        frozenset({OutputMode.FINITE}),
        "group_worker_drain",
        frozenset({"group-worker-change"}),
        CommandAudience.NORMAL,
    ),
    (
        ("group", "worker", "resume"),
        ContextKind.PROJECT_WRITE,
        frozenset({OutputMode.FINITE}),
        "group_worker_resume",
        frozenset({"group-worker-change"}),
        CommandAudience.NORMAL,
    ),
    (
        ("group", "worker", "remove"),
        ContextKind.PROJECT_WRITE,
        frozenset({OutputMode.FINITE}),
        "group_worker_remove",
        frozenset({"group-worker-change"}),
        CommandAudience.NORMAL,
    ),
    # Management: machine (2)
    (
        ("machine", "list"),
        ContextKind.PROJECT_READ,
        frozenset({OutputMode.FINITE}),
        "machine_list",
        frozenset({"machines"}),
        CommandAudience.NORMAL,
    ),
    (
        ("machine", "show"),
        ContextKind.PROJECT_READ,
        frozenset({OutputMode.FINITE}),
        "machine_show",
        frozenset({"machine-show"}),
        CommandAudience.NORMAL,
    ),
    # Management: agent (15)
    (
        ("agent", "init"),
        ContextKind.MACHINE,
        frozenset({OutputMode.FINITE}),
        "init",
        frozenset({"machine-init"}),
        CommandAudience.NORMAL,
    ),
    (
        ("agent", "start"),
        ContextKind.MACHINE,
        frozenset({OutputMode.FINITE}),
        "agent_start",
        frozenset({"agent-operation", "agent-readiness"}),
        CommandAudience.NORMAL,
    ),
    (
        ("agent", "run"),
        ContextKind.MACHINE,
        frozenset({OutputMode.CONTINUOUS}),
        "agent_run",
        frozenset(),
        CommandAudience.DEBUG,
    ),
    (
        ("agent", "restart"),
        ContextKind.MACHINE,
        frozenset({OutputMode.FINITE}),
        "agent_restart",
        frozenset({"agent-operation"}),
        CommandAudience.NORMAL,
    ),
    (
        ("agent", "status"),
        ContextKind.MACHINE,
        frozenset({OutputMode.FINITE}),
        "agent_status",
        frozenset({"agent-status"}),
        CommandAudience.NORMAL,
    ),
    (
        ("agent", "stop"),
        ContextKind.MACHINE,
        frozenset({OutputMode.FINITE}),
        "agent_stop",
        frozenset({"agent-operation"}),
        CommandAudience.NORMAL,
    ),
    (
        ("agent", "diagnostics", "active"),
        ContextKind.MACHINE,
        frozenset({OutputMode.FINITE}),
        "agent_diagnostics_active",
        frozenset({"scheduler-diagnostics"}),
        CommandAudience.NORMAL,
    ),
    (
        ("agent", "diagnostics", "history"),
        ContextKind.MACHINE,
        frozenset({OutputMode.FINITE}),
        "agent_diagnostics_history",
        frozenset({"scheduler-diagnostics"}),
        CommandAudience.NORMAL,
    ),
    (
        ("agent", "diagnostics", "repair"),
        ContextKind.MACHINE,
        frozenset({OutputMode.FINITE}),
        "agent_diagnostics_repair",
        frozenset({"scheduler-diagnostics"}),
        CommandAudience.NORMAL,
    ),
    (
        ("agent", "name"),
        ContextKind.MACHINE,
        frozenset({OutputMode.FINITE}),
        "agent_name",
        frozenset({"agent-config"}),
        CommandAudience.NORMAL,
    ),
    (
        ("agent", "reservations"),
        ContextKind.MACHINE,
        frozenset({OutputMode.FINITE}),
        "agent_reservations",
        frozenset({"agent-reservations"}),
        CommandAudience.NORMAL,
    ),
    (
        ("agent", "config", "show"),
        ContextKind.MACHINE,
        frozenset({OutputMode.FINITE}),
        "agent_config_show",
        frozenset({"config"}),
        CommandAudience.NORMAL,
    ),
    (
        ("agent", "config", "set"),
        ContextKind.MACHINE,
        frozenset({OutputMode.FINITE}),
        "agent_config_set",
        frozenset({"config"}),
        CommandAudience.NORMAL,
    ),
    (
        ("agent", "config", "idle-job", "show"),
        ContextKind.MACHINE,
        frozenset({OutputMode.FINITE}),
        "agent_config_idle_job_show",
        frozenset({"idle-job"}),
        CommandAudience.NORMAL,
    ),
    (
        ("agent", "config", "idle-job", "set"),
        ContextKind.MACHINE,
        frozenset({OutputMode.FINITE}),
        "agent_config_idle_job_set",
        frozenset({"idle-job"}),
        CommandAudience.NORMAL,
    ),
    # Admin (19)
    (
        ("admin", "unstick"),
        ContextKind.PROJECT_WRITE,
        frozenset({OutputMode.FINITE}),
        "task_recover_prelaunch",
        frozenset({"task-recover-prelaunch"}),
        CommandAudience.NORMAL,
    ),
    (
        ("admin", "retire"),
        ContextKind.MACHINE,
        frozenset({OutputMode.FINITE}),
        "project_machine_retire",
        frozenset({"project-operation"}),
        CommandAudience.NORMAL,
    ),
    (
        ("admin", "rebind"),
        ContextKind.MACHINE,
        frozenset({OutputMode.FINITE}),
        "project_recover",
        frozenset({"project-operation"}),
        CommandAudience.NORMAL,
    ),
    (
        ("admin", "binding"),
        ContextKind.MACHINE,
        frozenset({OutputMode.FINITE}),
        "project_binding",
        frozenset({"project-binding"}),
        CommandAudience.NORMAL,
    ),
    (
        ("admin", "check"),
        ContextKind.PROJECT_READ,
        frozenset({OutputMode.FINITE}),
        "admin_check",
        frozenset({"doctor-verify", "machine-identity-diagnosis"}),
        CommandAudience.NORMAL,
    ),
    (
        ("admin", "repair"),
        ContextKind.PROJECT_WRITE,
        frozenset({OutputMode.FINITE}),
        "admin_repair",
        frozenset({"doctor-repair"}),
        CommandAudience.NORMAL,
    ),
    (
        ("admin", "clean"),
        ContextKind.PROJECT_WRITE,
        frozenset({OutputMode.FINITE}),
        "admin_clean",
        frozenset({"clean"}),
        CommandAudience.NORMAL,
    ),
    (
        ("admin", "operation"),
        ContextKind.PROJECT_READ,
        frozenset({OutputMode.FINITE}),
        "admin_operation_show",
        frozenset({"operation"}),
        CommandAudience.NORMAL,
    ),
    (
        ("admin", "ready"),
        ContextKind.PROJECT_READ,
        frozenset({OutputMode.FINITE}),
        "admin_ready_inspect",
        frozenset({"ready-inspect"}),
        CommandAudience.NORMAL,
    ),
    (
        ("admin", "log"),
        ContextKind.PROJECT_READ,
        frozenset({OutputMode.FINITE}),
        "task_log_read",
        frozenset({"task-log-read"}),
        CommandAudience.NORMAL,
    ),
    (
        ("admin", "attempts"),
        ContextKind.PROJECT_READ,
        frozenset({OutputMode.FINITE}),
        "task_attempts",
        frozenset({"task-attempt-show", "task-attempts"}),
        CommandAudience.NORMAL,
    ),
    (
        ("admin", "upgrade", "status"),
        ContextKind.MACHINE,
        frozenset({OutputMode.FINITE}),
        "admin_upgrade_status",
        frozenset({"upgrade-advance", "upgrade-project", "upgrade-registry-status"}),
        CommandAudience.NORMAL,
    ),
    (
        ("admin", "upgrade", "advance"),
        ContextKind.MACHINE,
        frozenset({OutputMode.FINITE}),
        "admin_upgrade_advance",
        frozenset({"upgrade-advance", "upgrade-project", "upgrade-registry-status"}),
        CommandAudience.NORMAL,
    ),
    (
        ("admin", "upgrade", "pause"),
        ContextKind.REGISTERED_PROJECT,
        frozenset({OutputMode.FINITE}),
        "admin_upgrade_pause",
        frozenset({"upgrade-project"}),
        CommandAudience.NORMAL,
    ),
    (
        ("admin", "upgrade", "plan"),
        ContextKind.REGISTERED_PROJECT,
        frozenset({OutputMode.FINITE}),
        "admin_upgrade_plan",
        frozenset({"upgrade-repair"}),
        CommandAudience.NORMAL,
    ),
    (
        ("admin", "upgrade", "apply"),
        ContextKind.REGISTERED_PROJECT,
        frozenset({OutputMode.FINITE}),
        "admin_upgrade_apply",
        frozenset({"upgrade-repair"}),
        CommandAudience.NORMAL,
    ),
    (
        ("admin", "upgrade", "validate"),
        ContextKind.REGISTERED_PROJECT,
        frozenset({OutputMode.FINITE}),
        "admin_upgrade_validate",
        frozenset({"upgrade-repair"}),
        CommandAudience.NORMAL,
    ),
    (
        ("admin", "upgrade", "resume"),
        ContextKind.REGISTERED_PROJECT,
        frozenset({OutputMode.FINITE}),
        "admin_upgrade_resume",
        frozenset({"upgrade-project"}),
        CommandAudience.NORMAL,
    ),
    (
        ("admin", "qualify-mount"),
        ContextKind.PROJECT_WRITE,
        frozenset({OutputMode.FINITE}),
        "admin_qualify_mount",
        frozenset({"mount-qualification"}),
        CommandAudience.NORMAL,
    ),
)

# Exact 61 OutputKind wire strings frozen in wave3-rm09-mapping.md §5.3.
_EXPECTED_61_OUTPUT_KINDS: frozenset[str] = frozenset(
    {
        "task-list",
        "task-page",
        "task-show",
        "task-watch",
        "task-recover-prelaunch",
        "dependencies",
        "task-queue-control",
        "group-list",
        "group-show",
        "group-state-change",
        "group-retry",
        "group-cancel",
        "group-worker-change",
        "group-machines",
        "group-progress-policy",
        "machines",
        "agent-operation",
        "agent-status",
        "agent-config",
        "agent-readiness",
        "idle-job",
        "scheduler-diagnostics",
        "machine-init",
        "project-operation",
        "project-register",
        "project-list",
        "cpu-lane",
        "gpu-policy",
        "upgrade-registry-status",
        "upgrade-advance",
        "upgrade-project",
        "upgrade-repair",
        "submission",
        "context",
        "doctor-verify",
        "doctor-repair",
        "machine-identity-diagnosis",
        "clean",
        "config",
        "task-wait",
        "status",
        "machine-show",
        "operation",
        "task-attempts",
        "task-attempt-show",
        "task-log-read",
        "agent-reservations",
        "ready-inspect",
        "project-binding",
        "project-up",
        "project-down",
        "machine-status",
        "machine-doctor",
        "project-doctor",
        "summary",
        "history",
        "task-why",
        "batch-mutation",
        "multi-wait",
        "queue",
        "mount-qualification",
    }
)


def test_exact_99_leaves_and_specs() -> None:
    parser = build_parser()
    leaves = iter_leaf_parsers(parser)
    assert len(_EXPECTED_99_LEAVES) == 100
    expected_paths = {row[0] for row in _EXPECTED_99_LEAVES}
    assert set(leaves) == expected_paths, (
        f"missing={sorted(expected_paths - set(leaves))} extra={sorted(set(leaves) - expected_paths)}"
    )

    for path, context, modes, handler, output_kinds, audience in _EXPECTED_99_LEAVES:
        spec = get_command_spec(leaves[path])
        assert spec is not None, f"missing CommandSpec on {' '.join(path)}"
        assert spec.handler == handler, f"handler mismatch on {' '.join(path)}"
        assert spec.context is context, f"context mismatch on {' '.join(path)}"
        assert spec.modes == modes, f"modes mismatch on {' '.join(path)}"
        assert spec.output_kinds == output_kinds, f"output_kinds mismatch on {' '.join(path)}"
        assert spec.audience is audience, f"audience mismatch on {' '.join(path)}"


def test_output_kinds_cover_all_61_wire_strings() -> None:
    leaves = iter_leaf_parsers(build_parser())
    actual_kinds: set[str] = set()
    for leaf in leaves.values():
        spec = get_command_spec(leaf)
        assert spec is not None
        actual_kinds.update(spec.output_kinds)
    assert len(_EXPECTED_61_OUTPUT_KINDS) == 61
    assert actual_kinds == _EXPECTED_61_OUTPUT_KINDS


def test_debug_registered_project_and_core_families() -> None:
    leaves = iter_leaf_parsers(build_parser())
    debug_leaves = {
        path
        for path, leaf in leaves.items()
        if (spec := get_command_spec(leaf)) and spec.audience is CommandAudience.DEBUG
    }
    assert debug_leaves == {("__complete",), ("agent", "run")}

    registered_project_leaves = {
        path
        for path, leaf in leaves.items()
        if (spec := get_command_spec(leaf)) and spec.context is ContextKind.REGISTERED_PROJECT
    }
    assert registered_project_leaves == {
        ("admin", "upgrade", "pause"),
        ("admin", "upgrade", "plan"),
        ("admin", "upgrade", "apply"),
        ("admin", "upgrade", "validate"),
        ("admin", "upgrade", "resume"),
    }

    assert CORE_COMMAND_FAMILIES == {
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
        "task_observation": (
            "ps",
            "queue",
            "show",
            "why",
            "history",
            "logs",
        ),
        "task_mutation": (
            "run",
            "clone",
            "cancel",
            "retry",
            "wait",
        ),
    }
    for family, commands in CORE_COMMAND_FAMILIES.items():
        for cmd in commands:
            assert tuple(cmd.split(" ")) in leaves, f"{family} references missing leaf {cmd!r}"


def test_zero_subcommand_aliases() -> None:
    source = (_CLI_DIR / "parser.py").read_text(encoding="utf-8")
    tree = ast.parse(source, filename="parser.py")
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                assert kw.arg != "aliases", f"subcommand alias forbidden at line {node.lineno}"


def test_preprocess_argv_rules() -> None:
    assert preprocess_argv(["help", "options"]) == ["--help-all"]
    assert preprocess_argv(["ps", "--json"]) == ["ps", "--format", "json"]
    with pytest.raises(ValueError, match="conflicting values for --format"):
        preprocess_argv(["ps", "--json", "--format", "human"])
    with pytest.raises(ValueError, match="conflicting values for --format"):
        preprocess_argv(["ps", "--format=human", "--json"])

    assert preprocess_argv(["run", "--gpus", "2", "python", "train.py", "--json"]) == [
        "run",
        "--gpus",
        "2",
        "--",
        "python",
        "train.py",
        "--json",
    ]
    assert preprocess_argv(["clone", "@last", "--json", "--", "python", "eval.py"]) == [
        "clone",
        "@last",
        "--format",
        "json",
        "--",
        "python",
        "eval.py",
    ]


def test_parser_behaviors_prefix_blocking_and_machine_wide_project_rejection() -> None:
    parser = build_parser()
    assert isinstance(parser, QexpArgumentParser)

    assert parser.parse_args(["queue", "--watch", "--timeout", "10s"]).timeout == 10
    for invalid in ("0", "-1", "inf", "nan"):
        with pytest.raises(SystemExit):
            parser.parse_args(["queue", "--timeout", invalid])

    parsed_run = parser.parse_args(["run", "--gpus", "1", "-n", "exp1", "python", "train.py", "--json"])
    assert parsed_run.gpus == 1
    assert parsed_run.name == "exp1"
    assert parsed_run.format == "human"
    assert parsed_run.explicit_format is False
    assert parsed_run.argv == ["--", "python", "train.py", "--json"]

    parsed_clone = parser.parse_args(["clone", "@last", "--json", "--", "python", "eval.py"])
    assert parsed_clone.target == "@last"
    assert parsed_clone.format == "json"
    assert parsed_clone.explicit_format is True
    assert parsed_clone.argv == ["--", "python", "eval.py"]

    with pytest.raises(SystemExit):
        parser.parse_args(["clone", "@last", "--"])

    # Blocked abbreviated prefix matching for --machine and --project.
    with pytest.raises(SystemExit):
        parser.parse_args(["agent", "init", "--mach", "g1"])
    with pytest.raises(SystemExit):
        parser.parse_args(["ps", "--proj", "/tmp/p"])

    # Exact matches continue to work.
    assert parser.parse_args(["agent", "init", "--machine", "g1"]).init_machine == "g1"
    assert parser.parse_args(["ps", "--project", "/tmp/p"]).project == "/tmp/p"
    assert parser.parse_args(["agent", "diagnostics", "active", "--project-id", "proj1"]).project_id == "proj1"

    # Machine-wide commands reject -p/--project both directly and via root option.
    for argv in (
        ["gpus", "-p", "/tmp/p"],
        ["-p", "/tmp/p", "gpus"],
        ["cpus", "--project", "/tmp/p"],
        ["-p", "/tmp/p", "cpus"],
        ["agent", "status", "-p", "/tmp/p"],
        ["-p", "/tmp/p", "agent", "status"],
    ):
        with redirect_stderr(io.StringIO()), pytest.raises(SystemExit):
            parser.parse_args(argv)

    # admin upgrade status accepts -p/--project (A2 #21).
    for argv in (
        ["admin", "upgrade", "status", "-p", "/tmp/p"],
        ["-p", "/tmp/p", "admin", "upgrade", "status"],
    ):
        assert parser.parse_args(argv).project == "/tmp/p"

    # Non-finite leaves reject --format and --json.
    for argv in (
        ["logs", "@last", "--json"],
        ["agent", "run", "--format", "json"],
        ["completion", "bash", "--json"],
    ):
        with redirect_stderr(io.StringIO()), pytest.raises(SystemExit):
            parser.parse_args(argv)

    # parse_error_mode routes JSON parse errors cleanly.
    with parse_error_mode(["ps", "--json"]), pytest.raises(RuntimeError):
        parser.parse_args(["ps", "--json", "--unknown-flag"])

    # P1 #1: root-level --json/--format rejected on non-finite commands & --watch.
    for argv in (
        ["--json", "logs", "@last"],
        ["--format", "json", "logs", "@last"],
        ["--json", "agent", "run"],
        ["--json", "completion", "bash"],
        ["--json", "__complete", "--shell", "bash", "--", "qexp", "ps"],
        ["ps", "--watch", "--json"],
        ["queue", "--watch", "--format", "human"],
        ["show", "@last", "--watch", "--json"],
    ):
        with redirect_stderr(io.StringIO()), pytest.raises(SystemExit):
            parser.parse_args(argv)

    # P1 #2: __complete payload after -- stays opaque (no --json rewrite or conflict).
    raw_comp = ["__complete", "--shell", "bash", "--cword", "3", "--", "qexp", "ps", "--json", "--format", "human"]
    assert preprocess_argv(raw_comp) == raw_comp
    parsed_comp_opaque = parser.parse_args(raw_comp)
    assert parsed_comp_opaque.explicit_format is False
    assert parsed_comp_opaque.words == ["--", "qexp", "ps", "--json", "--format", "human"]

    # P2 #6: equivalent lexical .qexp project paths are accepted without Path.resolve().
    parsed_eq_proj = parser.parse_args(["-p", "/tmp/proj", "ps", "--project", "/tmp/proj/.qexp"])
    assert parsed_eq_proj.project == "/tmp/proj/.qexp"
    parsed_eq_proj_slash = parser.parse_args(["-p", "/tmp/proj/", "ps", "--project", "/tmp/proj/.qexp/"])
    assert parsed_eq_proj_slash.project == "/tmp/proj/.qexp/"

    # P2 #7: abbreviated --for/--form/--forma and --j/--js/--jso cannot bypass --json vs --format conflict checks.
    for argv in (
        ["ps", "--json", "--for", "human"],
        ["ps", "--json", "--form", "human"],
        ["ps", "--json", "--forma", "human"],
        ["ps", "--for=json"],
        ["ps", "--format", "human", "--j"],
        ["ps", "--format", "human", "--js"],
        ["ps", "--format", "human", "--jso"],
    ):
        with redirect_stderr(io.StringIO()), pytest.raises(SystemExit):
            parser.parse_args(argv)
    # Exact --force on admin qualify-mount continues to work.
    assert parser.parse_args(["admin", "qualify-mount", "-p", "/tmp/p", "--force"]).force is True


def test_help_contract_and_qualify_mount() -> None:
    parser = build_parser()
    root_help = parser.format_help()
    for heading in ("Everyday Commands", "Management Commands", "Admin & Recovery Commands"):
        assert heading in root_help
    for expert_opt in ("--expect-machine", "--runtime-root", "--machine-runtime-root"):
        assert expert_opt not in root_help

    stdout_buf = io.StringIO()
    with redirect_stdout(stdout_buf), pytest.raises(SystemExit) as exc:
        parser.parse_args(["help", "options"])
    assert exc.value.code == 0
    help_all = stdout_buf.getvalue()
    assert "Expert Global Options" in help_all
    for expert_opt in ("--expect-machine", "--runtime-root", "--machine-runtime-root"):
        assert expert_opt in help_all

    # Subcommand help must not leak top-level section headings or expert globals.
    ps_help = iter_leaf_parsers(parser)[("ps",)].format_help()
    for heading in ("Everyday Commands", "Management Commands", "Admin & Recovery Commands"):
        assert heading not in ps_help
    for expert_opt in ("--expect-machine", "--runtime-root", "--machine-runtime-root"):
        assert expert_opt not in ps_help

    # admin qualify-mount parsing.
    parsed = parser.parse_args(["admin", "qualify-mount", "--project", "/tmp/proj", "--reprobe", "--details", "--json"])
    assert parsed.project == "/tmp/proj"
    assert parsed.force is True
    assert parsed.details is True
    assert parsed.format == "json"
    spec = get_command_spec(parsed)
    assert spec is not None
    assert spec.handler == "admin_qualify_mount"
    assert spec.context is ContextKind.PROJECT_WRITE
    assert spec.output_kinds == frozenset({"mount-qualification"})

    parsed_force = parser.parse_args(["admin", "qualify-mount", "-p", "/tmp/proj", "--force"])
    assert parsed_force.force is True
    assert parsed_force.format == "human"
    assert parsed_force.rounds == MIN_PRODUCTION_ROUNDS == 32

    # P1 #3: every single one of the 99 leaves' generated Example line parses cleanly.
    for path, leaf in iter_leaf_parsers(parser).items():
        help_text = leaf.format_help()
        example_lines = [line.strip() for line in help_text.splitlines() if line.strip().startswith("Example: qexp ")]
        assert len(example_lines) == 1, f"{' '.join(path)} missing single Example line:\n{help_text}"
        tokens = shlex.split(example_lines[0].removeprefix("Example: qexp "))
        try:
            parser.parse_args(tokens)
        except SystemExit as exc:
            pytest.fail(f"{' '.join(path)} example {example_lines[0]!r} failed to parse (exit {exc.code})")


def test_fast_parser_and_completion() -> None:
    fast = build_fast_parser()
    assert set(iter_leaf_parsers(fast)) == {("use",), ("__complete",)}
    # P2 #8: fast parser help uses clean <command> metavar rather than contradictory {use}.
    fast_help = fast.format_help()
    assert "{use}" not in fast_help
    assert "<command>" in fast_help

    parsed_use = fast.parse_args(["use", "/tmp/proj", "--json"])
    assert parsed_use.use_path == "/tmp/proj"
    assert parsed_use.format == "json"

    parsed_comp = fast.parse_args(["__complete", "--shell", "zsh", "--cword", "1", "--", "qexp", "ag"])
    assert parsed_comp.shell == "zsh"
    assert parsed_comp.cword == 1
    assert parsed_comp.words == ["--", "qexp", "ag"]

    buf = io.StringIO()
    with redirect_stdout(buf), pytest.raises(SystemExit) as exc:
        fast.parse_args(["help", "options"])
    assert exc.value.code == 0
    assert "Expert Global Options" in buf.getvalue()

    with redirect_stderr(io.StringIO()), pytest.raises(SystemExit):
        fast.parse_args(["ps"])

    bash_script = render_completion_script("bash", prog="qexp2")
    assert "command qexp2 __complete --shell bash" in bash_script
    zsh_script = render_completion_script("zsh", prog="qexp2")
    assert "command qexp2 __complete --shell zsh" in zsh_script
    fish_script = render_completion_script("fish", prog="qexp2")
    assert "command qexp2 __complete --shell fish" in fish_script
    with pytest.raises(ValueError, match="Unsupported completion shell"):
        render_completion_script("tcsh")  # type: ignore[arg-type]

    full_parser = build_parser()
    top_candidates = complete_tokens(["qexp", ""], cword=1, parser=full_parser)
    assert "__complete" not in top_candidates
    assert "ps" in top_candidates
    assert "admin" in top_candidates

    # P2 #4: expert global options are hidden from top-level option completion.
    root_flags = complete_tokens(["qexp", "--"], cword=1, parser=full_parser)
    for expert_opt in ("--expect-machine", "--runtime-root", "--machine-runtime-root"):
        assert expert_opt not in root_flags

    agent_candidates = complete_tokens(["qexp", "agent", ""], cword=2, parser=full_parser)
    assert "run" not in agent_candidates
    assert "status" in agent_candidates
    assert "start" in agent_candidates

    assert complete_tokens(["qexp", "admin", "q"], cword=2, parser=full_parser) == ("qualify-mount",)
    assert complete_tokens(["qexp", "completion", ""], cword=2, parser=full_parser) == ("bash", "zsh", "fish")
    assert complete_tokens(["qexp", "ps", "--format", ""], cword=3, parser=full_parser) == ("human", "json")
    assert complete_tokens(["qexp", "ps", "--format=j"], cword=2, parser=full_parser) == ("--format=json",)

    # P2 #5: command-specific static selector handle completions.
    assert complete_tokens(["qexp", "show", "@"], cword=2, parser=full_parser) == ("@last",)
    assert complete_tokens(["qexp", "why", "@"], cword=2, parser=full_parser) == ("@last",)
    assert complete_tokens(["qexp", "logs", "@"], cword=2, parser=full_parser) == ("@last",)
    assert complete_tokens(["qexp", "cancel", "@"], cword=2, parser=full_parser) == (
        "@last",
        "@running",
        "@queued",
        "@blocked",
    )
    assert complete_tokens(["qexp", "retry", "@"], cword=2, parser=full_parser) == ("@last", "@failed")
    assert complete_tokens(["qexp", "wait", "@"], cword=2, parser=full_parser) == (
        "@last",
        "@running",
        "@queued",
        "@blocked",
    )
    assert complete_tokens(["qexp", "task", "move", "@"], cword=3, parser=full_parser) == ("@last", "@queued")
    assert complete_tokens(["qexp", "task", "pause", "@"], cword=3, parser=full_parser) == ("@last", "@queued")
    assert complete_tokens(["qexp", "run", "--depends-on", "@"], cword=3, parser=full_parser) == ("@last",)

    ps_flags = complete_tokens(["qexp", "ps", "-"], cword=2, parser=full_parser)
    assert "--watch" in ps_flags
    assert "--runtime-root" not in ps_flags
    assert "--expect-machine" not in ps_flags


def test_no_inherit_env_help_clarifies_submitter_capture() -> None:
    parser = build_parser()
    leaf_map = dict(iter_leaf_parsers(parser))
    for path in (("run",), ("clone",)):
        help_text = " ".join(leaf_map[path].format_help().lower().split())
        assert "--no-inherit-env" in help_text
        assert "submitter environment capture" in help_text
        assert "agent environment" in help_text


def test_pure_stdlib_and_no_forbidden_patterns() -> None:
    stdlib = frozenset(sys.stdlib_module_names)
    for filename in _OWNED_CLI_FILES:
        source = (_CLI_DIR / filename).read_text(encoding="utf-8")
        tree = ast.parse(source, filename=filename)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    assert top in stdlib, f"{filename}:{node.lineno}: non-stdlib import {alias.name}"
                    assert top not in {"json", "fcntl", "rich"}, f"{filename}:{node.lineno}: forbidden {top}"
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0:
                    mod = node.module or ""
                    top = mod.split(".", 1)[0]
                    assert top in stdlib, f"{filename}:{node.lineno}: non-stdlib import from {mod}"
                    assert top not in {"json", "fcntl", "rich"}, f"{filename}:{node.lineno}: forbidden {top}"
                else:
                    assert node.level == 1, f"{filename}:{node.lineno}: import escapes app/cli"
                    assert node.module in {"spec", "parser", "completion"}, (
                        f"{filename}:{node.lineno}: unexpected intra-cli import {node.module}"
                    )
            elif isinstance(node, ast.Attribute) and node.attr == "resolve":
                pytest.fail(f"{filename}:{node.lineno}: Path.resolve() is forbidden")

    # Test file itself must have zero subprocess imports.
    self_tree = ast.parse(Path(__file__).read_text(encoding="utf-8"), filename=__file__)
    for node in ast.walk(self_tree):
        if isinstance(node, ast.Import):
            assert all(alias.name.split(".", 1)[0] != "subprocess" for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            assert node.module.split(".", 1)[0] != "subprocess"
