"""Machine-first status and common guidance for local diagnostics."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from ..agent.context import MachineRuntime
from ..agent.intake import assess_machine, match_project
from .command_format import lifecycle_command
from .errors import CliUsageError
from .outcome import CommandOutcome
from .output import CliOutput, OutputKind


def machine_issue_command(
    runtime: MachineRuntime,
    code: str,
    guard: str | None,
    *,
    repair_available: bool = False,
    issue: dict | None = None,
    agent_state: str | None = None,
) -> str | None:
    if code == "uninitialized":
        return None
    if code == "identity_unavailable":
        return lifecycle_command(runtime, "admin", "check", "--identity", expect_machine=guard)
    if code == "unsupported_version" and isinstance(issue, dict) and issue.get("record") == "inventory":
        if issue.get("migration_eligible") is True:
            action = "start" if agent_state == "stopped" else "restart"
            return lifecycle_command(runtime, "agent", action, expect_machine=guard)
        if repair_available and issue.get("migration_status") == "repairable":
            return lifecycle_command(runtime, "doctor", "--fix", expect_machine=guard)
        return None
    if repair_available and code in {"recovery_blocked", "diagnostics_incomplete", "machine_fault"}:
        return lifecycle_command(runtime, "doctor", "--fix", expect_machine=guard)
    if code == "recovery_blocked":
        return lifecycle_command(runtime, "agent", "diagnostics", "repair", "--dry-run", expect_machine=guard)
    if code in {"diagnostics_incomplete", "machine_fault"}:
        return lifecycle_command(runtime, "agent", "diagnostics", "active", expect_machine=guard)
    if code == "gpu_unavailable":
        return lifecycle_command(runtime, "gpus", expect_machine=guard)
    return None


def _next_action_with_prompt(runtime: MachineRuntime, report: dict, guard: str | None) -> tuple[str | None, bool]:
    doctor = report["kind"] == "machine_doctor"
    project = report.get("project")
    if doctor and report.get("repair_available"):
        return lifecycle_command(runtime, "doctor", "--fix", expect_machine=guard), False
    if report["issues"]:
        first_issue = report["issues"][0]
        code = first_issue["code"]
        if code in {"uninitialized", "identity_unavailable"}:
            return machine_issue_command(runtime, code, guard), False
        if not doctor:
            if report["scope"] == "project":
                return lifecycle_command(runtime, "doctor", "-p", project["path"], expect_machine=guard), False
            return lifecycle_command(runtime, "doctor", expect_machine=guard), False
        return (
            machine_issue_command(
                runtime,
                code,
                guard,
                repair_available=bool(report.get("repair_available")),
                issue=first_issue,
                agent_state=report.get("agent"),
            ),
            False,
        )
    explicit = report["scope"] == "project"
    target = project if explicit else report
    if target["intake"] == "inactive" and not target["requires_action"]:
        if project and not project["enabled"]:
            return lifecycle_command(runtime, "project", "enable", project["path"], expect_machine=guard), True
        return None, False
    if report["agent"] == "stopped" and target["intake"] != "inactive":
        return lifecycle_command(runtime, "agent", "start", expect_machine=guard), False
    if target["intake"] == "starting":
        return None, False
    if (
        target["intake"] == "unknown"
        and target["recovery"] in {"waiting", "retrying"}
        and not target["requires_action"]
    ):
        if doctor and report.get("repair", {}).get("status") == "applied":
            return lifecycle_command(runtime, "status", expect_machine=guard), False
        return None, False
    if target["intake"] != "ready" or target["requires_action"]:
        failed = (
            project
            if explicit
            else next(
                (p for p in report["projects"] if p["enabled"] and (p["intake"] != "ready" or p["requires_action"])),
                None,
            )
            or next((p for p in report["projects"] if p["requires_action"]), None)
        )
        if failed:
            return lifecycle_command(runtime, "doctor", "-p", failed["path"], expect_machine=guard), False
        if doctor:
            return lifecycle_command(runtime, "agent", "status", "--details", expect_machine=guard), False
        return lifecycle_command(runtime, "doctor", expect_machine=guard), False
    if project and not project["enabled"]:
        return lifecycle_command(runtime, "project", "enable", project["path"], expect_machine=guard), True
    return None, False


def next_action(runtime: MachineRuntime, report: dict, guard: str | None) -> str | None:
    return _next_action_with_prompt(runtime, report, guard)[0]


def dispatch_status(args: argparse.Namespace) -> CommandOutcome:
    if args.runtime_root is not None:
        raise CliUsageError("Use --machine-runtime-root to select the local machine.")
    try:
        cwd = Path(os.getcwd())
    except OSError:
        cwd = None
    runtime = MachineRuntime(args.machine_runtime_root)
    report = assess_machine(runtime)
    project = match_project(report["projects"], args.project, cwd)
    explicit = args.project is not None
    if explicit and not project:
        if report["issues"]:
            cause = report["issues"][0]["message"]
        elif cwd is None and not Path(args.project).is_absolute():
            cause = "Current directory is unavailable; pass an absolute registered Project path."
        else:
            cause = "Use the registered path or inspect it with: " + lifecycle_command(
                runtime, "doctor", "-p", args.project, expect_machine=args.expect_machine
            )
        raise CliUsageError(f"Could not match {args.project!r} to a unique locally registered project. {cause}")
    target = project if explicit else report
    passed = target["intake"] == "ready" and not target["requires_action"]
    reason = target["reason"]
    if target["requires_action"]:
        if report["agent"] == "stopped" and target["intake"] == "blocked" and "agent is stopped" not in reason.lower():
            reason = f"{reason} — the agent is stopped"
        else:
            reason += " — action required"
    report.update(
        kind="status",
        scope="project" if explicit else "machine",
        project=project,
        check={"passed": passed, "reason": reason} if args.check else None,
    )
    action, enable_prompt = (
        (None, False) if (args.check and passed) else _next_action_with_prompt(runtime, report, args.expect_machine)
    )
    report["next_action"] = action
    presentation: dict[str, object] = {"details": args.details}
    if enable_prompt:
        presentation["next_action_label"] = "To accept tasks for this project"
    return CommandOutcome(int(args.check and not passed), CliOutput(OutputKind.MACHINE_STATUS, report, presentation))
