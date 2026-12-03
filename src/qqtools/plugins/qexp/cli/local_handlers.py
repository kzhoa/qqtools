"""Handlers for machine-local and explicit Project setup commands."""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import sys
from pathlib import Path
from typing import Any

from qqtools.version import __version__

from ..agent.config import agent_config_payload, set_agent_config
from ..agent.context import MachineRuntime, MachineRuntimeUninitializedError
from ..agent.diagnostic_recovery import repair_scheduler_diagnostics
from ..agent.identity import MachineRuntimeIdentityError
from ..agent.idle_job_config import load_idle_job_config, set_idle_job_config
from ..agent.lifecycle import (
    MachineAgentStartBlockedError,
    MachineAgentStartError,
    MachineAgentStopError,
    ensure_machine_agent_started,
    get_machine_agent_status,
    restart_machine_agent,
    stop_machine_agent,
)
from ..agent.project_admin import migrate_project, project_migration_state
from ..agent.project_takeover import TakeoverUsageError, preview_project_takeover
from ..agent.readiness import (
    allows_machine_only_start,
    capture_readiness_snapshot,
    evaluate_readiness,
    wait_for_readiness,
)
from ..agent.scheduler_diagnostics import SchedulerDiagnosticStore
from ..agent.setup import (
    SetupOperationalError,
    SetupUsageError,
    initialize_machine,
    initialize_project,
    list_projects,
    machine_init_facts,
    register_projects,
    remove_project,
    set_project_enablement,
)
from ..agent.takeover_intent import _TERMINAL_PHASES, read_takeover_issue
from ..agent.takeover_requests import (
    accept_project_takeover,
    read_project_takeover_operation,
    request_takeover_cancellation,
)
from ..commands import configuration as configuration_commands
from ..commands import context as context_commands
from ..commands import plumbing as plumbing_commands
from ..gpu_policy import parse_gpu_id_list, reset_gpu_policy, set_gpu_policy, show_gpu_policy
from ..layout import (
    clear_context,
    enable_idle_job_activation_writers,
    load_context,
    load_root_config,
    migrate_schema5_to_schema6,
    needs_cpu_lane_activation,
    save_context,
)
from ..runtime.attempt_logs import log_readiness
from ..runtime.resources.cpu_lane import get_cpu_lane_policy, set_cpu_lane_capacity
from ..runtime.store import read_json
from ..runtime.upgrade.framework import UpgradeCoordinator
from ..runtime.upgrade.machine import advance_registered_upgrades, inspect_registered_upgrades
from ..schema6_upgrade import (
    attest_schema6_upgrade,
    check_schema6_upgrade,
    resume_schema6_upgrade,
    schema6_upgrade_status,
    start_schema6_upgrade,
)
from .errors import CliOperationalError, CliUsageError
from .outcome import CommandOutcome
from .output import CliOutput, OutputKind
from .project_presentation import encode_display_text

LOCAL_HANDLERS = frozenset(
    {
        "init",
        "project_init",
        "project_register",
        "project_takeover",
        "project_recover",
        "project_list",
        "project_binding",
        "project_enable",
        "project_disable",
        "project_remove",
        "resolve",
        "use",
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
        "agent_config_gpus_show",
        "agent_config_gpus_set",
        "agent_config_gpus_reset",
        "agent_config_cpu_show",
        "agent_config_cpu_set",
        "agent_config_idle_job_show",
        "agent_config_idle_job_set",
        "agent_config_idle_job_disable",
        "config_show",
        "config_set",
        "config_reset",
        "admin_upgrade_status",
        "admin_upgrade_advance",
        "admin_upgrade_pause",
        "admin_upgrade_plan",
        "admin_upgrade_apply",
        "admin_upgrade_validate",
        "admin_upgrade_resume",
        "admin_migrate_schema",
        "admin_migrate_schema6_check",
        "admin_migrate_schema6_start",
        "admin_migrate_schema6_status",
        "admin_migrate_schema6_attest",
        "admin_migrate_schema6_resume",
        "admin_migrate_agent",
        "admin_migrate_log",
        "admin_repair",
    }
)


def _try_save_context(shared_root: str) -> None:
    try:
        save_context(shared_root)
    except OSError as exc:
        print(
            "qexp: initialized successfully, but failed to save CLI context "
            f"at {exc.filename or '~/.qqtools/qexp-context.json'}: {exc}",
            file=sys.stderr,
        )


def _upgrade_project_binding(runtime: MachineRuntime, identifier: str):
    """Resolve an explicit registered project for a repair or project-scoped retry."""
    candidate = str(identifier)
    canonical = context_commands.normalize_project_path(candidate)
    _revision, bindings = runtime.load_registry()
    matches = [
        binding
        for binding in bindings
        if binding.project_id == candidate or (canonical is not None and binding.shared_root == canonical)
    ]
    if len(matches) != 1:
        raise CliUsageError(f"machine registry must identify exactly one project for {identifier!r}.")
    return matches[0]


def _accessible_nested_upgrade(item: object) -> dict[str, object] | None:
    """Return an accessible project's upgrade status, including flat status entries."""
    if not isinstance(item, dict):
        return None
    status = item.get("upgrade", item)
    if not isinstance(status, dict):
        return None
    if item.get("state") == "inaccessible" or status.get("state") == "inaccessible":
        return None
    return status


def _is_transient_lock_contention(status: dict[str, object]) -> bool:
    """Return whether lock blockers describe healthy retryable contention only."""
    blockers = status.get("blockers")
    if not isinstance(blockers, (list, tuple)) or not blockers:
        return False
    if any(blocker not in {"schema_lock_busy", "upgrade_lock_busy"} for blocker in blockers):
        return False
    if status.get("state") not in {"waiting", "runnable"}:
        return False
    return not any(status.get(key) for key in ("admission_blocked", "migration_blocked", "validation_failed", "error"))


def _report_attempt_log_readiness(status: dict, root: Path) -> None:
    try:
        readiness = log_readiness(root)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        readiness = {"state": "unverified", "reason": str(exc)}
    for item in status.get("migrations", []):
        if item.get("name") == "standard-attempt-logs-v1" and item.get("blocker"):
            readiness = {**readiness, "reason": item["blocker"], **(item.get("detail") or {})}
    status["attempt_logs"] = readiness
    if readiness["state"] != "ready":
        status["pending"] = True


def _upgrade_payload(
    result: dict[str, object],
    action: str,
    *,
    project_root: str | Path | None = None,
) -> dict[str, object]:
    """Move upgrade operation facts into the canonical payload envelope."""
    payload = dict(result)
    payload["action"] = action
    blockers = payload.get("blockers")
    blocker_values = list(blockers) if isinstance(blockers, (list, tuple)) else []
    inaccessible = payload.get("inaccessible_projects")
    inaccessible_values = list(inaccessible) if isinstance(inaccessible, (list, tuple)) else []
    pending = bool(payload.get("pending")) or bool(payload.get("pending_project_ids"))
    aggregate_state = payload.get("aggregate_state")
    state = payload.get("state")
    nested_blocked = False
    nested_waiting = False
    nested_reason: str | None = None
    nested_waiting_reason: str | None = None
    projects = payload.get("projects")
    if isinstance(projects, (list, tuple)):
        for project in projects:
            status = _accessible_nested_upgrade(project)
            if status is None:
                continue
            child_blockers = status.get("blockers")
            lock_only = _is_transient_lock_contention(status)
            child_blocked = (
                status.get("state")
                in {"repair_required", "paused", "pause_pending", "blocked", "validation_failed", "inaccessible"}
                or bool(status.get("migration_blocked"))
                or bool(status.get("admission_blocked"))
                or bool(status.get("error"))
                or (bool(child_blockers) and not lock_only)
            )
            if not child_blocked:
                invocation = status.get("invocation")
                invocation_waiting = (
                    isinstance(invocation, dict)
                    and invocation.get("slice_committed") is not True
                    and invocation.get("contended_lock") in {"upgrade", "schema"}
                    and status.get("state") in {"waiting", "runnable"}
                    and not any(
                        status.get(key)
                        for key in ("admission_blocked", "migration_blocked", "validation_failed", "error")
                    )
                )
                if lock_only or invocation_waiting:
                    nested_waiting = True
                    if nested_waiting_reason is None and lock_only:
                        lock = next(
                            (item for item in child_blockers if item in {"upgrade_lock_busy", "schema_lock_busy"}),
                            None,
                        )
                        if lock is not None:
                            nested_waiting_reason = (
                                f"waiting for Project {'upgrade' if lock == 'upgrade_lock_busy' else 'schema'} lock"
                            )
                continue
            nested_blocked = True
            if nested_reason is None:
                if isinstance(child_blockers, (list, tuple)) and child_blockers:
                    nested_reason = str(child_blockers[0])
                elif child_blockers:
                    nested_reason = str(child_blockers)
                elif child_reason := status.get("reason") or status.get("error"):
                    nested_reason = str(child_reason)
                else:
                    nested_reason = "registered project upgrade is blocked"
    invocation = payload.get("invocation")
    invocation_waiting = (
        isinstance(invocation, dict)
        and invocation.get("slice_committed") is not True
        and invocation.get("contended_lock") in {"upgrade", "schema"}
        and state in {"waiting", "runnable"}
        and not any(
            payload.get(key) for key in ("admission_blocked", "migration_blocked", "validation_failed", "error")
        )
    )
    lock_only = _is_transient_lock_contention(payload)
    waiting = nested_waiting or invocation_waiting or lock_only
    if payload.get("error") or state == "validation_failed":
        outcome = "failed"
    elif aggregate_state == "inaccessible" or inaccessible_values:
        outcome = "blocked"
    elif (
        nested_blocked
        or state in {"repair_required", "paused", "pause_pending", "blocked", "inaccessible"}
        or payload.get("admission_blocked")
        or payload.get("migration_blocked")
    ):
        outcome = "blocked"
    elif pending or waiting:
        outcome = "waiting"
    else:
        outcome = "completed"
    payload.setdefault("outcome", outcome)

    reason = payload.get("reason")
    if not isinstance(reason, str) or not reason:
        if blocker_values:
            if lock_only:
                lock = next(
                    (item for item in blocker_values if item in {"upgrade_lock_busy", "schema_lock_busy"}), None
                )
                reason = (
                    f"waiting for Project {'upgrade' if lock == 'upgrade_lock_busy' else 'schema'} lock"
                    if lock is not None
                    else str(blocker_values[0])
                )
            else:
                reason = str(blocker_values[0])
        elif inaccessible_values:
            first = inaccessible_values[0]
            if isinstance(first, dict):
                reason = first.get("reason") or first.get("error") or "registered project is inaccessible"
            else:
                reason = "registered project is inaccessible"
        elif nested_reason is not None:
            reason = nested_reason
        elif nested_waiting_reason is not None:
            reason = nested_waiting_reason
        elif invocation_waiting and isinstance(invocation, dict):
            lock = invocation.get("contended_lock")
            reason = f"waiting for Project {lock} lock"
        elif isinstance(payload.get("pause"), dict) and payload["pause"].get("reason"):
            reason = str(payload["pause"]["reason"])
        elif isinstance(payload.get("repair"), dict) and payload["repair"].get("error"):
            reason = str(payload["repair"]["error"])
        elif pending:
            reason = "upgrade work remains pending"
        elif payload.get("error"):
            reason = str(payload["error"])
        elif outcome == "completed":
            reason = "no upgrade work remains" if action != "status" else "upgrade status inspected"
    payload.setdefault("reason", reason)

    follow_up: str | None = None
    if action == "validate" and outcome == "failed" and project_root is not None and payload.get("target"):
        follow_up = (
            f"qexp admin upgrade plan --project {shlex.quote(str(project_root))} "
            f"--target {shlex.quote(str(payload['target']))}"
        )
    elif pending or waiting or inaccessible_values or outcome in {"blocked", "failed"}:
        if project_root is None:
            follow_up = "qexp admin upgrade status"
        else:
            follow_up = f"qexp admin upgrade status --project {shlex.quote(str(project_root))}"
    payload.setdefault("next_action", follow_up)
    return payload


def _schema_migration_journal_path(cfg: object) -> Path:
    shared_root = getattr(cfg, "shared_root")
    return shared_root.parent / f".{shared_root.name}.schema6-migration.json"


def _schema_version(cfg: object) -> int | None:
    try:
        schema = read_json(getattr(cfg, "shared_root") / "schema" / "version.json")
    except (OSError, TypeError, ValueError, KeyError):
        return None
    value = schema.get("schema", {}).get("version") if isinstance(schema, dict) else None
    return value if type(value) is int else None


def _migration_agent_status(runtime: MachineRuntime) -> dict[str, Any]:
    try:
        return get_machine_agent_status(runtime)
    except (MachineRuntimeUninitializedError, OSError, RuntimeError, ValueError, KeyError, TypeError):
        return {
            "machine_runtime_root": str(runtime.root),
            "agent_state": "unavailable",
            "pid": None,
            "is_running": None,
            "ready": False,
            "projects": [],
        }


def _schema_migration_payload(
    cfg: object,
    *,
    source_schema: int | None,
    error: BaseException | None = None,
) -> dict[str, object]:
    """Describe the durable schema-5-to-6 cutover without inventing completion."""
    journal_path = _schema_migration_journal_path(cfg)
    migration: dict[str, object] = {}
    if journal_path.exists():
        try:
            value = read_json(journal_path)
            raw = value.get("migration") if isinstance(value, dict) else None
            if isinstance(raw, dict):
                migration = raw
        except (OSError, TypeError, ValueError):
            migration = {}
    current_schema = _schema_version(cfg)
    journal_phase = migration.get("phase")
    if error is not None and journal_phase not in {"staging", "ready_to_promote", "source_parked"}:
        phase = "blocked"
    elif current_schema == 6 and source_schema == 6:
        phase = "already_current"
    elif isinstance(journal_phase, str) and journal_phase:
        phase = journal_phase
    elif current_schema == 6:
        phase = "already_current"
    elif error is not None:
        phase = "blocked"
    else:
        phase = "staging"
    if type(source_schema) is not int:
        source_schema = migration.get("from_schema") if type(migration.get("from_schema")) is int else current_schema
    target_schema = migration.get("to_schema") if type(migration.get("to_schema")) is int else 6

    blockers_value = migration.get("blockers")
    blockers = list(blockers_value) if isinstance(blockers_value, list) else []
    if error is not None and not blockers:
        message = str(error)
        if "blockers:" in message:
            blockers = [item.strip() for item in message.split("blockers:", 1)[1].split(",") if item.strip()]
        elif message:
            blockers = [message]
    destructive_reached = phase in {"source_parked", "committed"} or (
        error is not None and journal_phase == "committed"
    )
    if phase in {"committed", "already_current"}:
        outcome = "no_change" if phase == "already_current" else "completed"
    elif error is not None or phase in {"blocked", "source_parked"} or blockers:
        outcome = "blocked"
    else:
        outcome = "waiting"
    next_action = None
    if phase not in {"committed", "already_current"}:
        next_action = (
            f"qexp admin migrate schema --project {shlex.quote(str(getattr(cfg, 'project_root')))} --to-schema 6"
        )
    result: dict[str, object] = {
        "action": "migrate_schema",
        "outcome": outcome,
        "phase": phase,
        "project": str(getattr(cfg, "project_root")),
        "shared_root": str(getattr(cfg, "shared_root")),
        "source_schema": source_schema,
        "target_schema": target_schema,
        "from_schema": source_schema,
        "to_schema": target_schema,
        "blockers": blockers,
        "destructive_boundary": {
            "name": "schema_root_replacement",
            "reached": destructive_reached,
            "recoverable": not destructive_reached,
        },
        "destructive_boundary_reached": destructive_reached,
        "next_action": next_action,
        "journal_path": str(journal_path),
        "migration_journal_phase": journal_phase,
    }
    if error is not None:
        result["error"] = {"code": "schema_migration_blocked", "message": str(error)}
        result["reason"] = blockers[0] if blockers else str(error)
    elif phase == "already_current":
        result["reason"] = "schema is already current"
    elif phase == "committed":
        result["reason"] = "schema root replacement committed"
    return result


def _scoped_machine_command(runtime: MachineRuntime, *args: str) -> str:
    return shlex.join(("qexp", "--machine-runtime-root", str(runtime.root), *args))


def _machine_scope(runtime: MachineRuntime) -> str:
    return f"MachineRuntime root: {encode_display_text(str(runtime.root))}"


def _machine_operation_error(
    runtime: MachineRuntime, exc: BaseException, *, output_format: str, status_is_safe: bool = False
) -> CliOperationalError:
    message = str(exc)
    if isinstance(exc, MachineRuntimeUninitializedError):
        init = _scoped_machine_command(runtime, "init", "--machine", "NAME")
        if output_format == "json":
            return CliOperationalError(message, next_action=init)
        return CliOperationalError(
            f"qexp machine runtime is uninitialized.\n{_machine_scope(runtime)}\n"
            "Choose the intended machine name, then initialize this runtime.\n"
            f"  {init}"
        )
    if isinstance(exc, MachineRuntimeIdentityError):
        diagnosis = _scoped_machine_command(runtime, "admin", "repair", "identity", "--dry-run")
        if output_format == "json":
            return CliOperationalError(message, next_action=diagnosis)
        message = message.removesuffix(" Run 'qexp admin repair identity --dry-run' for a read-only diagnosis.")
        return CliOperationalError(
            f"{message}\n{_machine_scope(runtime)}\n"
            f"Inspect the identity and remaining local evidence without changes.\n  {diagnosis}"
        )

    config_missing = message == "qexp machine global config is missing; run 'qexp init --machine NAME'."
    if config_missing:
        message = "qexp machine global config is missing."
    lines = [message, _machine_scope(runtime)]
    if status_is_safe and not config_missing:
        lines.extend(
            (
                "Inspect the current agent and Project evidence.",
                f"  {_scoped_machine_command(runtime, 'agent', 'status')}",
            )
        )
    elif config_missing or isinstance(exc, OSError):
        lines.append("Check the selected runtime mount and access to its configuration.")
    return CliOperationalError("\n".join(lines))


def _start_readiness_output(result: dict[str, Any], snapshot: dict[str, Any]) -> CliOutput:
    project_paths = {}
    for item in snapshot.get("entries", ()):
        shared_root = Path(item["shared_root"])
        project_paths[item["project_id"]] = str(shared_root.parent if shared_root.name == ".qexp" else shared_root)
    return CliOutput(OutputKind.AGENT_READINESS, result, {"project_paths": project_paths})


def _expected_machine_metadata_error(exc: BaseException) -> bool:
    """Recognize config and record failures raised without a dedicated error type."""
    return (
        isinstance(exc, (OSError, MachineRuntimeIdentityError, json.JSONDecodeError, UnicodeError))
        or str(exc).startswith(
            (
                "Expected JSON object at ",
                "machine global agent config is malformed",
                "qexp machine global config is missing",
                "machine runtime identity changed while observing ",
                "machine runtime root is not writable:",
            )
        )
        or (isinstance(exc, RuntimeError) and isinstance(exc.__cause__, ValueError))
    )


def dispatch_local(
    handler: str,
    args: argparse.Namespace,
) -> CommandOutcome:
    """Dispatch a command that does not use ordinary Project selection."""
    if handler not in LOCAL_HANDLERS:
        raise ValueError(f"unsupported local handler {handler!r}.")
    if handler == "resolve":
        try:
            result, exit_code = plumbing_commands.resolve_context(
                explicit_project=getattr(args, "project", None),
                target=args.target,
                machine_runtime_root=getattr(args, "machine_runtime_root", None),
            )
        except (context_commands.ProjectSelectionError, ValueError) as exc:
            raise CliUsageError(str(exc)) from exc
        return CommandOutcome(exit_code, CliOutput(OutputKind.RESOLVE, result))
    if handler == "admin_repair" and getattr(args, "repair_target", None) == "identity":
        if not args.dry_run:
            raise CliUsageError("automatic restoration is unavailable; pass --dry-run for identity diagnosis.")
        from ..agent.identity_diagnosis import diagnose_machine_identity

        if args.machine_runtime_root is not None:
            selection_source = "--machine-runtime-root"
        elif os.environ.get("QEXP_MACHINE_RUNTIME_ROOT"):
            selection_source = "QEXP_MACHINE_RUNTIME_ROOT"
        else:
            selection_source = "default"
        result = diagnose_machine_identity(args.machine_runtime_root, selection_source=selection_source)
        exit_code = 0 if result["outcome"] == "healthy" else 1
        return CommandOutcome(exit_code, CliOutput(OutputKind.MACHINE_IDENTITY_DIAGNOSIS, result))
    if handler == "init":
        if args.runtime_root is not None:
            raise CliUsageError("qexp init does not accept --runtime-root; use --machine-runtime-root instead.")
        target_name = args.init_machine or args.machine
        if not target_name:
            raise CliUsageError("init requires explicit --machine NAME.")
        runtime = MachineRuntime(args.machine_runtime_root)
        scope = _machine_scope(runtime)
        try:
            facts = machine_init_facts(runtime)
        except SetupOperationalError as exc:
            raise _machine_operation_error(runtime, exc, output_format=args.format, status_is_safe=True) from exc
        except (OSError, RuntimeError, ValueError) as exc:
            if not _expected_machine_metadata_error(exc):
                raise
            raise _machine_operation_error(runtime, exc, output_format=args.format) from exc
        confirmed = bool(args.yes)
        expected_old_runtime_id = None
        if args.detach_old_runtime and facts.get("old_runtime_id"):
            print(
                "WARNING: --detach-old-runtime preserves old local evidence in an isolated\n"
                "archive without completing recovery or changing shared Tasks, claims, or\n"
                "registrations.",
                file=sys.stderr,
            )
        if facts.get("old_runtime_id") and not confirmed:
            consequence = (
                f"{scope}\n"
                "Confirmation is required before replacing local authority. Shared Tasks,\n"
                "claims, and registrations are preserved."
            )
            if args.format == "json":
                raise CliOperationalError(
                    f"machine identity replacement requires --yes when --format=json is selected.\n{consequence}"
                )
            isatty = getattr(sys.stdin, "isatty", None)
            if not callable(isatty) or not isatty():
                raise CliUsageError(
                    f"machine identity replacement requires --yes in noninteractive input.\n{consequence}"
                )
            mode = args.agent_mode or facts.get("current_agent_mode") or "daemon"
            machine = [f"--machine={target_name}"] if target_name.startswith("-") else ["--machine", target_name]
            confirmation_args = ["init", *machine, "--agent-mode", mode, "--yes"]
            if args.detach_old_runtime:
                confirmation_args.append("--detach-old-runtime")
            print("Machine identity replacement will create a new runtime ID.", file=sys.stderr)
            print(scope, file=sys.stderr)
            print(f"  old runtime ID: {facts.get('old_runtime_id')}", file=sys.stderr)
            print(f"  current name: {facts.get('current_name') or '-'}", file=sys.stderr)
            print(f"  requested name: {target_name}", file=sys.stderr)
            print(f"  requested mode: {mode}", file=sys.stderr)
            for obligation in facts.get("obligations") or ():
                print(f"  obligation: {encode_display_text(obligation)}", file=sys.stderr)
            print("  This replaces local authority and preserves shared Project records.", file=sys.stderr)
            print(f"  {_scoped_machine_command(runtime, *confirmation_args)}", file=sys.stderr)
            answer = input("Continue? [y/N] ")
            if answer.strip().lower() not in {"y", "yes"}:
                raise CliUsageError(f"machine identity replacement cancelled; no state was changed.\n{scope}")
            confirmed = True
            expected_old_runtime_id = facts["old_runtime_id"]
        try:
            result = initialize_machine(
                runtime,
                target_name,
                agent_mode=args.agent_mode,
                detach_old_runtime=args.detach_old_runtime,
                confirmed=confirmed,
                expected_old_runtime_id=expected_old_runtime_id,
            )
        except SetupUsageError as exc:
            raise CliUsageError(f"{exc}\n{scope}") from exc
        except SetupOperationalError as exc:
            raise _machine_operation_error(runtime, exc, output_format=args.format, status_is_safe=True) from exc
        except (OSError, RuntimeError, ValueError) as exc:
            if not _expected_machine_metadata_error(exc):
                raise
            raise _machine_operation_error(runtime, exc, output_format=args.format) from exc
        presentation: dict[str, object] = {}
        if result["action"] == "initialized" and args.format != "json":
            try:
                selection = context_commands.resolve_project(getattr(args, "project", None))
            except (context_commands.ProjectSelectionError, OSError):
                pass
            except RuntimeError as exc:
                if not str(exc).startswith("Symlink loop from "):
                    raise
            else:
                presentation["project_path"] = str(selection.shared_root.parent)
        return CommandOutcome(0, CliOutput(OutputKind.MACHINE_INIT, result, presentation))
    if handler == "project_recover":
        if args.project is not None or args.runtime_root is not None:
            raise CliUsageError("Select the Project with SELECTOR and the MachineRuntime with --machine-runtime-root.")
        from ..agent.project_recovery import RecoveryOperationalError, RecoveryUsageError, recover_project

        try:
            result = recover_project(
                MachineRuntime(args.machine_runtime_root),
                args.selector,
                operation_id=args.operation_id,
                expected=args.expected,
                authorize_rebind=args.authorize_rebind,
                confirm_generation=args.confirm_generation,
            )
        except RecoveryUsageError as exc:
            raise CliUsageError(str(exc)) from exc
        except (RecoveryOperationalError, MachineRuntimeUninitializedError) as exc:
            raise CliOperationalError(str(exc)) from exc
        failed = result["status"] in {"blocked", "outcome_unknown"} or result.get("reason") in {
            "recovery_precheck_failed",
            "recovery_precheck_timeout",
        }
        return CommandOutcome(int(failed), CliOutput(OutputKind.PROJECT_OPERATION, result))
    if handler.startswith("project_"):
        if handler == "project_takeover":
            selected_groups = tuple(args.add_primary_worker or ())
            retry_option = None
            try:
                runtime = MachineRuntime(args.machine_runtime_root)
                if args.plan:
                    result = preview_project_takeover(
                        runtime,
                        args.path,
                        args.project_machine,
                        recovery_cursor=args.recovery_cursor,
                        after_task_id=args.tasks_after,
                        selected_groups=selected_groups,
                    )
                    exit_code = 1 if result["status"] == "blocked" else 0
                    return CommandOutcome(
                        exit_code,
                        CliOutput(OutputKind.PROJECT_TAKEOVER, result, {"selected_groups": selected_groups}),
                    )
                if args.apply is not None:
                    intent = accept_project_takeover(
                        runtime, args.path, args.project_machine, args.apply, selected_groups=selected_groups
                    )
                    retry_option = "--apply"
                elif args.cancel is not None:
                    intent = request_takeover_cancellation(runtime, args.path, args.project_machine, args.cancel)
                    retry_option = "--cancel"
                else:
                    intent = read_project_takeover_operation(
                        runtime, args.path, args.project_machine, args.operation_status
                    )
            except TakeoverUsageError as exc:
                raise CliUsageError(str(exc)) from exc
            except (OSError, RuntimeError, ValueError) as exc:
                raise CliOperationalError(str(exc)) from exc

            agent_start_error = None
            if retry_option is not None and intent.phase not in _TERMINAL_PHASES:
                try:
                    ensure_machine_agent_started(runtime)
                except (OSError, RuntimeError, ValueError) as exc:
                    agent_start_error = str(exc) or type(exc).__name__

            transition = intent.transition
            result = {
                "action": "project_takeover_operation",
                "plan_id": intent.plan_id,
                "phase": intent.phase,
                "is_cancel_requested": intent.is_cancel_requested,
                "project_id": transition.project_id,
                "shared_root": str(transition.shared_root),
                "machine_runtime_root": str(transition.successor_runtime_root),
                "target_machine": transition.target.machine_name,
                "departing_machine": transition.departing.machine_name if transition.departing is not None else None,
                "group_approvals": [
                    {
                        **approval.to_dict(),
                        "outcome": intent.group_outcomes[index] if index < len(intent.group_outcomes) else None,
                    }
                    for index, approval in enumerate(intent.group_approvals)
                ],
                "agent_start_error": agent_start_error,
                "operation_issue": read_takeover_issue(runtime.root, intent),
                "drain_observation": intent.drain_observation,
            }
            exit_code = 1 if intent.phase == "stale" or agent_start_error is not None else 0
            return CommandOutcome(
                exit_code, CliOutput(OutputKind.PROJECT_TAKEOVER, result, {"retry_option": retry_option})
            )
        runtime = MachineRuntime(args.machine_runtime_root)
        if handler == "project_init":
            try:
                result = initialize_project(args.path)
            except SetupUsageError as exc:
                raise CliUsageError(str(exc)) from exc
            except SetupOperationalError as exc:
                raise CliOperationalError(str(exc)) from exc
            return CommandOutcome(0, CliOutput(OutputKind.PROJECT_OPERATION, result))
        if handler == "project_register":
            project_machine = args.project_machine
            if project_machine is not None and args.machine is not None and project_machine != args.machine:
                raise CliUsageError("project register --machine conflicts with the global --machine assertion.")
            if project_machine is None:
                project_machine = args.machine
            try:
                result = register_projects(
                    runtime,
                    args.paths,
                    from_pool=args.from_pool,
                    machine_name=project_machine,
                    name_source=args.name_source,
                    adopt_existing=args.adopt_existing,
                    replace_current=args.replace_current,
                    cancel_replacement=args.cancel_replacement,
                )
            except SetupUsageError as exc:
                raise CliUsageError(str(exc)) from exc
            except (SetupOperationalError, MachineRuntimeUninitializedError) as exc:
                raise CliOperationalError(str(exc)) from exc
            if result.get("action") == "project_registration_replacement":
                exit_code = (
                    0
                    if result.get("status")
                    in {
                        "replacement_pending",
                        "replacement_completed",
                        "replacement_cancelled",
                        "unchanged",
                    }
                    else 1
                )
            else:
                statuses = [item.get("status") for item in result.get("projects", ())]
                exit_code = 0 if not statuses or all(item in {"registered", "disabled"} for item in statuses) else 2
            return CommandOutcome(exit_code, CliOutput(OutputKind.PROJECT_REGISTER, result))
        try:
            if handler == "project_binding":
                try:
                    result = plumbing_commands.inspect_project_binding(
                        runtime,
                        args.selector,
                        explicit_project=getattr(args, "project", None),
                    )
                except (context_commands.ProjectSelectionError, ValueError) as exc:
                    raise CliUsageError(str(exc)) from exc
                except (MachineRuntimeUninitializedError, MachineRuntimeIdentityError, OSError, RuntimeError) as exc:
                    raise CliOperationalError(str(exc)) from exc
                return CommandOutcome(0, CliOutput(OutputKind.PROJECT_BINDING, result))
            if handler == "project_list":
                return CommandOutcome(0, CliOutput(OutputKind.PROJECT_LIST, list_projects(runtime)))
            if handler == "project_remove":
                result = remove_project(runtime, args.selector)
            else:
                result = set_project_enablement(runtime, args.selector, handler == "project_enable")
        except SetupUsageError as exc:
            raise CliUsageError(str(exc)) from exc
        except (SetupOperationalError, MachineRuntimeUninitializedError) as exc:
            raise CliOperationalError(str(exc)) from exc
        exit_code = 0
        if handler in {"project_enable", "project_disable"} and result.get("status") != "committed":
            exit_code = 1
        return CommandOutcome(exit_code, CliOutput(OutputKind.PROJECT_OPERATION, result))
    if handler in {"config_show", "config_set", "config_reset"} and getattr(args, "section", None) == "agent":
        runtime = MachineRuntime(args.machine_runtime_root)
        if handler == "config_show":
            result = configuration_commands.show_config("agent", cfg=None, runtime=runtime)
        elif handler == "config_set":
            values = {
                key: value
                for key, value in {
                    "name": args.name,
                    "agent_mode": args.agent_mode,
                    "log_max_bytes": args.log_max_size,
                }.items()
                if value is not None
            }
            result = configuration_commands.set_config(
                "agent", cfg=None, runtime=runtime, provider=args.provider, values=values
            )
        else:
            # Agent configuration is machine-global and has no reset
            # default.  Reject it without resolving a Project context.
            raise CliUsageError("agent configuration cannot be reset")
        return CommandOutcome(0, CliOutput(OutputKind.CONFIG, result))
    if handler == "agent_name":
        runtime = MachineRuntime(args.machine_runtime_root)
        changed = args.set_to is not None
        if args.set_to is not None:
            set_agent_config(runtime, name=args.set_to)
        result = agent_config_payload(runtime)
        result["action"] = "updated" if changed else "shown"
        return CommandOutcome(0, CliOutput(OutputKind.AGENT_CONFIG, result))
    if handler in {"agent_start", "agent_run"}:
        runtime = MachineRuntime(args.machine_runtime_root)
        if handler == "agent_run":
            from ..agent.lifecycle import run_machine_agent_loop

            try:
                run_machine_agent_loop(runtime)
            except (MachineAgentStartBlockedError, MachineAgentStartError, MachineRuntimeUninitializedError) as exc:
                raise CliOperationalError(str(exc)) from exc
            return CommandOutcome(0)
        if handler == "agent_start" and (
            isinstance(args.timeout, bool) or not math.isfinite(args.timeout) or args.timeout <= 0
        ):
            raise CliUsageError(
                f"agent start timeout must be a positive finite number of seconds.\n{_machine_scope(runtime)}"
            )
        try:
            snapshot = capture_readiness_snapshot(runtime)
            _registry_revision, current_bindings = runtime.load_registry()
        except (
            OSError,
            RuntimeError,
            ValueError,
            KeyError,
            TypeError,
        ) as exc:
            raise _machine_operation_error(runtime, exc, output_format=args.format, status_is_safe=True) from exc
        registered_ids = {binding.project_id for binding in current_bindings if binding.enabled}
        if (not snapshot["project_ids"] and not allows_machine_only_start(runtime, snapshot)) or (
            snapshot["project_ids"] and not registered_ids.intersection(snapshot["project_ids"])
        ):
            result = evaluate_readiness(runtime, snapshot)
            return CommandOutcome(2, _start_readiness_output(result, snapshot))
        ready = evaluate_readiness(runtime, snapshot)
        started_process = None
        if not ready["ready"]:
            try:
                started_process, _status = ensure_machine_agent_started(runtime)
            except (MachineAgentStartBlockedError, MachineAgentStartError) as exc:
                raise _machine_operation_error(runtime, exc, output_format=args.format, status_is_safe=True) from exc
            except (OSError, RuntimeError, ValueError) as exc:
                if not _expected_machine_metadata_error(exc):
                    raise
                raise _machine_operation_error(runtime, exc, output_format=args.format) from exc
            ready = wait_for_readiness(runtime, snapshot, timeout_seconds=args.timeout)
        if not ready["ready"]:
            return CommandOutcome(2, _start_readiness_output(ready, snapshot))
        action = "started" if started_process is not None else "already_running"
        operation = {
            **ready,
            "action": action,
            "outcome": action,
            "is_running": True,
            "ready": True,
        }
        return CommandOutcome(0, CliOutput(OutputKind.AGENT_OPERATION, operation))
    if handler == "use":
        use_path = getattr(args, "use_path", None)
        use_flag_project = args.use_project if args.use_project is not None else getattr(args, "project", None)
        if use_path is not None and (use_flag_project is not None or args.show or args.clear):
            raise CliUsageError("positional PATH cannot be combined with --project, --show, or --clear.")
        use_project = use_path if use_path is not None else use_flag_project
        is_selecting = use_project is not None
        selected_count = sum((is_selecting, args.show, args.clear))
        if selected_count > 1:
            raise CliUsageError("Choose exactly one of PATH, --project, --show, or --clear.")
        if args.machine is not None or args.runtime_root is not None or args.machine_runtime_root is not None:
            raise CliUsageError(
                "qexp use accepts only --project, --show, or --clear options. A positional PATH also selects a Project."
            )
        if args.clear:
            changed = clear_context()
            return CommandOutcome(
                0,
                CliOutput(
                    OutputKind.CONTEXT,
                    {"action": "cleared", "shared_root": None, "changed": changed},
                ),
            )
        if args.show or selected_count == 0:
            context = load_context()
            return CommandOutcome(
                0,
                CliOutput(OutputKind.CONTEXT, {"shared_root": context["shared_root"] if context else None}),
            )
        if not use_project:
            raise CliUsageError("use requires a non-empty --project.")
        previous = load_context()
        normalized = context_commands.normalize_project_path(use_project)
        try:
            save_context(normalized)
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
                {
                    "action": "selected",
                    "shared_root": selected_root,
                    "changed": previous_root != selected_root,
                },
            ),
        )
    if handler == "agent_reservations":
        runtime = MachineRuntime(args.machine_runtime_root)
        try:
            result = plumbing_commands.inspect_agent_reservations(
                runtime,
                lane=args.lane,
                project_id_filter=args.project_id,
            )
        except ValueError as exc:
            raise CliUsageError(str(exc)) from exc
        except (
            MachineRuntimeUninitializedError,
            MachineRuntimeIdentityError,
            BlockingIOError,
            OSError,
            RuntimeError,
        ) as exc:
            raise CliOperationalError(str(exc)) from exc
        return CommandOutcome(0, CliOutput(OutputKind.AGENT_RESERVATIONS, result))
    if handler == "agent_diagnostics_repair":
        runtime = MachineRuntime(args.machine_runtime_root)
        report = repair_scheduler_diagnostics(runtime, apply=args.apply)
        deferred = report["pending_transition"] or (report["deferred"] or 0) > 0
        exit_code = int(args.apply and (report["state"] == "blocked" or deferred))
        return CommandOutcome(exit_code, CliOutput(OutputKind.SCHEDULER_DIAGNOSTICS, report))
    if handler in {"agent_diagnostics_active", "agent_diagnostics_history"}:
        runtime = MachineRuntime(args.machine_runtime_root)
        try:
            runtime.require_initialized()
            store = SchedulerDiagnosticStore(runtime)
            filters = {
                "project_id": args.project_id,
                "limit": args.limit,
            }
            if handler == "agent_diagnostics_active":
                payload = store.active_view(
                    reason=args.reason,
                    producer=args.producer,
                    scope=args.scope,
                    **filters,
                )
            else:
                payload = store.history_view(cursor=args.cursor, **filters)
        except MachineRuntimeUninitializedError as exc:
            raise CliOperationalError(str(exc)) from exc
        except (TypeError, ValueError) as exc:
            raise CliUsageError(str(exc)) from exc
        return CommandOutcome(0, CliOutput(OutputKind.SCHEDULER_DIAGNOSTICS, payload))
    if handler in {"agent_status", "agent_stop", "agent_restart"}:
        runtime = MachineRuntime(args.machine_runtime_root)
        if handler == "agent_status":
            try:
                status = get_machine_agent_status(runtime)
            except (OSError, RuntimeError, ValueError) as exc:
                if not _expected_machine_metadata_error(exc):
                    raise
                raise _machine_operation_error(runtime, exc, output_format=args.format) from exc
            output = CliOutput(OutputKind.AGENT_STATUS, {"action": "status", **status})
        elif handler == "agent_stop":
            try:
                stopped = stop_machine_agent(runtime)
            except (MachineAgentStopError, MachineRuntimeUninitializedError) as exc:
                raise CliOperationalError(str(exc)) from exc
            status = get_machine_agent_status(runtime)
            action = "stopped" if stopped else "already_stopped"
            output = CliOutput(OutputKind.AGENT_OPERATION, {"action": action, "outcome": action, **status})
        else:
            try:
                process = restart_machine_agent(runtime)
            except MachineAgentStopError as exc:
                detail = f"{exc}\nThe stop step failed before a replacement could start."
                raise _machine_operation_error(
                    runtime, MachineAgentStopError(detail), output_format=args.format, status_is_safe=True
                ) from exc
            except (MachineAgentStartBlockedError, MachineAgentStartError) as exc:
                raise _machine_operation_error(runtime, exc, output_format=args.format, status_is_safe=True) from exc
            except (OSError, RuntimeError, ValueError) as exc:
                if not _expected_machine_metadata_error(exc):
                    raise
                raise _machine_operation_error(runtime, exc, output_format=args.format) from exc
            try:
                status = get_machine_agent_status(runtime)
            except (OSError, RuntimeError, ValueError) as exc:
                if not _expected_machine_metadata_error(exc):
                    raise
                status = {
                    "machine_runtime_root": str(runtime.root),
                    "agent_state": "active",
                    "projects": [],
                    "reason": "status_observation_unavailable",
                }
            ready = status.get("ready")
            if status.get("pid") != process.pid:
                status["project_readiness"] = {
                    "state": "inventory_unknown",
                    "enabled_count": None,
                    "fresh_count": None,
                    "checked_count": 0,
                    "affected_projects": [],
                    "reason": "replacement_observation_unavailable",
                }
                ready = None
            output = CliOutput(
                OutputKind.AGENT_OPERATION,
                {
                    "action": "restarted",
                    "outcome": "restarted",
                    **status,
                    "pid": process.pid,
                    "previous_pid": getattr(process, "previous_pid", None),
                    "ready": True if ready else None,
                    "is_running": True,
                },
            )
        return CommandOutcome(0, output)
    if handler.startswith("agent_config_"):
        runtime = MachineRuntime(args.machine_runtime_root)
        if handler in {
            "agent_config_idle_job_show",
            "agent_config_idle_job_set",
            "agent_config_idle_job_disable",
        }:
            changes: dict[str, object] = {}
            if handler == "agent_config_idle_job_set":
                enabled = getattr(args, "enable", None)
                disabled = getattr(args, "disable", None)
                if enabled is not None:
                    changes["enabled"] = bool(enabled)
                elif disabled is not None:
                    changes["enabled"] = not bool(disabled)
                for argument, field in (
                    ("idle_job_command", "command"),
                    ("gpu_ids", "gpu_ids"),
                    ("idle_delay_seconds", "idle_delay_seconds"),
                    ("stop_timeout_seconds", "stop_timeout_seconds"),
                ):
                    value = getattr(args, argument, None)
                    if value is not None:
                        changes[field] = value
                working_directory = getattr(args, "working_directory", None)
                if working_directory is not None:
                    changes["working_directory"] = working_directory or None
                if not changes:
                    raise CliUsageError("idle-job set requires at least one option.")
            try:
                runtime.require_initialized()
            except (MachineRuntimeUninitializedError, OSError, RuntimeError, TypeError, ValueError) as exc:
                raise CliOperationalError(str(exc)) from exc
            if handler == "agent_config_idle_job_show":
                try:
                    config = load_idle_job_config(runtime)
                except (OSError, RuntimeError, TypeError, ValueError) as exc:
                    raise CliOperationalError(str(exc)) from exc
                action = "shown"
            else:
                try:
                    setter_changes = {"enabled": False} if handler == "agent_config_idle_job_disable" else changes
                    config = set_idle_job_config(runtime, **setter_changes)
                except (MachineRuntimeUninitializedError, OSError, RuntimeError) as exc:
                    raise CliOperationalError(str(exc)) from exc
                except (TypeError, ValueError) as exc:
                    raise CliUsageError(str(exc)) from exc
                action = "updated"
            return CommandOutcome(
                0,
                CliOutput(
                    OutputKind.IDLE_JOB,
                    {
                        "machine_runtime_root": str(runtime.root),
                        "idle_job": config.to_dict(),
                        "action": action,
                    },
                ),
            )
        if handler.startswith("agent_config_gpus_"):
            runtime.ensure_layout()
            if handler == "agent_config_gpus_show":
                result = show_gpu_policy(runtime)
                action = "shown"
            elif handler == "agent_config_gpus_reset":
                result = reset_gpu_policy(runtime, expected_revision=args.expected_revision)
                action = "reset"
            else:
                try:
                    configured = () if args.none else parse_gpu_id_list(args.visible)
                except ValueError as exc:
                    raise CliUsageError(str(exc)) from exc
                result = set_gpu_policy(runtime, configured, expected_revision=args.expected_revision)
                action = "updated"
            result["machine_runtime_root"] = str(runtime.root)
            result["action"] = action
            return CommandOutcome(0, CliOutput(OutputKind.GPU_POLICY, result))
        runtime.ensure_layout()
        policy = (
            set_cpu_lane_capacity(runtime.root, capacity=args.capacity)
            if handler == "agent_config_cpu_set"
            else get_cpu_lane_policy(runtime.root)
        )
        return CommandOutcome(
            0,
            CliOutput(
                OutputKind.CPU_LANE,
                {
                    "machine_runtime_root": str(runtime.root),
                    "cpu_lane": policy.to_dict,
                    "action": "updated" if handler == "agent_config_cpu_set" else "shown",
                },
            ),
        )

    if handler.startswith("admin_upgrade_"):
        runtime = MachineRuntime(args.machine_runtime_root)
        action = handler.removeprefix("admin_upgrade_")
        project = getattr(args, "project", None)
        if getattr(args, "enable_idle_job_activation_writers", False):
            if project is None:
                raise CliUsageError("--enable-idle-job-activation-writers requires an explicit --project.")
            binding = _upgrade_project_binding(runtime, project)
            try:
                selected = binding.root_config()
                enable_idle_job_activation_writers(selected, expected_project_id=binding.project_id)
            except (OSError, RuntimeError, ValueError) as exc:
                raise CliOperationalError(str(exc)) from exc
            result = UpgradeCoordinator(selected).status()
            result.update(
                outcome="completed",
                reason="Idle Job activation writer capability enabled.",
                idle_job_activation_writers=True,
            )
            result = _upgrade_payload(result, action, project_root=selected.shared_root)
            return CommandOutcome(0, CliOutput(OutputKind.UPGRADE_PROJECT, result))
        if action in {"status", "advance"}:
            if project is None:
                result = (
                    inspect_registered_upgrades(runtime)
                    if action == "status"
                    else advance_registered_upgrades(runtime, force_discovery=True)
                )
                if action == "status":
                    pending = set(result.get("pending_project_ids", []))
                    for project in result.get("projects", []):
                        if project.get("shared_root") and isinstance(project.get("upgrade"), dict):
                            _report_attempt_log_readiness(project["upgrade"], Path(project["shared_root"]))
                            if project["upgrade"]["attempt_logs"]["state"] != "ready":
                                pending.add(project["project_id"])
                    if pending:
                        result["pending_project_ids"] = sorted(pending)
                        result["all_roots_complete"] = False
                        if result.get("aggregate_state") == "complete":
                            result["aggregate_state"] = "pending"
                    result["installed_version"] = __version__
                    result["discovery_scope"] = "local_registered_projects"
                result = _upgrade_payload(result, action)
                kind = OutputKind.UPGRADE_REGISTRY_STATUS if action == "status" else OutputKind.UPGRADE_ADVANCE
            else:
                selected = _upgrade_project_binding(runtime, project).root_config()
                coordinator = UpgradeCoordinator(selected)
                result = coordinator.status() if action == "status" else coordinator.advance(force_retry=True)
                if action == "status":
                    result["installed_version"] = __version__
                    _report_attempt_log_readiness(result, selected.shared_root)
                result = _upgrade_payload(result, action, project_root=selected.shared_root)
                kind = OutputKind.UPGRADE_PROJECT
            return CommandOutcome(0, CliOutput(kind, result))
        if project is None:
            raise CliUsageError(f"admin upgrade {action} requires explicit --project PATH.")
        selected = _upgrade_project_binding(runtime, project).root_config()
        coordinator = UpgradeCoordinator(selected)
        if action == "pause":
            result = coordinator.request_pause(args.reason)
        elif action == "plan":
            result = coordinator.inspect_repair(args.target)
        elif action == "apply":
            result = coordinator.apply_repair(args.repair_id)
        elif action == "validate":
            result = coordinator.validate_repair(args.repair_id)
        else:
            result = coordinator.resume()
        result = _upgrade_payload(result, action, project_root=selected.shared_root)
        kind = OutputKind.UPGRADE_REPAIR if action in {"plan", "apply", "validate"} else OutputKind.UPGRADE_PROJECT
        return CommandOutcome(0, CliOutput(kind, result))

    # QQTOOLS-COMPAT-0027: historical bridge CLI.
    if handler.startswith("admin_migrate_"):
        if args.project is None:
            raise CliUsageError("admin migrate requires explicit --project PATH.")
        selection_path = context_commands.normalize_project_path(args.project)
        machine = args.machine or "upgrade-coordinator"
        cfg = load_root_config(
            selection_path,
            machine,
            getattr(args, "runtime_root", None),
            require_initialized=False,
        )
        if handler == "admin_migrate_log":
            from ..legacy_standard_logs import migrate_terminal_standard_log

            if not args.machine:
                raise CliUsageError("admin migrate log requires --machine NAME.")
            try:
                result = migrate_terminal_standard_log(cfg, args.task_id, args.attempt_number)
            except (OSError, KeyError, RuntimeError, ValueError, TypeError) as exc:
                raise CliOperationalError(str(exc), code="standard_log_publication_blocked") from exc
            return CommandOutcome(0, CliOutput(OutputKind.SCHEMA6_UPGRADE, result))
        if handler == "admin_migrate_schema":
            if args.to_schema != 6:
                raise CliUsageError("only --to-schema 6 is supported.")
            source_schema = _schema_version(cfg)
            try:
                migrate_schema5_to_schema6(cfg)
            except (OSError, RuntimeError) as exc:
                return CommandOutcome(
                    1,
                    CliOutput(
                        OutputKind.SCHEMA6_UPGRADE,
                        _schema_migration_payload(cfg, source_schema=source_schema, error=exc),
                    ),
                )
            return CommandOutcome(
                0,
                CliOutput(
                    OutputKind.SCHEMA6_UPGRADE,
                    _schema_migration_payload(cfg, source_schema=source_schema),
                ),
            )
        if handler == "admin_migrate_agent":
            if args.machine is None:
                raise CliUsageError("admin migrate agent requires --machine NAME.")
            runtime = MachineRuntime(args.machine_runtime_root)
            try:
                binding = migrate_project(runtime, cfg)
            except (OSError, RuntimeError, ValueError) as exc:
                raise CliOperationalError(str(exc), code="legacy_agent_import_blocked") from exc
            migration = project_migration_state(runtime, binding)
            if needs_cpu_lane_activation(cfg):
                # This handoff precedes the drained, participant-attested cutover.
                agent_status = _migration_agent_status(runtime)
                return CommandOutcome(
                    0,
                    CliOutput(
                        OutputKind.AGENT_OPERATION,
                        {
                            **agent_status,
                            **binding.to_dict(),
                            "action": "project_migrated",
                            "outcome": "waiting",
                            "reason": "legacy ownership imported; drained capability activation required",
                            "migration_state": migration.get("state"),
                            "migration": migration,
                            "next_action": f"qexp admin migrate schema6 check --project {shlex.quote(str(cfg.project_root))}",
                        },
                    ),
                )
            try:
                _process, agent_status = ensure_machine_agent_started(runtime)
            except (
                MachineAgentStartBlockedError,
                MachineAgentStartError,
                MachineRuntimeUninitializedError,
                OSError,
            ) as exc:
                agent_status = _migration_agent_status(runtime)
                return CommandOutcome(
                    1,
                    CliOutput(
                        OutputKind.AGENT_OPERATION,
                        {
                            "action": "project_migrated",
                            "outcome": "partial",
                            **binding.to_dict(),
                            **agent_status,
                            "migration_state": migration.get("state"),
                            "migration": migration,
                            "reason": "project migration committed but machine agent start failed",
                            "error": {"code": "agent_start_failed", "message": str(exc)},
                            "follow_up_command": "qexp agent start",
                            "next_action": "qexp agent start",
                            "migration_candidates": [],
                        },
                    ),
                )
            return CommandOutcome(
                0,
                CliOutput(
                    OutputKind.AGENT_OPERATION,
                    {
                        "action": "project_migrated",
                        "outcome": "completed",
                        **binding.to_dict(),
                        **agent_status,
                        "migration_state": migration.get("state"),
                        "migration": migration,
                        "migration_candidates": [],
                    },
                ),
            )
        action = handler.removeprefix("admin_migrate_schema6_")
        try:
            if args.group_ready_members:
                from ..group_ready_members_upgrade import migrate_group_ready_members

                if getattr(args, "capabilities", None):
                    raise CliUsageError("--group-ready-members selects a separate activation session.")
                if action == "attest" and (not args.confirm_clients_stopped or args.machine is None):
                    raise CliUsageError("attest requires --machine and --confirm-clients-stopped.")
                result = migrate_group_ready_members(
                    cfg,
                    action,
                    machine_runtime_root=args.machine_runtime_root,
                    activation_id=getattr(args, "activation_id", None),
                    machine_name=args.machine,
                )
            elif action == "check":
                result = check_schema6_upgrade(
                    cfg,
                    capabilities=args.capabilities,
                    machine_runtime_root=args.machine_runtime_root,
                )
            elif action == "status":
                result = schema6_upgrade_status(cfg)
            elif action == "start":
                result = start_schema6_upgrade(
                    cfg,
                    capabilities=args.capabilities,
                    machine_runtime_root=args.machine_runtime_root,
                )
            elif action == "resume":
                result = resume_schema6_upgrade(
                    cfg,
                    activation_id=args.activation_id,
                    machine_runtime_root=args.machine_runtime_root,
                )
            else:
                if not args.confirm_clients_stopped or args.machine is None:
                    raise CliUsageError("attest requires --machine and --confirm-clients-stopped.")
                result = attest_schema6_upgrade(
                    cfg,
                    activation_id=args.activation_id,
                    machine_name=args.machine,
                    machine_runtime_root=args.machine_runtime_root,
                )
        except (OSError, RuntimeError, ValueError) as exc:
            raise CliOperationalError(str(exc), code="schema6_upgrade_blocked") from exc
        return CommandOutcome(0, CliOutput(OutputKind.SCHEMA6_UPGRADE, result))

    return CommandOutcome(0)
