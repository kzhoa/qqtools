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

from ..agent.config import MachineRenameBlocked, agent_config_payload, set_agent_config
from ..agent.context import MACHINE_RUNTIME_ENV, MachineRuntime, MachineRuntimeUninitializedError, ProjectRemovalBlocked
from ..agent.diagnostic_recovery import repair_scheduler_diagnostics
from ..agent.helpers import validate_agent_version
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
from ..agent.project_recovery import RecoveryMutationBlocked, RecoveryOperationalError
from ..agent.readiness import (
    allows_machine_only_start,
    capture_readiness_snapshot,
    evaluate_readiness,
    wait_for_readiness,
)
from ..agent.scheduler_diagnostics import SchedulerDiagnosticStore
from ..agent.setup import (
    InventorySelectionError,
    ProjectRegistrationUnavailable,
    SetupOperationalError,
    SetupUsageError,
    initialize_machine,
    initialize_project,
    list_projects,
    machine_init_facts,
    register_projects,
    remove_project,
    renew_local_registration,
    set_project_enablement,
)
from ..agent.upgrade_discovery import advance_registered_upgrades, inspect_project_upgrade, inspect_registered_upgrades
from ..commands import configuration as configuration_commands
from ..commands import context as context_commands
from ..commands import plumbing as plumbing_commands
from ..gpu_policy import parse_gpu_id_list, reset_gpu_policy, set_gpu_policy, show_gpu_policy
from ..layout import enable_idle_job_activation_writers, load_context, save_context
from ..runtime.attempt_logs import log_readiness
from ..runtime.resources.cpu_lane import get_cpu_lane_policy, set_cpu_lane_capacity
from ..runtime.upgrade.framework import UpgradeCoordinator
from ..runtime.writer_capabilities import enable_task_env_writers
from .activity import ActivityIndicator, format_agent_lifecycle_status
from .errors import CliOperationalError, CliUsageError, RemediationStep
from .interaction import ask_yes_no, is_interactive_session
from .outcome import CommandOutcome
from .output import CliOutput, OutputKind
from .output.primitives import format_runtime_action
from .project_presentation import encode_display_text, replayable_default_runtime_root

LOCAL_HANDLERS = frozenset(
    {
        "init",
        "project_init",
        "project_register",
        "project_machine_retire",
        "project_recover",
        "project_list",
        "project_binding",
        "project_enable",
        "project_disable",
        "project_drain",
        "project_remove",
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
        "agent_config_show",
        "agent_config_set",
        "agent_config_idle_job_show",
        "agent_config_idle_job_set",
        "admin_upgrade_status",
        "admin_upgrade_advance",
        "admin_upgrade_pause",
        "admin_upgrade_plan",
        "admin_upgrade_apply",
        "admin_upgrade_validate",
        "admin_upgrade_resume",
        "admin_check",
    }
)


def _saved_default_project_root() -> str | None:
    try:
        context = load_context()
    except (OSError, ValueError):
        return None
    if not isinstance(context, dict):
        return None
    shared_root = context.get("shared_root")
    if not isinstance(shared_root, str) or not shared_root:
        return None
    try:
        normalized = context_commands.normalize_project_path(shared_root)
    except (OSError, ValueError):
        return None
    return str(normalized.parent)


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
    status["attempt_logs"] = readiness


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


def _scoped_machine_command(runtime: MachineRuntime, *args: str) -> str:
    return shlex.join(("qexp", "--machine-runtime-root", str(runtime.root), *args))


def _project_registration_error(runtime: MachineRuntime, error: ProjectRegistrationUnavailable) -> CliOperationalError:
    binding = error.binding
    project_id = binding.project_id
    inspect = _scoped_machine_command(runtime, "admin", "binding", project_id)
    if error.state == "expired":
        enable = _scoped_machine_command(runtime, "project", "enable", project_id, "--yes")
        steps = (RemediationStep("Renew and enable this runtime's expired registration.", enable),)
        cause = f"The registration for {binding.machine_name!r} on this runtime has expired."
    else:
        steps = (RemediationStep("Inspect the current Project registration.", inspect, safe_auto=True),)
        cause = f"The local binding could not verify registration authority for {binding.machine_name!r}."
    code = "registration_expired" if error.state == "expired" else "operational_failure"
    return CliOperationalError(str(error), code=code, cause=cause, remediation=steps)


def _enable_project(runtime: MachineRuntime, selector: str | Path, args: argparse.Namespace) -> dict[str, Any]:
    try:
        return set_project_enablement(runtime, selector, True)
    except ProjectRegistrationUnavailable as error:
        binding = error.binding
        if error.state != "expired" or (not args.yes and not is_interactive_session(args)):
            raise _project_registration_error(runtime, error) from error
        if not args.yes and not ask_yes_no(
            f"Renew this runtime's expired registration as {binding.machine_name!r} and enable the Project? [Y/n] ",
        ):
            raise _project_registration_error(runtime, error) from error
        try:
            renew_local_registration(runtime, binding)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
            command = _scoped_machine_command(runtime, "admin", "binding", binding.project_id)
            raise CliOperationalError(
                "The Project registration could not be renewed.",
                cause=str(exc),
                remediation=(RemediationStep("Inspect the current Project registration.", command, safe_auto=True),),
            ) from exc
        try:
            return set_project_enablement(runtime, binding.project_id, True, expected_binding=binding)
        except ProjectRegistrationUnavailable as exc:
            raise _project_registration_error(runtime, exc) from exc


def _machine_scope(runtime: MachineRuntime) -> str:
    return f"MachineRuntime root: {encode_display_text(str(runtime.root))}"


def _machine_operation_error(
    runtime: MachineRuntime,
    exc: BaseException,
    *,
    output_format: str,
    status_is_safe: bool = False,
    initializing: bool = False,
) -> CliOperationalError:
    message = str(exc)
    init_human = initializing and output_format != "json"
    default_root = replayable_default_runtime_root() if init_human else None
    scope = [] if str(runtime.root) == default_root else [_machine_scope(runtime)]

    def command(*args: str) -> str:
        if init_human:
            return format_runtime_action(
                args, {"machine_runtime_root": str(runtime.root), "default_runtime_root": default_root}
            )
        return _scoped_machine_command(runtime, *args)

    if isinstance(exc, MachineRuntimeUninitializedError):
        init = command("agent", "init", "--machine", "NAME")
        if output_format == "json":
            return CliOperationalError(message, next_action=init)
        return CliOperationalError(
            "\n".join(
                (
                    "qexp machine runtime is uninitialized.",
                    *scope,
                    "Choose the intended machine name, then initialize this runtime.",
                    f"  {init}",
                )
            )
        )
    if isinstance(exc, MachineRuntimeIdentityError):
        diagnosis = command("admin", "check", "--identity")
        if output_format == "json":
            return CliOperationalError(message, next_action=diagnosis)
        message = message.removesuffix(" Run 'qexp admin check --identity' for a read-only diagnosis.")
        return CliOperationalError(
            "\n".join(
                (
                    message,
                    *scope,
                    "Inspect the identity and remaining local evidence without changes.",
                    f"  {diagnosis}",
                )
            )
        )

    config_missing = message == "qexp machine global config is missing; run 'qexp agent init --machine NAME'."
    if config_missing:
        message = "qexp machine global config is missing."
    lines = [message, *scope]
    if status_is_safe and not config_missing:
        lines.extend(
            (
                "Inspect the current agent and Project evidence.",
                f"  {command('agent', 'status')}",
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
    if handler == "project_drain":
        from ..project_drain import drain

        try:
            if args.wait:
                with ActivityIndicator("Waiting for local drain…", args=args, background=True):
                    result, exit_code = drain(
                        MachineRuntime(args.machine_runtime_root), args.path, args.wait, args.timeout
                    )
            else:
                result, exit_code = drain(MachineRuntime(args.machine_runtime_root), args.path, args.wait, args.timeout)
        except (OSError, RuntimeError, ValueError) as exc:
            raise CliOperationalError(str(exc)) from exc
        return CommandOutcome(exit_code, CliOutput(OutputKind.PROJECT_OPERATION, result))
    if handler == "admin_check" and args.identity:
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
            raise CliUsageError("qexp agent init does not accept --runtime-root; use --machine-runtime-root instead.")
        target_name = args.init_machine
        if not target_name:
            raise CliUsageError("agent init requires explicit --machine NAME.")
        runtime = MachineRuntime(args.machine_runtime_root)
        default_root = replayable_default_runtime_root() if args.format != "json" else None
        scope = "" if str(runtime.root) == default_root else _machine_scope(runtime) + "\n"
        try:
            facts = machine_init_facts(runtime)
        except SetupOperationalError as exc:
            raise _machine_operation_error(
                runtime, exc, output_format=args.format, status_is_safe=True, initializing=True
            ) from exc
        except (OSError, RuntimeError, ValueError) as exc:
            if not _expected_machine_metadata_error(exc):
                raise
            raise _machine_operation_error(runtime, exc, output_format=args.format, initializing=True) from exc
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
                scope + "Confirmation is required before replacing local authority. Shared Tasks,\n"
                "claims, and registrations are preserved."
            )
            if args.format == "json":
                raise CliOperationalError(
                    f"machine identity replacement requires --yes when --format=json is selected.\n{consequence}"
                )
            if not is_interactive_session(args):
                raise CliUsageError(
                    f"machine identity replacement requires --yes in noninteractive input.\n{consequence}"
                )
            mode = args.agent_mode or facts.get("current_agent_mode") or "daemon"
            machine = [f"--machine={target_name}"] if target_name.startswith("-") else ["--machine", target_name]
            confirmation_args = ["agent", "init", *machine, "--agent-mode", mode, "--yes"]
            if args.detach_old_runtime:
                confirmation_args.append("--detach-old-runtime")
            print("Machine identity replacement will create a new runtime ID.", file=sys.stderr)
            if scope:
                print(scope.rstrip("\n"), file=sys.stderr)
            print(f"  old runtime ID: {facts.get('old_runtime_id')}", file=sys.stderr)
            print(f"  current name: {facts.get('current_name') or '-'}", file=sys.stderr)
            print(f"  requested name: {target_name}", file=sys.stderr)
            print(f"  requested mode: {mode}", file=sys.stderr)
            for obligation in facts.get("obligations") or ():
                print(f"  obligation: {encode_display_text(obligation)}", file=sys.stderr)
            print("  This replaces local authority and preserves shared Project records.", file=sys.stderr)
            command = format_runtime_action(
                confirmation_args, {"machine_runtime_root": str(runtime.root), "default_runtime_root": default_root}
            )
            print(f"  {command}", file=sys.stderr)
            answer = input("Continue? [y/N] ")
            if answer.strip().lower() not in {"y", "yes"}:
                message = "machine identity replacement cancelled; no state was changed."
                raise CliUsageError("\n".join(filter(None, (message, scope.rstrip("\n")))))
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
            raise CliUsageError("\n".join(filter(None, (str(exc), scope.rstrip("\n"))))) from exc
        except SetupOperationalError as exc:
            raise _machine_operation_error(
                runtime, exc, output_format=args.format, status_is_safe=True, initializing=True
            ) from exc
        except (OSError, RuntimeError, ValueError) as exc:
            if not _expected_machine_metadata_error(exc):
                raise
            raise _machine_operation_error(runtime, exc, output_format=args.format, initializing=True) from exc
        presentation: dict[str, object] = {}
        if result["action"] == "initialized" and args.format != "json":
            if args.machine_runtime_root is not None or os.environ.get(MACHINE_RUNTIME_ENV):
                presentation["machine_runtime_root"] = str(runtime.root)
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
            with ActivityIndicator("Inspecting project recovery…", args=args, background=True):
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
    if handler == "project_machine_retire":
        from ..agent.machine_retirement import retire_machine

        try:
            with ActivityIndicator("Scanning project machine ownership…", args=args, background=True):
                result = retire_machine(
                    MachineRuntime(args.machine_runtime_root), args.path, args.project_machine, args.apply
                )
        except (OSError, RuntimeError, KeyError, ValueError, TypeError) as exc:
            raise CliOperationalError(str(exc)) from exc
        return CommandOutcome(int(result["status"] == "blocked"), CliOutput(OutputKind.PROJECT_OPERATION, result))
    if handler.startswith("project_"):
        runtime = MachineRuntime(args.machine_runtime_root)
        if handler == "project_init":
            try:
                result = initialize_project(args.path)
            except SetupUsageError as exc:
                raise CliUsageError(str(exc)) from exc
            except SetupOperationalError as exc:
                raise CliOperationalError(str(exc)) from exc
            return CommandOutcome(
                0, CliOutput(OutputKind.PROJECT_OPERATION, result, {"machine_runtime_root": args.machine_runtime_root})
            )
        if handler == "project_register":
            try:
                with ActivityIndicator("Registering projects…", args=args, background=True):
                    result = register_projects(
                        runtime,
                        args.paths,
                        from_pool=args.from_pool,
                        adopt_existing=args.adopt_existing,
                    )
            except SetupUsageError as exc:
                raise CliUsageError(str(exc)) from exc
            except (SetupOperationalError, MachineRuntimeUninitializedError) as exc:
                raise CliOperationalError(str(exc)) from exc
            statuses = [item.get("status") for item in result.get("projects", ())]
            exit_code = 0 if not statuses or all(item in {"registered", "disabled"} for item in statuses) else 2
            return CommandOutcome(
                exit_code,
                CliOutput(OutputKind.PROJECT_REGISTER, result, {"machine_runtime_root": args.machine_runtime_root}),
            )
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
                presentation: dict[str, object] = {}
                saved_root = _saved_default_project_root()
                if saved_root is not None:
                    presentation["saved_project_root"] = saved_root
                with ActivityIndicator("Loading enrolled projects…", args=args, background=True):
                    projects_payload = list_projects(runtime)
                return CommandOutcome(0, CliOutput(OutputKind.PROJECT_LIST, projects_payload, presentation))
            if handler == "project_remove":
                try:
                    result = remove_project(runtime, args.selector)
                except ProjectRemovalBlocked as exc:
                    if exc.code == "project_remove_enabled":
                        action, trailing = "disable", ()
                        summary = "Disable the local Project."
                    elif exc.code in {"project_remove_capture_busy", "project_remove_runtime_busy"}:
                        action, trailing = "remove", ()
                        summary = "Retry removal once the local writer or cleanup finishes."
                    else:
                        action, trailing = "drain", ("--wait",)
                        summary = "Inspect or drain retained local Project work."
                    raise CliOperationalError(
                        str(exc),
                        code=exc.code,
                        cause=", ".join(encode_display_text(item) for item in exc.blockers) or None,
                        remediation=(
                            RemediationStep(
                                summary,
                                _scoped_machine_command(
                                    runtime, "project", action, str(exc.binding.shared_root), *trailing
                                ),
                            ),
                        ),
                    ) from exc
                except RecoveryOperationalError as exc:
                    steps = (
                        tuple(
                            RemediationStep("Continue the existing recovery.", command) for command in exc.next_actions
                        )
                        if isinstance(exc, RecoveryMutationBlocked)
                        else (
                            RemediationStep(
                                "Inspect the local Project binding.",
                                _scoped_machine_command(runtime, "admin", "binding", args.selector),
                            ),
                        )
                    )
                    raise CliOperationalError(
                        str(exc), code="project_remove_recovery_blocked", remediation=steps
                    ) from exc
                except OSError as exc:
                    raise CliOperationalError(
                        "Local storage prevented Project removal.",
                        code="project_remove_storage_unavailable",
                        remediation=(
                            RemediationStep(
                                "Inspect the local Project binding and storage.",
                                _scoped_machine_command(runtime, "admin", "binding", args.selector),
                            ),
                        ),
                    ) from exc
            else:
                selector = args.selector
                if args.project is not None:
                    if selector is not None:
                        raise CliUsageError("Pass either positional SELECTOR or --project PATH.")
                    try:
                        selector = Path(args.project).expanduser().absolute()
                    except RuntimeError as exc:
                        raise CliUsageError(str(exc)) from exc
                if selector is None:
                    try:
                        selector = context_commands.resolve_project().shared_root
                    except context_commands.ProjectSelectionError as exc:
                        raise CliUsageError(str(exc)) from exc
                if handler == "project_enable":
                    result = _enable_project(runtime, selector, args)
                else:
                    result = set_project_enablement(runtime, selector, False)
        except InventorySelectionError as exc:
            raise CliUsageError(
                str(exc),
                code="inventory_entry_not_found",
                remediation=(
                    RemediationStep("List local projects.", _scoped_machine_command(runtime, "project", "list")),
                ),
            ) from exc
        except MachineRuntimeUninitializedError as exc:
            import socket

            name = socket.gethostname().split(".", 1)[0] or "local"
            raise CliOperationalError(
                str(exc),
                code="machine_uninitialized",
                remediation=(
                    RemediationStep(
                        "Initialize this machine.",
                        _scoped_machine_command(runtime, "agent", "init", f"--machine={name}"),
                    ),
                ),
            ) from exc
        except SetupUsageError as exc:
            raise CliUsageError(str(exc)) from exc
        except SetupOperationalError as exc:
            raise CliOperationalError(str(exc)) from exc
        exit_code = 0
        if handler in {"project_enable", "project_disable"} and result.get("status") != "committed":
            exit_code = 1
        return CommandOutcome(exit_code, CliOutput(OutputKind.PROJECT_OPERATION, result))
    if handler == "agent_name":
        runtime = MachineRuntime(args.machine_runtime_root)
        changed = args.set_to is not None
        if args.set_to is not None:
            try:
                set_agent_config(runtime, name=args.set_to)
            except MachineRenameBlocked as exc:
                raise CliOperationalError(str(exc)) from exc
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
            with ActivityIndicator("Starting local agent…", args=args) as indicator:
                try:
                    if indicator.enabled:
                        on_status = indicator.status_callback(format_agent_lifecycle_status)
                        started_process, _status = ensure_machine_agent_started(
                            runtime,
                            sleep=indicator.sleep,
                            on_status=on_status,
                        )
                    else:
                        on_status = None
                        started_process, _status = ensure_machine_agent_started(runtime)
                except (MachineAgentStartBlockedError, MachineAgentStartError) as exc:
                    raise _machine_operation_error(
                        runtime, exc, output_format=args.format, status_is_safe=True
                    ) from exc
                except (OSError, RuntimeError, ValueError) as exc:
                    if not _expected_machine_metadata_error(exc):
                        raise
                    raise _machine_operation_error(runtime, exc, output_format=args.format) from exc
                if indicator.enabled:
                    ready = wait_for_readiness(
                        runtime,
                        snapshot,
                        timeout_seconds=args.timeout,
                        sleep=indicator.sleep,
                        on_status=on_status,
                    )
                else:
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
    if handler == "agent_reservations":
        runtime = MachineRuntime(args.machine_runtime_root)
        try:
            with ActivityIndicator("Checking agent reservations…", args=args, background=True):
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
                from ..agent.diagnostics import inspect_idle_job_blocker, read_machine_maintenance_blockers
                from ..agent.helpers import _active_machine_identity

                if args.producer in {None, "maintenance"} and args.scope in {None, "project"}:
                    try:
                        _, bindings = runtime.load_registry()
                        maintenance_blockers = read_machine_maintenance_blockers(
                            runtime,
                            bindings,
                            project_id=args.project_id,
                            reason=args.reason,
                            limit=args.limit,
                        )
                    except Exception:
                        maintenance_blockers = None
                    if maintenance_blockers is not None:
                        payload["maintenance_blockers"] = maintenance_blockers
                if args.producer in {None, "idle_job"} and args.scope in {None, "machine"}:
                    try:
                        identity = _active_machine_identity(runtime)
                        runtime_id = runtime.observe_instance_id()
                        idle_blocker = inspect_idle_job_blocker(
                            runtime,
                            runtime_id=runtime_id,
                            project_id=args.project_id,
                            agent_verified=identity is not None,
                            agent_instance_id=identity[1] if identity is not None else None,
                        )
                    except Exception:
                        idle_blocker = None
                    if idle_blocker is not None:
                        if args.reason is None or args.reason in {
                            idle_blocker.get("reason"),
                            idle_blocker.get("demand_code"),
                            idle_blocker.get("demand_reason"),
                            (idle_blocker.get("last_reset") or {}).get("check"),
                        }:
                            payload["idle_job_blocker"] = idle_blocker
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
                with ActivityIndicator("Checking local agent status…", args=args, background=True):
                    status = get_machine_agent_status(runtime)
            except (OSError, RuntimeError, ValueError) as exc:
                if not _expected_machine_metadata_error(exc):
                    raise
                raise _machine_operation_error(runtime, exc, output_format=args.format) from exc
            cli_version = validate_agent_version(__version__)
            agent_version = validate_agent_version(status.get("agent_version"))
            version_mismatch = (
                cli_version != agent_version if cli_version is not None and agent_version is not None else None
            )
            output = CliOutput(
                OutputKind.AGENT_STATUS,
                {
                    "action": "status",
                    **status,
                    "cli_version": cli_version,
                    "agent_version": agent_version,
                    "version_mismatch": version_mismatch,
                },
            )
        elif handler == "agent_stop":
            try:
                with ActivityIndicator("Stopping local agent…", args=args) as indicator:
                    if indicator.enabled:
                        stopped = stop_machine_agent(
                            runtime,
                            sleep=indicator.sleep,
                            on_status=indicator.status_callback(format_agent_lifecycle_status),
                        )
                    else:
                        stopped = stop_machine_agent(runtime)
            except (MachineAgentStopError, MachineRuntimeUninitializedError) as exc:
                raise CliOperationalError(str(exc)) from exc
            status = get_machine_agent_status(runtime)
            status.pop("agent_version", None)
            action = "stopped" if stopped else "already_stopped"
            output = CliOutput(OutputKind.AGENT_OPERATION, {"action": action, "outcome": action, **status})
        else:
            with ActivityIndicator("Restarting local agent…", args=args) as indicator:
                try:
                    if indicator.enabled:
                        process = restart_machine_agent(
                            runtime,
                            sleep=indicator.sleep,
                            on_status=indicator.status_callback(format_agent_lifecycle_status),
                        )
                    else:
                        process = restart_machine_agent(runtime)
                except MachineAgentStopError as exc:
                    detail = f"{exc}\nThe stop step failed before a replacement could start."
                    raise _machine_operation_error(
                        runtime, MachineAgentStopError(detail), output_format=args.format, status_is_safe=True
                    ) from exc
                except (MachineAgentStartBlockedError, MachineAgentStartError) as exc:
                    raise _machine_operation_error(
                        runtime, exc, output_format=args.format, status_is_safe=True
                    ) from exc
                except (OSError, RuntimeError, ValueError) as exc:
                    if not _expected_machine_metadata_error(exc):
                        raise
                    raise _machine_operation_error(runtime, exc, output_format=args.format) from exc
                if indicator.enabled:
                    indicator.update("Verifying agent startup…")
                instance_id = getattr(process, "agent_instance_id", None)
                options = {"expected_instance_id": instance_id} if instance_id is not None else {}
                try:
                    status = get_machine_agent_status(runtime, **options)
                except (OSError, RuntimeError, ValueError) as exc:
                    if not _expected_machine_metadata_error(exc):
                        raise
                    status = {}
            matches = status.get("pid") == process.pid and status.get("is_running") is True
            poll = getattr(process, "poll", None)
            running = poll() is None if poll is not None else matches
            if running and matches:
                restarted_version = validate_agent_version(status.pop("agent_version", None))
            else:
                restarted_version = None
                status = {
                    **{key: status[key] for key in ("agent_name", "configured_agent_mode") if key in status},
                    "machine_runtime_root": str(runtime.root),
                    "agent_state": "active" if running else "stopped",
                    "project_readiness": {
                        "state": "inventory_unknown",
                        "enabled_count": None,
                        "fresh_count": None,
                        "checked_count": 0,
                        "affected_projects": [],
                        "reason": "replacement_observation_unavailable",
                    },
                }
            restart_presentation: dict[str, object] = {}
            if restarted_version is not None:
                restart_presentation["agent_version"] = restarted_version
            output = CliOutput(
                OutputKind.AGENT_OPERATION,
                {
                    "action": "restarted",
                    "outcome": "restarted",
                    **status,
                    "pid": process.pid,
                    "previous_pid": getattr(process, "previous_pid", None),
                    "ready": True if status.get("ready") is True else None,
                    "is_running": running,
                },
                restart_presentation,
            )
        return CommandOutcome(0, output)
    if handler.startswith("agent_config_"):
        runtime = MachineRuntime(args.machine_runtime_root)
        if handler == "agent_config_show":
            result = configuration_commands.show_config("agent", cfg=None, runtime=runtime)
            return CommandOutcome(0, CliOutput(OutputKind.CONFIG, result))
        if handler == "agent_config_set":
            values = {
                key: value
                for key, value in {
                    "name": args.name,
                    "agent_mode": args.agent_mode,
                    "log_max_bytes": args.log_max_size,
                    "external_vram_threshold_mib": getattr(args, "external_vram_threshold_mib", None),
                    "external_vram_policy": getattr(args, "external_vram_policy", None),
                }.items()
                if value is not None
            }
            try:
                result = configuration_commands.set_config("agent", cfg=None, runtime=runtime, values=values)
            except MachineRenameBlocked as exc:
                raise CliOperationalError(str(exc)) from exc
            return CommandOutcome(0, CliOutput(OutputKind.CONFIG, result))
        if handler in {"agent_config_idle_job_show", "agent_config_idle_job_set"}:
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
                    config = set_idle_job_config(runtime, **changes)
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

    if handler.startswith("admin_upgrade_"):
        runtime = MachineRuntime(args.machine_runtime_root)
        action = handler.removeprefix("admin_upgrade_")
        project = getattr(args, "project", None)
        enable_idle = bool(getattr(args, "enable_idle_job_activation_writers", False))
        enable_env = bool(getattr(args, "enable_task_env_writers", False))
        enable_ranked = bool(getattr(args, "enable_ranked_queue", False))
        allow_offer_after = bool(getattr(args, "allow_offer_after", False))
        if getattr(args, "enable_task_events_v2", False):
            from ..agent.task_events_upgrade import upgrade_registered_task_events

            if project is not None or enable_idle or enable_env or enable_ranked or allow_offer_after:
                raise CliUsageError(
                    "--enable-task-events-v2 runs machine-wide without --project or other activation flags."
                )
            try:
                result = upgrade_registered_task_events(runtime)
            except (OSError, RuntimeError, ValueError) as exc:
                raise CliOperationalError(str(exc)) from exc
            return CommandOutcome(
                0 if result["all_roots_complete"] else 1,
                CliOutput(OutputKind.UPGRADE_ADVANCE, _upgrade_payload(result, action)),
            )
        if enable_idle or enable_env or enable_ranked:
            if project is None:
                flag = (
                    "--enable-idle-job-activation-writers"
                    if enable_idle
                    else ("--enable-task-env-writers" if enable_env else "--enable-ranked-queue")
                )
                raise CliUsageError(f"{flag} requires an explicit --project.")
            binding = _upgrade_project_binding(runtime, project)
            try:
                selected = binding.upgrade_recovery_root_config() if enable_ranked else binding.root_config()
                if enable_idle:
                    enable_idle_job_activation_writers(selected, expected_project_id=binding.project_id)
                if enable_env:
                    enable_task_env_writers(selected, expected_project_id=binding.project_id)
                ranked_result = None
                if enable_ranked:
                    from ..runtime.upgrade.ranked_queue_activation import activate_ranked_queue

                    ranked_result = activate_ranked_queue(
                        selected,
                        allow_offer_after=allow_offer_after,
                        expected_project_id=binding.project_id,
                    )
            except (OSError, RuntimeError, ValueError) as exc:
                raise CliOperationalError(str(exc)) from exc
            result = UpgradeCoordinator(selected).status()
            reasons = []
            if enable_idle:
                reasons.append("Idle Job activation writer capability enabled.")
                result["idle_job_activation_writers"] = True
            if enable_env:
                reasons.append("Per-Task environment writer capability (task_env_v1) enabled.")
                result["task_env_writers"] = True
            if enable_ranked:
                reasons.append("Ranked queue scheduling (ranked-queue-v1) activated.")
                result["ranked_queue"] = ranked_result
            result.update(
                outcome="completed",
                reason=" ".join(reasons),
            )
            result = _upgrade_payload(result, action, project_root=selected.shared_root)
            return CommandOutcome(0, CliOutput(OutputKind.UPGRADE_PROJECT, result))
        if action == "advance" and project is not None:
            binding = _upgrade_project_binding(runtime, project)
            selected = binding.upgrade_recovery_root_config()
            from ..runtime.project_format import is_ranked_queue_activating
            from ..runtime.upgrade.ranked_queue_activation import activate_ranked_queue

            if is_ranked_queue_activating(selected):
                try:
                    recovered = activate_ranked_queue(
                        selected,
                        resume_only=True,
                        expected_project_id=binding.project_id,
                    )
                except (OSError, RuntimeError, ValueError) as exc:
                    raise CliOperationalError(str(exc)) from exc
                result = UpgradeCoordinator(selected).status()
                result["ranked_queue"] = recovered
                result.update(
                    outcome="completed",
                    reason="Recovered interrupted ranked-queue-v1 activation.",
                )
                result = _upgrade_payload(result, action, project_root=selected.shared_root)
                return CommandOutcome(0, CliOutput(OutputKind.UPGRADE_PROJECT, result))
        if action in {"status", "advance"}:
            if project is None:
                recovery_errors: list[dict[str, str]] = []
                if action == "advance":
                    from ..runtime.project_format import is_ranked_queue_activating
                    from ..runtime.upgrade.ranked_queue_activation import activate_ranked_queue

                    _, reg_bindings = runtime.load_registry_snapshot()
                    for reg_binding in reg_bindings:
                        try:
                            b_cfg = reg_binding.upgrade_recovery_root_config()
                            if is_ranked_queue_activating(b_cfg):
                                activate_ranked_queue(
                                    b_cfg,
                                    resume_only=True,
                                    expected_project_id=reg_binding.project_id,
                                )
                        except (OSError, RuntimeError, ValueError) as exc:
                            recovery_errors.append({"shared_root": str(reg_binding.shared_root), "error": str(exc)})
                result = (
                    inspect_registered_upgrades(runtime)
                    if action == "status"
                    else advance_registered_upgrades(runtime, force_discovery=True)
                )
                if recovery_errors:
                    result["ranked_queue_recovery_errors"] = recovery_errors
                if action == "status":
                    for project in result.get("projects", []):
                        if project.get("shared_root") and isinstance(project.get("upgrade"), dict):
                            _report_attempt_log_readiness(project["upgrade"], Path(project["shared_root"]))
                    result["installed_version"] = __version__
                    result["discovery_scope"] = "local_registered_projects"
                result = _upgrade_payload(result, action)
                kind = OutputKind.UPGRADE_REGISTRY_STATUS if action == "status" else OutputKind.UPGRADE_ADVANCE
            else:
                binding = _upgrade_project_binding(runtime, project)
                if action == "status":
                    result = inspect_project_upgrade(binding)
                    result["installed_version"] = __version__
                    _report_attempt_log_readiness(result, binding.shared_root)
                else:
                    result = UpgradeCoordinator(binding.root_config()).advance(force_retry=True)
                result = _upgrade_payload(result, action, project_root=binding.shared_root)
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

    return CommandOutcome(0)
