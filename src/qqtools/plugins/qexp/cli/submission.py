"""Submission-specific CLI adaptation and output handling."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..activation import AgentActivationError, ensure_local_agent_active
from ..agent.context import MACHINE_RUNTIME_ENV, ExecutionContext, MachineRuntime, default_machine_runtime_root
from ..agent.diagnostic_recovery import diagnostics_repair_command, read_scheduler_recovery
from ..agent.helpers import _active_machine_identity
from ..agent.identity import MachineRuntimeIdentityError
from ..commands import task as task_commands
from ..config_types import RootConfig
from ..layout import load_context, load_root_config
from ..project_resolution import resolve_submission_project
from ..runtime.attempt_logs import AttemptLogAdmissionError
from ..runtime.group_namespace import GroupNotPublished
from ..runtime.paths import idempotency_path, submission_path
from ..runtime.project_format import UnsupportedFormatError
from ..runtime.ready import ReadyMemberPublicationError, validate_failure_diagnostic
from ..runtime.ready.state import ReadyWriterError
from ..runtime.records import COMPACT_TASK_ID_PATTERN
from ..runtime.store import read_json
from ..runtime.submission import (
    IdempotencyConflict,
    RuntimeSubmissionResult,
    SubmissionFinalizationError,
    SubmissionPending,
    SubmissionRejected,
    SubmissionUnknown,
)
from ..runtime.submission_plan import SubmissionTargetInvalid, semantic_digest
from ..runtime.task_env import secret_like_env_keys
from ..submission_contracts import ProjectSelection, SubmissionRequest, submission_result_payload
from ..task_scheduling_readiness import TaskSchedulingObserver
from .outcome import CommandOutcome
from .output import CliOutput, OutputKind
from .output.primitives import _format_bounded_list
from .parser import _root_command_index, _split_run_argv, _submission_raw_prefix


class SubmissionCommandError(Exception):
    """A recognized submission workflow failure requiring its fixed result schema."""

    def __init__(self, error: BaseException) -> None:
        super().__init__(str(error))
        self.error = error


class SubmissionInputError(ValueError):
    """A recognized submission invocation or manifest error."""


class SubmissionOperationalError(RuntimeError):
    """A recognized operational or metadata failure preventing submission."""

    def __init__(self, message: str, *, code: str = "submission_aborted") -> None:
        super().__init__(message)
        self.code = code


def resolve_submission_dependencies(
    selection: ProjectSelection, machine_runtime_root: str | Path | None, targets: list[str] | None
) -> list[str]:
    """Resolve CLI dependency shorthand before computing the submission digest."""
    from ..agent.config import load_agent_config
    from .errors import CliOperationalError, CliUsageError
    from .target_resolver import resolve_target

    if not targets or all(COMPACT_TASK_ID_PATTERN.fullmatch(target) for target in targets):
        return list(targets or ())
    runtime = MachineRuntime(machine_runtime_root)
    try:
        machine_name = load_agent_config(runtime, require_initialized=True).name
        cfg = load_root_config(selection.control_root, machine_name=machine_name, runtime_root=runtime.root)
        return [resolve_target(cfg, runtime.root, target, mode="write") for target in targets]
    except (CliUsageError, CliOperationalError) as exc:
        raise SubmissionInputError(str(exc)) from exc


def _submission_group_file(request: SubmissionRequest) -> Path | None:
    if request.group_name is None:
        return None
    # Submission's public group tree is schema-stable for this layer.  Keep
    # this read-only probe separate from runtime publication decisions.
    return request.project.control_root / "groups" / f"{request.group_name}.json"


def _submission_preview(request: SubmissionRequest, value: object) -> dict[str, object]:
    raw = value.to_dict() if callable(getattr(value, "to_dict", None)) else value
    preview = dict(raw) if isinstance(raw, dict) else {}
    tasks = preview.get("tasks")
    if not isinstance(tasks, list):
        tasks = []
    normalized_tasks = []
    for index, spec in enumerate(request.normalized_specs):
        runtime_task = dict(tasks[index]) if index < len(tasks) and isinstance(tasks[index], dict) else {}
        resolved_name = runtime_task.get("name")
        runtime_task.update(spec)
        if runtime_task.get("name") is None and resolved_name is not None:
            runtime_task["name"] = resolved_name
        raw_env = runtime_task.pop("env", None)
        if isinstance(raw_env, dict) and raw_env:
            runtime_task["env_keys"] = sorted(raw_env)
        runtime_task["input_index"] = index
        runtime_task["task_id"] = spec.get("task_id")
        runtime_task["sources"] = dict(request.field_sources[index])
        normalized_tasks.append(runtime_task)
    group_file = _submission_group_file(request)
    group_action = preview.get("group_action")
    if group_action not in {"create", "reuse", "none", "unknown"}:
        group_action = (
            "none" if request.group_name is None else "reuse" if group_file and group_file.exists() else "create"
        )
    return {
        "tasks": normalized_tasks,
        "group_action": group_action,
        "worker_additions": preview.get("worker_additions", request.worker_set),
        "evidence_gaps": preview.get("evidence_gaps", []),
    }


def _submission_result_payload(request: SubmissionRequest, value: object) -> dict[str, object]:
    if request.dry_run:
        return submission_result_payload(
            mode=request.mode,
            outcome="preview",
            project={"path": str(request.project.path), "source": request.project.source},
            group={"name": request.group_name, "source": request.group_source, "disposition": None},
            operation=None,
            idempotency_key=request.idempotency_key,
            task_ids=[],
            preview=_submission_preview(request, value),
            error=None,
        )
    raw = value.to_dict() if callable(getattr(value, "to_dict", None)) else value
    raw = raw if isinstance(raw, dict) else {}
    state = getattr(value, "state", raw.get("state"))
    operation_id = getattr(value, "operation_id", raw.get("operation_id"))
    idempotency_key = getattr(value, "idempotency_key", raw.get("idempotency_key"))
    target_group = getattr(value, "target_group", raw.get("target_group", request.group_name))
    committed = state == "committed"
    outcome = "committed" if committed else "pending" if state in {"preparing", "committing", "blocked"} else "unknown"
    disposition = (
        "none"
        if target_group is None
        else "reused"
        if request.group_existed is True
        else "created"
        if request.group_existed is False
        else "reused"
    )
    if target_group is not None and operation_id:
        try:
            persisted = read_json(submission_path(request.project.control_root, operation_id))
            resolved_context = persisted.get("submission", {}).get("resolved_context", {})
            if isinstance(resolved_context, dict) and isinstance(resolved_context.get("create_group"), bool):
                disposition = "created" if resolved_context["create_group"] else "reused"
        except (OSError, KeyError, TypeError, ValueError):
            pass
    return submission_result_payload(
        mode=request.mode,
        outcome=outcome,
        project={"path": str(request.project.path), "source": request.project.source},
        group={"name": target_group, "source": request.group_source, "disposition": disposition},
        operation={"id": operation_id, "state": state} if operation_id else None,
        idempotency_key=idempotency_key,
        task_ids=[task.task_id for task in value] if committed and hasattr(value, "__iter__") else [],
        preview=None,
        error=None,
    )


def _known_submission_state(args: argparse.Namespace, exc: BaseException) -> dict[str, Any]:
    """Recover bounded operation facts disclosed before a failed return."""
    request = getattr(args, "_submission_request", None)
    if request is None:
        return {}
    key = (
        getattr(exc, "idempotency_key", None)
        or getattr(args, "_submission_prepared_key", None)
        or request.idempotency_key
    )
    operation_id = getattr(exc, "operation_id", None) or getattr(args, "_submission_prepared_operation_id", None)
    if operation_id is None and key:
        try:
            mapping = read_json(
                idempotency_path(
                    request.project.control_root,
                    semantic_digest({"project": str(request.project.control_root), "key": key}),
                )
            )
            operation_id = mapping.get("operation_id") if isinstance(mapping, dict) else None
        except (OSError, KeyError, TypeError, ValueError):
            pass
    if not isinstance(operation_id, str):
        return {"idempotency_key": key}
    result: dict[str, Any] = {"operation_id": operation_id, "state": None, "idempotency_key": key}
    try:
        operation = read_json(submission_path(request.project.control_root, operation_id))["submission"]
        result.update(
            state=operation.get("state"),
            idempotency_key=operation.get("idempotency_key", key),
            target_group=operation.get("target_group", request.group_name),
        )
        context = operation.get("resolved_context")
        if isinstance(context, dict):
            result["create_group"] = context.get("create_group")
            task_ids = context.get("task_ids")
            if isinstance(task_ids, list) and all(isinstance(item, str) for item in task_ids):
                result["task_ids"] = task_ids
        persisted_diagnostic = operation.get("failure_diagnostic")
        if persisted_diagnostic is not None:
            try:
                result["failure_diagnostic"] = validate_failure_diagnostic(persisted_diagnostic).to_dict()
            except (TypeError, ValueError):
                pass
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return result


def _submission_error_payload(args: argparse.Namespace, exc: BaseException) -> tuple[dict[str, object], int]:
    request = getattr(args, "_submission_request", None)
    mode = getattr(args, "_submission_mode", None) or _submission_error_mode(args)
    project = None
    group_name = getattr(args, "group", None)
    group_source = "cli" if group_name is not None else "none"
    known = _known_submission_state(args, exc)
    operation_id = known.get("operation_id")
    state = known.get("state")
    operation = {"id": operation_id, "state": state} if operation_id else None
    key = getattr(args, "idempotency_key", None)
    if request is not None:
        project = {"path": str(request.project.path), "source": request.project.source}
        group_name = request.group_name
        group_source = request.group_source
        key = known.get("idempotency_key", request.idempotency_key)
        group_name = known.get("target_group", group_name)
    elif (selection := getattr(args, "_submission_project_selection", None)) is not None:
        project = {"path": str(selection.path), "source": selection.source}
    name = type(exc).__name__
    if name == "IdempotencyConflict" or "idempotency key" in str(exc).lower():
        code, outcome, exit_code = "idempotency_conflict", "rejected", 1
    elif state == "committed":
        code, outcome, exit_code = "finalization_pending", "committed", 1
    elif state in {"preparing", "committing", "blocked"}:
        code = "submission_blocked" if state == "blocked" else "submission_pending"
        outcome, exit_code = "pending", 1
    elif state == "aborted":
        code, outcome, exit_code = "submission_aborted", "rejected", 1
    elif request is None and isinstance(exc, (ValueError, OSError)):
        code, exit_code = (
            ("invalid_input", 2)
            if not getattr(args, "_submission_resolution_started", False)
            or getattr(args, "_submission_project_resolved", False)
            else ("context_error", 1)
        )
        outcome = "rejected"
    elif request is not None and not getattr(args, "_submission_cfg_resolved", False):
        code, outcome, exit_code = "context_error", "rejected", 2
    elif isinstance(exc, ValueError):
        code, outcome, exit_code = "invalid_input", "rejected", 2
    elif "blocked" in str(exc).lower():
        code, outcome, exit_code = "submission_blocked", "pending", 1
    elif "pending" in str(exc).lower():
        code, outcome, exit_code = "submission_pending", "pending", 1
    elif operation_id is not None:
        code, outcome, exit_code = "commit_unknown", "unknown", 1
    elif isinstance(exc, SubmissionOperationalError):
        code, outcome, exit_code = exc.code, "rejected", 1
    else:
        code, outcome, exit_code = "submission_aborted", "rejected", 1
    disposition = None
    if outcome == "committed":
        disposition = "none" if group_name is None else "created" if known.get("create_group") is True else "reused"
    diagnostic = None
    if isinstance(exc, ReadyMemberPublicationError):
        try:
            diagnostic = validate_failure_diagnostic(exc.diagnostic).to_dict()
        except (TypeError, ValueError):
            diagnostic = None
    if diagnostic is None:
        diagnostic = known.get("failure_diagnostic")
    error: dict[str, Any] = {"code": code, "message": str(exc)}
    if diagnostic is not None:
        error["diagnostic"] = diagnostic
    payload = submission_result_payload(
        mode=mode,
        outcome=outcome,
        project=project,
        group={"name": group_name, "source": group_source, "disposition": disposition},
        operation=operation,
        idempotency_key=key,
        task_ids=known.get("task_ids", []) if outcome == "committed" else [],
        preview=None,
        error=error,
    )
    return payload, exit_code


def _command(argv: list[str]) -> list[str]:
    if argv and argv[0] == "--":
        argv = argv[1:]
    if not argv:
        raise SubmissionInputError("submit requires a command after '--'.")
    return argv


def _submission_option_supplied(raw_argv: list[str], *names: str) -> bool:
    prefix = _submission_raw_prefix(raw_argv)
    return any(item in names or any(item.startswith(f"{name}=") for name in names) for item in prefix)


def _submission_raw_option(raw_argv: list[str], name: str) -> str | None:
    prefix = _submission_raw_prefix(raw_argv)
    for index, item in enumerate(prefix):
        if item.startswith(f"{name}="):
            return item.split("=", 1)[1]
        if item == name and index + 1 < len(prefix):
            return prefix[index + 1]
    return None


def _submission_parse_failure_payload(raw_argv: list[str], message: str) -> dict[str, Any]:
    """Build the complete result schema when argparse cannot create a Namespace."""
    index = _root_command_index(raw_argv)
    if raw_argv[index : index + 1] == ["clone"]:
        group_name = _submission_raw_option(raw_argv, "--group")
        return submission_result_payload(
            mode="command",
            outcome="rejected",
            project=None,
            group={"name": group_name, "source": "cli" if group_name is not None else None, "disposition": None},
            operation=None,
            idempotency_key=_submission_raw_option(raw_argv, "--idempotency-key"),
            task_ids=[],
            preview=None,
            error={"code": "invalid_input", "message": message},
        )
    has_file = _submission_option_supplied(raw_argv, "--file", "-f")
    _, payload = _split_run_argv(raw_argv)
    has_command = bool(payload)
    mode = "file" if has_file and not has_command else "command" if has_command and not has_file else None
    group_name = _submission_raw_option(raw_argv, "--group")
    return submission_result_payload(
        mode=mode,
        outcome="rejected",
        project=None,
        group={"name": group_name, "source": "cli" if group_name is not None else None, "disposition": None},
        operation=None,
        idempotency_key=_submission_raw_option(raw_argv, "--idempotency-key"),
        task_ids=[],
        preview=None,
        error={"code": "invalid_input", "message": message},
    )


def _submission_mode_from_args(args: argparse.Namespace) -> tuple[str, list[str]]:
    argv = _command(list(getattr(args, "argv", ()))) if getattr(args, "argv", None) else []
    has_file = getattr(args, "manifest_file", None) is not None
    has_command = bool(argv)
    if has_file and has_command:
        raise SubmissionInputError("run requires exactly one input mode: -f/--file MANIFEST or COMMAND.")
    if not has_file and not has_command:
        raise SubmissionInputError("run requires exactly one input mode: -f/--file MANIFEST or COMMAND.")
    return ("file", []) if has_file else ("command", argv)


def _submission_error_mode(args: argparse.Namespace) -> str | None:
    """Infer a presentation mode without resolving a Project or reading state."""
    try:
        mode, _ = _submission_mode_from_args(args)
    except ValueError:
        mode = None
    return mode


def _missing_cwd_script_hint(request: SubmissionRequest) -> str | None:
    if request.mode != "command" or not request.normalized_specs:
        return None
    spec = request.normalized_specs[0]
    try:
        effective_cwd = Path(spec["working_directory"]).resolve()
        project_root = request.project.path.resolve()
    except (OSError, ValueError):
        return None
    if effective_cwd == project_root:
        return None
    for index, token in enumerate(spec.get("command") or ()):
        if not isinstance(token, str) or not token or token.startswith("-") or "://" in token:
            continue
        try:
            candidate = Path(token)
            if candidate.is_absolute():
                continue
            if index == 0 and "/" not in token and shutil.which(token) is not None:
                continue
            missing_in_cwd = not (effective_cwd / candidate).exists()
            exists_in_project = (project_root / candidate).exists()
        except (OSError, ValueError):
            continue
        if missing_in_cwd and exists_in_project:
            return (
                f"qexp: Note: relative path {token!r} was not found in cwd ({effective_cwd}), "
                f"though it exists under project root ({project_root}). "
                f"Working directory remains {effective_cwd}; pass --cwd {project_root} if unintended."
            )
    return None


def _submission_presentation(args: argparse.Namespace, runtime_root: Path) -> dict[str, object]:
    request = args._submission_request
    presentation: dict[str, object] = {"task": {"name": request.normalized_specs[0].get("name")}}
    runtime_selected = getattr(args, "machine_runtime_root", None) is not None or os.environ.get(MACHINE_RUNTIME_ENV)
    if runtime_selected and runtime_root != default_machine_runtime_root():
        presentation["machine_runtime_root"] = str(runtime_root)
    return presentation


def dispatch_submission(
    args: argparse.Namespace,
    cfg: RootConfig,
    execution_context: ExecutionContext,
    *,
    porcelain_run: bool = False,
) -> CommandOutcome:
    """Execute a prepared submission and preserve its output/activation policy."""

    def print_prepared(operation_id: str, idempotency_key: str) -> None:
        args._submission_prepared_operation_id = operation_id
        args._submission_prepared_key = idempotency_key
        if porcelain_run and args.format != "json" and not args.quiet:
            return
        print(
            f"qexp: prepared operation_id={operation_id} idempotency_key={idempotency_key}",
            file=sys.stderr,
            flush=True,
        )

    request = args._submission_request
    try:
        values = task_commands.submit_request(cfg, request, on_prepared=print_prepared)
    except AttemptLogAdmissionError as exc:
        from .bootstrap import require_project_log_readiness
        from .errors import CliUsageError

        try:
            require_project_log_readiness(cfg.shared_root, execution_context.machine_runtime.root)
        except CliUsageError as diagnostic:
            raise SubmissionCommandError(SubmissionInputError(str(diagnostic))) from exc
        raise SubmissionCommandError(SubmissionInputError(str(exc))) from exc
    except (ReadyWriterError, UnsupportedFormatError) as exc:
        raise SubmissionCommandError(SubmissionInputError(str(exc))) from exc
    except (
        GroupNotPublished,
        IdempotencyConflict,
        SubmissionFinalizationError,
        SubmissionPending,
        SubmissionRejected,
        SubmissionTargetInvalid,
        SubmissionUnknown,
        ReadyMemberPublicationError,
    ) as exc:
        raise SubmissionCommandError(exc) from exc
    # Activation is a post-commit follow-up.  It must never relabel a
    # verified commit or erase the IDs from a quiet/JSON response.
    payload = _submission_result_payload(request, values)
    exit_code = 0
    presentation: dict[str, object] = {}
    if payload["outcome"] == "committed":
        from ..commands.last_pointer import record_last_task
        from ..layout import project_id

        runtime = execution_context.machine_runtime
        task_ids = list(payload.get("task_ids") or ())
        if task_ids and isinstance(values, RuntimeSubmissionResult) and not values.is_replay:
            pointer_warning = record_last_task(runtime.root, project_id(cfg.shared_root), str(task_ids[-1]))
            if pointer_warning:
                print(pointer_warning, file=sys.stderr)
                presentation["pointer_warning"] = pointer_warning
        if porcelain_run and request.normalized_specs:
            first_task_spec = request.normalized_specs[0]
            if first_task_spec["requested_gpus"] == 0:
                resource_summary = f"{first_task_spec.get('requested_cpus', 1)} CPU"
            else:
                resource_summary = f"{first_task_spec.get('requested_gpus', 1)} GPU"
            machine_name = first_task_spec.get("home_machine")
            if machine_name in (None, "current"):
                # "current" resolves to the submitting binding's machine name, as in the Task record.
                machine_name = cfg.machine_name
            presentation.update(
                {
                    "porcelain_run": True,
                    "resource_summary": resource_summary,
                    "machine_name": machine_name,
                }
            )
        if request.no_activate:
            payload["activation"] = {"outcome": "not_requested", "follow_up_command": None}
        else:
            try:
                started = ensure_local_agent_active(cfg, reason="submit", machine_runtime=runtime)
            except Exception as activation_error:
                exit_code = 1
                payload["error"] = {"code": "activation_failed", "message": str(activation_error)}
                prefix = ["qexp", "--machine-runtime-root", str(runtime.root)]
                if isinstance(activation_error, AgentActivationError):
                    follow_up = activation_error.next_action or shlex.join([*prefix, "agent", "start"])
                elif isinstance(activation_error, MachineRuntimeIdentityError):
                    follow_up = shlex.join([*prefix, "admin", "check", "--identity"])
                else:
                    follow_up = shlex.join([*prefix, "--project", str(request.project.path), "project", "status"])
                payload["activation"] = {"outcome": "failed", "follow_up_command": follow_up}
            else:
                outcome = "started" if started is True else "already_running" if started is False else "requested"
                payload["activation"] = {"outcome": outcome, "follow_up_command": None}

        if request.quiet:
            for task_id in payload["task_ids"]:
                print(task_id)
            if exit_code:
                print("qexp: Tasks submitted. Local agent activation failed. Do not submit again.", file=sys.stderr)
                print(f"Next: {payload['activation']['follow_up_command']}", file=sys.stderr)
            return CommandOutcome(exit_code)

        presentation = {**_submission_presentation(args, runtime.root), **presentation}
        if isinstance(values, RuntimeSubmissionResult):
            payload["scheduling_readiness"] = TaskSchedulingObserver(cfg).inspect_submission(values)

        try:
            identity = _active_machine_identity(runtime)
            recovery = read_scheduler_recovery(runtime, instance_id=identity[1]) if identity is not None else None
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
            recovery = None
        if recovery is not None and recovery.get("state") == "blocked":
            payload["diagnostic_recovery"] = {
                "scope": "machine_runtime",
                "machine_runtime_root": str(runtime.root),
                "state": "blocked",
                "reason": recovery.get("reason"),
                "next_action": recovery.get("next_action") or diagnostics_repair_command(runtime),
            }

    if not request.quiet and request.output_format != "json" and (request.dry_run or payload["outcome"] == "committed"):
        if any(
            spec.get("sharing_mode") == "spillover" and spec.get("offer_after_seconds") is None
            for spec in request.normalized_specs
        ):
            print(
                "qexp: bare spillover shares immediately at submit time "
                "(use --offer-after DURATION to wait on home first).",
                file=sys.stderr,
            )
        cwd_hint = _missing_cwd_script_hint(request)
        if cwd_hint is not None:
            print(cwd_hint, file=sys.stderr)
        uncopied_deps = getattr(args, "_clone_uncopied_deps", None)
        if uncopied_deps:
            formatted_deps = _format_bounded_list(list(uncopied_deps), limit=3)
            print(
                f"qexp: Note: source dependencies ({formatted_deps}) were not copied (pass --depends-on to keep).",
                file=sys.stderr,
            )
    if not request.quiet and (request.dry_run or payload["outcome"] == "committed"):
        all_env_keys = {
            key for spec in request.normalized_specs if isinstance(spec.get("env"), dict) for key in spec["env"]
        }
        if warn_keys := secret_like_env_keys(all_env_keys):
            print(
                f"qexp: Warning: Task env includes secret-like key(s) ({', '.join(warn_keys)}); "
                "shared .qexp storage is not for secrets.",
                file=sys.stderr,
            )

    presentation["manifest_keys"] = [item.get("key") for item in request.normalized_specs]
    cloned_from = getattr(args, "_clone_source_task_id", None)
    if isinstance(cloned_from, str) and cloned_from:
        presentation["cloned_from"] = cloned_from
        clone_overrides = getattr(args, "_clone_overrides_summary", None)
        if isinstance(clone_overrides, str) and clone_overrides:
            presentation["clone_overrides"] = clone_overrides
        if getattr(args, "_clone_dry_run_group_paused", False):
            presentation["dry_run_group_paused"] = True
    output = None if request.quiet else CliOutput(OutputKind.SUBMISSION, payload, presentation)
    return CommandOutcome(exit_code, output)
