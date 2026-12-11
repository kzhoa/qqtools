"""Pure submission output contract."""

from __future__ import annotations

import re
import shlex
from collections.abc import Mapping, Sequence
from typing import Any

from ..project_presentation import encode_display_text
from .core import OutputContract, OutputKind
from .primitives import (
    _mapping,
    _required,
    _required_mapping,
    _required_sequence,
    _section,
    _sequence,
    _value,
    format_action,
    format_next,
    task_action,
)
from .readiness import task_confirmation_fields, task_readiness_fields
from .style import GREEN, style_bold, style_dim, style_text, style_warning

_DIAGNOSTIC_FIELDS = {
    "version",
    "component",
    "operation",
    "stage",
    "check_id",
    "reason_code",
    "facts",
    "exception_type",
    "task_id",
    "generation",
    "group_name",
    "input_index",
    "errno",
    "json_line",
    "json_column",
}
_DIAGNOSTIC_TOKEN = re.compile(r"^[A-Za-z0-9._-]+$")
_DIAGNOSTIC_FACT_CHOICES = {
    "record_type": {
        "member_page",
        "member_catalog",
        "member_locator",
        "member_header",
        "member_directory",
        "member_writable_index",
        "member_global_state",
    },
    "field": {
        "task_id",
        "queue_scope",
        "home_machine",
        "partition",
        "marker_name",
        "submission_operation_id",
    },
    "queue_field": {"head", "tail", "free", "count"},
}
_DIAGNOSTIC_INTEGER_FACTS = {
    "actual_bytes",
    "limit_bytes",
    "expected_revision",
    "observed_revision",
    "member_count",
    "page",
}


def _failure_diagnostic(value: object) -> Mapping[str, Any]:
    diagnostic = _mapping(value, "submission payload.error.diagnostic")
    if set(diagnostic) != _DIAGNOSTIC_FIELDS:
        raise ValueError("submission payload.error.diagnostic fields are invalid")
    if (
        diagnostic["version"] != 1
        or diagnostic["component"] != "group_ready_members"
        or diagnostic["operation"] != "publish"
    ):
        raise ValueError("submission payload.error.diagnostic identity is invalid")
    for key in ("stage", "check_id", "reason_code", "exception_type", "task_id", "group_name"):
        if not isinstance(diagnostic[key], str) or not _DIAGNOSTIC_TOKEN.fullmatch(diagnostic[key]):
            raise ValueError(f"submission payload.error.diagnostic.{key} must be a non-empty string")
    if type(diagnostic["generation"]) is not int or diagnostic["generation"] < 0:
        raise ValueError("submission payload.error.diagnostic.generation is invalid")
    for key in ("input_index", "errno", "json_line", "json_column"):
        item = diagnostic[key]
        if item is not None and (type(item) is not int or item < 0):
            raise ValueError(f"submission payload.error.diagnostic.{key} is invalid")
    facts = _mapping(diagnostic["facts"], "submission payload.error.diagnostic.facts")
    if len(facts) > 8:
        raise ValueError("submission payload.error.diagnostic.facts is invalid")
    for key, item in facts.items():
        if key in _DIAGNOSTIC_INTEGER_FACTS:
            if type(item) is not int or item < 0:
                raise ValueError("submission payload.error.diagnostic.facts is invalid")
        elif key not in _DIAGNOSTIC_FACT_CHOICES or item not in _DIAGNOSTIC_FACT_CHOICES[key]:
            raise ValueError("submission payload.error.diagnostic.facts is invalid")
    return diagnostic


def _format_failure_diagnostic(value: object) -> str:
    diagnostic = _failure_diagnostic(value)
    fields = [
        f"component={diagnostic['component']}",
        f"operation={diagnostic['operation']}",
        f"stage={diagnostic['stage']}",
        f"check={diagnostic['check_id']}",
        f"reason={diagnostic['reason_code']}",
        f"exception={diagnostic['exception_type']}",
        f"task={diagnostic['task_id']}",
        f"generation={diagnostic['generation']}",
    ]
    for key in ("input_index", "errno", "json_line", "json_column"):
        if diagnostic[key] is not None:
            fields.append(f"{key}={diagnostic[key]}")
    facts = diagnostic["facts"]
    if facts:
        fields.append("facts=" + ",".join(f"{key}={facts[key]}" for key in sorted(facts)))
    return "Diagnostic: " + " ".join(fields)


def _render_submission(result: Mapping[str, Any], presentation: Mapping[str, object]) -> str:
    """Render the submission result without implying a Batch resource."""
    color = bool(presentation.get("color", False))
    outcome = result["outcome"]
    mode = result.get("mode")
    project = result.get("project") or {}
    project_path = project.get("path") if isinstance(project, Mapping) else None
    group = result.get("group") or {}
    group_name = group.get("name") if isinstance(group, Mapping) else None
    if outcome == "preview":
        preview = result.get("preview") or {}
        tasks = preview.get("tasks", ()) if isinstance(preview, Mapping) else ()
        proj_display = encode_display_text(str(project_path)) if project_path else None
        unit = "task" if len(tasks) == 1 else "tasks"
        header = (
            f"Dry run — {len(tasks)} {unit} would be submitted to {proj_display} (nothing written):"
            if proj_display
            else f"Dry run — {len(tasks)} {unit} would be submitted (nothing written):"
        )
        lines = [style_bold(header, color=color)]
        group_action = preview.get("group_action") if isinstance(preview, Mapping) else None
        if group_action and group_action != "none":
            lines.append(f"  group action: {group_action}")
        for index, task in enumerate(tasks, start=1):
            if not isinstance(task, Mapping):
                continue
            raw_command = task.get("command")
            command_text = (
                shlex.join(str(item) for item in raw_command)
                if isinstance(raw_command, Sequence)
                and not isinstance(raw_command, (str, bytes, bytearray))
                and raw_command
                else _value(raw_command)
            )
            gpus = task.get("requested_gpus")
            cpus = task.get("requested_cpus")
            res = f"{cpus} CPU" if (cpus and not gpus) else f"{gpus or 0} GPU"
            home = _value(task.get("home_machine"))
            lines.append(f"  {index}. {style_bold(_value(task.get('name')), color=color)}  ({res} · home {home})")
            cloned_from = presentation.get("cloned_from")
            if isinstance(cloned_from, str) and cloned_from:
                lines.append(f"     {style_dim('cloned from:', color=color)} {encode_display_text(cloned_from)}")
                overrides_summary = presentation.get("clone_overrides")
                if isinstance(overrides_summary, str) and overrides_summary:
                    lines.append(
                        f"     {style_dim('overrides:', color=color)} {encode_display_text(overrides_summary)}"
                    )
            lines.append(f"     {style_dim('cmd:', color=color)} {command_text}")
            lines.append(f"     {style_dim('cwd:', color=color)} {_value(task.get('working_directory'))}")
            if task.get("env_keys"):
                env_keys_text = ", ".join(str(item) for item in task["env_keys"])
                lines.append(f"     {style_dim('env keys:', color=color)} {encode_display_text(env_keys_text)}")
            if task.get("inherit_env") and task.get("inherit_env") != "auto":
                lines.append(f"     {style_dim('inherit env:', color=color)} {_value(task.get('inherit_env'))}")
            if task.get("key") or task.get("depends_on_keys"):
                lines.append(f"     key: {_value(task.get('key'))}  depends_on: {_value(task.get('depends_on_keys'))}")
            sources = task.get("sources")
            if sources:
                lines.append(f"     sources: {_value(sources)}")
        gaps = preview.get("evidence_gaps", ()) if isinstance(preview, Mapping) else ()
        for gap in gaps:
            lines.append(style_warning(encode_display_text(f"Warning: {str(gap).rstrip('.')}."), color=color))
        if gaps:
            lines.append(
                "  Restore the home machine's Project registration or use --home-machine current before submitting."
            )
        if presentation.get("cloned_from") and presentation.get("dry_run_group_paused") and group_name:
            lines.append(
                encode_display_text(f"Note: Group '{group_name}' is paused (task will stay queued until resumed).")
            )
        return "\n".join(lines)
    if outcome == "committed":
        task_ids = list(result.get("task_ids", ()))
        activation = result.get("activation")
        activation = activation if isinstance(activation, Mapping) else {}
        activation_outcome = activation.get("outcome")
        error = result.get("error")
        error = error if isinstance(error, Mapping) else {}
        if (
            mode == "command"
            and presentation.get("porcelain_run")
            and len(task_ids) == 1
            and (not error or activation_outcome == "failed")
        ):
            tid = str(task_ids[0])
            task = presentation.get("task")
            name = _value(task.get("name")) if isinstance(task, Mapping) else tid
            res_text = _value(presentation.get("resource_summary"))
            machine = _value(presentation.get("machine_name"))
            cloned_from = presentation.get("cloned_from")
            if isinstance(cloned_from, str) and cloned_from:
                cloned_label = style_text("Cloned", GREEN, color=color)
                lines = [
                    f"{cloned_label} {encode_display_text(f'{cloned_from} -> {tid} ({name}) · {res_text} · {machine}')}"
                ]
            else:
                submitted_label = style_text("Submitted", GREEN, color=color)
                lines = [f"{submitted_label} {encode_display_text(f'{tid} ({name}) · {res_text} · {machine}')}"]
            if presentation.get("pointer_warning"):
                lines.append(style_warning(str(presentation["pointer_warning"]), color=color))
            home_blocked = next(
                (
                    scheduling
                    for scheduling in result.get("scheduling_readiness", ())
                    if scheduling.get("task_id") == tid and scheduling.get("reason") == "home_machine_ineligible"
                ),
                None,
            )
            group_paused = (
                next(
                    (
                        scheduling
                        for scheduling in result.get("scheduling_readiness", ())
                        if scheduling.get("task_id") == tid and scheduling.get("reason") == "group_dispatch_paused"
                    ),
                    None,
                )
                if cloned_from
                else None
            )
            if home_blocked is not None:
                lines.append(style_warning(encode_display_text(f"Warning: {home_blocked['message']}"), color=color))
                lines.append(style_dim(encode_display_text(f"  {home_blocked['next_action']}"), color=color))
            if group_paused is not None and group_name:
                lines.append(
                    encode_display_text(f"Note: Group '{group_name}' is paused (task will stay queued until resumed).")
                )
            if activation_outcome == "failed":
                reason = encode_display_text(str(error.get("message") or "agent failed to start")).rstrip(".")
                lines.append(
                    style_warning(
                        f"Warning: Task is saved (do not resubmit), but the local agent did not start: {reason}.",
                        color=color,
                    )
                )
                follow_up = activation.get("follow_up_command")
                start = format_action(("agent", "start"), presentation)
                if isinstance(follow_up, str) and follow_up:
                    action = shlex.split(follow_up)
                    if action[:2] == ["qexp", "--machine-runtime-root"] and not presentation.get(
                        "machine_runtime_root"
                    ):
                        action = ["qexp", *action[3:]]
                    start = format_action(action[1:], presentation)
                locator = presentation.get("machine_runtime_root")
                prefix = ("--machine-runtime-root", locator) if isinstance(locator, str) else ()
                show = format_action((*prefix, *task_action("show", tid)), presentation, project=project_path)
                lines.extend((style_dim(f"Next: {start}", color=color), style_dim(f"Next: {show}", color=color)))
            else:
                if home_blocked is not None:
                    next_candidates: list[tuple[str, ...]] = [task_action("show", tid)]
                elif group_paused is not None and group_name:
                    next_candidates = [("group", "resume", str(group_name)), ("ps",)]
                else:
                    next_candidates = [task_action("logs", tid, "-f"), ("ps",)]
                lines.append(
                    style_dim(
                        format_next(
                            next_candidates,
                            current=("clone",) if cloned_from else ("run",),
                            presentation=presentation,
                            project=project_path,
                        ),
                        color=color,
                    )
                )
            return "\n".join(lines)
        heading = f"Submitted {len(task_ids)} Task{'s' if len(task_ids) != 1 else ''}."
        if mode == "command" and len(task_ids) == 1 and not error and activation_outcome != "failed":
            heading = f"Submitted Task {task_ids[0]}."
        lines = [heading]
        if activation_outcome == "failed":
            lines[0] = f"{heading} Local agent activation failed."
            lines.append("Do not submit again.")
        elif error:
            lines[0] = (
                f"{heading} A post-submission step was interrupted."
                if error.get("code") == "interrupted"
                else f"{heading} A post-submission step failed."
            )
            lines.append("Do not submit again.")
        else:
            activation_status = {
                "started": "Local agent started.",
                "already_running": "Local agent was already running.",
                "requested": "Local agent activation requested.",
                "not_requested": "Local agent activation was not requested.",
            }.get(activation_outcome)
            if activation_status:
                lines.extend((activation_status, "Check Task status to verify execution."))

        locator: list[str] = []
        runtime_root = presentation.get("machine_runtime_root")
        if isinstance(runtime_root, str) and runtime_root:
            locator.extend(("--machine-runtime-root", runtime_root))
        if project_path:
            project_path = str(project_path)
            lines.append(f"Project: {encode_display_text(project_path)}")
            locator.extend(("--project", project_path))

        task_id = task_ids[0] if mode == "command" and len(task_ids) == 1 else None
        if task_id is not None:
            task = presentation.get("task")
            name = task.get("name") if isinstance(task, Mapping) else None
            lines.extend((f"Task ID: {task_id}", f"Name: {_value(name)}", f"Group: {_value(group_name)}"))
        else:
            lines.append("Task IDs:" if task_ids else "Task IDs: none")
            keys = presentation.get("manifest_keys") or ()
            for index, allocated_id in enumerate(task_ids[:8]):
                key = keys[index] if index < len(keys) else None
                lines.append(f"  {key}: {allocated_id}" if key else f"  {allocated_id}")
            if len(task_ids) > 8:
                lines.append(f"  … (+{len(task_ids) - 8} more)")
            if group_name:
                lines.append(f"Group: {group_name}")

        if error:
            message = _value(error.get("message"))
            if activation_outcome == "failed" and message.endswith(
                " Run 'qexp admin check --identity' for a read-only diagnosis."
            ):
                message = message.removesuffix(" Run 'qexp admin check --identity' for a read-only diagnosis.")
            lines.append(f"Error: {message}")

        visible_ids = set(task_ids[:8])
        for scheduling in result.get("scheduling_readiness", ()):
            if scheduling["task_id"] not in visible_ids:
                continue
            title = "Scheduling" if task_id is not None else f"Scheduling for {scheduling['task_id']}"
            fields = (*task_readiness_fields(scheduling), *task_confirmation_fields(scheduling))
            lines.extend(("", _section(title, fields)))

        follow_up = activation.get("follow_up_command")
        if activation_outcome == "failed" and isinstance(follow_up, str) and follow_up:
            try:
                follow_up_argv = shlex.split(follow_up)
            except ValueError:
                follow_up_argv = []
            action = (
                follow_up_argv[3:] if follow_up_argv[:2] == ["qexp", "--machine-runtime-root"] else follow_up_argv[1:]
            )
            match action:
                case ["agent", "start", *_]:
                    instruction = "Start the local agent with the command below."
                case ["project", "register", *_]:
                    instruction = "Register this Project on the local machine runtime with the command below."
                case ["agent", "init", *_]:
                    instruction = "Resume the pending machine replacement with the command below."
                case ["admin", "check", "--identity", *_]:
                    instruction = "Inspect the runtime identity and any remaining local evidence."
                case ["--project", _, "project", "status"]:
                    instruction = "Inspect this Project's local binding and agent evidence."
                case _:
                    instruction = "Address the local activation failure with the command below."
            if follow_up_argv and follow_up_argv[0] == "qexp":
                lines.extend((instruction, f"Next: {format_action(follow_up_argv[1:], presentation)}"))

        if project_path:
            if task_id is not None:
                task_operand = ["--", task_id] if task_id.startswith("-") else [task_id]
                lines.extend(
                    (
                        f"Show: {format_action([*locator, 'show', *task_operand], presentation)}",
                        f"Logs: {format_action([*locator, 'logs', *task_operand], presentation)}",
                    )
                )
            elif group_name:
                group_operand = ["--", group_name] if group_name.startswith("-") else [group_name]
                label = "Inspect" if activation_outcome == "failed" else "Next"
                lines.append(f"{label}: {format_action([*locator, 'group', 'show', *group_operand], presentation)}")
            elif task_ids and activation_outcome != "failed":
                first = task_ids[0]
                task_operand = ["--", first] if first.startswith("-") else [first]
                lines.append(f"Next: {format_action([*locator, 'show', *task_operand], presentation)}")

        recovery = result.get("diagnostic_recovery")
        if (
            activation_outcome in {"started", "already_running", "requested"}
            and isinstance(recovery, Mapping)
            and recovery.get("state") == "blocked"
        ):
            lines.extend(
                (
                    "",
                    f"Machine scheduler diagnostic recovery blocked ({_value(recovery.get('reason'))}).",
                    f"Machine runtime: {encode_display_text(recovery['machine_runtime_root'])}",
                    f"Read-only preview: {recovery['next_action']}",
                )
            )
        return "\n".join(lines)
    error = result.get("error") or {}
    message = error.get("message") if isinstance(error, Mapping) else None
    lines = [f"Submission {outcome}: {_value(message)}"]
    diagnostic = error.get("diagnostic") if isinstance(error, Mapping) else None
    if diagnostic is not None:
        lines.append(_format_failure_diagnostic(diagnostic))
    return "\n".join(lines)


def _validate_submission(result: Any) -> None:
    value = _mapping(result, "submission payload")
    required = (
        "schema_version",
        "mode",
        "outcome",
        "project",
        "group",
        "operation",
        "idempotency_key",
        "task_ids",
        "preview",
        "error",
        "activation",
    )
    for key in required:
        _required(value, key, "submission payload")
    unknown = sorted(set(value) - {*required, "diagnostic_recovery", "scheduling_readiness"})
    if unknown:
        raise ValueError(f"submission payload has unknown fields: {', '.join(unknown)}")
    if value["schema_version"] != 1:
        raise ValueError("submission payload.schema_version must be 1")
    if value["mode"] not in {"command", "file", None}:
        raise ValueError("submission payload.mode is invalid")
    if value["outcome"] not in {"committed", "rejected", "pending", "unknown", "preview"}:
        raise ValueError("submission payload.outcome is invalid")
    project = value["project"]
    if project is not None:
        project = _mapping(project, "submission payload.project")
        if set(project) != {"path", "source"}:
            raise ValueError("submission payload.project fields are invalid")
        if not isinstance(project["path"], str) or project["source"] not in {
            "cli",
            "environment",
            "manifest_ancestor",
            "cwd_ancestor",
            "saved",
        }:
            raise ValueError("submission payload.project is invalid")
    group = _required_mapping(value, "group", "submission payload")
    if set(group) != {"name", "source", "disposition"}:
        raise ValueError("submission payload.group fields are invalid")
    if group["name"] is not None and not isinstance(group["name"], str):
        raise ValueError("submission payload.group.name must be a string or null")
    if group["source"] not in {"cli", "manifest", "inherited", "none", None}:
        raise ValueError("submission payload.group.source is invalid")
    if group["disposition"] not in {"created", "reused", "none", None}:
        raise ValueError("submission payload.group.disposition is invalid")
    operation = value["operation"]
    if operation is not None:
        operation = _mapping(operation, "submission payload.operation")
        if set(operation) != {"id", "state"}:
            raise ValueError("submission payload.operation fields are invalid")
        if not isinstance(operation["id"], str) or operation["state"] not in {
            "preparing",
            "committing",
            "committed",
            "aborted",
            "blocked",
            None,
        }:
            raise ValueError("submission payload.operation is invalid")
    task_ids = _required_sequence(value, "task_ids", "submission payload")
    if any(not isinstance(item, str) for item in task_ids):
        raise ValueError("submission payload.task_ids must contain strings")
    if "scheduling_readiness" in value:
        scheduling = _required_sequence(value, "scheduling_readiness", "submission payload")
        if value["outcome"] != "committed":
            raise ValueError("submission scheduling readiness requires a committed outcome")
        for entry in scheduling:
            readiness = _mapping(entry, "submission payload.scheduling_readiness entry")
            if readiness.get("task_id") not in task_ids:
                raise ValueError("submission scheduling readiness must reference a committed Task")
    preview = value["preview"]
    if preview is not None:
        preview = _mapping(preview, "submission payload.preview")
        for key in ("tasks", "group_action", "worker_additions", "evidence_gaps"):
            _required(preview, key, "submission payload.preview")
        _sequence(preview["tasks"], "submission payload.preview.tasks")
        if preview["group_action"] not in {"create", "reuse", "none", "unknown"}:
            raise ValueError("submission payload.preview.group_action is invalid")
        worker_additions = preview["worker_additions"]
        if isinstance(worker_additions, Mapping):
            _mapping(worker_additions, "submission payload.preview.worker_additions")
        else:
            _sequence(worker_additions, "submission payload.preview.worker_additions")
        _sequence(preview["evidence_gaps"], "submission payload.preview.evidence_gaps")
    error = value["error"]
    if error is not None:
        error = _mapping(error, "submission payload.error")
        if set(error) not in ({"code", "message"}, {"code", "message", "diagnostic"}):
            raise ValueError("submission payload.error fields are invalid")
        if not isinstance(error["code"], str) or not isinstance(error["message"], str):
            raise ValueError("submission payload.error must contain string code and message")
        if "diagnostic" in error:
            _failure_diagnostic(error["diagnostic"])
    activation = value["activation"]
    if activation is not None:
        activation = _mapping(activation, "submission payload.activation")
        if set(activation) != {"outcome", "follow_up_command"}:
            raise ValueError("submission payload.activation fields are invalid")
        if activation["outcome"] not in {"started", "already_running", "requested", "not_requested", "failed"}:
            raise ValueError("submission payload.activation.outcome is invalid")
        follow_up = activation["follow_up_command"]
        if not isinstance(follow_up, str) and (follow_up is not None or activation["outcome"] == "failed"):
            raise ValueError("submission payload.activation.follow_up_command is invalid")
    if "diagnostic_recovery" in value:
        label = "submission payload.diagnostic_recovery"
        recovery = _required_mapping(value, "diagnostic_recovery", "submission payload")
        if (
            value["outcome"] != "committed"
            or set(recovery) != {"scope", "machine_runtime_root", "state", "reason", "next_action"}
            or recovery["scope"] != "machine_runtime"
            or recovery["state"] != "blocked"
        ):
            raise ValueError(f"{label} fields are invalid")
        for key in ("machine_runtime_root", "next_action"):
            if not isinstance(recovery[key], str):
                raise ValueError(f"{label}.{key} must be a string")
        if recovery["reason"] is not None and not isinstance(recovery["reason"], str):
            raise ValueError(f"{label}.reason must be a string or null")


CONTRACTS = {
    OutputKind.SUBMISSION: OutputContract(_validate_submission, _render_submission),
}

__all__ = ["CONTRACTS"]
