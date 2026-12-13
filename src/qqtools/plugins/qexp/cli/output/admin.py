"""Pure administrative and upgrade output contracts."""

from __future__ import annotations

import json
import shlex
import textwrap
from collections.abc import Mapping, Sequence
from typing import Any

from ...upgrade_progress import validate_progress
from ..project_presentation import encode_display_text
from .core import OutputContract, OutputKind
from .primitives import (
    _details,
    _mapping,
    _operation,
    _required,
    _required_bool,
    _required_int,
    _required_mapping,
    _required_sequence,
    _sequence,
    _table,
    _value,
    format_action,
    format_runtime_action,
)


def _render_named_operation(result: Mapping[str, Any], default_action: str) -> str:
    action = result.get("action", default_action)
    status = result.get("status", result.get("state", "completed"))
    return _operation(
        action,
        status,
        tuple(
            (label.replace("_", " ").capitalize(), value)
            for label, value in result.items()
            if label not in {"action", "status", "state"}
        ),
    )


def _upgrade_status(project: Mapping[str, Any], *, nested: bool) -> Mapping[str, Any]:
    status = project.get("upgrade", {}) if nested else project
    return status if isinstance(status, Mapping) else {}


def _validated_progress(status: Mapping[str, Any]) -> Mapping[str, Any] | None:
    progress = status.get("progress")
    if progress is None:
        return None
    try:
        validated = validate_progress(progress)
    except (KeyError, TypeError, ValueError):
        return None
    return validated if isinstance(validated, Mapping) else None


def _upgrade_words(value: object, *, title: bool = False) -> str:
    text = str(value).replace("_", " ").strip()
    return text.title() if title else text


def _singular_word(value: object) -> str:
    text = _upgrade_words(value)
    if len(text) > 1 and text.endswith("s") and not text.endswith("ss"):
        return text[:-1]
    return text


def _wrap_upgrade_detail(text: str) -> list[str]:
    return textwrap.wrap(
        text,
        width=120,
        break_long_words=True,
        break_on_hyphens=False,
        subsequent_indent="  ",
    ) or [""]


def _progress_summary(status: Mapping[str, Any]) -> str:
    if status.get("state") in {"complete", "completed"}:
        return "complete"
    progress = _validated_progress(status)
    if progress is None:
        return "unavailable"
    stage = _upgrade_words(progress.get("stage"), title=False)
    stage_state = progress.get("stage_state")
    completed = progress.get("completed_units")
    total = progress.get("total_units")
    total_kind = progress.get("total_kind")
    if stage_state == "complete" and (completed is None or total_kind != "snapshot_exact"):
        return f"{stage} stage complete"
    if stage_state == "inventory":
        counted = progress.get("inventoried_units")
        counted_text = str(counted) if type(counted) is int else "unavailable"
        return f"{stage} inventory, {counted_text} entries counted; total pending"
    if stage_state in {"restarted", "recounting"} or completed is None:
        return f"{stage} scan restarted; completed count unavailable; recounting"
    if total_kind == "snapshot_exact" and type(total) is int:
        if total > 0 and type(completed) is int:
            percent = completed * 100 / total
            return f"{stage} {completed}/{total} ({percent:.1f}%)"
        if type(completed) is int:
            return f"{stage} {completed}/{total}"
    epoch = progress.get("scan_epoch")
    return f"{stage} {completed} processed in scan {epoch}; total pending"


def _progress_detail_lines(project_id: object, status: Mapping[str, Any]) -> list[str]:
    progress = _validated_progress(status)
    if progress is None:
        return []
    details: list[str] = []
    current_item = progress.get("current_item")
    if isinstance(current_item, Mapping):
        kind = _upgrade_words(current_item.get("kind"), title=True)
        item_id = current_item.get("id")
        item_text = f"{kind} ID, {item_id}"
        completed_bytes = current_item.get("completed_bytes")
        total_bytes = current_item.get("total_bytes")
        if type(completed_bytes) is int and type(total_bytes) is int:
            item_text += f", {completed_bytes}/{total_bytes} bytes"
        if current_item.get("restarted") is True:
            item_text += ", restarted"
        details.append(f"{project_id}: {item_text}")

    remaining = progress.get("remaining_stages")
    if isinstance(remaining, Sequence) and not isinstance(remaining, (str, bytes, bytearray)) and remaining:
        details.append(f"remaining stages: {', '.join(str(item) for item in remaining)}")
    details.append("scope: shared Project.")
    last_progress_at = progress.get("last_progress_at")
    if last_progress_at is not None:
        details.append(f"last committed progress: {last_progress_at}")
    invocation = status.get("invocation")
    if isinstance(invocation, Mapping) and invocation.get("next_probe_at") is not None:
        details.append(f"next probe at: {invocation.get('next_probe_at')}")
    elif status.get("next_probe_at") is not None:
        details.append(f"next probe at: {status.get('next_probe_at')}")
    return [line for detail in details for line in _wrap_upgrade_detail(detail)]


def _delta_detail(invocation: Mapping[str, Any]) -> str | None:
    if invocation.get("slice_committed") is not True:
        return None
    delta = invocation.get("delta")
    if not isinstance(delta, Mapping):
        return None
    kind = delta.get("kind")
    before = delta.get("before")
    after = delta.get("after")
    if type(before) is not int or type(after) is not int:
        return None
    if kind == "bytes":
        item_label = _upgrade_words(delta.get("item_kind") or delta.get("stage"), title=True)
        unit_label = _singular_word(delta.get("unit") or "source")
        return f"advanced {item_label} {unit_label} bytes {before} -> {after}"
    if kind == "units":
        label = _singular_word(delta.get("stage") or delta.get("unit"))
        total = delta.get("total")
        if type(total) is int:
            return f"completed {label.title()} {after} of {total}"
        return f"processed {before}->{after}"
    return None


def _invocation_detail_lines(result: Mapping[str, Any]) -> list[str]:
    invocation = result.get("invocation")
    if not isinstance(invocation, Mapping):
        return []
    lines: list[str] = []
    lock = invocation.get("contended_lock")
    if lock in {"upgrade", "schema"}:
        lock_text = f"waiting for Project {lock} lock"
        if invocation.get("observed_progress") is True:
            lock_text += "; another coordinator advanced shared Project work"
        else:
            lock_text += "; progress unconfirmed"
        lines.append(lock_text)
    delta = _delta_detail(invocation)
    if delta is not None:
        lines.append(delta)
    if invocation.get("next_probe_at") is not None:
        lines.append(f"next probe at: {invocation.get('next_probe_at')}")
    return [line for detail in lines for line in _wrap_upgrade_detail(detail)]


def _upgrade_table(projects: Sequence[Mapping[str, Any]], *, nested: bool) -> str:
    headers = ("Project", "Phase", "State", "Progress", "Pending", "Admission blocked", "Blockers")
    limits = (20, 14, 16, 36, 7, 17, 24)
    rows = _upgrade_rows(projects, nested=nested)
    return _table(headers, rows, column_limits=limits)


def _upgrade_detail_lines(projects: Sequence[Mapping[str, Any]], *, nested: bool) -> list[str]:
    lines: list[str] = []
    for project in projects:
        status = _upgrade_status(project, nested=nested)
        project_id = project.get("project_id")
        progress = _validated_progress(status)
        if progress is not None:
            lines.extend(_progress_detail_lines(project_id, status))
            summary = _progress_summary(status)
            if len(summary) > 36:
                lines.extend(_wrap_upgrade_detail(f"{project_id}: progress: {summary}"))
        blockers = status.get("blockers")
        if blockers and len(_value(blockers)) > 24:
            lines.extend(_wrap_upgrade_detail(f"{project_id}: blockers: {_value(blockers)}"))
        lines.extend(_invocation_detail_lines(status))
    return lines


def _upgrade_rows(projects: Sequence[Mapping[str, Any]], *, nested: bool) -> list[tuple[Any, ...]]:
    rows = []
    for project in projects:
        status = _upgrade_status(project, nested=nested)
        rows.append(
            (
                project.get("project_id"),
                status.get("phase"),
                status.get("state"),
                _progress_summary(status),
                status.get("pending"),
                status.get("admission_blocked"),
                status.get("blockers"),
            )
        )
    return rows


def _render_upgrade_registry(result: Mapping[str, Any], _presentation: Mapping[str, object]) -> str:
    aggregate_state = result.get("aggregate_state", "pending" if result.get("projects") else "complete")
    summary = _details(
        (
            ("Installed qqtools", result.get("installed_version")),
            ("Action", result.get("action")),
            ("Outcome", result.get("outcome")),
            ("Reason", result.get("reason")),
            ("Next action", result.get("next_action")),
        )
    )
    lines = [item for item in (summary, f"Upgrade state: {aggregate_state}") if item]
    lines.extend(_invocation_detail_lines(result))
    inaccessible = result.get("inaccessible_projects", ())
    if inaccessible:
        lines.append("Inaccessible Projects:")
        for item in inaccessible:
            upgrade = item.get("upgrade", item)
            reason = item.get("reason") or ", ".join(upgrade.get("blockers", ()))
            lines.append(f"- {item.get('project_id')}: {reason}")
    projects = result["projects"]
    if not projects:
        lines.append("No registered Projects." if not inaccessible else "No accessible Projects.")
        return "\n".join(lines)
    lines.append(_upgrade_table(projects, nested=True))
    for project in projects:
        logs = _upgrade_status(project, nested=True).get("attempt_logs")
        if logs:
            lines.append(
                f"{project.get('project_id')} Attempt logs: {logs.get('state')} {logs.get('reason', '')}".rstrip()
            )

    lines.extend(_upgrade_detail_lines(projects, nested=True))
    return "\n".join(lines)


def _render_upgrade_advance(result: Mapping[str, Any], _presentation: Mapping[str, object]) -> str:
    aggregate_state = result.get("aggregate_state", "pending" if result.get("projects") else "complete")
    summary = _details(
        (
            ("Action", result.get("action")),
            ("Outcome", result.get("outcome")),
            ("Reason", result.get("reason")),
            ("Slices", result.get("slices")),
            ("Remaining Projects", result.get("pending_project_ids")),
            ("Worker", result.get("worker_state")),
            ("Next action", result.get("next_action")),
        )
    )
    lines = [item for item in (summary, f"Upgrade state: {aggregate_state}") if item]
    lines.extend(_invocation_detail_lines(result))
    inaccessible = result.get("inaccessible_projects", ())
    for item in inaccessible:
        lines.append(f"Inaccessible: {item.get('project_id')}: {item.get('error') or item.get('reason')}")
    if not result["projects"]:
        lines.append(
            "No registered Project has a pending migration slice. Check upgrade status for data readiness."
            if result.get("all_roots_complete")
            else "No Projects advanced."
        )
        return "\n".join(lines)
    lines.append(_upgrade_table(result["projects"], nested=False))
    lines.extend(_upgrade_detail_lines(result["projects"], nested=False))
    return "\n".join(lines)


def _validate_bounded_text(value: Any, label: str) -> None:
    if not isinstance(value, str) or not value or len(value) > 256 or "\n" in value or "\r" in value:
        raise ValueError(f"{label} must be a non-empty single-line string of at most 256 characters")


def _validate_invocation(value: Any, label: str) -> None:
    invocation = _mapping(value, label)
    for key in ("slice_committed", "contended_lock", "next_probe_at", "observed_progress", "delta"):
        _required(invocation, key, label)
    _required_bool(invocation, "slice_committed", label)
    _required_bool(invocation, "observed_progress", label)
    lock = invocation["contended_lock"]
    if lock not in {None, "upgrade", "schema"}:
        raise ValueError(f"{label}.contended_lock must be null, 'upgrade', or 'schema'")
    if invocation["next_probe_at"] is not None and not isinstance(invocation["next_probe_at"], str):
        raise TypeError(f"{label}.next_probe_at must be a string or null")
    delta = invocation["delta"]
    if delta is None:
        return
    if invocation["slice_committed"] is not True:
        raise ValueError(f"{label}.delta is only valid when slice_committed is true")
    delta = _mapping(delta, f"{label}.delta")
    for key in ("kind", "stage", "unit", "before", "after", "total"):
        _required(delta, key, f"{label}.delta")
    if delta["kind"] not in {"units", "bytes"}:
        raise ValueError(f"{label}.delta.kind must be 'units' or 'bytes'")
    _validate_bounded_text(delta["stage"], f"{label}.delta.stage")
    _validate_bounded_text(delta["unit"], f"{label}.delta.unit")
    for key in ("before", "after"):
        number = _required_int(delta, key, f"{label}.delta")
        if number < 0:
            raise ValueError(f"{label}.delta.{key} must be non-negative")
    total = delta["total"]
    if total is not None:
        if type(total) is not int or total < 0:
            raise ValueError(f"{label}.delta.total must be a non-negative integer or null")
    for key in ("item_kind", "item_id"):
        if key in delta and delta[key] is not None:
            _validate_bounded_text(delta[key], f"{label}.delta.{key}")


def _validate_optional_upgrade_fields(value: Mapping[str, Any], label: str) -> None:
    progress = value.get("progress")
    if progress is not None:
        try:
            validate_progress(progress)
        except (KeyError, TypeError, ValueError) as exc:
            raise type(exc)(f"{label}.progress: {exc}") from exc
    if "invocation" in value and value["invocation"] is not None:
        _validate_invocation(value["invocation"], f"{label}.invocation")


def _render_upgrade_project(result: Mapping[str, Any], _presentation: Mapping[str, object]) -> str:
    rendered = _operation(
        result.get("action", "upgrade"),
        result.get("outcome", result.get("state", result.get("aggregate_state", "completed"))),
        (
            ("Installed qqtools", result.get("installed_version")),
            ("Project", result.get("project_id")),
            ("Root health", result.get("root_state")),
            ("State", result.get("state")),
            ("Phase", result.get("phase")),
            ("Progress", _progress_summary(result)),
            ("Pending", result.get("pending")),
            ("Admission blocked", result.get("admission_blocked")),
            ("Attempt logs", result.get("attempt_logs")),
            ("Blockers", result.get("blockers")),
            ("Reason", result.get("reason")),
            ("Next action", result.get("next_action")),
        ),
    )
    detail_lines = _progress_detail_lines(result.get("project_id"), result)
    detail_lines.extend(_invocation_detail_lines(result))
    return "\n".join([item for item in (rendered, *detail_lines) if item])


def _render_upgrade_repair(result: Mapping[str, Any], presentation: Mapping[str, object]) -> str:
    return _operation(
        result.get("action", presentation.get("action", "upgrade-repair")),
        result.get("outcome", result["state"]),
        (
            ("Repair ID", result["repair_id"]),
            ("Target", result["target"]),
            ("Reason", result.get("error")),
            ("Next action", result.get("next_action")),
        ),
    )


def _admin_work_options(presentation: Mapping[str, object]) -> tuple[str, ...]:
    max_items = presentation.get("max_work_items")
    return ("--max-work-items", str(max_items)) if max_items not in (None, 64) else ()


def _render_doctor(result: Mapping[str, Any], presentation: Mapping[str, object]) -> str:
    project = presentation.get("project_path")
    if project is None and (command := result.get("repair_command") or result.get("next_action")):
        argv = shlex.split(command)
        if "--project" in argv:
            project = argv[argv.index("--project") + 1]
    display_project = encode_display_text(project) if isinstance(project, str) else None
    locator = ("--project", project) if isinstance(project, str) else ()
    work = _admin_work_options(presentation)
    strict = ("--strict",) if presentation.get("strict") else ()
    repair = ("admin", "repair", *locator, *work, *strict)
    if "repaired" in result or "blocked" in result:
        target = f" for {display_project}" if display_project is not None else ""
        repaired = result.get("repaired_count", len(result.get("repaired", ())))
        blocked = result.get("blocked_count", len(result.get("blocked", ())))
        counts = f"{repaired} repair actions, {blocked} blocked"
        if blocked or result.get("outcome") == "blocked":
            lines = [
                f"Repair blocked{target} ({counts}).",
                "Inspect the recorded intervention before retrying with --retry-intervention.",
            ]
            next_action = (*repair, "--json")
        elif result.get("complete") is False:
            lines = [f"Repair partial{target} ({counts}).", "Rerun to continue the remaining work in the next slice."]
            next_action = repair
        else:
            lines = [f"Repair complete{target} ({counts})."]
            next_action = ("project", "status", "-p", project) if locator else ()
        if locator and next_action:
            lines.append(f"Next: {format_runtime_action(next_action, presentation)}")
        return "\n".join(lines)
    if "healthy" not in result and "complete" not in result:
        return _render_named_operation(result, "doctor")

    issues = result.get("issues", ())
    checked = result.get("tasks_checked", 0)
    count = len(issues)
    if result.get("healthy"):
        state = "healthy"
    else:
        state = f"{count} {'issue' if count == 1 else 'issues'} found"
        if not result.get("complete"):
            state += " so far"
    width = presentation.get("terminal_width", 80)
    heading = f"Project check: {display_project}" if display_project is not None else "Project check"
    lines = textwrap.wrap(
        f"{heading} — {state} ({checked} {'task' if checked == 1 else 'tasks'} checked).",
        width=width,
        break_long_words=False,
        break_on_hyphens=False,
    )
    if not result.get("complete"):
        lines.append("The check is incomplete.")
    for issue in issues[:5]:
        severity = encode_display_text(str(issue["severity"]))
        code = encode_display_text(str(issue["code"]))
        lines.append(f"  [{severity}] {code}")
        detail = " · ".join(encode_display_text(str(issue[key])) for key in ("path", "message") if issue.get(key))
        lines.extend(
            textwrap.wrap(
                detail,
                width=width,
                initial_indent="    ",
                subsequent_indent="    ",
                break_long_words=False,
                break_on_hyphens=False,
            )
        )
    if count > 5:
        lines.append(f"  {count - 5} more issues in the JSON report.")
    if not result.get("healthy") and locator:
        check = ("admin", "check", *locator, *work, *strict, "--json")
        lines.extend(f"Next: {format_runtime_action(action, presentation)}" for action in (repair, check))
    return "\n".join(lines)


def _render_clean(result: Mapping[str, Any], presentation: Mapping[str, object]) -> str:
    candidates = result["candidates"]
    skipped = result["skipped"]
    blockers = set(result.get("blocked_task_ids", ())) | set(skipped)
    operations = result.get("operations", {})
    removed = result.get("removed_task_ids", ())
    pending = result.get("pending_task_ids", ())
    if result["dry_run"]:
        eligible = [task_id for task_id in candidates if task_id not in blockers]
        lines = [
            f"Dry run — {len(eligible)} eligible {'candidate' if len(eligible) == 1 else 'candidates'}, "
            f"{len(blockers)} blocked. No metadata deleted."
        ]
        waiver_preview = result.get("waiver_preview")
        for task_id in eligible:
            lines.append(f"  eligible  {encode_display_text(task_id)}")
            task_waivers = waiver_preview.get(task_id) if isinstance(waiver_preview, Mapping) else None
            if isinstance(task_waivers, Mapping):
                for machine, reason in task_waivers.items():
                    lines.append(f"    waive {encode_display_text(str(machine))} ({encode_display_text(str(reason))})")
    else:
        eligible = []
        removed_count = result.get("removed_count", len(removed))
        pending_count = result.get("pending_count", len(pending))
        lines = [f"Cleanup — {removed_count} removed, {pending_count} pending, {len(blockers)} blocked."]
        if not result.get("deletion_performed", bool(result["removed"] or removed)):
            lines.append("No metadata deleted.")
        lines.extend(f"  removed   {encode_display_text(task_id)}" for task_id in removed)
        lines.extend(f"  pending   {encode_display_text(task_id)}" for task_id in pending)
    for task_id in sorted(blockers):
        lines.append(f"  blocked   {encode_display_text(task_id)}")
        lines.extend(f"    {encode_display_text(reason)}" for reason in skipped.get(task_id, ()))
    for task_id, operation in operations.items():
        if not isinstance(operation, Mapping):
            continue
        lines.append(f"  {encode_display_text(task_id)} · {str(operation.get('state', 'unknown')).replace('_', ' ')}")
        waived = operation.get("waived_machines")
        if isinstance(waived, Mapping) and waived:
            formatted_waivers = ", ".join(
                f"{encode_display_text(str(machine))} ({encode_display_text(str(reason))})"
                for machine, reason in waived.items()
            )
            lines.append(f"    Waived acknowledgement from {formatted_waivers}")
        if machines := operation.get("pending_machines"):
            lines.append(f"    Awaiting acknowledgement from {', '.join(map(encode_display_text, machines))}")
        lines.extend(f"    {encode_display_text(reason)}" for reason in operation.get("blockers", ()))
        if command := operation.get("follow_up_command"):
            lines.append(f"    Follow-up: {format_runtime_action(shlex.split(command)[1:], presentation)}")
    if eligible and isinstance(project := presentation.get("project_path"), str):
        options = presentation.get("clean_options", ())
        apply = ("admin", "clean", "--project", project, *options, *_admin_work_options(presentation))
        lines.append(f"Next: {format_runtime_action(apply, presentation)}")
    return "\n".join(lines)


def _render_operation(result: Mapping[str, Any], _presentation: Mapping[str, object]) -> str:
    return _details(
        (
            ("Reference", result.get("reference")),
            ("Kind", result.get("kind")),
            ("Operation ID", result.get("operation_id")),
            ("Target", result.get("target")),
            ("State", result.get("state")),
            ("Outcome", result.get("lifecycle_outcome", result.get("outcome"))),
            ("Progress", result.get("progress")),
            ("Blockers", result.get("blockers")),
            ("Pending machines", result.get("pending_machines")),
            ("Created", result.get("created_at")),
            ("Updated", result.get("updated_at")),
            ("Completed", result.get("completed_at")),
            ("Next action", result.get("next_action")),
            ("Error", result.get("error")),
        )
    )


def _validate_upgrade_registry(result: Any) -> None:
    value = _mapping(result, "upgrade-registry-status payload")
    projects = _required_sequence(value, "projects", "upgrade-registry-status payload")
    if "inaccessible_projects" in value:
        _sequence(value["inaccessible_projects"], "upgrade-registry-status payload.inaccessible_projects")
    for index, project in enumerate(projects):
        item = _mapping(project, f"upgrade-registry-status payload.projects[{index}]")
        _required(item, "project_id", f"upgrade-registry-status payload.projects[{index}]")
        status = _required_mapping(item, "upgrade", f"upgrade-registry-status payload.projects[{index}]")
        for key in ("phase", "state", "pending", "admission_blocked", "blockers"):
            _required(status, key, f"upgrade-registry-status payload.projects[{index}].upgrade")
        _required_bool(status, "pending", f"upgrade-registry-status payload.projects[{index}].upgrade")
        _required_bool(status, "admission_blocked", f"upgrade-registry-status payload.projects[{index}].upgrade")
        _sequence(status["blockers"], f"upgrade-registry-status payload.projects[{index}].upgrade.blockers")
        _validate_optional_upgrade_fields(status, f"upgrade-registry-status payload.projects[{index}].upgrade")
    for index, project in enumerate(value.get("inaccessible_projects", ())):
        if not isinstance(project, Mapping):
            continue
        status = project.get("upgrade", project)
        if isinstance(status, Mapping):
            _validate_optional_upgrade_fields(status, f"upgrade-registry-status payload.inaccessible_projects[{index}]")
    if "invocation" in value and value["invocation"] is not None:
        _validate_invocation(value["invocation"], "upgrade-registry-status payload.invocation")


def _validate_upgrade_advance(result: Any) -> None:
    value = _mapping(result, "upgrade-advance payload")
    projects = _required_sequence(value, "projects", "upgrade-advance payload")
    if "inaccessible_projects" in value:
        _sequence(value["inaccessible_projects"], "upgrade-advance payload.inaccessible_projects")
    for index, project in enumerate(projects):
        item = _mapping(project, f"upgrade-advance payload.projects[{index}]")
        _required(item, "project_id", f"upgrade-advance payload.projects[{index}]")
        for key in ("phase", "state", "pending", "admission_blocked", "blockers"):
            _required(item, key, f"upgrade-advance payload.projects[{index}]")
        _required_bool(item, "pending", f"upgrade-advance payload.projects[{index}]")
        _required_bool(item, "admission_blocked", f"upgrade-advance payload.projects[{index}]")
        _sequence(item["blockers"], f"upgrade-advance payload.projects[{index}].blockers")
        _validate_optional_upgrade_fields(item, f"upgrade-advance payload.projects[{index}]")
    if "invocation" in value and value["invocation"] is not None:
        _validate_invocation(value["invocation"], "upgrade-advance payload.invocation")


def _validate_upgrade_project(result: Any) -> None:
    value = _mapping(result, "upgrade-project payload")
    for key in ("project_id", "phase", "state", "pending", "admission_blocked", "blockers"):
        _required(value, key, "upgrade-project payload")
    _required_bool(value, "pending", "upgrade-project payload")
    _required_bool(value, "admission_blocked", "upgrade-project payload")
    _sequence(value["blockers"], "upgrade-project payload.blockers")
    _validate_optional_upgrade_fields(value, "upgrade-project payload")


def _validate_upgrade_repair(result: Any) -> None:
    value = _mapping(result, "upgrade-repair payload")
    for key in ("repair_id", "target", "state"):
        _required(value, key, "upgrade-repair payload")


def _validate_doctor_verify(result: Any) -> None:
    value = _mapping(result, "doctor-verify payload")
    for key in ("schema_version", "tasks_checked", "issues", "complete", "healthy"):
        _required(value, key, "doctor-verify payload")
    _sequence(value["issues"], "doctor-verify payload.issues")


def _validate_doctor_repair(result: Any) -> None:
    value = _mapping(result, "doctor-repair payload")
    # Older in-process callers may still construct the pre-resumable payload.
    # The CLI producer always emits the additive contract below.
    if "complete" not in value:
        for key in ("repaired", "blocked", "message"):
            _required(value, key, "doctor-repair payload")
        _sequence(value["repaired"], "doctor-repair payload.repaired")
        _sequence(value["blocked"], "doctor-repair payload.blocked")
        return
    for key in (
        "repaired",
        "blocked",
        "message",
        "complete",
        "scope",
        "budget",
        "phase",
        "cursor",
        "deferred_phases",
        "deferred_phase_count",
        "next_due_at",
        "remaining_work",
    ):
        _required(value, key, "doctor-repair payload")
    _sequence(value["repaired"], "doctor-repair payload.repaired")
    _sequence(value["blocked"], "doctor-repair payload.blocked")
    _required_bool(value, "complete", "doctor-repair payload")
    scope = _required_mapping(value, "scope", "doctor-repair payload")
    for key in ("kind", "capture_id", "work_generation"):
        _required(scope, key, "doctor-repair payload.scope")
    if scope["kind"] != "full_audit":
        raise ValueError("doctor-repair payload.scope.kind must be 'full_audit'")
    for key in ("capture_id", "work_generation"):
        if scope[key] is not None and (not isinstance(scope[key], str) or not scope[key]):
            raise TypeError(f"doctor-repair payload.scope.{key} must be a non-empty string or null")
    budget = _required_mapping(value, "budget", "doctor-repair payload")
    for key in (
        "semantic_items_consumed",
        "operations_consumed",
        "elapsed_ms",
        "semantic_items_remaining",
        "operations_remaining",
    ):
        _required_int(budget, key, "doctor-repair payload.budget")
    exhaustion_reason = _required(budget, "exhaustion_reason", "doctor-repair payload.budget")
    if exhaustion_reason not in {None, "semantic_items", "operations", "deadline"}:
        raise ValueError("doctor-repair payload.budget.exhaustion_reason is invalid")
    if not isinstance(value["phase"], str) or not value["phase"]:
        raise TypeError("doctor-repair payload.phase must be a non-empty string")
    _required_mapping(value, "cursor", "doctor-repair payload")
    deferred = _required_sequence(value, "deferred_phases", "doctor-repair payload")
    if not all(isinstance(phase, str) and phase for phase in deferred):
        raise TypeError("doctor-repair payload.deferred_phases must contain non-empty strings")
    deferred_count = _required_int(value, "deferred_phase_count", "doctor-repair payload")
    if deferred_count < len(deferred):
        raise ValueError("doctor-repair payload.deferred_phase_count is smaller than its detail list")
    if value["next_due_at"] is not None and not isinstance(value["next_due_at"], str):
        raise TypeError("doctor-repair payload.next_due_at must be a string or null")


def _validate_clean(result: Any) -> None:
    value = _mapping(result, "clean payload")
    for key in ("dry_run", "candidates", "removed", "skipped"):
        _required(value, key, "clean payload")
    _required_bool(value, "dry_run", "clean payload")
    _sequence(value["candidates"], "clean payload.candidates")
    _sequence(value["removed"], "clean payload.removed")
    _mapping(value["skipped"], "clean payload.skipped")
    if "waived_unregistered_machines" in value:
        _sequence(value["waived_unregistered_machines"], "clean payload.waived_unregistered_machines")
    if "waiver_preview" in value:
        preview = _mapping(value["waiver_preview"], "clean payload.waiver_preview")
        for task_id, waivers in preview.items():
            _mapping(waivers, f"clean payload.waiver_preview[{task_id}]")


def _validate_operation(result: Any) -> None:
    value = _mapping(result, "operation payload")
    for key in ("reference", "kind", "operation_id", "outcome", "error"):
        _required(value, key, "operation payload")


def _validate_offline_migration(result: Any) -> None:
    value = _mapping(result, "offline-migration payload")
    for key in ("project", "dry_run", "state", "blocker", "renames", "phase"):
        _required(value, key, "offline-migration payload")
    _required_bool(value, "dry_run", "offline-migration payload")


def _offline_migration_warnings(result: Mapping[str, Any]) -> list[str]:
    lines = []
    for check in result.get("checks", ()):
        warnings = check["details"].get("warnings")
        if warnings:
            lines.append(f"  [warning]     {check['category']} ({warnings['count']}): {warnings['reason']}")
            lines.extend(
                f"                {encode_display_text(example['path'])}: {encode_display_text(example['reason'])}"
                for example in warnings["examples"]
            )
    return lines


def _render_offline_migration(result: Mapping[str, Any], presentation: Mapping[str, object]) -> str:
    project = str(result["project"])
    display_project = encode_display_text(project)
    dry_run = bool(result["dry_run"])
    state = str(result["state"])
    renames = result.get("renames")
    phase = result.get("phase")
    blocker = result.get("blocker")
    dry_run_options = ("--dry-run",)
    apply_options = ("--exclusive-storage", "--machines-drained")
    path_operand = ("--", project) if project.startswith("-") else (project,)
    options = dry_run_options if state == "blocked" and not phase else apply_options
    migrate_args = (*options, *path_operand) if project.startswith("-") else (*path_operand, *options)
    migrate_cmd = format_action(("admin", "migrate", *migrate_args), presentation)
    stripped = project.rstrip("/")
    control_root = stripped if stripped == ".qexp" or stripped.endswith("/.qexp") else f"{stripped}/.qexp"
    warnings = _offline_migration_warnings(result)
    if state == "blocked":
        mode = "Migration dry run" if dry_run else "Migration"
        lines = [
            f"{mode} for {display_project} (schema 6 -> 1.4.0 schema 7)",
            f"  [blocked]     {blocker}",
            *(
                f"  [{check['status'].replace('_', ' ')}] {check['category']}: {check['reason']} "
                f"{json.dumps({key: value for key, value in check['details'].items() if key != 'warnings'}, ensure_ascii=False)}"
                for check in result.get("checks", ())
                if check["status"] != "warning"
            ),
            *warnings,
            *(["  [not checked] downstream checks after the blocker were not run"] if not result.get("checks") else []),
            "  [manual]      confirm all remote machines are drained and storage write access is exclusive",
            "",
            "Cannot apply yet (blocked).",
            "Keep storage exclusive and machines drained while resolving the blocker."
            if phase
            else "Resolve the blocker before repeating the dry run.",
            f"Next: {migrate_cmd}",
        ]
        return "\n".join(lines)
    if state == "current":
        locator = (f"--project={project}",) if project.startswith("-") else ("-p", project)
        command = format_action(("ps", *locator), presentation)
        return f"Project at {display_project} is already on 1.4.0 format (schema 7).\nNext: {command}"
    if state == "interrupted":
        phase_label = phase or "fenced"
        return "\n".join(
            (
                f"Migration dry run for {display_project} (interrupted cutover at phase: {phase_label})",
                f"  [verified]    migration fence detected (phase: {phase_label})",
                *warnings,
                "  [manual]      keep exclusive storage access and drained machines until cutover finishes",
                "",
                "Interrupted migration can be resumed safely.",
                f"Next: {migrate_cmd}",
            )
        )
    if state == "ready":
        count_text = (
            f"{renames} tasks ready for compact-ID rename" if renames is not None else "task inventory verified"
        )
        return "\n".join(
            (
                f"Migration dry run for {display_project} (schema 6 -> 1.4.0 schema 7)",
                "  [verified]    storage layout, local drain, and registration reservations clear",
                "  [verified]    1.3.35 bridge complete",
                f"  [verified]    {count_text} (rename map will be saved)",
                *warnings,
                "  [manual]      confirm all remote machines are drained and storage write access is exclusive",
                "",
                "Ready to apply once remote drain and exclusive storage are enforced.",
                f"Next: {migrate_cmd}",
            )
        )
    count_text = f": {renames} tasks renamed" if renames is not None else ""
    register = format_action(("project", "register", *path_operand), presentation)
    enable = format_action(("project", "enable", *path_operand), presentation)
    return "\n".join(
        (
            f"Migrated {display_project} to 1.4.0 format (schema 7){count_text}.",
            f"Rename map: {encode_display_text(control_root)}/upgrades/task-id-v140/rename_map.json",
            *warnings,
            "Restore storage access before enrolling the project.",
            f"Next: {register}",
            f"If already enrolled but disabled: {enable}",
        )
    )


CONTRACTS = {
    OutputKind.UPGRADE_REGISTRY_STATUS: OutputContract(_validate_upgrade_registry, _render_upgrade_registry),
    OutputKind.UPGRADE_ADVANCE: OutputContract(_validate_upgrade_advance, _render_upgrade_advance),
    OutputKind.UPGRADE_PROJECT: OutputContract(_validate_upgrade_project, _render_upgrade_project),
    OutputKind.UPGRADE_REPAIR: OutputContract(_validate_upgrade_repair, _render_upgrade_repair),
    OutputKind.OFFLINE_MIGRATION: OutputContract(_validate_offline_migration, _render_offline_migration),
    OutputKind.DOCTOR_VERIFY: OutputContract(_validate_doctor_verify, _render_doctor),
    OutputKind.DOCTOR_REPAIR: OutputContract(_validate_doctor_repair, _render_doctor),
    OutputKind.CLEAN: OutputContract(_validate_clean, _render_clean),
    OutputKind.OPERATION: OutputContract(_validate_operation, _render_operation),
}

__all__ = ["CONTRACTS", "_validate_upgrade_registry"]
