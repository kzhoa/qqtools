"""Pure Group-family output contracts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .core import OutputContract, OutputKind
from .primitives import (
    _display_width,
    _format_bounded_list,
    _mapping,
    _operation,
    _queue_summary,
    _required,
    _required_mapping,
    _required_sequence,
    _section,
    _sequence,
    _table,
    _task_summary,
    _value,
    format_continuation,
)
from .style import style_bold, style_continuation, style_dim, style_lines, style_padded_state, style_state

_MAX_GROUP_PROGRESS_POLICY_REVISION = (1 << 63) - 1
_GROUP_PROGRESS_POLICY_FIELDS = frozenset({"live_progress", "revision", "source", "applies_to", "group_identity"})
_GROUP_IDENTITY_FIELDS = frozenset({"name", "created_at", "creation_operation_id"})


def _validate_group_progress_policy(result: Any) -> None:
    label = "group-progress-policy payload"
    if type(result) is not dict:
        raise TypeError(f"{label} must be a dictionary")
    fields = frozenset(result)
    if fields not in {_GROUP_PROGRESS_POLICY_FIELDS, _GROUP_PROGRESS_POLICY_FIELDS | {"diagnostic"}}:
        raise ValueError(f"{label} must contain the policy fields and optional diagnostic")

    live_progress = result["live_progress"]
    if type(live_progress) is not bool:
        raise TypeError(f"{label}.live_progress must be a boolean")

    revision = result["revision"]
    if type(revision) is not int or not 0 <= revision <= _MAX_GROUP_PROGRESS_POLICY_REVISION:
        raise ValueError(f"{label}.revision must be a non-negative signed-64-bit integer")

    source = result["source"]
    if type(source) is not str or source not in {"default", "configured"}:
        raise ValueError(f"{label}.source must be 'default' or 'configured'")

    applies_to = result["applies_to"]
    if type(applies_to) is not str or applies_to != "new_submissions":
        raise ValueError(f"{label}.applies_to must be 'new_submissions'")

    identity = result["group_identity"]
    if type(identity) is not dict or set(identity) != _GROUP_IDENTITY_FIELDS:
        raise ValueError(f"{label}.group_identity must contain exactly name, created_at, and creation_operation_id")
    for key in ("name", "created_at"):
        value = identity[key]
        if type(value) is not str or not value:
            raise ValueError(f"{label}.group_identity.{key} must be a non-empty string")
    creation_operation_id = identity["creation_operation_id"]
    if creation_operation_id is not None and (type(creation_operation_id) is not str or not creation_operation_id):
        raise ValueError(f"{label}.group_identity.creation_operation_id must be a non-empty string or null")

    if "diagnostic" in result:
        diagnostic = result["diagnostic"]
        if type(diagnostic) is not str or len(diagnostic) > 160:
            raise ValueError(f"{label}.diagnostic must be a string of at most 160 characters")


def _render_group_progress_policy(result: Mapping[str, Any], _presentation: Mapping[str, object]) -> str:
    identity = result["group_identity"]
    identity_text = ", ".join(
        f"{key}={_value(identity[key])}" for key in ("name", "created_at", "creation_operation_id")
    )
    lines = [
        f"Live progress: {_value(result['live_progress'])}",
        f"Revision: {result['revision']}",
        f"Source: {result['source']}",
        f"Applies to: {result['applies_to']}",
        f"Group identity: {identity_text}",
    ]
    if "diagnostic" in result:
        lines.append(f"Diagnostic: {result['diagnostic']}")
    return "\n".join(lines)


def _group_values(result: Mapping[str, Any], presentation: Mapping[str, object]) -> tuple[Any, ...]:
    group = result.get("group", {})
    name = group.get("name") or result.get("name") or presentation.get("name")
    worker_set = group.get("worker_set", {})
    workers = (
        ", ".join(
            (f"{machine}={worker.get('state')}" if worker.get("state") not in {None, "active"} else machine)
            for machine, worker in sorted(worker_set.items())
            if isinstance(worker, Mapping)
        )
        if isinstance(worker_set, Mapping)
        else None
    )
    if isinstance(worker_set, Mapping) and not worker_set:
        workers = "none"
    raw_tasks = result.get("tasks")
    if isinstance(raw_tasks, Sequence) and not isinstance(raw_tasks, (str, bytes)):
        task_values = [item for item in raw_tasks if isinstance(item, Mapping)]
        task_summary = _task_summary(task_values, group=name)
        queue_summary = _queue_summary(task_values, name)
    else:
        task_summary = result.get("task_summary", "—")
        queue_summary = result.get("queue_summary", "—")
    return (
        name,
        group.get("dispatch_state"),
        workers,
        task_summary,
        queue_summary,
        group.get("pending_submission_commit"),
        group.get("reason") or result.get("reason"),
    )


def _group_fields(result: Mapping[str, Any], presentation: Mapping[str, object]) -> tuple[tuple[str, Any], ...]:
    labels = (
        "Group",
        "Dispatch",
        "Workers",
        "Task summary",
        "Queue summary",
        "Control operation",
        "Reason",
    )
    return tuple(zip(labels, _group_values(result, presentation), strict=True))


def _render_group_list(result: Mapping[str, Any], presentation: Mapping[str, object]) -> str:
    color = bool(presentation.get("color", False))
    width = int(presentation.get("terminal_width") or 120)
    has_more = result["next_cursor"] is not None
    rows = []
    for item in result["items"]:
        name, dispatch, workers, task_summary, _, control_operation, reason = _group_values(item, {})
        rows.append((name, dispatch, workers, task_summary, control_operation, reason))
    rendered = _table(
        ("Group", "Dispatch", "Workers", "Task summary", "Control operation", "Reason"),
        rows,
        prune_empty=True,
        value_formatter=lambda v: "—" if v is None or v == "-" else _value(v),
        empty_message="No Groups matched in this slice." if has_more else "No Groups.",
        cell_styler=(
            lambda idx, val, padded: (
                style_padded_state(val, _display_width(padded), color=color) if idx == 1 else padded
            )
        ),
        divider_styler=(lambda line: style_dim(line, color=color)),
    )
    lines = [rendered]
    if has_more:
        lines.append(style_dim(f"Stop reason: {result['stop_reason']}", color=color))
    command = presentation.get("continuation_command")
    if command is not None:
        lines.append(style_continuation(format_continuation(command, width=width), color=color))
    return "\n".join(lines)


def _render_group_show(result: Mapping[str, Any], presentation: Mapping[str, object]) -> str:
    color = bool(presentation.get("color", False))
    group = result.get("group", {})
    group = group if isinstance(group, Mapping) else {}
    worker_set = group.get("worker_set", {})
    abnormal_workers = (
        [
            f"{machine}={worker.get('state')}"
            for machine, worker in sorted(worker_set.items())
            if isinstance(worker, Mapping) and worker.get("state") not in {None, "active"}
        ]
        if isinstance(worker_set, Mapping)
        else []
    )
    dispatch = group.get("dispatch_state")
    styled_dispatch = style_state(str(dispatch), color=color) if dispatch is not None else None
    attention = (
        ("Dispatch", styled_dispatch if dispatch not in {None, "active"} else None),
        ("Workers", abnormal_workers),
        ("Reason", group.get("reason") or result.get("reason")),
    )
    cancellation = result.get("cancellation_operation")
    worker_control = result.get("worker_control")
    operations = (
        (
            "Cancellation",
            f"{cancellation.get('operation_id')} ({cancellation.get('state')})"
            if isinstance(cancellation, Mapping)
            else None,
        ),
        (
            "Worker control",
            (
                f"{worker_control.get('operation_id')} ({worker_control.get('state')}; "
                f"{worker_control.get('machine_name')})"
            )
            if isinstance(worker_control, Mapping)
            else None,
        ),
    )
    values = dict(_group_fields(result, presentation))
    sections = [
        _section(style_bold("Group", color=color), (("Name", values["Group"]), ("Dispatch", styled_dispatch))),
        _section(style_bold("Attention required", color=color), attention),
        _section(
            style_bold("Current workload", color=color),
            (
                ("Workers", values["Workers"]),
                ("Task summary", values["Task summary"]),
                ("Queue summary", values["Queue summary"]),
                ("Control operation", values["Control operation"]),
            ),
        ),
        _section(style_bold("Recent operations", color=color), operations),
    ]
    return "\n\n".join(section for section in sections if section)


def _render_group_operation(result: Mapping[str, Any], presentation: Mapping[str, object]) -> str:
    color = bool(presentation.get("color", False))
    group_value = result.get("group", {})
    group = group_value if isinstance(group_value, Mapping) else {}
    action = result.get("action", presentation.get("action", "group"))
    status = result.get("outcome", result.get("status", group.get("dispatch_state")))
    return style_lines(
        _operation(
            str(action).replace("_", " "),
            str(status).replace("_", " ") if status is not None else None,
            (
                ("Group", group.get("name") or result.get("name") or presentation.get("name")),
                ("Worker machine", result.get("worker_machine")),
                ("Worker state", result.get("worker_state")),
                ("Scheduling role", result.get("scheduling_role")),
                (
                    "GPU limit",
                    "unlimited"
                    if "gpu_limit_gpus" in result and result.get("gpu_limit_gpus") is None
                    else result.get("gpu_limit_gpus"),
                ),
                ("Operation state", result.get("status")),
                ("Task IDs", result.get("task_ids")),
                ("Pending machines", result.get("pending_machines")),
                ("Blockers", result.get("blockers")),
                ("Reason", result.get("reason")),
                ("Operation reference", result.get("operation_reference")),
                ("Next", result.get("follow_up_command")),
            ),
        ),
        color=color,
    )


def _render_group_retry(result: Mapping[str, Any], presentation: Mapping[str, object]) -> str:
    color = bool(presentation.get("color", False))
    count = result["retried_count"]
    if count == 0 and not any(result["skipped"].values()):
        return f"Group retry: no change\nGroup: {result['group']}\nNo eligible failed Tasks."
    skipped = result["skipped"]
    lines = [
        f"Group retry: {str(result['outcome']).replace('_', ' ')}",
        f"Group: {result['group']}",
        f"Retried: {count}",
        f"Task IDs: {_format_bounded_list(result['retried_task_ids'], limit=10)}",
        f"Blocked: {len(skipped['blocked'])}",
        f"Orphaned: {len(skipped['orphaned'])}",
        f"Other skipped: {len(skipped['other'])}",
    ]
    if result.get("follow_up_command"):
        lines.append(f"Next: {result['follow_up_command']}")
    return style_lines("\n".join(lines), color=color)


def _render_group_machines(result: Mapping[str, Any], presentation: Mapping[str, object]) -> str:
    color = bool(presentation.get("color", False))
    return _table(
        ("Machine", "Role", "GPU usage", "GPU limit", "State", "Agent"),
        [
            (
                item.get("machine_name"),
                item.get("scheduling_role"),
                item.get("gpu_usage") if item.get("gpu_usage") is not None else "—",
                item.get("gpu_limit_gpus") if item.get("gpu_limit_gpus") is not None else "unlimited",
                item.get("state"),
                item.get("agent"),
            )
            for item in result["machines"]
        ],
        empty_message="No Workers.",
        cell_styler=(
            lambda idx, val, padded: (
                style_padded_state(val, _display_width(padded), color=color) if idx == 4 else padded
            )
        ),
        divider_styler=(lambda line: style_dim(line, color=color)),
    )


def _validate_group_record(value: Any, label: str) -> None:
    group_value = _mapping(value, label)
    group = _required_mapping(group_value, "group", label)
    _required(group, "name", f"{label}.group")
    _required_mapping(group, "worker_set", f"{label}.group")
    _required(group, "dispatch_state", f"{label}.group")


def _validate_group_list(result: Any) -> None:
    page = _mapping(result, "group-list payload")
    groups = _required_sequence(page, "items", "group-list payload")
    for index, item in enumerate(groups):
        _validate_group_record(item, f"group-list payload[{index}]")
    cursor = _required(page, "next_cursor", "group-list payload")
    if cursor is not None and not isinstance(cursor, str):
        raise TypeError("group-list payload.next_cursor must be a string or null")
    if _required(page, "consistency", "group-list payload") != "live":
        raise ValueError("group-list payload.consistency must be live")
    if _required(page, "stop_reason", "group-list payload") not in {"page_full", "budget_exhausted", "exhausted"}:
        raise ValueError("group-list payload.stop_reason must be page_full, budget_exhausted, or exhausted")


def _validate_group_show(result: Any) -> None:
    _validate_group_record(result, "group-show payload")


def _validate_group_operation(result: Any) -> None:
    value = _mapping(result, "group-operation payload")
    if "group" not in value and "task_ids" not in value:
        raise ValueError("group-operation payload requires 'group' or 'task_ids'")
    if "group" in value:
        if isinstance(value["group"], Mapping):
            _validate_group_record(value, "group-operation payload")
        elif not isinstance(value["group"], str):
            raise TypeError("group-operation payload.group must be a Group record or name")
    if "task_ids" in value:
        _sequence(value["task_ids"], "group-operation payload.task_ids")


def _validate_group_retry(result: Any) -> None:
    value = _mapping(result, "group-retry payload")
    for key in ("action", "outcome", "group", "retried_task_ids", "retried_count", "skipped"):
        _required(value, key, "group-retry payload")
    _sequence(value["retried_task_ids"], "group-retry payload.retried_task_ids")
    skipped = _mapping(value["skipped"], "group-retry payload.skipped")
    for key in ("blocked", "orphaned", "other"):
        _sequence(_required(skipped, key, "group-retry payload.skipped"), f"group-retry payload.skipped.{key}")


def _validate_group_worker_change(result: Any) -> None:
    _validate_group_operation(result)
    value = _mapping(result, "group-worker-change payload")
    for key in (
        "action",
        "outcome",
        "worker_machine",
        "worker_state",
        "scheduling_role",
        "gpu_limit_gpus",
    ):
        _required(value, key, "group-worker-change payload")
    if "blockers" in value:
        _sequence(value["blockers"], "group-worker-change payload.blockers")


def _validate_group_machines(result: Any) -> None:
    value = _mapping(result, "group-machines payload")
    machines = _required_sequence(value, "machines", "group-machines payload")
    for index, item in enumerate(machines):
        machine = _mapping(item, f"group-machines payload.machines[{index}]")
        for key in ("machine_name", "scheduling_role", "gpu_usage", "gpu_limit_gpus", "state", "agent"):
            _required(machine, key, f"group-machines payload.machines[{index}]")


CONTRACTS = {
    OutputKind.GROUP_LIST: OutputContract(_validate_group_list, _render_group_list),
    OutputKind.GROUP_SHOW: OutputContract(_validate_group_show, _render_group_show),
    OutputKind.GROUP_STATE_CHANGE: OutputContract(_validate_group_operation, _render_group_operation),
    OutputKind.GROUP_RETRY: OutputContract(_validate_group_retry, _render_group_retry),
    OutputKind.GROUP_CANCEL: OutputContract(_validate_group_operation, _render_group_operation),
    OutputKind.GROUP_WORKER_CHANGE: OutputContract(_validate_group_worker_change, _render_group_operation),
    OutputKind.GROUP_MACHINES: OutputContract(_validate_group_machines, _render_group_machines),
    OutputKind.GROUP_PROGRESS_POLICY: OutputContract(
        _validate_group_progress_policy,
        _render_group_progress_policy,
    ),
}

__all__ = ["CONTRACTS"]
