"""Pure machine setup, Project enrollment, and saved-context contracts."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..project_presentation import encode_display_text
from .components import cue_line, format_display_paths, status_led
from .core import OutputContract, OutputKind
from .primitives import (
    _details,
    _display_width,
    _mapping,
    _operation,
    _present,
    _required,
    _required_bool,
    _required_int,
    _required_sequence,
    _table,
    _value,
    format_action,
    format_runtime_action,
    is_ascii_mode,
    name_mismatch_repair_lines,
)
from .style import GREEN, style_bold, style_dim, style_lines, style_state, style_text, style_warning

_RECOVERY_SUMMARIES = {
    "preview": "Review the retired binding before authorizing a replacement.",
    "precheck_failed": "The offline precheck failed. Resolve the reported cause and resume the same operation.",
    "awaiting_precheck": "The replacement binding is disabled. Resume recovery to complete its precheck.",
    "awaiting_confirmation": "The replacement binding is disabled and prechecked. Confirm its generation to enable it.",
    "enabled_awaiting_agent": "Enable confirmation committed. Start the agent if it is stopped to verify Project intake.",
    "enabled_verifying": "Enable confirmation committed. The agent still needs to verify Project intake.",
    "enabled_committed": "This operation's enable confirmation was already committed.",
    "blocked": "Project recovery is blocked. Review the reason and resolve the reported blockers.",
    "outcome_unknown": "Project recovery outcome is unknown. Check this operation's state before proceeding.",
}


def _display_project_dir(shared_root: object) -> str:
    text = encode_display_text(str(shared_root))
    return text.removesuffix("/.qexp")


def _normalize_project_root_for_compare(value: object) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    path = Path(value).expanduser()
    if path.name == ".qexp":
        path = path.parent
    try:
        return str(path.resolve())
    except OSError:
        return os.path.normpath(str(path))


def _render_machine_init(result: Mapping[str, Any], presentation: Mapping[str, object]) -> str:
    color = bool(presentation.get("color", False))
    root = str(result["machine_runtime_root"])
    name = encode_display_text(str(result["agent_name"]))
    mode = result["agent_mode"].replace("_", " ")
    replaced = result["action"] == "reinitialized"
    details = bool(presentation.get("details", False))
    if replaced:
        lines = [
            f"Replaced machine identity: {name} (agent mode: {mode}).",
            "Shared project records, tasks, and claims were preserved.",
        ]
        if result.get("detached"):
            lines.append("Previous local state was archived separately.")
        if archive := result.get("archive_path"):
            lines.append(f"Archive: {encode_display_text(archive)}")
        for obligation in result.get("obligations") or ():
            lines.append(f"  Unresolved obligation: {encode_display_text(obligation)}")
        if details:
            lines.append(f"MachineRuntime root: {encode_display_text(root)}")
        return style_lines("\n".join(lines), color=color)
    lines = [
        f"Initialized machine {name} (agent mode: {mode}).",
        "No project is registered yet and the agent is not running.",
    ]
    if details:
        lines.append(f"MachineRuntime root: {encode_display_text(root)}")
    project = presentation.get("project_path")
    if isinstance(project, str):
        command = format_runtime_action(("project", "register", project), presentation)
        lines.append(f"Next: {command}")
    else:
        init_cmd = format_runtime_action(("project", "init", "."), presentation)
        reg_cmd = format_runtime_action(("project", "register", "."), presentation)
        lines.extend(
            (
                "From the intended new project directory:",
                f"Next: {init_cmd}",
                "For an existing project:",
                f"Next: {reg_cmd}",
            )
        )
    return style_lines("\n".join(lines), color=color)


def _render_project_operation(result: Mapping[str, Any], _presentation: Mapping[str, object]) -> str:
    color = bool(_presentation.get("color", False))
    action = str(result.get("action") or "project operation")
    details = bool(_presentation.get("details", False))
    if action == "project_drain":
        cleanup = result["cleanup"]
        counts = result.get("counts", {})
        remaining = ", ".join(f"{kind.replace('_', ' ')} {count}" for kind, count in counts.items() if count)
        examples = [
            f"{kind.replace('_', ' ')} {identity}"
            for kind, items in result.get("examples", {}).items()
            for item in items
            if (identity := (item.get("reservation_id") or item.get("attempt_id")) if isinstance(item, dict) else item)
        ]
        return _operation(
            "Project drain",
            result["state"],
            (
                ("Project", result["shared_root"]),
                ("Machine", result.get("machine")),
                ("Outstanding", remaining or None),
                ("Examples", ", ".join(examples) or None),
                ("Examined", cleanup["examined"]),
                ("Retired", cleanup["retired"]),
                ("Reason", result.get("reason")),
                ("Warning", cleanup.get("warning")),
                ("Inspection errors", "\n".join(result.get("errors", [])) or None),
            ),
        )
    if action == "machine_retirement":
        return _operation(
            "Machine retirement",
            result["status"],
            (
                ("Project", result["shared_root"]),
                ("Machine", result["machine_name"]),
                ("Generation", result["generation"]),
                ("Lease expiry", result["eligibility_expires_at"]),
                ("Unresolved work", result["unresolved_work"]),
                ("Plan ID", result["plan_id"]),
            ),
        )
    if action == "project_recovery":
        return _render_project_recovery(result)
    status = result.get("status", result.get("state"))
    if action == "project_already_initialized":
        status = "already initialized"
    elif status is None:
        status = "completed"

    proj_path = str(result.get("shared_root") or "").removesuffix("/.qexp")
    proj_dir = encode_display_text(proj_path)
    machine = encode_display_text(str(result["machine_name"])) if _present(result.get("machine_name")) else None

    if (
        not details
        and result.get("reason") != "project_recovery_confirmation_required"
        and status
        not in {
            "partially_committed",
            "outcome_unknown",
        }
    ):
        if action == "project_initialized":
            reg_cmd = format_action(("project", "register", proj_path), _presentation)
            return style_lines(f"Initialized project at {proj_dir}.\nNext: {reg_cmd}", color=color)
        if action == "project_already_initialized":
            reg_cmd = format_action(("project", "register", proj_path), _presentation)
            return style_lines(f"Project at {proj_dir} is already initialized.\nNext: {reg_cmd}", color=color)
        if action == "project_enabled":
            on_mach = f" on {machine}" if machine else ""
            ps_cmd = format_action(("ps", "-p", proj_path), _presentation)
            return style_lines(f"Enabled {proj_dir}{on_mach}.\nNext: {ps_cmd}", color=color)
        if action == "project_disabled":
            on_mach = f" on {machine}" if machine else ""
            en_cmd = format_action(("project", "enable", proj_path), _presentation)
            list_cmd = format_action(("project", "list"), _presentation)
            return style_lines(
                f"Disabled {proj_dir}{on_mach}. New tasks will not be scheduled here until re-enabled.\n"
                f"Next: {en_cmd}\nNext: {list_cmd}",
                color=color,
            )
        if action == "project_removed":
            on_mach = f" from {machine}" if machine else ""
            list_cmd = format_action(("project", "list"), _presentation)
            return style_lines(
                f"Removed {proj_dir}{on_mach} (shared project files were kept).\nNext: {list_cmd}",
                color=color,
            )

    lines = [
        _operation(
            action.replace("_", " "),
            status,
            (
                ("Project ID", result.get("project_id")),
                ("Shared root", result.get("shared_root")),
                ("Machine", result.get("machine_name")),
                ("Enabled", result.get("enabled")),
                ("Requested enabled", result.get("requested_enabled")),
                ("Effective enabled", result.get("effective_enabled")),
                ("Registry revision", result.get("registry_revision")),
                ("Inventory revision", result.get("inventory_revision")),
                ("Inventory converged", result.get("inventory_converged")),
                ("Local only", result.get("local_only")),
                ("Reason", result.get("reason")),
            ),
        )
    ]
    if action in {"project_initialized", "project_already_initialized"}:
        command = format_action(("project", "register", str(result["shared_root"])), _presentation)
        lines.append(f"Next: {command}")
    elif status == "partially_committed":
        lines.append("The registry choice is already effective. Retry the same command to repair the inventory mirror.")
        command = format_action(
            ("project", "enable" if result.get("requested_enabled") else "disable", proj_path), _presentation
        )
        lines.append(f"Next: {command}")
    elif status == "outcome_unknown":
        lines.append("Check the current enrollment before repeating the original request.")
        command = format_action(("project", "list"), _presentation)
        lines.append(f"Next: {command}")
    elif result.get("reason") == "project_recovery_confirmation_required":
        lines.append("This binding requires explicit confirmation through Project recovery.")
        lines.append(_details((("Recovery operation", result.get("operation_id")), ("Phase", result.get("phase")))))
        lines.extend(_project_recovery_next_actions(result))
    return style_lines("\n".join(lines), color=color)


def _project_recovery_next_actions(result: Mapping[str, Any]) -> list[str]:
    commands = result.get("next_actions") or ()
    if not commands:
        return []
    return ["Next commands for the runtime administrator", *(f"  {command}" for command in commands)]


def _render_project_recovery(result: Mapping[str, Any]) -> str:
    status = result["status"]
    fields = (
        ("Status", status),
        ("Phase", result.get("phase")),
        ("Recovery operation", result.get("operation_id")),
        ("Project ID", result.get("project_id")),
        ("Shared root", result.get("shared_root")),
        ("MachineRuntime ID", result.get("runtime_id")),
        ("MachineRuntime root", result.get("runtime_root")),
        ("Machine", result.get("machine_name")),
        ("Old generation", result.get("old_generation")),
        ("New generation", result.get("new_generation")),
        ("Original enabled", result.get("original_enabled")),
        ("Current enabled", result.get("enabled")),
        ("Retirement evidence", result.get("retirement_evidence")),
        ("Reason", result.get("reason")),
        ("Detail", result.get("detail")),
        ("Blockers", result.get("blockers")),
    )
    details = _details(tuple((label, encode_display_text(_value(value))) for label, value in fields if _present(value)))
    summary = _RECOVERY_SUMMARIES.get(status, "Inspect this Project recovery operation.")
    return "\n".join((summary, details, *_project_recovery_next_actions(result)))


def format_adopted_claims_summary(claims: Sequence[Mapping[str, Any]], machine: str) -> str:
    ids = ", ".join(
        encode_display_text(str(c["task_id"])) for c in claims[:5] if isinstance(c, Mapping) and c.get("task_id")
    )
    more = f" (+{len(claims) - 5} more)" if len(claims) > 5 else ""
    return f"{len(claims)} active claim(s) from prior {encode_display_text(machine)} registration ({ids}{more})"


def adoption_claim_cues(
    item: Mapping[str, Any],
    proj_path: str,
    presentation: Mapping[str, object],
    *,
    color: bool,
    ascii_mode: bool,
) -> list[str]:
    claims = item.get("adopted_active_claims")
    machine = str(item.get("machine_name") or "")
    cues: list[str] = []
    if isinstance(claims, list) and claims:
        first = claims[0] if isinstance(claims[0], Mapping) else {}
        hint = ""
        if isinstance(first.get("task_id"), str) and isinstance(first.get("attempt_id"), str):
            cmd = format_action(
                ("cancel", first["task_id"], "--supersede-attempt", first["attempt_id"], "-p", proj_path), presentation
            )
            hint = f" — run {cmd}"
        msg = f"{format_adopted_claims_summary(claims, machine)} are now unsupervised{hint}"
        cues.append(cue_line(msg, tone="advisory", color=color, ascii_mode=ascii_mode))
    if item.get("adopted_active_claims_verified") is False:
        msg = f"Active running claims on {encode_display_text(machine)} could not be fully verified (observation index unavailable or scan incomplete)."
        cues.append(cue_line(msg, tone="advisory", color=color, ascii_mode=ascii_mode))
    return cues


def _render_project_register(result: Mapping[str, Any], _presentation: Mapping[str, object]) -> str:
    color = bool(_presentation.get("color", False))
    ascii_mode = is_ascii_mode(_presentation)
    projects = result.get("projects", ())
    successful = [project for project in projects if project.get("status") in {"registered", "disabled"}]
    failed = [project for project in projects if project not in successful]
    if len(projects) == 1 and len(successful) == 1 and not _presentation.get("details"):
        item = projects[0]
        proj_path = str(item["shared_root"]).removesuffix("/.qexp")
        proj_dir = encode_display_text(proj_path)
        machine = encode_display_text(str(item.get("machine_name") or ""))
        state_word = "disabled" if item.get("status") == "disabled" else "enabled"
        ps_cmd = format_action(("ps", "-p", proj_path), _presentation)
        use_cmd = format_action(("use", proj_path), _presentation)
        lines = [
            f"Registered on {style_bold(machine, color=color)} ({style_state(state_word, color=color)}):",
            f"  {proj_dir}",
            *adoption_claim_cues(item, proj_path, _presentation, color=color, ascii_mode=ascii_mode),
            style_dim(f"Next: {ps_cmd}", color=color),
            style_dim(f"Next: {use_cmd}", color=color),
        ]
        return "\n".join(lines)
    summary = f"Project enrollment finished with {len(successful)} registered and {len(failed)} failed."
    if not projects:
        return summary
    table = _table(
        ("Project", "Machine", "Status", "Reason"),
        [
            (
                _display_project_dir(project.get("shared_root", "")),
                project.get("machine_name"),
                _registration_state(project.get("status")),
                "Binding uses a different name"
                if project.get("status") == "name_mismatch"
                else _registration_reason(project.get("reason")),
            )
            for project in projects
        ],
        empty_message="No Project entries.",
    )
    lines = [summary, table]
    for project in successful:
        proj_path = str(project.get("shared_root", "")).removesuffix("/.qexp")
        lines.extend(adoption_claim_cues(project, proj_path, _presentation, color=color, ascii_mode=ascii_mode))
    for project in failed:
        _append_name_mismatch(lines, project)
    if failed:
        command = format_action(("project", "list"), _presentation)
        lines.append(f"Next: {command}")
    elif len(projects) == 1 and projects[0].get("status") == "registered":
        command = format_action(("ps", "--project", str(projects[0]["shared_root"])), _presentation)
        lines.append(f"Next: {command}")
    return style_lines("\n".join(lines), color=color)


def _registration_state(state: Any) -> Any:
    return {"inventory_only": "saved only", "conflicting": "conflict", "name_mismatch": "name mismatch"}.get(
        state, state
    )


def _registration_reason(reason: Any) -> Any:
    known = {
        "missing_mount": "Project folder is unavailable. Check the mount.",
    }
    return known.get(reason, encode_display_text(str(reason))) if reason else None


def _append_name_mismatch(lines: list[str], project: Mapping[str, Any]) -> None:
    mismatch = project.get("name_mismatch")
    if isinstance(mismatch, Mapping):
        lines.append(f"Blocked: {encode_display_text(str(mismatch['message']))}")
        lines.extend(name_mismatch_repair_lines(mismatch, indent="  "))


def _render_project_list(result: Mapping[str, Any], _presentation: Mapping[str, object]) -> str:
    color = bool(_presentation.get("color", False))
    projects = result.get("projects", ())
    if not projects:
        command = format_action(("project", "register", "."), _presentation)
        return style_lines(
            f"No enrolled Projects.\nTo enroll an existing project from its directory:\nNext: {command}",
            color=color,
        )
    if _presentation.get("details"):
        rows = [
            (
                project.get("project_id"),
                project.get("shared_root"),
                project.get("machine_name"),
                project.get("binding_state") or project.get("status"),
                project.get("effective_enabled"),
                project.get("inventory_enabled"),
                project.get("inventory_converged"),
                project.get("mount_available"),
            )
            for project in projects
        ]
        lines = [
            f"Registry revision: {result.get('registry_revision')}; inventory revision: {result.get('inventory_revision')}",
            _table(
                (
                    "Project ID",
                    "Shared root",
                    "Machine",
                    "Status",
                    "Effective enabled",
                    "Inventory enabled",
                    "Inventory converged",
                    "Mount",
                ),
                rows,
                empty_message="No enrolled Projects.",
            ),
        ]
        if any(not project.get("inventory_converged", True) for project in projects):
            lines.append(
                "Warning: registry enablement is authoritative; inventory mirror repair is incomplete or blocked."
            )
        for project in projects:
            _append_name_mismatch(lines, project)
        return "\n".join(lines)

    color = bool(_presentation.get("color", False))
    ascii_mode = is_ascii_mode(_presentation)
    details = bool(_presentation.get("details"))
    width = int(_presentation.get("terminal_width") or 120)
    saved_root = _normalize_project_root_for_compare(_presentation.get("saved_project_root"))
    lines = [style_bold(f"Enrolled projects ({len(projects)}):", color=color)]
    row_data: list[tuple[Mapping[str, Any], str, str, str, str, str, list[str]]] = []
    for project in projects:
        proj_path = str(project.get("shared_root", "")).removesuffix("/.qexp")
        proj_dir = encode_display_text(proj_path)
        is_default = saved_root is not None and _normalize_project_root_for_compare(proj_path) == saved_root
        marker = "*" if is_default else "-"
        machine = encode_display_text(str(project.get("machine_name") or ""))
        effective = project.get("effective_enabled")
        enabled = (
            _registration_state(project["status"])
            if project.get("status") in {"inventory_only", "conflicting"}
            else "enabled"
            if effective is True
            else "disabled"
            if effective is False
            else "—"
        )
        binding_state = project.get("binding_state")
        if binding_state in {"draining", "retired", "superseded", "unavailable"}:
            enabled = binding_state
        led_state = enabled if enabled in {"enabled", "disabled", "draining"} else "unknown"
        if project.get("mount_available") is False or project.get("status") == "conflicting":
            led_state = "blocked"
        elif isinstance(project.get("name_mismatch"), Mapping):
            led_state = "blocked"
        elif project.get("status") == "inventory_only":
            led_state = "degraded"
        elif enabled in {"retired", "superseded", "unavailable"}:
            led_state = "blocked"
        notes: list[str] = []
        if binding_state == "draining":
            count = project["drain_blocker_count"]
            notes.append(f"{count} pending {'item' if count == 1 else 'items'}")
        if is_default:
            notes.append("default context")
        if project.get("mount_available") is False:
            notes.append("mount unavailable")
        if project.get("inventory_converged") is False:
            inventory_state = "enabled" if project.get("inventory_enabled", True) else "disabled"
            notes.append(f"effective: {enabled}, inventory: {inventory_state}")
        mismatch = project.get("name_mismatch")
        if isinstance(mismatch, Mapping):
            notes.append(f"name mismatch: this machine is {encode_display_text(str(mismatch.get('machine_name')))}")
        row_data.append((project, marker, led_state, proj_dir, machine, enabled, notes))

    if color and not details and row_data:
        max_machine = max((_display_width(row[4]) for row in row_data), default=0)
        max_state = max((_display_width(row[5]) for row in row_data), default=0)
        max_note = max((_display_width(f"  ({', '.join(row[6])})") if row[6] else 0 for row in row_data), default=0)
        chrome = 4 + 3 + max_machine + 3 + max_state + max_note + 1
        path_budget = max(28, width - chrome)
        elided_dirs = format_display_paths(
            [row[3] for row in row_data],
            max_width=path_budget,
            ascii_mode=ascii_mode,
        )
        row_data = [
            (proj, marker, led_state, elided, machine, enabled, notes)
            for (proj, marker, led_state, _raw, machine, enabled, notes), elided in zip(
                row_data, elided_dirs, strict=True
            )
        ]

    dir_width = max((_display_width(row[3]) for row in row_data), default=0) if len(row_data) > 1 else 0
    machine_width = max((_display_width(row[4]) for row in row_data), default=0) if len(row_data) > 1 else 0
    for project, marker, led_state, proj_dir, machine, enabled, notes in row_data:
        if color and not ascii_mode:
            anchor = f"  {status_led(led_state, color=True, ascii_mode=False)}"
        else:
            styled_marker = style_text("*", GREEN, color=color) if marker == "*" else "-"
            anchor = f"  {styled_marker} "
        dir_pad = " " * max(0, dir_width - _display_width(proj_dir))
        mach_pad = " " * max(0, machine_width - _display_width(machine))
        styled_state = style_state(enabled, color=color)
        note_text = style_dim(f"  ({', '.join(notes)})", color=color) if notes else ""
        lines.append(f"{anchor}{proj_dir}{dir_pad}   {machine}{mach_pad}   {styled_state}{note_text}")
        mismatch = project.get("name_mismatch")
        if isinstance(mismatch, Mapping):
            lines.extend(style_dim(line, color=color) for line in name_mismatch_repair_lines(mismatch, indent="      "))

    footer_lines: list[str] = []
    if any(not project.get("inventory_converged", True) for project in projects):
        footer_lines.append(
            style_warning(
                "Warning: registry enablement is effective; some project inventory mirrors are still syncing.",
                color=color,
            )
        )
    for project in projects:
        path = str(project.get("shared_root") or "").removesuffix("/.qexp")
        if path and project.get("mount_available") is not False and project.get("status") != "name_mismatch":
            command = format_action(("ps", "-p", path), _presentation)
            footer_lines.append(style_dim(f"Next: {command}", color=color))
            break
    for project in projects:
        path = str(project.get("shared_root") or "").removesuffix("/.qexp")
        if path and project.get("status") == "disabled" and project.get("mount_available") is not False:
            command = format_action(("project", "enable", path), _presentation)
            footer_lines.append(style_dim(f"To enable scheduling: {command}", color=color))
            break
    if footer_lines:
        return "\n\n".join(("\n".join(lines), "\n".join(footer_lines)))
    return "\n".join(lines)


def _render_context(result: Mapping[str, Any], _presentation: Mapping[str, object]) -> str:
    action = result.get("action")
    if action == "selected":
        proj_dir = _display_project_dir(result.get("shared_root", ""))
        if result.get("changed", True):
            return f"Selected default project: {proj_dir} (used when running qexp outside a project directory)."
        return f"Default project is already selected: {proj_dir}."
    if action == "cleared":
        return "Cleared saved default project." if result.get("changed", False) else "Default project is already clear."
    from ...saved_context import describe_context

    return describe_context(result.get("shared_root"))


def _validate_machine_init(result: Any) -> None:
    value = _mapping(result, "machine-init payload")
    if _required(value, "action", "machine-init payload") not in {"initialized", "reinitialized"}:
        raise ValueError("machine-init payload.action is invalid")
    for key in (
        "machine_runtime_root",
        "agent_name",
        "agent_mode",
        "old_runtime_id",
        "new_runtime_id",
        "detached",
        "archive_path",
        "obligations",
    ):
        _required(value, key, "machine-init payload")
    _required_bool(value, "detached", "machine-init payload")
    if not isinstance(value["new_runtime_id"], str) or len(value["new_runtime_id"]) != 64:
        raise ValueError("machine-init payload.new_runtime_id must be a 64-hex runtime ID")
    _required_sequence(value, "obligations", "machine-init payload")


def _validate_project_operation(result: Any) -> None:
    value = _mapping(result, "project-operation payload")
    action = _required(value, "action", "project-operation payload")
    if "project_id" in value:
        _required(value, "shared_root", "project-operation payload")
    if action == "project_recovery":
        for key in ("status", "phase"):
            item = _required(value, key, "project-operation payload")
            if not isinstance(item, str) or not item:
                raise ValueError(f"project-operation payload.{key} must be a nonempty string")
    if action == "project_recovery" or value.get("reason") == "project_recovery_confirmation_required":
        commands = _required_sequence(value, "next_actions", "project-operation payload")
        if any(not isinstance(command, str) or not command for command in commands):
            raise ValueError("project-operation payload.next_actions must contain nonempty command strings")
    if action in {"project_enabled", "project_disabled"}:
        for key in (
            "status",
            "requested_enabled",
            "effective_enabled",
            "registry_revision",
            "inventory_revision",
            "inventory_converged",
            "reason",
        ):
            _required(value, key, "project-operation payload")
        if value["status"] not in {"committed", "partially_committed", "not_committed", "outcome_unknown"}:
            raise ValueError("project-operation payload.status is invalid")
        _required_bool(value, "requested_enabled", "project-operation payload")
        if value["effective_enabled"] is not None and type(value["effective_enabled"]) is not bool:
            raise ValueError("project-operation payload.effective_enabled must be a bool or null")
        for key in ("registry_revision", "inventory_revision"):
            revision = value[key]
            if revision is not None and (type(revision) is not int or revision < 0):
                raise ValueError(f"project-operation payload.{key} must be a nonnegative integer or null")
        _required_bool(value, "inventory_converged", "project-operation payload")
        if value["reason"] is not None and not isinstance(value["reason"], str):
            raise ValueError("project-operation payload.reason must be a string or null")


def _validate_project_register(result: Any) -> None:
    value = _mapping(result, "project-register payload")
    _required_int(value, "revision", "project-register payload")
    projects = _required_sequence(value, "projects", "project-register payload")
    for index, item in enumerate(projects):
        project = _mapping(item, f"project-register payload.projects[{index}]")
        for key in ("project_id", "shared_root", "enabled", "status"):
            _required(project, key, f"project-register payload.projects[{index}]")


def _validate_project_list(result: Any) -> None:
    value = _mapping(result, "project-list payload")
    _required_int(value, "revision", "project-list payload")
    _required_int(value, "registry_revision", "project-list payload")
    _required_int(value, "inventory_revision", "project-list payload")
    projects = _required_sequence(value, "projects", "project-list payload")
    for index, item in enumerate(projects):
        project = _mapping(item, f"project-list payload.projects[{index}]")
        for key in ("project_id", "shared_root", "enabled", "status", "mount_available"):
            _required(project, key, f"project-list payload.projects[{index}]")
        _required_bool(project, "enabled", f"project-list payload.projects[{index}]")
        _required_bool(project, "mount_available", f"project-list payload.projects[{index}]")
        if project.get("effective_enabled") is not None and type(project["effective_enabled"]) is not bool:
            raise ValueError(f"project-list payload.projects[{index}].effective_enabled must be a bool or null")
        _required_bool(project, "inventory_enabled", f"project-list payload.projects[{index}]")
        _required_bool(project, "inventory_converged", f"project-list payload.projects[{index}]")
        for key in ("registry_revision", "inventory_revision"):
            revision = project.get(key)
            if type(revision) is not int or revision < 0:
                raise ValueError(f"project-list payload.projects[{index}].{key} must be a nonnegative integer")


def _validate_context(result: Any) -> None:
    value = _mapping(result, "context payload")
    _required(value, "shared_root", "context payload")


CONTRACTS = {
    OutputKind.MACHINE_INIT: OutputContract(_validate_machine_init, _render_machine_init),
    OutputKind.PROJECT_OPERATION: OutputContract(_validate_project_operation, _render_project_operation),
    OutputKind.PROJECT_REGISTER: OutputContract(_validate_project_register, _render_project_register),
    OutputKind.PROJECT_LIST: OutputContract(_validate_project_list, _render_project_list),
    OutputKind.CONTEXT: OutputContract(_validate_context, _render_context),
}

__all__ = ["CONTRACTS"]
