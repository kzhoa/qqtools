"""Upgrade fences for the retired per-Project registration names.

QQTOOLS-COMPAT-0032: qexp 1.4.0 let one Project binding use a registration
name other than the MachineRuntime ``agent.name``. That release also stored
per-Project rename and takeover transactions in one local slot. This module
holds the bounded transition checks. Delete it when the registry item is purged.
"""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any

from .machine_naming import machine_command_prefix

LEGACY_REGISTRATION_INTENT = "project-registration-replacement.json"
LEGACY_INVENTORY_VERSION = 1
_LEGACY_NAME_SOURCES = frozenset({"default", "explicit", "unresolved"})


class LegacyNamingBlocked(RuntimeError):
    """A qexp 1.4.0 local naming record must be resolved before this release can proceed."""


def require_no_legacy_registration_intent(runtime: Any) -> None:
    """Reject a pending 1.4.0 Project rename or takeover transaction."""
    path = Path(runtime.root) / LEGACY_REGISTRATION_INTENT
    try:
        path.lstat()
    except FileNotFoundError:
        return
    raise LegacyNamingBlocked(
        f"MachineRuntime {runtime.root} holds an unfinished qexp 1.4.0 Project registration rename or "
        f"takeover ({path}). This release no longer supports either operation. Reinstall qexp 1.4.0 and "
        "finish or cancel it (`qexp project register PATH --cancel-replacement`, or "
        "`qexp admin takeover PATH --machine NAME --cancel PLAN_ID`) before upgrading."
    )


def legacy_inventory_entry(value: Any, agent_name: str, *, runtime_root: Path | str | None = None) -> dict[str, Any]:
    """Return the current entry fields from a version-1 inventory entry."""
    if not isinstance(value, dict):
        raise ValueError("inventory entry must be an object.")
    source = value.get("name_source", "default")
    override = value.get("name_override")
    if source not in _LEGACY_NAME_SOURCES or (override is not None and (not isinstance(override, str) or not override)):
        raise ValueError("inventory entry has malformed legacy naming fields.")
    if override is not None and override != agent_name:
        prefix = machine_command_prefix(runtime_root)
        shared_root = value.get("shared_root")
        if isinstance(shared_root, str) and shared_root:
            root = Path(shared_root)
            project = str(root.parent if root.name == ".qexp" else root)
        else:
            project_id = value.get("project_id")
            project = project_id if isinstance(project_id, str) and project_id else "PATH"
        restore = shlex.join([*prefix, "agent", "name", "--set-to", override])
        disable = shlex.join([*prefix, "project", "disable", project])
        remove = shlex.join([*prefix, "project", "remove", project])
        register = shlex.join([*prefix, "project", "register", project])
        raise LegacyNamingBlocked(
            f"Project {value.get('project_id')!r} was enrolled under registration name {override!r}, but this "
            f"MachineRuntime is named {agent_name!r}. A MachineRuntime now uses one name for every Project. "
            f"Choose one repair option. If every Project binding uses {override!r}, run `{restore}`. "
            f"Otherwise reinstall qexp 1.4.0, run `{disable}`, wait for the Project to drain, then run `{remove}`. "
            f"After upgrading, run `{register}`."
        )
    return {key: value[key] for key in ("project_id", "shared_root", "enabled") if key in value}


__all__ = [
    "LEGACY_INVENTORY_VERSION",
    "LEGACY_REGISTRATION_INTENT",
    "LegacyNamingBlocked",
    "legacy_inventory_entry",
    "require_no_legacy_registration_intent",
]
