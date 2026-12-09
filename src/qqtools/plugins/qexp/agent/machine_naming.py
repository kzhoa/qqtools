"""The one-MachineRuntime, one-machine-name invariant.

Every Project binding on a MachineRuntime uses the runtime's ``agent.name``.
qexp 1.4.0 runtimes may still hold a binding frozen under an earlier name; such
bindings are reported as ``name_mismatch`` and blocked for dispatch and
mutation until the operator aligns the names.
"""

from __future__ import annotations

import os
import shlex
from pathlib import Path
from typing import Any, Iterable

NAME_MISMATCH = "name_mismatch"


class MachineNameMismatch(RuntimeError):
    """A Project binding uses a machine name other than the runtime's agent.name."""

    def __init__(self, details: dict[str, Any]) -> None:
        self.details = details
        super().__init__(details["message"])


def machine_command_prefix(runtime_root: Path | str | None) -> list[str]:
    prefix = ["qexp"]
    if runtime_root is not None:
        from .context import MACHINE_RUNTIME_ENV, default_machine_runtime_root

        if Path(runtime_root) != default_machine_runtime_root() or os.environ.get(MACHINE_RUNTIME_ENV):
            prefix.extend(("--machine-runtime-root", str(runtime_root)))
    return prefix


def name_mismatch_details(
    runtime_root: Path | str | None,
    shared_root: Path | str,
    binding_machine_name: str,
    machine_name: str,
) -> dict[str, Any]:
    """Describe a diverged binding and its two exact repair paths."""
    prefix = machine_command_prefix(runtime_root)
    project = str(Path(shared_root).parent if Path(shared_root).name == ".qexp" else shared_root)
    return {
        "binding_machine_name": binding_machine_name,
        "machine_name": machine_name,
        "message": (
            f"Project {project} is registered as {binding_machine_name!r}, but this MachineRuntime is named "
            f"{machine_name!r}. Dispatch and Project changes are blocked until the names match."
        ),
        "repair_commands": [
            shlex.join([*prefix, "agent", "name", "--set-to", binding_machine_name]),
            shlex.join([*prefix, "project", "disable", project]),
            shlex.join([*prefix, "project", "drain", project, "--wait"]),
            shlex.join([*prefix, "project", "remove", project]),
            shlex.join([*prefix, "project", "register", project]),
        ],
        "repair_note": (
            "Choose one repair option. Restore the name if every local binding uses it. "
            "Otherwise disable the Project, wait for it to drain, then remove and register it under the current name."
        ),
    }


def require_binding_name(binding: Any, machine_name: str, runtime_root: Path | str | None = None) -> None:
    """Raise when one binding diverges from the runtime machine name."""
    if binding.machine_name != machine_name:
        raise MachineNameMismatch(
            name_mismatch_details(runtime_root, binding.shared_root, binding.machine_name, machine_name)
        )


def diverged_bindings(bindings: Iterable[Any], machine_name: str) -> list[Any]:
    """Return bindings whose registration name differs from ``machine_name``."""
    return [binding for binding in bindings if binding.machine_name != machine_name]


__all__ = [
    "NAME_MISMATCH",
    "MachineNameMismatch",
    "diverged_bindings",
    "machine_command_prefix",
    "name_mismatch_details",
    "require_binding_name",
]
