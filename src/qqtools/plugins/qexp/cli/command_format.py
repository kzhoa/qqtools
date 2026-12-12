"""Lightweight copyable command formatting for machine-scoped CLI actions."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..agent.identity import default_machine_runtime_root
from .output.primitives import format_action

if TYPE_CHECKING:
    from ..agent.context import MachineRuntime


def lifecycle_command(runtime: MachineRuntime, *args: str, expect_machine: str | None = None) -> str:
    """Build a copyable command scoped to the selected machine."""
    scope = {} if runtime.root == default_machine_runtime_root() else {"machine_runtime_root": str(runtime.root)}
    tokens = (*args, "--expect-machine", expect_machine) if expect_machine else args
    return format_action(tokens, scope)
