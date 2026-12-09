"""Shared registration eligibility of a Task's home machine."""

from __future__ import annotations

from typing import Any

from ..config_types import RootConfig
from .registration_authority import registration_state
from .registration_protocol import read_registration_document


def home_machine_registration_state(cfg: Any, machine_name: str) -> str:
    """Return ``eligible``, ``expired``, ``superseded``, ``retired``, ``missing`` or ``invalid``."""
    target = RootConfig.from_canonical_paths(cfg.shared_root, cfg.project_root, machine_name, cfg.runtime_root)
    try:
        document = read_registration_document(target)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError):
        return "invalid"
    if document is None:
        return "missing"
    return registration_state(document["registration"])


def home_machine_gap(cfg: Any, machine_name: str) -> str | None:
    """Describe a home machine whose home queue no agent can currently claim."""
    state = home_machine_registration_state(cfg, machine_name)
    if state == "eligible":
        return None
    return (
        f"home machine {machine_name!r} has no write-eligible Project registration ({state}); "
        "no agent claims its home queue until that machine registers again"
    )


__all__ = ["home_machine_gap", "home_machine_registration_state"]
