"""Activation evidence for the shared Group working set."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .group_working_set import GroupWorkingSetUnavailable, initialize_index
from .protocol_compatibility import GROUP_WORKING_SET_CAPABILITY
from .store import atomic_replace, read_json_limited

_SCHEMA_LIMIT = 16 * 1024
_MARKER_LIMIT = 4096


def schema_capabilities(document: dict[str, Any]) -> list[str]:
    schema = document.get("schema")
    capabilities = schema.get("required_capabilities", []) if isinstance(schema, dict) else None
    if not isinstance(capabilities, list) or not all(isinstance(item, str) for item in capabilities):
        raise ValueError("qexp schema has malformed required capabilities")
    return capabilities


def _marker_path(root: Path) -> Path:
    return root / "schema" / f"{GROUP_WORKING_SET_CAPABILITY}.json"


def _marker(root: Path) -> dict[str, Any]:
    return {"version": 1, "root": str(root), "state": "active"}


def index_active(root: Path) -> bool:
    """Return whether the Group working set has been certified for this root."""
    try:
        schema = read_json_limited(root / "schema" / "version.json", max_bytes=_SCHEMA_LIMIT)
        marker = read_json_limited(_marker_path(root), max_bytes=_MARKER_LIMIT)
    except FileNotFoundError:
        return False
    return (
        type(marker.get("version")) is int
        and marker == _marker(root)
        and GROUP_WORKING_SET_CAPABILITY in schema_capabilities(schema)
    )


def require_active_index(root: Path) -> None:
    """Reject a root without a certified Group working-set index."""
    if not index_active(root):
        raise GroupWorkingSetUnavailable(
            "Project has no certified Group working-set index. Complete the Project upgrade on qqtools 1.3.35."
        )


def initialize_fresh(root: Path) -> None:
    """Initialize empty partitions before publishing a new project's schema."""
    initialize_index(root)
    atomic_replace(_marker_path(root), _marker(root))
