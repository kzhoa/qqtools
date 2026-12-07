"""Activation evidence for the shared Group working set."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .group_working_set import GroupWorkingSetUnavailable, initialize_index
from .store import atomic_replace, read_json_limited

_SCHEMA_LIMIT = 16 * 1024
_MARKER_LIMIT = 4096


def _marker_path(root: Path) -> Path:
    return root / "schema" / "group-working-set-v1.json"


def _marker(root: Path) -> dict[str, Any]:
    return {"version": 1, "root": str(root), "state": "active"}


def index_active(root: Path) -> bool:
    """Return whether the Group working set has been certified for this root."""
    try:
        marker = read_json_limited(_marker_path(root), max_bytes=_MARKER_LIMIT)
    except FileNotFoundError:
        return False
    return type(marker.get("version")) is int and marker == _marker(root)


def require_active_index(root: Path) -> None:
    """Reject a root without a certified Group working-set index."""
    if not index_active(root):
        raise GroupWorkingSetUnavailable("Project has no certified Group working-set index.")


def initialize_fresh(root: Path) -> None:
    """Initialize empty partitions before publishing a new project's schema."""
    initialize_index(root)
    atomic_replace(_marker_path(root), _marker(root))
