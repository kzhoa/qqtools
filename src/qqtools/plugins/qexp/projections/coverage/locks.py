"""Shared projection-leaf lock rank declaration and lock-key helpers.

Owns ``SharedProjectionLeafLockRank.PROJECTION_LEAF = 90`` exclusively.
"""

from __future__ import annotations

from enum import IntEnum
from pathlib import Path

from ...kernel import ScopeKey, ValidationError
from ...project.layout import ProjectLayout
from ...project.scope_fence import scope_lock_rank
from ...storage.locks import LockKey

_NO_PROJECTION_LEAF_SCOPES: frozenset[str] = frozenset({"ready:catalog", "dep:graph"})


class SharedProjectionLeafLockRank(IntEnum):
    """Shared lock rank owned exclusively by ``projections/coverage/locks.py``."""

    PROJECTION_LEAF = 90


def _require_layout_and_scope(layout: ProjectLayout, scope_key: ScopeKey) -> None:
    if not isinstance(layout, ProjectLayout):
        raise ValidationError("invalid_project_layout", f"Expected ProjectLayout, got {type(layout).__name__}.")
    if type(scope_key) is not ScopeKey:
        raise ValidationError("invalid_scope_key", f"Expected ScopeKey, got {type(scope_key).__name__}.")


def projection_leaf_lock_path(layout: ProjectLayout, scope_key: ScopeKey) -> Path:
    """Return ``locks/projections/{ready,observation,dependency}/<name>.lock`` for a leaf scope."""
    _require_layout_and_scope(layout, scope_key)
    raw = scope_key.value
    if raw in _NO_PROJECTION_LEAF_SCOPES or raw.startswith("ready:gather."):
        raise ValidationError(
            "no_projection_leaf_lock",
            f"Scope {raw!r} has no projection leaf lock.",
        )
    if raw.startswith("ready:"):
        domain, name = "ready", raw.removeprefix("ready:")
    elif raw.startswith("obs:"):
        domain, name = "observation", raw.removeprefix("obs:")
    elif raw.startswith("dep:"):
        domain, name = "dependency", raw.removeprefix("dep:")
    else:
        raise ValidationError("invalid_scope_key", f"Unsupported scope key domain: {raw!r}.")
    if not name or "/" in name or ".." in name or "\x00" in name:
        raise ValidationError("invalid_scope_key", f"Invalid projection leaf scope name: {raw!r}.")
    return layout.locks_dir / "projections" / domain / f"{name}.lock"


def projection_leaf_lock_key(layout: ProjectLayout, scope_key: ScopeKey) -> LockKey:
    """Build the ``SHARED:90 PROJECTION_LEAF`` ``LockKey`` for a leaf scope."""
    return LockKey(
        domain="shared",
        rank=int(SharedProjectionLeafLockRank.PROJECTION_LEAF),
        path=projection_leaf_lock_path(layout, scope_key),
    )


def scope_lock_key(layout: ProjectLayout, scope_key: ScopeKey) -> LockKey:
    """Build the ``SHARED:80`` (root) or ``SHARED:81`` (shard) ``LockKey`` for ``scope_key``."""
    _require_layout_and_scope(layout, scope_key)
    return LockKey(
        domain="shared",
        rank=int(scope_lock_rank(scope_key)),
        path=layout.scope_lock_file(scope_key),
    )


__all__ = (
    "SharedProjectionLeafLockRank",
    "projection_leaf_lock_key",
    "projection_leaf_lock_path",
    "scope_lock_key",
)
