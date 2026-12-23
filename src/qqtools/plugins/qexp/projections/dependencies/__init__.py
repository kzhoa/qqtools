"""Public facade for ``qexp.projections.dependencies``."""

from __future__ import annotations

from .index import (
    DEPENDENCY_OUT_DEGREE_OVERFLOW_LIMIT,
    DEPENDENCY_PAGE_MAX_BYTES,
    DEPENDENCY_PAGE_MAX_ENTRIES,
    DependencyIndex,
    DependencyReverseEntry,
    DependencyShardHealth,
    WakeupTargets,
    dependency_shard_hex,
    dependency_shard_scope_key,
)

__all__ = (
    "DEPENDENCY_OUT_DEGREE_OVERFLOW_LIMIT",
    "DEPENDENCY_PAGE_MAX_BYTES",
    "DEPENDENCY_PAGE_MAX_ENTRIES",
    "DependencyIndex",
    "DependencyReverseEntry",
    "DependencyShardHealth",
    "WakeupTargets",
    "dependency_shard_hex",
    "dependency_shard_scope_key",
)
