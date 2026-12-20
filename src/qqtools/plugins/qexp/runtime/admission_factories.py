"""Explicit, narrow admission factories for scoped RootConfig contexts."""

from __future__ import annotations

from ..config_types import RootConfig
from .admission_contexts import LockedMutationContext, ProjectReadContext, WriteHandle
from .mutation_contracts import MutationFenceCapability
from .project_contract import pending_initialization
from .project_format import validate_project_format


def _require_admitted_project_format(config: RootConfig) -> None:
    if not isinstance(config, RootConfig):
        raise TypeError(f"Expected RootConfig, got {type(config).__name__}.")
    if pending_initialization(config) is not None:
        raise RuntimeError("Project initialization is incomplete. Rerun qexp project init.")
    validate_project_format(config)


def open_read_context(
    config: RootConfig,
    *,
    validate_format: bool = True,
) -> ProjectReadContext:
    """Construct a fail-closed ProjectReadContext for an admitted Project."""
    if validate_format:
        _require_admitted_project_format(config)
    return ProjectReadContext(config=config)


def open_write_handle(
    config: RootConfig,
    *,
    fence: MutationFenceCapability | None = None,
    require_fence: bool = True,
    validate_format: bool = True,
) -> WriteHandle:
    """Construct a fail-closed, fenced WriteHandle for an admitted Project."""
    if validate_format:
        _require_admitted_project_format(config)
    if require_fence and fence is None:
        raise ValueError("WriteHandle requires an explicit MutationFenceCapability.")
    if fence is not None and not isinstance(fence, MutationFenceCapability):
        raise TypeError("WriteHandle.fence must implement MutationFenceCapability.")
    return WriteHandle(config=config, fence=fence)


def open_locked_mutation_context(
    config: RootConfig,
    *,
    lock_scope: tuple[str, ...] = (),
    fence: MutationFenceCapability | None = None,
    require_fence: bool = False,
    validate_format: bool = True,
) -> LockedMutationContext:
    """Construct a fail-closed LockedMutationContext for an admitted Project."""
    if validate_format:
        _require_admitted_project_format(config)
    if not isinstance(lock_scope, tuple) or any(not isinstance(item, str) or not item for item in lock_scope):
        raise ValueError("LockedMutationContext.lock_scope must be a tuple of non-empty lock names.")
    if require_fence and fence is None:
        raise ValueError("LockedMutationContext requires an explicit MutationFenceCapability.")
    if fence is not None and not isinstance(fence, MutationFenceCapability):
        raise TypeError("LockedMutationContext.fence must implement MutationFenceCapability.")
    return LockedMutationContext(config=config, lock_scope=lock_scope, fence=fence)


__all__ = [
    "open_locked_mutation_context",
    "open_read_context",
    "open_write_handle",
]
