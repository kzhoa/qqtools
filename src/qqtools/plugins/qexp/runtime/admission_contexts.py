"""Scoped, process-local admission contexts wrapping RootConfig."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ..config_types import RootConfig
from .mutation_contracts import MutationFenceCapability


def _require_root_config(config: object, *, context_name: str) -> RootConfig:
    if not isinstance(config, RootConfig):
        raise TypeError(f"{context_name} requires a RootConfig instance, got {type(config).__name__}.")
    return config


@dataclass(frozen=True, slots=True)
class ProjectReadContext:
    """Scoped read-only context for queries and read-only observation."""

    config: RootConfig
    mutating: Literal[False] = False

    def __post_init__(self) -> None:
        _require_root_config(self.config, context_name="ProjectReadContext")
        if self.mutating is not False:
            raise ValueError("ProjectReadContext.mutating must be False.")


@dataclass(frozen=True, slots=True)
class WriteHandle:
    """Scoped fenced mutating entrypoint over RootConfig."""

    config: RootConfig
    fence: MutationFenceCapability | None = None

    def __post_init__(self) -> None:
        _require_root_config(self.config, context_name="WriteHandle")
        if self.fence is not None and not isinstance(self.fence, MutationFenceCapability):
            raise TypeError("WriteHandle.fence must implement MutationFenceCapability or be None.")

    def before_write(self) -> None:
        """Invoke the attached mutation fence if present."""
        if self.fence is not None:
            self.fence.before_write()


@dataclass(frozen=True, slots=True)
class LockedMutationContext:
    """Authoritative lock-held mutation token for write-ahead transactions."""

    config: RootConfig
    lock_scope: tuple[str, ...] = ()
    fence: MutationFenceCapability | None = None

    def __post_init__(self) -> None:
        _require_root_config(self.config, context_name="LockedMutationContext")
        if self.fence is not None and not isinstance(self.fence, MutationFenceCapability):
            raise TypeError("LockedMutationContext.fence must implement MutationFenceCapability or be None.")

    def before_write(self) -> None:
        """Invoke the attached mutation fence if present."""
        if self.fence is not None:
            self.fence.before_write()


@dataclass(frozen=True, slots=True)
class AdminRecoveryContext:
    """Explicitly authorized, fenced recovery/activation context.

    Must never be implicitly constructed from an ordinary WriteHandle or ProjectReadContext.
    """

    config: RootConfig
    resume_only: bool
    expected_project_id: str
    fence_verified: bool

    def __post_init__(self) -> None:
        _require_root_config(self.config, context_name="AdminRecoveryContext")
        if type(self.resume_only) is not bool:
            raise TypeError("AdminRecoveryContext.resume_only must be a bool.")
        if not isinstance(self.expected_project_id, str) or not self.expected_project_id.strip():
            raise ValueError("AdminRecoveryContext.expected_project_id must be a non-empty string.")
        if self.fence_verified is not True:
            raise ValueError("AdminRecoveryContext requires fence_verified=True.")

    @classmethod
    def authorize(
        cls,
        config: RootConfig,
        *,
        expected_project_id: str,
        resume_only: bool,
        fence_verified: bool,
    ) -> AdminRecoveryContext:
        """Construct an AdminRecoveryContext only with explicit authorization metadata."""
        return cls(
            config=config,
            resume_only=resume_only,
            expected_project_id=expected_project_id,
            fence_verified=fence_verified,
        )


__all__ = [
    "AdminRecoveryContext",
    "LockedMutationContext",
    "ProjectReadContext",
    "WriteHandle",
]
