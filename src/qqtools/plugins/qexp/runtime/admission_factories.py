"""Explicit, narrow admission factories for scoped RootConfig contexts."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from ..config_types import RootConfig
from .admission_contexts import AdminRecoveryContext, LockedMutationContext, ProjectReadContext, WriteHandle
from .locks import schema_lock
from .mutation_contracts import MutationFenceCapability
from .paths import shared_paths
from .project_activation import read_project_id
from .project_contract import pending_initialization
from .project_format import (
    UnsupportedFormatError,
    classify_project_activation_state,
    schema_version_path,
    validate_project_format,
)
from .upgrade.ranked_queue_activation import _verify_active_peers_ranked_capable


class PeersMissingCapabilityError(RuntimeError):
    """Raised when active/eligible peers lack required ranked-queue-v1 capability."""

    def __init__(self, missing_peers: list[str] | tuple[str, ...]) -> None:
        self.missing_peers = tuple(missing_peers)
        super().__init__(
            f"Active/eligible registered peers lack fresh 'ranked-queue-v1': {', '.join(self.missing_peers)}."
        )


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


def authorize_admin_recovery_context(
    *,
    shared_root: Path,
    project_root: Path,
    machine_name: str,
    runtime_root: Path,
    expected_project_id: str,
    fence: MutationFenceCapability | None = None,
    fence_builder: Callable[[RootConfig], MutationFenceCapability] | None = None,
    canonical_paths: bool = True,
    resume_only: bool | None = None,
    check_peer_capabilities: bool = True,
    verify_schema_lock_ready: bool = True,
    require_uncontended_schema_lock: bool = False,
) -> AdminRecoveryContext:
    """Authorize and return a fenced AdminRecoveryContext for legacy/activating recovery.

    Enforces schema readiness, Project ID verification, exclusive schema lock
    readiness, binding fence verification, resume_only policy, and peer
    ranked-queue-v1 capability checks.
    """
    if not isinstance(expected_project_id, str) or not expected_project_id.strip():
        raise ValueError("AdminRecoveryContext requires a non-empty expected_project_id.")
    if resume_only is not None and type(resume_only) is not bool:
        raise TypeError("AdminRecoveryContext.resume_only must be a bool.")
    if fence is not None and fence_builder is not None:
        raise ValueError("Pass either fence or fence_builder, not both.")

    if canonical_paths:
        cfg = RootConfig.from_canonical_paths(shared_root, project_root, machine_name, runtime_root)
    else:
        cfg = RootConfig(
            shared_root=shared_root,
            project_root=project_root,
            machine_name=machine_name,
            runtime_root=runtime_root,
        )

    if not schema_version_path(cfg).exists():
        raise UnsupportedFormatError(None)
    if pending_initialization(cfg) is not None:
        raise RuntimeError("Project initialization is incomplete. Rerun qexp project init.")

    activation_state = classify_project_activation_state(cfg)
    if activation_state not in {"legacy", "activating"}:
        raise UnsupportedFormatError({"activation_state": activation_state})

    actual_pid = read_project_id(cfg.shared_root)
    if actual_pid != expected_project_id:
        raise RuntimeError(
            f"Project identity mismatch for {cfg.shared_root}: expected {expected_project_id!r}, got {actual_pid!r}."
        )

    if verify_schema_lock_ready:
        locks_dir = shared_paths(cfg.shared_root)["locks"]
        if not locks_dir.is_dir() or locks_dir.is_symlink():
            raise RuntimeError(f"Exclusive schema lock directory is not ready under {cfg.shared_root}.")
        if require_uncontended_schema_lock:
            with schema_lock(cfg.shared_root, blocking=False) as acquired:
                if not acquired:
                    raise RuntimeError(f"Exclusive schema lock is currently held under {cfg.shared_root}.")

    resolved_fence = fence_builder(cfg) if fence_builder is not None else fence
    if resolved_fence is None:
        raise ValueError("AdminRecoveryContext requires an explicit MutationFenceCapability.")
    if not isinstance(resolved_fence, MutationFenceCapability):
        raise TypeError("AdminRecoveryContext fence must implement MutationFenceCapability.")
    resolved_fence.before_write()

    resolved_resume_only = (activation_state == "activating") if resume_only is None else resume_only
    if activation_state == "legacy" and not resolved_resume_only and check_peer_capabilities:
        missing_peers = _verify_active_peers_ranked_capable(cfg)
        if missing_peers:
            raise PeersMissingCapabilityError(missing_peers)

    return AdminRecoveryContext.authorize(
        cfg,
        expected_project_id=expected_project_id,
        resume_only=resolved_resume_only,
        fence_verified=True,
    )


__all__ = [
    "PeersMissingCapabilityError",
    "authorize_admin_recovery_context",
    "open_locked_mutation_context",
    "open_read_context",
    "open_write_handle",
]
