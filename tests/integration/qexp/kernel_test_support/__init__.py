"""Reusable real-subprocess barriers, crash injection, fs monitor, and git-archive helpers."""

from __future__ import annotations

from .barriers import BarrierTimeoutError, FileEventBarrier, wait_for_condition
from .crash_injection import (
    CRASH_HIT_MARKER_ENV,
    CRASH_POINT_ENV,
    CrashInjectionNotHitError,
    CrashInjectionResult,
    maybe_crash_at,
    run_with_crash_injection,
)
from .fs_monitor import (
    DirectoryMutationError,
    DirectorySnapshot,
    ReadOnlyDirectoryGuard,
    assert_directory_unchanged,
    diff_directory_snapshots,
    snapshot_directory,
)
from .git_archive import (
    FROZEN_V146_ARCHIVE_PATH,
    FROZEN_V146_COMMIT_SHA,
    MaterializedGitSource,
    VersionIdentity,
    has_git_commit,
    materialize_frozen_v146_src,
    materialize_git_src,
    run_python_in_src,
    verify_subprocess_version_identity,
)

__all__ = [
    "CRASH_HIT_MARKER_ENV",
    "CRASH_POINT_ENV",
    "FROZEN_V146_ARCHIVE_PATH",
    "FROZEN_V146_COMMIT_SHA",
    "BarrierTimeoutError",
    "CrashInjectionNotHitError",
    "CrashInjectionResult",
    "DirectoryMutationError",
    "DirectorySnapshot",
    "FileEventBarrier",
    "MaterializedGitSource",
    "ReadOnlyDirectoryGuard",
    "VersionIdentity",
    "assert_directory_unchanged",
    "diff_directory_snapshots",
    "has_git_commit",
    "materialize_frozen_v146_src",
    "materialize_git_src",
    "maybe_crash_at",
    "run_python_in_src",
    "run_with_crash_injection",
    "snapshot_directory",
    "verify_subprocess_version_identity",
    "wait_for_condition",
]
