"""Directory mutation monitor for proving read-only observation mutates zero files."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path


class DirectoryMutationError(AssertionError):
    """Raised when a guarded directory tree changed during a read-only operation."""


@dataclass(frozen=True, slots=True)
class DirectorySnapshot:
    """Immutable snapshot of regular files and directories under a root path."""

    files: dict[str, tuple[int, int, str]]
    dirs: frozenset[str]


def snapshot_directory(root: Path) -> DirectorySnapshot:
    """Capture relative paths, size, mtime_ns, and SHA-256 digests under *root*."""
    root_path = Path(root)
    files: dict[str, tuple[int, int, str]] = {}
    dirs: set[str] = set()
    if root_path.exists():
        for entry in sorted(root_path.rglob("*")):
            rel = entry.relative_to(root_path).as_posix()
            if entry.is_dir():
                dirs.add(rel)
            elif entry.is_file():
                stat_res = entry.stat()
                digest = hashlib.sha256(entry.read_bytes()).hexdigest()
                files[rel] = (stat_res.st_size, stat_res.st_mtime_ns, digest)
    return DirectorySnapshot(files=files, dirs=frozenset(dirs))


def diff_directory_snapshots(
    before: DirectorySnapshot,
    after: DirectorySnapshot,
) -> dict[str, list[str]]:
    """Return sorted created/deleted/modified file paths and created/deleted dirs."""
    before_keys = set(before.files)
    after_keys = set(after.files)
    created_files = sorted(after_keys - before_keys)
    deleted_files = sorted(before_keys - after_keys)
    modified_files = sorted(path for path in (before_keys & after_keys) if before.files[path] != after.files[path])
    created_dirs = sorted(after.dirs - before.dirs)
    deleted_dirs = sorted(before.dirs - after.dirs)
    return {
        "created_files": created_files,
        "deleted_files": deleted_files,
        "modified_files": modified_files,
        "created_dirs": created_dirs,
        "deleted_dirs": deleted_dirs,
    }


def assert_directory_unchanged(root: Path, before: DirectorySnapshot) -> None:
    """Assert that *root* matches *before* with zero created, deleted, or modified entries."""
    after = snapshot_directory(root)
    diff = diff_directory_snapshots(before, after)
    if any(diff.values()):
        raise DirectoryMutationError(f"Directory {root} mutated during read-only guard: {diff!r}")


class ReadOnlyDirectoryGuard:
    """Context manager asserting zero filesystem mutations inside *root*."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self._before: DirectorySnapshot | None = None

    def __enter__(self) -> ReadOnlyDirectoryGuard:
        self._before = snapshot_directory(self.root)
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if self._before is not None and exc is None:
            assert_directory_unchanged(self.root, self._before)


__all__ = [
    "DirectoryMutationError",
    "DirectorySnapshot",
    "ReadOnlyDirectoryGuard",
    "assert_directory_unchanged",
    "diff_directory_snapshots",
    "snapshot_directory",
]
