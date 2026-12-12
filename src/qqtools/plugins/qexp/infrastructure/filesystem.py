"""Filesystem operations shared by qexp persistence paths."""

from __future__ import annotations

import os
import stat
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

_DIR_OPEN_FLAGS = (
    os.O_RDONLY
    | os.O_DIRECTORY
    | getattr(os, "O_CLOEXEC", 0)
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_NONBLOCK", 0)
)
_REG_OPEN_FLAGS = (
    os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
)


def fsync_directory(
    path: Path,
    *,
    before_fsync: Callable[[], None] | None = None,
) -> None:
    """Fsync a real directory without following symlinks."""
    descriptor = os.open(path, _DIR_OPEN_FLAGS)
    try:
        if before_fsync is not None:
            before_fsync()
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_replace_bytes_advisory(
    path: Path,
    encoded: bytes,
    *,
    before_replace: Callable[[], None] | None = None,
    before_mkdir: Callable[[], None] | None = None,
) -> None:
    """Atomically replace an advisory file without file or directory fsync."""
    temporary: str | None = None
    try:
        try:
            fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        except FileNotFoundError:
            if before_mkdir is not None:
                before_mkdir()
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        with os.fdopen(fd, "wb") as handle:
            handle.write(encoded)
            handle.flush()
        if before_replace is not None:
            before_replace()
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None and os.path.exists(temporary):
            try:
                os.unlink(temporary)
            except OSError:
                pass


@contextmanager
def open_directory_nofollow(path: Path) -> Iterator[int]:
    """Open a real directory without following symlinks and yield its descriptor."""
    descriptor = os.open(path, _DIR_OPEN_FLAGS)
    try:
        yield descriptor
    finally:
        os.close(descriptor)


def _read_regular_descriptor_limited(
    descriptor: int,
    *,
    max_bytes: int,
    record_type: str,
    label: Path | str,
) -> bytes:
    metadata = os.fstat(descriptor)
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_size > max_bytes:
        raise RuntimeError(f"{record_type} is not a bounded regular file: {label}")
    encoded = bytearray()
    while len(encoded) <= max_bytes:
        chunk = os.read(descriptor, min(8192, max_bytes + 1 - len(encoded)))
        if not chunk:
            break
        encoded.extend(chunk)
    if len(encoded) > max_bytes:
        raise RuntimeError(f"{record_type} exceeds {max_bytes} bytes: {label}")
    return bytes(encoded)


def read_regular_bytes_limited_at(
    dir_fd: int,
    name: str,
    *,
    max_bytes: int,
    record_type: str = "record",
    display_path: Path | None = None,
) -> bytes:
    """Read bounded bytes from a regular file inside dir_fd without following symlinks."""
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer.")
    label: Path | str = display_path if display_path is not None else name
    metadata = os.lstat(name, dir_fd=dir_fd)
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_size > max_bytes:
        raise RuntimeError(f"{record_type} is not a bounded regular file: {label}")

    descriptor = os.open(name, _REG_OPEN_FLAGS, dir_fd=dir_fd)
    try:
        return _read_regular_descriptor_limited(
            descriptor,
            max_bytes=max_bytes,
            record_type=record_type,
            label=label,
        )
    finally:
        os.close(descriptor)


def read_regular_bytes_limited(
    path: Path,
    *,
    max_bytes: int,
    record_type: str = "record",
) -> bytes:
    """Read bounded bytes from a regular file without following symlinks."""
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer.")
    metadata = path.lstat()
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_size > max_bytes:
        raise RuntimeError(f"{record_type} is not a bounded regular file: {path}")

    descriptor = os.open(path, _REG_OPEN_FLAGS)
    try:
        return _read_regular_descriptor_limited(
            descriptor,
            max_bytes=max_bytes,
            record_type=record_type,
            label=path,
        )
    finally:
        os.close(descriptor)
