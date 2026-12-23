"""Content-addressed immutable ``BlobStore`` with ``EEXIST`` timestamp refresh.

Pure storage mechanism module: zero ``.locks``, ``.os_env``, ``fcntl``, or ``kernel/`` imports.
"""

from __future__ import annotations

import errno
import os
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .codec import canonical_json_bytes, decode_strict_json_object
from .errors import (
    AlreadyExistsError,
    BlobCorruptionError,
    CellDurabilityError,
    InvalidFileTypeError,
    RecordSizeError,
    SymlinkRejectedError,
)
from .store import (
    _READ_CHUNK_SIZE,
    _REG_READ_FLAGS,
    DirectorySyncBatch,
    assert_writable,
    check_io_boundary,
    check_mutation_fence,
    create_if_absent_bytes,
    ensure_directory,
    ensure_file_and_parent_durable,
    open_directory_nofollow,
    read_bytes_limited,
    sha256_bytes,
    unlink_if_same_inode,
)

_HEX64_RE = re.compile(r"^[0-9a-f]{64}\Z")
_DEFAULT_MAX_BLOB_BYTES = 16 * 1024 * 1024
_BLOB_OPEN_FLAGS = _REG_READ_FLAGS


def _verify_blob_entry_matches_fd(
    parent_fd: int,
    leaf: str,
    fd_stat: os.stat_result,
    blob_path: Path,
    digest: str,
) -> None:
    try:
        entry_stat = os.lstat(leaf, dir_fd=parent_fd)
    except FileNotFoundError as exc:
        raise BlobCorruptionError(f"existing blob {digest} disappeared during reuse: {blob_path}") from exc
    if not stat.S_ISREG(entry_stat.st_mode) or (entry_stat.st_dev, entry_stat.st_ino) != (
        fd_stat.st_dev,
        fd_stat.st_ino,
    ):
        raise BlobCorruptionError(f"existing blob {digest} inode replaced during reuse: {blob_path}")


def _validate_digest(digest: str) -> str:
    if not isinstance(digest, str) or _HEX64_RE.fullmatch(digest) is None:
        raise BlobCorruptionError(f"invalid blob SHA-256 digest: {digest!r}")
    return digest


@dataclass(frozen=True, slots=True)
class BlobRef:
    """Reference to a verified content-addressed immutable blob on disk."""

    sha256: str
    size_bytes: int
    path: Path


class BlobStore:
    """Content-addressed immutable object store at ``<root>/[<prefix>/]<sha256>.json``.

    On ``EEXIST`` reuse, verifies the existing blob's SHA-256, refreshes its
    ``mtime``/``ctime`` via ``os.utime(..., follow_symlinks=False)`` through an
    anchored parent ``dir_fd``, and syncs the parent directory so concurrent
    unreferenced-blob GC cannot delete a newly re-referenced inode.
    """

    def __init__(
        self,
        root: Path,
        *,
        staging_dir: Path | None = None,
        shard_prefix_len: int = 0,
        max_bytes: int = _DEFAULT_MAX_BLOB_BYTES,
    ) -> None:
        if type(shard_prefix_len) is not int or not (0 <= shard_prefix_len <= 8):
            raise ValueError(f"shard_prefix_len must be an int in [0, 8], got {shard_prefix_len!r}")
        if type(max_bytes) is not int or max_bytes < 1:
            raise ValueError(f"max_bytes must be a positive int, got {max_bytes!r}")
        self._root: Path = Path(root)
        self._staging_dir: Path | None = Path(staging_dir) if staging_dir is not None else None
        self._shard_prefix_len: int = shard_prefix_len
        self._max_bytes: int = max_bytes

    def _blob_path(self, digest: str) -> Path:
        valid = _validate_digest(digest)
        if self._shard_prefix_len == 0:
            return self._root / f"{valid}.json"
        return self._root / valid[: self._shard_prefix_len] / f"{valid}.json"

    def _verify_current_parent_and_entry(
        self,
        blob_path: Path,
        orig_parent_stat: os.stat_result,
        fd_stat: os.stat_result,
        digest: str,
        *,
        sync_parent: bool,
    ) -> None:
        leaf = blob_path.name
        try:
            with open_directory_nofollow(blob_path.parent) as cur_parent_fd:
                cur_parent_stat = os.fstat(cur_parent_fd)
                if (cur_parent_stat.st_dev, cur_parent_stat.st_ino) != (
                    orig_parent_stat.st_dev,
                    orig_parent_stat.st_ino,
                ):
                    raise BlobCorruptionError(
                        f"blob_parent_or_entry_replaced_during_reuse: parent replaced for {blob_path} ({digest})"
                    )
                _verify_blob_entry_matches_fd(cur_parent_fd, leaf, fd_stat, blob_path, digest)
                if sync_parent:
                    os.fsync(cur_parent_fd)
        except (FileNotFoundError, SymlinkRejectedError, InvalidFileTypeError) as exc:
            raise BlobCorruptionError(
                f"blob_parent_or_entry_replaced_during_reuse: parent changed for {blob_path} ({digest})"
            ) from exc

    def _reuse_existing_blob(
        self,
        blob_path: Path,
        digest: str,
        *,
        dir_sync_batch: DirectorySyncBatch | None,
    ) -> None:
        with open_directory_nofollow(blob_path.parent) as parent_fd:
            orig_parent_stat = os.fstat(parent_fd)
            leaf = blob_path.name
            try:
                fd = os.open(leaf, _BLOB_OPEN_FLAGS, dir_fd=parent_fd)
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise SymlinkRejectedError(f"symlink rejected for blob: {blob_path}") from exc
                raise
            try:
                fd_stat = os.fstat(fd)
                if not stat.S_ISREG(fd_stat.st_mode):
                    raise InvalidFileTypeError(f"blob target is not a regular file: {blob_path}")
                if fd_stat.st_size > self._max_bytes:
                    raise BlobCorruptionError(f"existing blob {digest} exceeds max_bytes ({self._max_bytes})")
                buf = bytearray()
                while len(buf) <= self._max_bytes:
                    chunk = os.read(fd, min(_READ_CHUNK_SIZE, self._max_bytes + 1 - len(buf)))
                    if not chunk:
                        break
                    buf.extend(chunk)
                if len(buf) > self._max_bytes:
                    raise BlobCorruptionError(f"existing blob {digest} exceeds max_bytes ({self._max_bytes})")
                actual_digest = sha256_bytes(bytes(buf))
                if actual_digest != digest:
                    raise BlobCorruptionError(
                        f"existing blob {digest} failed SHA-256 verification (got {actual_digest})"
                    )
                _verify_blob_entry_matches_fd(parent_fd, leaf, fd_stat, blob_path, digest)
                os.utime(fd, None)
            finally:
                os.close(fd)
        self._verify_current_parent_and_entry(
            blob_path,
            orig_parent_stat,
            fd_stat,
            digest,
            sync_parent=dir_sync_batch is None,
        )
        if dir_sync_batch is not None:
            dir_sync_batch.add(blob_path.parent)

    def put_bytes(
        self,
        data: bytes,
        *,
        dir_sync_batch: DirectorySyncBatch | None = None,
    ) -> BlobRef:
        """Store raw bytes by SHA-256 digest, refreshing ``mtime``/``ctime`` on ``EEXIST`` reuse."""
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError(f"data must be bytes-like, got {type(data).__name__}")
        raw = bytes(data)
        if len(raw) > self._max_bytes:
            raise RecordSizeError("blob", len(raw), self._max_bytes)

        digest = sha256_bytes(raw)
        blob_path = self._blob_path(digest)
        check_io_boundary(blob_path)
        assert_writable(blob_path)
        check_mutation_fence(blob_path)
        if self._staging_dir is not None:
            check_io_boundary(self._staging_dir)
            check_mutation_fence(self._staging_dir)

        ensure_directory(blob_path.parent)
        try:
            create_if_absent_bytes(
                blob_path,
                raw,
                staging_dir=self._staging_dir,
                dir_sync_batch=dir_sync_batch,
            )
        except AlreadyExistsError:
            self._reuse_existing_blob(blob_path, digest, dir_sync_batch=dir_sync_batch)

        return BlobRef(sha256=digest, size_bytes=len(raw), path=blob_path)

    def put_json(
        self,
        value: Mapping[str, Any],
        *,
        dir_sync_batch: DirectorySyncBatch | None = None,
    ) -> BlobRef:
        """Encode ``value`` with canonical JSON and delegate to ``put_bytes``."""
        encoded = canonical_json_bytes(value, max_bytes=self._max_bytes, record_type="blob_json")
        return self.put_bytes(encoded, dir_sync_batch=dir_sync_batch)

    def get_bytes(self, digest: str, *, ensure_durable: bool = False) -> bytes:
        """Read and SHA-256-verify a stored blob, optionally ensuring file and parent durability."""
        blob_path = self._blob_path(digest)
        raw = read_bytes_limited(blob_path, max_bytes=self._max_bytes, record_type="blob")
        actual_digest = sha256_bytes(raw)
        if actual_digest != digest:
            raise BlobCorruptionError(f"blob {digest} failed SHA-256 verification (got {actual_digest})")
        if ensure_durable:
            ensure_file_and_parent_durable(blob_path, expected_sha256=digest, max_bytes=self._max_bytes)
        return raw

    def get_json(self, digest: str, *, ensure_durable: bool = False) -> dict[str, Any]:
        """Read, SHA-256-verify, and strictly decode a stored JSON object blob."""
        raw = self.get_bytes(digest, ensure_durable=ensure_durable)
        return decode_strict_json_object(raw, max_bytes=self._max_bytes, record_type="blob_json")

    def verify(self, digest: str, *, ensure_durable: bool = False) -> bool:
        """Return ``True`` when the blob exists, matches ``digest``, and satisfies durability if requested."""
        self._blob_path(digest)
        try:
            self.get_bytes(digest, ensure_durable=ensure_durable)
        except (
            FileNotFoundError,
            BlobCorruptionError,
            CellDurabilityError,
            RecordSizeError,
            InvalidFileTypeError,
            SymlinkRejectedError,
        ):
            return False
        return True

    def delete_unreferenced(self, digest: str) -> bool:
        """Unlink ``digest`` by matching ``(st_dev, st_ino)``; return ``False`` if absent."""
        blob_path = self._blob_path(digest)
        check_io_boundary(blob_path)
        assert_writable(blob_path)
        check_mutation_fence(blob_path)
        try:
            with open_directory_nofollow(blob_path.parent) as parent_fd:
                try:
                    st = os.lstat(blob_path.name, dir_fd=parent_fd)
                except FileNotFoundError:
                    return False
                if stat.S_ISLNK(st.st_mode):
                    raise SymlinkRejectedError(f"symlink rejected for blob deletion: {blob_path}")
                if not stat.S_ISREG(st.st_mode):
                    raise InvalidFileTypeError(f"blob target is not a regular file: {blob_path}")
        except FileNotFoundError:
            return False
        return unlink_if_same_inode(blob_path, st.st_dev, st.st_ino)


__all__ = (
    "BlobRef",
    "BlobStore",
)
