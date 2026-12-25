"""Dual-bounded immutable paging, CRC32 framed journal, and bounded directory scanners.

Pure storage mechanism module: zero ``seekdir``/``telldir``, zero ``ctypes._Dirent``,
zero ``json``, zero ``fcntl``, zero ``Path.resolve()``, and zero ``kernel/`` imports.
"""

from __future__ import annotations

import ctypes
import errno
import os
import platform
import posixpath
import re
import stat
import struct
import sys
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .codec import canonical_json_bytes, decode_strict_json_object
from .errors import (
    BlobCorruptionError,
    InvalidFileTypeError,
    JournalCorruptionError,
    RecordSizeError,
    StrictJsonError,
    SymlinkRejectedError,
)
from .locks import LockHierarchy, LockKey
from .store import (
    _DIR_OPEN_FLAGS,
    _READ_CHUNK_SIZE,
    _REG_READ_FLAGS,
    DirectorySyncBatch,
    _before_write_path,
    _lexical_normpath_bytes,
    _raw_abs_bytes,
    _write_all,
    check_io_boundary,
    create_if_absent_bytes,
    ensure_directory,
    ensure_file_and_parent_durable,
    fsync_directory,
    open_directory_nofollow,
    read_bytes_limited,
    sha256_bytes,
    unlink_if_same_inode,
)

_DEFAULT_MAX_FRAME_BYTES = 262_144
_DEFAULT_MAX_SEGMENT_BYTES = 16 * 1024 * 1024

_DIR_OPEN_NOFOLLOW_FLAGS = _DIR_OPEN_FLAGS
_SEG_READ_FLAGS = _REG_READ_FLAGS
_SEG_RDWR_FLAGS = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
_SEG_CREATE_FLAGS = _SEG_RDWR_FLAGS | os.O_CREAT | os.O_EXCL

_SEGMENT_FILE_RE = re.compile(r"^([0-9]{8})\.jsonl\Z")
_FRAME_LEN_RE = re.compile(rb"^[1-9][0-9]*\Z")
_FRAME_CRC_RE = re.compile(rb"^[0-9a-f]{8}\Z")
_ASCII_DIGITS = frozenset(b"0123456789")
_LOWER_HEX = frozenset(b"0123456789abcdef")


def _require_positive_int(value: Any, field_name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{field_name} must be a strict int >= 1, got {value!r}")
    return value


def _require_non_negative_int(value: Any, field_name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{field_name} must be a strict int >= 0, got {value!r}")
    return value


def _has_dotdot_component(raw_path: bytes) -> bool:
    return any(seg == b".." for seg in raw_path.split(b"/"))


def _raw_abs_segments(path: Path) -> list[bytes]:
    return [seg for seg in _raw_abs_bytes(path).split(b"/") if seg and seg != b"."]


_lexical_abs_bytes = _lexical_normpath_bytes


def _read_fd_bytes(fd: int, *, max_bytes: int | None = None) -> bytes:
    buf = bytearray()
    while True:
        if max_bytes is None:
            want = _READ_CHUNK_SIZE
        else:
            remaining = max_bytes - len(buf)
            if remaining <= 0:
                break
            want = min(_READ_CHUNK_SIZE, remaining)
        chunk = os.read(fd, want)
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


# ---------------------------------------------------------------------------
# Dual-bounded immutable paging (functional family; no PagedStore class)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PageBudget:
    """Dual item-count and encoded-byte budget for immutable pages."""

    max_items: int = 64
    max_bytes: int = 16_384

    def __post_init__(self) -> None:
        _require_positive_int(self.max_items, "max_items")
        _require_positive_int(self.max_bytes, "max_bytes")


@dataclass(frozen=True, slots=True)
class PageSlice:
    """One packed slice satisfying both item-count and byte-size budgets."""

    page_index: int
    items: tuple[Mapping[str, Any], ...]
    estimated_bytes: int


@dataclass(frozen=True, slots=True)
class PageDigestRef:
    """Published immutable page location, SHA-256 digest, and size metadata."""

    path: Path
    sha256: str
    item_count: int
    byte_size: int


def pack_pages(
    items: Sequence[Mapping[str, Any]],
    *,
    budget: PageBudget = PageBudget(),
    header_overhead_bytes: int = 256,
    blob_spiller: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
) -> tuple[PageSlice, ...]:
    """Pack ``items`` sequentially into slices respecting both ``max_items`` and ``max_bytes``.

    When a single item plus ``header_overhead_bytes`` exceeds ``budget.max_bytes``, invokes
    ``blob_spiller`` (if provided) and re-measures; if still oversized, raises ``RecordSizeError``.
    """
    _require_non_negative_int(header_overhead_bytes, "header_overhead_bytes")
    if not items:
        return ()

    pages: list[PageSlice] = []
    current_items: list[Mapping[str, Any]] = []
    current_bytes = header_overhead_bytes

    for item in items:
        effective_item: Mapping[str, Any] = item
        item_size = len(canonical_json_bytes(effective_item, record_type="page_item"))
        single_total = header_overhead_bytes + item_size

        if single_total > budget.max_bytes:
            if blob_spiller is None:
                raise RecordSizeError("page_item", single_total, budget.max_bytes)
            effective_item = blob_spiller(item)
            item_size = len(canonical_json_bytes(effective_item, record_type="page_item"))
            single_total = header_overhead_bytes + item_size
            if single_total > budget.max_bytes:
                raise RecordSizeError("page_item", single_total, budget.max_bytes)

        if not current_items:
            current_items.append(effective_item)
            current_bytes = single_total
        elif len(current_items) + 1 <= budget.max_items and current_bytes + 1 + item_size <= budget.max_bytes:
            current_items.append(effective_item)
            current_bytes += 1 + item_size
        else:
            pages.append(
                PageSlice(
                    page_index=len(pages),
                    items=tuple(current_items),
                    estimated_bytes=current_bytes,
                )
            )
            current_items = [effective_item]
            current_bytes = single_total

    pages.append(
        PageSlice(
            page_index=len(pages),
            items=tuple(current_items),
            estimated_bytes=current_bytes,
        )
    )
    return tuple(pages)


def write_immutable_page(
    path: Path,
    page_envelope: Mapping[str, Any],
    *,
    budget: PageBudget,
    staging_dir: Path | None = None,
    dir_sync_batch: DirectorySyncBatch | None = None,
) -> PageDigestRef:
    """Publish an immutable JSON page via temp-write, fsync, and hard link."""
    target = Path(path)
    raw_items = page_envelope.get("items")
    item_count = len(raw_items) if isinstance(raw_items, (list, tuple)) else 0
    if item_count > budget.max_items:
        raise RecordSizeError("immutable_page_items", item_count, budget.max_items)
    encoded = canonical_json_bytes(
        page_envelope,
        max_bytes=budget.max_bytes,
        record_type="immutable_page",
    )
    create_if_absent_bytes(
        target,
        encoded,
        staging_dir=staging_dir,
        dir_sync_batch=dir_sync_batch,
    )
    return PageDigestRef(
        path=target,
        sha256=sha256_bytes(encoded),
        item_count=item_count,
        byte_size=len(encoded),
    )


def read_immutable_page(
    path: Path,
    *,
    max_bytes: int,
    expected_sha256: str | None = None,
    ensure_durable: bool = False,
) -> dict[str, Any]:
    """Read, optionally verify SHA-256 and durability, and strictly decode an immutable page."""
    target = Path(path)
    raw = read_bytes_limited(target, max_bytes=max_bytes, record_type="immutable_page")
    actual_sha256 = sha256_bytes(raw)
    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        raise BlobCorruptionError(
            f"immutable page SHA-256 mismatch for {target}: expected {expected_sha256}, got {actual_sha256}"
        )
    if ensure_durable:
        ensure_file_and_parent_durable(
            target,
            expected_sha256=actual_sha256,
            max_bytes=max_bytes,
        )
    return decode_strict_json_object(raw, max_bytes=max_bytes, record_type="immutable_page")


# ---------------------------------------------------------------------------
# CRC32 framed append journal
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class JournalPosition:
    """Segment sequence and byte offset cursor within a ``FramedJournal``."""

    segment_seq: int
    byte_offset: int

    def __post_init__(self) -> None:
        _require_positive_int(self.segment_seq, "segment_seq")
        _require_non_negative_int(self.byte_offset, "byte_offset")


@dataclass(frozen=True, slots=True)
class DecodedFrame:
    """One verified journal frame and its exclusive ending byte offset."""

    end_offset: int
    payload: dict[str, Any]


@dataclass(frozen=True, slots=True)
class FrameDecodeResult:
    """Result of decoding sequential frames from a journal segment buffer."""

    frames: tuple[DecodedFrame, ...]
    next_offset: int
    truncated_eof: bool


def encode_frame(payload: Mapping[str, Any], *, max_frame_bytes: int = _DEFAULT_MAX_FRAME_BYTES) -> bytes:
    """Encode ``payload`` as ``<len> <crc32_8hex_lower> <canonical_json_utf8>\\n``."""
    _require_positive_int(max_frame_bytes, "max_frame_bytes")
    if not isinstance(payload, Mapping):
        raise TypeError(f"journal frame payload must be a Mapping, got {type(payload).__name__}")
    payload_bytes = canonical_json_bytes(
        payload,
        max_bytes=max_frame_bytes,
        record_type="journal_frame",
    )
    crc_hex = f"{zlib.crc32(payload_bytes) & 0xFFFFFFFF:08x}".encode("ascii")
    len_ascii = str(len(payload_bytes)).encode("ascii")
    return len_ascii + b" " + crc_hex + b" " + payload_bytes + b"\n"


def _is_valid_length_prefix(tail: bytes, max_frame_bytes: int) -> bool:
    if not tail or tail[0] == ord("0"):
        return False
    if any(b not in _ASCII_DIGITS for b in tail):
        return False
    if len(tail) > len(str(max_frame_bytes)):
        return False
    return int(tail) <= max_frame_bytes


def _is_valid_crc_prefix(tail: bytes) -> bool:
    return len(tail) <= 8 and all(b in _LOWER_HEX for b in tail)


def decode_frames(
    data: bytes,
    *,
    start_offset: int = 0,
    max_frame_bytes: int = _DEFAULT_MAX_FRAME_BYTES,
) -> FrameDecodeResult:
    """Decode sequential CRC32-verified frames starting at ``start_offset``.

    Returns ``truncated_eof=True`` cleanly for an incomplete trailing frame at EOF,
    while raising ``JournalCorruptionError`` for any malformed header, out-of-range
    length, CRC32 mismatch, invalid JSON, or mid-stream truncation.
    """
    _require_non_negative_int(start_offset, "start_offset")
    _require_positive_int(max_frame_bytes, "max_frame_bytes")
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError(f"data must be bytes-like, got {type(data).__name__}")
    raw = bytes(data)
    total = len(raw)
    if start_offset > total:
        raise JournalCorruptionError(f"start_offset {start_offset} exceeds buffer length {total}")

    frames: list[DecodedFrame] = []
    max_len_digits = len(str(max_frame_bytes))
    pos = start_offset
    while pos < total:
        frame_start = pos

        sp1 = raw.find(b" ", pos)
        if sp1 == -1:
            tail = raw[pos:]
            if _is_valid_length_prefix(tail, max_frame_bytes):
                return FrameDecodeResult(tuple(frames), frame_start, True)
            raise JournalCorruptionError(f"corrupt frame length header at offset {frame_start}")

        len_token = raw[pos:sp1]
        if _FRAME_LEN_RE.fullmatch(len_token) is None:
            raise JournalCorruptionError(f"invalid frame length token at offset {frame_start}: {len_token!r}")
        if len(len_token) > max_len_digits:
            raise JournalCorruptionError(
                f"frame length header exceeds maximum digits ({max_len_digits}) at offset {frame_start}"
            )
        payload_len = int(len_token.decode("ascii"))
        if payload_len > max_frame_bytes:
            raise JournalCorruptionError(
                f"frame length {payload_len} exceeds max_frame_bytes {max_frame_bytes} at offset {frame_start}"
            )

        crc_start = sp1 + 1
        sp2 = raw.find(b" ", crc_start)
        if sp2 == -1:
            crc_tail = raw[crc_start:]
            if _is_valid_crc_prefix(crc_tail):
                return FrameDecodeResult(tuple(frames), frame_start, True)
            raise JournalCorruptionError(f"corrupt frame CRC header at offset {frame_start}")

        crc_token = raw[crc_start:sp2]
        if _FRAME_CRC_RE.fullmatch(crc_token) is None:
            raise JournalCorruptionError(f"invalid frame CRC32 token at offset {frame_start}: {crc_token!r}")

        payload_start = sp2 + 1
        payload_end = payload_start + payload_len
        frame_end = payload_end + 1
        if frame_end > total:
            if raw.find(b"\n", payload_start) != -1:
                raise JournalCorruptionError(f"truncated mid-stream frame at offset {frame_start}")
            return FrameDecodeResult(tuple(frames), frame_start, True)

        if raw[payload_end:frame_end] != b"\n":
            raise JournalCorruptionError(f"missing frame newline delimiter at offset {payload_end}")

        payload_bytes = raw[payload_start:payload_end]
        actual_crc = f"{zlib.crc32(payload_bytes) & 0xFFFFFFFF:08x}".encode("ascii")
        if actual_crc != crc_token:
            raise JournalCorruptionError(
                f"frame CRC32 mismatch at offset {frame_start}: "
                f"expected {crc_token.decode('ascii')}, got {actual_crc.decode('ascii')}"
            )

        try:
            payload_obj = decode_strict_json_object(
                payload_bytes,
                max_bytes=max_frame_bytes,
                record_type="journal_frame",
            )
        except (StrictJsonError, RecordSizeError) as exc:
            raise JournalCorruptionError(f"invalid frame JSON payload at offset {frame_start}: {exc}") from exc

        frames.append(DecodedFrame(end_offset=frame_end, payload=payload_obj))
        pos = frame_end

    return FrameDecodeResult(tuple(frames), pos, False)


def _segment_filename(seq: int) -> str:
    return f"{seq:08d}.jsonl"


def _parse_segment_seq(name: str) -> int | None:
    match = _SEGMENT_FILE_RE.fullmatch(name)
    if match is None:
        return None
    seq = int(match.group(1))
    if seq < 1:
        raise JournalCorruptionError(f"invalid zero-sequence journal segment: {name!r}")
    return seq


class FramedJournal:
    """Segmented CRC32-framed append-only JSON journal with torn-EOF recovery."""

    def __init__(
        self,
        stream_dir: Path,
        *,
        max_segment_bytes: int = _DEFAULT_MAX_SEGMENT_BYTES,
        max_frame_bytes: int = _DEFAULT_MAX_FRAME_BYTES,
    ) -> None:
        _require_positive_int(max_segment_bytes, "max_segment_bytes")
        _require_positive_int(max_frame_bytes, "max_frame_bytes")
        self._stream_dir: Path = Path(stream_dir)
        self._max_segment_bytes: int = max_segment_bytes
        self._max_frame_bytes: int = max_frame_bytes

    def _scan_segments_at(self, dir_fd: int) -> list[tuple[int, str, os.stat_result]]:
        entries: list[tuple[int, str, os.stat_result]] = []
        with os.scandir(dir_fd) as it:
            for entry in it:
                name = entry.name
                if not name.endswith(".jsonl"):
                    continue
                try:
                    st = os.lstat(name, dir_fd=dir_fd)
                except FileNotFoundError:
                    continue
                if stat.S_ISLNK(st.st_mode):
                    raise SymlinkRejectedError(f"symlink rejected for journal segment: {self._stream_dir / name}")
                if not stat.S_ISREG(st.st_mode):
                    raise InvalidFileTypeError(f"journal segment is not a regular file: {self._stream_dir / name}")
                seq = _parse_segment_seq(name)
                if seq is not None:
                    entries.append((seq, name, st))
        entries.sort(key=lambda item: item[0])
        return entries

    def list_segments(self) -> tuple[int, ...]:
        """Return sorted segment sequence numbers in ``stream_dir`` (missing dir -> ``()``)."""
        check_io_boundary(self._stream_dir)
        try:
            with open_directory_nofollow(self._stream_dir) as dir_fd:
                return tuple(seq for seq, _, _ in self._scan_segments_at(dir_fd))
        except FileNotFoundError:
            return ()

    def _verify_min_committed_floor(
        self,
        seq: int,
        verified_end: int,
        min_committed_floor: JournalPosition | None,
    ) -> None:
        if min_committed_floor is not None and (seq, verified_end) < (
            min_committed_floor.segment_seq,
            min_committed_floor.byte_offset,
        ):
            raise JournalCorruptionError(
                f"journal_below_min_committed_floor: verified end {seq}:{verified_end} < "
                f"floor {min_committed_floor.segment_seq}:{min_committed_floor.byte_offset}"
            )

    def _open_new_segment(self, dir_fd: int, seq: int) -> int:
        new_name = _segment_filename(seq)
        new_path = self._stream_dir / new_name
        _before_write_path(new_path)
        try:
            return os.open(new_name, _SEG_CREATE_FLAGS, 0o644, dir_fd=dir_fd)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise SymlinkRejectedError(f"symlink rejected for journal segment: {new_path}") from exc
            raise

    def append(
        self,
        payloads: Sequence[Mapping[str, Any]],
        *,
        min_committed_floor: JournalPosition | None = None,
        required_lock: LockKey | None = None,
    ) -> JournalPosition:
        """Append framed payloads with per-frame segment rolling and ordered floor protection."""
        if min_committed_floor is not None and not isinstance(min_committed_floor, JournalPosition):
            raise TypeError(
                f"min_committed_floor must be JournalPosition or None, got {type(min_committed_floor).__name__}"
            )
        _before_write_path(self._stream_dir)
        if required_lock is not None:
            LockHierarchy().assert_held(required_lock, min_mode="exclusive")

        encoded_frames = [encode_frame(p, max_frame_bytes=self._max_frame_bytes) for p in payloads]
        for frame in encoded_frames:
            if len(frame) > self._max_segment_bytes:
                raise RecordSizeError("journal_frame", len(frame), self._max_segment_bytes)

        if not encoded_frames:
            if min_committed_floor is None:
                existing_seqs = self.list_segments()
                if not existing_seqs:
                    return JournalPosition(1, 0)
                last_seq = existing_seqs[-1]
                res = self.read_from(JournalPosition(last_seq, 0))
                return JournalPosition(last_seq, res.next_offset)
            try:
                with open_directory_nofollow(self._stream_dir) as dir_fd:
                    segments = self._scan_segments_at(dir_fd)
                    if not segments:
                        raise JournalCorruptionError("missing_committed_floor_segment")
                    seq, seg_name, _ = segments[-1]
                    seg_path = self._stream_dir / seg_name
                    try:
                        fd = os.open(seg_name, _SEG_READ_FLAGS, dir_fd=dir_fd)
                    except OSError as exc:
                        if exc.errno == errno.ELOOP:
                            raise SymlinkRejectedError(f"symlink rejected for journal segment: {seg_path}") from exc
                        raise
                    try:
                        st = os.fstat(fd)
                        if not stat.S_ISREG(st.st_mode):
                            raise InvalidFileTypeError(f"journal segment is not a regular file: {seg_path}")
                        existing = _read_fd_bytes(fd)
                    finally:
                        os.close(fd)
            except FileNotFoundError as exc:
                raise JournalCorruptionError("missing_committed_floor_segment") from exc
            decoded = decode_frames(existing, start_offset=0, max_frame_bytes=self._max_frame_bytes)
            verified_end = decoded.next_offset if decoded.truncated_eof else len(existing)
            self._verify_min_committed_floor(seq, verified_end, min_committed_floor)
            return JournalPosition(seq, verified_end)

        if min_committed_floor is None:
            ensure_directory(self._stream_dir)
            dir_cm = open_directory_nofollow(self._stream_dir)
            dir_fd = dir_cm.__enter__()
        else:
            try:
                dir_cm = open_directory_nofollow(self._stream_dir)
                dir_fd = dir_cm.__enter__()
            except FileNotFoundError as exc:
                raise JournalCorruptionError("missing_committed_floor_segment") from exc

        cur_fd: int | None = None
        try:
            segments = self._scan_segments_at(dir_fd)
            created_any_segment = False
            if segments:
                cur_seq, seg_name, _ = segments[-1]
                seg_path = self._stream_dir / seg_name
                _before_write_path(seg_path)
                try:
                    cur_fd = os.open(seg_name, _SEG_RDWR_FLAGS, dir_fd=dir_fd)
                except OSError as exc:
                    if exc.errno == errno.ELOOP:
                        raise SymlinkRejectedError(f"symlink rejected for journal segment: {seg_path}") from exc
                    raise
                st = os.fstat(cur_fd)
                if not stat.S_ISREG(st.st_mode):
                    raise InvalidFileTypeError(f"journal segment is not a regular file: {seg_path}")
                os.lseek(cur_fd, 0, os.SEEK_SET)
                existing = _read_fd_bytes(cur_fd)
                decoded = decode_frames(existing, start_offset=0, max_frame_bytes=self._max_frame_bytes)
                verified_end = decoded.next_offset if decoded.truncated_eof else len(existing)
                self._verify_min_committed_floor(cur_seq, verified_end, min_committed_floor)
                if decoded.truncated_eof:
                    os.ftruncate(cur_fd, decoded.next_offset)
                    os.fsync(cur_fd)
                cur_size = verified_end
            else:
                if min_committed_floor is not None:
                    raise JournalCorruptionError("missing_committed_floor_segment")
                cur_seq = 1
                cur_fd = self._open_new_segment(dir_fd, cur_seq)
                cur_size = 0
                created_any_segment = True

            pending_chunks: list[bytes] = []
            write_offset = cur_size

            for frame in encoded_frames:
                if cur_size > 0 and cur_size + len(frame) > self._max_segment_bytes:
                    if pending_chunks:
                        os.lseek(cur_fd, write_offset, os.SEEK_SET)
                        _write_all(cur_fd, b"".join(pending_chunks))
                        os.fsync(cur_fd)
                        pending_chunks.clear()
                    os.close(cur_fd)
                    cur_fd = None

                    cur_seq += 1
                    cur_fd = self._open_new_segment(dir_fd, cur_seq)
                    created_any_segment = True
                    cur_size = 0
                    write_offset = 0

                pending_chunks.append(frame)
                cur_size += len(frame)

            if pending_chunks:
                os.lseek(cur_fd, write_offset, os.SEEK_SET)
                _write_all(cur_fd, b"".join(pending_chunks))
                os.fsync(cur_fd)
            os.close(cur_fd)
            cur_fd = None

            if created_any_segment:
                os.fsync(dir_fd)
            return JournalPosition(cur_seq, cur_size)
        except BaseException:
            if cur_fd is not None:
                try:
                    os.close(cur_fd)
                except OSError:
                    pass
            dir_cm.__exit__(None, None, None)
            raise
        else:
            dir_cm.__exit__(None, None, None)

    def read_from(
        self,
        position: JournalPosition,
        *,
        max_bytes: int | None = None,
    ) -> FrameDecodeResult:
        """Read and verify frames starting at ``position`` (missing segment returns empty result)."""
        if not isinstance(position, JournalPosition):
            raise TypeError(f"position must be JournalPosition, got {type(position).__name__}")
        if max_bytes is not None:
            _require_positive_int(max_bytes, "max_bytes")

        seg_name = _segment_filename(position.segment_seq)
        seg_path = self._stream_dir / seg_name
        check_io_boundary(self._stream_dir)
        check_io_boundary(seg_path)
        try:
            with open_directory_nofollow(self._stream_dir) as dir_fd:
                try:
                    fd = os.open(seg_name, _SEG_READ_FLAGS, dir_fd=dir_fd)
                except FileNotFoundError:
                    return FrameDecodeResult((), position.byte_offset, False)
                except OSError as exc:
                    if exc.errno == errno.ELOOP:
                        raise SymlinkRejectedError(f"symlink rejected for journal segment: {seg_path}") from exc
                    raise
                try:
                    st = os.fstat(fd)
                    if not stat.S_ISREG(st.st_mode):
                        raise InvalidFileTypeError(f"journal segment is not a regular file: {seg_path}")
                    if position.byte_offset > st.st_size:
                        raise JournalCorruptionError(
                            f"read offset {position.byte_offset} exceeds segment {position.segment_seq} "
                            f"size {st.st_size}"
                        )
                    if position.byte_offset == st.st_size:
                        return FrameDecodeResult((), position.byte_offset, False)
                    os.lseek(fd, position.byte_offset, os.SEEK_SET)
                    data = _read_fd_bytes(fd, max_bytes=max_bytes)
                    hit_read_cap = max_bytes is not None and (position.byte_offset + len(data) < st.st_size)
                finally:
                    os.close(fd)
        except FileNotFoundError:
            return FrameDecodeResult((), position.byte_offset, False)

        raw_result = decode_frames(data, start_offset=0, max_frame_bytes=self._max_frame_bytes)
        shifted_frames = tuple(
            DecodedFrame(end_offset=position.byte_offset + frame.end_offset, payload=frame.payload)
            for frame in raw_result.frames
        )
        truncated = False if (hit_read_cap and raw_result.truncated_eof) else raw_result.truncated_eof
        return FrameDecodeResult(
            frames=shifted_frames,
            next_offset=position.byte_offset + raw_result.next_offset,
            truncated_eof=truncated,
        )

    def prune_segments_below(
        self,
        floor_segment_seq: int,
        *,
        required_lock: LockKey | None = None,
    ) -> int:
        """Delete segments with ``seq < floor_segment_seq`` using inode checks and one directory fsync."""
        _require_positive_int(floor_segment_seq, "floor_segment_seq")
        _before_write_path(self._stream_dir)
        if required_lock is not None:
            LockHierarchy().assert_held(required_lock, min_mode="exclusive")

        try:
            with open_directory_nofollow(self._stream_dir) as dir_fd:
                candidates = [
                    (name, st.st_dev, st.st_ino)
                    for seq, name, st in self._scan_segments_at(dir_fd)
                    if seq < floor_segment_seq
                ]
        except FileNotFoundError:
            return 0

        deleted = 0
        for name, expected_dev, expected_ino in candidates:
            if unlink_if_same_inode(self._stream_dir / name, expected_dev, expected_ino, sync_parent=False):
                deleted += 1
        if deleted > 0:
            fsync_directory(self._stream_dir)
        return deleted


# ---------------------------------------------------------------------------
# Zero-ctypes bounded directory scanner
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DirectoryStamp:
    """Identity and metadata change stamp for a directory."""

    dev: int
    ino: int
    ctime_ns: int


@dataclass(frozen=True, slots=True)
class DirectoryPage:
    """Bounded batch of matched entries yielded by ``DirectoryScanner.take``."""

    paths: tuple[Path, ...]
    entries_visited: int
    is_complete: bool


@dataclass(frozen=True, slots=True)
class LexPage:
    """One lexicographically sorted directory page with continuation cursor."""

    names: tuple[str, ...]
    next_cursor: str | None
    has_more: bool
    stamp: DirectoryStamp


@dataclass(frozen=True, slots=True)
class ResumableDirectoryPage:
    """Bounded cold-resumable directory page backed by Linux ``SYS_getdents64`` cookies.

    ``next_cookie`` is the exact opaque kernel ``d_off`` pointing to the entry immediately
    following the last raw entry inspected in this call, or ``None`` when ``is_complete``
    or ``stamp_changed`` is ``True``.
    """

    paths: tuple[Path, ...]
    entries_visited: int
    bytes_read: int
    is_complete: bool
    next_cookie: int | None
    stamp: DirectoryStamp
    stamp_changed: bool


_SYS_GETDENTS64_BY_ARCH: dict[str, int] = {
    "x86_64": 217,
    "aarch64": 61,
    "arm64": 61,
}
_DIRENT64_HEADER_STRUCT = struct.Struct("<QqHB")
_DIRENT64_HEADER_SIZE = _DIRENT64_HEADER_STRUCT.size  # 19 bytes: d_ino, d_off, d_reclen, d_type
_MIN_GETDENTS_BUFFER_BYTES = 280  # 19 header + 255 NAME_MAX + 1 NUL + alignment
_DEFAULT_GETDENTS_BUFFER_BYTES = 16_384
_DEFAULT_MAX_ENTRIES_INSPECTED = 64
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1

_CACHED_GETDENTS64_SYSCALL: tuple[int, Any] | None = None


def _load_getdents64_syscall() -> tuple[int, Any]:
    global _CACHED_GETDENTS64_SYSCALL
    if _CACHED_GETDENTS64_SYSCALL is not None:
        return _CACHED_GETDENTS64_SYSCALL
    if sys.platform != "linux":
        raise OSError(errno.ENOSYS, f"SYS_getdents64 requires Linux, got {sys.platform!r}")
    if ctypes.sizeof(ctypes.c_void_p) != 8:
        raise OSError(
            errno.ENOSYS, f"SYS_getdents64 requires 64-bit ABI, got {ctypes.sizeof(ctypes.c_void_p)}-byte ptr"
        )
    machine = platform.machine()
    sysno = _SYS_GETDENTS64_BY_ARCH.get(machine)
    if sysno is None:
        raise OSError(errno.ENOSYS, f"SYS_getdents64 syscall number unknown for arch {machine!r}")
    libc = ctypes.CDLL(None, use_errno=True)
    syscall_fn = libc.syscall
    syscall_fn.argtypes = [ctypes.c_long, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
    syscall_fn.restype = ctypes.c_long
    _CACHED_GETDENTS64_SYSCALL = (sysno, syscall_fn)
    return _CACHED_GETDENTS64_SYSCALL


def _getdents64_read(dir_fd: int, buf: ctypes.Array[ctypes.c_char], buf_size: int, target: Path) -> int:
    sysno, syscall_fn = _load_getdents64_syscall()
    while True:
        ctypes.set_errno(0)
        n = syscall_fn(sysno, dir_fd, buf, buf_size)
        if n >= 0:
            return int(n)
        err = ctypes.get_errno()
        if err == errno.EINTR:
            continue
        raise OSError(err, os.strerror(err), str(target))


def scan_directory_resumable_page(
    directory: Path,
    *,
    limit: int,
    resume_cookie: int | None = None,
    expected_stamp: DirectoryStamp | None = None,
    suffix: str = ".json",
    select_dirs: bool = False,
    max_entries_inspected: int | None = None,
    buffer_bytes: int = _DEFAULT_GETDENTS_BUFFER_BYTES,
) -> ResumableDirectoryPage:
    """Scan one strictly bounded, cross-process cold-resumable page via ``SYS_getdents64``.

    Opens ``directory`` with ``O_DIRECTORY | O_NOFOLLOW``, verifies ``DirectoryStamp``
    against ``expected_stamp`` if provided (and again after scanning before closing),
    optionally seeks to ``resume_cookie`` (the exact opaque signed 64-bit kernel ``d_off``
    from a prior page), and reads raw ``linux_dirent64`` records until ``limit`` matches
    are collected, ``max_entries_inspected`` raw entries are visited, or EOF is reached.

    If the directory stamp does not match ``expected_stamp`` on open or changes during
    the scan, returns ``stamp_changed=True``, ``is_complete=False``, and ``next_cookie=None``.
    """
    _require_positive_int(limit, "limit")
    if resume_cookie is not None:
        if type(resume_cookie) is not int:
            raise ValueError(f"resume_cookie must be a strict int or None, got {resume_cookie!r}")
        if not (_INT64_MIN <= resume_cookie <= _INT64_MAX):
            raise ValueError(f"resume_cookie out of signed 64-bit range: {resume_cookie!r}")
    if max_entries_inspected is None:
        effective_max_entries = max(limit, _DEFAULT_MAX_ENTRIES_INSPECTED)
    else:
        effective_max_entries = _require_positive_int(max_entries_inspected, "max_entries_inspected")
    _require_positive_int(buffer_bytes, "buffer_bytes")
    if buffer_bytes < _MIN_GETDENTS_BUFFER_BYTES:
        raise ValueError(f"buffer_bytes must be >= {_MIN_GETDENTS_BUFFER_BYTES}, got {buffer_bytes!r}")

    _load_getdents64_syscall()

    target = Path(directory)
    check_io_boundary(target)

    with open_directory_nofollow(target) as dir_fd:
        st = os.fstat(dir_fd)
        current_stamp = DirectoryStamp(dev=st.st_dev, ino=st.st_ino, ctime_ns=st.st_ctime_ns)
        if expected_stamp is not None and current_stamp != expected_stamp:
            return ResumableDirectoryPage(
                paths=(),
                entries_visited=0,
                bytes_read=0,
                is_complete=False,
                next_cookie=None,
                stamp=current_stamp,
                stamp_changed=True,
            )

        if resume_cookie is not None:
            os.lseek(dir_fd, resume_cookie, os.SEEK_SET)

        buf = ctypes.create_string_buffer(buffer_bytes)
        paths: list[Path] = []
        entries_visited = 0
        bytes_read = 0
        last_cookie: int | None = None
        hit_eof = False

        while len(paths) < limit and entries_visited < effective_max_entries:
            n = _getdents64_read(dir_fd, buf, buffer_bytes, target)
            if n == 0:
                hit_eof = True
                break
            bytes_read += n
            raw = buf.raw[:n]
            offset = 0
            while offset < n and len(paths) < limit and entries_visited < effective_max_entries:
                if offset + _DIRENT64_HEADER_SIZE > n:
                    raise OSError(errno.EIO, "truncated linux_dirent64 header", str(target))
                _d_ino, d_off, d_reclen, _d_type = _DIRENT64_HEADER_STRUCT.unpack_from(raw, offset)
                if d_reclen < _DIRENT64_HEADER_SIZE + 1 or d_reclen % 8 != 0 or offset + d_reclen > n:
                    raise OSError(errno.EIO, f"invalid linux_dirent64 d_reclen={d_reclen}", str(target))
                name_start = offset + _DIRENT64_HEADER_SIZE
                try:
                    name_end = raw.index(b"\x00", name_start, offset + d_reclen)
                except ValueError as exc:
                    raise OSError(errno.EIO, "unterminated linux_dirent64 d_name", str(target)) from exc
                raw_name = raw[name_start:name_end]
                offset += d_reclen

                entries_visited += 1
                last_cookie = d_off

                if raw_name in (b".", b".."):
                    continue

                try:
                    entry_st = os.lstat(raw_name, dir_fd=dir_fd)
                except FileNotFoundError:
                    continue

                name = os.fsdecode(raw_name)
                if stat.S_ISLNK(entry_st.st_mode):
                    raise SymlinkRejectedError(f"symlink rejected during resumable directory scan: {target / name}")
                if select_dirs:
                    if not stat.S_ISDIR(entry_st.st_mode):
                        continue
                elif not stat.S_ISREG(entry_st.st_mode):
                    continue
                if suffix and not name.endswith(suffix):
                    continue

                paths.append(target / name)

        end_st = os.fstat(dir_fd)
        end_stamp = DirectoryStamp(dev=end_st.st_dev, ino=end_st.st_ino, ctime_ns=end_st.st_ctime_ns)
        if end_stamp != current_stamp:
            return ResumableDirectoryPage(
                paths=(),
                entries_visited=entries_visited,
                bytes_read=bytes_read,
                is_complete=False,
                next_cookie=None,
                stamp=end_stamp,
                stamp_changed=True,
            )

    if not hit_eof:
        if last_cookie is None or last_cookie == 0:
            raise OSError(errno.EIO, f"unusable linux_dirent64 continuation cookie: {last_cookie!r}", str(target))
        if resume_cookie is not None and last_cookie == resume_cookie:
            raise OSError(
                errno.EIO, f"non-progressing linux_dirent64 continuation cookie: {last_cookie!r}", str(target)
            )

    return ResumableDirectoryPage(
        paths=tuple(paths),
        entries_visited=entries_visited,
        bytes_read=bytes_read,
        is_complete=hit_eof,
        next_cookie=None if hit_eof else last_cookie,
        stamp=current_stamp,
        stamp_changed=False,
    )


def directory_stamp(path: Path) -> DirectoryStamp:
    """Return ``DirectoryStamp(dev, ino, ctime_ns)`` using ``open_directory_nofollow``."""
    target = Path(path)
    check_io_boundary(target)
    with open_directory_nofollow(target) as dir_fd:
        st = os.fstat(dir_fd)
        return DirectoryStamp(dev=st.st_dev, ino=st.st_ino, ctime_ns=st.st_ctime_ns)


def is_path_present(path: Path) -> bool:
    """Return ``True`` if ``path`` exists as a non-symlink entry without following a leaf symlink."""
    target = Path(path)
    check_io_boundary(target)
    norm_bytes = _lexical_abs_bytes(target)
    parent_bytes, leaf_bytes = posixpath.split(norm_bytes)
    if not leaf_bytes:
        try:
            with open_directory_nofollow(Path("/")):
                return True
        except FileNotFoundError:
            return False

    parent_path = Path(os.fsdecode(parent_bytes or b"/"))
    try:
        with open_directory_nofollow(parent_path) as parent_fd:
            st = os.lstat(leaf_bytes, dir_fd=parent_fd)
    except (FileNotFoundError, NotADirectoryError, InvalidFileTypeError):
        return False
    if stat.S_ISLNK(st.st_mode):
        raise SymlinkRejectedError(f"symlink rejected by is_path_present: {target}")
    return True


def validate_regular_within_root(path: Path, root: Path) -> bool:
    """Return ``True`` iff ``path`` descends raw-lexically inside ``root``, traverses no symlinks, and is regular."""
    target = Path(path)
    root_path = Path(root)
    check_io_boundary(target)
    check_io_boundary(root_path)

    raw_target = _raw_abs_bytes(target)
    raw_root = _raw_abs_bytes(root_path)
    if _has_dotdot_component(raw_target) or _has_dotdot_component(raw_root):
        return False

    root_segs = _raw_abs_segments(root_path)
    target_segs = _raw_abs_segments(target)
    if len(target_segs) <= len(root_segs):
        return False
    if target_segs[: len(root_segs)] != root_segs:
        return False
    rel_parts = target_segs[len(root_segs) :]

    open_fds: list[int] = []
    try:
        with open_directory_nofollow(root_path) as root_fd:
            cur_fd = root_fd
            for dir_part in rel_parts[:-1]:
                try:
                    next_fd = os.open(dir_part, _DIR_OPEN_NOFOLLOW_FLAGS, dir_fd=cur_fd)
                except OSError as exc:
                    if exc.errno in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
                        return False
                    raise
                open_fds.append(next_fd)
                cur_fd = next_fd
            try:
                leaf_st = os.lstat(rel_parts[-1], dir_fd=cur_fd)
            except OSError as exc:
                if exc.errno in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
                    return False
                raise
            return stat.S_ISREG(leaf_st.st_mode)
    except (FileNotFoundError, NotADirectoryError, SymlinkRejectedError, InvalidFileTypeError):
        return False
    finally:
        for fd in reversed(open_fds):
            try:
                os.close(fd)
            except OSError:
                pass


class DirectoryScanner:
    """Lazy bounded ``O_DIRECTORY | O_NOFOLLOW`` scanner using ``os.scandir(dir_fd)``."""

    def __init__(self, directory: Path, *, suffix: str = ".json", select_dirs: bool = False) -> None:
        self._directory: Path = Path(directory)
        self._suffix: str = suffix
        self._select_dirs: bool = bool(select_dirs)
        self._dir_fd: int | None = None
        self._scandir_it: Any = None
        self._exhausted: bool = False
        self._closed: bool = False

        check_io_boundary(self._directory)
        with open_directory_nofollow(self._directory) as raw_fd:
            dup_fd = os.dup(raw_fd)
        try:
            self._scandir_it = os.scandir(dup_fd)
            self._dir_fd = dup_fd
        except BaseException:
            os.close(dup_fd)
            raise

    def take(self, limit: int, *, slice_token: object | None = None) -> DirectoryPage:
        """Advance lazily until ``limit`` matching entries are collected or directory ends."""
        del slice_token
        _require_positive_int(limit, "limit")
        check_io_boundary(self._directory)
        if self._closed or self._exhausted or self._dir_fd is None or self._scandir_it is None:
            return DirectoryPage(paths=(), entries_visited=0, is_complete=True)

        paths: list[Path] = []
        visited = 0
        while len(paths) < limit:
            try:
                entry = next(self._scandir_it)
            except StopIteration:
                self._exhausted = True
                break
            visited += 1
            name = entry.name
            try:
                st = os.lstat(name, dir_fd=self._dir_fd)
            except FileNotFoundError:
                continue
            if stat.S_ISLNK(st.st_mode):
                raise SymlinkRejectedError(f"symlink rejected during directory scan: {self._directory / name}")
            if self._select_dirs:
                if not stat.S_ISDIR(st.st_mode):
                    continue
            else:
                if not stat.S_ISREG(st.st_mode):
                    continue
            if self._suffix and not name.endswith(self._suffix):
                continue
            paths.append(self._directory / name)

        return DirectoryPage(paths=tuple(paths), entries_visited=visited, is_complete=self._exhausted)

    def close(self) -> None:
        """Close the underlying ``scandir`` iterator and directory descriptor."""
        if self._closed:
            return
        self._closed = True
        it = self._scandir_it
        self._scandir_it = None
        if it is not None:
            try:
                it.close()
            except OSError:
                pass
        fd = self._dir_fd
        self._dir_fd = None
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass

    def __enter__(self) -> DirectoryScanner:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def scan_directory_lex_page(
    directory: Path,
    *,
    after_name: str | None = None,
    limit: int,
    suffix: str | None = ".json",
) -> LexPage:
    """Return one lexicographically sorted page of non-symlink entry names strictly after ``after_name``."""
    _require_positive_int(limit, "limit")
    target = Path(directory)
    check_io_boundary(target)
    matched: list[str] = []
    with open_directory_nofollow(target) as dir_fd:
        st = os.fstat(dir_fd)
        stamp = DirectoryStamp(dev=st.st_dev, ino=st.st_ino, ctime_ns=st.st_ctime_ns)
        with os.scandir(dir_fd) as it:
            for entry in it:
                name = entry.name
                try:
                    entry_st = os.lstat(name, dir_fd=dir_fd)
                except FileNotFoundError:
                    continue
                if stat.S_ISLNK(entry_st.st_mode):
                    raise SymlinkRejectedError(f"symlink rejected during lex scan: {target / name}")
                if suffix is not None and not name.endswith(suffix):
                    continue
                if after_name is not None and name <= after_name:
                    continue
                matched.append(name)

    matched.sort()
    has_more = len(matched) > limit
    page_names = tuple(matched[:limit])
    next_cursor = page_names[-1] if (has_more and page_names) else None
    return LexPage(
        names=page_names,
        next_cursor=next_cursor,
        has_more=has_more,
        stamp=stamp,
    )


__all__ = (
    "DecodedFrame",
    "DirectoryPage",
    "DirectoryScanner",
    "DirectoryStamp",
    "FrameDecodeResult",
    "JournalPosition",
    "LexPage",
    "PageBudget",
    "PageDigestRef",
    "PageSlice",
    "ResumableDirectoryPage",
    "decode_frames",
    "directory_stamp",
    "encode_frame",
    "is_path_present",
    "pack_pages",
    "read_immutable_page",
    "scan_directory_lex_page",
    "scan_directory_resumable_page",
    "validate_regular_within_root",
    "write_immutable_page",
    "FramedJournal",
)
