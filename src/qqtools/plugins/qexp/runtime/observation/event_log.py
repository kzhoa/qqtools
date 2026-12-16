"""Per-machine framed CRC32 append-only Task observation event log and compaction."""

from __future__ import annotations

import errno
import json
import os
import re
import stat
import threading
import zlib
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ...config_types import RootConfig
from ..locks import exclusive
from ..paths import shared_paths
from ..project_format import project_id
from ..records import TASK_ID_PATTERN, TASK_PHASES, utc_now
from ..store import atomic_replace, check_mutation_fence, read_json_limited, sync_directory_fenced

if TYPE_CHECKING:
    from ..records import TaskRecord

EVENT_LOG_VERSION = 1
DEFAULT_MAX_SEGMENT_BYTES = 16 * 1024 * 1024
MAX_SNAPSHOT_BYTES = 64 * 1024 * 1024
MAX_FRAME_BYTES = 256 * 1024
_SEGMENT_PATTERN = re.compile(r"^([0-9]{8})\.jsonl$")
_SNAPSHOT_PATTERN = re.compile(r"^([0-9]{8})\.json$")
_CRC32_PATTERN = re.compile(r"^[0-9a-f]{8}$")
_LAST_WRITTEN_SEGMENT_MAX = 256
_LAST_WRITTEN_SEGMENT: OrderedDict[tuple[Path, str, str], tuple[int, int, int, int, int]] = OrderedDict()
_LAST_WRITTEN_SEGMENT_LOCK = threading.Lock()


def _canonical_root(cfg: object) -> Path:
    return cfg.shared_root if isinstance(cfg, RootConfig) else cfg.shared_root.resolve()


def _pop_cached_segment(key: tuple[Path, str, str]) -> tuple[int, int, int, int, int] | None:
    with _LAST_WRITTEN_SEGMENT_LOCK:
        return _LAST_WRITTEN_SEGMENT.pop(key, None)


def _set_cached_segment(key: tuple[Path, str, str], witness: tuple[int, int, int, int, int]) -> None:
    with _LAST_WRITTEN_SEGMENT_LOCK:
        if key in _LAST_WRITTEN_SEGMENT:
            _LAST_WRITTEN_SEGMENT.move_to_end(key)
        elif len(_LAST_WRITTEN_SEGMENT) >= _LAST_WRITTEN_SEGMENT_MAX:
            _LAST_WRITTEN_SEGMENT.popitem(last=False)
        _LAST_WRITTEN_SEGMENT[key] = witness


_EVENT_FIELDS = frozenset(
    {
        "op",
        "task_id",
        "submission_operation_id",
        "created_at",
        "task_revision",
        "permanent",
        "group_name",
        "name",
        "phase",
        "phase_changed_at",
    }
)


class EventLogCorruptionError(ValueError):
    """Raised when a committed event-log frame or snapshot fails integrity checks."""


def events_root(cfg: object) -> Path:
    """Return the shared root for Task observation event-log epochs."""
    return shared_paths(cfg.shared_root)["indexes"] / "task-events"


def epoch_dir(cfg: object, epoch: str) -> Path:
    return events_root(cfg) / epoch


def snapshots_dir(cfg: object, epoch: str) -> Path:
    return epoch_dir(cfg, epoch) / "snapshots"


def streams_dir(cfg: object, epoch: str) -> Path:
    return epoch_dir(cfg, epoch) / "streams"


def machine_stream_dir(cfg: object, epoch: str, machine_name: str) -> Path:
    return streams_dir(cfg, epoch) / machine_name


def stream_lock_path(cfg: object, machine_name: str) -> Path:
    return shared_paths(cfg.shared_root)["locks"] / f"task-events-{machine_name}.lock"


def compaction_lock_path(cfg: object, epoch: str) -> Path:
    return shared_paths(cfg.shared_root)["locks"] / f"task-events-compact-{epoch}.lock"


def segment_path(cfg: object, epoch: str, machine_name: str, segment_seq: int) -> Path:
    return machine_stream_dir(cfg, epoch, machine_name) / f"{segment_seq:08d}.jsonl"


def snapshot_path(cfg: object, epoch: str, snapshot_seq: int) -> Path:
    return snapshots_dir(cfg, epoch) / f"{snapshot_seq:08d}.json"


def _resolve_machine_name(cfg: object, machine_name: str | None = None) -> str:
    candidate = machine_name if machine_name is not None else getattr(cfg, "machine_name", None)
    if (
        not isinstance(candidate, str)
        or not candidate
        or "/" in candidate
        or "\\" in candidate
        or candidate in {".", ".."}
    ):
        raise ValueError(f"Invalid machine_name for task event stream: {candidate!r}")
    return candidate


class CommittedTailError(EventLogCorruptionError):
    """A published stream boundary is malformed or no longer covered."""


def _tail_identity(cfg: object, epoch: str, machine: str) -> dict[str, Any]:
    return {"version": 1, "project_id": project_id(cfg.shared_root), "epoch": epoch, "machine": machine}


def _read_tail(cfg: object, epoch: str, machine: str) -> tuple[int, int]:
    """A missing witness gives no lower bound, including on older v2 streams."""
    machine = _resolve_machine_name(cfg, machine)
    path = machine_stream_dir(cfg, epoch, machine) / "committed.json"
    try:
        fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NONBLOCK | os.O_NOFOLLOW)
    except FileNotFoundError:
        return 0, 0
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise CommittedTailError("Task event boundary must not be a symlink.") from exc
        raise
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > 4096:
            raise CommittedTailError("Invalid Task event boundary file.")
        try:
            with os.fdopen(fd, "rb", closefd=False) as source:
                record = json.loads(source.read(4097))
        except (ValueError, RecursionError) as exc:
            raise CommittedTailError("Unreadable Task event boundary.") from exc
    finally:
        os.close(fd)
    if not isinstance(record, dict):
        raise CommittedTailError("Invalid Task event boundary.")
    seq = record.pop("segment_seq", None)
    offset = record.pop("byte_offset", None)
    if (
        type(record.get("version")) is not int
        or record != _tail_identity(cfg, epoch, machine)
        or type(seq) is not int
        or not 1 <= seq <= 99999999
        or type(offset) is not int
        or not 1 <= offset < 1 << 63
    ):
        raise CommittedTailError("Invalid Task event boundary identity or position.")
    return seq, offset


def _check_tail_size(info: os.stat_result, minimum: int) -> None:
    if not stat.S_ISREG(info.st_mode) or info.st_size < minimum:
        raise CommittedTailError("Task event stream is shorter than its published boundary.")


def verify_stream_tail(cfg: object, epoch: str, machine: str) -> tuple[int, int]:
    """Require the witnessed segment or a durable snapshot covering its position."""
    seq, offset = _read_tail(cfg, epoch, machine)
    if not seq:
        return 0, 0
    try:
        info = segment_path(cfg, epoch, machine, seq).lstat()
    except FileNotFoundError:
        # Older compactors do not retire the witness. A newer segment alone
        # cannot establish that the missing one was incorporated.
        snapshot = read_latest_snapshot(cfg, epoch)
        position = snapshot["high_water_marks"].get(machine) if snapshot else None
        if isinstance(position, dict):
            snap_seq, snap_offset = position.get("segment_seq"), position.get("byte_offset")
            if type(snap_seq) is int and type(snap_offset) is int and (snap_seq, snap_offset) >= (seq, offset):
                return 0, 0
        raise CommittedTailError("Missing published Task event segment.") from None
    _check_tail_size(info, offset)
    return seq, offset


def verify_committed_tails(cfg: object, epoch: str) -> None:
    """Inspect one bounded boundary per machine without replaying Task records."""
    with os.scandir(streams_dir(cfg, epoch)) as entries:
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                verify_stream_tail(cfg, epoch, entry.name)


def _validate_event(event: object) -> dict[str, Any]:
    if not isinstance(event, dict) or set(event) != _EVENT_FIELDS:
        raise EventLogCorruptionError("Task event has missing or unknown fields.")
    op = event["op"]
    if op not in {"upsert", "delete"}:
        raise EventLogCorruptionError(f"Unsupported task event op: {op!r}")
    task_id = event["task_id"]
    if not isinstance(task_id, str) or not 1 <= len(task_id) <= 250 or TASK_ID_PATTERN.fullmatch(task_id) is None:
        raise EventLogCorruptionError("Task event task_id is invalid.")
    sub_id = event["submission_operation_id"]
    if sub_id is not None and not isinstance(sub_id, str):
        raise EventLogCorruptionError("Task event submission_operation_id must be a string or null.")
    created_at = event["created_at"]
    if created_at is not None and not isinstance(created_at, str):
        raise EventLogCorruptionError("Task event created_at must be a string or null.")
    task_rev = event["task_revision"]
    if type(task_rev) is not int or task_rev < 0:
        raise EventLogCorruptionError("Task event task_revision must be a nonnegative integer.")
    if type(event["permanent"]) is not bool:
        raise EventLogCorruptionError("Task event permanent flag must be a bool.")
    group_name = event["group_name"]
    if group_name is not None and (not isinstance(group_name, str) or not group_name):
        raise EventLogCorruptionError("Task event group_name must be a non-empty string or null.")
    name = event["name"]
    if name is not None and not isinstance(name, str):
        raise EventLogCorruptionError("Task event name must be a string or null.")
    phase = event["phase"]
    phase_changed_at = event["phase_changed_at"]
    if op == "upsert":
        if phase not in TASK_PHASES:
            raise EventLogCorruptionError(f"Task upsert event has invalid phase: {phase!r}")
        if not isinstance(phase_changed_at, str) or not phase_changed_at:
            raise EventLogCorruptionError("Task upsert event requires phase_changed_at.")
    else:
        if phase is not None and phase not in TASK_PHASES:
            raise EventLogCorruptionError(f"Task delete event has invalid phase: {phase!r}")
        if phase_changed_at is not None and not isinstance(phase_changed_at, str):
            raise EventLogCorruptionError("Task delete event phase_changed_at must be a string or null.")
    return event


def task_to_upsert_event(task: TaskRecord) -> dict[str, Any]:
    """Build a validated upsert event from an authoritative TaskRecord."""
    phase = task.state.get("projection")
    phase_changed_at = task.state.get("phase_changed_at")
    if not isinstance(phase_changed_at, str) or not phase_changed_at:
        phase_changed_at = task.meta.get("updated_at") or task.meta.get("created_at") or utc_now()
    event = {
        "op": "upsert",
        "task_id": task.task_id,
        "submission_operation_id": task.submission_operation_id,
        "created_at": task.meta.get("created_at"),
        "task_revision": int(task.meta.get("revision", 0)),
        "permanent": False,
        "group_name": task.group_name,
        "name": task.name,
        "phase": phase,
        "phase_changed_at": phase_changed_at,
    }
    return _validate_event(event)


def task_to_delete_event(
    task_id: str,
    previous: TaskRecord | None,
    *,
    permanent: bool = False,
    submission_operation_id: str | None = None,
) -> dict[str, Any]:
    """Build a validated delete tombstone event."""
    sub_id = submission_operation_id
    if sub_id is None and previous is not None:
        sub_id = previous.submission_operation_id
    created_at = previous.meta.get("created_at") if previous is not None else None
    task_revision = int(previous.meta.get("revision", 0)) if previous is not None else 0
    event = {
        "op": "delete",
        "task_id": task_id,
        "submission_operation_id": sub_id,
        "created_at": created_at,
        "task_revision": task_revision,
        "permanent": bool(permanent),
        "group_name": previous.group_name if previous is not None else None,
        "name": previous.name if previous is not None else None,
        "phase": previous.state.get("projection") if previous is not None else None,
        "phase_changed_at": previous.state.get("phase_changed_at") if previous is not None else None,
    }
    return _validate_event(event)


def encode_frame(event: dict[str, Any]) -> bytes:
    """Encode one validated event into `<len> <crc32_hex> <json>\\n`."""
    validated = _validate_event(event)
    payload = json.dumps(validated, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if len(payload) > MAX_FRAME_BYTES:
        raise ValueError("Task event frame exceeds maximum size.")
    crc_hex = f"{zlib.crc32(payload) & 0xFFFFFFFF:08x}".encode("ascii")
    return f"{len(payload)} ".encode("ascii") + crc_hex + b" " + payload + b"\n"


def decode_frames(data: bytes, start_offset: int = 0) -> tuple[list[tuple[int, dict[str, Any]]], int, bool]:
    """Decode framed CRC32 lines from `data` starting at logical `start_offset`.

    Returns `(events, next_offset, truncated_eof)` where each item in `events` is
    `(frame_end_offset, event_dict)`. A partial/unterminated frame at the very end
    of the buffer sets `truncated_eof=True` and leaves `next_offset` at the last
    complete frame boundary. Any mid-stream corruption or complete-frame CRC
    mismatch raises `EventLogCorruptionError`.
    """
    events: list[tuple[int, dict[str, Any]]] = []
    pos = 0
    total = len(data)
    while pos < total:
        # Parse `<len> <crc32_hex> <json>\n`
        sp1 = data.find(b" ", pos)
        if sp1 == -1:
            if b"\n" in data[pos:]:
                raise EventLogCorruptionError("Malformed frame header in task event segment.")
            return events, start_offset + pos, True
        len_bytes = data[pos:sp1]
        if not len_bytes.isdigit():
            raise EventLogCorruptionError("Non-numeric frame length in task event segment.")
        payload_len = int(len_bytes)
        if payload_len <= 0 or payload_len > MAX_FRAME_BYTES:
            raise EventLogCorruptionError("Out-of-range frame length in task event segment.")

        sp2 = data.find(b" ", sp1 + 1)
        if sp2 == -1:
            if b"\n" in data[sp1 + 1 :]:
                raise EventLogCorruptionError("Malformed CRC header in task event segment.")
            return events, start_offset + pos, True
        crc_bytes = data[sp1 + 1 : sp2]
        if len(crc_bytes) != 8 or _CRC32_PATTERN.fullmatch(crc_bytes.decode("ascii", errors="replace")) is None:
            raise EventLogCorruptionError("Invalid CRC32 hex field in task event segment.")

        payload_start = sp2 + 1
        payload_end = payload_start + payload_len
        if payload_end >= total:
            # Missing payload bytes or trailing newline at EOF -> torn tail.
            return events, start_offset + pos, True
        if data[payload_end : payload_end + 1] != b"\n":
            raise EventLogCorruptionError("Missing frame delimiter after payload in task event segment.")

        payload = data[payload_start:payload_end]
        actual_crc = f"{zlib.crc32(payload) & 0xFFFFFFFF:08x}".encode("ascii")
        if actual_crc != crc_bytes:
            raise EventLogCorruptionError("CRC32 mismatch in task event frame.")
        try:
            decoded = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise EventLogCorruptionError("Task event frame payload is not valid JSON.") from exc
        event = _validate_event(decoded)
        pos = payload_end + 1
        events.append((start_offset + pos, event))
    return events, start_offset + pos, False


def read_segment_frames(path: Path, start_offset: int = 0) -> tuple[list[tuple[int, dict[str, Any]]], int, bool]:
    """Read framed events from a segment file starting at `start_offset`."""
    if start_offset < 0:
        raise ValueError("start_offset must be nonnegative.")
    flags = os.O_RDONLY | os.O_CLOEXEC | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise EventLogCorruptionError(f"Task event segment is not a regular file: {path}")
        if start_offset > info.st_size:
            raise EventLogCorruptionError("Task event replay offset exceeds segment size.")
        if start_offset == info.st_size:
            return [], info.st_size, False
        os.lseek(fd, start_offset, os.SEEK_SET)
        chunks: list[bytes] = []
        while True:
            chunk = os.read(fd, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
    finally:
        os.close(fd)
    return decode_frames(b"".join(chunks), start_offset=start_offset)


def _list_segment_seqs(directory: Path) -> list[int]:
    try:
        entries = list(os.scandir(directory))
    except FileNotFoundError:
        return []
    seqs: list[int] = []
    for entry in entries:
        match = _SEGMENT_PATTERN.fullmatch(entry.name)
        if match is not None:
            seqs.append(int(match.group(1)))
    seqs.sort()
    return seqs


def _list_snapshot_seqs(directory: Path) -> list[int]:
    try:
        entries = list(os.scandir(directory))
    except FileNotFoundError:
        return []
    seqs: list[int] = []
    for entry in entries:
        match = _SNAPSHOT_PATTERN.fullmatch(entry.name)
        if match is not None:
            seqs.append(int(match.group(1)))
    seqs.sort()
    return seqs


def _repair_torn_eof_locked(path: Path, minimum: int = 0) -> int:
    """Repair a partial/unterminated trailing frame at EOF under the stream lock.

    Returns the valid byte size of the segment after any EOF truncation.
    """
    flags = os.O_RDWR | os.O_CLOEXEC | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        info = os.fstat(fd)
        _check_tail_size(info, minimum)
        if info.st_size == 0:
            return 0
        # Fast path: if the last byte is `\n`, scan backwards to check only the last line
        # unless the last line is malformed (in which case validate from start).
        tail_size = min(info.st_size, MAX_FRAME_BYTES + 64)
        tail_offset = info.st_size - tail_size
        os.lseek(fd, tail_offset, os.SEEK_SET)
        tail = os.read(fd, tail_size)
        if tail.endswith(b"\n"):
            prev_nl = tail.rfind(b"\n", 0, len(tail) - 1)
            last_line = tail[prev_nl + 1 :] if prev_nl != -1 else (tail if tail_offset == 0 else None)
            if last_line is not None:
                try:
                    _events, end_off, truncated = decode_frames(last_line, start_offset=info.st_size - len(last_line))
                    if not truncated and end_off == info.st_size:
                        return info.st_size
                except EventLogCorruptionError:
                    pass
        # Full scan from 0 to locate exact valid EOF offset or raise on mid-stream corruption.
        os.lseek(fd, 0, os.SEEK_SET)
        chunks: list[bytes] = []
        while True:
            chunk = os.read(fd, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        _events, valid_offset, truncated = decode_frames(b"".join(chunks), start_offset=0)
        if valid_offset < minimum:
            raise CommittedTailError("Incomplete frame inside published Task events.")
        if truncated and valid_offset < info.st_size:
            check_mutation_fence(path)
            os.ftruncate(fd, valid_offset)
            os.fsync(fd)
            return valid_offset
        return info.st_size
    finally:
        os.close(fd)


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    written = 0
    while written < len(view):
        count = os.write(fd, view[written:])
        if count <= 0:
            raise OSError("short write while appending task event frame")
        written += count


def append_events(
    cfg: object,
    epoch: str,
    events: Sequence[dict[str, Any]],
    *,
    machine_name: str | None = None,
    max_segment_bytes: int = DEFAULT_MAX_SEGMENT_BYTES,
    publish: bool = False,
) -> tuple[int, int]:
    """Append CRC32 frames and optionally witness the fsynced end before publication."""
    if not events:
        return 0, 0
    machine = _resolve_machine_name(cfg, machine_name)
    encoded = b"".join(encode_frame(event) for event in events)
    stream_dir = machine_stream_dir(cfg, epoch, machine)
    lock_file = stream_lock_path(cfg, machine)
    cache_key = (_canonical_root(cfg), epoch, machine)

    def finish(seq: int, info: os.stat_result) -> tuple[int, int]:
        # The shared stream lock still covers both the fsynced append and its witness.
        if publish:
            atomic_replace(
                stream_dir / "committed.json",
                {**_tail_identity(cfg, epoch, machine), "segment_seq": seq, "byte_offset": info.st_size},
            )
        _set_cached_segment(cache_key, (seq, info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns))
        return seq, info.st_size

    with exclusive(lock_file):
        floor_seq, minimum = verify_stream_tail(cfg, epoch, machine)
        cached = _pop_cached_segment(cache_key)
        if cached is not None:
            cached_seq, cached_dev, cached_ino, cached_size, cached_mtime_ns = cached
            next_path = stream_dir / f"{cached_seq + 1:08d}.jsonl"
            rotated = False
            try:
                next_path.lstat()
            except FileNotFoundError:
                pass
            else:
                rotated = True

            if not rotated:
                active_path = stream_dir / f"{cached_seq:08d}.jsonl"
                fast_flags = os.O_WRONLY | os.O_APPEND | os.O_CLOEXEC | getattr(os, "O_NOFOLLOW", 0)
                fd: int | None = None
                try:
                    fd = os.open(active_path, fast_flags)
                except OSError:
                    fd = None
                if fd is not None:
                    try:
                        info = os.fstat(fd)
                        witness_matches = (
                            stat.S_ISREG(info.st_mode)
                            and (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
                            == (cached_dev, cached_ino, cached_size, cached_mtime_ns)
                            and info.st_size < max_segment_bytes
                        )
                        if witness_matches:
                            check_mutation_fence(active_path)
                            _write_all(fd, encoded)
                            os.fsync(fd)
                            new_info = os.fstat(fd)
                            return finish(cached_seq, new_info)
                    finally:
                        os.close(fd)

        check_mutation_fence(stream_dir)
        created_dir = False
        try:
            stream_dir.mkdir(exist_ok=False)
        except FileExistsError:
            if not stat.S_ISDIR(stream_dir.lstat().st_mode):
                raise NotADirectoryError(f"Task event stream path is not a directory: {stream_dir}")
        else:
            created_dir = True
            sync_directory_fenced(stream_dir.parent)

        seqs = _list_segment_seqs(stream_dir)
        if seqs:
            active_seq = seqs[-1]
            active_path = stream_dir / f"{active_seq:08d}.jsonl"
            current_size = (
                _repair_torn_eof_locked(active_path, minimum)
                if floor_seq == active_seq
                else _repair_torn_eof_locked(active_path)
            )
            if current_size >= max_segment_bytes:
                active_seq += 1
                active_path = stream_dir / f"{active_seq:08d}.jsonl"
                created_segment = True
            else:
                created_segment = False
        else:
            active_seq = 1
            active_path = stream_dir / f"{active_seq:08d}.jsonl"
            created_segment = True

        check_mutation_fence(active_path)
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_CLOEXEC | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(active_path, flags, 0o644)
        try:
            _write_all(fd, encoded)
            os.fsync(fd)
            new_info = os.fstat(fd)
        finally:
            os.close(fd)
        if created_segment or created_dir:
            sync_directory_fenced(stream_dir)
        return finish(active_seq, new_info)


def initialize_epoch(
    cfg: object,
    epoch: str,
    *,
    initial_tasks: dict[str, dict[str, Any]] | None = None,
) -> Path:
    """Create a fresh event-log epoch directory with snapshot 00000001.json."""
    root = epoch_dir(cfg, epoch)
    check_mutation_fence(root)
    snaps = snapshots_dir(cfg, epoch)
    streams = streams_dir(cfg, epoch)
    snaps.mkdir(parents=True, exist_ok=True)
    streams.mkdir(parents=True, exist_ok=True)
    write_snapshot(
        cfg,
        epoch,
        1,
        tasks=initial_tasks or {},
        high_water_marks={},
    )
    sync_directory_fenced(streams)
    sync_directory_fenced(root)
    sync_directory_fenced(events_root(cfg))
    return root


def write_snapshot(
    cfg: object,
    epoch: str,
    snapshot_seq: int,
    *,
    tasks: dict[str, dict[str, Any]],
    high_water_marks: dict[str, dict[str, int]],
) -> Path:
    """Atomically write an immutable event-log snapshot."""
    snaps = snapshots_dir(cfg, epoch)
    check_mutation_fence(snaps)
    snaps.mkdir(parents=True, exist_ok=True)
    document = {
        "version": EVENT_LOG_VERSION,
        "project_id": project_id(cfg.shared_root),
        "epoch": epoch,
        "snapshot_seq": snapshot_seq,
        "created_at": utc_now(),
        "high_water_marks": high_water_marks,
        "tasks": tasks,
    }
    path = snapshot_path(cfg, epoch, snapshot_seq)
    atomic_replace(path, document)
    return path


def _validate_snapshot(cfg: object, epoch: str, value: object) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise EventLogCorruptionError("Task event snapshot must be a JSON object.")
    if value.get("version") != EVENT_LOG_VERSION:
        raise EventLogCorruptionError("Task event snapshot version is unsupported.")
    if value.get("project_id") != project_id(cfg.shared_root):
        raise EventLogCorruptionError("Task event snapshot project_id mismatch.")
    if value.get("epoch") != epoch:
        raise EventLogCorruptionError("Task event snapshot epoch mismatch.")
    if type(value.get("snapshot_seq")) is not int or value["snapshot_seq"] <= 0:
        raise EventLogCorruptionError("Task event snapshot_seq is invalid.")
    if not isinstance(value.get("high_water_marks"), dict) or not isinstance(value.get("tasks"), dict):
        raise EventLogCorruptionError("Task event snapshot payload is invalid.")
    return value


def read_latest_snapshot(cfg: object, epoch: str) -> dict[str, Any] | None:
    """Read and validate the latest snapshot in `epoch`, or return None if absent."""
    snaps = snapshots_dir(cfg, epoch)
    seqs = _list_snapshot_seqs(snaps)
    if not seqs:
        return None
    latest = seqs[-1]
    path = snaps / f"{latest:08d}.json"
    value = read_json_limited(path, max_bytes=MAX_SNAPSHOT_BYTES, record_type="task_event_snapshot")
    return _validate_snapshot(cfg, epoch, value)


def list_machine_streams(cfg: object, epoch: str) -> list[tuple[str, list[int]]]:
    """Return sorted `(machine_name, [segment_seq, ...])` for an epoch."""
    base = streams_dir(cfg, epoch)
    try:
        entries = sorted(os.scandir(base), key=lambda item: item.name)
    except FileNotFoundError:
        return []
    result: list[tuple[str, list[int]]] = []
    for entry in entries:
        if entry.is_dir(follow_symlinks=False):
            seqs = _list_segment_seqs(Path(entry.path))
            result.append((entry.name, seqs))
    return result


def compute_stream_watermark(
    cfg: object,
    epoch: str,
    *,
    closed_segment_sizes: Mapping[tuple[str, int], int] | None = None,
    streams: list[tuple[str, list[int]]] | None = None,
) -> tuple[int, list[tuple[str, list[int]]], dict[tuple[str, int], int]]:
    """Compute a fast monotonic watermark by scanning streams before snapshots."""
    resolved_streams = list_machine_streams(cfg, epoch) if streams is None else streams
    total_bytes = 0
    total_segments = 0
    observed_closed: dict[tuple[str, int], int] = {}
    for machine_name, seqs in resolved_streams:
        floor_seq, minimum = _read_tail(cfg, epoch, machine_name)
        if floor_seq and floor_seq not in seqs:
            verify_stream_tail(cfg, epoch, machine_name)
        if not seqs:
            continue
        max_seq = seqs[-1]
        stream_dir = machine_stream_dir(cfg, epoch, machine_name)
        for seq in seqs:
            if closed_segment_sizes is not None and seq < max_seq and seq != floor_seq:
                cached_size = closed_segment_sizes.get((machine_name, seq))
                if cached_size is not None:
                    total_bytes += cached_size
                    total_segments += seq
                    continue
            st = (stream_dir / f"{seq:08d}.jsonl").lstat()
            if seq == floor_seq:
                _check_tail_size(st, minimum)
            if stat.S_ISREG(st.st_mode):
                total_bytes += st.st_size
                total_segments += seq
                if seq < max_seq:
                    observed_closed[(machine_name, seq)] = st.st_size
    snaps = _list_snapshot_seqs(snapshots_dir(cfg, epoch))
    latest_snap = snaps[-1] if snaps else 0
    watermark = (latest_snap << 48) + (total_segments << 32) + total_bytes
    return watermark, resolved_streams, observed_closed


def current_stream_watermark(cfg: object, epoch: str) -> int:
    """Compute a stream watermark after checking published boundaries."""
    watermark, _streams, _observed_closed = compute_stream_watermark(cfg, epoch)
    return watermark


def merge_event_into_map(
    tasks: dict[str, dict[str, Any]],
    event: dict[str, Any],
    *,
    stream_machine: str = "",
    stream_segment: int = 0,
    stream_offset: int = 0,
    rolled_back_subs: set[tuple[str, str]] | None = None,
    submission_rows: dict[tuple[str, str], dict[str, Any]] | None = None,
) -> None:
    """Deterministically merge one event into an in-memory task state map."""
    task_id = event["task_id"]
    existing = tasks.get(task_id)
    ev_op = event["op"]
    ev_permanent = bool(event["permanent"])
    ev_sub = event.get("submission_operation_id") or ""
    ev_created = event.get("created_at") or ""
    ev_rev = int(event.get("task_revision", 0))

    new_row = {
        "task_id": task_id,
        "submission_operation_id": ev_sub,
        "created_at": ev_created,
        "task_revision": ev_rev,
        "deleted": ev_op == "delete",
        "permanent": ev_op == "delete" and ev_permanent,
        "group_name": event.get("group_name"),
        "name": event.get("name"),
        "phase": event.get("phase"),
        "phase_changed_at": event.get("phase_changed_at"),
        "stream_machine": stream_machine,
        "stream_segment": stream_segment,
        "stream_offset": stream_offset,
    }

    if existing is not None and existing.get("permanent"):
        return
    if ev_op == "delete" and ev_permanent:
        tasks[task_id] = new_row
        if submission_rows is not None:
            for key in [k for k in submission_rows if k[0] == task_id]:
                del submission_rows[key]
        return

    if submission_rows is not None and rolled_back_subs is not None:
        if ev_op == "delete":
            rolled_back_subs.add((task_id, ev_sub))
            submission_rows.pop((task_id, ev_sub), None)
            # Recompute live winner from any surviving distinct submissions for task_id.
            survivors = [row for (tid, _sub), row in submission_rows.items() if tid == task_id]
            if survivors:
                tasks[task_id] = max(
                    survivors,
                    key=lambda r: (r.get("created_at") or "", r.get("submission_operation_id") or ""),
                )
            else:
                tasks[task_id] = new_row
            return

        # ev_op == "upsert"
        same_stream_recreate = (
            existing is not None
            and existing.get("deleted")
            and not existing.get("permanent")
            and (existing.get("submission_operation_id") or "") == ev_sub
            and bool(stream_machine)
            and stream_machine == existing.get("stream_machine", "")
            and (stream_segment, stream_offset) > (existing.get("stream_segment", 0), existing.get("stream_offset", 0))
        )
        if (task_id, ev_sub) in rolled_back_subs:
            if same_stream_recreate:
                rolled_back_subs.discard((task_id, ev_sub))
            else:
                return

        prev_sub_row = submission_rows.get((task_id, ev_sub))
        if prev_sub_row is None:
            submission_rows[(task_id, ev_sub)] = new_row
        else:
            prev_rev = int(prev_sub_row.get("task_revision", 0))
            same_stream_newer = (
                bool(stream_machine)
                and stream_machine == prev_sub_row.get("stream_machine", "")
                and (stream_segment, stream_offset)
                > (prev_sub_row.get("stream_segment", 0), prev_sub_row.get("stream_offset", 0))
            )
            if ev_rev > prev_rev or (ev_rev == prev_rev and same_stream_newer):
                submission_rows[(task_id, ev_sub)] = new_row

        survivors = [row for (tid, _sub), row in submission_rows.items() if tid == task_id]
        tasks[task_id] = max(
            survivors,
            key=lambda r: (r.get("created_at") or "", r.get("submission_operation_id") or ""),
        )
        return

    if existing is None:
        tasks[task_id] = new_row
        return

    ex_sub = existing.get("submission_operation_id") or ""
    ex_created = existing.get("created_at") or ""
    ex_rev = int(existing.get("task_revision", 0))
    if ev_sub != ex_sub:
        if existing.get("deleted") and ev_op == "upsert":
            tasks[task_id] = new_row
            return
        if not existing.get("deleted") and ev_op == "delete":
            return
        if (ev_created, ev_sub) > (ex_created, ex_sub):
            tasks[task_id] = new_row
        return

    same_stream_newer = (
        bool(stream_machine)
        and stream_machine == existing.get("stream_machine", "")
        and (stream_segment, stream_offset) > (existing.get("stream_segment", 0), existing.get("stream_offset", 0))
    )
    if ev_op == "delete":
        if not existing.get("deleted") or same_stream_newer:
            tasks[task_id] = new_row
        return

    if existing.get("deleted"):
        if same_stream_newer:
            tasks[task_id] = new_row
        return
    if ev_rev > ex_rev or (ev_rev == ex_rev and same_stream_newer):
        tasks[task_id] = new_row


def compact_epoch(
    cfg: object,
    epoch: str,
    *,
    retain_segments: int = 1,
) -> dict[str, Any]:
    """Rotate active segments, write a new snapshot, and retire old segments."""
    if retain_segments < 0:
        raise ValueError("retain_segments must be nonnegative.")
    with exclusive(compaction_lock_path(cfg, epoch)):
        latest = read_latest_snapshot(cfg, epoch)
        tasks: dict[str, dict[str, Any]] = {}
        prev_hwm: dict[str, dict[str, int]] = {}
        rolled_back_subs: set[tuple[str, str]] = set()
        submission_rows: dict[tuple[str, str], dict[str, Any]] = {}
        next_snap_seq = 1
        if latest is not None:
            next_snap_seq = latest["snapshot_seq"] + 1
            prev_hwm = {
                machine: {"segment_seq": int(pos["segment_seq"]), "byte_offset": int(pos["byte_offset"])}
                for machine, pos in latest["high_water_marks"].items()
            }
            for tid, row in latest["tasks"].items():
                copied = dict(row)
                tasks[tid] = copied
                sub_id = str(copied.get("submission_operation_id") or "")
                if copied.get("deleted") and not copied.get("permanent"):
                    rolled_back_subs.add((tid, sub_id))
                elif not copied.get("deleted"):
                    submission_rows[(tid, sub_id)] = copied

        new_hwm: dict[str, dict[str, int]] = dict(prev_hwm)
        rotated_active: dict[str, int] = {}
        streams = list_machine_streams(cfg, epoch)

        for machine_name, _ in streams:
            stream_dir = machine_stream_dir(cfg, epoch, machine_name)
            with exclusive(stream_lock_path(cfg, machine_name)):
                floor_seq, minimum = verify_stream_tail(cfg, epoch, machine_name)
                current_seqs = _list_segment_seqs(stream_dir)
                if not current_seqs:
                    continue
                active_seq = current_seqs[-1]
                active_path = stream_dir / f"{active_seq:08d}.jsonl"
                active_size = _repair_torn_eof_locked(active_path, minimum if active_seq == floor_seq else 0)
                if active_size > 0:
                    next_seq = active_seq + 1
                    next_path = stream_dir / f"{next_seq:08d}.jsonl"
                    check_mutation_fence(next_path)
                    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | getattr(os, "O_NOFOLLOW", 0)
                    try:
                        fd = os.open(next_path, flags, 0o644)
                    except FileExistsError:
                        pass
                    else:
                        os.close(fd)
                        sync_directory_fenced(stream_dir)
                    rotated_active[machine_name] = next_seq
                else:
                    rotated_active[machine_name] = active_seq
                hwm_entry = prev_hwm.get(machine_name, {"segment_seq": 0, "byte_offset": 0})
                for seq in current_seqs:
                    if seq < hwm_entry["segment_seq"]:
                        continue
                    start_offset = hwm_entry["byte_offset"] if seq == hwm_entry["segment_seq"] else 0
                    seg_file = stream_dir / f"{seq:08d}.jsonl"
                    frames, end_offset, _truncated = read_segment_frames(seg_file, start_offset=start_offset)
                    if seq == floor_seq and end_offset < minimum:
                        raise CommittedTailError("Compaction would discard published Task events.")
                    for frame_end, event in frames:
                        merge_event_into_map(
                            tasks,
                            event,
                            stream_machine=machine_name,
                            stream_segment=seq,
                            stream_offset=frame_end,
                            rolled_back_subs=rolled_back_subs,
                            submission_rows=submission_rows,
                        )
                    new_hwm[machine_name] = {"segment_seq": seq, "byte_offset": end_offset}

        write_snapshot(
            cfg,
            epoch,
            next_snap_seq,
            tasks=tasks,
            high_water_marks=new_hwm,
        )

        retired_segments = 0
        for machine_name, next_active in rotated_active.items():
            stream_dir = machine_stream_dir(cfg, epoch, machine_name)
            # Only retire evidence dominated by the durable snapshot. A
            # publisher may already have installed a boundary in the new segment.
            with exclusive(stream_lock_path(cfg, machine_name)):
                position = _read_tail(cfg, epoch, machine_name)
                covered = new_hwm.get(machine_name)
                if position[0] and covered and position <= (covered["segment_seq"], covered["byte_offset"]):
                    marker = stream_dir / "committed.json"
                    check_mutation_fence(marker)
                    marker.unlink()
                    sync_directory_fenced(stream_dir)
            cutoff = next_active - retain_segments
            machine_retired = 0
            for seq in _list_segment_seqs(stream_dir):
                if seq < cutoff:
                    seg_file = stream_dir / f"{seq:08d}.jsonl"
                    check_mutation_fence(seg_file)
                    seg_file.unlink(missing_ok=True)
                    machine_retired += 1
            if machine_retired:
                retired_segments += machine_retired
                sync_directory_fenced(stream_dir)

        snaps = snapshots_dir(cfg, epoch)
        for seq in _list_snapshot_seqs(snaps):
            if seq < next_snap_seq - 1:
                old_snap = snaps / f"{seq:08d}.json"
                check_mutation_fence(old_snap)
                old_snap.unlink(missing_ok=True)
        sync_directory_fenced(snaps)

        return {
            "epoch": epoch,
            "snapshot_seq": next_snap_seq,
            "task_count": sum(1 for row in tasks.values() if not row.get("deleted")),
            "retired_segments": retired_segments,
        }


__all__ = [
    "DEFAULT_MAX_SEGMENT_BYTES",
    "EVENT_LOG_VERSION",
    "EventLogCorruptionError",
    "append_events",
    "compact_epoch",
    "current_stream_watermark",
    "decode_frames",
    "encode_frame",
    "epoch_dir",
    "events_root",
    "initialize_epoch",
    "list_machine_streams",
    "machine_stream_dir",
    "merge_event_into_map",
    "read_latest_snapshot",
    "read_segment_frames",
    "segment_path",
    "snapshot_path",
    "snapshots_dir",
    "stream_lock_path",
    "streams_dir",
    "task_to_delete_event",
    "task_to_upsert_event",
    "write_snapshot",
]
