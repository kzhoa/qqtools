"""Atomic JSON and revisioned persistence primitives."""

from __future__ import annotations

import json
import os
import tempfile
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, TypeVar

from ..infrastructure.filesystem import (
    atomic_replace_bytes_advisory,
    fsync_directory,
    read_regular_bytes_limited,
    read_regular_bytes_limited_at,
)
from .work_budget import diagnostic_increment, diagnostic_span

T = TypeVar("T")
_migration_json_io_guard: ContextVar[bool] = ContextVar("migration_json_io_guard", default=False)
_migration_json_io_authorized: ContextVar[bool] = ContextVar("migration_json_io_authorized", default=False)
_mutation_fences: ContextVar[tuple[tuple[Path, Callable[[], None]], ...]] = ContextVar("mutation_fences", default=())


@contextmanager
def fenced_mutations(root: Path, before_write: Callable[[], None] | None) -> Iterator[None]:
    """Fence nested writes beneath an already selected root in this execution context.

    JSON primitives check automatically. Non-JSON mutators must call
    ``check_mutation_fence`` immediately before their publication or removal.
    Paths are compared lexically so checking the fence cannot block on Project I/O.
    """
    if before_write is None:
        yield
        return
    token = _mutation_fences.set((*_mutation_fences.get(), (root.absolute(), before_write)))
    try:
        yield
    finally:
        _mutation_fences.reset(token)


def check_mutation_fence(path: Path) -> None:
    """Revalidate every enclosing mutation fence applicable to this path."""
    for root, before_write in _mutation_fences.get():
        if path.absolute().is_relative_to(root):
            before_write()


class CASConflict(RuntimeError):
    """Raised when a revisioned update lost a race."""


class JSONRecordSizeError(ValueError):
    """Raised when a JSON record exceeds an explicit byte budget."""

    def __init__(self, message: str, *, record_type: str, actual_bytes: int, limit_bytes: int) -> None:
        super().__init__(message)
        self.record_type = record_type
        self.actual_bytes = actual_bytes
        self.limit_bytes = limit_bytes


AtomicReplaceStage = Literal["pre_replace", "replace_unknown", "post_replace"]
AtomicReplaceOutcome = Literal["not_replaced", "replacement_unknown", "durability_unknown"]


class AtomicReplaceError(OSError):
    """An OS failure classified by its position in an atomic replacement."""

    def __init__(self, stage: AtomicReplaceStage, cause: OSError) -> None:
        super().__init__(*cause.args)
        self.stage = stage
        self.outcome: AtomicReplaceOutcome = {
            "pre_replace": "not_replaced",
            "replace_unknown": "replacement_unknown",
            "post_replace": "durability_unknown",
        }[stage]
        self.original_exception = cause


@contextmanager
def migration_json_io_guard() -> Iterator[None]:
    """Reject direct JSON-store access while a migration callback is executing."""
    token = _migration_json_io_guard.set(True)
    try:
        yield
    finally:
        _migration_json_io_guard.reset(token)


@contextmanager
def authorized_migration_json_io() -> Iterator[None]:
    """Permit one migration-owned JSON-store operation through UpgradeStorage."""
    token = _migration_json_io_authorized.set(True)
    try:
        yield
    finally:
        _migration_json_io_authorized.reset(token)


def _require_migration_json_io_authorization() -> None:
    if _migration_json_io_guard.get() and not _migration_json_io_authorized.get():
        raise RuntimeError("migration callbacks must use UpgradeContext.storage for JSON I/O")


def persisted_json_bytes(value: dict[str, Any]) -> bytes:
    """Encode one JSON record exactly as ``atomic_replace`` persists it."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")


@diagnostic_span("store.atomic_replace")
def atomic_replace(
    path: Path,
    value: dict[str, Any],
    *,
    before_replace: Callable[[os.stat_result], None] | None = None,
    on_persisted_bytes: Callable[[bytes], None] | None = None,
    io_step_observer: Callable[[str], None] | None = None,
    dir_sync_batch: DirectorySyncBatch | None = None,
    verify_inode: bool = True,
) -> os.stat_result | None:
    return _atomic_replace_json(
        path,
        lambda: persisted_json_bytes(value),
        before_replace=before_replace,
        on_persisted_bytes=on_persisted_bytes,
        io_step_observer=io_step_observer,
        dir_sync_batch=dir_sync_batch,
        verify_inode=verify_inode,
    )


@diagnostic_span("store.atomic_replace")
def atomic_replace_encoded_json(
    path: Path,
    encoded: bytes,
    *,
    before_replace: Callable[[os.stat_result], None] | None = None,
    dir_sync_batch: DirectorySyncBatch | None = None,
    verify_inode: bool = True,
) -> os.stat_result | None:
    """Persist bytes from persisted_json_bytes after the caller has admitted their exact size."""
    return _atomic_replace_json(
        path,
        lambda: encoded,
        before_replace=before_replace,
        dir_sync_batch=dir_sync_batch,
        verify_inode=verify_inode,
    )


def _atomic_replace_json(
    path: Path,
    encode: Callable[[], bytes],
    *,
    before_replace: Callable[[os.stat_result], None] | None = None,
    on_persisted_bytes: Callable[[bytes], None] | None = None,
    io_step_observer: Callable[[str], None] | None = None,
    dir_sync_batch: DirectorySyncBatch | None = None,
    verify_inode: bool = True,
) -> os.stat_result | None:
    if not verify_inode and on_persisted_bytes is not None:
        raise ValueError("on_persisted_bytes requires verify_inode=True")
    _require_migration_json_io_authorization()
    temporary: str | None = None
    temporary_stat: os.stat_result | None = None
    replace_started = False
    replace_completed = False
    result: os.stat_result | None = None
    failure: BaseException | None = None
    failure_traceback = None
    try:
        check_mutation_fence(path)
        encoded = encode()
        try:
            fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        except FileNotFoundError:
            check_mutation_fence(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
        with os.fdopen(fd, "wb") as handle:
            if io_step_observer is not None:
                io_step_observer("temp_write")
            handle.write(encoded)
            handle.flush()
            with diagnostic_span("store.fsync"):
                if io_step_observer is not None:
                    io_step_observer("file_fsync")
                os.fsync(handle.fileno())
            if verify_inode or before_replace is not None:
                temporary_stat = os.fstat(handle.fileno())
        if before_replace is not None:
            before_replace(temporary_stat)
        if io_step_observer is not None:
            io_step_observer("replace")
        check_mutation_fence(path)
        if path.parent.parent.name == "attempts" and path.suffix == ".json":
            from .attempt_logs import attempt_log_write_guard

            with attempt_log_write_guard(path, json.loads(encoded)):
                check_mutation_fence(path)
                replace_started = True
                os.replace(temporary, path)
                temporary = None
        else:
            replace_started = True
            os.replace(temporary, path)
            temporary = None
        replace_completed = True
        if dir_sync_batch is not None:
            dir_sync_batch.add(path.parent)
        else:
            if io_step_observer is not None:
                io_step_observer("directory_fsync")
            with diagnostic_span("store.fsync"):
                fsync_directory(path.parent)
        if verify_inode:
            try:
                post_stat = os.lstat(path)
            except OSError:
                result = None
            else:
                if temporary_stat is None or not _same_inode_witness(temporary_stat, post_stat):
                    result = None
                else:
                    result = post_stat
    except BaseException as exc:
        failure = exc
        failure_traceback = exc.__traceback__
    finally:
        try:
            if temporary is not None and os.path.exists(temporary):
                os.unlink(temporary)
        except OSError as exc:
            if failure is None:
                failure = exc
                failure_traceback = exc.__traceback__
            elif isinstance(failure, OSError):
                failure.add_note(f"temporary-file cleanup also failed with {type(exc).__name__}.")
    if failure is not None:
        if isinstance(failure, OSError):
            stage: AtomicReplaceStage = (
                "pre_replace" if not replace_started else "post_replace" if replace_completed else "replace_unknown"
            )
            raise AtomicReplaceError(stage, failure).with_traceback(failure_traceback) from failure
        raise failure.with_traceback(failure_traceback)
    if result is not None and on_persisted_bytes is not None:
        on_persisted_bytes(encoded)
    return result


def _same_inode_witness(first: os.stat_result, second: os.stat_result) -> bool:
    """Return whether two stats identify the same durable file contents."""
    return (
        first.st_dev == second.st_dev
        and first.st_ino == second.st_ino
        and first.st_size == second.st_size
        and first.st_mtime_ns == second.st_mtime_ns
    )


@diagnostic_span("store.read_json")
def read_json(path: Path) -> dict[str, Any]:
    _require_migration_json_io_authorization()
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object at {path}.")
    return value


def atomic_replace_advisory(path: Path, value: dict[str, Any]) -> None:
    """Atomically replace an advisory JSON file without fsync while honoring fences."""
    _require_migration_json_io_authorization()
    check_mutation_fence(path)
    encoded = persisted_json_bytes(value)
    atomic_replace_bytes_advisory(
        path,
        encoded,
        before_replace=lambda: check_mutation_fence(path),
        before_mkdir=lambda: check_mutation_fence(path),
    )


def sync_directory_fenced(path: Path) -> None:
    """Fsync a real directory while enforcing enclosing mutation fences."""
    check_mutation_fence(path)
    with diagnostic_span("store.fsync"):
        fsync_directory(path, before_fsync=lambda: check_mutation_fence(path))


class DirectorySyncBatch:
    """Deduplicated batch of fenced directory fsync operations."""

    def __init__(self) -> None:
        self._directories: set[Path] = set()

    def add(self, directory: Path) -> None:
        self._directories.add(Path(directory))

    def flush(self) -> int:
        directories = sorted(self._directories)
        self._directories.clear()
        for directory in directories:
            try:
                sync_directory_fenced(directory)
            except OSError as exc:
                raise AtomicReplaceError("post_replace", exc) from exc
        return len(directories)

    def __enter__(self) -> DirectorySyncBatch:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if exc_type is None:
            self.flush()


def _decode_regular_json_object(encoded: bytes, *, record_type: str, label: Path | str) -> dict[str, Any]:
    value = json.loads(encoded.decode("utf-8"))
    if type(value) is not dict:
        raise ValueError(f"{record_type} must be a JSON object: {label}")
    return value


@diagnostic_span("store.read_json_limited")
def read_regular_json_limited_at(
    dir_fd: int,
    name: str,
    *,
    max_bytes: int,
    record_type: str = "json_record",
    display_path: Path | None = None,
) -> dict[str, Any]:
    """Read one bounded regular JSON object inside dir_fd without following symlinks."""
    _require_migration_json_io_authorization()
    encoded = read_regular_bytes_limited_at(
        dir_fd,
        name,
        max_bytes=max_bytes,
        record_type=record_type,
        display_path=display_path,
    )
    return _decode_regular_json_object(
        encoded,
        record_type=record_type,
        label=display_path if display_path is not None else name,
    )


@diagnostic_span("store.read_json_limited")
def read_regular_json_limited(
    path: Path,
    *,
    max_bytes: int,
    record_type: str = "json_record",
) -> dict[str, Any]:
    """Read one bounded regular JSON object without following symlinks."""
    _require_migration_json_io_authorization()
    encoded = read_regular_bytes_limited(path, max_bytes=max_bytes, record_type=record_type)
    return _decode_regular_json_object(encoded, record_type=record_type, label=path)


def replace_snapshot_if_changed(path: Path, value: dict[str, Any]) -> bool:
    """Replace advisory state only when different; caller owns writer serialization.

    Compare persisted content so deletion, corruption, or a previous failed write
    cannot be hidden by a process-local cache. Never use this for authority commits.
    """
    try:
        if read_json(path) == value:
            return False
    except (FileNotFoundError, ValueError):
        pass
    atomic_replace(path, value)
    return True


@diagnostic_span("store.read_json_limited")
def read_json_bytes_limited(
    path: Path,
    *,
    max_bytes: int,
    record_type: str = "json_record",
    io_step_observer: Callable[[str], None] | None = None,
) -> bytes:
    """Read encoded JSON within its durable record-size and migration I/O limits."""
    _require_migration_json_io_authorization()
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive integer.")
    if not isinstance(record_type, str) or not record_type:
        raise ValueError("record_type must be a non-empty string.")
    if io_step_observer is not None:
        io_step_observer("read")
    with path.open("rb") as handle:
        encoded = handle.read(max_bytes + 1)
        oversized = len(encoded) > max_bytes
        actual_bytes = len(encoded)
        if oversized:
            try:
                actual_bytes = os.fstat(handle.fileno()).st_size
            except OSError:
                pass
    if oversized:
        raise JSONRecordSizeError(
            f"JSON record exceeds its {max_bytes}-byte limit: {path}.",
            record_type=record_type,
            actual_bytes=actual_bytes if actual_bytes >= 0 else len(encoded),
            limit_bytes=max_bytes,
        )
    return encoded


def read_json_limited(
    path: Path,
    *,
    max_bytes: int,
    record_type: str = "json_record",
    io_step_observer: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Read one JSON object after enforcing a durable record-size limit."""
    encoded = read_json_bytes_limited(
        path, max_bytes=max_bytes, record_type=record_type, io_step_observer=io_step_observer
    )
    value = json.loads(encoded.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object at {path}.")
    return value


def json_encoded_size(value: dict[str, Any]) -> int:
    """Return the exact byte size used by atomic JSON persistence."""
    return len(persisted_json_bytes(value))


def require_json_size(value: dict[str, Any], *, max_bytes: int, record_type: str) -> None:
    """Reject a record that cannot fit its documented persistence budget."""
    actual_bytes = json_encoded_size(value)
    if actual_bytes > max_bytes:
        raise JSONRecordSizeError(
            f"projection_encoding_unsupported:{record_type}",
            record_type=record_type,
            actual_bytes=actual_bytes,
            limit_bytes=max_bytes,
        )


@diagnostic_span("store.create_if_absent")
def create_if_absent(path: Path, value: dict[str, Any]) -> None:
    _require_migration_json_io_authorization()
    check_mutation_fence(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = persisted_json_bytes(value)
    if path.parent.parent.name == "attempts" and path.suffix == ".json":
        from .attempt_logs import attempt_log_write_guard

        with attempt_log_write_guard(path, json.loads(encoded)):
            _create_json_exclusively(path, encoded)
    else:
        _create_json_exclusively(path, encoded)


def _create_json_exclusively(path: Path, encoded: bytes) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    try:
        check_mutation_fence(path)
        fd = os.open(path, flags, 0o644)
    except FileExistsError as exc:
        raise CASConflict(f"Record already exists: {path}") from exc
    try:
        os.write(fd, encoded)
        with diagnostic_span("store.fsync"):
            os.fsync(fd)
    finally:
        os.close(fd)


def typed_load(path: Path, loader: Callable[[dict[str, Any]], T]) -> T:
    return loader(read_json(path))


def typed_save(path: Path, value: T, dumper: Callable[[T], dict[str, Any]]) -> None:
    atomic_replace(path, dumper(value))


def cas_update(path: Path, expected_revision: int, value: dict[str, Any]) -> None:
    _require_migration_json_io_authorization()
    current = read_json(path)
    actual = current.get("meta", {}).get("revision")
    if actual != expected_revision:
        raise CASConflict(f"Revision conflict at {path}: expected {expected_revision}, got {actual}.")
    value.setdefault("meta", {})["revision"] = expected_revision + 1
    atomic_replace(path, value)


def bounded_json_files(directory: Path, limit: int) -> tuple[list[Path], bool]:
    """Inspect at most limit entries and one lookahead; return files and whether more entries exist."""
    files = []
    with os.scandir(directory) as entries:
        for index, entry in enumerate(entries):
            diagnostic_increment("store.inventory_entries")
            if index == limit:
                return sorted(files), True
            if entry.name.endswith(".json") and entry.is_file(follow_symlinks=False):
                files.append(directory / entry.name)
    return sorted(files), False


@diagnostic_span("store.iter_json")
def iter_json(directory: Path) -> list[Path]:
    """Return sorted regular JSON files without following filesystem symlinks."""
    if not directory.is_dir():
        return []
    with os.scandir(directory) as entries:
        names = []
        for entry in entries:
            diagnostic_increment("store.inventory_entries")
            if entry.name.endswith(".json") and entry.is_file(follow_symlinks=False):
                names.append(entry.name)
        names.sort()
    return [directory / name for name in names]
