"""Durable file primitives, runtime guards, and ``DurableStore`` facade for ``qexp.storage``.

Enforces ``O_NOFOLLOW`` / ``O_CLOEXEC`` / ``O_NONBLOCK`` bounded reads,
anchored ``dir_fd`` descent (eliminating ancestor-swap TOCTOU windows),
hard-link-based exclusive creation (zero half-written visibility), three-stage
``AtomicReplaceError`` reporting, and three orthogonal runtime guards
(``MutationFence``, ``read_only_guard``, and zero-NFS-``lstat`` ``forbid_root_io_guard``).
"""

from __future__ import annotations

import errno
import hashlib
import os
import posixpath
import secrets
import stat
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from .codec import StrictJsonCodec
from .errors import (
    AlreadyExistsError,
    AtomicReplaceError,
    AtomicReplaceStage,
    CellDurabilityError,
    InvalidFileTypeError,
    IoBoundaryViolationError,
    MutationFenceError,
    ReadOnlyViolationError,
    RecordSizeError,
    StorageConfigurationError,
    SymlinkRejectedError,
)

_ROOT_DIR_OPEN_FLAGS = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)
_DIR_OPEN_FLAGS = _ROOT_DIR_OPEN_FLAGS | getattr(os, "O_NOFOLLOW", 0)
_REG_READ_FLAGS = (
    os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)
)
_TMP_CREATE_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)

_READ_CHUNK_SIZE = 65_536
_PRIVATE_DIR_MODE = 0o700
_PRIVATE_FILE_MODE = 0o600
_TMP_MAX_PREFIX_LEN = 64
_TMP_CREATE_MAX_ATTEMPTS = 4

_MAX_SYMLINK_HOPS = 40

_DEFAULT_CODEC = StrictJsonCodec()


@dataclass(frozen=True, slots=True)
class MutationFence:
    """Context-scoped write-before fence guarding mutations under a lexical ``root``."""

    root: Path
    before_write: Callable[[], None]

    def __post_init__(self) -> None:
        if not callable(self.before_write):
            raise TypeError(f"before_write must be callable, got {type(self.before_write).__name__}")
        object.__setattr__(self, "root", Path(os.fsdecode(_lexical_normpath_bytes(self.root))))


@dataclass(frozen=True, slots=True)
class _IoBoundaryGuard:
    forbidden_roots: tuple[bytes, ...]
    predicate: Callable[[Path], bool] | None
    reason: str


@dataclass(frozen=True, slots=True)
class _StorageIoObserver:
    on_span: Callable[[str, int], None] | None
    on_count: Callable[[str, int], None] | None


@dataclass(slots=True)
class _RefCountedLock:
    lock: threading.Lock
    refs: int = 0


_PROCESS_GUARD_LOCK = threading.Lock()
_PROCESS_READ_ONLY_GUARDS: tuple[tuple[object, str], ...] = ()
_PROCESS_IO_BOUNDARY_GUARDS: tuple[tuple[object, _IoBoundaryGuard], ...] = ()

# Tracks descriptors opened through open_directory_nofollow: fd -> (st_dev, st_ino, canonical_dir_bytes).
_OPEN_VERIFIED_DIRS_LOCK = threading.Lock()
_OPEN_VERIFIED_DIRS: dict[int, tuple[int, int, bytes]] = {}

# Serializes in-process mutations against unlink_if_same_inode per (parent_dev, parent_ino, name_bytes).
_NAMESPACE_LOCKS_GUARD = threading.Lock()
_NAMESPACE_LOCKS: dict[tuple[int, int, bytes], _RefCountedLock] = {}

_CTX_MUTATION_FENCES: ContextVar[tuple[tuple[object, MutationFence], ...]] = ContextVar(
    "qexp_mutation_fences",
    default=(),
)
_CTX_READ_ONLY_GUARDS: ContextVar[tuple[tuple[object, str], ...]] = ContextVar(
    "qexp_read_only_guards",
    default=(),
)
_CTX_IO_BOUNDARY_GUARDS: ContextVar[tuple[tuple[object, _IoBoundaryGuard], ...]] = ContextVar(
    "qexp_io_boundary_guards",
    default=(),
)
_STORAGE_IO_OBSERVERS: ContextVar[tuple[_StorageIoObserver, ...]] = ContextVar(
    "qexp_storage_io_observers",
    default=(),
)


def _fs_bytes(path: Path | str | bytes) -> bytes:
    return os.fsencode(os.fspath(path))


def _raw_abs_bytes(path: Path | str | bytes) -> bytes:
    raw = _fs_bytes(path)
    if b"\x00" in raw:
        raise ValueError(f"path contains embedded null byte: {path!r}")
    if raw.startswith(b"/"):
        return raw
    return posixpath.join(os.fsencode(os.getcwd()), raw)


def _lexical_normpath_bytes(path: Path | str | bytes) -> bytes:
    norm = posixpath.normpath(_raw_abs_bytes(path))
    if norm.startswith(b"//") and not norm.startswith(b"///"):
        return norm[1:]
    return norm


def _matches_root_prefix_bytes(norm_path: bytes, norm_root: bytes) -> bool:
    if norm_root == b"/":
        return True
    return norm_path == norm_root or norm_path.startswith(norm_root + b"/")


def _join_abs_bytes(parts: Sequence[bytes]) -> bytes:
    return b"/" + b"/".join(parts) if parts else b"/"


def _uncollapsed_parent_path(path: Path) -> Path:
    raw = _raw_abs_bytes(path)
    parts = [seg for seg in raw.split(b"/") if seg]
    if not parts:
        return Path("/")
    return Path(os.fsdecode(_join_abs_bytes(parts[:-1])))


def _active_io_guards() -> tuple[_IoBoundaryGuard, ...]:
    proc_guards = _PROCESS_IO_BOUNDARY_GUARDS
    ctx_guards = _CTX_IO_BOUNDARY_GUARDS.get()
    if not proc_guards and not ctx_guards:
        return ()
    if not ctx_guards:
        entries = proc_guards
    elif not proc_guards:
        entries = ctx_guards
    else:
        entries = proc_guards + ctx_guards
    return tuple(guard for _, guard in entries)


def _check_single_candidate_against_guards(
    original_path: Path,
    candidate_bytes: bytes,
    guards: tuple[_IoBoundaryGuard, ...],
) -> None:
    candidate_path: Path | None = None
    for guard in guards:
        for forbidden_root in guard.forbidden_roots:
            if _matches_root_prefix_bytes(candidate_bytes, forbidden_root):
                raise IoBoundaryViolationError(original_path, guard.reason)
        if guard.predicate is not None:
            if candidate_path is None:
                candidate_path = Path(os.fsdecode(candidate_bytes))
            try:
                blocked = bool(guard.predicate(candidate_path))
            except Exception as exc:
                raise IoBoundaryViolationError(original_path, f"{guard.reason}:predicate_error") from exc
            if blocked:
                raise IoBoundaryViolationError(original_path, guard.reason)


def _check_walk_prefixes(
    original_path: Path,
    base_parts: Sequence[bytes],
    segments: Sequence[bytes],
    guards: tuple[_IoBoundaryGuard, ...],
) -> None:
    stack = list(base_parts)
    _check_single_candidate_against_guards(original_path, _join_abs_bytes(stack), guards)
    for segment in segments:
        if not segment or segment == b".":
            continue
        if segment == b"..":
            if stack:
                stack.pop()
            continue
        stack.append(segment)
        _check_single_candidate_against_guards(original_path, _join_abs_bytes(stack), guards)


def _check_stage1_guards(target: Path, guards: tuple[_IoBoundaryGuard, ...]) -> list[bytes]:
    raw_abs = _raw_abs_bytes(target)
    queue = [part for part in raw_abs.split(b"/") if part]
    if guards:
        _check_walk_prefixes(target, (), queue, guards)
        _check_single_candidate_against_guards(target, _lexical_normpath_bytes(target), guards)
    return queue


def _close_owned_fds(fd_stack: list[tuple[int, bool]]) -> None:
    while fd_stack:
        fd, owned = fd_stack.pop()
        if owned:
            try:
                os.close(fd)
            except OSError:
                pass


def _close_fd_list(fds: list[int]) -> None:
    while fds:
        fd = fds.pop()
        try:
            os.close(fd)
        except OSError:
            pass


def _open_root_dir_fd(target: Path, guards: tuple[_IoBoundaryGuard, ...]) -> int:
    try:
        return os.open(b"/", _ROOT_DIR_OPEN_FLAGS)
    except OSError as exc:
        if guards:
            raise IoBoundaryViolationError(target, f"{guards[0].reason}:stat_failed:{exc.errno}") from exc
        raise


def _walk_symlink_chain_from_stack(
    target: Path,
    initial_stack: Sequence[tuple[int, bool]],
    initial_parts: Sequence[bytes],
    initial_queue: Sequence[bytes],
    guards: tuple[_IoBoundaryGuard, ...],
) -> bytes | None:
    """Validate symlink targets via anchored ``dir_fd`` descent without mutating caller's stack."""
    default_reason = guards[0].reason if guards else "forbid_shared_root_io"
    fd_stack: list[tuple[int, bool]] = [(fd, False) for fd, _ in initial_stack]
    resolved_parts = list(initial_parts)
    queue = list(initial_queue)
    hops = 0
    try:
        while queue:
            part = queue.pop(0)
            if not part or part == b".":
                continue
            if part == b"..":
                if resolved_parts:
                    resolved_parts.pop()
                    fd, owned = fd_stack.pop()
                    if owned:
                        os.close(fd)
                continue

            candidate_bytes = _join_abs_bytes((*resolved_parts, part))
            if guards:
                _check_single_candidate_against_guards(target, candidate_bytes, guards)
            cur_fd = fd_stack[-1][0]
            try:
                st = os.lstat(part, dir_fd=cur_fd)
            except FileNotFoundError:
                remaining = [seg for seg in queue if seg and seg != b"."]
                if not remaining:
                    return candidate_bytes
                return posixpath.normpath(_join_abs_bytes((*resolved_parts, part, *remaining)))
            except OSError as exc:
                if exc.errno == errno.ENOTDIR:
                    return candidate_bytes
                if guards:
                    raise IoBoundaryViolationError(target, f"{default_reason}:stat_failed:{exc.errno}") from exc
                raise

            if not stat.S_ISLNK(st.st_mode):
                if queue and stat.S_ISDIR(st.st_mode):
                    try:
                        child_fd = os.open(part, _DIR_OPEN_FLAGS, dir_fd=cur_fd)
                    except OSError as exc:
                        if guards:
                            raise IoBoundaryViolationError(target, f"{default_reason}:stat_failed:{exc.errno}") from exc
                        mapped = _map_dir_open_error(
                            exc,
                            Path(os.fsdecode(candidate_bytes)),
                            lstat_target=part,
                            dir_fd=cur_fd,
                        )
                        if mapped is exc:
                            raise
                        raise mapped from exc
                    fd_stack.append((child_fd, True))
                    resolved_parts.append(part)
                    continue
                if queue:
                    return _join_abs_bytes((*resolved_parts, part, *queue))
                resolved_parts.append(part)
                return _join_abs_bytes(resolved_parts)

            hops += 1
            if hops > _MAX_SYMLINK_HOPS:
                if guards:
                    raise IoBoundaryViolationError(target, f"{default_reason}:symlink_depth_exceeded")
                raise MutationFenceError(f"symlink depth exceeded while resolving path: {target}")
            try:
                link_target = os.readlink(part, dir_fd=cur_fd)
            except OSError as exc:
                if guards:
                    raise IoBoundaryViolationError(target, f"{default_reason}:readlink_failed:{exc.errno}") from exc
                raise
            if not link_target:
                if guards:
                    raise IoBoundaryViolationError(target, f"{default_reason}:empty_symlink_target")
                raise MutationFenceError(f"empty symlink target while resolving path: {target}")

            link_parts = [seg for seg in link_target.split(b"/") if seg]
            if link_target.startswith(b"/"):
                while len(fd_stack) > 1:
                    fd, owned = fd_stack.pop()
                    if owned:
                        os.close(fd)
                resolved_parts = []
            if guards:
                _check_walk_prefixes(target, resolved_parts, link_parts, guards)
            queue = link_parts + queue
            if guards:
                _check_walk_prefixes(target, resolved_parts, queue, guards)
        return _join_abs_bytes(resolved_parts)
    finally:
        _close_owned_fds(fd_stack)


def _resolve_canonical_for_fence(target: Path) -> bytes:
    """Resolve ``target`` to canonical bytes via anchored ``dir_fd`` descent without ``Path.resolve()``."""
    guards = _active_io_guards()
    queue = _check_stage1_guards(target, guards)
    root_fd = _open_root_dir_fd(target, guards)
    try:
        resolved = _walk_symlink_chain_from_stack(target, ((root_fd, False),), (), queue, guards)
    finally:
        os.close(root_fd)
    if resolved is None:
        raise MutationFenceError(f"unable to resolve path safely for mutation fence: {target}")
    return resolved


_GuardPayload = TypeVar("_GuardPayload")


def _remove_by_token(
    entries: tuple[tuple[object, _GuardPayload], ...],
    token: object,
) -> tuple[tuple[object, _GuardPayload], ...]:
    return tuple(entry for entry in entries if entry[0] is not token)


@contextmanager
def fenced_mutations(fence: MutationFence | None) -> Iterator[None]:
    """Push ``fence`` onto the current context's mutation-fence stack."""
    if fence is None:
        yield
        return
    token = object()
    _CTX_MUTATION_FENCES.set((*_CTX_MUTATION_FENCES.get(), (token, fence)))
    try:
        yield
    finally:
        _CTX_MUTATION_FENCES.set(_remove_by_token(_CTX_MUTATION_FENCES.get(), token))


def _invoke_fence(fence: MutationFence) -> None:
    try:
        fence.before_write()
    except MutationFenceError:
        raise
    except Exception as exc:
        raise MutationFenceError(str(exc)) from exc


def check_mutation_fence(path: Path) -> None:
    """Invoke ``before_write`` for every active ``MutationFence`` matching ``path`` or its canonical alias target."""
    entries = _CTX_MUTATION_FENCES.get()
    if not entries:
        return
    target = Path(path)
    norm_bytes = _lexical_normpath_bytes(target)
    fired: set[object] = set()
    for token, fence in entries:
        fence_root_bytes = _lexical_normpath_bytes(fence.root)
        if _matches_root_prefix_bytes(norm_bytes, fence_root_bytes):
            fired.add(token)
            _invoke_fence(fence)

    try:
        canonical_bytes = _resolve_canonical_for_fence(target)
    except (IoBoundaryViolationError, MutationFenceError):
        raise
    except (OSError, SymlinkRejectedError, InvalidFileTypeError, ValueError) as exc:
        raise MutationFenceError(f"unable to resolve path safely for mutation fence: {target}") from exc

    for token, fence in entries:
        if token in fired:
            continue
        fence_root_bytes = _lexical_normpath_bytes(fence.root)
        if _matches_root_prefix_bytes(canonical_bytes, fence_root_bytes):
            _invoke_fence(fence)


@contextmanager
def read_only_guard(
    reason: str = "read_only_facade",
    *,
    process_wide: bool = False,
) -> Iterator[None]:
    """Block mutations, directory creation, unlinks, and exclusive/creating locks."""
    global _PROCESS_READ_ONLY_GUARDS
    token = object()
    if process_wide:
        with _PROCESS_GUARD_LOCK:
            _PROCESS_READ_ONLY_GUARDS = (*_PROCESS_READ_ONLY_GUARDS, (token, reason))
        try:
            yield
        finally:
            with _PROCESS_GUARD_LOCK:
                _PROCESS_READ_ONLY_GUARDS = _remove_by_token(_PROCESS_READ_ONLY_GUARDS, token)
        return

    _CTX_READ_ONLY_GUARDS.set((*_CTX_READ_ONLY_GUARDS.get(), (token, reason)))
    try:
        yield
    finally:
        _CTX_READ_ONLY_GUARDS.set(_remove_by_token(_CTX_READ_ONLY_GUARDS.get(), token))


def assert_writable(path: Path) -> None:
    """Raise ``ReadOnlyViolationError`` when any read-only guard is active."""
    proc_guards = _PROCESS_READ_ONLY_GUARDS
    if proc_guards:
        raise ReadOnlyViolationError(f"write blocked under read_only_guard ({proc_guards[-1][1]}): {path}")
    ctx_guards = _CTX_READ_ONLY_GUARDS.get()
    if ctx_guards:
        raise ReadOnlyViolationError(f"write blocked under read_only_guard ({ctx_guards[-1][1]}): {path}")


@contextmanager
def forbid_root_io_guard(
    forbidden_roots_or_predicate: Sequence[Path] | Callable[[Path], bool],
    *,
    reason: str = "forbid_shared_root_io",
    process_wide: bool = False,
) -> Iterator[None]:
    """Block reads, scans, locks, and writes touching forbidden roots or matching predicates.

    Performs zero ``lstat``/``stat``/``realpath`` calls during guard installation.
    """
    global _PROCESS_IO_BOUNDARY_GUARDS
    if callable(forbidden_roots_or_predicate):
        guard = _IoBoundaryGuard(forbidden_roots=(), predicate=forbidden_roots_or_predicate, reason=reason)
    elif isinstance(forbidden_roots_or_predicate, (str, bytes, os.PathLike)):
        raise TypeError("forbidden_roots_or_predicate must be a Sequence[Path] or Callable, not a single path/string")
    else:
        normalized_roots = tuple(_lexical_normpath_bytes(p) for p in forbidden_roots_or_predicate)
        guard = _IoBoundaryGuard(forbidden_roots=normalized_roots, predicate=None, reason=reason)

    token = object()
    if process_wide:
        with _PROCESS_GUARD_LOCK:
            _PROCESS_IO_BOUNDARY_GUARDS = (*_PROCESS_IO_BOUNDARY_GUARDS, (token, guard))
        try:
            yield
        finally:
            with _PROCESS_GUARD_LOCK:
                _PROCESS_IO_BOUNDARY_GUARDS = _remove_by_token(_PROCESS_IO_BOUNDARY_GUARDS, token)
        return

    _CTX_IO_BOUNDARY_GUARDS.set((*_CTX_IO_BOUNDARY_GUARDS.get(), (token, guard)))
    try:
        yield
    finally:
        _CTX_IO_BOUNDARY_GUARDS.set(_remove_by_token(_CTX_IO_BOUNDARY_GUARDS.get(), token))


def check_io_boundary(path: Path) -> None:
    """Enforce active ``forbid_root_io_guard`` rules using anchored ``dir_fd`` descent.

    Stage 1 runs lexical prefix and predicate checks in filesystem bytes (0 ``lstat`` syscalls).
    Stage 2 expands symlinks only on local prefixes outside all forbidden roots with a hard hop cap,
    anchoring every step to an already-verified ``dir_fd`` opened with ``O_NOFOLLOW``.
    """
    guards = _active_io_guards()
    if not guards:
        return
    target = Path(path)
    queue = _check_stage1_guards(target, guards)
    root_fd = _open_root_dir_fd(target, guards)
    try:
        _walk_symlink_chain_from_stack(target, ((root_fd, False),), (), queue, guards)
    finally:
        os.close(root_fd)


def _before_read_path(path: Path) -> None:
    """Guard hook for read, directory-open, scan, and directory-fsync entry points."""
    check_io_boundary(path)


def _before_write_path(path: Path) -> None:
    """Guard hook for mutating entry points (boundary -> read-only -> mutation fence)."""
    check_io_boundary(path)
    assert_writable(path)
    check_mutation_fence(path)


@contextmanager
def observe_storage_io(
    *,
    on_span: Callable[[str, int], None] | None = None,
    on_count: Callable[[str, int], None] | None = None,
) -> Iterator[None]:
    """Observe storage operation spans (nanoseconds) and byte/operation counts."""
    if on_span is None and on_count is None:
        yield
        return
    observer = _StorageIoObserver(on_span=on_span, on_count=on_count)
    token = _STORAGE_IO_OBSERVERS.set((*_STORAGE_IO_OBSERVERS.get(), observer))
    try:
        yield
    finally:
        _STORAGE_IO_OBSERVERS.reset(token)


@contextmanager
def _span(name: str) -> Iterator[None]:
    observers = _STORAGE_IO_OBSERVERS.get()
    if not observers:
        yield
        return
    start_ns = time.monotonic_ns()
    try:
        yield
    finally:
        elapsed_ns = time.monotonic_ns() - start_ns
        for observer in observers:
            if observer.on_span is not None:
                try:
                    observer.on_span(name, elapsed_ns)
                except Exception:
                    pass


def _count(name: str, amount: int = 1) -> None:
    observers = _STORAGE_IO_OBSERVERS.get()
    if not observers:
        return
    for observer in observers:
        if observer.on_count is not None:
            try:
                observer.on_count(name, amount)
            except Exception:
                pass


@contextmanager
def _refcounted_lock(
    guard: threading.Lock,
    table: dict[Any, _RefCountedLock],
    key: Any,
) -> Iterator[None]:
    """Acquire a per-key ``threading.Lock`` with ref-counted map cleanup."""
    with guard:
        entry = table.get(key)
        if entry is None:
            entry = _RefCountedLock(lock=threading.Lock(), refs=0)
            table[key] = entry
        entry.refs += 1
    entry.lock.acquire()
    try:
        yield
    finally:
        entry.lock.release()
        with guard:
            entry.refs -= 1
            if entry.refs == 0 and table.get(key) is entry:
                del table[key]


@contextmanager
def _namespace_entry_lock(parent_stat: os.stat_result, name_bytes: bytes) -> Iterator[None]:
    with _refcounted_lock(
        _NAMESPACE_LOCKS_GUARD, _NAMESPACE_LOCKS, (parent_stat.st_dev, parent_stat.st_ino, name_bytes)
    ):
        yield


def sha256_bytes(data: bytes) -> str:
    """Return the lowercase SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def _lexical_normpath(path: Path | str) -> str:
    return os.fsdecode(_lexical_normpath_bytes(path))


def _validate_positive_int(value: int, field_name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{field_name} must be a positive int, got {value!r}")
    return value


def _validate_record_type(record_type: str) -> str:
    if not isinstance(record_type, str) or not record_type:
        raise ValueError(f"record_type must be a non-empty string, got {record_type!r}")
    return record_type


def _validate_entry_name(name: str) -> str:
    if not isinstance(name, str) or not name or name in {".", ".."} or "/" in name or "\x00" in name:
        raise ValueError(f"invalid directory entry name: {name!r}")
    return name


def _validate_mode(mode: int) -> int:
    if type(mode) is not int or mode < 0 or mode > 0o777:
        raise ValueError(f"mode must be an int in [0, 0o777], got {mode!r}")
    return mode


def _effective_dir_mode(mode: int, private: bool) -> int:
    return _PRIVATE_DIR_MODE if private else _validate_mode(mode)


def _effective_file_mode(mode: int, private: bool) -> int:
    return _PRIVATE_FILE_MODE if private else _validate_mode(mode)


def _validate_private_dir(st: os.stat_result, path: Path) -> None:
    if st.st_uid != os.geteuid():
        raise InvalidFileTypeError(f"private directory owned by unexpected uid {st.st_uid}: {path}")
    if stat.S_IMODE(st.st_mode) != _PRIVATE_DIR_MODE:
        raise InvalidFileTypeError(
            f"private directory permissions must be 0o700 (got {oct(stat.S_IMODE(st.st_mode))}): {path}"
        )


def _validate_private_file(st: os.stat_result, label: Path | str) -> None:
    if st.st_uid != os.geteuid():
        raise InvalidFileTypeError(f"private file owned by unexpected uid {st.st_uid}: {label}")
    if stat.S_IMODE(st.st_mode) != _PRIVATE_FILE_MODE:
        raise InvalidFileTypeError(
            f"private file permissions must be 0o600 (got {oct(stat.S_IMODE(st.st_mode))}): {label}"
        )
    if st.st_nlink != 1:
        raise InvalidFileTypeError(f"private file must have st_nlink == 1 (got {st.st_nlink}): {label}")


def _map_dir_open_error(
    exc: OSError,
    label: Path | str,
    *,
    lstat_target: bytes | str,
    dir_fd: int | None = None,
) -> OSError | InvalidFileTypeError | SymlinkRejectedError:
    if exc.errno == errno.ELOOP:
        return SymlinkRejectedError(f"symlink rejected for directory: {label}")
    if exc.errno == errno.ENOTDIR:
        # On Linux, O_DIRECTORY | O_NOFOLLOW can fail with ENOTDIR instead of ELOOP for symlinks.
        try:
            st = os.lstat(lstat_target) if dir_fd is None else os.lstat(lstat_target, dir_fd=dir_fd)
        except OSError:
            pass
        else:
            if stat.S_ISLNK(st.st_mode):
                return SymlinkRejectedError(f"symlink rejected for directory: {label}")
        return InvalidFileTypeError(f"expected directory, got non-directory: {label}")
    return exc


def _open_dir_fd_nofollow_at(dir_fd: int, name: bytes | str, display_path: Path) -> int:
    try:
        return os.open(name, _DIR_OPEN_FLAGS, dir_fd=dir_fd)
    except OSError as exc:
        mapped = _map_dir_open_error(exc, display_path, lstat_target=name, dir_fd=dir_fd)
        if mapped is exc:
            raise
        raise mapped from exc


def _open_verified_dir_stack(
    target: Path,
    parts: Sequence[bytes],
    *,
    follow_ancestor_symlinks: bool,
    follow_final_symlink: bool,
    require_private: bool,
    guards: tuple[_IoBoundaryGuard, ...],
) -> tuple[list[int], bytes, list[bytes]]:
    """Open directory specified by ``parts`` using anchored ``dir_fd`` descent.

    Caller owns every fd in the returned ``fd_stack`` (root at index 0, target at -1),
    preserving ``len(fd_stack) == len(resolved_parts) + 1``.
    """
    default_reason = guards[0].reason if guards else "forbid_shared_root_io"
    root_fd = _open_root_dir_fd(target, guards)
    fd_stack: list[int] = [root_fd]
    resolved_parts: list[bytes] = []
    queue = list(parts)
    hops = 0
    keep_stack = False
    try:
        while queue:
            part = queue.pop(0)
            if not part or part == b".":
                continue
            if part == b"..":
                if resolved_parts:
                    resolved_parts.pop()
                    os.close(fd_stack.pop())
                continue

            is_final_component = not any(seg and seg != b"." for seg in queue)
            candidate_bytes = _join_abs_bytes((*resolved_parts, part))
            candidate_path = Path(os.fsdecode(candidate_bytes))
            if guards:
                _check_single_candidate_against_guards(target, candidate_bytes, guards)
            cur_fd = fd_stack[-1]

            allow_follow = follow_final_symlink if is_final_component else follow_ancestor_symlinks
            if allow_follow:
                try:
                    st = os.lstat(part, dir_fd=cur_fd)
                except FileNotFoundError:
                    raise
                except OSError as exc:
                    if guards:
                        raise IoBoundaryViolationError(target, f"{default_reason}:stat_failed:{exc.errno}") from exc
                    raise
                if stat.S_ISLNK(st.st_mode):
                    hops += 1
                    if hops > _MAX_SYMLINK_HOPS:
                        if guards:
                            raise IoBoundaryViolationError(target, f"{default_reason}:symlink_depth_exceeded")
                        raise SymlinkRejectedError(f"symlink depth exceeded for directory: {candidate_path}")
                    try:
                        link_target = os.readlink(part, dir_fd=cur_fd)
                    except OSError as exc:
                        if guards:
                            raise IoBoundaryViolationError(
                                target, f"{default_reason}:readlink_failed:{exc.errno}"
                            ) from exc
                        raise
                    if not link_target:
                        if guards:
                            raise IoBoundaryViolationError(target, f"{default_reason}:empty_symlink_target")
                        raise SymlinkRejectedError(f"empty symlink target for directory: {candidate_path}")
                    link_parts = [seg for seg in link_target.split(b"/") if seg]
                    if link_target.startswith(b"/"):
                        while len(fd_stack) > 1:
                            os.close(fd_stack.pop())
                        resolved_parts = []
                    if guards:
                        _check_walk_prefixes(target, resolved_parts, link_parts, guards)
                    queue = link_parts + queue
                    if guards:
                        _check_walk_prefixes(target, resolved_parts, queue, guards)
                    continue

            try:
                child_fd = os.open(part, _DIR_OPEN_FLAGS, dir_fd=cur_fd)
            except OSError as exc:
                if allow_follow and exc.errno in {errno.ELOOP, errno.ENOTDIR} and guards:
                    # Ancestor swapped between lstat and open under an active I/O boundary: fail closed.
                    raise IoBoundaryViolationError(target, f"{default_reason}:stat_failed:{exc.errno}") from exc
                if guards and exc.errno != errno.ENOENT and exc.errno not in {errno.ELOOP, errno.ENOTDIR}:
                    raise IoBoundaryViolationError(target, f"{default_reason}:stat_failed:{exc.errno}") from exc
                if guards and exc.errno in {errno.ELOOP, errno.ENOTDIR}:
                    try:
                        lstat_now = os.lstat(part, dir_fd=cur_fd)
                    except OSError as lstat_exc:
                        if lstat_exc.errno != errno.ENOENT:
                            raise IoBoundaryViolationError(
                                target, f"{default_reason}:stat_failed:{lstat_exc.errno}"
                            ) from lstat_exc
                    else:
                        if stat.S_ISLNK(lstat_now.st_mode):
                            _walk_symlink_chain_from_stack(
                                target,
                                tuple((fd, False) for fd in fd_stack),
                                resolved_parts,
                                [part, *queue],
                                guards,
                            )
                mapped = _map_dir_open_error(exc, candidate_path, lstat_target=part, dir_fd=cur_fd)
                if mapped is exc:
                    raise
                raise mapped from exc

            fd_stack.append(child_fd)
            resolved_parts.append(part)

        result_fd = fd_stack[-1]
        st = os.fstat(result_fd)
        canonical_bytes = _join_abs_bytes(resolved_parts)
        if not stat.S_ISDIR(st.st_mode):
            raise InvalidFileTypeError(f"expected directory: {target}")
        if require_private:
            _validate_private_dir(st, Path(os.fsdecode(canonical_bytes)))
        keep_stack = True
        return fd_stack, canonical_bytes, resolved_parts
    finally:
        if not keep_stack:
            _close_fd_list(fd_stack)


def _open_verified_dir_parts(
    target: Path,
    parts: Sequence[bytes],
    *,
    follow_ancestor_symlinks: bool,
    follow_final_symlink: bool,
    require_private: bool,
    guards: tuple[_IoBoundaryGuard, ...],
) -> tuple[int, bytes, list[bytes]]:
    """Open directory specified by ``parts`` using anchored ``dir_fd`` descent.

    Caller owns the returned ``dir_fd``. Returns ``(dir_fd, canonical_dir_bytes, resolved_parts)``.
    """
    fd_stack, canonical_bytes, resolved_parts = _open_verified_dir_stack(
        target,
        parts,
        follow_ancestor_symlinks=follow_ancestor_symlinks,
        follow_final_symlink=follow_final_symlink,
        require_private=require_private,
        guards=guards,
    )
    result_fd = fd_stack.pop()
    _close_fd_list(fd_stack)
    return result_fd, canonical_bytes, resolved_parts


def _open_verified_parent_and_leaf(
    target: Path,
    *,
    follow_ancestor_symlinks: bool,
    require_private_parent: bool = False,
    check_leaf_boundary: bool = False,
) -> tuple[int, bytes, bytes]:
    """Anchor-open ``target``'s parent directory and validate its leaf entry against active guards.

    Caller owns the returned ``parent_fd``. Returns ``(parent_fd, leaf_bytes, canonical_parent_bytes)``.
    """
    guards = _active_io_guards()
    raw_parts = _check_stage1_guards(target, guards)
    while raw_parts and raw_parts[-1] == b".":
        raw_parts.pop()
    if not raw_parts:
        raise InvalidFileTypeError(f"expected file path, got root directory: {target}")

    parent_parts = raw_parts[:-1]
    leaf_bytes = raw_parts[-1]
    fd_stack, canonical_parent_bytes, resolved_parts = _open_verified_dir_stack(
        target,
        parent_parts,
        follow_ancestor_symlinks=follow_ancestor_symlinks,
        follow_final_symlink=follow_ancestor_symlinks,
        require_private=require_private_parent,
        guards=guards,
    )
    keep_parent_fd = False
    parent_fd = fd_stack[-1]
    try:
        if guards:
            candidate_bytes = posixpath.join(canonical_parent_bytes, leaf_bytes)
            _check_single_candidate_against_guards(target, candidate_bytes, guards)
            if check_leaf_boundary:
                try:
                    leaf_st = os.lstat(leaf_bytes, dir_fd=parent_fd)
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    raise IoBoundaryViolationError(target, f"{guards[0].reason}:stat_failed:{exc.errno}") from exc
                else:
                    if stat.S_ISLNK(leaf_st.st_mode):
                        _walk_symlink_chain_from_stack(
                            target,
                            tuple((fd, False) for fd in fd_stack),
                            resolved_parts,
                            [leaf_bytes],
                            guards,
                        )
        keep_parent_fd = True
        return parent_fd, leaf_bytes, canonical_parent_bytes
    finally:
        if keep_parent_fd:
            fd_stack.pop()
        _close_fd_list(fd_stack)


@contextmanager
def open_directory_nofollow(
    path: Path, *, require_private: bool = False, follow_ancestor_symlinks: bool = True
) -> Iterator[int]:
    """Reject a linked leaf and optionally reject links at every ancestor during anchored descent."""
    target = Path(path)
    guards = _active_io_guards()
    parts = _check_stage1_guards(target, guards)
    dir_fd, canonical_bytes, _ = _open_verified_dir_parts(
        target,
        parts,
        follow_ancestor_symlinks=follow_ancestor_symlinks,
        follow_final_symlink=False,
        require_private=require_private,
        guards=guards,
    )
    try:
        st = os.fstat(dir_fd)
        with _OPEN_VERIFIED_DIRS_LOCK:
            _OPEN_VERIFIED_DIRS[dir_fd] = (st.st_dev, st.st_ino, canonical_bytes)
        yield dir_fd
    finally:
        with _OPEN_VERIFIED_DIRS_LOCK:
            _OPEN_VERIFIED_DIRS.pop(dir_fd, None)
        os.close(dir_fd)


def _verify_pinned_dir_matches_path(
    display_path: Path,
    canonical_dir_bytes: bytes,
    expected_dev: int,
    expected_ino: int,
    *,
    guards: tuple[_IoBoundaryGuard, ...],
    error_reason_suffix: str,
) -> None:
    """Confirm ``canonical_dir_bytes`` still resolves without symlinks to ``(expected_dev, expected_ino)``."""
    dir_parts = [seg for seg in canonical_dir_bytes.split(b"/") if seg]
    cur_fd = _open_verified_dir_parts(
        display_path,
        dir_parts,
        follow_ancestor_symlinks=False,
        follow_final_symlink=False,
        require_private=False,
        guards=guards,
    )[0]
    try:
        cur_st = os.fstat(cur_fd)
    finally:
        os.close(cur_fd)
    if (cur_st.st_dev, cur_st.st_ino) != (expected_dev, expected_ino):
        if guards:
            raise IoBoundaryViolationError(display_path, f"{guards[0].reason}:{error_reason_suffix}")
        raise FileNotFoundError(errno.ESTALE, f"pinned directory changed: {display_path}")


def _verify_pinned_parent_before_mutation(
    target: Path,
    canonical_parent_bytes: bytes,
    parent_stat: os.stat_result,
) -> None:
    """Re-verify a pinned parent directory immediately before mutating or unlinking."""
    guards = _active_io_guards()
    has_fences = bool(_CTX_MUTATION_FENCES.get())
    if not guards and not has_fences:
        return
    try:
        _verify_pinned_dir_matches_path(
            target,
            canonical_parent_bytes,
            parent_stat.st_dev,
            parent_stat.st_ino,
            guards=guards,
            error_reason_suffix="parent_identity_changed",
        )
    except (IoBoundaryViolationError, MutationFenceError):
        raise
    except (OSError, SymlinkRejectedError, InvalidFileTypeError) as exc:
        if guards:
            raise IoBoundaryViolationError(target, f"{guards[0].reason}:parent_identity_changed") from exc
        raise MutationFenceError(f"pinned parent directory changed before mutation: {target}") from exc


def _check_dir_fd_entry_boundary(dir_fd: int, name: str, guards: tuple[_IoBoundaryGuard, ...]) -> bytes:
    """Verify ``dir_fd`` provenance and check ``name`` (including symlink targets) against active guards.

    Checks registry membership and Stage 1 lexical/predicate guards BEFORE issuing any
    ``os.fstat(dir_fd)`` or child metadata call, then confirms the directory currently at
    the registered canonical pathname still matches ``(st_dev, st_ino)``.
    """
    name_bytes = os.fsencode(name)
    with _OPEN_VERIFIED_DIRS_LOCK:
        entry = _OPEN_VERIFIED_DIRS.get(dir_fd)
    if entry is None:
        raise IoBoundaryViolationError(Path(name), "unverified_dir_fd_under_io_boundary")

    expected_dev, expected_ino, dir_bytes = entry
    dir_parts = [seg for seg in dir_bytes.split(b"/") if seg]
    candidate_bytes = posixpath.join(dir_bytes, name_bytes)
    display_path = Path(os.fsdecode(candidate_bytes))
    _check_walk_prefixes(display_path, (), dir_parts, guards)
    _check_single_candidate_against_guards(display_path, candidate_bytes, guards)

    try:
        st = os.fstat(dir_fd)
    except OSError as exc:
        raise IoBoundaryViolationError(display_path, "unverified_dir_fd_under_io_boundary") from exc
    if (st.st_dev, st.st_ino) != (expected_dev, expected_ino):
        raise IoBoundaryViolationError(display_path, "unverified_dir_fd_under_io_boundary")

    try:
        _verify_pinned_dir_matches_path(
            display_path,
            dir_bytes,
            expected_dev,
            expected_ino,
            guards=guards,
            error_reason_suffix="dir_fd_provenance_changed",
        )
    except IoBoundaryViolationError:
        raise
    except (OSError, SymlinkRejectedError, InvalidFileTypeError) as exc:
        raise IoBoundaryViolationError(display_path, f"{guards[0].reason}:dir_fd_provenance_changed") from exc

    try:
        entry_st = os.lstat(name_bytes, dir_fd=dir_fd)
    except FileNotFoundError:
        return name_bytes
    except OSError as exc:
        raise IoBoundaryViolationError(display_path, f"{guards[0].reason}:stat_failed:{exc.errno}") from exc

    if stat.S_ISLNK(entry_st.st_mode):
        default_reason = guards[0].reason
        try:
            link_target = os.readlink(name_bytes, dir_fd=dir_fd)
        except OSError as exc:
            raise IoBoundaryViolationError(display_path, f"{default_reason}:readlink_failed:{exc.errno}") from exc
        if not link_target:
            raise IoBoundaryViolationError(display_path, f"{default_reason}:empty_symlink_target")
        link_parts = [seg for seg in link_target.split(b"/") if seg]
        base_parts: tuple[bytes, ...] = () if link_target.startswith(b"/") else tuple(dir_parts)
        _check_walk_prefixes(display_path, base_parts, link_parts, guards)
        root_fd = _open_root_dir_fd(display_path, guards)
        try:
            _walk_symlink_chain_from_stack(
                display_path,
                ((root_fd, False),),
                (),
                [*base_parts, *link_parts],
                guards,
            )
        finally:
            os.close(root_fd)
    return name_bytes


def ensure_directory(
    path: Path,
    *,
    mode: int = 0o755,
    private: bool = False,
    sync_parent: bool = True,
) -> Path:
    """Create missing directory segments safely using anchored ``dir_fd`` descent without following symlinks."""
    target = Path(path)
    effective_mode = _effective_dir_mode(mode, private)
    _before_write_path(target)

    with _span("store.ensure_directory"):
        guards = _active_io_guards()
        segments = [seg for seg in _raw_abs_bytes(target).split(b"/") if seg and seg != b"."]
        root_fd = _open_root_dir_fd(target, guards)
        fd_stack: list[int] = [root_fd]
        resolved_parts: list[bytes] = []
        try:
            for idx, seg in enumerate(segments):
                if seg == b"..":
                    if resolved_parts:
                        resolved_parts.pop()
                        os.close(fd_stack.pop())
                    continue

                is_last = idx == len(segments) - 1
                candidate_bytes = _join_abs_bytes((*resolved_parts, seg))
                candidate_path = Path(os.fsdecode(candidate_bytes))
                if guards:
                    _check_single_candidate_against_guards(target, candidate_bytes, guards)
                cur_fd = fd_stack[-1]

                try:
                    st = os.lstat(seg, dir_fd=cur_fd)
                except FileNotFoundError:
                    if b".." in segments[idx + 1 :]:
                        raise InvalidFileTypeError(
                            f"refusing to collapse '..' after missing directory component: {candidate_path}"
                        )
                    _before_write_path(candidate_path)
                    created = False
                    try:
                        os.mkdir(seg, effective_mode, dir_fd=cur_fd)
                        created = True
                        _count("store.mkdir")
                    except FileExistsError:
                        created = False
                    child_fd = _open_dir_fd_nofollow_at(cur_fd, seg, candidate_path)
                    try:
                        child_stat = os.fstat(child_fd)
                        if not stat.S_ISDIR(child_stat.st_mode):
                            raise InvalidFileTypeError(f"expected directory: {candidate_path}")
                        if created:
                            os.fchmod(child_fd, effective_mode)
                            child_stat = os.fstat(child_fd)
                            if sync_parent:
                                with _span("store.fsync_directory"):
                                    os.fsync(cur_fd)
                                _count("store.fsync")
                        if private and (created or is_last):
                            _validate_private_dir(child_stat, candidate_path)
                    except BaseException:
                        os.close(child_fd)
                        raise
                    fd_stack.append(child_fd)
                    resolved_parts.append(seg)
                    continue
                except OSError as exc:
                    if guards:
                        raise IoBoundaryViolationError(target, f"{guards[0].reason}:stat_failed:{exc.errno}") from exc
                    raise

                if stat.S_ISLNK(st.st_mode):
                    raise SymlinkRejectedError(f"symlink rejected while ensuring directory: {candidate_path}")
                if not stat.S_ISDIR(st.st_mode):
                    raise InvalidFileTypeError(f"expected directory component: {candidate_path}")
                child_fd = _open_dir_fd_nofollow_at(cur_fd, seg, candidate_path)
                fd_stack.append(child_fd)
                resolved_parts.append(seg)

            if private:
                final_stat = os.fstat(fd_stack[-1])
                _validate_private_dir(final_stat, Path(os.fsdecode(_join_abs_bytes(resolved_parts))))
        finally:
            _close_fd_list(fd_stack)
        return target


def fsync_directory(path: Path, *, before_fsync: Callable[[], None] | None = None) -> None:
    """Open ``path`` without following a leaf symlink and fsync its directory descriptor."""
    target = Path(path)
    with _span("store.fsync_directory"):
        with open_directory_nofollow(target) as dir_fd:
            if before_fsync is not None:
                before_fsync()
            os.fsync(dir_fd)
            _count("store.fsync")


def _read_regular_fd_limited(
    fd: int,
    *,
    max_bytes: int,
    record_type: str,
    require_private: bool,
    label: Path | str,
) -> bytes:
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):
        raise InvalidFileTypeError(f"{record_type} is not a regular file: {label}")
    if require_private:
        _validate_private_file(st, label)
    if st.st_size > max_bytes:
        raise RecordSizeError(record_type, st.st_size, max_bytes)
    buf = bytearray()
    while len(buf) <= max_bytes:
        chunk = os.read(fd, min(_READ_CHUNK_SIZE, max_bytes + 1 - len(buf)))
        if not chunk:
            break
        buf.extend(chunk)
    if len(buf) > max_bytes:
        raise RecordSizeError(record_type, len(buf), max_bytes)
    data = bytes(buf)
    _count("store.read_bytes", len(data))
    return data


def ensure_file_and_parent_durable(
    path: Path,
    *,
    expected_sha256: str | None = None,
    max_bytes: int,
    link_is_server_durable: bool = False,
) -> os.stat_result:
    """Verify a regular file's bytes/digest, fsync it, and optionally fsync its parent directory.

    Revalidates the target inode via the anchored parent ``dir_fd`` in both
    ``link_is_server_durable=True`` and ``False`` modes. Raises ``CellDurabilityError``
    on any durability, file-type, size, digest, or inode mismatch.
    """
    _validate_positive_int(max_bytes, "max_bytes")
    target = Path(path)

    with _span("store.ensure_file_and_parent_durable"):
        parent_fd: int | None = None
        active_error: BaseException | None = None
        try:
            parent_fd, leaf_bytes, _ = _open_verified_parent_and_leaf(
                target,
                follow_ancestor_symlinks=False,
                check_leaf_boundary=True,
            )
            try:
                fd = os.open(leaf_bytes, _REG_READ_FLAGS, dir_fd=parent_fd)
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise SymlinkRejectedError(f"symlink rejected: {target}") from exc
                raise
            fd_error: BaseException | None = None
            try:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode):
                    raise InvalidFileTypeError(f"expected regular file: {target}")
                if st.st_size > max_bytes:
                    raise RecordSizeError("durable_file", st.st_size, max_bytes)
                buf = bytearray()
                while len(buf) <= max_bytes:
                    chunk = os.read(fd, min(_READ_CHUNK_SIZE, max_bytes + 1 - len(buf)))
                    if not chunk:
                        break
                    buf.extend(chunk)
                if len(buf) > max_bytes:
                    raise RecordSizeError("durable_file", len(buf), max_bytes)
                data = bytes(buf)
                _count("store.read_bytes", len(data))
                if expected_sha256 is not None:
                    actual_sha256 = sha256_bytes(data)
                    if actual_sha256 != expected_sha256:
                        raise CellDurabilityError(
                            f"SHA-256 mismatch for {target}: expected {expected_sha256}, got {actual_sha256}"
                        )
                with _span("store.fsync_file"):
                    os.fsync(fd)
                _count("store.fsync")
            except BaseException as exc:
                fd_error = exc
                raise
            finally:
                try:
                    os.close(fd)
                except OSError as close_exc:
                    if fd_error is None:
                        raise
                    fd_error.add_note(f"file close failed: {close_exc}")

            if not link_is_server_durable:
                with _span("store.fsync_directory"):
                    os.fsync(parent_fd)
                _count("store.fsync")

            after_stat = os.lstat(leaf_bytes, dir_fd=parent_fd)
            if not stat.S_ISREG(after_stat.st_mode):
                raise CellDurabilityError(f"target ceased to be a regular file during durability check: {target}")
            if (after_stat.st_dev, after_stat.st_ino) != (st.st_dev, st.st_ino):
                raise CellDurabilityError(f"target inode changed during durability check: {target}")
            return after_stat
        except CellDurabilityError as exc:
            active_error = exc
            raise
        except (OSError, SymlinkRejectedError, InvalidFileTypeError, RecordSizeError) as exc:
            active_error = CellDurabilityError(f"durability verification failed for {target}: {exc}")
            raise active_error from exc
        except BaseException as exc:
            active_error = exc
            raise
        finally:
            if parent_fd is not None:
                try:
                    os.close(parent_fd)
                except OSError as close_exc:
                    if active_error is None:
                        raise CellDurabilityError(
                            f"durability verification failed closing parent for {target}: {close_exc}"
                        ) from close_exc
                    active_error.add_note(f"parent close failed: {close_exc}")


class DirectorySyncBatch:
    """Deduplicated batch of directory fsync operations retaining verified descriptors by ``(st_dev, st_ino)``.

    Retains a non-inheritable directory descriptor per unique inode from enqueue time
    through ``flush()`` (or context exit) so directory renames or pathname reuse cannot
    redirect a durability barrier to a different inode.
    """

    def __init__(self) -> None:
        self._entries: dict[tuple[int, int], tuple[int, bytes]] = {}

    def _add_verified_fd(self, dir_fd: int, dir_stat: os.stat_result, canonical_dir_bytes: bytes) -> None:
        key = (dir_stat.st_dev, dir_stat.st_ino)
        if key in self._entries:
            return
        dup_fd = os.dup(dir_fd)
        self._entries[key] = (dup_fd, canonical_dir_bytes)

    def add(self, directory: Path) -> None:
        target = Path(directory)
        guards = _active_io_guards()
        parts = _check_stage1_guards(target, guards)
        dir_fd, canonical_bytes, _ = _open_verified_dir_parts(
            target,
            parts,
            follow_ancestor_symlinks=True,
            follow_final_symlink=False,
            require_private=False,
            guards=guards,
        )
        try:
            st = os.fstat(dir_fd)
            key = (st.st_dev, st.st_ino)
            if key not in self._entries:
                self._entries[key] = (dir_fd, canonical_bytes)
                dir_fd = -1
        finally:
            if dir_fd >= 0:
                os.close(dir_fd)

    def _close_all(self) -> None:
        entries = list(self._entries.values())
        self._entries.clear()
        for dup_fd, _ in entries:
            try:
                os.close(dup_fd)
            except OSError:
                pass

    def flush(self) -> int:
        entries = list(self._entries.items())
        self._entries.clear()
        synced_count = 0
        primary_error: BaseException | None = None
        guards = _active_io_guards()
        try:
            for (expected_dev, expected_ino), (dup_fd, canonical_bytes) in entries:
                if guards:
                    dir_parts = [seg for seg in canonical_bytes.split(b"/") if seg]
                    display_path = Path(os.fsdecode(canonical_bytes))
                    _check_walk_prefixes(display_path, (), dir_parts, guards)
                    try:
                        _verify_pinned_dir_matches_path(
                            display_path,
                            canonical_bytes,
                            expected_dev,
                            expected_ino,
                            guards=guards,
                            error_reason_suffix="dir_fd_provenance_changed",
                        )
                    except IoBoundaryViolationError:
                        raise
                    except (OSError, SymlinkRejectedError, InvalidFileTypeError) as exc:
                        raise IoBoundaryViolationError(
                            display_path, f"{guards[0].reason}:dir_fd_provenance_changed"
                        ) from exc
                try:
                    with _span("store.fsync_directory"):
                        os.fsync(dup_fd)
                    _count("store.fsync")
                    synced_count += 1
                except OSError as exc:
                    raise AtomicReplaceError("post_replace", exc) from exc
            return synced_count
        except BaseException as exc:
            primary_error = exc
            raise
        finally:
            close_error: OSError | None = None
            for _, (dup_fd, _) in entries:
                try:
                    os.close(dup_fd)
                except OSError as exc:
                    if primary_error is not None:
                        primary_error.add_note(f"batched dir_fd close failed: {exc}")
                    elif close_error is None:
                        close_error = exc
            if primary_error is None and close_error is not None:
                raise AtomicReplaceError("post_replace", close_error) from close_error

    def __enter__(self) -> DirectorySyncBatch:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if exc_type is None:
            self.flush()
        else:
            self._close_all()

    def __del__(self) -> None:
        try:
            self._close_all()
        except Exception:
            pass


def read_bytes_limited(
    path: Path,
    *,
    max_bytes: int,
    record_type: str = "record",
    require_private: bool = False,
) -> bytes:
    """Read bounded bytes from a regular file using anchored parent descent and ``O_NOFOLLOW``."""
    _validate_positive_int(max_bytes, "max_bytes")
    _validate_record_type(record_type)
    target = Path(path)
    with _span("store.read_bytes"):
        parent_fd, leaf_bytes, _ = _open_verified_parent_and_leaf(
            target,
            follow_ancestor_symlinks=True,
            check_leaf_boundary=True,
        )
        try:
            try:
                fd = os.open(leaf_bytes, _REG_READ_FLAGS, dir_fd=parent_fd)
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise SymlinkRejectedError(f"symlink rejected for {record_type}: {target}") from exc
                raise
            try:
                return _read_regular_fd_limited(
                    fd,
                    max_bytes=max_bytes,
                    record_type=record_type,
                    require_private=require_private,
                    label=target,
                )
            finally:
                os.close(fd)
        finally:
            os.close(parent_fd)


def read_bytes_limited_at(
    dir_fd: int,
    name: str,
    *,
    max_bytes: int,
    record_type: str = "record",
    require_private: bool = False,
) -> bytes:
    """Read bounded bytes from a regular file inside an already-opened ``dir_fd``.

    When any ``forbid_root_io_guard`` is active, verifies ``dir_fd`` provenance against
    ``open_directory_nofollow`` registrations and enforces guard rules on both the
    directory and entry (including symlink targets) before ``openat``.
    """
    _validate_positive_int(max_bytes, "max_bytes")
    _validate_record_type(record_type)
    _validate_entry_name(name)
    guards = _active_io_guards()
    if guards:
        name_bytes = _check_dir_fd_entry_boundary(dir_fd, name, guards)
    else:
        name_bytes = os.fsencode(name)
    with _span("store.read_bytes"):
        try:
            fd = os.open(name_bytes, _REG_READ_FLAGS, dir_fd=dir_fd)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise SymlinkRejectedError(f"symlink rejected for {record_type}: {name}") from exc
            raise
        try:
            return _read_regular_fd_limited(
                fd,
                max_bytes=max_bytes,
                record_type=record_type,
                require_private=require_private,
                label=name,
            )
        finally:
            os.close(fd)


def _read_json_limited_with_codec(
    path: Path,
    *,
    codec: StrictJsonCodec,
    max_bytes: int,
    record_type: str,
    require_private: bool,
) -> dict[str, Any]:
    raw = read_bytes_limited(path, max_bytes=max_bytes, record_type=record_type, require_private=require_private)
    return codec.decode_object(raw, max_bytes=max_bytes, record_type=record_type)


def _read_json_limited_at_with_codec(
    dir_fd: int,
    name: str,
    *,
    codec: StrictJsonCodec,
    max_bytes: int,
    record_type: str,
    require_private: bool,
) -> dict[str, Any]:
    raw = read_bytes_limited_at(
        dir_fd,
        name,
        max_bytes=max_bytes,
        record_type=record_type,
        require_private=require_private,
    )
    return codec.decode_object(raw, max_bytes=max_bytes, record_type=record_type)


def read_json_limited(
    path: Path,
    *,
    max_bytes: int,
    record_type: str = "json_record",
    require_private: bool = False,
) -> dict[str, Any]:
    """Read and strictly decode a bounded JSON object without following symlinks."""
    return _read_json_limited_with_codec(
        path,
        codec=_DEFAULT_CODEC,
        max_bytes=max_bytes,
        record_type=record_type,
        require_private=require_private,
    )


def read_json_limited_at(
    dir_fd: int,
    name: str,
    *,
    max_bytes: int,
    record_type: str = "json_record",
    require_private: bool = False,
) -> dict[str, Any]:
    """Read and strictly decode a bounded JSON object inside ``dir_fd``."""
    return _read_json_limited_at_with_codec(
        dir_fd,
        name,
        codec=_DEFAULT_CODEC,
        max_bytes=max_bytes,
        record_type=record_type,
        require_private=require_private,
    )


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    total = len(view)
    offset = 0
    while offset < total:
        written = os.write(fd, view[offset:])
        if written <= 0:
            raise OSError(errno.EIO, f"os.write returned {written} before finishing {total} bytes")
        offset += written


def _unlink_quietly_at(
    dir_fd: int,
    name_bytes: bytes,
    canonical_dir_bytes: bytes,
    display_path: Path,
) -> None:
    guards = _active_io_guards()
    if guards:
        _check_single_candidate_against_guards(
            display_path,
            posixpath.join(canonical_dir_bytes, name_bytes),
            guards,
        )
    try:
        os.unlink(name_bytes, dir_fd=dir_fd)
    except FileNotFoundError:
        pass


def _make_tmp_name_bytes(target_name: str) -> bytes:
    prefix = os.fsencode(target_name[:_TMP_MAX_PREFIX_LEN])
    return b"." + prefix + b"." + secrets.token_hex(16).encode("ascii") + b".tmp"


def _write_temp_file_at(
    dir_fd: int,
    canonical_dir_bytes: bytes,
    target_name: str,
    encoded: bytes,
    *,
    file_mode: int,
    sync_file: bool,
) -> tuple[bytes, Path, os.stat_result]:
    tmp_name_bytes: bytes | None = None
    tmp_path: Path | None = None
    tmp_fd: int | None = None
    for _ in range(_TMP_CREATE_MAX_ATTEMPTS):
        candidate_name = _make_tmp_name_bytes(target_name)
        candidate_bytes = posixpath.join(canonical_dir_bytes, candidate_name)
        candidate_path = Path(os.fsdecode(candidate_bytes))
        guards = _active_io_guards()
        if guards:
            _check_single_candidate_against_guards(candidate_path, candidate_bytes, guards)
        try:
            tmp_fd = os.open(candidate_name, _TMP_CREATE_FLAGS, file_mode, dir_fd=dir_fd)
            tmp_name_bytes = candidate_name
            tmp_path = candidate_path
            break
        except FileExistsError:
            continue
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise SymlinkRejectedError(f"symlink rejected for temporary file: {candidate_path}") from exc
            raise
    if tmp_fd is None or tmp_name_bytes is None or tmp_path is None:
        raise AlreadyExistsError(
            f"unable to allocate unique temporary file in {Path(os.fsdecode(canonical_dir_bytes))}"
        )

    succeeded = False
    try:
        os.fchmod(tmp_fd, file_mode)
        _write_all(tmp_fd, encoded)
        _count("store.write_bytes", len(encoded))
        if sync_file:
            with _span("store.fsync_file"):
                os.fsync(tmp_fd)
            _count("store.fsync")
        tmp_stat = os.fstat(tmp_fd)
        succeeded = True
    finally:
        close_error: OSError | None = None
        try:
            os.close(tmp_fd)
        except OSError as exc:
            close_error = exc
        if not succeeded:
            _unlink_quietly_at(dir_fd, tmp_name_bytes, canonical_dir_bytes, tmp_path)
        elif close_error is not None:
            _unlink_quietly_at(dir_fd, tmp_name_bytes, canonical_dir_bytes, tmp_path)
            raise close_error
    return tmp_name_bytes, tmp_path, tmp_stat


def _reject_if_symlink_at(parent_fd: int, leaf_bytes: bytes, target: Path) -> None:
    try:
        st = os.lstat(leaf_bytes, dir_fd=parent_fd)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode):
        raise SymlinkRejectedError(f"refusing to replace symlink target: {target}")


def _validate_published_private_file(
    post_stat: os.stat_result,
    tmp_stat: os.stat_result,
    target: Path,
) -> None:
    if not stat.S_ISREG(post_stat.st_mode):
        raise InvalidFileTypeError(f"published private file is not a regular file: {target}")
    if (post_stat.st_dev, post_stat.st_ino) != (tmp_stat.st_dev, tmp_stat.st_ino):
        raise InvalidFileTypeError(f"published private file inode does not match staged file: {target}")
    _validate_private_file(post_stat, target)


def _open_parent_creating_if_missing(
    target: Path,
    *,
    private: bool,
    sync_parent: bool,
) -> tuple[int, bytes, bytes]:
    try:
        return _open_verified_parent_and_leaf(
            target,
            follow_ancestor_symlinks=False,
            require_private_parent=private,
        )
    except FileNotFoundError:
        ensure_directory(
            _uncollapsed_parent_path(target),
            mode=_PRIVATE_DIR_MODE if private else 0o755,
            private=private,
            sync_parent=sync_parent,
        )
        return _open_verified_parent_and_leaf(
            target,
            follow_ancestor_symlinks=False,
            require_private_parent=private,
        )


def _sync_or_batch_parent_dir(
    parent_fd: int,
    parent_stat: os.stat_result,
    canonical_parent_bytes: bytes,
    dir_sync_batch: DirectorySyncBatch | None,
    *,
    io_step_observer: Callable[[str], None] | None = None,
) -> None:
    if dir_sync_batch is not None:
        dir_sync_batch._add_verified_fd(parent_fd, parent_stat, canonical_parent_bytes)
        return
    if io_step_observer is not None:
        io_step_observer("directory_fsync")
    with _span("store.fsync_directory"):
        os.fsync(parent_fd)
    _count("store.fsync")


def create_if_absent_bytes(
    path: Path,
    encoded: bytes,
    *,
    staging_dir: Path | None = None,
    mode: int = 0o644,
    private: bool = False,
    dir_sync_batch: DirectorySyncBatch | None = None,
) -> os.stat_result:
    """Create ``path`` exclusively via temp write, fsync, and hard link (zero half-written visibility)."""
    target = Path(path)
    file_mode = _effective_file_mode(mode, private)
    stage_dir = Path(staging_dir) if staging_dir is not None else _uncollapsed_parent_path(target)
    _before_write_path(target)
    if staging_dir is not None:
        _before_write_path(stage_dir)

    with _span("store.create_if_absent"):
        parent_fd: int | None = None
        stage_fd: int | None = None
        owns_stage_fd = False
        tmp_name_bytes: bytes | None = None
        tmp_path: Path | None = None
        canonical_stage_bytes = b""
        try:
            if staging_dir is not None:
                guards = _active_io_guards()
                stage_parts = _check_stage1_guards(stage_dir, guards)
                stage_fd, canonical_stage_bytes, _ = _open_verified_dir_parts(
                    stage_dir,
                    stage_parts,
                    follow_ancestor_symlinks=False,
                    follow_final_symlink=False,
                    require_private=private,
                    guards=guards,
                )
                owns_stage_fd = True
                parent_fd, leaf_bytes, canonical_parent_bytes = _open_verified_parent_and_leaf(
                    target,
                    follow_ancestor_symlinks=False,
                    require_private_parent=private,
                )
            else:
                parent_fd, leaf_bytes, canonical_parent_bytes = _open_parent_creating_if_missing(
                    target,
                    private=private,
                    sync_parent=True,
                )
                stage_fd = parent_fd
                canonical_stage_bytes = canonical_parent_bytes

            parent_stat = os.fstat(parent_fd)
            stage_stat = os.fstat(stage_fd) if owns_stage_fd else parent_stat
            tmp_name_bytes, tmp_path, tmp_stat = _write_temp_file_at(
                stage_fd,
                canonical_stage_bytes,
                target.name,
                encoded,
                file_mode=file_mode,
                sync_file=True,
            )

            _before_write_path(target)
            with _namespace_entry_lock(parent_stat, leaf_bytes):
                _verify_pinned_parent_before_mutation(target, canonical_parent_bytes, parent_stat)
                if owns_stage_fd:
                    _verify_pinned_parent_before_mutation(stage_dir, canonical_stage_bytes, stage_stat)
                try:
                    os.link(
                        tmp_name_bytes,
                        leaf_bytes,
                        src_dir_fd=stage_fd,
                        dst_dir_fd=parent_fd,
                        follow_symlinks=False,
                    )
                except OSError as exc:
                    if exc.errno == errno.EEXIST:
                        raise AlreadyExistsError(f"record already exists: {target}") from exc
                    if exc.errno == errno.EXDEV:
                        raise StorageConfigurationError(
                            f"cross-device link rejected from {stage_dir} to {target}"
                        ) from exc
                    if exc.errno == errno.ELOOP:
                        raise SymlinkRejectedError(f"symlink rejected at target: {target}") from exc
                    raise
            _count("store.link")

            _unlink_quietly_at(stage_fd, tmp_name_bytes, canonical_stage_bytes, tmp_path)
            tmp_name_bytes = None
            _count("store.unlink")

            _sync_or_batch_parent_dir(parent_fd, parent_stat, canonical_parent_bytes, dir_sync_batch)

            try:
                post_stat = os.lstat(leaf_bytes, dir_fd=parent_fd)
            except FileNotFoundError as exc:
                if private:
                    raise InvalidFileTypeError(f"published private file missing after create: {target}") from exc
                raise
            if private:
                _validate_published_private_file(post_stat, tmp_stat, target)
            return post_stat
        finally:
            if tmp_name_bytes is not None and tmp_path is not None and stage_fd is not None:
                try:
                    _verify_pinned_parent_before_mutation(
                        stage_dir if owns_stage_fd else target,
                        canonical_stage_bytes,
                        stage_stat,
                    )
                    _unlink_quietly_at(stage_fd, tmp_name_bytes, canonical_stage_bytes, tmp_path)
                except Exception:
                    pass
            if owns_stage_fd and stage_fd is not None:
                os.close(stage_fd)
            if parent_fd is not None:
                os.close(parent_fd)


def _create_if_absent_json_with_codec(
    path: Path,
    value: Mapping[str, Any],
    *,
    codec: StrictJsonCodec,
    max_bytes: int,
    staging_dir: Path | None,
    mode: int,
    private: bool,
    dir_sync_batch: DirectorySyncBatch | None,
) -> os.stat_result:
    _validate_positive_int(max_bytes, "max_bytes")
    _before_write_path(Path(path))
    encoded = codec.encode_canonical_bytes(value, max_bytes=max_bytes, record_type="json_record")
    return create_if_absent_bytes(
        path,
        encoded,
        staging_dir=staging_dir,
        mode=mode,
        private=private,
        dir_sync_batch=dir_sync_batch,
    )


def create_if_absent_json(
    path: Path,
    value: Mapping[str, Any],
    *,
    max_bytes: int,
    staging_dir: Path | None = None,
    mode: int = 0o644,
    private: bool = False,
    dir_sync_batch: DirectorySyncBatch | None = None,
) -> os.stat_result:
    """Exclusively create a canonical JSON file with bounded size and zero half-written visibility."""
    return _create_if_absent_json_with_codec(
        path,
        value,
        codec=_DEFAULT_CODEC,
        max_bytes=max_bytes,
        staging_dir=staging_dir,
        mode=mode,
        private=private,
        dir_sync_batch=dir_sync_batch,
    )


def atomic_replace_bytes(
    path: Path,
    encoded: bytes,
    *,
    mode: int = 0o644,
    private: bool = False,
    before_replace: Callable[[os.stat_result], None] | None = None,
    io_step_observer: Callable[[str], None] | None = None,
    dir_sync_batch: DirectorySyncBatch | None = None,
    verify_inode: bool = True,
) -> os.stat_result | None:
    """Atomically replace ``path`` with exact three-stage ``AtomicReplaceError`` reporting."""
    target = Path(path)
    file_mode = _effective_file_mode(mode, private)
    _before_write_path(target)

    parent_fd: int | None = None
    parent_stat: os.stat_result | None = None
    canonical_parent_bytes = b""
    tmp_name_bytes: bytes | None = None
    tmp_path: Path | None = None
    tmp_stat: os.stat_result | None = None
    replace_started = False
    replace_completed = False
    result: os.stat_result | None = None
    failure: BaseException | None = None
    failure_tb = None

    with _span("store.atomic_replace"):
        try:
            parent_fd, leaf_bytes, canonical_parent_bytes = _open_parent_creating_if_missing(
                target,
                private=private,
                sync_parent=True,
            )
            parent_stat = os.fstat(parent_fd)
            _reject_if_symlink_at(parent_fd, leaf_bytes, target)
            tmp_name_bytes, tmp_path, tmp_stat = _write_temp_file_at(
                parent_fd,
                canonical_parent_bytes,
                target.name,
                encoded,
                file_mode=file_mode,
                sync_file=True,
            )
            if io_step_observer is not None:
                io_step_observer("before_replace")
            _before_write_path(target)
            with _namespace_entry_lock(parent_stat, leaf_bytes):
                _verify_pinned_parent_before_mutation(target, canonical_parent_bytes, parent_stat)
                _reject_if_symlink_at(parent_fd, leaf_bytes, target)
                if before_replace is not None:
                    before_replace(tmp_stat)
                    _verify_pinned_parent_before_mutation(target, canonical_parent_bytes, parent_stat)
                    _reject_if_symlink_at(parent_fd, leaf_bytes, target)
                replace_started = True
                os.replace(
                    tmp_name_bytes,
                    leaf_bytes,
                    src_dir_fd=parent_fd,
                    dst_dir_fd=parent_fd,
                )
                replace_completed = True
                tmp_name_bytes = None
            _count("store.replace")
            if io_step_observer is not None:
                io_step_observer("after_replace")
            _sync_or_batch_parent_dir(
                parent_fd,
                parent_stat,
                canonical_parent_bytes,
                dir_sync_batch,
                io_step_observer=io_step_observer,
            )
            if private:
                try:
                    post_stat = os.lstat(leaf_bytes, dir_fd=parent_fd)
                except FileNotFoundError as exc:
                    raise InvalidFileTypeError(f"published private file missing after replace: {target}") from exc
                _validate_published_private_file(post_stat, tmp_stat, target)
                result = post_stat
            elif verify_inode:
                try:
                    post_stat = os.lstat(leaf_bytes, dir_fd=parent_fd)
                except OSError:
                    result = None
                else:
                    if (post_stat.st_dev, post_stat.st_ino) == (tmp_stat.st_dev, tmp_stat.st_ino):
                        result = post_stat
                    else:
                        result = None
        except BaseException as exc:
            failure = exc
            failure_tb = exc.__traceback__
        finally:
            if tmp_name_bytes is not None and tmp_path is not None and parent_fd is not None:
                try:
                    if parent_stat is not None:
                        _verify_pinned_parent_before_mutation(target, canonical_parent_bytes, parent_stat)
                    _unlink_quietly_at(parent_fd, tmp_name_bytes, canonical_parent_bytes, tmp_path)
                except Exception as cleanup_exc:
                    if failure is None:
                        failure = cleanup_exc
                        failure_tb = cleanup_exc.__traceback__
                    else:
                        failure.add_note(f"temporary-file cleanup also failed: {cleanup_exc}")
            if parent_fd is not None:
                try:
                    os.close(parent_fd)
                except OSError as close_exc:
                    if failure is None:
                        failure = close_exc
                        failure_tb = close_exc.__traceback__
                    else:
                        failure.add_note(f"parent close failed: {close_exc}")

    if failure is not None:
        if isinstance(failure, OSError):
            stage: AtomicReplaceStage = (
                "pre_replace" if not replace_started else "post_replace" if replace_completed else "replace_unknown"
            )
            wrapped = AtomicReplaceError(stage, failure)
            for note in getattr(failure, "__notes__", ()):
                wrapped.add_note(note)
            raise wrapped.with_traceback(failure_tb) from failure
        raise failure.with_traceback(failure_tb)
    return result


def _atomic_replace_json_with_codec(
    path: Path,
    value: Mapping[str, Any],
    *,
    codec: StrictJsonCodec,
    max_bytes: int | None,
    mode: int,
    private: bool,
    pretty: bool,
    before_replace: Callable[[os.stat_result], None] | None,
    io_step_observer: Callable[[str], None] | None,
    dir_sync_batch: DirectorySyncBatch | None,
    verify_inode: bool,
) -> os.stat_result | None:
    if max_bytes is not None:
        _validate_positive_int(max_bytes, "max_bytes")
    _before_write_path(Path(path))
    encoded = (
        codec.encode_pretty_bytes(value, max_bytes=max_bytes, record_type="json_record")
        if pretty
        else codec.encode_canonical_bytes(value, max_bytes=max_bytes, record_type="json_record")
    )
    return atomic_replace_bytes(
        path,
        encoded,
        mode=mode,
        private=private,
        before_replace=before_replace,
        io_step_observer=io_step_observer,
        dir_sync_batch=dir_sync_batch,
        verify_inode=verify_inode,
    )


def atomic_replace_json(
    path: Path,
    value: Mapping[str, Any],
    *,
    max_bytes: int | None = None,
    mode: int = 0o644,
    private: bool = False,
    pretty: bool = False,
    before_replace: Callable[[os.stat_result], None] | None = None,
    io_step_observer: Callable[[str], None] | None = None,
    dir_sync_batch: DirectorySyncBatch | None = None,
    verify_inode: bool = True,
) -> os.stat_result | None:
    """Atomically replace ``path`` with strict canonical or pretty UTF-8 JSON."""
    return _atomic_replace_json_with_codec(
        path,
        value,
        codec=_DEFAULT_CODEC,
        max_bytes=max_bytes,
        mode=mode,
        private=private,
        pretty=pretty,
        before_replace=before_replace,
        io_step_observer=io_step_observer,
        dir_sync_batch=dir_sync_batch,
        verify_inode=verify_inode,
    )


def atomic_replace_advisory(path: Path, encoded: bytes, *, mode: int = 0o644) -> None:
    """Atomically replace an advisory file without file or directory fsync."""
    target = Path(path)
    file_mode = _validate_mode(mode)
    _before_write_path(target)

    parent_fd: int | None = None
    parent_stat: os.stat_result | None = None
    canonical_parent_bytes = b""
    tmp_name_bytes: bytes | None = None
    tmp_path: Path | None = None
    with _span("store.atomic_replace_advisory"):
        try:
            parent_fd, leaf_bytes, canonical_parent_bytes = _open_parent_creating_if_missing(
                target,
                private=False,
                sync_parent=False,
            )
            parent_stat = os.fstat(parent_fd)
            _reject_if_symlink_at(parent_fd, leaf_bytes, target)
            tmp_name_bytes, tmp_path, _ = _write_temp_file_at(
                parent_fd,
                canonical_parent_bytes,
                target.name,
                encoded,
                file_mode=file_mode,
                sync_file=False,
            )
            _before_write_path(target)
            with _namespace_entry_lock(parent_stat, leaf_bytes):
                _verify_pinned_parent_before_mutation(target, canonical_parent_bytes, parent_stat)
                _reject_if_symlink_at(parent_fd, leaf_bytes, target)
                os.replace(
                    tmp_name_bytes,
                    leaf_bytes,
                    src_dir_fd=parent_fd,
                    dst_dir_fd=parent_fd,
                )
                tmp_name_bytes = None
            _count("store.replace")
        finally:
            if tmp_name_bytes is not None and tmp_path is not None and parent_fd is not None:
                try:
                    if parent_stat is not None:
                        _verify_pinned_parent_before_mutation(target, canonical_parent_bytes, parent_stat)
                    _unlink_quietly_at(parent_fd, tmp_name_bytes, canonical_parent_bytes, tmp_path)
                except Exception:
                    pass
            if parent_fd is not None:
                os.close(parent_fd)


def unlink_if_same_inode(
    path: Path,
    expected_dev: int,
    expected_ino: int,
    *,
    sync_parent: bool = True,
) -> bool:
    """Unlink ``path`` only when its directory entry still references ``(expected_dev, expected_ino)``.

    In-process mutations through ``store`` primitives are serialized per
    ``(parent_dev, parent_ino, name)``. Cross-process namespace serialization MUST be
    enforced by the caller (for example, an exclusive ``LockHierarchy`` lock or a
    non-reused ``VersionedCasCell`` slot).
    """
    target = Path(path)
    _validate_entry_name(target.name)
    _before_write_path(target)

    with _span("store.unlink_if_same_inode"):
        parent_fd: int | None = None
        try:
            parent_fd, leaf_bytes, canonical_parent_bytes = _open_verified_parent_and_leaf(
                target,
                follow_ancestor_symlinks=False,
            )
            parent_stat = os.fstat(parent_fd)
            with _namespace_entry_lock(parent_stat, leaf_bytes):
                _verify_pinned_parent_before_mutation(target, canonical_parent_bytes, parent_stat)
                try:
                    st = os.lstat(leaf_bytes, dir_fd=parent_fd)
                except FileNotFoundError:
                    return False
                if (st.st_dev, st.st_ino) != (expected_dev, expected_ino):
                    return False
                try:
                    os.unlink(leaf_bytes, dir_fd=parent_fd)
                except FileNotFoundError:
                    return False
            _count("store.unlink")
            if sync_parent:
                with _span("store.fsync_directory"):
                    os.fsync(parent_fd)
                _count("store.fsync")
            return True
        except FileNotFoundError:
            return False
        finally:
            if parent_fd is not None:
                os.close(parent_fd)


class DurableStore:
    """Formal persistence facade mirroring all 13 module-level primitives."""

    def __init__(self, *, codec: StrictJsonCodec | None = None) -> None:
        self._codec: StrictJsonCodec = codec if codec is not None else _DEFAULT_CODEC

    def read_bytes_limited(
        self,
        path: Path,
        *,
        max_bytes: int,
        record_type: str = "record",
        require_private: bool = False,
    ) -> bytes:
        return read_bytes_limited(path, max_bytes=max_bytes, record_type=record_type, require_private=require_private)

    def read_bytes_limited_at(
        self,
        dir_fd: int,
        name: str,
        *,
        max_bytes: int,
        record_type: str = "record",
        require_private: bool = False,
    ) -> bytes:
        return read_bytes_limited_at(
            dir_fd,
            name,
            max_bytes=max_bytes,
            record_type=record_type,
            require_private=require_private,
        )

    def read_json_limited(
        self,
        path: Path,
        *,
        max_bytes: int,
        record_type: str = "json_record",
        require_private: bool = False,
    ) -> dict[str, Any]:
        return _read_json_limited_with_codec(
            path,
            codec=self._codec,
            max_bytes=max_bytes,
            record_type=record_type,
            require_private=require_private,
        )

    def read_json_limited_at(
        self,
        dir_fd: int,
        name: str,
        *,
        max_bytes: int,
        record_type: str = "json_record",
        require_private: bool = False,
    ) -> dict[str, Any]:
        return _read_json_limited_at_with_codec(
            dir_fd,
            name,
            codec=self._codec,
            max_bytes=max_bytes,
            record_type=record_type,
            require_private=require_private,
        )

    def create_if_absent_bytes(
        self,
        path: Path,
        encoded: bytes,
        *,
        staging_dir: Path | None = None,
        mode: int = 0o644,
        private: bool = False,
        dir_sync_batch: DirectorySyncBatch | None = None,
    ) -> os.stat_result:
        return create_if_absent_bytes(
            path,
            encoded,
            staging_dir=staging_dir,
            mode=mode,
            private=private,
            dir_sync_batch=dir_sync_batch,
        )

    def create_if_absent_json(
        self,
        path: Path,
        value: Mapping[str, Any],
        *,
        max_bytes: int,
        staging_dir: Path | None = None,
        mode: int = 0o644,
        private: bool = False,
        dir_sync_batch: DirectorySyncBatch | None = None,
    ) -> os.stat_result:
        return _create_if_absent_json_with_codec(
            path,
            value,
            codec=self._codec,
            max_bytes=max_bytes,
            staging_dir=staging_dir,
            mode=mode,
            private=private,
            dir_sync_batch=dir_sync_batch,
        )

    def atomic_replace_bytes(
        self,
        path: Path,
        encoded: bytes,
        *,
        mode: int = 0o644,
        private: bool = False,
        before_replace: Callable[[os.stat_result], None] | None = None,
        io_step_observer: Callable[[str], None] | None = None,
        dir_sync_batch: DirectorySyncBatch | None = None,
        verify_inode: bool = True,
    ) -> os.stat_result | None:
        return atomic_replace_bytes(
            path,
            encoded,
            mode=mode,
            private=private,
            before_replace=before_replace,
            io_step_observer=io_step_observer,
            dir_sync_batch=dir_sync_batch,
            verify_inode=verify_inode,
        )

    def atomic_replace_json(
        self,
        path: Path,
        value: Mapping[str, Any],
        *,
        max_bytes: int | None = None,
        mode: int = 0o644,
        private: bool = False,
        pretty: bool = False,
        before_replace: Callable[[os.stat_result], None] | None = None,
        io_step_observer: Callable[[str], None] | None = None,
        dir_sync_batch: DirectorySyncBatch | None = None,
        verify_inode: bool = True,
    ) -> os.stat_result | None:
        return _atomic_replace_json_with_codec(
            path,
            value,
            codec=self._codec,
            max_bytes=max_bytes,
            mode=mode,
            private=private,
            pretty=pretty,
            before_replace=before_replace,
            io_step_observer=io_step_observer,
            dir_sync_batch=dir_sync_batch,
            verify_inode=verify_inode,
        )

    def atomic_replace_advisory(self, path: Path, encoded: bytes, *, mode: int = 0o644) -> None:
        atomic_replace_advisory(path, encoded, mode=mode)

    def unlink_if_same_inode(
        self,
        path: Path,
        expected_dev: int,
        expected_ino: int,
        *,
        sync_parent: bool = True,
    ) -> bool:
        return unlink_if_same_inode(path, expected_dev, expected_ino, sync_parent=sync_parent)

    def fsync_directory(self, path: Path, *, before_fsync: Callable[[], None] | None = None) -> None:
        fsync_directory(path, before_fsync=before_fsync)

    def ensure_directory(
        self,
        path: Path,
        *,
        mode: int = 0o755,
        private: bool = False,
        sync_parent: bool = True,
    ) -> Path:
        return ensure_directory(path, mode=mode, private=private, sync_parent=sync_parent)

    def ensure_file_and_parent_durable(
        self,
        path: Path,
        *,
        expected_sha256: str | None = None,
        max_bytes: int,
        link_is_server_durable: bool = False,
    ) -> os.stat_result:
        return ensure_file_and_parent_durable(
            path,
            expected_sha256=expected_sha256,
            max_bytes=max_bytes,
            link_is_server_durable=link_is_server_durable,
        )


__all__ = (
    "DirectorySyncBatch",
    "DurableStore",
    "MutationFence",
    "assert_writable",
    "atomic_replace_advisory",
    "atomic_replace_bytes",
    "atomic_replace_json",
    "check_io_boundary",
    "check_mutation_fence",
    "create_if_absent_bytes",
    "create_if_absent_json",
    "ensure_directory",
    "ensure_file_and_parent_durable",
    "fenced_mutations",
    "forbid_root_io_guard",
    "fsync_directory",
    "observe_storage_io",
    "open_directory_nofollow",
    "read_bytes_limited",
    "read_bytes_limited_at",
    "read_json_limited",
    "read_json_limited_at",
    "read_only_guard",
    "sha256_bytes",
    "unlink_if_same_inode",
)
