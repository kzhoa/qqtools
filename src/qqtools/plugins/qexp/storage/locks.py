"""Pre-created flock primitives, thread-local lock hierarchy, and inheritable slot leases.

Pure mechanism module: owns zero business lock rank constants and zero ``kernel/`` imports.
"""

from __future__ import annotations

import errno
import fcntl
import os
import posixpath
import stat
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from .errors import (
    InvalidFileTypeError,
    LockFileReplacedError,
    LockOrderViolationError,
    RecordSizeError,
    SymlinkRejectedError,
)
from .store import (
    _lexical_normpath,
    _validate_mode,
    assert_writable,
    check_io_boundary,
    check_mutation_fence,
    ensure_directory,
    open_directory_nofollow,
)

LockDomain = Literal["shared", "local"]
LockMode = Literal["shared", "exclusive"]
LockProbeState = Literal["held", "free", "missing"]
_LockAcquireReason = Literal["acquired", "contended", "missing_lock_file"]

_VALID_DOMAINS: frozenset[str] = frozenset({"shared", "local"})
_VALID_MODES: frozenset[str] = frozenset({"shared", "exclusive"})
_CONTENDED_ERRNOS: frozenset[int] = frozenset({errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES})

_PRIVATE_DIR_MODE = 0o700
_PRIVATE_FILE_MODE = 0o600
_LOCK_OPEN_BASE_FLAGS = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)
_CREATE_RETRY_ATTEMPTS = 4
_MAX_SLOT_TAG_BYTES = 65_536
_TAG_READ_CHUNK_BYTES = 4096
_SAFE_PREFIX_CHARS: frozenset[str] = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")

_OBSERVERS: ContextVar[tuple[LockContentionObserver, ...]] = ContextVar(
    "qexp_lock_contention_observers",
    default=(),
)
_GLOBAL_THREAD_STATE = threading.local()


_lexical_canonical_path = _lexical_normpath


def _split_parent_and_leaf(path: Path) -> tuple[Path, str]:
    norm = _lexical_canonical_path(path)
    parent, leaf = posixpath.split(norm)
    if not leaf or leaf in {".", ".."}:
        raise InvalidFileTypeError(f"expected lock file path, got directory: {path}")
    return Path(parent), leaf


def _validate_private_file(st: os.stat_result, target: Path) -> None:
    if st.st_uid != os.geteuid():
        raise InvalidFileTypeError(f"private lock file owned by unexpected uid {st.st_uid}: {target}")
    if stat.S_IMODE(st.st_mode) != _PRIVATE_FILE_MODE:
        raise InvalidFileTypeError(
            f"private lock file permissions must be 0o600 (got {oct(stat.S_IMODE(st.st_mode))}): {target}"
        )
    if st.st_nlink != 1:
        raise InvalidFileTypeError(f"private lock file must have st_nlink == 1 (got {st.st_nlink}): {target}")


def _thread_stack() -> list[_HeldLockEntry]:
    stack = getattr(_GLOBAL_THREAD_STATE, "stack", None)
    if stack is None:
        stack = []
        _GLOBAL_THREAD_STATE.stack = stack
    return stack


@dataclass(frozen=True, slots=True)
class LockKey:
    """Abstract domain/rank/path lock identifier with pure lexical canonicalization."""

    domain: LockDomain
    rank: int
    path: Path

    def __post_init__(self) -> None:
        if self.domain not in _VALID_DOMAINS:
            raise ValueError(f"lock domain must be 'shared' or 'local', got {self.domain!r}")
        if type(self.rank) is not int or self.rank < 0:
            raise ValueError(f"lock rank must be a non-negative int, got {self.rank!r}")
        if not isinstance(self.path, Path):
            raise TypeError(f"lock path must be a Path, got {type(self.path).__name__}")
        if "\x00" in os.fspath(self.path):
            raise ValueError(f"lock path contains embedded null byte: {self.path!r}")

    @property
    def canonical_path(self) -> str:
        """Pure lexical ``normpath(abspath(path))`` with POSIX leading ``//`` collapse and zero syscalls."""
        return _lexical_canonical_path(self.path)


@dataclass(frozen=True, slots=True)
class LockAcquisition:
    """Result yielded when entering a ``LockHierarchy`` acquisition context."""

    key: LockKey
    mode: LockMode
    acquired: bool
    reason: _LockAcquireReason

    @property
    def is_missing(self) -> bool:
        """Return ``True`` when a non-creating acquisition found no lock file on disk."""
        return (not self.acquired) and self.reason == "missing_lock_file"


class LockContentionObserver(Protocol):
    """In-memory observer notified around ``flock`` wait attempts (zero disk writes)."""

    def on_wait_start(self, key: LockKey, mode: LockMode) -> None: ...

    def on_wait_end(self, key: LockKey, mode: LockMode, acquired: bool, waited_ns: int) -> None: ...


@contextmanager
def observe_lock_contention(observer: LockContentionObserver) -> Iterator[None]:
    """Register a ``ContextVar``-scoped contention observer for the current context."""
    token = _OBSERVERS.set((*_OBSERVERS.get(), observer))
    try:
        yield
    finally:
        _OBSERVERS.reset(token)


def _notify_wait_start(observers: tuple[LockContentionObserver, ...], key: LockKey, mode: LockMode) -> None:
    for observer in observers:
        try:
            observer.on_wait_start(key, mode)
        except Exception:
            pass


def _notify_wait_end(
    observers: tuple[LockContentionObserver, ...],
    key: LockKey,
    mode: LockMode,
    acquired: bool,
    waited_ns: int,
) -> None:
    for observer in reversed(observers):
        try:
            observer.on_wait_end(key, mode, acquired, waited_ns)
        except Exception:
            pass


def _open_regular_nofollow_at(
    parent_fd: int,
    leaf: str,
    target: Path,
    *,
    flags: int,
    mode: int | None = None,
) -> int:
    try:
        if mode is None:
            return os.open(leaf, flags, dir_fd=parent_fd)
        return os.open(leaf, flags, mode, dir_fd=parent_fd)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise SymlinkRejectedError(f"symlink rejected for lock file: {target}") from exc
        raise


def _open_or_create_rw_leaf_at(
    parent_fd: int,
    leaf: str,
    target: Path,
    *,
    create: bool,
    file_mode: int,
    private: bool,
    always_fsync_parent: bool,
) -> int | None:
    rw_flags = os.O_RDWR | _LOCK_OPEN_BASE_FLAGS
    create_flags = rw_flags | os.O_CREAT | os.O_EXCL
    last_missing: FileNotFoundError | None = None
    for _ in range(_CREATE_RETRY_ATTEMPTS):
        if create:
            try:
                fd = _open_regular_nofollow_at(parent_fd, leaf, target, flags=create_flags, mode=file_mode)
                created = True
            except FileExistsError:
                try:
                    fd = _open_regular_nofollow_at(parent_fd, leaf, target, flags=rw_flags)
                except FileNotFoundError as exc:
                    last_missing = exc
                    continue
                created = False
        else:
            try:
                fd = _open_regular_nofollow_at(parent_fd, leaf, target, flags=rw_flags)
            except FileNotFoundError:
                return None
            created = False

        try:
            if created:
                os.fchmod(fd, file_mode)
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise InvalidFileTypeError(f"lock target is not a regular file: {target}")
            if private:
                _validate_private_file(st, target)
            if created or always_fsync_parent:
                os.fsync(parent_fd)
            return fd
        except BaseException:
            os.close(fd)
            raise

    if last_missing is not None:
        raise last_missing
    raise FileNotFoundError(errno.ENOENT, f"unable to open or create lock file: {target}")


def ensure_lock_file(path: Path, *, mode: int = 0o644, private: bool = False) -> Path:
    """Create (if absent) and fsync a stable regular lock file without replacing existing inodes."""
    target = Path(path)
    effective_mode = _PRIVATE_FILE_MODE if private else _validate_mode(mode)
    check_io_boundary(target)
    assert_writable(target)
    check_mutation_fence(target)
    parent, leaf = _split_parent_and_leaf(target)
    try:
        with open_directory_nofollow(parent, require_private=private) as parent_fd:
            fd = _open_or_create_rw_leaf_at(
                parent_fd,
                leaf,
                target,
                create=True,
                file_mode=effective_mode,
                private=private,
                always_fsync_parent=True,
            )
            if fd is not None:
                os.close(fd)
    except FileNotFoundError:
        ensure_directory(parent, mode=_PRIVATE_DIR_MODE if private else 0o755, private=private, sync_parent=True)
        with open_directory_nofollow(parent, require_private=private) as parent_fd:
            fd = _open_or_create_rw_leaf_at(
                parent_fd,
                leaf,
                target,
                create=True,
                file_mode=effective_mode,
                private=private,
                always_fsync_parent=True,
            )
            if fd is not None:
                os.close(fd)
    return target


def probe_lock_held(path: Path) -> LockProbeState:
    """Instantaneously probe whether an exclusive flock is held without mutating the lock stack.

    Opens read-only with ``O_NOFOLLOW`` and zero ``O_CREAT``; enforces ``forbid_root_io_guard``.
    """
    target = Path(path)
    check_io_boundary(target)
    parent, leaf = _split_parent_and_leaf(target)
    try:
        with open_directory_nofollow(parent) as parent_fd:
            try:
                fd = _open_regular_nofollow_at(
                    parent_fd,
                    leaf,
                    target,
                    flags=os.O_RDONLY | _LOCK_OPEN_BASE_FLAGS,
                )
            except FileNotFoundError:
                return "missing"
            locked = False
            try:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode):
                    raise InvalidFileTypeError(f"lock target is not a regular file: {target}")
                try:
                    fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except OSError as exc:
                    if exc.errno in _CONTENDED_ERRNOS:
                        return "held"
                    raise
                locked = True
                return "free"
            finally:
                if locked:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    except OSError:
                        pass
                os.close(fd)
    except FileNotFoundError:
        return "missing"


@dataclass(frozen=True, slots=True)
class _HeldLockEntry:
    key: LockKey
    canonical_path: str
    mode: LockMode
    owner_thread_id: int


def _validate_lock_order(stack: list[_HeldLockEntry], key: LockKey, mode: LockMode) -> str:
    canonical = key.canonical_path
    if stack and stack[0].key.domain != key.domain:
        raise LockOrderViolationError(
            f"cross_domain_lock_forbidden: held {stack[0].key.domain!r}, requested {key.domain!r} ({canonical})"
        )
    for held in stack:
        if held.canonical_path == canonical:
            if held.key.rank != key.rank:
                raise LockOrderViolationError(
                    f"inconsistent_rank_for_path: held rank {held.key.rank}, requested {key.rank} ({canonical})"
                )
            if held.mode == "shared" and mode == "exclusive":
                raise LockOrderViolationError(f"lock_upgrade_forbidden: {canonical}")
            raise LockOrderViolationError(f"duplicate_lock_forbidden: {canonical}")
    if stack:
        top = stack[-1]
        if (key.rank, canonical) <= (top.key.rank, top.canonical_path):
            raise LockOrderViolationError(
                f"lock_order_inversion: held ({top.key.rank}, {top.canonical_path}), requested ({key.rank}, {canonical})"
            )
    return canonical


def _verify_post_lock_inode(
    parent: Path,
    leaf: str,
    orig_parent_stat: os.stat_result,
    fd: int,
    target: Path,
) -> None:
    fd_stat = os.fstat(fd)
    if not stat.S_ISREG(fd_stat.st_mode):
        raise InvalidFileTypeError(f"lock target is not a regular file: {target}")
    try:
        with open_directory_nofollow(parent) as cur_parent_fd:
            cur_parent_stat = os.fstat(cur_parent_fd)
            if (cur_parent_stat.st_dev, cur_parent_stat.st_ino) != (
                orig_parent_stat.st_dev,
                orig_parent_stat.st_ino,
            ):
                raise LockFileReplacedError(f"lock parent directory replaced after lock acquisition: {target}")
            try:
                path_stat = os.lstat(leaf, dir_fd=cur_parent_fd)
            except FileNotFoundError as exc:
                raise LockFileReplacedError(f"lock file disappeared after lock acquisition: {target}") from exc
    except (FileNotFoundError, SymlinkRejectedError, InvalidFileTypeError) as exc:
        raise LockFileReplacedError(f"lock parent directory changed after lock acquisition: {target}") from exc
    if not stat.S_ISREG(path_stat.st_mode) or (path_stat.st_dev, path_stat.st_ino) != (
        fd_stat.st_dev,
        fd_stat.st_ino,
    ):
        raise LockFileReplacedError(f"lock file inode replaced after lock acquisition: {target}")


def _acquire_flock_observed(fd: int, key: LockKey, mode: LockMode, *, blocking: bool) -> bool:
    flock_flags = fcntl.LOCK_EX if mode == "exclusive" else fcntl.LOCK_SH
    if not blocking:
        flock_flags |= fcntl.LOCK_NB
    observers = _OBSERVERS.get()
    if not observers:
        try:
            fcntl.flock(fd, flock_flags)
            return True
        except OSError as exc:
            if not blocking and exc.errno in _CONTENDED_ERRNOS:
                return False
            raise

    start_ns = time.monotonic_ns()
    _notify_wait_start(observers, key, mode)
    acquired = False
    try:
        try:
            fcntl.flock(fd, flock_flags)
            acquired = True
            return True
        except OSError as exc:
            if not blocking and exc.errno in _CONTENDED_ERRNOS:
                return False
            raise
    finally:
        waited_ns = time.monotonic_ns() - start_ns
        _notify_wait_end(observers, key, mode, acquired, waited_ns)


def _open_and_lock(
    key: LockKey,
    mode: LockMode,
    *,
    blocking: bool,
    create: bool,
) -> tuple[int, bool] | None:
    parent, leaf = _split_parent_and_leaf(key.path)
    orig_parent_stat: os.stat_result
    fd: int | None
    locked = False

    if mode == "shared":
        try:
            with open_directory_nofollow(parent) as parent_fd:
                orig_parent_stat = os.fstat(parent_fd)
                fd = _open_regular_nofollow_at(
                    parent_fd,
                    leaf,
                    key.path,
                    flags=os.O_RDONLY | _LOCK_OPEN_BASE_FLAGS,
                )
        except FileNotFoundError:
            if not create:
                return None
            ensure_lock_file(key.path)
            with open_directory_nofollow(parent) as parent_fd:
                orig_parent_stat = os.fstat(parent_fd)
                fd = _open_regular_nofollow_at(
                    parent_fd,
                    leaf,
                    key.path,
                    flags=os.O_RDONLY | _LOCK_OPEN_BASE_FLAGS,
                )
    else:
        try:
            with open_directory_nofollow(parent) as parent_fd:
                orig_parent_stat = os.fstat(parent_fd)
                fd = _open_or_create_rw_leaf_at(
                    parent_fd,
                    leaf,
                    key.path,
                    create=create,
                    file_mode=0o644,
                    private=False,
                    always_fsync_parent=False,
                )
        except FileNotFoundError:
            if not create:
                return None
            ensure_directory(parent, mode=0o755, private=False, sync_parent=True)
            with open_directory_nofollow(parent) as parent_fd:
                orig_parent_stat = os.fstat(parent_fd)
                fd = _open_or_create_rw_leaf_at(
                    parent_fd,
                    leaf,
                    key.path,
                    create=True,
                    file_mode=0o644,
                    private=False,
                    always_fsync_parent=False,
                )
        if fd is None:
            return None

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise InvalidFileTypeError(f"lock target is not a regular file: {key.path}")
        if not _acquire_flock_observed(fd, key, mode, blocking=blocking):
            os.close(fd)
            return -1, False
        locked = True
        _verify_post_lock_inode(parent, leaf, orig_parent_stat, fd, key.path)
        return fd, True
    except BaseException:
        if locked:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        os.close(fd)
        raise


class _LockContextManager(AbstractContextManager[LockAcquisition]):
    """Explicit lock context manager rejecting cross-thread or non-LIFO exits before unlocking."""

    __slots__ = (
        "_blocking",
        "_create",
        "_entered",
        "_entry",
        "_fd",
        "_key",
        "_mode",
        "_owner_stack",
        "_owner_tid",
        "_released",
    )

    def __init__(self, key: LockKey, mode: LockMode, *, blocking: bool, create: bool) -> None:
        self._key: LockKey = key
        self._mode: LockMode = mode
        self._blocking: bool = blocking
        self._create: bool = create
        self._entered: bool = False
        self._released: bool = False
        self._fd: int = -1
        self._entry: _HeldLockEntry | None = None
        self._owner_tid: int = -1
        self._owner_stack: list[_HeldLockEntry] | None = None

    def __enter__(self) -> LockAcquisition:
        if self._entered:
            raise LockOrderViolationError(f"lock_context_reenter_forbidden: {self._key.canonical_path}")
        if self._mode not in _VALID_MODES:
            raise ValueError(f"lock mode must be 'shared' or 'exclusive', got {self._mode!r}")
        check_io_boundary(self._key.path)
        if self._create or self._mode == "exclusive":
            assert_writable(self._key.path)
        if self._create:
            check_mutation_fence(self._key.path)

        stack = _thread_stack()
        canonical = _validate_lock_order(stack, self._key, self._mode)

        result = _open_and_lock(self._key, self._mode, blocking=self._blocking, create=self._create)
        self._entered = True
        if result is None:
            self._released = True
            return LockAcquisition(key=self._key, mode=self._mode, acquired=False, reason="missing_lock_file")
        fd, acquired = result
        if not acquired:
            self._released = True
            return LockAcquisition(key=self._key, mode=self._mode, acquired=False, reason="contended")

        owner_thread_id = threading.get_ident()
        entry = _HeldLockEntry(
            key=self._key,
            canonical_path=canonical,
            mode=self._mode,
            owner_thread_id=owner_thread_id,
        )
        self._owner_tid = owner_thread_id
        self._owner_stack = stack
        self._entry = entry
        self._fd = fd
        self._released = False
        stack.append(entry)
        return LockAcquisition(key=self._key, mode=self._mode, acquired=True, reason="acquired")

    def __exit__(self, exc_type: object, exc: object, tb: object) -> Literal[False]:
        if not self._entered or self._released:
            return False
        entry = self._entry
        stack = self._owner_stack
        assert entry is not None and stack is not None
        if threading.get_ident() != self._owner_tid:
            raise LockOrderViolationError(f"cross_thread_lock_release_forbidden: {entry.canonical_path}")
        if not stack or stack[-1] is not entry:
            raise LockOrderViolationError(f"lock_stack_lifo_violation: {entry.canonical_path}")

        stack.pop()
        self._released = True
        fd = self._fd
        self._fd = -1
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            os.close(fd)
        return False


class LockHierarchy:
    """Thread-local strict total-order lock stack shared across all instances on the same OS thread.

    Uses a single module-level ``threading.local()`` stack so every lock MUST be
    acquired and released on the same OS thread in strict LIFO order.
    """

    def acquire(
        self,
        key: LockKey,
        mode: LockMode,
        *,
        blocking: bool = True,
        create: bool = False,
    ) -> AbstractContextManager[LockAcquisition]:
        """Acquire ``key`` in ``mode`` after enforcing boundaries, domain isolation, and strict rank order."""
        return _LockContextManager(key, mode, blocking=blocking, create=create)

    def shared(
        self,
        key: LockKey,
        *,
        blocking: bool = True,
        create: bool = False,
    ) -> AbstractContextManager[LockAcquisition]:
        """Acquire ``key`` in shared (``LOCK_SH``) mode."""
        return self.acquire(key, "shared", blocking=blocking, create=create)

    def exclusive(
        self,
        key: LockKey,
        *,
        blocking: bool = True,
        create: bool = False,
    ) -> AbstractContextManager[LockAcquisition]:
        """Acquire ``key`` in exclusive (``LOCK_EX``) mode."""
        return self.acquire(key, "exclusive", blocking=blocking, create=create)

    @contextmanager
    def acquire_many(
        self,
        keys: Sequence[LockKey],
        mode: LockMode,
        *,
        blocking: bool = True,
        create: bool = False,
    ) -> Iterator[bool]:
        """Acquire ``keys`` sorted by ``(rank, canonical_path)``, rolling back cleanly on failure."""
        if mode not in _VALID_MODES:
            raise ValueError(f"lock mode must be 'shared' or 'exclusive', got {mode!r}")
        if not keys:
            yield True
            return

        # Enforce guards across the entire batch before domain/duplicate/order checks.
        for item in keys:
            check_io_boundary(item.path)
        if create or mode == "exclusive":
            for item in keys:
                assert_writable(item.path)
        if create:
            for item in keys:
                check_mutation_fence(item.path)

        ordered = sorted(keys, key=lambda item: (item.rank, item.canonical_path))
        domains = {item.domain for item in ordered}
        if len(domains) > 1:
            raise LockOrderViolationError(f"cross_domain_lock_forbidden: {sorted(domains)}")

        seen_ranks: dict[str, int] = {}
        for item in ordered:
            canon = item.canonical_path
            prev_rank = seen_ranks.get(canon)
            if prev_rank is not None:
                if prev_rank != item.rank:
                    raise LockOrderViolationError(f"inconsistent_rank_for_path: {prev_rank} vs {item.rank} ({canon})")
                raise LockOrderViolationError(f"duplicate_lock_forbidden: {canon}")
            seen_ranks[canon] = item.rank

        with ExitStack() as exit_stack:
            all_acquired = True
            for item in ordered:
                acq = exit_stack.enter_context(self.acquire(item, mode, blocking=blocking, create=create))
                if not acq.acquired:
                    all_acquired = False
                    break
            if all_acquired:
                yield True
                return
        yield False

    def assert_held(self, key: LockKey, *, min_mode: LockMode = "shared") -> None:
        """Assert ``key`` is currently held on this OS thread with at least ``min_mode``."""
        if min_mode not in _VALID_MODES:
            raise ValueError(f"min_mode must be 'shared' or 'exclusive', got {min_mode!r}")
        canonical = key.canonical_path
        for held in _thread_stack():
            if held.canonical_path == canonical:
                if held.key.domain != key.domain:
                    raise LockOrderViolationError(
                        f"cross_domain_lock_forbidden: held {held.key.domain!r}, expected {key.domain!r} ({canonical})"
                    )
                if held.key.rank != key.rank:
                    raise LockOrderViolationError(
                        f"inconsistent_rank_for_path: held rank {held.key.rank}, expected {key.rank} ({canonical})"
                    )
                if min_mode == "exclusive" and held.mode != "exclusive":
                    raise LockOrderViolationError(f"exclusive lock required, held shared: {canonical}")
                return
        raise LockOrderViolationError(f"required lock not held: {canonical}")

    def assert_stack_empty(self) -> None:
        """Assert the current OS thread holds zero locks."""
        assert_lock_stack_empty()

    def held_locks(self) -> tuple[tuple[LockKey, LockMode], ...]:
        """Return currently held ``(LockKey, LockMode)`` entries on this OS thread."""
        return tuple((entry.key, entry.mode) for entry in _thread_stack())

    def is_domain_held(self, domain: LockDomain) -> bool:
        """Return whether any lock in ``domain`` is currently held on this OS thread."""
        if domain not in _VALID_DOMAINS:
            raise ValueError(f"lock domain must be 'shared' or 'local', got {domain!r}")
        return any(entry.key.domain == domain for entry in _thread_stack())


def assert_lock_stack_empty() -> None:
    """Assert the current OS thread holds zero locks across all ``LockHierarchy`` instances."""
    if _thread_stack():
        raise LockOrderViolationError("lock_stack_not_empty")


def _validate_slot_prefix(prefix: str) -> str:
    if (
        not isinstance(prefix, str)
        or not prefix
        or prefix in {".", ".."}
        or any(ch not in _SAFE_PREFIX_CHARS for ch in prefix)
    ):
        raise ValueError(f"invalid slot file prefix: {prefix!r}")
    return prefix


def _write_slot_tag(fd: int, owner_tag: bytes) -> None:
    os.ftruncate(fd, 0)
    view = memoryview(owner_tag)
    total = len(view)
    offset = 0
    while offset < total:
        written = os.pwrite(fd, view[offset:], offset)
        if written <= 0:
            raise OSError(errno.EIO, f"os.pwrite returned {written} before finishing {total} bytes")
        offset += written


def _read_slot_tag_from_fd(fd: int) -> bytes:
    buf = bytearray()
    while len(buf) < _MAX_SLOT_TAG_BYTES:
        chunk = os.pread(fd, min(_TAG_READ_CHUNK_BYTES, _MAX_SLOT_TAG_BYTES - len(buf)), len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


@dataclass(frozen=True, slots=True)
class OccupiedSlotInfo:
    """Snapshot of an occupied inheritable slot lease and its raw owner tag."""

    slot_index: int
    raw_tag: bytes


class SlotLeasePool:
    """Out-of-stack inheritable ``flock`` slot pool for subprocess worker leases.

    Never pushes onto any ``LockHierarchy`` stack; returned file descriptors are
    marked inheritable so child processes retain the live lock across parent exit.
    """

    def __init__(self, slot_dir: Path, capacity: int, *, prefix: str = "worker-slot") -> None:
        if type(capacity) is not int or capacity < 1:
            raise ValueError(f"slot capacity must be a positive int, got {capacity!r}")
        self._slot_dir: Path = Path(slot_dir)
        self._capacity: int = capacity
        self._prefix: str = _validate_slot_prefix(prefix)

    def _slot_path(self, slot_index: int) -> Path:
        if type(slot_index) is not int or slot_index < 0 or slot_index >= self._capacity:
            raise ValueError(f"slot_index must be an int in [0, {self._capacity - 1}], got {slot_index!r}")
        return self._slot_dir / f"{self._prefix}-{slot_index}.lock"

    def _validate_owner_tag(self, owner_tag: bytes) -> bytes:
        if not isinstance(owner_tag, bytes):
            raise TypeError(f"owner_tag must be bytes, got {type(owner_tag).__name__}")
        if len(owner_tag) > _MAX_SLOT_TAG_BYTES:
            raise RecordSizeError("slot_owner_tag", len(owner_tag), _MAX_SLOT_TAG_BYTES)
        return owner_tag

    def probe_occupied(self) -> tuple[OccupiedSlotInfo, ...]:
        """Return info for every currently occupied slot without creating files."""
        check_io_boundary(self._slot_dir)
        occupied: list[OccupiedSlotInfo] = []
        try:
            with open_directory_nofollow(self._slot_dir) as parent_fd:
                for slot_index in range(self._capacity):
                    slot_path = self._slot_path(slot_index)
                    check_io_boundary(slot_path)
                    try:
                        fd = _open_regular_nofollow_at(
                            parent_fd,
                            slot_path.name,
                            slot_path,
                            flags=os.O_RDONLY | _LOCK_OPEN_BASE_FLAGS,
                        )
                    except FileNotFoundError:
                        continue
                    locked = False
                    try:
                        st = os.fstat(fd)
                        if not stat.S_ISREG(st.st_mode):
                            raise InvalidFileTypeError(f"slot lock target is not a regular file: {slot_path}")
                        try:
                            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
                        except OSError as exc:
                            if exc.errno in _CONTENDED_ERRNOS:
                                occupied.append(
                                    OccupiedSlotInfo(slot_index=slot_index, raw_tag=_read_slot_tag_from_fd(fd))
                                )
                                continue
                            raise
                        locked = True
                    finally:
                        if locked:
                            try:
                                fcntl.flock(fd, fcntl.LOCK_UN)
                            except OSError:
                                pass
                        os.close(fd)
        except FileNotFoundError:
            return ()
        return tuple(occupied)

    def is_slot_occupied(self, slot_index: int) -> bool:
        """Return ``True`` when ``slot_index`` currently has an exclusive flock held."""
        return probe_lock_held(self._slot_path(slot_index)) == "held"

    def read_slot_tag(self, slot_index: int) -> bytes | None:
        """Return the raw owner tag for an occupied slot, or ``None`` if free or missing."""
        slot_path = self._slot_path(slot_index)
        check_io_boundary(slot_path)
        try:
            with open_directory_nofollow(self._slot_dir) as parent_fd:
                try:
                    fd = _open_regular_nofollow_at(
                        parent_fd,
                        slot_path.name,
                        slot_path,
                        flags=os.O_RDONLY | _LOCK_OPEN_BASE_FLAGS,
                    )
                except FileNotFoundError:
                    return None
                locked = False
                try:
                    st = os.fstat(fd)
                    if not stat.S_ISREG(st.st_mode):
                        raise InvalidFileTypeError(f"slot lock target is not a regular file: {slot_path}")
                    try:
                        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
                    except OSError as exc:
                        if exc.errno in _CONTENDED_ERRNOS:
                            return _read_slot_tag_from_fd(fd)
                        raise
                    locked = True
                    return None
                finally:
                    if locked:
                        try:
                            fcntl.flock(fd, fcntl.LOCK_UN)
                        except OSError:
                            pass
                    os.close(fd)
        except FileNotFoundError:
            return None

    def try_acquire_inheritable(self, *, owner_tag: bytes, create: bool = True) -> tuple[int, int] | None:
        """Acquire a free slot with ``LOCK_EX|LOCK_NB``, write ``owner_tag``, and mark the fd inheritable."""
        tag = self._validate_owner_tag(owner_tag)
        check_io_boundary(self._slot_dir)
        assert_writable(self._slot_dir)
        check_mutation_fence(self._slot_dir)

        try:
            with open_directory_nofollow(self._slot_dir) as parent_fd:
                return self._try_acquire_in_dir(parent_fd, tag, create=create)
        except FileNotFoundError:
            if not create:
                return None
            ensure_directory(self._slot_dir, mode=_PRIVATE_DIR_MODE, private=False, sync_parent=True)
            with open_directory_nofollow(self._slot_dir) as parent_fd:
                return self._try_acquire_in_dir(parent_fd, tag, create=True)

    def _try_acquire_in_dir(self, parent_fd: int, owner_tag: bytes, *, create: bool) -> tuple[int, int] | None:
        orig_parent_stat = os.fstat(parent_fd)
        for slot_index in range(self._capacity):
            slot_path = self._slot_path(slot_index)
            check_io_boundary(slot_path)
            if create:
                check_mutation_fence(slot_path)
            fd = _open_or_create_rw_leaf_at(
                parent_fd,
                slot_path.name,
                slot_path,
                create=create,
                file_mode=_PRIVATE_FILE_MODE,
                private=False,
                always_fsync_parent=False,
            )
            if fd is None:
                continue
            locked = False
            handed_off = False
            try:
                st = os.fstat(fd)
                if not stat.S_ISREG(st.st_mode):
                    raise InvalidFileTypeError(f"slot lock target is not a regular file: {slot_path}")
                if st.st_uid != os.geteuid():
                    raise InvalidFileTypeError(f"slot lock file owned by unexpected uid {st.st_uid}: {slot_path}")
                if st.st_nlink != 1:
                    raise InvalidFileTypeError(
                        f"slot lock file must have st_nlink == 1 (got {st.st_nlink}): {slot_path}"
                    )
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc:
                    if exc.errno in _CONTENDED_ERRNOS:
                        continue
                    raise
                locked = True
                _verify_post_lock_inode(self._slot_dir, slot_path.name, orig_parent_stat, fd, slot_path)
                st_after = os.fstat(fd)
                if not stat.S_ISREG(st_after.st_mode):
                    raise InvalidFileTypeError(f"slot lock target is not a regular file: {slot_path}")
                if st_after.st_uid != os.geteuid():
                    raise InvalidFileTypeError(f"slot lock file owned by unexpected uid {st_after.st_uid}: {slot_path}")
                if st_after.st_nlink != 1:
                    raise InvalidFileTypeError(
                        f"slot lock file must have st_nlink == 1 (got {st_after.st_nlink}): {slot_path}"
                    )
                if stat.S_IMODE(st_after.st_mode) != _PRIVATE_FILE_MODE:
                    os.fchmod(fd, _PRIVATE_FILE_MODE)
                if stat.S_IMODE(os.fstat(fd).st_mode) != _PRIVATE_FILE_MODE:
                    raise InvalidFileTypeError(f"slot lock file permissions must be 0o600: {slot_path}")
                _write_slot_tag(fd, owner_tag)
                os.set_inheritable(fd, True)
                handed_off = True
                return (slot_index, fd)
            finally:
                if not handed_off:
                    if locked:
                        try:
                            fcntl.flock(fd, fcntl.LOCK_UN)
                        except OSError:
                            pass
                    os.close(fd)
        return None

    def write_tag(self, locked_fd: int, owner_tag: bytes) -> None:
        """Overwrite the owner tag on an already-locked slot file descriptor."""
        if type(locked_fd) is not int or locked_fd < 0:
            raise ValueError(f"locked_fd must be a non-negative int, got {locked_fd!r}")
        tag = self._validate_owner_tag(owner_tag)
        check_io_boundary(self._slot_dir)
        assert_writable(self._slot_dir)
        check_mutation_fence(self._slot_dir)
        st = os.fstat(locked_fd)
        if not stat.S_ISREG(st.st_mode):
            raise InvalidFileTypeError(f"slot lock descriptor is not a regular file: fd={locked_fd}")
        _write_slot_tag(locked_fd, tag)


__all__ = (
    "LockAcquisition",
    "LockContentionObserver",
    "LockDomain",
    "LockHierarchy",
    "LockKey",
    "LockMode",
    "LockProbeState",
    "OccupiedSlotInfo",
    "SlotLeasePool",
    "assert_lock_stack_empty",
    "ensure_lock_file",
    "observe_lock_contention",
    "probe_lock_held",
)
