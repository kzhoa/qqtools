"""Class A shared-mount qualification probe suite for ``qexp.storage``.

Executes five real end-to-end probes using production ``store``, ``locks``,
``cas_cell``, and ``os_env`` primitives under ``<shared_root>/.tmp/qual-<id>/``.
Never certifies a single-host simulation or identical-host pair as
``class_a_qualified=True``, and never imports ``blobs``, ``journal``, ``json``,
``fcntl``, or ``kernel/``.
"""

from __future__ import annotations

import errno
import math
import os
import re
import secrets
import stat
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal, Protocol

from .cas_cell import CellReadEmpty, CellReadPresent, StagingArea, VersionedCasCell, Won
from .codec import canonical_json_bytes, decode_strict_json_object
from .errors import (
    AlreadyExistsError,
    AtomicReplaceError,
    InvalidFileTypeError,
    MountQualificationError,
    RecordSizeError,
    StorageConfigurationError,
    StrictJsonError,
    SymlinkRejectedError,
)
from .locks import LockHierarchy, LockKey, ensure_lock_file, probe_lock_held
from .os_env import FilesystemLocality, classify_filesystem_mount, read_host_machine_id
from .store import (
    _DIR_OPEN_FLAGS,
    _REG_READ_FLAGS,
    _TMP_CREATE_FLAGS,
    _before_write_path,
    _lexical_normpath,
    _read_regular_fd_limited,
    _validate_entry_name,
    _write_all,
    atomic_replace_bytes,
    check_io_boundary,
    create_if_absent_bytes,
    ensure_directory,
    open_directory_nofollow,
    read_bytes_limited,
    read_json_limited,
    sha256_bytes,
)

ProbeRole = Literal["alpha", "beta"]
QualificationCheckName = Literal[
    "atomic_link_excl",
    "fsync_durability_path",
    "flock_cross_endpoint_mutex",
    "flock_handoff_visibility",
    "class_a_exclusive_isolation",
]

_VALID_ROLES: frozenset[str] = frozenset({"alpha", "beta"})
_SAFE_RUN_ID_CHARS: frozenset[str] = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")
_HOST_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_REG_READ_NOFOLLOW_FLAGS = _REG_READ_FLAGS
_DIR_OPEN_NOFOLLOW_FLAGS = _DIR_OPEN_FLAGS

_MAX_BARRIER_BYTES = 16_384
_MAX_STATE_BYTES = 4_096
_MAX_RACE_BYTES = 4_096
_MAX_VIS_CELL_BYTES = 16_384
_BARRIER_POLL_SECONDS = 0.002
_SIM_BARRIER_TIMEOUT_SECONDS = 15.0

MIN_PRODUCTION_ROUNDS: Final[int] = 32
_PRODUCTION_MUTEX_HOLD_SECONDS = 0.5
_TEST_MUTEX_HOLD_SECONDS = 0.05
_RUN_OWNER_FILENAME = "run_owner.json"

_BELOW_MIN_ROUNDS_REASON = "below_production_minimum_rounds"
_SIM_FAILURE_REASON = "single_host_simulation_cannot_certify_cross_host"
_SAME_HOST_FAILURE_REASON = "same_host_endpoints_cannot_certify_cross_host_class_a"
_VALID_ISOLATION_FINAL_STATES: frozenset[tuple[bool, bool]] = frozenset({(True, False), (False, True)})

_RUN_DIR_SUBDIRS: tuple[tuple[str, ...], ...] = (
    ("barriers",),
    ("race",),
    ("race_stage_alpha",),
    ("race_stage_beta",),
    ("dur_alpha",),
    ("dur_beta",),
    ("mutex",),
    ("visibility",),
    ("visibility", "cell"),
    ("visibility", "staging"),
    ("visibility", "staging", "qual-alpha"),
    ("visibility", "staging", "qual-alpha", "g1"),
    ("visibility", "staging", "qual-beta"),
    ("visibility", "staging", "qual-beta", "g1"),
    ("isolation",),
)


@dataclass(frozen=True, slots=True)
class QualificationCheckResult:
    """Outcome of a single Class A shared-mount qualification probe."""

    name: QualificationCheckName
    passed: bool
    rounds_completed: int
    detail: str


@dataclass(frozen=True, slots=True)
class MountQualificationReport:
    """Combined qualification report across all five Class A probes.

    At the default ``rounds=32``, ``run_two_endpoint_probe_side`` executes the
    production schedule: 64 ``atomic_link_excl`` races, 1 durability check,
    16 ``flock_cross_endpoint_mutex`` rounds (0.5 s minimum hold), 32
    ``flock_handoff_visibility`` rounds, and 32 ``class_a_exclusive_isolation``
    rounds. Smaller ``rounds`` values are shortened test runs.
    """

    probe_run_id: str
    target_root: str
    fstype: str
    locality: FilesystemLocality
    endpoint_a_host: str
    endpoint_b_host: str
    single_host_simulation: bool
    checks: tuple[QualificationCheckResult, ...]
    class_a_qualified: bool
    link_is_server_durable: bool
    failure_reasons: tuple[str, ...]


class FaultInjectedMountHooks(Protocol):
    """Fault-injection callbacks invoked at hard-link and lock-handoff boundaries.

    Implementations may also optionally define any of these boolean methods to
    trigger deterministic weak-mount failure simulations during qualification:

    - ``simulate_non_exclusive_link(round_idx: int, role: Literal["alpha", "beta"]) -> bool``
    - ``simulate_local_lock_failure(round_idx: int, role: Literal["alpha", "beta"]) -> bool``
      (checked on ``"beta"`` in ``flock_cross_endpoint_mutex``)
    - ``simulate_stale_negative_dentry(round_idx: int, role: Literal["alpha", "beta"]) -> bool``
      (checked on ``"beta"`` in ``flock_handoff_visibility``)
    - ``simulate_delayed_write_after_lock_loss(round_idx: int, role: Literal["alpha", "beta"]) -> bool``
      (checked on ``"alpha"`` in ``class_a_exclusive_isolation``)
    """

    def on_before_link(self, round_idx: int, role: Literal["alpha", "beta"]) -> None: ...

    def on_lock_handoff_inject(self, round_idx: int, role: Literal["alpha", "beta"]) -> None: ...


@dataclass(slots=True)
class _RunDir:
    """Verified ``O_NOFOLLOW`` directory descriptors for one qualification run."""

    root_fd: int
    tmp_parent_fd: int
    tmp_dev: int
    tmp_ino: int
    run_dir_fd: int
    run_name: str
    run_dev: int
    run_ino: int

    def close(self) -> None:
        for attr in ("run_dir_fd", "tmp_parent_fd", "root_fd"):
            fd = getattr(self, attr)
            if fd >= 0:
                setattr(self, attr, -1)
                try:
                    os.close(fd)
                except OSError:
                    pass


def _probe_round_schedule(rounds: int) -> tuple[int, int, int, int, int]:
    """Return ``(link, durability, mutex, visibility, isolation)`` counts for ``rounds``."""
    return (2 * rounds, 1, max(1, rounds // 2), rounds, rounds)


def _peer_role(role: ProbeRole) -> ProbeRole:
    return "beta" if role == "alpha" else "alpha"


def _validate_role(role: str) -> ProbeRole:
    if role not in _VALID_ROLES:
        raise ValueError(f"role must be 'alpha' or 'beta', got {role!r}")
    return role  # type: ignore[return-value]


def _validate_probe_run_id(probe_run_id: str) -> str:
    if (
        not isinstance(probe_run_id, str)
        or not probe_run_id
        or probe_run_id in {".", ".."}
        or len(probe_run_id) > 128
        or any(ch not in _SAFE_RUN_ID_CHARS for ch in probe_run_id)
    ):
        raise ValueError(f"invalid probe_run_id: {probe_run_id!r}")
    return probe_run_id


def _validate_rounds(rounds: int) -> int:
    if type(rounds) is not int or rounds < 1:
        raise ValueError(f"rounds must be a strict int >= 1, got {rounds!r}")
    return rounds


def _validate_timeout(timeout_seconds: float) -> float:
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)):
        raise ValueError(f"barrier_timeout_seconds must be a finite float > 0, got {timeout_seconds!r}")
    value = float(timeout_seconds)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"barrier_timeout_seconds must be a finite float > 0, got {timeout_seconds!r}")
    return value


def _validate_host_id(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise MountQualificationError(f"invalid_peer_host_id: {label} must be a non-empty string")
    if value != value.strip() or any(ch.isspace() for ch in value):
        raise MountQualificationError(f"invalid_peer_host_id: {label} contains whitespace: {value!r}")
    if _HOST_ID_RE.fullmatch(value) is None or ".." in value:
        raise MountQualificationError(f"invalid_peer_host_id: {label} has invalid identifier syntax: {value!r}")
    if value.lower() == "uninitialized":
        raise MountQualificationError(f"invalid_peer_host_id: {label} is uninitialized")
    if all(ch == "0" for ch in value):
        raise MountQualificationError(f"invalid_peer_host_id: {label} is all-zero")
    return value


_validate_single_entry_name = _validate_entry_name
_lexical_abs_str = _lexical_normpath


def _should_inject(
    fault_hooks: FaultInjectedMountHooks | None,
    method_name: str,
    round_idx: int,
    role: ProbeRole,
) -> bool:
    if fault_hooks is None:
        return False
    hook = getattr(fault_hooks, method_name, None)
    if not callable(hook):
        return False
    return bool(hook(round_idx, role))


def _write_and_fsync_tmp_at(dir_fd: int, tmp_name: str, data: bytes) -> None:
    tmp_fd = os.open(tmp_name, _TMP_CREATE_FLAGS, 0o644, dir_fd=dir_fd)
    succeeded = False
    try:
        _write_all(tmp_fd, data)
        os.fsync(tmp_fd)
        succeeded = True
    finally:
        os.close(tmp_fd)
        if not succeeded:
            try:
                os.unlink(tmp_name, dir_fd=dir_fd)
            except OSError:
                pass


def _dup_cloexec(fd: int) -> int:
    # PEP 446 guarantees os.dup creates a non-inheritable (O_CLOEXEC) descriptor.
    return os.dup(fd)


def _read_json_at(
    parent_fd: int,
    name: str,
    *,
    max_bytes: int,
    record_type: str,
) -> dict[str, Any]:
    """Open ``name`` once under ``parent_fd`` with ``O_NOFOLLOW`` and decode strict JSON."""
    try:
        fd = os.open(name, _REG_READ_NOFOLLOW_FLAGS, dir_fd=parent_fd)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise SymlinkRejectedError(f"symlink rejected for {record_type}: {name}") from exc
        raise
    try:
        raw = _read_regular_fd_limited(
            fd,
            max_bytes=max_bytes,
            record_type=record_type,
            require_private=False,
            label=name,
        )
    finally:
        os.close(fd)
    return decode_strict_json_object(raw, max_bytes=max_bytes, record_type=record_type)


def _open_dir_nofollow_at(parent_fd: int, name: str, label: Path | str) -> int:
    """Open child directory ``name`` under ``parent_fd`` without following symlinks."""
    try:
        return os.open(name, _DIR_OPEN_NOFOLLOW_FLAGS, dir_fd=parent_fd)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise SymlinkRejectedError(f"symlink rejected for directory: {label}") from exc
        if exc.errno == errno.ENOTDIR:
            # Linux may report ENOTDIR instead of ELOOP for O_DIRECTORY | O_NOFOLLOW on a symlink.
            try:
                st = os.lstat(name, dir_fd=parent_fd)
            except OSError:
                pass
            else:
                if stat.S_ISLNK(st.st_mode):
                    raise SymlinkRejectedError(f"symlink rejected for directory: {label}") from exc
            raise InvalidFileTypeError(f"expected directory: {label}") from exc
        raise


@contextmanager
def _open_subdir_nofollow(run_dir: _RunDir, rel: tuple[str, ...], dir_path: Path) -> Iterator[int]:
    """Open ``rel`` component-by-component anchored to ``run_dir.run_dir_fd`` with ``O_NOFOLLOW``."""
    check_io_boundary(dir_path)
    cur_fd = _dup_cloexec(run_dir.run_dir_fd)
    try:
        for seg in rel:
            next_fd = _open_dir_nofollow_at(cur_fd, seg, "/".join(rel))
            prev_fd = cur_fd
            cur_fd = next_fd
            os.close(prev_fd)
        st = os.fstat(cur_fd)
        if not stat.S_ISDIR(st.st_mode):
            raise InvalidFileTypeError(f"probe subdirectory is not a directory: {'/'.join(rel)}")
        yield cur_fd
    finally:
        if cur_fd >= 0:
            os.close(cur_fd)


def _write_json_new(
    path: Path,
    payload: Mapping[str, Any],
    *,
    max_bytes: int,
    record_type: str,
) -> None:
    encoded = canonical_json_bytes(payload, max_bytes=max_bytes, record_type=record_type)
    create_if_absent_bytes(path, encoded, mode=0o644)


def _replace_json(
    path: Path,
    payload: Mapping[str, Any],
    *,
    max_bytes: int,
    record_type: str,
) -> None:
    encoded = canonical_json_bytes(payload, max_bytes=max_bytes, record_type=record_type)
    atomic_replace_bytes(path, encoded, mode=0o644)


def _remove_dir_contents_nofollow(dir_fd: int) -> bool:
    """Recursively remove entries inside ``dir_fd`` without following symlinks."""
    scan_fd = _dup_cloexec(dir_fd)
    try:
        names = sorted(os.listdir(scan_fd))
    finally:
        os.close(scan_fd)

    all_removed = True
    for name in names:
        if name in {".", ".."}:
            continue
        try:
            st = os.lstat(name, dir_fd=dir_fd)
        except FileNotFoundError:
            continue
        if stat.S_ISDIR(st.st_mode):
            try:
                child_fd = os.open(name, _DIR_OPEN_NOFOLLOW_FLAGS, dir_fd=dir_fd)
            except OSError as exc:
                if exc.errno == errno.ENOENT:
                    continue
                if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
                    all_removed = False
                    continue
                raise
            try:
                child_clean = _remove_dir_contents_nofollow(child_fd)
            finally:
                os.close(child_fd)
            if not child_clean:
                all_removed = False
                continue
            try:
                os.rmdir(name, dir_fd=dir_fd)
            except FileNotFoundError:
                continue
            except OSError as exc:
                if exc.errno in {errno.ENOTEMPTY, errno.EEXIST}:
                    all_removed = False
                    continue
                raise
        else:
            # Symlinks (to files or directories) are unlinked directly, never followed.
            try:
                os.unlink(name, dir_fd=dir_fd)
            except FileNotFoundError:
                continue
    return all_removed


def _remove_tree_nofollow(
    parent_fd: int,
    entry_name: str,
    expected_dev: int,
    expected_ino: int,
    *,
    run_dir_fd: int | None = None,
) -> bool:
    """Remove ``entry_name`` under ``parent_fd`` without following symlinks.

    Returns ``False`` without modifying anything if ``entry_name`` is missing,
    is a symlink or non-directory, or no longer matches ``(expected_dev, expected_ino)``.
    """
    _validate_single_entry_name(entry_name)
    try:
        st = os.lstat(entry_name, dir_fd=parent_fd)
    except FileNotFoundError:
        return False
    expected_id = (expected_dev, expected_ino)
    if not stat.S_ISDIR(st.st_mode) or (st.st_dev, st.st_ino) != expected_id:
        return False

    if run_dir_fd is not None:
        pinned_st = os.fstat(run_dir_fd)
        if not stat.S_ISDIR(pinned_st.st_mode) or (pinned_st.st_dev, pinned_st.st_ino) != expected_id:
            return False
        all_clean = _remove_dir_contents_nofollow(run_dir_fd)
    else:
        try:
            child_fd = os.open(entry_name, _DIR_OPEN_NOFOLLOW_FLAGS, dir_fd=parent_fd)
        except OSError as exc:
            if exc.errno in {errno.ENOENT, errno.ELOOP, errno.ENOTDIR}:
                return False
            raise
        try:
            child_st = os.fstat(child_fd)
            if not stat.S_ISDIR(child_st.st_mode) or (child_st.st_dev, child_st.st_ino) != expected_id:
                return False
            all_clean = _remove_dir_contents_nofollow(child_fd)
        finally:
            os.close(child_fd)

    if not all_clean:
        return False
    try:
        after_st = os.lstat(entry_name, dir_fd=parent_fd)
    except FileNotFoundError:
        return False
    if not stat.S_ISDIR(after_st.st_mode) or (after_st.st_dev, after_st.st_ino) != expected_id:
        return False
    try:
        os.rmdir(entry_name, dir_fd=parent_fd)
    except FileNotFoundError:
        return False
    except OSError as exc:
        if exc.errno in {errno.ENOTEMPTY, errno.EEXIST}:
            return False
        raise
    return True


def _cleanup_run_dir(run_dir: _RunDir) -> None:
    """Remove ``qual-<run_id>`` via ``O_NOFOLLOW`` and remove ``.tmp`` only if empty."""
    _remove_tree_nofollow(
        run_dir.tmp_parent_fd,
        run_dir.run_name,
        run_dir.run_dev,
        run_dir.run_ino,
        run_dir_fd=run_dir.run_dir_fd,
    )
    try:
        tmp_st = os.lstat(".tmp", dir_fd=run_dir.root_fd)
    except FileNotFoundError:
        return
    if stat.S_ISDIR(tmp_st.st_mode) and (tmp_st.st_dev, tmp_st.st_ino) == (run_dir.tmp_dev, run_dir.tmp_ino):
        try:
            os.rmdir(".tmp", dir_fd=run_dir.root_fd)
        except OSError:
            pass


def _precreate_subdirs(run_dir: _RunDir) -> None:
    """Create every probe subdirectory anchored to ``run_dir.run_dir_fd``."""
    open_fds: dict[tuple[str, ...], int] = {(): run_dir.run_dir_fd}
    try:
        for rel in _RUN_DIR_SUBDIRS:
            parent_fd = open_fds[rel[:-1]]
            leaf = rel[-1]
            os.mkdir(leaf, 0o755, dir_fd=parent_fd)
            os.fsync(parent_fd)
            child_fd = _open_dir_nofollow_at(parent_fd, leaf, "/".join(rel))
            open_fds[rel] = child_fd
            child_st = os.fstat(child_fd)
            if not stat.S_ISDIR(child_st.st_mode):
                raise InvalidFileTypeError(f"expected directory for probe subdir: {'/'.join(rel)}")
            if child_st.st_dev != run_dir.run_dev:
                raise MountQualificationError(f"probe subdirectory crossed filesystem boundary: {'/'.join(rel)}")
    finally:
        for rel, fd in open_fds.items():
            if rel != ():
                try:
                    os.close(fd)
                except OSError:
                    pass


def _create_exclusive_run_dir(root: Path, run_name: str, probe_run_id: str) -> _RunDir:
    """Exclusively create ``<root>/.tmp/<run_name>``, pre-create subdirs, and write ``run_owner.json``.

    Fails closed with ``MountQualificationError`` if ``run_name`` already exists
    without modifying or deleting anything inside the pre-existing directory.
    """
    _validate_single_entry_name(run_name)
    _validate_probe_run_id(probe_run_id)
    tmp_root = root / ".tmp"
    qual_dir = tmp_root / run_name
    ensure_directory(tmp_root, mode=0o755, private=False, sync_parent=True)

    root_fd = -1
    tmp_parent_fd = -1
    run_dir_fd = -1
    run_dir: _RunDir | None = None
    keep = False
    try:
        with open_directory_nofollow(root) as raw_root_fd:
            root_fd = _dup_cloexec(raw_root_fd)
        tmp_parent_fd = _open_dir_nofollow_at(root_fd, ".tmp", tmp_root)
        tmp_st = os.fstat(tmp_parent_fd)
        if not stat.S_ISDIR(tmp_st.st_mode):
            raise InvalidFileTypeError(f"expected directory: {tmp_root}")
        try:
            os.mkdir(run_name, 0o755, dir_fd=tmp_parent_fd)
        except FileExistsError as exc:
            raise MountQualificationError(f"probe run directory already exists: {run_name}") from exc
        os.fsync(tmp_parent_fd)

        run_dir_fd = _open_dir_nofollow_at(tmp_parent_fd, run_name, qual_dir)
        run_st = os.fstat(run_dir_fd)
        if not stat.S_ISDIR(run_st.st_mode):
            raise InvalidFileTypeError(f"expected directory: {qual_dir}")

        run_dir = _RunDir(
            root_fd=root_fd,
            tmp_parent_fd=tmp_parent_fd,
            tmp_dev=tmp_st.st_dev,
            tmp_ino=tmp_st.st_ino,
            run_dir_fd=run_dir_fd,
            run_name=run_name,
            run_dev=run_st.st_dev,
            run_ino=run_st.st_ino,
        )
        _precreate_subdirs(run_dir)
        try:
            _write_json_new(
                qual_dir / _RUN_OWNER_FILENAME,
                {"owner": "alpha", "probe_run_id": probe_run_id},
                max_bytes=_MAX_BARRIER_BYTES,
                record_type=_RUN_OWNER_FILENAME,
            )
        except AlreadyExistsError as exc:
            raise MountQualificationError(f"probe run ownership marker already exists: {_RUN_OWNER_FILENAME}") from exc
        keep = True
        return run_dir
    finally:
        if not keep:
            if run_dir is not None:
                try:
                    _cleanup_run_dir(run_dir)
                except OSError:
                    pass
                run_dir.close()
            else:
                for fd in (run_dir_fd, tmp_parent_fd, root_fd):
                    if fd >= 0:
                        try:
                            os.close(fd)
                        except OSError:
                            pass


def _wait_and_open_run_dir(
    root: Path,
    run_name: str,
    probe_run_id: str,
    *,
    timeout_seconds: float,
) -> _RunDir:
    """Wait (without creating or writing) for Alpha's run dir and validate ``run_owner.json``."""
    _validate_single_entry_name(run_name)
    deadline = time.monotonic() + timeout_seconds
    root_fd = -1
    tmp_parent_fd = -1
    run_dir_fd = -1
    keep = False
    try:
        with open_directory_nofollow(root) as raw_root_fd:
            root_fd = _dup_cloexec(raw_root_fd)
        while True:
            try:
                tmp_parent_fd = _open_dir_nofollow_at(root_fd, ".tmp", root / ".tmp")
                tmp_st = os.fstat(tmp_parent_fd)
                if not stat.S_ISDIR(tmp_st.st_mode):
                    raise MountQualificationError(f"expected directory for .tmp under {root}")
                run_dir_fd = _open_dir_nofollow_at(tmp_parent_fd, run_name, root / ".tmp" / run_name)
                run_st = os.fstat(run_dir_fd)
                if not stat.S_ISDIR(run_st.st_mode):
                    raise MountQualificationError(f"expected directory for {run_name}")
                owner_payload = _read_json_at(
                    run_dir_fd,
                    _RUN_OWNER_FILENAME,
                    max_bytes=_MAX_BARRIER_BYTES,
                    record_type="mount_qual_owner",
                )
                break
            except FileNotFoundError:
                if run_dir_fd >= 0:
                    fd_to_close = run_dir_fd
                    run_dir_fd = -1
                    os.close(fd_to_close)
                if tmp_parent_fd >= 0:
                    fd_to_close = tmp_parent_fd
                    tmp_parent_fd = -1
                    os.close(fd_to_close)
                if time.monotonic() >= deadline:
                    raise MountQualificationError(f"timed out waiting for owned probe run directory {run_name}")
                time.sleep(_BARRIER_POLL_SECONDS)
            except SymlinkRejectedError as exc:
                raise MountQualificationError(f"symlink rejected waiting for probe run directory {run_name}") from exc
            except (InvalidFileTypeError, RecordSizeError, StrictJsonError, ValueError) as exc:
                raise MountQualificationError(f"corrupt probe run owner marker for {run_name}: {exc}") from exc
            except OSError as exc:
                raise MountQualificationError(f"failed reading probe run owner marker for {run_name}: {exc}") from exc

        if owner_payload.get("probe_run_id") != probe_run_id or owner_payload.get("owner") != "alpha":
            raise MountQualificationError(f"probe run directory ownership mismatch for {run_name}: {owner_payload!r}")

        run_dir = _RunDir(
            root_fd=root_fd,
            tmp_parent_fd=tmp_parent_fd,
            tmp_dev=tmp_st.st_dev,
            tmp_ino=tmp_st.st_ino,
            run_dir_fd=run_dir_fd,
            run_name=run_name,
            run_dev=run_st.st_dev,
            run_ino=run_st.st_ino,
        )
        for rel in _RUN_DIR_SUBDIRS:
            try:
                with _open_subdir_nofollow(run_dir, rel, root / ".tmp" / run_name / Path(*rel)):
                    pass
            except (InvalidFileTypeError, SymlinkRejectedError, OSError) as exc:
                raise MountQualificationError(
                    f"probe subdirectory unavailable or symlinked ({'/'.join(rel)}): {exc}"
                ) from exc
        keep = True
        return run_dir
    finally:
        if not keep:
            for fd in (run_dir_fd, tmp_parent_fd, root_fd):
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass


def _write_barrier_json(
    barriers_dir: Path,
    name: str,
    payload: Mapping[str, Any],
    *,
    max_bytes: int = _MAX_BARRIER_BYTES,
) -> None:
    try:
        _write_json_new(barriers_dir / name, payload, max_bytes=max_bytes, record_type=name)
    except AlreadyExistsError as exc:
        raise MountQualificationError(f"barrier already exists (duplicate probe side or stale dir): {name}") from exc
    except (InvalidFileTypeError, SymlinkRejectedError, AtomicReplaceError, OSError) as exc:
        raise MountQualificationError(f"failed writing barrier {name}: {exc}") from exc


def _publish_final_ack(
    run_dir: _RunDir,
    barriers_dir: Path,
    name: str,
    payload: Mapping[str, Any],
    *,
    max_bytes: int = _MAX_BARRIER_BYTES,
    allow_peer_cleanup: bool = False,
) -> None:
    """Publish a final ACK barrier without any post-link ``lstat`` lookup.

    When ``allow_peer_cleanup=True`` (used solely for ``ack.beta``), Alpha may
    observe ``ack.beta`` immediately after ``os.link`` and remove the run
    directory before Beta's temp-file unlink or directory fsync completes, so
    post-link ``ENOENT`` / ``ESTALE`` are treated as benign completion. For
    ``ack.alpha`` (``allow_peer_cleanup=False``), those errors propagate.
    """
    target = barriers_dir / name
    _before_write_path(target)
    encoded = canonical_json_bytes(payload, max_bytes=max_bytes, record_type=name)
    tmp_name = f".{name}.{secrets.token_hex(12)}.tmp"
    linked = False
    tmp_created = False
    try:
        with _open_subdir_nofollow(run_dir, ("barriers",), barriers_dir) as barriers_fd:
            _write_and_fsync_tmp_at(barriers_fd, tmp_name, encoded)
            tmp_created = True
            try:
                os.link(
                    tmp_name,
                    name,
                    src_dir_fd=barriers_fd,
                    dst_dir_fd=barriers_fd,
                    follow_symlinks=False,
                )
                linked = True
            except FileExistsError as exc:
                raise MountQualificationError(
                    f"barrier already exists (duplicate probe side or stale dir): {name}"
                ) from exc
            finally:
                if tmp_created:
                    try:
                        os.unlink(tmp_name, dir_fd=barriers_fd)
                    except OSError as exc:
                        if linked and allow_peer_cleanup and exc.errno in {errno.ENOENT, errno.ESTALE}:
                            pass
                        else:
                            raise
            try:
                os.fsync(barriers_fd)
            except OSError as exc:
                if not (allow_peer_cleanup and exc.errno in {errno.ENOENT, errno.ESTALE}):
                    raise
    except MountQualificationError:
        raise
    except (InvalidFileTypeError, SymlinkRejectedError, OSError) as exc:
        raise MountQualificationError(f"failed writing barrier {name}: {exc}") from exc


def _wait_barrier_json(
    barriers_dir: Path,
    name: str,
    *,
    timeout_seconds: float,
    max_bytes: int = _MAX_BARRIER_BYTES,
) -> dict[str, Any]:
    target = barriers_dir / name
    deadline = time.monotonic() + timeout_seconds
    while True:
        try:
            return read_json_limited(target, max_bytes=max_bytes, record_type="mount_qual_barrier")
        except FileNotFoundError:
            if time.monotonic() >= deadline:
                raise MountQualificationError(f"timed out waiting for peer barrier {name}")
            time.sleep(_BARRIER_POLL_SECONDS)
        except (InvalidFileTypeError, SymlinkRejectedError, RecordSizeError, StrictJsonError, ValueError) as exc:
            raise MountQualificationError(f"corrupt barrier {name}: {exc}") from exc
        except OSError as exc:
            raise MountQualificationError(f"failed reading barrier {name}: {exc}") from exc


def _serialize_check(result: QualificationCheckResult) -> dict[str, Any]:
    return {
        "name": result.name,
        "passed": result.passed,
        "rounds_completed": result.rounds_completed,
        "detail": result.detail,
    }


def _parse_check(raw: dict[str, Any], expected_name: QualificationCheckName) -> QualificationCheckResult:
    name = raw.get("name")
    passed = raw.get("passed")
    rounds_completed = raw.get("rounds_completed")
    detail = raw.get("detail")
    if (
        name != expected_name
        or type(passed) is not bool
        or type(rounds_completed) is not int
        or rounds_completed < 0
        or not isinstance(detail, str)
    ):
        raise MountQualificationError(f"invalid peer check payload for {expected_name}: {raw!r}")
    return QualificationCheckResult(
        name=expected_name,
        passed=passed,
        rounds_completed=rounds_completed,
        detail=detail,
    )


def _combine_check(
    local: QualificationCheckResult,
    peer: QualificationCheckResult,
) -> QualificationCheckResult:
    if local.passed and peer.passed:
        return QualificationCheckResult(
            name=local.name,
            passed=True,
            rounds_completed=min(local.rounds_completed, peer.rounds_completed),
            detail=local.detail,
        )
    parts: list[str] = []
    if not local.passed:
        parts.append(local.detail)
    if not peer.passed and peer.detail not in parts:
        parts.append(peer.detail)
    return QualificationCheckResult(
        name=local.name,
        passed=False,
        rounds_completed=min(local.rounds_completed, peer.rounds_completed),
        detail="; ".join(parts) if parts else f"{local.name} failed",
    )


def _sync_alpha_init(
    *,
    role: ProbeRole,
    barriers_dir: Path,
    barrier_name: str,
    label: str,
    init_fn: Callable[[], None],
    init_errors: tuple[type[BaseException], ...],
    timeout_seconds: float,
    failures: list[str],
) -> bool:
    init_ok = True
    if role == "alpha":
        init_error = ""
        try:
            init_fn()
        except init_errors as exc:
            init_ok = False
            init_error = str(exc)
            failures.append(init_error)
        _write_barrier_json(barriers_dir, barrier_name, {"ok": init_ok, "error": init_error})
    else:
        init_msg = _wait_barrier_json(barriers_dir, barrier_name, timeout_seconds=timeout_seconds)
        if not init_msg.get("ok"):
            init_ok = False
            failures.append(str(init_msg.get("error") or f"alpha {label} init failed"))
    return init_ok


def _exchange_check_result(
    barriers_dir: Path,
    role: ProbeRole,
    local: QualificationCheckResult,
    *,
    timeout_seconds: float,
) -> QualificationCheckResult:
    peer = _peer_role(role)
    _write_barrier_json(barriers_dir, f"chk_{local.name}.{role}", _serialize_check(local))
    peer_raw = _wait_barrier_json(barriers_dir, f"chk_{local.name}.{peer}", timeout_seconds=timeout_seconds)
    return _combine_check(local, _parse_check(peer_raw, local.name))


def _run_check_atomic_link_excl(
    *,
    role: ProbeRole,
    qual_dir: Path,
    barriers_dir: Path,
    rounds: int,
    timeout_seconds: float,
    fault_hooks: FaultInjectedMountHooks | None,
    run_dir: _RunDir,
) -> QualificationCheckResult:
    peer = _peer_role(role)
    race_dir = qual_dir / "race"
    stage_dir = qual_dir / f"race_stage_{role}"
    if role == "alpha":
        _write_barrier_json(barriers_dir, "link_init.alpha", {"ok": True})
    else:
        _wait_barrier_json(barriers_dir, "link_init.alpha", timeout_seconds=timeout_seconds)

    failures: list[str] = []
    completed = 0
    for round_idx in range(rounds):
        target_name = f"r{round_idx:06d}.bin"
        tmp_name = f"r{round_idx:06d}.{role}.{secrets.token_hex(6)}.tmp"
        payload_bytes = f"qual-link|round={round_idx}|role={role}|nonce={secrets.token_hex(8)}\n".encode("ascii")
        expected_digest = sha256_bytes(payload_bytes)
        target_path = race_dir / target_name

        ready_published = False
        peer_ready_aborted = False
        peer_ready_error = ""
        stage_cleanup_error = ""
        try:
            with (
                _open_subdir_nofollow(run_dir, (f"race_stage_{role}",), stage_dir) as stage_fd,
                _open_subdir_nofollow(run_dir, ("race",), race_dir) as race_fd,
            ):
                _write_and_fsync_tmp_at(stage_fd, tmp_name, payload_bytes)
                won = False
                link_errno = 0
                try:
                    _write_barrier_json(barriers_dir, f"link_r{round_idx}_ready.{role}", {"ok": True})
                    ready_published = True
                    peer_ready = _wait_barrier_json(
                        barriers_dir,
                        f"link_r{round_idx}_ready.{peer}",
                        timeout_seconds=timeout_seconds,
                    )
                    if peer_ready.get("aborted") or peer_ready.get("ok") is False:
                        peer_ready_aborted = True
                        peer_ready_error = str(peer_ready.get("detail") or f"peer {peer} aborted before link")
                    else:
                        if fault_hooks is not None:
                            fault_hooks.on_before_link(round_idx, role)
                        try:
                            os.link(
                                tmp_name,
                                target_name,
                                src_dir_fd=stage_fd,
                                dst_dir_fd=race_fd,
                                follow_symlinks=False,
                            )
                            won = True
                        except OSError as exc:
                            if exc.errno == errno.EXDEV:
                                raise StorageConfigurationError(
                                    f"cross-device link rejected from {stage_dir} to {target_path}"
                                ) from exc
                            if exc.errno == errno.EEXIST:
                                if _should_inject(fault_hooks, "simulate_non_exclusive_link", round_idx, role):
                                    atomic_replace_bytes(target_path, payload_bytes, mode=0o644)
                                    won = True
                                else:
                                    link_errno = errno.EEXIST
                            else:
                                link_errno = exc.errno if exc.errno is not None else -1
                        if won:
                            os.fsync(race_fd)
                finally:
                    try:
                        os.unlink(tmp_name, dir_fd=stage_fd)
                    except FileNotFoundError:
                        pass
                    except OSError as unlink_exc:
                        if peer_ready_aborted:
                            stage_cleanup_error = str(unlink_exc)
                        else:
                            raise
        except (SymlinkRejectedError, InvalidFileTypeError, AtomicReplaceError, OSError) as exc:
            if peer_ready_aborted:
                failures.append(f"round {round_idx}: {peer_ready_error}")
                failures.append(f"round {round_idx}: {exc}")
                completed += 1
                break
            failures.append(f"round {round_idx}: {exc}")
            if not ready_published:
                _write_barrier_json(
                    barriers_dir,
                    f"link_r{round_idx}_ready.{role}",
                    {"ok": False, "aborted": True, "detail": str(exc)},
                )
                _wait_barrier_json(barriers_dir, f"link_r{round_idx}_ready.{peer}", timeout_seconds=timeout_seconds)
            else:
                _write_barrier_json(
                    barriers_dir,
                    f"link_r{round_idx}_done.{role}",
                    {"won": False, "errno": -1, "expected_digest": expected_digest, "error": str(exc), "aborted": True},
                )
                _wait_barrier_json(barriers_dir, f"link_r{round_idx}_done.{peer}", timeout_seconds=timeout_seconds)
                _write_barrier_json(
                    barriers_dir,
                    f"link_r{round_idx}_read.{role}",
                    {"digest": None, "error": str(exc)},
                )
                _wait_barrier_json(barriers_dir, f"link_r{round_idx}_read.{peer}", timeout_seconds=timeout_seconds)
            completed += 1
            break

        if peer_ready_aborted:
            failures.append(f"round {round_idx}: {peer_ready_error}")
            if stage_cleanup_error:
                failures.append(f"round {round_idx}: staging cleanup failed after peer abort: {stage_cleanup_error}")
            completed += 1
            break

        _write_barrier_json(
            barriers_dir,
            f"link_r{round_idx}_done.{role}",
            {"won": won, "errno": link_errno, "expected_digest": expected_digest, "aborted": False},
        )
        peer_done = _wait_barrier_json(barriers_dir, f"link_r{round_idx}_done.{peer}", timeout_seconds=timeout_seconds)

        observed_digest: str | None = None
        read_error: str | None = None
        try:
            observed_digest = sha256_bytes(
                read_bytes_limited(target_path, max_bytes=_MAX_RACE_BYTES, record_type="mount_qual_race")
            )
        except (FileNotFoundError, InvalidFileTypeError, SymlinkRejectedError, RecordSizeError, OSError) as exc:
            read_error = str(exc)

        _write_barrier_json(
            barriers_dir,
            f"link_r{round_idx}_read.{role}",
            {"digest": observed_digest, "error": read_error},
        )
        peer_read = _wait_barrier_json(barriers_dir, f"link_r{round_idx}_read.{peer}", timeout_seconds=timeout_seconds)

        winners = int(won) + int(bool(peer_done.get("won")))
        if peer_done.get("error"):
            failures.append(f"round {round_idx}: {peer_done['error']}")
        elif winners != 1:
            failures.append(f"round {round_idx}: expected exactly 1 winner, got {winners}")
        elif not won and link_errno != errno.EEXIST:
            failures.append(f"round {round_idx}: loser received errno {link_errno}, expected EEXIST")
        if read_error is not None:
            failures.append(f"round {round_idx}: winner file unreadable: {read_error}")
        elif observed_digest != peer_read.get("digest"):
            failures.append(f"round {round_idx}: digest mismatch across endpoints")
        else:
            winner_expected = expected_digest if won else peer_done.get("expected_digest")
            if observed_digest != winner_expected:
                failures.append(f"round {round_idx}: observed digest differs from winner payload")

        completed += 1
        if peer_done.get("aborted"):
            break

    local = QualificationCheckResult(
        name="atomic_link_excl",
        passed=not failures,
        rounds_completed=completed,
        detail=f"passed {completed}/{rounds} exclusive hard-link rounds" if not failures else failures[0],
    )
    return _exchange_check_result(barriers_dir, role, local, timeout_seconds=timeout_seconds)


def _run_check_fsync_durability_path(
    *,
    role: ProbeRole,
    qual_dir: Path,
    barriers_dir: Path,
    timeout_seconds: float,
    run_dir: _RunDir,
) -> QualificationCheckResult:
    dur_rel = (f"dur_{role}",)
    dur_dir = qual_dir / f"dur_{role}"
    symlink_path = dur_dir / "symlink.bin"
    lock_path = dur_dir / "rw.lock"

    failures: list[str] = []
    try:
        with _open_subdir_nofollow(run_dir, dur_rel, dur_dir) as dur_fd:
            # 1. Verify O_NOFOLLOW rejects symlinks.
            create_if_absent_bytes(dur_dir / "target.bin", b"durability-target\n", mode=0o644)
            os.symlink("target.bin", "symlink.bin", dir_fd=dur_fd)
            os.fsync(dur_fd)
            try:
                read_bytes_limited(symlink_path, max_bytes=1024, record_type="mount_qual_dur")
            except SymlinkRejectedError:
                pass
            except OSError as exc:
                failures.append(f"symlink probe raised unexpected OSError: {exc}")
            else:
                failures.append("O_NOFOLLOW failed to reject symlink")
            finally:
                try:
                    os.unlink("symlink.bin", dir_fd=dur_fd)
                except FileNotFoundError:
                    pass

            # 2. Verify fsync(file_fd) + os.link (no EXDEV) + fsync(dir_fd).
            tmp_name = f"stage.{secrets.token_hex(6)}.tmp"
            _write_and_fsync_tmp_at(dur_fd, tmp_name, b"durability-linked\n")
            try:
                os.link(
                    tmp_name,
                    "linked.bin",
                    src_dir_fd=dur_fd,
                    dst_dir_fd=dur_fd,
                    follow_symlinks=False,
                )
            except OSError as exc:
                if exc.errno == errno.EXDEV:
                    raise StorageConfigurationError(f"cross-device link inside {dur_dir}") from exc
                failures.append(f"hard-link durability step failed: {exc}")
            finally:
                try:
                    os.unlink(tmp_name, dir_fd=dur_fd)
                except FileNotFoundError:
                    pass
            os.fsync(dur_fd)

        # 3. Verify LockHierarchy O_RDWR LOCK_EX and O_RDONLY LOCK_SH succeed on pre-created lock.
        locks = LockHierarchy()
        lock_key = LockKey("shared", 10, lock_path)
        ensure_lock_file(lock_path, mode=0o600)
        with _open_subdir_nofollow(run_dir, dur_rel, dur_dir):
            with locks.exclusive(lock_key, blocking=True, create=False) as ex_acq:
                if not ex_acq.acquired:
                    failures.append(f"O_RDWR LOCK_EX failed: {ex_acq.reason}")
            with locks.shared(lock_key, blocking=True, create=False) as sh_acq:
                if not sh_acq.acquired:
                    failures.append(f"O_RDONLY LOCK_SH failed: {sh_acq.reason}")
            if probe_lock_held(lock_path) != "free":
                failures.append("probe_lock_held did not observe 'free' after unlock")
    except (AlreadyExistsError, InvalidFileTypeError, SymlinkRejectedError, OSError) as exc:
        failures.append(f"durability check failed: {exc}")

    local = QualificationCheckResult(
        name="fsync_durability_path",
        passed=not failures,
        rounds_completed=1,
        detail="O_NOFOLLOW, file/dir fsync, link, and RW/RO flock paths verified" if not failures else failures[0],
    )
    return _exchange_check_result(barriers_dir, role, local, timeout_seconds=timeout_seconds)


def _run_check_flock_mutex(
    *,
    role: ProbeRole,
    run_id: str,
    qual_dir: Path,
    barriers_dir: Path,
    rounds: int,
    hold_seconds: float,
    same_host: bool,
    timeout_seconds: float,
    fault_hooks: FaultInjectedMountHooks | None,
    run_dir: _RunDir,
) -> QualificationCheckResult:
    mutex_rel = ("mutex",)
    mutex_dir = qual_dir / "mutex"
    shared_lock_path = mutex_dir / "qual.lock"
    local_beta_lock_path = mutex_dir / "qual.local-beta.lock"
    state_path = mutex_dir / "state.json"
    locks = LockHierarchy()
    shared_key = LockKey("shared", 10, shared_lock_path)

    failures: list[str] = []

    def _init_mutex() -> None:
        ensure_lock_file(shared_lock_path, mode=0o600)
        _write_json_new(
            state_path,
            {"run_id": run_id, "holder": "none", "round": -1},
            max_bytes=_MAX_STATE_BYTES,
            record_type="state.json",
        )

    init_ok = _sync_alpha_init(
        role=role,
        barriers_dir=barriers_dir,
        barrier_name="mutex_init.alpha",
        label="mutex",
        init_fn=_init_mutex,
        init_errors=(AlreadyExistsError, InvalidFileTypeError, SymlinkRejectedError, OSError),
        timeout_seconds=timeout_seconds,
        failures=failures,
    )

    if not init_ok:
        local = QualificationCheckResult(
            name="flock_cross_endpoint_mutex",
            passed=False,
            rounds_completed=0,
            detail=failures[0] if failures else "mutex init failed",
        )
        return _exchange_check_result(barriers_dir, role, local, timeout_seconds=timeout_seconds)

    completed = 0
    for round_idx in range(rounds):
        if role == "alpha":
            alpha_release_ns: int | None = None
            held_announced = False
            blocking_received = False
            try:
                with _open_subdir_nofollow(run_dir, mutex_rel, mutex_dir):
                    with locks.exclusive(shared_key, blocking=True, create=False) as acq:
                        if not acq.acquired:
                            failures.append(f"round {round_idx}: alpha failed to acquire LOCK_EX: {acq.reason}")
                            _write_barrier_json(barriers_dir, f"mutex_r{round_idx}_held.alpha", {"ok": False})
                            held_announced = True
                            _wait_barrier_json(
                                barriers_dir,
                                f"mutex_r{round_idx}_blocking.beta",
                                timeout_seconds=timeout_seconds,
                            )
                            blocking_received = True
                        else:
                            _replace_json(
                                state_path,
                                {"run_id": run_id, "holder": "alpha", "round": round_idx},
                                max_bytes=_MAX_STATE_BYTES,
                                record_type="state.json",
                            )
                            _write_barrier_json(barriers_dir, f"mutex_r{round_idx}_held.alpha", {"ok": True})
                            held_announced = True
                            probed = _wait_barrier_json(
                                barriers_dir,
                                f"mutex_r{round_idx}_blocking.beta",
                                timeout_seconds=timeout_seconds,
                            )
                            blocking_received = True
                            if probed.get("beta_acquired"):
                                failures.append(
                                    f"round {round_idx}: flock mutual exclusion violated "
                                    "(beta acquired while alpha held lock)"
                                )
                            # Hold the exclusive lock while beta enters its blocking LOCK_EX wait.
                            hold_until = time.monotonic() + hold_seconds
                            while True:
                                remaining = hold_until - time.monotonic()
                                if remaining <= 0.0:
                                    break
                                time.sleep(remaining)
                            if fault_hooks is not None:
                                fault_hooks.on_lock_handoff_inject(round_idx, "alpha")
                            state_now = read_json_limited(
                                state_path,
                                max_bytes=_MAX_STATE_BYTES,
                                record_type="mount_qual_mutex",
                            )
                            if (
                                state_now.get("run_id") != run_id
                                or state_now.get("holder") != "alpha"
                                or state_now.get("round") != round_idx
                            ):
                                failures.append(f"round {round_idx}: critical section clobbered: {state_now!r}")
                            alpha_release_ns = time.monotonic_ns()
                            _replace_json(
                                state_path,
                                {
                                    "run_id": run_id,
                                    "holder": "none",
                                    "round": round_idx,
                                    "alpha_release_ns": alpha_release_ns,
                                },
                                max_bytes=_MAX_STATE_BYTES,
                                record_type="state.json",
                            )
            except (
                AtomicReplaceError,
                InvalidFileTypeError,
                SymlinkRejectedError,
                RecordSizeError,
                StrictJsonError,
                ValueError,
                OSError,
            ) as exc:
                failures.append(f"round {round_idx}: {exc}")
                if not held_announced:
                    _write_barrier_json(
                        barriers_dir,
                        f"mutex_r{round_idx}_held.alpha",
                        {"ok": False, "error": str(exc)},
                    )
                    _wait_barrier_json(
                        barriers_dir,
                        f"mutex_r{round_idx}_blocking.beta",
                        timeout_seconds=timeout_seconds,
                    )
                elif not blocking_received:
                    _wait_barrier_json(
                        barriers_dir,
                        f"mutex_r{round_idx}_blocking.beta",
                        timeout_seconds=timeout_seconds,
                    )
                handoff = _wait_barrier_json(
                    barriers_dir,
                    f"mutex_r{round_idx}_handoff.beta",
                    timeout_seconds=timeout_seconds,
                )
                completed += 1
                if not held_announced or handoff.get("aborted") or round_idx + 1 >= rounds:
                    break
                continue

            handoff = _wait_barrier_json(
                barriers_dir,
                f"mutex_r{round_idx}_handoff.beta",
                timeout_seconds=timeout_seconds,
            )
            if not handoff.get("ok"):
                failures.append(f"round {round_idx}: handoff failed: {handoff.get('detail')}")
            elif (
                same_host
                and alpha_release_ns is not None
                and type(handoff.get("beta_acquire_ns")) is int
                and alpha_release_ns > handoff["beta_acquire_ns"]
            ):
                failures.append(
                    f"round {round_idx}: overlapping handoff timestamps "
                    f"(alpha_release_ns={alpha_release_ns} > beta_acquire_ns={handoff['beta_acquire_ns']})"
                )
            if handoff.get("aborted"):
                completed += 1
                break
        else:
            held = _wait_barrier_json(barriers_dir, f"mutex_r{round_idx}_held.alpha", timeout_seconds=timeout_seconds)
            if fault_hooks is not None:
                fault_hooks.on_lock_handoff_inject(round_idx, "beta")

            if held.get("error"):
                failures.append(f"round {round_idx}: {held['error']}")
                _write_barrier_json(
                    barriers_dir,
                    f"mutex_r{round_idx}_blocking.beta",
                    {"beta_acquired": False, "beta_reason": "aborted"},
                )
                _write_barrier_json(
                    barriers_dir,
                    f"mutex_r{round_idx}_handoff.beta",
                    {"ok": False, "detail": str(held["error"]), "beta_acquire_ns": None, "aborted": True},
                )
                completed += 1
                break

            blocking_announced = False
            try:
                if _should_inject(fault_hooks, "simulate_local_lock_failure", round_idx, "beta"):
                    ensure_lock_file(local_beta_lock_path, mode=0o600)
                    probe_key = LockKey("shared", 10, local_beta_lock_path)
                else:
                    probe_key = shared_key

                beta_acquired = False
                beta_reason = "skipped"
                if held.get("ok"):
                    with _open_subdir_nofollow(run_dir, mutex_rel, mutex_dir):
                        with locks.exclusive(probe_key, blocking=False, create=False) as probe_acq:
                            beta_acquired = probe_acq.acquired
                            beta_reason = probe_acq.reason
                    if beta_acquired:
                        failures.append(
                            f"round {round_idx}: flock mutual exclusion violated (beta acquired LOCK_EX|LOCK_NB)"
                        )
                    elif beta_reason != "contended":
                        failures.append(f"round {round_idx}: unexpected non-blocking probe reason {beta_reason!r}")

                # Signal alpha, then enter blocking LOCK_EX immediately while alpha still holds qual.lock.
                _write_barrier_json(
                    barriers_dir,
                    f"mutex_r{round_idx}_blocking.beta",
                    {"beta_acquired": beta_acquired, "beta_reason": beta_reason},
                )
                blocking_announced = True

                handoff_ok = True
                handoff_detail = ""
                beta_acquire_ns: int | None = None
                with _open_subdir_nofollow(run_dir, mutex_rel, mutex_dir):
                    with locks.exclusive(probe_key, blocking=True, create=False) as handoff_acq:
                        beta_acquire_ns = time.monotonic_ns()
                        if not handoff_acq.acquired:
                            handoff_ok = False
                            handoff_detail = f"blocking handoff failed: {handoff_acq.reason}"
                        else:
                            state_after = read_json_limited(
                                state_path,
                                max_bytes=_MAX_STATE_BYTES,
                                record_type="mount_qual_mutex",
                            )
                            release_ns = state_after.get("alpha_release_ns")
                            if (
                                state_after.get("run_id") != run_id
                                or state_after.get("holder") != "none"
                                or state_after.get("round") != round_idx
                            ):
                                handoff_ok = False
                                handoff_detail = f"handoff observed unexpected critical-section state: {state_after!r}"
                            elif same_host and type(release_ns) is int and release_ns > beta_acquire_ns:
                                handoff_ok = False
                                handoff_detail = (
                                    f"overlapping handoff timestamps "
                                    f"(alpha_release_ns={release_ns} > beta_acquire_ns={beta_acquire_ns})"
                                )
                            _replace_json(
                                state_path,
                                {
                                    "run_id": run_id,
                                    "holder": "beta",
                                    "round": round_idx,
                                    "beta_acquire_ns": beta_acquire_ns,
                                },
                                max_bytes=_MAX_STATE_BYTES,
                                record_type="state.json",
                            )
            except (
                AtomicReplaceError,
                InvalidFileTypeError,
                SymlinkRejectedError,
                RecordSizeError,
                StrictJsonError,
                ValueError,
                OSError,
            ) as exc:
                failures.append(f"round {round_idx}: {exc}")
                if not blocking_announced:
                    try:
                        _write_barrier_json(
                            barriers_dir,
                            f"mutex_r{round_idx}_blocking.beta",
                            {"beta_acquired": False, "beta_reason": "aborted"},
                        )
                    except MountQualificationError:
                        pass
                _write_barrier_json(
                    barriers_dir,
                    f"mutex_r{round_idx}_handoff.beta",
                    {"ok": False, "detail": str(exc), "beta_acquire_ns": None, "aborted": True},
                )
                completed += 1
                break

            if not handoff_ok:
                failures.append(f"round {round_idx}: {handoff_detail}")
            _write_barrier_json(
                barriers_dir,
                f"mutex_r{round_idx}_handoff.beta",
                {"ok": handoff_ok, "detail": handoff_detail, "beta_acquire_ns": beta_acquire_ns, "aborted": False},
            )
        completed += 1

    local = QualificationCheckResult(
        name="flock_cross_endpoint_mutex",
        passed=not failures,
        rounds_completed=completed,
        detail=f"passed {completed}/{rounds} cross-endpoint flock mutex rounds" if not failures else failures[0],
    )
    return _exchange_check_result(barriers_dir, role, local, timeout_seconds=timeout_seconds)


def _prime_negative_dentry(run_dir: _RunDir, vis_cell_rel: tuple[str, ...], cell: VersionedCasCell, rev: int) -> bool:
    with _open_subdir_nofollow(run_dir, vis_cell_rel, cell.cell_dir) as dir_fd:
        target_name = f"v{rev:010d}.json"
        scan_fd = _dup_cloexec(dir_fd)
        try:
            with os.scandir(scan_fd) as entries:
                for entry in entries:
                    if entry.name == target_name:
                        return False
        finally:
            os.close(scan_fd)
    return isinstance(cell.read_version(rev), CellReadEmpty)


def _run_check_flock_handoff_visibility(
    *,
    role: ProbeRole,
    qual_dir: Path,
    barriers_dir: Path,
    rounds: int,
    timeout_seconds: float,
    fault_hooks: FaultInjectedMountHooks | None,
    run_dir: _RunDir,
) -> QualificationCheckResult:
    vis_rel = ("visibility",)
    vis_cell_rel = ("visibility", "cell")
    vis_dir = qual_dir / "visibility"
    vis_cell_dir = vis_dir / "cell"
    vis_lock_path = vis_dir / "vis.lock"
    staging = StagingArea(root=vis_dir / "staging", runtime_id=f"qual-{role}", build_gen="g1")
    locks = LockHierarchy()
    vis_lock_key = LockKey("shared", 10, vis_lock_path)
    cell = VersionedCasCell(
        vis_cell_dir,
        staging,
        max_bytes=_MAX_VIS_CELL_BYTES,
        no_compact_depth=max(128, rounds + 16),
        link_is_server_durable=False,
        lock_key=vis_lock_key,
    )

    failures: list[str] = []
    init_ok = _sync_alpha_init(
        role=role,
        barriers_dir=barriers_dir,
        barrier_name="vis_init.alpha",
        label="visibility",
        init_fn=lambda: ensure_lock_file(vis_lock_path, mode=0o600),
        init_errors=(InvalidFileTypeError, SymlinkRejectedError, OSError),
        timeout_seconds=timeout_seconds,
        failures=failures,
    )

    if not init_ok:
        local = QualificationCheckResult(
            name="flock_handoff_visibility",
            passed=False,
            rounds_completed=0,
            detail=failures[0] if failures else "visibility init failed",
        )
        return _exchange_check_result(barriers_dir, role, local, timeout_seconds=timeout_seconds)

    completed = 0
    for rev in range(1, rounds + 1):
        round_idx = rev - 1
        if role == "alpha":
            primed = _wait_barrier_json(barriers_dir, f"vis_r{rev}_primed.beta", timeout_seconds=timeout_seconds)
            nonce = secrets.token_hex(16)
            pub_ok = bool(primed.get("ok"))
            pub_detail = ""
            if pub_ok:
                try:
                    with (
                        _open_subdir_nofollow(run_dir, vis_rel, vis_dir),
                        _open_subdir_nofollow(run_dir, vis_cell_rel, vis_cell_dir),
                    ):
                        with locks.exclusive(vis_lock_key, blocking=True, create=False) as acq:
                            if not acq.acquired:
                                pub_ok = False
                                pub_detail = f"alpha failed LOCK_EX: {acq.reason}"
                            else:
                                outcome = cell.cas_publish(
                                    rev - 1,
                                    {"round": rev, "nonce": nonce},
                                    tx_id=f"qual-vis-{rev}",
                                    commit_nonce=nonce,
                                    causal_chain_verifier=lambda head_rev, _tx, commit_nonce, target=rev: (
                                        cell.verify_hash_chain_membership(head_rev, target, commit_nonce)
                                    ),
                                )
                                if not isinstance(outcome, Won):
                                    pub_ok = False
                                    pub_detail = f"cas_publish failed at rev {rev}: {outcome}"
                except (
                    OSError,
                    InvalidFileTypeError,
                    SymlinkRejectedError,
                    RecordSizeError,
                    StrictJsonError,
                    ValueError,
                ) as exc:
                    pub_ok = False
                    pub_detail = str(exc)
            if fault_hooks is not None:
                fault_hooks.on_lock_handoff_inject(round_idx, "alpha")
            if not pub_ok:
                failures.append(f"round {rev}: {pub_detail or 'beta failed negative-dentry priming'}")
            _write_barrier_json(
                barriers_dir,
                f"vis_r{rev}_pub.alpha",
                {"ok": pub_ok, "nonce": nonce, "detail": pub_detail},
            )
            seen = _wait_barrier_json(barriers_dir, f"vis_r{rev}_seen.beta", timeout_seconds=timeout_seconds)
            if not seen.get("ok"):
                failures.append(f"round {rev}: {seen.get('detail')}")
        else:
            try:
                primed_ok = _prime_negative_dentry(run_dir, vis_cell_rel, cell, rev)
            except (InvalidFileTypeError, SymlinkRejectedError, OSError) as exc:
                primed_ok = False
                failures.append(f"round {rev}: {exc}")
            if not primed_ok and not failures:
                failures.append(f"round {rev}: target version already existed during negative-dentry prime")
            _write_barrier_json(barriers_dir, f"vis_r{rev}_primed.beta", {"ok": primed_ok})
            pub = _wait_barrier_json(barriers_dir, f"vis_r{rev}_pub.alpha", timeout_seconds=timeout_seconds)
            seen_ok = False
            seen_detail = ""
            if not pub.get("ok"):
                seen_detail = f"alpha publish failed: {pub.get('detail')}"
            else:
                try:
                    with (
                        _open_subdir_nofollow(run_dir, vis_rel, vis_dir),
                        _open_subdir_nofollow(run_dir, vis_cell_rel, vis_cell_dir),
                    ):
                        with locks.shared(vis_lock_key, blocking=True, create=False) as acq:
                            if fault_hooks is not None:
                                fault_hooks.on_lock_handoff_inject(round_idx, "beta")
                            if not acq.acquired:
                                seen_detail = f"beta failed LOCK_SH: {acq.reason}"
                            else:
                                if _should_inject(fault_hooks, "simulate_stale_negative_dentry", round_idx, "beta"):
                                    # Simulate a stale negative dentry / readdir cache hiding rev.
                                    result = CellReadEmpty() if rev == 1 else cell.read_version(rev - 1)
                                else:
                                    # Zero retries so any single transient ENOENT/ESTALE immediately fails.
                                    result = cell.read_latest(ensure_durable=False, max_estale_retries=0)

                                if isinstance(result, CellReadPresent):
                                    snap = result.snapshot
                                    if (
                                        snap.rev == rev
                                        and snap.payload.get("round") == rev
                                        and snap.payload.get("nonce") == pub.get("nonce")
                                    ):
                                        seen_ok = True
                                    else:
                                        seen_detail = (
                                            f"stale handoff visibility: expected rev {rev}, observed rev {snap.rev}"
                                        )
                                else:
                                    seen_detail = f"stale negative dentry or unreadable head at rev {rev}: {result}"
                except (InvalidFileTypeError, SymlinkRejectedError, OSError) as exc:
                    seen_detail = str(exc)
            if not seen_ok:
                failures.append(f"round {rev}: {seen_detail}")
            _write_barrier_json(barriers_dir, f"vis_r{rev}_seen.beta", {"ok": seen_ok, "detail": seen_detail})
        completed += 1

    local = QualificationCheckResult(
        name="flock_handoff_visibility",
        passed=not failures,
        rounds_completed=completed,
        detail=f"passed {completed}/{rounds} lock-handoff visibility rounds" if not failures else failures[0],
    )
    return _exchange_check_result(barriers_dir, role, local, timeout_seconds=timeout_seconds)


def _acquire_isolation_pair(
    locks: LockHierarchy,
    key_a: LockKey,
    key_b: LockKey,
    *,
    mode: Literal["shared", "exclusive"],
) -> ExitStack:
    stack = ExitStack()
    try:
        acq_a = stack.enter_context(locks.acquire(key_a, mode, blocking=True, create=False))
        if not acq_a.acquired:
            raise MountQualificationError(f"failed acquiring agg_a.lock ({mode}): {acq_a.reason}")
        acq_b = stack.enter_context(locks.acquire(key_b, mode, blocking=True, create=False))
        if not acq_b.acquired:
            raise MountQualificationError(f"failed acquiring agg_b.lock ({mode}): {acq_b.reason}")
    except BaseException:
        stack.close()
        raise
    return stack


def _read_isolation_flag(
    path: Path,
    *,
    expected_round: int,
    flag_key: Literal["paused", "authorized"],
) -> tuple[int | None, bool | None, str | None]:
    """Read and strictly validate one aggregate record's ``round`` and boolean flag."""
    try:
        raw = read_json_limited(path, max_bytes=_MAX_STATE_BYTES, record_type="mount_qual_iso")
    except (
        FileNotFoundError,
        InvalidFileTypeError,
        SymlinkRejectedError,
        RecordSizeError,
        StrictJsonError,
        OSError,
        ValueError,
    ) as exc:
        return None, None, f"unreadable {flag_key} record: {exc}"
    obs_round = raw.get("round")
    if type(obs_round) is not int or obs_round != expected_round:
        return (
            obs_round if type(obs_round) is int else None,
            None,
            f"stale or invalid round in {flag_key} record: expected {expected_round}, got {obs_round!r}",
        )
    flag_val = raw.get(flag_key)
    if type(flag_val) is not bool:
        return obs_round, None, f"invalid {flag_key} field type: {flag_val!r}"
    return obs_round, flag_val, None


def _run_check_class_a_exclusive_isolation(
    *,
    role: ProbeRole,
    run_id: str,
    qual_dir: Path,
    barriers_dir: Path,
    rounds: int,
    timeout_seconds: float,
    fault_hooks: FaultInjectedMountHooks | None,
    run_dir: _RunDir,
) -> QualificationCheckResult:
    peer = _peer_role(role)
    iso_rel = ("isolation",)
    iso_dir = qual_dir / "isolation"
    lock_a_path = iso_dir / "agg_a.lock"
    lock_b_path = iso_dir / "agg_b.lock"
    agg_a_path = iso_dir / "agg_a.json"
    agg_b_path = iso_dir / "agg_b.json"

    locks = LockHierarchy()
    key_a = LockKey("shared", 10, lock_a_path)
    key_b = LockKey("shared", 20, lock_b_path)

    failures: list[str] = []

    def _init_isolation() -> None:
        ensure_lock_file(lock_a_path, mode=0o600)
        ensure_lock_file(lock_b_path, mode=0o600)

    init_ok = _sync_alpha_init(
        role=role,
        barriers_dir=barriers_dir,
        barrier_name="iso_init.alpha",
        label="isolation",
        init_fn=_init_isolation,
        init_errors=(InvalidFileTypeError, SymlinkRejectedError, OSError),
        timeout_seconds=timeout_seconds,
        failures=failures,
    )

    if not init_ok:
        local = QualificationCheckResult(
            name="class_a_exclusive_isolation",
            passed=False,
            rounds_completed=0,
            detail=failures[0] if failures else "isolation init failed",
        )
        return _exchange_check_result(barriers_dir, role, local, timeout_seconds=timeout_seconds)

    completed = 0
    for round_idx in range(rounds):
        round_errors: list[str] = []
        if role == "alpha":
            go_ok = True
            go_error = ""
            try:
                with (
                    _open_subdir_nofollow(run_dir, iso_rel, iso_dir),
                    _acquire_isolation_pair(locks, key_a, key_b, mode="exclusive"),
                ):
                    write_fn = _write_json_new if round_idx == 0 else _replace_json
                    write_fn(
                        agg_a_path,
                        {"run_id": run_id, "round": round_idx, "paused": False},
                        max_bytes=_MAX_STATE_BYTES,
                        record_type="agg_a.json",
                    )
                    write_fn(
                        agg_b_path,
                        {"run_id": run_id, "round": round_idx, "authorized": False},
                        max_bytes=_MAX_STATE_BYTES,
                        record_type="agg_b.json",
                    )
            except (
                AlreadyExistsError,
                AtomicReplaceError,
                InvalidFileTypeError,
                SymlinkRejectedError,
                RecordSizeError,
                StrictJsonError,
                OSError,
            ) as exc:
                go_ok = False
                go_error = str(exc)
                round_errors.append(go_error)
            # Simultaneous go barrier so alpha and beta race for agg_a.lock -> agg_b.lock.
            _write_barrier_json(barriers_dir, f"iso_r{round_idx}_go.alpha", {"ok": go_ok, "error": go_error})
            if not go_ok:
                failures.append(f"round {round_idx}: {go_error}")
                completed += 1
                break
        else:
            go_msg = _wait_barrier_json(barriers_dir, f"iso_r{round_idx}_go.alpha", timeout_seconds=timeout_seconds)
            if not go_msg.get("ok"):
                failures.append(f"round {round_idx}: {go_msg.get('error') or 'alpha isolation init failed'}")
                completed += 1
                break

        step_announced = False
        try:
            if role == "alpha":
                inject_delayed = _should_inject(
                    fault_hooks,
                    "simulate_delayed_write_after_lock_loss",
                    round_idx,
                    "alpha",
                )
                if inject_delayed:
                    with (
                        _open_subdir_nofollow(run_dir, iso_rel, iso_dir),
                        _acquire_isolation_pair(locks, key_a, key_b, mode="exclusive"),
                    ):
                        _, _, err_a = _read_isolation_flag(agg_a_path, expected_round=round_idx, flag_key="paused")
                        _, _, err_b = _read_isolation_flag(agg_b_path, expected_round=round_idx, flag_key="authorized")
                        if err_a is not None:
                            round_errors.append(err_a)
                        if err_b is not None:
                            round_errors.append(err_b)
                    if fault_hooks is not None:
                        fault_hooks.on_lock_handoff_inject(round_idx, "alpha")
                    _wait_barrier_json(barriers_dir, f"iso_r{round_idx}_step.beta", timeout_seconds=timeout_seconds)
                    # Stale delayed write lands after beta saw paused=False and committed authorized=True.
                    _replace_json(
                        agg_a_path,
                        {"run_id": run_id, "round": round_idx, "paused": True},
                        max_bytes=_MAX_STATE_BYTES,
                        record_type="agg_a.json",
                    )
                    _write_barrier_json(barriers_dir, f"iso_r{round_idx}_step.alpha", {"ok": True})
                    step_announced = True
                else:
                    with (
                        _open_subdir_nofollow(run_dir, iso_rel, iso_dir),
                        _acquire_isolation_pair(locks, key_a, key_b, mode="exclusive"),
                    ):
                        _, cur_paused, err_a = _read_isolation_flag(
                            agg_a_path, expected_round=round_idx, flag_key="paused"
                        )
                        _, cur_auth, err_b = _read_isolation_flag(
                            agg_b_path, expected_round=round_idx, flag_key="authorized"
                        )
                        if err_a is not None:
                            round_errors.append(err_a)
                        if err_b is not None:
                            round_errors.append(err_b)
                        if err_a is None and err_b is None and (not cur_paused) and (not cur_auth):
                            _replace_json(
                                agg_a_path,
                                {"run_id": run_id, "round": round_idx, "paused": True},
                                max_bytes=_MAX_STATE_BYTES,
                                record_type="agg_a.json",
                            )
                    if fault_hooks is not None:
                        fault_hooks.on_lock_handoff_inject(round_idx, "alpha")
                    _write_barrier_json(barriers_dir, f"iso_r{round_idx}_step.alpha", {"ok": True})
                    step_announced = True
                    _wait_barrier_json(barriers_dir, f"iso_r{round_idx}_step.beta", timeout_seconds=timeout_seconds)
            else:
                with (
                    _open_subdir_nofollow(run_dir, iso_rel, iso_dir),
                    _acquire_isolation_pair(locks, key_a, key_b, mode="exclusive"),
                ):
                    _, cur_paused, err_a = _read_isolation_flag(agg_a_path, expected_round=round_idx, flag_key="paused")
                    _, cur_auth, err_b = _read_isolation_flag(
                        agg_b_path, expected_round=round_idx, flag_key="authorized"
                    )
                    if err_a is not None:
                        round_errors.append(err_a)
                    if err_b is not None:
                        round_errors.append(err_b)
                    if err_a is None and err_b is None and (not cur_paused) and (not cur_auth):
                        _replace_json(
                            agg_b_path,
                            {"run_id": run_id, "round": round_idx, "authorized": True},
                            max_bytes=_MAX_STATE_BYTES,
                            record_type="agg_b.json",
                        )
                if fault_hooks is not None:
                    fault_hooks.on_lock_handoff_inject(round_idx, "beta")
                _write_barrier_json(barriers_dir, f"iso_r{round_idx}_step.beta", {"ok": True})
                step_announced = True
                _wait_barrier_json(barriers_dir, f"iso_r{round_idx}_step.alpha", timeout_seconds=timeout_seconds)

            with (
                _open_subdir_nofollow(run_dir, iso_rel, iso_dir),
                _acquire_isolation_pair(locks, key_a, key_b, mode="shared"),
            ):
                obs_round_a, paused, final_err_a = _read_isolation_flag(
                    agg_a_path, expected_round=round_idx, flag_key="paused"
                )
                obs_round_b, authorized, final_err_b = _read_isolation_flag(
                    agg_b_path, expected_round=round_idx, flag_key="authorized"
                )
        except (
            AtomicReplaceError,
            InvalidFileTypeError,
            SymlinkRejectedError,
            RecordSizeError,
            StrictJsonError,
            OSError,
        ) as exc:
            obs_round_a = None
            obs_round_b = None
            paused = None
            authorized = None
            final_err_a = str(exc)
            final_err_b = None
            if not step_announced:
                try:
                    _write_barrier_json(barriers_dir, f"iso_r{round_idx}_step.{role}", {"ok": False})
                except MountQualificationError:
                    pass

        if final_err_a is not None:
            round_errors.append(final_err_a)
        if final_err_b is not None:
            round_errors.append(final_err_b)
        if final_err_a is None and final_err_b is None:
            assert paused is not None and authorized is not None
            if (paused, authorized) not in _VALID_ISOLATION_FINAL_STATES:
                round_errors.append(
                    f"invalid final isolation state (paused={paused}, authorized={authorized}); "
                    "expected exactly one winner"
                )

        round_ok = not round_errors
        if not round_ok:
            failures.append(f"round {round_idx}: {round_errors[0]}")

        _write_barrier_json(
            barriers_dir,
            f"iso_r{round_idx}_done.{role}",
            {
                "ok": round_ok,
                "detail": round_errors[0] if round_errors else "",
                "obs_round_a": obs_round_a,
                "obs_round_b": obs_round_b,
                "paused": paused,
                "authorized": authorized,
            },
        )
        peer_done = _wait_barrier_json(barriers_dir, f"iso_r{round_idx}_done.{peer}", timeout_seconds=timeout_seconds)
        peer_ok = peer_done.get("ok")
        peer_round_a = peer_done.get("obs_round_a")
        peer_round_b = peer_done.get("obs_round_b")
        peer_paused = peer_done.get("paused")
        peer_authorized = peer_done.get("authorized")
        if (
            type(peer_ok) is not bool
            or (peer_round_a is not None and type(peer_round_a) is not int)
            or (peer_round_b is not None and type(peer_round_b) is not int)
            or (peer_paused is not None and type(peer_paused) is not bool)
            or (peer_authorized is not None and type(peer_authorized) is not bool)
        ):
            failures.append(f"round {round_idx}: malformed peer isolation observation: {peer_done!r}")
        elif not peer_ok:
            failures.append(
                f"round {round_idx}: peer observed isolation violation: "
                f"{peer_done.get('detail') or (peer_paused, peer_authorized)}"
            )
        elif round_ok and (
            peer_round_a != round_idx
            or peer_round_b != round_idx
            or peer_paused != paused
            or peer_authorized != authorized
        ):
            failures.append(
                f"round {round_idx}: mismatched endpoint observations "
                f"(local=({obs_round_a},{obs_round_b},{paused},{authorized}), "
                f"peer=({peer_round_a},{peer_round_b},{peer_paused},{peer_authorized}))"
            )
        completed += 1

    local = QualificationCheckResult(
        name="class_a_exclusive_isolation",
        passed=not failures,
        rounds_completed=completed,
        detail=f"passed {completed}/{rounds} Class A exclusive isolation rounds" if not failures else failures[0],
    )
    return _exchange_check_result(barriers_dir, role, local, timeout_seconds=timeout_seconds)


def _build_report(
    *,
    probe_run_id: str,
    target_root: str,
    fstype: str,
    locality: FilesystemLocality,
    endpoint_a_host: str,
    endpoint_b_host: str,
    single_host_simulation: bool,
    checks: tuple[QualificationCheckResult, ...],
    production_minimum_met: bool,
) -> MountQualificationReport:
    reasons: list[str] = []
    for check in checks:
        if not check.passed:
            reasons.append(f"{check.name}:{check.detail}")
    if not production_minimum_met:
        reasons.append(_BELOW_MIN_ROUNDS_REASON)
    if single_host_simulation:
        reasons.append(_SIM_FAILURE_REASON)
    if endpoint_a_host == endpoint_b_host:
        reasons.append(_SAME_HOST_FAILURE_REASON)

    all_passed = all(check.passed for check in checks)
    class_a_qualified = (
        all_passed and production_minimum_met and (not single_host_simulation) and (endpoint_a_host != endpoint_b_host)
    )
    return MountQualificationReport(
        probe_run_id=probe_run_id,
        target_root=target_root,
        fstype=fstype,
        locality=locality,
        endpoint_a_host=endpoint_a_host,
        endpoint_b_host=endpoint_b_host,
        single_host_simulation=single_host_simulation,
        checks=checks,
        class_a_qualified=class_a_qualified,
        link_is_server_durable=False,
        failure_reasons=tuple(reasons),
    )


def _meets_production_minimums(rounds: int, checks: tuple[QualificationCheckResult, ...]) -> bool:
    if rounds < MIN_PRODUCTION_ROUNDS:
        return False
    expected = _probe_round_schedule(MIN_PRODUCTION_ROUNDS)
    return len(checks) == len(expected) and all(
        check.rounds_completed >= min_count for check, min_count in zip(checks, expected, strict=True)
    )


def _run_two_endpoint_probe_side_impl(
    role: Literal["alpha", "beta"],
    shared_root: Path,
    probe_run_id: str,
    *,
    rounds: int = 32,
    barrier_timeout_seconds: float = 30.0,
    fault_hooks: FaultInjectedMountHooks | None = None,
    pre_opened: _RunDir | None = None,
) -> MountQualificationReport:
    valid_role = _validate_role(role)
    valid_run_id = _validate_probe_run_id(probe_run_id)
    valid_rounds = _validate_rounds(rounds)
    valid_timeout = _validate_timeout(barrier_timeout_seconds)

    link_rounds, _, mutex_rounds, vis_rounds, iso_rounds = _probe_round_schedule(valid_rounds)
    mutex_hold_seconds = (
        _PRODUCTION_MUTEX_HOLD_SECONDS if valid_rounds >= MIN_PRODUCTION_ROUNDS else _TEST_MUTEX_HOLD_SECONDS
    )

    root = Path(shared_root)
    run_name = f"qual-{valid_run_id}"
    qual_dir = root / ".tmp" / run_name
    barriers_dir = qual_dir / "barriers"

    check_io_boundary(root)
    _before_write_path(qual_dir)

    classification = classify_filesystem_mount(root)
    target_root = _lexical_abs_str(root)
    my_host = _validate_host_id(read_host_machine_id(), label=f"local {valid_role} host_id")
    peer = _peer_role(valid_role)

    run_dir: _RunDir | None = None
    owns_cleanup = False
    owns_close = False
    if valid_role == "alpha":
        if pre_opened is not None:
            run_dir = pre_opened
        else:
            run_dir = _create_exclusive_run_dir(root, run_name, valid_run_id)
            owns_cleanup = True
            owns_close = True
    else:
        run_dir = _wait_and_open_run_dir(root, run_name, valid_run_id, timeout_seconds=valid_timeout)
        owns_close = True

    peer_acked = False
    try:
        _write_barrier_json(barriers_dir, f"hello.{valid_role}", {"host_id": my_host, "rounds": valid_rounds})
        peer_hello = _wait_barrier_json(barriers_dir, f"hello.{peer}", timeout_seconds=valid_timeout)
        peer_host = _validate_host_id(peer_hello.get("host_id"), label=f"peer {peer} host_id")
        peer_rounds = peer_hello.get("rounds")
        if peer_rounds != valid_rounds:
            raise MountQualificationError(f"round count mismatch: local={valid_rounds}, peer={peer_rounds!r}")

        endpoint_a_host = my_host if valid_role == "alpha" else peer_host
        endpoint_b_host = peer_host if valid_role == "alpha" else my_host
        same_host = endpoint_a_host == endpoint_b_host

        check_1 = _run_check_atomic_link_excl(
            role=valid_role,
            qual_dir=qual_dir,
            barriers_dir=barriers_dir,
            rounds=link_rounds,
            timeout_seconds=valid_timeout,
            fault_hooks=fault_hooks,
            run_dir=run_dir,
        )
        check_2 = _run_check_fsync_durability_path(
            role=valid_role,
            qual_dir=qual_dir,
            barriers_dir=barriers_dir,
            timeout_seconds=valid_timeout,
            run_dir=run_dir,
        )
        check_3 = _run_check_flock_mutex(
            role=valid_role,
            run_id=valid_run_id,
            qual_dir=qual_dir,
            barriers_dir=barriers_dir,
            rounds=mutex_rounds,
            hold_seconds=mutex_hold_seconds,
            same_host=same_host,
            timeout_seconds=valid_timeout,
            fault_hooks=fault_hooks,
            run_dir=run_dir,
        )
        check_4 = _run_check_flock_handoff_visibility(
            role=valid_role,
            qual_dir=qual_dir,
            barriers_dir=barriers_dir,
            rounds=vis_rounds,
            timeout_seconds=valid_timeout,
            fault_hooks=fault_hooks,
            run_dir=run_dir,
        )
        check_5 = _run_check_class_a_exclusive_isolation(
            role=valid_role,
            run_id=valid_run_id,
            qual_dir=qual_dir,
            barriers_dir=barriers_dir,
            rounds=iso_rounds,
            timeout_seconds=valid_timeout,
            fault_hooks=fault_hooks,
            run_dir=run_dir,
        )
        checks = (check_1, check_2, check_3, check_4, check_5)

        if valid_role == "alpha":
            _publish_final_ack(run_dir, barriers_dir, "ack.alpha", {"ok": True}, allow_peer_cleanup=False)
            _wait_barrier_json(barriers_dir, "ack.beta", timeout_seconds=valid_timeout)
            peer_acked = True
        else:
            _wait_barrier_json(barriers_dir, "ack.alpha", timeout_seconds=valid_timeout)
            _publish_final_ack(run_dir, barriers_dir, "ack.beta", {"ok": True}, allow_peer_cleanup=True)

        return _build_report(
            probe_run_id=valid_run_id,
            target_root=target_root,
            fstype=classification.fstype,
            locality=classification.locality,
            endpoint_a_host=endpoint_a_host,
            endpoint_b_host=endpoint_b_host,
            single_host_simulation=False,
            checks=checks,
            production_minimum_met=_meets_production_minimums(valid_rounds, checks),
        )
    finally:
        if run_dir is not None:
            try:
                if owns_cleanup and peer_acked:
                    try:
                        _cleanup_run_dir(run_dir)
                    except OSError:
                        pass
            finally:
                if owns_close:
                    run_dir.close()


def run_two_endpoint_probe_side(
    role: Literal["alpha", "beta"],
    shared_root: Path,
    probe_run_id: str,
    *,
    rounds: int = 32,
    barrier_timeout_seconds: float = 30.0,
    fault_hooks: FaultInjectedMountHooks | None = None,
) -> MountQualificationReport:
    """Run one side (``'alpha'`` or ``'beta'``) of the two-endpoint Class A qualification suite.

    At the default ``rounds=32`` (``MIN_PRODUCTION_ROUNDS``), executes the §6.5 production
    schedule ``(64 link, 1 durability, 16 mutex with 0.5 s hold, 32 visibility, 32 isolation)``.
    Smaller ``rounds`` values execute shortened diagnostic runs and always set
    ``class_a_qualified=False`` with ``"below_production_minimum_rounds"``.
    """
    return _run_two_endpoint_probe_side_impl(
        role,
        shared_root,
        probe_run_id,
        rounds=rounds,
        barrier_timeout_seconds=barrier_timeout_seconds,
        fault_hooks=fault_hooks,
    )


def run_single_host_qualification_sim(
    shared_root: Path,
    *,
    rounds: int = 32,
    fault_hooks: FaultInjectedMountHooks | None = None,
) -> MountQualificationReport:
    """Run alpha and beta probes concurrently on one host.

    Always sets ``single_host_simulation=True`` and ``class_a_qualified=False``;
    individual ``checks`` report the real probe outcomes.
    """
    valid_rounds = _validate_rounds(rounds)
    root = Path(shared_root)
    probe_run_id = f"sim-{secrets.token_hex(8)}"
    run_name = f"qual-{probe_run_id}"
    qual_dir = root / ".tmp" / run_name

    check_io_boundary(root)
    _before_write_path(qual_dir)

    run_dir = _create_exclusive_run_dir(root, run_name, probe_run_id)
    reports: dict[ProbeRole, MountQualificationReport] = {}
    errors: dict[ProbeRole, BaseException] = {}

    def _run_side(side_role: ProbeRole) -> None:
        try:
            reports[side_role] = _run_two_endpoint_probe_side_impl(
                side_role,
                root,
                probe_run_id,
                rounds=valid_rounds,
                barrier_timeout_seconds=_SIM_BARRIER_TIMEOUT_SECONDS,
                fault_hooks=fault_hooks,
                pre_opened=run_dir if side_role == "alpha" else None,
            )
        except BaseException as exc:
            errors[side_role] = exc

    try:
        thread_a = threading.Thread(
            target=_run_side,
            args=("alpha",),
            name=f"mount-qual-alpha-{probe_run_id}",
            daemon=True,
        )
        thread_b = threading.Thread(
            target=_run_side,
            args=("beta",),
            name=f"mount-qual-beta-{probe_run_id}",
            daemon=True,
        )
        thread_a.start()
        thread_b.start()
        thread_a.join()
        thread_b.join()

        if errors:
            primary = errors.get("alpha") or errors["beta"]
            raise primary

        base_report = reports["alpha"]
        return _build_report(
            probe_run_id=base_report.probe_run_id,
            target_root=base_report.target_root,
            fstype=base_report.fstype,
            locality=base_report.locality,
            endpoint_a_host=base_report.endpoint_a_host,
            endpoint_b_host=base_report.endpoint_b_host,
            single_host_simulation=True,
            checks=base_report.checks,
            production_minimum_met=_meets_production_minimums(valid_rounds, base_report.checks),
        )
    finally:
        try:
            try:
                _cleanup_run_dir(run_dir)
            except OSError:
                pass
        finally:
            run_dir.close()


__all__ = (
    "FaultInjectedMountHooks",
    "MountQualificationReport",
    "QualificationCheckResult",
    "run_single_host_qualification_sim",
    "run_two_endpoint_probe_side",
)
