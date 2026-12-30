"""Non-overwriting hard-link CAS cell engine and isolated staging area for ``qexp.storage``.

Pure L0.4 mechanism module: imports only stdlib and ``.{errors,codec,store,locks}``.
Never uses ``os.replace`` to publish version files, never falls back from a corrupt or
stale head to ``max_rev - 1``, never unlinks a target version on indeterminate errors,
and never raises ``CellDurabilityError`` from ``read_latest`` / ``read_version``.
"""

from __future__ import annotations

import errno
import heapq
import os
import re
import secrets
import stat
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from .codec import canonical_json_bytes, decode_strict_json_object
from .errors import (
    CausalVerificationIndeterminateError,
    CellDurabilityError,
    InvalidFileTypeError,
    RecordSizeError,
    StorageConfigurationError,
    StorageError,
    StrictJsonError,
    SymlinkRejectedError,
)
from .locks import LockHierarchy, LockKey
from .store import (
    _TMP_CREATE_FLAGS,
    _refcounted_lock,
    _RefCountedLock,
    _write_all,
    assert_writable,
    check_io_boundary,
    check_mutation_fence,
    ensure_directory,
    ensure_file_and_parent_durable,
    fsync_directory,
    open_directory_nofollow,
    read_bytes_limited_at,
    sha256_bytes,
    unlink_if_same_inode,
)

_ENVELOPE_FORMAT = 1
_MIN_VERSION_REV = 1
_MAX_VERSION_REV = 9_999_999_999
_VERSION_FILENAME_RE = re.compile(r"^v([0-9]{10})\.json$")
_HEX32_RE = re.compile(r"^[0-9a-f]{32}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_ZERO_INCARNATION = "0" * 32

_ENVELOPE_TOP_KEYS: frozenset[str] = frozenset({"cell", "payload"})
_ENVELOPE_CELL_KEYS: frozenset[str] = frozenset(
    {
        "format",
        "cell_incarnation",
        "rev",
        "prev_rev",
        "prev_digest",
        "tx_id",
        "commit_nonce",
        "payload_sha256",
    }
)

_TMP_CREATE_MAX_ATTEMPTS = 4
_TMP_PREFIX_MAX_LEN = 32
_SAFE_TMP_PREFIX_CHARS: frozenset[str] = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")
_TRANSIENT_ERRNOS: frozenset[int] = frozenset({errno.ESTALE, errno.ENOENT})

UnknownStage = Literal["pre_link", "link_unknown", "post_link", "verify_unknown"]

_CELL_LOCKS_GUARD = threading.Lock()
_CELL_LOCKS: dict[tuple[int, int], _RefCountedLock] = {}


@contextmanager
def _cell_entry_lock(cell_stat: os.stat_result) -> Iterator[None]:
    """Serialize in-process publish links against unanchored direct-win cleanup per ``(st_dev, st_ino)``."""
    with _refcounted_lock(_CELL_LOCKS_GUARD, _CELL_LOCKS, (cell_stat.st_dev, cell_stat.st_ino)):
        yield


def _scan_max_version_rev(dir_fd: int) -> tuple[int, bool]:
    """Return ``(max_rev, has_corrupt_entry)`` for valid version filenames currently in ``dir_fd``."""
    max_rev = 0
    has_corrupt = False
    with os.scandir(dir_fd) as entries:
        for entry in entries:
            match = _VERSION_FILENAME_RE.fullmatch(entry.name)
            if match is None:
                continue
            rev = int(match.group(1))
            if rev < _MIN_VERSION_REV:
                has_corrupt = True
                continue
            try:
                st = os.lstat(entry.name, dir_fd=dir_fd)
            except OSError as exc:
                if exc.errno in _TRANSIENT_ERRNOS:
                    continue
                has_corrupt = True
                continue
            if not stat.S_ISREG(st.st_mode):
                has_corrupt = True
                continue
            if rev > max_rev:
                max_rev = rev
    return max_rev, has_corrupt


def _validate_strict_int(value: Any, field_name: str, *, min_value: int) -> int:
    if type(value) is not int or value < min_value:
        raise ValueError(f"{field_name} must be an int >= {min_value}, got {value!r}")
    return value


def _validate_safe_segment(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value or value in {".", ".."} or "/" in value or "\x00" in value:
        raise ValueError(f"{field_name} must be a safe non-empty single path component, got {value!r}")
    return value


def _validate_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field_name} must be a non-empty str, got {value!r}")
    return value


def _validate_incarnation(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or _HEX32_RE.fullmatch(value) is None or value == _ZERO_INCARNATION:
        raise ValueError(f"{field_name} must be a non-zero 32-char lowercase hex string, got {value!r}")
    return value


def _version_filename(rev: int) -> str:
    return f"v{rev:010d}.json"


def _new_incarnation() -> str:
    while True:
        candidate = secrets.token_hex(16)
        if candidate != _ZERO_INCARNATION:
            return candidate


def _freeze_value(value: Any) -> Any:
    if type(value) is dict:
        return MappingProxyType({key: _freeze_value(item) for key, item in value.items()})
    if type(value) is list:
        return tuple(_freeze_value(item) for item in value)
    return value


def _safe_tmp_prefix(commit_nonce: str) -> str:
    filtered = "".join(ch for ch in commit_nonce[:_TMP_PREFIX_MAX_LEN] if ch in _SAFE_TMP_PREFIX_CHARS)
    return filtered or "cas"


def _unlink_tmp_quietly(stage_fd: int, tmp_name: str) -> None:
    try:
        os.unlink(tmp_name, dir_fd=stage_fd)
    except OSError:
        pass


def _parse_and_validate_envelope(
    raw: bytes,
    *,
    expected_rev: int,
    max_bytes: int,
) -> CellSnapshot:
    decoded = decode_strict_json_object(raw, max_bytes=max_bytes, record_type="cas_cell_envelope")
    if decoded.keys() != _ENVELOPE_TOP_KEYS:
        raise ValueError("envelope top-level keys must be exactly {'cell', 'payload'}")

    cell = decoded["cell"]
    payload = decoded["payload"]
    if type(cell) is not dict or cell.keys() != _ENVELOPE_CELL_KEYS:
        raise ValueError("envelope 'cell' metadata object has invalid structure")
    if type(payload) is not dict:
        raise ValueError("envelope 'payload' must be a JSON object")

    fmt = cell["format"]
    if type(fmt) is not int or fmt != _ENVELOPE_FORMAT:
        raise ValueError(f"unsupported envelope format: {fmt!r}")

    cell_incarnation = _validate_incarnation(cell["cell_incarnation"], "cell_incarnation")

    rev = cell["rev"]
    if type(rev) is not int or rev != expected_rev or rev < _MIN_VERSION_REV:
        raise ValueError(f"envelope rev mismatch: expected {expected_rev}, got {rev!r}")

    prev_rev = cell["prev_rev"]
    if type(prev_rev) is not int or prev_rev != expected_rev - 1:
        raise ValueError(f"envelope prev_rev mismatch: expected {expected_rev - 1}, got {prev_rev!r}")

    prev_digest = cell["prev_digest"]
    if rev == _MIN_VERSION_REV:
        if prev_digest is not None:
            raise ValueError("rev 1 must have prev_digest=None")
    else:
        if not isinstance(prev_digest, str) or _HEX64_RE.fullmatch(prev_digest) is None:
            raise ValueError(f"invalid prev_digest for rev {rev}: {prev_digest!r}")

    tx_id = _validate_non_empty_str(cell["tx_id"], "tx_id")
    commit_nonce = _validate_non_empty_str(cell["commit_nonce"], "commit_nonce")

    payload_sha256 = cell["payload_sha256"]
    if not isinstance(payload_sha256, str) or _HEX64_RE.fullmatch(payload_sha256) is None:
        raise ValueError(f"invalid payload_sha256: {payload_sha256!r}")

    computed_payload_sha256 = sha256_bytes(canonical_json_bytes(payload, record_type="cas_cell_payload"))
    if computed_payload_sha256 != payload_sha256:
        raise ValueError("payload_sha256 does not match canonical payload digest")

    return CellSnapshot(
        cell_incarnation=cell_incarnation,
        rev=rev,
        prev_rev=prev_rev,
        prev_digest=prev_digest,
        tx_id=tx_id,
        commit_nonce=commit_nonce,
        payload_sha256=payload_sha256,
        payload=_freeze_value(payload),
        envelope_sha256=sha256_bytes(raw),
    )


@dataclass(frozen=True, slots=True)
class StagingArea:
    """Isolated same-mount staging directory hierarchy ``<root>/<runtime_id>/<build_gen>/``."""

    root: Path
    runtime_id: str
    build_gen: str

    def __post_init__(self) -> None:
        if not isinstance(self.root, Path):
            raise TypeError(f"root must be a Path, got {type(self.root).__name__}")
        if "\x00" in os.fspath(self.root):
            raise ValueError(f"root contains embedded null byte: {self.root!r}")
        _validate_safe_segment(self.runtime_id, "runtime_id")
        _validate_safe_segment(self.build_gen, "build_gen")

    def generation_dir(self) -> Path:
        """Return the staging directory for this ``(runtime_id, build_gen)``."""
        return self.root / self.runtime_id / self.build_gen

    def sweep_closed_generation(
        self,
        runtime_id: str,
        closed_build_gen: str,
        *,
        max_unlink: int = 128,
    ) -> int:
        """Remove up to ``max_unlink`` regular ``.tmp`` files from a closed staging generation."""
        safe_rt = _validate_safe_segment(runtime_id, "runtime_id")
        safe_gen = _validate_safe_segment(closed_build_gen, "closed_build_gen")
        budget = _validate_strict_int(max_unlink, "max_unlink", min_value=0)
        gen_dir = self.root / safe_rt / safe_gen
        check_io_boundary(gen_dir)
        assert_writable(gen_dir)
        check_mutation_fence(gen_dir)
        if budget == 0:
            return 0

        unlinked = 0
        saw_remaining = False
        try:
            with open_directory_nofollow(gen_dir) as dir_fd:
                with os.scandir(dir_fd) as entries:
                    for entry in entries:
                        name = entry.name
                        if not name.endswith(".tmp"):
                            saw_remaining = True
                            continue
                        if unlinked >= budget:
                            saw_remaining = True
                            continue
                        try:
                            st = os.lstat(name, dir_fd=dir_fd)
                        except FileNotFoundError:
                            continue
                        if not stat.S_ISREG(st.st_mode):
                            saw_remaining = True
                            continue
                        try:
                            os.unlink(name, dir_fd=dir_fd)
                        except FileNotFoundError:
                            continue
                        unlinked += 1
                if unlinked > 0:
                    os.fsync(dir_fd)
        except FileNotFoundError:
            return 0

        if not saw_remaining:
            try:
                os.rmdir(gen_dir)
            except OSError:
                pass
            else:
                try:
                    fsync_directory(gen_dir.parent)
                except OSError:
                    pass
        return unlinked


@dataclass(frozen=True, slots=True)
class CellSnapshot:
    """Validated immutable snapshot of one CAS cell version file."""

    cell_incarnation: str
    rev: int
    prev_rev: int
    prev_digest: str | None
    tx_id: str
    commit_nonce: str
    payload_sha256: str
    payload: Mapping[str, Any]
    envelope_sha256: str


@dataclass(frozen=True, slots=True)
class WinnerProof:
    """Proof that this publisher's write entered the cell's causal chain."""

    cell_incarnation: str
    rev: int
    commit_nonce: str
    tx_id: str
    head_advanced: bool


@dataclass(frozen=True, slots=True)
class Won:
    """CAS outcome when the write is proven committed."""

    proof: WinnerProof


@dataclass(frozen=True, slots=True)
class Lost:
    """CAS outcome when a competing write won the slot or superseded it."""

    winner_rev: int
    winner_tx_id: str
    winner_commit_nonce: str | None = None


@dataclass(frozen=True, slots=True)
class Unknown:
    """Fail-closed indeterminate CAS outcome requiring upper-layer reconciliation."""

    reason: str
    stage: UnknownStage = "verify_unknown"


CasOutcome = Won | Lost | Unknown


@dataclass(frozen=True, slots=True)
class CellReadPresent:
    """Cell read result containing a validated version snapshot."""

    snapshot: CellSnapshot
    version_file_count: int = field(default=0, compare=False, repr=False)


@dataclass(frozen=True, slots=True)
class CellReadEmpty:
    """Cell read result when the directory or requested version does not exist."""


@dataclass(frozen=True, slots=True)
class CellReadIndeterminate:
    """Fail-closed read result on corruption, symlinks, ``ESTALE``, or durability failure."""

    reason: str


CellReadResult = CellReadPresent | CellReadEmpty | CellReadIndeterminate


@dataclass(frozen=True, slots=True)
class CompactionResult:
    """Summary returned by ``VersionedCasCell.compact()``."""

    head_rev: int
    swept_revs: tuple[int, ...]
    remaining_eligible: int
    budget_exhausted: bool = False


class VersionedCasCell:
    """Non-overwriting hard-link versioned CAS cell with causal-chain verification."""

    def __init__(
        self,
        cell_dir: Path,
        staging: StagingArea,
        *,
        max_bytes: int = 65_536,
        no_compact_depth: int = 128,
        link_is_server_durable: bool = False,
        lock_key: LockKey | None = None,
    ) -> None:
        if not isinstance(cell_dir, Path):
            raise TypeError(f"cell_dir must be a Path, got {type(cell_dir).__name__}")
        if "\x00" in os.fspath(cell_dir):
            raise ValueError(f"cell_dir contains embedded null byte: {cell_dir!r}")
        if not isinstance(staging, StagingArea):
            raise TypeError(f"staging must be a StagingArea, got {type(staging).__name__}")
        if lock_key is not None and not isinstance(lock_key, LockKey):
            raise TypeError(f"lock_key must be a LockKey or None, got {type(lock_key).__name__}")
        self._cell_dir: Path = cell_dir
        self._staging: StagingArea = staging
        self._max_bytes: int = _validate_strict_int(max_bytes, "max_bytes", min_value=1)
        self._no_compact_depth: int = _validate_strict_int(no_compact_depth, "no_compact_depth", min_value=1)
        self._link_is_server_durable: bool = bool(link_is_server_durable)
        self._lock_key: LockKey | None = lock_key

    @property
    def cell_dir(self) -> Path:
        return self._cell_dir

    @property
    def staging(self) -> StagingArea:
        return self._staging

    @property
    def lock_key(self) -> LockKey | None:
        return self._lock_key

    def _verify_predecessor_continuity(
        self,
        dir_fd: int,
        snapshot: CellSnapshot,
        *,
        bytes_out: list[int] | None = None,
    ) -> tuple[str | None, CellSnapshot | None]:
        """Verify immediate predecessor digest, envelope validity, and ``cell_incarnation`` continuity.

        Returns ``(error_reason, validated_prev_snapshot)``. ``(None, prev_snapshot)`` indicates
        continuity holds (``prev_snapshot`` is ``None`` only when ``snapshot.rev <= 1``).
        """
        if snapshot.rev <= _MIN_VERSION_REV:
            return None, None

        prev_rev = snapshot.rev - 1
        prev_name = _version_filename(prev_rev)
        try:
            prev_raw = read_bytes_limited_at(
                dir_fd,
                prev_name,
                max_bytes=self._max_bytes,
                record_type="cas_cell_envelope",
            )
            if bytes_out is not None:
                bytes_out.append(len(prev_raw))
        except OSError as exc:
            if bytes_out is not None:
                bytes_out.append(self._max_bytes)
            if exc.errno in _TRANSIENT_ERRNOS:
                return "estale_or_vanished_prev", None
            return f"prev_read_failed:{exc.errno}", None
        except (SymlinkRejectedError, InvalidFileTypeError, RecordSizeError):
            if bytes_out is not None:
                bytes_out.append(self._max_bytes)
            return "corrupt_prev_version", None

        if sha256_bytes(prev_raw) != snapshot.prev_digest:
            return "prev_digest_mismatch", None

        try:
            prev_snapshot = _parse_and_validate_envelope(
                prev_raw,
                expected_rev=prev_rev,
                max_bytes=self._max_bytes,
            )
        except (StrictJsonError, RecordSizeError, ValueError):
            return "corrupt_prev_version", None

        if prev_snapshot.cell_incarnation != snapshot.cell_incarnation:
            return "incarnation_mismatch", None

        return None, prev_snapshot

    def read_for_renewal(self) -> tuple[CellReadResult, Callable[[Callable[[], bool]], None] | None]:
        """Prepare an inode-bound sweep for the caller holding the exclusive lock through publication."""
        oldest: list[tuple[int, str, int, int]] = []
        result = self.read_latest(ensure_durable=True, _oldest=oldest)
        if not isinstance(result, CellReadPresent) or not oldest:
            return result, None
        batch = sorted((-rev, name, dev, ino) for rev, name, dev, ino in oldest)
        return result, lambda admit: self._sweep(batch, admit)

    def read_latest(
        self,
        *,
        ensure_durable: bool = False,
        max_estale_retries: int = 3,
        admit_attempt: Callable[[int], Callable[[int], None] | None] | None = None,
        admit_meta_batch: Callable[[], bool] | None = None,
        _oldest: list[tuple[int, str, int, int]] | None = None,
    ) -> CellReadResult:
        """Read and validate the highest version file; never falls back or raises ``CellDurabilityError``."""
        retries = _validate_strict_int(max_estale_retries, "max_estale_retries", min_value=0)
        check_io_boundary(self._cell_dir)
        highest_seen_rev = 0
        last_reason = "estale_or_vanished_head"

        for _attempt in range(retries + 1):
            attempt_cap = (3 * self._max_bytes) if ensure_durable else self._max_bytes
            commit_attempt: Callable[[int], None] | None = None
            if admit_attempt is not None:
                commit_attempt = admit_attempt(attempt_cap)
                if commit_attempt is None:
                    return CellReadIndeterminate("budget_exhausted")
            settled = False
            attempt_bytes = 0
            head_name: str | None = None
            snapshot: CellSnapshot | None = None
            retry = False
            try:
                try:
                    with open_directory_nofollow(self._cell_dir) as dir_fd:
                        max_rev = count = 0
                        if _oldest is not None:
                            _oldest.clear()
                        with os.scandir(dir_fd) as entries:
                            batch_idx = 0
                            for entry in entries:
                                if batch_idx == 0:
                                    if admit_meta_batch is not None and not admit_meta_batch():
                                        return CellReadIndeterminate("budget_exhausted")
                                batch_idx = (batch_idx + 1) % 16
                                match = _VERSION_FILENAME_RE.fullmatch(entry.name)
                                if match is None:
                                    continue
                                rev = int(match.group(1))
                                if rev < _MIN_VERSION_REV:
                                    return CellReadIndeterminate("corrupt_version_entry")
                                if rev > highest_seen_rev:
                                    highest_seen_rev = rev
                                try:
                                    st = os.lstat(entry.name, dir_fd=dir_fd)
                                except OSError as exc:
                                    if exc.errno in _TRANSIENT_ERRNOS:
                                        last_reason = "estale_or_vanished_head"
                                        retry = True
                                        break
                                    return CellReadIndeterminate(f"version_stat_failed:{exc.errno}")
                                if not stat.S_ISREG(st.st_mode):
                                    return CellReadIndeterminate("corrupt_version_entry")
                                count += 1
                                if rev > max_rev:
                                    max_rev, head_name = rev, entry.name
                                if _oldest is not None:
                                    # Negative revisions keep the newest of the 64 oldest at the root.
                                    item = (-rev, entry.name, st.st_dev, st.st_ino)
                                    if len(_oldest) < 64:
                                        heapq.heappush(_oldest, item)
                                    else:
                                        heapq.heappushpop(_oldest, item)

                        if retry:
                            continue
                        if head_name is None:
                            if highest_seen_rev > 0:
                                last_reason = "head_regressed_or_vanished"
                                continue
                            return CellReadEmpty()

                        if _oldest is not None and (count < 128 or max_rev < self._no_compact_depth):
                            _oldest.clear()
                        if max_rev < highest_seen_rev:
                            last_reason = "head_regressed_or_vanished"
                            continue

                        head_read_ok = False
                        try:
                            raw = read_bytes_limited_at(
                                dir_fd,
                                head_name,
                                max_bytes=self._max_bytes,
                                record_type="cas_cell_envelope",
                            )
                            attempt_bytes += len(raw)
                            head_read_ok = True
                        except OSError as exc:
                            attempt_bytes += self._max_bytes
                            if exc.errno in _TRANSIENT_ERRNOS:
                                last_reason = "estale_or_vanished_head"
                                continue
                            return CellReadIndeterminate(f"head_read_failed:{exc.errno}")
                        except (SymlinkRejectedError, InvalidFileTypeError, RecordSizeError):
                            attempt_bytes += self._max_bytes
                            return CellReadIndeterminate("corrupt_head")
                        finally:
                            if not head_read_ok and attempt_bytes == 0:
                                attempt_bytes += self._max_bytes

                        try:
                            snapshot = _parse_and_validate_envelope(
                                raw,
                                expected_rev=max_rev,
                                max_bytes=self._max_bytes,
                            )
                        except (StrictJsonError, RecordSizeError, ValueError):
                            return CellReadIndeterminate("corrupt_head")

                        if ensure_durable:
                            prev_bytes: list[int] = []
                            prev_err, _ = self._verify_predecessor_continuity(dir_fd, snapshot, bytes_out=prev_bytes)
                            attempt_bytes += sum(prev_bytes)
                            if prev_err is not None:
                                if prev_err == "estale_or_vanished_prev":
                                    last_reason = prev_err
                                    continue
                                return CellReadIndeterminate(prev_err)
                except FileNotFoundError:
                    if highest_seen_rev > 0:
                        last_reason = "head_regressed_or_vanished"
                        continue
                    return CellReadEmpty()
                except (SymlinkRejectedError, InvalidFileTypeError):
                    return CellReadIndeterminate("corrupt_cell_dir")
                except OSError as exc:
                    if exc.errno in _TRANSIENT_ERRNOS:
                        last_reason = "estale_or_vanished_head"
                        continue
                    return CellReadIndeterminate(f"cell_dir_open_failed:{exc.errno}")

                assert head_name is not None and snapshot is not None
                if ensure_durable:
                    try:
                        ensure_file_and_parent_durable(
                            self._cell_dir / head_name,
                            expected_sha256=snapshot.envelope_sha256,
                            max_bytes=self._max_bytes,
                            link_is_server_durable=self._link_is_server_durable,
                        )
                        attempt_bytes += len(raw)
                    except (CellDurabilityError, OSError):
                        attempt_bytes += self._max_bytes
                        return CellReadIndeterminate("dir_fsync_failed")
                if commit_attempt is not None:
                    commit_attempt(min(attempt_cap, attempt_bytes))
                    settled = True
                return CellReadPresent(snapshot=snapshot, version_file_count=count)
            finally:
                if commit_attempt is not None and not settled:
                    commit_attempt(min(attempt_cap, attempt_bytes))

        return CellReadIndeterminate(last_reason)

    def read_version(self, rev: int, *, ensure_durable: bool = False) -> CellReadResult:
        """Read and validate one exact version file; never raises ``CellDurabilityError``."""
        target_rev = _validate_strict_int(rev, "rev", min_value=_MIN_VERSION_REV)
        if target_rev > _MAX_VERSION_REV:
            raise ValueError(f"rev must be <= {_MAX_VERSION_REV}, got {target_rev!r}")
        check_io_boundary(self._cell_dir)
        name = _version_filename(target_rev)

        try:
            with open_directory_nofollow(self._cell_dir) as dir_fd:
                try:
                    raw = read_bytes_limited_at(
                        dir_fd,
                        name,
                        max_bytes=self._max_bytes,
                        record_type="cas_cell_envelope",
                    )
                except FileNotFoundError:
                    return CellReadEmpty()
                except OSError as exc:
                    return CellReadIndeterminate(f"version_read_failed:{exc.errno}")
                except (SymlinkRejectedError, InvalidFileTypeError, RecordSizeError):
                    return CellReadIndeterminate("corrupt_version")

                try:
                    snapshot = _parse_and_validate_envelope(
                        raw,
                        expected_rev=target_rev,
                        max_bytes=self._max_bytes,
                    )
                except (StrictJsonError, RecordSizeError, ValueError):
                    return CellReadIndeterminate("corrupt_version")

                if ensure_durable:
                    prev_err, _ = self._verify_predecessor_continuity(dir_fd, snapshot)
                    if prev_err is not None:
                        return CellReadIndeterminate(prev_err)
        except FileNotFoundError:
            return CellReadEmpty()
        except (SymlinkRejectedError, InvalidFileTypeError):
            return CellReadIndeterminate("corrupt_cell_dir")
        except OSError as exc:
            return CellReadIndeterminate(f"cell_dir_open_failed:{exc.errno}")

        if ensure_durable:
            try:
                ensure_file_and_parent_durable(
                    self._cell_dir / name,
                    expected_sha256=snapshot.envelope_sha256,
                    max_bytes=self._max_bytes,
                    link_is_server_durable=self._link_is_server_durable,
                )
            except (CellDurabilityError, OSError):
                return CellReadIndeterminate("dir_fsync_failed")
        return CellReadPresent(snapshot=snapshot)

    def _stage_temp_file(
        self,
        stage_fd: int,
        commit_nonce: str,
        encoded: bytes,
    ) -> str:
        prefix = _safe_tmp_prefix(commit_nonce)
        tmp_name: str | None = None
        tmp_fd: int | None = None
        for _ in range(_TMP_CREATE_MAX_ATTEMPTS):
            candidate = f"{prefix}.{secrets.token_hex(16)}.tmp"
            try:
                tmp_fd = os.open(candidate, _TMP_CREATE_FLAGS, 0o644, dir_fd=stage_fd)
                tmp_name = candidate
                break
            except FileExistsError:
                continue
        if tmp_fd is None or tmp_name is None:
            raise OSError(errno.EEXIST, "unable to allocate unique CAS staging temp file")

        succeeded = False
        try:
            _write_all(tmp_fd, encoded)
            os.fsync(tmp_fd)
            succeeded = True
        finally:
            close_error: OSError | None = None
            try:
                os.close(tmp_fd)
            except OSError as exc:
                close_error = exc
            if not succeeded or close_error is not None:
                _unlink_tmp_quietly(stage_fd, tmp_name)
                if succeeded and close_error is not None:
                    raise close_error
        return tmp_name

    def _self_clean_phantom(
        self,
        target_name: str,
        target_rev: int,
        *,
        cell_incarnation: str,
        tx_id: str,
        commit_nonce: str,
        io_step_observer: Callable[[str], None] | None,
    ) -> bool:
        """Unlink a confirmed zombie strictly below the current cell head (``max_rev > target_rev``)."""
        target_path = self._cell_dir / target_name
        target_dev: int | None = None
        target_ino: int | None = None
        try:
            with open_directory_nofollow(self._cell_dir) as dir_fd:
                try:
                    st = os.lstat(target_name, dir_fd=dir_fd)
                except FileNotFoundError:
                    return False
                if not stat.S_ISREG(st.st_mode):
                    return False
                raw = read_bytes_limited_at(
                    dir_fd,
                    target_name,
                    max_bytes=self._max_bytes,
                    record_type="cas_cell_envelope",
                )
                snap = _parse_and_validate_envelope(
                    raw,
                    expected_rev=target_rev,
                    max_bytes=self._max_bytes,
                )
                if (
                    snap.commit_nonce == commit_nonce
                    and snap.cell_incarnation == cell_incarnation
                    and snap.tx_id == tx_id
                ):
                    target_dev = st.st_dev
                    target_ino = st.st_ino
        except (OSError, SymlinkRejectedError, InvalidFileTypeError, RecordSizeError, StrictJsonError, ValueError):
            return False

        if target_dev is None or target_ino is None:
            return False

        if io_step_observer is not None:
            try:
                io_step_observer("before_phantom_unlink")
            except OSError:
                return False

        try:
            with open_directory_nofollow(self._cell_dir) as dir_fd:
                cell_stat = os.fstat(dir_fd)
                with _cell_entry_lock(cell_stat):
                    max_rev, has_corrupt = _scan_max_version_rev(dir_fd)
                    if has_corrupt or max_rev <= target_rev:
                        return False
                    try:
                        st = os.lstat(target_name, dir_fd=dir_fd)
                    except FileNotFoundError:
                        return False
                    if not stat.S_ISREG(st.st_mode) or (st.st_dev, st.st_ino) != (target_dev, target_ino):
                        return False
                    raw = read_bytes_limited_at(
                        dir_fd,
                        target_name,
                        max_bytes=self._max_bytes,
                        record_type="cas_cell_envelope",
                    )
                    snap = _parse_and_validate_envelope(
                        raw,
                        expected_rev=target_rev,
                        max_bytes=self._max_bytes,
                    )
                    if (
                        snap.commit_nonce != commit_nonce
                        or snap.cell_incarnation != cell_incarnation
                        or snap.tx_id != tx_id
                    ):
                        return False
                    return unlink_if_same_inode(target_path, target_dev, target_ino, sync_parent=True)
        except (OSError, SymlinkRejectedError, InvalidFileTypeError, RecordSizeError, StrictJsonError, ValueError):
            return False

    def _verify_direct_win_predecessor(
        self,
        head: CellSnapshot,
        target_rev: int,
    ) -> Unknown | None:
        """Bind a direct win (``head.rev == target_rev``) to predecessor and ancestor continuity.

        Never unlinks ``v<target_rev>`` because cross-process exclusion cannot be guaranteed
        across all callers (including ``lock_key=None``). Returns ``Unknown(..., stage="verify_unknown")``
        whenever the immediate predecessor, an uncompacted ancestor (``v<head.rev - 2>``), or
        underlying I/O check fails; preserves the potentially referenced version on disk.
        """
        if target_rev <= _MIN_VERSION_REV:
            return None

        prev_rev = target_rev - 1
        prev_name = _version_filename(prev_rev)
        failure_prefix = "predecessor_replaced_during_publish"
        prev_err: str | None = None
        prev_absent = False
        try:
            with open_directory_nofollow(self._cell_dir) as dir_fd:
                prev_err, prev_snap = self._verify_predecessor_continuity(dir_fd, head)
                if prev_err == "estale_or_vanished_prev":
                    try:
                        os.lstat(prev_name, dir_fd=dir_fd)
                    except FileNotFoundError:
                        prev_absent = True
                    except OSError:
                        pass
                elif prev_err is None and prev_rev > _MIN_VERSION_REV:
                    assert prev_snap is not None
                    anc_err, _ = self._verify_predecessor_continuity(dir_fd, prev_snap)
                    if anc_err is not None:
                        if anc_err == "estale_or_vanished_prev":
                            grandparent_name = _version_filename(prev_snap.rev - 1)
                            grandparent_absent = False
                            try:
                                os.lstat(grandparent_name, dir_fd=dir_fd)
                            except FileNotFoundError:
                                grandparent_absent = True
                            except OSError:
                                pass
                            if grandparent_absent and target_rev > self._no_compact_depth:
                                return None
                            prev_absent = grandparent_absent
                        failure_prefix = "predecessor_chain_invalid"
                        prev_err = anc_err
        except (OSError, SymlinkRejectedError, InvalidFileTypeError):
            return Unknown("predecessor_check_indeterminate:dir_open_failed", stage="verify_unknown")

        if prev_err is None:
            return None

        proven_conflict = prev_err in {"prev_digest_mismatch", "incarnation_mismatch", "corrupt_prev_version"}
        if not proven_conflict and not prev_absent:
            return Unknown(f"predecessor_check_indeterminate:{prev_err}", stage="verify_unknown")

        return Unknown(f"{failure_prefix}:{prev_err}", stage="verify_unknown")

    def cas_publish(
        self,
        expected_rev: int,
        payload: Mapping[str, Any],
        *,
        tx_id: str,
        commit_nonce: str,
        causal_chain_verifier: Callable[[int, str, str], bool],
        expected_incarnation: str | None = None,
        base_snapshot: CellSnapshot | None = None,
        io_step_observer: Callable[[str], None] | None = None,
        before_link_check: Callable[[], None] | None = None,
    ) -> CasOutcome:
        """Publish ``payload`` as ``v<expected_rev + 1>.json`` via non-overwriting ``os.link``."""
        stage_dir = self._staging.generation_dir()
        check_io_boundary(self._cell_dir)
        check_io_boundary(stage_dir)
        assert_writable(self._cell_dir)
        assert_writable(stage_dir)
        check_mutation_fence(self._cell_dir)
        check_mutation_fence(stage_dir)
        if self._lock_key is not None:
            LockHierarchy().assert_held(self._lock_key, min_mode="exclusive")

        exp_rev = _validate_strict_int(expected_rev, "expected_rev", min_value=0)
        if not isinstance(payload, Mapping):
            raise TypeError(f"payload must be a Mapping, got {type(payload).__name__}")
        validated_tx_id = _validate_non_empty_str(tx_id, "tx_id")
        validated_nonce = _validate_non_empty_str(commit_nonce, "commit_nonce")
        if not callable(causal_chain_verifier):
            raise TypeError(f"causal_chain_verifier must be callable, got {type(causal_chain_verifier).__name__}")
        if expected_incarnation is not None:
            _validate_incarnation(expected_incarnation, "expected_incarnation")
        if base_snapshot is not None and not isinstance(base_snapshot, CellSnapshot):
            raise TypeError(f"base_snapshot must be a CellSnapshot or None, got {type(base_snapshot).__name__}")

        target_rev = exp_rev + 1
        if target_rev > _MAX_VERSION_REV:
            raise ValueError(f"target rev exceeds {_MAX_VERSION_REV}: {target_rev}")
        target_name = _version_filename(target_rev)
        target_path = self._cell_dir / target_name

        if exp_rev == 0:
            if base_snapshot is not None:
                raise ValueError("base_snapshot must be None when expected_rev == 0")
            prev_digest: str | None = None
            cell_incarnation = expected_incarnation if expected_incarnation is not None else _new_incarnation()
        else:
            if base_snapshot is not None:
                if base_snapshot.rev != exp_rev:
                    return Unknown(
                        f"base_snapshot_rev_mismatch:{base_snapshot.rev}!={exp_rev}",
                        stage="pre_link",
                    )
                if expected_incarnation is not None and base_snapshot.cell_incarnation != expected_incarnation:
                    return Unknown("incarnation_mismatch", stage="pre_link")

            base_res = self.read_version(exp_rev, ensure_durable=False)
            if isinstance(base_res, CellReadEmpty):
                latest_res = self.read_latest(ensure_durable=False)
                if isinstance(latest_res, CellReadPresent) and latest_res.snapshot.rev > exp_rev:
                    head = latest_res.snapshot
                    return Lost(
                        winner_rev=head.rev,
                        winner_tx_id=head.tx_id,
                        winner_commit_nonce=head.commit_nonce,
                    )
                reason = (
                    f"base_snapshot_missing:{exp_rev}"
                    if base_snapshot is not None
                    else f"base_version_missing:{exp_rev}"
                )
                return Unknown(reason, stage="pre_link")
            if isinstance(base_res, CellReadIndeterminate):
                return Unknown(f"base_version_indeterminate:{base_res.reason}", stage="pre_link")
            base = base_res.snapshot
            if base_snapshot is not None and (
                base.rev != base_snapshot.rev
                or base.cell_incarnation != base_snapshot.cell_incarnation
                or base.envelope_sha256 != base_snapshot.envelope_sha256
            ):
                latest_res = self.read_latest(ensure_durable=False)
                if isinstance(latest_res, CellReadPresent) and latest_res.snapshot.rev > exp_rev:
                    head = latest_res.snapshot
                    return Lost(
                        winner_rev=head.rev,
                        winner_tx_id=head.tx_id,
                        winner_commit_nonce=head.commit_nonce,
                    )
                return Unknown("base_snapshot_mismatch", stage="pre_link")
            if expected_incarnation is not None and base.cell_incarnation != expected_incarnation:
                return Unknown("incarnation_mismatch", stage="pre_link")
            if exp_rev > _MIN_VERSION_REV:
                try:
                    with open_directory_nofollow(self._cell_dir) as check_fd:
                        base_prev_err, _ = self._verify_predecessor_continuity(check_fd, base)
                except (OSError, SymlinkRejectedError, InvalidFileTypeError):
                    return Unknown("base_predecessor_invalid:dir_open_failed", stage="pre_link")
                if base_prev_err is not None:
                    latest_res = self.read_latest(ensure_durable=False)
                    if isinstance(latest_res, CellReadPresent) and latest_res.snapshot.rev > exp_rev:
                        head = latest_res.snapshot
                        return Lost(
                            winner_rev=head.rev,
                            winner_tx_id=head.tx_id,
                            winner_commit_nonce=head.commit_nonce,
                        )
                    return Unknown(f"base_predecessor_invalid:{base_prev_err}", stage="pre_link")
            cell_incarnation = base.cell_incarnation
            prev_digest = base.envelope_sha256

        payload_bytes = canonical_json_bytes(payload, max_bytes=self._max_bytes, record_type="cas_cell_payload")
        payload_sha256 = sha256_bytes(payload_bytes)
        envelope = {
            "cell": {
                "format": _ENVELOPE_FORMAT,
                "cell_incarnation": cell_incarnation,
                "rev": target_rev,
                "prev_rev": exp_rev,
                "prev_digest": prev_digest,
                "tx_id": validated_tx_id,
                "commit_nonce": validated_nonce,
                "payload_sha256": payload_sha256,
            },
            "payload": payload,
        }
        encoded = canonical_json_bytes(envelope, max_bytes=self._max_bytes, record_type="cas_cell_envelope")

        try:
            ensure_directory(self._cell_dir, mode=0o755, private=False, sync_parent=True)
            ensure_directory(stage_dir, mode=0o755, private=False, sync_parent=True)
        except OSError as exc:
            return Unknown(f"pre_link_dir_error:{exc.errno}", stage="pre_link")

        linked_via_eexist = False
        link_succeeded = False
        try:
            with open_directory_nofollow(stage_dir) as stage_fd, open_directory_nofollow(self._cell_dir) as cell_fd:
                cell_stat = os.fstat(cell_fd)
                if os.fstat(stage_fd).st_dev != cell_stat.st_dev:
                    raise StorageConfigurationError(
                        f"staging directory {stage_dir} and cell directory {self._cell_dir} are on different devices"
                    )

                try:
                    tmp_name = self._stage_temp_file(stage_fd, validated_nonce, encoded)
                except OSError as exc:
                    return Unknown(f"stage_failed:{exc.errno}", stage="pre_link")

                try:
                    if io_step_observer is not None:
                        try:
                            io_step_observer("before_link")
                        except OSError as exc:
                            return Unknown(f"before_link_error:{exc.errno}", stage="pre_link")

                    check_io_boundary(target_path)
                    assert_writable(target_path)
                    check_mutation_fence(target_path)

                    with _cell_entry_lock(cell_stat):
                        if exp_rev > _MIN_VERSION_REV:
                            max_rev_now, _ = _scan_max_version_rev(cell_fd)
                            if max_rev_now <= exp_rev:
                                base_name = _version_filename(exp_rev)
                                try:
                                    base_raw_now = read_bytes_limited_at(
                                        cell_fd,
                                        base_name,
                                        max_bytes=self._max_bytes,
                                        record_type="cas_cell_envelope",
                                    )
                                except FileNotFoundError:
                                    return Unknown(
                                        "base_predecessor_invalid:base_vanished_before_link",
                                        stage="pre_link",
                                    )
                                except (OSError, SymlinkRejectedError, InvalidFileTypeError, RecordSizeError):
                                    return Unknown(
                                        "base_predecessor_invalid:base_unreadable_before_link",
                                        stage="pre_link",
                                    )
                                try:
                                    base_now = _parse_and_validate_envelope(
                                        base_raw_now,
                                        expected_rev=exp_rev,
                                        max_bytes=self._max_bytes,
                                    )
                                except (StrictJsonError, RecordSizeError, ValueError):
                                    return Unknown(
                                        "base_predecessor_invalid:corrupt_base_before_link",
                                        stage="pre_link",
                                    )
                                if (
                                    base_now.envelope_sha256 != prev_digest
                                    or base_now.cell_incarnation != cell_incarnation
                                ):
                                    return Unknown(
                                        "base_predecessor_invalid:base_changed_before_link",
                                        stage="pre_link",
                                    )
                                base_prev_err_now, _ = self._verify_predecessor_continuity(cell_fd, base_now)
                                if base_prev_err_now is not None:
                                    return Unknown(f"base_predecessor_invalid:{base_prev_err_now}", stage="pre_link")
                        check_mutation_fence(target_path)
                        if before_link_check is not None:
                            before_link_check()
                        try:
                            os.link(
                                tmp_name,
                                target_name,
                                src_dir_fd=stage_fd,
                                dst_dir_fd=cell_fd,
                                follow_symlinks=False,
                            )
                            link_succeeded = True
                        except OSError as exc:
                            if exc.errno == errno.EXDEV:
                                raise StorageConfigurationError(
                                    f"cross-device link rejected from {stage_dir} to {target_path}"
                                ) from exc
                            if exc.errno == errno.EEXIST:
                                linked_via_eexist = True
                            else:
                                return Unknown(f"link_os_error:{exc.errno}", stage="link_unknown")
                finally:
                    if not link_succeeded:
                        _unlink_tmp_quietly(stage_fd, tmp_name)

                # From here onward os.link returned 0: NEVER unlink target_path on errors.
                try:
                    if io_step_observer is not None:
                        try:
                            io_step_observer("after_link")
                        except OSError as exc:
                            return Unknown(f"after_link_error:{exc.errno}", stage="post_link")

                    try:
                        fsync_directory(self._cell_dir)
                    except (OSError, SymlinkRejectedError, InvalidFileTypeError):
                        return Unknown("dir_fsync_failed", stage="post_link")

                    if io_step_observer is not None:
                        try:
                            io_step_observer("after_dir_fsync")
                        except OSError as exc:
                            return Unknown(f"after_dir_fsync_error:{exc.errno}", stage="post_link")
                finally:
                    _unlink_tmp_quietly(stage_fd, tmp_name)
        except OSError as exc:
            return Unknown(
                f"dir_close_or_open_error:{exc.errno}",
                stage="post_link" if link_succeeded else "pre_link",
            )

        if io_step_observer is not None:
            try:
                io_step_observer("before_rescan")
            except OSError as exc:
                return Unknown(f"before_rescan_error:{exc.errno}", stage="verify_unknown")

        head_res = self.read_latest(ensure_durable=False)
        if not isinstance(head_res, CellReadPresent):
            return Unknown(f"post_link_rescan_failed:{head_res}", stage="verify_unknown")
        head = head_res.snapshot

        if head.rev == target_rev:
            if (
                head.commit_nonce == validated_nonce
                and head.tx_id == validated_tx_id
                and head.cell_incarnation == cell_incarnation
                and head.prev_digest == prev_digest
                and head.payload_sha256 == payload_sha256
            ):
                pred_failure = self._verify_direct_win_predecessor(head, target_rev)
                if pred_failure is not None:
                    return pred_failure
                if linked_via_eexist:
                    try:
                        fsync_directory(self._cell_dir)
                    except (OSError, SymlinkRejectedError, InvalidFileTypeError):
                        return Unknown("drc_dir_fsync_failed", stage="post_link")
                return Won(
                    proof=WinnerProof(
                        cell_incarnation=cell_incarnation,
                        rev=target_rev,
                        commit_nonce=validated_nonce,
                        tx_id=validated_tx_id,
                        head_advanced=False,
                    )
                )
            return Lost(
                winner_rev=head.rev,
                winner_tx_id=head.tx_id,
                winner_commit_nonce=head.commit_nonce,
            )

        if head.rev > target_rev:
            try:
                in_chain = causal_chain_verifier(head.rev, validated_tx_id, validated_nonce)
            except (CausalVerificationIndeterminateError, OSError):
                return Unknown("causal_verification_indeterminate", stage="verify_unknown")
            if not isinstance(in_chain, bool):
                return Unknown("causal_verification_invalid_result", stage="verify_unknown")
            if in_chain:
                if linked_via_eexist:
                    try:
                        fsync_directory(self._cell_dir)
                    except (OSError, SymlinkRejectedError, InvalidFileTypeError):
                        return Unknown("drc_dir_fsync_failed", stage="post_link")
                return Won(
                    proof=WinnerProof(
                        cell_incarnation=cell_incarnation,
                        rev=target_rev,
                        commit_nonce=validated_nonce,
                        tx_id=validated_tx_id,
                        head_advanced=True,
                    )
                )

            self._self_clean_phantom(
                target_name,
                target_rev,
                cell_incarnation=cell_incarnation,
                tx_id=validated_tx_id,
                commit_nonce=validated_nonce,
                io_step_observer=io_step_observer,
            )
            return Lost(
                winner_rev=head.rev,
                winner_tx_id=head.tx_id,
                winner_commit_nonce=head.commit_nonce,
            )

        return Unknown("post_link_head_behind_target", stage="verify_unknown")

    def compact(
        self,
        *,
        max_unlink: int = 64,
        verify_head_durable: bool = True,
        on_unlink: Callable[[int], None] | None = None,
        validate_head: Callable[[CellSnapshot], None] | None = None,
        admit_head_read: Callable[[int], Callable[[int], None] | None] | None = None,
        admit_unlink: Callable[[], bool] | None = None,
    ) -> CompactionResult:
        """Sweep obsolete versions ``<= head_rev - 2`` once ``head_rev > no_compact_depth``."""
        check_io_boundary(self._cell_dir)
        assert_writable(self._cell_dir)
        check_mutation_fence(self._cell_dir)
        budget = _validate_strict_int(max_unlink, "max_unlink", min_value=0)

        head_res = self.read_latest(ensure_durable=verify_head_durable, admit_attempt=admit_head_read)
        if isinstance(head_res, CellReadEmpty):
            return CompactionResult(head_rev=0, swept_revs=(), remaining_eligible=0)
        if isinstance(head_res, CellReadIndeterminate):
            if head_res.reason == "budget_exhausted":
                return CompactionResult(head_rev=0, swept_revs=(), remaining_eligible=0, budget_exhausted=True)
            raise StorageError(f"cannot compact cell with indeterminate head: {head_res.reason}")

        head = head_res.snapshot
        if validate_head is not None:
            validate_head(head)
        if head.rev <= self._no_compact_depth:
            return CompactionResult(head_rev=head.rev, swept_revs=(), remaining_eligible=0)

        cutoff_rev = head.rev - 2
        eligible: list[tuple[int, str, int, int]] = []
        with open_directory_nofollow(self._cell_dir) as dir_fd:
            with os.scandir(dir_fd) as entries:
                for entry in entries:
                    match = _VERSION_FILENAME_RE.fullmatch(entry.name)
                    if match is None:
                        continue
                    rev = int(match.group(1))
                    if rev < _MIN_VERSION_REV:
                        raise StorageError(f"corrupt version entry encountered during compact: {entry.name}")
                    try:
                        st = os.lstat(entry.name, dir_fd=dir_fd)
                    except OSError as exc:
                        if exc.errno in _TRANSIENT_ERRNOS:
                            continue
                        raise
                    if not stat.S_ISREG(st.st_mode):
                        raise InvalidFileTypeError(
                            f"non-regular version entry encountered during compact: {entry.name}"
                        )
                    if rev <= cutoff_rev:
                        eligible.append((rev, entry.name, st.st_dev, st.st_ino))

        eligible.sort(key=lambda item: item[0])
        batch = eligible[:budget]
        swept = self._sweep(batch, admit=admit_unlink, on_unlink=on_unlink)
        return CompactionResult(
            head_rev=head.rev,
            swept_revs=swept,
            remaining_eligible=len(eligible) - len(swept),
        )

    def _sweep(
        self,
        batch: list[tuple[int, str, int, int]],
        admit: Callable[[], bool] | None = None,
        on_unlink: Callable[[int], None] | None = None,
    ) -> tuple[int, ...]:
        swept: list[int] = []
        try:
            for rev, name, dev, ino in batch:
                if admit is not None and not admit():
                    break
                if unlink_if_same_inode(self._cell_dir / name, dev, ino, sync_parent=False):
                    swept.append(rev)
                    if on_unlink is not None:
                        on_unlink(rev)
        finally:
            if swept:
                fsync_directory(self._cell_dir, before_fsync=lambda: check_mutation_fence(self._cell_dir))
        return tuple(swept)

    def verify_hash_chain_membership(self, head_rev: int, target_rev: int, commit_nonce: str) -> bool:
        """Walk ``prev_digest`` backward from ``head_rev`` to ``target_rev`` checking ``commit_nonce``."""
        cur_rev = _validate_strict_int(head_rev, "head_rev", min_value=_MIN_VERSION_REV)
        tgt_rev = _validate_strict_int(target_rev, "target_rev", min_value=_MIN_VERSION_REV)
        validated_nonce = _validate_non_empty_str(commit_nonce, "commit_nonce")
        check_io_boundary(self._cell_dir)
        if tgt_rev > cur_rev:
            return False

        expected_digest: str | None = None
        expected_incarnation: str | None = None
        while cur_rev >= tgt_rev:
            res = self.read_version(cur_rev)
            if isinstance(res, CellReadEmpty):
                raise CausalVerificationIndeterminateError(
                    f"missing version {_version_filename(cur_rev)} while verifying chain {head_rev}->{target_rev}"
                )
            if isinstance(res, CellReadIndeterminate):
                raise CausalVerificationIndeterminateError(
                    f"unreadable version {_version_filename(cur_rev)} while verifying chain: {res.reason}"
                )
            snap = res.snapshot
            if expected_digest is not None and snap.envelope_sha256 != expected_digest:
                raise CausalVerificationIndeterminateError(
                    f"hash chain digest mismatch at {_version_filename(cur_rev)}"
                )
            if expected_incarnation is not None and snap.cell_incarnation != expected_incarnation:
                raise CausalVerificationIndeterminateError(f"cell_incarnation mismatch at {_version_filename(cur_rev)}")
            if cur_rev == tgt_rev:
                return snap.commit_nonce == validated_nonce
            expected_digest = snap.prev_digest
            expected_incarnation = snap.cell_incarnation
            cur_rev -= 1

        return False


__all__ = (
    "CasOutcome",
    "CellReadEmpty",
    "CellReadIndeterminate",
    "CellReadPresent",
    "CellReadResult",
    "CellSnapshot",
    "CompactionResult",
    "Lost",
    "StagingArea",
    "Unknown",
    "VersionedCasCell",
    "WinnerProof",
    "Won",
)
