"""Cross-restart 4-slot worker sandbox, epoch fence store, and response identity verification.

Delegates all slot locking to ``..storage.locks.SlotLeasePool`` and all process identity
probes / signaling to ``..storage.os_env`` (zero ``fcntl``, ``json``, ``hashlib``,
``threading``, ``asyncio``, or ``Path.resolve()``).
"""

from __future__ import annotations

import errno
import math
import os
import select
import selectors
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Final, Literal

from .._pkg import PACKAGE_ROOT, module_path
from ..kernel import (
    AuthorityStatus,
    BootId,
    EffectStatus,
    Epoch,
    HostId,
    InstanceId,
    QexpError,
    ReasonRef,
    RequestId,
    TxId,
    ValidationError,
)
from ..storage.errors import (
    InvalidFileTypeError,
    MutationFenceError,
    RecordSizeError,
    StrictJsonError,
    SymlinkRejectedError,
)
from ..storage.locks import OccupiedSlotInfo, SlotLeasePool, ensure_lock_file
from ..storage.os_env import (
    ProcessScope,
    current_process_scope,
    observe_exact_process,
    observe_process_identity,
    signal_exact_process,
)
from ..storage.store import atomic_replace_json, ensure_directory, read_json_limited
from ._epoch_io import (
    EPOCH_FILE_MAX_BYTES,
    EPOCH_FILENAME,
    EPOCHS_DIRNAME,
    ISOLATION_DIRNAME,
    VALID_EPOCH_MODES,
    EpochFieldValidationError,
    epoch_marker_filename,
    epoch_phase_rank,
    find_highest_epoch_marker,
    parse_canonical_epoch_str,
    parse_epoch_marker_name,
    publish_epoch_raw,
    validate_epoch_record_fields,
)
from .codec import (
    FRAME_FLAG_RESPONSE,
    FRAME_FLAG_WORKER_RETIRING,
    MAX_FRAME_BYTES,
    PROTOCOL_VERSION,
    CodecError,
    FrameProtocolError,
    FrameReader,
    FrameTruncatedError,
    FrameWriter,
    IntRange,
    SchemaCodec,
)
from .contracts import (
    BindingKey,
    EffectModel,
    EpochMode,
    IsolationReasonCode,
    OperationContract,
    OperationKind,
    PortEvent,
    RequestEnvelope,
    ResponseEnvelope,
    SlotDiagnostic,
)

WORKER_SLOT_CAPACITY: Final[int] = 4
SUPPORTED_HANG_LIMIT: Final[int] = 2
DEFAULT_OVERDUE_SECONDS: Final[float] = 10.0
NORMAL_IDLE_ASSIGN_TIMEOUT_SECONDS: Final[float] = 0.5
_NORMAL_IDLE_ASSIGN_TIMEOUT_SECONDS: Final[float] = NORMAL_IDLE_ASSIGN_TIMEOUT_SECONDS
SLOT_TAG_MAX_BYTES: Final[int] = 4_096
ENVELOPE_OVERHEAD_BYTES: Final[int] = 4_096
_RECV_CHUNK_BYTES: Final[int] = 65_536
_ISOLATION_DIRNAME: Final[str] = ISOLATION_DIRNAME
_EPOCHS_DIRNAME: Final[str] = EPOCHS_DIRNAME
_EPOCH_FILENAME: Final[str] = EPOCH_FILENAME
_EPOCH_IO_MODULE: Final[str] = module_path("isolation._epoch_io")
_SLOT_PREFIX: Final[str] = "worker-slot"
_SLOT_ASSIGN_SUFFIX: Final[str] = ".assign.json"
_SLOT_ACTIVE_SUFFIX: Final[str] = ".active.json"
_TAG_READ_RETRIES: Final[int] = 3

_DEFAULT_CODEC: Final[SchemaCodec] = SchemaCodec()
_VALID_EPOCH_MODES: Final[frozenset[str]] = VALID_EPOCH_MODES


def _epoch_record_key(record: EpochFenceRecord) -> tuple[int, int]:
    return (record.executor_epoch.value, _epoch_phase_rank(record.mode, record.active))


def _parse_epoch_marker_name(name: str) -> tuple[int, int] | None:
    return parse_epoch_marker_name(name)


def _bounded_helper_env() -> dict[str, str]:
    child_env = dict(os.environ)
    src_root = _package_src_root()
    existing_pp = child_env.get("PYTHONPATH", "")
    child_env["PYTHONPATH"] = f"{src_root}{os.pathsep}{existing_pp}" if existing_pp else src_root
    return child_env


WorkerCommandBuilder = Callable[[Path, int, int, int], Sequence[str]]
EpochPublishRunner = Callable[[Epoch, bool, EpochMode, float], "EpochFenceRecord | None"]


def _epoch_phase_rank(mode: EpochMode, active: bool) -> int:
    return epoch_phase_rank(mode, active)


def _package_src_root() -> str:
    return str(Path(__file__).absolute().parents[4])


class SlotState(StrEnum):
    """Exact seven-state lifecycle for one worker sandbox slot."""

    FREE = "free"
    FOREIGN_OCCUPIED = "foreign_occupied"
    WARM_IDLE = "warm_idle"
    SENDING = "sending"
    AWAITING_RESPONSE = "awaiting_response"
    OVERDUE = "overdue"
    DRAINING_EXIT = "draining_exit"


class IdentityMismatchError(QexpError):
    """Raised when a worker response fails any of the 11 identity echo checks."""

    def __init__(
        self,
        message: str,
        *,
        authority_stale: bool = False,
        mismatched_fields: tuple[str, ...] = (),
        reason: ReasonRef | None = None,
    ) -> None:
        resolved_reason = IsolationReasonCode.RESPONSE_IDENTITY_MISMATCH.to_ref() if reason is None else reason
        self.authority_stale = authority_stale
        self.mismatched_fields = mismatched_fields
        super().__init__(
            resolved_reason.code,
            message,
            reason=resolved_reason,
            details={
                "authority_stale": authority_stale,
                "mismatched_fields": mismatched_fields,
            },
        )


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def is_operation_mutating(contract: OperationContract, payload: Any) -> bool:
    """Return True when ``contract`` and ``payload`` may perform shared writes (fail-closed)."""
    if contract.effect_model is EffectModel.READ_ONLY:
        return False
    if contract.effect_model is EffectModel.MUTATING:
        return True
    if contract.mutating_predicate is None:
        return True
    return bool(contract.mutating_predicate(payload))


def max_request_frame_bytes(contract: OperationContract) -> int:
    """Return bounded frame byte limit for serialized ``RequestEnvelope``."""
    return min(MAX_FRAME_BYTES, contract.max_request_bytes + ENVELOPE_OVERHEAD_BYTES)


def max_response_frame_bytes(contract: OperationContract) -> int:
    """Return bounded frame byte limit for serialized ``ResponseEnvelope``."""
    return min(MAX_FRAME_BYTES, contract.max_response_bytes + ENVELOPE_OVERHEAD_BYTES)


def default_worker_command_builder(
    runtime_root: Path,
    channel_fd: int,
    slot_fd: int,
    slot_index: int,
) -> tuple[str, ...]:
    """Build default argv invoking the package worker entry point via ``PACKAGE_ROOT``."""
    return (
        sys.executable,
        "-m",
        f"{PACKAGE_ROOT}.entry.worker",
        "--runtime-root",
        str(runtime_root),
        "--mode",
        "pool",
        "--channel-fd",
        str(channel_fd),
        "--slot-fd",
        str(slot_fd),
        "--slot-index",
        str(slot_index),
    )


# ---------------------------------------------------------------------------
# Lock-Free Atomic Epoch Fence Store
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EpochFenceRecord:
    """Persisted ``<runtime_root>/isolation/epoch.json`` fence record."""

    protocol_version: int
    executor_epoch: Epoch
    active: bool
    mode: EpochMode
    updated_at: str

    def __post_init__(self) -> None:
        if type(self.executor_epoch) is not Epoch:
            raise ValidationError("invalid_epoch", "EpochFenceRecord.executor_epoch must be an Epoch.")
        try:
            validate_epoch_record_fields(
                self.protocol_version,
                self.executor_epoch.value,
                self.active,
                self.mode,
                self.updated_at,
            )
        except EpochFieldValidationError as exc:
            raise ValidationError(f"invalid_{exc.field}", str(exc)) from None


class EpochFenceStore:
    """Cross-process monotonic epoch fence store backed by immutable markers and ``epoch.json`` mirror."""

    def __init__(self, runtime_root: Path, *, codec: SchemaCodec | None = None) -> None:
        self._runtime_root = Path(runtime_root)
        self._path = self._runtime_root / _ISOLATION_DIRNAME / _EPOCH_FILENAME
        self._epochs_dir = self._runtime_root / _ISOLATION_DIRNAME / _EPOCHS_DIRNAME
        self._codec = _DEFAULT_CODEC if codec is None else codec
        self._schema = self._codec.compile(EpochFenceRecord)

    @property
    def path(self) -> Path:
        """Absolute/configured path to ``epoch.json``."""
        return self._path

    def _marker_path(self, epoch: Epoch, mode: EpochMode, active: bool) -> Path:
        rank = _epoch_phase_rank(mode, active)
        return self._epochs_dir / epoch_marker_filename(epoch.value, rank)

    def _read_highest_marker(self) -> EpochFenceRecord | None:
        highest = find_highest_epoch_marker(self._epochs_dir)
        if highest is None:
            return None
        best_key, best_names = highest

        best_record: EpochFenceRecord | None = None
        for name in best_names:
            raw = read_json_limited(
                self._epochs_dir / name,
                max_bytes=EPOCH_FILE_MAX_BYTES,
                record_type="epoch_fence",
            )
            record: EpochFenceRecord = self._schema.decode_value(raw)
            if _epoch_record_key(record) != best_key:
                raise ValidationError(
                    "invalid_epoch_marker",
                    f"Epoch marker {name!r} contents {_epoch_record_key(record)!r} do not match filename {best_key!r}.",
                )
            best_record = record
        return best_record

    def publish(
        self,
        epoch: Epoch,
        *,
        active: bool,
        mode: EpochMode = "normal",
    ) -> EpochFenceRecord:
        """Durably write an immutable epoch marker and mirror ``epoch.json`` monotonically."""
        updated_at = _utc_now_iso()
        # Validate fields eagerly via EpochFenceRecord before touching disk.
        EpochFenceRecord(
            protocol_version=PROTOCOL_VERSION,
            executor_epoch=epoch,
            active=active,
            mode=mode,
            updated_at=updated_at,
        )
        try:
            persisted_raw = publish_epoch_raw(
                self._runtime_root,
                epoch.value,
                active=active,
                mode=mode,
                updated_at=updated_at,
            )
        except ValueError as exc:
            raise ValidationError("invalid_epoch_marker", str(exc)) from None
        return self._schema.decode_value(persisted_raw)

    def publish_bounded(
        self,
        epoch: Epoch,
        *,
        active: bool,
        mode: EpochMode = "normal",
        deadline_mono: float,
        publish_runner: EpochPublishRunner | None = None,
    ) -> tuple[EpochFenceRecord | None, bool]:
        """Publish ``epoch.json`` durably without blocking the caller past ``deadline_mono``."""
        # Validate inputs eagerly before spawning or invoking the runner.
        initial_updated_at = _utc_now_iso()
        EpochFenceRecord(
            protocol_version=PROTOCOL_VERSION,
            executor_epoch=epoch,
            active=active,
            mode=mode,
            updated_at=initial_updated_at,
        )
        remaining = deadline_mono - time.monotonic()
        if remaining <= 0.0:
            return None, False

        if publish_runner is not None:
            try:
                result = publish_runner(epoch, active, mode, remaining)
            except (MutationFenceError, TimeoutError, OSError):
                return None, False
            if isinstance(result, EpochFenceRecord):
                return result, True
            return None, False

        child_env = _bounded_helper_env()

        try:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-s",
                    "-m",
                    _EPOCH_IO_MODULE,
                    "publish-epoch",
                    str(self._runtime_root),
                    str(epoch.value),
                    "1" if active else "0",
                    mode,
                    initial_updated_at,
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                close_fds=True,
                env=child_env,
            )
        except OSError:
            return None, False

        try:
            wait_budget = max(0.0, deadline_mono - time.monotonic())
            try:
                returncode = proc.wait(timeout=wait_budget)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=0.02)
                except (subprocess.TimeoutExpired, OSError):
                    proc.poll()
                return None, False
            if returncode != 0 or proc.stdout is None:
                return None, False
            updated_at = proc.stdout.read().decode("utf-8").strip()
            if not updated_at:
                return None, False
            record = EpochFenceRecord(
                protocol_version=PROTOCOL_VERSION,
                executor_epoch=epoch,
                active=active,
                mode=mode,
                updated_at=updated_at,
            )
            return record, True
        except (OSError, UnicodeDecodeError, ValidationError):
            return None, False
        finally:
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass

    def read_bounded(self, *, deadline_mono: float) -> tuple[EpochFenceRecord | None, bool]:
        """Read the highest epoch record without blocking the caller past ``deadline_mono``."""
        remaining = deadline_mono - time.monotonic()
        if remaining <= 0.0:
            return None, False

        try:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-s",
                    "-m",
                    _EPOCH_IO_MODULE,
                    "read-epoch",
                    str(self._runtime_root),
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                close_fds=True,
                env=_bounded_helper_env(),
            )
        except OSError:
            return None, False

        try:
            wait_budget = max(0.0, deadline_mono - time.monotonic())
            try:
                returncode = proc.wait(timeout=wait_budget)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=0.02)
                except (subprocess.TimeoutExpired, OSError):
                    proc.poll()
                return None, False
            if returncode != 0 or proc.stdout is None:
                return None, False
            text = proc.stdout.read().decode("utf-8")
            if text == "ABSENT":
                return None, True
            lines = text.split("\n", 3)
            if len(lines) != 4:
                return None, False
            epoch_raw, active_raw, mode_raw, updated_at = lines
            epoch_val = parse_canonical_epoch_str(epoch_raw)
            if epoch_val is None or active_raw not in ("0", "1") or mode_raw not in _VALID_EPOCH_MODES:
                return None, False
            record = EpochFenceRecord(
                protocol_version=PROTOCOL_VERSION,
                executor_epoch=Epoch(epoch_val),
                active=active_raw == "1",
                mode=mode_raw,  # type: ignore[arg-type]
                updated_at=updated_at,
            )
            return record, True
        except (OSError, UnicodeDecodeError, ValueError, ValidationError):
            return None, False
        finally:
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except OSError:
                    pass

    def read(self) -> EpochFenceRecord | None:
        """Return the strictly highest valid epoch across ``isolation/epochs/`` and ``epoch.json``."""
        mirror: EpochFenceRecord | None = None
        try:
            raw = read_json_limited(
                self._path,
                max_bytes=EPOCH_FILE_MAX_BYTES,
                record_type="epoch_fence",
            )
        except FileNotFoundError:
            mirror = None
        else:
            mirror = self._schema.decode_value(raw)

        marker = self._read_highest_marker()
        if marker is None:
            return mirror
        if mirror is None:
            return marker
        return marker if _epoch_record_key(marker) >= _epoch_record_key(mirror) else mirror


# ---------------------------------------------------------------------------
# Slot Owner Tags & SlotLockTable (delegates all locking to SlotLeasePool)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SlotOwnerTag:
    """Structured process ownership tag stored inside ``worker-slot-<i>.lock``."""

    protocol_version: int
    phase: Literal["spawning", "active"]
    slot_index: Annotated[int, IntRange(min_value=0, max_value=255)]
    executor_epoch: Epoch
    owner_instance_id: InstanceId | None = None
    host_id: HostId | None = None
    boot_id: BootId | None = None
    pid_ns: Annotated[int, IntRange(min_value=1)] | None = None
    pid: Annotated[int, IntRange(min_value=1)] | None = None
    start_ticks: Annotated[int, IntRange(min_value=0)] | None = None
    binding_key: BindingKey | None = None


@dataclass(frozen=True, slots=True)
class SlotAssignmentRecord:
    """Durable parent-side handoff record ``worker-slot-<i>.assign.json`` for warm-worker reuse."""

    protocol_version: int
    phase: Literal["assigned", "idle"]
    slot_index: Annotated[int, IntRange(min_value=0, max_value=255)]
    executor_epoch: Epoch
    host_id: HostId
    boot_id: BootId
    pid_ns: Annotated[int, IntRange(min_value=1)]
    pid: Annotated[int, IntRange(min_value=1)]
    start_ticks: Annotated[int, IntRange(min_value=0)]
    binding_key: BindingKey | None = None
    request_id: RequestId | None = None
    tx_id: TxId | None = None


@dataclass(frozen=True, slots=True)
class SlotActiveRecord:
    """Atomic worker-side active-request record ``worker-slot-<i>.active.json`` (never truncates ``slot_fd``)."""

    protocol_version: int
    phase: Literal["active", "idle"]
    slot_index: Annotated[int, IntRange(min_value=0, max_value=255)]
    executor_epoch: Epoch
    host_id: HostId
    boot_id: BootId
    pid_ns: Annotated[int, IntRange(min_value=1)]
    pid: Annotated[int, IntRange(min_value=1)]
    start_ticks: Annotated[int, IntRange(min_value=0)]
    owner_instance_id: InstanceId | None = None
    binding_key: BindingKey | None = None
    request_id: RequestId | None = None
    tx_id: TxId | None = None


def _has_full_five_tuple(tag: SlotOwnerTag) -> bool:
    return (
        tag.host_id is not None
        and tag.boot_id is not None
        and tag.pid_ns is not None
        and tag.pid is not None
        and tag.start_ticks is not None
    )


def _matches_five_tuple(left: Any, right: Any) -> bool:
    return (
        left.host_id == right.host_id
        and left.boot_id == right.boot_id
        and left.pid_ns == right.pid_ns
        and left.pid == right.pid
        and left.start_ticks == right.start_ticks
    )


def _is_live_five_tuple_record(record: SlotActiveRecord | SlotAssignmentRecord) -> bool:
    status = observe_exact_process(
        record.pid,
        record.start_ticks,
        expected_boot_id=record.boot_id.value,
        expected_pid_ns_inode=record.pid_ns,
        expected_host_id=record.host_id.value,
    )
    return status.state == "alive"


def encode_slot_tag(tag: SlotOwnerTag, *, codec: SchemaCodec | None = None) -> bytes:
    """Encode a ``SlotOwnerTag`` into bounded canonical UTF-8 JSON bytes."""
    active_codec = _DEFAULT_CODEC if codec is None else codec
    return active_codec.encode_bytes(SlotOwnerTag, tag, max_bytes=SLOT_TAG_MAX_BYTES)


def decode_slot_tag(raw: bytes, *, codec: SchemaCodec | None = None) -> SlotOwnerTag | None:
    """Decode a ``SlotOwnerTag``; return ``None`` on empty, oversized, or corrupt bytes."""
    if not raw or len(raw) > SLOT_TAG_MAX_BYTES:
        return None
    active_codec = _DEFAULT_CODEC if codec is None else codec
    try:
        tag = active_codec.decode_bytes(SlotOwnerTag, raw, max_bytes=SLOT_TAG_MAX_BYTES)
    except CodecError:
        return None
    if tag.protocol_version != PROTOCOL_VERSION:
        return None
    return tag


class SlotLockTable:
    """Cross-restart worker slot table backed exclusively by ``..storage.locks.SlotLeasePool``."""

    def __init__(
        self,
        runtime_root: Path,
        *,
        capacity: int = WORKER_SLOT_CAPACITY,
        codec: SchemaCodec | None = None,
    ) -> None:
        if type(capacity) is not int or capacity < 1:
            raise ValueError(f"capacity must be a positive int, got {capacity!r}")
        self._runtime_root = Path(runtime_root)
        self._slot_dir = self._runtime_root / _ISOLATION_DIRNAME
        self._capacity = capacity
        self._pool = SlotLeasePool(self._slot_dir, capacity, prefix=_SLOT_PREFIX)
        self._codec = _DEFAULT_CODEC if codec is None else codec
        self._assign_schema = self._codec.compile(SlotAssignmentRecord)
        self._active_schema = self._codec.compile(SlotActiveRecord)
        self._assign_helper: subprocess.Popen[bytes] | None = None
        self._assign_helper_env: dict[str, str] | None = None
        self._retired_assign_helpers: list[subprocess.Popen[bytes]] = []

    def _reap_retired_assign_helpers(self, *, deadline_mono: float | None = None) -> None:
        still_alive: list[subprocess.Popen[bytes]] = []
        for proc in self._retired_assign_helpers:
            if proc.poll() is not None:
                continue
            if deadline_mono is not None:
                remaining = deadline_mono - time.monotonic()
                if remaining > 0.0:
                    try:
                        proc.wait(timeout=remaining)
                        continue
                    except (subprocess.TimeoutExpired, OSError):
                        if proc.poll() is not None:
                            continue
            still_alive.append(proc)
        self._retired_assign_helpers = still_alive

    def close(self, *, deadline_mono: float | None = None) -> None:
        """Close and reap any persistent bounded slot-assignment helper subprocess within a single deadline."""
        eff_deadline = deadline_mono if deadline_mono is not None else (time.monotonic() + 0.05)
        self._kill_assign_helper(deadline_mono=eff_deadline)
        self._reap_retired_assign_helpers(deadline_mono=eff_deadline)

    def _kill_assign_helper(self, *, deadline_mono: float | None = None) -> None:
        self._reap_retired_assign_helpers()
        proc = self._assign_helper
        self._assign_helper = None
        self._assign_helper_env = None
        if proc is None:
            return
        for stream in (proc.stdin, proc.stdout):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        if proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
            wait_budget = 0.05 if deadline_mono is None else min(0.05, max(0.0, deadline_mono - time.monotonic()))
            if wait_budget > 0.0:
                try:
                    proc.wait(timeout=wait_budget)
                except (subprocess.TimeoutExpired, OSError):
                    pass
            if proc.poll() is None:
                self._retired_assign_helpers.append(proc)

    def _ensure_assign_helper(self, child_env: dict[str, str]) -> subprocess.Popen[bytes] | None:
        self._reap_retired_assign_helpers()
        if self._retired_assign_helpers:
            return None
        if (
            self._assign_helper is not None
            and self._assign_helper.poll() is None
            and self._assign_helper_env == child_env
        ):
            return self._assign_helper
        self._kill_assign_helper()
        if self._retired_assign_helpers:
            return None
        try:
            proc = subprocess.Popen(
                [sys.executable, "-s", "-m", _EPOCH_IO_MODULE, "serve-assign"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
                close_fds=True,
                env=child_env,
            )
        except OSError:
            return None
        if proc.stdin is None or proc.stdout is None:
            self._assign_helper = proc
            self._kill_assign_helper()
            return None
        try:
            os.set_blocking(proc.stdin.fileno(), False)
            os.set_blocking(proc.stdout.fileno(), False)
        except OSError:
            self._assign_helper = proc
            self._kill_assign_helper()
            return None
        self._assign_helper = proc
        self._assign_helper_env = child_env
        return proc

    @property
    def capacity(self) -> int:
        """Maximum number of physical worker slots managed by this table."""
        return self._capacity

    @property
    def slot_dir(self) -> Path:
        """Directory holding ``worker-slot-{0..capacity-1}.lock`` files."""
        return self._slot_dir

    def slot_path(self, slot_index: int) -> Path:
        """Return lock file path for ``slot_index`` after bounds validation."""
        if type(slot_index) is not int or slot_index < 0 or slot_index >= self._capacity:
            raise ValueError(f"slot_index must be an int in [0, {self._capacity - 1}], got {slot_index!r}")
        return self._slot_dir / f"{_SLOT_PREFIX}-{slot_index}.lock"

    def slot_assignment_path(self, slot_index: int) -> Path:
        """Return durable handoff assignment file path for ``slot_index``."""
        if type(slot_index) is not int or slot_index < 0 or slot_index >= self._capacity:
            raise ValueError(f"slot_index must be an int in [0, {self._capacity - 1}], got {slot_index!r}")
        return self._slot_dir / f"{_SLOT_PREFIX}-{slot_index}{_SLOT_ASSIGN_SUFFIX}"

    def slot_active_path(self, slot_index: int) -> Path:
        """Return atomic worker-active record path for ``slot_index``."""
        if type(slot_index) is not int or slot_index < 0 or slot_index >= self._capacity:
            raise ValueError(f"slot_index must be an int in [0, {self._capacity - 1}], got {slot_index!r}")
        return self._slot_dir / f"{_SLOT_PREFIX}-{slot_index}{_SLOT_ACTIVE_SUFFIX}"

    def ensure_all_slot_files(self) -> None:
        """Pre-create and durably fsync all slot lock files outside shutdown critical paths."""
        ensure_directory(self._slot_dir, mode=0o700, private=False, sync_parent=True)
        for slot_index in range(self._capacity):
            ensure_lock_file(self.slot_path(slot_index), mode=0o600, private=False)

    def ensure_slot_file_bounded(self, slot_index: int, *, deadline_mono: float) -> bool:
        """Create and fsync ``worker-slot-<i>.lock`` without blocking the caller past ``deadline_mono``."""
        target = self.slot_path(slot_index)
        remaining = deadline_mono - time.monotonic()
        if remaining <= 0.0:
            return False
        try:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-s",
                    "-m",
                    _EPOCH_IO_MODULE,
                    "ensure-slot-lock",
                    str(target),
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
                env=_bounded_helper_env(),
            )
        except OSError:
            return False

        wait_budget = max(0.0, deadline_mono - time.monotonic())
        try:
            returncode = proc.wait(timeout=wait_budget)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=0.02)
            except (subprocess.TimeoutExpired, OSError):
                proc.poll()
            return False
        except OSError:
            return False
        return returncode == 0

    def write_slot_assignment(self, record: SlotAssignmentRecord) -> None:
        """Durably write ``worker-slot-<i>.assign.json`` before sending a request frame."""
        path = self.slot_assignment_path(record.slot_index)
        encoded_obj = self._assign_schema.encode_value(record)
        atomic_replace_json(
            path,
            encoded_obj,
            max_bytes=SLOT_TAG_MAX_BYTES,
            mode=0o600,
        )

    def write_slot_assignment_bounded(self, record: SlotAssignmentRecord, *, deadline_mono: float) -> bool:
        """Durably write ``worker-slot-<i>.assign.json`` without blocking the caller past ``deadline_mono``."""
        target = self.slot_assignment_path(record.slot_index)
        target_str = str(target)
        encoded = self._codec.encode_bytes(SlotAssignmentRecord, record, max_bytes=SLOT_TAG_MAX_BYTES).decode("utf-8")
        if time.monotonic() >= deadline_mono:
            return False
        self._reap_retired_assign_helpers()
        if self._retired_assign_helpers:
            return False
        child_env = _bounded_helper_env()
        if "\t" not in target_str and "\n" not in target_str and "\n" not in encoded:
            proc = self._ensure_assign_helper(child_env)
            if proc is not None and proc.stdin is not None and proc.stdout is not None:
                in_fd = proc.stdin.fileno()
                out_fd = proc.stdout.fileno()
                wire = f"{target_str}\t{encoded}\n".encode()
                view = memoryview(wire)
                sent = 0
                w_poller = select.poll()
                w_poller.register(in_fd, select.POLLOUT | select.POLLERR | select.POLLHUP)
                while sent < len(wire):
                    remaining = deadline_mono - time.monotonic()
                    if remaining <= 0.0:
                        self._kill_assign_helper()
                        return False
                    try:
                        ready = w_poller.poll(max(0, int(math.ceil(remaining * 1000.0))))
                    except InterruptedError:
                        continue
                    if not ready:
                        self._kill_assign_helper()
                        return False
                    try:
                        n = os.write(in_fd, view[sent:])
                    except BlockingIOError:
                        continue
                    except OSError:
                        self._kill_assign_helper()
                        return False
                    if n <= 0:
                        self._kill_assign_helper()
                        return False
                    sent += n
                buf = bytearray()
                r_poller = select.poll()
                r_poller.register(out_fd, select.POLLIN | select.POLLERR | select.POLLHUP)
                while b"\n" not in buf:
                    remaining = deadline_mono - time.monotonic()
                    if remaining <= 0.0:
                        self._kill_assign_helper()
                        return False
                    try:
                        ready = r_poller.poll(max(0, int(math.ceil(remaining * 1000.0))))
                    except InterruptedError:
                        continue
                    if not ready:
                        self._kill_assign_helper()
                        return False
                    try:
                        chunk = os.read(out_fd, 64)
                    except BlockingIOError:
                        continue
                    except OSError:
                        self._kill_assign_helper()
                        return False
                    if not chunk:
                        self._kill_assign_helper()
                        return False
                    buf.extend(chunk)
                    if len(buf) > 64:
                        self._kill_assign_helper()
                        return False
                if bytes(buf) == b"OK\n":
                    return True
                self._kill_assign_helper()
                return False
        self._reap_retired_assign_helpers()
        if self._retired_assign_helpers:
            return False
        remaining = deadline_mono - time.monotonic()
        if remaining <= 0.0:
            return False
        try:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-s",
                    "-m",
                    _EPOCH_IO_MODULE,
                    "write-assign",
                    target_str,
                    encoded,
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
                env=child_env,
            )
        except OSError:
            return False

        wait_budget = max(0.0, deadline_mono - time.monotonic())
        try:
            returncode = proc.wait(timeout=wait_budget)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=0.02)
            except (subprocess.TimeoutExpired, OSError):
                pass
            if proc.poll() is None:
                self._retired_assign_helpers.append(proc)
            return False
        except OSError:
            if proc.poll() is None:
                self._retired_assign_helpers.append(proc)
            return False
        return returncode == 0

    def read_slot_assignment(self, slot_index: int) -> SlotAssignmentRecord | None:
        """Read and validate ``worker-slot-<i>.assign.json``; return ``None`` if absent or invalid."""
        path = self.slot_assignment_path(slot_index)
        try:
            raw = read_json_limited(
                path,
                max_bytes=SLOT_TAG_MAX_BYTES,
                record_type="slot_assignment",
            )
            record: SlotAssignmentRecord = self._assign_schema.decode_value(raw)
        except (
            FileNotFoundError,
            CodecError,
            StrictJsonError,
            RecordSizeError,
            SymlinkRejectedError,
            InvalidFileTypeError,
            OSError,
        ):
            return None
        if record.protocol_version != PROTOCOL_VERSION or record.slot_index != slot_index:
            return None
        return record

    def clear_slot_assignment(self, slot_index: int) -> None:
        """Best-effort removal of ``worker-slot-<i>.assign.json`` after a slot is freed."""
        path = self.slot_assignment_path(slot_index)
        try:
            os.unlink(path)
        except OSError:
            pass

    def write_slot_active(self, record: SlotActiveRecord) -> None:
        """Atomically write ``worker-slot-<i>.active.json`` without truncating ``slot_fd``."""
        path = self.slot_active_path(record.slot_index)
        encoded_obj = self._active_schema.encode_value(record)
        atomic_replace_json(
            path,
            encoded_obj,
            max_bytes=SLOT_TAG_MAX_BYTES,
            mode=0o600,
        )

    def read_slot_active(self, slot_index: int) -> SlotActiveRecord | None:
        """Read and validate ``worker-slot-<i>.active.json``; return ``None`` if absent or invalid."""
        path = self.slot_active_path(slot_index)
        try:
            raw = read_json_limited(
                path,
                max_bytes=SLOT_TAG_MAX_BYTES,
                record_type="slot_active",
            )
            record: SlotActiveRecord = self._active_schema.decode_value(raw)
        except (
            FileNotFoundError,
            CodecError,
            StrictJsonError,
            RecordSizeError,
            SymlinkRejectedError,
            InvalidFileTypeError,
            OSError,
        ):
            return None
        if record.protocol_version != PROTOCOL_VERSION or record.slot_index != slot_index:
            return None
        return record

    def clear_slot_active(self, slot_index: int) -> None:
        """Best-effort removal of ``worker-slot-<i>.active.json`` after a slot is freed."""
        path = self.slot_active_path(slot_index)
        try:
            os.unlink(path)
        except OSError:
            pass

    def _resolve_slot_tag_bytes(
        self,
        slot_index: int,
        raw_tag: bytes,
        *,
        include_assignment: bool,
    ) -> bytes:
        tag = decode_slot_tag(raw_tag, codec=self._codec)
        if tag is None and self._pool.is_slot_occupied(slot_index):
            for _ in range(_TAG_READ_RETRIES):
                retry_raw = self._pool.read_slot_tag(slot_index)
                if retry_raw is None:
                    continue
                raw_tag = retry_raw
                tag = decode_slot_tag(raw_tag, codec=self._codec)
                if tag is not None:
                    break

        active = self.read_slot_active(slot_index)
        assign = self.read_slot_assignment(slot_index) if include_assignment else None

        if tag is not None and _has_full_five_tuple(tag):
            if active is not None and (
                not _matches_five_tuple(active, tag) or active.executor_epoch.value < tag.executor_epoch.value
            ):
                active = None
            if assign is not None and (
                not _matches_five_tuple(assign, tag) or assign.executor_epoch.value < tag.executor_epoch.value
            ):
                assign = None
            if active is None and assign is None:
                return raw_tag
            host_id = tag.host_id
            boot_id = tag.boot_id
            pid_ns = tag.pid_ns
            pid = tag.pid
            start_ticks = tag.start_ticks
            owner_instance_id = (
                active.owner_instance_id
                if (active is not None and active.owner_instance_id is not None)
                else tag.owner_instance_id
            )
        else:
            if active is not None and not _is_live_five_tuple_record(active):
                active = None
            if assign is not None and not _is_live_five_tuple_record(assign):
                assign = None
            if active is not None and assign is not None and not _matches_five_tuple(active, assign):
                return raw_tag
            src = assign if assign is not None else active
            if src is None:
                return raw_tag
            host_id = src.host_id
            boot_id = src.boot_id
            pid_ns = src.pid_ns
            pid = src.pid
            start_ticks = src.start_ticks
            owner_instance_id = (
                active.owner_instance_id
                if (active is not None and active.owner_instance_id is not None)
                else (None if tag is None else tag.owner_instance_id)
            )

        if active is not None and assign is None:
            resolved_epoch = active.executor_epoch
            resolved_binding = active.binding_key if active.phase == "active" else None
        elif assign is not None and active is None:
            resolved_epoch = assign.executor_epoch
            resolved_binding = assign.binding_key if assign.phase == "assigned" else None
        else:
            assert active is not None and assign is not None
            if assign.executor_epoch.value > active.executor_epoch.value:
                resolved_epoch = assign.executor_epoch
                resolved_binding = assign.binding_key if assign.phase == "assigned" else None
            elif active.executor_epoch.value > assign.executor_epoch.value:
                resolved_epoch = active.executor_epoch
                resolved_binding = active.binding_key if active.phase == "active" else None
            else:
                resolved_epoch = active.executor_epoch
                if assign.phase == "assigned" and assign.binding_key is not None:
                    if (
                        active.phase == "idle"
                        and active.request_id is not None
                        and active.request_id == assign.request_id
                        and active.tx_id == assign.tx_id
                    ):
                        resolved_binding = None
                    else:
                        resolved_binding = assign.binding_key
                elif active.phase == "active" and active.binding_key is not None:
                    resolved_binding = active.binding_key
                else:
                    resolved_binding = None

        merged = SlotOwnerTag(
            protocol_version=PROTOCOL_VERSION,
            phase="active",
            slot_index=slot_index,
            executor_epoch=resolved_epoch,
            owner_instance_id=owner_instance_id,
            host_id=host_id,
            boot_id=boot_id,
            pid_ns=pid_ns,
            pid=pid,
            start_ticks=start_ticks,
            binding_key=resolved_binding,
        )
        return encode_slot_tag(merged, codec=self._codec)

    def is_slot_occupied(self, slot_index: int) -> bool:
        """Return True iff ``slot_index`` currently holds an exclusive slot lease."""
        return self._pool.is_slot_occupied(slot_index)

    def read_slot_tag(self, slot_index: int) -> bytes | None:
        """Return reconciled owner tag for an occupied slot, or ``None`` if free/missing."""
        raw_tag = self._pool.read_slot_tag(slot_index)
        if raw_tag is None:
            return None
        return self._resolve_slot_tag_bytes(slot_index, raw_tag, include_assignment=False)

    def resolve_slot_info(self, slot_index: int) -> OccupiedSlotInfo | None:
        """Re-probe one occupied slot and reconcile ``slot_fd``, ``active.json``, and ``assign.json``."""
        if not self._pool.is_slot_occupied(slot_index):
            return None
        raw_tag = self._pool.read_slot_tag(slot_index)
        if raw_tag is None:
            if not self._pool.is_slot_occupied(slot_index):
                return None
            raw_tag = b""
        return OccupiedSlotInfo(
            slot_index=slot_index,
            raw_tag=self._resolve_slot_tag_bytes(slot_index, raw_tag, include_assignment=True),
        )

    def probe_all_slots(self, owned_slots: Mapping[int, int]) -> dict[int, OccupiedSlotInfo | None]:
        """Probe ``0..capacity-1`` and report every non-owned occupied slot (fail-closed)."""
        result: dict[int, OccupiedSlotInfo | None] = {}
        for slot_index in range(self._capacity):
            if not self._pool.is_slot_occupied(slot_index):
                result[slot_index] = None
                continue
            raw_tag = self._pool.read_slot_tag(slot_index)
            if raw_tag is None:
                if not self._pool.is_slot_occupied(slot_index):
                    result[slot_index] = None
                    continue
                raw_tag = b""
            owned_pid = owned_slots.get(slot_index)
            if owned_pid is not None:
                tag = decode_slot_tag(raw_tag)
                if tag is not None and tag.pid == owned_pid:
                    result[slot_index] = None
                    continue
            result[slot_index] = OccupiedSlotInfo(
                slot_index=slot_index,
                raw_tag=self._resolve_slot_tag_bytes(slot_index, raw_tag, include_assignment=True),
            )
        return result

    def try_acquire_any_free_slot(self, *, initial_tag: bytes) -> tuple[int, int] | None:
        """Acquire any available slot via ``SlotLeasePool`` and return ``(slot_index, slot_fd)``."""
        return self._pool.try_acquire_inheritable(owner_tag=initial_tag, create=True)

    def try_acquire_free_slot(
        self,
        slot_index: int,
        *,
        initial_tag: bytes,
        deadline_mono: float | None = None,
    ) -> int | None:
        """Acquire ``slot_index`` via ``SlotLeasePool`` without holding unrelated locks after return."""
        if type(slot_index) is not int or slot_index < 0 or slot_index >= self._capacity:
            raise ValueError(f"slot_index must be an int in [0, {self._capacity - 1}], got {slot_index!r}")
        if deadline_mono is not None and time.monotonic() >= deadline_mono:
            raise TimeoutError("Deadline expired before slot acquisition")
        if self._pool.is_slot_occupied(slot_index):
            return None

        create_in_process = deadline_mono is None
        if deadline_mono is not None:
            try:
                os.lstat(self.slot_path(slot_index))
            except FileNotFoundError:
                if not self.ensure_slot_file_bounded(slot_index, deadline_mono=deadline_mono):
                    raise TimeoutError(
                        "Slot lock file creation did not finish before deadline; slot not acquired"
                    ) from None
                if time.monotonic() >= deadline_mono:
                    raise TimeoutError("Deadline expired after slot lock file creation; slot not acquired")

        stashed_fds: list[int] = []
        target_fd: int | None = None
        try:
            while True:
                if deadline_mono is not None and time.monotonic() >= deadline_mono:
                    raise TimeoutError("Deadline expired during slot acquisition; slot not acquired")
                acquired = self._pool.try_acquire_inheritable(owner_tag=b"", create=create_in_process)
                if acquired is None:
                    if deadline_mono is not None and not self._pool.is_slot_occupied(slot_index):
                        raise TimeoutError("Slot lock file unavailable before deadline; slot not acquired")
                    return None
                got_index, got_fd = acquired
                if got_index == slot_index:
                    target_fd = got_fd
                    break
                stashed_fds.append(got_fd)
                if got_index > slot_index:
                    if deadline_mono is not None and not self._pool.is_slot_occupied(slot_index):
                        raise TimeoutError("Slot lock file unavailable before deadline; slot not acquired")
                    return None
            try:
                self._pool.write_tag(target_fd, initial_tag)
            except BaseException:
                os.close(target_fd)
                target_fd = None
                raise
            return target_fd
        finally:
            for fd in stashed_fds:
                try:
                    os.close(fd)
                except OSError:
                    pass

    def update_slot_tag(self, slot_fd: int, tag: bytes) -> None:
        """Overwrite the owner tag on an already-acquired inheritable slot descriptor."""
        self._pool.write_tag(slot_fd, tag)

    def terminate_foreign_slot(self, slot_index: int, *, sig: int = signal.SIGKILL) -> bool:
        """Signal a foreign slot occupant only after exact 5-tuple identity verification."""
        if type(slot_index) is not int or slot_index < 0 or slot_index >= self._capacity:
            raise ValueError(f"slot_index must be an int in [0, {self._capacity - 1}], got {slot_index!r}")
        raw_tag = self._pool.read_slot_tag(slot_index)
        if not raw_tag:
            return False
        tag = decode_slot_tag(raw_tag)
        if (
            tag is None
            or tag.host_id is None
            or tag.boot_id is None
            or tag.pid_ns is None
            or tag.pid is None
            or tag.start_ticks is None
        ):
            return False
        status = observe_exact_process(
            tag.pid,
            tag.start_ticks,
            expected_boot_id=tag.boot_id.value,
            expected_pid_ns_inode=tag.pid_ns,
            expected_host_id=tag.host_id.value,
        )
        if status.state != "alive":
            return False
        outcome = signal_exact_process(
            tag.pid,
            tag.start_ticks,
            sig,
            expected_boot_id=tag.boot_id.value,
            expected_pid_ns_inode=tag.pid_ns,
            expected_host_id=tag.host_id.value,
        )
        return outcome == "delivered"


# ---------------------------------------------------------------------------
# 11-Field Response Identity Verification
# ---------------------------------------------------------------------------


_AUTHORITY_STALE_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "runtime_id",
        "executor_epoch",
        "binding_key",
        "registry_revision",
    }
)


def _is_strict_int(value: Any) -> bool:
    return type(value) is int


def _verify_raw_response_identity(
    raw: Mapping[str, Any],
    *,
    expected_envelope: RequestEnvelope[Any],
    expected_slot_index: int | None,
    expected_worker_pid: int,
    expected_worker_start_ticks: int,
) -> None:
    """Verify all 11 echoed identity fields on a decoded JSON dict before payload decoding."""
    mismatched: list[str] = []

    if not _is_strict_int(raw.get("protocol_version")) or raw.get("protocol_version") != PROTOCOL_VERSION:
        mismatched.append("protocol_version")
    if raw.get("runtime_id") != expected_envelope.runtime_id.value:
        mismatched.append("runtime_id")
    if not _is_strict_int(raw.get("executor_epoch")) or raw.get("executor_epoch") != (
        expected_envelope.executor_epoch.value
    ):
        mismatched.append("executor_epoch")
    if raw.get("request_id") != expected_envelope.request_id.value:
        mismatched.append("request_id")
    if raw.get("tx_id") != expected_envelope.tx_id.value:
        mismatched.append("tx_id")
    if raw.get("operation_kind") != expected_envelope.operation_kind.value:
        mismatched.append("operation_kind")

    raw_bk = raw.get("binding_key")
    expected_bk = expected_envelope.binding_key
    if (
        type(raw_bk) is not dict
        or set(raw_bk.keys()) != {"runtime_id", "project_id", "binding_gen"}
        or raw_bk.get("runtime_id") != expected_bk.runtime_id.value
        or raw_bk.get("project_id") != expected_bk.project_id.value
        or raw_bk.get("binding_gen") != expected_bk.binding_gen.value
    ):
        mismatched.append("binding_key")

    if not _is_strict_int(raw.get("registry_revision")) or raw.get("registry_revision") != (
        expected_envelope.registry_revision.value
    ):
        mismatched.append("registry_revision")

    raw_slot = raw.get("worker_slot")
    if expected_slot_index is None:
        if raw_slot is not None:
            mismatched.append("slot_index")
    elif not _is_strict_int(raw_slot) or raw_slot != expected_slot_index:
        mismatched.append("slot_index")

    if not _is_strict_int(raw.get("worker_pid")) or raw.get("worker_pid") != expected_worker_pid:
        mismatched.append("worker_pid")

    if not _is_strict_int(raw.get("worker_start_ticks")) or raw.get("worker_start_ticks") != (
        expected_worker_start_ticks
    ):
        mismatched.append("worker_start_ticks")

    if mismatched:
        authority_stale = any(field in _AUTHORITY_STALE_FIELDS for field in mismatched)
        raise IdentityMismatchError(
            f"Response identity mismatch on fields {tuple(mismatched)!r}",
            authority_stale=authority_stale,
            mismatched_fields=tuple(mismatched),
        )


def verify_response_identity(
    response: ResponseEnvelope[Any],
    *,
    expected_envelope: RequestEnvelope[Any],
    expected_slot_index: int | None,
    expected_worker_pid: int,
    expected_worker_start_ticks: int,
) -> None:
    """Verify all 11 echoed identity fields on a typed ``ResponseEnvelope``."""
    mismatched: list[str] = []

    if type(response.protocol_version) is not int or response.protocol_version != PROTOCOL_VERSION:
        mismatched.append("protocol_version")
    if response.runtime_id != expected_envelope.runtime_id:
        mismatched.append("runtime_id")
    if response.executor_epoch != expected_envelope.executor_epoch:
        mismatched.append("executor_epoch")
    if response.request_id != expected_envelope.request_id:
        mismatched.append("request_id")
    if response.tx_id != expected_envelope.tx_id:
        mismatched.append("tx_id")
    if response.operation_kind is not expected_envelope.operation_kind:
        mismatched.append("operation_kind")
    if response.binding_key != expected_envelope.binding_key:
        mismatched.append("binding_key")
    if response.registry_revision != expected_envelope.registry_revision:
        mismatched.append("registry_revision")
    if expected_slot_index is None:
        if response.worker_slot is not None:
            mismatched.append("slot_index")
    elif type(response.worker_slot) is not int or response.worker_slot != expected_slot_index:
        mismatched.append("slot_index")
    if type(response.worker_pid) is not int or response.worker_pid != expected_worker_pid:
        mismatched.append("worker_pid")
    if type(response.worker_start_ticks) is not int or response.worker_start_ticks != expected_worker_start_ticks:
        mismatched.append("worker_start_ticks")

    if mismatched:
        authority_stale = any(field in _AUTHORITY_STALE_FIELDS for field in mismatched)
        raise IdentityMismatchError(
            f"Response identity mismatch on fields {tuple(mismatched)!r}",
            authority_stale=authority_stale,
            mismatched_fields=tuple(mismatched),
        )


# ---------------------------------------------------------------------------
# Single-Slot WorkerSandbox State Machine
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _InFlightRequest:
    envelope: RequestEnvelope[Any]
    contract: OperationContract
    is_mutating: bool
    max_res_frame_bytes: int
    sent_at_mono: float


def _safe_close_fd(fd: int | None) -> None:
    if fd is None:
        return
    try:
        os.close(fd)
    except OSError:
        pass


def _safe_close_socket(sock: socket.socket | None) -> None:
    if sock is None:
        return
    try:
        sock.close()
    except OSError:
        pass


class WorkerSandbox:
    """Manages one physical worker slot (``0..capacity-1``) with zero-gap ``slot_fd`` handoff."""

    def __init__(
        self,
        slot_index: int,
        runtime_root: Path,
        slot_table: SlotLockTable,
        *,
        worker_command_builder: WorkerCommandBuilder | None = None,
        codec: SchemaCodec | None = None,
        overdue_seconds: float = DEFAULT_OVERDUE_SECONDS,
    ) -> None:
        if type(slot_index) is not int or slot_index < 0 or slot_index >= slot_table.capacity:
            raise ValueError(f"slot_index must be an int in [0, {slot_table.capacity - 1}], got {slot_index!r}")
        if type(overdue_seconds) is bool or not isinstance(overdue_seconds, (int, float)) or overdue_seconds <= 0.0:
            raise ValueError(f"overdue_seconds must be a positive finite number, got {overdue_seconds!r}")
        self._slot_index = slot_index
        self._runtime_root = Path(runtime_root)
        self._slot_table = slot_table
        self._command_builder: WorkerCommandBuilder = (
            default_worker_command_builder if worker_command_builder is None else worker_command_builder
        )
        self._codec = _DEFAULT_CODEC if codec is None else codec
        self._overdue_seconds = float(overdue_seconds)

        self._state = SlotState.FREE
        self._foreign_info: OccupiedSlotInfo | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._sock: socket.socket | None = None
        self._reader: FrameReader | None = None
        self._writer: FrameWriter = FrameWriter()
        self._in_flight: _InFlightRequest | None = None
        self._pending_event: PortEvent[Any] | None = None
        self._send_deadline_mono: float | None = None

        self._worker_epoch: Epoch | None = None
        self._worker_scope: ProcessScope | None = None
        self._worker_pid: int | None = None
        self._worker_start_ticks: int | None = None

    @property
    def slot_index(self) -> int:
        """Physical slot index managed by this sandbox."""
        return self._slot_index

    @property
    def state(self) -> SlotState:
        """Current slot lifecycle state."""
        return self._state

    @property
    def worker_pid(self) -> int | None:
        """Observed child worker PID while occupied, else ``None``."""
        return self._worker_pid

    @property
    def worker_start_ticks(self) -> int | None:
        """Observed ``/proc/<pid>/stat`` start ticks while occupied, else ``None``."""
        return self._worker_start_ticks

    @property
    def worker_epoch(self) -> Epoch | None:
        """Executor epoch assigned to the active worker process."""
        return self._worker_epoch

    @property
    def foreign_info(self) -> OccupiedSlotInfo | None:
        """Raw occupied-slot snapshot when in ``FOREIGN_OCCUPIED``."""
        return self._foreign_info

    @property
    def in_flight_binding(self) -> BindingKey | None:
        """Binding key of the current in-flight request, if any."""
        return None if self._in_flight is None else self._in_flight.envelope.binding_key

    @property
    def has_pending_event(self) -> bool:
        """Return True iff a completed/error ``PortEvent`` awaits ``poll()`` delivery."""
        return self._pending_event is not None

    def mark_foreign_occupied(self, info: OccupiedSlotInfo) -> None:
        """Record this slot as occupied by a non-owned process across restart."""
        self._state = SlotState.FOREIGN_OCCUPIED
        self._foreign_info = info

    def spawn(
        self,
        *,
        executor_epoch: Epoch,
        owner_instance_id: InstanceId | None = None,
        binding_key: BindingKey | None = None,
        env: Mapping[str, str] | None = None,
        deadline_mono: float | None = None,
    ) -> bool:
        """Spawn a pool worker into this ``FREE`` slot with zero-gap ``slot_fd`` inheritance."""
        if self._state is not SlotState.FREE:
            raise RuntimeError(f"Cannot spawn worker in slot {self._slot_index} while in state {self._state.value!r}")

        initial_tag = SlotOwnerTag(
            protocol_version=PROTOCOL_VERSION,
            phase="spawning",
            slot_index=self._slot_index,
            executor_epoch=executor_epoch,
            owner_instance_id=owner_instance_id,
            binding_key=binding_key,
        )
        slot_fd = self._slot_table.try_acquire_free_slot(
            self._slot_index,
            initial_tag=encode_slot_tag(initial_tag, codec=self._codec),
            deadline_mono=deadline_mono,
        )
        if slot_fd is None:
            raw_tag = self._slot_table.read_slot_tag(self._slot_index)
            self._foreign_info = OccupiedSlotInfo(
                slot_index=self._slot_index,
                raw_tag=b"" if raw_tag is None else raw_tag,
            )
            self._state = SlotState.FOREIGN_OCCUPIED
            return False

        parent_sock: socket.socket | None = None
        child_sock: socket.socket | None = None
        proc: subprocess.Popen[bytes] | None = None
        spawned_ok = False
        try:
            if deadline_mono is not None and time.monotonic() >= deadline_mono:
                raise TimeoutError("Deadline expired after slot lock acquisition; worker not spawned")
            parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
            parent_sock.setblocking(False)
            os.set_inheritable(parent_sock.fileno(), False)
            os.set_inheritable(child_sock.fileno(), True)
            os.set_inheritable(slot_fd, True)

            cmd = list(self._command_builder(self._runtime_root, child_sock.fileno(), slot_fd, self._slot_index))
            proc = subprocess.Popen(
                cmd,
                pass_fds=(child_sock.fileno(), slot_fd),
                close_fds=True,
                env=None if env is None else dict(env),
            )

            scope = current_process_scope()
            observed = observe_process_identity(proc.pid)
            start_ticks = observed.stat.start_time_ticks if observed.state == "present" and observed.stat else None

            active_tag = SlotOwnerTag(
                protocol_version=PROTOCOL_VERSION,
                phase="active",
                slot_index=self._slot_index,
                executor_epoch=executor_epoch,
                owner_instance_id=owner_instance_id,
                host_id=HostId(scope.host_id),
                boot_id=BootId(scope.boot_id),
                pid_ns=scope.pid_ns_inode,
                pid=proc.pid,
                start_ticks=start_ticks,
                binding_key=binding_key,
            )
            self._slot_table.update_slot_tag(slot_fd, encode_slot_tag(active_tag, codec=self._codec))

            self._proc = proc
            self._sock = parent_sock
            parent_sock = None
            self._writer = FrameWriter()
            self._reader = None
            self._in_flight = None
            self._pending_event = None
            self._foreign_info = None
            self._worker_epoch = executor_epoch
            self._worker_scope = scope
            self._worker_pid = proc.pid
            self._worker_start_ticks = start_ticks
            if start_ticks is None or proc.poll() is not None:
                self._abort_to_draining(send_kill=False)
                self._try_reap_to_free()
            else:
                self._state = SlotState.WARM_IDLE
            spawned_ok = True
            return True
        finally:
            _safe_close_socket(child_sock)
            _safe_close_fd(slot_fd)
            if not spawned_ok:
                _safe_close_socket(parent_sock)
                if proc is not None and proc.poll() is None:
                    self._proc = proc
                    self._worker_pid = proc.pid
                    self._state = SlotState.DRAINING_EXIT
                    self._try_reap_to_free()

    def send_request(
        self,
        envelope: RequestEnvelope[Any],
        *,
        contract: OperationContract,
        now_mono: float | None = None,
        deadline_mono: float | None = None,
    ) -> None:
        """Encode and enqueue one ``RequestEnvelope`` onto a ``WARM_IDLE`` worker slot."""
        if self._state is not SlotState.WARM_IDLE or self._sock is None or self._proc is None:
            raise RuntimeError(f"Slot {self._slot_index} is not WARM_IDLE (state={self._state.value!r})")
        if envelope.protocol_version != PROTOCOL_VERSION:
            raise ValueError(f"envelope.protocol_version must be {PROTOCOL_VERSION}, got {envelope.protocol_version!r}")
        if envelope.operation_kind is not contract.kind:
            raise ValueError(f"envelope.operation_kind {envelope.operation_kind!r} != contract.kind {contract.kind!r}")

        now = time.monotonic() if now_mono is None else now_mono
        self._codec.encode_bytes(
            contract.request_payload_type,
            envelope.payload,
            max_bytes=contract.max_request_bytes,
        )
        req_limit = max_request_frame_bytes(contract)
        res_limit = max_response_frame_bytes(contract)
        encoded = self._codec.encode_bytes(
            RequestEnvelope[contract.request_payload_type],  # type: ignore[valid-type]
            envelope,
            max_bytes=req_limit,
        )

        # Durably record slot assignment before sending the frame so restart during handoff attributes correctly.
        if self._worker_scope is not None and self._worker_pid is not None and self._worker_start_ticks is not None:
            assign_record = SlotAssignmentRecord(
                protocol_version=PROTOCOL_VERSION,
                phase="assigned",
                slot_index=self._slot_index,
                executor_epoch=envelope.executor_epoch,
                host_id=HostId(self._worker_scope.host_id),
                boot_id=BootId(self._worker_scope.boot_id),
                pid_ns=self._worker_scope.pid_ns_inode,
                pid=self._worker_pid,
                start_ticks=self._worker_start_ticks,
                binding_key=envelope.binding_key,
                request_id=envelope.request_id,
                tx_id=envelope.tx_id,
            )
            if deadline_mono is not None:
                if time.monotonic() >= deadline_mono:
                    raise TimeoutError("Deadline expired before slot assignment write; refusing to flush frame")
                persisted = self._slot_table.write_slot_assignment_bounded(assign_record, deadline_mono=deadline_mono)
                if not persisted:
                    self._abort_to_draining(send_kill=True)
                    self._try_reap_to_free()
                    raise TimeoutError("Slot assignment persistence did not finish before deadline; frame not flushed")
            else:
                self._slot_table.write_slot_assignment(assign_record)

        if deadline_mono is not None and time.monotonic() >= deadline_mono:
            self._abort_to_draining(send_kill=True)
            self._try_reap_to_free()
            raise TimeoutError("Deadline expired after slot assignment write; refusing to flush frame")

        self._reader = FrameReader(max_frame_bytes=res_limit)
        self._writer = FrameWriter()
        self._writer.enqueue(0, encoded, max_frame_bytes=req_limit)
        self._in_flight = _InFlightRequest(
            envelope=envelope,
            contract=contract,
            is_mutating=is_operation_mutating(contract, envelope.payload),
            max_res_frame_bytes=res_limit,
            sent_at_mono=now,
        )
        self._send_deadline_mono = deadline_mono
        self._state = SlotState.SENDING
        if deadline_mono is not None and time.monotonic() >= deadline_mono:
            self._abort_to_draining(send_kill=True)
            self._try_reap_to_free()
            raise TimeoutError("Deadline expired before initial frame flush")
        try:
            flushed = self._writer.flush(self._sock, deadline_mono=deadline_mono)
        except TimeoutError:
            self._abort_to_draining(send_kill=True)
            self._try_reap_to_free()
            raise
        except OSError:
            self._pending_event = self._build_failure_event(
                self._in_flight,
                authority_status=AuthorityStatus.CURRENT,
                reason=IsolationReasonCode.WORKER_EXITED_WITHOUT_RESPONSE.to_ref(),
                now_mono=now,
            )
            self._abort_to_draining(send_kill=True)
            return
        if flushed:
            self._send_deadline_mono = None
            self._state = SlotState.AWAITING_RESPONSE

    def poll_interest(self) -> tuple[int, int] | None:
        """Return ``(fd, selectors bitmask)`` for reactor registration, or ``None``."""
        if self._sock is None or self._state in (
            SlotState.FREE,
            SlotState.FOREIGN_OCCUPIED,
            SlotState.DRAINING_EXIT,
        ):
            return None
        try:
            fd = self._sock.fileno()
        except (OSError, ValueError):
            return None
        if fd < 0:
            return None
        if self._state is SlotState.SENDING:
            return (fd, selectors.EVENT_READ | selectors.EVENT_WRITE)
        if self._state in (SlotState.AWAITING_RESPONSE, SlotState.OVERDUE, SlotState.WARM_IDLE):
            return (fd, selectors.EVENT_READ)
        return None

    def poll(
        self,
        *,
        now_mono: float | None = None,
        deadline_mono: float | None = None,
        idle_assign_deadline_mono: float | None = None,
        retire_on_complete: bool = False,
    ) -> PortEvent[Any] | None:
        """Drive non-blocking I/O, overdue transition, response verification, and reaping."""
        now = time.monotonic() if now_mono is None else now_mono
        if self._pending_event is not None:
            event = self._pending_event
            self._pending_event = None
            if self._state is SlotState.DRAINING_EXIT:
                self._try_reap_to_free()
            return event

        if self._state is SlotState.FREE:
            return None

        if self._state is SlotState.FOREIGN_OCCUPIED:
            if not self._slot_table.is_slot_occupied(self._slot_index):
                self._foreign_info = None
                self._state = SlotState.FREE
            return None

        if self._state is SlotState.DRAINING_EXIT:
            self._try_reap_to_free()
            return None

        if self._state is SlotState.WARM_IDLE:
            if self._proc is None or self._proc.poll() is not None:
                self._abort_to_draining(send_kill=False)
                self._try_reap_to_free()
                return None
            if self._sock is not None and self._peek_unexpected_idle_activity():
                self._abort_to_draining(send_kill=True)
                self._try_reap_to_free()
            return None

        if self._state is SlotState.SENDING:
            assert self._in_flight is not None and self._sock is not None
            effective_cutoff = self._send_deadline_mono
            if deadline_mono is not None:
                effective_cutoff = deadline_mono if effective_cutoff is None else min(effective_cutoff, deadline_mono)
            if effective_cutoff is not None and (now >= effective_cutoff or time.monotonic() >= effective_cutoff):
                return self._abort_expired_send(now_mono=now)
            try:
                flushed = self._writer.flush(self._sock, deadline_mono=effective_cutoff)
            except TimeoutError:
                return self._abort_expired_send(now_mono=now)
            except OSError:
                event = self._build_failure_event(
                    self._in_flight,
                    authority_status=AuthorityStatus.CURRENT,
                    reason=IsolationReasonCode.WORKER_EXITED_WITHOUT_RESPONSE.to_ref(),
                    now_mono=now,
                )
                self._abort_to_draining(send_kill=True)
                return event
            if not flushed:
                return None
            self._send_deadline_mono = None
            self._state = SlotState.AWAITING_RESPONSE

        if self._state in (SlotState.AWAITING_RESPONSE, SlotState.OVERDUE):
            return self._poll_response(
                now_mono=now,
                deadline_mono=deadline_mono,
                idle_assign_deadline_mono=idle_assign_deadline_mono,
                retire_on_complete=retire_on_complete,
            )

        return None

    def request_drain(
        self,
        *,
        sig: int | None = None,
        authority_status: AuthorityStatus = AuthorityStatus.STALE_FENCED,
        reason: ReasonRef | None = None,
        now_mono: float | None = None,
    ) -> PortEvent[Any] | None:
        """Initiate non-blocking drain/exit, optionally signaling the exact worker process."""
        now = time.monotonic() if now_mono is None else now_mono
        if self._state in (SlotState.FREE, SlotState.FOREIGN_OCCUPIED):
            return None
        event: PortEvent[Any] | None = None
        if self._in_flight is not None:
            resolved_reason = IsolationReasonCode.EXECUTOR_EPOCH_FENCED.to_ref() if reason is None else reason
            event = self._build_failure_event(
                self._in_flight,
                authority_status=authority_status,
                reason=resolved_reason,
                now_mono=now,
            )
        if sig is not None:
            _safe_close_socket(self._sock)
            self._sock = None
            self._signal_worker(sig)
            self._in_flight = None
            self._reader = None
            self._writer = FrameWriter()
            self._send_deadline_mono = None
            self._state = SlotState.DRAINING_EXIT
            self._try_reap_to_free()
        else:
            self._abort_to_draining(send_kill=False)
            self._try_reap_to_free()
        return event

    def close(self, *, sig: int = signal.SIGKILL) -> None:
        """Close channel socket, signal exact owned worker if still alive, and attempt non-blocking reap."""
        if self._state in (SlotState.FREE, SlotState.FOREIGN_OCCUPIED):
            return
        self._pending_event = None
        _safe_close_socket(self._sock)
        self._sock = None
        if self._proc is not None and self._proc.poll() is None:
            self._signal_worker(sig)
        self._in_flight = None
        self._reader = None
        self._writer = FrameWriter()
        self._send_deadline_mono = None
        self._state = SlotState.DRAINING_EXIT
        self._try_reap_to_free()

    def diagnostic(self, *, now_mono: float | None = None) -> SlotDiagnostic:
        """Return a read-only ``SlotDiagnostic`` snapshot of this slot."""
        now = time.monotonic() if now_mono is None else now_mono
        age_ms: float | None = None
        if self._in_flight is not None:
            age_ms = max(0.0, (now - self._in_flight.sent_at_mono) * 1000.0)
        return SlotDiagnostic(
            slot_index=self._slot_index,
            state=self._state.value,
            binding_key=self.in_flight_binding,
            request_id=None if self._in_flight is None else self._in_flight.envelope.request_id,
            worker_pid=self._worker_pid,
            worker_start_ticks=self._worker_start_ticks,
            overdue=self._state is SlotState.OVERDUE,
            age_ms=age_ms,
        )

    def _peek_unexpected_idle_activity(self) -> bool:
        assert self._sock is not None
        try:
            self._sock.recv(1, socket.MSG_PEEK)
        except BlockingIOError:
            return False
        except OSError as exc:
            if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                return False
            return True
        return True

    def _poll_response(
        self,
        *,
        now_mono: float,
        deadline_mono: float | None = None,
        idle_assign_deadline_mono: float | None = None,
        retire_on_complete: bool = False,
    ) -> PortEvent[Any] | None:
        in_flight = self._in_flight
        sock = self._sock
        reader = self._reader
        assert in_flight is not None and sock is not None and reader is not None
        was_overdue = self._state is SlotState.OVERDUE

        frames: list[tuple[int, bytes]] = []
        eof_seen = False
        while True:
            try:
                chunk = sock.recv(_RECV_CHUNK_BYTES)
            except BlockingIOError:
                break
            except OSError as exc:
                if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                    break
                event = self._build_failure_event(
                    in_flight,
                    authority_status=AuthorityStatus.CURRENT,
                    reason=IsolationReasonCode.WORKER_EXITED_WITHOUT_RESPONSE.to_ref(),
                    now_mono=now_mono,
                )
                self._abort_to_draining(send_kill=True)
                return event

            if chunk == b"":
                eof_seen = True
                break

            try:
                received = reader.feed(chunk)
            except FrameProtocolError:
                event = self._build_failure_event(
                    in_flight,
                    authority_status=AuthorityStatus.CURRENT,
                    reason=IsolationReasonCode.WORKER_FRAME_PROTOCOL_ERROR.to_ref(),
                    now_mono=now_mono,
                )
                self._abort_to_draining(send_kill=True)
                return event

            if received:
                frames.extend(received)
                break

        if not frames:
            if eof_seen:
                try:
                    reader.on_eof()
                except FrameTruncatedError:
                    reason = IsolationReasonCode.WORKER_FRAME_TRUNCATED.to_ref()
                else:
                    reason = IsolationReasonCode.WORKER_EXITED_WITHOUT_RESPONSE.to_ref()
                event = self._build_failure_event(
                    in_flight,
                    authority_status=AuthorityStatus.CURRENT,
                    reason=reason,
                    now_mono=now_mono,
                )
                self._abort_to_draining(send_kill=True)
                return event
            if self._state is SlotState.AWAITING_RESPONSE and (now_mono - in_flight.sent_at_mono) > (
                self._overdue_seconds
            ):
                self._state = SlotState.OVERDUE
            return None

        if len(frames) != 1 or reader.has_buffered_bytes:
            event = self._build_failure_event(
                in_flight,
                authority_status=AuthorityStatus.CURRENT,
                reason=IsolationReasonCode.WORKER_FRAME_PROTOCOL_ERROR.to_ref(),
                now_mono=now_mono,
            )
            self._abort_to_draining(send_kill=True)
            return event

        has_trailing, peer_closed = self._check_trailing_socket_bytes(sock)
        if has_trailing:
            event = self._build_failure_event(
                in_flight,
                authority_status=AuthorityStatus.CURRENT,
                reason=IsolationReasonCode.WORKER_FRAME_PROTOCOL_ERROR.to_ref(),
                now_mono=now_mono,
            )
            self._abort_to_draining(send_kill=True)
            return event

        frame_flags, frame_payload = frames[0]
        if (frame_flags & FRAME_FLAG_RESPONSE) == 0:
            event = self._build_failure_event(
                in_flight,
                authority_status=AuthorityStatus.CURRENT,
                reason=IsolationReasonCode.WORKER_FRAME_PROTOCOL_ERROR.to_ref(),
                now_mono=now_mono,
            )
            self._abort_to_draining(send_kill=True)
            return event

        frame_retiring = bool(frame_flags & FRAME_FLAG_WORKER_RETIRING)
        return self._verify_and_finalize_response(
            in_flight,
            frame_payload=frame_payload,
            frame_retiring=frame_retiring,
            peer_closed=peer_closed,
            was_overdue=was_overdue,
            now_mono=now_mono,
            deadline_mono=deadline_mono,
            idle_assign_deadline_mono=idle_assign_deadline_mono,
            retire_on_complete=retire_on_complete,
        )

    def _check_trailing_socket_bytes(self, sock: socket.socket) -> tuple[bool, bool]:
        """Return ``(has_trailing_bytes, peer_closed)`` via non-blocking ``MSG_PEEK``."""
        try:
            peeked = sock.recv(1, socket.MSG_PEEK)
        except BlockingIOError:
            return False, False
        except OSError as exc:
            if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                return False, False
            return False, True
        if peeked == b"":
            return False, True
        return True, False

    def _verify_and_finalize_response(
        self,
        in_flight: _InFlightRequest,
        *,
        frame_payload: bytes,
        frame_retiring: bool,
        peer_closed: bool,
        was_overdue: bool,
        now_mono: float,
        deadline_mono: float | None = None,
        idle_assign_deadline_mono: float | None = None,
        retire_on_complete: bool = False,
    ) -> PortEvent[Any]:
        if self._worker_pid is None or self._worker_start_ticks is None:
            event = self._build_failure_event(
                in_flight,
                authority_status=AuthorityStatus.CURRENT,
                reason=IsolationReasonCode.RESPONSE_IDENTITY_MISMATCH.to_ref(),
                now_mono=now_mono,
            )
            self._abort_to_draining(send_kill=True)
            return event

        try:
            raw_obj = self._codec.strict_json.decode_bytes(
                frame_payload,
                max_bytes=in_flight.max_res_frame_bytes,
                record_type="ResponseEnvelope",
            )
        except (RecordSizeError, StrictJsonError):
            event = self._build_failure_event(
                in_flight,
                authority_status=AuthorityStatus.CURRENT,
                reason=IsolationReasonCode.CODEC_RESPONSE_REJECTED.to_ref(),
                now_mono=now_mono,
            )
            self._abort_to_draining(send_kill=True)
            return event

        if type(raw_obj) is not dict:
            event = self._build_failure_event(
                in_flight,
                authority_status=AuthorityStatus.CURRENT,
                reason=IsolationReasonCode.CODEC_RESPONSE_REJECTED.to_ref(),
                now_mono=now_mono,
            )
            self._abort_to_draining(send_kill=True)
            return event

        try:
            _verify_raw_response_identity(
                raw_obj,
                expected_envelope=in_flight.envelope,
                expected_slot_index=self._slot_index,
                expected_worker_pid=self._worker_pid,
                expected_worker_start_ticks=self._worker_start_ticks,
            )
        except IdentityMismatchError as exc:
            event = self._build_failure_event(
                in_flight,
                authority_status=AuthorityStatus.STALE_FENCED if exc.authority_stale else AuthorityStatus.CURRENT,
                reason=exc.reason,
                now_mono=now_mono,
            )
            self._abort_to_draining(send_kill=True)
            return event

        res_type = ResponseEnvelope[in_flight.contract.response_payload_type]  # type: ignore[valid-type]
        try:
            response: ResponseEnvelope[Any] = self._codec.decode_bytes(
                res_type,
                frame_payload,
                max_bytes=in_flight.max_res_frame_bytes,
            )
            if response.payload is not None:
                self._codec.encode_bytes(
                    in_flight.contract.response_payload_type,
                    response.payload,
                    max_bytes=in_flight.contract.max_response_bytes,
                )
        except CodecError:
            event = self._build_failure_event(
                in_flight,
                authority_status=AuthorityStatus.CURRENT,
                reason=IsolationReasonCode.CODEC_RESPONSE_REJECTED.to_ref(),
                now_mono=now_mono,
            )
            self._abort_to_draining(send_kill=True)
            return event

        try:
            verify_response_identity(
                response,
                expected_envelope=in_flight.envelope,
                expected_slot_index=self._slot_index,
                expected_worker_pid=self._worker_pid,
                expected_worker_start_ticks=self._worker_start_ticks,
            )
        except IdentityMismatchError as exc:
            event = self._build_failure_event(
                in_flight,
                authority_status=AuthorityStatus.STALE_FENCED if exc.authority_stale else AuthorityStatus.CURRENT,
                reason=exc.reason,
                now_mono=now_mono,
            )
            self._abort_to_draining(send_kill=True)
            return event

        latency_ms = max(0.0, (now_mono - in_flight.sent_at_mono) * 1000.0)
        event = PortEvent(
            request_id=in_flight.envelope.request_id,
            tx_id=in_flight.envelope.tx_id,
            operation_kind=in_flight.envelope.operation_kind,
            binding_key=in_flight.envelope.binding_key,
            executor_epoch=in_flight.envelope.executor_epoch,
            registry_revision=in_flight.envelope.registry_revision,
            authority_status=response.authority_status,
            effect_status=response.effect_status,
            reason=response.reason,
            payload=response.payload,
            worker_slot=self._slot_index,
            latency_ms=latency_ms,
        )

        must_retire = (
            retire_on_complete
            or frame_retiring
            or response.worker_retiring
            or peer_closed
            or was_overdue
            or response.authority_status is AuthorityStatus.STALE_FENCED
            or response.effect_status is EffectStatus.UNKNOWN
            or (self._proc is None or self._proc.poll() is not None)
        )
        self._in_flight = None
        self._reader = None
        self._writer = FrameWriter()
        if must_retire:
            self._abort_to_draining(send_kill=False)
            self._try_reap_to_free()
        else:
            cleared = True
            if self._worker_scope is not None and self._worker_pid is not None and self._worker_start_ticks is not None:
                idle_record = SlotAssignmentRecord(
                    protocol_version=PROTOCOL_VERSION,
                    phase="idle",
                    slot_index=self._slot_index,
                    executor_epoch=in_flight.envelope.executor_epoch,
                    host_id=HostId(self._worker_scope.host_id),
                    boot_id=BootId(self._worker_scope.boot_id),
                    pid_ns=self._worker_scope.pid_ns_inode,
                    pid=self._worker_pid,
                    start_ticks=self._worker_start_ticks,
                    binding_key=None,
                    request_id=None,
                    tx_id=None,
                )
                eff_idle_deadline = (
                    idle_assign_deadline_mono
                    if idle_assign_deadline_mono is not None
                    else (
                        deadline_mono
                        if deadline_mono is not None
                        else (time.monotonic() + NORMAL_IDLE_ASSIGN_TIMEOUT_SECONDS)
                    )
                )
                if time.monotonic() >= eff_idle_deadline:
                    cleared = False
                else:
                    cleared = self._slot_table.write_slot_assignment_bounded(
                        idle_record,
                        deadline_mono=eff_idle_deadline,
                    )
            if cleared:
                self._state = SlotState.WARM_IDLE
            else:
                self._abort_to_draining(send_kill=True)
                self._try_reap_to_free()
        return event

    def _build_failure_event(
        self,
        in_flight: _InFlightRequest,
        *,
        authority_status: AuthorityStatus,
        reason: ReasonRef,
        now_mono: float,
        effect_status: EffectStatus | None = None,
    ) -> PortEvent[Any]:
        resolved_effect = (
            (EffectStatus.UNKNOWN if in_flight.is_mutating else EffectStatus.PROVEN_NO_EFFECT)
            if effect_status is None
            else effect_status
        )
        latency_ms = max(0.0, (now_mono - in_flight.sent_at_mono) * 1000.0)
        return PortEvent(
            request_id=in_flight.envelope.request_id,
            tx_id=in_flight.envelope.tx_id,
            operation_kind=in_flight.envelope.operation_kind,
            binding_key=in_flight.envelope.binding_key,
            executor_epoch=in_flight.envelope.executor_epoch,
            registry_revision=in_flight.envelope.registry_revision,
            authority_status=authority_status,
            effect_status=resolved_effect,
            reason=reason,
            payload=None,
            worker_slot=self._slot_index,
            latency_ms=latency_ms,
        )

    def _signal_worker(self, sig: int) -> None:
        if self._worker_scope is None or self._worker_pid is None or self._worker_start_ticks is None:
            return
        signal_exact_process(
            self._worker_pid,
            self._worker_start_ticks,
            sig,
            expected_boot_id=self._worker_scope.boot_id,
            expected_pid_ns_inode=self._worker_scope.pid_ns_inode,
            expected_host_id=self._worker_scope.host_id,
        )

    def _abort_expired_send(self, *, now_mono: float) -> PortEvent[Any]:
        assert self._in_flight is not None
        in_flight = self._in_flight
        effect_status = (
            EffectStatus.PROVEN_NO_EFFECT
            if self._writer.has_pending_bytes
            else (EffectStatus.UNKNOWN if in_flight.is_mutating else EffectStatus.PROVEN_NO_EFFECT)
        )
        event = self._build_failure_event(
            in_flight,
            authority_status=AuthorityStatus.STALE_FENCED,
            reason=IsolationReasonCode.EXECUTOR_EPOCH_FENCED.to_ref(),
            now_mono=now_mono,
            effect_status=effect_status,
        )
        self._abort_to_draining(send_kill=True)
        self._try_reap_to_free()
        return event

    def _abort_to_draining(self, *, send_kill: bool) -> None:
        _safe_close_socket(self._sock)
        self._sock = None
        if send_kill:
            self._signal_worker(signal.SIGKILL)
        self._in_flight = None
        self._reader = None
        self._writer = FrameWriter()
        self._send_deadline_mono = None
        self._state = SlotState.DRAINING_EXIT

    def _try_reap_to_free(self) -> bool:
        if self._proc is not None and self._proc.poll() is None:
            return False
        if self._slot_table.is_slot_occupied(self._slot_index):
            return False
        self._slot_table.clear_slot_assignment(self._slot_index)
        self._slot_table.clear_slot_active(self._slot_index)
        self._proc = None
        self._sock = None
        self._reader = None
        self._writer = FrameWriter()
        self._in_flight = None
        self._send_deadline_mono = None
        self._worker_epoch = None
        self._worker_scope = None
        self._worker_pid = None
        self._worker_start_ticks = None
        self._foreign_info = None
        self._state = SlotState.FREE
        return True


__all__ = (
    "DEFAULT_OVERDUE_SECONDS",
    "ENVELOPE_OVERHEAD_BYTES",
    "EPOCH_FILE_MAX_BYTES",
    "SLOT_TAG_MAX_BYTES",
    "SUPPORTED_HANG_LIMIT",
    "WORKER_SLOT_CAPACITY",
    "EpochFenceRecord",
    "EpochFenceStore",
    "IdentityMismatchError",
    "SlotLockTable",
    "SlotOwnerTag",
    "SlotState",
    "WorkerCommandBuilder",
    "WorkerSandbox",
    "decode_slot_tag",
    "default_worker_command_builder",
    "encode_slot_tag",
    "is_operation_mutating",
    "max_request_frame_bytes",
    "max_response_frame_bytes",
    "verify_response_identity",
)
