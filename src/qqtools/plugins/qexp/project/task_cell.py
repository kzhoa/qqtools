"""Co-located Format-7 Task aggregate cell with hot/cold overflow management.

Owns ``SharedTaskLockRank.TASK = 50``. Enforces the ``<= 16 KiB`` Task head cap,
blob overflow for ``spec_ref`` and ``depends_on_task_ids``, FIFO cold decision
archives, object-local immutable page chains for ``detached_live_attempts`` and
``pending_releases`` (no per-effect release sidecars), unique-name pre-commit
archives, immutable tombstones, and fail-closed causal-chain verification.
"""

from __future__ import annotations

import hashlib
import os
import re
import secrets
import stat
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field, fields, is_dataclass, replace
from datetime import datetime, timezone
from enum import Enum, IntEnum
from functools import cache
from pathlib import Path
from types import MappingProxyType, NoneType, UnionType
from typing import Any, Final, Literal, NoReturn, TypeVar, get_args, get_origin, get_type_hints

from .. import kernel, storage
from ._common import CAS_ENVELOPE_OVERHEAD_BYTES as _CAS_ENVELOPE_OVERHEAD_BYTES
from ._common import DECISION_INDEX_KIND as _DECISION_INDEX_KIND
from ._common import DECISION_INDEX_PAGE_MAX_BYTES as _DECISION_INDEX_PAGE_MAX_BYTES
from ._common import TASK_PAGE_ENVELOPE_KEYS as _PAGE_ENVELOPE_KEYS
from ._common import TASK_PAGE_PREV_KEYS as _PAGE_PREV_KEYS
from ._common import empty_mapping as _empty_mapping
from ._common import fail_closed as _fail
from ._common import freeze_json as _freeze_json
from ._common import normalize_utc as _normalize_utc
from ._common import thaw_json as _thaw_json
from .blobs import ProjectBlobStore, format_blob_ref, parse_blob_ref
from .events import DomainEvent, ProjectReasonCode, project_reason
from .format import FORMAT_VERSION
from .layout import (
    ATTEMPT_ARCHIVE_MAX_BYTES,
    CLAIM_ARCHIVE_MAX_BYTES,
    DECISION_COLD_MAX_BYTES,
    DETACHED_PAGE_MAX_BYTES,
    RELEASE_PAGE_MAX_BYTES,
    TASK_MAX_BYTES,
    TOMBSTONE_MAX_BYTES,
    ProjectLayout,
)
from .locks import LockSpec, ProjectLockManager
from .tx import ProjectTx

TaskAggregatePhase = Literal["queued", "running", "succeeded", "failed", "cancelled", "blocked"]
AttemptLivePhase = Literal["claimed", "starting", "running"]
TxDecisionOutcome = Literal["committed", "sealed_rejected"]

TASK_PAYLOAD_KIND: Final[str] = "task"
TASK_SPEC_INLINE_MAX_BYTES: Final[int] = 2_048
TASK_DEPENDS_ON_MAX_ITEMS: Final[int] = 64
TASK_DEPENDS_ON_MAX_BYTES: Final[int] = 2_048
TASK_HOT_DECISIONS_MAX_ITEMS: Final[int] = kernel.ProtocolBounds.TASK_HOT_DECISIONS_MAX_ITEMS
TASK_HOT_DECISIONS_MAX_BYTES: Final[int] = kernel.ProtocolBounds.TASK_HOT_DECISIONS_MAX_BYTES
TASK_HOT_DETACHED_MAX_ITEMS: Final[int] = kernel.ProtocolBounds.TASK_HOT_DETACHED_MAX_ITEMS
TASK_HOT_DETACHED_MAX_BYTES: Final[int] = kernel.ProtocolBounds.TASK_HOT_DETACHED_MAX_BYTES
TASK_DETACHED_PAGE_MAX_ITEMS: Final[int] = 32
TASK_HOT_RELEASES_MAX_ITEMS: Final[int] = 4
TASK_HOT_RELEASES_MAX_BYTES: Final[int] = 1_024
TASK_RELEASE_PAGE_MAX_ITEMS: Final[int] = 32

_PAGE_HEADER_OVERHEAD_BYTES: Final[int] = 512
_DECISION_INDEX_PAGE_MAX_ITEMS: Final[int] = 64
_MAX_INCARNATION_PLACEHOLDER: Final[kernel.Incarnation] = kernel.Incarnation("f" * 64)
_DEPENDS_ON_BLOB_KIND: Final[str] = "task_depends_on"
_VALID_PHASES: Final[frozenset[str]] = frozenset({"queued", "running", "succeeded", "failed", "cancelled", "blocked"})
_VALID_ATTEMPT_PHASES: Final[frozenset[str]] = frozenset({"claimed", "starting", "running"})
_VALID_OUTCOMES: Final[frozenset[str]] = frozenset({"committed", "sealed_rejected"})
_PAGE_REF_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:(?:detached|releases)/p|decisions/idx\.)[0-9]{6}\.[0-9a-f]{16}\.[0-9a-f]{8}\.json\Z", re.ASCII
)
_DEPENDS_BLOB_KEYS: Final[frozenset[str]] = frozenset({"schema_format", "kind", "task_id", "depends_on_task_ids"})
_MODEL_T = TypeVar("_MODEL_T")


class SharedTaskLockRank(IntEnum):
    """Shared lock rank owned exclusively by ``project/task_cell.py``."""

    TASK = 50


def _req_keys(data: object, expected: frozenset[str], record_type: str) -> Mapping[str, Any]:
    try:
        return storage.require_mapping_exact_keys(data, expected, record_type=record_type)
    except storage.StrictJsonError as exc:
        raise kernel.FailClosedError(
            "corrupt_task_record", str(exc), reason=project_reason(ProjectReasonCode.INVARIANT_VIOLATION)
        ) from exc


def _req_utc(name: str, value: object, *, optional: bool = False) -> str | None:
    if optional and value is None:
        return None
    if not kernel.is_valid_utc_timestamp(value):
        raise kernel.ValidationError(f"invalid_{name}", f"{name} must be strict UTC ISO-8601, got {value!r}.")
    return value  # type: ignore[return-value]


def _tx_hash(tx_id: kernel.TxId) -> str:
    return hashlib.sha256(tx_id.value.encode("utf-8")).hexdigest()[:16]


def _freeze_map(value: object, name: str, *, optional: bool = False) -> Mapping[str, Any] | None:
    if optional and value is None:
        return None
    if not isinstance(value, Mapping) or any(type(key) is not str for key in value):
        raise kernel.ValidationError(f"invalid_{name}", f"{name} must be a string-keyed Mapping.")
    frozen = _freeze_json(value, name, sort_keys=False)
    storage.canonical_json_bytes(_thaw_json(frozen), record_type=name)
    return frozen


@cache
def _cached_hints(cls: type[Any]) -> dict[str, Any]:
    return get_type_hints(cls)


def _unwrap_optional(hint: Any) -> tuple[Any, bool]:
    if get_origin(hint) is UnionType:
        non_none = [arg for arg in get_args(hint) if arg is not NoneType]
        if len(non_none) == 1 and len(get_args(hint)) == 2:
            return non_none[0], True
    return hint, False


def _validate_annotated_fields(obj: Any, *, exclude: frozenset[str] = frozenset()) -> None:
    hints = _cached_hints(type(obj))
    for dc_field in fields(obj):
        if dc_field.name in exclude:
            continue
        expected, optional = _unwrap_optional(hints[dc_field.name])
        val = getattr(obj, dc_field.name)
        if optional and val is None:
            continue
        if isinstance(expected, type) and is_dataclass(expected) and type(val) is not expected:
            raise kernel.ValidationError(f"invalid_{dc_field.name}", f"Expected {expected.__name__}.")
        if isinstance(expected, type) and issubclass(expected, Enum) and type(val) is not expected:
            raise kernel.ValidationError(f"invalid_{dc_field.name}", f"Expected {expected.__name__}.")


def _encode_value(value: object) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {key: _encode_value(item) for key, item in value.items()}
    if type(value) is tuple:
        return [_encode_value(item) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        if type(value) is kernel.AttemptId or (hasattr(value, "value") and len(fields(value)) == 1):
            return value.value
        if hasattr(value, "to_dict") and not isinstance(value, _DictMixin):
            return value.to_dict()
        return _encode_dc(value)
    raise kernel.ValidationError("invalid_task_field", f"Unsupported value: {type(value).__name__}.")


def _encode_dc(instance: Any, *, exclude: frozenset[str] = frozenset()) -> dict[str, Any]:
    return {f.name: _encode_value(getattr(instance, f.name)) for f in fields(instance) if f.name not in exclude}


def _decode_value(raw: Any, hint: Any, field_name: str) -> Any:
    target, optional = _unwrap_optional(hint)
    if optional and raw is None:
        return None
    origin = get_origin(target)
    if target is Any or origin in (Literal, Mapping) or target in (int, float, bool, str):
        return raw
    if origin is tuple:
        if type(raw) not in (list, tuple):
            raise kernel.ValidationError(f"invalid_{field_name}", f"{field_name} must be a JSON array.")
        elem_hint = get_args(target)[0]
        return tuple(_decode_value(item, elem_hint, field_name) for item in raw)
    if isinstance(target, type) and issubclass(target, Enum):
        try:
            return target(raw)
        except ValueError as exc:
            raise kernel.ValidationError(f"invalid_{field_name}", str(exc)) from exc
    if isinstance(target, type) and is_dataclass(target):
        if hasattr(target, "from_dict") and target is not kernel.AttemptId:
            return target.from_dict(raw)
        if target is kernel.AttemptId:
            if type(raw) is not str:
                raise kernel.ValidationError(f"invalid_{field_name}", "AttemptId must be a string.")
            return kernel.AttemptId.parse(raw)
        if len(fields(target)) == 1:
            return target(raw)
        return _decode_dc(target, raw, record_type=target.__name__)
    return raw


def _decode_dc(
    cls: type[_MODEL_T],
    data: object,
    *,
    record_type: str,
    exclude: frozenset[str] = frozenset(),
    extra: Mapping[str, Any] | None = None,
) -> _MODEL_T:
    expected = frozenset(f.name for f in fields(cls) if f.name not in exclude)  # type: ignore[arg-type]
    mapping = _req_keys(data, expected, record_type)
    hints = _cached_hints(cls)
    kwargs = {name: _decode_value(val, hints[name], name) for name, val in mapping.items()}
    if extra:
        kwargs.update(extra)
    return cls(**kwargs)


def _validate_page_ref(raw: object, subdir: Literal["detached", "releases", "decisions"]) -> str:
    if type(raw) is not str or ".." in raw or _PAGE_REF_RE.fullmatch(raw) is None or not raw.startswith(f"{subdir}/"):
        raise kernel.ValidationError("invalid_page_ref", f"Invalid {subdir} page_ref: {raw!r}.")
    return raw


def _validate_rel_ref(raw: object, name: str) -> str:
    text = kernel.require_bounded_utf8(raw, name, max_bytes=512, allow_empty=False)
    if (
        "\x00" in text
        or "\\" in text
        or text.startswith("/")
        or any(part in ("", ".", "..") for part in text.split("/"))
    ):
        raise kernel.ValidationError(f"invalid_{name}", f"Unsafe relative reference: {raw!r}.")
    return text


def _archive_pair_digest(
    attempt_ref: str,
    claim_ref: str,
    attempt_payload: Mapping[str, Any],
    claim_payload: Mapping[str, Any],
) -> kernel.Digest:
    return kernel.Digest(
        storage.canonical_json_digest(
            {
                "attempt_ref": attempt_ref,
                "claim_ref": claim_ref,
                "attempt_digest": storage.canonical_json_digest(attempt_payload),
                "claim_digest": storage.canonical_json_digest(claim_payload),
            }
        )
    )


def resolve_archive_terminal_phase(attempt_data: Mapping[str, Any]) -> str | None:
    """Extract the terminal phase from either legal Format-7 attempt archive shape.

    Supports:
    - Ordinary terminal archive (``phase``, ``tx_id``, ``archived_at``; ``final`` may be ``False``).
    - ``close_unconsumed`` archive (``terminal_phase``, ``closed_tx_id``, ``closed_at``).

    Returns ``None`` if neither shape matches, if a shape is incomplete, or if both
    shapes' keys are mixed (even when one shape is incomplete).
    """
    has_ordinary_phase = "phase" in attempt_data
    has_unconsumed_phase = "terminal_phase" in attempt_data
    has_ordinary_meta = "tx_id" in attempt_data or "archived_at" in attempt_data
    has_unconsumed_meta = "closed_tx_id" in attempt_data or "closed_at" in attempt_data

    if has_ordinary_phase and has_unconsumed_phase:
        return None
    if has_ordinary_phase:
        if has_unconsumed_meta:
            return None
        ordinary_phase = attempt_data.get("phase")
        if (
            type(ordinary_phase) is str
            and bool(ordinary_phase)
            and type(attempt_data.get("tx_id")) is str
            and bool(attempt_data.get("tx_id"))
            and type(attempt_data.get("archived_at")) is str
            and bool(attempt_data.get("archived_at"))
        ):
            return ordinary_phase
        return None
    if has_unconsumed_phase:
        if has_ordinary_meta:
            return None
        unconsumed_phase = attempt_data.get("terminal_phase")
        if (
            type(unconsumed_phase) is str
            and bool(unconsumed_phase)
            and type(attempt_data.get("closed_tx_id")) is str
            and bool(attempt_data.get("closed_tx_id"))
            and type(attempt_data.get("closed_at")) is str
            and bool(attempt_data.get("closed_at"))
        ):
            return unconsumed_phase
        return None
    return None


def _validate_depends_ids(
    values: Sequence[kernel.TaskId], task_id: kernel.TaskId, *, sort_unique: bool = False
) -> tuple[kernel.TaskId, ...]:
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
        raise kernel.ValidationError("invalid_depends_on", "depends_on_task_ids must be a sequence of TaskId.")
    for item in values:
        if type(item) is not kernel.TaskId:
            raise kernel.ValidationError("invalid_depends_on_task_id", "Expected TaskId.")
        if item == task_id:
            raise kernel.ValidationError("self_dependency", f"Task {task_id.value!r} cannot depend on itself.")
    if sort_unique:
        return tuple(sorted(set(values)))
    for prev, curr in zip(values, values[1:], strict=False):
        if prev >= curr:
            raise kernel.ValidationError("invalid_depends_on", "depends_on_task_ids must be sorted and unique.")
    return tuple(values)


def _validate_hot_list(
    items: Sequence[Any], item_cls: type[Any], max_items: int, max_bytes: int, label: str
) -> tuple[Any, ...]:
    if isinstance(items, (str, bytes, bytearray)) or not isinstance(items, Sequence):
        raise kernel.ValidationError(f"invalid_{label}", f"{label} must be a sequence.")
    if any(type(item) is not item_cls for item in items):
        raise kernel.ValidationError(f"invalid_{label}", f"Expected {item_cls.__name__} entries.")
    if len(items) > max_items:
        raise storage.RecordSizeError(f"{label}.items", len(items), max_items)
    size = storage.encoded_json_size([item.to_dict() for item in items])
    if size > max_bytes:
        raise storage.RecordSizeError(f"{label}.bytes", size, max_bytes)
    return tuple(items)


class _DictMixin:
    def to_dict(self) -> dict[str, Any]:
        return _encode_dc(self)

    @classmethod
    def from_dict(cls: type[_MODEL_T], data: object) -> _MODEL_T:
        return _decode_dc(cls, data, record_type=cls.__name__)


@dataclass(frozen=True, slots=True)
class TaskActor(_DictMixin):
    """Serialized actor stamp stored inside a Task cell payload."""

    principal: kernel.PrincipalKind
    machine_name: kernel.MachineName
    runtime_id: kernel.RuntimeId | None = None

    def __post_init__(self) -> None:
        _validate_annotated_fields(self)

    @classmethod
    def from_verified(cls, actor: kernel.VerifiedActor) -> TaskActor:
        if type(actor) is not kernel.VerifiedActor:
            raise kernel.ValidationError("invalid_actor", "Expected VerifiedActor.")
        return cls(actor.principal, actor.machine_name, actor.runtime_id)


@dataclass(frozen=True, slots=True)
class TaskSpecRef(_DictMixin):
    """Bounded spec reference with optional blob overflow above 2048 bytes."""

    lane: kernel.Lane
    requested_gpus: int
    requested_cpus: int | None
    working_directory: str
    spec_digest: kernel.Digest
    inline_spec: Mapping[str, Any] | None = None
    blob_ref: str | None = None

    def __post_init__(self) -> None:
        _validate_annotated_fields(self)
        if self.lane is kernel.Lane.GPU:
            kernel.require_strict_int(self.requested_gpus, "requested_gpus", min_value=1)
            if self.requested_cpus is not None:
                raise kernel.ValidationError("invalid_requested_cpus", "GPU lane requires requested_cpus=None.")
        else:
            if kernel.require_strict_int(self.requested_gpus, "requested_gpus", min_value=0) != 0:
                raise kernel.ValidationError("invalid_requested_gpus", "CPU lane requires requested_gpus=0.")
            kernel.require_strict_int(self.requested_cpus, "requested_cpus", min_value=1)
        workdir = kernel.require_bounded_utf8(
            self.working_directory,
            "working_directory",
            max_bytes=kernel.ProtocolBounds.MAX_PATH_BYTES,
            reject_control=False,
        )
        if not workdir.startswith("/"):
            raise kernel.ValidationError("invalid_working_directory", "working_directory must start with '/'.")
        if self.blob_ref is not None:
            parse_blob_ref(self.blob_ref)
        frozen_inline = _freeze_map(self.inline_spec, "inline_spec", optional=True)
        if frozen_inline is not None and self.blob_ref is not None:
            raise kernel.ValidationError("invalid_spec_ref", "inline_spec and blob_ref are mutually exclusive.")
        if frozen_inline is not None:
            size = storage.encoded_json_size(_thaw_json(frozen_inline))
            if size > TASK_SPEC_INLINE_MAX_BYTES:
                raise storage.RecordSizeError("task_inline_spec", size, TASK_SPEC_INLINE_MAX_BYTES)
        object.__setattr__(self, "inline_spec", frozen_inline)


@dataclass(frozen=True, slots=True)
class TaskSchedulingState(_DictMixin):
    """Scheduling state embedded inside ``TaskAggregate``."""

    queue_rank: int
    ready_generation: int = 1
    paused: bool = False
    paused_at: str | None = None
    gather: kernel.GatherBinding | None = None

    def __post_init__(self) -> None:
        _validate_annotated_fields(self)
        kernel.require_strict_int(self.queue_rank, "queue_rank")
        kernel.require_strict_int(self.ready_generation, "ready_generation", min_value=1)
        kernel.require_strict_bool(self.paused, "paused")
        _req_utc("paused_at", self.paused_at, optional=True)
        if self.paused != (self.paused_at is not None):
            raise kernel.ValidationError("invalid_paused_state", "paused must be True iff paused_at is set.")


@dataclass(frozen=True, slots=True)
class TaskControlState(_DictMixin):
    """Cancellation and cleanup control state embedded inside ``TaskAggregate``."""

    cancellation_requested_at: str | None = None
    cancellation_op_id: kernel.OperationId | None = None
    terminate_running: bool = False
    cleanup_op_id: kernel.OperationId | None = None
    cleanup_pending: bool = False

    def __post_init__(self) -> None:
        _validate_annotated_fields(self)
        _req_utc("cancellation_requested_at", self.cancellation_requested_at, optional=True)
        kernel.require_strict_bool(self.terminate_running, "terminate_running")
        kernel.require_strict_bool(self.cleanup_pending, "cleanup_pending")


@dataclass(frozen=True, slots=True)
class TaskActiveClaim(_DictMixin):
    """Co-located active claim state (16 fields) inside ``TaskAggregate``."""

    attempt_id: kernel.AttemptId
    attempt_number: int
    fencing_token: kernel.FencingToken
    machine_name: kernel.MachineName
    runtime_id: kernel.RuntimeId
    registration_generation: kernel.Incarnation
    acquisition_id: kernel.AcquisitionId
    assigned_gpus: tuple[int, ...]
    assigned_cpus: int
    authority_mode: kernel.AuthorityMode
    clock_evidence: Mapping[str, Any] | None = None
    initial_lease_expires_at: str | None = None
    group_dispatch_epoch: int | None = None
    group_worker_set_epoch: int | None = None
    admitted_as_borrow: bool = False
    termination_decision: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        _validate_annotated_fields(self)
        if kernel.require_strict_int(self.attempt_number, "attempt_number", min_value=1) != (
            self.attempt_id.attempt_number
        ):
            raise kernel.ValidationError("attempt_number_mismatch", "attempt_number must match attempt_id.")
        object.__setattr__(self, "assigned_gpus", kernel.canonical_gpu_ids(self.assigned_gpus, allow_empty=True))
        kernel.require_strict_int(self.assigned_cpus, "assigned_cpus", min_value=0)
        object.__setattr__(self, "clock_evidence", _freeze_map(self.clock_evidence, "clock_evidence", optional=True))
        _req_utc("initial_lease_expires_at", self.initial_lease_expires_at, optional=True)
        for name in ("group_dispatch_epoch", "group_worker_set_epoch"):
            if getattr(self, name) is not None:
                kernel.require_strict_int(getattr(self, name), name, min_value=0)
        kernel.require_strict_bool(self.admitted_as_borrow, "admitted_as_borrow")
        object.__setattr__(
            self,
            "termination_decision",
            _freeze_map(self.termination_decision, "termination_decision", optional=True),
        )


@dataclass(frozen=True, slots=True)
class TaskCurrentAttempt(_DictMixin):
    """Co-located live attempt state inside ``TaskAggregate``."""

    attempt_id: kernel.AttemptId
    attempt_number: int
    phase: AttemptLivePhase
    launch_id: kernel.LaunchId | None = None
    launch_authorized_at: str | None = None
    launch_handoff_timeout_seconds: float | None = None
    launch_consumed: bool = False
    launch_claimant: kernel.LaunchClaimant | None = None
    process_identity: kernel.ProcessIdentity | None = None
    timestamps: Mapping[str, str] = field(default_factory=_empty_mapping)

    def __post_init__(self) -> None:
        _validate_annotated_fields(self)
        if kernel.require_strict_int(self.attempt_number, "attempt_number", min_value=1) != (
            self.attempt_id.attempt_number
        ):
            raise kernel.ValidationError("attempt_number_mismatch", "attempt_number must match attempt_id.")
        if type(self.phase) is not str or self.phase not in _VALID_ATTEMPT_PHASES:
            raise kernel.ValidationError("invalid_attempt_phase", f"Invalid attempt phase: {self.phase!r}.")
        _req_utc("launch_authorized_at", self.launch_authorized_at, optional=True)
        if self.launch_handoff_timeout_seconds is not None:
            timeout = kernel.require_finite_float(self.launch_handoff_timeout_seconds, "launch_handoff_timeout_seconds")
            if timeout <= 0.0:
                raise kernel.ValidationError("invalid_handoff_timeout", "handoff timeout must be > 0.")
            object.__setattr__(self, "launch_handoff_timeout_seconds", timeout)
        kernel.require_strict_bool(self.launch_consumed, "launch_consumed")
        if not isinstance(self.timestamps, Mapping):
            raise kernel.ValidationError("invalid_timestamps", "timestamps must be a Mapping.")
        object.__setattr__(
            self,
            "timestamps",
            MappingProxyType(
                {
                    kernel.require_bounded_utf8(k, "timestamp_key", max_bytes=64): _req_utc(f"timestamps.{k}", v)
                    for k, v in self.timestamps.items()
                }
            ),
        )
        if self.launch_consumed and (
            self.launch_claimant is None
            or self.launch_id is None
            or self.launch_claimant.attempt_id != self.attempt_id
            or self.launch_claimant.launch_id != self.launch_id
        ):
            raise kernel.ValidationError("consumed_claimant_mismatch", "launch_consumed requires matching claimant.")


@dataclass(frozen=True, slots=True)
class TaskArchiveRef(_DictMixin):
    """Pointer to the most recent immutable attempt and claim archives."""

    attempt_ref: str
    claim_ref: str
    digest: kernel.Digest

    def __post_init__(self) -> None:
        _validate_annotated_fields(self)
        _validate_rel_ref(self.attempt_ref, "attempt_ref")
        _validate_rel_ref(self.claim_ref, "claim_ref")


@dataclass(frozen=True, slots=True)
class VerifiedArchivePair:
    """Verified immutable attempt/claim archive pair matching ``task.last_archive_ref``."""

    ref: TaskArchiveRef
    attempt_data: Mapping[str, Any]
    claim_data: Mapping[str, Any]
    attempt_path: Path
    claim_path: Path


@dataclass(frozen=True, slots=True)
class TxDecisionRecord:
    """Single durable transaction decision stored hot or in ``decisions/<tx_id>.json``."""

    tx_id: kernel.TxId
    subject_kind: kernel.TxSubjectKind
    op_kind: str
    outcome: TxDecisionOutcome
    commit_nonce: str
    input_digest: kernel.Digest
    rev: int
    summary: Mapping[str, Any] = field(default_factory=_empty_mapping)

    def __post_init__(self) -> None:
        _validate_annotated_fields(self)
        kernel.require_bounded_utf8(self.op_kind, "op_kind", max_bytes=128)
        if type(self.outcome) is not str or self.outcome not in _VALID_OUTCOMES:
            raise kernel.ValidationError("invalid_tx_outcome", f"Invalid decision outcome: {self.outcome!r}.")
        kernel.require_bounded_utf8(self.commit_nonce, "commit_nonce", max_bytes=128)
        kernel.require_strict_int(self.rev, "rev", min_value=1)
        object.__setattr__(self, "summary", _freeze_map(self.summary, "summary"))
        _validate_cold_decision_budget(self)

    def to_hot_dict(self) -> dict[str, Any]:
        return _encode_dc(self, exclude=frozenset({"tx_id"}))

    def to_cold_dict(self, *, cell_incarnation: kernel.Incarnation | None = None) -> dict[str, Any]:
        payload = _encode_dc(self)
        if cell_incarnation is not None:
            if type(cell_incarnation) is not kernel.Incarnation:
                raise kernel.ValidationError("invalid_cell_incarnation", "Expected Incarnation or None.")
            payload["cell_incarnation"] = cell_incarnation.value
        return payload

    @classmethod
    def from_hot_dict(cls, tx_key: str, data: object) -> TxDecisionRecord:
        return _decode_dc(
            cls, data, record_type="tx_decision", exclude=frozenset({"tx_id"}), extra={"tx_id": kernel.TxId(tx_key)}
        )

    @classmethod
    def from_cold_dict(cls, data: object) -> TxDecisionRecord:
        record, _inc = cls.from_cold_with_incarnation(data)
        return record

    @classmethod
    def from_cold_with_incarnation(cls, data: object) -> tuple[TxDecisionRecord, kernel.Incarnation | None]:
        base_keys = frozenset(f.name for f in fields(cls))
        try:
            mapping = storage.require_mapping_exact_keys(
                data, base_keys, optional=frozenset({"cell_incarnation"}), record_type="tx_decision_cold"
            )
        except storage.StrictJsonError as exc:
            raise kernel.FailClosedError(
                "corrupt_task_record", str(exc), reason=project_reason(ProjectReasonCode.INVARIANT_VIOLATION)
            ) from exc
        raw_inc = mapping.get("cell_incarnation")
        incarnation = None if raw_inc is None else kernel.Incarnation(raw_inc)
        body = {key: val for key, val in mapping.items() if key != "cell_incarnation"}
        return _decode_dc(cls, body, record_type="tx_decision_cold"), incarnation


def _validate_cold_decision_budget(
    record: TxDecisionRecord, *, cell_incarnation: kernel.Incarnation | None = None
) -> None:
    effective_inc = (
        cell_incarnation
        if cell_incarnation is not None and len(cell_incarnation.value) >= len(_MAX_INCARNATION_PLACEHOLDER.value)
        else _MAX_INCARNATION_PLACEHOLDER
    )
    storage.canonical_json_bytes(
        record.to_cold_dict(cell_incarnation=effective_inc),
        max_bytes=DECISION_COLD_MAX_BYTES,
        record_type="tx_decision_cold",
    )


def _hot_decisions_bytes(hot: Mapping[str, TxDecisionRecord]) -> int:
    return storage.encoded_json_size({key: rec.to_hot_dict() for key, rec in hot.items()})


@dataclass(frozen=True, slots=True)
class TxDecisionTable:
    """Bounded hot decision map (``<= 32`` entries AND ``<= 4096`` bytes) plus cold index root."""

    hot: Mapping[str, TxDecisionRecord] = field(default_factory=_empty_mapping)
    cold_count: int = 0
    cold_index_root: PageChainRoot | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.hot, Mapping):
            raise kernel.ValidationError("invalid_tx_decisions", "tx_decisions.hot must be a Mapping.")
        kernel.require_strict_int(self.cold_count, "cold_count", min_value=0)
        if self.cold_index_root is not None:
            if type(self.cold_index_root) is not PageChainRoot:
                raise kernel.ValidationError("invalid_cold_index_root", "Expected PageChainRoot or None.")
            _validate_page_ref(self.cold_index_root.page_ref, "decisions")
        if (self.cold_count == 0) != (self.cold_index_root is None):
            raise kernel.ValidationError(
                "invalid_tx_decisions", "cold_count and cold_index_root must both be zero/None or populated."
            )
        if self.cold_index_root is not None and self.cold_index_root.total_live != self.cold_count:
            raise kernel.ValidationError(
                "invalid_tx_decisions",
                f"cold_index_root.total_live ({self.cold_index_root.total_live}) != cold_count ({self.cold_count}).",
            )
        copied: dict[str, TxDecisionRecord] = {}
        for key, rec in self.hot.items():
            if type(rec) is not TxDecisionRecord or key != rec.tx_id.value:
                raise kernel.ValidationError("invalid_tx_decisions", f"Invalid hot decision entry: {key!r}.")
            copied[key] = rec
        if len(copied) > TASK_HOT_DECISIONS_MAX_ITEMS:
            raise storage.RecordSizeError("tx_decisions.hot.items", len(copied), TASK_HOT_DECISIONS_MAX_ITEMS)
        size = _hot_decisions_bytes(copied)
        if size > TASK_HOT_DECISIONS_MAX_BYTES:
            raise storage.RecordSizeError("tx_decisions.hot.bytes", size, TASK_HOT_DECISIONS_MAX_BYTES)
        object.__setattr__(self, "hot", MappingProxyType(copied))

    def to_dict(self) -> dict[str, Any]:
        return {
            "hot": {key: self.hot[key].to_hot_dict() for key in sorted(self.hot)},
            "cold_count": self.cold_count,
            "cold_index_root": None if self.cold_index_root is None else self.cold_index_root.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: object) -> TxDecisionTable:
        mapping = _req_keys(data, frozenset({"hot", "cold_count", "cold_index_root"}), "tx_decisions")
        if not isinstance(mapping["hot"], Mapping):
            raise kernel.ValidationError("invalid_tx_decisions", "tx_decisions.hot must be a JSON object.")
        raw_root = mapping["cold_index_root"]
        root = None if raw_root is None else PageChainRoot.from_dict(raw_root)
        return cls(
            {k: TxDecisionRecord.from_hot_dict(k, v) for k, v in mapping["hot"].items()},
            mapping["cold_count"],
            root,
        )


@dataclass(frozen=True, slots=True)
class DetachedAttemptEntry(_DictMixin):
    """Historical consumed attempt displaced by explicit supersession (9 fields)."""

    attempt_id: kernel.AttemptId
    attempt_number: int
    fencing_token: kernel.FencingToken
    machine_name: kernel.MachineName
    acquisition_id: kernel.AcquisitionId
    launch_id: kernel.LaunchId | None
    superseded_tx_id: kernel.TxId
    superseded_at: str
    settled_ref: str | None = None

    def __post_init__(self) -> None:
        _validate_annotated_fields(self)
        if kernel.require_strict_int(self.attempt_number, "attempt_number", min_value=1) != (
            self.attempt_id.attempt_number
        ):
            raise kernel.ValidationError("attempt_number_mismatch", "attempt_number must match attempt_id.")
        _req_utc("superseded_at", self.superseded_at)
        if self.settled_ref is not None:
            _validate_rel_ref(self.settled_ref, "settled_ref")


@dataclass(frozen=True, slots=True)
class ReleaseDueRecord(_DictMixin):
    """Full 9-field release-due obligation stored inline or in object-local cold pages."""

    effect_id: str
    acquisition_id: kernel.AcquisitionId
    machine_name: kernel.MachineName
    attempt_id: kernel.AttemptId
    fencing_token: kernel.FencingToken
    reason: str
    source_tx_id: kernel.TxId
    source_rev: int
    payload_digest: kernel.Digest

    def __post_init__(self) -> None:
        _validate_annotated_fields(self)
        kernel.require_identifier(self.effect_id, "effect_id")
        kernel.require_bounded_utf8(self.reason, "reason", max_bytes=256)
        kernel.require_strict_int(self.source_rev, "source_rev", min_value=1)


@dataclass(frozen=True, slots=True)
class PageChainRoot(_DictMixin):
    """Head pointer to an object-local immutable page chain (``total_live`` counts cold entries)."""

    page_ref: str
    page_index: int
    digest: kernel.Digest
    total_live: int

    def __post_init__(self) -> None:
        _validate_annotated_fields(self)
        if type(self.page_ref) is not str or ".." in self.page_ref or _PAGE_REF_RE.fullmatch(self.page_ref) is None:
            raise kernel.ValidationError("invalid_page_ref", f"Invalid page_ref: {self.page_ref!r}.")
        kernel.require_strict_int(self.page_index, "page_index", min_value=0)
        kernel.require_strict_int(self.total_live, "total_live", min_value=1)


@dataclass(frozen=True, slots=True)
class DetachedAttemptsState(_DictMixin):
    """Bounded hot detached live attempts (``<= 4 && <= 1024 B``) plus cold page chain root."""

    hot: tuple[DetachedAttemptEntry, ...] = ()
    detached_attempts_root: PageChainRoot | None = None

    def __post_init__(self) -> None:
        _validate_annotated_fields(self)
        hot = _validate_hot_list(
            self.hot,
            DetachedAttemptEntry,
            TASK_HOT_DETACHED_MAX_ITEMS,
            TASK_HOT_DETACHED_MAX_BYTES,
            "detached_live_attempts.hot",
        )
        if self.detached_attempts_root is not None:
            _validate_page_ref(self.detached_attempts_root.page_ref, "detached")
        object.__setattr__(self, "hot", hot)

    @property
    def total_live_count(self) -> int:
        return len(self.hot) + (0 if self.detached_attempts_root is None else self.detached_attempts_root.total_live)


@dataclass(frozen=True, slots=True)
class PendingReleasesState(_DictMixin):
    """Bounded hot pending release records (``<= 4 && <= 1024 B``) plus cold page chain root."""

    hot: tuple[ReleaseDueRecord, ...] = ()
    pending_releases_root: PageChainRoot | None = None

    def __post_init__(self) -> None:
        _validate_annotated_fields(self)
        hot = _validate_hot_list(
            self.hot,
            ReleaseDueRecord,
            TASK_HOT_RELEASES_MAX_ITEMS,
            TASK_HOT_RELEASES_MAX_BYTES,
            "pending_releases.hot",
        )
        if self.pending_releases_root is not None:
            _validate_page_ref(self.pending_releases_root.page_ref, "releases")
        object.__setattr__(self, "hot", hot)

    @property
    def total_pending_count(self) -> int:
        return len(self.hot) + (0 if self.pending_releases_root is None else self.pending_releases_root.total_live)


@dataclass(frozen=True, slots=True)
class DetachedAttemptsPage:
    """Decoded immutable page of ``DetachedAttemptEntry`` records."""

    task_id: kernel.TaskId
    page_ref: str
    page_index: int
    prev_page: PageChainRoot | None
    items: tuple[DetachedAttemptEntry, ...]
    digest: kernel.Digest


@dataclass(frozen=True, slots=True)
class PendingReleasesPage:
    """Decoded immutable page of ``ReleaseDueRecord`` records."""

    task_id: kernel.TaskId
    page_ref: str
    page_index: int
    prev_page: PageChainRoot | None
    items: tuple[ReleaseDueRecord, ...]
    digest: kernel.Digest


@dataclass(frozen=True, slots=True)
class TaskAggregate:
    """Co-located Format-7 Task aggregate head (always ``<= TASK_MAX_BYTES = 16_384``)."""

    task_id: kernel.TaskId
    name: str
    created_at: str
    updated_at: str
    phase: TaskAggregatePhase
    phase_changed_at: str
    spec_ref: TaskSpecRef
    placement: kernel.TaskPlacement
    scheduling: TaskSchedulingState
    actor: TaskActor | None = None
    submission_op_id: kernel.OperationId | None = None
    group_name: kernel.GroupName | None = None
    group_seq: int | None = None
    phase_reason: str | None = None
    depends_on_task_ids: tuple[kernel.TaskId, ...] = ()
    depends_on_blob_ref: str | None = None
    dependency_graph_rev: int = 0
    control: TaskControlState = field(default_factory=TaskControlState)
    fencing_epoch: int = 0
    next_attempt_number: int = 1
    active_claim: TaskActiveClaim | None = None
    current_attempt: TaskCurrentAttempt | None = None
    last_archive_ref: TaskArchiveRef | None = None
    tx_decisions: TxDecisionTable = field(default_factory=TxDecisionTable)
    detached_live_attempts: DetachedAttemptsState = field(default_factory=DetachedAttemptsState)
    pending_releases: PendingReleasesState = field(default_factory=PendingReleasesState)
    live_progress: bool = False
    rev: kernel.Revision | None = None
    cell_incarnation: kernel.Incarnation | None = None

    def __post_init__(self) -> None:
        _validate_annotated_fields(self)
        kernel.require_strict_bool(self.live_progress, "live_progress")
        kernel.require_bounded_utf8(self.name, "name", max_bytes=256)
        _req_utc("created_at", self.created_at)
        _req_utc("updated_at", self.updated_at)
        _req_utc("phase_changed_at", self.phase_changed_at)
        if type(self.phase) is not str or self.phase not in _VALID_PHASES:
            raise kernel.ValidationError("invalid_task_phase", f"Invalid task phase: {self.phase!r}.")
        if self.group_seq is not None:
            kernel.require_strict_int(self.group_seq, "group_seq", min_value=1)
        if self.phase_reason is not None:
            kernel.require_bounded_utf8(self.phase_reason, "phase_reason", max_bytes=256)
        deps = _validate_depends_ids(self.depends_on_task_ids, self.task_id)
        if self.depends_on_blob_ref is not None:
            parse_blob_ref(self.depends_on_blob_ref)
            if deps:
                raise kernel.ValidationError("invalid_depends_on", "depends_on_task_ids conflicts with blob ref.")
        if len(deps) > TASK_DEPENDS_ON_MAX_ITEMS:
            raise storage.RecordSizeError("depends_on_task_ids.items", len(deps), TASK_DEPENDS_ON_MAX_ITEMS)
        dep_bytes = storage.encoded_json_size([tid.value for tid in deps])
        if dep_bytes > TASK_DEPENDS_ON_MAX_BYTES:
            raise storage.RecordSizeError("depends_on_task_ids.bytes", dep_bytes, TASK_DEPENDS_ON_MAX_BYTES)
        object.__setattr__(self, "depends_on_task_ids", deps)
        kernel.require_strict_int(self.dependency_graph_rev, "dependency_graph_rev", min_value=0)
        kernel.require_strict_int(self.fencing_epoch, "fencing_epoch", min_value=0)
        kernel.require_strict_int(self.next_attempt_number, "next_attempt_number", min_value=1)
        if self.active_claim is not None and self.active_claim.attempt_id.task_id != self.task_id:
            raise kernel.ValidationError("claim_task_mismatch", "active_claim belongs to another task.")
        if self.current_attempt is not None and self.current_attempt.attempt_id.task_id != self.task_id:
            raise kernel.ValidationError("attempt_task_mismatch", "current_attempt belongs to another task.")
        if (
            self.active_claim is not None
            and self.current_attempt is not None
            and self.active_claim.attempt_id != self.current_attempt.attempt_id
        ):
            raise kernel.ValidationError("claim_attempt_mismatch", "active_claim and current_attempt differ.")
        encoded_size = len(storage.canonical_json_bytes(self.to_payload(), record_type="task_payload"))
        if encoded_size > TASK_MAX_BYTES - _CAS_ENVELOPE_OVERHEAD_BYTES:
            raise storage.RecordSizeError("task_head", encoded_size + _CAS_ENVELOPE_OVERHEAD_BYTES, TASK_MAX_BYTES)

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_format": FORMAT_VERSION,
            "kind": TASK_PAYLOAD_KIND,
            **_encode_dc(self, exclude=frozenset({"rev", "cell_incarnation"})),
        }

    @classmethod
    def from_cell_snapshot(cls, snapshot: storage.CellSnapshot) -> TaskAggregate:
        excluded = frozenset({"rev", "cell_incarnation"})
        optional_fields = frozenset({"live_progress"})
        required = frozenset(
            {"schema_format", "kind", *(f.name for f in fields(cls) if f.name not in excluded | optional_fields)}
        )
        try:
            mapping = storage.require_mapping_exact_keys(
                snapshot.payload, required, optional=optional_fields, record_type="task.payload"
            )
        except storage.StrictJsonError as exc:
            raise kernel.FailClosedError(
                "corrupt_task_record", str(exc), reason=project_reason(ProjectReasonCode.INVARIANT_VIOLATION)
            ) from exc
        if mapping["schema_format"] != FORMAT_VERSION or mapping["kind"] != TASK_PAYLOAD_KIND:
            _fail(
                "corrupt_task_format",
                f"Expected Format-{FORMAT_VERSION} kind={TASK_PAYLOAD_KIND!r}.",
                ProjectReasonCode.SCHEMA_VERSION_MISMATCH,
            )
        body = {key: val for key, val in mapping.items() if key not in {"schema_format", "kind"}}
        if "live_progress" not in body:
            body["live_progress"] = False
        try:
            return _decode_dc(
                cls,
                body,
                record_type="task.payload",
                exclude=excluded,
                extra={
                    "rev": kernel.Revision(snapshot.rev),
                    "cell_incarnation": kernel.Incarnation(snapshot.cell_incarnation),
                },
            )
        except kernel.FailClosedError:
            raise
        except (kernel.ValidationError, storage.RecordSizeError, ValueError, TypeError) as exc:
            _fail("corrupt_task_record", str(exc))


@dataclass(frozen=True, slots=True)
class TaskTombstone(_DictMixin):
    """Immutable cleanup tombstone stored at ``tombstones/<task_id>.json`` (``<= 8 KiB``)."""

    task_id: kernel.TaskId
    cleanup_obligation_id: kernel.OperationId
    cleaned_at: str
    cleaned_by_machine: kernel.MachineName
    final_task_rev: kernel.Revision
    required_machines: tuple[kernel.MachineName, ...]
    last_attempt_number: int
    fencing_epoch: int
    group_name: kernel.GroupName | None = None
    submission_op_id: kernel.OperationId | None = None
    acknowledgements: Mapping[str, Any] = field(default_factory=_empty_mapping)
    schema_format: int = FORMAT_VERSION

    def __post_init__(self) -> None:
        _validate_annotated_fields(self)
        if kernel.require_strict_int(self.schema_format, "schema_format") != FORMAT_VERSION:
            raise kernel.ValidationError("unsupported_project_format", f"Expected Format-{FORMAT_VERSION}.")
        _req_utc("cleaned_at", self.cleaned_at)
        if self.final_task_rev.value < 1:
            raise kernel.ValidationError("invalid_final_task_rev", "final_task_rev must be >= 1.")
        if isinstance(self.required_machines, (str, bytes, bytearray)) or not isinstance(
            self.required_machines, Sequence
        ):
            raise kernel.ValidationError("invalid_required_machines", "required_machines must be a sequence.")
        if any(type(m) is not kernel.MachineName for m in self.required_machines):
            raise kernel.ValidationError("invalid_required_machines", "Expected MachineName entries.")
        object.__setattr__(self, "required_machines", tuple(self.required_machines))
        kernel.require_strict_int(self.last_attempt_number, "last_attempt_number", min_value=0)
        kernel.require_strict_int(self.fencing_epoch, "fencing_epoch", min_value=0)
        object.__setattr__(self, "acknowledgements", _freeze_map(self.acknowledgements, "acknowledgements"))
        storage.canonical_json_bytes(self.to_dict(), max_bytes=TOMBSTONE_MAX_BYTES, record_type="task_tombstone")


@dataclass(frozen=True, slots=True)
class _PageSpec:
    subdir: Literal["detached", "releases"]
    kind: str
    max_hot_items: int
    max_hot_bytes: int
    max_page_items: int
    max_page_bytes: int
    item_cls: type[Any]
    page_cls: type[Any]


_DETACHED_SPEC: Final[_PageSpec] = _PageSpec(
    "detached",
    "detached_attempts_page",
    TASK_HOT_DETACHED_MAX_ITEMS,
    TASK_HOT_DETACHED_MAX_BYTES,
    TASK_DETACHED_PAGE_MAX_ITEMS,
    DETACHED_PAGE_MAX_BYTES,
    DetachedAttemptEntry,
    DetachedAttemptsPage,
)
_RELEASE_SPEC: Final[_PageSpec] = _PageSpec(
    "releases",
    "pending_releases_page",
    TASK_HOT_RELEASES_MAX_ITEMS,
    TASK_HOT_RELEASES_MAX_BYTES,
    TASK_RELEASE_PAGE_MAX_ITEMS,
    RELEASE_PAGE_MAX_BYTES,
    ReleaseDueRecord,
    PendingReleasesPage,
)


TaskPublishOutcome = Literal["won", "replayed", "lost", "unknown"]


@dataclass(frozen=True, slots=True)
class TaskPublishResult:
    """Typed outcome returned by ``TaskCellStore.publish_task_via_tx``."""

    outcome: TaskPublishOutcome
    snapshot: storage.CellSnapshot | None
    task: TaskAggregate | None
    decision: TxDecisionRecord | None
    proof: storage.WinnerProof | None = None
    winner_rev: kernel.Revision | None = None
    winner_tx_id: kernel.TxId | None = None
    unknown_reason: kernel.ReasonRef | None = None
    events: tuple[DomainEvent, ...] = ()


def _split_hot_decisions(
    previous_hot: Mapping[str, TxDecisionRecord],
    new_decisions: Sequence[TxDecisionRecord],
    *,
    cell_incarnation: kernel.Incarnation | None = None,
) -> tuple[dict[str, TxDecisionRecord], list[TxDecisionRecord]]:
    new_map: dict[str, TxDecisionRecord] = {}
    for rec in new_decisions:
        if type(rec) is not TxDecisionRecord:
            raise kernel.ValidationError("invalid_tx_decision", "Expected TxDecisionRecord.")
        _validate_cold_decision_budget(rec, cell_incarnation=cell_incarnation)
        if rec.tx_id.value in new_map:
            raise kernel.ConflictError(
                "tx_decision_already_exists", f"Duplicate tx_decision for tx_id={rec.tx_id.value!r}."
            )
        new_map[rec.tx_id.value] = rec
    if len(new_map) > TASK_HOT_DECISIONS_MAX_ITEMS or _hot_decisions_bytes(new_map) > TASK_HOT_DECISIONS_MAX_BYTES:
        raise kernel.ValidationError(
            "new_decisions_exceed_hot_budget",
            "Newly introduced tx_decisions exceed the hot budget and cannot be pre-archived before CAS commit.",
        )
    hot_existing = dict(previous_hot)
    evicted: list[TxDecisionRecord] = []
    while hot_existing and (
        len(hot_existing) + len(new_map) > TASK_HOT_DECISIONS_MAX_ITEMS
        or _hot_decisions_bytes({**hot_existing, **new_map}) > TASK_HOT_DECISIONS_MAX_BYTES
    ):
        evicted.append(hot_existing.pop(min(hot_existing, key=lambda key: (hot_existing[key].rev, key))))
    return {**hot_existing, **new_map}, evicted


def _plan_decision_index_pages(
    task_id: kernel.TaskId,
    evicted: Sequence[TxDecisionRecord],
    source_inc: kernel.Incarnation,
    tx_id: kernel.TxId,
    base_root: PageChainRoot | None,
) -> tuple[PageChainRoot | None, list[tuple[str, dict[str, Any]]]]:
    if not evicted:
        return base_root, []
    entries = [
        {
            "tx_id": rec.tx_id.value,
            "sha256": storage.sha256_bytes(
                storage.canonical_json_bytes(
                    rec.to_cold_dict(cell_incarnation=source_inc),
                    max_bytes=DECISION_COLD_MAX_BYTES,
                    record_type="tx_decision_cold",
                )
            ),
        }
        for rec in evicted
    ]
    budget = storage.PageBudget(max_items=_DECISION_INDEX_PAGE_MAX_ITEMS, max_bytes=_DECISION_INDEX_PAGE_MAX_BYTES)
    slices = storage.pack_pages(entries, budget=budget, header_overhead_bytes=_PAGE_HEADER_OVERHEAD_BYTES)
    tx_hash = _tx_hash(tx_id)
    start_index = 0 if base_root is None else base_root.page_index + 1
    prev_meta = (
        None
        if base_root is None
        else {"page_ref": base_root.page_ref, "page_index": base_root.page_index, "digest": base_root.digest.value}
    )
    planned: list[tuple[str, dict[str, Any]]] = []
    last_digest: kernel.Digest | None = None
    last_ref = ""
    last_index = start_index
    for page_slice in slices:
        last_index = start_index + page_slice.page_index
        filename = f"idx.{last_index:06d}.{tx_hash}.{secrets.token_hex(4)}.json"
        envelope: dict[str, Any] = {
            "schema_format": FORMAT_VERSION,
            "kind": _DECISION_INDEX_KIND,
            "task_id": task_id.value,
            "page_index": last_index,
            "prev_page": prev_meta,
            "items": list(page_slice.items),
        }
        encoded = storage.canonical_json_bytes(
            envelope, max_bytes=_DECISION_INDEX_PAGE_MAX_BYTES, record_type=_DECISION_INDEX_KIND
        )
        last_digest = kernel.Digest(storage.sha256_bytes(encoded))
        last_ref = f"decisions/{filename}"
        planned.append((filename, envelope))
        prev_meta = {"page_ref": last_ref, "page_index": last_index, "digest": last_digest.value}
    assert last_digest is not None
    total_items = (0 if base_root is None else base_root.total_live) + len(entries)
    return PageChainRoot(last_ref, last_index, last_digest, total_items), planned


def _check_immutable_updates(current: TaskAggregate, updates: Mapping[str, Any]) -> None:
    if "task_id" in updates and updates["task_id"] != current.task_id:
        raise kernel.ValidationError("immutable_task_field", "Field 'task_id' is immutable.")
    if "created_at" in updates and updates["created_at"] != current.created_at:
        raise kernel.ValidationError("immutable_task_field", "Field 'created_at' is immutable.")
    if (
        "submission_op_id" in updates
        and current.submission_op_id is not None
        and updates["submission_op_id"] != current.submission_op_id
    ):
        raise kernel.ValidationError("immutable_task_field", "Field 'submission_op_id' is immutable once set.")
    if "live_progress" in updates and updates["live_progress"] != current.live_progress:
        raise kernel.ValidationError("immutable_task_field", "Field 'live_progress' is immutable.")


class _IdempotentReplayHit(Exception):
    def __init__(self, result: TaskPublishResult) -> None:
        super().__init__("idempotent replay hit")
        self.result = result


def _split_hot_tail(items: Sequence[Any], spec: _PageSpec) -> tuple[tuple[Any, ...], list[Any]]:
    hot, evicted = list(items), []
    while hot and (
        len(hot) > spec.max_hot_items
        or storage.encoded_json_size([entry.to_dict() for entry in hot]) > spec.max_hot_bytes
    ):
        evicted.append(hot.pop(0))
    return tuple(hot), evicted


def _plan_page_chain(
    task_id: kernel.TaskId,
    items: Sequence[Any],
    tx_id: kernel.TxId,
    spec: _PageSpec,
    base_root: PageChainRoot | None,
) -> tuple[PageChainRoot | None, list[tuple[str, dict[str, Any]]]]:
    if not items:
        return base_root, []
    budget = storage.PageBudget(max_items=spec.max_page_items, max_bytes=spec.max_page_bytes)
    slices = storage.pack_pages(
        [item.to_dict() for item in items], budget=budget, header_overhead_bytes=_PAGE_HEADER_OVERHEAD_BYTES
    )
    tx_hash = _tx_hash(tx_id)
    start_index = 0 if base_root is None else base_root.page_index + 1
    prev_meta = (
        None
        if base_root is None
        else {"page_ref": base_root.page_ref, "page_index": base_root.page_index, "digest": base_root.digest.value}
    )
    planned: list[tuple[str, dict[str, Any]]] = []
    last_digest: kernel.Digest | None = None
    last_ref = ""
    last_index = start_index
    for page_slice in slices:
        last_index = start_index + page_slice.page_index
        filename = f"p{last_index:06d}.{tx_hash}.{secrets.token_hex(4)}.json"
        envelope: dict[str, Any] = {
            "schema_format": FORMAT_VERSION,
            "kind": spec.kind,
            "task_id": task_id.value,
            "page_index": last_index,
            "prev_page": prev_meta,
            "items": list(page_slice.items),
        }
        encoded = storage.canonical_json_bytes(envelope, max_bytes=spec.max_page_bytes, record_type=spec.kind)
        last_digest = kernel.Digest(storage.sha256_bytes(encoded))
        last_ref = f"{spec.subdir}/{filename}"
        planned.append((filename, envelope))
        prev_meta = {"page_ref": last_ref, "page_index": last_index, "digest": last_digest.value}
    assert last_digest is not None
    return PageChainRoot(
        last_ref, last_index, last_digest, (0 if base_root is None else base_root.total_live) + len(items)
    ), planned


class TaskCellStore:
    """Format-7 co-located Task cell store, overflow planner, archive writer, and verifier."""

    def __init__(
        self,
        layout: ProjectLayout | Path,
        *,
        storage: storage.DurableStore,
        locks: ProjectLockManager | None = None,
        blob_store: ProjectBlobStore | None = None,
        staging: storage.StagingArea | None = None,
    ) -> None:
        self._layout = layout if type(layout) is ProjectLayout else ProjectLayout(layout)
        self._storage = storage
        self._locks = locks if locks is not None else ProjectLockManager(self._layout)
        self._blobs = (
            blob_store if blob_store is not None else ProjectBlobStore(self._layout, storage=storage, locks=self._locks)
        )
        self._staging = staging if staging is not None else _new_staging(self._layout)

    def cell(self, task_id: kernel.TaskId | str) -> storage.VersionedCasCell:
        tid = task_id if type(task_id) is kernel.TaskId else kernel.TaskId(task_id)
        return storage.VersionedCasCell(
            self._layout.task_dir(tid), self._staging, max_bytes=TASK_MAX_BYTES, lock_key=self._locks.task_key(tid)
        )

    def _is_shared_lock_held(self, canonical_path: str) -> bool:
        return any(k.domain == "shared" and k.canonical_path == canonical_path for k, _ in self._locks.held_locks())

    def read_task(self, task_id: kernel.TaskId, *, ensure_durable: bool = False) -> TaskAggregate | None:
        """Read latest Task head safely under ``read_only_guard()`` (zero lock creation or writes)."""
        if type(task_id) is not kernel.TaskId:
            raise kernel.ValidationError("invalid_task_id", "Expected TaskId.")
        kernel.require_strict_bool(ensure_durable, "ensure_durable")
        schema_key, task_key = self._locks.schema_key(), self._locks.task_key(task_id)
        with ExitStack() as stack:
            if not self._is_shared_lock_held(schema_key.canonical_path) and not self._is_shared_lock_held(
                task_key.canonical_path
            ):
                acq = stack.enter_context(self._locks.shared(schema_key, create=False))
                if acq.is_missing:
                    return None
                if not acq.acquired:
                    _fail("schema_lock_unavailable", acq.reason, ProjectReasonCode.LOCK_CONTENDED)
            res = self.cell(task_id).read_latest(ensure_durable=ensure_durable)
            if isinstance(res, storage.CellReadEmpty):
                return None
            if isinstance(res, storage.CellReadIndeterminate):
                _fail("task_cell_indeterminate", res.reason, ProjectReasonCode.DURABILITY_UNKNOWN)
            agg = TaskAggregate.from_cell_snapshot(res.snapshot)
            if agg.task_id != task_id:
                _fail("corrupt_task_cell", f"Task cell {task_id.value!r} holds {agg.task_id.value!r}.")
            return agg

    def _write_immutable_json_idempotent(
        self, path: Path, payload: Mapping[str, Any], *, max_bytes: int, record_type: str
    ) -> Path:
        encoded = storage.canonical_json_bytes(payload, max_bytes=max_bytes, record_type=record_type)
        expected_digest = storage.sha256_bytes(encoded)
        staging_dir = self._staging.generation_dir()
        self._storage.ensure_directory(staging_dir, mode=0o755)
        try:
            self._storage.create_if_absent_json(path, payload, max_bytes=max_bytes, staging_dir=staging_dir)
        except storage.AlreadyExistsError as exc:
            existing_raw = self._storage.read_bytes_limited(path, max_bytes=max_bytes, record_type=record_type)
            if storage.sha256_bytes(existing_raw) != expected_digest:
                raise kernel.ConflictError("immutable_artifact_conflict", f"Conflict at {path}.") from exc
            self._storage.ensure_file_and_parent_durable(path, expected_sha256=expected_digest, max_bytes=max_bytes)
        return path

    def _write_archive(
        self,
        directory: Path,
        filename: str,
        payload: Mapping[str, Any],
        *,
        max_bytes: int,
        record_type: str,
        mutation_fence: storage.MutationFence | None,
    ) -> Path:
        with storage.fenced_mutations(mutation_fence):
            self._storage.ensure_directory(directory, mode=0o755)
            path = self._write_immutable_json_idempotent(
                directory / filename, payload, max_bytes=max_bytes, record_type=record_type
            )
            self._storage.fsync_directory(directory)
        return path

    def _read_page(
        self,
        task_id: kernel.TaskId,
        page_ref: str,
        spec: _PageSpec,
        *,
        expected_digest: kernel.Digest | None,
        ensure_durable: bool,
    ) -> Any:
        checked_ref = _validate_page_ref(page_ref, spec.subdir)
        page_path = self._layout.task_dir(task_id) / checked_ref
        err_code = "release_page_unavailable" if spec.subdir == "releases" else "detached_page_unavailable"
        try:
            raw_page = storage.read_immutable_page(
                page_path,
                max_bytes=spec.max_page_bytes,
                expected_sha256=None if expected_digest is None else expected_digest.value,
                ensure_durable=ensure_durable,
            )
            m = _req_keys(raw_page, _PAGE_ENVELOPE_KEYS, spec.kind)
            if (
                m["schema_format"] != FORMAT_VERSION
                or m["kind"] != spec.kind
                or m["task_id"] != task_id.value
                or type(m["items"]) is not list
            ):
                _fail(err_code, f"Corrupt {spec.subdir} page: {checked_ref}.", ProjectReasonCode.DURABILITY_UNKNOWN)
            page_index = kernel.require_strict_int(m["page_index"], "page_index", min_value=0)
            prev_page = None
            if m["prev_page"] is not None:
                pm = _req_keys(m["prev_page"], _PAGE_PREV_KEYS, f"{spec.subdir}.prev_page")
                prev_page = PageChainRoot(
                    _validate_page_ref(pm["page_ref"], spec.subdir), pm["page_index"], kernel.Digest(pm["digest"]), 1
                )
            items = tuple(spec.item_cls.from_dict(item) for item in m["items"])
            digest = expected_digest or kernel.Digest(storage.canonical_json_digest(raw_page))
            return spec.page_cls(task_id, checked_ref, page_index, prev_page, items, digest)
        except (storage.IoBoundaryViolationError, storage.ReadOnlyViolationError, kernel.FailClosedError):
            raise
        except (storage.StorageError, OSError, kernel.ValidationError, ValueError, TypeError) as exc:
            raise kernel.FailClosedError(
                err_code,
                f"Unavailable or corrupt {spec.subdir} page {checked_ref}: {exc}",
                reason=project_reason(ProjectReasonCode.DURABILITY_UNKNOWN),
            ) from exc

    def _iter_chain_items(
        self, task_id: kernel.TaskId, root: PageChainRoot | None, spec: _PageSpec, *, ensure_durable: bool
    ) -> list[Any]:
        if root is None:
            return []
        err_code = "release_page_unavailable" if spec.subdir == "releases" else "detached_page_unavailable"
        chunks: list[tuple[Any, ...]] = []
        seen: set[str] = set()
        cursor: PageChainRoot | None = root
        expected_index, total = root.page_index, 0
        while cursor is not None:
            if cursor.page_ref in seen:
                _fail(err_code, f"Cycle in {spec.subdir} chain.", ProjectReasonCode.DURABILITY_UNKNOWN)
            seen.add(cursor.page_ref)
            page = self._read_page(
                task_id, cursor.page_ref, spec, expected_digest=cursor.digest, ensure_durable=ensure_durable
            )
            if page.page_index != expected_index:
                _fail(err_code, f"Page index mismatch in {spec.subdir}.", ProjectReasonCode.DURABILITY_UNKNOWN)
            chunks.append(page.items)
            total += len(page.items)
            cursor, expected_index = page.prev_page, expected_index - 1
        if total != root.total_live:
            _fail(err_code, f"Count mismatch in {spec.subdir} chain.", ProjectReasonCode.DURABILITY_UNKNOWN)
        return [item for chunk in reversed(chunks) for item in chunk]

    def _write_planned_pages(
        self, task_id: kernel.TaskId, spec: _PageSpec, planned: Sequence[tuple[str, dict[str, Any]]]
    ) -> None:
        if not planned:
            return
        pages_dir = (
            self._layout.task_detached_dir(task_id)
            if spec.subdir == "detached"
            else self._layout.task_releases_dir(task_id)
        )
        staging_dir = self._staging.generation_dir()
        budget = storage.PageBudget(max_items=spec.max_page_items, max_bytes=spec.max_page_bytes)
        self._storage.ensure_directory(pages_dir, mode=0o755)
        self._storage.ensure_directory(staging_dir, mode=0o755)
        for filename, envelope in planned:
            storage.write_immutable_page(pages_dir / filename, envelope, budget=budget, staging_dir=staging_dir)
        self._storage.fsync_directory(pages_dir)

    def _plan_list_update(
        self,
        task_id: kernel.TaskId,
        current_hot: Sequence[Any],
        current_root: PageChainRoot | None,
        *,
        spec: _PageSpec,
        add_items: Sequence[Any],
        remove_ids: frozenset[str],
        key_fn: Callable[[Any], str],
        tx_id: kernel.TxId,
    ) -> tuple[tuple[Any, ...], PageChainRoot | None, list[tuple[str, dict[str, Any]]]]:
        if not add_items and not remove_ids:
            return tuple(current_hot), current_root, []
        hot_kept = [item for item in current_hot if key_fn(item) not in remove_ids]
        unresolved = remove_ids - ({key_fn(item) for item in current_hot} & remove_ids)
        if unresolved and current_root is not None:
            cold = self._iter_chain_items(task_id, current_root, spec, ensure_durable=True)
            surviving = [item for item in cold if key_fn(item) not in unresolved]
            new_hot, evicted = _split_hot_tail([*surviving, *hot_kept, *add_items], spec)
            return new_hot, *_plan_page_chain(task_id, evicted, tx_id, spec, base_root=None)
        new_hot, evicted = _split_hot_tail([*hot_kept, *add_items], spec)
        return new_hot, *_plan_page_chain(task_id, evicted, tx_id, spec, base_root=current_root)

    def resolve_depends_on_task_ids(self, aggregate: TaskAggregate) -> tuple[kernel.TaskId, ...]:
        """Resolve inline or blob-spilled ``depends_on_task_ids`` for ``aggregate``."""
        if aggregate.depends_on_blob_ref is None:
            return aggregate.depends_on_task_ids
        m = _req_keys(self._blobs.read_json(aggregate.depends_on_blob_ref), _DEPENDS_BLOB_KEYS, "task_depends_on")
        if (
            m["schema_format"] != FORMAT_VERSION
            or m["kind"] != _DEPENDS_ON_BLOB_KIND
            or m["task_id"] != aggregate.task_id.value
            or type(m["depends_on_task_ids"]) is not list
        ):
            _fail("corrupt_depends_on_blob", f"Invalid depends_on blob for {aggregate.task_id.value!r}.")
        return _validate_depends_ids([kernel.TaskId(x) for x in m["depends_on_task_ids"]], aggregate.task_id)

    def resolve_spec_payload(self, aggregate: TaskAggregate) -> Mapping[str, Any] | None:
        """Return inline spec payload or read overflowed spec from ``ProjectBlobStore``."""
        return (
            self._blobs.read_json(aggregate.spec_ref.blob_ref)
            if aggregate.spec_ref.blob_ref
            else aggregate.spec_ref.inline_spec
        )

    def _resolve_authoritative_head(
        self,
        task_id: kernel.TaskId,
        *,
        snapshot: TaskAggregate | None,
        ensure_durable: bool,
        compare_field: Literal["pending_releases", "tx_decisions"] | None = None,
    ) -> TaskAggregate | None:
        if not ensure_durable:
            return snapshot if snapshot is not None else self.read_task(task_id, ensure_durable=False)
        authoritative = self.read_task(task_id, ensure_durable=True)
        if snapshot is None:
            return authoritative
        if authoritative is None:
            _fail(
                "unverified_task_snapshot",
                f"Caller-supplied snapshot has no winning Task head for {task_id.value!r}.",
                ProjectReasonCode.DURABILITY_UNKNOWN,
            )
        mismatch = (
            snapshot.task_id != authoritative.task_id
            or snapshot.rev != authoritative.rev
            or snapshot.cell_incarnation != authoritative.cell_incarnation
            or (compare_field is not None and getattr(snapshot, compare_field) != getattr(authoritative, compare_field))
        )
        if mismatch:
            raise kernel.ConflictError(
                "stale_task_snapshot",
                f"Caller-supplied snapshot does not match winning Task head for {task_id.value!r}.",
            )
        return authoritative

    def _read_verified_decision_index_page(
        self,
        task_id: kernel.TaskId,
        cursor: PageChainRoot,
        checked_ref: str,
        *,
        expected_index: int,
        ensure_durable: bool,
    ) -> tuple[list[tuple[kernel.TxId, str]], PageChainRoot | None]:
        page_path = self._layout.task_dir(task_id) / checked_ref
        try:
            raw_page = storage.read_immutable_page(
                page_path,
                max_bytes=_DECISION_INDEX_PAGE_MAX_BYTES,
                expected_sha256=cursor.digest.value,
                ensure_durable=ensure_durable,
            )
            m = _req_keys(raw_page, _PAGE_ENVELOPE_KEYS, _DECISION_INDEX_KIND)
            if (
                m["schema_format"] != FORMAT_VERSION
                or m["kind"] != _DECISION_INDEX_KIND
                or m["task_id"] != task_id.value
                or type(m["items"]) is not list
            ):
                _fail(
                    "tx_decision_index_unavailable",
                    f"Corrupt decision index page: {checked_ref}.",
                    ProjectReasonCode.DURABILITY_UNKNOWN,
                )
            page_index = kernel.require_strict_int(m["page_index"], "page_index", min_value=0)
            if page_index != expected_index:
                _fail(
                    "tx_decision_index_unavailable",
                    f"Decision index page_index mismatch: {page_index} != {expected_index}.",
                    ProjectReasonCode.DURABILITY_UNKNOWN,
                )
            page_entries: list[tuple[kernel.TxId, str]] = []
            for raw_item in m["items"]:
                entry = _req_keys(raw_item, frozenset({"tx_id", "sha256"}), "tx_decision_index_entry")
                page_entries.append((kernel.TxId(entry["tx_id"]), kernel.Digest(entry["sha256"]).value))
            prev_raw = m["prev_page"]
            if prev_raw is None:
                next_cursor: PageChainRoot | None = None
            else:
                pm = _req_keys(prev_raw, _PAGE_PREV_KEYS, "decisions.prev_page")
                next_cursor = PageChainRoot(
                    _validate_page_ref(pm["page_ref"], "decisions"),
                    pm["page_index"],
                    kernel.Digest(pm["digest"]),
                    1,
                )
            return page_entries, next_cursor
        except (storage.IoBoundaryViolationError, storage.ReadOnlyViolationError, kernel.FailClosedError):
            raise
        except (storage.StorageError, OSError, kernel.ValidationError, ValueError, TypeError) as exc:
            raise kernel.FailClosedError(
                "tx_decision_index_unavailable",
                f"Unavailable or corrupt decision index page {checked_ref}: {exc}",
                reason=project_reason(ProjectReasonCode.DURABILITY_UNKNOWN),
            ) from exc

    def collect_verified_cold_index_entries(
        self, task_id: kernel.TaskId, root: PageChainRoot, *, ensure_durable: bool
    ) -> list[tuple[kernel.TxId, str]]:
        """Walk the full ``cold_index_root`` chain, verifying integrity and total count."""
        seen_pages: set[str] = set()
        seen_tx_ids: set[str] = set()
        entries: list[tuple[kernel.TxId, str]] = []
        cursor: PageChainRoot | None = root
        expected_index = root.page_index
        total = 0
        while cursor is not None:
            if cursor.page_ref in seen_pages:
                _fail(
                    "tx_decision_index_unavailable",
                    "Cycle in decision index chain.",
                    ProjectReasonCode.DURABILITY_UNKNOWN,
                )
            seen_pages.add(cursor.page_ref)
            checked_ref = _validate_page_ref(cursor.page_ref, "decisions")
            page_entries, cursor = self._read_verified_decision_index_page(
                task_id, cursor, checked_ref, expected_index=expected_index, ensure_durable=ensure_durable
            )
            for entry_tx, entry_sha in page_entries:
                if entry_tx.value in seen_tx_ids:
                    _fail(
                        "tx_decision_index_unavailable",
                        f"Duplicate tx_id {entry_tx.value!r} in decision index chain.",
                        ProjectReasonCode.DURABILITY_UNKNOWN,
                    )
                seen_tx_ids.add(entry_tx.value)
                entries.append((entry_tx, entry_sha))
                total += 1
            expected_index -= 1
        if total != root.total_live:
            _fail(
                "tx_decision_index_unavailable",
                f"Decision index count mismatch: {total} != {root.total_live}.",
                ProjectReasonCode.DURABILITY_UNKNOWN,
            )
        return entries

    def _collect_verified_cold_index_entries(
        self, task_id: kernel.TaskId, root: PageChainRoot, *, ensure_durable: bool
    ) -> list[tuple[kernel.TxId, str]]:
        return self.collect_verified_cold_index_entries(task_id, root, ensure_durable=ensure_durable)

    def _lookup_cold_index_sha256(
        self, task_id: kernel.TaskId, root: PageChainRoot, tx_id: kernel.TxId, *, ensure_durable: bool
    ) -> str | None:
        for entry_tx, entry_sha in self.collect_verified_cold_index_entries(
            task_id, root, ensure_durable=ensure_durable
        ):
            if entry_tx == tx_id:
                return entry_sha
        return None

    def _read_cold_decision_with_incarnation(
        self,
        task_id: kernel.TaskId,
        tx_id: kernel.TxId,
        *,
        expected_sha256: str | None = None,
        ensure_durable: bool = False,
    ) -> tuple[TxDecisionRecord, kernel.Incarnation | None] | None:
        decisions_dir = self._layout.task_decisions_dir(task_id)
        cold_path = self._layout.task_decision_file(task_id, tx_id)
        storage.check_io_boundary(decisions_dir)
        with storage.open_directory_nofollow(decisions_dir) as dir_fd:
            try:
                raw = self._storage.read_bytes_limited_at(
                    dir_fd,
                    f"{tx_id.value}.json",
                    max_bytes=DECISION_COLD_MAX_BYTES,
                    record_type="tx_decision_cold",
                )
            except FileNotFoundError:
                return None
        actual_sha256 = storage.sha256_bytes(raw)
        if expected_sha256 is not None and actual_sha256 != expected_sha256:
            _fail(
                "tx_decision_cold_corrupt",
                f"Cold decision SHA-256 mismatch at {cold_path}.",
                ProjectReasonCode.DURABILITY_UNKNOWN,
            )
        if ensure_durable:
            self._storage.ensure_file_and_parent_durable(
                cold_path, expected_sha256=actual_sha256, max_bytes=DECISION_COLD_MAX_BYTES
            )
        decoded = storage.decode_strict_json_object(
            raw, max_bytes=DECISION_COLD_MAX_BYTES, record_type="tx_decision_cold"
        )
        record, cold_inc = TxDecisionRecord.from_cold_with_incarnation(decoded)
        if record.tx_id != tx_id:
            _fail("corrupt_tx_decision_cold", f"Cold decision tx_id mismatch at {cold_path}.")
        return record, cold_inc

    def read_verified_cold_decision(
        self,
        head: TaskAggregate,
        tx_id: kernel.TxId,
        *,
        expected_sha256: str,
        ensure_durable: bool = False,
    ) -> TxDecisionRecord:
        """Read one indexed cold decision and verify existence, digest, and head provenance."""
        if head.cell_incarnation is None or head.rev is None:
            _fail(
                "tx_decision_cold_corrupt",
                f"Task head missing provenance for cold tx_id={tx_id.value!r}.",
                ProjectReasonCode.DURABILITY_UNKNOWN,
            )
        try:
            loaded = self._read_cold_decision_with_incarnation(
                head.task_id, tx_id, expected_sha256=expected_sha256, ensure_durable=ensure_durable
            )
        except FileNotFoundError:
            _fail(
                "tx_decision_cold_corrupt",
                f"Indexed cold decision missing for tx_id={tx_id.value!r}.",
                ProjectReasonCode.DURABILITY_UNKNOWN,
            )
        if loaded is None:
            _fail(
                "tx_decision_cold_corrupt",
                f"Indexed cold decision missing for tx_id={tx_id.value!r}.",
                ProjectReasonCode.DURABILITY_UNKNOWN,
            )
        record, cold_inc = loaded
        if cold_inc != head.cell_incarnation or record.rev > head.rev.value:
            _fail(
                "tx_decision_cold_corrupt",
                f"Indexed cold decision provenance mismatch for tx_id={tx_id.value!r}.",
                ProjectReasonCode.DURABILITY_UNKNOWN,
            )
        return record

    def _verify_cold_index_extension(
        self,
        task_id: kernel.TaskId,
        previous_root: PageChainRoot | None,
        candidate_root: PageChainRoot | None,
        *,
        ensure_durable: bool,
    ) -> dict[str, str]:
        """Verify ``candidate_root`` strictly extends ``previous_root`` and return newly appended entries."""
        if candidate_root is None:
            raise kernel.ConflictError(
                "tx_decision_cold_index_replaced",
                "Cannot drop cold_index_root when evicting hot decisions.",
            )
        prev_stop = (
            None
            if previous_root is None
            else (previous_root.page_ref, previous_root.page_index, previous_root.digest.value)
        )
        expected_index = candidate_root.page_index
        cursor: PageChainRoot | None = candidate_root
        seen_refs: set[str] = set()
        appended: dict[str, str] = {}
        matched_previous = False
        while cursor is not None:
            if prev_stop is not None and (cursor.page_ref, cursor.page_index, cursor.digest.value) == prev_stop:
                if cursor.page_index != expected_index:
                    raise kernel.ConflictError(
                        "tx_decision_cold_index_replaced",
                        f"Eviction cold_index_root page_index gap: predecessor={cursor.page_index}, expected={expected_index}.",
                    )
                matched_previous = True
                break
            checked_ref = _validate_page_ref(cursor.page_ref, "decisions")
            if checked_ref in seen_refs:
                _fail(
                    "tx_decision_index_unavailable",
                    f"Cycle detected in decision index chain: {checked_ref}.",
                    ProjectReasonCode.DURABILITY_UNKNOWN,
                )
            seen_refs.add(checked_ref)
            page_entries, cursor = self._read_verified_decision_index_page(
                task_id, cursor, checked_ref, expected_index=expected_index, ensure_durable=ensure_durable
            )
            for entry_tx, entry_sha in page_entries:
                if entry_tx.value in appended:
                    _fail(
                        "tx_decision_index_unavailable",
                        f"Duplicate tx_id {entry_tx.value!r} in appended decision index pages.",
                        ProjectReasonCode.DURABILITY_UNKNOWN,
                    )
                appended[entry_tx.value] = entry_sha
            expected_index -= 1
        if prev_stop is not None and not matched_previous:
            raise kernel.ConflictError(
                "tx_decision_cold_index_replaced",
                "Eviction cold_index_root does not extend previous winning cold_index_root.",
            )
        if prev_stop is None and expected_index != -1:
            raise kernel.ConflictError(
                "tx_decision_cold_index_replaced",
                f"Initial cold_index_root must terminate at page_index 0 (expected_index={expected_index}).",
            )
        expected_total = (0 if previous_root is None else previous_root.total_live) + len(appended)
        if candidate_root.total_live != expected_total:
            raise kernel.ConflictError(
                "tx_decision_cold_index_replaced",
                f"Decision index total_live ({candidate_root.total_live}) != expected ({expected_total}).",
            )
        return appended

    def _assert_decision_absent(self, task_id: kernel.TaskId, current: TaskAggregate, tx_id: kernel.TxId) -> None:
        if tx_id.value in current.tx_decisions.hot:
            raise kernel.ConflictError(
                "tx_decision_already_exists", f"Decision already exists in hot table for tx_id={tx_id.value!r}."
            )
        if current.tx_decisions.cold_count == 0 or current.tx_decisions.cold_index_root is None:
            return
        indexed_sha = self._lookup_cold_index_sha256(
            task_id, current.tx_decisions.cold_index_root, tx_id, ensure_durable=True
        )
        if indexed_sha is not None:
            raise kernel.ConflictError(
                "tx_decision_already_exists",
                f"Decision already exists in cold archive index for tx_id={tx_id.value!r}.",
            )

    def lookup_tx_decision(
        self,
        task_id: kernel.TaskId,
        tx_id: kernel.TxId,
        *,
        snapshot: TaskAggregate | None = None,
        ensure_durable: bool = False,
    ) -> TxDecisionRecord | None:
        """Check hot ``tx_decisions`` first, then ``cold_index_root``-bound cold decisions."""
        head = self._resolve_authoritative_head(
            task_id, snapshot=snapshot, ensure_durable=ensure_durable, compare_field="tx_decisions"
        )
        if head is None:
            return None
        if tx_id.value in head.tx_decisions.hot:
            return head.tx_decisions.hot[tx_id.value]
        root = head.tx_decisions.cold_index_root
        if head.tx_decisions.cold_count == 0 or root is None or head.cell_incarnation is None or head.rev is None:
            return None
        expected_sha256 = self._lookup_cold_index_sha256(task_id, root, tx_id, ensure_durable=ensure_durable)
        if expected_sha256 is None:
            return None
        return self.read_verified_cold_decision(
            head, tx_id, expected_sha256=expected_sha256, ensure_durable=ensure_durable
        )

    def find_historical_terminal_decision(
        self,
        task_id: kernel.TaskId,
        attempt_id: kernel.AttemptId,
        *,
        snapshot: TaskAggregate | None = None,
        ensure_durable: bool = True,
    ) -> TxDecisionRecord | None:
        """Return the highest-rev committed ``HISTORICAL_TERMINAL`` decision for ``attempt_id``.

        Short-circuits immediately on a hot match without touching ``cold_index_root``.
        Otherwise validates the cold index chain in a single O(N) pass and fails closed
        on any malformed, missing, corrupt, cyclic, or provenance-mismatched page/record.
        """
        head = self._resolve_authoritative_head(
            task_id, snapshot=snapshot, ensure_durable=ensure_durable, compare_field="tx_decisions"
        )
        if head is None:
            return None
        best: TxDecisionRecord | None = None
        for rec in head.tx_decisions.hot.values():
            if (
                rec.subject_kind is kernel.TxSubjectKind.HISTORICAL_TERMINAL
                and rec.outcome == "committed"
                and rec.summary.get("attempt_id") == attempt_id.value
                and (best is None or rec.rev > best.rev)
            ):
                best = rec
        if best is not None:
            return best
        root = head.tx_decisions.cold_index_root
        if head.tx_decisions.cold_count == 0 or root is None or head.cell_incarnation is None or head.rev is None:
            return None
        for entry_tx, expected_sha256 in self.collect_verified_cold_index_entries(
            task_id, root, ensure_durable=ensure_durable
        ):
            record = self.read_verified_cold_decision(
                head, entry_tx, expected_sha256=expected_sha256, ensure_durable=ensure_durable
            )
            if (
                record.subject_kind is kernel.TxSubjectKind.HISTORICAL_TERMINAL
                and record.outcome == "committed"
                and record.summary.get("attempt_id") == attempt_id.value
                and (best is None or record.rev > best.rev)
            ):
                best = record
        return best

    def find_terminal_decision_for_attempt(
        self,
        task_id: kernel.TaskId,
        attempt_id: kernel.AttemptId,
        *,
        snapshot: TaskAggregate | None = None,
        ensure_durable: bool = True,
    ) -> TxDecisionRecord | None:
        """Return the highest-rev committed terminal decision for ``attempt_id``.

        Checks hot ``tx_decisions`` first, then validates the cold index chain in a single
        O(N) pass and fails closed on any corrupt, missing, or provenance-mismatched entry.
        """
        head = self._resolve_authoritative_head(
            task_id, snapshot=snapshot, ensure_durable=ensure_durable, compare_field="tx_decisions"
        )
        if head is None:
            return None

        def _matches(rec: TxDecisionRecord) -> bool:
            if rec.outcome != "committed":
                return False
            is_terminal_subject = rec.subject_kind in (
                kernel.TxSubjectKind.HISTORICAL_TERMINAL,
                kernel.TxSubjectKind.TERMINAL_ATTEMPT,
            )
            is_unconsumed_close = rec.op_kind in ("close_unconsumed", "expire_prelaunch")
            is_unconsumed_supersede = rec.op_kind == "supersede" and rec.summary.get("launch_was_unconsumed") is True
            if not (is_terminal_subject or is_unconsumed_close or is_unconsumed_supersede):
                return False
            return rec.summary.get("attempt_id") == attempt_id.value

        best: TxDecisionRecord | None = None
        for rec in head.tx_decisions.hot.values():
            if _matches(rec) and (best is None or rec.rev > best.rev):
                best = rec
        if best is not None:
            return best
        root = head.tx_decisions.cold_index_root
        if head.tx_decisions.cold_count == 0 or root is None or head.cell_incarnation is None or head.rev is None:
            return None
        for entry_tx, expected_sha256 in self.collect_verified_cold_index_entries(
            task_id, root, ensure_durable=ensure_durable
        ):
            record = self.read_verified_cold_decision(
                head, entry_tx, expected_sha256=expected_sha256, ensure_durable=ensure_durable
            )
            if _matches(record) and (best is None or record.rev > best.rev):
                best = record
        return best

    def read_detached_attempts_page(
        self,
        task_id: kernel.TaskId,
        page_ref: str,
        *,
        expected_digest: kernel.Digest | None = None,
        ensure_durable: bool = False,
    ) -> DetachedAttemptsPage:
        """Read and verify one object-local ``detached/`` page."""
        return self._read_page(
            task_id, page_ref, _DETACHED_SPEC, expected_digest=expected_digest, ensure_durable=ensure_durable
        )

    def iter_detached_live_attempts(
        self, task_id: kernel.TaskId, *, snapshot: TaskAggregate | None = None, ensure_durable: bool = False
    ) -> tuple[DetachedAttemptEntry, ...]:
        """Return all detached live attempts across cold page chain + hot buffer."""
        head = snapshot if snapshot is not None else self.read_task(task_id, ensure_durable=ensure_durable)
        if head is None:
            return ()
        return (
            *self._iter_chain_items(
                task_id,
                head.detached_live_attempts.detached_attempts_root,
                _DETACHED_SPEC,
                ensure_durable=ensure_durable,
            ),
            *head.detached_live_attempts.hot,
        )

    def read_pending_releases_page(
        self,
        task_id: kernel.TaskId,
        page_ref: str,
        *,
        expected_digest: kernel.Digest | None = None,
        ensure_durable: bool = False,
    ) -> PendingReleasesPage:
        """Read and verify one object-local ``releases/`` page (fail-closed on missing/corrupt)."""
        return self._read_page(
            task_id, page_ref, _RELEASE_SPEC, expected_digest=expected_digest, ensure_durable=ensure_durable
        )

    def iter_pending_releases(
        self, task_id: kernel.TaskId, *, snapshot: TaskAggregate | None = None, ensure_durable: bool = False
    ) -> tuple[ReleaseDueRecord, ...]:
        """Return all winning-referenced pending releases (unreferenced cold pages have zero authority)."""
        head = self._resolve_authoritative_head(
            task_id, snapshot=snapshot, ensure_durable=ensure_durable, compare_field="pending_releases"
        )
        if head is None:
            return ()
        return (
            *self._iter_chain_items(
                task_id, head.pending_releases.pending_releases_root, _RELEASE_SPEC, ensure_durable=ensure_durable
            ),
            *head.pending_releases.hot,
        )

    def read_release_due(
        self,
        task_id: kernel.TaskId,
        effect_id: str,
        *,
        snapshot: TaskAggregate | None = None,
        ensure_durable: bool = False,
    ) -> ReleaseDueRecord | None:
        """Lookup a release-due record strictly from winning head hot items or referenced cold pages."""
        kernel.require_identifier(effect_id, "effect_id")
        head = self._resolve_authoritative_head(
            task_id, snapshot=snapshot, ensure_durable=ensure_durable, compare_field="pending_releases"
        )
        if head is None:
            return None
        for item in (
            *head.pending_releases.hot,
            *self._iter_chain_items(
                task_id, head.pending_releases.pending_releases_root, _RELEASE_SPEC, ensure_durable=ensure_durable
            ),
        ):
            if item.effect_id == effect_id:
                return item
        return None

    def _plan_spec_and_deps(
        self,
        aggregate: TaskAggregate,
        spec_ref: TaskSpecRef,
        inline_spec: Mapping[str, Any] | None,
        depends_on_task_ids: Sequence[kernel.TaskId] | None,
    ) -> tuple[TaskSpecRef, tuple[kernel.TaskId, ...], str | None, list[dict[str, Any]]]:
        blobs: list[dict[str, Any]] = []
        if inline_spec is not None:
            frozen_spec = _thaw_json(_freeze_map(inline_spec, "inline_spec"))
            spec_digest = kernel.Digest(storage.canonical_json_digest(frozen_spec))
            overflow = storage.encoded_json_size(frozen_spec) > TASK_SPEC_INLINE_MAX_BYTES
            if overflow:
                blobs.append(frozen_spec)
            spec_ref = replace(
                spec_ref,
                spec_digest=spec_digest,
                inline_spec=None if overflow else frozen_spec,
                blob_ref=format_blob_ref(spec_digest) if overflow else None,
            )
        dep_ids, dep_blob_ref = aggregate.depends_on_task_ids, aggregate.depends_on_blob_ref
        if depends_on_task_ids is not None:
            normalized = _validate_depends_ids(depends_on_task_ids, aggregate.task_id, sort_unique=True)
            if (
                len(normalized) > TASK_DEPENDS_ON_MAX_ITEMS
                or storage.encoded_json_size([t.value for t in normalized]) > TASK_DEPENDS_ON_MAX_BYTES
            ):
                dep_payload = {
                    "schema_format": FORMAT_VERSION,
                    "kind": _DEPENDS_ON_BLOB_KIND,
                    "task_id": aggregate.task_id.value,
                    "depends_on_task_ids": [t.value for t in normalized],
                }
                blobs.append(dep_payload)
                dep_ids, dep_blob_ref = (), format_blob_ref(storage.canonical_json_digest(dep_payload))
            else:
                dep_ids, dep_blob_ref = normalized, None
        return spec_ref, dep_ids, dep_blob_ref, blobs

    def prepare_overflows(
        self,
        aggregate: TaskAggregate,
        *,
        tx_id: kernel.TxId,
        inline_spec: Mapping[str, Any] | None = None,
        depends_on_task_ids: Sequence[kernel.TaskId] | None = None,
        add_decisions: Sequence[TxDecisionRecord] = (),
        add_detached: Sequence[DetachedAttemptEntry] = (),
        settle_detached_attempt_ids: Sequence[kernel.AttemptId] = (),
        add_releases: Sequence[ReleaseDueRecord] = (),
        ack_release_effect_ids: Sequence[str] = (),
        updated_at: datetime | str | None = None,
        **head_updates: Any,
    ) -> tuple[TaskAggregate, Callable[[], None]]:
        """Plan all blob/decision/page overflows and return ``(bounded_head, pre_commit_writes)``."""
        if type(aggregate) is not TaskAggregate or type(tx_id) is not kernel.TxId:
            raise kernel.ValidationError("invalid_prepare_args", "Expected TaskAggregate and TxId.")
        task_id = aggregate.task_id
        _check_immutable_updates(aggregate, head_updates)
        spec_ref, dep_ids, dep_blob_ref, blobs_to_write = self._plan_spec_and_deps(
            aggregate, head_updates.pop("spec_ref", aggregate.spec_ref), inline_spec, depends_on_task_ids
        )
        for rec in add_decisions:
            if type(rec) is not TxDecisionRecord:
                raise kernel.ValidationError("invalid_tx_decision", "Expected TxDecisionRecord.")
            self._assert_decision_absent(task_id, aggregate, rec.tx_id)
        source_inc = aggregate.cell_incarnation
        source_rev = aggregate.rev
        hot_decisions, evicted_decisions = _split_hot_decisions(
            aggregate.tx_decisions.hot, add_decisions, cell_incarnation=source_inc
        )
        next_cold_index_root = aggregate.tx_decisions.cold_index_root
        decision_index_pages: list[tuple[str, dict[str, Any]]] = []
        if evicted_decisions:
            if source_inc is None or source_rev is None or source_rev.value < 1:
                raise kernel.ConflictError(
                    "unverified_eviction_provenance",
                    "Cannot evict tx_decisions from an unpublished TaskAggregate.",
                )
            for rec in evicted_decisions:
                storage.canonical_json_bytes(
                    rec.to_cold_dict(cell_incarnation=source_inc),
                    max_bytes=DECISION_COLD_MAX_BYTES,
                    record_type="tx_decision_cold",
                )
            next_cold_index_root, decision_index_pages = _plan_decision_index_pages(
                task_id, evicted_decisions, source_inc, tx_id, aggregate.tx_decisions.cold_index_root
            )
        hot_det, det_root, det_pages = self._plan_list_update(
            task_id,
            aggregate.detached_live_attempts.hot,
            aggregate.detached_live_attempts.detached_attempts_root,
            spec=_DETACHED_SPEC,
            add_items=add_detached,
            remove_ids=frozenset(aid.value for aid in settle_detached_attempt_ids),
            key_fn=lambda item: item.attempt_id.value,
            tx_id=tx_id,
        )
        hot_rel, rel_root, rel_pages = self._plan_list_update(
            task_id,
            aggregate.pending_releases.hot,
            aggregate.pending_releases.pending_releases_root,
            spec=_RELEASE_SPEC,
            add_items=add_releases,
            remove_ids=frozenset(kernel.require_identifier(eid, "effect_id") for eid in ack_release_effect_ids),
            key_fn=lambda item: item.effect_id,
            tx_id=tx_id,
        )
        bounded = replace(
            aggregate,
            updated_at=_normalize_utc(updated_at) if updated_at is not None else aggregate.updated_at,
            spec_ref=spec_ref,
            depends_on_task_ids=dep_ids,
            depends_on_blob_ref=dep_blob_ref,
            tx_decisions=TxDecisionTable(
                hot_decisions, aggregate.tx_decisions.cold_count + len(evicted_decisions), next_cold_index_root
            ),
            detached_live_attempts=DetachedAttemptsState(hot_det, det_root),
            pending_releases=PendingReleasesState(hot_rel, rel_root),
            rev=None,
            cell_incarnation=None,
            **head_updates,
        )

        def _pre_commit_writes() -> None:
            for blob_payload in blobs_to_write:
                self._blobs.put_json(blob_payload)
            if evicted_decisions:
                winning = self.read_task(task_id, ensure_durable=True)
                if winning is None or winning.cell_incarnation != source_inc or winning.rev != source_rev:
                    raise kernel.ConflictError(
                        "unverified_eviction_provenance",
                        "Winning Task head does not match eviction source snapshot.",
                    )
                for rec in evicted_decisions:
                    if winning.tx_decisions.hot.get(rec.tx_id.value) != rec:
                        raise kernel.ConflictError(
                            "unverified_eviction_provenance",
                            f"Evicted decision {rec.tx_id.value!r} is not established in winning Task head.",
                        )
                decisions_dir = self._layout.task_decisions_dir(task_id)
                staging_dir = self._staging.generation_dir()
                self._storage.ensure_directory(decisions_dir, mode=0o755)
                self._storage.ensure_directory(staging_dir, mode=0o755)
                for rec in evicted_decisions:
                    self._write_immutable_json_idempotent(
                        self._layout.task_decision_file(task_id, rec.tx_id),
                        rec.to_cold_dict(cell_incarnation=source_inc),
                        max_bytes=DECISION_COLD_MAX_BYTES,
                        record_type="tx_decision_cold",
                    )
                idx_budget = storage.PageBudget(
                    max_items=_DECISION_INDEX_PAGE_MAX_ITEMS, max_bytes=_DECISION_INDEX_PAGE_MAX_BYTES
                )
                for filename, envelope in decision_index_pages:
                    storage.write_immutable_page(
                        decisions_dir / filename, envelope, budget=idx_budget, staging_dir=staging_dir
                    )
                self._storage.fsync_directory(decisions_dir)
            self._write_planned_pages(task_id, _DETACHED_SPEC, det_pages)
            self._write_planned_pages(task_id, _RELEASE_SPEC, rel_pages)

        return bounded, _pre_commit_writes

    prepare_mutation = prepare_overflows

    def publish_task_via_tx(
        self,
        project_tx: ProjectTx,
        task_id: kernel.TaskId,
        *,
        expected_rev: kernel.ExpectedRevision,
        tx_id: kernel.TxId,
        build_update: Callable[[TaskAggregate | None], tuple[TaskAggregate, Callable[[], None], Sequence[DomainEvent]]],
        scope_touches: Sequence[Any] = (),
        extra_locks: Sequence[LockSpec] = (),
        actor: kernel.VerifiedActor | None = None,
        updated_at: datetime | str | None = None,
        commit_nonce: kernel.Nonce | str | None = None,
        expected_incarnation: kernel.Incarnation | str | None = None,
        mutation_fence: storage.MutationFence | None = None,
        require_class_a: bool | None = None,
        expected_subject_kind: kernel.TxSubjectKind | None = None,
        expected_input_digest: kernel.Digest | None = None,
    ) -> TaskPublishResult:
        """Execute a Task cell transaction through ``ProjectTx`` with task causal verification."""
        if (expected_subject_kind is None) != (expected_input_digest is None):
            raise kernel.ValidationError(
                "invalid_replay_expectation",
                "expected_subject_kind and expected_input_digest must both be provided or both None.",
            )
        pending_pre_commit: list[Callable[[], None]] = []
        removed_hot: dict[str, TxDecisionRecord] = {}
        current_incarnation: list[kernel.Incarnation | None] = [None]
        previous_cold_root: list[PageChainRoot | None] = [None]
        candidate_holder: list[TaskAggregate | None] = [None]

        def _replay_matches(existing: TxDecisionRecord) -> bool:
            return (
                expected_subject_kind is not None
                and expected_input_digest is not None
                and existing.subject_kind == expected_subject_kind
                and existing.input_digest == expected_input_digest
            )

        def _build_payload(
            current_snap: storage.CellSnapshot | None,
        ) -> tuple[Mapping[str, Any], Sequence[DomainEvent]]:
            current_agg = None if current_snap is None else TaskAggregate.from_cell_snapshot(current_snap)
            target_rev = 1 if current_agg is None else current_agg.rev.value + 1  # type: ignore[union-attr]
            if current_agg is not None:
                existing = self.lookup_tx_decision(task_id, tx_id, snapshot=current_agg, ensure_durable=False)
                if existing is not None:
                    if _replay_matches(existing):
                        assert current_snap is not None
                        raise _IdempotentReplayHit(
                            TaskPublishResult(
                                outcome="replayed",
                                snapshot=current_snap,
                                task=current_agg,
                                decision=existing,
                                winner_rev=kernel.Revision(existing.rev),
                                winner_tx_id=existing.tx_id,
                            )
                        )
                    raise kernel.ConflictError(
                        "tx_decision_already_exists",
                        f"Decision already exists for tx_id={tx_id.value!r}.",
                    )
                self._assert_decision_absent(task_id, current_agg, tx_id)
            next_agg, pre_commit, events = build_update(current_agg)
            removed_hot.clear()
            current_incarnation[0] = None if current_agg is None else current_agg.cell_incarnation
            previous_cold_root[0] = None if current_agg is None else current_agg.tx_decisions.cold_index_root
            candidate_holder[0] = next_agg
            if current_agg is not None:
                _check_immutable_updates(
                    current_agg,
                    {
                        "task_id": next_agg.task_id,
                        "created_at": next_agg.created_at,
                        "submission_op_id": next_agg.submission_op_id,
                        "live_progress": next_agg.live_progress,
                    },
                )
                if next_agg.tx_decisions.cold_count < current_agg.tx_decisions.cold_count:
                    raise kernel.ValidationError(
                        "tx_decision_cold_count_regression",
                        "tx_decisions.cold_count must not decrease across revisions.",
                    )
                for key, old_rec in current_agg.tx_decisions.hot.items():
                    if key in next_agg.tx_decisions.hot:
                        if next_agg.tx_decisions.hot[key] != old_rec:
                            raise kernel.ConflictError(
                                "tx_decision_already_exists",
                                f"Cannot overwrite established decision for tx_id={key!r}.",
                            )
                    else:
                        removed_hot[key] = old_rec
                expected_cold_count = current_agg.tx_decisions.cold_count + len(removed_hot)
                if next_agg.tx_decisions.cold_count != expected_cold_count:
                    raise kernel.ValidationError(
                        "tx_decision_cold_count_mismatch",
                        f"cold_count ({next_agg.tx_decisions.cold_count}) != expected ({expected_cold_count}).",
                    )
                if (
                    not removed_hot
                    and next_agg.tx_decisions.cold_index_root != current_agg.tx_decisions.cold_index_root
                ):
                    raise kernel.ConflictError(
                        "tx_decision_cold_index_replaced",
                        "Cannot replace cold_index_root without evicting established hot decisions.",
                    )
                for key, new_rec in next_agg.tx_decisions.hot.items():
                    if key not in current_agg.tx_decisions.hot:
                        if new_rec.rev != target_rev:
                            raise kernel.ValidationError(
                                "tx_decision_rev_mismatch",
                                f"New decision {key!r} rev ({new_rec.rev}) must equal target_rev ({target_rev}).",
                            )
                        self._assert_decision_absent(task_id, current_agg, kernel.TxId(key))
            else:
                if next_agg.tx_decisions.cold_count != 0 or next_agg.tx_decisions.cold_index_root is not None:
                    raise kernel.ValidationError(
                        "initial_cold_history_forbidden",
                        "Initial Task creation must not carry pre-populated cold decision history.",
                    )
                for key, new_rec in next_agg.tx_decisions.hot.items():
                    if new_rec.rev != target_rev:
                        raise kernel.ValidationError(
                            "tx_decision_rev_mismatch",
                            f"New decision {key!r} rev ({new_rec.rev}) must equal target_rev ({target_rev}).",
                        )
            pending_pre_commit.clear()
            pending_pre_commit.append(pre_commit)
            return next_agg.to_payload(), events

        def _pre_commit_and_verify() -> None:
            if pending_pre_commit:
                pending_pre_commit[0]()
            if removed_hot:
                expected_inc = current_incarnation[0]
                candidate = candidate_holder[0]
                index_root = None if candidate is None else candidate.tx_decisions.cold_index_root
                appended = self._verify_cold_index_extension(
                    task_id,
                    previous_cold_root[0],
                    index_root,
                    ensure_durable=True,
                )
                if set(appended) != set(removed_hot):
                    raise kernel.ConflictError(
                        "tx_decision_cold_index_replaced",
                        "Appended cold index entries do not match evicted hot decisions.",
                    )
                for key, prev_rec in removed_hot.items():
                    expected_sha = appended[key]
                    try:
                        archived = self._read_cold_decision_with_incarnation(
                            task_id, kernel.TxId(key), expected_sha256=expected_sha, ensure_durable=True
                        )
                    except (FileNotFoundError, kernel.FailClosedError):
                        archived = None
                    if archived is None or archived[0] != prev_rec or archived[1] != expected_inc:
                        raise kernel.ConflictError(
                            "unarchived_hot_decision_removal",
                            f"Hot decision {key!r} removed without matching durable cold archive.",
                        )

        try:
            result = project_tx.run_cell_tx(
                locks=(*extra_locks, LockSpec(self._locks.task_key(task_id), mode="exclusive")),
                scope_touches=scope_touches,
                cell=self.cell(task_id),
                expected_rev=expected_rev,
                tx_id=tx_id,
                build_payload=_build_payload,
                pre_commit_writes=_pre_commit_and_verify,
                causal_chain_verifier=self.build_causal_chain_verifier(task_id),
                expected_incarnation=expected_incarnation,
                commit_nonce=commit_nonce,
                actor=actor,
                updated_at=updated_at,
                mutation_fence=mutation_fence,
                require_class_a=require_class_a,
            )
        except _IdempotentReplayHit as hit:
            return hit.result
        if result.outcome == "won":
            task_agg = candidate_holder[0] if result.value is None else TaskAggregate.from_cell_snapshot(result.value)
            decision = None if task_agg is None else task_agg.tx_decisions.hot.get(tx_id.value)
            return TaskPublishResult(
                outcome="won",
                snapshot=result.value,
                task=task_agg,
                decision=decision,
                proof=result.proof,
                winner_rev=result.winner_rev,
                winner_tx_id=result.winner_tx_id,
                events=result.events,
            )
        if result.outcome == "lost" and expected_subject_kind is not None and expected_input_digest is not None:
            existing = self.lookup_tx_decision(task_id, tx_id, ensure_durable=True)
            if existing is not None:
                if _replay_matches(existing):
                    head_res = self.cell(task_id).read_latest(ensure_durable=True)
                    winner_snap = head_res.snapshot if isinstance(head_res, storage.CellReadPresent) else None
                    winner_task = None if winner_snap is None else TaskAggregate.from_cell_snapshot(winner_snap)
                    return TaskPublishResult(
                        outcome="replayed",
                        snapshot=winner_snap,
                        task=winner_task,
                        decision=existing,
                        winner_rev=kernel.Revision(existing.rev),
                        winner_tx_id=existing.tx_id,
                    )
                raise kernel.ConflictError(
                    "tx_decision_already_exists", f"Decision already exists for tx_id={tx_id.value!r}."
                )
        if result.outcome == "lost":
            return TaskPublishResult(
                outcome="lost",
                snapshot=None,
                task=None,
                decision=None,
                winner_rev=result.winner_rev,
                winner_tx_id=result.winner_tx_id,
            )
        return TaskPublishResult(
            outcome="unknown",
            snapshot=None,
            task=None,
            decision=None,
            unknown_reason=result.unknown_reason,
        )

    @staticmethod
    def build_archive_pair_ref(
        task_id: kernel.TaskId,
        attempt_number: int,
        fencing_token: kernel.FencingToken | int,
        tx_id: kernel.TxId,
        attempt_payload: Mapping[str, Any],
        claim_payload: Mapping[str, Any],
    ) -> TaskArchiveRef:
        """Purely construct attempt/claim archive refs and combined digest without disk I/O."""
        if type(task_id) is not kernel.TaskId:
            raise kernel.ValidationError("invalid_task_id", f"task_id must be TaskId, got {type(task_id).__name__}.")
        if type(tx_id) is not kernel.TxId:
            raise kernel.ValidationError("invalid_tx_id", f"tx_id must be TxId, got {type(tx_id).__name__}.")
        kernel.require_strict_int(attempt_number, "attempt_number", min_value=1)
        token = (
            fencing_token.value
            if type(fencing_token) is kernel.FencingToken
            else kernel.require_strict_int(fencing_token, "fencing_token", min_value=1)
        )
        tx_h = _tx_hash(tx_id)
        attempt_rel = f"attempts/{task_id.value}/{attempt_number}.{tx_h}.json"
        claim_rel = f"claims/archive/{task_id.value}/{token}.{tx_h}.json"
        digest = _archive_pair_digest(attempt_rel, claim_rel, attempt_payload, claim_payload)
        return TaskArchiveRef(attempt_ref=attempt_rel, claim_ref=claim_rel, digest=digest)

    def _resolve_confined_archive_path(self, rel_ref: str, name: str) -> Path:
        """Resolve a relative archive ref strictly inside ``shared_root`` without following symlinks."""
        try:
            checked = _validate_rel_ref(rel_ref, name)
        except kernel.ValidationError as exc:
            raise kernel.FailClosedError(
                "archive_ref_unsafe",
                f"Unsafe archive reference for {name}: {exc}",
                reason=project_reason(ProjectReasonCode.DURABILITY_UNKNOWN),
            ) from exc
        root = self._layout.shared_root
        try:
            root_resolved = root.resolve(strict=True)
        except OSError as exc:
            raise kernel.FailClosedError(
                "archive_pair_missing",
                f"Project root unavailable while resolving {name}: {exc}",
                reason=project_reason(ProjectReasonCode.DURABILITY_UNKNOWN),
            ) from exc
        cursor = root
        for part in checked.split("/"):
            cursor = cursor / part
            if cursor.is_symlink():
                raise kernel.FailClosedError(
                    "archive_ref_unsafe",
                    f"Symlink rejected in archive path for {name}: {checked!r}.",
                    reason=project_reason(ProjectReasonCode.DURABILITY_UNKNOWN),
                )
        try:
            resolved = cursor.resolve(strict=False)
        except OSError as exc:
            raise kernel.FailClosedError(
                "archive_ref_unsafe",
                f"Unable to resolve archive path for {name}: {exc}",
                reason=project_reason(ProjectReasonCode.DURABILITY_UNKNOWN),
            ) from exc
        if not resolved.is_relative_to(root_resolved):
            raise kernel.FailClosedError(
                "archive_ref_unsafe",
                f"Archive reference escapes project root for {name}: {checked!r}.",
                reason=project_reason(ProjectReasonCode.DURABILITY_UNKNOWN),
            )
        return cursor

    def verify_winning_archive_pair(
        self,
        task: TaskAggregate,
        *,
        ensure_durable: bool = True,
    ) -> VerifiedArchivePair:
        """Verify ``task.last_archive_ref`` path confinement, strict JSON parsing, and pair digest."""
        ref = task.last_archive_ref
        if ref is None:
            raise kernel.FailClosedError(
                "missing_last_archive_ref",
                f"Task {task.task_id.value!r} has no winning last_archive_ref.",
                reason=project_reason(ProjectReasonCode.DURABILITY_UNKNOWN),
            )
        claim_path = self._resolve_confined_archive_path(ref.claim_ref, "claim_ref")
        attempt_path = self._resolve_confined_archive_path(ref.attempt_ref, "attempt_ref")

        def _read_archive(path: Path, *, max_bytes: int, record_type: str) -> dict[str, Any]:
            try:
                return self._storage.read_json_limited(path, max_bytes=max_bytes, record_type=record_type)
            except (storage.IoBoundaryViolationError, storage.ReadOnlyViolationError, kernel.FailClosedError):
                raise
            except storage.SymlinkRejectedError as exc:
                raise kernel.FailClosedError(
                    "archive_ref_unsafe",
                    f"Symlink rejected while reading {record_type} for {task.task_id.value!r}: {exc}",
                    reason=project_reason(ProjectReasonCode.DURABILITY_UNKNOWN),
                ) from exc
            except FileNotFoundError as exc:
                raise kernel.FailClosedError(
                    "archive_pair_missing",
                    f"Missing winning {record_type} for {task.task_id.value!r}: {path.name}",
                    reason=project_reason(ProjectReasonCode.DURABILITY_UNKNOWN),
                ) from exc
            except (storage.StorageError, OSError, ValueError, TypeError) as exc:
                raise kernel.FailClosedError(
                    "archive_pair_corrupt",
                    f"Corrupt or unreadable winning {record_type} for {task.task_id.value!r}: {exc}",
                    reason=project_reason(ProjectReasonCode.DURABILITY_UNKNOWN),
                ) from exc

        claim_data = _read_archive(claim_path, max_bytes=CLAIM_ARCHIVE_MAX_BYTES, record_type="claim_archive")
        attempt_data = _read_archive(attempt_path, max_bytes=ATTEMPT_ARCHIVE_MAX_BYTES, record_type="attempt_archive")
        expected_digest = _archive_pair_digest(ref.attempt_ref, ref.claim_ref, attempt_data, claim_data)
        if expected_digest.value != ref.digest.value:
            raise kernel.FailClosedError(
                "archive_ref_digest_mismatch",
                f"Winning last_archive_ref digest mismatch for {task.task_id.value!r}.",
                reason=project_reason(ProjectReasonCode.DURABILITY_UNKNOWN),
            )
        att_num = attempt_data.get("attempt_number")
        att_token = attempt_data.get("fencing_token")
        clm_token = claim_data.get("fencing_token")
        tx_key = "tx_id" if "phase" in attempt_data else "closed_tx_id"
        raw_tx = attempt_data.get(tx_key)
        clm_tx = claim_data.get(tx_key)
        if (
            type(att_num) is not int
            or att_num < 1
            or type(att_token) is not int
            or att_token < 1
            or type(clm_token) is not int
            or clm_token < 1
            or att_token != clm_token
            or type(raw_tx) is not str
            or not raw_tx
            or clm_tx != raw_tx
        ):
            raise kernel.FailClosedError(
                "archive_pair_mismatch",
                f"Winning archive pair identity invalid for {task.task_id.value!r}.",
                reason=project_reason(ProjectReasonCode.DURABILITY_UNKNOWN),
            )
        try:
            canonical_ref = self.build_archive_pair_ref(
                task.task_id,
                att_num,
                att_token,
                kernel.TxId(raw_tx),
                attempt_data,
                claim_data,
            )
        except kernel.ValidationError as exc:
            raise kernel.FailClosedError(
                "archive_ref_noncanonical",
                f"Winning archive pair identity invalid for {task.task_id.value!r}: {exc}",
                reason=project_reason(ProjectReasonCode.DURABILITY_UNKNOWN),
            ) from exc
        if (
            canonical_ref.attempt_ref != ref.attempt_ref
            or canonical_ref.claim_ref != ref.claim_ref
            or canonical_ref.digest.value != ref.digest.value
        ):
            raise kernel.FailClosedError(
                "archive_ref_noncanonical",
                f"Winning last_archive_ref is not canonical for {task.task_id.value!r}.",
                reason=project_reason(ProjectReasonCode.DURABILITY_UNKNOWN),
            )
        if ensure_durable:
            self._storage.ensure_file_and_parent_durable(claim_path, max_bytes=CLAIM_ARCHIVE_MAX_BYTES)
            self._storage.ensure_file_and_parent_durable(attempt_path, max_bytes=ATTEMPT_ARCHIVE_MAX_BYTES)
        return VerifiedArchivePair(
            ref=ref,
            attempt_data=attempt_data,
            claim_data=claim_data,
            attempt_path=attempt_path,
            claim_path=claim_path,
        )

    def write_archive_pair(
        self,
        task_id: kernel.TaskId,
        attempt_number: int,
        fencing_token: kernel.FencingToken | int,
        tx_id: kernel.TxId,
        attempt_payload: Mapping[str, Any],
        claim_payload: Mapping[str, Any],
        *,
        mutation_fence: storage.MutationFence | None = None,
    ) -> TaskArchiveRef:
        """Write immutable attempt and claim archives under caller's lock and return their ref.

        Pre-validates both payloads' canonical JSON sizes before writing either file,
        and preserves idempotent-rewrite and conflict semantics from
        ``write_attempt_archive`` / ``write_claim_archive``. Historical ``.final.``
        archives remain on ``write_attempt_archive(final=True)``.
        """
        archive_ref = self.build_archive_pair_ref(
            task_id,
            attempt_number,
            fencing_token,
            tx_id,
            attempt_payload,
            claim_payload,
        )
        storage.canonical_json_bytes(
            attempt_payload, max_bytes=ATTEMPT_ARCHIVE_MAX_BYTES, record_type="attempt_archive"
        )
        storage.canonical_json_bytes(claim_payload, max_bytes=CLAIM_ARCHIVE_MAX_BYTES, record_type="claim_archive")
        self.write_attempt_archive(
            task_id,
            attempt_number,
            tx_id,
            attempt_payload,
            final=False,
            mutation_fence=mutation_fence,
        )
        self.write_claim_archive(
            task_id,
            fencing_token,
            tx_id,
            claim_payload,
            mutation_fence=mutation_fence,
        )
        return archive_ref

    def write_attempt_archive(
        self,
        task_id: kernel.TaskId,
        attempt_number: int,
        tx_id: kernel.TxId,
        payload: Mapping[str, Any],
        *,
        final: bool = False,
        mutation_fence: storage.MutationFence | None = None,
    ) -> Path:
        """Write unique-name immutable attempt or final historical archive under ``attempts/<id>/``."""
        kernel.require_strict_int(attempt_number, "attempt_number", min_value=1)
        kernel.require_strict_bool(final, "final")
        name = f"{attempt_number}.final.{_tx_hash(tx_id)}.json" if final else f"{attempt_number}.{_tx_hash(tx_id)}.json"
        return self._write_archive(
            self._layout.attempt_archive_dir(task_id),
            name,
            payload,
            max_bytes=ATTEMPT_ARCHIVE_MAX_BYTES,
            record_type="attempt_archive",
            mutation_fence=mutation_fence,
        )

    def write_claim_archive(
        self,
        task_id: kernel.TaskId,
        fencing_token: kernel.FencingToken | int,
        tx_id: kernel.TxId,
        payload: Mapping[str, Any],
        *,
        mutation_fence: storage.MutationFence | None = None,
    ) -> Path:
        """Write unique-name immutable claim archive under ``claims/archive/<id>/``."""
        token = (
            fencing_token.value
            if type(fencing_token) is kernel.FencingToken
            else kernel.require_strict_int(fencing_token, "fencing_token", min_value=1)
        )
        return self._write_archive(
            self._layout.task_claim_archive_dir(task_id),
            f"{token}.{_tx_hash(tx_id)}.json",
            payload,
            max_bytes=CLAIM_ARCHIVE_MAX_BYTES,
            record_type="claim_archive",
            mutation_fence=mutation_fence,
        )

    def has_tombstone(self, task_id: kernel.TaskId) -> bool:
        """Read-only check for ``tombstones/<task_id>.json`` (rejects symlinks and non-regular files)."""
        path = self._layout.tombstone_file(task_id)
        storage.check_io_boundary(path)
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            return False
        if stat.S_ISLNK(st.st_mode):
            raise storage.SymlinkRejectedError(f"symlink rejected for tombstone: {path}")
        if not stat.S_ISREG(st.st_mode):
            raise storage.InvalidFileTypeError(f"tombstone is not a regular file: {path}")
        return True

    def read_tombstone(self, task_id: kernel.TaskId, *, ensure_durable: bool = False) -> TaskTombstone | None:
        """Read immutable ``tombstones/<task_id>.json`` safely under ``read_only_guard()``."""
        path = self._layout.tombstone_file(task_id)
        try:
            raw = self._storage.read_bytes_limited(path, max_bytes=TOMBSTONE_MAX_BYTES, record_type="task_tombstone")
        except FileNotFoundError:
            return None
        if ensure_durable:
            self._storage.ensure_file_and_parent_durable(
                path, expected_sha256=storage.sha256_bytes(raw), max_bytes=TOMBSTONE_MAX_BYTES
            )
        tombstone = TaskTombstone.from_dict(
            storage.decode_strict_json_object(raw, max_bytes=TOMBSTONE_MAX_BYTES, record_type="task_tombstone")
        )
        if tombstone.task_id != task_id:
            _fail("corrupt_tombstone", f"Tombstone task_id mismatch at {path}.")
        return tombstone

    def write_tombstone(self, tombstone: TaskTombstone, *, mutation_fence: storage.MutationFence | None = None) -> Path:
        """Persist immutable ``tombstones/<task_id>.json`` with idempotent conflict detection."""
        if type(tombstone) is not TaskTombstone:
            raise kernel.ValidationError("invalid_tombstone", "Expected TaskTombstone.")
        return self._write_archive(
            self._layout.tombstones_dir,
            f"{tombstone.task_id.value}.json",
            tombstone.to_dict(),
            max_bytes=TOMBSTONE_MAX_BYTES,
            record_type="task_tombstone",
            mutation_fence=mutation_fence,
        )

    def build_causal_chain_verifier(self, task_id: kernel.TaskId) -> Callable[[int, str, str], bool]:
        """Return a ``VersionedCasCell.cas_publish`` verifier checking hot and cold ``tx_decisions``."""
        task_cell = self.cell(task_id)

        def _verify(head_rev: int, tx_id: str, commit_nonce: str) -> bool:
            try:
                head_res = task_cell.read_version(head_rev, ensure_durable=False)
                if isinstance(head_res, (storage.CellReadEmpty, storage.CellReadIndeterminate)):
                    raise storage.CausalVerificationIndeterminateError(f"unreadable task head v{head_rev}: {head_res}")
                head = TaskAggregate.from_cell_snapshot(head_res.snapshot)
                hot_record = head.tx_decisions.hot.get(tx_id)
                if hot_record is not None:
                    return hot_record.commit_nonce == commit_nonce
                if head.tx_decisions.cold_count == 0 or head.tx_decisions.cold_index_root is None:
                    return False
                if head.cell_incarnation is None or head.rev is None:
                    raise storage.CausalVerificationIndeterminateError(
                        f"task head v{head_rev} missing cell_incarnation/rev"
                    )
                checked_tx = kernel.TxId(tx_id)
                expected_sha256 = self._lookup_cold_index_sha256(
                    task_id, head.tx_decisions.cold_index_root, checked_tx, ensure_durable=False
                )
                if expected_sha256 is None:
                    return False
                try:
                    loaded = self._read_cold_decision_with_incarnation(
                        task_id, checked_tx, expected_sha256=expected_sha256, ensure_durable=False
                    )
                except FileNotFoundError:
                    raise storage.CausalVerificationIndeterminateError(f"indexed cold decision missing for {tx_id!r}")
                if loaded is None:
                    raise storage.CausalVerificationIndeterminateError(f"indexed cold decision missing for {tx_id!r}")
                cold_record, cold_inc = loaded
                if cold_inc != head.cell_incarnation or cold_record.rev > head.rev.value:
                    raise storage.CausalVerificationIndeterminateError(
                        f"indexed cold decision provenance mismatch for {tx_id!r}"
                    )
                return cold_record.commit_nonce == commit_nonce
            except (
                storage.CausalVerificationIndeterminateError,
                storage.IoBoundaryViolationError,
                storage.ReadOnlyViolationError,
            ):
                raise
            except (OSError, storage.StorageError, kernel.FailClosedError, kernel.ValidationError, ValueError) as exc:
                raise storage.CausalVerificationIndeterminateError(f"causal verification indeterminate: {exc}") from exc

        return _verify


def _new_staging(layout: ProjectLayout) -> storage.StagingArea:
    return storage.StagingArea(layout.tmp_dir, "project", "task-cell")


__all__ = (
    "TASK_DEPENDS_ON_MAX_BYTES",
    "TASK_DEPENDS_ON_MAX_ITEMS",
    "TASK_DETACHED_PAGE_MAX_ITEMS",
    "TASK_HOT_DECISIONS_MAX_BYTES",
    "TASK_HOT_DECISIONS_MAX_ITEMS",
    "TASK_HOT_DETACHED_MAX_BYTES",
    "TASK_HOT_DETACHED_MAX_ITEMS",
    "TASK_HOT_RELEASES_MAX_BYTES",
    "TASK_HOT_RELEASES_MAX_ITEMS",
    "TASK_PAYLOAD_KIND",
    "TASK_RELEASE_PAGE_MAX_ITEMS",
    "TASK_SPEC_INLINE_MAX_BYTES",
    "AttemptLivePhase",
    "DetachedAttemptEntry",
    "DetachedAttemptsPage",
    "DetachedAttemptsState",
    "PageChainRoot",
    "PendingReleasesPage",
    "PendingReleasesState",
    "ReleaseDueRecord",
    "SharedTaskLockRank",
    "TaskActiveClaim",
    "TaskActor",
    "TaskAggregate",
    "TaskAggregatePhase",
    "TaskArchiveRef",
    "TaskCellStore",
    "TaskControlState",
    "TaskCurrentAttempt",
    "TaskPublishOutcome",
    "TaskPublishResult",
    "TaskSchedulingState",
    "TaskSpecRef",
    "TaskTombstone",
    "TxDecisionOutcome",
    "TxDecisionRecord",
    "TxDecisionTable",
    "VerifiedArchivePair",
    "resolve_archive_terminal_phase",
)
