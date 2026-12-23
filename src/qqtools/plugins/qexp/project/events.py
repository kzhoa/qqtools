"""Domain events, project reason codes, ProjectionSink protocol, and monotonic activity hints.

Leaf module: depends only on stdlib, ``..kernel``, and ``..storage``.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, fields, is_dataclass, replace
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal, Protocol, get_args, runtime_checkable

from ..kernel import (
    Digest,
    GroupName,
    MachineName,
    OperationId,
    ReasonRef,
    Revision,
    ScopeKey,
    TaskId,
    TxId,
    ValidationError,
    format_utc_seconds,
    parse_utc_strict,
    require_strict_bool,
    require_strict_int,
)
from ..storage import DurableStore, StrictJsonCodec, canonical_json_digest

_LOGGER = logging.getLogger(__name__)
PROJECT_REASON_NAMESPACE: Final[str] = "project"
ACTIVITY_HINT_MAX_BYTES: Final[int] = 4096
ACTIVITY_HINT_SCHEMA_VERSION: Final[int] = 1
_MAX_SCOPE_KEYS: Final[int] = 64
_VALID_GATHER_PHASES: Final[frozenset[str]] = frozenset({"IDLE", "ARMING", "ACTIVE"})
_GUARD_ERRORS: Final[frozenset[str]] = frozenset(
    {"IoBoundaryViolationError", "ReadOnlyViolationError", "MutationFenceError"}
)
_CODEC = StrictJsonCodec()


class ProjectReasonCode(StrEnum):
    """Project-owned reason codes wrapped across boundaries via ``kernel.ReasonRef``."""

    CAS_CONFLICT = "cas_conflict"
    TX_INDETERMINATE = "tx_indeterminate"
    CAUSAL_VERIFICATION_INDETERMINATE = "causal_verification_indeterminate"
    DURABILITY_UNKNOWN = "durability_unknown"
    LOCK_ORDER_VIOLATION = "lock_order_violation"
    LOCK_CONTENDED = "lock_contended"
    VALIDATION_FAILED = "validation_failed"
    INVARIANT_VIOLATION = "invariant_violation"
    CAPABILITY_DENIED = "capability_denied"
    MOUNT_UNQUALIFIED = "mount_unqualified"
    UNCANONICAL_SHARED_ROOT = "uncanonical_shared_root"
    SCHEMA_VERSION_MISMATCH = "schema_version_mismatch"
    SCOPE_FENCE_HELD_REQUIRED = "scope_fence_held_required"
    SCOPE_FENCE_PENDING = "scope_fence_pending"
    TASK_NOT_FOUND = "task_not_found"
    TASK_CLEANED = "task_cleaned"
    DEPENDENCY_CYCLE = "dependency_cycle"
    OBLIGATION_CONFLICT = "obligation_conflict"
    BLOB_GC_REFUSED = "blob_gc_refused"
    ACTIVITY_HINT_WRITE_FAILED = "activity_hint_write_failed"
    PROJECTION_SINK_FAILED = "projection_sink_failed"

    def to_reason_ref(self) -> ReasonRef:
        return ReasonRef(namespace=PROJECT_REASON_NAMESPACE, code=self.value)


def project_reason(code: ProjectReasonCode) -> ReasonRef:
    """Wrap a ``ProjectReasonCode`` as a namespaced ``kernel.ReasonRef``."""
    if not isinstance(code, ProjectReasonCode):
        raise ValidationError("invalid_project_reason_code", f"Expected ProjectReasonCode, got {type(code).__name__}.")
    return code.to_reason_ref()


def _require_type(value: object, expected: type[Any], name: str, *, optional: bool = False) -> None:
    if optional and value is None:
        return
    if type(value) is not expected:
        raise ValidationError(f"invalid_{name}", f"{name} must be {expected.__name__}, got {type(value).__name__}.")


def _require_typed_tuple(values: object, item_type: type[Any], name: str) -> tuple[Any, ...]:
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
        raise ValidationError(f"invalid_{name}", f"{name} must be a sequence of {item_type.__name__}.")
    items = tuple(values)
    if any(type(item) is not item_type for item in items):
        raise ValidationError(f"invalid_{name}", f"{name} entries must be {item_type.__name__}.")
    return items


def _freeze_snapshot(
    value: object,
    *,
    _seen: set[int] | None = None,
    _top_level: bool = True,
) -> Any:
    if not _top_level and (value is None or isinstance(value, (bool, int, float, str, bytes, datetime, StrEnum))):
        return value
    if is_dataclass(value) and not isinstance(value, type):
        if not getattr(getattr(value, "__dataclass_params__", None), "frozen", False):
            raise ValidationError("invalid_snapshot", f"snapshot dataclass must be frozen: {type(value).__name__}.")
        seen = set() if _seen is None else _seen
        obj_id = id(value)
        if obj_id in seen:
            raise ValidationError("invalid_snapshot", f"snapshot contains a cyclic dataclass: {type(value).__name__}.")
        seen.add(obj_id)
        try:
            updates: dict[str, Any] = {}
            for dc_field in fields(value):
                orig = getattr(value, dc_field.name)
                frozen = _freeze_snapshot(orig, _seen=seen, _top_level=False)
                if frozen is not orig:
                    updates[dc_field.name] = frozen
            return replace(value, **updates) if updates else value
        finally:
            seen.remove(obj_id)
    if isinstance(value, MappingProxyType):
        seen = set() if _seen is None else _seen
        obj_id = id(value)
        if obj_id in seen:
            raise ValidationError("invalid_snapshot", "snapshot contains a cyclic MappingProxyType.")
        seen.add(obj_id)
        try:
            return MappingProxyType(
                {
                    _freeze_snapshot(k, _seen=seen, _top_level=False): _freeze_snapshot(v, _seen=seen, _top_level=False)
                    for k, v in value.items()
                }
            )
        finally:
            seen.remove(obj_id)
    if not _top_level and type(value) in (tuple, frozenset):
        seen = set() if _seen is None else _seen
        frozen_items = tuple(_freeze_snapshot(item, _seen=seen, _top_level=False) for item in value)
        return frozen_items if type(value) is tuple else frozenset(frozen_items)
    raise ValidationError(
        "invalid_snapshot",
        f"TaskUpsertedEvent.snapshot must be deeply immutable, got {type(value).__name__}.",
    )


@dataclass(frozen=True, slots=True)
class TaskUpsertedEvent:
    task_id: TaskId
    task_rev: Revision
    tx_id: TxId
    previous_ready_owner: ScopeKey | None
    current_ready_owner: ScopeKey | None
    entered_terminal: bool
    snapshot: Any

    def __post_init__(self) -> None:
        _require_type(self.task_id, TaskId, "task_id")
        _require_type(self.task_rev, Revision, "task_rev")
        _require_type(self.tx_id, TxId, "tx_id")
        _require_type(self.previous_ready_owner, ScopeKey, "previous_ready_owner", optional=True)
        _require_type(self.current_ready_owner, ScopeKey, "current_ready_owner", optional=True)
        require_strict_bool(self.entered_terminal, "entered_terminal")
        object.__setattr__(self, "snapshot", _freeze_snapshot(self.snapshot))


@dataclass(frozen=True, slots=True)
class TaskCleanedEvent:
    task_id: TaskId
    final_task_rev: Revision
    tx_id: TxId
    previous_ready_owner: ScopeKey | None

    def __post_init__(self) -> None:
        _require_type(self.task_id, TaskId, "task_id")
        _require_type(self.final_task_rev, Revision, "final_task_rev")
        _require_type(self.tx_id, TxId, "tx_id")
        _require_type(self.previous_ready_owner, ScopeKey, "previous_ready_owner", optional=True)


@dataclass(frozen=True, slots=True)
class GroupUpdatedEvent:
    group_name: GroupName
    group_rev: Revision
    group_epoch_digest: Digest
    tx_id: TxId

    def __post_init__(self) -> None:
        _require_type(self.group_name, GroupName, "group_name")
        _require_type(self.group_rev, Revision, "group_rev")
        _require_type(self.group_epoch_digest, Digest, "group_epoch_digest")
        _require_type(self.tx_id, TxId, "tx_id")


@dataclass(frozen=True, slots=True)
class DependencyGraphUpdatedEvent:
    graph_rev: Revision
    tx_id: TxId
    affected_task_ids: tuple[TaskId, ...]
    affected_dep_shards: tuple[ScopeKey, ...]

    def __post_init__(self) -> None:
        _require_type(self.graph_rev, Revision, "graph_rev")
        _require_type(self.tx_id, TxId, "tx_id")
        object.__setattr__(
            self, "affected_task_ids", _require_typed_tuple(self.affected_task_ids, TaskId, "affected_task_ids")
        )
        shards = _require_typed_tuple(self.affected_dep_shards, ScopeKey, "affected_dep_shards")
        if any(not shard.value.startswith("dep:") for shard in shards):
            raise ValidationError("invalid_affected_dep_shards", "dep shards must start with 'dep:'.")
        object.__setattr__(self, "affected_dep_shards", shards)


@dataclass(frozen=True, slots=True)
class GatherSlotUpdatedEvent:
    machine_name: MachineName
    gather_rev: Revision
    tx_id: TxId
    phase: Literal["IDLE", "ARMING", "ACTIVE"]
    affected_task_ids: tuple[TaskId, ...]

    def __post_init__(self) -> None:
        _require_type(self.machine_name, MachineName, "machine_name")
        _require_type(self.gather_rev, Revision, "gather_rev")
        _require_type(self.tx_id, TxId, "tx_id")
        if type(self.phase) is not str or self.phase not in _VALID_GATHER_PHASES:
            raise ValidationError("invalid_gather_phase", f"Invalid gather phase: {self.phase!r}.")
        object.__setattr__(
            self, "affected_task_ids", _require_typed_tuple(self.affected_task_ids, TaskId, "affected_task_ids")
        )


@dataclass(frozen=True, slots=True)
class SubmissionCommittedEvent:
    operation_id: OperationId
    group_name: GroupName | None
    task_ids: tuple[TaskId, ...]
    tx_id: TxId

    def __post_init__(self) -> None:
        _require_type(self.operation_id, OperationId, "operation_id")
        _require_type(self.group_name, GroupName, "group_name", optional=True)
        object.__setattr__(self, "task_ids", _require_typed_tuple(self.task_ids, TaskId, "task_ids"))
        _require_type(self.tx_id, TxId, "tx_id")


@dataclass(frozen=True, slots=True)
class ScopeCatalogChangedEvent:
    catalog_rev: Revision
    owner_keys_digest: Digest
    tx_id: TxId

    def __post_init__(self) -> None:
        _require_type(self.catalog_rev, Revision, "catalog_rev")
        _require_type(self.owner_keys_digest, Digest, "owner_keys_digest")
        _require_type(self.tx_id, TxId, "tx_id")


DomainEvent = (
    TaskUpsertedEvent
    | TaskCleanedEvent
    | GroupUpdatedEvent
    | DependencyGraphUpdatedEvent
    | GatherSlotUpdatedEvent
    | SubmissionCommittedEvent
    | ScopeCatalogChangedEvent
)
_DOMAIN_EVENT_TYPES: Final[tuple[type[object], ...]] = get_args(DomainEvent)


@runtime_checkable
class ProjectionSink(Protocol):
    """Post-commit event sink invoked synchronously only after releasing all shared locks."""

    def on_committed_events(self, events: tuple[DomainEvent, ...]) -> None: ...


class NullProjectionSink:
    """No-op ``ProjectionSink`` discarding all post-commit events."""

    def on_committed_events(self, events: tuple[DomainEvent, ...]) -> None:
        return None


NULL_PROJECTION_SINK: Final[NullProjectionSink] = NullProjectionSink()


def _normalize_utc(value: datetime | str) -> tuple[datetime, str]:
    if type(value) is datetime and value.tzinfo is timezone.utc:
        dt = value
    elif type(value) is str:
        dt = parse_utc_strict(value)
    else:
        raise ValidationError("invalid_updated_at", "updated_at must be a UTC datetime or ISO-8601 UTC str.")
    formatted = format_utc_seconds(dt) if dt.microsecond == 0 else f"{dt.strftime('%Y-%m-%dT%H:%M:%S.%f')}Z"
    return dt, formatted


def _extract_hint_scopes(events: tuple[DomainEvent, ...]) -> tuple[tuple[str, ...], bool]:
    scopes: set[str] = set()
    for event in events:
        if isinstance(event, TaskUpsertedEvent):
            scopes.update(k.value for k in (event.previous_ready_owner, event.current_ready_owner) if k is not None)
        elif isinstance(event, TaskCleanedEvent) and event.previous_ready_owner is not None:
            scopes.add(event.previous_ready_owner.value)
        elif isinstance(event, DependencyGraphUpdatedEvent):
            scopes.update(("dep:graph", *(shard.value for shard in event.affected_dep_shards)))
        elif isinstance(event, GatherSlotUpdatedEvent):
            scopes.add(f"ready:gather.{event.machine_name.value}")
        elif isinstance(event, (GroupUpdatedEvent, SubmissionCommittedEvent)):
            scopes.add(f"ready:group.{event.group_name.value}" if event.group_name is not None else "ready:catalog")
        else:
            scopes.add("ready:catalog")
    ordered = sorted(scopes)
    return (tuple(ordered[:_MAX_SCOPE_KEYS]), True) if len(ordered) > _MAX_SCOPE_KEYS else (tuple(ordered), False)


@dataclass(frozen=True, slots=True)
class ActivityHint:
    """Loss-tolerant advisory hint persisted at ``<shared_root>/hints/activity.json``."""

    hint_seq: int
    tx_id: TxId
    updated_at: str
    event_count: int
    event_types: tuple[str, ...]
    scope_keys: tuple[str, ...]
    truncated: bool = False
    schema_version: int = ACTIVITY_HINT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if require_strict_int(self.schema_version, "schema_version", min_value=1) != ACTIVITY_HINT_SCHEMA_VERSION:
            raise ValidationError("invalid_activity_hint_schema", f"Unsupported schema_version: {self.schema_version}.")
        require_strict_int(self.hint_seq, "hint_seq", min_value=1)
        _require_type(self.tx_id, TxId, "tx_id")
        parse_utc_strict(self.updated_at)
        require_strict_int(self.event_count, "event_count", min_value=0)
        object.__setattr__(self, "event_types", _require_typed_tuple(self.event_types, str, "event_types"))
        object.__setattr__(self, "scope_keys", _require_typed_tuple(self.scope_keys, str, "scope_keys"))
        require_strict_bool(self.truncated, "truncated")

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "hint_seq": self.hint_seq,
            "tx_id": self.tx_id.value,
            "updated_at": self.updated_at,
            "event_count": self.event_count,
            "event_types": list(self.event_types),
            "scope_keys": list(self.scope_keys),
            "truncated": self.truncated,
        }

    def digest(self) -> Digest:
        return Digest(canonical_json_digest(self.to_payload()))

    @classmethod
    def from_payload(cls, data: object) -> ActivityHint:
        if type(data) is not dict:
            raise ValidationError("invalid_activity_hint", "ActivityHint payload must be a JSON object.")
        payload: dict[str, Any] = {"event_types": (), "scope_keys": (), "truncated": False, **data}
        payload["tx_id"] = TxId(payload["tx_id"])
        return cls(**payload)


def _read_existing_hint(hint_path: Path, storage: DurableStore) -> tuple[ActivityHint, datetime] | None:
    try:
        raw = storage.read_json_limited(hint_path, max_bytes=ACTIVITY_HINT_MAX_BYTES, record_type="activity_hint")
        parsed = ActivityHint.from_payload(raw)
        return parsed, parse_utc_strict(parsed.updated_at)
    except Exception as exc:
        if type(exc).__name__ in _GUARD_ERRORS:
            raise
        if not isinstance(exc, FileNotFoundError):
            _LOGGER.debug("Ignoring unreadable activity hint at %s: %s", hint_path, exc)
        return None


def write_activity_hint_monotonic(
    shared_root: Path,
    *,
    storage: DurableStore,
    tx_id: TxId,
    updated_at: datetime | str,
    domain_events: Sequence[DomainEvent] = (),
) -> ActivityHint | None:
    """Update ``<shared_root>/hints/activity.json`` (<= 4 KiB) with best-effort monotonicity.

    Unlocked single-file advisory hints use a read-compare-before-replace check and are
    intentionally best-effort across concurrent processes: ``ProjectTx`` writes them
    lock-free, races or hint loss are tolerated, and Dormant cold-probe guarantees
    convergence. Active storage guards (read-only, I/O boundary, mutation fence) propagate.
    """
    _require_type(tx_id, TxId, "tx_id")
    updated_dt, updated_str = _normalize_utc(updated_at)
    if isinstance(domain_events, (str, bytes, bytearray)) or not isinstance(domain_events, Sequence):
        raise ValidationError("invalid_domain_events", "domain_events must be a sequence of DomainEvent.")
    events = tuple(domain_events)
    if any(type(event) not in _DOMAIN_EVENT_TYPES for event in events):
        raise ValidationError("invalid_domain_events", "All domain_events entries must be DomainEvent instances.")

    hint_path = Path(shared_root) / "hints" / "activity.json"
    candidate_key = (updated_dt, tx_id.value)
    existing = _read_existing_hint(hint_path, storage)
    if existing is not None and candidate_key <= (existing[1], existing[0].tx_id.value):
        return existing[0]

    next_seq = 1 if existing is None else existing[0].hint_seq + 1
    scope_keys, truncated = _extract_hint_scopes(events)
    event_types = tuple(sorted({type(event).__name__ for event in events}))
    candidate = ActivityHint(next_seq, tx_id, updated_str, len(events), event_types, scope_keys, truncated)
    while True:
        encoded = _CODEC.encode_canonical_bytes(candidate.to_payload(), record_type="activity_hint")
        if len(encoded) <= ACTIVITY_HINT_MAX_BYTES:
            break
        if candidate.scope_keys:
            candidate = replace(
                candidate, scope_keys=candidate.scope_keys[: len(candidate.scope_keys) // 2], truncated=True
            )
        elif candidate.event_types:
            candidate = replace(candidate, event_types=(), truncated=True)
        else:
            raise ValidationError("activity_hint_too_large", f"ActivityHint exceeds {ACTIVITY_HINT_MAX_BYTES} bytes.")

    try:
        storage.atomic_replace_advisory(hint_path, encoded, mode=0o644)
    except OSError as exc:
        _LOGGER.debug("Best-effort activity hint write failed at %s: %s", hint_path, exc)
        return None
    return candidate


__all__ = (
    "ACTIVITY_HINT_MAX_BYTES",
    "ACTIVITY_HINT_SCHEMA_VERSION",
    "NULL_PROJECTION_SINK",
    "PROJECT_REASON_NAMESPACE",
    "ActivityHint",
    "DependencyGraphUpdatedEvent",
    "DomainEvent",
    "GatherSlotUpdatedEvent",
    "GroupUpdatedEvent",
    "NullProjectionSink",
    "ProjectReasonCode",
    "ProjectionSink",
    "ScopeCatalogChangedEvent",
    "SubmissionCommittedEvent",
    "TaskCleanedEvent",
    "TaskUpsertedEvent",
    "project_reason",
    "write_activity_hint_monotonic",
)
