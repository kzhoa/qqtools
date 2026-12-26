"""Format-7 shared obligation items, paginated outbox, and 4-phase deadlock-free protocol.

Owns ``SharedObligationLockRank.OBLIGATIONS = 70`` exclusively (zero Rank ``72``).
Zero persistent leases/holders; never acquires Ranks ``20..69`` while holding Rank ``70``;
never stores outbox pages in global ``BlobStore``.
"""

from __future__ import annotations

import hashlib
import os
import re
import secrets
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, fields, replace
from datetime import datetime, timezone
from enum import IntEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal, NoReturn, TypeVar, get_args

from .. import kernel, storage
from ..kernel import (
    Digest,
    Generation,
    Incarnation,
    ObligationKey,
    OperationId,
    PrincipalCapabilities,
    PrincipalKind,
    ReasonRef,
    Revision,
    TxId,
    VerifiedActor,
    WaitScope,
)
from ..storage import DurableStore, Lost, MutationFence, StagingArea, Unknown, VersionedCasCell
from ._common import require_type as _require_type
from .events import ProjectReasonCode, project_reason
from .format import FORMAT_VERSION
from .layout import OBLIGATION_ITEM_MAX_BYTES, OBLIGATION_OUTBOX_MAX_BYTES, ProjectLayout
from .locks import LockSpec, ProjectLockManager

ObligationKind = Literal[
    "submission_finalize",
    "group_cancel",
    "worker_remove",
    "task_cleanup",
    "gather_recovery",
    "projection_repair",
    "closed_gc",
]
ObligationState = Literal["PREPARED", "PENDING", "WAITING", "COMPLETED", "INTERVENTION", "SUPERSEDED"]
ObligationSelectionStatus = Literal["selected", "empty", "deferred_only", "incomplete"]
ObligationBusinessStepStatus = Literal["progressed", "completed", "waiting", "noop_stale", "intervention", "superseded"]
ObligationStepStatus = Literal["committed", "conflict", "not_found", "already_terminal", "unknown"]
PendingSyncOperation = Literal["enqueue", "advance", "retire"]

OBLIGATION_SCHEMA_FORMAT: Final[int] = FORMAT_VERSION
OBLIGATION_ITEM_KIND: Final[str] = "obligation_item"
OBLIGATION_OUTBOX_KIND: Final[str] = "obligation_outbox"
OBLIGATION_OUTBOX_PAGE_SCHEMA_VERSION: Final[int] = 1
OBLIGATION_OUTBOX_PAGE_MAX_ITEMS: Final[int] = 64
OBLIGATION_OUTBOX_PAGE_MAX_BYTES: Final[int] = OBLIGATION_OUTBOX_MAX_BYTES
OBLIGATION_OUTBOX_INLINE_MAX_PAGES: Final[int] = 32
OBLIGATION_OUTBOX_HEAD_MAX_BYTES: Final[int] = OBLIGATION_OUTBOX_MAX_BYTES - 1024
OBLIGATION_OUTBOX_INDEX_SCHEMA_VERSION: Final[int] = 1
MAX_ACTIVE_OBLIGATIONS: Final[int] = 4096
OBLIGATION_RETIRED_MAX_BYTES: Final[int] = OBLIGATION_ITEM_MAX_BYTES
OBLIGATION_PENDING_SYNC_MAX_BYTES: Final[int] = 4 * 1024
OBLIGATION_PENDING_SYNC_FILENAME: Final[str] = "pending-sync.json"

ACTIVE_OBLIGATION_STATES: Final[frozenset[str]] = frozenset({"PREPARED", "PENDING", "WAITING"})
TERMINAL_OBLIGATION_STATES: Final[frozenset[str]] = frozenset({"COMPLETED", "INTERVENTION", "SUPERSEDED"})

_OBLIGATION_KINDS: Final = frozenset(get_args(ObligationKind))
_ALL_STATES: Final = ACTIVE_OBLIGATION_STATES | TERMINAL_OBLIGATION_STATES
_SELECTION_STATUSES: Final = frozenset(get_args(ObligationSelectionStatus))
_BUSINESS_STEP_STATUSES: Final = frozenset(get_args(ObligationBusinessStepStatus))
_STEP_STATUSES: Final = frozenset(get_args(ObligationStepStatus))
_PENDING_SYNC_OPS: Final = frozenset(get_args(PendingSyncOperation))

# Note: kernel.WaitScope defines PEER_LOCAL (no separate PRODUCER_HANDOFF member).
_NON_BLOCKING_WAIT_SCOPES: Final[frozenset[WaitScope]] = frozenset({WaitScope.PEER_LOCAL})
# Trusted drain convergence policy for obligation execution.
_DRAIN_ELIGIBLE_KINDS: Final[frozenset[str]] = frozenset({"task_cleanup"})
_MARKER_KEYS_BY_KIND: Final[Mapping[str, frozenset[str]]] = MappingProxyType(
    {
        "gather_recovery": frozenset({"machine_name", "generation"}),
        "projection_repair": frozenset({"scope_key", "scope_incarnation"}),
    }
)
# Settlement-only immutability guard (distinct from _MARKER_KEYS_BY_KIND so no-payload enqueue stays valid).
_IMMUTABLE_PAYLOAD_KEYS_BY_KIND: Final[Mapping[str, frozenset[str]]] = MappingProxyType(
    {
        "group_cancel": frozenset({"group_name", "obligation_id", "high_watermark", "terminate_running"}),
        "worker_remove": frozenset(
            {
                "group_name",
                "machine_name",
                "removal_obligation_id",
                "expected_worker_state_epoch",
                "terminate_running",
            }
        ),
    }
)
_RETIRED_SEMANTIC_FIELDS: Final[tuple[str, ...]] = (
    "obligation_id",
    "obligation_kind",
    "target_id",
    "generation",
    "state",
    "phase",
    "cursor",
    "cursor_digest",
    "progress_rev",
    "payload",
    "retirement_proof",
)

_PAGE_REF_PATTERN: Final = re.compile(r"^pages/[A-Za-z0-9._-]+\Z", re.ASCII)
_PAGE_HEADER_OVERHEAD_BYTES: Final = 128
_ZERO_INCARNATION: Final = Incarnation("0" * 32)
_VALUE_TYPES: Final = (OperationId, Generation, Revision, Digest, Incarnation, TxId, WaitScope)
_ITEM_KEYS: Final = frozenset(
    "schema_format kind obligation_id obligation_kind target_id generation state phase cursor "
    "cursor_digest progress_rev due_at retry_count payload draining_eligible idle_blocking "
    "wait_scope retirement_proof updated_at created_at".split()
)
_OUTBOX_KEYS: Final = frozenset(
    "schema_format kind queue_epoch selection_revision active_slot_count next_slot_position pages_root".split()
)
_PAGES_ROOT_REQUIRED_KEYS: Final = frozenset({"page_count", "pages"})
_PAGES_ROOT_OPTIONAL_KEYS: Final = frozenset({"pages_index_ref"})
_PAGE_ENVELOPE_KEYS: Final = frozenset({"schema_version", "page_index", "items"})
_INDEX_ENVELOPE_KEYS: Final = frozenset({"schema_version", "prev_index_page", "items"})
_PREV_INDEX_KEYS: Final = frozenset({"ref", "digest"})
_INDEX_HEADER_OVERHEAD_BYTES: Final = 256
_RETIRED_KEYS: Final = frozenset(
    "schema_format kind obligation_id obligation_kind target_id generation state phase cursor "
    "cursor_digest progress_rev retry_count payload retirement_proof retired_at created_at tx_id".split()
)
_PENDING_SYNC_KEYS: Final = frozenset(
    "schema_format obligation_id tx_id operation target_item_rev target_state updated_at".split()
)
_T = TypeVar("_T")


class SharedObligationLockRank(IntEnum):
    """Shared lock rank owned exclusively by ``project/obligations.py`` (zero Rank ``72``)."""

    OBLIGATIONS = 70


def _fail(code: str, message: str, *, cause: BaseException | None = None) -> NoReturn:
    raise kernel.FailClosedError(code, message, reason=project_reason(ProjectReasonCode.TX_INDETERMINATE)) from cause


def _require_literal(name: str, value: object, allowed: frozenset[str]) -> str:
    if type(value) is not str or value not in allowed:
        raise kernel.ValidationError(f"invalid_{name}", f"Invalid {name}: {value!r}.")
    return value


def _require_keys(data: object, expected: frozenset[str], record_type: str) -> Mapping[str, Any]:
    try:
        return storage.require_mapping_exact_keys(data, expected, record_type=record_type)
    except storage.StrictJsonError as exc:
        _fail(f"corrupt_{record_type}", str(exc), cause=exc)


def _load_dc(cls: type[_T], data: object, record_type: str, **converters: Callable[[Any], Any]) -> _T:
    parsed = _require_keys(data, frozenset(item.name for item in fields(cls)), record_type)  # type: ignore[arg-type]
    try:
        return cls(**{key: converters[key](val) if key in converters else val for key, val in parsed.items()})
    except (kernel.ValidationError, ValueError, TypeError) as exc:
        _fail(f"corrupt_{record_type}", str(exc), cause=exc)


def _encode(value: Any) -> Any:
    if isinstance(value, _VALUE_TYPES):
        return value.value
    if isinstance(value, Mapping):
        return {key: _encode(item) for key, item in value.items()}
    if type(value) in (list, tuple):
        return [_encode(item) for item in value]
    return value


def _dc_to_dict(obj: object, *, skip: frozenset[str] = frozenset()) -> dict[str, Any]:
    return {
        item.name: _encode(getattr(obj, item.name))
        for item in fields(obj)  # type: ignore[arg-type]
        if item.name not in skip
    }


def _freeze_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze_value(item) for key, item in value.items()})
    if type(value) in (list, tuple):
        return tuple(_freeze_value(item) for item in value)
    return value


def _freeze_mapping(name: str, value: object, *, optional: bool = False) -> MappingProxyType[str, Any] | None:
    if optional and value is None:
        return None
    if not isinstance(value, Mapping):
        raise kernel.ValidationError(f"invalid_{name}", f"{name} must be a mapping, got {type(value).__name__}.")
    return MappingProxyType({str(key): _freeze_value(item) for key, item in value.items()})


def _format_utc(dt: datetime) -> str:
    return kernel.format_utc_seconds(dt) if dt.microsecond == 0 else f"{dt:%Y-%m-%dT%H:%M:%S.%f}Z"


def _normalize_utc(value: datetime | str | None) -> str:
    if value is None:
        return kernel.format_utc_seconds(datetime.now(timezone.utc))
    if type(value) is datetime and value.tzinfo is timezone.utc:
        return _format_utc(value)
    if type(value) is str and kernel.is_valid_utc_timestamp(value):
        return value
    raise kernel.ValidationError("invalid_timestamp", f"Expected UTC datetime or ISO-8601 UTC str, got {value!r}.")


def _require_utc_datetime(name: str, value: object) -> datetime:
    if type(value) is not datetime or value.tzinfo is not timezone.utc:
        raise kernel.ValidationError(f"invalid_{name}", f"{name} must be a UTC-aware datetime.")
    return value


def _check_timestamps(obj: object, *names: str) -> None:
    for name in names:
        val = getattr(obj, name)
        if val is not None and not kernel.is_valid_utc_timestamp(val):
            raise kernel.ValidationError(f"invalid_{name}", f"Invalid UTC timestamp for {name}: {val!r}.")


def _validate_page_ref(raw: object) -> str:
    if type(raw) is not str or _PAGE_REF_PATTERN.fullmatch(raw) is None or ".." in raw:
        raise kernel.ValidationError("invalid_outbox_page_ref", f"Invalid outbox page_ref: {raw!r}.")
    return raw


def _validate_marker_payload(kind: ObligationKind, payload: Mapping[str, Any]) -> None:
    expected_keys = _MARKER_KEYS_BY_KIND.get(kind)
    if expected_keys is None:
        return
    if frozenset(payload.keys()) != expected_keys:
        raise kernel.ValidationError(
            "invalid_obligation_payload",
            f"{kind} payload must contain exact keys {sorted(expected_keys)}, got {sorted(payload.keys())}.",
        )
    if kind == "gather_recovery":
        kernel.MachineName(payload["machine_name"])
        Generation(payload["generation"])
    else:
        kernel.ScopeKey(payload["scope_key"])
        Incarnation(payload["scope_incarnation"])


def _validate_drain_eligibility(kind: ObligationKind, draining_eligible: bool) -> None:
    if draining_eligible and kind not in _DRAIN_ELIGIBLE_KINDS:
        raise kernel.ValidationError(
            "invalid_draining_eligible",
            f"draining_eligible=True is only permitted for {sorted(_DRAIN_ELIGIBLE_KINDS)}, got {kind!r}.",
        )


def _validate_wait_blocking(state: ObligationState, wait_scope: WaitScope | None, idle_blocking: bool) -> None:
    if state in ACTIVE_OBLIGATION_STATES and not idle_blocking:
        if state != "WAITING" or wait_scope not in _NON_BLOCKING_WAIT_SCOPES:
            allowed = sorted(scope.value for scope in _NON_BLOCKING_WAIT_SCOPES)
            raise kernel.ValidationError(
                "invalid_idle_blocking",
                f"idle_blocking=False on active obligation requires state='WAITING' and wait_scope in {allowed}.",
            )
    if wait_scope is WaitScope.LOCAL_BLOCKER and not idle_blocking:
        raise kernel.ValidationError("invalid_idle_blocking", "WaitScope.LOCAL_BLOCKER requires idle_blocking=True.")


def _normalize_deferrals(local_deferrals: Mapping[str, datetime] | None) -> dict[str, datetime]:
    if local_deferrals is None:
        return {}
    if not isinstance(local_deferrals, Mapping):
        raise kernel.ValidationError("invalid_local_deferrals", "local_deferrals must be a mapping or None.")
    result: dict[str, datetime] = {}
    for key, value in local_deferrals.items():
        if type(key) is not str or not key:
            raise kernel.ValidationError("invalid_local_deferrals", f"Invalid obligation_id key: {key!r}.")
        result[key] = _require_utc_datetime("local_deferrals", value)
    return result


def _build_priority_lookup(local_order: Sequence[tuple[int, str | None]] | None) -> tuple[dict[str, int], int]:
    if local_order is None:
        return {}, 0
    if isinstance(local_order, (str, bytes, bytearray)) or not isinstance(local_order, Sequence):
        raise kernel.ValidationError("invalid_local_order", "local_order must be a sequence of (int, str | None).")
    explicit: dict[str, int] = {}
    default_priority: int | None = None
    for entry in local_order:
        if type(entry) is not tuple or len(entry) != 2:
            raise kernel.ValidationError("invalid_local_order", "Each local_order entry must be (int, str | None).")
        priority, obl_id = entry
        kernel.require_strict_int(priority, "local_order_priority")
        if obl_id is None:
            default_priority = priority if default_priority is None else min(default_priority, priority)
        elif type(obl_id) is str and obl_id:
            prev = explicit.get(obl_id)
            explicit[obl_id] = priority if prev is None else min(prev, priority)
        else:
            raise kernel.ValidationError("invalid_local_order", f"Invalid obligation_id in local_order: {obl_id!r}.")
    return explicit, default_priority if default_priority is not None else (max(explicit.values(), default=-1) + 1)


def _require_actor(actor: object) -> VerifiedActor:
    if type(actor) is not VerifiedActor:
        raise kernel.ValidationError("invalid_actor", "actor must be a VerifiedActor (None is forbidden).")
    return actor


def _actor_can_drain(actor: VerifiedActor) -> bool:
    return (
        actor.principal in {PrincipalKind.CLI_DRAIN, PrincipalKind.WORKER}
        and PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP in actor.capabilities
    )


def _check_commit_actor(actor: VerifiedActor, *, operation: str) -> bool:
    """Validate actor for commit/reconcile; return True when holding ``ADVANCE_OBLIGATION``."""
    _require_actor(actor)
    if PrincipalCapabilities.ADVANCE_OBLIGATION in actor.capabilities:
        return True
    if _actor_can_drain(actor):
        return False
    actor.require(PrincipalCapabilities.ADVANCE_OBLIGATION, operation=operation)
    return True


def _check_actor_for_item(actor: VerifiedActor, *, item: ObligationRecord | None, operation: str) -> bool:
    """Enforce actor capability against an existing (or absent) obligation item."""
    if _check_commit_actor(actor, operation=operation):
        return True
    if item is not None and item.obligation_kind in _DRAIN_ELIGIBLE_KINDS and item.draining_eligible:
        return False
    actor.require(PrincipalCapabilities.ADVANCE_OBLIGATION, operation=operation)
    return False


def _make_slot(rec: ObligationRecord, pos: int) -> ObligationOutboxSlot:
    return ObligationOutboxSlot(
        pos,
        rec.obligation_id,
        rec.obligation_kind,
        rec.target_id,
        rec.generation,
        rec.state,
        rec.due_at,
        rec.draining_eligible,
        rec.idle_blocking,
        rec.wait_scope,
    )


def _cas_failure(
    result: Lost | Unknown,
    *,
    record: ObligationRecord | None,
    outbox_rev: Revision | None,
    retired_ref: str | None = None,
) -> ObligationStepOutcome:
    if isinstance(result, Lost):
        rev = outbox_rev if outbox_rev is not None else Revision(result.winner_rev)
        return ObligationStepOutcome(
            "conflict", record, rev, retired_ref, project_reason(ProjectReasonCode.CAS_CONFLICT)
        )
    return ObligationStepOutcome(
        "unknown", record, outbox_rev, retired_ref, project_reason(ProjectReasonCode.TX_INDETERMINATE)
    )


def _key_matches(key: ObligationKey, record: ObligationRecord) -> bool:
    return (
        record.obligation_id == key.obligation_id
        and record.generation == key.generation
        and record.phase == key.phase
        and (key.expected_cursor_digest is None or record.cursor_digest == key.expected_cursor_digest)
        and (key.expected_progress_rev is None or record.progress_rev == key.expected_progress_rev)
    )


def _is_non_blocking_peer_slot(slot: ObligationOutboxSlot) -> bool:
    return slot.state == "WAITING" and slot.wait_scope in _NON_BLOCKING_WAIT_SCOPES and slot.idle_blocking is False


def _is_locally_actionable_cleanup(record: ObligationRecord, local_machine_name: str) -> bool:
    """Return True when a task_cleanup obligation still awaits ``local_machine_name``."""
    if record.state not in ACTIVE_OBLIGATION_STATES or record.phase != "awaiting_acks":
        return True
    required = record.payload.get("required_machines")
    if not isinstance(required, (list, tuple)):
        return True
    if local_machine_name not in required:
        return False
    acks = record.payload.get("acknowledgements", {})
    exempted = record.payload.get("exempted_machines", {})
    if not isinstance(acks, Mapping) or not isinstance(exempted, Mapping):
        return True
    return local_machine_name not in acks and local_machine_name not in exempted


def _retired_semantic_digest(data: Mapping[str, Any]) -> str:
    subset = {field_name: _encode(data[field_name]) for field_name in _RETIRED_SEMANTIC_FIELDS}
    return storage.canonical_json_digest(subset)


@dataclass(frozen=True, slots=True)
class ObligationRecord:
    """Validated Format-7 obligation item stored at ``obligations/items/<obligation_id>/``."""

    rev: Revision
    cell_incarnation: Incarnation
    obligation_id: OperationId
    obligation_kind: ObligationKind
    target_id: str
    generation: Generation
    state: ObligationState
    phase: str
    cursor: Mapping[str, Any]
    cursor_digest: Digest
    progress_rev: Revision
    due_at: str
    retry_count: int
    payload: Mapping[str, Any]
    draining_eligible: bool
    idle_blocking: bool
    retirement_proof: Mapping[str, Any] | None
    updated_at: str
    created_at: str
    schema_format: int = OBLIGATION_SCHEMA_FORMAT
    wait_scope: WaitScope | None = None

    def __post_init__(self) -> None:
        for name, expected in (
            ("rev", Revision),
            ("cell_incarnation", Incarnation),
            ("obligation_id", OperationId),
            ("generation", Generation),
            ("cursor_digest", Digest),
            ("progress_rev", Revision),
        ):
            _require_type(name, getattr(self, name), expected)
        if kernel.require_strict_int(self.schema_format, "schema_format") != OBLIGATION_SCHEMA_FORMAT:
            raise kernel.ValidationError("unsupported_project_format", f"Expected Format-{OBLIGATION_SCHEMA_FORMAT}.")
        _require_literal("obligation_kind", self.obligation_kind, _OBLIGATION_KINDS)
        _require_literal("state", self.state, _ALL_STATES)
        kernel.require_bounded_utf8(self.target_id, "target_id", max_bytes=256)
        kernel.require_identifier(self.phase, "phase")
        kernel.require_strict_int(self.retry_count, "retry_count", min_value=0)
        if self.progress_rev.value < 1:
            raise kernel.ValidationError("invalid_progress_rev", "progress_rev must be >= 1.")
        kernel.require_strict_bool(self.draining_eligible, "draining_eligible")
        kernel.require_strict_bool(self.idle_blocking, "idle_blocking")
        _require_type("wait_scope", self.wait_scope, WaitScope, optional=True)
        _validate_drain_eligibility(self.obligation_kind, self.draining_eligible)
        _validate_wait_blocking(self.state, self.wait_scope, self.idle_blocking)
        _check_timestamps(self, "due_at", "updated_at", "created_at")
        frozen_cursor = _freeze_mapping("cursor", self.cursor)
        frozen_payload = _freeze_mapping("payload", self.payload)
        assert frozen_cursor is not None and frozen_payload is not None
        expected_digest = Digest(storage.canonical_json_digest(frozen_cursor))
        if self.cursor_digest != expected_digest:
            raise kernel.ValidationError(
                "cursor_digest_mismatch", f"{self.cursor_digest.value} != {expected_digest.value}."
            )
        _validate_marker_payload(self.obligation_kind, frozen_payload)
        object.__setattr__(self, "cursor", frozen_cursor)
        object.__setattr__(self, "payload", frozen_payload)
        object.__setattr__(
            self, "retirement_proof", _freeze_mapping("retirement_proof", self.retirement_proof, optional=True)
        )

    @property
    def key(self) -> ObligationKey:
        """Return the exact 5-field CAS ``ObligationKey`` for this record snapshot."""
        return ObligationKey(
            obligation_id=self.obligation_id,
            generation=self.generation,
            phase=self.phase,
            expected_cursor_digest=self.cursor_digest,
            expected_progress_rev=self.progress_rev,
        )

    def to_payload(self) -> dict[str, Any]:
        return {"kind": OBLIGATION_ITEM_KIND, **_dc_to_dict(self, skip=frozenset({"rev", "cell_incarnation"}))}

    def to_retired_archive(self, *, tx_id: TxId) -> dict[str, Any]:
        data = self.to_payload()
        for omitted in ("due_at", "draining_eligible", "idle_blocking", "wait_scope", "updated_at"):
            data.pop(omitted)
        return {**data, "retired_at": self.updated_at, "tx_id": tx_id.value}

    @classmethod
    def from_cell_snapshot(cls, snapshot: storage.CellSnapshot) -> ObligationRecord:
        parsed = _require_keys(snapshot.payload, _ITEM_KEYS, "obligation_item")
        if parsed["kind"] != OBLIGATION_ITEM_KIND:
            _fail("corrupt_obligation_item", f"Unexpected kind: {parsed['kind']!r}.")
        try:
            wait_raw = parsed["wait_scope"]
            body: dict[str, Any] = {key: val for key, val in parsed.items() if key != "kind"}
            body.update(
                rev=Revision(snapshot.rev),
                cell_incarnation=Incarnation(snapshot.cell_incarnation),
                obligation_id=OperationId(parsed["obligation_id"]),
                generation=Generation(parsed["generation"]),
                cursor_digest=Digest(parsed["cursor_digest"]),
                progress_rev=Revision(parsed["progress_rev"]),
                wait_scope=None if wait_raw is None else WaitScope(wait_raw),
            )
            return cls(**body)
        except (kernel.ValidationError, ValueError, TypeError) as exc:
            _fail("corrupt_obligation_item", str(exc), cause=exc)


@dataclass(frozen=True, slots=True)
class ObligationOutboxSlot:
    """Compact active scheduling slot persisted inside immutable outbox pages."""

    slot_position: int
    obligation_id: OperationId
    obligation_kind: ObligationKind
    target_id: str
    generation: Generation
    state: ObligationState
    due_at: str
    draining_eligible: bool
    idle_blocking: bool
    wait_scope: WaitScope | None = None

    def __post_init__(self) -> None:
        kernel.require_strict_int(self.slot_position, "slot_position", min_value=1)
        _require_type("obligation_id", self.obligation_id, OperationId)
        _require_literal("obligation_kind", self.obligation_kind, _OBLIGATION_KINDS)
        kernel.require_bounded_utf8(self.target_id, "target_id", max_bytes=256)
        _require_type("generation", self.generation, Generation)
        _require_literal("state", self.state, ACTIVE_OBLIGATION_STATES)
        _check_timestamps(self, "due_at")
        kernel.require_strict_bool(self.draining_eligible, "draining_eligible")
        kernel.require_strict_bool(self.idle_blocking, "idle_blocking")
        _require_type("wait_scope", self.wait_scope, WaitScope, optional=True)
        _validate_drain_eligibility(self.obligation_kind, self.draining_eligible)
        _validate_wait_blocking(self.state, self.wait_scope, self.idle_blocking)

    def to_dict(self) -> dict[str, Any]:
        return _dc_to_dict(self)

    @classmethod
    def from_dict(cls, data: object) -> ObligationOutboxSlot:
        return _load_dc(
            cls,
            data,
            "obligation_outbox_slot",
            obligation_id=OperationId,
            generation=Generation,
            wait_scope=lambda raw: None if raw is None else WaitScope(raw),
        )


@dataclass(frozen=True, slots=True)
class ObligationOutboxPageRef:
    """Directory pointer to one immutable page under ``obligations/outbox/pages/``."""

    page_index: int
    ref: str
    slot_count: int
    min_due_at: str
    digest: Digest

    def __post_init__(self) -> None:
        kernel.require_strict_int(self.page_index, "page_index", min_value=0)
        _validate_page_ref(self.ref)
        kernel.require_strict_int(
            self.slot_count, "slot_count", min_value=1, max_value=OBLIGATION_OUTBOX_PAGE_MAX_ITEMS
        )
        _check_timestamps(self, "min_due_at")
        _require_type("digest", self.digest, Digest)

    def to_dict(self) -> dict[str, Any]:
        return _dc_to_dict(self)

    @classmethod
    def from_dict(cls, data: object) -> ObligationOutboxPageRef:
        return _load_dc(cls, data, "obligation_outbox_page_ref", digest=Digest)


@dataclass(frozen=True, slots=True)
class ObligationOutboxPage:
    """Decoded immutable outbox page stored via ``storage.journal``."""

    page_index: int
    items: tuple[ObligationOutboxSlot, ...]
    schema_version: int = OBLIGATION_OUTBOX_PAGE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if kernel.require_strict_int(self.schema_version, "schema_version") != OBLIGATION_OUTBOX_PAGE_SCHEMA_VERSION:
            raise kernel.ValidationError("invalid_outbox_page_schema", f"Bad schema_version: {self.schema_version}.")
        kernel.require_strict_int(self.page_index, "page_index", min_value=0)
        if type(self.items) is not tuple or any(type(item) is not ObligationOutboxSlot for item in self.items):
            raise kernel.ValidationError("invalid_outbox_page_items", "items must be a tuple of ObligationOutboxSlot.")
        if len(self.items) > OBLIGATION_OUTBOX_PAGE_MAX_ITEMS:
            raise kernel.ValidationError("invalid_outbox_page_items", "items exceeds max page size.")


@dataclass(frozen=True, slots=True)
class ObligationOutboxIndexRef:
    """Head pointer to linked immutable outbox page-index files under ``obligations/outbox/pages/``."""

    ref: str
    digest: Digest
    page_count: int

    def __post_init__(self) -> None:
        _validate_page_ref(self.ref)
        _require_type("digest", self.digest, Digest)
        kernel.require_strict_int(self.page_count, "page_count", min_value=1)

    def to_dict(self) -> dict[str, Any]:
        return _dc_to_dict(self)

    @classmethod
    def from_dict(cls, data: object) -> ObligationOutboxIndexRef:
        return _load_dc(cls, data, "obligation_outbox_index_ref", digest=Digest)


@dataclass(frozen=True, slots=True)
class ObligationOutboxSnapshot:
    """Validated snapshot of the paginated ``obligations/outbox/`` directory cell."""

    rev: Revision
    cell_incarnation: Incarnation
    queue_epoch: Incarnation
    selection_revision: Revision
    active_slot_count: int
    next_slot_position: int
    page_count: int
    pages: tuple[ObligationOutboxPageRef, ...]
    pages_index_ref: ObligationOutboxIndexRef | None = None

    def __post_init__(self) -> None:
        for name, expected in (
            ("rev", Revision),
            ("cell_incarnation", Incarnation),
            ("queue_epoch", Incarnation),
            ("selection_revision", Revision),
        ):
            _require_type(name, getattr(self, name), expected)
        if self.selection_revision.value < 1:
            raise kernel.ValidationError("invalid_selection_revision", "selection_revision must be >= 1.")
        kernel.require_strict_int(self.active_slot_count, "active_slot_count", min_value=0)
        kernel.require_strict_int(self.next_slot_position, "next_slot_position", min_value=1)
        kernel.require_strict_int(self.page_count, "page_count", min_value=0)
        if type(self.pages) is not tuple or any(type(ref) is not ObligationOutboxPageRef for ref in self.pages):
            raise kernel.ValidationError("invalid_outbox_pages", "pages must be a tuple of ObligationOutboxPageRef.")
        _require_type("pages_index_ref", self.pages_index_ref, ObligationOutboxIndexRef, optional=True)
        if self.pages_index_ref is not None:
            if self.pages:
                raise kernel.ValidationError(
                    "invalid_outbox_pages", "Inline pages must be empty when pages_index_ref is set."
                )
            if self.page_count != self.pages_index_ref.page_count:
                raise kernel.ValidationError("invalid_outbox_pages", "page_count disagrees with pages_index_ref.")
            if self.active_slot_count < self.page_count:
                raise kernel.ValidationError("invalid_outbox_pages", "active_slot_count < page_count.")
        else:
            if self.page_count != len(self.pages) or (self.active_slot_count == 0) != (self.page_count == 0):
                raise kernel.ValidationError("invalid_outbox_pages", "active_slot_count/page_count mismatch.")
            if sum(ref.slot_count for ref in self.pages) != self.active_slot_count:
                raise kernel.ValidationError(
                    "invalid_outbox_pages", "active_slot_count disagrees with page slot counts."
                )

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_format": OBLIGATION_SCHEMA_FORMAT,
            "kind": OBLIGATION_OUTBOX_KIND,
            "queue_epoch": self.queue_epoch.value,
            "selection_revision": self.selection_revision.value,
            "active_slot_count": self.active_slot_count,
            "next_slot_position": self.next_slot_position,
            "pages_root": {
                "page_count": self.page_count,
                "pages": [ref.to_dict() for ref in self.pages],
                "pages_index_ref": None if self.pages_index_ref is None else self.pages_index_ref.to_dict(),
            },
        }

    @classmethod
    def from_cell_snapshot(cls, snapshot: storage.CellSnapshot) -> ObligationOutboxSnapshot:
        parsed = _require_keys(snapshot.payload, _OUTBOX_KEYS, "obligation_outbox")
        if parsed["kind"] != OBLIGATION_OUTBOX_KIND or parsed["schema_format"] != OBLIGATION_SCHEMA_FORMAT:
            _fail("corrupt_obligation_outbox", "Obligation outbox kind/schema_format mismatch.")
        try:
            pages_root = storage.require_mapping_exact_keys(
                parsed["pages_root"],
                _PAGES_ROOT_REQUIRED_KEYS,
                optional=_PAGES_ROOT_OPTIONAL_KEYS,
                record_type="obligation_outbox.pages_root",
            )
        except storage.StrictJsonError as exc:
            _fail("corrupt_obligation_outbox.pages_root", str(exc), cause=exc)
        raw_pages = pages_root["pages"]
        if type(raw_pages) not in (list, tuple):
            _fail("corrupt_obligation_outbox", "pages_root.pages must be a list or tuple.")
        raw_index = pages_root.get("pages_index_ref")
        try:
            index_ref = None if raw_index is None else ObligationOutboxIndexRef.from_dict(raw_index)
            return cls(
                Revision(snapshot.rev),
                Incarnation(snapshot.cell_incarnation),
                Incarnation(parsed["queue_epoch"]),
                Revision(parsed["selection_revision"]),
                parsed["active_slot_count"],
                parsed["next_slot_position"],
                pages_root["page_count"],
                tuple(ObligationOutboxPageRef.from_dict(item) for item in raw_pages),
                index_ref,
            )
        except (kernel.ValidationError, ValueError, TypeError) as exc:
            _fail("corrupt_obligation_outbox", str(exc), cause=exc)


@dataclass(frozen=True, slots=True)
class OutboxScanCursor:
    """Bounded continuation cursor bound to scan mode, outbox snapshot, pending-sync, and inputs."""

    outbox_rev: Revision
    cell_incarnation: Incarnation
    pending_sync_digest: Digest | None
    next_page_pos: int
    page_slot_offset: int = 0
    mode: Literal["select", "tail"] = "select"
    inputs_digest: Digest | None = None
    # Accumulated selection state (mode == "select"):
    min_deferred_at: str | None = None
    seen_pending: bool = False
    best_rank: tuple[int, str, int] | None = None
    best_slot_id: OperationId | None = None
    best_slot_pos: tuple[int, int] | None = None
    excluded_ids: tuple[str, ...] = ()
    # Accumulated tail proof state (mode == "tail"):
    has_due: bool = False
    any_idle_blocking: bool = False
    deferred_count: int = 0
    checked_matched: bool = False
    checked_valid: bool = True
    # Optional incremental index-page resumption (indexed outboxes):
    index_page_ref: str | None = None
    index_page_digest: Digest | None = None
    index_entry_offset: int = 0
    index_pages_seen: int = 0
    index_slots_seen: int = 0

    def __post_init__(self) -> None:
        _require_type("outbox_rev", self.outbox_rev, Revision)
        _require_type("cell_incarnation", self.cell_incarnation, Incarnation)
        _require_type("pending_sync_digest", self.pending_sync_digest, Digest, optional=True)
        kernel.require_strict_int(self.next_page_pos, "next_page_pos", min_value=0)
        kernel.require_strict_int(self.page_slot_offset, "page_slot_offset", min_value=0)
        _require_literal("mode", self.mode, frozenset({"select", "tail"}))
        _require_type("inputs_digest", self.inputs_digest, Digest, optional=True)
        _check_timestamps(self, "min_deferred_at")
        for flag in ("seen_pending", "has_due", "any_idle_blocking", "checked_matched", "checked_valid"):
            kernel.require_strict_bool(getattr(self, flag), flag)
        _require_type("best_slot_id", self.best_slot_id, OperationId, optional=True)
        kernel.require_strict_int(self.deferred_count, "deferred_count", min_value=0)
        if type(self.excluded_ids) is not tuple or any(type(item) is not str for item in self.excluded_ids):
            raise kernel.ValidationError("invalid_excluded_ids", "excluded_ids must be a tuple of str.")
        if self.index_page_ref is not None:
            _validate_page_ref(self.index_page_ref)
        _require_type("index_page_digest", self.index_page_digest, Digest, optional=True)
        kernel.require_strict_int(self.index_entry_offset, "index_entry_offset", min_value=0)
        kernel.require_strict_int(self.index_pages_seen, "index_pages_seen", min_value=0)
        kernel.require_strict_int(self.index_slots_seen, "index_slots_seen", min_value=0)


@dataclass(frozen=True, slots=True)
class ObligationSelection:
    """Result returned by Phase-1 read-only ``select_due_obligation``."""

    status: ObligationSelectionStatus
    record: ObligationRecord | None
    slot: ObligationOutboxSlot | None
    outbox_rev: Revision
    checked_slot: ObligationKey | None
    next_due_at: str | None = None
    continuation: OutboxScanCursor | None = None
    budget_exhausted: bool = False

    def __post_init__(self) -> None:
        _require_literal("status", self.status, _SELECTION_STATUSES)
        _require_type("record", self.record, ObligationRecord, optional=True)
        _require_type("slot", self.slot, ObligationOutboxSlot, optional=True)
        _require_type("outbox_rev", self.outbox_rev, Revision)
        _require_type("checked_slot", self.checked_slot, ObligationKey, optional=True)
        _check_timestamps(self, "next_due_at")
        _require_type("continuation", self.continuation, OutboxScanCursor, optional=True)
        kernel.require_strict_bool(self.budget_exhausted, "budget_exhausted")


@dataclass(frozen=True, slots=True)
class ObligationBusinessStepResult:
    """Structured result emitted by a Phase-2 business step (executed without Rank 70)."""

    status: ObligationBusinessStepStatus
    next_phase: str | None = None
    next_cursor: Mapping[str, Any] | None = None
    next_due_at: str | None = None
    wait_scope: WaitScope | None = None
    idle_blocking: bool = True
    retirement_proof: Mapping[str, Any] | None = None
    payload_updates: Mapping[str, Any] | None = None
    reason: ReasonRef | None = None

    def __post_init__(self) -> None:
        _require_literal("status", self.status, _BUSINESS_STEP_STATUSES)
        if self.next_phase is not None:
            kernel.require_identifier(self.next_phase, "next_phase")
        _check_timestamps(self, "next_due_at")
        _require_type("wait_scope", self.wait_scope, WaitScope, optional=True)
        kernel.require_strict_bool(self.idle_blocking, "idle_blocking")
        if self.status in {"progressed", "waiting"}:
            state: ObligationState = "WAITING" if self.status == "waiting" else "PENDING"
            _validate_wait_blocking(state, self.wait_scope, self.idle_blocking)
        _require_type("reason", self.reason, ReasonRef, optional=True)
        for name in ("next_cursor", "retirement_proof", "payload_updates"):
            object.__setattr__(self, name, _freeze_mapping(name, getattr(self, name), optional=True))


@dataclass(frozen=True, slots=True)
class CommitObligationStepRequest:
    """Phase-3 CAS commit request advancing or retiring an obligation."""

    expected_key: ObligationKey
    tx_id: TxId
    next_state: ObligationState
    next_phase: str
    next_cursor: Mapping[str, Any]
    next_due_at: str
    retry_count: int | None = None
    draining_eligible: bool | None = None
    idle_blocking: bool = True
    wait_scope: WaitScope | None = None
    payload_updates: Mapping[str, Any] | None = None
    retirement_proof: Mapping[str, Any] | None = None
    updated_at: datetime | str | None = None

    def __post_init__(self) -> None:
        _require_type("expected_key", self.expected_key, ObligationKey)
        if self.expected_key.expected_cursor_digest is None or self.expected_key.expected_progress_rev is None:
            raise kernel.ValidationError(
                "incomplete_obligation_key",
                "CommitObligationStepRequest requires expected_cursor_digest and expected_progress_rev.",
            )
        _require_type("tx_id", self.tx_id, TxId)
        _require_literal("next_state", self.next_state, _ALL_STATES)
        kernel.require_identifier(self.next_phase, "next_phase")
        object.__setattr__(self, "next_cursor", _freeze_mapping("next_cursor", self.next_cursor))
        object.__setattr__(self, "next_due_at", _normalize_utc(self.next_due_at))
        if self.retry_count is not None:
            kernel.require_strict_int(self.retry_count, "retry_count", min_value=0)
        if self.draining_eligible is not None:
            kernel.require_strict_bool(self.draining_eligible, "draining_eligible")
        kernel.require_strict_bool(self.idle_blocking, "idle_blocking")
        _require_type("wait_scope", self.wait_scope, WaitScope, optional=True)
        _validate_wait_blocking(self.next_state, self.wait_scope, self.idle_blocking)
        for name in ("payload_updates", "retirement_proof"):
            object.__setattr__(self, name, _freeze_mapping(name, getattr(self, name), optional=True))
        if self.updated_at is not None:
            object.__setattr__(self, "updated_at", _normalize_utc(self.updated_at))


@dataclass(frozen=True, slots=True)
class ObligationStepOutcome:
    """Outcome returned by ``enqueue_obligation`` and ``commit_obligation_step``."""

    status: ObligationStepStatus
    record: ObligationRecord | None
    outbox_rev: Revision | None
    retired_ref: str | None = None
    reason: ReasonRef | None = None

    def __post_init__(self) -> None:
        _require_literal("status", self.status, _STEP_STATUSES)
        _require_type("record", self.record, ObligationRecord, optional=True)
        _require_type("outbox_rev", self.outbox_rev, Revision, optional=True)
        if self.retired_ref is not None and type(self.retired_ref) is not str:
            raise kernel.ValidationError("invalid_retired_ref", "retired_ref must be str or None.")
        _require_type("reason", self.reason, ReasonRef, optional=True)


@dataclass(frozen=True, slots=True)
class OutboxTailProof:
    """Phase-4 quiescence verdict (exit gate: ``not more and not idle_blocking``)."""

    more: bool
    idle_blocking: bool
    confirmed_global_empty: bool
    outbox_rev: Revision
    active_slot_count: int
    deferred_count: int
    reason: ReasonRef | None = None
    continuation: OutboxScanCursor | None = None
    budget_exhausted: bool = False

    def __post_init__(self) -> None:
        for name in ("more", "idle_blocking", "confirmed_global_empty"):
            kernel.require_strict_bool(getattr(self, name), name)
        _require_type("outbox_rev", self.outbox_rev, Revision)
        kernel.require_strict_int(self.active_slot_count, "active_slot_count", min_value=0)
        kernel.require_strict_int(self.deferred_count, "deferred_count", min_value=0)
        _require_type("reason", self.reason, ReasonRef, optional=True)
        _require_type("continuation", self.continuation, OutboxScanCursor, optional=True)
        kernel.require_strict_bool(self.budget_exhausted, "budget_exhausted")


@dataclass(frozen=True, slots=True)
class _PendingSyncIntent:
    schema_format: int
    obligation_id: OperationId
    tx_id: TxId
    operation: PendingSyncOperation
    target_item_rev: int
    target_state: ObligationState
    updated_at: str

    def __post_init__(self) -> None:
        if kernel.require_strict_int(self.schema_format, "schema_format") != OBLIGATION_SCHEMA_FORMAT:
            _fail("corrupt_pending_sync", f"Unsupported schema_format: {self.schema_format}.")
        _require_type("obligation_id", self.obligation_id, OperationId)
        _require_type("tx_id", self.tx_id, TxId)
        _require_literal("operation", self.operation, _PENDING_SYNC_OPS)
        kernel.require_strict_int(self.target_item_rev, "target_item_rev", min_value=1)
        _require_literal("target_state", self.target_state, _ALL_STATES)
        _check_timestamps(self, "updated_at")

    def to_dict(self) -> dict[str, Any]:
        return _dc_to_dict(self)

    @classmethod
    def from_dict(cls, data: object) -> _PendingSyncIntent:
        parsed = _require_keys(data, _PENDING_SYNC_KEYS, "obligation_pending_sync")
        try:
            return cls(
                schema_format=parsed["schema_format"],
                obligation_id=OperationId(parsed["obligation_id"]),
                tx_id=TxId(parsed["tx_id"]),
                operation=parsed["operation"],
                target_item_rev=parsed["target_item_rev"],
                target_state=parsed["target_state"],
                updated_at=parsed["updated_at"],
            )
        except (kernel.ValidationError, ValueError, TypeError) as exc:
            _fail("corrupt_obligation_pending_sync", str(exc), cause=exc)


def _empty_outbox() -> ObligationOutboxSnapshot:
    return ObligationOutboxSnapshot(Revision(0), _ZERO_INCARNATION, _ZERO_INCARNATION, Revision(1), 0, 1, 0, ())


class _BudgetExhaustedError(Exception):
    """Internal control-flow signal when a WorkBudget cannot admit the next bounded I/O step."""


class _OpAccount:
    """Mutable actual usage recorder for one active ``_budget_op`` scope."""

    __slots__ = ("ops", "bytes", "_committed")

    def __init__(self) -> None:
        self.ops = 0
        self.bytes = 0
        self._committed = False

    def record(self, *, ops: int = 1, bytes_amount: int = 0) -> None:
        self.ops += ops
        self.bytes += bytes_amount
        self._committed = True


def _items_only_exhausted(budget: kernel.WorkBudget) -> bool:
    cur: kernel.WorkBudget | None = budget
    any_items_exhausted = False
    while cur is not None:
        snap = cur.snapshot()
        policy = cur.policy
        if (
            snap.operations_consumed + snap.operations_reserved >= policy.operations_limit
            or snap.bytes_consumed + snap.bytes_reserved >= policy.bytes_limit
            or cur.deadline_exceeded()
        ):
            return False
        if snap.items_consumed >= policy.items_limit:
            any_items_exhausted = True
        cur = cur._parent
    return any_items_exhausted


def _admits_settlement_io(budget: kernel.WorkBudget, *, max_operations: int, max_bytes: int) -> bool:
    cur: kernel.WorkBudget | None = budget
    while cur is not None:
        snap = cur.snapshot()
        policy = cur.policy
        if (
            snap.operations_consumed + snap.operations_reserved + max_operations > policy.operations_limit
            or snap.bytes_consumed + snap.bytes_reserved + max_bytes > policy.bytes_limit
            or cur.deadline_exceeded()
        ):
            return False
        cur = cur._parent
    return True


@contextmanager
def _budget_op(
    budget: kernel.WorkBudget | None,
    *,
    max_operations: int = 1,
    max_bytes: int = 0,
    ignore_items_limit: bool = False,
) -> Iterator[_OpAccount]:
    """Reserve budget and immediately enter ownership; commit exact usage on exit without clamping."""
    acct = _OpAccount()
    if budget is None:
        yield acct
        return
    if ignore_items_limit and _items_only_exhausted(budget):
        if not _admits_settlement_io(budget, max_operations=max_operations, max_bytes=max_bytes):
            raise _BudgetExhaustedError()
        try:
            yield acct
        except BaseException:
            if not acct._committed:
                budget.charge_unreserved(operations=1, bytes_amount=0)
            else:
                budget.charge_unreserved(operations=acct.ops, bytes_amount=acct.bytes)
            raise
        if acct._committed:
            budget.charge_unreserved(operations=acct.ops, bytes_amount=acct.bytes)
        return
    reservation = budget.reserve(max_operations=max_operations, max_bytes=max_bytes)
    if reservation is None:
        raise _BudgetExhaustedError()
    with reservation:
        try:
            yield acct
        except BaseException:
            if not acct._committed:
                reservation.commit(actual_operations=1, actual_bytes=0)
            else:
                reservation.commit(actual_operations=acct.ops, actual_bytes=acct.bytes)
            raise
        if acct._committed:
            reservation.commit(actual_operations=acct.ops, actual_bytes=acct.bytes)


def _pending_sync_digest(pending: _PendingSyncIntent | None) -> Digest | None:
    return None if pending is None else Digest(storage.canonical_json_digest(pending.to_dict()))


def _cursor_matches(
    cursor: OutboxScanCursor | None,
    outbox: ObligationOutboxSnapshot,
    pending_digest: Digest | None,
    *,
    mode: Literal["select", "tail"],
    inputs_digest: Digest,
) -> bool:
    return (
        cursor is not None
        and cursor.mode == mode
        and cursor.outbox_rev == outbox.rev
        and cursor.cell_incarnation == outbox.cell_incarnation
        and cursor.pending_sync_digest == pending_digest
        and cursor.inputs_digest == inputs_digest
    )


def _validate_page_refs(
    refs: Sequence[ObligationOutboxPageRef],
    *,
    expected_page_count: int,
    expected_active_slots: int,
    record_type: str = "obligation_outbox_index",
) -> None:
    if len(refs) != expected_page_count:
        _fail(f"corrupt_{record_type}", f"Page count mismatch: loaded {len(refs)} != {expected_page_count}.")
    seen_paths: set[str] = set()
    seen_indices: set[int] = set()
    slot_total = 0
    for ref in refs:
        if ref.ref in seen_paths:
            _fail(f"corrupt_{record_type}", f"Duplicate outbox page ref: {ref.ref}.")
        if ref.page_index in seen_indices:
            _fail(f"corrupt_{record_type}", f"Duplicate outbox page_index: {ref.page_index}.")
        seen_paths.add(ref.ref)
        seen_indices.add(ref.page_index)
        slot_total += ref.slot_count
    if slot_total != expected_active_slots:
        _fail(f"corrupt_{record_type}", f"Slot count mismatch: summed {slot_total} != {expected_active_slots}.")


class _TxAccount:
    """Tracks actual consumption inside one single upfront transaction reservation."""

    __slots__ = ("ops", "bytes", "_res", "_charge_budget")

    def __init__(
        self,
        res: kernel.BudgetReservation | None,
        *,
        charge_budget: kernel.WorkBudget | None = None,
    ) -> None:
        self.ops = 0
        self.bytes = 0
        self._res = res
        self._charge_budget = charge_budget

    def add(self, *, ops: int = 1, bytes_amount: int = 0) -> None:
        self.ops += ops
        self.bytes += bytes_amount

    def commit(self) -> None:
        if self._res is not None and self._res.active:
            self._res.commit(actual_operations=self.ops, actual_bytes=self.bytes)
        elif self._charge_budget is not None and (self.ops > 0 or self.bytes > 0):
            self._charge_budget.charge_unreserved(operations=self.ops, bytes_amount=self.bytes)
            self._charge_budget = None


@dataclass(frozen=True, slots=True)
class _PlannedPageWrite:
    page_index: int
    items: tuple[dict[str, Any], ...]
    envelope_bytes: int


@dataclass(frozen=True, slots=True)
class _CowPlan:
    """Pure in-memory plan for an outbox CoW update (zero durable writes performed)."""

    writes: tuple[tuple[int, _PlannedPageWrite], ...]  # (slot_pos_in_new_refs, write_spec)
    reused_refs: tuple[ObligationOutboxPageRef | None, ...]  # None placeholders filled by writes
    active_slot_count: int
    next_slot_position: int
    requires_index: bool
    index_page_count_bound: int


@dataclass(slots=True)
class _OutboxPageStream:
    """Streams outbox data page refs inline or one index page at a time with full resume state."""

    store: ObligationStore
    outbox: ObligationOutboxSnapshot
    budget: kernel.WorkBudget | None
    indexed: bool
    page_pos: int
    index_ref: str | None
    index_digest: Digest | None
    entry_offset: int
    pages_seen: int
    slots_seen: int
    finished: bool = False
    ignore_items_limit: bool = False

    def __iter__(self) -> Iterator[ObligationOutboxPageRef]:
        if not self.indexed:
            refs = self.outbox.pages
            _validate_page_refs(
                refs,
                expected_page_count=self.outbox.page_count,
                expected_active_slots=self.outbox.active_slot_count,
                record_type="obligation_outbox",
            )
            if self.page_pos > len(refs):
                raise kernel.ValidationError(
                    "invalid_cursor_position",
                    f"Cursor next_page_pos {self.page_pos} exceeds page count {len(refs)}.",
                )
            while self.page_pos < len(refs):
                ref = refs[self.page_pos]
                yield ref
                self.page_pos += 1
                self.pages_seen += 1
                self.slots_seen += ref.slot_count
            self.finished = True
            return

        if self.page_pos > self.outbox.page_count:
            raise kernel.ValidationError(
                "invalid_cursor_position",
                f"Cursor next_page_pos {self.page_pos} exceeds page count {self.outbox.page_count}.",
            )
        while self.index_ref is not None:
            assert self.index_digest is not None
            refs, prev_info = self.store._read_index_page_unlocked(
                self.index_ref,
                expected_digest=self.index_digest.value,
                ensure_durable=False,
                budget=self.budget,
                ignore_items_limit=self.ignore_items_limit,
            )
            if self.entry_offset > len(refs):
                raise kernel.ValidationError(
                    "invalid_cursor_position",
                    f"Cursor index_entry_offset {self.entry_offset} exceeds index page length {len(refs)}.",
                )
            while self.entry_offset < len(refs):
                ref = refs[self.entry_offset]
                yield ref
                self.entry_offset += 1
                self.page_pos += 1
                self.pages_seen += 1
                self.slots_seen += ref.slot_count
            if prev_info is None:
                self.index_ref = None
                self.index_digest = None
                self.entry_offset = 0
                break
            self.index_ref = prev_info[0]
            self.index_digest = Digest(prev_info[1])
            self.entry_offset = 0

        if self.pages_seen != self.outbox.page_count:
            _fail(
                "corrupt_obligation_outbox_index",
                f"Index page count mismatch: loaded {self.pages_seen} != {self.outbox.page_count}.",
            )
        if self.slots_seen != self.outbox.active_slot_count:
            _fail(
                "corrupt_obligation_outbox_index",
                f"Index slot count mismatch: summed {self.slots_seen} != {self.outbox.active_slot_count}.",
            )
        self.finished = True

    @classmethod
    def open(
        cls,
        store: ObligationStore,
        outbox: ObligationOutboxSnapshot,
        budget: kernel.WorkBudget | None,
        *,
        page_pos: int = 0,
        cursor: OutboxScanCursor | None = None,
        ignore_items_limit: bool = False,
    ) -> _OutboxPageStream:
        if outbox.pages_index_ref is None:
            return cls(
                store,
                outbox,
                budget,
                False,
                page_pos,
                None,
                None,
                0,
                page_pos,
                0,
                ignore_items_limit=ignore_items_limit,
            )
        if cursor is not None:
            return cls(
                store,
                outbox,
                budget,
                True,
                cursor.next_page_pos,
                cursor.index_page_ref,
                cursor.index_page_digest,
                cursor.index_entry_offset,
                cursor.index_pages_seen,
                cursor.index_slots_seen,
                ignore_items_limit=ignore_items_limit,
            )
        return cls(
            store,
            outbox,
            budget,
            True,
            0,
            outbox.pages_index_ref.ref,
            outbox.pages_index_ref.digest,
            0,
            0,
            0,
            ignore_items_limit=ignore_items_limit,
        )


class ObligationStore:
    """Single-lock (``OBLIGATIONS = 70``) Format-7 obligation and paginated outbox store."""

    def __init__(
        self,
        layout: ProjectLayout | Path,
        *,
        storage: DurableStore | None = None,
        locks: ProjectLockManager | None = None,
        staging: StagingArea | None = None,
    ) -> None:
        self._layout = layout if type(layout) is ProjectLayout else ProjectLayout(layout)
        self._storage = storage if storage is not None else DurableStore()
        self._locks = locks if locks is not None else ProjectLockManager(self._layout)
        self._staging = staging if staging is not None else StagingArea(self._layout.tmp_dir, "project", "obligations")
        self._hint_snapshot: tuple[int, str] | None = None
        self._slot_page_hint: dict[str, int] = {}
        self._slot_stream_page_hint: dict[str, int] = {}
        self._stream_to_commit_pos: tuple[int, ...] | None = None
        self._page_refs_cache: tuple[tuple[int, str], tuple[ObligationOutboxPageRef, ...]] | None = None

    def _sync_hint_snapshot(self, outbox: ObligationOutboxSnapshot) -> None:
        key = (outbox.rev.value, outbox.cell_incarnation.value)
        if self._hint_snapshot != key:
            self._hint_snapshot = key
            self._slot_page_hint.clear()
            self._slot_stream_page_hint.clear()
            self._stream_to_commit_pos = None
            self._page_refs_cache = None

    def _record_page_hints(
        self,
        outbox: ObligationOutboxSnapshot,
        page_pos: int,
        page: ObligationOutboxPage,
        *,
        stream_order: bool = False,
    ) -> None:
        self._sync_hint_snapshot(outbox)
        target = (
            self._slot_stream_page_hint
            if (stream_order and outbox.pages_index_ref is not None)
            else self._slot_page_hint
        )
        if len(target) > MAX_ACTIVE_OBLIGATIONS * 2:
            target.clear()
        for slot in page.items:
            target[slot.obligation_id.value] = page_pos

    @property
    def _pending_sync_path(self) -> Path:
        return self._layout.obligation_outbox_dir / OBLIGATION_PENDING_SYNC_FILENAME

    def _cell(self, cell_dir: Path, max_bytes: int) -> VersionedCasCell:
        return VersionedCasCell(cell_dir, self._staging, max_bytes=max_bytes, lock_key=self._locks.obligations_key())

    @contextmanager
    def _with_read_locks(self) -> Iterator[bool]:
        held = {key.canonical_path for key, _ in self._locks.held_locks() if key.domain == "shared"}
        with ExitStack() as stack:
            for key, label in ((self._locks.schema_key(), "schema"), (self._locks.obligations_key(), "obligations")):
                if key.canonical_path in held:
                    continue
                acq = stack.enter_context(self._locks.shared(key, create=False))
                if acq.is_missing:
                    yield False
                    return
                if not acq.acquired:
                    _fail(f"{label}_lock_unavailable", f"Cannot acquire {label} lock: {acq.reason}")
            yield True

    @contextmanager
    def _with_write_locks(self, mutation_fence: MutationFence | None) -> Iterator[None]:
        held = {key.canonical_path: mode for key, mode in self._locks.held_locks() if key.domain == "shared"}
        specs: list[LockSpec] = []
        schema_key = self._locks.schema_key()
        if schema_key.canonical_path not in held:
            specs.append(LockSpec(schema_key, "shared", create=False))
        obl_key = self._locks.obligations_key()
        if held.get(obl_key.canonical_path) != "exclusive":
            specs.append(LockSpec(obl_key, "exclusive"))
        with storage.fenced_mutations(mutation_fence):
            storage.check_mutation_fence(self._layout.obligations_dir)
            if not specs:
                yield
                return
            with self._locks.acquire_specs(specs) as acquisitions:
                if not acquisitions or any(not acq.acquired for acq in acquisitions):
                    _fail("obligations_lock_unavailable", "Failed to acquire obligations locks.")
                yield

    def _read_pending_sync_unlocked(
        self,
        *,
        budget: kernel.WorkBudget | None = None,
        ignore_items_limit: bool = False,
    ) -> _PendingSyncIntent | None:
        with _budget_op(
            budget,
            max_operations=1,
            max_bytes=OBLIGATION_PENDING_SYNC_MAX_BYTES,
            ignore_items_limit=ignore_items_limit,
        ) as acct:
            try:
                raw = self._storage.read_json_limited(
                    self._pending_sync_path,
                    max_bytes=OBLIGATION_PENDING_SYNC_MAX_BYTES,
                    record_type="obligation_pending_sync",
                )
            except FileNotFoundError:
                acct.record(ops=1, bytes_amount=0)
                return None
            except (storage.IoBoundaryViolationError, storage.ReadOnlyViolationError):
                raise
            except (storage.StorageError, OSError) as exc:
                acct.record(ops=1, bytes_amount=0)
                _fail("corrupt_obligation_pending_sync", str(exc), cause=exc)
            acct.record(ops=1, bytes_amount=storage.encoded_json_size(raw))
        return _PendingSyncIntent.from_dict(raw)

    def _write_pending_sync_unlocked(
        self,
        intent: _PendingSyncIntent,
        *,
        tx_acct: _TxAccount | None = None,
    ) -> os.stat_result | None:
        payload = intent.to_dict()
        actual_bytes = storage.encoded_json_size(payload)
        self._storage.ensure_directory(self._layout.obligation_outbox_dir, mode=0o755)
        st = self._storage.atomic_replace_json(
            self._pending_sync_path,
            payload,
            max_bytes=OBLIGATION_PENDING_SYNC_MAX_BYTES,
        )
        self._storage.fsync_directory(self._layout.obligation_outbox_dir)
        if tx_acct is not None:
            tx_acct.add(ops=1, bytes_amount=actual_bytes)
        return st

    def _unlink_pending_sync_unlocked(
        self,
        stat_hint: os.stat_result | None = None,
        *,
        tx_acct: _TxAccount | None = None,
    ) -> None:
        path = self._pending_sync_path
        if stat_hint is not None:
            self._storage.unlink_if_same_inode(path, stat_hint.st_dev, stat_hint.st_ino, sync_parent=True)
            if tx_acct is not None:
                tx_acct.add(ops=1, bytes_amount=0)
            return
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            return
        self._storage.unlink_if_same_inode(path, st.st_dev, st.st_ino, sync_parent=True)
        if tx_acct is not None:
            tx_acct.add(ops=1, bytes_amount=0)

    def _read_item_unlocked(
        self,
        obligation_id: OperationId,
        *,
        ensure_durable: bool,
        budget: kernel.WorkBudget | None = None,
        ignore_items_limit: bool = False,
    ) -> ObligationRecord | None:
        cell = self._cell(self._layout.obligation_item_dir(obligation_id), OBLIGATION_ITEM_MAX_BYTES)
        with _budget_op(
            budget,
            max_operations=1,
            max_bytes=OBLIGATION_ITEM_MAX_BYTES,
            ignore_items_limit=ignore_items_limit,
        ) as acct:
            read_res = cell.read_latest(ensure_durable=ensure_durable)
            actual_bytes = (
                storage.encoded_json_size(read_res.snapshot.payload)
                if isinstance(read_res, storage.CellReadPresent)
                else 0
            )
            acct.record(ops=1, bytes_amount=actual_bytes)
        if isinstance(read_res, storage.CellReadEmpty):
            return None
        if isinstance(read_res, storage.CellReadIndeterminate):
            _fail("obligation_item_indeterminate", read_res.reason)
        return ObligationRecord.from_cell_snapshot(read_res.snapshot)

    def _read_outbox_unlocked(
        self,
        *,
        ensure_durable: bool,
        budget: kernel.WorkBudget | None = None,
        ignore_items_limit: bool = False,
    ) -> ObligationOutboxSnapshot:
        cell = self._cell(self._layout.obligation_outbox_dir, OBLIGATION_OUTBOX_MAX_BYTES)
        with _budget_op(
            budget,
            max_operations=1,
            max_bytes=OBLIGATION_OUTBOX_MAX_BYTES,
            ignore_items_limit=ignore_items_limit,
        ) as acct:
            read_res = cell.read_latest(ensure_durable=ensure_durable)
            actual_bytes = (
                storage.encoded_json_size(read_res.snapshot.payload)
                if isinstance(read_res, storage.CellReadPresent)
                else 0
            )
            acct.record(ops=1, bytes_amount=actual_bytes)
        if isinstance(read_res, storage.CellReadEmpty):
            return _empty_outbox()
        if isinstance(read_res, storage.CellReadIndeterminate):
            _fail("obligation_outbox_indeterminate", read_res.reason)
        return ObligationOutboxSnapshot.from_cell_snapshot(read_res.snapshot)

    def _read_page_unlocked(
        self,
        page_ref: str,
        *,
        expected_digest: Digest | None,
        ensure_durable: bool,
        budget: kernel.WorkBudget | None = None,
        ignore_items_limit: bool = False,
    ) -> ObligationOutboxPage:
        safe_ref = _validate_page_ref(page_ref)
        with _budget_op(
            budget,
            max_operations=1,
            max_bytes=OBLIGATION_OUTBOX_PAGE_MAX_BYTES,
            ignore_items_limit=ignore_items_limit,
        ) as acct:
            try:
                raw = storage.read_immutable_page(
                    self._layout.obligation_outbox_dir / safe_ref,
                    max_bytes=OBLIGATION_OUTBOX_PAGE_MAX_BYTES,
                    expected_sha256=None if expected_digest is None else expected_digest.value,
                    ensure_durable=ensure_durable,
                )
            except (storage.IoBoundaryViolationError, storage.ReadOnlyViolationError):
                raise
            except (storage.StorageError, OSError) as exc:
                acct.record(ops=1, bytes_amount=0)
                _fail("corrupt_obligation_outbox_page", str(exc), cause=exc)
            acct.record(ops=1, bytes_amount=storage.encoded_json_size(raw))
        header = _require_keys(raw, _PAGE_ENVELOPE_KEYS, "obligation_outbox_page")
        if type(header["items"]) is not list:
            _fail("corrupt_obligation_outbox_page", "items must be a list.")
        try:
            items = tuple(ObligationOutboxSlot.from_dict(item) for item in header["items"])
            return ObligationOutboxPage(header["page_index"], items, header["schema_version"])
        except (kernel.ValidationError, ValueError, TypeError) as exc:
            _fail("corrupt_obligation_outbox_page", str(exc), cause=exc)

    def _read_index_page_unlocked(
        self,
        page_ref: str,
        *,
        expected_digest: str,
        ensure_durable: bool,
        budget: kernel.WorkBudget | None = None,
        ignore_items_limit: bool = False,
    ) -> tuple[tuple[ObligationOutboxPageRef, ...], tuple[str, str] | None]:
        """Read one immutable index page and return ``(refs, prev_ref_and_digest_or_none)``."""
        with _budget_op(
            budget,
            max_operations=1,
            max_bytes=OBLIGATION_OUTBOX_PAGE_MAX_BYTES,
            ignore_items_limit=ignore_items_limit,
        ) as acct:
            try:
                raw = storage.read_immutable_page(
                    self._layout.obligation_outbox_dir / _validate_page_ref(page_ref),
                    max_bytes=OBLIGATION_OUTBOX_PAGE_MAX_BYTES,
                    expected_sha256=expected_digest,
                    ensure_durable=ensure_durable,
                )
            except (storage.IoBoundaryViolationError, storage.ReadOnlyViolationError):
                raise
            except (storage.StorageError, OSError) as exc:
                acct.record(ops=1, bytes_amount=0)
                _fail("corrupt_obligation_outbox_index", str(exc), cause=exc)
            acct.record(ops=1, bytes_amount=storage.encoded_json_size(raw))
        header = _require_keys(raw, _INDEX_ENVELOPE_KEYS, "obligation_outbox_index")
        if (
            kernel.require_strict_int(header["schema_version"], "schema_version")
            != OBLIGATION_OUTBOX_INDEX_SCHEMA_VERSION
            or type(header["items"]) is not list
        ):
            _fail("corrupt_obligation_outbox_index", f"Invalid outbox index header: {page_ref}.")
        refs = tuple(ObligationOutboxPageRef.from_dict(item) for item in header["items"])
        prev_raw = header["prev_index_page"]
        if prev_raw is None:
            return refs, None
        prev_meta = _require_keys(prev_raw, _PREV_INDEX_KEYS, "obligation_outbox_index.prev")
        try:
            return refs, (_validate_page_ref(prev_meta["ref"]), Digest(prev_meta["digest"]).value)
        except kernel.ValidationError as exc:
            _fail("corrupt_obligation_outbox_index", str(exc), cause=exc)

    def _read_outbox_page_refs_unlocked(
        self,
        outbox: ObligationOutboxSnapshot,
        *,
        ensure_durable: bool,
        budget: kernel.WorkBudget | None = None,
        ignore_items_limit: bool = False,
    ) -> tuple[ObligationOutboxPageRef, ...]:
        if outbox.pages_index_ref is None:
            _validate_page_refs(
                outbox.pages,
                expected_page_count=outbox.page_count,
                expected_active_slots=outbox.active_slot_count,
                record_type="obligation_outbox",
            )
            return outbox.pages
        snap_key = (outbox.rev.value, outbox.cell_incarnation.value)
        if not ensure_durable and self._page_refs_cache is not None and self._page_refs_cache[0] == snap_key:
            return self._page_refs_cache[1]
        chunks: list[tuple[ObligationOutboxPageRef, ...]] = []
        seen_refs: set[str] = set()
        page_ref: str | None = outbox.pages_index_ref.ref
        expected_digest: str = outbox.pages_index_ref.digest.value
        while page_ref is not None:
            if page_ref in seen_refs:
                _fail("corrupt_obligation_outbox_index", f"Cycle detected in outbox index: {page_ref}.")
            seen_refs.add(page_ref)
            refs, prev_info = self._read_index_page_unlocked(
                page_ref,
                expected_digest=expected_digest,
                ensure_durable=ensure_durable,
                budget=budget,
                ignore_items_limit=ignore_items_limit,
            )
            chunks.append(refs)
            if prev_info is None:
                page_ref = None
                expected_digest = ""
            else:
                page_ref, expected_digest = prev_info
        chunk_lens = [len(chunk) for chunk in chunks]
        chunks.reverse()
        ordered = tuple(ref for chunk in chunks for ref in chunk)
        _validate_page_refs(
            ordered,
            expected_page_count=outbox.pages_index_ref.page_count,
            expected_active_slots=outbox.active_slot_count,
            record_type="obligation_outbox_index",
        )
        # Build stream-order (newest chunk first) -> commit-order (oldest chunk first) index mapping.
        total_len = len(ordered)
        stream_to_commit: list[int] = []
        end_offset = total_len
        for clen in chunk_lens:
            start_offset = end_offset - clen
            stream_to_commit.extend(range(start_offset, end_offset))
            end_offset = start_offset
        self._sync_hint_snapshot(outbox)
        self._stream_to_commit_pos = tuple(stream_to_commit)
        self._page_refs_cache = (snap_key, ordered)
        return ordered

    def _read_all_slots_unlocked(
        self, outbox: ObligationOutboxSnapshot, *, ensure_durable: bool
    ) -> tuple[ObligationOutboxSlot, ...]:
        slots: list[ObligationOutboxSlot] = []
        for ref in self._read_outbox_page_refs_unlocked(outbox, ensure_durable=ensure_durable):
            page = self._read_page_unlocked(ref.ref, expected_digest=ref.digest, ensure_durable=ensure_durable)
            if page.page_index != ref.page_index or len(page.items) != ref.slot_count:
                _fail("corrupt_obligation_outbox_page", f"Outbox page metadata mismatch: {ref.ref}.")
            slots.extend(page.items)
        if len(slots) != outbox.active_slot_count:
            _fail("corrupt_obligation_outbox", f"Loaded {len(slots)} slots != {outbox.active_slot_count}.")
        return tuple(slots)

    def _effective_slots_readonly(self, outbox: ObligationOutboxSnapshot) -> list[ObligationOutboxSlot]:
        """Overlay any durable ``pending-sync.json`` item read-only without writing."""
        slots = list(self._read_all_slots_unlocked(outbox, ensure_durable=False)) if outbox.active_slot_count else []
        pending = self._read_pending_sync_unlocked()
        if pending is None:
            return slots
        item = self._read_item_unlocked(pending.obligation_id, ensure_durable=False)
        if item is None:
            return slots
        existing = next((slot for slot in slots if slot.obligation_id == item.obligation_id), None)
        remaining = [slot for slot in slots if slot.obligation_id != item.obligation_id]
        if item.state in TERMINAL_OBLIGATION_STATES:
            return remaining
        pos = existing.slot_position if existing is not None else outbox.next_slot_position
        remaining.append(_make_slot(item, pos))
        return remaining

    def _write_single_page_items(
        self,
        page_index: int,
        items: Sequence[Mapping[str, Any]],
        tx_id: TxId,
        *,
        tx_acct: _TxAccount | None = None,
    ) -> ObligationOutboxPageRef:
        page_budget = storage.PageBudget(
            max_items=OBLIGATION_OUTBOX_PAGE_MAX_ITEMS, max_bytes=OBLIGATION_OUTBOX_PAGE_MAX_BYTES
        )
        pages_dir = self._layout.obligation_outbox_pages_dir
        staging_dir = self._staging.generation_dir()
        self._storage.ensure_directory(pages_dir, mode=0o755)
        self._storage.ensure_directory(staging_dir, mode=0o755)
        tx_hash = hashlib.sha256(tx_id.value.encode("utf-8")).hexdigest()[:16]
        filename = f"p{page_index:06d}.{tx_hash}.{secrets.token_hex(4)}.json"
        envelope = {
            "schema_version": OBLIGATION_OUTBOX_PAGE_SCHEMA_VERSION,
            "page_index": page_index,
            "items": list(items),
        }
        receipt = storage.write_immutable_page(
            pages_dir / filename, envelope, budget=page_budget, staging_dir=staging_dir
        )
        if tx_acct is not None:
            tx_acct.add(ops=1, bytes_amount=receipt.byte_size)
        min_due = _format_utc(min(kernel.parse_utc_strict(item["due_at"]) for item in items))
        return ObligationOutboxPageRef(
            page_index, f"pages/{filename}", receipt.item_count, min_due, Digest(receipt.sha256)
        )

    def _write_outbox_pages(
        self,
        slots: Sequence[ObligationOutboxSlot],
        tx_id: TxId,
        *,
        tx_acct: _TxAccount | None = None,
    ) -> tuple[ObligationOutboxPageRef, ...]:
        if not slots:
            return ()
        page_budget = storage.PageBudget(
            max_items=OBLIGATION_OUTBOX_PAGE_MAX_ITEMS, max_bytes=OBLIGATION_OUTBOX_PAGE_MAX_BYTES
        )
        rows = [slot.to_dict() for slot in sorted(slots, key=lambda item: item.slot_position)]
        slices = storage.pack_pages(rows, budget=page_budget, header_overhead_bytes=_PAGE_HEADER_OVERHEAD_BYTES)
        return tuple(
            self._write_single_page_items(page_slice.page_index, page_slice.items, tx_id, tx_acct=tx_acct)
            for page_slice in slices
        )

    def _publish_cell(
        self,
        cell: VersionedCasCell,
        expected_rev: int,
        payload: Mapping[str, Any],
        tx_id: TxId,
        inc: str | None,
        *,
        tx_acct: _TxAccount | None = None,
    ) -> storage.CellSnapshot | Lost | Unknown:
        target_rev = expected_rev + 1
        outcome = cell.cas_publish(
            expected_rev,
            payload,
            tx_id=tx_id.value,
            commit_nonce=secrets.token_hex(16),
            causal_chain_verifier=lambda head_rev, _tx, nonce: cell.verify_hash_chain_membership(
                head_rev, target_rev, nonce
            ),
            expected_incarnation=inc,
        )
        if tx_acct is not None:
            tx_acct.add(ops=1, bytes_amount=storage.encoded_json_size(payload))
        if isinstance(outcome, (Lost, Unknown)):
            return outcome
        read_back = cell.read_version(outcome.proof.rev, ensure_durable=False)
        if tx_acct is not None:
            rb_bytes = (
                storage.encoded_json_size(read_back.snapshot.payload)
                if isinstance(read_back, storage.CellReadPresent)
                else 0
            )
            tx_acct.add(ops=1, bytes_amount=rb_bytes)
        if isinstance(read_back, storage.CellReadPresent):
            return read_back.snapshot
        return Unknown(f"post_commit_read_failed:{read_back}", stage="verify_unknown")

    def _write_outbox_index_pages(
        self,
        page_refs: Sequence[ObligationOutboxPageRef],
        tx_id: TxId,
        *,
        tx_acct: _TxAccount | None = None,
    ) -> ObligationOutboxIndexRef:
        page_budget = storage.PageBudget(
            max_items=OBLIGATION_OUTBOX_PAGE_MAX_ITEMS, max_bytes=OBLIGATION_OUTBOX_PAGE_MAX_BYTES
        )
        slices = storage.pack_pages(
            [ref.to_dict() for ref in page_refs],
            budget=page_budget,
            header_overhead_bytes=_INDEX_HEADER_OVERHEAD_BYTES,
        )
        pages_dir = self._layout.obligation_outbox_pages_dir
        staging_dir = self._staging.generation_dir()
        self._storage.ensure_directory(pages_dir, mode=0o755)
        self._storage.ensure_directory(staging_dir, mode=0o755)
        tx_hash = hashlib.sha256(tx_id.value.encode("utf-8")).hexdigest()[:16]
        prev_meta: dict[str, str] | None = None
        for page_slice in slices:
            filename = f"index.{page_slice.page_index:06d}.{tx_hash}.{secrets.token_hex(4)}.json"
            envelope = {
                "schema_version": OBLIGATION_OUTBOX_INDEX_SCHEMA_VERSION,
                "prev_index_page": prev_meta,
                "items": list(page_slice.items),
            }
            receipt = storage.write_immutable_page(
                pages_dir / filename, envelope, budget=page_budget, staging_dir=staging_dir
            )
            if tx_acct is not None:
                tx_acct.add(ops=1, bytes_amount=receipt.byte_size)
            prev_meta = {"ref": f"pages/{filename}", "digest": receipt.sha256}
        assert prev_meta is not None
        return ObligationOutboxIndexRef(prev_meta["ref"], Digest(prev_meta["digest"]), len(page_refs))

    def _publish_outbox_refs(
        self,
        current: ObligationOutboxSnapshot,
        page_refs: tuple[ObligationOutboxPageRef, ...],
        active_slot_count: int,
        tx_id: TxId,
        *,
        next_slot_position: int,
        tx_acct: _TxAccount | None = None,
    ) -> ObligationOutboxSnapshot | Lost | Unknown:
        is_new = current.rev.value == 0
        queue_epoch = Incarnation(secrets.token_hex(16)) if is_new else current.queue_epoch
        cell_inc = queue_epoch if is_new else current.cell_incarnation
        sel_rev = Revision(1) if is_new else current.selection_revision.next()
        candidate = ObligationOutboxSnapshot(
            current.rev.next(),
            cell_inc,
            queue_epoch,
            sel_rev,
            active_slot_count,
            next_slot_position,
            len(page_refs),
            page_refs,
        )
        if page_refs and (
            len(page_refs) > OBLIGATION_OUTBOX_INLINE_MAX_PAGES
            or storage.encoded_json_size(candidate.to_payload()) > OBLIGATION_OUTBOX_HEAD_MAX_BYTES
        ):
            index_ref = self._write_outbox_index_pages(page_refs, tx_id, tx_acct=tx_acct)
            candidate = ObligationOutboxSnapshot(
                current.rev.next(),
                cell_inc,
                queue_epoch,
                sel_rev,
                active_slot_count,
                next_slot_position,
                len(page_refs),
                (),
                index_ref,
            )
        cell = self._cell(self._layout.obligation_outbox_dir, OBLIGATION_OUTBOX_MAX_BYTES)
        published = self._publish_cell(
            cell,
            current.rev.value,
            candidate.to_payload(),
            tx_id,
            None if is_new else current.cell_incarnation.value,
            tx_acct=tx_acct,
        )
        if isinstance(published, (Lost, Unknown)):
            return published
        return replace(candidate, rev=Revision(published.rev), cell_incarnation=Incarnation(published.cell_incarnation))

    def _publish_outbox(
        self,
        current: ObligationOutboxSnapshot,
        slots: Sequence[ObligationOutboxSlot],
        tx_id: TxId,
        *,
        next_slot_position: int,
        tx_acct: _TxAccount | None = None,
        page_refs: tuple[ObligationOutboxPageRef, ...] | None = None,
        active_slot_count: int | None = None,
    ) -> ObligationOutboxSnapshot | Lost | Unknown:
        resolved_refs = self._write_outbox_pages(slots, tx_id, tx_acct=tx_acct) if page_refs is None else page_refs
        resolved_count = len(slots) if active_slot_count is None else active_slot_count
        return self._publish_outbox_refs(
            current,
            resolved_refs,
            resolved_count,
            tx_id,
            next_slot_position=next_slot_position,
            tx_acct=tx_acct,
        )

    def _materialize_cow_plan(
        self,
        plan: _CowPlan,
        tx_id: TxId,
        *,
        tx_acct: _TxAccount | None = None,
    ) -> tuple[ObligationOutboxPageRef, ...]:
        refs = list(plan.reused_refs)
        for pos, write_spec in plan.writes:
            refs[pos] = self._write_single_page_items(write_spec.page_index, write_spec.items, tx_id, tx_acct=tx_acct)
        return tuple(ref for ref in refs if ref is not None)

    def _plan_cow_page_refs(
        self,
        outbox: ObligationOutboxSnapshot,
        old_refs: tuple[ObligationOutboxPageRef, ...],
        candidate: ObligationRecord,
        *,
        is_terminal: bool,
        next_slot_position: int,
        budget: kernel.WorkBudget | None = None,
        ignore_items_limit: bool = False,
    ) -> _CowPlan:
        """Compute a pure in-memory CoW page update plan with zero durable writes.

        Checks the cached ``_slot_page_hint`` first so single-slot updates/retirements
        read only the affected page when known instead of scanning preceding pages.
        """
        self._sync_hint_snapshot(outbox)
        page_budget = storage.PageBudget(
            max_items=OBLIGATION_OUTBOX_PAGE_MAX_ITEMS, max_bytes=OBLIGATION_OUTBOX_PAGE_MAX_BYTES
        )
        total_slots = sum(ref.slot_count for ref in old_refs)
        hit_idx: int | None = None
        hit_page: ObligationOutboxPage | None = None
        last_page: ObligationOutboxPage | None = None
        read_indices: set[int] = set()

        def _load_at(idx: int) -> ObligationOutboxPage:
            ref = old_refs[idx]
            page = self._read_page_unlocked(
                ref.ref,
                expected_digest=ref.digest,
                ensure_durable=True,
                budget=budget,
                ignore_items_limit=ignore_items_limit,
            )
            if page.page_index != ref.page_index or len(page.items) != ref.slot_count:
                _fail("corrupt_obligation_outbox_page", f"Outbox page metadata mismatch: {ref.ref}.")
            self._record_page_hints(outbox, idx, page)
            read_indices.add(idx)
            return page

        hinted_idx = self._slot_page_hint.get(candidate.obligation_id.value)
        if hinted_idx is None:
            stream_pos = self._slot_stream_page_hint.get(candidate.obligation_id.value)
            if (
                stream_pos is not None
                and self._stream_to_commit_pos is not None
                and 0 <= stream_pos < len(self._stream_to_commit_pos)
            ):
                hinted_idx = self._stream_to_commit_pos[stream_pos]
        if hinted_idx is not None and 0 <= hinted_idx < len(old_refs):
            page = _load_at(hinted_idx)
            if hinted_idx == len(old_refs) - 1:
                last_page = page
            if any(slot.obligation_id == candidate.obligation_id for slot in page.items):
                hit_idx = hinted_idx
                hit_page = page

        if hit_idx is None:
            for idx in range(len(old_refs)):
                if idx in read_indices:
                    continue
                page = _load_at(idx)
                if idx == len(old_refs) - 1:
                    last_page = page
                if any(slot.obligation_id == candidate.obligation_id for slot in page.items):
                    hit_idx = idx
                    hit_page = page
                    break

        def _make_write(page_index: int, items: Sequence[dict[str, Any]]) -> _PlannedPageWrite:
            env = {
                "schema_version": OBLIGATION_OUTBOX_PAGE_SCHEMA_VERSION,
                "page_index": page_index,
                "items": list(items),
            }
            return _PlannedPageWrite(page_index, tuple(items), storage.encoded_json_size(env))

        def _index_bound(page_count: int) -> tuple[bool, int]:
            # Conservative bound: inline when <= OBLIGATION_OUTBOX_INLINE_MAX_PAGES and head fits;
            # otherwise index packs refs at ~16+ refs per 16 KiB index page (worst case 1 per 16 refs + 1).
            needs_idx = page_count > OBLIGATION_OUTBOX_INLINE_MAX_PAGES or (
                page_count > 0 and page_count * 256 > OBLIGATION_OUTBOX_HEAD_MAX_BYTES
            )
            return needs_idx, (0 if not needs_idx else max(1, (page_count + 15) // 16))

        refs_list: list[ObligationOutboxPageRef | None] = list(old_refs)
        if hit_idx is not None and hit_page is not None:
            if is_terminal:
                remaining = [slot.to_dict() for slot in hit_page.items if slot.obligation_id != candidate.obligation_id]
                new_active = total_slots - 1
                if not remaining:
                    refs_list.pop(hit_idx)
                    needs_idx, idx_bound = _index_bound(len(refs_list))
                    return _CowPlan((), tuple(refs_list), new_active, next_slot_position, needs_idx, idx_bound)
                write_spec = _make_write(hit_page.page_index, remaining)
                refs_list[hit_idx] = None
                needs_idx, idx_bound = _index_bound(len(refs_list))
                return _CowPlan(
                    ((hit_idx, write_spec),), tuple(refs_list), new_active, next_slot_position, needs_idx, idx_bound
                )
            updated_rows = [
                _make_slot(candidate, slot.slot_position).to_dict()
                if slot.obligation_id == candidate.obligation_id
                else slot.to_dict()
                for slot in hit_page.items
            ]
            single_write = _make_write(hit_page.page_index, updated_rows)
            if single_write.envelope_bytes <= OBLIGATION_OUTBOX_PAGE_MAX_BYTES:
                refs_list[hit_idx] = None
                needs_idx, idx_bound = _index_bound(len(refs_list))
                return _CowPlan(
                    ((hit_idx, single_write),), tuple(refs_list), total_slots, next_slot_position, needs_idx, idx_bound
                )
            slices = storage.pack_pages(
                updated_rows, budget=page_budget, header_overhead_bytes=_PAGE_HEADER_OVERHEAD_BYTES
            )
            next_idx = max(ref.page_index for ref in old_refs) + 1
            placeholders: list[ObligationOutboxPageRef | None] = [None] * len(slices)
            refs_list[hit_idx : hit_idx + 1] = placeholders
            planned_writes: list[tuple[int, _PlannedPageWrite]] = []
            for s_pos, page_slice in enumerate(slices):
                p_idx = hit_page.page_index if s_pos == 0 else next_idx
                if s_pos > 0:
                    next_idx += 1
                planned_writes.append((hit_idx + s_pos, _make_write(p_idx, page_slice.items)))
            needs_idx, idx_bound = _index_bound(len(refs_list))
            return _CowPlan(
                tuple(planned_writes), tuple(refs_list), total_slots, next_slot_position, needs_idx, idx_bound
            )

        if is_terminal:
            needs_idx, idx_bound = _index_bound(len(refs_list))
            return _CowPlan((), tuple(refs_list), total_slots, next_slot_position, needs_idx, idx_bound)
        new_slot_row = _make_slot(candidate, next_slot_position).to_dict()
        new_pos = next_slot_position + 1
        new_active = total_slots + 1
        if old_refs and last_page is not None and len(last_page.items) < OBLIGATION_OUTBOX_PAGE_MAX_ITEMS:
            candidate_rows = [slot.to_dict() for slot in last_page.items] + [new_slot_row]
            append_write = _make_write(last_page.page_index, candidate_rows)
            if append_write.envelope_bytes <= OBLIGATION_OUTBOX_PAGE_MAX_BYTES:
                refs_list[-1] = None
                needs_idx, idx_bound = _index_bound(len(refs_list))
                return _CowPlan(
                    ((len(refs_list) - 1, append_write),), tuple(refs_list), new_active, new_pos, needs_idx, idx_bound
                )
        new_page_index = 0 if not old_refs else (max(ref.page_index for ref in old_refs) + 1)
        refs_list.append(None)
        needs_idx, idx_bound = _index_bound(len(refs_list))
        return _CowPlan(
            ((len(refs_list) - 1, _make_write(new_page_index, [new_slot_row])),),
            tuple(refs_list),
            new_active,
            new_pos,
            needs_idx,
            idx_bound,
        )

    def _estimate_tx_cost(
        self,
        *,
        candidate: ObligationRecord,
        tx_id: TxId,
        operation: PendingSyncOperation,
        is_terminal: bool,
        cow_plan: _CowPlan | None = None,
        slots: Sequence[ObligationOutboxSlot] | None = None,
    ) -> tuple[int, int]:
        """Return exact conservative (max_operations, max_bytes) for an entire atomic pair."""
        intent = _PendingSyncIntent(
            OBLIGATION_SCHEMA_FORMAT,
            candidate.obligation_id,
            tx_id,
            operation,
            candidate.rev.value,
            candidate.state,
            candidate.updated_at,
        )
        pending_bytes = storage.encoded_json_size(intent.to_dict())
        item_bytes = storage.encoded_json_size(candidate.to_payload())
        # pending-sync write + item cas + item read-back + outbox cas + outbox read-back + pending-sync unlink
        ops = 6
        bts = pending_bytes + 2 * item_bytes + 2 * OBLIGATION_OUTBOX_MAX_BYTES
        if is_terminal:
            ops += 2  # archive create + potential AlreadyExistsError read-back
            bts += 2 * OBLIGATION_RETIRED_MAX_BYTES
        if cow_plan is not None:
            ops += len(cow_plan.writes) + cow_plan.index_page_count_bound
            bts += sum(w.envelope_bytes for _, w in cow_plan.writes)
            bts += cow_plan.index_page_count_bound * OBLIGATION_OUTBOX_PAGE_MAX_BYTES
        elif slots is not None and slots:
            page_bound = (len(slots) + OBLIGATION_OUTBOX_PAGE_MAX_ITEMS - 1) // OBLIGATION_OUTBOX_PAGE_MAX_ITEMS
            idx_bound = 0 if page_bound <= OBLIGATION_OUTBOX_INLINE_MAX_PAGES else max(1, (page_bound + 15) // 16)
            ops += page_bound + idx_bound
            bts += (page_bound + idx_bound) * OBLIGATION_OUTBOX_PAGE_MAX_BYTES
        return ops, bts

    def _write_retirement_archive(
        self,
        record: ObligationRecord,
        tx_id: TxId,
        *,
        tx_acct: _TxAccount | None = None,
    ) -> str:
        retired_name = f"{record.obligation_id.value}.{record.generation.value}.json"
        retired_path = self._layout.obligation_retired_dir / retired_name
        archive_payload = record.to_retired_archive(tx_id=tx_id)
        self._storage.ensure_directory(self._layout.obligation_retired_dir, mode=0o755)
        self._storage.ensure_directory(self._staging.generation_dir(), mode=0o755)
        try:
            self._storage.create_if_absent_json(
                retired_path,
                archive_payload,
                max_bytes=OBLIGATION_RETIRED_MAX_BYTES,
                staging_dir=self._staging.generation_dir(),
            )
        except storage.AlreadyExistsError:
            raw_existing = self._storage.read_json_limited(
                retired_path, max_bytes=OBLIGATION_RETIRED_MAX_BYTES, record_type="obligation_retired"
            )
            if tx_acct is not None:
                tx_acct.add(ops=1, bytes_amount=storage.encoded_json_size(raw_existing))
            existing = _require_keys(
                raw_existing,
                _RETIRED_KEYS,
                "obligation_retired",
            )
            if _retired_semantic_digest(existing) != _retired_semantic_digest(archive_payload):
                raise kernel.ConflictError(
                    "retirement_archive_conflict",
                    f"Existing retirement archive disagrees semantically for {retired_name}.",
                    reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
                )
        self._storage.ensure_file_and_parent_durable(retired_path, max_bytes=OBLIGATION_RETIRED_MAX_BYTES)
        if tx_acct is not None:
            tx_acct.add(ops=1, bytes_amount=storage.encoded_json_size(archive_payload))
        return f"retired/{retired_name}"

    def _reconcile_pending_sync_locked(
        self,
        *,
        actor: VerifiedActor,
        budget: kernel.WorkBudget | None = None,
        ignore_items_limit: bool = False,
    ) -> bool:
        pending = (
            self._read_pending_sync_unlocked()
            if budget is None
            else self._read_pending_sync_unlocked(budget=budget, ignore_items_limit=ignore_items_limit)
        )
        if pending is None:
            return False
        item = self._read_item_unlocked(
            pending.obligation_id, ensure_durable=True, budget=budget, ignore_items_limit=ignore_items_limit
        )
        _check_actor_for_item(actor, item=item, operation="reconcile_pending_sync")
        outbox = self._read_outbox_unlocked(ensure_durable=True, budget=budget, ignore_items_limit=ignore_items_limit)
        if item is not None:
            old_refs = (
                self._read_outbox_page_refs_unlocked(
                    outbox, ensure_durable=True, budget=budget, ignore_items_limit=ignore_items_limit
                )
                if outbox.active_slot_count
                else ()
            )
            is_term = item.state in TERMINAL_OBLIGATION_STATES
            plan = self._plan_cow_page_refs(
                outbox,
                old_refs,
                item,
                is_terminal=is_term,
                next_slot_position=outbox.next_slot_position,
                budget=budget,
                ignore_items_limit=ignore_items_limit,
            )
            ops = 3 + len(plan.writes) + plan.index_page_count_bound + (2 if is_term else 0)
            bts = (
                2 * OBLIGATION_OUTBOX_MAX_BYTES
                + sum(w.envelope_bytes for _, w in plan.writes)
                + plan.index_page_count_bound * OBLIGATION_OUTBOX_PAGE_MAX_BYTES
                + (2 * OBLIGATION_RETIRED_MAX_BYTES if is_term else 0)
            )
            tx_res: kernel.BudgetReservation | None = None
            charge_budget: kernel.WorkBudget | None = None
            if budget is not None:
                if ignore_items_limit and _items_only_exhausted(budget):
                    if not _admits_settlement_io(budget, max_operations=ops, max_bytes=bts):
                        raise _BudgetExhaustedError()
                    charge_budget = budget
                else:
                    tx_res = budget.reserve(max_operations=ops, max_bytes=bts)
                    if tx_res is None:
                        raise _BudgetExhaustedError()
            with ExitStack() as stack:
                if tx_res is not None:
                    stack.enter_context(tx_res)
                tx_acct = _TxAccount(tx_res, charge_budget=charge_budget)
                if is_term:
                    self._write_retirement_archive(item, pending.tx_id, tx_acct=tx_acct)
                new_refs = self._materialize_cow_plan(plan, pending.tx_id, tx_acct=tx_acct)
                pub = self._publish_outbox(
                    outbox,
                    (),
                    pending.tx_id,
                    next_slot_position=plan.next_slot_position,
                    tx_acct=tx_acct,
                    page_refs=new_refs,
                    active_slot_count=plan.active_slot_count,
                )
                if isinstance(pub, (Lost, Unknown)):
                    tx_acct.commit()
                    _fail("pending_sync_reconcile_failed", f"Failed to reconcile outbox slot: {pub}")
                self._unlink_pending_sync_unlocked(tx_acct=tx_acct)
                tx_acct.commit()
            return True
        with _budget_op(budget, max_operations=1, max_bytes=0, ignore_items_limit=ignore_items_limit) as acct:
            self._unlink_pending_sync_unlocked()
            acct.record(ops=1, bytes_amount=0)
        return True

    def _execute_atomic_pair(
        self,
        *,
        operation: PendingSyncOperation,
        candidate: ObligationRecord,
        outbox: ObligationOutboxSnapshot,
        tx_id: TxId,
        expected_rev: int,
        expected_incarnation: str | None,
        next_slot_position: int,
        is_terminal: bool,
        slots: Sequence[ObligationOutboxSlot] | None = None,
        cow_plan: _CowPlan | None = None,
        budget: kernel.WorkBudget | None = None,
    ) -> ObligationStepOutcome:
        """Execute one crash-atomic obligation pair under a single upfront WorkBudget reservation."""
        tx_res: kernel.BudgetReservation | None = None
        charge_budget: kernel.WorkBudget | None = None
        if budget is not None:
            max_ops, max_bytes = self._estimate_tx_cost(
                candidate=candidate,
                tx_id=tx_id,
                operation=operation,
                is_terminal=is_terminal,
                cow_plan=cow_plan,
                slots=slots,
            )
            if _items_only_exhausted(budget):
                if not _admits_settlement_io(budget, max_operations=max_ops, max_bytes=max_bytes):
                    fallback = None if expected_rev == 0 else replace(candidate, rev=Revision(expected_rev))
                    return ObligationStepOutcome(
                        "conflict",
                        fallback,
                        outbox.rev,
                        reason=project_reason(ProjectReasonCode.TX_INDETERMINATE),
                    )
                charge_budget = budget
            else:
                tx_res = budget.reserve(max_operations=max_ops, max_bytes=max_bytes)
                if tx_res is None:
                    fallback = None if expected_rev == 0 else replace(candidate, rev=Revision(expected_rev))
                    return ObligationStepOutcome(
                        "conflict",
                        fallback,
                        outbox.rev,
                        reason=project_reason(ProjectReasonCode.TX_INDETERMINATE),
                    )
        with ExitStack() as stack:
            if tx_res is not None:
                stack.enter_context(tx_res)
            tx_acct = _TxAccount(tx_res, charge_budget=charge_budget)
            try:
                intent = _PendingSyncIntent(
                    OBLIGATION_SCHEMA_FORMAT,
                    candidate.obligation_id,
                    tx_id,
                    operation,
                    candidate.rev.value,
                    candidate.state,
                    candidate.updated_at,
                )
                pending_stat = self._write_pending_sync_unlocked(intent, tx_acct=tx_acct)
                item_cell = self._cell(
                    self._layout.obligation_item_dir(candidate.obligation_id), OBLIGATION_ITEM_MAX_BYTES
                )
                item_pub = self._publish_cell(
                    item_cell,
                    expected_rev,
                    candidate.to_payload(),
                    tx_id,
                    expected_incarnation,
                    tx_acct=tx_acct,
                )
                fallback = None if expected_rev == 0 else replace(candidate, rev=Revision(expected_rev))
                if isinstance(item_pub, Lost):
                    self._unlink_pending_sync_unlocked(pending_stat, tx_acct=tx_acct)
                    tx_acct.commit()
                    return _cas_failure(item_pub, record=fallback, outbox_rev=outbox.rev)
                if isinstance(item_pub, Unknown):
                    tx_acct.commit()
                    return _cas_failure(item_pub, record=fallback, outbox_rev=outbox.rev)
                saved = replace(
                    candidate, rev=Revision(item_pub.rev), cell_incarnation=Incarnation(item_pub.cell_incarnation)
                )
                retired_ref = self._write_retirement_archive(saved, tx_id, tx_acct=tx_acct) if is_terminal else None
                if cow_plan is not None:
                    new_refs = self._materialize_cow_plan(cow_plan, tx_id, tx_acct=tx_acct)
                    outbox_pub = self._publish_outbox(
                        outbox,
                        (),
                        tx_id,
                        next_slot_position=cow_plan.next_slot_position,
                        tx_acct=tx_acct,
                        page_refs=new_refs,
                        active_slot_count=cow_plan.active_slot_count,
                    )
                else:
                    outbox_pub = self._publish_outbox(
                        outbox,
                        () if slots is None else slots,
                        tx_id,
                        next_slot_position=next_slot_position,
                        tx_acct=tx_acct,
                    )
                if isinstance(outbox_pub, (Lost, Unknown)):
                    tx_acct.commit()
                    return _cas_failure(outbox_pub, record=saved, outbox_rev=None, retired_ref=retired_ref)
                self._unlink_pending_sync_unlocked(pending_stat, tx_acct=tx_acct)
                tx_acct.commit()
                return ObligationStepOutcome("committed", saved, outbox_pub.rev, retired_ref)
            except BaseException:
                if tx_acct.ops > 0:
                    tx_acct.commit()
                elif tx_res is not None and tx_res.active:
                    tx_res.commit(actual_operations=1, actual_bytes=0)
                raise

    def reconcile_pending_sync(
        self,
        *,
        actor: VerifiedActor,
        mutation_fence: MutationFence | None = None,
        budget: kernel.WorkBudget | None = None,
    ) -> bool:
        """Recover any interrupted ``pending-sync.json`` operation under ``10(SH) -> 70(EX)``."""
        _require_actor(actor)
        _require_type("mutation_fence", mutation_fence, MutationFence, optional=True)
        _require_type("budget", budget, kernel.WorkBudget, optional=True)
        with self._with_write_locks(mutation_fence):
            return self._reconcile_pending_sync_locked(actor=actor, budget=budget)

    def read_obligation_outbox_page_refs(
        self, outbox: ObligationOutboxSnapshot | None = None, *, ensure_durable: bool = False
    ) -> tuple[ObligationOutboxPageRef, ...]:
        """Return ordered outbox data page refs from either inline ``pages`` or ``pages_index_ref``."""
        _require_type("outbox", outbox, ObligationOutboxSnapshot, optional=True)
        with self._with_read_locks() as ready:
            if not ready:
                return ()
            resolved = self._read_outbox_unlocked(ensure_durable=ensure_durable) if outbox is None else outbox
            return self._read_outbox_page_refs_unlocked(resolved, ensure_durable=ensure_durable)

    def read_retired_obligation(
        self,
        obligation_id: OperationId,
        *,
        generation: Generation | int = 1,
    ) -> Mapping[str, Any] | None:
        gen_val = (
            generation.value
            if isinstance(generation, Generation)
            else kernel.require_strict_int(generation, "generation", min_value=1)
        )
        path = self._layout.obligation_retired_dir / f"{obligation_id.value}.{gen_val}.json"
        try:
            raw = self._storage.read_json_limited(
                path,
                max_bytes=OBLIGATION_RETIRED_MAX_BYTES,
                record_type="obligation_retired",
            )
        except FileNotFoundError:
            return None
        if (
            raw.get("obligation_id") != obligation_id.value
            or type(raw.get("generation")) is not int
            or raw.get("generation") != gen_val
        ):
            _fail(
                "corrupt_obligation_retired",
                f"Retired obligation record at {path} disagrees with ({obligation_id.value!r}, gen={gen_val}).",
            )
        return raw

    def read_obligation_item(
        self, obligation_id: OperationId, *, ensure_durable: bool = False
    ) -> ObligationRecord | None:
        """Read one obligation record under ``10(SH) -> 70(SH, create=False)`` without writes."""
        _require_type("obligation_id", obligation_id, OperationId)
        with self._with_read_locks() as ready:
            return None if not ready else self._read_item_unlocked(obligation_id, ensure_durable=ensure_durable)

    def read_obligation_outbox(self, *, ensure_durable: bool = False) -> ObligationOutboxSnapshot:
        """Read the outbox directory cell under ``10(SH) -> 70(SH, create=False)`` without writes."""
        with self._with_read_locks() as ready:
            return _empty_outbox() if not ready else self._read_outbox_unlocked(ensure_durable=ensure_durable)

    def read_obligation_outbox_page(
        self, page_ref: str, *, expected_digest: Digest | None = None, ensure_durable: bool = False
    ) -> ObligationOutboxPage:
        """Read one immutable outbox page under ``10(SH) -> 70(SH, create=False)`` without writes."""
        safe_ref = _validate_page_ref(page_ref)
        _require_type("expected_digest", expected_digest, Digest, optional=True)
        with self._with_read_locks() as ready:
            if not ready:
                _fail("obligation_outbox_lock_missing", f"Cannot read {safe_ref} without lock.")
            return self._read_page_unlocked(safe_ref, expected_digest=expected_digest, ensure_durable=ensure_durable)

    def has_active_obligation(self, obligation_kind: ObligationKind, target_id: str) -> bool:
        """Return whether any active obligation matches ``(obligation_kind, target_id)``."""
        _require_literal("obligation_kind", obligation_kind, _OBLIGATION_KINDS)
        kernel.require_bounded_utf8(target_id, "target_id", max_bytes=256)
        with self._with_read_locks() as ready:
            if not ready:
                return False
            outbox = self._read_outbox_unlocked(ensure_durable=False)
            return any(
                slot.obligation_kind == obligation_kind
                and slot.target_id == target_id
                and slot.state in ACTIVE_OBLIGATION_STATES
                for slot in self._effective_slots_readonly(outbox)
            )

    def enqueue_obligation(
        self,
        *,
        obligation_id: OperationId,
        obligation_kind: ObligationKind,
        target_id: str,
        tx_id: TxId,
        actor: VerifiedActor,
        phase: str = "init",
        cursor: Mapping[str, Any] | None = None,
        payload: Mapping[str, Any] | None = None,
        state: ObligationState = "PENDING",
        due_at: datetime | str | None = None,
        generation: Generation | None = None,
        draining_eligible: bool = False,
        idle_blocking: bool = True,
        wait_scope: WaitScope | None = None,
        dedup_active_target: bool = False,
        created_at: datetime | str | None = None,
        mutation_fence: MutationFence | None = None,
    ) -> ObligationStepOutcome:
        """Create an obligation cell and publish its active slot crash-atomically."""
        _require_actor(actor).require(PrincipalCapabilities.ADVANCE_OBLIGATION, operation="enqueue_obligation")
        _require_type("obligation_id", obligation_id, OperationId)
        _require_literal("obligation_kind", obligation_kind, _OBLIGATION_KINDS)
        kernel.require_bounded_utf8(target_id, "target_id", max_bytes=256)
        _require_type("tx_id", tx_id, TxId)
        kernel.require_identifier(phase, "phase")
        _require_literal("state", state, ACTIVE_OBLIGATION_STATES)
        _require_type("generation", generation, Generation, optional=True)
        kernel.require_strict_bool(draining_eligible, "draining_eligible")
        _validate_drain_eligibility(obligation_kind, draining_eligible)
        kernel.require_strict_bool(idle_blocking, "idle_blocking")
        _require_type("wait_scope", wait_scope, WaitScope, optional=True)
        _validate_wait_blocking(state, wait_scope, idle_blocking)
        kernel.require_strict_bool(dedup_active_target, "dedup_active_target")
        _require_type("mutation_fence", mutation_fence, MutationFence, optional=True)

        frozen_cursor = _freeze_mapping("cursor", {} if cursor is None else cursor)
        frozen_payload = _freeze_mapping("payload", {} if payload is None else payload)
        assert frozen_cursor is not None and frozen_payload is not None
        _validate_marker_payload(obligation_kind, frozen_payload)
        created_ts = _normalize_utc(created_at)
        due_ts = _normalize_utc(created_at if due_at is None else due_at)

        with self._with_write_locks(mutation_fence):
            self._reconcile_pending_sync_locked(actor=actor)
            outbox = self._read_outbox_unlocked(ensure_durable=True)
            slots = list(self._read_all_slots_unlocked(outbox, ensure_durable=True))
            existing = self._read_item_unlocked(obligation_id, ensure_durable=True)
            if existing is not None:
                if existing.state in TERMINAL_OBLIGATION_STATES:
                    retired_ref = f"retired/{existing.obligation_id.value}.{existing.generation.value}.json"
                    return ObligationStepOutcome(
                        "already_terminal",
                        existing,
                        outbox.rev,
                        retired_ref,
                        project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
                    )
                same = (
                    existing.obligation_kind == obligation_kind
                    and existing.target_id == target_id
                    and (generation is None or existing.generation == generation)
                    and storage.canonical_json_digest(existing.payload) == storage.canonical_json_digest(frozen_payload)
                )
                if not same:
                    return ObligationStepOutcome(
                        "conflict", existing, outbox.rev, reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT)
                    )
                return ObligationStepOutcome("committed", existing, outbox.rev)
            if dedup_active_target:
                dup = next(
                    (s for s in slots if s.obligation_kind == obligation_kind and s.target_id == target_id), None
                )
                if dup is not None:
                    dup_rec = self._read_item_unlocked(dup.obligation_id, ensure_durable=True)
                    return ObligationStepOutcome(
                        "conflict", dup_rec, outbox.rev, reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT)
                    )
            if outbox.active_slot_count >= MAX_ACTIVE_OBLIGATIONS:
                raise kernel.FailClosedError(
                    "obligation_outbox_full",
                    f"Active obligation count {outbox.active_slot_count} reached cap {MAX_ACTIVE_OBLIGATIONS}.",
                    reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
                )
            candidate = ObligationRecord(
                Revision(1),
                Incarnation(secrets.token_hex(16)),
                obligation_id,
                obligation_kind,
                target_id,
                Generation(1) if generation is None else generation,
                state,
                phase,
                frozen_cursor,
                Digest(storage.canonical_json_digest(frozen_cursor)),
                Revision(1),
                due_ts,
                0,
                frozen_payload,
                draining_eligible,
                idle_blocking,
                None,
                created_ts,
                created_ts,
                OBLIGATION_SCHEMA_FORMAT,
                wait_scope,
            )
            slots.append(_make_slot(candidate, outbox.next_slot_position))
            return self._execute_atomic_pair(
                operation="enqueue",
                candidate=candidate,
                outbox=outbox,
                slots=slots,
                tx_id=tx_id,
                expected_rev=0,
                expected_incarnation=None,
                next_slot_position=outbox.next_slot_position + 1,
                is_terminal=False,
            )

    def select_due_obligation(
        self,
        *,
        now_utc: datetime,
        local_deferrals: Mapping[str, datetime] | None = None,
        local_order: Sequence[tuple[int, str | None]] | None = None,
        draining_only: bool = False,
        target_obligation_id: OperationId | None = None,
        budget: kernel.WorkBudget | None = None,
        cursor: OutboxScanCursor | None = None,
    ) -> ObligationSelection:
        """Select one due active obligation under ``10(SH) -> 70(SH, create=False)`` and release immediately."""
        now_dt = _require_utc_datetime("now_utc", now_utc)
        deferrals = _normalize_deferrals(local_deferrals)
        priorities, default_priority = _build_priority_lookup(local_order)
        kernel.require_strict_bool(draining_only, "draining_only")
        _require_type("target_obligation_id", target_obligation_id, OperationId, optional=True)
        _require_type("budget", budget, kernel.WorkBudget, optional=True)
        _require_type("cursor", cursor, OutboxScanCursor, optional=True)
        if cursor is not None and cursor.mode != "select":
            raise kernel.ValidationError("invalid_cursor_mode", f"Expected select cursor, got {cursor.mode!r}.")

        inputs_digest = Digest(
            storage.canonical_json_digest(
                {
                    "now_utc": _format_utc(now_dt),
                    "deferrals": {k: _format_utc(v) for k, v in sorted(deferrals.items())},
                    "local_order": [] if local_order is None else [[p, oid] for p, oid in local_order],
                    "draining_only": draining_only,
                    "target_obligation_id": None if target_obligation_id is None else target_obligation_id.value,
                }
            )
        )

        with self._with_read_locks() as ready:
            if not ready:
                return ObligationSelection("empty", None, None, Revision(0), None)
            outbox_rev = Revision(0)
            outbox_inc = _ZERO_INCARNATION
            pending_digest: Digest | None = None
            page_pos = 0
            slot_offset = 0
            min_deferred: datetime | None = None
            seen_pending = False
            best_rank: tuple[int, str, int] | None = None
            best_slot_id: OperationId | None = None
            best_slot_pos: tuple[int, int] | None = None
            best_slot_obj: ObligationOutboxSlot | None = None
            excluded_ids: set[str] = set()
            stream: _OutboxPageStream | None = None

            def _make_cursor(cur_page: int, cur_offset: int) -> OutboxScanCursor:
                return OutboxScanCursor(
                    outbox_rev=outbox_rev,
                    cell_incarnation=outbox_inc,
                    pending_sync_digest=pending_digest,
                    next_page_pos=cur_page,
                    page_slot_offset=cur_offset,
                    mode="select",
                    inputs_digest=inputs_digest,
                    min_deferred_at=None if min_deferred is None else _format_utc(min_deferred),
                    seen_pending=seen_pending,
                    best_rank=best_rank,
                    best_slot_id=best_slot_id,
                    best_slot_pos=best_slot_pos,
                    excluded_ids=tuple(sorted(excluded_ids)),
                    index_page_ref=None if stream is None else stream.index_ref,
                    index_page_digest=None if stream is None else stream.index_digest,
                    index_entry_offset=0 if stream is None else stream.entry_offset,
                    index_pages_seen=0 if stream is None else stream.pages_seen,
                    index_slots_seen=0 if stream is None else stream.slots_seen,
                )

            try:
                outbox = (
                    self._read_outbox_unlocked(ensure_durable=False)
                    if budget is None
                    else self._read_outbox_unlocked(ensure_durable=False, budget=budget)
                )
                outbox_rev = outbox.rev
                outbox_inc = outbox.cell_incarnation
                pending = (
                    self._read_pending_sync_unlocked()
                    if budget is None
                    else self._read_pending_sync_unlocked(budget=budget)
                )
                pending_digest = _pending_sync_digest(pending)
                pending_item: ObligationRecord | None = None
                if pending is not None:
                    pending_item = self._read_item_unlocked(pending.obligation_id, ensure_durable=False, budget=budget)
                if outbox.active_slot_count == 0 and (
                    pending_item is None or pending_item.state in TERMINAL_OBLIGATION_STATES
                ):
                    return ObligationSelection("empty", None, None, outbox.rev, None)

                matched_cursor: OutboxScanCursor | None = None
                if _cursor_matches(cursor, outbox, pending_digest, mode="select", inputs_digest=inputs_digest):
                    assert cursor is not None
                    if cursor.next_page_pos > outbox.page_count or (
                        cursor.next_page_pos == outbox.page_count and cursor.page_slot_offset > 0
                    ):
                        raise kernel.ValidationError(
                            "invalid_cursor_position",
                            f"Cursor next_page_pos {cursor.next_page_pos} / offset {cursor.page_slot_offset} exceeds page count {outbox.page_count}.",
                        )
                    matched_cursor = cursor
                    page_pos = cursor.next_page_pos
                    slot_offset = cursor.page_slot_offset
                    min_deferred = (
                        None if cursor.min_deferred_at is None else kernel.parse_utc_strict(cursor.min_deferred_at)
                    )
                    seen_pending = cursor.seen_pending
                    best_rank = cursor.best_rank
                    best_slot_id = cursor.best_slot_id
                    best_slot_pos = cursor.best_slot_pos
                    if best_slot_id is not None and best_slot_pos is not None:
                        self._sync_hint_snapshot(outbox)
                        if outbox.pages_index_ref is None:
                            self._slot_page_hint[best_slot_id.value] = best_slot_pos[0]
                        else:
                            self._slot_stream_page_hint[best_slot_id.value] = best_slot_pos[0]
                    excluded_ids = set(cursor.excluded_ids)
                stream = _OutboxPageStream.open(self, outbox, budget, page_pos=page_pos, cursor=matched_cursor)

                def _consider_slot(slot: ObligationOutboxSlot, cur_page: int, cur_idx: int) -> None:
                    nonlocal min_deferred, best_rank, best_slot_id, best_slot_pos, best_slot_obj
                    if slot.obligation_id.value in excluded_ids:
                        return
                    if (target_obligation_id is not None and slot.obligation_id != target_obligation_id) or (
                        draining_only and not slot.draining_eligible
                    ):
                        return
                    effective_due = kernel.parse_utc_strict(slot.due_at)
                    defer_until = deferrals.get(slot.obligation_id.value)
                    if defer_until is not None and defer_until > effective_due:
                        effective_due = defer_until
                    if effective_due > now_dt:
                        min_deferred = effective_due if min_deferred is None else min(min_deferred, effective_due)
                        return
                    prio = priorities.get(slot.obligation_id.value, default_priority)
                    rank_dt = (prio, effective_due, slot.slot_position)
                    best_dt = (
                        None
                        if best_rank is None
                        else (best_rank[0], kernel.parse_utc_strict(best_rank[1]), best_rank[2])
                    )
                    if best_dt is None or rank_dt < best_dt:
                        best_rank = (prio, _format_utc(effective_due), slot.slot_position)
                        best_slot_id = slot.obligation_id
                        best_slot_pos = (cur_page, cur_idx)
                        best_slot_obj = slot

                while True:
                    # Global ordering: stream ALL remaining pages (inline or 1 index page at a time)
                    # before finalizing any candidate.
                    for ref in stream:
                        page_pos = stream.page_pos
                        page = self._read_page_unlocked(
                            ref.ref, expected_digest=ref.digest, ensure_durable=False, budget=budget
                        )
                        if page.page_index != ref.page_index or len(page.items) != ref.slot_count:
                            _fail("corrupt_obligation_outbox_page", f"Outbox page metadata mismatch: {ref.ref}.")
                        self._record_page_hints(outbox, page_pos, page, stream_order=True)
                        if slot_offset > len(page.items):
                            raise kernel.ValidationError(
                                "invalid_cursor_position",
                                f"Cursor page_slot_offset {slot_offset} exceeds page length {len(page.items)}.",
                            )
                        start_idx = slot_offset
                        slot_offset = 0
                        for idx in range(start_idx, len(page.items)):
                            slot = page.items[idx]
                            if pending_item is not None and slot.obligation_id == pending_item.obligation_id:
                                seen_pending = True
                                if pending_item.state in TERMINAL_OBLIGATION_STATES:
                                    continue
                                slot = _make_slot(pending_item, slot.slot_position)
                            _consider_slot(slot, page_pos, idx)
                        page_pos += 1

                    # Evaluate unpaged active pending-sync item once all pages are scanned.
                    if pending_item is not None and not seen_pending and pending_item.state in ACTIVE_OBLIGATION_STATES:
                        seen_pending = True
                        _consider_slot(_make_slot(pending_item, outbox.next_slot_position), page_pos, 0)

                    if best_slot_id is None:
                        if min_deferred is not None:
                            return ObligationSelection(
                                "deferred_only", None, None, outbox.rev, None, _format_utc(min_deferred)
                            )
                        return ObligationSelection("empty", None, None, outbox.rev, None)

                    # Finalize candidate directly (if budget exhausts here, cursor stays at len(page_refs)
                    # with best_slot_id set so the next call fetches it immediately with zero livelock).
                    if pending_item is not None and best_slot_id == pending_item.obligation_id:
                        record = pending_item if pending_item.state in ACTIVE_OBLIGATION_STATES else None
                        slot_out = (
                            best_slot_obj
                            if best_slot_obj is not None
                            else _make_slot(
                                pending_item,
                                best_rank[2] if best_rank is not None else outbox.next_slot_position,
                            )
                        )
                    else:
                        record = self._read_item_unlocked(best_slot_id, ensure_durable=False, budget=budget)
                        slot_out = best_slot_obj
                        if record is not None and slot_out is None:
                            slot_out = _make_slot(record, best_rank[2] if best_rank is not None else 1)

                    if record is not None and record.state in ACTIVE_OBLIGATION_STATES:
                        if best_slot_pos is not None:
                            self._sync_hint_snapshot(outbox)
                            if outbox.pages_index_ref is None:
                                self._slot_page_hint[record.obligation_id.value] = best_slot_pos[0]
                            else:
                                self._slot_stream_page_hint[record.obligation_id.value] = best_slot_pos[0]
                        winner_cont = (
                            None
                            if outbox_rev.value == 0 and outbox_inc == _ZERO_INCARNATION
                            else _make_cursor(outbox.page_count, 0)
                        )
                        return ObligationSelection(
                            "selected", record, slot_out, outbox.rev, record.key, continuation=winner_cont
                        )

                    # Winning record vanished or became terminal: exclude and rescan for next-best candidate.
                    excluded_ids.add(best_slot_id.value)
                    best_rank = None
                    best_slot_id = None
                    best_slot_pos = None
                    best_slot_obj = None
                    page_pos = 0
                    slot_offset = 0
                    min_deferred = None
                    seen_pending = False
                    stream = _OutboxPageStream.open(self, outbox, budget, page_pos=0, cursor=None)
            except _BudgetExhaustedError:
                cont = (
                    None
                    if outbox_rev.value == 0 and outbox_inc == _ZERO_INCARNATION
                    else _make_cursor(page_pos, slot_offset)
                )
                return ObligationSelection(
                    "incomplete",
                    None,
                    None,
                    outbox_rev,
                    None,
                    None if min_deferred is None else _format_utc(min_deferred),
                    cont,
                    True,
                )

    def commit_obligation_step(
        self,
        req: CommitObligationStepRequest,
        *,
        actor: VerifiedActor,
        mutation_fence: MutationFence | None = None,
        budget: kernel.WorkBudget | None = None,
    ) -> ObligationStepOutcome:
        """Commit one obligation step or terminal retirement crash-atomically under ``10(SH) -> 70(EX)``."""
        _require_type("req", req, CommitObligationStepRequest)
        has_advance = _check_commit_actor(actor, operation="commit_obligation_step")
        _require_type("mutation_fence", mutation_fence, MutationFence, optional=True)
        _require_type("budget", budget, kernel.WorkBudget, optional=True)

        with self._with_write_locks(mutation_fence):
            try:
                self._reconcile_pending_sync_locked(actor=actor, budget=budget, ignore_items_limit=True)
                outbox = self._read_outbox_unlocked(ensure_durable=True, budget=budget, ignore_items_limit=True)
                current = self._read_item_unlocked(
                    req.expected_key.obligation_id, ensure_durable=True, budget=budget, ignore_items_limit=True
                )
            except _BudgetExhaustedError:
                return ObligationStepOutcome(
                    "conflict", None, None, reason=project_reason(ProjectReasonCode.TX_INDETERMINATE)
                )
            if current is None:
                return ObligationStepOutcome(
                    "not_found", None, outbox.rev, reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT)
                )
            if not has_advance and (
                current.obligation_kind not in _DRAIN_ELIGIBLE_KINDS or not current.draining_eligible
            ):
                actor.require(PrincipalCapabilities.ADVANCE_OBLIGATION, operation="commit_obligation_step")
            if current.state in TERMINAL_OBLIGATION_STATES:
                retired_ref = f"retired/{current.obligation_id.value}.{current.generation.value}.json"
                return ObligationStepOutcome(
                    "already_terminal",
                    current,
                    outbox.rev,
                    retired_ref,
                    project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
                )
            if not _key_matches(req.expected_key, current):
                return ObligationStepOutcome(
                    "conflict", current, outbox.rev, reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT)
                )
            next_draining = current.draining_eligible if req.draining_eligible is None else req.draining_eligible
            _validate_drain_eligibility(current.obligation_kind, next_draining)
            if not has_advance and next_draining is False:
                actor.require(PrincipalCapabilities.ADVANCE_OBLIGATION, operation="commit_obligation_step")
            merged_payload = dict(current.payload)
            if req.payload_updates is not None:
                marker_keys = _MARKER_KEYS_BY_KIND.get(current.obligation_kind)
                if marker_keys is not None:
                    mutated = sorted(marker_keys & frozenset(req.payload_updates.keys()))
                    if mutated:
                        raise kernel.ValidationError(
                            "immutable_marker_locator",
                            f"Cannot modify locator field(s) {mutated} on {current.obligation_kind}.",
                        )
                encoded_updates = _encode(req.payload_updates)
                immutable_keys = _IMMUTABLE_PAYLOAD_KEYS_BY_KIND.get(current.obligation_kind)
                if immutable_keys is not None:
                    mutated_immutable = sorted(
                        key
                        for key in immutable_keys
                        if key in encoded_updates
                        and not (
                            current.obligation_kind == "worker_remove"
                            and key == "terminate_running"
                            and current.payload.get("terminate_running") is False
                            and encoded_updates[key] is True
                        )
                        and (
                            key not in current.payload
                            or type(encoded_updates[key]) is not type(current.payload[key])
                            or encoded_updates[key] != current.payload[key]
                        )
                    )
                    if mutated_immutable:
                        raise kernel.ValidationError(
                            "immutable_obligation_payload",
                            f"Cannot modify immutable payload field(s) {mutated_immutable} on {current.obligation_kind}.",
                        )
                merged_payload.update(encoded_updates)
            is_terminal = req.next_state in TERMINAL_OBLIGATION_STATES
            candidate = ObligationRecord(
                current.rev.next(),
                current.cell_incarnation,
                current.obligation_id,
                current.obligation_kind,
                current.target_id,
                current.generation,
                req.next_state,
                req.next_phase,
                req.next_cursor,
                Digest(storage.canonical_json_digest(req.next_cursor)),
                current.progress_rev.next(),
                req.next_due_at,
                current.retry_count if req.retry_count is None else req.retry_count,
                merged_payload,
                next_draining,
                req.idle_blocking,
                req.retirement_proof if is_terminal else None,
                _normalize_utc(req.updated_at),
                current.created_at,
                OBLIGATION_SCHEMA_FORMAT,
                req.wait_scope,
            )
            try:
                old_refs = (
                    self._read_outbox_page_refs_unlocked(
                        outbox, ensure_durable=True, budget=budget, ignore_items_limit=True
                    )
                    if outbox.active_slot_count
                    else ()
                )
                # Pure in-memory CoW plan: zero durable writes before upfront atomic reservation!
                cow_plan = self._plan_cow_page_refs(
                    outbox,
                    old_refs,
                    candidate,
                    is_terminal=is_terminal,
                    next_slot_position=outbox.next_slot_position,
                    budget=budget,
                    ignore_items_limit=True,
                )
            except _BudgetExhaustedError:
                return ObligationStepOutcome(
                    "conflict", current, outbox.rev, reason=project_reason(ProjectReasonCode.TX_INDETERMINATE)
                )
            return self._execute_atomic_pair(
                operation="retire" if is_terminal else "advance",
                candidate=candidate,
                outbox=outbox,
                cow_plan=cow_plan,
                tx_id=req.tx_id,
                expected_rev=current.rev.value,
                expected_incarnation=current.cell_incarnation.value,
                next_slot_position=cow_plan.next_slot_position,
                is_terminal=is_terminal,
                budget=budget,
            )

    def confirm_outbox_tail(
        self,
        *,
        now_utc: datetime,
        checked_slot: ObligationKey | None = None,
        local_deferrals: Mapping[str, datetime] | None = None,
        local_machine_name: kernel.MachineName | str | None = None,
        budget: kernel.WorkBudget | None = None,
        cursor: OutboxScanCursor | None = None,
    ) -> OutboxTailProof:
        """Verify all active pages at one consistent ``outbox_rev`` for quiescence."""
        now_dt = _require_utc_datetime("now_utc", now_utc)
        _require_type("checked_slot", checked_slot, ObligationKey, optional=True)
        deferrals = _normalize_deferrals(local_deferrals)
        local_machine: str | None = None
        if local_machine_name is not None:
            local_machine = (
                local_machine_name.value if isinstance(local_machine_name, kernel.MachineName) else local_machine_name
            )
            if type(local_machine) is not str or not local_machine:
                raise kernel.ValidationError(
                    "invalid_local_machine_name",
                    "local_machine_name must be a MachineName, non-empty str, or None.",
                )
        _require_type("budget", budget, kernel.WorkBudget, optional=True)
        _require_type("cursor", cursor, OutboxScanCursor, optional=True)
        if cursor is not None and cursor.mode != "tail":
            raise kernel.ValidationError("invalid_cursor_mode", f"Expected tail cursor, got {cursor.mode!r}.")
        inputs_digest = Digest(
            storage.canonical_json_digest(
                {
                    "now_utc": _format_utc(now_dt),
                    "checked_slot": None
                    if checked_slot is None
                    else {
                        "obligation_id": checked_slot.obligation_id.value,
                        "generation": checked_slot.generation.value,
                        "phase": checked_slot.phase,
                        "expected_cursor_digest": None
                        if checked_slot.expected_cursor_digest is None
                        else checked_slot.expected_cursor_digest.value,
                        "expected_progress_rev": None
                        if checked_slot.expected_progress_rev is None
                        else checked_slot.expected_progress_rev.value,
                    },
                    "deferrals": {k: _format_utc(v) for k, v in sorted(deferrals.items())},
                    "local_machine": local_machine,
                }
            )
        )
        indeterminate = OutboxTailProof(
            True, True, False, Revision(0), 0, 0, project_reason(ProjectReasonCode.TX_INDETERMINATE)
        )
        with self._with_read_locks() as ready:
            if not ready:
                return indeterminate
            outbox_rev = Revision(0)
            outbox_inc = _ZERO_INCARNATION
            active_count = 0
            page_pos = 0
            slot_offset = 0
            has_due = False
            any_idle_blocking = False
            deferred_count = 0
            checked_matched = False
            checked_valid = True
            stream_t: _OutboxPageStream | None = None

            def _make_tail_cursor(cur_page: int, cur_offset: int) -> OutboxScanCursor:
                return OutboxScanCursor(
                    outbox_rev=outbox_rev,
                    cell_incarnation=outbox_inc,
                    pending_sync_digest=None,
                    next_page_pos=cur_page,
                    page_slot_offset=cur_offset,
                    mode="tail",
                    inputs_digest=inputs_digest,
                    has_due=has_due,
                    any_idle_blocking=any_idle_blocking,
                    deferred_count=deferred_count,
                    checked_matched=checked_matched,
                    checked_valid=checked_valid,
                    index_page_ref=None if stream_t is None else stream_t.index_ref,
                    index_page_digest=None if stream_t is None else stream_t.index_digest,
                    index_entry_offset=0 if stream_t is None else stream_t.entry_offset,
                    index_pages_seen=0 if stream_t is None else stream_t.pages_seen,
                    index_slots_seen=0 if stream_t is None else stream_t.slots_seen,
                )

            try:
                outbox = (
                    self._read_outbox_unlocked(ensure_durable=False)
                    if budget is None
                    else self._read_outbox_unlocked(ensure_durable=False, budget=budget, ignore_items_limit=True)
                )
                outbox_rev = outbox.rev
                outbox_inc = outbox.cell_incarnation
                active_count = outbox.active_slot_count
                pending_head = (
                    self._read_pending_sync_unlocked()
                    if budget is None
                    else self._read_pending_sync_unlocked(budget=budget, ignore_items_limit=True)
                )
                if pending_head is not None:
                    return OutboxTailProof(
                        True,
                        True,
                        False,
                        outbox.rev,
                        outbox.active_slot_count,
                        0,
                        project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
                    )
                matched_tail_cursor: OutboxScanCursor | None = None
                if _cursor_matches(cursor, outbox, None, mode="tail", inputs_digest=inputs_digest):
                    assert cursor is not None
                    if cursor.next_page_pos > outbox.page_count or (
                        cursor.next_page_pos == outbox.page_count and cursor.page_slot_offset > 0
                    ):
                        raise kernel.ValidationError(
                            "invalid_cursor_position",
                            f"Tail cursor next_page_pos {cursor.next_page_pos} / offset {cursor.page_slot_offset} exceeds page count {outbox.page_count}.",
                        )
                    matched_tail_cursor = cursor
                    page_pos = cursor.next_page_pos
                    slot_offset = cursor.page_slot_offset
                    has_due = cursor.has_due
                    any_idle_blocking = cursor.any_idle_blocking
                    deferred_count = cursor.deferred_count
                    checked_matched = cursor.checked_matched
                    checked_valid = cursor.checked_valid
                stream_t = _OutboxPageStream.open(
                    self, outbox, budget, page_pos=page_pos, cursor=matched_tail_cursor, ignore_items_limit=True
                )
                for ref in stream_t:
                    page_pos = stream_t.page_pos
                    page = self._read_page_unlocked(
                        ref.ref,
                        expected_digest=ref.digest,
                        ensure_durable=False,
                        budget=budget,
                        ignore_items_limit=True,
                    )
                    if page.page_index != ref.page_index or len(page.items) != ref.slot_count:
                        _fail("corrupt_obligation_outbox_page", f"Outbox page metadata mismatch: {ref.ref}.")
                    self._record_page_hints(outbox, page_pos, page, stream_order=True)
                    if slot_offset > len(page.items):
                        raise kernel.ValidationError(
                            "invalid_cursor_position",
                            f"Tail cursor page_slot_offset {slot_offset} exceeds page length {len(page.items)}.",
                        )
                    start_idx = slot_offset
                    for idx in range(start_idx, len(page.items)):
                        slot_offset = idx
                        slot = page.items[idx]
                        if checked_slot is not None and slot.obligation_id == checked_slot.obligation_id:
                            rec = self._read_item_unlocked(
                                slot.obligation_id, ensure_durable=False, budget=budget, ignore_items_limit=True
                            )
                            checked_matched = True
                            if rec is None or not _key_matches(checked_slot, rec):
                                checked_valid = False
                        slot_due_dt = kernel.parse_utc_strict(slot.due_at)
                        defer_until = deferrals.get(slot.obligation_id.value)
                        if defer_until is not None and defer_until > now_dt:
                            deferred_count += 1
                            any_idle_blocking = True
                        elif _is_non_blocking_peer_slot(slot):
                            if local_machine is not None and slot.obligation_kind == "task_cleanup":
                                cleanup_rec = self._read_item_unlocked(
                                    slot.obligation_id, ensure_durable=False, budget=budget, ignore_items_limit=True
                                )
                                if cleanup_rec is None or _is_locally_actionable_cleanup(cleanup_rec, local_machine):
                                    any_idle_blocking = True
                                    deferred_count += int(slot_due_dt > now_dt)
                                    has_due = has_due or slot_due_dt <= now_dt
                                else:
                                    deferred_count += int(slot_due_dt > now_dt)
                            else:
                                deferred_count += int(slot_due_dt > now_dt)
                        else:
                            any_idle_blocking = True
                            deferred_count += int(slot_due_dt > now_dt)
                            has_due = has_due or slot_due_dt <= now_dt
                    page_pos += 1
                    slot_offset = 0
                outbox_after = (
                    self._read_outbox_unlocked(ensure_durable=False)
                    if budget is None
                    else self._read_outbox_unlocked(ensure_durable=False, budget=budget, ignore_items_limit=True)
                )
                pending_after = (
                    self._read_pending_sync_unlocked()
                    if budget is None
                    else self._read_pending_sync_unlocked(budget=budget, ignore_items_limit=True)
                )
                if pending_after is not None:
                    return OutboxTailProof(
                        True,
                        True,
                        False,
                        outbox_after.rev,
                        outbox_after.active_slot_count,
                        0,
                        project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
                    )
                if outbox_after.rev != outbox.rev or outbox_after.cell_incarnation != outbox.cell_incarnation:
                    return OutboxTailProof(
                        True,
                        True,
                        False,
                        outbox_after.rev,
                        outbox_after.active_slot_count,
                        0,
                        project_reason(ProjectReasonCode.CAS_CONFLICT),
                    )
                if checked_slot is not None and (not checked_matched or not checked_valid):
                    return OutboxTailProof(
                        True,
                        True,
                        False,
                        outbox.rev,
                        outbox.active_slot_count,
                        0,
                        project_reason(ProjectReasonCode.CAS_CONFLICT),
                    )
            except _BudgetExhaustedError:
                cont = (
                    None
                    if outbox_rev.value == 0 and outbox_inc == _ZERO_INCARNATION
                    else _make_tail_cursor(page_pos, slot_offset)
                )
                return OutboxTailProof(
                    True,
                    True,
                    False,
                    outbox_rev,
                    active_count,
                    deferred_count,
                    project_reason(ProjectReasonCode.TX_INDETERMINATE),
                    cont,
                    True,
                )
            except (storage.IoBoundaryViolationError, storage.ReadOnlyViolationError, storage.LockOrderViolationError):
                raise
            except kernel.FailClosedError:
                return indeterminate
            return OutboxTailProof(
                has_due,
                any_idle_blocking,
                outbox.active_slot_count == 0,
                outbox.rev,
                outbox.active_slot_count,
                deferred_count,
            )


__all__ = (
    "ACTIVE_OBLIGATION_STATES",
    "MAX_ACTIVE_OBLIGATIONS",
    "OBLIGATION_ITEM_KIND",
    "OBLIGATION_OUTBOX_HEAD_MAX_BYTES",
    "OBLIGATION_OUTBOX_INDEX_SCHEMA_VERSION",
    "OBLIGATION_OUTBOX_INLINE_MAX_PAGES",
    "OBLIGATION_OUTBOX_KIND",
    "OBLIGATION_OUTBOX_PAGE_MAX_ITEMS",
    "OBLIGATION_OUTBOX_PAGE_SCHEMA_VERSION",
    "OBLIGATION_PENDING_SYNC_FILENAME",
    "OBLIGATION_PENDING_SYNC_MAX_BYTES",
    "OBLIGATION_SCHEMA_FORMAT",
    "TERMINAL_OBLIGATION_STATES",
    "CommitObligationStepRequest",
    "ObligationBusinessStepResult",
    "ObligationKind",
    "ObligationOutboxIndexRef",
    "ObligationOutboxPage",
    "ObligationOutboxPageRef",
    "ObligationOutboxSlot",
    "ObligationOutboxSnapshot",
    "ObligationRecord",
    "ObligationSelection",
    "ObligationState",
    "ObligationStepOutcome",
    "ObligationStore",
    "OutboxScanCursor",
    "OutboxTailProof",
    "PendingSyncOperation",
    "SharedObligationLockRank",
)
