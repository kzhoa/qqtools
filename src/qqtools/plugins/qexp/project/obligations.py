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
ObligationSelectionStatus = Literal["selected", "empty", "deferred_only"]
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
class ObligationSelection:
    """Result returned by Phase-1 read-only ``select_due_obligation``."""

    status: ObligationSelectionStatus
    record: ObligationRecord | None
    slot: ObligationOutboxSlot | None
    outbox_rev: Revision
    checked_slot: ObligationKey | None
    next_due_at: str | None = None

    def __post_init__(self) -> None:
        _require_literal("status", self.status, _SELECTION_STATUSES)
        _require_type("record", self.record, ObligationRecord, optional=True)
        _require_type("slot", self.slot, ObligationOutboxSlot, optional=True)
        _require_type("outbox_rev", self.outbox_rev, Revision)
        _require_type("checked_slot", self.checked_slot, ObligationKey, optional=True)
        _check_timestamps(self, "next_due_at")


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

    def __post_init__(self) -> None:
        for name in ("more", "idle_blocking", "confirmed_global_empty"):
            kernel.require_strict_bool(getattr(self, name), name)
        _require_type("outbox_rev", self.outbox_rev, Revision)
        kernel.require_strict_int(self.active_slot_count, "active_slot_count", min_value=0)
        kernel.require_strict_int(self.deferred_count, "deferred_count", min_value=0)
        _require_type("reason", self.reason, ReasonRef, optional=True)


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
        specs = (
            LockSpec(self._locks.schema_key(), "shared", create=False),
            LockSpec(self._locks.obligations_key(), "exclusive"),
        )
        with storage.fenced_mutations(mutation_fence):
            storage.check_mutation_fence(self._layout.obligations_dir)
            with self._locks.acquire_specs(specs) as acquisitions:
                if not acquisitions or any(not acq.acquired for acq in acquisitions):
                    _fail("obligations_lock_unavailable", "Failed to acquire obligations locks.")
                yield

    def _read_pending_sync_unlocked(self) -> _PendingSyncIntent | None:
        try:
            raw = self._storage.read_json_limited(
                self._pending_sync_path,
                max_bytes=OBLIGATION_PENDING_SYNC_MAX_BYTES,
                record_type="obligation_pending_sync",
            )
        except FileNotFoundError:
            return None
        except (storage.IoBoundaryViolationError, storage.ReadOnlyViolationError):
            raise
        except (storage.StorageError, OSError) as exc:
            _fail("corrupt_obligation_pending_sync", str(exc), cause=exc)
        return _PendingSyncIntent.from_dict(raw)

    def _write_pending_sync_unlocked(self, intent: _PendingSyncIntent) -> os.stat_result | None:
        self._storage.ensure_directory(self._layout.obligation_outbox_dir, mode=0o755)
        st = self._storage.atomic_replace_json(
            self._pending_sync_path,
            intent.to_dict(),
            max_bytes=OBLIGATION_PENDING_SYNC_MAX_BYTES,
        )
        self._storage.fsync_directory(self._layout.obligation_outbox_dir)
        return st

    def _unlink_pending_sync_unlocked(self, stat_hint: os.stat_result | None = None) -> None:
        path = self._pending_sync_path
        if stat_hint is not None:
            self._storage.unlink_if_same_inode(path, stat_hint.st_dev, stat_hint.st_ino, sync_parent=True)
            return
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            return
        self._storage.unlink_if_same_inode(path, st.st_dev, st.st_ino, sync_parent=True)

    def _read_item_unlocked(self, obligation_id: OperationId, *, ensure_durable: bool) -> ObligationRecord | None:
        res = self._cell(self._layout.obligation_item_dir(obligation_id), OBLIGATION_ITEM_MAX_BYTES).read_latest(
            ensure_durable=ensure_durable
        )
        if isinstance(res, storage.CellReadEmpty):
            return None
        if isinstance(res, storage.CellReadIndeterminate):
            _fail("obligation_item_indeterminate", res.reason)
        return ObligationRecord.from_cell_snapshot(res.snapshot)

    def _read_outbox_unlocked(self, *, ensure_durable: bool) -> ObligationOutboxSnapshot:
        res = self._cell(self._layout.obligation_outbox_dir, OBLIGATION_OUTBOX_MAX_BYTES).read_latest(
            ensure_durable=ensure_durable
        )
        if isinstance(res, storage.CellReadEmpty):
            return _empty_outbox()
        if isinstance(res, storage.CellReadIndeterminate):
            _fail("obligation_outbox_indeterminate", res.reason)
        return ObligationOutboxSnapshot.from_cell_snapshot(res.snapshot)

    def _read_page_unlocked(
        self, page_ref: str, *, expected_digest: Digest | None, ensure_durable: bool
    ) -> ObligationOutboxPage:
        safe_ref = _validate_page_ref(page_ref)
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
            _fail("corrupt_obligation_outbox_page", str(exc), cause=exc)
        header = _require_keys(raw, _PAGE_ENVELOPE_KEYS, "obligation_outbox_page")
        if type(header["items"]) is not list:
            _fail("corrupt_obligation_outbox_page", "items must be a list.")
        try:
            items = tuple(ObligationOutboxSlot.from_dict(item) for item in header["items"])
            return ObligationOutboxPage(header["page_index"], items, header["schema_version"])
        except (kernel.ValidationError, ValueError, TypeError) as exc:
            _fail("corrupt_obligation_outbox_page", str(exc), cause=exc)

    def _read_outbox_page_refs_unlocked(
        self, outbox: ObligationOutboxSnapshot, *, ensure_durable: bool
    ) -> tuple[ObligationOutboxPageRef, ...]:
        if outbox.pages_index_ref is None:
            return outbox.pages
        chunks: list[list[ObligationOutboxPageRef]] = []
        seen_refs: set[str] = set()
        page_ref: str | None = outbox.pages_index_ref.ref
        expected_digest: str = outbox.pages_index_ref.digest.value
        total_refs = 0
        while page_ref is not None:
            if page_ref in seen_refs:
                _fail("corrupt_obligation_outbox_index", f"Cycle detected in outbox index: {page_ref}.")
            seen_refs.add(page_ref)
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
                _fail("corrupt_obligation_outbox_index", str(exc), cause=exc)
            header = _require_keys(raw, _INDEX_ENVELOPE_KEYS, "obligation_outbox_index")
            if (
                kernel.require_strict_int(header["schema_version"], "schema_version")
                != OBLIGATION_OUTBOX_INDEX_SCHEMA_VERSION
                or type(header["items"]) is not list
            ):
                _fail("corrupt_obligation_outbox_index", f"Invalid outbox index header: {page_ref}.")
            refs = [ObligationOutboxPageRef.from_dict(item) for item in header["items"]]
            chunks.append(refs)
            total_refs += len(refs)
            prev_raw = header["prev_index_page"]
            if prev_raw is None:
                page_ref = None
                expected_digest = ""
            else:
                prev_meta = _require_keys(prev_raw, _PREV_INDEX_KEYS, "obligation_outbox_index.prev")
                try:
                    page_ref = _validate_page_ref(prev_meta["ref"])
                    expected_digest = Digest(prev_meta["digest"]).value
                except kernel.ValidationError as exc:
                    _fail("corrupt_obligation_outbox_index", str(exc), cause=exc)
        if total_refs != outbox.pages_index_ref.page_count or total_refs != outbox.page_count:
            _fail(
                "corrupt_obligation_outbox_index",
                f"Index page count mismatch: loaded {total_refs} != {outbox.pages_index_ref.page_count}.",
            )
        chunks.reverse()
        return tuple(ref for chunk in chunks for ref in chunk)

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

    def _write_outbox_pages(
        self, slots: Sequence[ObligationOutboxSlot], tx_id: TxId
    ) -> tuple[ObligationOutboxPageRef, ...]:
        if not slots:
            return ()
        budget = storage.PageBudget(
            max_items=OBLIGATION_OUTBOX_PAGE_MAX_ITEMS, max_bytes=OBLIGATION_OUTBOX_PAGE_MAX_BYTES
        )
        rows = [slot.to_dict() for slot in sorted(slots, key=lambda item: item.slot_position)]
        slices = storage.pack_pages(rows, budget=budget, header_overhead_bytes=_PAGE_HEADER_OVERHEAD_BYTES)
        pages_dir = self._layout.obligation_outbox_pages_dir
        staging_dir = self._staging.generation_dir()
        self._storage.ensure_directory(pages_dir, mode=0o755)
        self._storage.ensure_directory(staging_dir, mode=0o755)
        tx_hash = hashlib.sha256(tx_id.value.encode("utf-8")).hexdigest()[:16]
        refs: list[ObligationOutboxPageRef] = []
        for page_slice in slices:
            filename = f"p{page_slice.page_index:06d}.{tx_hash}.{secrets.token_hex(4)}.json"
            envelope = {
                "schema_version": OBLIGATION_OUTBOX_PAGE_SCHEMA_VERSION,
                "page_index": page_slice.page_index,
                "items": list(page_slice.items),
            }
            receipt = storage.write_immutable_page(
                pages_dir / filename, envelope, budget=budget, staging_dir=staging_dir
            )
            min_due = _format_utc(min(kernel.parse_utc_strict(item["due_at"]) for item in page_slice.items))
            refs.append(
                ObligationOutboxPageRef(
                    page_slice.page_index, f"pages/{filename}", receipt.item_count, min_due, Digest(receipt.sha256)
                )
            )
        return tuple(refs)

    def _publish_cell(
        self, cell: VersionedCasCell, expected_rev: int, payload: Mapping[str, Any], tx_id: TxId, inc: str | None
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
        if isinstance(outcome, (Lost, Unknown)):
            return outcome
        read_back = cell.read_version(outcome.proof.rev, ensure_durable=False)
        if isinstance(read_back, storage.CellReadPresent):
            return read_back.snapshot
        return Unknown(f"post_commit_read_failed:{read_back}", stage="verify_unknown")

    def _write_outbox_index_pages(
        self, page_refs: Sequence[ObligationOutboxPageRef], tx_id: TxId
    ) -> ObligationOutboxIndexRef:
        budget = storage.PageBudget(
            max_items=OBLIGATION_OUTBOX_PAGE_MAX_ITEMS, max_bytes=OBLIGATION_OUTBOX_PAGE_MAX_BYTES
        )
        slices = storage.pack_pages(
            [ref.to_dict() for ref in page_refs],
            budget=budget,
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
                pages_dir / filename, envelope, budget=budget, staging_dir=staging_dir
            )
            prev_meta = {"ref": f"pages/{filename}", "digest": receipt.sha256}
        assert prev_meta is not None
        return ObligationOutboxIndexRef(prev_meta["ref"], Digest(prev_meta["digest"]), len(page_refs))

    def _publish_outbox(
        self,
        current: ObligationOutboxSnapshot,
        slots: Sequence[ObligationOutboxSlot],
        tx_id: TxId,
        *,
        next_slot_position: int,
    ) -> ObligationOutboxSnapshot | Lost | Unknown:
        page_refs = self._write_outbox_pages(slots, tx_id)
        is_new = current.rev.value == 0
        queue_epoch = Incarnation(secrets.token_hex(16)) if is_new else current.queue_epoch
        cell_inc = queue_epoch if is_new else current.cell_incarnation
        sel_rev = Revision(1) if is_new else current.selection_revision.next()
        candidate = ObligationOutboxSnapshot(
            current.rev.next(),
            cell_inc,
            queue_epoch,
            sel_rev,
            len(slots),
            next_slot_position,
            len(page_refs),
            page_refs,
        )
        if page_refs and (
            len(page_refs) > OBLIGATION_OUTBOX_INLINE_MAX_PAGES
            or storage.encoded_json_size(candidate.to_payload()) > OBLIGATION_OUTBOX_HEAD_MAX_BYTES
        ):
            index_ref = self._write_outbox_index_pages(page_refs, tx_id)
            candidate = ObligationOutboxSnapshot(
                current.rev.next(),
                cell_inc,
                queue_epoch,
                sel_rev,
                len(slots),
                next_slot_position,
                len(page_refs),
                (),
                index_ref,
            )
        cell = self._cell(self._layout.obligation_outbox_dir, OBLIGATION_OUTBOX_MAX_BYTES)
        published = self._publish_cell(
            cell, current.rev.value, candidate.to_payload(), tx_id, None if is_new else current.cell_incarnation.value
        )
        if isinstance(published, (Lost, Unknown)):
            return published
        return replace(candidate, rev=Revision(published.rev), cell_incarnation=Incarnation(published.cell_incarnation))

    def _write_retirement_archive(self, record: ObligationRecord, tx_id: TxId) -> str:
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
            existing = _require_keys(
                self._storage.read_json_limited(
                    retired_path, max_bytes=OBLIGATION_RETIRED_MAX_BYTES, record_type="obligation_retired"
                ),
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
        return f"retired/{retired_name}"

    def _reconcile_pending_sync_locked(self, *, actor: VerifiedActor) -> bool:
        pending = self._read_pending_sync_unlocked()
        if pending is None:
            return False
        item = self._read_item_unlocked(pending.obligation_id, ensure_durable=True)
        _check_actor_for_item(actor, item=item, operation="reconcile_pending_sync")
        outbox = self._read_outbox_unlocked(ensure_durable=True)
        slots = list(self._read_all_slots_unlocked(outbox, ensure_durable=True))
        if item is not None:
            existing = next((slot for slot in slots if slot.obligation_id == item.obligation_id), None)
            if item.state in TERMINAL_OBLIGATION_STATES:
                self._write_retirement_archive(item, pending.tx_id)
                if existing is not None:
                    new_slots = [slot for slot in slots if slot.obligation_id != item.obligation_id]
                    pub = self._publish_outbox(
                        outbox, new_slots, pending.tx_id, next_slot_position=outbox.next_slot_position
                    )
                    if isinstance(pub, (Lost, Unknown)):
                        _fail("pending_sync_reconcile_failed", f"Failed to reconcile terminal outbox slot: {pub}")
            else:
                pos = existing.slot_position if existing is not None else outbox.next_slot_position
                desired = _make_slot(item, pos)
                if existing != desired:
                    new_slots = [desired if slot.obligation_id == item.obligation_id else slot for slot in slots]
                    next_pos = outbox.next_slot_position
                    if existing is None:
                        new_slots.append(desired)
                        next_pos += 1
                    pub = self._publish_outbox(outbox, new_slots, pending.tx_id, next_slot_position=next_pos)
                    if isinstance(pub, (Lost, Unknown)):
                        _fail("pending_sync_reconcile_failed", f"Failed to reconcile active outbox slot: {pub}")
        self._unlink_pending_sync_unlocked()
        return True

    def _execute_atomic_pair(
        self,
        *,
        operation: PendingSyncOperation,
        candidate: ObligationRecord,
        outbox: ObligationOutboxSnapshot,
        slots: Sequence[ObligationOutboxSlot],
        tx_id: TxId,
        expected_rev: int,
        expected_incarnation: str | None,
        next_slot_position: int,
        is_terminal: bool,
    ) -> ObligationStepOutcome:
        intent = _PendingSyncIntent(
            OBLIGATION_SCHEMA_FORMAT,
            candidate.obligation_id,
            tx_id,
            operation,
            candidate.rev.value,
            candidate.state,
            candidate.updated_at,
        )
        pending_stat = self._write_pending_sync_unlocked(intent)
        # Publish terminal item Cell before writing the immutable retirement archive.
        item_cell = self._cell(self._layout.obligation_item_dir(candidate.obligation_id), OBLIGATION_ITEM_MAX_BYTES)
        item_pub = self._publish_cell(item_cell, expected_rev, candidate.to_payload(), tx_id, expected_incarnation)
        fallback = None if expected_rev == 0 else replace(candidate, rev=Revision(expected_rev))
        if isinstance(item_pub, Lost):
            self._unlink_pending_sync_unlocked(pending_stat)
            return _cas_failure(item_pub, record=fallback, outbox_rev=outbox.rev)
        if isinstance(item_pub, Unknown):
            return _cas_failure(item_pub, record=fallback, outbox_rev=outbox.rev)
        saved = replace(candidate, rev=Revision(item_pub.rev), cell_incarnation=Incarnation(item_pub.cell_incarnation))
        retired_ref = self._write_retirement_archive(saved, tx_id) if is_terminal else None
        outbox_pub = self._publish_outbox(outbox, slots, tx_id, next_slot_position=next_slot_position)
        if isinstance(outbox_pub, (Lost, Unknown)):
            return _cas_failure(outbox_pub, record=saved, outbox_rev=None, retired_ref=retired_ref)
        self._unlink_pending_sync_unlocked(pending_stat)
        return ObligationStepOutcome("committed", saved, outbox_pub.rev, retired_ref)

    def reconcile_pending_sync(
        self,
        *,
        actor: VerifiedActor,
        mutation_fence: MutationFence | None = None,
    ) -> bool:
        """Recover any interrupted ``pending-sync.json`` operation under ``10(SH) -> 70(EX)``."""
        _require_actor(actor)
        _require_type("mutation_fence", mutation_fence, MutationFence, optional=True)
        with self._with_write_locks(mutation_fence):
            return self._reconcile_pending_sync_locked(actor=actor)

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
    ) -> ObligationSelection:
        """Select one due active obligation under ``10(SH) -> 70(SH, create=False)`` and release immediately."""
        now_dt = _require_utc_datetime("now_utc", now_utc)
        deferrals = _normalize_deferrals(local_deferrals)
        priorities, default_priority = _build_priority_lookup(local_order)
        kernel.require_strict_bool(draining_only, "draining_only")
        _require_type("target_obligation_id", target_obligation_id, OperationId, optional=True)

        with self._with_read_locks() as ready:
            if not ready:
                return ObligationSelection("empty", None, None, Revision(0), None)
            outbox = self._read_outbox_unlocked(ensure_durable=False)
            slots = self._effective_slots_readonly(outbox)
            if not slots:
                return ObligationSelection("empty", None, None, outbox.rev, None)
            due_candidates: list[tuple[int, datetime, int, ObligationOutboxSlot]] = []
            min_deferred: datetime | None = None
            for slot in slots:
                if (target_obligation_id is not None and slot.obligation_id != target_obligation_id) or (
                    draining_only and not slot.draining_eligible
                ):
                    continue
                effective_due = kernel.parse_utc_strict(slot.due_at)
                defer_until = deferrals.get(slot.obligation_id.value)
                if defer_until is not None and defer_until > effective_due:
                    effective_due = defer_until
                if effective_due > now_dt:
                    min_deferred = effective_due if min_deferred is None else min(min_deferred, effective_due)
                else:
                    prio = priorities.get(slot.obligation_id.value, default_priority)
                    due_candidates.append((prio, effective_due, slot.slot_position, slot))
            due_candidates.sort(key=lambda item: (item[0], item[1], item[2]))
            for _, _, _, slot in due_candidates:
                record = self._read_item_unlocked(slot.obligation_id, ensure_durable=False)
                if record is not None and record.state in ACTIVE_OBLIGATION_STATES:
                    return ObligationSelection("selected", record, slot, outbox.rev, record.key)
            if min_deferred is not None:
                return ObligationSelection("deferred_only", None, None, outbox.rev, None, _format_utc(min_deferred))
            return ObligationSelection("empty", None, None, outbox.rev, None)

    def commit_obligation_step(
        self,
        req: CommitObligationStepRequest,
        *,
        actor: VerifiedActor,
        mutation_fence: MutationFence | None = None,
    ) -> ObligationStepOutcome:
        """Commit one obligation step or terminal retirement crash-atomically under ``10(SH) -> 70(EX)``."""
        _require_type("req", req, CommitObligationStepRequest)
        has_advance = _check_commit_actor(actor, operation="commit_obligation_step")
        _require_type("mutation_fence", mutation_fence, MutationFence, optional=True)

        with self._with_write_locks(mutation_fence):
            self._reconcile_pending_sync_locked(actor=actor)
            outbox = self._read_outbox_unlocked(ensure_durable=True)
            current = self._read_item_unlocked(req.expected_key.obligation_id, ensure_durable=True)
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
            existing_slots = self._read_all_slots_unlocked(outbox, ensure_durable=True)
            next_pos = outbox.next_slot_position
            if is_terminal:
                new_slots = [slot for slot in existing_slots if slot.obligation_id != candidate.obligation_id]
            else:
                new_slots = [
                    _make_slot(candidate, slot.slot_position) if slot.obligation_id == candidate.obligation_id else slot
                    for slot in existing_slots
                ]
                if not any(slot.obligation_id == candidate.obligation_id for slot in existing_slots):
                    new_slots.append(_make_slot(candidate, next_pos))
                    next_pos += 1
            return self._execute_atomic_pair(
                operation="retire" if is_terminal else "advance",
                candidate=candidate,
                outbox=outbox,
                slots=new_slots,
                tx_id=req.tx_id,
                expected_rev=current.rev.value,
                expected_incarnation=current.cell_incarnation.value,
                next_slot_position=next_pos,
                is_terminal=is_terminal,
            )

    def confirm_outbox_tail(
        self,
        *,
        now_utc: datetime,
        checked_slot: ObligationKey | None = None,
        local_deferrals: Mapping[str, datetime] | None = None,
        local_machine_name: kernel.MachineName | str | None = None,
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
        indeterminate = OutboxTailProof(
            True, True, False, Revision(0), 0, 0, project_reason(ProjectReasonCode.TX_INDETERMINATE)
        )
        with self._with_read_locks() as ready:
            if not ready:
                return indeterminate
            try:
                outbox = self._read_outbox_unlocked(ensure_durable=False)
                if self._read_pending_sync_unlocked() is not None:
                    return OutboxTailProof(
                        True,
                        True,
                        False,
                        outbox.rev,
                        outbox.active_slot_count,
                        0,
                        project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
                    )
                slots = self._read_all_slots_unlocked(outbox, ensure_durable=False) if outbox.active_slot_count else ()
                outbox_after = self._read_outbox_unlocked(ensure_durable=False)
                pending_after = self._read_pending_sync_unlocked()
            except (storage.IoBoundaryViolationError, storage.ReadOnlyViolationError, storage.LockOrderViolationError):
                raise
            except kernel.FailClosedError:
                return indeterminate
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
            if checked_slot is not None:
                matched = next((slot for slot in slots if slot.obligation_id == checked_slot.obligation_id), None)
                rec = None if matched is None else self._read_item_unlocked(matched.obligation_id, ensure_durable=False)
                if matched is None or rec is None or not _key_matches(checked_slot, rec):
                    return OutboxTailProof(
                        True,
                        True,
                        False,
                        outbox.rev,
                        outbox.active_slot_count,
                        0,
                        project_reason(ProjectReasonCode.CAS_CONFLICT),
                    )
            has_due = False
            any_idle_blocking = False
            deferred_count = 0
            for slot in slots:
                slot_due_dt = kernel.parse_utc_strict(slot.due_at)
                defer_until = deferrals.get(slot.obligation_id.value)
                if defer_until is not None and defer_until > now_dt:
                    deferred_count += 1
                    any_idle_blocking = True
                elif _is_non_blocking_peer_slot(slot):
                    if local_machine is not None and slot.obligation_kind == "task_cleanup":
                        try:
                            cleanup_rec = self._read_item_unlocked(slot.obligation_id, ensure_durable=False)
                        except (
                            storage.IoBoundaryViolationError,
                            storage.ReadOnlyViolationError,
                            storage.LockOrderViolationError,
                        ):
                            raise
                        except kernel.FailClosedError:
                            return indeterminate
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
            return OutboxTailProof(has_due, any_idle_blocking, not slots, outbox.rev, len(slots), deferred_count)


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
    "OutboxTailProof",
    "PendingSyncOperation",
    "SharedObligationLockRank",
)
