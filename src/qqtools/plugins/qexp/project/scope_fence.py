"""Unified Format-7 ``ScopeFence`` store with object-local overflow paging.

Owns ``SharedScopeFenceLockRank.SCOPE_ROOT = 80`` and ``SCOPE_SHARD = 81``.
"""

from __future__ import annotations

import hashlib
import re
import secrets
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import IntEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal, NoReturn, get_args

from ..kernel import (
    ConflictError,
    Digest,
    ExpectedRevision,
    FailClosedError,
    Incarnation,
    ProjectId,
    Revision,
    ScopeKey,
    TxId,
    TxSubjectKind,
    ValidationError,
    VerifiedActor,
    format_utc_seconds,
    is_valid_utc_timestamp,
    require_bounded_utf8,
    require_strict_bool,
    require_strict_int,
)
from ..storage import (
    CellReadEmpty,
    CellReadIndeterminate,
    CellSnapshot,
    DurableStore,
    IoBoundaryViolationError,
    LockOrderViolationError,
    Lost,
    MutationFence,
    PageBudget,
    ReadOnlyViolationError,
    StagingArea,
    StorageError,
    StrictJsonError,
    Unknown,
    VersionedCasCell,
    canonical_json_digest,
    encoded_json_size,
    fenced_mutations,
    pack_pages,
    read_immutable_page,
    require_mapping_exact_keys,
    write_immutable_page,
)
from ._common import PAGES_REF_RE as _PAGE_REF_PATTERN
from ._common import normalize_utc as _format_utc_input
from .events import ProjectReasonCode, project_reason
from .layout import SCOPE_FENCE_MAX_BYTES, SCOPE_PAGE_MAX_BYTES, ProjectLayout
from .locks import LockKey, LockSpec, ProjectLockManager, sort_lock_specs

ScopeDomain = Literal["ready", "observation", "dependency"]
ScopeEntityKind = Literal["task", "group", "submission", "dependency", "gather", "catalog"]
SCOPE_FENCE_SCHEMA_VERSION: Final = 1
SCOPE_PENDING_MAX_ITEMS: Final = 32
SCOPE_PENDING_MAX_BYTES: Final = 4_096
SCOPE_PAGE_MAX_ITEMS: Final = 64

_OVERFLOW_HEADER_OVERHEAD_BYTES: Final = 512
_EMPTY_KEYS: Final[frozenset[str]] = frozenset()
_ENTITY_KINDS: Final = frozenset(get_args(ScopeEntityKind))
_DOMAINS: Final = frozenset(get_args(ScopeDomain))
_META_DIGEST_KEYS: Final = frozenset({"group_epoch_digest", "owner_keys_digest"})
_META_ALLOWED_KEYS: Final = _META_DIGEST_KEYS | {"covered_graph_rev", "gather_rev"}
_INTENT_SHARED_FIELDS: Final = (
    "entity_kind",
    "subject_kind",
    "subject_id",
    "min_source_rev",
    "expected_graph_rev",
    "op_kind",
    "permanent_delete",
)
_INTENT_ALL_FIELDS: Final = (*_INTENT_SHARED_FIELDS, "registered_at")
_INTENT_REQUIRED_KEYS: Final = frozenset(_INTENT_ALL_FIELDS) - {"expected_graph_rev"}
_PAYLOAD_KEYS: Final = frozenset(
    {
        "schema_version",
        "project_id",
        "domain",
        "scope_key",
        "scope_incarnation",
        "covered_rev",
        "view_root",
        "view_root_digest",
        "domain_meta",
        "pending",
        "overflow_root_ref",
        "overflow_count",
        "updated_at",
    }
)
_OVERFLOW_ROOT_KEYS: Final = frozenset({"page_ref", "digest", "page_count"})
_OVERFLOW_PAGE_KEYS: Final = frozenset({"schema_version", "scope_key", "prev_page", "items"})
_PREV_PAGE_KEYS: Final = frozenset({"page_ref", "digest"})
_EVIDENCE_KEYS: Final = frozenset(
    {
        "scope_key",
        "exists",
        "scope_incarnation",
        "cell_incarnation",
        "rev",
        "covered_rev",
        "view_root",
        "view_root_digest",
        "domain_meta_digest",
        "pending_count",
        "pending_digest",
    }
)
_ROOT_RANK_SCOPES: Final = frozenset({"ready:catalog", "dep:graph"})


class SharedScopeFenceLockRank(IntEnum):
    """Shared lock ranks owned exclusively by ``project/scope_fence.py``."""

    SCOPE_ROOT = 80
    SCOPE_SHARD = 81


def _raise_fail_closed(
    message: str,
    *,
    code: str = "corrupt_scope_fence",
    cause: BaseException | None = None,
    reason: Any = None,
) -> NoReturn:
    raise FailClosedError(code, message, reason=reason) from cause


def _require_type(
    name: str,
    value: object,
    expected_type: type[Any],
    *,
    optional: bool = False,
    error_cls: type[Exception] = ValidationError,
) -> None:
    if optional and value is None:
        return
    if type(value) is not expected_type:
        raise error_cls(f"invalid_{name}", f"{name} must be {expected_type.__name__}.")


def _require_exact_keys(
    data: object,
    required: frozenset[str],
    *,
    optional: frozenset[str] = _EMPTY_KEYS,
    record_type: str = "scope_fence",
) -> Mapping[str, Any]:
    try:
        return require_mapping_exact_keys(data, required, optional=optional, record_type=record_type)
    except StrictJsonError as exc:
        _raise_fail_closed(str(exc), cause=exc)


def scope_domain(scope_key: ScopeKey) -> ScopeDomain:
    """Return the logical domain owning ``scope_key``."""
    _require_type("scope_key", scope_key, ScopeKey)
    value = scope_key.value
    if value.startswith("ready:"):
        return "ready"
    if value.startswith("obs:"):
        return "observation"
    return "dependency"


def scope_lock_rank(scope_key: ScopeKey) -> SharedScopeFenceLockRank:
    """Return the shared lock rank owning ``scope_key``."""
    _require_type("scope_key", scope_key, ScopeKey)
    if scope_key.value in _ROOT_RANK_SCOPES:
        return SharedScopeFenceLockRank.SCOPE_ROOT
    return SharedScopeFenceLockRank.SCOPE_SHARD


def _validate_view_root(
    scope_key: ScopeKey,
    view_root: str | None,
    view_root_digest: Digest | None,
    *,
    error_cls: type[Exception] = ValidationError,
) -> None:
    if view_root is not None:
        if (
            type(view_root) is not str
            or not view_root
            or "\x00" in view_root
            or view_root[0] == "/"
            or ".." in view_root.split("/")
        ):
            raise error_cls("invalid_view_root", f"Invalid view_root: {view_root!r}.")
    _require_type("view_root_digest", view_root_digest, Digest, optional=True, error_cls=error_cls)
    forbids_view = scope_key.value in _ROOT_RANK_SCOPES or scope_key.value.startswith("ready:gather.")
    if forbids_view and (view_root is not None or view_root_digest is not None):
        raise error_cls("view_root_forbidden", f"{scope_key.value} forbids view_root.")
    if view_root is None and view_root_digest is not None:
        raise error_cls("view_root_digest_without_root", "view_root_digest requires view_root.")


def _validate_domain_meta(
    raw: Mapping[str, Any] | None,
    *,
    error_cls: type[Exception] = ValidationError,
) -> MappingProxyType[str, Any]:
    if raw is None:
        return MappingProxyType({})
    if not isinstance(raw, Mapping):
        raise error_cls("invalid_domain_meta", "domain_meta must be a mapping.")
    parsed = _require_exact_keys(raw, _EMPTY_KEYS, optional=_META_ALLOWED_KEYS, record_type="domain_meta")
    normalized: dict[str, Any] = {}
    try:
        for key, value in parsed.items():
            if key in _META_DIGEST_KEYS:
                normalized[key] = Digest(value).value
            else:
                normalized[key] = require_strict_int(value, key, min_value=0)
    except ValidationError as exc:
        raise error_cls("invalid_domain_meta", str(exc)) from exc
    return MappingProxyType(normalized)


def _validate_page_ref(raw: object, *, error_cls: type[Exception] = ValidationError) -> str:
    if type(raw) is not str or _PAGE_REF_PATTERN.fullmatch(raw) is None or ".." in raw:
        raise error_cls("invalid_scope_page_ref", f"Invalid page_ref: {raw!r}.")
    return raw


def _validate_sequence(name: str, values: Sequence[Any], expected_type: type[Any]) -> tuple[Any, ...]:
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Sequence):
        raise ValidationError(f"invalid_{name}", f"Expected {expected_type.__name__} sequence.")
    items = tuple(values)
    for item in items:
        _require_type(name, item, expected_type)
    return items


def _validate_mutation_fence(mutation_fence: MutationFence | None) -> None:
    _require_type("mutation_fence", mutation_fence, MutationFence, optional=True)


def _validate_intent_fields(obj: PendingTxIntent | ScopeTouch) -> None:
    if type(obj.entity_kind) is not str or obj.entity_kind not in _ENTITY_KINDS:
        raise ValidationError("invalid_entity_kind", f"Invalid entity_kind: {obj.entity_kind!r}.")
    _require_type("subject_kind", obj.subject_kind, TxSubjectKind, optional=True)
    require_bounded_utf8(obj.subject_id, "subject_id", max_bytes=256)
    require_bounded_utf8(obj.op_kind, "op_kind", max_bytes=128)
    require_strict_int(obj.min_source_rev, "min_source_rev", min_value=0)
    if obj.expected_graph_rev is not None:
        require_strict_int(obj.expected_graph_rev, "expected_graph_rev", min_value=0)
    require_strict_bool(obj.permanent_delete, "permanent_delete")


def _validate_scope_request(req: ClearScopeTxRequest | CommitScopeRebuildRequest) -> None:
    _require_type("scope_key", req.scope_key, ScopeKey)
    _require_type("expected_rev", req.expected_rev, ExpectedRevision)
    _require_type("tx_id", req.tx_id, TxId)
    object.__setattr__(req, "clear_tx_ids", _validate_sequence("clear_tx_ids", req.clear_tx_ids, TxId))


def _intent_semantics(obj: PendingTxIntent | ScopeTouch) -> tuple[Any, ...]:
    return (
        obj.entity_kind,
        obj.subject_kind,
        obj.subject_id,
        obj.min_source_rev,
        obj.expected_graph_rev,
        obj.op_kind,
        obj.permanent_delete,
    )


def _coalesce_touches(touches: Sequence[ScopeTouch], tx_id: TxId) -> tuple[ScopeTouch, ...]:
    """Validate duplicate ``(scope_key, tx_id)`` touches and coalesce identical entries."""
    coalesced: dict[ScopeKey, ScopeTouch] = {}
    for touch in touches:
        existing = coalesced.get(touch.scope_key)
        if existing is None:
            coalesced[touch.scope_key] = touch
            continue
        same_semantics = _intent_semantics(existing) == _intent_semantics(touch)
        same_meta = dict(existing.domain_meta_updates or {}) == dict(touch.domain_meta_updates or {})
        if not (same_semantics and same_meta):
            raise ConflictError(
                "scope_tx_intent_conflict",
                f"Conflicting duplicate touch for ({touch.scope_key.value}, {tx_id.value}).",
            )
    return tuple(coalesced.values())


def _hot_pending_bytes(hot: Mapping[str, PendingTxIntent]) -> int:
    return encoded_json_size({tx_key: intent.to_dict() for tx_key, intent in hot.items()})


def _split_hot_and_overflow(
    intents: Sequence[PendingTxIntent],
) -> tuple[dict[str, PendingTxIntent], list[PendingTxIntent]]:
    hot: dict[str, PendingTxIntent] = {}
    overflow: list[PendingTxIntent] = []
    for intent in sorted(intents, key=lambda item: (item.registered_at, item.tx_id.value)):
        hot[intent.tx_id.value] = intent
        while hot and (len(hot) > SCOPE_PENDING_MAX_ITEMS or _hot_pending_bytes(hot) > SCOPE_PENDING_MAX_BYTES):
            oldest_key = min(hot, key=lambda key: (hot[key].registered_at, key))
            overflow.append(hot.pop(oldest_key))
    return hot, overflow


@dataclass(frozen=True, slots=True)
class PendingTxIntent:
    """In-flight transaction intent stored in a Format-7 ``ScopeFence``."""

    tx_id: TxId
    entity_kind: ScopeEntityKind
    subject_kind: TxSubjectKind | None
    subject_id: str
    min_source_rev: int
    expected_graph_rev: int | None
    op_kind: str
    permanent_delete: bool
    registered_at: str

    def __post_init__(self) -> None:
        _require_type("tx_id", self.tx_id, TxId)
        _validate_intent_fields(self)
        if not is_valid_utc_timestamp(self.registered_at):
            raise ValidationError("invalid_registered_at", f"Invalid UTC timestamp: {self.registered_at!r}.")

    def to_dict(self) -> dict[str, Any]:
        payload = {field: getattr(self, field) for field in _INTENT_ALL_FIELDS}
        payload["subject_kind"] = None if self.subject_kind is None else self.subject_kind.value
        return payload

    @classmethod
    def from_dict(cls, tx_raw: str, data: object) -> PendingTxIntent:
        parsed = _require_exact_keys(
            data,
            _INTENT_REQUIRED_KEYS,
            optional=frozenset({"expected_graph_rev"}),
            record_type="pending",
        )
        try:
            subject_raw = parsed["subject_kind"]
            if subject_raw is not None and type(subject_raw) is not str:
                raise ValidationError("invalid_subject_kind", "Expected str or None.")
            kwargs = {field: parsed.get(field) for field in _INTENT_ALL_FIELDS if field != "subject_kind"}
            kwargs["tx_id"] = TxId(tx_raw)
            kwargs["subject_kind"] = None if subject_raw is None else TxSubjectKind(subject_raw)
            return cls(**kwargs)
        except (ValidationError, ValueError, KeyError) as exc:
            _raise_fail_closed(f"Invalid pending intent {tx_raw!r}: {exc}", cause=exc)


@dataclass(frozen=True, slots=True)
class ScopeOverflowRoot:
    """Head pointer to the object-local linked overflow page chain."""

    page_ref: str
    digest: Digest
    page_count: int

    def __post_init__(self) -> None:
        _validate_page_ref(self.page_ref)
        _require_type("digest", self.digest, Digest)
        require_strict_int(self.page_count, "page_count", min_value=1)

    def to_dict(self) -> dict[str, Any]:
        return {"page_ref": self.page_ref, "digest": self.digest.value, "page_count": self.page_count}

    @classmethod
    def from_dict(cls, data: object) -> ScopeOverflowRoot:
        parsed = _require_exact_keys(data, _OVERFLOW_ROOT_KEYS, record_type="overflow_root_ref")
        try:
            return cls(
                page_ref=_validate_page_ref(parsed["page_ref"], error_cls=FailClosedError),
                digest=Digest(parsed["digest"]),
                page_count=parsed["page_count"],
            )
        except (ValidationError, FailClosedError) as exc:
            _raise_fail_closed(str(exc), cause=exc)


@dataclass(frozen=True, slots=True)
class ScopeTouch:
    """Pre-write touch request describing a scope affected by an in-flight transaction."""

    scope_key: ScopeKey
    entity_kind: ScopeEntityKind
    subject_id: str
    min_source_rev: int
    op_kind: str
    subject_kind: TxSubjectKind | None = None
    expected_graph_rev: int | None = None
    permanent_delete: bool = False
    domain_meta_updates: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        _require_type("scope_key", self.scope_key, ScopeKey)
        _validate_intent_fields(self)
        if self.domain_meta_updates is not None:
            object.__setattr__(self, "domain_meta_updates", _validate_domain_meta(self.domain_meta_updates))


@dataclass(frozen=True, slots=True)
class ScopeFenceSnapshot:
    """Validated snapshot of a Format-7 ``ScopeFence`` cell."""

    rev: Revision
    cell_incarnation: Incarnation
    schema_version: int
    project_id: ProjectId
    domain: ScopeDomain
    scope_key: ScopeKey
    scope_incarnation: Incarnation
    covered_rev: int
    view_root: str | None
    view_root_digest: Digest | None
    domain_meta: Mapping[str, Any]
    pending: Mapping[str, PendingTxIntent]
    overflow_root_ref: ScopeOverflowRoot | None
    overflow_count: int
    updated_at: str
    retained_version_count: int | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        _require_type("rev", self.rev, Revision)
        _require_type("cell_incarnation", self.cell_incarnation, Incarnation)
        _require_type("scope_incarnation", self.scope_incarnation, Incarnation)
        _require_type("project_id", self.project_id, ProjectId)
        _require_type("scope_key", self.scope_key, ScopeKey)
        if self.rev.value < 1:
            raise ValidationError("invalid_revision", "rev must be >= 1.")
        try:
            schema_ver = require_strict_int(self.schema_version, "schema_version", min_value=1)
            covered_rev = require_strict_int(self.covered_rev, "covered_rev", min_value=0)
            overflow_count = require_strict_int(self.overflow_count, "overflow_count", min_value=0)
        except ValidationError as exc:
            _raise_fail_closed(str(exc), cause=exc)
        if schema_ver != SCOPE_FENCE_SCHEMA_VERSION:
            _raise_fail_closed(f"Unsupported schema_version: {schema_ver}.")
        if self.domain not in _DOMAINS or self.domain != scope_domain(self.scope_key):
            _raise_fail_closed(f"Domain mismatch for scope {self.scope_key.value}.")
        if covered_rev > self.rev.value:
            _raise_fail_closed(f"covered_rev ({covered_rev}) exceeds rev ({self.rev.value}).")
        _validate_view_root(self.scope_key, self.view_root, self.view_root_digest, error_cls=FailClosedError)
        _require_type(
            "overflow_root_ref",
            self.overflow_root_ref,
            ScopeOverflowRoot,
            optional=True,
            error_cls=FailClosedError,
        )
        if (overflow_count == 0) != (self.overflow_root_ref is None):
            _raise_fail_closed(f"overflow_count ({overflow_count}) contradicts overflow_root_ref.")
        if not is_valid_utc_timestamp(self.updated_at):
            _raise_fail_closed(f"Invalid UTC timestamp: {self.updated_at!r}.")
        copied_pending = dict(self.pending)
        if any(
            type(intent) is not PendingTxIntent or tx_key != intent.tx_id.value
            for tx_key, intent in copied_pending.items()
        ):
            _raise_fail_closed("Invalid pending entry.")
        if (
            len(copied_pending) > SCOPE_PENDING_MAX_ITEMS
            or _hot_pending_bytes(copied_pending) > SCOPE_PENDING_MAX_BYTES
        ):
            _raise_fail_closed("Hot pending exceeds 32 items / 4096 bytes.")
        object.__setattr__(self, "domain_meta", _validate_domain_meta(self.domain_meta, error_cls=FailClosedError))
        object.__setattr__(self, "pending", MappingProxyType(copied_pending))

    @property
    def pending_empty(self) -> bool:
        return not self.pending and self.overflow_count == 0 and self.overflow_root_ref is None

    def to_payload(self) -> dict[str, Any]:
        payload = {key: getattr(self, key) for key in _PAYLOAD_KEYS}
        payload["project_id"] = self.project_id.value
        payload["scope_key"] = self.scope_key.value
        payload["scope_incarnation"] = self.scope_incarnation.value
        payload["view_root_digest"] = None if self.view_root_digest is None else self.view_root_digest.value
        payload["domain_meta"] = dict(self.domain_meta)
        payload["pending"] = {tx_key: intent.to_dict() for tx_key, intent in sorted(self.pending.items())}
        payload["overflow_root_ref"] = None if self.overflow_root_ref is None else self.overflow_root_ref.to_dict()
        return payload

    @classmethod
    def from_cell_snapshot(
        cls,
        cell_snapshot: CellSnapshot,
        *,
        retained_version_count: int | None = None,
    ) -> ScopeFenceSnapshot:
        parsed = _require_exact_keys(cell_snapshot.payload, _PAYLOAD_KEYS, record_type="scope_fence.payload")
        if not isinstance(parsed["pending"], Mapping):
            _raise_fail_closed("pending must be a JSON object.")
        try:
            view_digest_raw = parsed["view_root_digest"]
            overflow_root_raw = parsed["overflow_root_ref"]
            kwargs: dict[str, Any] = dict(parsed)
            kwargs["rev"] = Revision(cell_snapshot.rev)
            kwargs["cell_incarnation"] = Incarnation(cell_snapshot.cell_incarnation)
            kwargs["project_id"] = ProjectId(parsed["project_id"])
            kwargs["scope_key"] = ScopeKey(parsed["scope_key"])
            kwargs["scope_incarnation"] = Incarnation(parsed["scope_incarnation"])
            kwargs["view_root_digest"] = None if view_digest_raw is None else Digest(view_digest_raw)
            kwargs["pending"] = {
                tx_key: PendingTxIntent.from_dict(tx_key, raw_intent)
                for tx_key, raw_intent in parsed["pending"].items()
            }
            kwargs["overflow_root_ref"] = (
                None if overflow_root_raw is None else ScopeOverflowRoot.from_dict(overflow_root_raw)
            )
            kwargs["retained_version_count"] = retained_version_count
            return cls(**kwargs)
        except FailClosedError:
            raise
        except (ValidationError, TypeError) as exc:
            _raise_fail_closed(str(exc), cause=exc)


@dataclass(frozen=True, slots=True)
class ScopeVectorSnapshot:
    """Consistent read result mapping requested ``ScopeKey`` entries to snapshots."""

    entries: Mapping[ScopeKey, ScopeFenceSnapshot | None]

    def __post_init__(self) -> None:
        if not isinstance(self.entries, Mapping):
            raise ValidationError("invalid_scope_vector", "entries must be a Mapping.")
        for scope_key, snapshot in self.entries.items():
            _require_type("scope_key", scope_key, ScopeKey)
            _require_type("snapshot", snapshot, ScopeFenceSnapshot, optional=True)
            if snapshot is not None and snapshot.scope_key != scope_key:
                raise ValidationError("scope_vector_mismatch", f"Snapshot mismatch for {scope_key.value!r}.")
        object.__setattr__(self, "entries", MappingProxyType(dict(self.entries)))

    def get(self, scope_key: ScopeKey) -> ScopeFenceSnapshot | None:
        return self.entries.get(scope_key)


def _compute_pending_digest(intents: Sequence[PendingTxIntent], *, already_sorted: bool = False) -> Digest:
    ordered = intents if already_sorted else sorted(intents, key=lambda item: (item.registered_at, item.tx_id.value))
    rows = [{"tx_id": intent.tx_id.value, **intent.to_dict()} for intent in ordered]
    return Digest(canonical_json_digest(rows))


@dataclass(frozen=True, slots=True)
class ScopeEvidence:
    """Fixed-size evidence snapshot of one ``ScopeFence`` cell and its pending intents.

    Safe to persist inside bounded scan cursors and compare across lock release/reacquire
    boundaries. Detects incarnation changes, revision bumps, metadata/view changes, and
    any added, removed, modified, or still-unresolved pending intents.
    """

    scope_key: ScopeKey
    exists: bool
    scope_incarnation: Incarnation | None
    cell_incarnation: Incarnation | None
    rev: int
    covered_rev: int
    view_root: str | None
    view_root_digest: Digest | None
    domain_meta_digest: Digest
    pending_count: int
    pending_digest: Digest

    def __post_init__(self) -> None:
        _require_type("scope_key", self.scope_key, ScopeKey)
        require_strict_bool(self.exists, "exists")
        _require_type("scope_incarnation", self.scope_incarnation, Incarnation, optional=True)
        _require_type("cell_incarnation", self.cell_incarnation, Incarnation, optional=True)
        require_strict_int(self.rev, "rev", min_value=0)
        require_strict_int(self.covered_rev, "covered_rev", min_value=0)
        if self.covered_rev > self.rev:
            raise ValidationError("invalid_covered_rev", f"covered_rev ({self.covered_rev}) > rev ({self.rev}).")
        _validate_view_root(self.scope_key, self.view_root, self.view_root_digest)
        _require_type("domain_meta_digest", self.domain_meta_digest, Digest)
        require_strict_int(self.pending_count, "pending_count", min_value=0)
        _require_type("pending_digest", self.pending_digest, Digest)
        if self.exists:
            if self.rev < 1 or self.scope_incarnation is None or self.cell_incarnation is None:
                raise ValidationError(
                    "invalid_scope_evidence",
                    f"Existing scope {self.scope_key.value!r} requires rev >= 1 and incarnations.",
                )
        elif self.rev != 0 or self.scope_incarnation is not None or self.cell_incarnation is not None:
            raise ValidationError(
                "invalid_scope_evidence",
                f"Missing scope {self.scope_key.value!r} must have rev=0 and no incarnations.",
            )

    @property
    def pending_empty(self) -> bool:
        """Return ``True`` iff no hot or overflow pending intents exist."""
        return self.pending_count == 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize to canonical JSON-compatible mapping."""
        return {
            "scope_key": self.scope_key.value,
            "exists": self.exists,
            "scope_incarnation": None if self.scope_incarnation is None else self.scope_incarnation.value,
            "cell_incarnation": None if self.cell_incarnation is None else self.cell_incarnation.value,
            "rev": self.rev,
            "covered_rev": self.covered_rev,
            "view_root": self.view_root,
            "view_root_digest": None if self.view_root_digest is None else self.view_root_digest.value,
            "domain_meta_digest": self.domain_meta_digest.value,
            "pending_count": self.pending_count,
            "pending_digest": self.pending_digest.value,
        }

    def digest(self) -> Digest:
        """Return a canonical SHA-256 digest binding every field of this evidence."""
        return Digest(canonical_json_digest(self.to_dict()))

    @classmethod
    def from_dict(cls, raw: object) -> ScopeEvidence:
        """Strictly deserialize a ``ScopeEvidence`` mapping."""
        parsed = _require_exact_keys(raw, _EVIDENCE_KEYS, record_type="scope_evidence")
        try:
            return cls(
                scope_key=ScopeKey(parsed["scope_key"]),
                exists=parsed["exists"],
                scope_incarnation=None
                if parsed["scope_incarnation"] is None
                else Incarnation(parsed["scope_incarnation"]),
                cell_incarnation=None
                if parsed["cell_incarnation"] is None
                else Incarnation(parsed["cell_incarnation"]),
                rev=parsed["rev"],
                covered_rev=parsed["covered_rev"],
                view_root=parsed["view_root"],
                view_root_digest=None if parsed["view_root_digest"] is None else Digest(parsed["view_root_digest"]),
                domain_meta_digest=Digest(parsed["domain_meta_digest"]),
                pending_count=parsed["pending_count"],
                pending_digest=Digest(parsed["pending_digest"]),
            )
        except ValidationError as exc:
            _raise_fail_closed(f"Invalid scope evidence: {exc}", code="corrupt_scope_evidence", cause=exc)


def build_scope_evidence(
    scope_key: ScopeKey,
    snapshot: ScopeFenceSnapshot | None,
    pending_intents: Sequence[PendingTxIntent] = (),
    *,
    _already_sorted: bool = False,
) -> ScopeEvidence:
    """Build a fixed-size ``ScopeEvidence`` from a snapshot and its full pending intents."""
    _require_type("scope_key", scope_key, ScopeKey)
    _require_type("snapshot", snapshot, ScopeFenceSnapshot, optional=True)
    if snapshot is None:
        return ScopeEvidence(
            scope_key=scope_key,
            exists=False,
            scope_incarnation=None,
            cell_incarnation=None,
            rev=0,
            covered_rev=0,
            view_root=None,
            view_root_digest=None,
            domain_meta_digest=Digest(canonical_json_digest({})),
            pending_count=0,
            pending_digest=_compute_pending_digest((), already_sorted=True),
        )
    if snapshot.scope_key != scope_key:
        raise ValidationError("scope_evidence_mismatch", f"Snapshot mismatch for {scope_key.value!r}.")
    intents = tuple(pending_intents)
    for item in intents:
        _require_type("pending_intents", item, PendingTxIntent)
    expected_count = len(snapshot.pending) + snapshot.overflow_count
    if len(intents) != expected_count:
        raise ValidationError(
            "incomplete_pending_evidence",
            f"Scope {scope_key.value!r} requires {expected_count} pending intents, got {len(intents)}.",
        )
    if snapshot.pending:
        by_tx = {item.tx_id.value: item for item in intents}
        for tx_key, hot_intent in snapshot.pending.items():
            if by_tx.get(tx_key) != hot_intent:
                raise ValidationError(
                    "inconsistent_pending_evidence",
                    f"Hot pending intent {tx_key!r} missing or mismatched for scope {scope_key.value!r}.",
                )
    return ScopeEvidence(
        scope_key=scope_key,
        exists=True,
        scope_incarnation=snapshot.scope_incarnation,
        cell_incarnation=snapshot.cell_incarnation,
        rev=snapshot.rev.value,
        covered_rev=snapshot.covered_rev,
        view_root=snapshot.view_root,
        view_root_digest=snapshot.view_root_digest,
        domain_meta_digest=Digest(canonical_json_digest(dict(snapshot.domain_meta))),
        pending_count=len(intents),
        pending_digest=_compute_pending_digest(intents, already_sorted=_already_sorted),
    )


@dataclass(frozen=True, slots=True)
class ClearScopeTxRequest:
    """Request to clear completed transaction intents and optionally advance view metadata."""

    scope_key: ScopeKey
    expected_rev: ExpectedRevision
    tx_id: TxId
    clear_tx_ids: tuple[TxId, ...]
    covered_rev: int | None = None
    view_root: str | None = None
    view_root_digest: Digest | None = None
    update_view: bool = False
    domain_meta_updates: Mapping[str, Any] | None = None
    clear_domain_meta_keys: tuple[str, ...] = ()
    updated_at: datetime | str | None = None

    def __post_init__(self) -> None:
        _validate_scope_request(self)
        if self.covered_rev is not None:
            require_strict_int(self.covered_rev, "covered_rev", min_value=0)
        require_strict_bool(self.update_view, "update_view")
        if self.update_view or self.view_root is not None or self.view_root_digest is not None:
            _validate_view_root(self.scope_key, self.view_root, self.view_root_digest)
        if self.domain_meta_updates is not None:
            object.__setattr__(self, "domain_meta_updates", _validate_domain_meta(self.domain_meta_updates))
        if isinstance(self.clear_domain_meta_keys, (str, bytes, bytearray)) or not isinstance(
            self.clear_domain_meta_keys, Sequence
        ):
            raise ValidationError("invalid_clear_domain_meta_keys", "clear_domain_meta_keys must be a sequence of str.")
        clear_keys = tuple(self.clear_domain_meta_keys)
        for key in clear_keys:
            if type(key) is not str or key not in _META_ALLOWED_KEYS:
                raise ValidationError("invalid_clear_domain_meta_keys", f"Unknown domain_meta key: {key!r}.")
        object.__setattr__(self, "clear_domain_meta_keys", clear_keys)


@dataclass(frozen=True, slots=True)
class CommitScopeRebuildRequest:
    """Request to commit a rebuilt scope view and clear only explicitly proven ``clear_tx_ids``."""

    scope_key: ScopeKey
    expected_rev: ExpectedRevision
    tx_id: TxId
    covered_rev: int
    view_root: str | None = None
    view_root_digest: Digest | None = None
    scope_incarnation: Incarnation | None = None
    domain_meta: Mapping[str, Any] | None = None
    clear_tx_ids: tuple[TxId, ...] = ()
    updated_at: datetime | str | None = None

    def __post_init__(self) -> None:
        _validate_scope_request(self)
        _require_type("scope_incarnation", self.scope_incarnation, Incarnation, optional=True)
        require_strict_int(self.covered_rev, "covered_rev", min_value=0)
        _validate_view_root(self.scope_key, self.view_root, self.view_root_digest)
        if self.domain_meta is not None:
            object.__setattr__(self, "domain_meta", _validate_domain_meta(self.domain_meta))


@dataclass(frozen=True, slots=True)
class BumpScopeFencesRequest:
    """Batch request to acquire scope locks in rank order and mark pending pre-write intents."""

    touches: tuple[ScopeTouch, ...]
    tx_id: TxId
    updated_at: datetime | str | None = None

    def __post_init__(self) -> None:
        _require_type("tx_id", self.tx_id, TxId)
        object.__setattr__(self, "touches", _validate_sequence("touches", self.touches, ScopeTouch))


@dataclass(frozen=True, slots=True)
class _PreparedMarkPending:
    touch: ScopeTouch
    current: ScopeFenceSnapshot | None
    intent: PendingTxIntent
    hot: Mapping[str, PendingTxIntent]
    evicted: tuple[PendingTxIntent, ...]
    domain_meta: Mapping[str, Any]
    updated_at: str
    is_noop: bool = False


class ScopeFenceStore:
    """Cell-backed Format-7 ``ScopeFence`` store with object-local overflow pages."""

    def __init__(
        self,
        layout: ProjectLayout | Path,
        *,
        project_id: ProjectId | str,
        storage: DurableStore | None = None,
        locks: ProjectLockManager | None = None,
        staging: StagingArea | None = None,
    ) -> None:
        self._layout = layout if type(layout) is ProjectLayout else ProjectLayout(layout)
        self._project_id = project_id if type(project_id) is ProjectId else ProjectId(project_id)
        self._storage = storage if storage is not None else DurableStore()
        self._locks = locks if locks is not None else ProjectLockManager(self._layout)
        self._staging = staging if staging is not None else StagingArea(self._layout.tmp_dir, "project", "scope-fence")

    def _cell(self, scope_key: ScopeKey) -> VersionedCasCell:
        return VersionedCasCell(
            self._layout.scope_dir(scope_key),
            self._staging,
            max_bytes=SCOPE_FENCE_MAX_BYTES,
            lock_key=self._locks.scope_key(scope_key),
        )

    def _is_shared_lock_held(self, path: Path) -> bool:
        target = str(path)
        return any(
            held_key.domain == "shared" and held_key.canonical_path == target
            for held_key, _ in self._locks.held_locks()
        )

    def _assert_write_locks_held(self, scope_key: ScopeKey) -> None:
        self._locks.assert_held(self._locks.schema_key(), min_mode="shared")
        self._locks.assert_held(self._locks.scope_key(scope_key), min_mode="exclusive")

    def _validate_pre_held_order(self, lock_keys: Sequence[LockKey]) -> None:
        held = self._locks.held_locks()
        if not held or not lock_keys:
            return
        if any(held_key.domain != "shared" for held_key, _ in held):
            raise LockOrderViolationError("cross_domain_lock_forbidden: non-shared lock held during scope vector read.")
        held_by_path = {held_key.canonical_path: held_key.rank for held_key, _ in held}
        top_key = held[-1][0]
        top_order = (top_key.rank, top_key.canonical_path)
        for key in sorted(lock_keys, key=lambda item: (item.rank, item.canonical_path)):
            canonical = key.canonical_path
            if canonical in held_by_path:
                if held_by_path[canonical] != key.rank:
                    raise LockOrderViolationError(
                        f"inconsistent_rank_for_path: held {held_by_path[canonical]}, requested {key.rank} ({canonical})"
                    )
                continue
            if (key.rank, canonical) <= top_order:
                raise LockOrderViolationError(
                    f"lock_order_inversion: held ({top_key.rank}, {top_key.canonical_path}), "
                    f"requested ({key.rank}, {canonical})"
                )

    def _read_cell(
        self,
        scope_key: ScopeKey,
        *,
        ensure_durable: bool,
        admit_attempt: Callable[[int], Callable[[int], None] | None] | None = None,
        admit_meta_batch: Callable[[], bool] | None = None,
    ) -> ScopeFenceSnapshot | None:
        result = self._cell(scope_key).read_latest(
            ensure_durable=ensure_durable,
            admit_attempt=admit_attempt,
            admit_meta_batch=admit_meta_batch,
        )
        if isinstance(result, CellReadEmpty):
            return None
        if isinstance(result, CellReadIndeterminate):
            if result.reason == "budget_exhausted":
                _raise_fail_closed(result.reason, code="budget_exhausted")
            _raise_fail_closed(result.reason, code="scope_fence_indeterminate")
        snapshot = ScopeFenceSnapshot.from_cell_snapshot(
            result.snapshot,
            retained_version_count=result.version_file_count,
        )
        if snapshot.project_id != self._project_id or snapshot.scope_key != scope_key:
            _raise_fail_closed(f"Identity mismatch for scope {scope_key.value}.")
        return snapshot

    def _read_overflow(
        self,
        snapshot: ScopeFenceSnapshot,
        *,
        ensure_durable: bool,
        include_pages: bool = True,
    ) -> tuple[list[dict[str, Any]], list[PendingTxIntent]]:
        root = snapshot.overflow_root_ref
        if root is None:
            return [], []
        base_dir = self._layout.scope_dir(snapshot.scope_key)
        pages: list[dict[str, Any]] = []
        items: list[PendingTxIntent] = []
        seen_pages: set[str] = set()
        seen_tx_ids: set[str] = set(snapshot.pending)
        page_count = 0
        page_ref: str | None = root.page_ref
        expected_digest = root.digest.value
        while page_ref is not None:
            if page_ref in seen_pages:
                _raise_fail_closed(f"Overflow cycle in {snapshot.scope_key.value}.", code="corrupt_scope_overflow")
            seen_pages.add(page_ref)
            try:
                page = read_immutable_page(
                    base_dir / page_ref,
                    max_bytes=SCOPE_PAGE_MAX_BYTES,
                    expected_sha256=expected_digest,
                    ensure_durable=ensure_durable,
                )
            except (IoBoundaryViolationError, ReadOnlyViolationError):
                raise
            except (StorageError, OSError) as exc:
                _raise_fail_closed(str(exc), code="corrupt_scope_overflow", cause=exc)
            header = _require_exact_keys(page, _OVERFLOW_PAGE_KEYS, record_type="overflow_page")
            if (
                header["schema_version"] != SCOPE_FENCE_SCHEMA_VERSION
                or header["scope_key"] != snapshot.scope_key.value
                or type(header["items"]) is not list
            ):
                _raise_fail_closed(f"Overflow header mismatch: {page_ref}.", code="corrupt_scope_overflow")
            for raw_item in header["items"]:
                if not isinstance(raw_item, Mapping) or "tx_id" not in raw_item:
                    _raise_fail_closed(f"Malformed overflow item: {page_ref}.", code="corrupt_scope_overflow")
                intent_fields = {key: value for key, value in raw_item.items() if key != "tx_id"}
                intent = PendingTxIntent.from_dict(raw_item["tx_id"], intent_fields)
                if intent.tx_id.value in seen_tx_ids:
                    _raise_fail_closed(
                        f"Duplicate tx_id in overflow: {intent.tx_id.value}.", code="corrupt_scope_overflow"
                    )
                seen_tx_ids.add(intent.tx_id.value)
                items.append(intent)
            page_count += 1
            if include_pages:
                pages.append(page)
            prev_raw = header["prev_page"]
            if prev_raw is None:
                page_ref, expected_digest = None, ""
            else:
                prev_meta = _require_exact_keys(prev_raw, _PREV_PAGE_KEYS, record_type="prev_page")
                try:
                    page_ref = _validate_page_ref(prev_meta["page_ref"], error_cls=FailClosedError)
                    expected_digest = Digest(prev_meta["digest"]).value
                except ValidationError as exc:
                    _raise_fail_closed(str(exc), code="corrupt_scope_overflow", cause=exc)
        if page_count != root.page_count or len(items) != snapshot.overflow_count:
            _raise_fail_closed(f"Overflow count mismatch in {snapshot.scope_key.value}.", code="corrupt_scope_overflow")
        if include_pages:
            pages.reverse()
        return pages, items

    def _write_overflow_pages(
        self,
        scope_key: ScopeKey,
        intents: Sequence[PendingTxIntent],
        tx_id: TxId,
        *,
        base_root: ScopeOverflowRoot | None = None,
    ) -> ScopeOverflowRoot | None:
        if not intents:
            return base_root
        budget = PageBudget(max_items=SCOPE_PAGE_MAX_ITEMS, max_bytes=SCOPE_PAGE_MAX_BYTES)
        rows = [{"tx_id": intent.tx_id.value, **intent.to_dict()} for intent in intents]
        slices = pack_pages(rows, budget=budget, header_overhead_bytes=_OVERFLOW_HEADER_OVERHEAD_BYTES)
        pages_dir = self._layout.scope_pages_dir(scope_key)
        staging_dir = self._staging.generation_dir()
        self._storage.ensure_directory(pages_dir, mode=0o755)
        self._storage.ensure_directory(staging_dir, mode=0o755)
        tx_hash = hashlib.sha256(tx_id.value.encode("utf-8")).hexdigest()[:16]
        start_index = 0 if base_root is None else base_root.page_count
        prev_meta: dict[str, str] | None = (
            None if base_root is None else {"page_ref": base_root.page_ref, "digest": base_root.digest.value}
        )
        for page_slice in slices:
            page_index = start_index + page_slice.page_index
            filename = f"p{page_index:06d}.{tx_hash}.{secrets.token_hex(4)}.json"
            envelope = {
                "schema_version": SCOPE_FENCE_SCHEMA_VERSION,
                "scope_key": scope_key.value,
                "prev_page": prev_meta,
                "items": list(page_slice.items),
            }
            receipt = write_immutable_page(pages_dir / filename, envelope, budget=budget, staging_dir=staging_dir)
            prev_meta = {"page_ref": f"pages/{filename}", "digest": receipt.sha256}
        assert prev_meta is not None
        return ScopeOverflowRoot(
            page_ref=prev_meta["page_ref"],
            digest=Digest(prev_meta["digest"]),
            page_count=start_index + len(slices),
        )

    def _load_for_write(
        self,
        scope_key: ScopeKey,
        *,
        expected_rev: ExpectedRevision | None = None,
        require_existing: bool = False,
    ) -> ScopeFenceSnapshot | None:
        self._assert_write_locks_held(scope_key)
        current = self._read_cell(scope_key, ensure_durable=True)
        if require_existing and current is None:
            _raise_fail_closed(f"Missing scope fence: {scope_key.value}.", code="scope_fence_missing")
        current_rev = Revision(0) if current is None else current.rev
        if expected_rev is not None and not expected_rev.matches(current_rev):
            raise ConflictError(
                "scope_fence_rev_mismatch",
                f"Expected rev {expected_rev.value.value}, found {current_rev.value}.",
            )
        return current

    def _publish(
        self,
        scope_key: ScopeKey,
        current: ScopeFenceSnapshot | None,
        tx_id: TxId,
        *,
        pending: Mapping[str, PendingTxIntent],
        overflow_root_ref: ScopeOverflowRoot | None,
        overflow_count: int,
        covered_rev: int,
        view_root: str | None,
        view_root_digest: Digest | None,
        domain_meta: Mapping[str, Any],
        updated_at: str,
        scope_incarnation: Incarnation | None = None,
    ) -> ScopeFenceSnapshot:
        prev_rev = 0 if current is None else current.rev.value
        next_rev = prev_rev + 1
        cell_incarnation = current.cell_incarnation if current is not None else Incarnation(secrets.token_hex(16))
        resolved_scope_inc = (
            scope_incarnation
            if scope_incarnation is not None
            else (current.scope_incarnation if current is not None else Incarnation(secrets.token_hex(16)))
        )
        candidate = ScopeFenceSnapshot(
            rev=Revision(next_rev),
            cell_incarnation=cell_incarnation,
            schema_version=SCOPE_FENCE_SCHEMA_VERSION,
            project_id=self._project_id,
            domain=scope_domain(scope_key),
            scope_key=scope_key,
            scope_incarnation=resolved_scope_inc,
            covered_rev=covered_rev,
            view_root=view_root,
            view_root_digest=view_root_digest,
            domain_meta=domain_meta,
            pending=pending,
            overflow_root_ref=overflow_root_ref,
            overflow_count=overflow_count,
            updated_at=updated_at,
        )
        cell = self._cell(scope_key)
        result = cell.cas_publish(
            prev_rev,
            candidate.to_payload(),
            tx_id=tx_id.value,
            commit_nonce=secrets.token_hex(16),
            causal_chain_verifier=lambda head_rev, _tx, nonce: cell.verify_hash_chain_membership(
                head_rev, next_rev, nonce
            ),
            expected_incarnation=current.cell_incarnation.value if current is not None else None,
        )
        if isinstance(result, Lost):
            raise ConflictError(
                "scope_fence_cas_lost",
                f"CAS lost for scope {scope_key.value}.",
                reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
            )
        if isinstance(result, Unknown):
            raise FailClosedError(
                "scope_fence_cas_unknown",
                result.reason,
                reason=project_reason(ProjectReasonCode.TX_INDETERMINATE),
            )
        return replace(
            candidate,
            rev=Revision(result.proof.rev),
            cell_incarnation=Incarnation(result.proof.cell_incarnation),
        )

    def _prepare_mark_pending(
        self,
        touch: ScopeTouch,
        *,
        tx_id: TxId,
        updated_at: str,
        bump_on_existing: bool = False,
    ) -> _PreparedMarkPending:
        current = self._load_for_write(touch.scope_key)
        current_meta = dict(current.domain_meta) if current is not None else {}
        touch_meta = dict(touch.domain_meta_updates or {})
        existing: PendingTxIntent | None = None
        if current is not None:
            existing = current.pending.get(tx_id.value)
            if existing is None and current.overflow_root_ref is not None:
                _, overflow_items = self._read_overflow(current, ensure_durable=True, include_pages=False)
                for item in overflow_items:
                    if item.tx_id.value == tx_id.value:
                        existing = item
                        break
        if existing is not None:
            if _intent_semantics(existing) != _intent_semantics(touch):
                raise ConflictError(
                    "scope_tx_intent_conflict",
                    f"Conflicting retry for tx_id {tx_id.value!r} in scope {touch.scope_key.value}.",
                )
            assert current is not None
            return _PreparedMarkPending(
                touch=touch,
                current=current,
                intent=existing,
                hot=current.pending,
                evicted=(),
                domain_meta=current_meta,
                updated_at=updated_at,
                is_noop=not bump_on_existing,
            )
        intent = PendingTxIntent(
            tx_id=tx_id,
            registered_at=updated_at,
            **{field: getattr(touch, field) for field in _INTENT_SHARED_FIELDS},
        )
        hot_pool = list(current.pending.values()) if current is not None else []
        hot_pool.append(intent)
        hot, evicted = _split_hot_and_overflow(hot_pool)
        return _PreparedMarkPending(
            touch=touch,
            current=current,
            intent=intent,
            hot=hot,
            evicted=tuple(evicted),
            domain_meta={**current_meta, **touch_meta},
            updated_at=updated_at,
        )

    def _commit_mark_pending(self, plan: _PreparedMarkPending) -> ScopeFenceSnapshot:
        if plan.is_noop:
            assert plan.current is not None
            return plan.current
        current = plan.current
        base_root = None if current is None else current.overflow_root_ref
        base_overflow_count = 0 if current is None else current.overflow_count
        if plan.evicted:
            overflow_root = self._write_overflow_pages(
                plan.touch.scope_key,
                plan.evicted,
                plan.intent.tx_id,
                base_root=base_root,
            )
            overflow_count = base_overflow_count + len(plan.evicted)
        else:
            overflow_root = base_root
            overflow_count = base_overflow_count
        return self._publish(
            plan.touch.scope_key,
            current,
            plan.intent.tx_id,
            pending=plan.hot,
            overflow_root_ref=overflow_root,
            overflow_count=overflow_count,
            covered_rev=0 if current is None else current.covered_rev,
            view_root=None if current is None else current.view_root,
            view_root_digest=None if current is None else current.view_root_digest,
            domain_meta=plan.domain_meta,
            updated_at=plan.updated_at,
        )

    def _apply_clear_ids(
        self,
        current: ScopeFenceSnapshot | None,
        scope_key: ScopeKey,
        tx_id: TxId,
        clear_tx_ids: Sequence[TxId],
    ) -> tuple[dict[str, PendingTxIntent], ScopeOverflowRoot | None, int]:
        if current is None:
            return {}, None, 0
        drop_ids = {item.value for item in clear_tx_ids}
        if not drop_ids:
            return dict(current.pending), current.overflow_root_ref, current.overflow_count
        remaining_hot = {tx_key: intent for tx_key, intent in current.pending.items() if tx_key not in drop_ids}
        if current.overflow_root_ref is None:
            return remaining_hot, None, 0
        unresolved_drops = drop_ids - set(current.pending)
        if not unresolved_drops:
            return remaining_hot, current.overflow_root_ref, current.overflow_count
        _, overflow_items = self._read_overflow(current, ensure_durable=True, include_pages=False)
        if not any(item.tx_id.value in unresolved_drops for item in overflow_items):
            return remaining_hot, current.overflow_root_ref, current.overflow_count
        surviving = [
            *remaining_hot.values(),
            *(item for item in overflow_items if item.tx_id.value not in drop_ids),
        ]
        hot, overflow = _split_hot_and_overflow(surviving)
        overflow_root = self._write_overflow_pages(scope_key, overflow, tx_id, base_root=None)
        return hot, overflow_root, len(overflow)

    def _resolve_snapshot(
        self,
        target: ScopeFenceSnapshot | ScopeKey,
        *,
        ensure_durable: bool,
    ) -> ScopeFenceSnapshot | None:
        if type(target) is ScopeFenceSnapshot:
            return target
        return self.read_scope_fence(target, ensure_durable=ensure_durable)

    def read_scope_fence(
        self,
        scope_key: ScopeKey,
        *,
        ensure_durable: bool = False,
        admit_attempt: Callable[[int], Callable[[int], None] | None] | None = None,
        admit_meta_batch: Callable[[], bool] | None = None,
        blocking: bool = True,
    ) -> ScopeFenceSnapshot | None:
        """Read a single ``ScopeFence`` without creating files or lock files."""
        _require_type("scope_key", scope_key, ScopeKey)
        return self.read_scope_vector(
            (scope_key,),
            ensure_durable=ensure_durable,
            admit_attempt=admit_attempt,
            admit_meta_batch=admit_meta_batch,
            blocking=blocking,
        ).get(scope_key)

    def read_scope_vector(
        self,
        scope_keys: Sequence[ScopeKey],
        *,
        ensure_durable: bool = False,
        admit_attempt: Callable[[int], Callable[[int], None] | None] | None = None,
        admit_meta_batch: Callable[[], bool] | None = None,
        blocking: bool = True,
    ) -> ScopeVectorSnapshot:
        """Read multiple ``ScopeFence`` cells in strict lock order without writes.

        Callers that already hold shared-domain locks must ensure every unheld requested lock
        (including ``SCHEMA(10)`` if not already held) sorts strictly after the highest held
        lock by ``(rank, canonical_path)``. Any inversion raises ``LockOrderViolationError``
        before any cell is read.
        """
        require_strict_bool(blocking, "blocking")
        unique_keys = list(dict.fromkeys(_validate_sequence("scope_keys", scope_keys, ScopeKey)))
        if not unique_keys:
            return ScopeVectorSnapshot({})
        schema_key = self._locks.schema_key()
        unheld_specs: list[LockSpec] = []
        by_path: dict[str, ScopeKey] = {}
        pre_held_keys: list[ScopeKey] = []
        keys_to_acquire: list[LockKey] = []
        if not self._is_shared_lock_held(schema_key.path):
            keys_to_acquire.append(schema_key)
        for scope_key in unique_keys:
            lock_key = self._locks.scope_key(scope_key)
            if self._is_shared_lock_held(lock_key.path):
                pre_held_keys.append(scope_key)
            else:
                by_path[lock_key.canonical_path] = scope_key
                keys_to_acquire.append(lock_key)
                unheld_specs.append(LockSpec(lock_key, "shared", blocking=blocking, create=False))
        self._validate_pre_held_order(keys_to_acquire)

        results: dict[ScopeKey, ScopeFenceSnapshot | None] = {}
        contended_reason = project_reason(ProjectReasonCode.LOCK_CONTENDED) if not blocking else None
        with ExitStack() as stack:
            if not self._is_shared_lock_held(schema_key.path):
                schema_acq = stack.enter_context(self._locks.shared(schema_key, blocking=blocking, create=False))
                if schema_acq.is_missing:
                    return ScopeVectorSnapshot({scope_key: None for scope_key in unique_keys})
                if not schema_acq.acquired:
                    _raise_fail_closed(schema_acq.reason, code="schema_lock_unavailable", reason=contended_reason)
            for spec in sort_lock_specs(unheld_specs):
                scope_acq = stack.enter_context(self._locks.shared(spec.key, blocking=blocking, create=False))
                if not scope_acq.acquired and not scope_acq.is_missing:
                    _raise_fail_closed(scope_acq.reason, code="scope_lock_unavailable", reason=contended_reason)
                scope_key = by_path[spec.key.canonical_path]
                results[scope_key] = (
                    None
                    if scope_acq.is_missing
                    else self._read_cell(
                        scope_key,
                        ensure_durable=ensure_durable,
                        admit_attempt=admit_attempt,
                        admit_meta_batch=admit_meta_batch,
                    )
                )
            for scope_key in pre_held_keys:
                results[scope_key] = self._read_cell(
                    scope_key,
                    ensure_durable=ensure_durable,
                    admit_attempt=admit_attempt,
                    admit_meta_batch=admit_meta_batch,
                )
        return ScopeVectorSnapshot({scope_key: results[scope_key] for scope_key in unique_keys})

    def read_overflow_pages(
        self,
        target: ScopeFenceSnapshot | ScopeKey,
        *,
        ensure_durable: bool = False,
    ) -> tuple[dict[str, Any], ...]:
        """Return verified overflow page envelopes ordered from oldest to newest."""
        snapshot = self._resolve_snapshot(target, ensure_durable=ensure_durable)
        if snapshot is None:
            return ()
        pages, _ = self._read_overflow(snapshot, ensure_durable=ensure_durable, include_pages=True)
        return tuple(pages)

    def iter_pending_intents(
        self,
        target: ScopeFenceSnapshot | ScopeKey,
        *,
        ensure_durable: bool = False,
    ) -> tuple[PendingTxIntent, ...]:
        """Return all hot and overflow pending intents sorted by ``(registered_at, tx_id)``."""
        snapshot = self._resolve_snapshot(target, ensure_durable=ensure_durable)
        if snapshot is None:
            return ()
        _, overflow_items = self._read_overflow(snapshot, ensure_durable=ensure_durable, include_pages=False)
        combined = (*snapshot.pending.values(), *overflow_items)
        return tuple(sorted(combined, key=lambda intent: (intent.registered_at, intent.tx_id.value)))

    def capture_scope_evidence(
        self,
        scope_keys: Sequence[ScopeKey],
        *,
        ensure_durable: bool = False,
    ) -> tuple[ScopeEvidence, ...]:
        """Capture fixed-size ``ScopeEvidence`` (including full pending intents) in lock order."""
        unique_keys = list(dict.fromkeys(_validate_sequence("scope_keys", scope_keys, ScopeKey)))
        if not unique_keys:
            return ()
        vector = self.read_scope_vector(unique_keys, ensure_durable=ensure_durable)
        out: list[ScopeEvidence] = []
        for scope_key in unique_keys:
            snapshot = vector.get(scope_key)
            if snapshot is None:
                out.append(build_scope_evidence(scope_key, None))
            else:
                intents = self.iter_pending_intents(snapshot, ensure_durable=ensure_durable)
                out.append(build_scope_evidence(scope_key, snapshot, intents, _already_sorted=True))
        return tuple(out)

    def verify_scope_evidence_unchanged(
        self,
        expected: Sequence[ScopeEvidence],
        *,
        ensure_durable: bool = False,
        fail_on_pending: bool = False,
    ) -> tuple[ScopeKey, ...]:
        """Re-read ``expected`` scopes and return keys that changed (or have pending intents if requested).

        Returns an empty tuple ``()`` iff every scope matches its captured incarnation, rev,
        covered_rev, view metadata, and pending-intent digest (and is clean when ``fail_on_pending=True``).
        """
        expected_items = _validate_sequence("expected", expected, ScopeEvidence)
        require_strict_bool(fail_on_pending, "fail_on_pending")
        if not expected_items:
            return ()
        # Deduplicate while keeping last-seen order check for every entry.
        keys = tuple(dict.fromkeys(item.scope_key for item in expected_items))
        live_by_key = {ev.scope_key: ev for ev in self.capture_scope_evidence(keys, ensure_durable=ensure_durable)}
        offending: dict[ScopeKey, None] = {}
        for expected_ev in expected_items:
            live_ev = live_by_key[expected_ev.scope_key]
            if live_ev != expected_ev or (fail_on_pending and not live_ev.pending_empty):
                offending[expected_ev.scope_key] = None
        return tuple(offending)

    def mark_pending_pre_write(
        self,
        touch: ScopeTouch,
        *,
        tx_id: TxId,
        updated_at: datetime | str | None = None,
        actor: VerifiedActor | None = None,
        mutation_fence: MutationFence | None = None,
        bump_on_existing: bool = False,
    ) -> ScopeFenceSnapshot:
        """Register a pending pre-write intent under caller-held ``10(SH)`` + ``80/81(EX)`` locks."""
        _require_type("touch", touch, ScopeTouch)
        _require_type("tx_id", tx_id, TxId)
        _require_type("actor", actor, VerifiedActor, optional=True)
        require_strict_bool(bump_on_existing, "bump_on_existing")
        _validate_mutation_fence(mutation_fence)
        timestamp = _format_utc_input(updated_at)
        with fenced_mutations(mutation_fence):
            plan = self._prepare_mark_pending(
                touch,
                tx_id=tx_id,
                updated_at=timestamp,
                bump_on_existing=bump_on_existing,
            )
            return self._commit_mark_pending(plan)

    def clear_scope_tx(
        self,
        req: ClearScopeTxRequest,
        *,
        actor: VerifiedActor | None = None,
        mutation_fence: MutationFence | None = None,
    ) -> ScopeFenceSnapshot:
        """Clear specified pending transaction intents under caller-held ``10(SH)`` + ``80/81(EX)`` locks."""
        _require_type("req", req, ClearScopeTxRequest)
        _require_type("actor", actor, VerifiedActor, optional=True)
        _validate_mutation_fence(mutation_fence)
        with fenced_mutations(mutation_fence):
            current = self._load_for_write(req.scope_key, expected_rev=req.expected_rev, require_existing=True)
            assert current is not None
            target_rev = current.rev.value + 1
            covered_rev = current.covered_rev if req.covered_rev is None else req.covered_rev
            if covered_rev < current.covered_rev:
                raise ValidationError("covered_rev_regression", f"{covered_rev} < {current.covered_rev}.")
            if covered_rev > target_rev:
                raise ValidationError("covered_rev_out_of_range", f"{covered_rev} > target rev {target_rev}.")
            pending, overflow_root, overflow_count = self._apply_clear_ids(
                current,
                req.scope_key,
                req.tx_id,
                req.clear_tx_ids,
            )
            update_view = req.update_view or req.view_root is not None or req.view_root_digest is not None
            view_root = req.view_root if update_view else current.view_root
            view_root_digest = req.view_root_digest if update_view else current.view_root_digest
            new_meta = {k: v for k, v in current.domain_meta.items() if k not in req.clear_domain_meta_keys}
            if req.domain_meta_updates:
                new_meta.update(req.domain_meta_updates)
            return self._publish(
                req.scope_key,
                current,
                req.tx_id,
                pending=pending,
                overflow_root_ref=overflow_root,
                overflow_count=overflow_count,
                covered_rev=covered_rev,
                view_root=view_root,
                view_root_digest=view_root_digest,
                domain_meta=new_meta,
                updated_at=_format_utc_input(req.updated_at),
            )

    def commit_scope_rebuild(
        self,
        req: CommitScopeRebuildRequest,
        *,
        actor: VerifiedActor | None = None,
        mutation_fence: MutationFence | None = None,
    ) -> ScopeFenceSnapshot:
        """Commit a rebuilt view, clearing only explicitly proven ``clear_tx_ids``."""
        _require_type("req", req, CommitScopeRebuildRequest)
        _require_type("actor", actor, VerifiedActor, optional=True)
        _validate_mutation_fence(mutation_fence)
        with fenced_mutations(mutation_fence):
            current = self._load_for_write(req.scope_key, expected_rev=req.expected_rev)
            target_rev = (0 if current is None else current.rev.value) + 1
            if current is not None and req.covered_rev < current.covered_rev:
                raise ValidationError("covered_rev_regression", f"{req.covered_rev} < {current.covered_rev}.")
            if req.covered_rev > target_rev:
                raise ValidationError("covered_rev_out_of_range", f"{req.covered_rev} > target rev {target_rev}.")
            pending, overflow_root, overflow_count = self._apply_clear_ids(
                current,
                req.scope_key,
                req.tx_id,
                req.clear_tx_ids,
            )
            domain_meta = req.domain_meta if req.domain_meta is not None else (current.domain_meta if current else {})
            return self._publish(
                req.scope_key,
                current,
                req.tx_id,
                pending=pending,
                overflow_root_ref=overflow_root,
                overflow_count=overflow_count,
                covered_rev=req.covered_rev,
                view_root=req.view_root,
                view_root_digest=req.view_root_digest,
                domain_meta=domain_meta,
                updated_at=_format_utc_input(req.updated_at),
                scope_incarnation=req.scope_incarnation,
            )

    def bump_scope_fences(
        self,
        req: BumpScopeFencesRequest,
        *,
        actor: VerifiedActor | None = None,
        mutation_fence: MutationFence | None = None,
    ) -> tuple[ScopeFenceSnapshot, ...]:
        """Validate touches, acquire ``10(SH)`` + target ``80/81(EX)`` locks in order, and bump fences."""
        _require_type("req", req, BumpScopeFencesRequest)
        _require_type("actor", actor, VerifiedActor, optional=True)
        _validate_mutation_fence(mutation_fence)
        coalesced = _coalesce_touches(req.touches, req.tx_id)
        if not coalesced:
            return ()
        timestamp = _format_utc_input(req.updated_at)
        lock_specs = [
            LockSpec(self._locks.schema_key(), "shared", create=False),
            *(LockSpec(self._locks.scope_key(touch.scope_key), "exclusive") for touch in coalesced),
        ]
        with fenced_mutations(mutation_fence):
            with self._locks.acquire_specs(lock_specs) as acquisitions:
                if not acquisitions or any(not acq.acquired for acq in acquisitions):
                    _raise_fail_closed("Failed to acquire scope locks.", code="scope_lock_unavailable")
                plans = [
                    self._prepare_mark_pending(touch, tx_id=req.tx_id, updated_at=timestamp) for touch in coalesced
                ]
                return tuple(self._commit_mark_pending(plan) for plan in plans)


__all__ = (
    "SCOPE_FENCE_SCHEMA_VERSION",
    "SCOPE_PAGE_MAX_ITEMS",
    "SCOPE_PENDING_MAX_BYTES",
    "SCOPE_PENDING_MAX_ITEMS",
    "BumpScopeFencesRequest",
    "ClearScopeTxRequest",
    "CommitScopeRebuildRequest",
    "PendingTxIntent",
    "ScopeDomain",
    "ScopeEntityKind",
    "ScopeEvidence",
    "ScopeFenceSnapshot",
    "ScopeFenceStore",
    "ScopeOverflowRoot",
    "ScopeTouch",
    "ScopeVectorSnapshot",
    "SharedScopeFenceLockRank",
    "build_scope_evidence",
    "scope_domain",
    "scope_lock_rank",
)
