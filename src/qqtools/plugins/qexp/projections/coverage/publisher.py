"""Monotonic projection publisher and stalled-pending reconciler.

Enforces ``SCHEMA(10, SH) -> SCOPE_*(80/81, EX) -> PROJECTION_LEAF(90, EX)``,
releases ``90`` before delegating ``clear_scope_tx`` / ``commit_scope_rebuild``
to ``ProjectStore``, and releases ``80/81`` and ``10`` before calling
``ProjectStore.resolve_or_seal_tx(..., mode="scope_fence_seal")``.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Final, Generic, Literal, Protocol, TypeVar

from ... import kernel, project
from ... import storage as _storage
from ...project.scope_fence import ScopeEvidence
from .cow_pages import (
    COW_MANIFEST_MAX_BYTES,
    CowCandidateState,
    CowPageStore,
    _bounded_file_bytes,
    candidate_dir_rel,
    candidate_manifest_rel,
)
from .locks import projection_leaf_lock_key
from .vector import ProjectionReasonCode, ProjectionUnavailableError

PublishOutcome = Literal[
    "published",
    "noop_monotonic",
    "already_reconciled",
    "incarnation_mismatch",
    "fence_rev_changed",
]
StalledResolutionAction = Literal[
    "cleared",
    "noop_monotonic",
    "already_reconciled",
    "incarnation_mismatch",
    "fence_rev_changed",
    "skipped_unknown",
    "skipped_pending",
    "skipped_unmaterializable",
]
DeltaOp = Literal["upsert", "delete"]
TombstoneBit = Literal[0, 1]
DeltaT = TypeVar("DeltaT")

_VALID_OPS: Final[frozenset[str]] = frozenset({"upsert", "delete"})
_NO_LEAF_SCOPES: Final[frozenset[str]] = frozenset({"ready:catalog", "dep:graph"})
_FLOOR_KEYS: Final[frozenset[str]] = frozenset({"rev", "tombstone_bit"})
_READ_PASSTHROUGH_ERRORS = (
    _storage.IoBoundaryViolationError,
    _storage.ReadOnlyViolationError,
    _storage.LockOrderViolationError,
)
_CONSERVATIVE_ERRORS = (OSError, _storage.StorageError, kernel.FailClosedError, kernel.ValidationError)
_CLEAR_ACTION_MAP: Final[dict[PublishOutcome, StalledResolutionAction]] = {
    "published": "cleared",
    "noop_monotonic": "noop_monotonic",
    "already_reconciled": "already_reconciled",
    "incarnation_mismatch": "incarnation_mismatch",
    "fence_rev_changed": "fence_rev_changed",
}

TaskDeltaBuilder = Callable[
    [project.PendingTxIntent, project.Resolution, project.TaskAggregate | None, project.TaskTombstone | None],
    Sequence[DeltaT],
]
DependencyDeltaBuilder = Callable[[project.PendingTxIntent, project.DependencyGraphSnapshot], Sequence[DeltaT]]
SubmissionDeltaBuilder = Callable[[project.PendingTxIntent, project.SubmissionManifest], Sequence[DeltaT]]
DomainMetaBuilder = Callable[
    [project.PendingTxIntent, project.GroupAggregate | project.GatherSlotSnapshot | project.ScopeFenceSnapshot | None],
    Mapping[str, Any] | None,
]
RebuildWriter = Callable[[CowPageStore, kernel.Incarnation], tuple[str | None, kernel.Digest | None]]


def _require_type(name: str, value: object, expected: type[Any], *, optional: bool = False) -> None:
    if not (optional and value is None) and type(value) is not expected:
        raise kernel.ValidationError(f"invalid_{name}", f"Expected {expected.__name__}, got {type(value).__name__}.")


def _require_tombstone_bit(value: object) -> TombstoneBit:
    return 1 if kernel.require_strict_int(value, "tombstone_bit", min_value=0, max_value=1) == 1 else 0


def _require_rev_tuple(value: object, name: str) -> tuple[int, ...]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise kernel.ValidationError(f"invalid_{name}", f"{name} must be a non-empty sequence of non-negative ints.")
    items = tuple(kernel.require_strict_int(part, name, min_value=0) for part in value)
    if not items:
        raise kernel.ValidationError(f"invalid_{name}", f"{name} must not be empty.")
    return items


def _require_incarnation(value: str | kernel.Incarnation) -> kernel.Incarnation:
    return value if type(value) is kernel.Incarnation else kernel.Incarnation(value)


def _freeze_mapping(value: Mapping[str, Any] | None, name: str) -> Mapping[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise kernel.ValidationError(f"invalid_{name}", f"{name} must be a Mapping.")
    try:
        return _storage.freeze_json_value(value, field_name=name)
    except _storage.StrictJsonError as exc:
        raise kernel.ValidationError(f"invalid_{name}", str(exc)) from exc


def _is_leaf_scope(scope_key: kernel.ScopeKey) -> bool:
    raw = scope_key.value
    return raw not in _NO_LEAF_SCOPES and not raw.startswith("ready:gather.")


def default_leaf_base_dir(layout: project.ProjectLayout, scope_key: kernel.ScopeKey) -> Path:
    """Return the canonical Format-7 leaf index directory for ``scope_key``."""
    _require_type("scope_key", scope_key, kernel.ScopeKey)
    if not _is_leaf_scope(scope_key):
        raise kernel.ValidationError("no_projection_leaf_dir", f"Scope {scope_key.value!r} has no leaf directory.")
    raw = scope_key.value
    if raw.startswith("ready:"):
        return layout.ready_indexes_dir / "owners" / raw.removeprefix("ready:")
    if raw.startswith("obs:"):
        return layout.observation_shards_dir / raw.removeprefix("obs:")
    return layout.dependency_shards_dir / raw.removeprefix("dep:")


def _derived_clear_tx_id(tx_id: kernel.TxId) -> kernel.TxId:
    candidate = f"clear-{tx_id.value}"
    if len(candidate) <= kernel.ProtocolBounds.MAX_IDENTIFIER_LENGTH:
        return kernel.TxId(candidate)
    return kernel.TxId(f"clear-{_storage.canonical_json_digest(tx_id.value)[:32]}")


def _derived_rebuild_tx_id(scope_key: kernel.ScopeKey, incarnation: kernel.Incarnation) -> kernel.TxId:
    digest = _storage.canonical_json_digest({"scope": scope_key.value, "incarnation": incarnation.value})[:24]
    return kernel.TxId(f"rebuild-{digest}")


def _require_expected_fence_rev(value: int | kernel.Revision | None) -> int | None:
    if value is None:
        return None
    if type(value) is kernel.Revision:
        return value.value
    return kernel.require_strict_int(value, "expected_fence_rev", min_value=0)


def _check_delta_tx_ids(deltas: Sequence[Any], tx_id: kernel.TxId) -> None:
    for delta in deltas:
        delta_tx_id = getattr(delta, "tx_id", None)
        if (isinstance(delta, MonotonicDelta) or type(delta_tx_id) is kernel.TxId) and delta_tx_id != tx_id:
            raise kernel.ValidationError(
                "delta_tx_id_mismatch",
                f"Delta tx_id {delta_tx_id!r} does not match publish tx_id {tx_id!r}.",
            )


def _rotate_pending(
    pending: tuple[project.PendingTxIntent, ...], max_intents: int, cursor_tx_id: str | None
) -> tuple[project.PendingTxIntent, ...]:
    if not pending:
        return ()
    start = next(((i + 1) % len(pending) for i, item in enumerate(pending) if item.tx_id.value == cursor_tx_id), 0)
    return tuple(pending[(start + offset) % len(pending)] for offset in range(min(max_intents, len(pending))))


def _default_entry_key(entry: Mapping[str, Any]) -> tuple[int, ...]:
    if "source_graph_rev" in entry and "source_task_rev" in entry and "tombstone_bit" in entry:
        return (
            kernel.require_strict_int(entry["source_graph_rev"], "source_graph_rev", min_value=0),
            kernel.require_strict_int(entry["source_task_rev"], "source_task_rev", min_value=0),
            _require_tombstone_bit(entry["tombstone_bit"]),
        )
    if "source_task_rev" in entry and "tombstone_bit" in entry:
        return (
            kernel.require_strict_int(entry["source_task_rev"], "source_task_rev", min_value=0),
            _require_tombstone_bit(entry["tombstone_bit"]),
        )
    if "source_rev" in entry:
        return _require_rev_tuple(entry["source_rev"], "source_rev")
    raise kernel.ValidationError("missing_entry_monotonic_key", "Entry lacks a valid monotonic revision key.")


def _merge_meta(first: Mapping[str, Any] | None, second: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if first is None and second is None:
        return None
    merged: dict[str, Any] = {}
    if first is not None:
        merged.update(_storage.thaw_json_value(first, field_name="domain_meta_updates"))
    if second is not None:
        merged.update(_storage.thaw_json_value(second, field_name="domain_meta_updates"))
    return merged


def _skip(
    intent: project.PendingTxIntent,
    action: StalledResolutionAction,
    decision: kernel.TxDecisionStatus | None = None,
    effect: kernel.EffectStatus | None = None,
) -> StalledIntentResolution:
    return StalledIntentResolution(intent.tx_id, intent.entity_kind, intent.subject_id, action, decision, effect)


def _unavailable(code: str, message: str, *, missing: bool = False) -> ProjectionUnavailableError:
    reason = ProjectionReasonCode.FENCE_LOCK_MISSING if missing else ProjectionReasonCode.INDEX_UNAVAILABLE
    return ProjectionUnavailableError(code, message, reason=reason.to_ref())


@dataclass(frozen=True, slots=True)
class DeletionFloor:
    """Bounded per-entity deletion floor guarding against stale resurrection."""

    rev: tuple[int, ...]
    tombstone_bit: TombstoneBit

    def __post_init__(self) -> None:
        object.__setattr__(self, "rev", _require_rev_tuple(self.rev, "rev"))
        object.__setattr__(self, "tombstone_bit", _require_tombstone_bit(self.tombstone_bit))

    @property
    def sort_key(self) -> tuple[int, ...]:
        """Return total-order comparison key ``(*rev, tombstone_bit)``."""
        return (*self.rev, self.tombstone_bit)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to canonical JSON-compatible mapping."""
        return {"rev": list(self.rev), "tombstone_bit": self.tombstone_bit}

    @classmethod
    def from_dict(cls, raw: object) -> DeletionFloor:
        """Strictly deserialize a persisted deletion floor."""
        try:
            parsed = _storage.require_mapping_exact_keys(raw, _FLOOR_KEYS, record_type="deletion_floor")
            return cls(rev=parsed["rev"], tombstone_bit=parsed["tombstone_bit"])
        except (_storage.StrictJsonError, kernel.ValidationError) as exc:
            raise ProjectionUnavailableError(
                "corrupt_deletion_floor",
                str(exc),
                reason=ProjectionReasonCode.DIGEST_MISMATCH.to_ref(),
            ) from exc


@dataclass(frozen=True, slots=True)
class MonotonicDelta:
    """Monotonic leaf delta ordered by ``(task_rev, tombstone_bit)`` or ``(graph_rev, task_rev, tombstone_bit)``."""

    tx_id: kernel.TxId
    entity_id: str
    source_rev: tuple[int, ...]
    op: DeltaOp
    tombstone_bit: TombstoneBit = 0
    payload: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        _require_type("tx_id", self.tx_id, kernel.TxId)
        kernel.require_bounded_utf8(self.entity_id, "entity_id", max_bytes=256)
        rev = _require_rev_tuple(self.source_rev, "source_rev")
        bit = _require_tombstone_bit(self.tombstone_bit)
        if self.op not in _VALID_OPS:
            raise kernel.ValidationError("invalid_delta_op", f"Expected 'upsert' or 'delete', got {self.op!r}.")
        if len(rev) >= 2 and rev[-1] != bit:
            raise kernel.ValidationError(
                "tombstone_bit_mismatch",
                f"source_rev trailing tombstone_bit ({rev[-1]}) disagrees with tombstone_bit ({bit}).",
            )
        if self.op == "upsert" and (bit != 0 or self.payload is None):
            code = "invalid_upsert_tombstone" if bit != 0 else "upsert_requires_payload"
            raise kernel.ValidationError(code, "Upsert delta requires tombstone_bit=0 and a mapping payload.")
        object.__setattr__(self, "source_rev", rev)
        object.__setattr__(self, "tombstone_bit", bit)
        object.__setattr__(self, "payload", _freeze_mapping(self.payload, "payload"))

    @property
    def monotonic_key(self) -> tuple[int, ...]:
        """Return total-order comparison key ending with ``tombstone_bit``."""
        return (self.source_rev[0], self.tombstone_bit) if len(self.source_rev) == 1 else self.source_rev


@dataclass(frozen=True, slots=True)
class LeafApplyResult:
    """Result returned by ``LeafApplier.apply_to_leaf`` under ``PROJECTION_LEAF(90, EX)``."""

    view_root: str | None
    view_root_digest: kernel.Digest | None
    changed: bool
    domain_meta_updates: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        kernel.require_strict_bool(self.changed, "changed")
        if self.view_root is not None and (
            type(self.view_root) is not str or not self.view_root or "\x00" in self.view_root
        ):
            raise kernel.ValidationError("invalid_view_root", f"Invalid view_root: {self.view_root!r}.")
        _require_type("view_root_digest", self.view_root_digest, kernel.Digest, optional=True)
        if self.view_root is None and self.view_root_digest is not None:
            raise kernel.ValidationError("view_root_digest_without_root", "view_root_digest requires view_root.")
        meta = _freeze_mapping(self.domain_meta_updates, "domain_meta_updates")
        object.__setattr__(self, "domain_meta_updates", meta)


class LeafApplier(Protocol[DeltaT]):
    """Protocol implemented by domain leaf writers executed under ``PROJECTION_LEAF(90, EX)``."""

    def apply_to_leaf(
        self,
        current_manifest: Mapping[str, Any] | None,
        deltas: Sequence[DeltaT],
        *,
        clear_all_floors: bool,
    ) -> LeafApplyResult: ...


@dataclass(frozen=True, slots=True)
class RebuildResult:
    """Outcome of atomically switching a scope fence to a rebuilt projection view."""

    scope_key: kernel.ScopeKey
    snapshot: project.ScopeFenceSnapshot
    scope_incarnation: kernel.Incarnation
    view_root: str | None
    view_root_digest: kernel.Digest | None


@dataclass(frozen=True, slots=True)
class StalledIntentResolution:
    """Per-intent result emitted by ``MonotonicProjectionPublisher.reconcile_stalled_pending``."""

    tx_id: kernel.TxId
    entity_kind: project.ScopeEntityKind
    subject_id: str
    action: StalledResolutionAction
    resolution_decision: kernel.TxDecisionStatus | None = None
    resolution_effect: kernel.EffectStatus | None = None
    deltas_count: int = 0


def is_delta_monotonic(
    delta_key: tuple[int, ...],
    live_key: tuple[int, ...] | None,
    floor_key: tuple[int, ...] | None,
) -> bool:
    """Return ``True`` iff ``delta_key`` strictly advances both ``live_key`` and ``floor_key``."""
    checked_delta = _require_rev_tuple(delta_key, "delta_key")
    for label, bound in (("live_key", live_key), ("floor_key", floor_key)):
        if bound is None:
            continue
        checked_bound = _require_rev_tuple(bound, label)
        if len(checked_delta) != len(checked_bound):
            raise kernel.ValidationError(
                "monotonic_key_arity_mismatch",
                f"delta_key arity ({len(checked_delta)}) != {label} arity ({len(checked_bound)}).",
            )
        if checked_delta <= checked_bound:
            return False
    return True


def apply_monotonic_map_deltas(
    entries: Mapping[str, Mapping[str, Any]],
    deletion_floors: Mapping[str, DeletionFloor],
    deltas: Sequence[MonotonicDelta],
    *,
    clear_all_floors: bool,
    entry_key_fn: Callable[[Mapping[str, Any]], tuple[int, ...]] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, DeletionFloor], bool]:
    """Apply monotonic upsert/delete deltas with resurrection guarding and full floor clearing.

    When ``clear_all_floors=True``, every entry in ``deletion_floors`` is cleared,
    including permanent-cleanup entries with ``tombstone_bit == 1``.
    """
    kernel.require_strict_bool(clear_all_floors, "clear_all_floors")
    key_fn = _default_entry_key if entry_key_fn is None else entry_key_fn
    next_entries = {key: _storage.thaw_json_value(val, field_name="entry") for key, val in entries.items()}
    next_floors = dict(deletion_floors)
    changed = False

    for delta in deltas:
        _require_type("delta", delta, MonotonicDelta)
        delta_key = delta.monotonic_key
        if delta.op == "upsert":
            assert delta.payload is not None
            payload_key = key_fn(delta.payload)
            if payload_key != delta_key:
                raise kernel.ValidationError(
                    "payload_monotonic_key_mismatch",
                    f"Upsert payload key {payload_key} disagrees with delta key {delta_key}.",
                )
        live_entry = next_entries.get(delta.entity_id)
        floor = next_floors.get(delta.entity_id)
        if not is_delta_monotonic(
            delta_key,
            None if live_entry is None else key_fn(live_entry),
            None if floor is None else floor.sort_key,
        ):
            continue
        changed = True
        if delta.op == "upsert":
            assert delta.payload is not None
            next_entries[delta.entity_id] = _storage.thaw_json_value(delta.payload, field_name="payload")
            next_floors.pop(delta.entity_id, None)
        else:
            next_entries.pop(delta.entity_id, None)
            bit: TombstoneBit = 1 if delta_key[-1] == 1 else 0
            next_floors[delta.entity_id] = DeletionFloor(rev=delta_key[:-1], tombstone_bit=bit)

    if clear_all_floors and next_floors:
        next_floors.clear()
        changed = True
    return next_entries, next_floors, changed


def _classify_dep_intent(intent: project.PendingTxIntent, graph: project.DependencyGraphSnapshot) -> tuple[bool, bool]:
    won = (graph.latest_tx_ref is not None and graph.latest_tx_ref.tx_id == intent.tx_id) or any(
        ref.tx_id == intent.tx_id for ref in graph.unmaterialized_tx_refs
    )
    target_rev = intent.expected_graph_rev if intent.expected_graph_rev is not None else intent.min_source_rev
    at_or_past = graph.graph_rev >= target_rev
    return won, at_or_past


@dataclass(frozen=True, slots=True)
class _PreparedStalledItem:
    intent: project.PendingTxIntent
    deltas: tuple[Any, ...]
    domain_meta_updates: Mapping[str, Any] | None
    decision: kernel.TxDecisionStatus | None = None
    effect: kernel.EffectStatus | None = None
    clear_domain_meta_keys: tuple[str, ...] = ()


class MonotonicProjectionPublisher(Generic[DeltaT]):
    """Generic ``10(SH) -> 80/81(EX) -> 90(EX)`` monotonic projection publisher."""

    def __init__(
        self,
        project_store: project.ProjectStore,
        *,
        project_id: kernel.ProjectId | str | None = None,
        storage: _storage.DurableStore | None = None,
        locks: project.ProjectLockManager | None = None,
        scope_fences: project.ScopeFenceStore | None = None,
        cow_store_factory: Callable[[kernel.ScopeKey], CowPageStore] | None = None,
        default_applier: LeafApplier[DeltaT] | None = None,
    ) -> None:
        if not isinstance(project_store, project.ProjectStore):
            raise kernel.ValidationError(
                "invalid_project_store", f"Expected ProjectStore, got {type(project_store).__name__}."
            )
        self._project_store = project_store
        self._layout = project_store.layout
        self._storage = storage if storage is not None else _storage.DurableStore()
        self._locks = locks if locks is not None else project_store.locks
        self._hierarchy = self._locks.hierarchy
        self._project_id: kernel.ProjectId | None = (
            None
            if project_id is None
            else (project_id if type(project_id) is kernel.ProjectId else kernel.ProjectId(project_id))
        )
        self._scope_fences = scope_fences
        self._cow_store_factory = cow_store_factory
        self._default_applier = default_applier
        self._cursor_lock = threading.Lock()
        self._reconcile_cursors: dict[kernel.ScopeKey, str] = {}

    def _resolve_project_id(self) -> kernel.ProjectId:
        if self._project_id is None:
            self._project_id = self._project_store.reader.read_project_identity().project_id
        return self._project_id

    def _get_scope_fences(self) -> project.ScopeFenceStore:
        if self._scope_fences is None:
            self._scope_fences = project.ScopeFenceStore(
                self._layout,
                project_id=self._resolve_project_id(),
                storage=self._storage,
                locks=self._locks,
            )
        return self._scope_fences

    def _get_cow_store(self, scope_key: kernel.ScopeKey) -> CowPageStore:
        if self._cow_store_factory is not None:
            return self._cow_store_factory(scope_key)
        return CowPageStore(
            default_leaf_base_dir(self._layout, scope_key),
            project_id=self._resolve_project_id(),
            domain=project.scope_domain(scope_key),
            scope_key=scope_key,
            storage=self._storage,
        )

    def _resolve_applier(
        self, scope_key: kernel.ScopeKey, applier: LeafApplier[DeltaT] | None
    ) -> LeafApplier[DeltaT] | None:
        resolved = applier if applier is not None else self._default_applier
        if _is_leaf_scope(scope_key) and resolved is None:
            raise kernel.ValidationError("applier_required", f"Leaf scope {scope_key.value!r} requires a LeafApplier.")
        return resolved

    @contextmanager
    def _hold_scope_locks(
        self, scope_key: kernel.ScopeKey, *, scope_mode: Literal["shared", "exclusive"]
    ) -> Iterator[bool]:
        """Acquire ``SCHEMA(10, SH)`` (unless already held) then ``SCOPE_*(80/81)``."""
        schema_key = self._locks.schema_key()
        schema_held = any(
            k.domain == "shared" and k.canonical_path == schema_key.canonical_path for k, _ in self._locks.held_locks()
        )
        with ExitStack() as stack:
            if not schema_held:
                schema_acq = stack.enter_context(self._locks.shared(schema_key, create=False))
                if not schema_acq.acquired:
                    if scope_mode == "shared" and schema_acq.is_missing:
                        yield False
                        return
                    raise _unavailable(
                        "schema_lock_unavailable",
                        f"Failed to acquire SCHEMA lock: {schema_acq.reason}",
                        missing=schema_acq.is_missing,
                    )
            scope_ctx = (
                self._locks.shared(self._locks.scope_key(scope_key), create=False)
                if scope_mode == "shared"
                else self._locks.exclusive(self._locks.scope_key(scope_key))
            )
            scope_acq = stack.enter_context(scope_ctx)
            if not scope_acq.acquired:
                if scope_mode == "shared" and scope_acq.is_missing:
                    yield False
                    return
                raise _unavailable(
                    "scope_lock_unavailable",
                    f"Failed to acquire scope lock for {scope_key.value}: {scope_acq.reason}",
                    missing=scope_acq.is_missing,
                )
            yield True

    @contextmanager
    def _hold_entity_lock(self, entity_key: project.LockKey, *, create: bool = True) -> Iterator[bool]:
        """Acquire ``SCHEMA(10, SH)`` then an exclusive entity lock (ranks 30/40/60) without blocking."""
        with ExitStack() as stack:
            schema_acq = stack.enter_context(self._locks.shared(self._locks.schema_key(), blocking=False, create=False))
            if not schema_acq.acquired:
                yield False
                return
            entity_acq = stack.enter_context(self._locks.exclusive(entity_key, blocking=False, create=create))
            if not entity_acq.acquired:
                yield False
                return
            yield True

    @contextmanager
    def _hold_leaf_lock(self, scope_key: kernel.ScopeKey) -> Iterator[CowPageStore]:
        leaf_key = projection_leaf_lock_key(self._layout, scope_key)
        with self._hierarchy.exclusive(leaf_key, create=True) as leaf_acq:
            if not leaf_acq.acquired:
                raise _unavailable(
                    "projection_leaf_lock_unavailable",
                    f"Failed to acquire projection leaf lock for {scope_key.value}: {leaf_acq.reason}",
                )
            yield self._get_cow_store(scope_key)

    def read_all_pending_intents(
        self,
        target: project.ScopeFenceSnapshot | kernel.ScopeKey,
        *,
        ensure_durable: bool = False,
    ) -> tuple[project.PendingTxIntent, ...]:
        """Return all hot and object-local cold overflow pending intents sorted by age."""
        return self._get_scope_fences().iter_pending_intents(target, ensure_durable=ensure_durable)

    def publish_deltas(
        self,
        scope_key: kernel.ScopeKey,
        tx_id: kernel.TxId,
        deltas: Sequence[DeltaT],
        *,
        applier: LeafApplier[DeltaT] | None = None,
        actor: kernel.VerifiedActor,
        expected_incarnation: str | kernel.Incarnation | None = None,
        expected_fence_rev: int | kernel.Revision | None = None,
        domain_meta_updates: Mapping[str, Any] | None = None,
        clear_domain_meta_keys: Sequence[str] = (),
        clear_tx_id: kernel.TxId | None = None,
        updated_at: datetime | str | None = None,
    ) -> PublishOutcome:
        """Publish monotonic deltas for ``tx_id`` under ``10(SH) -> 80/81(EX) -> 90(EX)``."""
        _require_type("scope_key", scope_key, kernel.ScopeKey)
        _require_type("tx_id", tx_id, kernel.TxId)
        _require_type("actor", actor, kernel.VerifiedActor)
        _require_type("clear_tx_id", clear_tx_id, kernel.TxId, optional=True)
        actor.require(kernel.PrincipalCapabilities.ADVANCE_OBLIGATION, operation="publish_deltas")
        delta_tuple = tuple(deltas)
        _check_delta_tx_ids(delta_tuple, tx_id)
        exp_inc = None if expected_incarnation is None else _require_incarnation(expected_incarnation).value
        exp_rev = _require_expected_fence_rev(expected_fence_rev)
        caller_meta = _freeze_mapping(domain_meta_updates, "domain_meta_updates")
        is_leaf = _is_leaf_scope(scope_key)
        resolved_applier = self._resolve_applier(scope_key, applier)

        with self._hold_scope_locks(scope_key, scope_mode="exclusive"):
            fence = self._get_scope_fences().read_scope_fence(scope_key, ensure_durable=True)
            if fence is None:
                return "already_reconciled"
            pending_intents = self.read_all_pending_intents(fence, ensure_durable=True)
            pending_ids = {intent.tx_id.value for intent in pending_intents}
            if tx_id.value not in pending_ids:
                return "already_reconciled"
            if exp_inc is not None and fence.scope_incarnation.value != exp_inc:
                return "incarnation_mismatch"
            if exp_rev is not None and fence.rev.value != exp_rev:
                return "fence_rev_changed"

            # Runner's consume_launch runs without importing projections; any subsequent monotonic
            # observation delta for the same task at rev >= consume_launch's min_source_rev subsumes it.
            max_rev_by_entity: dict[str, int] = {}
            for delta in delta_tuple:
                rev_num = delta.monotonic_key[0]
                prev_rev = max_rev_by_entity.get(delta.entity_id)
                if prev_rev is None or rev_num > prev_rev:
                    max_rev_by_entity[delta.entity_id] = rev_num
            subsumed_tx_ids: list[kernel.TxId] = [tx_id]
            subsumed_id_strs: set[str] = {tx_id.value}
            if is_leaf and scope_key.value.startswith("obs:") and max_rev_by_entity:
                for intent in pending_intents:
                    if (
                        intent.tx_id.value not in subsumed_id_strs
                        and intent.entity_kind == "task"
                        and intent.op_kind == "consume_launch"
                        and (covered := max_rev_by_entity.get(intent.subject_id)) is not None
                        and covered >= intent.min_source_rev
                    ):
                        subsumed_tx_ids.append(intent.tx_id)
                        subsumed_id_strs.add(intent.tx_id.value)

            clear_all_floors = len(pending_ids - subsumed_id_strs) == 0
            leaf_result: LeafApplyResult | None = None
            if is_leaf:
                assert resolved_applier is not None
                with self._hold_leaf_lock(scope_key) as cow_store:
                    manifest = (
                        None
                        if fence.view_root is None
                        else cow_store.read_manifest(fence.view_root, expected_digest=fence.view_root_digest)
                    )
                    leaf_result = resolved_applier.apply_to_leaf(
                        manifest, delta_tuple, clear_all_floors=clear_all_floors
                    )
                    if type(leaf_result) is not LeafApplyResult:
                        raise kernel.ValidationError(
                            "invalid_leaf_apply_result",
                            f"Expected LeafApplyResult, got {type(leaf_result).__name__}.",
                        )

            merged_meta = _merge_meta(caller_meta, None if leaf_result is None else leaf_result.domain_meta_updates)
            clear_keys = tuple(k for k in clear_domain_meta_keys if not merged_meta or k not in merged_meta)
            update_view = leaf_result is not None and leaf_result.changed
            meta_changed = bool(
                (merged_meta and any(fence.domain_meta.get(k) != v for k, v in merged_meta.items()))
                or (clear_keys and any(k in fence.domain_meta for k in clear_keys))
            )
            changed = leaf_result.changed if leaf_result is not None else meta_changed
            clear_req = project.ClearScopeTxRequest(
                scope_key=scope_key,
                expected_rev=kernel.ExpectedRevision(fence.rev),
                tx_id=clear_tx_id if clear_tx_id is not None else _derived_clear_tx_id(tx_id),
                clear_tx_ids=tuple(subsumed_tx_ids),
                covered_rev=fence.rev.value + 1 if clear_all_floors else None,
                view_root=leaf_result.view_root if update_view and leaf_result is not None else None,
                view_root_digest=leaf_result.view_root_digest if update_view and leaf_result is not None else None,
                update_view=update_view,
                domain_meta_updates=merged_meta,
                clear_domain_meta_keys=clear_keys,
                updated_at=updated_at,
            )
            self._project_store.clear_scope_tx(clear_req, actor=actor)
            return "published" if changed else "noop_monotonic"

    def commit_rebuild(
        self,
        scope_key: kernel.ScopeKey,
        new_incarnation: kernel.Incarnation | str,
        new_manifest_path: str | None = None,
        new_manifest_digest: kernel.Digest | None = None,
        *,
        expected_rev: kernel.ExpectedRevision,
        covered_rev: int,
        clear_tx_ids: Sequence[kernel.TxId] = (),
        domain_meta: Mapping[str, Any] | None = None,
        actor: kernel.VerifiedActor,
        tx_id: kernel.TxId | None = None,
        rebuild_writer: RebuildWriter | None = None,
        updated_at: datetime | str | None = None,
    ) -> RebuildResult:
        """Verify/write a rebuilt leaf under ``90(EX)``, release ``90``, then commit rebuild."""
        _require_type("scope_key", scope_key, kernel.ScopeKey)
        _require_type("expected_rev", expected_rev, kernel.ExpectedRevision)
        _require_type("actor", actor, kernel.VerifiedActor)
        _require_type("tx_id", tx_id, kernel.TxId, optional=True)
        _require_type("new_manifest_digest", new_manifest_digest, kernel.Digest, optional=True)
        kernel.require_strict_int(covered_rev, "covered_rev", min_value=0)
        actor.require(kernel.PrincipalCapabilities.ADVANCE_OBLIGATION, operation="commit_rebuild")
        inc = _require_incarnation(new_incarnation)
        is_leaf = _is_leaf_scope(scope_key)
        if not is_leaf and (
            rebuild_writer is not None or new_manifest_path is not None or new_manifest_digest is not None
        ):
            raise kernel.ValidationError("view_root_forbidden", f"{scope_key.value!r} forbids leaf manifests.")
        if rebuild_writer is not None and (new_manifest_path is not None or new_manifest_digest is not None):
            raise kernel.ValidationError(
                "ambiguous_rebuild_source",
                "Pass either rebuild_writer or (new_manifest_path, new_manifest_digest), not both.",
            )
        checked_meta = _freeze_mapping(domain_meta, "domain_meta")
        if isinstance(clear_tx_ids, (str, bytes, bytearray)) or not isinstance(clear_tx_ids, Sequence):
            raise kernel.ValidationError("invalid_clear_tx_ids", "clear_tx_ids must be a sequence of TxId.")
        clear_ids = tuple(clear_tx_ids)

        with self._hold_scope_locks(scope_key, scope_mode="exclusive"):
            live_fence = self._get_scope_fences().read_scope_fence(scope_key, ensure_durable=True)
            live_rev = kernel.Revision(0) if live_fence is None else live_fence.rev
            if not expected_rev.matches(live_rev):
                raise kernel.ConflictError(
                    "scope_fence_revision_conflict",
                    f"Scope {scope_key.value!r} expected rev {expected_rev.value.value}, found {live_rev.value}.",
                )
            resolved_root, resolved_digest = new_manifest_path, new_manifest_digest
            if is_leaf:
                with self._hold_leaf_lock(scope_key) as cow_store:
                    if rebuild_writer is not None:
                        resolved_root, resolved_digest = rebuild_writer(cow_store, inc)
                    if resolved_root is not None:
                        manifest = cow_store.read_manifest(resolved_root, expected_digest=resolved_digest)
                        if manifest.get("incarnation") != inc.value:
                            raise ProjectionUnavailableError(
                                "rebuild_incarnation_mismatch",
                                f"Manifest incarnation {manifest.get('incarnation')!r} != {inc.value!r}.",
                                reason=ProjectionReasonCode.DIGEST_MISMATCH.to_ref(),
                            )
            return self._commit_verified_rebuild(
                scope_key=scope_key,
                expected_rev=expected_rev,
                inc=inc,
                covered_rev=covered_rev,
                resolved_root=resolved_root,
                resolved_digest=resolved_digest,
                checked_meta=checked_meta,
                clear_ids=clear_ids,
                actor=actor,
                tx_id=tx_id,
                updated_at=updated_at,
            )

    def _commit_verified_rebuild(
        self,
        *,
        scope_key: kernel.ScopeKey,
        expected_rev: kernel.ExpectedRevision,
        inc: kernel.Incarnation,
        covered_rev: int,
        resolved_root: str | None,
        resolved_digest: kernel.Digest | None,
        checked_meta: Mapping[str, Any] | None,
        clear_ids: tuple[kernel.TxId, ...],
        actor: kernel.VerifiedActor,
        tx_id: kernel.TxId | None,
        updated_at: datetime | str | None,
    ) -> RebuildResult:
        """Issue ``commit_scope_rebuild`` after caller has verified leaf and released rank 90."""
        rebuild_req = project.CommitScopeRebuildRequest(
            scope_key=scope_key,
            expected_rev=expected_rev,
            tx_id=tx_id if tx_id is not None else _derived_rebuild_tx_id(scope_key, inc),
            covered_rev=covered_rev,
            view_root=resolved_root,
            view_root_digest=resolved_digest,
            scope_incarnation=inc,
            domain_meta=None if checked_meta is None else _storage.thaw_json_value(checked_meta),
            clear_tx_ids=clear_ids,
            updated_at=updated_at,
        )
        snapshot = self._project_store.commit_scope_rebuild(rebuild_req, actor=actor)
        return RebuildResult(
            scope_key, snapshot, snapshot.scope_incarnation, snapshot.view_root, snapshot.view_root_digest
        )

    def publish_candidate_rebuild(
        self,
        scope_key: kernel.ScopeKey,
        candidate: CowCandidateState,
        *,
        expected_evidence: ScopeEvidence,
        covered_rev: int,
        clear_tx_ids: Sequence[kernel.TxId] = (),
        domain_meta: Mapping[str, Any] | None = None,
        actor: kernel.VerifiedActor,
        tx_id: kernel.TxId | None = None,
        fail_on_pending: bool = False,
        budget: kernel.WorkBudget | None = None,
        updated_at: datetime | str | None = None,
    ) -> RebuildResult:
        """Revalidate ``expected_evidence`` under lock, verify bound candidate manifest, and CAS publish."""
        _require_type("scope_key", scope_key, kernel.ScopeKey)
        _require_type("candidate", candidate, CowCandidateState)
        _require_type("expected_evidence", expected_evidence, ScopeEvidence)
        _require_type("actor", actor, kernel.VerifiedActor)
        _require_type("tx_id", tx_id, kernel.TxId, optional=True)
        kernel.require_strict_int(covered_rev, "covered_rev", min_value=0)
        kernel.require_strict_bool(fail_on_pending, "fail_on_pending")
        actor.require(kernel.PrincipalCapabilities.ADVANCE_OBLIGATION, operation="publish_candidate_rebuild")
        if not _is_leaf_scope(scope_key):
            raise kernel.ValidationError("view_root_forbidden", f"{scope_key.value!r} forbids leaf manifests.")
        if not candidate.is_finalized or candidate.manifest_path is None or candidate.manifest_digest is None:
            raise kernel.ValidationError(
                "candidate_not_finalized",
                f"Candidate {candidate.candidate_gen!r} is incomplete and cannot be published.",
            )
        expected_manifest_path = candidate_manifest_rel(candidate.candidate_gen, candidate.target_rev)
        if candidate.manifest_path != expected_manifest_path:
            raise kernel.ValidationError(
                "invalid_candidate_manifest_path",
                f"Candidate manifest path {candidate.manifest_path!r} != {expected_manifest_path!r}.",
            )
        if expected_evidence.scope_key != scope_key:
            raise kernel.ValidationError(
                "scope_evidence_mismatch",
                f"expected_evidence scope {expected_evidence.scope_key.value!r} != {scope_key.value!r}.",
            )
        if candidate.source_scope_rev != expected_evidence.rev:
            raise kernel.ConflictError(
                "candidate_source_rev_mismatch",
                f"Candidate source_scope_rev {candidate.source_scope_rev} != {expected_evidence.rev}.",
            )
        if candidate.source_evidence_digest != expected_evidence.digest():
            raise kernel.ConflictError(
                "candidate_source_evidence_mismatch",
                f"Candidate {candidate.candidate_gen!r} source evidence digest does not match expected_evidence.",
            )
        checked_meta = _freeze_mapping(domain_meta, "domain_meta")
        if isinstance(clear_tx_ids, (str, bytes, bytearray)) or not isinstance(clear_tx_ids, Sequence):
            raise kernel.ValidationError("invalid_clear_tx_ids", "clear_tx_ids must be a sequence of TxId.")
        clear_ids = tuple(clear_tx_ids)
        inc = _require_incarnation(candidate.incarnation)
        expected_rev = kernel.ExpectedRevision(kernel.Revision(expected_evidence.rev))

        with self._hold_scope_locks(scope_key, scope_mode="exclusive"):
            changed_scopes = self._get_scope_fences().verify_scope_evidence_unchanged(
                (expected_evidence,),
                ensure_durable=True,
                fail_on_pending=fail_on_pending,
            )
            if changed_scopes:
                raise kernel.ConflictError(
                    "scope_evidence_changed",
                    f"Source scope evidence changed for {scope_key.value!r}; candidate remains invisible.",
                )
            with self._hold_leaf_lock(scope_key) as cow_store:
                manifest_max = min(
                    COW_MANIFEST_MAX_BYTES,
                    max(
                        4096,
                        _bounded_file_bytes(cow_store._base_dir / candidate.manifest_path, cap=COW_MANIFEST_MAX_BYTES),
                    ),
                )
                manifest, _ = cow_store.read_manifest_measured(
                    candidate.manifest_path,
                    expected_digest=candidate.manifest_digest,
                    max_bytes=manifest_max,
                    budget=budget,
                )
                if manifest.get("incarnation") != inc.value or manifest.get("rev") != candidate.target_rev:
                    raise ProjectionUnavailableError(
                        "rebuild_incarnation_mismatch",
                        f"Manifest identity ({manifest.get('incarnation')!r}, {manifest.get('rev')!r}) "
                        f"!= ({inc.value!r}, {candidate.target_rev!r}).",
                        reason=ProjectionReasonCode.DIGEST_MISMATCH.to_ref(),
                    )
                if manifest.get("candidate_meta") != candidate.candidate_meta():
                    raise ProjectionUnavailableError(
                        "candidate_metadata_mismatch",
                        f"Candidate {candidate.candidate_gen!r} manifest candidate_meta does not match state.",
                        reason=ProjectionReasonCode.DIGEST_MISMATCH.to_ref(),
                    )
            return self._commit_verified_rebuild(
                scope_key=scope_key,
                expected_rev=expected_rev,
                inc=inc,
                covered_rev=covered_rev,
                resolved_root=candidate.manifest_path,
                resolved_digest=candidate.manifest_digest,
                checked_meta=checked_meta,
                clear_ids=clear_ids,
                actor=actor,
                tx_id=tx_id,
                updated_at=updated_at,
            )

    def reclaim_candidate(
        self,
        scope_key: kernel.ScopeKey,
        candidate_gen: str,
        *,
        actor: kernel.VerifiedActor,
    ) -> bool:
        """Reclaim an unreferenced candidate generation under ``10(SH) -> 80/81(EX) -> 90(EX)``.

        Refuses to delete any generation referenced by the live ``ScopeFence.view_root`` or
        by any dir/page ref inside the live manifest.
        """
        _require_type("scope_key", scope_key, kernel.ScopeKey)
        _require_type("actor", actor, kernel.VerifiedActor)
        actor.require(kernel.PrincipalCapabilities.ADVANCE_OBLIGATION, operation="reclaim_candidate")
        if not _is_leaf_scope(scope_key):
            raise kernel.ValidationError("view_root_forbidden", f"{scope_key.value!r} forbids leaf manifests.")
        prefix = f"{candidate_dir_rel(candidate_gen)}/"
        with self._hold_scope_locks(scope_key, scope_mode="exclusive"):
            fence = self._get_scope_fences().read_scope_fence(scope_key, ensure_durable=True)
            with self._hold_leaf_lock(scope_key) as cow_store:
                protected: list[str] = []
                if fence is not None and fence.view_root is not None:
                    protected.append(fence.view_root)
                    manifest = cow_store.read_manifest(fence.view_root, expected_digest=fence.view_root_digest)
                    for dref in manifest.get("page_dir_refs", ()):
                        if isinstance(dref, Mapping) and isinstance(dref.get("dir_path"), str):
                            protected.append(dref["dir_path"])
                            exp_dig = (
                                kernel.Digest(dref["content_digest"])
                                if isinstance(dref.get("content_digest"), str)
                                else None
                            )
                            dir_node = cow_store.read_dir_node(dref["dir_path"], expected_digest=exp_dig)
                            for pref in dir_node.page_refs:
                                protected.append(pref.page_path)
                    for pref in manifest.get("page_refs", ()):
                        if isinstance(pref, Mapping) and isinstance(pref.get("page_path"), str):
                            protected.append(pref["page_path"])
                for path in protected:
                    if path.startswith(prefix):
                        raise kernel.ConflictError(
                            "candidate_in_use",
                            f"Cannot reclaim candidate {candidate_gen!r}: still referenced by live scope.",
                        )
                return cow_store._reclaim_candidate_locked(candidate_gen, protected_manifest_paths=protected)

    def _sample_stalled_intents(
        self, scope_key: kernel.ScopeKey, max_intents: int, *, after_tx_id: kernel.TxId | None = None
    ) -> tuple[str | None, int | None, tuple[project.PendingTxIntent, ...]]:
        with self._hold_scope_locks(scope_key, scope_mode="shared") as acquired:
            if not acquired:
                return None, None, ()
            fence = self._get_scope_fences().read_scope_fence(scope_key, ensure_durable=True)
            if fence is None:
                return None, None, ()
            pending = self.read_all_pending_intents(fence, ensure_durable=True)
            with self._cursor_lock:
                cursor = self._reconcile_cursors.get(scope_key) if after_tx_id is None else after_tx_id.value
                sampled = _rotate_pending(pending, max_intents, cursor)
                if sampled and after_tx_id is None:
                    self._reconcile_cursors[scope_key] = sampled[-1].tx_id.value
            return fence.scope_incarnation.value, fence.rev.value, sampled

    def _resolve_single_intent(
        self,
        intent: project.PendingTxIntent,
        *,
        is_leaf: bool,
        reader: project.ProjectTruthReader,
        actor: kernel.VerifiedActor,
        task_delta_builder: TaskDeltaBuilder[DeltaT] | None,
        dependency_delta_builder: DependencyDeltaBuilder[DeltaT] | None,
        submission_delta_builder: SubmissionDeltaBuilder[DeltaT] | None,
        domain_meta_builder: DomainMetaBuilder | None,
    ) -> _PreparedStalledItem | StalledIntentResolution:
        self._locks.assert_stack_empty()
        kind = intent.entity_kind
        try:
            if kind == "task":
                task_id = kernel.TaskId(intent.subject_id)
                subj = intent.subject_kind or kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION
                req = project.ReconcileTxRequest(
                    task_id=task_id, tx_id=intent.tx_id, subject_kind=subj, mode="scope_fence_seal"
                )
                res = self._project_store.resolve_or_seal_tx(req, actor=actor)
                if res.effect_status is kernel.EffectStatus.UNKNOWN:
                    return _skip(intent, "skipped_unknown", res.decision, res.effect_status)
                needs_leaf = res.decision in (kernel.TxDecisionStatus.COMMITTED, kernel.TxDecisionStatus.TASK_CLEANED)
                if is_leaf and needs_leaf and task_delta_builder is None:
                    return _skip(intent, "skipped_unmaterializable", res.decision, res.effect_status)
                if res.decision is kernel.TxDecisionStatus.TASK_CLEANED:
                    task_agg: project.TaskAggregate | None = None
                    tombstone = reader.read_task_tombstone(task_id, ensure_durable=True)
                else:
                    task_agg = reader.read_task(task_id, ensure_durable=True)
                    tombstone = (
                        None if task_agg is not None else reader.read_task_tombstone(task_id, ensure_durable=True)
                    )
                if needs_leaf and task_agg is None and tombstone is None:
                    return _skip(intent, "skipped_unknown", res.decision, res.effect_status)
                deltas = (
                    () if task_delta_builder is None else tuple(task_delta_builder(intent, res, task_agg, tombstone))
                )
                return _PreparedStalledItem(intent, deltas, None, res.decision, res.effect_status)
            if kind == "submission":
                manifest = reader.read_submission_manifest(kernel.OperationId(intent.subject_id), ensure_durable=True)
                if manifest is None or manifest.state == "PREPARED":
                    return _skip(intent, "skipped_pending")
                if manifest.state in ("COMMITTED", "ABORTED") and is_leaf and submission_delta_builder is None:
                    return _skip(intent, "skipped_unmaterializable")
                deltas = (
                    ()
                    if manifest.state not in ("COMMITTED", "ABORTED") or submission_delta_builder is None
                    else tuple(submission_delta_builder(intent, manifest))
                )
                return _PreparedStalledItem(intent, deltas, None)
            if kind == "dependency":
                if intent.op_kind == "dependency_wakeup":
                    task_id = kernel.TaskId(intent.subject_id)
                    task_agg = reader.read_task(task_id, ensure_durable=True)
                    tombstone = (
                        None if task_agg is not None else reader.read_task_tombstone(task_id, ensure_durable=True)
                    )
                    if task_agg is not None and task_agg.rev.value >= intent.min_source_rev:
                        return _PreparedStalledItem(
                            intent,
                            (),
                            None,
                            kernel.TxDecisionStatus.COMMITTED,
                            kernel.EffectStatus.COMMITTED,
                        )
                    if tombstone is not None:
                        return _PreparedStalledItem(
                            intent,
                            (),
                            None,
                            kernel.TxDecisionStatus.TASK_CLEANED,
                            kernel.EffectStatus.COMMITTED,
                        )
                    return _skip(intent, "skipped_unmaterializable")
                graph = reader.read_dependency_graph(ensure_durable=True)
                won, at_or_past = _classify_dep_intent(intent, graph)
                if won or at_or_past:
                    if is_leaf and dependency_delta_builder is None:
                        return _skip(intent, "skipped_unmaterializable")
                    deltas = () if dependency_delta_builder is None else tuple(dependency_delta_builder(intent, graph))
                    meta = {"covered_graph_rev": graph.graph_rev} if (won or graph.graph_rev > 0) else None
                    return _PreparedStalledItem(intent, deltas, meta)
                with self._hold_entity_lock(self._locks.dependency_graph_key(), create=True) as acquired:
                    if not acquired:
                        return _skip(intent, "skipped_pending")
                    graph = reader.read_dependency_graph(ensure_durable=True)
                    won, at_or_past = _classify_dep_intent(intent, graph)
                    if won or at_or_past:
                        if is_leaf and dependency_delta_builder is None:
                            return _skip(intent, "skipped_unmaterializable")
                        deltas = (
                            () if dependency_delta_builder is None else tuple(dependency_delta_builder(intent, graph))
                        )
                        meta = {"covered_graph_rev": graph.graph_rev} if (won or graph.graph_rev > 0) else None
                        return _PreparedStalledItem(intent, deltas, meta)
                    return _PreparedStalledItem(intent, (), None)
            if kind == "group":
                gname = kernel.GroupName(intent.subject_id)
                group = reader.read_group(gname, ensure_durable=True)
                if group is not None and group.rev.value >= intent.min_source_rev:
                    meta = (
                        {"group_epoch_digest": group.group_epoch_digest.value}
                        if domain_meta_builder is None
                        else domain_meta_builder(intent, group)
                    )
                    return _PreparedStalledItem(intent, (), meta)
                with self._hold_entity_lock(self._locks.group_key(gname), create=True) as acquired:
                    if not acquired:
                        return _skip(intent, "skipped_pending")
                    group = reader.read_group(gname, ensure_durable=True)
                    if group is not None and group.rev.value >= intent.min_source_rev:
                        meta = (
                            {"group_epoch_digest": group.group_epoch_digest.value}
                            if domain_meta_builder is None
                            else domain_meta_builder(intent, group)
                        )
                        return _PreparedStalledItem(intent, (), meta)
                    if group is not None:
                        return _PreparedStalledItem(intent, (), {"group_epoch_digest": group.group_epoch_digest.value})
                    return _PreparedStalledItem(intent, (), None, clear_domain_meta_keys=("group_epoch_digest",))
            if kind == "gather":
                mname = kernel.MachineName(intent.subject_id)
                slot = reader.read_gather_slot(mname, ensure_durable=True)
                if slot.rev is not None and slot.rev.value >= intent.min_source_rev:
                    if is_leaf:
                        return _skip(intent, "skipped_unmaterializable")
                    meta = (
                        {"gather_rev": slot.rev.value}
                        if domain_meta_builder is None
                        else domain_meta_builder(intent, slot)
                    )
                    return _PreparedStalledItem(intent, (), meta)
                with self._hold_entity_lock(self._locks.gather_key(mname), create=True) as acquired:
                    if not acquired:
                        return _skip(intent, "skipped_pending")
                    slot = reader.read_gather_slot(mname, ensure_durable=True)
                    if slot.rev is not None and slot.rev.value >= intent.min_source_rev:
                        if is_leaf:
                            return _skip(intent, "skipped_unmaterializable")
                        meta = (
                            {"gather_rev": slot.rev.value}
                            if domain_meta_builder is None
                            else domain_meta_builder(intent, slot)
                        )
                        return _PreparedStalledItem(intent, (), meta)
                    if is_leaf:
                        return _skip(intent, "skipped_unmaterializable")
                    if slot.rev is not None:
                        return _PreparedStalledItem(intent, (), {"gather_rev": slot.rev.value})
                    return _PreparedStalledItem(intent, (), None, clear_domain_meta_keys=("gather_rev",))
            catalog = reader.read_scope_catalog(ensure_durable=True)
            if catalog.rev.value < intent.min_source_rev:
                return _skip(intent, "skipped_pending")
            return _PreparedStalledItem(
                intent, (), None if domain_meta_builder is None else domain_meta_builder(intent, catalog)
            )
        except _READ_PASSTHROUGH_ERRORS:
            raise
        except _CONSERVATIVE_ERRORS:
            return _skip(intent, "skipped_unknown")

    def reconcile_stalled_pending(
        self,
        scope_key: kernel.ScopeKey,
        *,
        actor: kernel.VerifiedActor,
        max_intents: int = 8,
        after_tx_id: kernel.TxId | None = None,
        project_reader: project.ProjectTruthReader | None = None,
        task_delta_builder: TaskDeltaBuilder[DeltaT] | None = None,
        applier: LeafApplier[DeltaT] | None = None,
        dependency_delta_builder: DependencyDeltaBuilder[DeltaT] | None = None,
        submission_delta_builder: SubmissionDeltaBuilder[DeltaT] | None = None,
        domain_meta_builder: DomainMetaBuilder | None = None,
    ) -> tuple[StalledIntentResolution, ...]:
        """Sample intents in rotating order under ``SH``, release locks, verify/seal, then publish."""
        _require_type("scope_key", scope_key, kernel.ScopeKey)
        _require_type("actor", actor, kernel.VerifiedActor)
        _require_type("after_tx_id", after_tx_id, kernel.TxId, optional=True)
        limit = kernel.require_strict_int(max_intents, "max_intents", min_value=1)
        actor.require(kernel.PrincipalCapabilities.ADVANCE_OBLIGATION, operation="reconcile_stalled_pending")
        is_leaf = _is_leaf_scope(scope_key)
        resolved_applier = self._resolve_applier(scope_key, applier)
        reader = self._project_store.reader if project_reader is None else project_reader
        sampled_inc, sampled_rev, sampled = self._sample_stalled_intents(scope_key, limit, after_tx_id=after_tx_id)
        if not sampled or sampled_inc is None or sampled_rev is None:
            return ()
        self._locks.assert_stack_empty()
        prepared = [
            self._resolve_single_intent(
                intent,
                is_leaf=is_leaf,
                reader=reader,
                actor=actor,
                task_delta_builder=task_delta_builder,
                dependency_delta_builder=dependency_delta_builder,
                submission_delta_builder=submission_delta_builder,
                domain_meta_builder=domain_meta_builder,
            )
            for intent in sampled
        ]
        outcomes: list[StalledIntentResolution] = []
        expected_rev = sampled_rev
        for item in prepared:
            if type(item) is StalledIntentResolution:
                outcomes.append(item)
                continue
            pub_outcome = self.publish_deltas(
                scope_key,
                item.intent.tx_id,
                item.deltas,
                applier=resolved_applier,
                actor=actor,
                expected_incarnation=sampled_inc,
                expected_fence_rev=expected_rev,
                domain_meta_updates=item.domain_meta_updates,
                clear_domain_meta_keys=item.clear_domain_meta_keys,
            )
            if pub_outcome in ("published", "noop_monotonic"):
                expected_rev += 1
            outcomes.append(
                StalledIntentResolution(
                    item.intent.tx_id,
                    item.intent.entity_kind,
                    item.intent.subject_id,
                    _CLEAR_ACTION_MAP[pub_outcome],
                    item.decision,
                    item.effect,
                    len(item.deltas),
                )
            )
        return tuple(outcomes)


__all__ = (
    "DeletionFloor",
    "DeltaOp",
    "LeafApplier",
    "LeafApplyResult",
    "MonotonicDelta",
    "MonotonicProjectionPublisher",
    "PublishOutcome",
    "RebuildResult",
    "StalledIntentResolution",
    "StalledResolutionAction",
    "TombstoneBit",
    "apply_monotonic_map_deltas",
    "default_leaf_base_dir",
    "is_delta_monotonic",
)
