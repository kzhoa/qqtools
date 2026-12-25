"""Single-slot Format-7 dependency graph cell with 16-shard edge pages.

Owns ``SharedDependencyGraphLockRank.DEPENDENCY_GRAPH = 30`` and
``would_create_cycle`` exclusively.
"""

from __future__ import annotations

import hashlib
import re
import secrets
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import IntEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, NoReturn

from .. import kernel, storage
from ._common import CAS_ENVELOPE_OVERHEAD_BYTES as _CAS_ENVELOPE_OVERHEAD_BYTES
from ._common import PAGES_REF_RE as _PAGE_REF_RE
from ._common import empty_mapping as _empty_mapping
from ._common import fail_closed as _fail
from ._common import normalize_utc as _normalize_utc
from .events import DependencyGraphUpdatedEvent, DomainEvent, ProjectReasonCode, TaskUpsertedEvent, project_reason
from .format import FORMAT_VERSION
from .layout import (
    DEPENDENCY_GRAPH_MAX_BYTES,
    DEPENDENCY_PAGE_MAX_BYTES,
    DEPENDENCY_SHARD_COUNT,
    DEPENDENCY_TX_MAX_BYTES,
    SUBMISSION_MANIFEST_MAX_BYTES,
    ProjectLayout,
    dependency_shard_index,
    dependency_shard_scope_key,
    observation_shard_scope_key,
    ready_owner_scope_key,
)
from .locks import SHARED_LOCK_RANKS, LockSpec, ProjectLockManager
from .scope_fence import ScopeTouch
from .submission_pages import SubmissionManifest
from .task_cell import TaskAggregate, TaskCellStore, TxDecisionRecord
from .tx import ProjectTx, TxCommitResult

DEPENDENCY_GRAPH_KIND: Final[str] = "dependency_graph"
DEPENDENCY_EDGE_PAGE_KIND: Final[str] = "dependency_edge_page"
DEPENDENCY_EDGE_TX_KIND: Final[str] = "dependency_edge_tx"
MAX_UNMATERIALIZED_TX_REFS: Final[int] = 16
DEPENDENCY_PAGE_MAX_ITEMS: Final[int] = 128
DEPENDENCY_TX_MAX_ITEMS: Final[int] = 64
MAX_PREREQS_PER_CHUNK: Final[int] = 256

_PAGE_HEADER_OVERHEAD_BYTES: Final[int] = 512
_TX_HEADER_OVERHEAD_BYTES: Final[int] = 512
_MAX_CAS_RETRIES: Final[int] = 4

_VALID_SHARDS: Final[frozenset[str]] = frozenset(f"{i:02x}" for i in range(DEPENDENCY_SHARD_COUNT))
_TX_REF_RE: Final[re.Pattern[str]] = re.compile(r"^tx/[A-Za-z0-9._-]+\Z", re.ASCII)
_DEP_GRAPH_SCOPE: Final[kernel.ScopeKey] = kernel.ScopeKey("dep:graph")
_CELL_STUB: Final[dict[str, Any]] = {
    "format": 1,
    "cell_incarnation": "0" * 32,
    "rev": 9_999_999_999,
    "prev_rev": 9_999_999_998,
    "prev_digest": "0" * 64,
    "commit_nonce": "0" * 32,
    "payload_sha256": "0" * 64,
}


class SharedDependencyGraphLockRank(IntEnum):
    """Shared lock rank owned exclusively by ``project/dependency_graph.py``."""

    DEPENDENCY_GRAPH = 30


class DependencyCycleError(kernel.ConflictError):
    """Raised when adding or editing dependency edges would introduce a cycle."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "dependency_cycle",
        task_id: kernel.TaskId | str | None = None,
        details: Mapping[str, object] | None = None,
    ) -> None:
        merged_details: dict[str, object] = dict(details) if details is not None else {}
        if task_id is not None:
            merged_details.setdefault("task_id", task_id.value if type(task_id) is kernel.TaskId else str(task_id))
        super().__init__(
            code,
            message,
            domain=kernel.AuthorityDomain.WORK,
            reason=project_reason(ProjectReasonCode.DEPENDENCY_CYCLE),
            details=merged_details,
        )


def _task_id_str(value: kernel.TaskId | str) -> str:
    if type(value) is kernel.TaskId:
        return value.value
    if type(value) is str:
        return kernel.TaskId(value).value
    raise kernel.ValidationError("invalid_task_id", f"Expected TaskId or str, got {type(value).__name__}.")


def _coerce_task_id(value: kernel.TaskId | str) -> kernel.TaskId:
    if type(value) is kernel.TaskId:
        return value
    if type(value) is str:
        return kernel.TaskId(value)
    raise kernel.ValidationError("invalid_task_id", f"Expected TaskId or str, got {type(value).__name__}.")


def _tx_hash(tx_id: kernel.TxId) -> str:
    return hashlib.sha256(tx_id.value.encode("utf-8")).hexdigest()[:16]


def _shard_name(task_id: kernel.TaskId | str) -> str:
    return f"{dependency_shard_index(task_id):02x}"


def _validate_shard(shard: object) -> str:
    if type(shard) is not str or shard not in _VALID_SHARDS:
        raise kernel.ValidationError("invalid_dependency_shard", f"Invalid dependency shard: {shard!r}.")
    return shard


def _validate_ref(raw: object, pattern: re.Pattern[str], label: str) -> str:
    if type(raw) is not str or ".." in raw or pattern.fullmatch(raw) is None:
        raise kernel.ValidationError(f"invalid_{label}", f"Invalid {label}: {raw!r}.")
    return raw


def _req_keys(
    data: object,
    expected: frozenset[str],
    record_type: str,
    *,
    optional: frozenset[str] = frozenset(),
) -> Mapping[str, Any]:
    try:
        return storage.require_mapping_exact_keys(data, expected, optional=optional, record_type=record_type)
    except storage.StrictJsonError as exc:
        _fail("corrupt_dependency_graph", str(exc))


def _canonical_task_ids(values: Collection[kernel.TaskId | str]) -> tuple[kernel.TaskId, ...]:
    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Collection):
        raise kernel.ValidationError("invalid_depends_on", "depends_on_task_ids must be a collection of TaskId.")
    return tuple(sorted({_coerce_task_id(item) for item in values}))


def _require_actor(actor: kernel.VerifiedActor) -> kernel.VerifiedActor:
    if type(actor) is not kernel.VerifiedActor:
        raise kernel.ValidationError("invalid_actor", f"Expected VerifiedActor, got {type(actor).__name__}.")
    return actor


def _require_any_capability(
    actor: kernel.VerifiedActor,
    allowed: kernel.PrincipalCapabilities,
    *,
    fallback_required: kernel.PrincipalCapabilities,
    operation: str,
) -> None:
    _require_actor(actor)
    if (actor.capabilities.value & allowed.value) == 0:
        actor.require(fallback_required, operation=operation)


def _new_tx_id(prefix: str = "dep") -> kernel.TxId:
    return kernel.TxId(f"{prefix}-{secrets.token_hex(12)}")


def _retry_tx_id(base_tx_id: kernel.TxId | None, attempt: int, *, prefix: str = "dep") -> kernel.TxId:
    """Return a deterministic bounded ``TxId`` for each CAS retry attempt."""
    if base_tx_id is None:
        return _new_tx_id(prefix)
    if attempt == 0:
        return base_tx_id
    max_len = kernel.ProtocolBounds.MAX_IDENTIFIER_LENGTH
    tag = hashlib.sha256(f"{base_tx_id.value}:r{attempt}".encode("utf-8")).hexdigest()[:8]
    suffix = f"-r{attempt}-{tag}"
    head = base_tx_id.value[: max(1, max_len - len(suffix))].rstrip("-_.:")
    return kernel.TxId(f"{head or prefix}{suffix}")


def _chunk_task_edges(
    task_id: str,
    depends_on: Sequence[kernel.TaskId],
    *,
    max_chunk_items: int = MAX_PREREQS_PER_CHUNK,
) -> list[dict[str, Any]]:
    """Split a single task's prerequisites into bounded chunk records (empty list -> 1 chunk)."""
    if not depends_on:
        return [{"task_id": task_id, "depends_on": [], "chunk_index": 0, "chunk_count": 1}]
    total = len(depends_on)
    chunk_count = (total + max_chunk_items - 1) // max_chunk_items
    rows: list[dict[str, Any]] = []
    for chunk_index in range(chunk_count):
        start = chunk_index * max_chunk_items
        part = depends_on[start : start + max_chunk_items]
        rows.append(
            {
                "task_id": task_id,
                "depends_on": [d.value for d in part],
                "chunk_index": chunk_index,
                "chunk_count": chunk_count,
            }
        )
    return rows


def _merge_chunked_edges(
    entries: Sequence[DependencyEdgeEntry],
    *,
    record_label: str,
) -> dict[str, tuple[kernel.TaskId, ...]]:
    """Merge chunked edge entries per ``task_id``, failing closed on missing/conflicting chunks."""
    grouped: dict[str, dict[int, tuple[int, tuple[kernel.TaskId, ...]]]] = {}
    for entry in entries:
        tid = entry.task_id.value
        task_chunks = grouped.setdefault(tid, {})
        existing = task_chunks.get(entry.chunk_index)
        if existing is not None:
            _fail(
                "corrupt_dependency_chunk",
                f"Duplicate chunk {entry.chunk_index} for task {tid!r} in {record_label}.",
                ProjectReasonCode.DURABILITY_UNKNOWN,
            )
        task_chunks[entry.chunk_index] = (entry.chunk_count, entry.depends_on)

    merged: dict[str, tuple[kernel.TaskId, ...]] = {}
    for tid, task_chunks in sorted(grouped.items()):
        counts = {count for count, _deps in task_chunks.values()}
        if len(counts) != 1:
            _fail(
                "corrupt_dependency_chunk",
                f"Inconsistent chunk_count values {sorted(counts)} for task {tid!r} in {record_label}.",
                ProjectReasonCode.DURABILITY_UNKNOWN,
            )
        expected_count = next(iter(counts))
        if len(task_chunks) != expected_count:
            _fail(
                "corrupt_dependency_chunk",
                f"Incomplete chunks ({len(task_chunks)}/{expected_count}) for task {tid!r} in {record_label}.",
                ProjectReasonCode.DURABILITY_UNKNOWN,
            )
        combined: set[kernel.TaskId] = set()
        for idx in sorted(task_chunks):
            combined.update(task_chunks[idx][1])
        merged[tid] = tuple(sorted(combined))
    return merged


class _StaleGraphRev(Exception):
    """Internal sentinel raised in pre_mark_check when graph_rev moved before ScopeFence marking."""


def _validate_extra_locks(extra_locks: Sequence[LockSpec]) -> tuple[LockSpec, ...]:
    if isinstance(extra_locks, (str, bytes, bytearray)) or not isinstance(extra_locks, Sequence):
        raise kernel.ValidationError("invalid_extra_locks", "extra_locks must be a sequence of LockSpec.")
    allowed_rank = SHARED_LOCK_RANKS["GROUP"]
    validated: list[LockSpec] = []
    seen_ranks: set[int] = set()
    seen_paths: set[str] = set()
    for spec in extra_locks:
        if type(spec) is not LockSpec:
            raise kernel.ValidationError("invalid_extra_lock", f"Expected LockSpec, got {type(spec).__name__}.")
        if spec.key.domain != "shared" or spec.key.rank != allowed_rank or spec.mode != "exclusive":
            raise storage.LockOrderViolationError(
                f"forbidden_extra_lock: register_submission_edges only permits exclusive GROUP({allowed_rank}) "
                f"locks, got rank={spec.key.rank} mode={spec.mode!r} ({spec.key.canonical_path})"
            )
        canonical = spec.key.canonical_path
        if canonical in seen_paths or spec.key.rank in seen_ranks:
            raise storage.LockOrderViolationError(f"duplicate_extra_lock: rank={spec.key.rank} path={canonical}")
        seen_ranks.add(spec.key.rank)
        seen_paths.add(canonical)
        validated.append(spec)
    return tuple(validated)


def _graph_scope_touch(
    *,
    tx_subject_id: str,
    min_source_rev: int,
    expected_graph_rev: int,
    op_kind: str,
    scope_key: kernel.ScopeKey,
    entity_kind: str = "dependency",
    subject_kind: kernel.TxSubjectKind | None = None,
) -> ScopeTouch:
    return ScopeTouch(
        scope_key=scope_key,
        entity_kind=entity_kind,  # type: ignore[arg-type]
        subject_kind=subject_kind,
        subject_id=tx_subject_id,
        min_source_rev=min_source_rev,
        expected_graph_rev=expected_graph_rev,
        op_kind=op_kind,
    )


def _task_ready_owner(task: TaskAggregate) -> kernel.ScopeKey:
    return ready_owner_scope_key(task.placement, group_name=task.group_name)


def would_create_cycle(
    edges: Mapping[kernel.TaskId | str, Collection[kernel.TaskId | str]],
    task_id: kernel.TaskId | str,
    new_prereqs: Collection[kernel.TaskId | str],
) -> bool:
    """Return ``True`` iff replacing ``task_id``'s prerequisites with ``new_prereqs`` creates a cycle.

    Uses iterative DFS to avoid Python recursion limits on arbitrarily deep graphs.
    Owned exclusively by ``project/dependency_graph.py``.
    """
    target = task_id.value if type(task_id) is kernel.TaskId else str(task_id)
    if not target:
        raise kernel.ValidationError("invalid_task_id", "task_id must be non-empty.")

    # Normalize lookup table lazily or upfront without mutating caller input.
    adj: dict[str, tuple[str, ...]] = {}
    for src, prereqs in edges.items():
        src_key = src.value if type(src) is kernel.TaskId else str(src)
        adj[src_key] = tuple(p.value if type(p) is kernel.TaskId else str(p) for p in prereqs)

    stack: list[str] = []
    for prereq in new_prereqs:
        p_key = prereq.value if type(prereq) is kernel.TaskId else str(prereq)
        if p_key == target:
            return True
        stack.append(p_key)

    visited: set[str] = set()
    while stack:
        current = stack.pop()
        if current == target:
            return True
        if current in visited:
            continue
        visited.add(current)
        for next_prereq in adj.get(current, ()):
            if next_prereq == target:
                return True
            if next_prereq not in visited:
                stack.append(next_prereq)
    return False


def _reachable_batch_would_create_cycle(
    batch_updates: Mapping[str, Collection[str]],
    load_node_edges: Callable[[str], Collection[str]],
) -> tuple[bool, str | None]:
    """Check whether applying ``batch_updates`` introduces a cycle, loading only reachable nodes."""
    overlay: dict[str, tuple[str, ...]] = {}
    for src, prereqs in batch_updates.items():
        normalized = tuple(prereqs)
        if src in normalized:
            return True, src
        overlay[src] = normalized

    # Iterative three-color DFS across updated roots.
    # Because the persisted graph is a DAG, any newly created cycle must pass through a root in batch_updates.
    # 0 = unvisited, 1 = visiting, 2 = done.
    state: dict[str, int] = {}
    loaded: dict[str, tuple[str, ...]] = {}
    for root in sorted(overlay):
        if state.get(root, 0) != 0:
            continue
        stack: list[tuple[str, int]] = [(root, 0)]
        state[root] = 1
        while stack:
            node, idx = stack[-1]
            if node in overlay:
                neighbors = overlay[node]
            else:
                if node not in loaded:
                    loaded[node] = tuple(load_node_edges(node))
                neighbors = loaded[node]
            if idx < len(neighbors):
                stack[-1] = (node, idx + 1)
                nxt = neighbors[idx]
                nxt_state = state.get(nxt, 0)
                if nxt_state == 1:
                    return True, nxt
                if nxt_state == 0:
                    state[nxt] = 1
                    stack.append((nxt, 0))
            else:
                state[node] = 2
                stack.pop()
    return False, None


def _batch_would_create_cycle(
    existing_edges: Mapping[str, Collection[str]],
    batch_updates: Mapping[str, Collection[str]],
) -> tuple[bool, str | None]:
    """Check whether applying all ``batch_updates`` together onto ``existing_edges`` introduces a cycle."""
    return _reachable_batch_would_create_cycle(
        batch_updates,
        lambda node: tuple(existing_edges.get(node, ())),
    )


@dataclass(frozen=True, slots=True)
class DependencyEdgeEntry:
    """Single task's outgoing prerequisite chunk stored in a shard or tx page."""

    task_id: kernel.TaskId
    depends_on: tuple[kernel.TaskId, ...] = ()
    chunk_index: int = 0
    chunk_count: int = 1

    def __post_init__(self) -> None:
        if type(self.task_id) is not kernel.TaskId:
            raise kernel.ValidationError("invalid_task_id", "task_id must be TaskId.")
        kernel.require_strict_int(self.chunk_index, "chunk_index", min_value=0)
        kernel.require_strict_int(self.chunk_count, "chunk_count", min_value=1)
        if self.chunk_index >= self.chunk_count:
            raise kernel.ValidationError(
                "invalid_chunk_index",
                f"chunk_index ({self.chunk_index}) must be < chunk_count ({self.chunk_count}).",
            )
        deps = _canonical_task_ids(self.depends_on)
        if self.task_id in deps:
            raise DependencyCycleError(
                f"Task {self.task_id.value!r} cannot depend on itself.",
                task_id=self.task_id,
            )
        object.__setattr__(self, "depends_on", deps)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id.value,
            "depends_on": [tid.value for tid in self.depends_on],
            "chunk_index": self.chunk_index,
            "chunk_count": self.chunk_count,
        }

    @classmethod
    def from_dict(cls, data: object) -> DependencyEdgeEntry:
        mapping = _req_keys(
            data,
            frozenset({"task_id", "depends_on"}),
            "dependency_edge_entry",
            optional=frozenset({"chunk_index", "chunk_count"}),
        )
        if type(mapping["depends_on"]) is not list:
            _fail("corrupt_dependency_edge", "depends_on must be a JSON array.")
        try:
            return cls(
                task_id=kernel.TaskId(mapping["task_id"]),
                depends_on=tuple(kernel.TaskId(item) for item in mapping["depends_on"]),
                chunk_index=mapping.get("chunk_index", 0),
                chunk_count=mapping.get("chunk_count", 1),
            )
        except (kernel.ValidationError, TypeError) as exc:
            _fail("corrupt_dependency_edge", str(exc))


@dataclass(frozen=True, slots=True)
class DependencyEdgeShardRef:
    """Head pointer to one shard's immutable edge page chain."""

    ref: str
    digest: kernel.Digest
    page_count: int = 1
    entry_count: int = 0

    def __post_init__(self) -> None:
        _validate_ref(self.ref, _PAGE_REF_RE, "edge_page_ref")
        if type(self.digest) is not kernel.Digest:
            raise kernel.ValidationError("invalid_digest", "digest must be Digest.")
        kernel.require_strict_int(self.page_count, "page_count", min_value=1)
        kernel.require_strict_int(self.entry_count, "entry_count", min_value=0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ref": self.ref,
            "digest": self.digest.value,
            "page_count": self.page_count,
            "entry_count": self.entry_count,
        }

    @classmethod
    def from_dict(cls, data: object) -> DependencyEdgeShardRef:
        mapping = _req_keys(
            data,
            frozenset({"ref", "digest"}),
            "dependency_edge_shard_ref",
            optional=frozenset({"page_count", "entry_count"}),
        )
        try:
            return cls(
                ref=_validate_ref(mapping["ref"], _PAGE_REF_RE, "edge_page_ref"),
                digest=kernel.Digest(mapping["digest"]),
                page_count=mapping.get("page_count", 1),
                entry_count=mapping.get("entry_count", 0),
            )
        except (kernel.ValidationError, TypeError) as exc:
            _fail("corrupt_dependency_graph", str(exc))


@dataclass(frozen=True, slots=True)
class DependencyEdgePage:
    """Immutable page holding edge entries for one dependency shard (``<= 16 KiB``)."""

    shard: str
    rev: int
    tx_id: kernel.TxId
    prev_page: DependencyEdgeShardRef | None
    items: tuple[DependencyEdgeEntry, ...]
    schema_format: int = FORMAT_VERSION

    def __post_init__(self) -> None:
        fmt = kernel.require_strict_int(self.schema_format, "schema_format")
        if fmt != FORMAT_VERSION:
            raise kernel.ValidationError("unsupported_project_format", f"Expected Format-{FORMAT_VERSION}.")
        _validate_shard(self.shard)
        kernel.require_strict_int(self.rev, "rev", min_value=1)
        if type(self.tx_id) is not kernel.TxId:
            raise kernel.ValidationError("invalid_tx_id", "tx_id must be TxId.")
        if self.prev_page is not None and type(self.prev_page) is not DependencyEdgeShardRef:
            raise kernel.ValidationError("invalid_prev_page", "prev_page must be DependencyEdgeShardRef or None.")
        if isinstance(self.items, (str, bytes, bytearray)) or not isinstance(self.items, Sequence):
            raise kernel.ValidationError("invalid_edge_page_items", "items must be a sequence.")
        entries = tuple(self.items)
        if any(type(item) is not DependencyEdgeEntry for item in entries):
            raise kernel.ValidationError("invalid_edge_page_items", "Expected DependencyEdgeEntry items.")
        if len(entries) > DEPENDENCY_PAGE_MAX_ITEMS:
            raise storage.RecordSizeError("dependency_edge_page.items", len(entries), DEPENDENCY_PAGE_MAX_ITEMS)
        object.__setattr__(self, "items", entries)

    def to_envelope(self) -> dict[str, Any]:
        return {
            "schema_format": self.schema_format,
            "kind": DEPENDENCY_EDGE_PAGE_KIND,
            "shard": self.shard,
            "rev": self.rev,
            "tx_id": self.tx_id.value,
            "prev_page": None if self.prev_page is None else self.prev_page.to_dict(),
            "items": [entry.to_dict() for entry in self.items],
        }

    @classmethod
    def from_envelope(cls, data: object) -> DependencyEdgePage:
        mapping = _req_keys(
            data,
            frozenset({"schema_format", "kind", "shard", "rev", "tx_id", "prev_page", "items"}),
            "dependency_edge_page",
        )
        if mapping["schema_format"] != FORMAT_VERSION or mapping["kind"] != DEPENDENCY_EDGE_PAGE_KIND:
            _fail("corrupt_dependency_edge_page", "Invalid edge page header.")
        if type(mapping["items"]) is not list:
            _fail("corrupt_dependency_edge_page", "Edge page items must be a list.")
        prev_raw = mapping["prev_page"]
        try:
            return cls(
                shard=mapping["shard"],
                rev=mapping["rev"],
                tx_id=kernel.TxId(mapping["tx_id"]),
                prev_page=None if prev_raw is None else DependencyEdgeShardRef.from_dict(prev_raw),
                items=tuple(DependencyEdgeEntry.from_dict(item) for item in mapping["items"]),
                schema_format=mapping["schema_format"],
            )
        except kernel.FailClosedError:
            raise
        except (kernel.ValidationError, storage.RecordSizeError, TypeError) as exc:
            _fail("corrupt_dependency_edge_page", str(exc))


@dataclass(frozen=True, slots=True)
class UnmaterializedDependencyTxRef:
    """Bounded reference stored in ``dependency-graph`` (never inlines task ID lists)."""

    graph_rev: int
    tx_id: kernel.TxId
    tx_ref: str
    tx_digest: kernel.Digest
    affected_count: int
    materialization_cursor: int = 0

    def __post_init__(self) -> None:
        kernel.require_strict_int(self.graph_rev, "graph_rev", min_value=1)
        if type(self.tx_id) is not kernel.TxId:
            raise kernel.ValidationError("invalid_tx_id", "tx_id must be TxId.")
        _validate_ref(self.tx_ref, _TX_REF_RE, "tx_ref")
        if type(self.tx_digest) is not kernel.Digest:
            raise kernel.ValidationError("invalid_tx_digest", "tx_digest must be Digest.")
        kernel.require_strict_int(self.affected_count, "affected_count", min_value=0)
        kernel.require_strict_int(self.materialization_cursor, "materialization_cursor", min_value=0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph_rev": self.graph_rev,
            "tx_id": self.tx_id.value,
            "tx_ref": self.tx_ref,
            "tx_digest": self.tx_digest.value,
            "affected_count": self.affected_count,
            "materialization_cursor": self.materialization_cursor,
        }

    @classmethod
    def from_dict(cls, data: object) -> UnmaterializedDependencyTxRef:
        mapping = _req_keys(
            data,
            frozenset({"graph_rev", "tx_id", "tx_ref", "tx_digest", "affected_count", "materialization_cursor"}),
            "unmaterialized_tx_ref",
        )
        try:
            return cls(
                graph_rev=mapping["graph_rev"],
                tx_id=kernel.TxId(mapping["tx_id"]),
                tx_ref=_validate_ref(mapping["tx_ref"], _TX_REF_RE, "tx_ref"),
                tx_digest=kernel.Digest(mapping["tx_digest"]),
                affected_count=mapping["affected_count"],
                materialization_cursor=mapping["materialization_cursor"],
            )
        except (kernel.ValidationError, TypeError) as exc:
            _fail("corrupt_dependency_graph", str(exc))


@dataclass(frozen=True, slots=True)
class DependencyEdgeTx:
    """Immutable dependency edge transaction record stored under ``tx/`` (``<= 16 KiB``)."""

    graph_rev: int
    tx_id: kernel.TxId
    op_kind: str
    updates: Mapping[str, tuple[kernel.TaskId, ...]] = field(default_factory=_empty_mapping)
    removed_task_ids: tuple[kernel.TaskId, ...] = ()
    affected_shards: tuple[str, ...] = ()
    prev_page: dict[str, str] | Mapping[str, str] | None = None
    created_at: str | None = None
    chunks: tuple[DependencyEdgeEntry, ...] = ()
    schema_format: int = FORMAT_VERSION

    def __post_init__(self) -> None:
        fmt = kernel.require_strict_int(self.schema_format, "schema_format")
        if fmt != FORMAT_VERSION:
            raise kernel.ValidationError("unsupported_project_format", f"Expected Format-{FORMAT_VERSION}.")
        kernel.require_strict_int(self.graph_rev, "graph_rev", min_value=1)
        if type(self.tx_id) is not kernel.TxId:
            raise kernel.ValidationError("invalid_tx_id", "tx_id must be TxId.")
        kernel.require_bounded_utf8(self.op_kind, "op_kind", max_bytes=128)
        if not isinstance(self.updates, Mapping):
            raise kernel.ValidationError("invalid_updates", "updates must be a Mapping.")
        normalized_chunks = tuple(self.chunks)
        if any(type(item) is not DependencyEdgeEntry for item in normalized_chunks):
            raise kernel.ValidationError("invalid_chunks", "chunks must contain DependencyEdgeEntry items.")
        object.__setattr__(self, "chunks", normalized_chunks)
        normalized_updates: dict[str, tuple[kernel.TaskId, ...]] = {}
        for raw_tid, raw_deps in sorted(self.updates.items()):
            tid = _task_id_str(raw_tid)
            normalized_updates[tid] = _canonical_task_ids(raw_deps)
        if not normalized_updates and normalized_chunks:
            grouped: dict[str, set[kernel.TaskId]] = {}
            for chunk in normalized_chunks:
                grouped.setdefault(chunk.task_id.value, set()).update(chunk.depends_on)
            for tid, deps in sorted(grouped.items()):
                normalized_updates[tid] = tuple(sorted(deps))
        object.__setattr__(self, "updates", MappingProxyType(normalized_updates))
        object.__setattr__(self, "removed_task_ids", _canonical_task_ids(self.removed_task_ids))
        shards = tuple(sorted({_validate_shard(s) for s in self.affected_shards}))
        object.__setattr__(self, "affected_shards", shards)
        if self.prev_page is not None:
            pm = _req_keys(self.prev_page, frozenset({"ref", "digest"}), "dependency_edge_tx.prev_page")
            _validate_ref(pm["ref"], _TX_REF_RE, "tx_ref")
            kernel.Digest(pm["digest"])
            object.__setattr__(self, "prev_page", MappingProxyType({"ref": pm["ref"], "digest": pm["digest"]}))
        if self.created_at is not None and not kernel.is_valid_utc_timestamp(self.created_at):
            raise kernel.ValidationError("invalid_created_at", f"Invalid UTC timestamp: {self.created_at!r}.")

    @property
    def affected_task_ids(self) -> tuple[kernel.TaskId, ...]:
        ids = {kernel.TaskId(tid) for tid in self.updates}
        ids.update(chunk.task_id for chunk in self.chunks)
        ids.update(self.removed_task_ids)
        return tuple(sorted(ids))

    def to_envelope(self) -> dict[str, Any]:
        if self.chunks:
            items = [chunk.to_dict() for chunk in self.chunks]
        else:
            items = []
            for tid, deps in sorted(self.updates.items()):
                items.extend(_chunk_task_edges(tid, deps))
        return {
            "schema_format": self.schema_format,
            "kind": DEPENDENCY_EDGE_TX_KIND,
            "graph_rev": self.graph_rev,
            "tx_id": self.tx_id.value,
            "op_kind": self.op_kind,
            "items": items,
            "removed_task_ids": [tid.value for tid in self.removed_task_ids],
            "affected_shards": list(self.affected_shards),
            "prev_page": None if self.prev_page is None else dict(self.prev_page),
            "created_at": self.created_at,
        }

    @classmethod
    def from_envelope(cls, data: object) -> DependencyEdgeTx:
        mapping = _req_keys(
            data,
            frozenset(
                {
                    "schema_format",
                    "kind",
                    "graph_rev",
                    "tx_id",
                    "op_kind",
                    "items",
                    "removed_task_ids",
                    "affected_shards",
                    "prev_page",
                    "created_at",
                }
            ),
            "dependency_edge_tx",
        )
        if mapping["schema_format"] != FORMAT_VERSION or mapping["kind"] != DEPENDENCY_EDGE_TX_KIND:
            _fail("corrupt_dependency_tx", "Invalid dependency edge tx header.")
        if type(mapping["items"]) is not list or type(mapping["removed_task_ids"]) is not list:
            _fail("corrupt_dependency_tx", "Tx items/removed_task_ids must be lists.")
        if type(mapping["affected_shards"]) is not list:
            _fail("corrupt_dependency_tx", "Tx affected_shards must be a list.")
        try:
            chunks = tuple(DependencyEdgeEntry.from_dict(item) for item in mapping["items"])
            return cls(
                graph_rev=mapping["graph_rev"],
                tx_id=kernel.TxId(mapping["tx_id"]),
                op_kind=mapping["op_kind"],
                updates={},
                removed_task_ids=tuple(kernel.TaskId(t) for t in mapping["removed_task_ids"]),
                affected_shards=tuple(mapping["affected_shards"]),
                prev_page=mapping["prev_page"],
                created_at=mapping["created_at"],
                chunks=chunks,
                schema_format=mapping["schema_format"],
            )
        except kernel.FailClosedError:
            raise
        except (kernel.ValidationError, TypeError) as exc:
            _fail("corrupt_dependency_tx", str(exc))


@dataclass(frozen=True, slots=True)
class DependencyGraphSnapshot:
    """Validated snapshot of the single-slot ``scheduling/dependency-graph/`` cell."""

    graph_rev: int = 0
    cell_incarnation: kernel.Incarnation | None = None
    latest_tx_ref: UnmaterializedDependencyTxRef | None = None
    unmaterialized_tx_refs: tuple[UnmaterializedDependencyTxRef, ...] = ()
    edge_shards: Mapping[str, DependencyEdgeShardRef] = field(default_factory=_empty_mapping)
    updated_at: str | None = None

    def __post_init__(self) -> None:
        kernel.require_strict_int(self.graph_rev, "graph_rev", min_value=0)
        if self.cell_incarnation is not None and type(self.cell_incarnation) is not kernel.Incarnation:
            raise kernel.ValidationError("invalid_cell_incarnation", "Expected Incarnation or None.")
        if self.latest_tx_ref is not None and type(self.latest_tx_ref) is not UnmaterializedDependencyTxRef:
            raise kernel.ValidationError("invalid_latest_tx_ref", "Expected UnmaterializedDependencyTxRef or None.")
        if isinstance(self.unmaterialized_tx_refs, (str, bytes, bytearray)) or not isinstance(
            self.unmaterialized_tx_refs, Sequence
        ):
            raise kernel.ValidationError("invalid_unmaterialized_tx_refs", "Expected sequence.")
        refs = tuple(self.unmaterialized_tx_refs)
        if any(type(ref) is not UnmaterializedDependencyTxRef for ref in refs):
            raise kernel.ValidationError("invalid_unmaterialized_tx_refs", "Expected UnmaterializedDependencyTxRef.")
        if len(refs) > MAX_UNMATERIALIZED_TX_REFS:
            raise storage.RecordSizeError("unmaterialized_tx_refs", len(refs), MAX_UNMATERIALIZED_TX_REFS)
        object.__setattr__(self, "unmaterialized_tx_refs", refs)
        if not isinstance(self.edge_shards, Mapping):
            raise kernel.ValidationError("invalid_edge_shards", "edge_shards must be a Mapping.")
        normalized_shards: dict[str, DependencyEdgeShardRef] = {}
        for shard, ref in sorted(self.edge_shards.items()):
            _validate_shard(shard)
            if type(ref) is not DependencyEdgeShardRef:
                raise kernel.ValidationError("invalid_edge_shard_ref", "Expected DependencyEdgeShardRef.")
            normalized_shards[shard] = ref
        object.__setattr__(self, "edge_shards", MappingProxyType(normalized_shards))
        if self.updated_at is not None and not kernel.is_valid_utc_timestamp(self.updated_at):
            raise kernel.ValidationError("invalid_updated_at", f"Invalid UTC timestamp: {self.updated_at!r}.")

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_format": FORMAT_VERSION,
            "kind": DEPENDENCY_GRAPH_KIND,
            "graph_rev": self.graph_rev,
            "latest_tx_ref": None if self.latest_tx_ref is None else self.latest_tx_ref.to_dict(),
            "unmaterialized_tx_refs": [ref.to_dict() for ref in self.unmaterialized_tx_refs],
            "edge_pages_root": {"shards": {shard: ref.to_dict() for shard, ref in sorted(self.edge_shards.items())}},
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_cell_snapshot(cls, snapshot: storage.CellSnapshot) -> DependencyGraphSnapshot:
        mapping = _req_keys(
            snapshot.payload,
            frozenset(
                {
                    "schema_format",
                    "kind",
                    "graph_rev",
                    "latest_tx_ref",
                    "unmaterialized_tx_refs",
                    "edge_pages_root",
                    "updated_at",
                }
            ),
            "dependency_graph.payload",
        )
        if mapping["schema_format"] != FORMAT_VERSION or mapping["kind"] != DEPENDENCY_GRAPH_KIND:
            _fail("corrupt_dependency_graph", "Invalid dependency_graph header.")
        if mapping["graph_rev"] != snapshot.rev:
            _fail(
                "corrupt_dependency_graph",
                f"graph_rev ({mapping['graph_rev']}) != cell rev ({snapshot.rev}).",
            )
        if type(mapping["unmaterialized_tx_refs"]) not in (list, tuple):
            _fail("corrupt_dependency_graph", "unmaterialized_tx_refs must be a list.")
        root_map = _req_keys(mapping["edge_pages_root"], frozenset({"shards"}), "edge_pages_root")
        if not isinstance(root_map["shards"], Mapping):
            _fail("corrupt_dependency_graph", "edge_pages_root.shards must be an object.")
        try:
            latest_raw = mapping["latest_tx_ref"]
            return cls(
                graph_rev=mapping["graph_rev"],
                cell_incarnation=kernel.Incarnation(snapshot.cell_incarnation),
                latest_tx_ref=None if latest_raw is None else UnmaterializedDependencyTxRef.from_dict(latest_raw),
                unmaterialized_tx_refs=tuple(
                    UnmaterializedDependencyTxRef.from_dict(item) for item in mapping["unmaterialized_tx_refs"]
                ),
                edge_shards={shard: DependencyEdgeShardRef.from_dict(ref) for shard, ref in root_map["shards"].items()},
                updated_at=mapping["updated_at"],
            )
        except kernel.FailClosedError:
            raise
        except (kernel.ValidationError, storage.RecordSizeError, TypeError) as exc:
            _fail("corrupt_dependency_graph", str(exc))


@dataclass(frozen=True, slots=True)
class DependencyEdgeScanCursor:
    """Fixed-size O(1) continuation cursor for budgeted forward edge-page scanning."""

    graph_rev: int
    graph_incarnation: kernel.Incarnation | None
    shard: str
    page_ref: str
    page_digest: kernel.Digest
    pages_in_shard: int
    entries_in_shard: int
    expected_page_count: int
    expected_entry_count: int

    def __post_init__(self) -> None:
        kernel.require_strict_int(self.graph_rev, "graph_rev", min_value=0)
        if self.graph_incarnation is not None and type(self.graph_incarnation) is not kernel.Incarnation:
            raise kernel.ValidationError("invalid_graph_incarnation", "Expected Incarnation or None.")
        _validate_shard(self.shard)
        _validate_ref(self.page_ref, _PAGE_REF_RE, "edge_page_ref")
        if type(self.page_digest) is not kernel.Digest:
            raise kernel.ValidationError("invalid_page_digest", "page_digest must be Digest.")
        kernel.require_strict_int(self.pages_in_shard, "pages_in_shard", min_value=0)
        kernel.require_strict_int(self.entries_in_shard, "entries_in_shard", min_value=0)
        kernel.require_strict_int(self.expected_page_count, "expected_page_count", min_value=1)
        kernel.require_strict_int(self.expected_entry_count, "expected_entry_count", min_value=0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "graph_rev": self.graph_rev,
            "graph_incarnation": None if self.graph_incarnation is None else self.graph_incarnation.value,
            "shard": self.shard,
            "page_ref": self.page_ref,
            "page_digest": self.page_digest.value,
            "pages_in_shard": self.pages_in_shard,
            "entries_in_shard": self.entries_in_shard,
            "expected_page_count": self.expected_page_count,
            "expected_entry_count": self.expected_entry_count,
        }

    @classmethod
    def from_dict(cls, raw: object) -> DependencyEdgeScanCursor:
        mapping = _req_keys(
            raw,
            frozenset(
                {
                    "graph_rev",
                    "graph_incarnation",
                    "shard",
                    "page_ref",
                    "page_digest",
                    "pages_in_shard",
                    "entries_in_shard",
                    "expected_page_count",
                    "expected_entry_count",
                }
            ),
            "dependency_edge_scan_cursor",
        )
        inc_raw = mapping["graph_incarnation"]
        return cls(
            graph_rev=mapping["graph_rev"],
            graph_incarnation=None if inc_raw is None else kernel.Incarnation(inc_raw),
            shard=mapping["shard"],
            page_ref=mapping["page_ref"],
            page_digest=kernel.Digest(mapping["page_digest"]),
            pages_in_shard=mapping["pages_in_shard"],
            entries_in_shard=mapping["entries_in_shard"],
            expected_page_count=mapping["expected_page_count"],
            expected_entry_count=mapping["expected_entry_count"],
        )


@dataclass(frozen=True, slots=True)
class DependencyEdgePageStep:
    """Result of reading at most one immutable forward dependency edge page."""

    graph_rev: int
    graph_incarnation: kernel.Incarnation | None
    shard: str | None
    page_ref: str | None
    page: DependencyEdgePage | None
    next_cursor: DependencyEdgeScanCursor | None
    done: bool
    stale: bool = False
    exhausted_reason: kernel.ExhaustionReason | None = None


def read_dependency_edge_page_step(
    page_reader: Any,
    snapshot: DependencyGraphSnapshot,
    *,
    cursor: DependencyEdgeScanCursor | None = None,
    ensure_durable: bool = True,
    budget: kernel.WorkBudget | None = None,
) -> DependencyEdgePageStep:
    """Read at most one forward edge page from ``snapshot``, binding ``(graph_rev, cell_incarnation)``."""
    if type(snapshot) is not DependencyGraphSnapshot:
        raise kernel.ValidationError("invalid_graph_snapshot", "Expected DependencyGraphSnapshot.")
    if cursor is not None and type(cursor) is not DependencyEdgeScanCursor:
        raise kernel.ValidationError("invalid_edge_scan_cursor", "Expected DependencyEdgeScanCursor or None.")
    kernel.require_strict_bool(ensure_durable, "ensure_durable")

    sorted_shards = sorted(snapshot.edge_shards)
    if cursor is not None:
        if cursor.graph_rev != snapshot.graph_rev or cursor.graph_incarnation != snapshot.cell_incarnation:
            return DependencyEdgePageStep(
                graph_rev=snapshot.graph_rev,
                graph_incarnation=snapshot.cell_incarnation,
                shard=None,
                page_ref=None,
                page=None,
                next_cursor=None,
                done=False,
                stale=True,
            )
        active = cursor
    else:
        if not sorted_shards:
            return DependencyEdgePageStep(
                graph_rev=snapshot.graph_rev,
                graph_incarnation=snapshot.cell_incarnation,
                shard=None,
                page_ref=None,
                page=None,
                next_cursor=None,
                done=True,
            )
        first_shard = sorted_shards[0]
        first_ref = snapshot.edge_shards[first_shard]
        active = DependencyEdgeScanCursor(
            graph_rev=snapshot.graph_rev,
            graph_incarnation=snapshot.cell_incarnation,
            shard=first_shard,
            page_ref=first_ref.ref,
            page_digest=first_ref.digest,
            pages_in_shard=0,
            entries_in_shard=0,
            expected_page_count=first_ref.page_count,
            expected_entry_count=first_ref.entry_count,
        )

    reservation: kernel.BudgetReservation | None = None
    if budget is not None:
        reservation = budget.reserve(max_operations=1, max_bytes=DEPENDENCY_PAGE_MAX_BYTES)
        if reservation is None:
            return DependencyEdgePageStep(
                graph_rev=snapshot.graph_rev,
                graph_incarnation=snapshot.cell_incarnation,
                shard=None,
                page_ref=None,
                page=None,
                next_cursor=active,
                done=False,
                exhausted_reason=budget.snapshot().exhaustion_reason,
            )
    committed = False
    try:
        page = page_reader.read_dependency_edge_page(
            active.page_ref,
            expected_digest=active.page_digest,
            ensure_durable=ensure_durable,
        )
        actual_bytes = len(storage.canonical_json_bytes(page.to_envelope(), record_type="dependency_edge_page"))
        if budget is not None and reservation is not None:
            budget.commit(reservation, actual_operations=1, actual_bytes=actual_bytes)
            committed = True
    except BaseException:
        if budget is not None and reservation is not None and not committed:
            budget.release(reservation)
        raise

    pages_seen = active.pages_in_shard + 1
    entries_seen = active.entries_in_shard + len(page.items)
    if page.prev_page is not None:
        if pages_seen >= active.expected_page_count:
            _fail(
                "corrupt_dependency_edge_page",
                f"Shard {active.shard!r} exceeded expected page_count {active.expected_page_count}.",
                ProjectReasonCode.DURABILITY_UNKNOWN,
            )
        next_cursor: DependencyEdgeScanCursor | None = DependencyEdgeScanCursor(
            graph_rev=snapshot.graph_rev,
            graph_incarnation=snapshot.cell_incarnation,
            shard=active.shard,
            page_ref=page.prev_page.ref,
            page_digest=page.prev_page.digest,
            pages_in_shard=pages_seen,
            entries_in_shard=entries_seen,
            expected_page_count=active.expected_page_count,
            expected_entry_count=active.expected_entry_count,
        )
        done = False
    else:
        if pages_seen != active.expected_page_count or entries_seen != active.expected_entry_count:
            _fail(
                "corrupt_dependency_edge_page",
                f"Shard {active.shard!r} chain mismatch: pages={pages_seen}/{active.expected_page_count}, "
                f"entries={entries_seen}/{active.expected_entry_count}.",
                ProjectReasonCode.DURABILITY_UNKNOWN,
            )
        try:
            idx = sorted_shards.index(active.shard)
        except ValueError:
            return DependencyEdgePageStep(
                graph_rev=snapshot.graph_rev,
                graph_incarnation=snapshot.cell_incarnation,
                shard=active.shard,
                page_ref=active.page_ref,
                page=page,
                next_cursor=None,
                done=False,
                stale=True,
            )
        if idx + 1 < len(sorted_shards):
            next_shard = sorted_shards[idx + 1]
            next_ref = snapshot.edge_shards[next_shard]
            next_cursor = DependencyEdgeScanCursor(
                graph_rev=snapshot.graph_rev,
                graph_incarnation=snapshot.cell_incarnation,
                shard=next_shard,
                page_ref=next_ref.ref,
                page_digest=next_ref.digest,
                pages_in_shard=0,
                entries_in_shard=0,
                expected_page_count=next_ref.page_count,
                expected_entry_count=next_ref.entry_count,
            )
            done = False
        else:
            next_cursor = None
            done = True

    return DependencyEdgePageStep(
        graph_rev=snapshot.graph_rev,
        graph_incarnation=snapshot.cell_incarnation,
        shard=active.shard,
        page_ref=active.page_ref,
        page=page,
        next_cursor=next_cursor,
        done=done,
    )


@contextmanager
def hold_verified_graph_locked(
    locks: ProjectLockManager,
    read_graph: Callable[..., DependencyGraphSnapshot],
    *,
    expected_rev: int,
    expected_incarnation: kernel.Incarnation | None,
    ensure_durable: bool = True,
) -> Iterator[tuple[bool, DependencyGraphSnapshot]]:
    """Hold ``SCHEMA(10, SH) -> DEPENDENCY_GRAPH(30, EX)`` and revalidate graph identity."""
    kernel.require_strict_int(expected_rev, "expected_rev", min_value=0)
    if expected_incarnation is not None and type(expected_incarnation) is not kernel.Incarnation:
        raise kernel.ValidationError("invalid_expected_incarnation", "Expected Incarnation or None.")
    with locks.shared(locks.schema_key(), create=False) as schema_acq:
        if not schema_acq.acquired:
            _fail("schema_lock_unavailable", schema_acq.reason, ProjectReasonCode.LOCK_CONTENDED)
        with locks.exclusive(locks.dependency_graph_key(), create=True) as graph_acq:
            if not graph_acq.acquired:
                _fail("dependency_graph_lock_unavailable", graph_acq.reason, ProjectReasonCode.LOCK_CONTENDED)
            live = read_graph(ensure_durable=ensure_durable)
            matches = live.graph_rev == expected_rev and live.cell_incarnation == expected_incarnation
            yield matches, live


@dataclass(frozen=True, slots=True)
class DependencyEditRequest:
    """Request to replace ``task_id``'s outgoing prerequisites atomically."""

    task_id: kernel.TaskId
    depends_on_task_ids: tuple[kernel.TaskId, ...] = ()
    tx_id: kernel.TxId | None = None
    expected_graph_rev: kernel.ExpectedRevision | None = None
    op_kind: str = "edit_dependencies"

    def __post_init__(self) -> None:
        if type(self.task_id) is not kernel.TaskId:
            raise kernel.ValidationError("invalid_task_id", "task_id must be TaskId.")
        object.__setattr__(self, "depends_on_task_ids", _canonical_task_ids(self.depends_on_task_ids))
        if self.tx_id is not None and type(self.tx_id) is not kernel.TxId:
            raise kernel.ValidationError("invalid_tx_id", "tx_id must be TxId or None.")
        if self.expected_graph_rev is not None and type(self.expected_graph_rev) is not kernel.ExpectedRevision:
            raise kernel.ValidationError("invalid_expected_graph_rev", "Expected ExpectedRevision or None.")
        kernel.require_bounded_utf8(self.op_kind, "op_kind", max_bytes=128)


@dataclass(frozen=True, slots=True)
class DependencyGraphDecision:
    """Outcome of a committed ``edit_dependencies`` transaction."""

    graph_rev: kernel.Revision
    tx_id: kernel.TxId
    task_id: kernel.TaskId
    depends_on_task_ids: tuple[kernel.TaskId, ...]
    previous_depends_on_task_ids: tuple[kernel.TaskId, ...]
    affected_shards: tuple[kernel.ScopeKey, ...]
    materialized: bool
    task_rev: kernel.Revision | None
    tx_ref: str
    tx_digest: kernel.Digest
    events: tuple[DomainEvent, ...] = ()


class _ShardEdgeCache:
    """Lazy per-shard edge loader bound to a single ``DependencyGraphSnapshot``."""

    def __init__(
        self,
        store: DependencyGraphStore,
        snapshot: DependencyGraphSnapshot,
        *,
        ensure_durable: bool = False,
    ) -> None:
        self._store = store
        self._snapshot = snapshot
        self._ensure_durable = ensure_durable
        self._shards: dict[str, dict[str, tuple[kernel.TaskId, ...]]] = {}

    def shard_edges(self, shard: str) -> dict[str, tuple[kernel.TaskId, ...]]:
        if shard not in self._shards:
            shard_ref = self._snapshot.edge_shards.get(shard)
            self._shards[shard] = (
                {}
                if shard_ref is None
                else self._store._read_shard_entries(shard_ref, ensure_durable=self._ensure_durable)
            )
        return self._shards[shard]

    def get_edges(self, task_id: str) -> tuple[kernel.TaskId, ...]:
        return self.shard_edges(_shard_name(task_id)).get(task_id, ())


class DependencyGraphStore:
    """Single-slot CAS dependency graph store with 16-shard immutable edge pages."""

    def __init__(
        self,
        layout: ProjectLayout | Path,
        *,
        project_id: kernel.ProjectId | str,
        storage_store: storage.DurableStore | None = None,
        locks: ProjectLockManager | None = None,
        task_store: TaskCellStore | None = None,
        project_tx: ProjectTx | None = None,
        staging: storage.StagingArea | None = None,
    ) -> None:
        self._layout = layout if type(layout) is ProjectLayout else ProjectLayout(layout)
        self._project_id = project_id if type(project_id) is kernel.ProjectId else kernel.ProjectId(project_id)
        self._storage = storage_store if storage_store is not None else storage.DurableStore()
        self._locks = locks if locks is not None else ProjectLockManager(self._layout)
        self._staging = (
            staging if staging is not None else storage.StagingArea(self._layout.tmp_dir, "project", "dependency-graph")
        )
        self._tasks = (
            task_store
            if task_store is not None
            else TaskCellStore(self._layout, storage=self._storage, locks=self._locks)
        )
        self._tx = (
            project_tx
            if project_tx is not None
            else ProjectTx(self._layout, project_id=self._project_id, storage=self._storage, locks=self._locks)
        )

    def cell(self) -> storage.VersionedCasCell:
        return storage.VersionedCasCell(
            self._layout.dependency_graph_dir,
            self._staging,
            max_bytes=DEPENDENCY_GRAPH_MAX_BYTES,
            lock_key=self._locks.dependency_graph_key(),
        )

    def _is_shared_lock_held(self, canonical_path: str) -> bool:
        return any(k.domain == "shared" and k.canonical_path == canonical_path for k, _ in self._locks.held_locks())

    def _read_graph_unlocked(self, *, ensure_durable: bool) -> DependencyGraphSnapshot:
        res = self.cell().read_latest(ensure_durable=ensure_durable)
        if isinstance(res, storage.CellReadEmpty):
            return DependencyGraphSnapshot()
        if isinstance(res, storage.CellReadIndeterminate):
            _fail("dependency_graph_indeterminate", res.reason, ProjectReasonCode.DURABILITY_UNKNOWN)
        return DependencyGraphSnapshot.from_cell_snapshot(res.snapshot)

    def read_dependency_graph(self, *, ensure_durable: bool = False) -> DependencyGraphSnapshot:
        """Read latest ``dependency-graph`` snapshot (safe under ``read_only_guard()``)."""
        kernel.require_strict_bool(ensure_durable, "ensure_durable")
        schema_key = self._locks.schema_key()
        with ExitStack() as stack:
            if not self._is_shared_lock_held(schema_key.canonical_path):
                acq = stack.enter_context(self._locks.shared(schema_key, create=False))
                if acq.is_missing:
                    return DependencyGraphSnapshot()
                if not acq.acquired:
                    _fail("schema_lock_unavailable", acq.reason, ProjectReasonCode.LOCK_CONTENDED)
            return self._read_graph_unlocked(ensure_durable=ensure_durable)

    def read_dependency_edge_page(
        self,
        page_ref: str,
        *,
        expected_digest: kernel.Digest | str | None = None,
        ensure_durable: bool = False,
    ) -> DependencyEdgePage:
        """Read and validate one immutable shard edge page (safe under ``read_only_guard()``)."""
        checked_ref = _validate_ref(page_ref, _PAGE_REF_RE, "edge_page_ref")
        sha = (
            None
            if expected_digest is None
            else (
                expected_digest.value
                if type(expected_digest) is kernel.Digest
                else kernel.Digest(expected_digest).value
            )
        )
        try:
            raw = storage.read_immutable_page(
                self._layout.dependency_graph_dir / checked_ref,
                max_bytes=DEPENDENCY_PAGE_MAX_BYTES,
                expected_sha256=sha,
                ensure_durable=ensure_durable,
            )
        except (storage.IoBoundaryViolationError, storage.ReadOnlyViolationError):
            raise
        except (storage.StorageError, OSError) as exc:
            raise kernel.FailClosedError(
                "corrupt_dependency_edge_page",
                str(exc),
                reason=project_reason(ProjectReasonCode.DURABILITY_UNKNOWN),
            ) from exc
        return DependencyEdgePage.from_envelope(raw)

    def read_dependency_tx(
        self,
        tx_ref: str,
        *,
        expected_digest: kernel.Digest | str | None = None,
        ensure_durable: bool = False,
    ) -> DependencyEdgeTx:
        """Read and validate one immutable dependency tx file (safe under ``read_only_guard()``)."""
        checked_ref = _validate_ref(tx_ref, _TX_REF_RE, "tx_ref")
        sha = (
            None
            if expected_digest is None
            else (
                expected_digest.value
                if type(expected_digest) is kernel.Digest
                else kernel.Digest(expected_digest).value
            )
        )
        try:
            raw = storage.read_immutable_page(
                self._layout.dependency_graph_dir / checked_ref,
                max_bytes=DEPENDENCY_TX_MAX_BYTES,
                expected_sha256=sha,
                ensure_durable=ensure_durable,
            )
        except (storage.IoBoundaryViolationError, storage.ReadOnlyViolationError):
            raise
        except (storage.StorageError, OSError) as exc:
            raise kernel.FailClosedError(
                "corrupt_dependency_tx",
                str(exc),
                reason=project_reason(ProjectReasonCode.DURABILITY_UNKNOWN),
            ) from exc
        return DependencyEdgeTx.from_envelope(raw)

    def _read_tx_chain(
        self,
        tx_ref: str,
        *,
        expected_digest: kernel.Digest | str | None = None,
        ensure_durable: bool = False,
    ) -> tuple[dict[str, tuple[kernel.TaskId, ...]], tuple[kernel.TaskId, ...], tuple[str, ...], str]:
        raw_chunks: list[DependencyEdgeEntry] = []
        removed: set[kernel.TaskId] = set()
        shards: set[str] = set()
        op_kind: str | None = None
        seen: set[str] = set()
        cursor: str | None = tx_ref
        cursor_digest: kernel.Digest | str | None = expected_digest
        while cursor is not None:
            if cursor in seen:
                _fail("corrupt_dependency_tx", f"Cycle in dependency tx chain at {cursor!r}.")
            seen.add(cursor)
            tx_doc = self.read_dependency_tx(cursor, expected_digest=cursor_digest, ensure_durable=ensure_durable)
            if op_kind is None:
                op_kind = tx_doc.op_kind
            elif tx_doc.op_kind != op_kind:
                _fail(
                    "corrupt_dependency_tx",
                    f"Mismatched op_kind in dependency tx chain at {cursor!r}: {tx_doc.op_kind!r} != {op_kind!r}.",
                )
            if tx_doc.chunks:
                raw_chunks.extend(tx_doc.chunks)
            else:
                for tid, deps in tx_doc.updates.items():
                    raw_chunks.append(DependencyEdgeEntry(task_id=kernel.TaskId(tid), depends_on=deps))
            removed.update(tx_doc.removed_task_ids)
            shards.update(tx_doc.affected_shards)
            if tx_doc.prev_page is None:
                cursor, cursor_digest = None, None
            else:
                cursor, cursor_digest = tx_doc.prev_page["ref"], tx_doc.prev_page["digest"]
        updates = _merge_chunked_edges(raw_chunks, record_label=f"tx:{tx_ref}")
        return updates, tuple(sorted(removed)), tuple(sorted(shards)), (op_kind or "edit_dependencies")

    def _read_shard_entries(
        self,
        shard_ref: DependencyEdgeShardRef,
        *,
        ensure_durable: bool = False,
    ) -> dict[str, tuple[kernel.TaskId, ...]]:
        raw_entries: list[DependencyEdgeEntry] = []
        seen: set[str] = set()
        cursor: DependencyEdgeShardRef | None = shard_ref
        page_count = 0
        while cursor is not None:
            if cursor.ref in seen:
                _fail("corrupt_dependency_edge_page", f"Cycle in dependency edge page chain at {cursor.ref!r}.")
            seen.add(cursor.ref)
            page = self.read_dependency_edge_page(
                cursor.ref,
                expected_digest=cursor.digest,
                ensure_durable=ensure_durable,
            )
            page_count += 1
            raw_entries.extend(page.items)
            cursor = page.prev_page
        if page_count != shard_ref.page_count or len(raw_entries) != shard_ref.entry_count:
            _fail(
                "corrupt_dependency_edge_page",
                f"Shard chain mismatch: pages={page_count}/{shard_ref.page_count}, "
                f"entries={len(raw_entries)}/{shard_ref.entry_count}.",
                ProjectReasonCode.DURABILITY_UNKNOWN,
            )
        return _merge_chunked_edges(raw_entries, record_label=f"shard:{shard_ref.ref}")

    def _read_all_edges(
        self,
        snapshot: DependencyGraphSnapshot,
        *,
        ensure_durable: bool = False,
    ) -> dict[str, tuple[kernel.TaskId, ...]]:
        edges: dict[str, tuple[kernel.TaskId, ...]] = {}
        for _shard, shard_ref in sorted(snapshot.edge_shards.items()):
            edges.update(self._read_shard_entries(shard_ref, ensure_durable=ensure_durable))
        return edges

    def read_shard_edges(
        self,
        shard_ref: DependencyEdgeShardRef,
        *,
        ensure_durable: bool = False,
    ) -> dict[str, tuple[kernel.TaskId, ...]]:
        """Read and verify one dependency edge shard chain."""
        return self._read_shard_entries(shard_ref, ensure_durable=ensure_durable)

    def _new_shard_edge_cache(
        self,
        snapshot: DependencyGraphSnapshot,
        *,
        ensure_durable: bool = False,
    ) -> _ShardEdgeCache:
        return _ShardEdgeCache(self, snapshot, ensure_durable=ensure_durable)

    def new_shard_edge_cache(
        self,
        snapshot: DependencyGraphSnapshot | None = None,
        *,
        ensure_durable: bool = False,
    ) -> _ShardEdgeCache:
        """Return a lazy per-shard edge cache bound to ``snapshot`` (or current head if omitted)."""
        resolved = snapshot if snapshot is not None else self.read_dependency_graph(ensure_durable=ensure_durable)
        return self._new_shard_edge_cache(resolved, ensure_durable=ensure_durable)

    @contextmanager
    def hold_verified_graph_locked(
        self,
        expected_rev: int,
        expected_incarnation: kernel.Incarnation | None,
        *,
        ensure_durable: bool = True,
    ) -> Iterator[tuple[bool, DependencyGraphSnapshot]]:
        """Hold ``SCHEMA(10, SH) -> DEPENDENCY_GRAPH(30, EX)`` and verify ``(graph_rev, cell_incarnation)``."""
        with hold_verified_graph_locked(
            self._locks,
            lambda *, ensure_durable: self._read_graph_unlocked(ensure_durable=ensure_durable),
            expected_rev=expected_rev,
            expected_incarnation=expected_incarnation,
            ensure_durable=ensure_durable,
        ) as result:
            yield result

    def read_edge_page_step(
        self,
        snapshot: DependencyGraphSnapshot | None = None,
        *,
        cursor: DependencyEdgeScanCursor | None = None,
        ensure_durable: bool = True,
        budget: kernel.WorkBudget | None = None,
    ) -> DependencyEdgePageStep:
        """Read at most one forward edge page bound to ``(graph_rev, cell_incarnation)``."""
        if snapshot is None:
            head_res: kernel.BudgetReservation | None = None
            if budget is not None:
                head_res = budget.reserve(max_operations=1, max_bytes=DEPENDENCY_GRAPH_MAX_BYTES)
                if head_res is None:
                    return DependencyEdgePageStep(
                        graph_rev=0 if cursor is None else cursor.graph_rev,
                        graph_incarnation=None if cursor is None else cursor.graph_incarnation,
                        shard=None,
                        page_ref=None,
                        page=None,
                        next_cursor=cursor,
                        done=False,
                        exhausted_reason=budget.snapshot().exhaustion_reason,
                    )
            head_committed = False
            try:
                resolved = self.read_dependency_graph(ensure_durable=ensure_durable)
                actual_bytes = len(storage.canonical_json_bytes(resolved.to_payload(), record_type="dependency_graph"))
                if budget is not None and head_res is not None:
                    budget.commit(head_res, actual_operations=1, actual_bytes=actual_bytes)
                    head_committed = True
            except BaseException:
                if budget is not None and head_res is not None and not head_committed:
                    budget.release(head_res)
                raise
        else:
            resolved = snapshot
        return read_dependency_edge_page_step(
            self,
            resolved,
            cursor=cursor,
            ensure_durable=ensure_durable,
            budget=budget,
        )

    def read_all_edges(
        self,
        snapshot: DependencyGraphSnapshot | None = None,
        *,
        ensure_durable: bool = False,
    ) -> dict[str, tuple[kernel.TaskId, ...]]:
        """Read all dependency edges from ``snapshot`` (or current head if omitted)."""
        resolved = snapshot if snapshot is not None else self.read_dependency_graph(ensure_durable=ensure_durable)
        return self._read_all_edges(resolved, ensure_durable=ensure_durable)

    @staticmethod
    def batch_would_create_cycle(
        existing_edges: Mapping[str, Collection[str]],
        batch_updates: Mapping[str, Collection[str]],
    ) -> bool:
        """Return ``True`` iff applying ``batch_updates`` onto ``existing_edges`` introduces a cycle."""
        has_cycle, _cycle_node = _batch_would_create_cycle(existing_edges, batch_updates)
        return has_cycle

    def batch_would_create_cycle_reachable(
        self,
        batch_updates: Mapping[str, Collection[str]],
        *,
        snapshot: DependencyGraphSnapshot | None = None,
        ensure_durable: bool = False,
    ) -> bool:
        """Return ``True`` iff ``batch_updates`` introduces a cycle, reading only reachable edge shards."""
        if not batch_updates:
            return False
        resolved = snapshot if snapshot is not None else self.read_dependency_graph(ensure_durable=ensure_durable)
        cache = self._new_shard_edge_cache(resolved, ensure_durable=ensure_durable)
        has_cycle, _cycle_node = _reachable_batch_would_create_cycle(
            batch_updates,
            lambda node: tuple(dep.value for dep in cache.get_edges(node)),
        )
        return has_cycle

    def list_dependents(
        self,
        task_id: kernel.TaskId | str,
        *,
        ensure_durable: bool = False,
    ) -> tuple[kernel.TaskId, ...]:
        """Return all direct dependents of ``task_id`` (including terminal direct dependents)."""
        target = _task_id_str(task_id)
        snapshot = self.read_dependency_graph(ensure_durable=ensure_durable)
        dependents: set[kernel.TaskId] = set()
        for src_id, deps in self._read_all_edges(snapshot, ensure_durable=ensure_durable).items():
            if any(dep.value == target for dep in deps):
                dependents.add(kernel.TaskId(src_id))
        return tuple(sorted(dependents))

    def has_live_dependents(
        self,
        task_id: kernel.TaskId | str,
        *,
        ensure_durable: bool = False,
    ) -> bool:
        """Return ``True`` if any existing Task in the graph depends directly on ``task_id``."""
        return bool(self.list_dependents(task_id, ensure_durable=ensure_durable))

    def _write_shard_pages(
        self,
        shard: str,
        entries: Mapping[str, tuple[kernel.TaskId, ...]],
        *,
        rev: int,
        tx_id: kernel.TxId,
    ) -> DependencyEdgeShardRef:
        budget = storage.PageBudget(max_items=DEPENDENCY_PAGE_MAX_ITEMS, max_bytes=DEPENDENCY_PAGE_MAX_BYTES)
        rows: list[dict[str, Any]] = []
        for tid, deps in sorted(entries.items()):
            if deps:
                rows.extend(_chunk_task_edges(tid, deps))
        slices = (
            storage.pack_pages(rows, budget=budget, header_overhead_bytes=_PAGE_HEADER_OVERHEAD_BYTES)
            if rows
            else (storage.PageSlice(page_index=0, items=(), estimated_bytes=_PAGE_HEADER_OVERHEAD_BYTES),)
        )
        pages_dir = self._layout.dependency_pages_dir
        staging_dir = self._staging.generation_dir()
        self._storage.ensure_directory(pages_dir, mode=0o755)
        self._storage.ensure_directory(staging_dir, mode=0o755)
        tx_hash = _tx_hash(tx_id)
        prev_ref: DependencyEdgeShardRef | None = None
        for page_slice in slices:
            filename = f"s{shard}.r{rev:010d}.{tx_hash}.p{page_slice.page_index:04d}.{secrets.token_hex(4)}.json"
            envelope = {
                "schema_format": FORMAT_VERSION,
                "kind": DEPENDENCY_EDGE_PAGE_KIND,
                "shard": shard,
                "rev": rev,
                "tx_id": tx_id.value,
                "prev_page": None if prev_ref is None else prev_ref.to_dict(),
                "items": list(page_slice.items),
            }
            receipt = storage.write_immutable_page(
                pages_dir / filename,
                envelope,
                budget=budget,
                staging_dir=staging_dir,
            )
            prev_ref = DependencyEdgeShardRef(
                ref=f"pages/{filename}",
                digest=kernel.Digest(receipt.sha256),
                page_count=page_slice.page_index + 1,
                entry_count=sum(len(s.items) for s in slices[: page_slice.page_index + 1]),
            )
        self._storage.fsync_directory(pages_dir)
        assert prev_ref is not None
        return prev_ref

    def _write_tx_record(
        self,
        *,
        graph_rev: int,
        tx_id: kernel.TxId,
        op_kind: str,
        updates: Mapping[str, tuple[kernel.TaskId, ...]],
        removed_task_ids: Sequence[kernel.TaskId],
        affected_shards: Sequence[str],
        created_at: str,
    ) -> UnmaterializedDependencyTxRef:
        budget = storage.PageBudget(max_items=DEPENDENCY_TX_MAX_ITEMS, max_bytes=DEPENDENCY_TX_MAX_BYTES)
        rows: list[dict[str, Any]] = []
        for tid, deps in sorted(updates.items()):
            rows.extend(_chunk_task_edges(tid, deps))
        slices = (
            storage.pack_pages(rows, budget=budget, header_overhead_bytes=_TX_HEADER_OVERHEAD_BYTES)
            if rows
            else (storage.PageSlice(page_index=0, items=(), estimated_bytes=_TX_HEADER_OVERHEAD_BYTES),)
        )
        tx_dir = self._layout.dependency_tx_dir
        staging_dir = self._staging.generation_dir()
        self._storage.ensure_directory(tx_dir, mode=0o755)
        self._storage.ensure_directory(staging_dir, mode=0o755)
        tx_hash = _tx_hash(tx_id)
        shards_sorted = sorted(set(affected_shards))
        removed_sorted = [tid.value for tid in sorted(set(removed_task_ids))]
        prev_meta: dict[str, str] | None = None
        last_ref = ""
        last_digest = ""
        for idx, page_slice in enumerate(slices):
            is_head = idx == len(slices) - 1
            filename = (
                f"{graph_rev:010d}.{tx_hash}.json"
                if is_head
                else f"{graph_rev:010d}.{tx_hash}.p{idx:06d}.{secrets.token_hex(4)}.json"
            )
            envelope = {
                "schema_format": FORMAT_VERSION,
                "kind": DEPENDENCY_EDGE_TX_KIND,
                "graph_rev": graph_rev,
                "tx_id": tx_id.value,
                "op_kind": op_kind,
                "items": list(page_slice.items),
                "removed_task_ids": removed_sorted if is_head else [],
                "affected_shards": shards_sorted,
                "prev_page": prev_meta,
                "created_at": created_at,
            }
            try:
                receipt = storage.write_immutable_page(
                    tx_dir / filename,
                    envelope,
                    budget=budget,
                    staging_dir=staging_dir,
                )
                last_digest = receipt.sha256
            except storage.AlreadyExistsError:
                if not is_head:
                    raise
                last_digest = self._verify_existing_tx_head(
                    f"tx/{filename}",
                    graph_rev=graph_rev,
                    tx_id=tx_id,
                    op_kind=op_kind,
                    updates=updates,
                    removed_task_ids=removed_task_ids,
                    affected_shards=shards_sorted,
                )
            last_ref = f"tx/{filename}"
            prev_meta = {"ref": last_ref, "digest": last_digest}
        self._storage.fsync_directory(tx_dir)
        affected_count = len(set(updates) | {tid.value for tid in removed_task_ids})
        return UnmaterializedDependencyTxRef(
            graph_rev=graph_rev,
            tx_id=tx_id,
            tx_ref=last_ref,
            tx_digest=kernel.Digest(last_digest),
            affected_count=affected_count,
            materialization_cursor=0,
        )

    def _validate_graph_head_budget(self, payload: Mapping[str, Any], tx_id: kernel.TxId) -> None:
        encoded_size = storage.encoded_json_size({"cell": {**_CELL_STUB, "tx_id": tx_id.value}, "payload": payload})
        if encoded_size > DEPENDENCY_GRAPH_MAX_BYTES:
            raise storage.RecordSizeError("dependency_graph_head", encoded_size, DEPENDENCY_GRAPH_MAX_BYTES)

    def _publish_graph_cas(
        self,
        expected_rev: int,
        payload: Mapping[str, Any],
        *,
        tx_id: kernel.TxId,
        expected_incarnation: kernel.Incarnation | None,
        base_snapshot: storage.CellSnapshot | None = None,
        inject_before_cas: Callable[[int], None] | None = None,
    ) -> storage.CasOutcome:
        self._validate_graph_head_budget(payload, tx_id)
        if inject_before_cas is not None:
            inject_before_cas(expected_rev)
        cell = self.cell()
        nonce = secrets.token_hex(16)
        target_rev = expected_rev + 1
        return cell.cas_publish(
            expected_rev,
            payload,
            tx_id=tx_id.value,
            commit_nonce=nonce,
            causal_chain_verifier=lambda head_rev, _tx, n: cell.verify_hash_chain_membership(head_rev, target_rev, n),
            expected_incarnation=None if expected_incarnation is None else expected_incarnation.value,
            base_snapshot=base_snapshot,
        )

    def _materialize_task_update_locked(
        self,
        task: TaskAggregate,
        *,
        depends_on_task_ids: tuple[kernel.TaskId, ...],
        graph_rev: int,
        tx_id: kernel.TxId,
        op_kind: str,
        updated_at: str,
        inject_before_cas: Callable[[kernel.TaskId, int], None] | None = None,
    ) -> tuple[TaskAggregate, storage.CasOutcome]:
        if task.rev is None or task.cell_incarnation is None:
            _fail("corrupt_task_record", f"Task {task.task_id.value!r} missing rev/cell_incarnation.")
        target_rev = task.rev.value + 1
        nonce = secrets.token_hex(16)
        input_digest = kernel.Digest(
            storage.canonical_json_digest(
                {
                    "task_id": task.task_id.value,
                    "depends_on_task_ids": [t.value for t in depends_on_task_ids],
                    "graph_rev": graph_rev,
                }
            )
        )
        decision = TxDecisionRecord(
            tx_id=tx_id,
            subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
            op_kind=op_kind,
            outcome="committed",
            commit_nonce=nonce,
            input_digest=input_digest,
            rev=target_rev,
            summary={"graph_rev": graph_rev, "dep_count": len(depends_on_task_ids)},
        )
        bounded_task, pre_commit = self._tasks.prepare_overflows(
            task,
            tx_id=tx_id,
            depends_on_task_ids=depends_on_task_ids,
            add_decisions=(decision,),
            dependency_graph_rev=graph_rev,
            updated_at=updated_at,
        )
        pre_commit()
        if inject_before_cas is not None:
            inject_before_cas(task.task_id, task.rev.value)
        task_cell = self._tasks.cell(task.task_id)
        outcome = task_cell.cas_publish(
            task.rev.value,
            bounded_task.to_payload(),
            tx_id=tx_id.value,
            commit_nonce=nonce,
            causal_chain_verifier=self._tasks.build_causal_chain_verifier(task.task_id),
            expected_incarnation=task.cell_incarnation.value,
        )
        return bounded_task, outcome

    def _clear_unmaterialized_ref_locked(
        self,
        clear_tx_id: kernel.TxId,
        *,
        updated_at: str,
        actor_tx_id: kernel.TxId,
    ) -> DependencyGraphSnapshot:
        graph = self._read_graph_unlocked(ensure_durable=True)
        remaining = tuple(ref for ref in graph.unmaterialized_tx_refs if ref.tx_id != clear_tx_id)
        if len(remaining) == len(graph.unmaterialized_tx_refs):
            return graph
        next_rev = graph.graph_rev + 1
        updated_graph = DependencyGraphSnapshot(
            graph_rev=next_rev,
            latest_tx_ref=graph.latest_tx_ref,
            unmaterialized_tx_refs=remaining,
            edge_shards=graph.edge_shards,
            updated_at=updated_at,
        )
        outcome = self._publish_graph_cas(
            graph.graph_rev,
            updated_graph.to_payload(),
            tx_id=actor_tx_id,
            expected_incarnation=graph.cell_incarnation,
        )
        if isinstance(outcome, storage.Won):
            return self._read_graph_unlocked(ensure_durable=True)
        if isinstance(outcome, storage.Unknown):
            _fail(
                "dependency_graph_tx_indeterminate",
                f"Failed clearing unmaterialized ref {clear_tx_id.value!r}: {outcome.reason}",
                ProjectReasonCode.TX_INDETERMINATE,
            )
        return self._read_graph_unlocked(ensure_durable=True)

    def _plan_edit_locks_and_scopes(
        self,
        req: DependencyEditRequest,
        *,
        target_task: TaskAggregate | None,
        old_deps: Collection[kernel.TaskId],
    ) -> tuple[tuple[LockSpec, ...], set[kernel.ScopeKey], tuple[kernel.ScopeKey, ...]]:
        lock_specs: list[LockSpec] = [LockSpec(self._locks.dependency_graph_key(), mode="exclusive")]
        group_names: set[kernel.GroupName] = set()
        if target_task is not None and target_task.group_name is not None:
            group_names.add(target_task.group_name)
        for group_name in sorted(group_names):
            lock_specs.append(LockSpec(self._locks.group_key(group_name), mode="exclusive"))

        task_ids = {req.task_id, *old_deps, *req.depends_on_task_ids}
        for tid in sorted(task_ids):
            lock_specs.append(LockSpec(self._locks.task_key(tid), mode="exclusive"))

        dep_shard_scopes = {
            dependency_shard_scope_key(tid) for tid in (req.task_id, *old_deps, *req.depends_on_task_ids)
        }
        sorted_dep_shards = tuple(sorted(dep_shard_scopes, key=lambda s: s.value))
        planned_scope_keys: set[kernel.ScopeKey] = {_DEP_GRAPH_SCOPE, *sorted_dep_shards}
        if target_task is not None:
            planned_scope_keys.add(_task_ready_owner(target_task))
            planned_scope_keys.add(observation_shard_scope_key(req.task_id))
        return tuple(lock_specs), planned_scope_keys, sorted_dep_shards

    def _read_prereq_submission_state(self, op_id: kernel.OperationId) -> str | None:
        manifest_cell = storage.VersionedCasCell(
            self._layout.submission_manifest_dir(op_id),
            self._staging,
            max_bytes=SUBMISSION_MANIFEST_MAX_BYTES,
        )
        res = manifest_cell.read_latest(ensure_durable=True)
        if isinstance(res, storage.CellReadEmpty):
            return None
        if isinstance(res, storage.CellReadIndeterminate):
            _fail("submission_manifest_indeterminate", res.reason, ProjectReasonCode.DURABILITY_UNKNOWN)
        assert isinstance(res, storage.CellReadPresent)
        return SubmissionManifest.from_cell_snapshot(res.snapshot).state

    def _validate_edit_targets_locked(
        self,
        req: DependencyEditRequest,
    ) -> tuple[TaskAggregate, tuple[kernel.TaskId, ...]]:
        if self._tasks.has_tombstone(req.task_id):
            raise kernel.ConflictError("task_cleaned", f"Target task {req.task_id.value!r} has been cleaned.")
        target = self._tasks.read_task(req.task_id, ensure_durable=True)
        if target is None:
            raise kernel.ValidationError("task_not_found", f"Target task {req.task_id.value!r} not found.")
        if target.phase in kernel.TERMINAL_TASK_PHASES:
            raise kernel.ConflictError(
                "task_terminal",
                f"Cannot edit dependencies of terminal task {req.task_id.value!r} ({target.phase}).",
            )
        if target.control.cleanup_pending:
            raise kernel.ConflictError(
                "task_cleanup_pending",
                f"Cannot edit dependencies of task {req.task_id.value!r} pending cleanup.",
            )
        for prereq in req.depends_on_task_ids:
            if self._tasks.has_tombstone(prereq):
                raise kernel.ConflictError("task_cleaned", f"Prerequisite task {prereq.value!r} has been cleaned.")
            prereq_task = self._tasks.read_task(prereq, ensure_durable=True)
            if prereq_task is None:
                raise kernel.ValidationError("prereq_not_found", f"Prerequisite task {prereq.value!r} not found.")
            if prereq_task.control.cleanup_pending or prereq_task.control.cleanup_op_id is not None:
                raise kernel.ConflictError(
                    "task_cleanup_pending",
                    f"Prerequisite task {prereq.value!r} is pending cleanup.",
                )
            if prereq_task.submission_op_id is not None:
                manifest_state = self._read_prereq_submission_state(prereq_task.submission_op_id)
                if manifest_state != "COMMITTED":
                    raise kernel.ConflictError(
                        "prereq_not_committed",
                        f"Prerequisite task {prereq.value!r} submission is not COMMITTED ({manifest_state!r}).",
                    )
        old_deps = self._tasks.resolve_depends_on_task_ids(target)
        return target, old_deps

    def edit_dependencies(
        self,
        req: DependencyEditRequest,
        *,
        actor: kernel.VerifiedActor,
        updated_at: datetime | str | None = None,
        mutation_fence: storage.MutationFence | None = None,
        require_class_a: bool | None = None,
        _inject_before_graph_cas: Callable[[int], None] | None = None,
        _inject_crash_after_graph_cas: Callable[[int], None] | None = None,
    ) -> DependencyGraphDecision:
        """Atomically edit ``req.task_id``'s dependencies with physical CAS cycle prevention."""
        if type(req) is not DependencyEditRequest:
            raise kernel.ValidationError("invalid_request", "Expected DependencyEditRequest.")
        _require_actor(actor).require(kernel.PrincipalCapabilities.MUTATE_QUEUE_CONTROL, operation="edit_dependencies")
        if req.task_id in req.depends_on_task_ids:
            raise DependencyCycleError(
                f"Task {req.task_id.value!r} cannot depend on itself.",
                task_id=req.task_id,
            )
        resolved_updated_at = _normalize_utc(updated_at)

        for attempt in range(_MAX_CAS_RETRIES):
            tx_id = _retry_tx_id(req.tx_id, attempt, prefix="dep")
            pre_graph = self.read_dependency_graph(ensure_durable=False)
            if len(pre_graph.unmaterialized_tx_refs) >= MAX_UNMATERIALIZED_TX_REFS:
                self.materialize_pending_dependency_tx(
                    actor=actor,
                    updated_at=resolved_updated_at,
                    mutation_fence=mutation_fence,
                    require_class_a=require_class_a,
                )
                pre_graph = self.read_dependency_graph(ensure_durable=False)
                if len(pre_graph.unmaterialized_tx_refs) >= MAX_UNMATERIALIZED_TX_REFS:
                    raise kernel.ConflictError(
                        "dependency_unmaterialized_tx_limit",
                        f"unmaterialized_tx_refs at limit ({MAX_UNMATERIALIZED_TX_REFS}); backpressure active.",
                    )

            pre_target = self._tasks.read_task(req.task_id, ensure_durable=False)
            if pre_target is None and self._tasks.has_tombstone(req.task_id):
                raise kernel.ConflictError("task_cleaned", f"Target task {req.task_id.value!r} has been cleaned.")
            if pre_target is None:
                raise kernel.ValidationError("task_not_found", f"Target task {req.task_id.value!r} not found.")
            pre_old_deps = set(self._tasks.resolve_depends_on_task_ids(pre_target))
            target_shard_pre = _shard_name(req.task_id)
            if target_shard_pre in pre_graph.edge_shards:
                pre_shard_entries = self._read_shard_entries(pre_graph.edge_shards[target_shard_pre])
                pre_old_deps.update(pre_shard_entries.get(req.task_id.value, ()))
            pre_owner = _task_ready_owner(pre_target)
            pre_group = pre_target.group_name
            lock_specs, planned_scope_keys, affected_dep_shards = self._plan_edit_locks_and_scopes(
                req,
                target_task=pre_target,
                old_deps=pre_old_deps,
            )
            existing_lock_paths = {spec.key.canonical_path for spec in lock_specs}
            scope_lock_specs = tuple(
                LockSpec(self._locks.scope_key(sk), mode="exclusive")
                for sk in sorted(planned_scope_keys, key=lambda s: s.value)
                if self._locks.scope_key(sk).canonical_path not in existing_lock_paths
            )
            retry_needed = False

            def _action() -> (
                tuple[DependencyGraphDecision, list[DomainEvent]] | TxCommitResult[DependencyGraphDecision]
            ):
                nonlocal retry_needed
                target, current_task_deps = self._validate_edit_targets_locked(req)
                if _task_ready_owner(target) != pre_owner or target.group_name != pre_group:
                    retry_needed = True
                    return TxCommitResult(outcome="lost", value=None)
                if not set(current_task_deps).issubset(pre_old_deps):
                    retry_needed = True
                    return TxCommitResult(outcome="lost", value=None)

                graph = self._read_graph_unlocked(ensure_durable=True)
                if len(graph.unmaterialized_tx_refs) >= MAX_UNMATERIALIZED_TX_REFS:
                    retry_needed = True
                    return TxCommitResult(outcome="lost", value=None)
                if req.expected_graph_rev is not None and not req.expected_graph_rev.matches(
                    kernel.Revision(graph.graph_rev)
                ):
                    raise kernel.ConflictError(
                        "dependency_graph_rev_mismatch",
                        f"Expected graph rev {req.expected_graph_rev}, got {graph.graph_rev}.",
                    )

                edges = self._read_all_edges(graph, ensure_durable=True)
                if would_create_cycle(edges, req.task_id, req.depends_on_task_ids):
                    raise DependencyCycleError(
                        f"Editing dependencies of {req.task_id.value!r} would create a cycle.",
                        task_id=req.task_id,
                    )

                prev_graph_deps = edges.get(req.task_id.value, current_task_deps)
                if not set(prev_graph_deps).issubset(pre_old_deps):
                    retry_needed = True
                    return TxCommitResult(outcome="lost", value=None)
                new_graph_rev = graph.graph_rev + 1
                target_min_rev = (target.rev.value + 1) if target.rev is not None else 1
                target_shard = _shard_name(req.task_id)
                affected_shards = sorted(
                    {
                        target_shard,
                        *(_shard_name(d) for d in prev_graph_deps),
                        *(_shard_name(d) for d in req.depends_on_task_ids),
                    }
                )
                dep_shard_keys = tuple(
                    sorted({kernel.ScopeKey(f"dep:{s}") for s in affected_shards}, key=lambda s: s.value)
                )
                target_owner_key = _task_ready_owner(target)
                target_obs_key = observation_shard_scope_key(req.task_id)
                fresh_touches = (
                    _graph_scope_touch(
                        tx_subject_id="dependency-graph",
                        min_source_rev=new_graph_rev,
                        expected_graph_rev=new_graph_rev,
                        op_kind=req.op_kind,
                        scope_key=_DEP_GRAPH_SCOPE,
                    ),
                    *(
                        _graph_scope_touch(
                            tx_subject_id=sk.value,
                            min_source_rev=new_graph_rev,
                            expected_graph_rev=new_graph_rev,
                            op_kind=req.op_kind,
                            scope_key=sk,
                        )
                        for sk in dep_shard_keys
                    ),
                    _graph_scope_touch(
                        tx_subject_id=req.task_id.value,
                        min_source_rev=target_min_rev,
                        expected_graph_rev=new_graph_rev,
                        op_kind=req.op_kind,
                        scope_key=target_owner_key,
                        entity_kind="task",
                        subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
                    ),
                    _graph_scope_touch(
                        tx_subject_id=req.task_id.value,
                        min_source_rev=target_min_rev,
                        expected_graph_rev=new_graph_rev,
                        op_kind=req.op_kind,
                        scope_key=target_obs_key,
                        entity_kind="task",
                        subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
                    ),
                )
                if not all(touch.scope_key in planned_scope_keys for touch in fresh_touches):
                    retry_needed = True
                    return TxCommitResult(outcome="lost", value=None)
                self._tx._mark_scope_fences(
                    fresh_touches,
                    tx_id=tx_id,
                    updated_at=resolved_updated_at,
                    actor=actor,
                )
                shard_entries = (
                    dict(self._read_shard_entries(graph.edge_shards[target_shard], ensure_durable=True))
                    if target_shard in graph.edge_shards
                    else {}
                )
                if req.depends_on_task_ids:
                    shard_entries[req.task_id.value] = req.depends_on_task_ids
                else:
                    shard_entries.pop(req.task_id.value, None)

                new_shard_ref = self._write_shard_pages(
                    target_shard,
                    shard_entries,
                    rev=new_graph_rev,
                    tx_id=tx_id,
                )
                tx_ref = self._write_tx_record(
                    graph_rev=new_graph_rev,
                    tx_id=tx_id,
                    op_kind=req.op_kind,
                    updates={req.task_id.value: req.depends_on_task_ids},
                    removed_task_ids=(),
                    affected_shards=affected_shards,
                    created_at=resolved_updated_at,
                )
                next_edge_shards = dict(graph.edge_shards)
                next_edge_shards[target_shard] = new_shard_ref
                next_graph = DependencyGraphSnapshot(
                    graph_rev=new_graph_rev,
                    latest_tx_ref=tx_ref,
                    unmaterialized_tx_refs=(*graph.unmaterialized_tx_refs, tx_ref),
                    edge_shards=next_edge_shards,
                    updated_at=resolved_updated_at,
                )
                cas_outcome = self._publish_graph_cas(
                    graph.graph_rev,
                    next_graph.to_payload(),
                    tx_id=tx_id,
                    expected_incarnation=graph.cell_incarnation,
                    inject_before_cas=_inject_before_graph_cas,
                )
                if isinstance(cas_outcome, storage.Lost):
                    winning_graph = self._read_graph_unlocked(ensure_durable=True)
                    winning_edges = self._read_all_edges(winning_graph, ensure_durable=True)
                    if would_create_cycle(winning_edges, req.task_id, req.depends_on_task_ids):
                        raise DependencyCycleError(
                            f"Concurrent edit created a cycle involving {req.task_id.value!r}.",
                            task_id=req.task_id,
                        )
                    retry_needed = True
                    return TxCommitResult(outcome="lost", value=None)
                if isinstance(cas_outcome, storage.Unknown):
                    _fail(
                        "dependency_graph_tx_indeterminate",
                        f"dependency-graph CAS unknown: {cas_outcome.reason}",
                        ProjectReasonCode.TX_INDETERMINATE,
                    )

                if _inject_crash_after_graph_cas is not None:
                    _inject_crash_after_graph_cas(new_graph_rev)

                bounded_task, task_outcome = self._materialize_task_update_locked(
                    target,
                    depends_on_task_ids=req.depends_on_task_ids,
                    graph_rev=new_graph_rev,
                    tx_id=tx_id,
                    op_kind=req.op_kind,
                    updated_at=resolved_updated_at,
                )
                materialized = isinstance(task_outcome, storage.Won)
                final_task_rev: kernel.Revision | None = None
                final_graph_rev = new_graph_rev
                events: list[DomainEvent] = [
                    DependencyGraphUpdatedEvent(
                        graph_rev=kernel.Revision(new_graph_rev),
                        tx_id=tx_id,
                        affected_task_ids=(req.task_id,),
                        affected_dep_shards=affected_dep_shards,
                    )
                ]
                if materialized:
                    assert isinstance(task_outcome, storage.Won)
                    final_task_rev = kernel.Revision(task_outcome.proof.rev)
                    cleared = self._clear_unmaterialized_ref_locked(
                        tx_id,
                        updated_at=resolved_updated_at,
                        actor_tx_id=_new_tx_id("dep-clr"),
                    )
                    final_graph_rev = cleared.graph_rev
                    owner = _task_ready_owner(target)
                    events.append(
                        TaskUpsertedEvent(
                            task_id=req.task_id,
                            task_rev=final_task_rev,
                            tx_id=tx_id,
                            previous_ready_owner=owner,
                            current_ready_owner=owner,
                            entered_terminal=False,
                            snapshot=bounded_task,
                        )
                    )
                decision = DependencyGraphDecision(
                    graph_rev=kernel.Revision(final_graph_rev),
                    tx_id=tx_id,
                    task_id=req.task_id,
                    depends_on_task_ids=req.depends_on_task_ids,
                    previous_depends_on_task_ids=prev_graph_deps,
                    affected_shards=affected_dep_shards,
                    materialized=materialized,
                    task_rev=final_task_rev,
                    tx_ref=tx_ref.tx_ref,
                    tx_digest=tx_ref.tx_digest,
                    events=tuple(events),
                )
                return decision, events

            tx_result = self._tx.run_locked_tx(
                locks=(*lock_specs, *scope_lock_specs),
                scope_touches=(),
                tx_id=tx_id,
                action=_action,
                actor=actor,
                updated_at=resolved_updated_at,
                mutation_fence=mutation_fence,
                require_class_a=require_class_a,
            )
            if not retry_needed:
                assert tx_result.value is not None
                return tx_result.value

        raise kernel.ConflictError(
            "dependency_graph_cas_conflict",
            f"Exceeded {_MAX_CAS_RETRIES} retries editing dependencies for {req.task_id.value!r}.",
        )

    def materialize_pending_dependency_tx(
        self,
        *,
        actor: kernel.VerifiedActor,
        max_txs: int | None = None,
        updated_at: datetime | str | None = None,
        mutation_fence: storage.MutationFence | None = None,
        require_class_a: bool | None = None,
        _inject_before_task_cas: Callable[[kernel.TaskId, int], None] | None = None,
    ) -> int:
        """Idempotently materialize ``unmaterialized_tx_refs`` onto affected Tasks and clear refs."""
        _require_any_capability(
            actor,
            kernel.PrincipalCapabilities.ADVANCE_OBLIGATION | kernel.PrincipalCapabilities.MUTATE_QUEUE_CONTROL,
            fallback_required=kernel.PrincipalCapabilities.ADVANCE_OBLIGATION,
            operation="materialize_pending_dependency_tx",
        )
        if max_txs is not None:
            kernel.require_strict_int(max_txs, "max_txs", min_value=1)
        resolved_updated_at = _normalize_utc(updated_at)

        snapshot = self.read_dependency_graph(ensure_durable=True)
        pending = sorted(snapshot.unmaterialized_tx_refs, key=lambda ref: (ref.graph_rev, ref.tx_id.value))
        if max_txs is not None:
            pending = pending[:max_txs]
        if not pending:
            return 0

        materialized_count = 0
        for ref in pending:
            updates, removed_ids, shard_strs, op_kind = self._read_tx_chain(
                ref.tx_ref,
                expected_digest=ref.tx_digest,
                ensure_durable=True,
            )
            affected_task_ids = sorted({*(kernel.TaskId(t) for t in updates), *removed_ids})
            completed = False
            carried_events: list[DomainEvent] = []
            try:
                for _plan_attempt in range(_MAX_CAS_RETRIES):
                    group_names: set[kernel.GroupName] = set()
                    scope_keys: set[kernel.ScopeKey] = {_DEP_GRAPH_SCOPE}
                    for shard_str in shard_strs:
                        scope_keys.add(kernel.ScopeKey(f"dep:{shard_str}"))
                    for tid in affected_task_ids:
                        t_pre = self._tasks.read_task(tid, ensure_durable=False)
                        if t_pre is None:
                            continue
                        if t_pre.group_name is not None:
                            group_names.add(t_pre.group_name)
                        scope_keys.add(_task_ready_owner(t_pre))
                        scope_keys.add(observation_shard_scope_key(tid))

                    locked_groups = frozenset(group_names)
                    marked_scopes = frozenset(scope_keys)

                    def _task_locks_covered(
                        t: TaskAggregate,
                        _groups: frozenset[kernel.GroupName] = locked_groups,
                        _scopes: frozenset[kernel.ScopeKey] = marked_scopes,
                    ) -> bool:
                        if t.group_name is not None and t.group_name not in _groups:
                            return False
                        if _task_ready_owner(t) not in _scopes:
                            return False
                        return observation_shard_scope_key(t.task_id) in _scopes

                    lock_specs: list[LockSpec] = [LockSpec(self._locks.dependency_graph_key(), mode="exclusive")]
                    for gn in sorted(group_names):
                        lock_specs.append(LockSpec(self._locks.group_key(gn), mode="exclusive"))
                    for tid in affected_task_ids:
                        lock_specs.append(LockSpec(self._locks.task_key(tid), mode="exclusive"))
                    seen_lock_paths = {spec.key.canonical_path for spec in lock_specs}
                    for sk in sorted(scope_keys):
                        sk_lock = LockSpec(self._locks.scope_key(sk), mode="exclusive")
                        if sk_lock.key.canonical_path not in seen_lock_paths:
                            seen_lock_paths.add(sk_lock.key.canonical_path)
                            lock_specs.append(sk_lock)

                    clr_tx_id = _new_tx_id("dep-mat")
                    replan_needed = False

                    def _mat_action(
                        _ref: UnmaterializedDependencyTxRef = ref,
                        _updates: Mapping[str, tuple[kernel.TaskId, ...]] = updates,
                        _op_kind: str = op_kind,
                        _clr_tx_id: kernel.TxId = clr_tx_id,
                        _is_covered: Callable[[TaskAggregate], bool] = _task_locks_covered,
                        _carried: list[DomainEvent] = carried_events,
                    ) -> tuple[bool, list[DomainEvent]] | TxCommitResult[bool]:
                        nonlocal replan_needed
                        self._read_graph_unlocked(ensure_durable=True)
                        for tid_str, new_deps in sorted(_updates.items()):
                            tid = kernel.TaskId(tid_str)
                            if self._tasks.has_tombstone(tid):
                                continue
                            task = self._tasks.read_task(tid, ensure_durable=True)
                            if task is None:
                                _fail(
                                    "dependency_materialization_task_missing",
                                    f"Cannot materialize graph rev {_ref.graph_rev} onto missing "
                                    f"non-tombstoned task {tid.value!r}; retaining pending ref {_ref.tx_id.value!r}.",
                                )
                            if task.dependency_graph_rev >= _ref.graph_rev:
                                continue
                            if not _is_covered(task):
                                replan_needed = True
                                return TxCommitResult(outcome="lost", value=None)

                            use_distinct_tx = len(_updates) > 1
                            resolved = False
                            for _mat_attempt in range(_MAX_CAS_RETRIES):
                                task_tx_id = _new_tx_id("dep-mat") if use_distinct_tx else _ref.tx_id
                                owner = _task_ready_owner(task)
                                obs = observation_shard_scope_key(tid)
                                min_task_rev = (task.rev.value + 1) if task.rev is not None else 1
                                candidate_touches = (
                                    _graph_scope_touch(
                                        tx_subject_id=tid.value,
                                        min_source_rev=min_task_rev,
                                        expected_graph_rev=_ref.graph_rev,
                                        op_kind=_op_kind,
                                        scope_key=owner,
                                        entity_kind="task",
                                        subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
                                    ),
                                    _graph_scope_touch(
                                        tx_subject_id=tid.value,
                                        min_source_rev=min_task_rev,
                                        expected_graph_rev=_ref.graph_rev,
                                        op_kind=_op_kind,
                                        scope_key=obs,
                                        entity_kind="task",
                                        subject_kind=kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,
                                    ),
                                )
                                if use_distinct_tx:
                                    touches_to_mark = candidate_touches
                                else:
                                    pending_to_skip: list[ScopeTouch] = []
                                    for touch in candidate_touches:
                                        snap = self._tx.scope_fences._load_for_write(touch.scope_key)
                                        existing = None
                                        if snap is not None:
                                            existing = snap.pending.get(task_tx_id.value)
                                            if existing is None and snap.overflow_root_ref is not None:
                                                for item in self._tx.scope_fences.iter_pending_intents(
                                                    snap, ensure_durable=True
                                                ):
                                                    if item.tx_id == task_tx_id:
                                                        existing = item
                                                        break
                                        if existing is not None and existing.subject_id == tid.value:
                                            continue
                                        pending_to_skip.append(touch)
                                    touches_to_mark = tuple(pending_to_skip)
                                if touches_to_mark:
                                    self._tx._mark_scope_fences(
                                        touches_to_mark,
                                        tx_id=task_tx_id,
                                        updated_at=resolved_updated_at,
                                        actor=actor,
                                    )
                                bounded_task, task_outcome = self._materialize_task_update_locked(
                                    task,
                                    depends_on_task_ids=new_deps,
                                    graph_rev=_ref.graph_rev,
                                    tx_id=task_tx_id,
                                    op_kind=_op_kind,
                                    updated_at=resolved_updated_at,
                                    inject_before_cas=_inject_before_task_cas,
                                )
                                if isinstance(task_outcome, storage.Unknown):
                                    _fail(
                                        "dependency_materialization_indeterminate",
                                        f"Task {tid.value!r} CAS unknown: {task_outcome.reason}",
                                        ProjectReasonCode.TX_INDETERMINATE,
                                    )
                                if isinstance(task_outcome, storage.Won):
                                    owner = _task_ready_owner(task)
                                    _carried.append(
                                        TaskUpsertedEvent(
                                            task_id=tid,
                                            task_rev=kernel.Revision(task_outcome.proof.rev),
                                            tx_id=task_tx_id,
                                            previous_ready_owner=owner,
                                            current_ready_owner=owner,
                                            entered_terminal=False,
                                            snapshot=bounded_task,
                                        )
                                    )
                                    resolved = True
                                    break
                                # CAS Lost: durably reread and verify coverage before retrying or clearing.
                                if self._tasks.has_tombstone(tid):
                                    resolved = True
                                    break
                                task = self._tasks.read_task(tid, ensure_durable=True)
                                if task is None:
                                    if self._tasks.has_tombstone(tid):
                                        resolved = True
                                        break
                                    _fail(
                                        "dependency_materialization_task_missing",
                                        f"Task {tid.value!r} vanished without tombstone during materialization "
                                        f"of graph rev {_ref.graph_rev}; retaining pending ref {_ref.tx_id.value!r}.",
                                    )
                                if task.dependency_graph_rev >= _ref.graph_rev:
                                    resolved = True
                                    break
                                if not _is_covered(task):
                                    replan_needed = True
                                    return TxCommitResult(outcome="lost", value=None)

                            if not resolved:
                                raise kernel.ConflictError(
                                    "dependency_materialization_cas_conflict",
                                    f"Exceeded {_MAX_CAS_RETRIES} retries materializing graph rev {_ref.graph_rev} "
                                    f"onto task {tid.value!r}; retaining pending ref {_ref.tx_id.value!r}.",
                                )

                        self._clear_unmaterialized_ref_locked(
                            _ref.tx_id,
                            updated_at=resolved_updated_at,
                            actor_tx_id=_clr_tx_id,
                        )
                        dispatched = list(_carried)
                        _carried.clear()
                        return True, dispatched

                    res = self._tx.run_locked_tx(
                        locks=tuple(lock_specs),
                        scope_touches=(),
                        tx_id=clr_tx_id,
                        action=_mat_action,
                        actor=actor,
                        updated_at=resolved_updated_at,
                        mutation_fence=mutation_fence,
                        require_class_a=require_class_a,
                    )
                    if not replan_needed:
                        if res.value:
                            materialized_count += 1
                        completed = True
                        break
            finally:
                if carried_events:
                    self._locks.assert_stack_empty()
                    pending_events = tuple(carried_events)
                    carried_events.clear()
                    try:
                        self._tx.projection_sink.on_committed_events(pending_events)
                    except Exception:
                        pass

            if not completed:
                raise kernel.ConflictError(
                    "dependency_materialization_replan_exhausted",
                    f"Exceeded {_MAX_CAS_RETRIES} replan attempts materializing graph rev {ref.graph_rev}; "
                    f"retaining pending ref {ref.tx_id.value!r}.",
                )
        return materialized_count

    def _verify_existing_tx_head(
        self,
        rel_ref: str,
        *,
        graph_rev: int,
        tx_id: kernel.TxId,
        op_kind: str,
        updates: Mapping[str, tuple[kernel.TaskId, ...]],
        removed_task_ids: Sequence[kernel.TaskId],
        affected_shards: Sequence[str],
    ) -> str:
        """Verify an existing immutable tx head and its complete ``prev_page`` chain."""
        tx_path = self._layout.dependency_graph_dir / rel_ref
        existing_raw = storage.read_immutable_page(
            tx_path,
            max_bytes=DEPENDENCY_TX_MAX_BYTES,
            ensure_durable=True,
        )
        expected_removed = [tid.value for tid in sorted(set(removed_task_ids))]
        expected_shards = sorted(set(affected_shards))
        if (
            not isinstance(existing_raw, Mapping)
            or existing_raw.get("schema_format") != FORMAT_VERSION
            or existing_raw.get("kind") != DEPENDENCY_EDGE_TX_KIND
            or existing_raw.get("graph_rev") != graph_rev
            or existing_raw.get("tx_id") != tx_id.value
            or existing_raw.get("op_kind") != op_kind
            or existing_raw.get("removed_task_ids") != expected_removed
            or existing_raw.get("affected_shards") != expected_shards
        ):
            raise kernel.ConflictError(
                "dependency_tx_head_conflict",
                f"Existing immutable dependency tx head {rel_ref!r} conflicts with retry for {tx_id.value!r}.",
            )
        existing_updates, existing_removed, existing_shards, existing_op_kind = self._read_tx_chain(
            rel_ref,
            expected_digest=None,
            ensure_durable=True,
        )
        if (
            existing_op_kind != op_kind
            or dict(existing_updates) != dict(updates)
            or [tid.value for tid in sorted(set(existing_removed))] != expected_removed
            or sorted(set(existing_shards)) != expected_shards
        ):
            raise kernel.ConflictError(
                "dependency_tx_head_conflict",
                f"Existing immutable dependency tx chain {rel_ref!r} conflicts with retry for {tx_id.value!r}.",
            )
        raw_bytes = self._storage.read_bytes_limited(
            tx_path,
            max_bytes=DEPENDENCY_TX_MAX_BYTES,
            record_type=DEPENDENCY_EDGE_TX_KIND,
        )
        return storage.sha256_bytes(raw_bytes)

    def _find_committed_tx_snapshot(
        self,
        graph: DependencyGraphSnapshot,
        candidate_tx_ids: Sequence[kernel.TxId],
        *,
        expected_updates: Mapping[str, tuple[kernel.TaskId, ...]],
        op_kind: str,
        scan_tx_dir: bool = False,
    ) -> DependencyGraphSnapshot | None:
        """Return the original commit snapshot if any ``candidate_tx_ids`` committed via graph CAS."""
        if graph.graph_rev <= 0 or not candidate_tx_ids:
            return None
        candidate_by_id = {tid.value: tid for tid in candidate_tx_ids}
        candidate_refs: list[tuple[kernel.TxId, str, kernel.Digest | None, int]] = []
        if graph.latest_tx_ref is not None and graph.latest_tx_ref.tx_id.value in candidate_by_id:
            candidate_refs.append(
                (
                    graph.latest_tx_ref.tx_id,
                    graph.latest_tx_ref.tx_ref,
                    graph.latest_tx_ref.tx_digest,
                    graph.latest_tx_ref.graph_rev,
                )
            )
        if scan_tx_dir:
            tx_dir = self._layout.dependency_tx_dir
            if tx_dir.is_dir():
                for cand_tid in candidate_tx_ids:
                    tx_hash = _tx_hash(cand_tid)
                    for path in sorted(tx_dir.glob(f"*.{tx_hash}.json"), reverse=True):
                        rel = f"tx/{path.name}"
                        if any(existing_ref == rel for _, existing_ref, _, _ in candidate_refs):
                            continue
                        prefix = path.name.split(".", 1)[0]
                        if not prefix.isdigit():
                            continue
                        rev_num = int(prefix)
                        if rev_num <= graph.graph_rev:
                            candidate_refs.append((cand_tid, rel, None, rev_num))
        if not candidate_refs:
            return None
        cell = self.cell()
        for cand_tid, rel_ref, expected_digest, rev_num in candidate_refs:
            ver = cell.read_version(rev_num, ensure_durable=True)
            if isinstance(ver, storage.CellReadIndeterminate):
                _fail("dependency_graph_indeterminate", ver.reason, ProjectReasonCode.DURABILITY_UNKNOWN)
            if not isinstance(ver, storage.CellReadPresent):
                continue
            if ver.snapshot.tx_id != cand_tid.value:
                continue
            updates, removed_ids, _shards, existing_op_kind = self._read_tx_chain(
                rel_ref,
                expected_digest=expected_digest,
                ensure_durable=True,
            )
            if existing_op_kind != op_kind or removed_ids or dict(updates) != dict(expected_updates):
                raise kernel.ConflictError(
                    "dependency_tx_head_conflict",
                    f"Committed dependency tx {cand_tid.value!r} conflicts with retry payload.",
                )
            return DependencyGraphSnapshot.from_cell_snapshot(ver.snapshot)
        return None

    def register_submission_edges(
        self,
        edges: Mapping[kernel.TaskId | str, Collection[kernel.TaskId | str]],
        *,
        tx_id: kernel.TxId,
        actor: kernel.VerifiedActor,
        op_kind: str = "submission_edges",
        track_unmaterialized: bool = False,
        updated_at: datetime | str | None = None,
        mutation_fence: storage.MutationFence | None = None,
        require_class_a: bool | None = None,
        extra_locks: Sequence[LockSpec] = (),
        before_publish_locked: Callable[[], None] | None = None,
        tx_id_factory: Callable[[int], kernel.TxId] | None = None,
        candidate_task_ids: Collection[kernel.TaskId] | None = None,
    ) -> DependencyGraphSnapshot:
        """Atomically register dependency edges for a batch of newly submitted tasks."""
        _require_actor(actor).require(kernel.PrincipalCapabilities.SUBMIT_WORK, operation="register_submission_edges")
        if type(tx_id) is not kernel.TxId:
            raise kernel.ValidationError("invalid_tx_id", "tx_id must be TxId.")
        kernel.require_bounded_utf8(op_kind, "op_kind", max_bytes=128)
        kernel.require_strict_bool(track_unmaterialized, "track_unmaterialized")
        if before_publish_locked is not None and not callable(before_publish_locked):
            raise kernel.ValidationError(
                "invalid_before_publish_locked", "before_publish_locked must be callable or None."
            )
        if tx_id_factory is not None and not callable(tx_id_factory):
            raise kernel.ValidationError("invalid_tx_id_factory", "tx_id_factory must be callable or None.")
        validated_extra_locks = _validate_extra_locks(extra_locks)
        normalized_batch: dict[str, tuple[kernel.TaskId, ...]] = {
            _task_id_str(tid): _canonical_task_ids(deps) for tid, deps in sorted(edges.items())
        }
        if not normalized_batch:
            return self.read_dependency_graph(ensure_durable=False)

        resolved_updated_at = _normalize_utc(updated_at)
        affected_shards_set: set[str] = set()
        for src_str, deps in normalized_batch.items():
            affected_shards_set.add(_shard_name(src_str))
            for dep in deps:
                affected_shards_set.add(_shard_name(dep))
        affected_shards = tuple(sorted(affected_shards_set))
        dep_scope_keys = tuple(kernel.ScopeKey(f"dep:{s}") for s in affected_shards)
        batch_task_ids = tuple(sorted(kernel.TaskId(tid) for tid in normalized_batch))
        locks = (LockSpec(self._locks.dependency_graph_key(), mode="exclusive"), *validated_extra_locks)

        factory_ids: dict[int, kernel.TxId] = {}

        def _candidate_tx_id(idx: int) -> kernel.TxId:
            cached = factory_ids.get(idx)
            if cached is not None:
                return cached
            cand = tx_id_factory(idx) if tx_id_factory is not None else _retry_tx_id(tx_id, idx, prefix="sub")
            if type(cand) is not kernel.TxId:
                raise kernel.ValidationError("invalid_tx_id", "tx_id_factory must return TxId.")
            factory_ids[idx] = cand
            return cand

        def _all_candidate_tx_ids() -> list[kernel.TxId]:
            candidates: list[kernel.TxId] = []
            for idx in range(_MAX_CAS_RETRIES):
                cand = _candidate_tx_id(idx)
                if cand not in candidates:
                    candidates.append(cand)
            return candidates

        checked_all_candidates = False
        for attempt in range(_MAX_CAS_RETRIES):
            attempt_tx_id = _candidate_tx_id(attempt)
            pre_graph = self.read_dependency_graph(ensure_durable=False)
            if pre_graph.graph_rev > 0:
                should_check_all = not checked_all_candidates and (
                    tx_id_factory is None or attempt == 0 or pre_graph.graph_rev >= 3
                )
                if not should_check_all and not checked_all_candidates and pre_graph.latest_tx_ref is not None:
                    latest_tx = self.read_dependency_tx(
                        pre_graph.latest_tx_ref.tx_ref,
                        expected_digest=pre_graph.latest_tx_ref.tx_digest,
                        ensure_durable=False,
                    )
                    should_check_all = latest_tx.op_kind == op_kind
                if should_check_all:
                    check_candidates = _all_candidate_tx_ids()
                    checked_all_candidates = True
                else:
                    check_candidates = list(factory_ids.values())
                already_committed = self._find_committed_tx_snapshot(
                    pre_graph,
                    check_candidates,
                    expected_updates=normalized_batch,
                    op_kind=op_kind,
                    scan_tx_dir=True,
                )
                if already_committed is not None:
                    return already_committed
            expected_graph_rev = pre_graph.graph_rev
            retry_needed = False

            def _pre_mark_check(_expected_graph_rev: int = expected_graph_rev) -> None:
                if before_publish_locked is not None:
                    before_publish_locked()
                current_graph = self._read_graph_unlocked(ensure_durable=True)
                if current_graph.graph_rev != _expected_graph_rev:
                    raise _StaleGraphRev()

            def _batch_action(
                _attempt_tx_id: kernel.TxId = attempt_tx_id,
            ) -> tuple[DependencyGraphSnapshot, list[DomainEvent]] | TxCommitResult[DependencyGraphSnapshot]:
                nonlocal retry_needed
                graph = self._read_graph_unlocked(ensure_durable=True)
                if track_unmaterialized and len(graph.unmaterialized_tx_refs) >= MAX_UNMATERIALIZED_TX_REFS:
                    raise kernel.ConflictError(
                        "dependency_unmaterialized_tx_limit",
                        f"unmaterialized_tx_refs at limit ({MAX_UNMATERIALIZED_TX_REFS}); backpressure active.",
                    )
                edge_cache = self._new_shard_edge_cache(graph, ensure_durable=True)
                str_batch = {src: tuple(d.value for d in deps) for src, deps in normalized_batch.items()}
                cycle_overlay: dict[str, tuple[str, ...]] = {tid.value: () for tid in (candidate_task_ids or ())}
                cycle_overlay.update(str_batch)
                has_cycle, cycle_node = _reachable_batch_would_create_cycle(
                    cycle_overlay,
                    lambda node: tuple(d.value for d in edge_cache.get_edges(node)),
                )
                if has_cycle:
                    raise DependencyCycleError(
                        f"Submission batch creates dependency cycle involving {cycle_node!r}.",
                        task_id=cycle_node,
                    )

                new_graph_rev = graph.graph_rev + 1
                fresh_touches = (
                    _graph_scope_touch(
                        tx_subject_id="dependency-graph",
                        min_source_rev=new_graph_rev,
                        expected_graph_rev=new_graph_rev,
                        op_kind=op_kind,
                        scope_key=_DEP_GRAPH_SCOPE,
                    ),
                    *(
                        _graph_scope_touch(
                            tx_subject_id=sk.value,
                            min_source_rev=new_graph_rev,
                            expected_graph_rev=new_graph_rev,
                            op_kind=op_kind,
                            scope_key=sk,
                        )
                        for sk in dep_scope_keys
                    ),
                )
                self._tx._mark_scope_fences(
                    fresh_touches,
                    tx_id=_attempt_tx_id,
                    updated_at=resolved_updated_at,
                    actor=actor,
                )
                by_src_shard: dict[str, list[tuple[str, tuple[kernel.TaskId, ...]]]] = {}
                for src_str, deps in normalized_batch.items():
                    by_src_shard.setdefault(_shard_name(src_str), []).append((src_str, deps))

                next_edge_shards = dict(graph.edge_shards)
                for shard, items in sorted(by_src_shard.items()):
                    shard_entries = dict(edge_cache.shard_edges(shard)) if shard in graph.edge_shards else {}
                    for src_str, deps in items:
                        if deps:
                            shard_entries[src_str] = deps
                        else:
                            shard_entries.pop(src_str, None)
                    next_edge_shards[shard] = self._write_shard_pages(
                        shard,
                        shard_entries,
                        rev=new_graph_rev,
                        tx_id=_attempt_tx_id,
                    )

                tx_ref = self._write_tx_record(
                    graph_rev=new_graph_rev,
                    tx_id=_attempt_tx_id,
                    op_kind=op_kind,
                    updates=normalized_batch,
                    removed_task_ids=(),
                    affected_shards=affected_shards,
                    created_at=resolved_updated_at,
                )
                unmat = (
                    (*graph.unmaterialized_tx_refs, tx_ref) if track_unmaterialized else graph.unmaterialized_tx_refs
                )
                next_graph = DependencyGraphSnapshot(
                    graph_rev=new_graph_rev,
                    latest_tx_ref=tx_ref,
                    unmaterialized_tx_refs=unmat,
                    edge_shards=next_edge_shards,
                    updated_at=resolved_updated_at,
                )
                cas_outcome = self._publish_graph_cas(
                    graph.graph_rev,
                    next_graph.to_payload(),
                    tx_id=_attempt_tx_id,
                    expected_incarnation=graph.cell_incarnation,
                )
                if isinstance(cas_outcome, storage.Lost):
                    winning = self._read_graph_unlocked(ensure_durable=True)
                    win_cache = self._new_shard_edge_cache(winning, ensure_durable=True)
                    has_cycle, cycle_node = _reachable_batch_would_create_cycle(
                        cycle_overlay,
                        lambda node: tuple(d.value for d in win_cache.get_edges(node)),
                    )
                    if has_cycle:
                        raise DependencyCycleError(
                            f"Concurrent edit created dependency cycle involving {cycle_node!r}.",
                            task_id=cycle_node,
                        )
                    retry_needed = True
                    return TxCommitResult(outcome="lost", value=None)
                if isinstance(cas_outcome, storage.Unknown):
                    _fail(
                        "dependency_graph_tx_indeterminate",
                        f"dependency-graph CAS unknown: {cas_outcome.reason}",
                        ProjectReasonCode.TX_INDETERMINATE,
                    )
                published = self._read_graph_unlocked(ensure_durable=True)
                event = DependencyGraphUpdatedEvent(
                    graph_rev=kernel.Revision(new_graph_rev),
                    tx_id=_attempt_tx_id,
                    affected_task_ids=batch_task_ids,
                    affected_dep_shards=dep_scope_keys,
                )
                return published, [event]

            seen_lock_paths = {spec.key.canonical_path for spec in locks}
            scope_locks: list[LockSpec] = []
            for sk in (_DEP_GRAPH_SCOPE, *dep_scope_keys):
                sk_lock = LockSpec(self._locks.scope_key(sk), mode="exclusive")
                if sk_lock.key.canonical_path not in seen_lock_paths:
                    seen_lock_paths.add(sk_lock.key.canonical_path)
                    scope_locks.append(sk_lock)
            try:
                res = self._tx.run_locked_tx(
                    locks=(*locks, *scope_locks),
                    scope_touches=(),
                    tx_id=attempt_tx_id,
                    pre_mark_check=_pre_mark_check,
                    action=_batch_action,
                    actor=actor,
                    updated_at=resolved_updated_at,
                    mutation_fence=mutation_fence,
                    require_class_a=require_class_a,
                )
            except _StaleGraphRev:
                continue
            except kernel.ConflictError as exc:
                if exc.code == "scope_tx_intent_conflict":
                    latest_graph = self.read_dependency_graph(ensure_durable=True)
                    already_committed = self._find_committed_tx_snapshot(
                        latest_graph,
                        _all_candidate_tx_ids(),
                        expected_updates=normalized_batch,
                        op_kind=op_kind,
                        scan_tx_dir=True,
                    )
                    if already_committed is not None:
                        return already_committed
                raise
            if not retry_needed:
                assert res.value is not None
                return res.value

        raise kernel.ConflictError("dependency_graph_cas_conflict", "Exceeded retries registering submission edges.")

    def remove_task_edges_locked(
        self,
        task_id: kernel.TaskId | str,
        *,
        tx_id: kernel.TxId,
        op_kind: str = "remove_task_edges",
        updated_at: datetime | str | None = None,
        mutation_fence: storage.MutationFence | None = None,
        _before_write: Callable[[int, tuple[str, ...]], None] | None = None,
    ) -> tuple[DependencyGraphSnapshot, DependencyGraphUpdatedEvent | None]:
        """Remove ``task_id``'s outgoing edges when ``SCHEMA(10,SH)``, ``DEP(30,EX)``, and scopes are held."""
        tid = _coerce_task_id(task_id)
        if type(tx_id) is not kernel.TxId:
            raise kernel.ValidationError("invalid_tx_id", "tx_id must be TxId.")
        self._locks.assert_held(self._locks.schema_key(), min_mode="shared")
        self._locks.assert_held(self._locks.dependency_graph_key(), min_mode="exclusive")
        resolved_updated_at = _normalize_utc(updated_at)

        with storage.fenced_mutations(mutation_fence):
            graph = self._read_graph_unlocked(ensure_durable=True)
            target_shard = _shard_name(tid)
            if target_shard not in graph.edge_shards:
                return graph, None
            shard_entries = dict(self._read_shard_entries(graph.edge_shards[target_shard], ensure_durable=True))
            old_deps = shard_entries.pop(tid.value, None)
            if old_deps is None:
                return graph, None

            affected_shards = sorted({target_shard, *(_shard_name(d) for d in old_deps)})
            new_graph_rev = graph.graph_rev + 1
            if _before_write is not None:
                _before_write(new_graph_rev, tuple(affected_shards))
            new_shard_ref = self._write_shard_pages(
                target_shard,
                shard_entries,
                rev=new_graph_rev,
                tx_id=tx_id,
            )
            tx_ref = self._write_tx_record(
                graph_rev=new_graph_rev,
                tx_id=tx_id,
                op_kind=op_kind,
                updates={},
                removed_task_ids=(tid,),
                affected_shards=affected_shards,
                created_at=resolved_updated_at,
            )
            next_edge_shards = dict(graph.edge_shards)
            next_edge_shards[target_shard] = new_shard_ref
            next_graph = DependencyGraphSnapshot(
                graph_rev=new_graph_rev,
                latest_tx_ref=tx_ref,
                unmaterialized_tx_refs=graph.unmaterialized_tx_refs,
                edge_shards=next_edge_shards,
                updated_at=resolved_updated_at,
            )
            cas_outcome = self._publish_graph_cas(
                graph.graph_rev,
                next_graph.to_payload(),
                tx_id=tx_id,
                expected_incarnation=graph.cell_incarnation,
            )
            if isinstance(cas_outcome, storage.Lost):
                raise kernel.ConflictError(
                    "dependency_graph_cas_conflict",
                    f"Concurrent dependency-graph write while removing edges for {tid.value!r}.",
                )
            if isinstance(cas_outcome, storage.Unknown):
                _fail(
                    "dependency_graph_tx_indeterminate",
                    f"dependency-graph CAS unknown: {cas_outcome.reason}",
                    ProjectReasonCode.TX_INDETERMINATE,
                )
            published = self._read_graph_unlocked(ensure_durable=True)
            event = DependencyGraphUpdatedEvent(
                graph_rev=kernel.Revision(new_graph_rev),
                tx_id=tx_id,
                affected_task_ids=(tid,),
                affected_dep_shards=tuple(kernel.ScopeKey(f"dep:{s}") for s in affected_shards),
            )
            return published, event

    def remove_task_edges(
        self,
        task_id: kernel.TaskId | str,
        *,
        tx_id: kernel.TxId | None = None,
        actor: kernel.VerifiedActor,
        op_kind: str = "remove_task_edges",
        updated_at: datetime | str | None = None,
        mutation_fence: storage.MutationFence | None = None,
        require_class_a: bool | None = None,
    ) -> DependencyGraphSnapshot:
        """Remove ``task_id``'s outgoing edges from the dependency graph."""
        _require_any_capability(
            actor,
            (
                kernel.PrincipalCapabilities.ADVANCE_OBLIGATION
                | kernel.PrincipalCapabilities.MUTATE_QUEUE_CONTROL
                | kernel.PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP
            ),
            fallback_required=kernel.PrincipalCapabilities.ADVANCE_OBLIGATION,
            operation="remove_task_edges",
        )
        tid = _coerce_task_id(task_id)
        resolved_tx_id = tx_id if tx_id is not None else _new_tx_id("dep-rm")
        pre_graph = self.read_dependency_graph(ensure_durable=False)
        target_shard = _shard_name(tid)
        old_deps: tuple[kernel.TaskId, ...] = ()
        if target_shard in pre_graph.edge_shards:
            old_deps = self._read_shard_entries(pre_graph.edge_shards[target_shard]).get(tid.value, ())
        affected_shards = sorted({target_shard, *(_shard_name(d) for d in old_deps)})
        planned_scope_keys = (
            _DEP_GRAPH_SCOPE,
            *(kernel.ScopeKey(f"dep:{s}") for s in affected_shards),
        )
        planned_scope_set = set(planned_scope_keys)
        scope_lock_specs = tuple(LockSpec(self._locks.scope_key(sk), mode="exclusive") for sk in planned_scope_keys)
        resolved_updated_at = _normalize_utc(updated_at)

        def _mark_before_write(new_graph_rev: int, live_shards: tuple[str, ...]) -> None:
            touches = (
                _graph_scope_touch(
                    tx_subject_id="dependency-graph",
                    min_source_rev=new_graph_rev,
                    expected_graph_rev=new_graph_rev,
                    op_kind=op_kind,
                    scope_key=_DEP_GRAPH_SCOPE,
                ),
                *(
                    _graph_scope_touch(
                        tx_subject_id=f"dep:{s}",
                        min_source_rev=new_graph_rev,
                        expected_graph_rev=new_graph_rev,
                        op_kind=op_kind,
                        scope_key=kernel.ScopeKey(f"dep:{s}"),
                    )
                    for s in live_shards
                ),
            )
            if not all(touch.scope_key in planned_scope_set for touch in touches):
                raise kernel.ConflictError(
                    "dependency_graph_cas_conflict",
                    f"Concurrent dependency-graph shard change while removing edges for {tid.value!r}.",
                )
            self._tx._mark_scope_fences(
                touches,
                tx_id=resolved_tx_id,
                updated_at=resolved_updated_at,
                actor=actor,
            )

        def _rm_action() -> tuple[DependencyGraphSnapshot, list[DomainEvent]]:
            snap, event = self.remove_task_edges_locked(
                tid,
                tx_id=resolved_tx_id,
                op_kind=op_kind,
                updated_at=resolved_updated_at,
                mutation_fence=mutation_fence,
                _before_write=_mark_before_write,
            )
            return snap, ([] if event is None else [event])

        res = self._tx.run_locked_tx(
            locks=(LockSpec(self._locks.dependency_graph_key(), mode="exclusive"), *scope_lock_specs),
            scope_touches=(),
            tx_id=resolved_tx_id,
            action=_rm_action,
            actor=actor,
            updated_at=resolved_updated_at,
            mutation_fence=mutation_fence,
            require_class_a=require_class_a,
        )
        assert res.value is not None
        return res.value


__all__ = (
    "DEPENDENCY_EDGE_PAGE_KIND",
    "DEPENDENCY_EDGE_TX_KIND",
    "DEPENDENCY_GRAPH_KIND",
    "DEPENDENCY_PAGE_MAX_ITEMS",
    "DEPENDENCY_TX_MAX_ITEMS",
    "MAX_PREREQS_PER_CHUNK",
    "MAX_UNMATERIALIZED_TX_REFS",
    "DependencyCycleError",
    "DependencyEdgeEntry",
    "DependencyEdgePage",
    "DependencyEdgePageStep",
    "DependencyEdgeScanCursor",
    "DependencyEdgeShardRef",
    "DependencyEdgeTx",
    "DependencyEditRequest",
    "DependencyGraphDecision",
    "DependencyGraphSnapshot",
    "DependencyGraphStore",
    "SharedDependencyGraphLockRank",
    "UnmaterializedDependencyTxRef",
    "hold_verified_graph_locked",
    "read_dependency_edge_page_step",
    "would_create_cycle",
)
