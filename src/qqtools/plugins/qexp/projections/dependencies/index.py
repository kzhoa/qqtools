"""16-shard reverse dependency index backed by immutable CoW pages."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Final, Literal

from ... import kernel, project
from ... import storage as _storage
from ...project.layout import DEPENDENCY_SHARD_COUNT, ready_owner_scope_key
from .. import coverage as _cov

DEPENDENCY_PAGE_MAX_ENTRIES: Final[int] = 256
DEPENDENCY_PAGE_MAX_BYTES: Final[int] = 49_152
DEPENDENCY_OUT_DEGREE_OVERFLOW_LIMIT: Final[int] = 256

_VALID_SHARDS: Final = frozenset(f"{i:02x}" for i in range(DEPENDENCY_SHARD_COUNT))
_ENTRY_KEYS: Final[frozenset[str]] = frozenset(
    (
        "prereq_task_id",
        "source_graph_rev",
        "source_task_rev",
        "tombstone_bit",
        "dependent_task_ids",
        "overflow_page_rel",
        "overflow_page_digest",
    )
)
_OVERFLOW_KEYS: Final[frozenset[str]] = frozenset(
    (
        "prereq_task_id",
        "source_graph_rev",
        "dependent_task_ids",
        "next_overflow_rel",
        "next_overflow_digest",
    )
)
_BLOB_KEYS: Final[frozenset[str]] = frozenset(
    (
        "schema_format",
        "kind",
        "task_id",
        "depends_on_task_ids",
    )
)
_ZERO_DIGEST: Final = "0" * 64
_READ_ERRORS = (_cov.ProjectionUnavailableError, kernel.FailClosedError, _storage.StorageError, OSError)
_PASSTHROUGH = (_storage.IoBoundaryViolationError, _storage.ReadOnlyViolationError)
_CORRUPT = (
    _cov.ProjectionUnavailableError,
    _storage.StrictJsonError,
    _storage.BlobCorruptionError,
    _storage.JournalCorruptionError,
)


def _req(name: str, val: object, expected: type[Any]) -> None:
    if type(val) is not expected:
        raise kernel.ValidationError(f"invalid_{name}", f"Expected {expected.__name__}, got {type(val).__name__}.")


def _tid(val: kernel.TaskId | str) -> kernel.TaskId:
    if type(val) is kernel.TaskId:
        return val
    if type(val) is str:
        return kernel.TaskId(val)
    raise kernel.ValidationError("invalid_prereq_task_id", f"Expected TaskId or str, got {type(val).__name__}.")


def _hex(hx: object) -> str:
    if type(hx) is not str or hx not in _VALID_SHARDS:
        raise kernel.ValidationError("invalid_dependency_shard", f"Invalid dependency shard hex: {hx!r}.")
    return hx


def _overflow_path(raw: object) -> str:
    if type(raw) is not str or not raw.startswith("pages/dep_overflow.") or "\x00" in raw or ".." in raw.split("/"):
        raise kernel.ValidationError("invalid_overflow_page_rel", f"Invalid overflow page path: {raw!r}.")
    return raw


def _corrupt(code: str, msg: str, cause: BaseException | None = None) -> _cov.ProjectionUnavailableError:
    err = _cov.ProjectionUnavailableError(code, msg, reason=_cov.ProjectionReasonCode.DIGEST_MISMATCH.to_ref())
    err.__cause__ = cause
    return err


def _err_env(exc: BaseException, scope: kernel.ScopeKey) -> _cov.CoverageEnvelope:
    if isinstance(exc, _CORRUPT):
        reason = getattr(exc, "reason", None) or _cov.ProjectionReasonCode.DIGEST_MISMATCH.to_ref()
        return _cov.CoverageEnvelope(_cov.CoverageState.UNVERIFIED, kernel.ProofVerdict.CORRUPT, reason, (scope,))
    code = _cov.ProjectionReasonCode.INDEX_UNAVAILABLE.to_ref()
    return _cov.CoverageEnvelope(_cov.CoverageState.UNVERIFIED, kernel.ProofVerdict.UNVERIFIED, code, (scope,))


def _stale_env(scope: kernel.ScopeKey) -> _cov.CoverageEnvelope:
    code = _cov.ProjectionReasonCode.INDEX_NOT_READY.to_ref()
    return _cov.CoverageEnvelope(_cov.CoverageState.INCOMPLETE, kernel.ProofVerdict.INCOMPLETE, code, (scope,))


def _norm_deps(values: object) -> tuple[kernel.TaskId, ...]:
    is_seq = isinstance(values, Sequence) and not isinstance(values, (str, bytes, bytearray))
    if not is_seq or any(type(item) is not kernel.TaskId for item in values):
        raise kernel.ValidationError("invalid_dependent_task_ids", "dependent_task_ids must be a TaskId sequence.")
    return tuple(sorted(set(values)))


def _m_int(manifest: Mapping[str, Any], field: str) -> int:
    try:
        return kernel.require_strict_int(manifest[field], field, min_value=0)
    except (KeyError, kernel.ValidationError) as exc:
        raise _corrupt("corrupt_dependency_manifest", f"Invalid {field}: {exc}", exc) from exc


def dependency_shard_hex(prereq_task_id: kernel.TaskId | str) -> str:
    """Return the PYTHONHASHSEED-independent 2-hex dependency shard name."""
    return f"{kernel.stable_shard_index(_tid(prereq_task_id).value, DEPENDENCY_SHARD_COUNT):02x}"


def dependency_shard_scope_key(prereq_task_id: kernel.TaskId | str) -> kernel.ScopeKey:
    """Return the canonical ``dep:<00..0f>`` ``ScopeKey`` for ``prereq_task_id``."""
    return kernel.ScopeKey(f"dep:{dependency_shard_hex(prereq_task_id)}")


@dataclass(frozen=True, slots=True)
class DependencyReverseEntry:
    """Reverse dependency entry mapping one prerequisite task to sorted direct dependents."""

    prereq_task_id: kernel.TaskId
    source_graph_rev: int
    source_task_rev: int
    tombstone_bit: Literal[0, 1]
    dependent_task_ids: tuple[kernel.TaskId, ...] = ()
    overflow_page_rel: str | None = None
    overflow_page_digest: kernel.Digest | None = None

    def __post_init__(self) -> None:
        _req("prereq_task_id", self.prereq_task_id, kernel.TaskId)
        kernel.require_strict_int(self.source_graph_rev, "source_graph_rev", min_value=0)
        kernel.require_strict_int(self.source_task_rev, "source_task_rev", min_value=0)
        bit = 1 if kernel.require_strict_int(self.tombstone_bit, "tombstone_bit", min_value=0, max_value=1) else 0
        object.__setattr__(self, "tombstone_bit", bit)
        object.__setattr__(self, "dependent_task_ids", _norm_deps(self.dependent_task_ids))
        if self.overflow_page_rel is not None:
            _overflow_path(self.overflow_page_rel)
            _req("overflow_page_digest", self.overflow_page_digest, kernel.Digest)
        elif self.overflow_page_digest is not None:
            raise kernel.ValidationError("unexpected_overflow_page_digest", "digest requires overflow_page_rel.")

    @property
    def monotonic_key(self) -> tuple[int, int, int]:
        return (self.source_graph_rev, self.source_task_rev, self.tombstone_bit)

    def to_dict(self) -> dict[str, Any]:
        dig = None if self.overflow_page_digest is None else self.overflow_page_digest.value
        return {
            "prereq_task_id": self.prereq_task_id.value,
            "source_graph_rev": self.source_graph_rev,
            "source_task_rev": self.source_task_rev,
            "tombstone_bit": self.tombstone_bit,
            "dependent_task_ids": [t.value for t in self.dependent_task_ids],
            "overflow_page_rel": self.overflow_page_rel,
            "overflow_page_digest": dig,
        }

    @classmethod
    def from_dict(cls, raw: object) -> DependencyReverseEntry:
        try:
            p = dict(_storage.require_mapping_exact_keys(raw, _ENTRY_KEYS, record_type="dependency_reverse_entry"))
            if type(p["dependent_task_ids"]) not in (list, tuple):
                raise _corrupt("corrupt_dependency_entry", "dependent_task_ids must be a JSON array.")
            p["prereq_task_id"] = kernel.TaskId(p["prereq_task_id"])
            p["dependent_task_ids"] = tuple(kernel.TaskId(x) for x in p["dependent_task_ids"])
            p["overflow_page_digest"] = (
                None if p["overflow_page_digest"] is None else kernel.Digest(p["overflow_page_digest"])
            )
            return cls(**p)
        except _cov.ProjectionUnavailableError:
            raise
        except (_storage.StrictJsonError, kernel.ValidationError, TypeError) as exc:
            raise _corrupt("corrupt_dependency_entry", str(exc), exc) from exc


@dataclass(frozen=True, slots=True)
class WakeupTargets:
    """Resolved downstream wakeup targets for a completed prerequisite task."""

    prereq_task_id: kernel.TaskId
    dependent_task_ids: tuple[kernel.TaskId, ...]
    ready_scope_keys: tuple[kernel.ScopeKey, ...]
    fallback_bump_catalog: bool
    coverage: _cov.CoverageEnvelope

    def __post_init__(self) -> None:
        _req("prereq_task_id", self.prereq_task_id, kernel.TaskId)
        object.__setattr__(self, "dependent_task_ids", _norm_deps(self.dependent_task_ids))
        scopes = tuple(sorted(set(self.ready_scope_keys)))
        if any(type(k) is not kernel.ScopeKey for k in scopes):
            raise kernel.ValidationError("invalid_ready_scope_keys", "ready_scope_keys must contain ScopeKey items.")
        object.__setattr__(self, "ready_scope_keys", scopes)
        kernel.require_strict_bool(self.fallback_bump_catalog, "fallback_bump_catalog")
        _req("coverage", self.coverage, _cov.CoverageEnvelope)


@dataclass(frozen=True, slots=True)
class DependencyShardHealth:
    """Read-only health status for one dependency reverse-index shard."""

    scope_key: kernel.ScopeKey
    healthy: bool
    covered_graph_rev: int | None
    entry_count: int
    coverage: _cov.CoverageEnvelope

    def __post_init__(self) -> None:
        _req("scope_key", self.scope_key, kernel.ScopeKey)
        kernel.require_strict_bool(self.healthy, "healthy")
        if self.covered_graph_rev is not None:
            kernel.require_strict_int(self.covered_graph_rev, "covered_graph_rev", min_value=0)
        kernel.require_strict_int(self.entry_count, "entry_count", min_value=0)
        _req("coverage", self.coverage, _cov.CoverageEnvelope)


@dataclass(frozen=True, slots=True)
class _ShardProbe:
    scope_key: kernel.ScopeKey
    envelope: _cov.CoverageEnvelope
    manifest: dict[str, Any] | None
    covered_graph_rev: int | None
    entry_count: int
    graph: project.DependencyGraphSnapshot | None
    is_current: bool
    vector: _cov.CoverageVector | None = None


def _ovf_rel(pid: kernel.TaskId, rev: int, idx: int) -> str:
    return f"pages/dep_overflow.{pid.value}.r{rev:010d}{'.json' if idx == 0 else f'.c{idx:04d}.json'}"


def _page_bytes(entries: Sequence[dict[str, Any]], lo: list[Any], hi: list[Any]) -> int:
    # Conservative body size + fixed CoW envelope header reserve.
    return len(_storage.canonical_json_bytes({"entries": list(entries), "min_key": lo, "max_key": hi})) + 512


def _write_overflow(
    cow: _cov.CowPageStore,
    *,
    incarnation: str,
    page_rev: int,
    pid: kernel.TaskId,
    graph_rev: int,
    dep_ids: Sequence[kernel.TaskId],
) -> tuple[str, kernel.Digest]:
    """Write immutable overflow page(s) bounded to ``COW_PAGE_MAX_BYTES`` (56 KiB)."""
    remaining, chunks = sorted(set(dep_ids)), []
    while remaining:
        take, idx = min(len(remaining), 3000), len(chunks)
        while take > 1:
            sample = {
                "prereq_task_id": pid.value,
                "source_graph_rev": graph_rev,
                "dependent_task_ids": [t.value for t in remaining[:take]],
                "next_overflow_rel": _ovf_rel(pid, page_rev, idx + 1),
                "next_overflow_digest": _ZERO_DIGEST,
            }
            if _page_bytes((sample,), [pid.value, idx], [pid.value, idx]) <= _cov.COW_PAGE_MAX_BYTES:
                break
            take = max(1, take - max(1, take // 8))
        chunks.append(remaining[:take])
        remaining = remaining[take:]
    n_rel: str | None = None
    n_dig: kernel.Digest | None = None
    for idx in range(len(chunks) - 1, -1, -1):
        body = {
            "prereq_task_id": pid.value,
            "source_graph_rev": graph_rev,
            "dependent_task_ids": [t.value for t in chunks[idx]],
            "next_overflow_rel": n_rel,
            "next_overflow_digest": None if n_dig is None else n_dig.value,
        }
        key = (pid.value, idx)
        ref = cow.write_page(
            incarnation=incarnation,
            page_rev=page_rev,
            page_index=idx,
            entries=(body,),
            min_key=key,
            max_key=key,
            rel_path=_ovf_rel(pid, page_rev, idx),
            max_bytes=_cov.COW_PAGE_MAX_BYTES,
        )
        n_rel, n_dig = ref.page_path, ref.content_digest
    assert n_rel is not None and n_dig is not None
    return n_rel, n_dig


def _read_overflow(
    cow: _cov.CowPageStore, pid: kernel.TaskId, rel: str, digest: kernel.Digest
) -> tuple[kernel.TaskId, ...]:
    collected, seen = set(), set()
    cur_rel, cur_dig = rel, digest
    while cur_rel is not None:
        if cur_rel in seen:
            raise _corrupt("corrupt_dependency_overflow", f"Cycle in overflow chain at {cur_rel!r}.")
        seen.add(cur_rel)
        try:
            _overflow_path(cur_rel)
            env = cow.read_page(cur_rel, expected_digest=cur_dig, max_bytes=_cov.COW_PAGE_MAX_BYTES)
            if len(env.entries) != 1:
                raise _corrupt("corrupt_dependency_overflow", f"Overflow page {cur_rel!r} must hold 1 entry.")
            p = _storage.require_mapping_exact_keys(env.entries[0], _OVERFLOW_KEYS, record_type="dep_overflow")
            if p["prereq_task_id"] != pid.value or type(p["dependent_task_ids"]) not in (list, tuple):
                raise _corrupt("corrupt_dependency_overflow", f"Invalid overflow body in {cur_rel!r}.")
            collected.update(kernel.TaskId(x) for x in p["dependent_task_ids"])
            n_rel, n_dig = p["next_overflow_rel"], p["next_overflow_digest"]
            if (n_rel is None) != (n_dig is None):
                raise _corrupt("corrupt_dependency_overflow", f"Inconsistent overflow link in {cur_rel!r}.")
            cur_rel = None if n_rel is None else _overflow_path(n_rel)
            cur_dig = None if n_dig is None else kernel.Digest(n_dig)
        except _cov.ProjectionUnavailableError:
            raise
        except (_storage.StrictJsonError, kernel.ValidationError, TypeError) as exc:
            raise _corrupt("corrupt_dependency_overflow", str(exc), exc) from exc
    return tuple(sorted(collected))


def _write_shard(
    cow: _cov.CowPageStore,
    *,
    incarnation: str,
    page_rev: int,
    graph_rev: int,
    entries: Mapping[str, Mapping[str, Any]],
    floors: Mapping[str, _cov.DeletionFloor],
    spill_ids: set[str] | None = None,
) -> tuple[str, kernel.Digest]:
    rows: list[dict[str, Any]] = []
    for key in sorted(entries):
        e = DependencyReverseEntry.from_dict(entries[key])
        if len(e.dependent_task_ids) > DEPENDENCY_OUT_DEGREE_OVERFLOW_LIMIT and (
            spill_ids is None or key in spill_ids or e.overflow_page_rel is None
        ):
            rel, dig = _write_overflow(
                cow,
                incarnation=incarnation,
                page_rev=page_rev,
                pid=e.prereq_task_id,
                graph_rev=e.source_graph_rev,
                dep_ids=e.dependent_task_ids,
            )
            e = DependencyReverseEntry(
                e.prereq_task_id, e.source_graph_rev, e.source_task_rev, e.tombstone_bit, (), rel, dig
            )
        rows.append(e.to_dict())
    chunks: list[list[dict[str, Any]]] = []
    for row in rows:
        cand = [*chunks[-1], row] if chunks else [row]
        fits = (
            len(cand) <= DEPENDENCY_PAGE_MAX_ENTRIES
            and _page_bytes(cand, [cand[0]["prereq_task_id"]], [cand[-1]["prereq_task_id"]])
            <= DEPENDENCY_PAGE_MAX_BYTES
        )
        if chunks and fits:
            chunks[-1].append(row)
        else:
            chunks.append([row])
    refs = [
        cow.write_page(
            incarnation=incarnation,
            page_rev=page_rev,
            page_index=i,
            entries=c,
            min_key=(c[0]["prereq_task_id"],),
            max_key=(c[-1]["prereq_task_id"],),
            max_bytes=DEPENDENCY_PAGE_MAX_BYTES,
        )
        for i, c in enumerate(chunks)
    ]
    extra = {
        "covered_graph_rev": graph_rev,
        "entry_count": len(rows),
        "deletion_floors": {k: v.to_dict() for k, v in sorted(floors.items())},
    }
    return cow.write_manifest(incarnation=incarnation, rev=page_rev, page_refs=refs, extra_fields=extra)


def _iter_entries(
    cow: _cov.CowPageStore, manifest: Mapping[str, Any], target: str | None = None
) -> list[DependencyReverseEntry]:
    out: list[DependencyReverseEntry] = []
    for ref in cow.iter_manifest_page_refs(manifest):
        if target is not None and (
            not ref.min_key or not ref.max_key or not str(ref.min_key[0]) <= target <= str(ref.max_key[0])
        ):
            continue
        env = cow.read_page(ref.page_path, expected_digest=ref.content_digest, max_bytes=DEPENDENCY_PAGE_MAX_BYTES)
        for raw in env.entries:
            e = DependencyReverseEntry.from_dict(raw)
            if target is None or e.prereq_task_id.value == target:
                out.append(e)
        if target is not None:
            return out
    return out


def _resolve_deps(cow: _cov.CowPageStore, entry: DependencyReverseEntry) -> tuple[kernel.TaskId, ...]:
    if entry.overflow_page_rel is not None:
        assert entry.overflow_page_digest is not None
        return _read_overflow(cow, entry.prereq_task_id, entry.overflow_page_rel, entry.overflow_page_digest)
    if len(entry.dependent_task_ids) > DEPENDENCY_OUT_DEGREE_OVERFLOW_LIMIT:
        raise _corrupt("corrupt_dependency_entry", "Inline dependent_task_ids exceeds overflow limit.")
    return entry.dependent_task_ids


class _DependencyLeafApplier:
    def __init__(
        self,
        cow: _cov.CowPageStore,
        pid: kernel.ProjectId,
        scope: kernel.ScopeKey,
        default_inc: str,
        graph_rev: int,
        min_rev: int,
    ) -> None:
        self._cow, self._pid, self._scope = cow, pid, scope
        self._default_inc, self._graph_rev, self._min_rev = default_inc, graph_rev, min_rev

    def apply_to_leaf(
        self, manifest: Mapping[str, Any] | None, deltas: Sequence[_cov.MonotonicDelta], *, clear_all_floors: bool
    ) -> _cov.LeafApplyResult:
        if manifest is None:
            entries, floors, inc, prev_rev, prev_graph = {}, {}, self._default_inc, 0, -1
        else:
            raw_floors = manifest.get("deletion_floors")
            if not isinstance(raw_floors, Mapping):
                raise _corrupt("corrupt_dependency_manifest", "Manifest deletion_floors must be a mapping.")
            entries = {e.prereq_task_id.value: e.to_dict() for e in _iter_entries(self._cow, manifest)}
            floors = {k: _cov.DeletionFloor.from_dict(v) for k, v in raw_floors.items()}
            inc, prev_rev, prev_graph = (
                str(manifest["incarnation"]),
                _m_int(manifest, "rev"),
                _m_int(manifest, "covered_graph_rev"),
            )
        next_entries, next_floors, changed = _cov.apply_monotonic_map_deltas(
            entries, floors, deltas, clear_all_floors=clear_all_floors
        )
        next_graph = max(prev_graph, self._graph_rev)
        if not (changed or manifest is None or next_graph > prev_graph):
            return _cov.LeafApplyResult(None, None, False, {"covered_graph_rev": next_graph})
        rel, dig = _write_shard(
            self._cow,
            incarnation=inc,
            page_rev=max(prev_rev + 1, self._min_rev),
            graph_rev=next_graph,
            entries=next_entries,
            floors=next_floors,
            spill_ids={d.entity_id for d in deltas if d.op == "upsert"},
        )
        return _cov.LeafApplyResult(rel, dig, True, {"covered_graph_rev": next_graph})


def _merge_chunks(entries: Sequence[project.DependencyEdgeEntry]) -> dict[str, tuple[kernel.TaskId, ...]]:
    grouped: dict[str, dict[int, tuple[int, tuple[kernel.TaskId, ...]]]] = {}
    for e in entries:
        chunks = grouped.setdefault(e.task_id.value, {})
        if e.chunk_index in chunks:
            raise _corrupt("corrupt_dependency_edge_page", f"Duplicate chunk for {e.task_id.value!r}.")
        chunks[e.chunk_index] = (e.chunk_count, e.depends_on)
    merged: dict[str, tuple[kernel.TaskId, ...]] = {}
    for tid_str, chunks in sorted(grouped.items()):
        counts = {cnt for cnt, _ in chunks.values()}
        if len(counts) != 1 or len(chunks) != next(iter(counts)):
            raise _corrupt("corrupt_dependency_edge_page", f"Incomplete edge chunks for {tid_str!r}.")
        merged[tid_str] = tuple(sorted({d for idx in sorted(chunks) for d in chunks[idx][1]}))
    return merged


def read_task_depends_on_blob(
    task: project.TaskAggregate,
    reader: project.ProjectTruthReader,
    *,
    allow_list_subclass: bool = False,
) -> tuple[kernel.TaskId, ...]:
    """Return a task's prerequisite IDs, validating overflow blob content when present."""
    if task.depends_on_blob_ref is None:
        return task.depends_on_task_ids
    payload = _storage.require_mapping_exact_keys(
        reader.read_blob(task.depends_on_blob_ref),
        _BLOB_KEYS,
        record_type="task_depends_on",
    )
    header = (payload["schema_format"], payload["kind"], payload["task_id"])
    raw_ids = payload["depends_on_task_ids"]
    valid_list = isinstance(raw_ids, list) if allow_list_subclass else type(raw_ids) is list
    if header != (project.FORMAT_VERSION, "task_depends_on", task.task_id.value) or not valid_list:
        raise _corrupt("corrupt_depends_on_blob", f"Invalid depends_on blob for {task.task_id.value!r}.")
    return tuple(sorted({kernel.TaskId(item) for item in raw_ids}))


def read_dependency_edge_shard(
    reader: project.ProjectTruthReader,
    shard_ref: project.DependencyEdgeShardRef,
    *,
    ensure_durable: bool,
) -> dict[str, tuple[kernel.TaskId, ...]]:
    """Read and validate one dependency edge shard page chain into merged forward edges."""
    raw_entries: list[project.DependencyEdgeEntry] = []
    seen_refs: set[str] = set()
    cursor: project.DependencyEdgeShardRef | None = shard_ref
    pages = 0
    while cursor is not None:
        if cursor.ref in seen_refs:
            raise _corrupt("corrupt_dependency_edge_page", f"Cycle in edge shard chain at {cursor.ref!r}.")
        seen_refs.add(cursor.ref)
        page = reader.read_dependency_edge_page(
            cursor.ref,
            expected_digest=cursor.digest,
            ensure_durable=ensure_durable,
        )
        pages += 1
        raw_entries.extend(page.items)
        cursor = page.prev_page
    if pages != shard_ref.page_count or len(raw_entries) != shard_ref.entry_count:
        raise _corrupt(
            "corrupt_dependency_edge_page",
            f"Edge shard chain mismatch: {pages}/{shard_ref.page_count}.",
        )
    return _merge_chunks(raw_entries)


def read_reverse_edge_shard_map(
    reader: project.ProjectTruthReader,
    graph: project.DependencyGraphSnapshot,
    shard_hexes: set[str] | frozenset[str],
    *,
    ensure_durable: bool = True,
) -> dict[str, dict[str, set[kernel.TaskId]]]:
    """Read graph edge shards and project live non-tombstoned reverse edges for ``shard_hexes``."""
    reverse: dict[str, dict[str, set[kernel.TaskId]]] = {hx: {} for hx in shard_hexes}
    tombstone_cache: dict[kernel.TaskId, bool] = {}
    for _, shard_ref in sorted(graph.edge_shards.items()):
        forward = read_dependency_edge_shard(reader, shard_ref, ensure_durable=ensure_durable)
        for dep_str, prereqs in sorted(forward.items()):
            matched = [prereq for prereq in prereqs if dependency_shard_hex(prereq) in shard_hexes]
            if not matched:
                continue
            dep_tid = kernel.TaskId(dep_str)
            if dep_tid not in tombstone_cache:
                tombstone_cache[dep_tid] = (
                    reader.read_task_tombstone(dep_tid, ensure_durable=ensure_durable) is not None
                )
            if not tombstone_cache[dep_tid]:
                for prereq in matched:
                    reverse[dependency_shard_hex(prereq)].setdefault(prereq.value, set()).add(dep_tid)
    return reverse


class DependencyIndex:
    """16-shard reverse dependency index backed by ``MonotonicProjectionPublisher``."""

    def __init__(
        self,
        layout: project.ProjectLayout | Path,
        *,
        project_id: kernel.ProjectId | str | None = None,
        storage: _storage.DurableStore | None = None,
        locks: project.ProjectLockManager | None = None,
        reader: project.ProjectTruthReader | None = None,
        project_store: project.ProjectStore | None = None,
        verifier: _cov.CoverageVerifier | None = None,
        publisher: _cov.MonotonicProjectionPublisher[_cov.MonotonicDelta] | None = None,
    ) -> None:
        self._layout = layout if isinstance(layout, project.ProjectLayout) else project.ProjectLayout(layout)
        self._storage = storage or _storage.DurableStore()
        self._project_store = project_store
        self._locks = locks or (
            project_store.locks if project_store is not None else project.ProjectLockManager(self._layout)
        )
        self._project_id = (
            None
            if project_id is None
            else (project_id if type(project_id) is kernel.ProjectId else kernel.ProjectId(project_id))
        )
        self._reader = reader or (
            project_store.reader
            if project_store is not None
            else project.ProjectTruthReader(
                self._layout, storage=self._storage, locks=self._locks, project_id_resolver=self._pid
            )
        )
        self._verifier, self._publisher = verifier, publisher

    @property
    def layout(self) -> project.ProjectLayout:
        return self._layout

    def _pid(self) -> kernel.ProjectId:
        if self._project_id is None:
            self._project_id = self._reader.read_project_identity().project_id
        return self._project_id

    def _get_verifier(self) -> _cov.CoverageVerifier:
        if self._verifier is None:
            self._verifier = _cov.CoverageVerifier(
                self._layout,
                project_id=self._pid(),
                reader=self._reader,
                storage=self._storage,
                locks=self._locks.hierarchy,
            )
        return self._verifier

    def _get_publisher(self) -> _cov.MonotonicProjectionPublisher[_cov.MonotonicDelta]:
        if self._publisher is None:
            if self._project_store is None:
                raise kernel.ValidationError(
                    "project_store_required", "Write operations require project_store or publisher."
                )
            self._publisher = _cov.MonotonicProjectionPublisher(
                self._project_store, project_id=self._pid(), storage=self._storage, locks=self._locks
            )
        return self._publisher

    def _cow(self, scope: kernel.ScopeKey) -> _cov.CowPageStore:
        return _cov.CowPageStore(
            _cov.default_leaf_base_dir(self._layout, scope),
            project_id=self._pid(),
            domain="dependency",
            scope_key=scope,
            storage=self._storage,
        )

    def _read_edge_shard(
        self, shard_ref: project.DependencyEdgeShardRef, *, ensure_durable: bool
    ) -> dict[str, tuple[kernel.TaskId, ...]]:
        return read_dependency_edge_shard(self._reader, shard_ref, ensure_durable=ensure_durable)

    def _task_deps(self, task: project.TaskAggregate) -> tuple[kernel.TaskId, ...]:
        try:
            return read_task_depends_on_blob(task, self._reader)
        except (_storage.StrictJsonError, kernel.ValidationError) as exc:
            raise _corrupt("corrupt_depends_on_blob", str(exc), exc) from exc

    def _probe(self, scope: kernel.ScopeKey, *, ensure_durable: bool, raise_on_error: bool) -> _ShardProbe:
        verifier = self._get_verifier()
        status, v_before, dirty = verifier.capture_vector("dependency", (scope,), include_catalog=True)
        if status != _cov.CoverageStatus.VERIFIED or v_before is None:
            reason = _cov.ProjectionReasonCode.INDEX_UNAVAILABLE.to_ref()
            env = (
                verifier.finalize_proof(v_before).envelope
                if v_before is not None
                else _cov.CoverageEnvelope(_cov.CoverageState.UNVERIFIED, kernel.ProofVerdict.UNVERIFIED, reason, dirty)
            )
            if raise_on_error:
                raise _cov.ProjectionUnavailableError(
                    "dependency_coverage_unavailable",
                    f"{scope.value} not cleanly covered.",
                    reason=env.reason or reason,
                )
            return _ShardProbe(scope, env, None, None, 0, None, False)
        se = v_before.entries[0]
        try:
            if se.view_root is not None:
                manifest = self._cow(scope).read_manifest(se.view_root, expected_digest=se.view_root_digest)
                covered_rev, count = _m_int(manifest, "covered_graph_rev"), _m_int(manifest, "entry_count")
            else:
                fence = self._reader.read_scope_fence(scope, ensure_durable=ensure_durable)
                raw_rev = None if fence is None else fence.domain_meta.get("covered_graph_rev")
                manifest, covered_rev, count = None, (None if raw_rev is None else int(raw_rev)), 0
            graph = self._reader.read_dependency_graph(ensure_durable=ensure_durable)
        except _PASSTHROUGH:
            raise
        except _READ_ERRORS as exc:
            if raise_on_error:
                raise
            return _ShardProbe(scope, _err_env(exc, scope), None, None, 0, None, False)
        eff_rev = 0 if (covered_rev is None and graph.graph_rev == 0) else covered_rev
        current = eff_rev is not None and eff_rev == graph.graph_rev
        env = (
            _cov.CoverageEnvelope(_cov.CoverageState.VERIFIED, kernel.ProofVerdict.VERIFIED)
            if current
            else _stale_env(scope)
        )
        return _ShardProbe(scope, env, manifest, eff_rev, count, graph, current, v_before)

    def _read_and_finalize(
        self, tid: kernel.TaskId, probe: _ShardProbe
    ) -> tuple[tuple[kernel.TaskId, ...], _cov.CoverageEnvelope | None]:
        deps: tuple[kernel.TaskId, ...] = ()
        if probe.manifest is not None:
            cow = self._cow(probe.scope_key)
            matches = _iter_entries(cow, probe.manifest, tid.value)
            deps = _resolve_deps(cow, matches[0]) if matches else ()
        assert probe.vector is not None
        check = self._get_verifier().finalize_proof(probe.vector)
        if check.verdict is not kernel.ProofVerdict.VERIFIED or check.proof is None:
            return (), check.envelope
        return ((), _stale_env(probe.scope_key)) if not probe.is_current else (deps, None)

    def apply_graph_delta(
        self,
        shard_scope_key: kernel.ScopeKey,
        tx_id: kernel.TxId,
        deltas: Sequence[_cov.MonotonicDelta],
        *,
        covered_graph_rev: int,
        actor: kernel.VerifiedActor,
        expected_incarnation: str | kernel.Incarnation | None = None,
        expected_fence_rev: int | kernel.Revision | None = None,
        updated_at: datetime | str | None = None,
    ) -> _cov.PublishOutcome:
        """Publish monotonic reverse-edge deltas via ``MonotonicProjectionPublisher``."""
        _req("scope_key", shard_scope_key, kernel.ScopeKey)
        raw_sk = shard_scope_key.value
        if not raw_sk.startswith("dep:") or raw_sk == "dep:graph":
            raise kernel.ValidationError("invalid_dependency_scope", f"Expected dep:<shard>, got {raw_sk!r}.")
        _hex(raw_sk.removeprefix("dep:"))
        kernel.require_strict_int(covered_graph_rev, "covered_graph_rev", min_value=0)
        checked = tuple(deltas)
        for d in checked:
            if type(d) is not _cov.MonotonicDelta or len(d.monotonic_key) != 3:
                raise kernel.ValidationError("invalid_dependency_delta", "Expected 3-tuple key MonotonicDelta.")
            if d.op == "upsert":
                e = DependencyReverseEntry.from_dict(d.payload)
                if (
                    e.prereq_task_id.value != d.entity_id
                    or dependency_shard_scope_key(e.prereq_task_id) != shard_scope_key
                ):
                    raise kernel.ValidationError("delta_target_mismatch", "Delta entry does not match entity/shard.")
        pub, exp = self._get_publisher(), expected_incarnation
        fence = None if exp is not None else self._reader.read_scope_fence(shard_scope_key, ensure_durable=False)
        if exp is not None:
            inc = exp.value if type(exp) is kernel.Incarnation else exp
        else:
            inc = fence.scope_incarnation.value if fence is not None else f"dep-{tx_id.value[:24]}"
        applier = _DependencyLeafApplier(
            self._cow(shard_scope_key),
            self._pid(),
            shard_scope_key,
            inc,
            covered_graph_rev,
            1 if fence is None else fence.rev.value + 1,
        )
        return pub.publish_deltas(
            shard_scope_key,
            tx_id,
            checked,
            applier=applier,
            actor=actor,
            expected_incarnation=exp,
            expected_fence_rev=expected_fence_rev,
            updated_at=updated_at,
        )

    def resolve_wakeup_targets(self, prereq_task_id: kernel.TaskId | str) -> WakeupTargets:
        """Zero-write lookup of downstream wakeup targets; fails closed with ``fallback_bump_catalog=True``."""
        tid = _tid(prereq_task_id)
        scope = dependency_shard_scope_key(tid)
        probe = self._probe(scope, ensure_durable=False, raise_on_error=False)
        if probe.vector is None:
            return WakeupTargets(tid, (), (), True, probe.envelope)
        try:
            deps, fail_env = self._read_and_finalize(tid, probe)
        except _PASSTHROUGH:
            raise
        except _READ_ERRORS as exc:
            return WakeupTargets(tid, (), (), True, _err_env(exc, scope))
        if fail_env is not None:
            return WakeupTargets(tid, (), (), True, fail_env)
        ready_keys: set[kernel.ScopeKey] = set()
        fallback = False
        for dep_id in deps:
            try:
                task = self._reader.read_task(dep_id, ensure_durable=False)
                if task is None:
                    fallback = fallback or (self._reader.read_task_tombstone(dep_id, ensure_durable=False) is None)
                else:
                    ready_keys.add(ready_owner_scope_key(task.placement, group_name=task.group_name))
            except _PASSTHROUGH:
                raise
            except (*_READ_ERRORS, kernel.ValidationError):
                fallback = True
        return WakeupTargets(tid, deps, tuple(sorted(ready_keys)), fallback, probe.envelope)

    def prove_dependents_for_cleanup(self, prereq_task_id: kernel.TaskId | str) -> tuple[kernel.TaskId, ...]:
        """Prove live direct dependents under ``DEPENDENCY_GRAPH(30)`` (raises on unverified/stale)."""
        tid = _tid(prereq_task_id)
        self._locks.assert_held(
            _storage.LockKey(
                "shared", project.SHARED_LOCK_RANKS["DEPENDENCY_GRAPH"], self._layout.dependency_graph_lock_file
            ),
            min_mode="exclusive",
        )
        scope = dependency_shard_scope_key(tid)
        probe = self._probe(scope, ensure_durable=True, raise_on_error=True)
        assert probe.graph is not None
        if not probe.is_current:
            raise _cov.ProjectionUnavailableError(
                "dependency_shard_stale",
                f"{scope.value} covered_graph_rev ({probe.covered_graph_rev}) != graph_rev ({probe.graph.graph_rev}).",
                reason=_cov.ProjectionReasonCode.INDEX_NOT_READY.to_ref(),
            )
        candidates, fail_env = self._read_and_finalize(tid, probe)
        if fail_env is not None:
            raise _cov.ProjectionUnavailableError(
                "dependency_coverage_unverified",
                f"CoverageProof failed for {scope.value}.",
                reason=fail_env.reason or _cov.ProjectionReasonCode.INDEX_UNAVAILABLE.to_ref(),
            )
        live: list[kernel.TaskId] = []
        edge_cache: dict[str, dict[str, tuple[kernel.TaskId, ...]]] = {}
        for dep_id in candidates:
            if self._reader.read_task_tombstone(dep_id, ensure_durable=True) is not None:
                continue
            task = self._reader.read_task(dep_id, ensure_durable=True)
            if task is None:
                raise _cov.ProjectionUnavailableError(
                    "dependent_task_unverifiable",
                    f"{dep_id.value!r} missing without tombstone.",
                    reason=_cov.ProjectionReasonCode.INDEX_UNAVAILABLE.to_ref(),
                )
            if task.dependency_graph_rev < probe.graph.graph_rev:
                hx = dependency_shard_hex(dep_id)
                if hx not in edge_cache:
                    ref = probe.graph.edge_shards.get(hx)
                    edge_cache[hx] = {} if ref is None else self._read_edge_shard(ref, ensure_durable=True)
                deps = edge_cache[hx].get(dep_id.value, ())
            else:
                deps = self._task_deps(task)
            if tid in deps:
                live.append(dep_id)
        return tuple(sorted(live))

    def rebuild_shard(
        self,
        shard_hex: str,
        *,
        actor: kernel.VerifiedActor,
        graph_snapshot: project.DependencyGraphSnapshot | None = None,
        new_incarnation: kernel.Incarnation | str | None = None,
        updated_at: datetime | str | None = None,
    ) -> _cov.RebuildResult:
        """Deterministically rebuild one shard from authoritative graph edges and live tasks."""
        hx, publisher, scope = _hex(shard_hex), self._get_publisher(), kernel.ScopeKey(f"dep:{_hex(shard_hex)}")
        fence = self._reader.read_scope_fence(scope, ensure_durable=True)
        graph = (
            graph_snapshot if graph_snapshot is not None else self._reader.read_dependency_graph(ensure_durable=True)
        )
        forward: dict[str, tuple[kernel.TaskId, ...]] = {}
        for _, shard_ref in sorted(graph.edge_shards.items()):
            forward.update(self._read_edge_shard(shard_ref, ensure_durable=True))
        reverse_map: dict[kernel.TaskId, set[kernel.TaskId]] = {}
        for dep_str, prereq_ids in sorted(forward.items()):
            matched = [p for p in prereq_ids if dependency_shard_hex(p) == hx]
            if matched and self._reader.read_task_tombstone(kernel.TaskId(dep_str), ensure_durable=True) is None:
                for pt in matched:
                    reverse_map.setdefault(pt, set()).add(kernel.TaskId(dep_str))
        rebuilt: dict[str, dict[str, Any]] = {}
        for pt_id, deps in sorted(reverse_map.items()):
            pt = self._reader.read_task(pt_id, ensure_durable=True)
            t_rev = 0 if (pt is None or pt.rev is None) else pt.rev.value
            rebuilt[pt_id.value] = DependencyReverseEntry(
                pt_id, graph.graph_rev, t_rev, 0, tuple(sorted(deps))
            ).to_dict()
        inc = (
            kernel.Incarnation(
                f"dep-{hx}-{_storage.canonical_json_digest({'scope': scope.value, 'graph_rev': graph.graph_rev, 'entries': rebuilt})[:24]}"
            )
            if new_incarnation is None
            else (
                new_incarnation if type(new_incarnation) is kernel.Incarnation else kernel.Incarnation(new_incarnation)
            )
        )
        if fence is None:
            exp_rev = kernel.ExpectedRevision(kernel.Revision(0))
            clear_ids, covered_rev, m_rev = (), 1, max(1, graph.graph_rev)
        else:
            exp_rev = kernel.ExpectedRevision(fence.rev)
            pending = publisher.read_all_pending_intents(fence, ensure_durable=True)

            def _can_clear(i: project.PendingTxIntent) -> bool:
                if i.entity_kind == "dependency":
                    return i.min_source_rev <= graph.graph_rev and (
                        i.expected_graph_rev is None or i.expected_graph_rev <= graph.graph_rev
                    )
                if i.entity_kind == "task" and i.op_kind == "task_cleanup":
                    tomb = self._reader.read_task_tombstone(kernel.TaskId(i.subject_id), ensure_durable=True)
                    return tomb is not None and tomb.final_task_rev.value >= i.min_source_rev
                return False

            clear_ids = tuple(i.tx_id for i in pending if _can_clear(i))
            covered_rev = (fence.rev.value + 1) if len(clear_ids) == len(pending) else fence.covered_rev
            tail = (fence.view_root or "").rsplit("/m", 1)[-1].split(".", 1)[0]
            prev_m_rev = int(tail) if fence.view_root and "/m" in fence.view_root and tail.isdigit() else 0
            m_rev = max(fence.rev.value + 1, graph.graph_rev, prev_m_rev + 1)
        return publisher.commit_rebuild(
            scope,
            inc,
            expected_rev=exp_rev,
            covered_rev=covered_rev,
            clear_tx_ids=clear_ids,
            domain_meta={"covered_graph_rev": graph.graph_rev},
            actor=actor,
            updated_at=updated_at,
            rebuild_writer=lambda cow, t_inc: _write_shard(
                cow,
                incarnation=t_inc.value,
                page_rev=m_rev,
                graph_rev=graph.graph_rev,
                entries=rebuilt,
                floors={},
            ),
        )

    def check_health_readonly(self, shard_hex: str | None = None) -> tuple[DependencyShardHealth, ...]:
        """Zero-write health check for one or all dependency shards (``read_only_guard()`` safe)."""
        targets = (_hex(shard_hex),) if shard_hex is not None else tuple(sorted(_VALID_SHARDS))
        verifier, out = self._get_verifier(), []
        for hx in targets:
            scope = kernel.ScopeKey(f"dep:{hx}")
            probe = self._probe(scope, ensure_durable=False, raise_on_error=False)
            if probe.vector is None:
                out.append(DependencyShardHealth(scope, False, None, 0, probe.envelope))
                continue
            chk = verifier.finalize_proof(probe.vector)
            ok = chk.verdict is kernel.ProofVerdict.VERIFIED
            env = _stale_env(scope) if (ok and not probe.is_current) else chk.envelope
            healthy = ok and probe.is_current
            out.append(DependencyShardHealth(scope, healthy, probe.covered_graph_rev, probe.entry_count, env))
        return tuple(out)


__all__ = (
    "DEPENDENCY_OUT_DEGREE_OVERFLOW_LIMIT",
    "DEPENDENCY_PAGE_MAX_BYTES",
    "DEPENDENCY_PAGE_MAX_ENTRIES",
    "DependencyIndex",
    "DependencyReverseEntry",
    "DependencyShardHealth",
    "WakeupTargets",
    "dependency_shard_hex",
    "dependency_shard_scope_key",
)
