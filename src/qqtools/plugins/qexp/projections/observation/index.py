"""16-shard task observation index backed by compact 6-view CoW pages."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

from ... import kernel, project
from ... import storage as _storage
from ...project.layout import OBSERVATION_SHARD_COUNT
from .. import coverage as _cov
from .layout import (
    OBSERVATION_LAYOUT_VERSION,
    OBSERVATION_PAGE_MAX_BYTES,
    OBSERVATION_PAGE_MAX_ENTRIES,
    OBSERVATION_VIEW_MAX_ENTRIES,
    OBSERVATION_VIEW_TAGS,
    TERMINAL_PHASES,
    ActiveIndexRow,
    GroupMemberRow,
    HistoryIndexRow,
    ObservationRow,
    active_bucket_for_row,
    active_key,
    build_observation_manifest_extra,
    decode_floor_entry,
    decode_name_entry,
    encode_floor_entry,
    encode_name_entry,
    entry_key_for_view,
    floor_key,
    group_key,
    history_key,
    name_key,
    primary_key,
    validate_observation_manifest_meta,
    view_page_rel_path,
)

_VALID_SHARDS: Final = frozenset(f"{i:02x}" for i in range(OBSERVATION_SHARD_COUNT))
_PAGE_HEADER_RESERVE: Final[int] = 768
_COALESCE_UNDERFULL_ENTRIES: Final[int] = 32
_COALESCE_UNDERFULL_BYTES: Final[int] = 8_192
_COALESCE_NEIGHBOR_MAX_ENTRIES: Final[int] = 64

_READ_ERRORS = (_cov.ProjectionUnavailableError, kernel.FailClosedError, _storage.StorageError, OSError)
_PASSTHROUGH = (_storage.IoBoundaryViolationError, _storage.ReadOnlyViolationError)
_CORRUPT = (_cov.ProjectionUnavailableError, _storage.StrictJsonError, _storage.BlobCorruptionError)


def _req_shard(shard_hex: object) -> str:
    if type(shard_hex) is not str or shard_hex not in _VALID_SHARDS:
        raise kernel.ValidationError("invalid_observation_shard", f"Invalid observation shard hex: {shard_hex!r}.")
    return shard_hex


def _corrupt(code: str, message: str, cause: BaseException | None = None) -> _cov.ProjectionUnavailableError:
    err = _cov.ProjectionUnavailableError(code, message, reason=_cov.ProjectionReasonCode.DIGEST_MISMATCH.to_ref())
    err.__cause__ = cause
    return err


def _capacity_exceeded(exc: BaseException) -> _cov.ProjectionUnavailableError:
    err = _cov.ProjectionUnavailableError(
        "projection_capacity_exceeded",
        f"Observation shard manifest exceeded CoW capacity: {exc}",
        reason=_cov.ProjectionReasonCode.PROJECTION_CAPACITY_EXCEEDED.to_ref(),
    )
    err.__cause__ = exc
    return err


def _error_env(exc: BaseException, scope: kernel.ScopeKey) -> _cov.CoverageEnvelope:
    corrupt = isinstance(exc, (*_CORRUPT, _storage.JournalCorruptionError))
    verdict = kernel.ProofVerdict.CORRUPT if corrupt else kernel.ProofVerdict.UNVERIFIED
    code = _cov.ProjectionReasonCode.DIGEST_MISMATCH if corrupt else _cov.ProjectionReasonCode.INDEX_UNAVAILABLE
    return _cov.CoverageEnvelope(
        _cov.CoverageState.UNVERIFIED,
        verdict,
        (getattr(exc, "reason", None) or code.to_ref()) if corrupt else code.to_ref(),
        (scope,),
    )


def _compute_counts(rows: Mapping[str, Mapping[str, Any]]) -> tuple[dict[str, int], int]:
    counts: dict[str, int] = {}
    paused = 0
    for entry in rows.values():
        phase = str(entry["phase"])
        counts[phase] = counts.get(phase, 0) + 1
        paused += int(phase == "queued" and entry["paused"] is True)
    return dict(sorted(counts.items())), paused


def _adjust_counts(counts: dict[str, int], paused: int, row: Mapping[str, Any], delta: int) -> int:
    phase = str(row["phase"])
    updated = counts.get(phase, 0) + delta
    if updated < 0:
        raise _corrupt("corrupt_observation_manifest", f"Negative phase count for {phase!r}.")
    if updated == 0:
        counts.pop(phase, None)
    else:
        counts[phase] = updated
    if phase == "queued" and row["paused"] is True:
        paused += delta
        if paused < 0:
            raise _corrupt("corrupt_observation_manifest", "Negative paused_queued_count.")
    return paused


def _chunk_encoded_size(items: Sequence[tuple[tuple[str, ...], dict[str, Any]]]) -> int:
    body = {
        "entries": [entry for _, entry in items],
        "min_key": list(items[0][0]),
        "max_key": list(items[-1][0]),
    }
    return len(_storage.canonical_json_bytes(body)) + _PAGE_HEADER_RESERVE


def _split_view_chunks(
    view_tag: str,
    sorted_items: Sequence[tuple[tuple[str, ...], dict[str, Any]]],
) -> list[list[tuple[tuple[str, ...], dict[str, Any]]]]:
    max_entries = OBSERVATION_VIEW_MAX_ENTRIES[view_tag]
    chunks: list[list[tuple[tuple[str, ...], dict[str, Any]]]] = []
    for item in sorted_items:
        if chunks:
            cand = [*chunks[-1], item]
            if len(cand) <= max_entries and _chunk_encoded_size(cand) <= OBSERVATION_PAGE_MAX_BYTES:
                chunks[-1].append(item)
                continue
        chunks.append([item])
    return chunks


def _write_view_chunk(
    cow: _cov.CowPageStore,
    view_tag: str,
    inc: str,
    rev: int,
    page_index: int,
    chunk: Sequence[tuple[tuple[str, ...], dict[str, Any]]],
) -> _cov.CowPageRef:
    entries = [entry for _, entry in chunk]
    min_k = chunk[0][0]
    max_k = chunk[-1][0]
    dig = _storage.canonical_json_digest(
        {"view_tag": view_tag, "incarnation": inc, "page_rev": rev, "page_index": page_index, "entries": entries}
    )
    return cow.write_page(
        incarnation=inc,
        page_rev=rev,
        page_index=page_index,
        entries=entries,
        min_key=min_k,
        max_key=max_k,
        rel_path=view_page_rel_path(view_tag, page_index, rev, dig),
        max_bytes=OBSERVATION_PAGE_MAX_BYTES,
    )


def _pack_view_pages(
    cow: _cov.CowPageStore,
    view_tag: str,
    inc: str,
    rev: int,
    sorted_items: Sequence[tuple[tuple[str, ...], dict[str, Any]]],
    *,
    start_index: int = 0,
) -> list[_cov.CowPageRef]:
    if not sorted_items:
        return []
    chunks = _split_view_chunks(view_tag, sorted_items)
    return [
        _write_view_chunk(cow, view_tag, inc, rev, start_index + offset, chunk) for offset, chunk in enumerate(chunks)
    ]


def _decode_view_page_items(
    view_tag: str,
    entries: Sequence[Mapping[str, Any]],
) -> list[tuple[tuple[str, ...], dict[str, Any]]]:
    items: list[tuple[tuple[str, ...], dict[str, Any]]] = []
    for raw in entries:
        if view_tag == "0":
            d = ObservationRow.from_dict(raw).to_dict()
        elif view_tag == "1":
            d = GroupMemberRow.from_dict(raw).to_dict()
        elif view_tag == "2":
            d = HistoryIndexRow.from_dict(raw).to_dict()
        elif view_tag == "3":
            d = ActiveIndexRow.from_dict(raw).to_dict()
        elif view_tag == "4":
            name, tid = decode_name_entry(raw)
            d = {"name": name, "task_id": tid}
        elif view_tag == "5":
            tid, fl = decode_floor_entry(raw)
            d = encode_floor_entry(tid, fl)
        else:
            raise _corrupt("corrupt_observation_view", f"Unknown observation view tag: {view_tag!r}.")
        items.append((entry_key_for_view(view_tag, d), d))
    return items


def _is_underfull(chunk: Sequence[tuple[tuple[str, ...], dict[str, Any]]]) -> bool:
    return len(chunk) < _COALESCE_UNDERFULL_ENTRIES and _chunk_encoded_size(chunk) < _COALESCE_UNDERFULL_BYTES


def _verify_non_overlapping(refs: Sequence[_cov.CowPageRef]) -> None:
    prev: _cov.CowPageRef | None = None
    for curr in refs:
        if not curr.min_key or not curr.max_key or curr.min_key > curr.max_key:
            raise _corrupt("corrupt_observation_pages", f"Invalid page key bounds: {curr.min_key}..{curr.max_key}.")
        if prev is not None and prev.max_key >= curr.min_key:
            raise _corrupt("overlapping_observation_pages", f"{prev.max_key} >= {curr.min_key}.")
        prev = curr


def _apply_view_ops(
    cow: _cov.CowPageStore,
    view_tag: str,
    inc: str,
    next_rev: int,
    old_refs: Sequence[_cov.CowPageRef],
    ops: Mapping[tuple[str, ...], dict[str, Any] | None],
    *,
    cached_pages: Mapping[int, list[tuple[tuple[str, ...], dict[str, Any]]]] | None = None,
) -> tuple[list[_cov.CowPageRef], int]:
    """Single-owner linear pass over ``old_refs`` with pending-tail coalescing."""
    if not ops:
        out = list(old_refs)
        return out, sum(ref.entry_count for ref in out)
    if not old_refs:
        live = sorted(((k, v) for k, v in ops.items() if v is not None), key=lambda kv: kv[0])
        packed = _pack_view_pages(cow, view_tag, inc, next_rev, live)
        return packed, len(live)

    dirty_by_idx: dict[int, dict[tuple[str, ...], dict[str, Any] | None]] = {}
    for key, value in ops.items():
        idx = bisect_left(old_refs, key, key=lambda ref: ref.max_key)
        if idx >= len(old_refs):
            idx = len(old_refs) - 1
        dirty_by_idx.setdefault(idx, {})[key] = value

    max_entries = OBSERVATION_VIEW_MAX_ENTRIES[view_tag]
    out_refs: list[_cov.CowPageRef] = []
    pending_tail: list[tuple[tuple[str, ...], dict[str, Any]]] | None = None
    page_idx = 0

    def _read_items(i: int) -> list[tuple[tuple[str, ...], dict[str, Any]]]:
        if cached_pages is not None and i in cached_pages:
            return cached_pages[i]
        ref = old_refs[i]
        env = cow.read_page(ref.page_path, expected_digest=ref.content_digest, max_bytes=OBSERVATION_PAGE_MAX_BYTES)
        return _decode_view_page_items(view_tag, env.entries)

    def _flush(items: Sequence[tuple[tuple[str, ...], dict[str, Any]]]) -> None:
        nonlocal page_idx
        if not items:
            return
        chunks = _split_view_chunks(view_tag, items)
        for chunk in chunks:
            out_refs.append(_write_view_chunk(cow, view_tag, inc, next_rev, page_idx, chunk))
            page_idx += 1

    last_idx = len(old_refs) - 1
    for i, ref in enumerate(old_refs):
        page_ops = dirty_by_idx.get(i)
        if page_ops is not None:
            entry_map = dict(_read_items(i))
            for key, value in page_ops.items():
                if value is None:
                    entry_map.pop(key, None)
                else:
                    entry_map[key] = value
            combined = [*(pending_tail or ()), *sorted(entry_map.items(), key=lambda kv: kv[0])]
            pending_tail = None
            if combined:
                chunks = _split_view_chunks(view_tag, combined)
                for chunk in chunks[:-1]:
                    out_refs.append(_write_view_chunk(cow, view_tag, inc, next_rev, page_idx, chunk))
                    page_idx += 1
                last_chunk = chunks[-1]
                if i < last_idx and _is_underfull(last_chunk):
                    pending_tail = last_chunk
                else:
                    out_refs.append(_write_view_chunk(cow, view_tag, inc, next_rev, page_idx, last_chunk))
                    page_idx += 1
            continue

        if pending_tail is not None:
            if ref.entry_count <= _COALESCE_NEIGHBOR_MAX_ENTRIES:
                clean_items = _read_items(i)
                merged = [*pending_tail, *clean_items]
                if len(merged) <= max_entries and _chunk_encoded_size(merged) <= OBSERVATION_PAGE_MAX_BYTES:
                    pending_tail = None
                    if i < last_idx and _is_underfull(merged):
                        pending_tail = merged
                    else:
                        out_refs.append(_write_view_chunk(cow, view_tag, inc, next_rev, page_idx, merged))
                        page_idx += 1
                    continue
            _flush(pending_tail)
            pending_tail = None
        out_refs.append(ref)

    if pending_tail is not None:
        _flush(pending_tail)

    _verify_non_overlapping(out_refs)
    return out_refs, sum(ref.entry_count for ref in out_refs)


def _partition_refs_by_view(refs: Sequence[_cov.CowPageRef]) -> dict[str, list[_cov.CowPageRef]]:
    by_view: dict[str, list[_cov.CowPageRef]] = {tag: [] for tag in OBSERVATION_VIEW_TAGS}
    prev_tag = ""
    for ref in refs:
        if not ref.min_key or not ref.max_key:
            raise _corrupt("corrupt_observation_pages", "CoW page ref missing min_key or max_key.")
        min_tag = ref.min_key[0]
        max_tag = ref.max_key[0]
        if type(min_tag) is not str or min_tag != max_tag or min_tag not in by_view:
            raise _corrupt("corrupt_observation_pages", f"Invalid view tag bounds: {ref.min_key}..{ref.max_key}.")
        if min_tag < prev_tag:
            raise _corrupt("corrupt_observation_pages", f"Out-of-order view tags: {min_tag!r} after {prev_tag!r}.")
        prev_tag = min_tag
        by_view[min_tag].append(ref)
    for tag in OBSERVATION_VIEW_TAGS:
        _verify_non_overlapping(by_view[tag])
    return by_view


def _write_observation_manifest(
    cow: _cov.CowPageStore,
    inc: str,
    rev: int,
    refs: Sequence[_cov.CowPageRef],
    *,
    entry_count: int,
    phase_counts: Mapping[str, int],
    paused_queued_count: int,
    view_counts: Mapping[str, int],
) -> tuple[str, kernel.Digest]:
    extra = build_observation_manifest_extra(
        entry_count=entry_count,
        phase_counts=phase_counts,
        paused_queued_count=paused_queued_count,
        view_counts=view_counts,
    )
    try:
        return cow.write_manifest(incarnation=inc, rev=rev, page_refs=refs, extra_fields=extra)
    except _storage.RecordSizeError as exc:
        if exc.record_type == "cow_manifest":
            raise _capacity_exceeded(exc) from exc
        raise


def _build_all_view_items(
    entries: Mapping[str, Mapping[str, Any]],
    floors: Mapping[str, _cov.DeletionFloor],
) -> dict[str, list[tuple[tuple[str, ...], dict[str, Any]]]]:
    v0: list[tuple[tuple[str, ...], dict[str, Any]]] = []
    v1: list[tuple[tuple[str, ...], dict[str, Any]]] = []
    v2: list[tuple[tuple[str, ...], dict[str, Any]]] = []
    v3: list[tuple[tuple[str, ...], dict[str, Any]]] = []
    v4: list[tuple[tuple[str, ...], dict[str, Any]]] = []
    v5: list[tuple[tuple[str, ...], dict[str, Any]]] = []

    for tid in sorted(entries):
        row_dict = ObservationRow.from_dict(entries[tid]).to_dict()
        v0.append((primary_key(tid), row_dict))
        if row_dict["group_name"] is not None:
            g_dict = GroupMemberRow.from_observation_dict(row_dict).to_dict()
            v1.append((group_key(g_dict["group_name"], tid), g_dict))
        if row_dict["phase"] in TERMINAL_PHASES:
            h_dict = HistoryIndexRow.from_observation_dict(row_dict).to_dict()
            v2.append((history_key(h_dict["phase"], h_dict["phase_changed_at"], tid), h_dict))
        else:
            bucket = active_bucket_for_row(row_dict["phase"], row_dict["paused"])
            assert bucket is not None
            a_dict = ActiveIndexRow.from_observation_dict(row_dict).to_dict()
            v3.append((active_key(bucket, tid), a_dict))
        n_dict = encode_name_entry(row_dict["name"], tid)
        v4.append((name_key(n_dict["name"], tid), n_dict))

    for tid in sorted(floors):
        f_dict = encode_floor_entry(tid, floors[tid])
        v5.append((floor_key(tid), f_dict))

    v1.sort(key=lambda kv: kv[0])
    v2.sort(key=lambda kv: kv[0])
    v3.sort(key=lambda kv: kv[0])
    v4.sort(key=lambda kv: kv[0])
    return {"0": v0, "1": v1, "2": v2, "3": v3, "4": v4, "5": v5}


def _write_full_observation_views(
    cow: _cov.CowPageStore,
    inc: str,
    rev: int,
    entries: Mapping[str, Mapping[str, Any]],
    floors: Mapping[str, _cov.DeletionFloor],
) -> tuple[str, kernel.Digest]:
    by_view = _build_all_view_items(entries, floors)
    all_refs: list[_cov.CowPageRef] = []
    view_counts: dict[str, int] = {}
    for tag in OBSERVATION_VIEW_TAGS:
        view_items = by_view[tag]
        view_counts[tag] = len(view_items)
        all_refs.extend(_pack_view_pages(cow, tag, inc, rev, view_items))
    counts, paused = _compute_counts(entries)
    return _write_observation_manifest(
        cow,
        inc,
        rev,
        all_refs,
        entry_count=view_counts["0"],
        phase_counts=counts,
        paused_queued_count=paused,
        view_counts=view_counts,
    )


def _derive_secondary_ops(
    row_transitions: Mapping[str, tuple[dict[str, Any] | None, dict[str, Any] | None]],
) -> tuple[
    dict[tuple[str, ...], dict[str, Any] | None],
    dict[tuple[str, ...], dict[str, Any] | None],
    dict[tuple[str, ...], dict[str, Any] | None],
    dict[tuple[str, ...], dict[str, Any] | None],
]:
    v1_ops: dict[tuple[str, ...], dict[str, Any] | None] = {}
    v2_ops: dict[tuple[str, ...], dict[str, Any] | None] = {}
    v3_ops: dict[tuple[str, ...], dict[str, Any] | None] = {}
    v4_ops: dict[tuple[str, ...], dict[str, Any] | None] = {}

    for tid, (old_row, new_row) in row_transitions.items():
        # View "1": by_group (stably keyed ("1", group_name, task_id))
        old_g = None if old_row is None else old_row["group_name"]
        new_g = None if new_row is None else new_row["group_name"]
        old_g_dict = None if old_g is None else GroupMemberRow.from_observation_dict(old_row).to_dict()
        new_g_dict = None if new_g is None else GroupMemberRow.from_observation_dict(new_row).to_dict()
        if old_g is not None and old_g != new_g:
            v1_ops[group_key(old_g, tid)] = None
        if new_g is not None and (old_g != new_g or old_g_dict != new_g_dict):
            assert new_g_dict is not None
            v1_ops[group_key(new_g, tid)] = new_g_dict

        # View "2": by_history (terminal only)
        old_h_key = (
            history_key(old_row["phase"], old_row["phase_changed_at"], tid)
            if old_row is not None and old_row["phase"] in TERMINAL_PHASES
            else None
        )
        new_h_key = (
            history_key(new_row["phase"], new_row["phase_changed_at"], tid)
            if new_row is not None and new_row["phase"] in TERMINAL_PHASES
            else None
        )
        old_h_dict = None if old_h_key is None else HistoryIndexRow.from_observation_dict(old_row).to_dict()
        new_h_dict = None if new_h_key is None else HistoryIndexRow.from_observation_dict(new_row).to_dict()
        if old_h_key is not None and old_h_key != new_h_key:
            v2_ops[old_h_key] = None
        if new_h_key is not None and (old_h_key != new_h_key or old_h_dict != new_h_dict):
            assert new_h_dict is not None
            v2_ops[new_h_key] = new_h_dict

        # View "3": by_active (active only)
        old_b = None if old_row is None else active_bucket_for_row(old_row["phase"], old_row["paused"])
        new_b = None if new_row is None else active_bucket_for_row(new_row["phase"], new_row["paused"])
        old_a_key = None if old_b is None else active_key(old_b, tid)
        new_a_key = None if new_b is None else active_key(new_b, tid)
        old_a_dict = None if old_a_key is None else ActiveIndexRow.from_observation_dict(old_row).to_dict()
        new_a_dict = None if new_a_key is None else ActiveIndexRow.from_observation_dict(new_row).to_dict()
        if old_a_key is not None and old_a_key != new_a_key:
            v3_ops[old_a_key] = None
        if new_a_key is not None and (old_a_key != new_a_key or old_a_dict != new_a_dict):
            assert new_a_dict is not None
            v3_ops[new_a_key] = new_a_dict

        # View "4": by_name (0 ops on phase transitions!)
        old_n = None if old_row is None else old_row["name"]
        new_n = None if new_row is None else new_row["name"]
        if old_n != new_n:
            if old_n is not None:
                v4_ops[name_key(old_n, tid)] = None
            if new_n is not None:
                v4_ops[name_key(new_n, tid)] = encode_name_entry(new_n, tid)

    return v1_ops, v2_ops, v3_ops, v4_ops


def _max_floor(a: _cov.DeletionFloor | None, b: _cov.DeletionFloor | None) -> _cov.DeletionFloor | None:
    if a is None:
        return b
    if b is None:
        return a
    return a if a.sort_key >= b.sort_key else b


def observation_shard_hex(task_id: kernel.TaskId | str) -> str:
    """Return the PYTHONHASHSEED-independent 2-hex observation shard name."""
    tid = task_id if type(task_id) is kernel.TaskId else kernel.TaskId(task_id)
    return f"{kernel.stable_shard_index(tid.value, OBSERVATION_SHARD_COUNT):02x}"


def observation_shard_scope_key(task_id: kernel.TaskId | str) -> kernel.ScopeKey:
    """Return the canonical ``obs:<00..0f>`` ``ScopeKey`` for ``task_id``."""
    return kernel.ScopeKey(f"obs:{observation_shard_hex(task_id)}")


@dataclass(frozen=True, slots=True)
class ObservationShardSummary:
    """Compact shard-level manifest summary for one observation shard."""

    scope_key: kernel.ScopeKey
    incarnation: str
    view_root: str | None
    view_root_digest: kernel.Digest | None
    phase_counts: Mapping[str, int]
    paused_queued_count: int
    entry_count: int

    def __post_init__(self) -> None:
        kernel.Incarnation(self.incarnation)
        if not isinstance(self.phase_counts, Mapping):
            raise kernel.ValidationError("invalid_phase_counts", "phase_counts must be a mapping.")
        frozen = {
            str(p): kernel.require_strict_int(c, "phase_counts", min_value=0)
            for p, c in sorted(self.phase_counts.items())
        }
        object.__setattr__(self, "phase_counts", MappingProxyType(frozen))
        kernel.require_strict_int(self.paused_queued_count, "paused_queued_count", min_value=0)
        kernel.require_strict_int(self.entry_count, "entry_count", min_value=0)


@dataclass(frozen=True, slots=True)
class ObservationShardHealth:
    """Read-only health status for one observation shard."""

    scope_key: kernel.ScopeKey
    healthy: bool
    entry_count: int
    coverage: _cov.CoverageEnvelope

    def __post_init__(self) -> None:
        kernel.require_strict_bool(self.healthy, "healthy")
        kernel.require_strict_int(self.entry_count, "entry_count", min_value=0)


class _ObservationLeafApplier:
    """Incremental 6-view CoW leaf applier rewriting only touched shard pages."""

    def __init__(self, cow: _cov.CowPageStore, default_inc: str, min_rev: int) -> None:
        self._cow = cow
        self._default_inc = default_inc
        self._min_rev = min_rev

    def apply_to_leaf(
        self, manifest: Mapping[str, Any] | None, deltas: Sequence[_cov.MonotonicDelta], *, clear_all_floors: bool
    ) -> _cov.LeafApplyResult:
        if manifest is None:
            entries, floors, _ = _cov.apply_monotonic_map_deltas({}, {}, deltas, clear_all_floors=clear_all_floors)
            rel, digest = _write_full_observation_views(
                self._cow, self._default_inc, max(1, self._min_rev), entries, floors
            )
            return _cov.LeafApplyResult(rel, digest, True)

        # Strict manifest gate: reject unsupported or corrupted roots fail-closed as CORRUPT (DIGEST_MISMATCH).
        total, counts, paused, view_counts = validate_observation_manifest_meta(manifest)
        inc = str(manifest["incarnation"])
        try:
            prev_rev = kernel.require_strict_int(manifest["rev"], "rev", min_value=0)
        except (KeyError, kernel.ValidationError) as exc:
            raise _corrupt("corrupt_observation_manifest", f"Invalid rev: {exc}", exc) from exc

        all_refs = self._cow.iter_manifest_page_refs(manifest)
        refs_by_view = _partition_refs_by_view(all_refs)
        next_rev = max(prev_rev + 1, self._min_rev)

        # Lookup View "5" floors ONLY for incoming entity_ids (0 reads when view_counts["5"] == 0).
        touched_floors: dict[str, _cov.DeletionFloor] = {}
        cached_v5_pages: dict[int, list[tuple[tuple[str, ...], dict[str, Any]]]] = {}
        refs5 = refs_by_view["5"]
        if view_counts["5"] > 0 and refs5 and deltas:
            incoming_ids = {d.entity_id for d in deltas}
            v5_page_indices: set[int] = set()
            for tid in incoming_ids:
                fk = floor_key(tid)
                idx = bisect_left(refs5, fk, key=lambda ref: ref.max_key)
                if idx < len(refs5) and refs5[idx].min_key <= fk <= refs5[idx].max_key:
                    v5_page_indices.add(idx)
            for idx in sorted(v5_page_indices):
                ref5 = refs5[idx]
                env5 = self._cow.read_page(
                    ref5.page_path, expected_digest=ref5.content_digest, max_bytes=OBSERVATION_PAGE_MAX_BYTES
                )
                decoded5 = _decode_view_page_items("5", env5.entries)
                cached_v5_pages[idx] = decoded5
                for _, f_dict in decoded5:
                    ftid = str(f_dict["task_id"])
                    if ftid in incoming_ids:
                        _, fl = decode_floor_entry(f_dict)
                        touched_floors[ftid] = fl

        # Apply monotonic deltas against View "0" primary pages.
        row_transitions: dict[str, tuple[dict[str, Any] | None, dict[str, Any] | None]] = {}
        floor_ops: dict[str, _cov.DeletionFloor | None] = {}
        v0_ops: dict[tuple[str, ...], dict[str, Any] | None] = {}
        cached_v0_pages: dict[int, list[tuple[tuple[str, ...], dict[str, Any]]]] = {}
        refs0 = refs_by_view["0"]

        if not refs0:
            new_map, next_floors, _ = _cov.apply_monotonic_map_deltas(
                {}, touched_floors, deltas, clear_all_floors=False
            )
            for tid, new_row in new_map.items():
                row_transitions[tid] = (None, new_row)
                v0_ops[primary_key(tid)] = new_row
            for tid in touched_floors.keys() | next_floors.keys():
                if touched_floors.get(tid) != next_floors.get(tid):
                    floor_ops[tid] = next_floors.get(tid)
        else:
            grouped: dict[int, list[_cov.MonotonicDelta]] = {}
            for delta in deltas:
                pk = primary_key(delta.entity_id)
                idx = bisect_left(refs0, pk, key=lambda ref: ref.max_key)
                if idx >= len(refs0):
                    idx = len(refs0) - 1
                grouped.setdefault(idx, []).append(delta)

            for idx, page_deltas in sorted(grouped.items()):
                ref0 = refs0[idx]
                env0 = self._cow.read_page(
                    ref0.page_path, expected_digest=ref0.content_digest, max_bytes=OBSERVATION_PAGE_MAX_BYTES
                )
                decoded0 = _decode_view_page_items("0", env0.entries)
                cached_v0_pages[idx] = decoded0
                old_map = {str(d["task_id"]): d for _, d in decoded0}
                page_ids = {d.entity_id for d in page_deltas}
                local_floors = {tid: touched_floors[tid] for tid in page_ids if tid in touched_floors}
                new_map, next_local_floors, changed = _cov.apply_monotonic_map_deltas(
                    old_map, local_floors, page_deltas, clear_all_floors=False
                )
                if changed:
                    for tid in old_map.keys() | new_map.keys():
                        old_row = old_map.get(tid)
                        new_row = new_map.get(tid)
                        if old_row != new_row:
                            row_transitions[tid] = (old_row, new_row)
                            v0_ops[primary_key(tid)] = new_row
                    for tid in local_floors.keys() | next_local_floors.keys():
                        if local_floors.get(tid) != next_local_floors.get(tid):
                            floor_ops[tid] = next_local_floors.get(tid)

        # Compute View "5" floor change state.
        old_v5_count = view_counts["5"]
        if clear_all_floors:
            floor_changed = old_v5_count > 0
        else:
            floor_changed = bool(floor_ops)

        if not row_transitions and not floor_changed:
            return _cov.LeafApplyResult(None, None, False)

        # Update manifest counts from row_transitions.
        for old_row, new_row in row_transitions.values():
            if old_row is not None:
                paused = _adjust_counts(counts, paused, old_row, -1)
                total -= 1
            if new_row is not None:
                paused = _adjust_counts(counts, paused, new_row, 1)
                total += 1

        v1_ops, v2_ops, v3_ops, v4_ops = _derive_secondary_ops(row_transitions)

        r0, c0 = _apply_view_ops(self._cow, "0", inc, next_rev, refs_by_view["0"], v0_ops, cached_pages=cached_v0_pages)
        r1, c1 = _apply_view_ops(self._cow, "1", inc, next_rev, refs_by_view["1"], v1_ops)
        r2, c2 = _apply_view_ops(self._cow, "2", inc, next_rev, refs_by_view["2"], v2_ops)
        r3, c3 = _apply_view_ops(self._cow, "3", inc, next_rev, refs_by_view["3"], v3_ops)
        r4, c4 = _apply_view_ops(self._cow, "4", inc, next_rev, refs_by_view["4"], v4_ops)

        if clear_all_floors:
            r5, c5 = [], 0
        else:
            v5_ops: dict[tuple[str, ...], dict[str, Any] | None] = {
                floor_key(tid): (None if fl is None else encode_floor_entry(tid, fl)) for tid, fl in floor_ops.items()
            }
            r5, c5 = _apply_view_ops(
                self._cow, "5", inc, next_rev, refs_by_view["5"], v5_ops, cached_pages=cached_v5_pages
            )

        next_refs = [*r0, *r1, *r2, *r3, *r4, *r5]
        _verify_non_overlapping(next_refs)
        next_view_counts = {"0": c0, "1": c1, "2": c2, "3": c3, "4": c4, "5": c5}
        rel, digest = _write_observation_manifest(
            self._cow,
            inc,
            next_rev,
            next_refs,
            entry_count=total,
            phase_counts=counts,
            paused_queued_count=paused,
            view_counts=next_view_counts,
        )
        return _cov.LeafApplyResult(rel, digest, True)


class ObservationIndex:
    """16-shard task observation index backed by ``MonotonicProjectionPublisher``."""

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
        self._verifier = verifier
        self._publisher = publisher

    @property
    def layout(self) -> project.ProjectLayout:
        return self._layout

    def _pid(self) -> kernel.ProjectId:
        if self._project_id is None:
            self._project_id = self._reader.read_project_identity().project_id
        return self._project_id

    def _get_verifier(self) -> _cov.CoverageVerifier:
        if self._verifier is None:
            pid = self._pid()
            self._verifier = _cov.CoverageVerifier(
                self._layout, project_id=pid, reader=self._reader, storage=self._storage, locks=self._locks.hierarchy
            )
        return self._verifier

    def _get_publisher(self) -> _cov.MonotonicProjectionPublisher[_cov.MonotonicDelta]:
        if self._publisher is None:
            if self._project_store is None:
                raise kernel.ValidationError("project_store_required", "Writes require project_store or publisher.")
            pid = self._pid()
            self._publisher = _cov.MonotonicProjectionPublisher(
                self._project_store, project_id=pid, storage=self._storage, locks=self._locks
            )
        return self._publisher

    def _capture(
        self, shard_hex: str
    ) -> tuple[kernel.ScopeKey, _cov.CoverageStatus, _cov.CoverageVector | None, tuple[kernel.ScopeKey, ...]]:
        scope = kernel.ScopeKey(f"obs:{_req_shard(shard_hex)}")
        status, vector, dirty = self._get_verifier().capture_vector("observation", (scope,), include_catalog=False)
        return scope, status, vector, dirty

    def cow_store_for_shard(self, shard_hex: str) -> _cov.CowPageStore:
        hx = _req_shard(shard_hex)
        scope = kernel.ScopeKey(f"obs:{hx}")
        return _cov.CowPageStore(
            self._layout.observation_shards_dir / hx,
            project_id=self._pid(),
            domain="observation",
            scope_key=scope,
            storage=self._storage,
        )

    def apply_task_deltas(
        self,
        shard_scope_key: kernel.ScopeKey,
        tx_id: kernel.TxId,
        deltas: Sequence[_cov.MonotonicDelta],
        *,
        actor: kernel.VerifiedActor,
        expected_incarnation: str | kernel.Incarnation | None = None,
        expected_fence_rev: int | kernel.Revision | None = None,
        updated_at: datetime | str | None = None,
    ) -> _cov.PublishOutcome:
        """Publish monotonic task deltas for one observation shard."""
        if type(shard_scope_key) is not kernel.ScopeKey or not shard_scope_key.value.startswith("obs:"):
            raise kernel.ValidationError("invalid_observation_scope", f"Expected obs:<shard>: {shard_scope_key!r}.")
        hx = _req_shard(shard_scope_key.value.removeprefix("obs:"))
        checked = tuple(deltas)
        for d in checked:
            if type(d) is not _cov.MonotonicDelta or len(d.monotonic_key) != 2:
                raise kernel.ValidationError("invalid_observation_delta", "Expected 2-tuple key MonotonicDelta.")
            if d.op == "upsert":
                row = ObservationRow.from_dict(d.payload)
                if row.task_id != d.entity_id or observation_shard_scope_key(row.task_id) != shard_scope_key:
                    raise kernel.ValidationError("delta_target_mismatch", "Delta row does not match entity/shard.")
        if expected_incarnation is not None:
            fence = None
            inc = (
                expected_incarnation.value if type(expected_incarnation) is kernel.Incarnation else expected_incarnation
            )
        else:
            fence = self._reader.read_scope_fence(shard_scope_key, ensure_durable=False)
            inc = fence.scope_incarnation.value if fence is not None else f"obs-{hx}-{tx_id.value[:20]}"
        applier = _ObservationLeafApplier(
            self.cow_store_for_shard(hx), inc, 1 if fence is None else fence.rev.value + 1
        )
        return self._get_publisher().publish_deltas(
            shard_scope_key,
            tx_id,
            checked,
            applier=applier,
            actor=actor,
            expected_incarnation=expected_incarnation,
            expected_fence_rev=expected_fence_rev,
            updated_at=updated_at,
        )

    def read_shard_manifest(
        self, shard_hex: str, *, view_root: str | None = None, expected_digest: kernel.Digest | None = None
    ) -> dict[str, Any] | None:
        hx = _req_shard(shard_hex)
        if view_root is None:
            _scope, status, vector, _dirty = self._capture(hx)
            if status == _cov.CoverageStatus.UNVERIFIED or vector is None or vector.entries[0].view_root is None:
                return None
            view_root = vector.entries[0].view_root
            expected_digest = expected_digest or vector.entries[0].view_root_digest
        return self.cow_store_for_shard(hx).read_manifest(view_root, expected_digest=expected_digest)

    def iter_manifest_page_refs(self, shard_hex: str, manifest: Mapping[str, Any]) -> tuple[_cov.CowPageRef, ...]:
        return self.cow_store_for_shard(_req_shard(shard_hex)).iter_manifest_page_refs(manifest)

    def read_shard_page(self, shard_hex: str, page_ref: _cov.CowPageRef) -> tuple[ObservationRow, ...]:
        env = self.cow_store_for_shard(_req_shard(shard_hex)).read_page(
            page_ref.page_path, expected_digest=page_ref.content_digest, max_bytes=OBSERVATION_PAGE_MAX_BYTES
        )
        return tuple(ObservationRow.from_dict(entry) for entry in env.entries)

    def read_shard_rows(
        self, shard_hex: str, *, view_root: str | None = None, view_root_digest: kernel.Digest | None = None
    ) -> tuple[ObservationRow, ...]:
        """Read View ``'0'`` (primary) ``ObservationRow`` entries only."""
        hx = _req_shard(shard_hex)
        manifest = self.read_shard_manifest(hx, view_root=view_root, expected_digest=view_root_digest)
        if manifest is None:
            return ()
        validate_observation_manifest_meta(manifest)
        cow = self.cow_store_for_shard(hx)
        rows: list[ObservationRow] = []
        for ref in cow.iter_page_refs_in_range(manifest, min_key=("0",), max_key=("0", "\U0010ffff")):
            env = cow.read_page(ref.page_path, expected_digest=ref.content_digest, max_bytes=OBSERVATION_PAGE_MAX_BYTES)
            rows.extend(ObservationRow.from_dict(entry) for entry in env.entries)
        return tuple(rows)

    def read_shard_deletion_floors(
        self, shard_hex: str, *, view_root: str | None = None, view_root_digest: kernel.Digest | None = None
    ) -> dict[str, _cov.DeletionFloor]:
        """Read View ``'5'`` (``deletion_floors``) entries for diagnostics and tests."""
        hx = _req_shard(shard_hex)
        manifest = self.read_shard_manifest(hx, view_root=view_root, expected_digest=view_root_digest)
        if manifest is None:
            return {}
        validate_observation_manifest_meta(manifest)
        cow = self.cow_store_for_shard(hx)
        floors: dict[str, _cov.DeletionFloor] = {}
        for ref in cow.iter_page_refs_in_range(manifest, min_key=("5",), max_key=("5", "\U0010ffff")):
            env = cow.read_page(ref.page_path, expected_digest=ref.content_digest, max_bytes=OBSERVATION_PAGE_MAX_BYTES)
            for entry in env.entries:
                tid, floor = decode_floor_entry(entry)
                floors[tid] = floor
        return floors

    def read_shard_summary(self, shard_hex: str) -> ObservationShardSummary | None:
        scope, status, vector, _dirty = self._capture(shard_hex)
        if status == _cov.CoverageStatus.UNVERIFIED or vector is None:
            return None
        entry = vector.entries[0]
        if entry.view_root is None:
            return ObservationShardSummary(scope, entry.incarnation, None, None, {}, 0, 0)
        m = self.cow_store_for_shard(shard_hex).read_manifest(entry.view_root, expected_digest=entry.view_root_digest)
        entry_count, phase_counts, paused, _view_counts = validate_observation_manifest_meta(m)
        return ObservationShardSummary(
            scope,
            str(m["incarnation"]),
            entry.view_root,
            entry.view_root_digest,
            phase_counts,
            paused,
            entry_count,
        )

    def _scan_shard_tasks(self, shard_hex: str) -> tuple[kernel.TaskId, ...]:
        if not self._layout.tasks_dir.exists():
            return ()
        matched: list[kernel.TaskId] = []
        with _storage.DirectoryScanner(self._layout.tasks_dir, suffix="", select_dirs=True) as scanner:
            while not (page := scanner.take(256)).is_complete or page.paths:
                for path in page.paths:
                    try:
                        tid = kernel.TaskId(path.name)
                    except kernel.ValidationError:
                        continue
                    if observation_shard_hex(tid) == shard_hex:
                        matched.append(tid)
                if page.is_complete:
                    break
        return tuple(sorted(matched))

    def _read_existing_floors_for_rebuild(
        self, hx: str, fence: project.ScopeFenceSnapshot
    ) -> dict[str, _cov.DeletionFloor]:
        """Read and strictly validate existing deletion floors from View '5'.

        Fails closed on any read/I/O, unsupported version, or corruption error when a prior
        ``view_root`` exists so rebuild never silently drops active deletion floors.
        """
        if fence.view_root is None:
            return {}
        cow = self.cow_store_for_shard(hx)
        old_manifest = cow.read_manifest(fence.view_root, expected_digest=fence.view_root_digest)
        _entry_count, _phase_counts, _paused, view_counts = validate_observation_manifest_meta(old_manifest)
        floors: dict[str, _cov.DeletionFloor] = {}
        for ref in cow.iter_page_refs_in_range(old_manifest, min_key=("5",), max_key=("5", "\U0010ffff")):
            env = cow.read_page(ref.page_path, expected_digest=ref.content_digest, max_bytes=OBSERVATION_PAGE_MAX_BYTES)
            for entry in env.entries:
                tid, floor = decode_floor_entry(entry)
                floors[tid] = floor
        if len(floors) != view_counts["5"]:
            raise _corrupt(
                "observation_view_count_mismatch",
                f"Existing View '5' floor count {len(floors)} != manifest {view_counts['5']}.",
            )
        return floors

    def _rebuild_shard_from_fence(
        self,
        hx: str,
        scope: kernel.ScopeKey,
        fence: project.ScopeFenceSnapshot | None,
        *,
        actor: kernel.VerifiedActor,
        new_incarnation: kernel.Incarnation | str | None = None,
        updated_at: datetime | str | None = None,
    ) -> _cov.RebuildResult:
        publisher = self._get_publisher()
        rebuilt: dict[str, dict[str, Any]] = {}
        rebuilt_revs: dict[str, int] = {}
        tombstoned: set[str] = set()
        tombstone_floors: dict[str, _cov.DeletionFloor] = {}

        for tid in self._scan_shard_tasks(hx):
            tomb = self._reader.read_task_tombstone(tid, ensure_durable=True)
            if tomb is not None:
                tombstoned.add(tid.value)
                tombstone_floors[tid.value] = _cov.DeletionFloor(rev=(tomb.final_task_rev.value,), tombstone_bit=1)
            elif (agg := self._reader.read_task(tid, ensure_durable=True)) is not None:
                row = ObservationRow.from_task_aggregate(agg)
                rebuilt[tid.value] = row.to_dict()
                rebuilt_revs[tid.value] = row.source_task_rev

        rebuilt_floors: dict[str, _cov.DeletionFloor] = {}
        if fence is None:
            exp_rev = kernel.ExpectedRevision(kernel.Revision(0))
            clear_ids: tuple[kernel.TxId, ...] = ()
            covered_rev = 1
            m_rev = 1
        else:
            exp_rev = kernel.ExpectedRevision(fence.rev)
            pending = publisher.read_all_pending_intents(fence, ensure_durable=True)
            # Tombstone-aware pending task check even after tasks/<tid>/ directory removal.
            for intent in pending:
                if intent.entity_kind != "task":
                    continue
                try:
                    intent_tid = kernel.TaskId(intent.subject_id)
                except kernel.ValidationError:
                    continue
                if observation_shard_hex(intent_tid) != hx:
                    continue
                if intent.subject_id not in rebuilt_revs and intent.subject_id not in tombstoned:
                    tomb = self._reader.read_task_tombstone(intent_tid, ensure_durable=True)
                    if tomb is not None:
                        tombstoned.add(intent.subject_id)
                        tombstone_floors[intent.subject_id] = _cov.DeletionFloor(
                            rev=(tomb.final_task_rev.value,), tombstone_bit=1
                        )

            clear_ids = tuple(
                i.tx_id
                for i in pending
                if i.entity_kind == "task"
                and observation_shard_hex(i.subject_id) == hx
                and (i.subject_id in tombstoned or i.min_source_rev <= rebuilt_revs.get(i.subject_id, -1))
            )
            clear_id_set = {tx.value for tx in clear_ids}
            remaining_pending = tuple(i for i in pending if i.tx_id.value not in clear_id_set)

            if not remaining_pending:
                # Case 1: all pending intents cleared; View "5" is empty.
                covered_rev = fence.rev.value + 1
                rebuilt_floors = {}
            else:
                covered_rev = fence.covered_rev
                remaining_task_ids = {
                    i.subject_id
                    for i in remaining_pending
                    if i.entity_kind == "task" and observation_shard_hex(i.subject_id) == hx
                }
                has_non_task_pending = any(i.entity_kind != "task" for i in remaining_pending)
                if not has_non_task_pending and not remaining_task_ids:
                    existing_floors: dict[str, _cov.DeletionFloor] = {}
                    candidate_ids: set[str] = set()
                else:
                    existing_floors = self._read_existing_floors_for_rebuild(hx, fence)
                    if not has_non_task_pending:
                        # Case 2: task-only remaining pending intents -> prune strictly to remaining_task_ids.
                        candidate_ids = remaining_task_ids
                    else:
                        # Case 3: non-task pending intent (e.g. gather) -> carry all View '5' + tombstone floors.
                        candidate_ids = set(existing_floors) | set(tombstone_floors)
                for tid_str in sorted(candidate_ids):
                    floor = _max_floor(tombstone_floors.get(tid_str), existing_floors.get(tid_str))
                    if floor is None:
                        continue
                    live_rev = rebuilt_revs.get(tid_str)
                    if live_rev is not None and (live_rev, 0) >= floor.sort_key:
                        continue
                    rebuilt_floors[tid_str] = floor

            tail = (fence.view_root or "").rsplit("/m", 1)[-1].split(".", 1)[0]
            m_rev = max(
                fence.rev.value + 1,
                (int(tail) if fence.view_root and "/m" in fence.view_root and tail.isdigit() else 0) + 1,
            )

        prev_inc = None if fence is None else fence.scope_incarnation.value
        prev_rev = 0 if fence is None else fence.rev.value
        digest = _storage.canonical_json_digest(
            {
                "scope": scope.value,
                "prev_incarnation": prev_inc,
                "prev_rev": prev_rev,
                "entries": rebuilt,
                "floors": {k: v.to_dict() for k, v in sorted(rebuilt_floors.items())},
            }
        )
        inc = (
            kernel.Incarnation(f"obs-{hx}-{digest[:24]}")
            if new_incarnation is None
            else (
                new_incarnation if type(new_incarnation) is kernel.Incarnation else kernel.Incarnation(new_incarnation)
            )
        )
        return publisher.commit_rebuild(
            scope,
            inc,
            expected_rev=exp_rev,
            covered_rev=covered_rev,
            clear_tx_ids=clear_ids,
            domain_meta=None,
            actor=actor,
            updated_at=updated_at,
            rebuild_writer=lambda cow, target_inc: _write_full_observation_views(
                cow, target_inc.value, m_rev, rebuilt, rebuilt_floors
            ),
        )

    def rebuild_shard(
        self,
        shard_hex: str,
        *,
        actor: kernel.VerifiedActor,
        new_incarnation: kernel.Incarnation | str | None = None,
        updated_at: datetime | str | None = None,
    ) -> _cov.RebuildResult:
        """Deterministically rebuild one observation shard from authoritative live tasks."""
        hx, scope = _req_shard(shard_hex), kernel.ScopeKey(f"obs:{shard_hex}")
        fence = self._reader.read_scope_fence(scope, ensure_durable=True)
        return self._rebuild_shard_from_fence(
            hx, scope, fence, actor=actor, new_incarnation=new_incarnation, updated_at=updated_at
        )

    def bootstrap_shard_if_missing(
        self,
        shard_hex: str,
        *,
        actor: kernel.VerifiedActor,
        updated_at: datetime | str | None = None,
    ) -> _cov.RebuildResult | None:
        """CAS-safely initialize one observation shard only when its view root is missing."""
        hx, scope = _req_shard(shard_hex), kernel.ScopeKey(f"obs:{shard_hex}")
        fence = self._reader.read_scope_fence(scope, ensure_durable=True)
        if fence is not None and fence.view_root is not None:
            return None
        try:
            return self._rebuild_shard_from_fence(hx, scope, fence, actor=actor, updated_at=updated_at)
        except kernel.ConflictError:
            rechecked = self._reader.read_scope_fence(scope, ensure_durable=True)
            if rechecked is not None and rechecked.view_root is not None:
                return None
            raise

    def _verify_shard_semantics(self, hx: str, view_root: str, view_root_digest: kernel.Digest | None) -> int:
        """Full semantic cross-view verification of Views '0'..'5' and manifest counters."""
        cow = self.cow_store_for_shard(hx)
        manifest = cow.read_manifest(view_root, expected_digest=view_root_digest)
        expected_entry_count, expected_phase_counts, expected_paused, expected_view_counts = (
            validate_observation_manifest_meta(manifest)
        )
        all_refs = cow.iter_manifest_page_refs(manifest)
        refs_by_view = _partition_refs_by_view(all_refs)

        def _read_and_check_view(view_tag: str) -> dict[tuple[str, ...], dict[str, Any]]:
            collected: dict[tuple[str, ...], dict[str, Any]] = {}
            prev_global_key: tuple[str, ...] | None = None
            for ref in refs_by_view[view_tag]:
                env = cow.read_page(
                    ref.page_path, expected_digest=ref.content_digest, max_bytes=OBSERVATION_PAGE_MAX_BYTES
                )
                decoded = _decode_view_page_items(view_tag, env.entries)
                if len(decoded) != ref.entry_count or not decoded:
                    raise _corrupt("corrupt_observation_page", f"View {view_tag!r} page entry_count mismatch.")
                if decoded[0][0] != ref.min_key or decoded[-1][0] != ref.max_key:
                    raise _corrupt("corrupt_observation_page", f"View {view_tag!r} page min/max key mismatch.")
                for key, entry in decoded:
                    if prev_global_key is not None and key <= prev_global_key:
                        raise _corrupt("corrupt_observation_page", f"View {view_tag!r} non-monotonic key {key!r}.")
                    prev_global_key = key
                    collected[key] = entry
            if len(collected) != expected_view_counts[view_tag]:
                raise _corrupt(
                    "observation_view_count_mismatch",
                    f"View {view_tag!r} count {len(collected)} != manifest {expected_view_counts[view_tag]}.",
                )
            return collected

        # 1. Read View "0" primary rows and verify manifest summary counters.
        actual_v0 = _read_and_check_view("0")
        primary_by_tid = {str(entry["task_id"]): entry for entry in actual_v0.values()}
        if len(primary_by_tid) != expected_entry_count:
            raise _corrupt(
                "observation_entry_count_mismatch",
                f"entry_count {expected_entry_count} != {len(primary_by_tid)}.",
            )
        recomputed_phases, recomputed_paused = _compute_counts(primary_by_tid)
        if recomputed_phases != expected_phase_counts or recomputed_paused != expected_paused:
            raise _corrupt("observation_counts_mismatch", "Manifest phase_counts/paused_queued_count mismatch.")

        # 2. Recompute exact expected key->payload maps for Views "1".."4" and assert exact equality.
        expected_views = _build_all_view_items(primary_by_tid, {})
        for view_tag in ("1", "2", "3", "4"):
            actual_map = _read_and_check_view(view_tag)
            expected_map = dict(expected_views[view_tag])
            if actual_map != expected_map:
                raise _corrupt(
                    "observation_secondary_view_mismatch",
                    f"Secondary view {view_tag!r} diverges from primary View '0'.",
                )

        # 3. Verify View "5" deletion_floors integrity, ordering, and count.
        _read_and_check_view("5")
        return expected_entry_count

    def check_health_readonly(self, shard_hex: str | None = None) -> tuple[ObservationShardHealth, ...]:
        """Zero-write semantic health check for one or all observation shards (``read_only_guard()`` safe)."""
        targets = (_req_shard(shard_hex),) if shard_hex is not None else tuple(sorted(_VALID_SHARDS))
        verifier = self._get_verifier()
        results: list[ObservationShardHealth] = []
        for hx in targets:
            scope, status, vector, dirty = self._capture(hx)
            if status == _cov.CoverageStatus.UNVERIFIED or vector is None:
                reason = _cov.ProjectionReasonCode.INDEX_UNAVAILABLE.to_ref()
                env = _cov.CoverageEnvelope(
                    _cov.CoverageState.UNVERIFIED, kernel.ProofVerdict.UNVERIFIED, reason, dirty
                )
                results.append(ObservationShardHealth(scope, False, 0, env))
                continue
            entry = vector.entries[0]
            try:
                count = (
                    0
                    if entry.view_root is None
                    else self._verify_shard_semantics(hx, entry.view_root, entry.view_root_digest)
                )
            except _PASSTHROUGH:
                raise
            except _READ_ERRORS as exc:
                results.append(ObservationShardHealth(scope, False, 0, _error_env(exc, scope)))
                continue
            check = verifier.finalize_proof(vector)
            results.append(
                ObservationShardHealth(scope, check.verdict is kernel.ProofVerdict.VERIFIED, count, check.envelope)
            )
        return tuple(results)


__all__ = (
    "OBSERVATION_LAYOUT_VERSION",
    "OBSERVATION_PAGE_MAX_BYTES",
    "OBSERVATION_PAGE_MAX_ENTRIES",
    "ObservationIndex",
    "ObservationRow",
    "ObservationShardHealth",
    "ObservationShardSummary",
    "observation_shard_hex",
    "observation_shard_scope_key",
)
