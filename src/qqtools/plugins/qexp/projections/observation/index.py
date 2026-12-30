"""16-shard task observation index backed by compact 6-view CoW pages."""

from __future__ import annotations

import os
from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal

from ... import kernel, project
from ... import storage as _storage
from ...project.layout import OBSERVATION_SHARD_COUNT
from ...project.scope_fence import ScopeEvidence
from .. import coverage as _cov
from ..coverage import cow_pages as _cow_pages
from .layout import (
    OBSERVATION_LAYOUT_VERSION,
    OBSERVATION_PAGE_MAX_BYTES,
    OBSERVATION_PAGE_MAX_ENTRIES,
    OBSERVATION_VIEW_MAX_ENTRIES,
    OBSERVATION_VIEW_TAGS,
    TERMINAL_PHASES,
    VALID_PHASES,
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

MIN_REBUILD_STEP_OPS: Final[int] = 16
_GETDENTS_BUF_BYTES: Final[int] = 16_384
_OBS_SPILL_MAX_BYTES: Final[int] = 24 * 1024
_SPILL_SCAN_BATCH_ITEMS: Final[int] = 16
_SPILL_MAX_ENTRIES_INSPECTED: Final[int] = 64
_VALID_SHARDS: Final = frozenset(f"{i:02x}" for i in range(OBSERVATION_SHARD_COUNT))
_VALID_REBUILD_PHASES: Final = frozenset(
    ("scan_tasks", "scan_tombstones", "plan_floors", "merge_views", "emit_views", "finalize", "publish")
)
_REBUILD_CURSOR_KEYS: Final = frozenset(
    (
        "shard_hex",
        "phase",
        "view_index",
        "emit_page_idx",
        "tasks_dir_stamp",
        "tasks_dir_cookie",
        "tomb_dir_stamp",
        "tomb_dir_cookie",
        "run_heads",
        "run_tails",
        "merge_active",
        "merge_left_page",
        "merge_left_idx",
        "merge_right_page",
        "merge_right_idx",
        "merge_out_page",
        "obs_pages_written",
        "plan_obs_page_idx",
        "candidate_state",
        "source_evidence",
        "covered_rev",
        "entry_count",
        "phase_counts",
        "paused_queued_count",
        "view_counts",
        "expected_view_counts",
        "clear_tx_count",
        "clear_tx_pages",
        "spill_view_idx",
        "spill_scan_limit",
    )
)
_VIEW_TAG_SET: Final = frozenset(OBSERVATION_VIEW_TAGS)
_ZERO_VIEW_MAP: Final = MappingProxyType({tag: 0 for tag in OBSERVATION_VIEW_TAGS})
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
    *,
    max_bytes: int = OBSERVATION_PAGE_MAX_BYTES,
) -> list[list[tuple[tuple[str, ...], dict[str, Any]]]]:
    max_entries = OBSERVATION_VIEW_MAX_ENTRIES[view_tag]
    chunks: list[list[tuple[tuple[str, ...], dict[str, Any]]]] = []
    for item in sorted_items:
        if chunks:
            cand = [*chunks[-1], item]
            if len(cand) <= max_entries and _chunk_encoded_size(cand) <= max_bytes:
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


def _measure_file_bytes(path: Path) -> int:
    try:
        return max(1, os.stat(path, follow_symlinks=False).st_size)
    except OSError:
        return 1


def _stamp_to_dict(stamp: _storage.DirectoryStamp | None) -> dict[str, int] | None:
    if stamp is None:
        return None
    return {"dev": stamp.dev, "ino": stamp.ino, "ctime_ns": stamp.ctime_ns}


def _stamp_from_dict(raw: object) -> _storage.DirectoryStamp | None:
    if raw is None:
        return None
    p = _storage.require_mapping_exact_keys(raw, frozenset(("dev", "ino", "ctime_ns")), record_type="dir_stamp")
    return _storage.DirectoryStamp(
        dev=kernel.require_strict_int(p["dev"], "dev"),
        ino=kernel.require_strict_int(p["ino"], "ino"),
        ctime_ns=kernel.require_strict_int(p["ctime_ns"], "ctime_ns"),
    )


def _spill_run_meta_rel(gen: str, tag: str, run_id: int) -> str:
    return f"candidates/{gen}/spill/v{tag}_r{run_id:06d}.meta.json"


def _spill_run_page_rel(gen: str, tag: str, run_id: int, page_idx: int) -> str:
    return f"candidates/{gen}/spill/v{tag}_r{run_id:06d}_p{page_idx:04d}.json"


def _obs_page_rel(gen: str, page_idx: int) -> str:
    return f"candidates/{gen}/pending/obs_p{page_idx:06d}.json"


def _clear_tx_ids_rel(gen: str, page_idx: int) -> str:
    return f"candidates/{gen}/pending/clear_tx_p{page_idx:06d}.json"


def _obs_state_rel(gen: str, page_idx: int) -> str:
    return f"candidates/{gen}/pending/obs_state_{page_idx:06d}.json"


def _clear_decision_rel(gen: str) -> str:
    return f"candidates/{gen}/pending/clear_decision.json"


def _pre_gather_revs_rel(gen: str) -> str:
    return f"candidates/{gen}/pending/pre_gather_revs.json"


def _budget_exhausted_result(
    scope: kernel.ScopeKey,
    cursor: ObservationRebuildCursor,
    budget: kernel.WorkBudget,
) -> ObservationRebuildStepResult:
    return ObservationRebuildStepResult(
        status="incomplete",
        scope_key=scope,
        cursor=cursor,
        exhausted_reason=budget.snapshot().exhaustion_reason,
    )


def _is_budget_err(exc: _cov.ProjectionUnavailableError) -> bool:
    return exc.reason is not None and exc.reason.code == _cov.ProjectionReasonCode.BUDGET_EXHAUSTED.value


def _write_spill_json(
    cow: _cov.CowPageStore,
    rel: str,
    payload: Mapping[str, Any],
    *,
    max_bytes: int = _OBS_SPILL_MAX_BYTES,
    budget: kernel.WorkBudget | None = None,
) -> int:
    encoded = _storage.canonical_json_bytes(payload, record_type="obs_spill")
    if len(encoded) > max_bytes:
        raise _storage.RecordSizeError("obs_spill", len(encoded), max_bytes)
    cow._write(rel, encoded, budget=budget)
    return len(encoded)


def _read_spill_json(
    cow: _cov.CowPageStore,
    rel: str,
    *,
    max_bytes: int = OBSERVATION_PAGE_MAX_BYTES,
    budget: kernel.WorkBudget | None = None,
) -> dict[str, Any]:
    eff_max = min(max_bytes, max(4096, _cow_pages._bounded_file_bytes(cow._base_dir / rel, cap=max_bytes)))
    data, _ = cow._read_json_measured(rel, eff_max, "obs_spill", None, budget=budget)
    return data


def _write_sorted_spill_run(
    cow: _cov.CowPageStore,
    gen: str,
    tag: str,
    run_id: int,
    sorted_items: Sequence[tuple[tuple[str, ...], dict[str, Any]]],
    *,
    budget: kernel.WorkBudget,
) -> int:
    """Write ``sorted_items`` as bounded immutable spill pages (<= _OBS_SPILL_MAX_BYTES)."""
    chunks = _split_view_chunks(tag, sorted_items, max_bytes=_OBS_SPILL_MAX_BYTES)
    payloads = [
        {
            "entries": [entry for _, entry in chunk],
            "min_key": list(chunk[0][0]),
            "max_key": list(chunk[-1][0]),
        }
        for chunk in chunks
    ]
    meta = {"page_count": len(chunks), "entry_count": len(sorted_items)}
    est_spill_bytes = sum(len(_storage.canonical_json_bytes(p)) for p in payloads) + len(
        _storage.canonical_json_bytes(meta)
    )
    if not budget.can_admit(max_operations=len(payloads) + 1, max_bytes=est_spill_bytes):
        raise _cov.ProjectionUnavailableError(
            "budget_exhausted",
            f"Budget exhausted before writing observation spill run {tag}/r{run_id}.",
            reason=_cov.ProjectionReasonCode.BUDGET_EXHAUSTED.to_ref(),
        )
    for page_idx, payload in enumerate(payloads):
        _write_spill_json(cow, _spill_run_page_rel(gen, tag, run_id, page_idx), payload, budget=budget)
    _write_spill_json(cow, _spill_run_meta_rel(gen, tag, run_id), meta, budget=budget)
    return len(chunks)


def _read_spill_page_items(
    cow: _cov.CowPageStore,
    gen: str,
    tag: str,
    run_id: int,
    page_idx: int,
    *,
    budget: kernel.WorkBudget,
) -> list[tuple[tuple[str, ...], dict[str, Any]]]:
    data = _read_spill_json(cow, _spill_run_page_rel(gen, tag, run_id, page_idx), budget=budget)
    entries = data.get("entries")
    if not isinstance(entries, list):
        raise _corrupt("corrupt_obs_spill_page", f"Spill page {tag}/r{run_id}/p{page_idx} missing entries list.")
    return _decode_view_page_items(tag, entries)


def _pick_merged_item(
    tag: str,
    left: tuple[tuple[str, ...], dict[str, Any]],
    right: tuple[tuple[str, ...], dict[str, Any]],
) -> tuple[tuple[str, ...], dict[str, Any]]:
    if tag == "5":
        _, fl = decode_floor_entry(left[1])
        _, fr = decode_floor_entry(right[1])
        return left if fl.sort_key >= fr.sort_key else right
    return right


def _validate_view_int_map(raw: object, field_name: str) -> MappingProxyType[str, int]:
    if not isinstance(raw, Mapping) or set(raw) != _VIEW_TAG_SET:
        raise kernel.ValidationError(f"invalid_{field_name}", f"{field_name} must contain exact keys '0'..'5'.")
    return MappingProxyType(
        {tag: kernel.require_strict_int(raw[tag], f"{field_name}[{tag}]", min_value=0) for tag in OBSERVATION_VIEW_TAGS}
    )


ObservationRebuildPhase = Literal[
    "scan_tasks", "scan_tombstones", "plan_floors", "merge_views", "emit_views", "finalize", "publish"
]
ObservationRebuildStatus = Literal["incomplete", "completed", "conflict"]


@dataclass(frozen=True, slots=True)
class ObservationRebuildCursor:
    """Compact O(1) serializable continuation cursor for bounded observation shard rebuilds."""

    shard_hex: str
    phase: ObservationRebuildPhase
    view_index: int
    emit_page_idx: int
    tasks_dir_stamp: _storage.DirectoryStamp | None
    tasks_dir_cookie: int | None
    tomb_dir_stamp: _storage.DirectoryStamp | None
    tomb_dir_cookie: int | None
    run_heads: Mapping[str, int]
    run_tails: Mapping[str, int]
    merge_active: bool
    merge_left_page: int
    merge_left_idx: int
    merge_right_page: int
    merge_right_idx: int
    merge_out_page: int
    obs_pages_written: int
    plan_obs_page_idx: int
    candidate_state: _cow_pages.CowCandidateState
    source_evidence: ScopeEvidence
    covered_rev: int
    entry_count: int
    phase_counts: Mapping[str, int]
    paused_queued_count: int
    view_counts: Mapping[str, int]
    expected_view_counts: Mapping[str, int]
    clear_tx_count: int
    clear_tx_pages: int
    spill_view_idx: int = 0
    spill_scan_limit: int = 0
    plan_v5_pages_written: int = 0
    plan_obs_state_idx: int = -1

    def __post_init__(self) -> None:
        _req_shard(self.shard_hex)
        if type(self.phase) is not str or self.phase not in _VALID_REBUILD_PHASES:
            raise kernel.ValidationError("invalid_rebuild_phase", f"Invalid rebuild phase: {self.phase!r}.")
        kernel.require_strict_int(self.view_index, "view_index", min_value=0, max_value=len(OBSERVATION_VIEW_TAGS))
        kernel.require_strict_int(self.emit_page_idx, "emit_page_idx", min_value=0)
        for name, stamp in (("tasks_dir_stamp", self.tasks_dir_stamp), ("tomb_dir_stamp", self.tomb_dir_stamp)):
            if stamp is not None and type(stamp) is not _storage.DirectoryStamp:
                raise kernel.ValidationError(f"invalid_{name}", f"{name} must be DirectoryStamp or None.")
        for name, cookie in (("tasks_dir_cookie", self.tasks_dir_cookie), ("tomb_dir_cookie", self.tomb_dir_cookie)):
            if cookie is not None:
                kernel.require_strict_int(cookie, name)
        if (self.tasks_dir_stamp is None) != (self.tasks_dir_cookie is None):
            raise kernel.ValidationError(
                "invalid_tasks_dir_cursor", "tasks_dir_stamp and tasks_dir_cookie must both be set or both be None."
            )
        if (self.tomb_dir_stamp is None) != (self.tomb_dir_cookie is None):
            raise kernel.ValidationError(
                "invalid_tomb_dir_cursor", "tomb_dir_stamp and tomb_dir_cookie must both be set or both be None."
            )
        run_heads = _validate_view_int_map(self.run_heads, "run_heads")
        run_tails = _validate_view_int_map(self.run_tails, "run_tails")
        for tag in OBSERVATION_VIEW_TAGS:
            if run_heads[tag] > run_tails[tag]:
                raise kernel.ValidationError(
                    "invalid_run_bounds",
                    f"View {tag!r} run_heads ({run_heads[tag]}) > run_tails ({run_tails[tag]}).",
                )
        object.__setattr__(self, "run_heads", run_heads)
        object.__setattr__(self, "run_tails", run_tails)
        kernel.require_strict_bool(self.merge_active, "merge_active")
        for name in ("merge_left_page", "merge_left_idx", "merge_right_page", "merge_right_idx", "merge_out_page"):
            kernel.require_strict_int(getattr(self, name), name, min_value=0)
        if self.phase != "merge_views" and (
            self.merge_active
            or self.merge_left_page
            or self.merge_left_idx
            or self.merge_right_page
            or self.merge_right_idx
            or self.merge_out_page
        ):
            raise kernel.ValidationError(
                "invalid_merge_offsets", f"Phase {self.phase!r} must have inactive/zero merge offsets."
            )
        kernel.require_strict_int(self.obs_pages_written, "obs_pages_written", min_value=0)
        kernel.require_strict_int(
            self.plan_obs_page_idx, "plan_obs_page_idx", min_value=0, max_value=self.obs_pages_written
        )
        kernel.require_strict_int(self.plan_v5_pages_written, "plan_v5_pages_written", min_value=0)
        kernel.require_strict_int(self.plan_obs_state_idx, "plan_obs_state_idx", min_value=-1)
        if self.phase != "plan_floors" and (self.plan_v5_pages_written != 0 or self.plan_obs_state_idx != -1):
            raise kernel.ValidationError(
                "invalid_plan_v5_progress",
                f"Phase {self.phase!r} must have plan_v5_pages_written == 0 and plan_obs_state_idx == -1.",
            )
        if type(self.candidate_state) is not _cow_pages.CowCandidateState:
            raise kernel.ValidationError("invalid_candidate_state", "Expected CowCandidateState.")
        if type(self.source_evidence) is not ScopeEvidence:
            raise kernel.ValidationError("invalid_scope_evidence", "Expected ScopeEvidence.")
        if self.source_evidence.scope_key.value != f"obs:{self.shard_hex}":
            raise kernel.ValidationError(
                "cursor_scope_mismatch",
                f"Cursor shard {self.shard_hex!r} disagrees with scope {self.source_evidence.scope_key.value!r}.",
            )
        if self.candidate_state.source_scope_rev != self.source_evidence.rev:
            raise kernel.ValidationError(
                "candidate_source_rev_mismatch",
                "Cursor candidate_state.source_scope_rev does not match source_evidence.rev.",
            )
        if self.candidate_state.source_evidence_digest != self.source_evidence.digest():
            raise kernel.ValidationError(
                "candidate_source_evidence_mismatch",
                "Cursor candidate_state.source_evidence_digest does not match source_evidence.digest().",
            )
        kernel.require_strict_int(self.covered_rev, "covered_rev", min_value=0)
        kernel.require_strict_int(self.entry_count, "entry_count", min_value=0)
        kernel.require_strict_int(self.paused_queued_count, "paused_queued_count", min_value=0)
        kernel.require_strict_int(self.clear_tx_count, "clear_tx_count", min_value=0)
        kernel.require_strict_int(self.clear_tx_pages, "clear_tx_pages", min_value=0)
        kernel.require_strict_int(self.spill_view_idx, "spill_view_idx", min_value=0, max_value=6)
        kernel.require_strict_int(self.spill_scan_limit, "spill_scan_limit", min_value=0)
        if self.spill_view_idx > 0 and self.spill_scan_limit == 0:
            raise kernel.ValidationError(
                "invalid_spill_scan_limit", "spill_scan_limit must be > 0 when spill_view_idx > 0."
            )
        if self.phase != "scan_tasks" and (self.spill_view_idx != 0 or self.spill_scan_limit != 0):
            raise kernel.ValidationError(
                "invalid_spill_view_idx", f"Phase {self.phase!r} must have spill_view_idx/spill_scan_limit == 0."
            )
        if self.clear_tx_count == 0 and self.clear_tx_pages != 0:
            raise kernel.ValidationError("invalid_clear_tx_pages", "clear_tx_pages must be 0 when clear_tx_count is 0.")
        if self.clear_tx_count > 0 and self.clear_tx_pages == 0:
            raise kernel.ValidationError("invalid_clear_tx_pages", "clear_tx_count > 0 requires clear_tx_pages > 0.")
        if self.source_evidence.pending_empty and self.clear_tx_count != 0:
            raise kernel.ValidationError("invalid_clear_tx_count", "pending_empty scope cannot have clear_tx_count.")
        if not isinstance(self.phase_counts, Mapping):
            raise kernel.ValidationError("invalid_phase_counts", "phase_counts must be a mapping.")
        frozen_phases: dict[str, int] = {}
        for phase, count in sorted(self.phase_counts.items()):
            if type(phase) is not str or phase not in VALID_PHASES:
                raise kernel.ValidationError("invalid_phase_counts", f"Invalid phase key: {phase!r}.")
            cnt = kernel.require_strict_int(count, "phase_counts", min_value=0)
            if cnt > 0:
                frozen_phases[phase] = cnt
        if sum(frozen_phases.values()) != self.entry_count:
            raise kernel.ValidationError(
                "cursor_phase_counts_mismatch",
                f"sum(phase_counts) ({sum(frozen_phases.values())}) != entry_count ({self.entry_count}).",
            )
        if self.paused_queued_count > frozen_phases.get("queued", 0):
            raise kernel.ValidationError(
                "cursor_paused_count_mismatch",
                f"paused_queued_count ({self.paused_queued_count}) > queued ({frozen_phases.get('queued', 0)}).",
            )
        object.__setattr__(self, "phase_counts", MappingProxyType(frozen_phases))
        view_counts = _validate_view_int_map(self.view_counts, "view_counts")
        expected_view_counts = _validate_view_int_map(self.expected_view_counts, "expected_view_counts")
        object.__setattr__(self, "view_counts", view_counts)
        object.__setattr__(self, "expected_view_counts", expected_view_counts)

        # Strict cross-field phase invariants (P1-2): reject impossible cursor combinations before any I/O.
        if self.phase in ("merge_views", "emit_views") and self.view_index >= len(OBSERVATION_VIEW_TAGS):
            raise kernel.ValidationError("invalid_view_index", f"Phase {self.phase!r} requires view_index < 6.")
        if self.phase == "emit_views":
            for t in OBSERVATION_VIEW_TAGS[: self.view_index]:
                if view_counts[t] != expected_view_counts[t]:
                    raise kernel.ValidationError(
                        "cursor_view_skipped",
                        f"View {t!r} emitted count ({view_counts[t]}) != expected ({expected_view_counts[t]}).",
                    )
        if self.phase in ("finalize", "publish"):
            if self.view_index != len(OBSERVATION_VIEW_TAGS) or self.emit_page_idx != 0:
                raise kernel.ValidationError("incomplete_cursor_staging", f"Phase {self.phase!r} requires EOF staging.")
            if any(run_tails[t] - run_heads[t] > 1 for t in OBSERVATION_VIEW_TAGS):
                raise kernel.ValidationError("unmerged_cursor_runs", f"Phase {self.phase!r} has unmerged runs.")
            for t in OBSERVATION_VIEW_TAGS:
                if view_counts[t] != expected_view_counts[t]:
                    raise kernel.ValidationError(
                        "cursor_view_skipped",
                        f"View {t!r} emitted count ({view_counts[t]}) != expected ({expected_view_counts[t]}).",
                    )
            if view_counts["0"] != self.entry_count:
                raise kernel.ValidationError(
                    "cursor_entry_count_mismatch",
                    f"view_counts['0'] ({view_counts['0']}) != entry_count ({self.entry_count}).",
                )
            if sum(view_counts.values()) != self.candidate_state.entries_written:
                raise kernel.ValidationError(
                    "cursor_entries_written_mismatch",
                    f"sum(view_counts) ({sum(view_counts.values())}) != entries_written "
                    f"({self.candidate_state.entries_written}).",
                )
        if self.phase == "publish" and not self.candidate_state.is_finalized:
            raise kernel.ValidationError("candidate_not_finalized", "Phase 'publish' requires finalized candidate.")
        if self.phase != "publish" and self.candidate_state.is_finalized:
            raise kernel.ValidationError(
                "candidate_already_finalized", f"Phase {self.phase!r} cannot hold finalized candidate."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to canonical O(1) JSON-compatible mapping."""
        data: dict[str, Any] = {
            "shard_hex": self.shard_hex,
            "phase": self.phase,
            "view_index": self.view_index,
            "emit_page_idx": self.emit_page_idx,
            "tasks_dir_stamp": _stamp_to_dict(self.tasks_dir_stamp),
            "tasks_dir_cookie": self.tasks_dir_cookie,
            "tomb_dir_stamp": _stamp_to_dict(self.tomb_dir_stamp),
            "tomb_dir_cookie": self.tomb_dir_cookie,
            "run_heads": dict(self.run_heads),
            "run_tails": dict(self.run_tails),
            "merge_active": self.merge_active,
            "merge_left_page": self.merge_left_page,
            "merge_left_idx": self.merge_left_idx,
            "merge_right_page": self.merge_right_page,
            "merge_right_idx": self.merge_right_idx,
            "merge_out_page": self.merge_out_page,
            "obs_pages_written": self.obs_pages_written,
            "plan_obs_page_idx": self.plan_obs_page_idx,
            "candidate_state": self.candidate_state.to_dict(),
            "source_evidence": self.source_evidence.to_dict(),
            "covered_rev": self.covered_rev,
            "entry_count": self.entry_count,
            "phase_counts": dict(self.phase_counts),
            "paused_queued_count": self.paused_queued_count,
            "view_counts": dict(self.view_counts),
            "expected_view_counts": dict(self.expected_view_counts),
            "clear_tx_count": self.clear_tx_count,
            "clear_tx_pages": self.clear_tx_pages,
            "spill_view_idx": self.spill_view_idx,
            "spill_scan_limit": self.spill_scan_limit,
        }
        if self.plan_v5_pages_written:
            data["plan_v5_pages_written"] = self.plan_v5_pages_written
        if self.plan_obs_state_idx >= 0:
            data["plan_obs_state_idx"] = self.plan_obs_state_idx
        return data

    @classmethod
    def from_dict(cls, raw: object) -> ObservationRebuildCursor:
        """Strictly deserialize an ``ObservationRebuildCursor`` mapping."""
        try:
            p = _storage.require_mapping_exact_keys(
                raw,
                _REBUILD_CURSOR_KEYS,
                optional=frozenset(("plan_v5_pages_written", "plan_obs_state_idx")),
                record_type="observation_rebuild_cursor",
            )
            return cls(
                shard_hex=p["shard_hex"],
                phase=p["phase"],
                view_index=p["view_index"],
                emit_page_idx=p["emit_page_idx"],
                tasks_dir_stamp=_stamp_from_dict(p["tasks_dir_stamp"]),
                tasks_dir_cookie=p["tasks_dir_cookie"],
                tomb_dir_stamp=_stamp_from_dict(p["tomb_dir_stamp"]),
                tomb_dir_cookie=p["tomb_dir_cookie"],
                run_heads=p["run_heads"],
                run_tails=p["run_tails"],
                merge_active=p["merge_active"],
                merge_left_page=p["merge_left_page"],
                merge_left_idx=p["merge_left_idx"],
                merge_right_page=p["merge_right_page"],
                merge_right_idx=p["merge_right_idx"],
                merge_out_page=p["merge_out_page"],
                obs_pages_written=p["obs_pages_written"],
                plan_obs_page_idx=p["plan_obs_page_idx"],
                plan_v5_pages_written=p.get("plan_v5_pages_written", 0),
                plan_obs_state_idx=p.get("plan_obs_state_idx", -1),
                candidate_state=_cow_pages.CowCandidateState.from_dict(p["candidate_state"]),
                source_evidence=ScopeEvidence.from_dict(p["source_evidence"]),
                covered_rev=p["covered_rev"],
                entry_count=p["entry_count"],
                phase_counts=p["phase_counts"],
                paused_queued_count=p["paused_queued_count"],
                view_counts=p["view_counts"],
                expected_view_counts=p["expected_view_counts"],
                clear_tx_count=p["clear_tx_count"],
                clear_tx_pages=p["clear_tx_pages"],
                spill_view_idx=p["spill_view_idx"],
                spill_scan_limit=p["spill_scan_limit"],
            )
        except (_storage.StrictJsonError, kernel.ValidationError, _cov.ProjectionUnavailableError) as exc:
            raise _corrupt("corrupt_observation_rebuild_cursor", str(exc), exc) from exc


@dataclass(frozen=True, slots=True)
class ObservationRebuildStepResult:
    """Outcome of one bounded ``ObservationIndex.rebuild_shard_step`` invocation."""

    status: ObservationRebuildStatus
    scope_key: kernel.ScopeKey
    cursor: ObservationRebuildCursor | None = None
    rebuild_result: _cov.RebuildResult | None = None
    exhausted_reason: kernel.ExhaustionReason | None = None
    candidate_reclaimed: bool = False
    reason: str | None = None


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

    def cow_store_for_shard(self, shard_hex: str, *, project_id: kernel.ProjectId | None = None) -> _cov.CowPageStore:
        hx = _req_shard(shard_hex)
        scope = kernel.ScopeKey(f"obs:{hx}")
        pid = self._pid() if project_id is None else project_id
        return _cov.CowPageStore(
            self._layout.observation_shards_dir / hx,
            project_id=pid,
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

    def _collect_authoritative_shard_state(
        self,
        hx: str,
    ) -> tuple[dict[str, dict[str, Any]], dict[str, int], set[str], dict[str, _cov.DeletionFloor]]:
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
        return rebuilt, rebuilt_revs, tombstoned, tombstone_floors

    def _compute_next_manifest_rev(self, fence: project.ScopeFenceSnapshot | None) -> int:
        if fence is None:
            return 1
        tail = (fence.view_root or "").rsplit("/m", 1)[-1].split(".", 1)[0]
        return max(
            fence.rev.value + 1,
            (int(tail) if fence.view_root and "/m" in fence.view_root and tail.isdigit() else 0) + 1,
        )

    def _compute_preserved_floors(
        self,
        hx: str,
        fence: project.ScopeFenceSnapshot,
        rebuilt_revs: Mapping[str, int],
        tombstone_floors: Mapping[str, _cov.DeletionFloor],
        *,
        candidate_task_ids: set[str] | None,
    ) -> dict[str, _cov.DeletionFloor]:
        """Compute View '5' deletion floors to carry across rebuild without dropping active guards."""
        if candidate_task_ids is not None and not candidate_task_ids:
            return {}
        existing_floors = self._read_existing_floors_for_rebuild(hx, fence)
        ids = candidate_task_ids if candidate_task_ids is not None else (set(existing_floors) | set(tombstone_floors))
        rebuilt_floors: dict[str, _cov.DeletionFloor] = {}
        for tid_str in sorted(ids):
            floor = _max_floor(tombstone_floors.get(tid_str), existing_floors.get(tid_str))
            if floor is None:
                continue
            live_rev = rebuilt_revs.get(tid_str)
            if live_rev is not None and (live_rev, 0) >= floor.sort_key:
                continue
            rebuilt_floors[tid_str] = floor
        return rebuilt_floors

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
        pending = () if fence is None else publisher.read_all_pending_intents(fence, ensure_durable=True)
        pre_gather_revs = self._snapshot_pre_scan_gather_revs(pending)
        rebuilt, rebuilt_revs, tombstoned, tombstone_floors = self._collect_authoritative_shard_state(hx)
        m_rev = self._compute_next_manifest_rev(fence)

        rebuilt_floors: dict[str, _cov.DeletionFloor] = {}
        if fence is None:
            exp_rev = kernel.ExpectedRevision(kernel.Revision(0))
            clear_ids: tuple[kernel.TxId, ...] = ()
            covered_rev = 1
        else:
            exp_rev = kernel.ExpectedRevision(fence.rev)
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
                if (
                    i.entity_kind == "task"
                    and observation_shard_hex(i.subject_id) == hx
                    and (i.subject_id in tombstoned or i.min_source_rev <= rebuilt_revs.get(i.subject_id, -1))
                )
                or (
                    i.entity_kind == "submission"
                    and (
                        sm := self._reader.read_submission_manifest(
                            kernel.OperationId(i.subject_id), ensure_durable=True
                        )
                    )
                    is not None
                    and sm.state in ("COMMITTED", "ABORTED")
                )
                or (
                    i.entity_kind == "gather"
                    and self._gather_intent_clearable(i, pre_scan_rev=pre_gather_revs.get(i.subject_id))
                )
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
                rebuilt_floors = self._compute_preserved_floors(
                    hx,
                    fence,
                    rebuilt_revs,
                    tombstone_floors,
                    candidate_task_ids=None if has_non_task_pending else remaining_task_ids,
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

    def _scope_fence_store(self) -> project.ScopeFenceStore:
        return project.ScopeFenceStore(
            self._layout,
            project_id=self._pid(),
            storage=self._storage,
            locks=self._locks,
        )

    def _reclaim_abandoned_candidate(
        self,
        publisher: _cov.MonotonicProjectionPublisher[_cov.MonotonicDelta],
        scope: kernel.ScopeKey,
        candidate_gen: str,
        *,
        actor: kernel.VerifiedActor,
    ) -> bool:
        try:
            return publisher.reclaim_candidate(scope, candidate_gen, actor=actor)
        except kernel.ConflictError as exc:
            if exc.code == "candidate_in_use":
                return False
            raise

    def _charge_read_task(
        self,
        tid: kernel.TaskId,
        budget: kernel.WorkBudget,
    ) -> tuple[project.TaskAggregate | None, bool]:
        max_task_bytes = 16_384
        res = budget.reserve(max_operations=1, max_bytes=max_task_bytes)
        if res is None:
            return None, False
        try:
            agg = self._reader.read_task(tid, ensure_durable=True)
            actual = (
                1
                if agg is None
                else min(
                    max_task_bytes,
                    len(_storage.canonical_json_bytes(ObservationRow.from_task_aggregate(agg).to_dict())),
                )
            )
            res.commit(actual_operations=1, actual_bytes=actual)
            return agg, True
        finally:
            if res.active:
                res.release()

    def _charge_read_tombstone(
        self,
        tid: kernel.TaskId,
        budget: kernel.WorkBudget,
    ) -> tuple[project.TaskTombstone | None, bool]:
        tomb_path = self._layout.tombstone_file(tid)
        size = _measure_file_bytes(tomb_path)
        res = budget.reserve(max_operations=1, max_bytes=size)
        if res is None:
            return None, False
        try:
            tomb = self._reader.read_task_tombstone(tid, ensure_durable=True)
            res.commit(actual_operations=1, actual_bytes=size)
            return tomb, True
        finally:
            if res.active:
                res.release()

    def _step_scan_tasks(
        self,
        hx: str,
        scope: kernel.ScopeKey,
        current: ObservationRebuildCursor,
        cow: _cov.CowPageStore,
        publisher: _cov.MonotonicProjectionPublisher[_cov.MonotonicDelta],
        *,
        actor: kernel.VerifiedActor,
        budget: kernel.WorkBudget,
    ) -> tuple[ObservationRebuildCursor, ObservationRebuildStepResult | None]:
        gen = current.candidate_state.candidate_gen
        made_progress = False
        while current.phase == "scan_tasks":
            if not self._layout.tasks_dir.exists():
                if current.tasks_dir_stamp is not None:
                    reclaimed = self._reclaim_abandoned_candidate(publisher, scope, gen, actor=actor)
                    return current, ObservationRebuildStepResult(
                        status="conflict",
                        scope_key=scope,
                        cursor=None,
                        candidate_reclaimed=reclaimed,
                        reason="tasks_dir_changed",
                    )
                current = replace(current, phase="scan_tombstones")
                break
            # Reserve 1 getdents scan op + worst-case buffer bytes before scanning.
            # When resuming mid-task spill, keep the original scan_limit so budget changes across slices
            # never alter the directory batch boundaries.
            rem_ops = _cow_pages.effective_remaining_ops(budget)
            rem_bytes = _cow_pages.effective_remaining_bytes(budget)
            if made_progress and rem_bytes < _GETDENTS_BUF_BYTES + _OBS_SPILL_MAX_BYTES + 16_384:
                return current, _budget_exhausted_result(scope, current, budget)
            if current.spill_view_idx > 0 and current.spill_scan_limit > 0:
                scan_limit = current.spill_scan_limit
            else:
                op_cap = max(1, (rem_ops - 14) // 2)
                byte_cap = max(1, (rem_bytes - _GETDENTS_BUF_BYTES - _OBS_SPILL_MAX_BYTES) // 16_384)
                scan_limit = max(1, min(_SPILL_SCAN_BATCH_ITEMS, op_cap, byte_cap))
            scan_res = budget.reserve(max_operations=1, max_bytes=_GETDENTS_BUF_BYTES)
            if scan_res is None:
                return current, _budget_exhausted_result(scope, current, budget)
            try:
                try:
                    page = _storage.scan_directory_resumable_page(
                        self._layout.tasks_dir,
                        limit=scan_limit,
                        resume_cookie=current.tasks_dir_cookie,
                        expected_stamp=current.tasks_dir_stamp,
                        suffix="",
                        select_dirs=True,
                        max_entries_inspected=_SPILL_MAX_ENTRIES_INSPECTED,
                        buffer_bytes=_GETDENTS_BUF_BYTES,
                    )
                except FileNotFoundError:
                    scan_res.commit(actual_operations=1, actual_bytes=0)
                    if current.tasks_dir_stamp is not None:
                        reclaimed = self._reclaim_abandoned_candidate(publisher, scope, gen, actor=actor)
                        return current, ObservationRebuildStepResult(
                            status="conflict",
                            scope_key=scope,
                            cursor=None,
                            candidate_reclaimed=reclaimed,
                            reason="tasks_dir_changed",
                        )
                    current = replace(current, phase="scan_tombstones")
                    break
                scan_res.commit(actual_operations=1, actual_bytes=min(_GETDENTS_BUF_BYTES, max(0, page.bytes_read)))
            finally:
                if scan_res.active:
                    scan_res.release()

            if page.stamp_changed:
                reclaimed = self._reclaim_abandoned_candidate(publisher, scope, gen, actor=actor)
                return current, ObservationRebuildStepResult(
                    status="conflict",
                    scope_key=scope,
                    cursor=None,
                    candidate_reclaimed=reclaimed,
                    reason="tasks_dir_changed",
                )

            # Collect matching task aggregates for this bounded page.
            v_items: dict[str, list[tuple[tuple[str, ...], dict[str, Any]]]] = {t: [] for t in OBSERVATION_VIEW_TAGS}
            obs_records: list[dict[str, Any]] = []
            counts = dict(current.phase_counts)
            paused = current.paused_queued_count
            entry_count = current.entry_count

            for path in page.paths:
                try:
                    tid = kernel.TaskId(path.name)
                except kernel.ValidationError:
                    continue
                if observation_shard_hex(tid) != hx:
                    continue
                tomb, ok = self._charge_read_tombstone(tid, budget)
                if not ok:
                    return current, _budget_exhausted_result(scope, current, budget)
                if tomb is not None:
                    if not current.source_evidence.pending_empty:
                        obs_records.append({"t": tid.value, "r": tomb.final_task_rev.value, "b": 1, "s": "d"})
                    continue
                agg, ok = self._charge_read_task(tid, budget)
                if not ok:
                    return current, _budget_exhausted_result(scope, current, budget)
                if agg is None:
                    continue
                row = ObservationRow.from_task_aggregate(agg).to_dict()
                v_items["0"].append((primary_key(tid.value), row))
                if row["group_name"] is not None:
                    g_dict = GroupMemberRow.from_observation_dict(row).to_dict()
                    v_items["1"].append((group_key(g_dict["group_name"], tid.value), g_dict))
                if row["phase"] in TERMINAL_PHASES:
                    h_dict = HistoryIndexRow.from_observation_dict(row).to_dict()
                    v_items["2"].append((history_key(h_dict["phase"], h_dict["phase_changed_at"], tid.value), h_dict))
                else:
                    bucket = active_bucket_for_row(row["phase"], row["paused"])
                    assert bucket is not None
                    a_dict = ActiveIndexRow.from_observation_dict(row).to_dict()
                    v_items["3"].append((active_key(bucket, tid.value), a_dict))
                n_dict = encode_name_entry(row["name"], tid.value)
                v_items["4"].append((name_key(n_dict["name"], tid.value), n_dict))
                if not current.source_evidence.pending_empty:
                    obs_records.append({"t": tid.value, "r": row["source_task_rev"], "b": 0, "s": "d"})
                entry_count += 1
                paused = _adjust_counts(counts, paused, row, 1)

            # Flush Views '0'..'4' only (View '5' is built once in plan_floors!).
            # Persist per-view spill progress so mid-task exhaustion never stalls re-verifying prior views.
            tails = dict(current.run_tails)
            exp_views = dict(current.expected_view_counts)
            obs_pages = current.obs_pages_written
            spill_idx = current.spill_view_idx
            page_resume_cookie = 0 if current.tasks_dir_cookie is None else current.tasks_dir_cookie
            try:
                for view_i, tag in enumerate(("0", "1", "2", "3", "4")):
                    if view_i < spill_idx:
                        continue
                    items = v_items[tag]
                    if items:
                        items.sort(key=lambda kv: kv[0])
                        run_id = tails[tag]
                        _write_sorted_spill_run(cow, gen, tag, run_id, items, budget=budget)
                        tails[tag] = run_id + 1
                        exp_views[tag] += len(items)
                    spill_idx = view_i + 1
                if spill_idx <= 5:
                    if obs_records:
                        _write_spill_json(cow, _obs_page_rel(gen, obs_pages), {"records": obs_records}, budget=budget)
                        obs_pages += 1
                    spill_idx = 6
            except _cov.ProjectionUnavailableError as exc:
                if _is_budget_err(exc):
                    if spill_idx > current.spill_view_idx:
                        current = replace(
                            current,
                            tasks_dir_stamp=page.stamp,
                            tasks_dir_cookie=page_resume_cookie,
                            run_tails=tails,
                            obs_pages_written=obs_pages,
                            expected_view_counts=exp_views,
                            spill_view_idx=spill_idx,
                            spill_scan_limit=scan_limit,
                        )
                    return current, _budget_exhausted_result(scope, current, budget)
                raise

            if page.is_complete:
                next_phase: ObservationRebuildPhase = (
                    "merge_views" if current.source_evidence.pending_empty else "scan_tombstones"
                )
            else:
                next_phase = "scan_tasks"
            current = replace(
                current,
                phase=next_phase,
                tasks_dir_stamp=None if page.is_complete else page.stamp,
                tasks_dir_cookie=None if page.is_complete else page.next_cookie,
                run_tails=tails,
                obs_pages_written=obs_pages,
                entry_count=entry_count,
                phase_counts=counts,
                paused_queued_count=paused,
                expected_view_counts=exp_views,
                spill_view_idx=0,
                spill_scan_limit=0,
            )
            made_progress = True
        return current, None

    def _step_scan_tombstones(
        self,
        hx: str,
        scope: kernel.ScopeKey,
        current: ObservationRebuildCursor,
        cow: _cov.CowPageStore,
        publisher: _cov.MonotonicProjectionPublisher[_cov.MonotonicDelta],
        *,
        actor: kernel.VerifiedActor,
        budget: kernel.WorkBudget,
    ) -> tuple[ObservationRebuildCursor, ObservationRebuildStepResult | None]:
        gen = current.candidate_state.candidate_gen
        while current.phase == "scan_tombstones":
            if not self._layout.tombstones_dir.exists():
                if current.tomb_dir_stamp is not None:
                    reclaimed = self._reclaim_abandoned_candidate(publisher, scope, gen, actor=actor)
                    return current, ObservationRebuildStepResult(
                        status="conflict",
                        scope_key=scope,
                        cursor=None,
                        candidate_reclaimed=reclaimed,
                        reason="tombstones_dir_changed",
                    )
                current = replace(current, phase="plan_floors")
                break
            rem_ops = _cow_pages.effective_remaining_ops(budget)
            rem_bytes = _cow_pages.effective_remaining_bytes(budget)
            op_cap = max(1, rem_ops - 3)
            byte_cap = max(1, (rem_bytes - _GETDENTS_BUF_BYTES - _OBS_SPILL_MAX_BYTES) // 8_192)
            tomb_limit = max(1, min(_SPILL_SCAN_BATCH_ITEMS, op_cap, byte_cap))
            scan_res = budget.reserve(max_operations=1, max_bytes=_GETDENTS_BUF_BYTES)
            if scan_res is None:
                return current, _budget_exhausted_result(scope, current, budget)
            try:
                try:
                    page = _storage.scan_directory_resumable_page(
                        self._layout.tombstones_dir,
                        limit=tomb_limit,
                        resume_cookie=current.tomb_dir_cookie,
                        expected_stamp=current.tomb_dir_stamp,
                        suffix=".json",
                        select_dirs=False,
                        max_entries_inspected=_SPILL_MAX_ENTRIES_INSPECTED,
                        buffer_bytes=_GETDENTS_BUF_BYTES,
                    )
                except FileNotFoundError:
                    scan_res.commit(actual_operations=1, actual_bytes=0)
                    if current.tomb_dir_stamp is not None:
                        reclaimed = self._reclaim_abandoned_candidate(publisher, scope, gen, actor=actor)
                        return current, ObservationRebuildStepResult(
                            status="conflict",
                            scope_key=scope,
                            cursor=None,
                            candidate_reclaimed=reclaimed,
                            reason="tombstones_dir_changed",
                        )
                    current = replace(current, phase="plan_floors")
                    break
                scan_res.commit(actual_operations=1, actual_bytes=min(_GETDENTS_BUF_BYTES, max(0, page.bytes_read)))
            finally:
                if scan_res.active:
                    scan_res.release()

            if page.stamp_changed:
                reclaimed = self._reclaim_abandoned_candidate(publisher, scope, gen, actor=actor)
                return current, ObservationRebuildStepResult(
                    status="conflict",
                    scope_key=scope,
                    cursor=None,
                    candidate_reclaimed=reclaimed,
                    reason="tombstones_dir_changed",
                )

            obs_records: list[dict[str, Any]] = []
            for path in page.paths:
                try:
                    tid = kernel.TaskId(path.stem)
                except kernel.ValidationError:
                    continue
                if observation_shard_hex(tid) != hx:
                    continue
                tomb, ok = self._charge_read_tombstone(tid, budget)
                if not ok:
                    return current, _budget_exhausted_result(scope, current, budget)
                if tomb is None:
                    continue
                obs_records.append({"t": tid.value, "r": tomb.final_task_rev.value, "b": 1, "s": "t"})

            obs_pages = current.obs_pages_written
            try:
                if obs_records:
                    _write_spill_json(cow, _obs_page_rel(gen, obs_pages), {"records": obs_records}, budget=budget)
                    obs_pages += 1
            except _cov.ProjectionUnavailableError as exc:
                if _is_budget_err(exc):
                    return current, _budget_exhausted_result(scope, current, budget)
                raise

            next_phase: ObservationRebuildPhase = "plan_floors" if page.is_complete else "scan_tombstones"
            current = replace(
                current,
                phase=next_phase,
                tomb_dir_stamp=None if page.is_complete else page.stamp,
                tomb_dir_cookie=None if page.is_complete else page.next_cookie,
                obs_pages_written=obs_pages,
            )
        return current, None

    def _snapshot_pre_scan_gather_revs(self, pending: Sequence[Any]) -> dict[str, int | None]:
        """Snapshot live gather slot revisions for pending gather intents before scanning tasks."""
        revs: dict[str, int | None] = {}
        for intent in pending:
            if intent.entity_kind != "gather" or intent.subject_id in revs:
                continue
            slot = self._reader.read_gather_slot(kernel.MachineName(intent.subject_id), ensure_durable=True)
            revs[intent.subject_id] = None if slot.rev is None else slot.rev.value
        return revs

    def _gather_intent_clearable(self, intent: Any, *, pre_scan_rev: int | None = None) -> bool:
        """Return True if a pending gather intent committed before scan or is strictly unborn."""
        if pre_scan_rev is not None and pre_scan_rev >= intent.min_source_rev:
            return True
        machine = kernel.MachineName(intent.subject_id)
        self._locks.assert_stack_empty()
        with self._locks.shared(self._locks.schema_key(), create=False, blocking=False) as s_acq:
            if not s_acq.acquired:
                return False
            with self._locks.exclusive(self._locks.gather_key(machine), create=True, blocking=False) as g_acq:
                if not g_acq.acquired:
                    return False
                slot = self._reader.read_gather_slot(machine, ensure_durable=True)
                # ONLY clear if strictly unborn (rev is None or < min_source_rev).
                # A coalesced gather committed after scan began must NOT be cleared.
                return slot.rev is None or slot.rev.value < intent.min_source_rev

    def _step_plan_floors(
        self,
        hx: str,
        scope: kernel.ScopeKey,
        current: ObservationRebuildCursor,
        cow: _cov.CowPageStore,
        publisher: _cov.MonotonicProjectionPublisher[_cov.MonotonicDelta],
        *,
        budget: kernel.WorkBudget,
    ) -> tuple[ObservationRebuildCursor, ObservationRebuildStepResult | None]:
        """Paginated, resumable Format-7 pending clearance & View '5' deletion_floors pruning."""
        if current.source_evidence.pending_empty:
            return replace(
                current,
                phase="merge_views",
                view_index=0,
                covered_rev=current.source_evidence.rev + 1,
                clear_tx_count=0,
                clear_tx_pages=0,
                plan_v5_pages_written=0,
            ), None

        gen = current.candidate_state.candidate_gen
        fence = self._reader.read_scope_fence(scope, ensure_durable=True)
        if fence is None:
            return replace(
                current,
                phase="merge_views",
                view_index=0,
                covered_rev=1,
                clear_tx_count=0,
                clear_tx_pages=0,
                plan_v5_pages_written=0,
            ), None

        # Step 1: O(1) per-page fold into a single bounded obs_state (pending_task_ids ONLY) plus
        # bounded View '5' spill runs for extra non-pending dir_tombs when has_non_task_pending is True.
        try:
            pending = publisher.read_all_pending_intents(fence, ensure_durable=True)
            pending_task_ids = {
                i.subject_id for i in pending if i.entity_kind == "task" and observation_shard_hex(i.subject_id) == hx
            }
            has_non_task_pending = any(i.entity_kind != "task" for i in pending)
            obs_idx = current.plan_obs_page_idx
            state_idx = current.plan_obs_state_idx
            tails = dict(current.run_tails)
            exp_views = dict(current.expected_view_counts)
            folded_any = False
            while obs_idx < current.obs_pages_written:
                data = _read_spill_json(cow, _obs_page_rel(gen, obs_idx), budget=budget)
                pending_recs: list[tuple[str, int, bool, bool]] = []
                extra_dir_tombs: dict[str, int] = {}
                for rec in data.get("records", ()):
                    tid_str = str(rec["t"])
                    rev_val = int(rec["r"])
                    is_tomb = bool(rec["b"])
                    is_dir = rec.get("s") == "d"
                    if tid_str in pending_task_ids:
                        pending_recs.append((tid_str, rev_val, is_tomb, is_dir))
                    elif is_tomb and is_dir and has_non_task_pending:
                        extra_dir_tombs[tid_str] = max(extra_dir_tombs.get(tid_str, -1), rev_val)

                # Guard combined writes so obs_p<k> never partially advances on tight budget.
                if pending_recs and extra_dir_tombs:
                    if (
                        _cow_pages.effective_remaining_bytes(budget) < 2 * _OBS_SPILL_MAX_BYTES + 8_192
                        or _cow_pages.effective_remaining_ops(budget) < 5
                    ):
                        return current, _budget_exhausted_result(scope, current, budget)

                if extra_dir_tombs:
                    v5_extra = [
                        (floor_key(t), encode_floor_entry(t, _cov.DeletionFloor(rev=(r,), tombstone_bit=1)))
                        for t, r in sorted(extra_dir_tombs.items())
                    ]
                    run_id = tails["5"]
                    _write_sorted_spill_run(cow, gen, "5", run_id, v5_extra, budget=budget)
                    tails["5"] = run_id + 1
                    exp_views["5"] += len(v5_extra)

                if pending_recs:
                    if state_idx >= 0:
                        prev_st = _read_spill_json(cow, _obs_state_rel(gen, state_idx), budget=budget)
                        live_map: dict[str, int] = dict(prev_st.get("l", prev_st.get("live", {})))
                        dir_tomb_map: dict[str, int] = dict(prev_st.get("d", prev_st.get("dir_tomb", {})))
                        all_tomb_map: dict[str, int] = dict(prev_st.get("a", prev_st.get("all_tomb", {})))
                    else:
                        live_map = {}
                        dir_tomb_map = {}
                        all_tomb_map = {}
                    for tid_str, rev_val, is_tomb, is_dir in pending_recs:
                        if is_tomb:
                            all_tomb_map[tid_str] = max(all_tomb_map.get(tid_str, -1), rev_val)
                            if is_dir:
                                dir_tomb_map[tid_str] = max(dir_tomb_map.get(tid_str, -1), rev_val)
                        else:
                            live_map[tid_str] = max(live_map.get(tid_str, -1), rev_val)
                    _write_spill_json(
                        cow,
                        _obs_state_rel(gen, obs_idx),
                        {"l": live_map, "d": dir_tomb_map, "a": all_tomb_map},
                        max_bytes=max(_OBS_SPILL_MAX_BYTES, OBSERVATION_PAGE_MAX_BYTES),
                        budget=budget,
                    )
                    state_idx = obs_idx

                obs_idx += 1
                folded_any = True
                current = replace(
                    current,
                    plan_obs_page_idx=obs_idx,
                    plan_obs_state_idx=state_idx,
                    run_tails=tails,
                    expected_view_counts=exp_views,
                )

            if folded_any and _cow_pages.effective_remaining_bytes(budget) < 2 * _OBS_SPILL_MAX_BYTES + 8_192:
                return current, _budget_exhausted_result(scope, current, budget)

            # Step 2: O(1) read of the single cumulative obs_state (<= 1 op, <= 24 KiB).
            if state_idx >= 0:
                st = _read_spill_json(cow, _obs_state_rel(gen, state_idx), budget=budget)
                observed_live: dict[str, int] = {k: int(v) for k, v in st.get("l", st.get("live", {})).items()}
                observed_dir_tomb: dict[str, int] = {k: int(v) for k, v in st.get("d", st.get("dir_tomb", {})).items()}
                observed_all_tomb: dict[str, int] = {k: int(v) for k, v in st.get("a", st.get("all_tomb", {})).items()}
            else:
                observed_live, observed_dir_tomb, observed_all_tomb = {}, {}, {}

            tombstone_floors: dict[str, _cov.DeletionFloor] = {
                tid_str: _cov.DeletionFloor(rev=(rev_val,), tombstone_bit=1)
                for tid_str, rev_val in observed_dir_tomb.items()
            }
            # Match rebuild_shard(): discover removed-directory tombstones via pending task subjects.
            for intent in pending:
                if intent.entity_kind != "task":
                    continue
                try:
                    intent_tid = kernel.TaskId(intent.subject_id)
                except kernel.ValidationError:
                    continue
                if observation_shard_hex(intent_tid) != hx:
                    continue
                if intent.subject_id in observed_all_tomb and intent.subject_id not in tombstone_floors:
                    tombstone_floors[intent.subject_id] = _cov.DeletionFloor(
                        rev=(observed_all_tomb[intent.subject_id],), tombstone_bit=1
                    )

            # Freeze clear_ids & covered_rev once in clear_decision.json so resume turns never re-evaluate
            # live submission manifests or gather slots.
            decision_rel = _clear_decision_rel(gen)
            if (cow._base_dir / decision_rel).exists():
                decision = _read_spill_json(cow, decision_rel, budget=budget)
                clear_pages = int(decision["p"])
                clear_written = int(decision["n"])
                covered_rev = int(decision["r"])
                clear_id_set: set[str] = set()
                for p_idx in range(clear_pages):
                    c_data = _read_spill_json(cow, _clear_tx_ids_rel(gen, p_idx), budget=budget)
                    clear_id_set.update(str(v) for v in c_data.get("tx_ids", ()))
                remaining_pending = tuple(i for i in pending if i.tx_id.value not in clear_id_set)
            else:
                # Preserve any clear_tx_p* pages written by an earlier turn before clear_decision.json existed.
                already_written_ids: set[str] = set()
                for p_idx in range(current.clear_tx_pages):
                    c_data = _read_spill_json(cow, _clear_tx_ids_rel(gen, p_idx), budget=budget)
                    already_written_ids.update(str(v) for v in c_data.get("tx_ids", ()))

                pre_gather_revs: dict[str, int | None] = {}
                pre_gather_rel = _pre_gather_revs_rel(gen)
                if any(i.entity_kind == "gather" for i in pending) and (cow._base_dir / pre_gather_rel).exists():
                    pre_data = _read_spill_json(cow, pre_gather_rel, budget=budget)
                    pre_gather_revs = {
                        str(k): (None if v is None else int(v)) for k, v in pre_data.get("revs", {}).items()
                    }

                new_clear_ids = tuple(
                    i.tx_id
                    for i in pending
                    if i.tx_id.value not in already_written_ids
                    and (
                        (
                            i.entity_kind == "task"
                            and observation_shard_hex(i.subject_id) == hx
                            and (
                                i.subject_id in tombstone_floors
                                or i.min_source_rev <= observed_live.get(i.subject_id, -1)
                            )
                        )
                        or (
                            i.entity_kind == "submission"
                            and (
                                sm := self._reader.read_submission_manifest(
                                    kernel.OperationId(i.subject_id), ensure_durable=True
                                )
                            )
                            is not None
                            and sm.state in ("COMMITTED", "ABORTED")
                        )
                        or (
                            i.entity_kind == "gather"
                            and self._gather_intent_clearable(i, pre_scan_rev=pre_gather_revs.get(i.subject_id))
                        )
                    )
                )
                clear_id_set = already_written_ids | {tx.value for tx in new_clear_ids}
                remaining_pending = tuple(i for i in pending if i.tx_id.value not in clear_id_set)
                covered_rev = (
                    current.source_evidence.rev + 1 if not remaining_pending else current.source_evidence.covered_rev
                )

                clear_pages = current.clear_tx_pages
                clear_written = current.clear_tx_count
                if new_clear_ids:
                    clear_chunks: list[list[str]] = []
                    chunk: list[str] = []
                    clear_limit = min(_OBS_SPILL_MAX_BYTES, OBSERVATION_PAGE_MAX_BYTES)
                    for tx in new_clear_ids:
                        cand = [*chunk, tx.value]
                        if chunk and len(_storage.canonical_json_bytes({"tx_ids": cand})) > clear_limit:
                            clear_chunks.append(chunk)
                            chunk = [tx.value]
                        else:
                            chunk = cand
                    if chunk:
                        clear_chunks.append(chunk)
                    for page_chunk in clear_chunks:
                        _write_spill_json(
                            cow, _clear_tx_ids_rel(gen, clear_pages), {"tx_ids": page_chunk}, budget=budget
                        )
                        clear_pages += 1
                        clear_written += len(page_chunk)
                        current = replace(current, clear_tx_pages=clear_pages, clear_tx_count=clear_written)
                _write_spill_json(
                    cow,
                    decision_rel,
                    {"r": covered_rev, "n": clear_written, "p": clear_pages},
                    budget=budget,
                )

            heads = dict(current.run_heads)
            if not remaining_pending:
                heads["5"] = tails["5"]
                exp_views["5"] = 0
            else:
                remaining_task_ids = {
                    i.subject_id
                    for i in remaining_pending
                    if i.entity_kind == "task" and observation_shard_hex(i.subject_id) == hx
                }
                rebuilt_floors = self._compute_preserved_floors(
                    hx,
                    fence,
                    observed_live,
                    tombstone_floors,
                    candidate_task_ids=None if has_non_task_pending else remaining_task_ids,
                )
                if rebuilt_floors:
                    v5_sorted = [
                        (floor_key(tid_str), encode_floor_entry(tid_str, rebuilt_floors[tid_str]))
                        for tid_str in sorted(rebuilt_floors)
                    ]
                    run_id = tails["5"]
                    v5_chunks = _split_view_chunks("5", v5_sorted, max_bytes=_OBS_SPILL_MAX_BYTES)
                    v5_pages = current.plan_v5_pages_written
                    for p_idx, v5_chunk in enumerate(v5_chunks):
                        if p_idx < v5_pages:
                            continue
                        payload = {
                            "entries": [entry for _, entry in v5_chunk],
                            "min_key": list(v5_chunk[0][0]),
                            "max_key": list(v5_chunk[-1][0]),
                        }
                        _write_spill_json(cow, _spill_run_page_rel(gen, "5", run_id, p_idx), payload, budget=budget)
                        v5_pages = p_idx + 1
                        current = replace(current, plan_v5_pages_written=v5_pages)
                    meta = {"page_count": len(v5_chunks), "entry_count": len(v5_sorted)}
                    _write_spill_json(cow, _spill_run_meta_rel(gen, "5", run_id), meta, budget=budget)
                    tails["5"] = run_id + 1
                    exp_views["5"] += len(v5_sorted)
        except _cov.ProjectionUnavailableError as exc:
            if _is_budget_err(exc):
                return current, _budget_exhausted_result(scope, current, budget)
            raise

        return replace(
            current,
            phase="merge_views",
            view_index=0,
            run_heads=heads,
            run_tails=tails,
            covered_rev=covered_rev,
            expected_view_counts=exp_views,
            clear_tx_count=clear_written,
            clear_tx_pages=clear_pages,
            plan_v5_pages_written=0,
            plan_obs_state_idx=-1,
        ), None

    def _step_merge_views(
        self,
        scope: kernel.ScopeKey,
        current: ObservationRebuildCursor,
        cow: _cov.CowPageStore,
        *,
        budget: kernel.WorkBudget,
    ) -> tuple[ObservationRebuildCursor, ObservationRebuildStepResult | None]:
        """Pairwise page-by-page external merge for each view with >1 spill runs."""
        gen = current.candidate_state.candidate_gen
        view_idx = current.view_index
        heads = dict(current.run_heads)
        tails = dict(current.run_tails)

        while view_idx < len(OBSERVATION_VIEW_TAGS):
            tag = OBSERVATION_VIEW_TAGS[view_idx]
            if tails[tag] - heads[tag] <= 1:
                view_idx += 1
                if view_idx < len(OBSERVATION_VIEW_TAGS):
                    current = replace(current, view_index=view_idx, merge_active=False)
                continue

            left_id = heads[tag]
            right_id = heads[tag] + 1
            out_id = tails[tag]
            try:
                left_meta = _read_spill_json(cow, _spill_run_meta_rel(gen, tag, left_id), budget=budget)
                right_meta = _read_spill_json(cow, _spill_run_meta_rel(gen, tag, right_id), budget=budget)
                l_pages = int(left_meta["page_count"])
                r_pages = int(right_meta["page_count"])

                lp, li = current.merge_left_page, current.merge_left_idx
                rp, ri = current.merge_right_page, current.merge_right_idx
                out_page = current.merge_out_page

                l_items = _read_spill_page_items(cow, gen, tag, left_id, lp, budget=budget) if lp < l_pages else []
                r_items = _read_spill_page_items(cow, gen, tag, right_id, rp, budget=budget) if rp < r_pages else []

                max_entries = OBSERVATION_VIEW_MAX_ENTRIES[tag]
                avail_write_bytes = _cow_pages.effective_remaining_bytes(budget)
                page_cap = min(_OBS_SPILL_MAX_BYTES, avail_write_bytes)
                merged_buf: list[tuple[tuple[str, ...], dict[str, Any]]] = []
                dedup_dropped = 0
                while (li < len(l_items) or lp + 1 < l_pages) or (ri < len(r_items) or rp + 1 < r_pages):
                    if li >= len(l_items) and lp + 1 < l_pages:
                        break
                    if ri >= len(r_items) and rp + 1 < r_pages:
                        break
                    has_l = li < len(l_items)
                    has_r = ri < len(r_items)
                    next_li, next_ri = li, ri
                    is_dup = False
                    if has_l and has_r:
                        lk, lv = l_items[li]
                        rk, rv = r_items[ri]
                        if lk < rk:
                            picked = (lk, lv)
                            next_li += 1
                        elif rk < lk:
                            picked = (rk, rv)
                            next_ri += 1
                        else:
                            picked = _pick_merged_item(tag, (lk, lv), (rk, rv))
                            next_li += 1
                            next_ri += 1
                            is_dup = True
                    elif has_l:
                        picked = l_items[li]
                        next_li += 1
                    else:
                        picked = r_items[ri]
                        next_ri += 1
                    if merged_buf:
                        cand = [*merged_buf, picked]
                        if len(cand) > max_entries or _chunk_encoded_size(cand) > page_cap:
                            break
                    li, ri = next_li, next_ri
                    if is_dup and tag == "5":
                        dedup_dropped += 1
                    merged_buf.append(picked)

                if li >= len(l_items) and lp < l_pages:
                    lp += 1
                    li = 0
                if ri >= len(r_items) and rp < r_pages:
                    rp += 1
                    ri = 0

                if merged_buf:
                    payload = {
                        "entries": [e for _, e in merged_buf],
                        "min_key": list(merged_buf[0][0]),
                        "max_key": list(merged_buf[-1][0]),
                    }
                    _write_spill_json(cow, _spill_run_page_rel(gen, tag, out_id, out_page), payload, budget=budget)
                    out_page += 1
                    exp_views = dict(current.expected_view_counts)
                    if dedup_dropped:
                        exp_views[tag] = max(0, exp_views[tag] - dedup_dropped)
                    current = replace(
                        current,
                        expected_view_counts=exp_views,
                        merge_active=True,
                        merge_left_page=lp,
                        merge_left_idx=li,
                        merge_right_page=rp,
                        merge_right_idx=ri,
                        merge_out_page=out_page,
                    )
                    continue

                done = lp >= l_pages and rp >= r_pages
                if done:
                    _write_spill_json(
                        cow, _spill_run_meta_rel(gen, tag, out_id), {"page_count": out_page}, budget=budget
                    )
                    heads[tag] = right_id + 1
                    tails[tag] = out_id + 1
                    current = replace(
                        current,
                        run_heads=heads,
                        run_tails=tails,
                        merge_active=False,
                        merge_left_page=0,
                        merge_left_idx=0,
                        merge_right_page=0,
                        merge_right_idx=0,
                        merge_out_page=0,
                    )
                else:
                    current = replace(
                        current,
                        merge_active=True,
                        merge_left_page=lp,
                        merge_left_idx=li,
                        merge_right_page=rp,
                        merge_right_idx=ri,
                        merge_out_page=out_page,
                    )
            except _cov.ProjectionUnavailableError as exc:
                if _is_budget_err(exc):
                    return current, _budget_exhausted_result(scope, current, budget)
                raise

        return replace(current, phase="emit_views", view_index=0, emit_page_idx=0, merge_active=False), None

    def _step_emit_views(
        self,
        scope: kernel.ScopeKey,
        current: ObservationRebuildCursor,
        cow: _cov.CowPageStore,
        builder: _cow_pages.CowCandidateBuilder,
        *,
        budget: kernel.WorkBudget,
    ) -> tuple[ObservationRebuildCursor, ObservationRebuildStepResult | None]:
        """Stream merged sorted spill pages into invisible CoW candidate pages."""
        gen = current.candidate_state.candidate_gen
        view_idx = current.view_index
        emit_idx = current.emit_page_idx
        cand_state = current.candidate_state
        view_counts = dict(current.view_counts)

        while view_idx < len(OBSERVATION_VIEW_TAGS):
            tag = OBSERVATION_VIEW_TAGS[view_idx]
            if current.run_tails[tag] - current.run_heads[tag] == 0:
                view_idx += 1
                emit_idx = 0
                if view_idx < len(OBSERVATION_VIEW_TAGS):
                    current = replace(current, view_index=view_idx, emit_page_idx=0)
                continue
            run_id = current.run_heads[tag]
            try:
                meta = _read_spill_json(cow, _spill_run_meta_rel(gen, tag, run_id), budget=budget)
                page_count = int(meta["page_count"])
                while emit_idx < page_count:
                    items = _read_spill_page_items(cow, gen, tag, run_id, emit_idx, budget=budget)
                    step = builder.append_page(
                        cand_state,
                        entries=[entry for _, entry in items],
                        min_key=items[0][0],
                        max_key=items[-1][0],
                        scan_cursor=f"{tag}:{emit_idx + 1}",
                        budget=budget,
                        max_bytes=OBSERVATION_PAGE_MAX_BYTES,
                    )
                    if not step.committed:
                        return current, ObservationRebuildStepResult(
                            status="incomplete",
                            scope_key=scope,
                            cursor=current,
                            exhausted_reason=step.exhausted_reason,
                        )
                    cand_state = step.state
                    view_counts[tag] += len(items)
                    emit_idx += 1
                    current = replace(
                        current,
                        emit_page_idx=emit_idx,
                        candidate_state=cand_state,
                        view_counts=view_counts,
                    )
            except _cov.ProjectionUnavailableError as exc:
                if _is_budget_err(exc):
                    return current, _budget_exhausted_result(scope, current, budget)
                raise
            view_idx += 1
            emit_idx = 0
            if view_idx < len(OBSERVATION_VIEW_TAGS):
                current = replace(current, view_index=view_idx, emit_page_idx=0)

        return replace(
            current,
            phase="finalize",
            view_index=len(OBSERVATION_VIEW_TAGS),
            emit_page_idx=0,
        ), None

    def rebuild_shard_step(
        self,
        shard_hex: str,
        *,
        actor: kernel.VerifiedActor,
        budget: kernel.WorkBudget,
        cursor: ObservationRebuildCursor | None = None,
        new_incarnation: kernel.Incarnation | str | None = None,
        updated_at: datetime | str | None = None,
    ) -> ObservationRebuildStepResult:
        """Bounded, cold-resumable observation shard rebuild using invisible CoW candidate pages.

        Pipeline: ``scan_tasks -> scan_tombstones -> plan_floors -> merge_views -> emit_views -> finalize -> publish``.
        Enforces ``budget.policy.operations_limit >= MIN_REBUILD_STEP_OPS`` (16) so unchanged tight
        budgets always make monotonic progress without livelock.
        """
        hx = _req_shard(shard_hex)
        scope = kernel.ScopeKey(f"obs:{hx}")
        if type(actor) is not kernel.VerifiedActor:
            raise kernel.ValidationError("invalid_actor", f"Expected VerifiedActor, got {type(actor).__name__}.")
        if type(budget) is not kernel.WorkBudget:
            raise kernel.ValidationError("invalid_budget", f"Expected WorkBudget, got {type(budget).__name__}.")
        if budget.policy.operations_limit < MIN_REBUILD_STEP_OPS:
            raise kernel.ValidationError(
                "budget_too_small",
                f"rebuild_shard_step requires operations_limit >= {MIN_REBUILD_STEP_OPS}, "
                f"got {budget.policy.operations_limit}.",
            )
        actor.require(kernel.PrincipalCapabilities.ADVANCE_OBLIGATION, operation="rebuild_shard_step")

        publisher = self._get_publisher()
        scope_fences = self._scope_fence_store()
        cow = self.cow_store_for_shard(hx)
        builder = _cow_pages.CowCandidateBuilder(cow)

        if cursor is None:
            ev_res = budget.reserve(max_operations=1, max_bytes=4096)
            if ev_res is None:
                return ObservationRebuildStepResult(
                    status="incomplete",
                    scope_key=scope,
                    cursor=None,
                    exhausted_reason=budget.snapshot().exhaustion_reason,
                )
            try:
                source_evidence = scope_fences.capture_scope_evidence((scope,), ensure_durable=True)[0]
                fence = self._reader.read_scope_fence(scope, ensure_durable=True)
                ev_bytes = min(4096, len(_storage.canonical_json_bytes(source_evidence.to_dict())))
                ev_res.commit(actual_operations=1, actual_bytes=ev_bytes)
            finally:
                if ev_res.active:
                    ev_res.release()
            live_rev = 0 if fence is None else fence.rev.value
            if live_rev != source_evidence.rev:
                return ObservationRebuildStepResult(
                    status="conflict",
                    scope_key=scope,
                    cursor=None,
                    candidate_reclaimed=False,
                    reason="scope_evidence_changed",
                )
            m_rev = self._compute_next_manifest_rev(fence)
            covered_rev = source_evidence.rev + 1 if source_evidence.pending_empty else source_evidence.covered_rev
            prev_inc = None if fence is None else fence.scope_incarnation.value
            inc_digest = _storage.canonical_json_digest(
                {
                    "scope": scope.value,
                    "prev_incarnation": prev_inc,
                    "prev_rev": source_evidence.rev,
                    "source_evidence": source_evidence.digest().value,
                }
            )
            target_inc = (
                kernel.Incarnation(f"obs-{hx}-{inc_digest[:24]}")
                if new_incarnation is None
                else (
                    new_incarnation
                    if type(new_incarnation) is kernel.Incarnation
                    else kernel.Incarnation(new_incarnation)
                )
            )
            cand_state = builder.begin(
                incarnation=target_inc,
                target_rev=m_rev,
                source_evidence_digest=source_evidence.digest(),
                source_scope_rev=source_evidence.rev,
            )
            if fence is not None and not source_evidence.pending_empty:
                pending = publisher.read_all_pending_intents(fence, ensure_durable=True)
                pre_gather_revs = self._snapshot_pre_scan_gather_revs(pending)
                if pre_gather_revs:
                    try:
                        _write_spill_json(
                            cow,
                            _pre_gather_revs_rel(cand_state.candidate_gen),
                            {"revs": pre_gather_revs},
                            budget=budget,
                        )
                    except _cov.ProjectionUnavailableError as exc:
                        if _is_budget_err(exc):
                            reclaimed = self._reclaim_abandoned_candidate(
                                publisher, scope, cand_state.candidate_gen, actor=actor
                            )
                            return ObservationRebuildStepResult(
                                status="incomplete",
                                scope_key=scope,
                                cursor=None,
                                candidate_reclaimed=reclaimed,
                                exhausted_reason=budget.snapshot().exhaustion_reason,
                            )
                        raise
            current = ObservationRebuildCursor(
                shard_hex=hx,
                phase="scan_tasks",
                view_index=0,
                emit_page_idx=0,
                tasks_dir_stamp=None,
                tasks_dir_cookie=None,
                tomb_dir_stamp=None,
                tomb_dir_cookie=None,
                run_heads=_ZERO_VIEW_MAP,
                run_tails=_ZERO_VIEW_MAP,
                merge_active=False,
                merge_left_page=0,
                merge_left_idx=0,
                merge_right_page=0,
                merge_right_idx=0,
                merge_out_page=0,
                obs_pages_written=0,
                plan_obs_page_idx=0,
                candidate_state=cand_state,
                source_evidence=source_evidence,
                covered_rev=covered_rev,
                entry_count=0,
                phase_counts={},
                paused_queued_count=0,
                view_counts=_ZERO_VIEW_MAP,
                expected_view_counts=_ZERO_VIEW_MAP,
                clear_tx_count=0,
                clear_tx_pages=0,
            )
        else:
            if type(cursor) is not ObservationRebuildCursor:
                raise kernel.ValidationError("invalid_rebuild_cursor", "Expected ObservationRebuildCursor.")
            if cursor.shard_hex != hx:
                raise kernel.ValidationError(
                    "cursor_shard_mismatch",
                    f"Cursor shard {cursor.shard_hex!r} != requested {hx!r}.",
                )
            ev_res = budget.reserve(max_operations=1, max_bytes=4096)
            if ev_res is None:
                return _budget_exhausted_result(scope, cursor, budget)
            try:
                changed = scope_fences.verify_scope_evidence_unchanged((cursor.source_evidence,), ensure_durable=True)
                ev_bytes = min(4096, len(_storage.canonical_json_bytes(cursor.source_evidence.to_dict())))
                ev_res.commit(actual_operations=1, actual_bytes=ev_bytes)
            finally:
                if ev_res.active:
                    ev_res.release()
            if changed:
                reclaimed = self._reclaim_abandoned_candidate(
                    publisher, scope, cursor.candidate_state.candidate_gen, actor=actor
                )
                return ObservationRebuildStepResult(
                    status="conflict",
                    scope_key=scope,
                    cursor=None,
                    candidate_reclaimed=reclaimed,
                    reason="scope_evidence_changed",
                )
            current = cursor

        if current.phase == "scan_tasks":
            current, early = self._step_scan_tasks(hx, scope, current, cow, publisher, actor=actor, budget=budget)
            if early is not None:
                return early

        if current.phase == "scan_tombstones":
            current, early = self._step_scan_tombstones(hx, scope, current, cow, publisher, actor=actor, budget=budget)
            if early is not None:
                return early

        if current.phase == "plan_floors":
            current, early = self._step_plan_floors(hx, scope, current, cow, publisher, budget=budget)
            if early is not None:
                return early

        if current.phase == "merge_views":
            current, early = self._step_merge_views(scope, current, cow, budget=budget)
            if early is not None:
                return early

        if current.phase == "emit_views":
            current, early = self._step_emit_views(scope, current, cow, builder, budget=budget)
            if early is not None:
                return early

        just_finalized = False
        if current.phase == "finalize":
            extra = build_observation_manifest_extra(
                entry_count=current.entry_count,
                phase_counts=current.phase_counts,
                paused_queued_count=current.paused_queued_count,
                view_counts=current.view_counts,
            )
            rem_ops = _cow_pages.effective_remaining_ops(budget)
            rem_bytes = _cow_pages.effective_remaining_bytes(budget)
            # Reserve 6 ops: 1 prev_idx + 1 tail_dir + 2 dir_node write/verify + 2 dir_index write/verify.
            avail_ops = max(1, rem_ops - 6)
            if current.candidate_state.dirs_written > 0:
                prev_idx_rel = builder._resolve_dir_index_rel(current.candidate_state)
                prev_idx_bytes = max(
                    4096,
                    _cow_pages._bounded_file_bytes(
                        cow._base_dir / prev_idx_rel,
                        cap=_cow_pages.COW_MANIFEST_MAX_BYTES,
                    ),
                )
            else:
                prev_idx_bytes = 4096
            avail_bytes = max(0, rem_bytes - (2 * prev_idx_bytes + 12_288))
            ckpt_refs = min(
                _cow_pages.COW_CANDIDATE_CHECKPOINT_REFS,
                avail_ops,
                max(1, avail_bytes // 12_288),
            )
            step = builder.finalize_manifest(
                current.candidate_state, extra_fields=extra, budget=budget, checkpoint_refs=ckpt_refs
            )
            if not step.committed:
                return ObservationRebuildStepResult(
                    status="incomplete",
                    scope_key=scope,
                    cursor=replace(current, candidate_state=step.state),
                    exhausted_reason=step.exhausted_reason,
                )
            current = replace(current, phase="publish", candidate_state=step.state)
            just_finalized = True

        if just_finalized:
            gen = current.candidate_state.candidate_gen
            clear_bytes_est = (
                sum(
                    max(
                        4096,
                        _cow_pages._bounded_file_bytes(
                            cow._base_dir / _clear_tx_ids_rel(gen, p_idx),
                            cap=OBSERVATION_PAGE_MAX_BYTES,
                        ),
                    )
                    for p_idx in range(current.clear_tx_pages)
                )
                if current.clear_tx_count > 0
                else 0
            )
            clear_ops_est = current.clear_tx_pages if current.clear_tx_count > 0 else 0
            manifest_path = current.candidate_state.manifest_path
            manifest_bytes_est = (
                max(
                    4096,
                    _cow_pages._bounded_file_bytes(
                        cow._base_dir / manifest_path,
                        cap=_cow_pages.COW_MANIFEST_MAX_BYTES,
                    ),
                )
                if manifest_path is not None
                else _cow_pages.COW_MANIFEST_MAX_BYTES
            )
            if (
                _cow_pages.effective_remaining_bytes(budget) < clear_bytes_est + manifest_bytes_est
                or _cow_pages.effective_remaining_ops(budget) < clear_ops_est + 1
            ):
                return _budget_exhausted_result(scope, current, budget)

        clear_tx_ids: list[kernel.TxId] = []
        if current.clear_tx_count > 0:
            try:
                gen = current.candidate_state.candidate_gen
                for p_idx in range(current.clear_tx_pages):
                    clear_data = _read_spill_json(cow, _clear_tx_ids_rel(gen, p_idx), budget=budget)
                    clear_tx_ids.extend(kernel.TxId(str(v)) for v in clear_data.get("tx_ids", ()))
            except _cov.ProjectionUnavailableError as exc:
                if _is_budget_err(exc):
                    return _budget_exhausted_result(scope, current, budget)
                raise
            if len(clear_tx_ids) != current.clear_tx_count:
                raise _corrupt(
                    "corrupt_clear_tx_ids",
                    f"Loaded clear_tx_ids count ({len(clear_tx_ids)}) != cursor clear_tx_count ({current.clear_tx_count}).",
                )

        try:
            rebuild_result = publisher.publish_candidate_rebuild(
                scope,
                current.candidate_state,
                expected_evidence=current.source_evidence,
                covered_rev=current.covered_rev,
                clear_tx_ids=tuple(clear_tx_ids),
                domain_meta=None,
                actor=actor,
                budget=budget,
                updated_at=updated_at,
            )
        except _cov.ProjectionUnavailableError as exc:
            if _is_budget_err(exc):
                return _budget_exhausted_result(scope, current, budget)
            raise
        except kernel.ConflictError as exc:
            reclaimed = self._reclaim_abandoned_candidate(
                publisher, scope, current.candidate_state.candidate_gen, actor=actor
            )
            return ObservationRebuildStepResult(
                status="conflict",
                scope_key=scope,
                cursor=None,
                candidate_reclaimed=reclaimed,
                reason=exc.code,
            )
        return ObservationRebuildStepResult(
            status="completed",
            scope_key=scope,
            cursor=None,
            rebuild_result=rebuild_result,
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
    "MIN_REBUILD_STEP_OPS",
    "OBSERVATION_LAYOUT_VERSION",
    "OBSERVATION_PAGE_MAX_BYTES",
    "OBSERVATION_PAGE_MAX_ENTRIES",
    "ObservationIndex",
    "ObservationRebuildCursor",
    "ObservationRebuildPhase",
    "ObservationRebuildStatus",
    "ObservationRebuildStepResult",
    "ObservationRow",
    "ObservationShardHealth",
    "ObservationShardSummary",
    "observation_shard_hex",
    "observation_shard_scope_key",
)
