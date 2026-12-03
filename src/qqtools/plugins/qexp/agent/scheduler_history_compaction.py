"""Bounded copy-on-write packing of scheduler history under its store writer lock."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from datetime import datetime
from itertools import groupby
from typing import Any

from ..infrastructure.filesystem import fsync_directory
from ..runtime.store import persisted_json_bytes
from .scheduler_diagnostics import (
    _DIGEST_RE,
    _SEGMENT_NAME_RE,
    HISTORY_LAYOUT_VERSION,
    MAX_HISTORY_INDEX_BYTES,
    MAX_LIVE_BYTES,
    MAX_PENDING_RECORD_BYTES,
    MAX_PHYSICAL_PEAK_BYTES,
    MAX_SEGMENT_BYTES,
    SchedulerDiagnosticStore,
    _encoded_size,
    _file_size,
    _has_pending_transition,
    _is_regular_file,
    _StoreReadError,
    _WriteBudget,
)

# Resolution transitions use random UUID4 names, so this slot cannot collide.
COMPACTION_MARKER = "00000000000000000000000000000000.json"
_GROUP_SIZE = 16
_MAX_SOURCES = 8


def _sources(
    store: SchedulerDiagnosticStore, index: dict[str, Any], *, allow_partial: bool = False
) -> list[dict[str, Any]]:
    directory = store.paths["scheduler_diagnostics_history_segments"]
    for bucket, group in groupby(index["segments"], lambda row: (row["first_sequence"] - 1) // _GROUP_SIZE):
        if not allow_partial and (bucket + 1) * _GROUP_SIZE > index["max_sequence"]:
            break
        run = []
        size = 0
        for row in group:
            if row["entry_count"] >= _GROUP_SIZE or row["last_sequence"] > (bucket + 1) * _GROUP_SIZE:
                break
            file_size = _file_size(directory / row["name"])
            if run and (row["first_sequence"] != run[-1]["last_sequence"] + 1 or size + file_size > MAX_SEGMENT_BYTES):
                if len(run) >= 2:
                    return run
                run = []
                size = 0
            run.append(row)
            size += file_size
            if len(run) == _MAX_SOURCES:
                break
        if len(run) >= 2:
            return run
    return []


def compact(
    store: SchedulerDiagnosticStore, mutation_allowed: Callable[[], bool], *, migration_only: bool = False
) -> bool:
    if not _is_regular_file(store.paths["scheduler_diagnostics_metadata"]):
        return False
    with store._writer_lock():
        pending = store.paths["scheduler_diagnostics_pending"]
        if _is_regular_file(pending / COMPACTION_MARKER):
            epoch = store._load_metadata()["epoch"]
            recover_compaction(
                store, store._load_index(epoch), store._new_budget(maintenance=True, mutation_allowed=mutation_allowed)
            )
            return True
        if _has_pending_transition(pending):
            return False
        epoch = store._load_metadata()["epoch"]
        index = store._load_index(epoch)
        # QQTOOLS-COMPAT-0026: include the partial final window until the old index is converted.
        if migration_only and "layout_version" in index:
            return False
        sources = _sources(store, index, allow_partial="layout_version" not in index)
        if not sources:
            if "layout_version" not in index:
                index["layout_version"] = HISTORY_LAYOUT_VERSION
                encoded = persisted_json_bytes({"diagnostics": index})
                if len(encoded) > MAX_HISTORY_INDEX_BYTES:
                    return False
                budget = store._new_budget(maintenance=True, mutation_allowed=mutation_allowed)
                store._write_encoded(store.paths["scheduler_diagnostics_history_index"], encoded, budget)
            return False
        directory = store.paths["scheduler_diagnostics_history_segments"]
        entries = []
        for source in sources:
            segment = store._read_history_entries(source, epoch)
            if _encoded_size(store._envelope("history_segment", epoch, entries=segment)) != source["byte_count"]:
                raise _StoreReadError("store_corrupt")
            entries.extend(segment)
        first, last = entries[0]["sequence"], entries[-1]["sequence"]
        name = f"{first}-{last}.json"
        if (directory / name).exists() or (directory / name).is_symlink():
            raise _StoreReadError("store_corrupt")
        target = store._envelope("history_segment", epoch, entries=entries)
        target_bytes = persisted_json_bytes(target)
        if len(target_bytes) > MAX_SEGMENT_BYTES:
            return False
        # The index format counts compact JSON bytes, independently of physical storage.
        compact_json_size = _encoded_size(target)
        oldest = min((entry["resolved_at"] for entry in entries), key=datetime.fromisoformat)
        descriptor = dict(
            name=name,
            first_sequence=first,
            last_sequence=last,
            entry_count=len(entries),
            byte_count=compact_json_size,
            resolved_at=oldest,
        )
        offset = index["segments"].index(sources[0])
        index["segments"][offset : offset + len(sources)] = [descriptor]
        index["byte_count"] += compact_json_size - sum(s["byte_count"] for s in sources)
        index_record = {"diagnostics": index}
        index_bytes = persisted_json_bytes(index_record)
        index_size = len(index_bytes)
        if index_size > MAX_HISTORY_INDEX_BYTES:
            return False
        marker = store._envelope(
            "pending_compaction",
            epoch,
            sources=[row["name"] for row in sources],
            digest=hashlib.sha256(target_bytes).hexdigest(),
        )
        budget = store._new_budget(maintenance=True, mutation_allowed=mutation_allowed)
        index_path = store.paths["scheduler_diagnostics_history_index"]
        marker_bytes = persisted_json_bytes(marker)
        staged = budget.live_bytes + len(marker_bytes) + len(target_bytes)
        if (
            staged > MAX_LIVE_BYTES
            or staged + index_size > MAX_PHYSICAL_PEAK_BYTES
            or staged + index_size - _file_size(index_path) > MAX_LIVE_BYTES
        ):
            return False
        marker_path = pending / COMPACTION_MARKER
        store._write_encoded(marker_path, marker_bytes, budget)
        store._write_encoded(directory / name, target_bytes, budget)
        store._write_encoded(index_path, index_bytes, budget)
        _cleanup(store, [row["name"] for row in sources], budget)
        return True


def migrate_history(store: SchedulerDiagnosticStore, mutation_allowed: Callable[[], bool]) -> None:
    """Pack every currently eligible history run before steady-state maintenance."""
    while mutation_allowed() and compact(store, mutation_allowed, migration_only=True):
        pass


def _cleanup(store: SchedulerDiagnosticStore, names: Sequence[str], budget: _WriteBudget) -> None:
    directory = store.paths["scheduler_diagnostics_history_segments"]
    for name in names:
        store._unlink(directory / name, budget, final=True)
    fsync_directory(directory)
    pending = store.paths["scheduler_diagnostics_pending"]
    store._unlink(pending / COMPACTION_MARKER, budget, final=True)
    fsync_directory(pending)


def recover_compaction(store: SchedulerDiagnosticStore, index: dict[str, Any], budget: _WriteBudget) -> dict[str, int]:
    marker = store._read_envelope(
        store.paths["scheduler_diagnostics_pending"] / COMPACTION_MARKER,
        kind="pending_compaction",
        epoch=index["epoch"],
        max_bytes=MAX_PENDING_RECORD_BYTES,
    )
    names, digest = marker.get("sources"), marker.get("digest")
    if (
        not isinstance(names, list)
        or not 2 <= len(names) <= _MAX_SOURCES
        or not isinstance(digest, str)
        or not _DIGEST_RE.fullmatch(digest)
    ):
        raise _StoreReadError("pending_record_invalid")
    first = last = 0
    for name in names:
        match = _SEGMENT_NAME_RE.fullmatch(name) if isinstance(name, str) else None
        if match is None:
            raise _StoreReadError("pending_record_invalid")
        start, end = map(int, match.groups())
        if end < start or (last and start != last + 1):
            raise _StoreReadError("pending_record_invalid")
        first, last = first or start, end
    if last - first >= _GROUP_SIZE:
        raise _StoreReadError("pending_record_invalid")
    target = f"{first}-{last}.json"
    indexed = {s["name"]: s for s in index["segments"]}
    if target in indexed and all(name not in indexed for name in names):
        rows = store._read_history_entries(indexed[target], index["epoch"])
        obsolete = names
    elif target not in indexed and all(name in indexed for name in names):
        rows = [row for name in names for row in store._read_history_entries(indexed[name], index["epoch"])]
        obsolete = [target]
    else:
        raise _StoreReadError("pending_history_mismatch")
    encoded = persisted_json_bytes(store._envelope("history_segment", index["epoch"], entries=rows))
    if hashlib.sha256(encoded).hexdigest() != digest:
        raise _StoreReadError("pending_history_mismatch")
    # A preceding replace may have raised after rename but before directory fsync.
    # Make the observed commit point durable before discarding the other layout.
    fsync_directory(store.paths["scheduler_diagnostics_history_index"].parent)
    _cleanup(store, obsolete, budget)
    return {"recovered": 1, "discarded": 0}
