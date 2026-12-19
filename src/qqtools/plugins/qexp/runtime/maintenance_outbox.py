"""Durable per-project descriptors for bounded maintenance work."""

from __future__ import annotations

import hashlib
import json
import random
import uuid
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from .directory_capture import read_directory_entry
from .locks import exclusive
from .project_activation import project_activation_transaction
from .project_format import project_id
from .records import new_id, utc_now, validate_identifier
from .store import (
    atomic_replace,
    atomic_replace_encoded_json,
    check_mutation_fence,
    json_encoded_size,
    read_json_limited,
    require_json_size,
    sync_directory_fenced,
)


class _Unchanged(Enum):
    VALUE = "unchanged"


DESCRIPTOR_SCHEMA_VERSION = 1
DESCRIPTOR_MAX_BYTES = 64 * 1024
_QUEUE_SLOT_SCHEMA_VERSION = 1
_QUEUE_SLOT_MAX_BYTES = DESCRIPTOR_MAX_BYTES + 4096
_QUEUE_STATE_MAX_BYTES = 512 * 1024
_ACTIVE_STATES = frozenset({"prepared", "pending", "running", "waiting"})
_TERMINAL_STATES = frozenset({"completed", "intervention", "superseded"})
_IDENTITY_FIELDS = frozenset({"project_id", "kind", "target_id", "work_generation"})
_RECORD_FIELDS = frozenset(
    {
        "schema_version",
        "identity",
        "queue_position",
        "progress_revision",
        "phase",
        "cursor",
        "state",
        "due_at",
        "retry_count",
        "created_at",
        "updated_at",
        "meaningful_progress_at",
        "failure",
        "retirement_proof",
    }
)

# Process-local cache fenced on (queue_epoch, selection_revision) for idle/delayed polls.
_SELECT_CACHE: dict[Path, tuple[str, int, str | None, bool]] = {}


def maintenance_root(cfg: object) -> Path:
    return Path(cfg.shared_root) / "operations" / "maintenance-v1"


def _active_root(cfg: object) -> Path:
    return maintenance_root(cfg) / "active"


def _retired_root(cfg: object) -> Path:
    return maintenance_root(cfg) / "retired"


def _index_root(cfg: object) -> Path:
    return maintenance_root(cfg) / "index"


def _state_path(cfg: object) -> Path:
    return maintenance_root(cfg) / "queue.json"


def _slot_root(cfg: object) -> Path:
    return maintenance_root(cfg) / "queue" / "slots"


def _slot_path(cfg: object, queue_position: int) -> Path:
    return _slot_root(cfg) / f"{queue_position:020d}.json"


def _legacy_queue_index_path(cfg: object) -> Path:
    return maintenance_root(cfg) / "queue-index.sqlite3"


def _target_index_path(cfg: object, kind: str, target_id: str) -> Path:
    identity = {"project_id": project_id(Path(cfg.shared_root)), "kind": kind, "target_id": target_id}
    return maintenance_root(cfg) / "targets" / f"{_identity_key(identity)}.json"


def _lock_path(cfg: object) -> Path:
    return Path(cfg.shared_root) / "locks" / "maintenance-outbox-v1.lock"


def _identity(cfg: object, kind: str, target_id: str, work_generation: str) -> dict[str, str]:
    if not isinstance(kind, str) or not kind or len(kind) > 32 or not kind.replace("_", "").isalnum():
        raise ValueError("maintenance kind is invalid.")
    validate_identifier(target_id, "maintenance target_id")
    validate_identifier(work_generation, "maintenance work_generation")
    return {
        "project_id": project_id(Path(cfg.shared_root)),
        "kind": kind,
        "target_id": target_id,
        "work_generation": work_generation,
    }


def _identity_key(identity: dict[str, str]) -> str:
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _activation_reason(identity: dict[str, str], progress_revision: int) -> str:
    return f"mw:{_identity_key(identity)}:{progress_revision}"


def _read_record(path: Path, identity: dict[str, str]) -> dict[str, Any]:
    record = read_json_limited(path, max_bytes=DESCRIPTOR_MAX_BYTES, record_type="maintenance_descriptor")
    return _validate_record(record, identity)


def _validate_record(record: object, identity: dict[str, str]) -> dict[str, Any]:
    if type(record) is not dict or set(record) != _RECORD_FIELDS:
        raise ValueError("maintenance descriptor has missing or unknown fields.")
    if record.get("schema_version") != DESCRIPTOR_SCHEMA_VERSION or record.get("identity") != identity:
        raise ValueError("maintenance descriptor identity or schema is invalid.")
    if type(record.get("queue_position")) is not int or record["queue_position"] <= 0:
        raise ValueError("maintenance descriptor queue position is invalid.")
    if type(record.get("progress_revision")) is not int or record["progress_revision"] <= 0:
        raise ValueError("maintenance descriptor progress revision is invalid.")
    if record.get("state") not in _ACTIVE_STATES | _TERMINAL_STATES:
        raise ValueError("maintenance descriptor state is invalid.")
    if not isinstance(record.get("phase"), str) or not isinstance(record.get("cursor"), dict):
        raise ValueError("maintenance descriptor progress is invalid.")
    if type(record.get("retry_count")) is not int or record["retry_count"] < 0:
        raise ValueError("maintenance descriptor retry count is invalid.")
    if record.get("failure") is not None and type(record["failure"]) is not dict:
        raise ValueError("maintenance descriptor failure evidence is invalid.")
    if record.get("retirement_proof") is not None and type(record["retirement_proof"]) is not dict:
        raise ValueError("maintenance descriptor retirement proof is invalid.")
    return record


def _read_slot(cfg: object, queue_position: int) -> dict[str, Any] | None:
    try:
        value = read_json_limited(
            _slot_path(cfg, queue_position),
            max_bytes=_QUEUE_SLOT_MAX_BYTES,
            record_type="maintenance_queue_slot",
        )
    except FileNotFoundError:
        return None
    slot = value.get("maintenance_queue_slot") if type(value) is dict else None
    if type(slot) is not dict or set(slot) != {
        "schema_version",
        "identity",
        "queue_position",
        "filename",
        "initial_record",
    }:
        raise ValueError("maintenance queue slot has missing or unknown fields.")
    if slot.get("schema_version") != _QUEUE_SLOT_SCHEMA_VERSION:
        raise ValueError("maintenance queue slot schema is unsupported.")
    identity = slot.get("identity")
    if type(identity) is not dict or set(identity) != _IDENTITY_FIELDS:
        raise ValueError("maintenance queue slot identity is invalid.")
    if type(slot.get("queue_position")) is not int or slot["queue_position"] != queue_position:
        raise ValueError("maintenance queue slot position is invalid.")
    filename = slot.get("filename")
    if not isinstance(filename, str) or Path(filename).name != filename:
        raise ValueError("maintenance queue slot filename is invalid.")
    initial_record = _validate_record(slot.get("initial_record"), identity)
    if initial_record.get("queue_position") != queue_position:
        raise ValueError("maintenance queue slot record position is invalid.")
    return slot


def _write_slot(cfg: object, record: dict[str, Any], filename: str) -> None:
    queue_position = record["queue_position"]
    path = _slot_path(cfg, queue_position)
    if path.exists():
        slot = _read_slot(cfg, queue_position)
        if slot is None or slot["identity"] != record["identity"] or slot["filename"] != filename:
            raise ValueError("maintenance queue position is already owned by another descriptor.")
        return
    check_mutation_fence(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    slot = {
        "maintenance_queue_slot": {
            "schema_version": _QUEUE_SLOT_SCHEMA_VERSION,
            "identity": record["identity"],
            "queue_position": queue_position,
            "filename": filename,
            "initial_record": record,
        }
    }
    require_json_size(slot, max_bytes=_QUEUE_SLOT_MAX_BYTES, record_type="maintenance_queue_slot")
    atomic_replace(path, slot)


def _write_record(path: Path, record: dict[str, Any]) -> None:
    require_json_size(record, max_bytes=DESCRIPTOR_MAX_BYTES, record_type="maintenance_descriptor")
    atomic_replace(path, record)


def _unlink_durable(path: Path) -> None:
    try:
        check_mutation_fence(path)
        path.unlink()
    except FileNotFoundError:
        return
    sync_directory_fenced(path.parent)


def _retire_legacy_sqlite_locked(cfg: object) -> None:
    """Remove retired queue-index.sqlite3 files under the outbox lock (L2 cutover)."""
    base = _legacy_queue_index_path(cfg)
    for suffix in ("", "-journal", "-wal", "-shm"):
        candidate = base.with_name(base.name + suffix)
        if candidate.exists():
            _unlink_durable(candidate)


def _default_queue_state() -> dict[str, Any]:
    return {
        "queue_epoch": uuid.uuid4().hex,
        "next_position": 1,
        "revision": 0,
        "selection_revision": 0,
        "slot_version": _QUEUE_SLOT_SCHEMA_VERSION,
        "cursor_position": 0,
        "cycle_remaining": 0,
        "cycle_min_due": None,
        "active_slots": {},
    }


def _parse_utc(value: object) -> datetime | None:
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00")) if isinstance(value, str) else None
    except ValueError:
        return None
    return parsed if parsed is not None and parsed.tzinfo is not None else None


def _effective_slot_due(
    entry: dict[str, Any], now: datetime, local_eligibility: Mapping[str, Any] | None = None
) -> tuple[datetime | None, bool]:
    """Return (effective_due_dt, is_locally_deferred); unknown metadata fails closed as (None, False)."""
    slot_due = _parse_utc(entry.get("due_at"))
    if "state" not in entry or slot_due is None:
        return (None, False)
    raw = local_eligibility.get(_identity_key(entry["identity"])) if local_eligibility else None
    revisit = _parse_utc(raw.get("revisit_at") if isinstance(raw, Mapping) else raw)
    return (max(slot_due, revisit), True) if revisit is not None and revisit > now else (slot_due, False)


def _iter_local_order(local_order: Sequence[tuple[int, str | None] | list[Any]] | None) -> list[tuple[int, Any]]:
    return [
        (item[0], item[1])
        for item in (local_order if isinstance(local_order, (list, tuple)) else ())
        if isinstance(item, (list, tuple)) and len(item) == 2 and type(item[0]) is int
    ]


def _refresh_local_order(
    active_slots: dict[str, dict[str, Any]],
    eligible_ready: list[int],
    local_order: Sequence[tuple[int, str | None] | list[Any]] | None,
) -> list[list[Any]]:
    """Keep eligible (or all active when none are eligible) entries with unchanged due_at; append new eligible at tail."""
    eligible_set = set(eligible_ready) if eligible_ready else None
    ordered = {
        pos: saved_due
        for pos, saved_due in _iter_local_order(local_order)
        if (eligible_set is None or pos in eligible_set)
        and (slot := active_slots.get(str(pos))) is not None
        and slot.get("due_at") == saved_due
    }
    for pos in eligible_ready:
        ordered.setdefault(pos, active_slots[str(pos)].get("due_at"))
    return [[pos, due] for pos, due in ordered.items()]


def rotate_local_order(
    local_order: Sequence[tuple[int, str | None] | list[Any]] | None,
    position: int,
    due_at: str | None,
    *,
    active_positions: set[int] | frozenset[int] | None = None,
) -> list[list[Any]]:
    """Move position to tail of local_order with its post-step due_at."""
    updated = [
        [pos, due]
        for pos, due in _iter_local_order(local_order)
        if pos != position and (active_positions is None or pos in active_positions)
    ]
    if active_positions is None or position in active_positions:
        updated.append([position, due_at])
    return updated


def _slot_entry(
    identity: dict[str, str],
    filename: str,
    *,
    state: str | None = None,
    due_at: str | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {"identity": identity, "filename": filename}
    if state in _ACTIVE_STATES:
        entry["state"] = state
    if isinstance(due_at, str):
        entry["due_at"] = due_at
    return entry


def _validate_active_slots(active_slots: object) -> dict[str, dict[str, Any]]:
    if type(active_slots) is not dict:
        raise ValueError("maintenance queue active_slots is invalid.")
    normalized: dict[str, dict[str, Any]] = {}
    for pos_key, entry in active_slots.items():
        if not isinstance(pos_key, str) or not pos_key.isdigit() or int(pos_key) <= 0:
            raise ValueError("maintenance queue active_slots key is invalid.")
        if type(entry) is not dict:
            raise ValueError("maintenance queue active_slots entry is invalid.")
        identity = entry.get("identity")
        filename = entry.get("filename")
        if type(identity) is not dict or set(identity) != _IDENTITY_FIELDS:
            raise ValueError("maintenance queue active_slots identity is invalid.")
        if not isinstance(filename, str) or Path(filename).name != filename:
            raise ValueError("maintenance queue active_slots filename is invalid.")
        slot_state = entry.get("state")
        if slot_state is not None and slot_state not in _ACTIVE_STATES:
            raise ValueError("maintenance queue active_slots state is invalid.")
        slot_due_at = entry.get("due_at")
        if slot_due_at is not None and not isinstance(slot_due_at, str):
            raise ValueError("maintenance queue active_slots due_at is invalid.")
        normalized[pos_key] = _slot_entry(identity, filename, state=slot_state, due_at=slot_due_at)
    return normalized


def _reset_pass(state: dict[str, Any]) -> None:
    state.pop("pass_revision", None)
    state.update(cursor_position=0, cycle_remaining=0, cycle_min_due=None)


def _refresh_ready_order(state: dict[str, Any], now: datetime) -> None:
    """Keep waiting peers ahead of arrivals, including through metadata invalidation."""
    ready = {}
    for key, entry in state["active_slots"].items():
        due = _parse_utc(entry.get("due_at"))
        if "state" not in entry or due is None or due <= now:
            ready[int(key)] = due or now
    order = []
    hints = state.get("ready_order")
    if isinstance(hints, list):
        for position in hints:
            if type(position) is int and position in ready:
                order.append(position)
                del ready[position]
    order.extend(sorted(ready, key=lambda position: (ready[position], position)))
    state["ready_order"] = order
    if (
        order
        or not state["active_slots"]
        or type(state.get("pass_revision")) is not int
        or state["pass_revision"] != state["selection_revision"]
    ):
        _reset_pass(state)


def _check_queue_capacity(state: dict[str, Any]) -> None:
    legacy = {key: value for key, value in state.items() if key not in {"ready_order", "pass_revision"}}
    require_json_size({"maintenance_queue": legacy}, max_bytes=_QUEUE_STATE_MAX_BYTES, record_type="maintenance_queue")


def _write_queue_state_locked(cfg: object, state: dict[str, Any]) -> None:
    _refresh_ready_order(state, datetime.now(timezone.utc))
    # Legacy consumers must start a fresh pass. Keeping their counters neutral
    # also prevents a partial scan from increasing the old writer's envelope.
    persisted = state
    if "pass_revision" in state:
        persisted = {
            **state,
            "verified_prefix": [state["cursor_position"], state["cycle_remaining"], state["cycle_min_due"]],
            "cursor_position": 0,
            "cycle_remaining": 0,
            "cycle_min_due": None,
        }
    payload = {"maintenance_queue": persisted}
    if json_encoded_size(payload) <= _QUEUE_STATE_MAX_BYTES:
        atomic_replace(_state_path(cfg), payload)
    else:
        # Only admission increases membership. Existing members must still
        # be able to update timestamps and revision widths at capacity.
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        if len(encoded) > _QUEUE_STATE_MAX_BYTES:
            require_json_size(payload, max_bytes=_QUEUE_STATE_MAX_BYTES, record_type="maintenance_queue")
        atomic_replace_encoded_json(_state_path(cfg), encoded)
    _SELECT_CACHE.pop(Path(cfg.shared_root), None)


def _reconstruct_queue_state_locked(
    cfg: object, *, base_next_position: int = 1, base_revision: int = 0
) -> dict[str, Any]:
    """Rebuild queue.json active_slots from authoritative queue/slots/, active/, and index/."""
    state = _default_queue_state()
    state["next_position"] = max(1, base_next_position)
    state["revision"] = max(0, base_revision)
    state["selection_revision"] = max(1, base_revision + 1)

    slot_dir = _slot_root(cfg)
    if slot_dir.is_dir():
        for entry in sorted(slot_dir.iterdir(), key=lambda p: p.name):
            if not entry.name.endswith(".json") or not entry.name[:-5].isdigit():
                continue
            position = int(entry.name[:-5])
            slot = _read_slot(cfg, position)
            if slot is None:
                continue
            identity = slot["identity"]
            key = _identity_key(identity)
            index_path = _index_root(cfg) / f"{key}.json"
            try:
                index = read_json_limited(index_path, max_bytes=4096, record_type="maintenance_index")
            except FileNotFoundError:
                index = None
            if index is not None and (
                index.get("identity") != identity or index.get("location") not in {"active", "retired"}
            ):
                raise ValueError("maintenance descriptor index is invalid during queue reconstruction.")
            if index is not None and index["location"] == "retired":
                _unlink_durable(entry)
                state["next_position"] = max(state["next_position"], position + 1)
                continue
            filename = index["filename"] if index is not None else slot["filename"]
            if not isinstance(filename, str) or Path(filename).name != filename:
                raise ValueError("maintenance descriptor filename is invalid during queue reconstruction.")
            active_path = _active_root(cfg) / filename
            if active_path.exists():
                record = _read_record(active_path, identity)
            elif index is not None:
                _intervene_lost_progress(
                    cfg, state, identity, index_path, filename, slot["initial_record"], persist=False
                )
                state["next_position"] = max(state["next_position"], position + 1)
                continue
            else:
                record = slot["initial_record"]
                _write_record(active_path, record)
            if record["queue_position"] != position:
                raise ValueError("maintenance descriptor queue position is invalid during reconstruction.")
            check_mutation_fence(_index_root(cfg))
            _index_root(cfg).mkdir(parents=True, exist_ok=True)
            atomic_replace(index_path, {"identity": identity, "location": "active", "filename": filename})
            state["active_slots"][str(position)] = _slot_entry(
                identity,
                filename,
                state=record["state"],
                due_at=record["due_at"],
            )
            state["next_position"] = max(state["next_position"], position + 1)

    active_dir = _active_root(cfg)
    if active_dir.is_dir():
        for entry in sorted(active_dir.iterdir(), key=lambda p: p.name):
            if not entry.name.endswith(".json"):
                continue
            try:
                raw = read_json_limited(entry, max_bytes=DESCRIPTOR_MAX_BYTES, record_type="maintenance_descriptor")
            except FileNotFoundError:
                continue
            identity = raw.get("identity") if type(raw) is dict else None
            if type(identity) is not dict:
                raise ValueError("maintenance descriptor identity is invalid during queue reconstruction.")
            record = _read_record(entry, identity)
            key = _identity_key(identity)
            index_path = _index_root(cfg) / f"{key}.json"
            try:
                index = read_json_limited(index_path, max_bytes=4096, record_type="maintenance_index")
            except FileNotFoundError:
                index = None
            if index is not None and (
                index.get("identity") != identity or index.get("location") not in {"active", "retired"}
            ):
                raise ValueError("maintenance descriptor index is invalid during queue reconstruction.")
            if index is not None and index["location"] == "retired":
                _unlink_durable(entry)
                continue
            if index is None:
                check_mutation_fence(_index_root(cfg))
                _index_root(cfg).mkdir(parents=True, exist_ok=True)
                atomic_replace(index_path, {"identity": identity, "location": "active", "filename": entry.name})
            _write_slot(cfg, record, entry.name)
            position = record["queue_position"]
            state["active_slots"][str(position)] = _slot_entry(
                identity,
                entry.name,
                state=record["state"],
                due_at=record["due_at"],
            )
            state["next_position"] = max(state["next_position"], position + 1)

    _retire_legacy_sqlite_locked(cfg)
    _write_queue_state_locked(cfg, state)
    return state


def _load_queue_state_locked(cfg: object) -> dict[str, Any]:
    """Load authoritative queue.json under the outbox lock, adopting legacy or corrupt roots on demand."""
    _retire_legacy_sqlite_locked(cfg)
    try:
        value = read_json_limited(_state_path(cfg), max_bytes=_QUEUE_STATE_MAX_BYTES, record_type="maintenance_queue")
    except FileNotFoundError:
        if _slot_root(cfg).is_dir() or _active_root(cfg).is_dir():
            return _reconstruct_queue_state_locked(cfg)
        return _default_queue_state()
    except (json.JSONDecodeError, ValueError):
        return _reconstruct_queue_state_locked(cfg)
    raw = value.get("maintenance_queue") if type(value) is dict else None
    if (
        type(raw) is not dict
        or type(raw.get("next_position")) is not int
        or raw["next_position"] <= 0
        or type(raw.get("revision")) is not int
        or raw["revision"] < 0
        or raw.get("slot_version", 0) not in {0, _QUEUE_SLOT_SCHEMA_VERSION}
    ):
        return _reconstruct_queue_state_locked(cfg)
    if "active_slots" not in raw:
        return _reconstruct_queue_state_locked(
            cfg,
            base_next_position=raw["next_position"],
            base_revision=raw["revision"],
        )
    try:
        active_slots = _validate_active_slots(raw["active_slots"])
    except ValueError:
        return _reconstruct_queue_state_locked(
            cfg,
            base_next_position=raw["next_position"],
            base_revision=raw["revision"],
        )
    queue_epoch = raw.get("queue_epoch")
    if not isinstance(queue_epoch, str) or not queue_epoch:
        queue_epoch = uuid.uuid4().hex
        raw.pop("pass_revision", None)
    prefix = raw.get("verified_prefix")
    if isinstance(prefix, list) and len(prefix) == 3:
        cursor_position, cycle_remaining, cycle_min_due = prefix
    else:
        cursor_position, cycle_remaining, cycle_min_due = 0, 0, None
        raw.pop("pass_revision", None)
    selection_revision = raw.get("selection_revision", raw["revision"])
    if type(selection_revision) is not int or selection_revision < 0:
        return _reconstruct_queue_state_locked(
            cfg,
            base_next_position=raw["next_position"],
            base_revision=raw["revision"],
        )
    state = {
        "queue_epoch": queue_epoch,
        "next_position": raw["next_position"],
        "revision": raw["revision"],
        "selection_revision": selection_revision,
        "slot_version": raw.get("slot_version", _QUEUE_SLOT_SCHEMA_VERSION),
        "cursor_position": cursor_position,
        "cycle_remaining": cycle_remaining,
        "cycle_min_due": cycle_min_due,
        "active_slots": active_slots,
        "ready_order": raw.get("ready_order"),
        "pass_revision": raw.get("pass_revision"),
    }
    hints = state["ready_order"]
    if (
        not isinstance(hints, list)
        or any(type(pos) is not int or str(pos) not in active_slots for pos in hints)
        or len(set(hints)) != len(hints)
    ):
        state["ready_order"] = []
        _reset_pass(state)
    if (
        type(cursor_position) is not int
        or cursor_position < 0
        or type(cycle_remaining) is not int
        or cycle_remaining < 0
        or (cycle_min_due is not None and not isinstance(cycle_min_due, str))
    ):
        _reset_pass(state)
    return state


def _queue_remove_locked(cfg: object, state: dict[str, Any], position: int, *, persist: bool = True) -> None:
    removed = state["active_slots"].pop(str(position), None)
    if removed is not None:
        state["selection_revision"] += 1
        state["cycle_remaining"] = 0
        state["cycle_min_due"] = None
        if persist:
            _write_queue_state_locked(cfg, state)


def _adopt_retirement(
    cfg: object,
    state: dict[str, Any],
    identity: dict[str, str],
    index_path: Path,
    active_filename: str,
) -> dict[str, Any] | None:
    """Finish a terminal descriptor commit interrupted before its index flip."""
    retired_path = _retired_root(cfg) / f"{_identity_key(identity)}.json"
    try:
        record = _read_record(retired_path, identity)
    except FileNotFoundError:
        return None
    if record["state"] not in _TERMINAL_STATES:
        raise ValueError("maintenance retirement proof is not terminal.")
    atomic_replace(
        index_path,
        {"identity": identity, "location": "retired", "filename": retired_path.name},
    )
    _unlink_durable(_active_root(cfg) / active_filename)
    _unlink_durable(_slot_path(cfg, record["queue_position"]))
    _queue_remove_locked(cfg, state, record["queue_position"])
    return record


def _intervene_lost_progress(
    cfg: object,
    state: dict[str, Any],
    identity: dict[str, str],
    index_path: Path,
    filename: str,
    initial_record: dict[str, Any],
    *,
    persist: bool = True,
) -> dict[str, Any]:
    """Fail closed when a committed active descriptor loses its latest cursor."""
    record = dict(initial_record)
    now = utc_now()
    record.update(
        {
            "state": "intervention",
            "progress_revision": record["progress_revision"] + 1,
            "updated_at": now,
            "meaningful_progress_at": now,
            "failure": {"code": "maintenance_progress_lost", "type": "Intervention"},
            "retirement_proof": {"code": "maintenance_progress_lost"},
        }
    )
    retired_path = _retired_root(cfg) / f"{_identity_key(identity)}.json"
    _write_record(retired_path, record)
    atomic_replace(
        index_path,
        {"identity": identity, "location": "retired", "filename": retired_path.name},
    )
    _unlink_durable(_slot_path(cfg, record["queue_position"]))
    _queue_remove_locked(cfg, state, record["queue_position"], persist=persist)
    return record


def _find_unindexed_slot_for_identity(cfg: object, identity: dict[str, str]) -> dict[str, Any] | None:
    slot_dir = _slot_root(cfg)
    if not slot_dir.is_dir():
        return None
    for entry in sorted(slot_dir.iterdir(), key=lambda p: p.name):
        if not entry.name.endswith(".json") or not entry.name[:-5].isdigit():
            continue
        slot = _read_slot(cfg, int(entry.name[:-5]))
        if slot is not None and slot["identity"] == identity:
            return slot
    return None


def _commit_queue_slot(
    cfg: object,
    state: dict[str, Any],
    record: dict[str, Any],
    filename: str,
) -> None:
    """Persist the active-slot registration in queue.json after its immutable slot file is durable."""
    # utc_now() has second precision. A new slot must not jump ahead of a
    # retry which matured earlier in that same second.
    _refresh_ready_order(state, datetime.now(timezone.utc))
    _register_queue_slot(state, record, filename)
    _write_queue_state_locked(cfg, state)


def _register_queue_slot(state: dict[str, Any], record: dict[str, Any], filename: str) -> None:
    position = record["queue_position"]
    pos_key = str(position)
    existing = state["active_slots"].get(pos_key)
    if existing is not None and (existing["identity"] != record["identity"] or existing["filename"] != filename):
        raise ValueError("maintenance queue position is already owned by another descriptor.")
    state["active_slots"][pos_key] = _slot_entry(
        record["identity"],
        filename,
        state=record["state"],
        due_at=record["due_at"],
    )
    state["next_position"] = max(state["next_position"], position + 1)
    state["revision"] += 1
    state["selection_revision"] += 1
    _reset_pass(state)


def prepare_work(
    cfg: object,
    *,
    kind: str,
    target_id: str,
    work_generation: str,
    phase: str = "pending",
    cursor: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Durably write discoverable prepare evidence before the authoritative mutation."""
    identity = _identity(cfg, kind, target_id, work_generation)
    with exclusive(_lock_path(cfg)):
        return _prepare_locked(cfg, identity, phase=phase, cursor=cursor)


def _recover_queued_prepare(
    cfg: object,
    state: dict[str, Any],
    identity: dict[str, str],
    index_path: Path,
) -> dict[str, Any] | None:
    slot: dict[str, Any] | None = None
    for pos_key, entry in sorted(state["active_slots"].items(), key=lambda item: int(item[0])):
        if entry["identity"] == identity:
            slot = _read_slot(cfg, int(pos_key))
            if slot is None:
                raise RuntimeError("active maintenance descriptor and recovery evidence are missing.")
            break
    if slot is None:
        slot = _find_unindexed_slot_for_identity(cfg, identity)
    if slot is None:
        return None
    record = slot["initial_record"]
    filename = slot["filename"]
    _commit_queue_slot(cfg, state, record, filename)
    active_path = _active_root(cfg) / filename
    if not active_path.exists():
        _write_record(active_path, record)
    check_mutation_fence(_index_root(cfg))
    _index_root(cfg).mkdir(parents=True, exist_ok=True)
    atomic_replace(index_path, {"identity": identity, "location": "active", "filename": filename})
    return _read_record(active_path, identity)


def _prepare_locked(
    cfg: object,
    identity: dict[str, str],
    *,
    phase: str,
    cursor: dict[str, Any] | None,
) -> dict[str, Any]:
    state = _load_queue_state_locked(cfg)
    now = utc_now()
    key = _identity_key(identity)
    index_path = _index_root(cfg) / f"{key}.json"
    try:
        index = read_json_limited(index_path, max_bytes=4096, record_type="maintenance_index")
    except FileNotFoundError:
        index = None
    if index is not None:
        if index.get("identity") != identity or index.get("location") not in {"active", "retired"}:
            raise ValueError("maintenance descriptor index is invalid.")
        base = _active_root(cfg) if index["location"] == "active" else _retired_root(cfg)
        filename = index.get("filename")
        if not isinstance(filename, str) or Path(filename).name != filename:
            raise ValueError("maintenance descriptor index filename is invalid.")
        path = base / filename
        if index["location"] == "retired":
            return _read_record(path, identity)
        adopted = _adopt_retirement(cfg, state, identity, index_path, filename)
        if adopted is not None:
            return adopted
        if path.exists():
            record = _read_record(path, identity)
            _write_slot(cfg, record, filename)
            if str(record["queue_position"]) not in state["active_slots"]:
                _commit_queue_slot(cfg, state, record, filename)
            return record
        position_text = filename.partition("-")[0]
        if not position_text.isdigit():
            raise ValueError("maintenance descriptor queue filename is invalid.")
        position = int(position_text)
        slot = _read_slot(cfg, position)
        if slot is not None and (slot["identity"] != identity or slot["filename"] != filename):
            raise ValueError("maintenance queue slot does not match its descriptor index.")
        if slot is None:
            raise RuntimeError("active maintenance descriptor and recovery evidence are missing.")
        return _intervene_lost_progress(cfg, state, identity, index_path, filename, slot["initial_record"])

    retired = _retired_root(cfg) / f"{key}.json"
    if retired.exists():
        return _read_record(retired, identity)
    queued_record = _recover_queued_prepare(cfg, state, identity, index_path)
    if queued_record is not None:
        return queued_record

    position = state["next_position"]
    record = _new_record(identity, position, now, phase, cursor)
    filename = f"{position:020d}-{key}.json"
    require_json_size(record, max_bytes=DESCRIPTOR_MAX_BYTES, record_type="maintenance_descriptor")
    require_json_size(
        {
            "maintenance_queue_slot": {
                "schema_version": _QUEUE_SLOT_SCHEMA_VERSION,
                "identity": identity,
                "queue_position": position,
                "filename": filename,
                "initial_record": record,
            }
        },
        max_bytes=_QUEUE_SLOT_MAX_BYTES,
        record_type="maintenance_queue_slot",
    )
    prospective = {**state, "active_slots": state["active_slots"].copy()}
    _register_queue_slot(prospective, record, filename)
    _check_queue_capacity(prospective)
    check_mutation_fence(_index_root(cfg))
    _index_root(cfg).mkdir(parents=True, exist_ok=True)
    # Persist immutable slot first so interrupted prepare recovers at this exact position.
    _write_slot(cfg, record, filename)
    _commit_queue_slot(cfg, state, record, filename)
    _write_record(_active_root(cfg) / filename, record)
    atomic_replace(index_path, {"identity": identity, "location": "active", "filename": filename})
    return record


def _new_record(
    identity: dict[str, str],
    position: int,
    now: str,
    phase: str,
    cursor: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "schema_version": DESCRIPTOR_SCHEMA_VERSION,
        "identity": identity,
        "queue_position": position,
        "progress_revision": 1,
        "phase": phase,
        "cursor": dict(cursor or {}),
        "state": "prepared",
        "due_at": now,
        "retry_count": 0,
        "created_at": now,
        "updated_at": now,
        "meaningful_progress_at": now,
        "failure": None,
        "retirement_proof": None,
    }


def prepare_target_work(
    cfg: object,
    *,
    kind: str,
    target_id: str,
    phase: str = "projection",
    cursor: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Attach to active target work or allocate one durable new generation."""
    target_identity = _identity(cfg, kind, target_id, "target-generation-placeholder")
    target_path = _target_index_path(cfg, kind, target_id)
    with exclusive(_lock_path(cfg)):
        try:
            pointer = read_json_limited(target_path, max_bytes=4096, record_type="maintenance_target")
        except FileNotFoundError:
            pointer = None
        if pointer is not None:
            generation = pointer.get("work_generation")
            if not isinstance(generation, str):
                raise ValueError("maintenance target generation is invalid.")
            identity = {**target_identity, "work_generation": generation}
            try:
                index = read_json_limited(
                    _index_root(cfg) / f"{_identity_key(identity)}.json",
                    max_bytes=4096,
                    record_type="maintenance_index",
                )
                if (
                    index.get("identity") != identity
                    or index.get("location") not in {"active", "retired"}
                    or not isinstance(index.get("filename"), str)
                    or Path(index["filename"]).name != index["filename"]
                ):
                    raise ValueError("maintenance descriptor index is invalid.")
                if index["location"] == "active":
                    record_path = _active_root(cfg) / index["filename"]
                    if record_path.exists():
                        record = _read_record(record_path, identity)
                        if record["state"] not in _TERMINAL_STATES:
                            return record
                    else:
                        return _prepare_locked(cfg, identity, phase=phase, cursor=cursor)
                else:
                    _read_record(_retired_root(cfg) / index["filename"], identity)
            except FileNotFoundError:
                if pointer is not None:
                    return _prepare_locked(cfg, identity, phase=phase, cursor=cursor)
        generation = new_id()
        identity = {**target_identity, "work_generation": generation}
        check_mutation_fence(target_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_replace(target_path, {"work_generation": generation})
        return _prepare_locked(cfg, identity, phase=phase, cursor=cursor)


def read_work(
    cfg: object,
    *,
    kind: str,
    target_id: str,
    work_generation: str,
) -> dict[str, Any] | None:
    """Read one descriptor by its complete identity."""
    identity = _identity(cfg, kind, target_id, work_generation)
    try:
        with exclusive(_lock_path(cfg)):
            index_path = _index_root(cfg) / f"{_identity_key(identity)}.json"
            index = read_json_limited(index_path, max_bytes=4096, record_type="maintenance_index")
            if index.get("identity") != identity or index.get("location") not in {"active", "retired"}:
                raise ValueError("maintenance descriptor index is invalid.")
            base = _active_root(cfg) if index["location"] == "active" else _retired_root(cfg)
            filename = index.get("filename")
            if not isinstance(filename, str) or Path(filename).name != filename:
                raise ValueError("maintenance descriptor index filename is invalid.")
            if index["location"] == "active":
                state = _load_queue_state_locked(cfg)
                adopted = _adopt_retirement(cfg, state, identity, index_path, filename)
                if adopted is not None:
                    return adopted
            return _read_record(base / filename, identity)
    except FileNotFoundError:
        return None


def _change_work(
    cfg: object,
    record: dict[str, Any],
    *,
    state: str | None = None,
    phase: str | None = None,
    cursor: dict[str, Any] | None = None,
    due_at: str | None = None,
    retry_count: int | None = None,
    failure: dict[str, Any] | None | _Unchanged = _Unchanged.VALUE,
    retirement_proof: dict[str, Any] | None = None,
    meaningful_progress: bool = False,
    progress_at: str | None = None,
    queue_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    identity = record["identity"]
    if state is not None:
        if state not in _ACTIVE_STATES | _TERMINAL_STATES:
            raise ValueError("maintenance descriptor state is invalid.")
        record["state"] = state
    if phase is not None:
        record["phase"] = phase
    if cursor is not None:
        record["cursor"] = dict(cursor)
    if due_at is not None:
        record["due_at"] = due_at
    if retry_count is not None:
        record["retry_count"] = retry_count
    if failure is not _Unchanged.VALUE:
        record["failure"] = dict(failure) if failure is not None else None
    if retirement_proof is not None:
        record["retirement_proof"] = dict(retirement_proof)
    now = utc_now()
    record["progress_revision"] += 1
    record["updated_at"] = now
    if meaningful_progress:
        record["meaningful_progress_at"] = progress_at or now
    key = _identity_key(identity)
    index_path = _index_root(cfg) / f"{key}.json"
    index = read_json_limited(index_path, max_bytes=4096, record_type="maintenance_index")
    current_base = _active_root(cfg) if index.get("location") == "active" else _retired_root(cfg)
    old_path = current_base / index["filename"]
    q_state = queue_state if queue_state is not None else _load_queue_state_locked(cfg)
    if record["state"] in _TERMINAL_STATES:
        check_mutation_fence(_retired_root(cfg))
        _retired_root(cfg).mkdir(parents=True, exist_ok=True)
        new_path = _retired_root(cfg) / f"{key}.json"
        _write_record(new_path, record)
        index = {"identity": identity, "location": "retired", "filename": new_path.name}
        atomic_replace(index_path, index)
        if current_base == _active_root(cfg):
            _unlink_durable(old_path)
        _unlink_durable(_slot_path(cfg, record["queue_position"]))
        q_state["active_slots"].pop(str(record["queue_position"]), None)
        q_state["selection_revision"] += 1
        q_state["cycle_remaining"] = 0
        q_state["cycle_min_due"] = None
        _write_queue_state_locked(cfg, q_state)
        return record
    if index.get("location") != "active":
        raise ValueError("terminal maintenance descriptor cannot be reopened.")
    pos_key = str(record["queue_position"])
    existing_slot = q_state["active_slots"].get(pos_key)
    if existing_slot is not None and (
        existing_slot.get("state") != record["state"] or existing_slot.get("due_at") != record["due_at"]
    ):
        # Durably invalidate scheduling metadata before mutating the descriptor so a crash
        # between the two writes leaves absent (fail-closed) rather than stale metadata.
        q_state["active_slots"][pos_key] = _slot_entry(identity, index["filename"])
        q_state["selection_revision"] += 1
        q_state["cycle_remaining"] = 0
        q_state["cycle_min_due"] = None
        _write_queue_state_locked(cfg, q_state)
    _write_record(old_path, record)
    q_state["active_slots"][pos_key] = _slot_entry(
        identity,
        index["filename"],
        state=record["state"],
        due_at=record["due_at"],
    )
    q_state["selection_revision"] += 1
    q_state["cycle_remaining"] = 0
    q_state["cycle_min_due"] = None
    _write_queue_state_locked(cfg, q_state)
    return record


def _read_current_locked(cfg: object, identity: dict[str, str]) -> dict[str, Any]:
    index = read_json_limited(
        _index_root(cfg) / f"{_identity_key(identity)}.json",
        max_bytes=4096,
        record_type="maintenance_index",
    )
    if index.get("identity") != identity or index.get("location") not in {"active", "retired"}:
        raise ValueError("maintenance descriptor index identity is invalid.")
    base = _active_root(cfg) if index["location"] == "active" else _retired_root(cfg)
    return _read_record(base / index["filename"], identity)


def _publish_revision_change(
    cfg: object,
    identity: dict[str, str],
    *,
    expected_revision: int | None = None,
    required_state: str | None = None,
    **changes: Any,
) -> dict[str, Any]:
    """Commit activation intent before the descriptor revision it advertises."""
    while True:
        with exclusive(_lock_path(cfg)):
            baseline = _read_current_locked(cfg, identity)
            if baseline["state"] in _TERMINAL_STATES:
                return baseline
            if required_state is not None and baseline["state"] != required_state:
                return baseline
            baseline_revision = baseline["progress_revision"]
            if expected_revision is not None and expected_revision != baseline_revision:
                return baseline
        reason = _activation_reason(identity, baseline_revision + 1)
        retry = False
        result = baseline
        with project_activation_transaction(cfg, reason):
            with exclusive(_lock_path(cfg)):
                current = _read_current_locked(cfg, identity)
                if current["state"] in _TERMINAL_STATES:
                    result = current
                elif current["progress_revision"] != baseline_revision:
                    retry = True
                else:
                    result = _change_work(cfg, current, **changes)
        if not retry:
            return result


def activate_work(
    cfg: object,
    record: dict[str, Any],
    *,
    publish_activation: bool = True,
) -> dict[str, Any]:
    """Mark prepared work pending, optionally reusing an enclosing business wake."""
    identity = record["identity"]
    if publish_activation:
        return _publish_revision_change(
            cfg,
            identity,
            required_state="prepared" if record["state"] == "prepared" else None,
            state="pending",
            due_at=utc_now(),
            retry_count=0,
            failure=None,
            meaningful_progress=True,
        )
    return update_work(
        cfg,
        kind=identity["kind"],
        target_id=identity["target_id"],
        work_generation=identity["work_generation"],
        required_state="prepared" if record["state"] == "prepared" else None,
        state="pending",
        due_at=utc_now(),
        retry_count=0,
        failure=None,
        meaningful_progress=True,
        publish_activation=False,
    )


def update_work(
    cfg: object,
    *,
    kind: str,
    target_id: str,
    work_generation: str,
    state: str | None = None,
    phase: str | None = None,
    cursor: dict[str, Any] | None = None,
    due_at: str | None = None,
    retry_count: int | None = None,
    failure: dict[str, Any] | None | _Unchanged = _Unchanged.VALUE,
    retirement_proof: dict[str, Any] | None = None,
    meaningful_progress: bool = False,
    progress_at: str | None = None,
    publish_activation: bool = True,
    expected_revision: int | None = None,
    required_state: str | None = None,
) -> dict[str, Any]:
    """Commit one descriptor revision and optionally wake Project consumers."""
    identity = _identity(cfg, kind, target_id, work_generation)
    changes = {
        "state": state,
        "phase": phase,
        "cursor": cursor,
        "due_at": due_at,
        "retry_count": retry_count,
        "failure": failure,
        "retirement_proof": retirement_proof,
        "meaningful_progress": meaningful_progress,
        "progress_at": progress_at,
    }
    if publish_activation:
        return _publish_revision_change(
            cfg, identity, expected_revision=expected_revision, required_state=required_state, **changes
        )
    with exclusive(_lock_path(cfg)):
        record = _read_current_locked(cfg, identity)
        if record["state"] in _TERMINAL_STATES:
            return record
        if required_state is not None and record["state"] != required_state:
            return record
        if expected_revision is not None and record["progress_revision"] != expected_revision:
            return record
        return _change_work(cfg, record, **changes)


def _candidate_record(
    cfg: object,
    state: dict[str, Any],
    position: int,
    identity: dict[str, str],
    filename: str,
) -> tuple[dict[str, Any] | None, int]:
    key = _identity_key(identity)
    index_path = _index_root(cfg) / f"{key}.json"
    try:
        index = read_json_limited(index_path, max_bytes=4096, record_type="maintenance_index")
    except FileNotFoundError:
        index = None
    if index is not None:
        if index.get("identity") != identity or index.get("location") not in {"active", "retired"}:
            raise ValueError("maintenance descriptor index is invalid.")
        if index["location"] == "retired":
            _unlink_durable(_slot_path(cfg, position))
            _queue_remove_locked(cfg, state, position)
            return None, position
        if index.get("filename") != filename:
            raise ValueError("maintenance active-slot filename disagrees with its identity index.")
        adopted = _adopt_retirement(cfg, state, identity, index_path, filename)
        if adopted is not None:
            return None, position
    else:
        check_mutation_fence(_index_root(cfg))
        _index_root(cfg).mkdir(parents=True, exist_ok=True)
        atomic_replace(index_path, {"identity": identity, "location": "active", "filename": filename})
    slot = _read_slot(cfg, position)
    path = _active_root(cfg) / filename
    if not path.exists():
        if index is not None:
            if slot is None:
                raise RuntimeError("active maintenance descriptor and recovery evidence are missing.")
            _intervene_lost_progress(cfg, state, identity, index_path, filename, slot["initial_record"])
            return None, position
        if slot is None:
            raise RuntimeError("active maintenance descriptor and recovery evidence are missing.")
        _write_record(path, slot["initial_record"])
        atomic_replace(index_path, {"identity": identity, "location": "active", "filename": filename})
        return slot["initial_record"], position
    record = _read_record(path, identity)
    if record["queue_position"] != position:
        raise ValueError("maintenance descriptor position disagrees with its active-slot index.")
    if slot is None:
        _write_slot(cfg, record, filename)
    elif slot["identity"] != identity or slot["filename"] != filename:
        raise ValueError("maintenance queue slot disagrees with its active-slot index.")
    return record, position


def next_descriptor_retry(record: dict[str, Any], reason: str | None) -> tuple[str, int, dict[str, str]]:
    retry_count = record["retry_count"] + 1
    base_delay = min(60.0, float(2 ** min(retry_count - 1, 6)))
    delay = random.SystemRandom().uniform(0.8 * base_delay, base_delay)
    due_at = (datetime.now(timezone.utc) + timedelta(seconds=delay)).isoformat()
    failure = {"code": reason or "maintenance_waiting", "phase": record["phase"], "type": "TransientWait"}
    return due_at, retry_count, failure


def _slot_is_idle_blocking(entry: dict[str, Any]) -> bool:
    """Return whether one active slot blocks idle admission (fail-closed if state metadata is absent)."""
    if entry["identity"]["kind"] == "group_cancel":
        return False
    slot_state = entry.get("state")
    if slot_state is None:
        return True
    return slot_state != "prepared"


def _has_idle_blocking_active_work_locked(state: dict[str, Any]) -> bool:
    """Compute project-wide idle-blocking status from queue metadata under lock (zero descriptor reads)."""
    return any(_slot_is_idle_blocking(entry) for entry in state["active_slots"].values())


def _project_wait_summary_locked(
    state: dict[str, Any],
    *,
    now: datetime,
    fallback_due_at: str | None = None,
    fallback_idle_blocking: bool = False,
    local_eligibility: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize earliest due time, runnable work, and idle-blocking status from queue metadata."""
    idle_blocking = fallback_idle_blocking or _has_idle_blocking_active_work_locked(state)
    earliest_due_at = fallback_due_at
    earliest_due_dt = _parse_utc(fallback_due_at)
    has_runnable = False
    for entry in state["active_slots"].values():
        effective_dt, deferred = _effective_slot_due(entry, now, local_eligibility)
        if effective_dt is None:
            # Conservative fallback for slots written by an older version without state/due_at metadata.
            has_runnable = True
            if earliest_due_dt is None or now < earliest_due_dt:
                earliest_due_dt = now
                earliest_due_at = now.isoformat()
            continue
        if effective_dt <= now:
            has_runnable = True
        if earliest_due_dt is None or effective_dt < earliest_due_dt:
            earliest_due_dt = effective_dt
            earliest_due_at = effective_dt.isoformat() if deferred else entry["due_at"]
    return {
        "next_due_at": earliest_due_at,
        "idle_blocking": idle_blocking,
        "has_runnable": has_runnable,
    }


def _verified_prefix(state: dict[str, Any], positions: list[int]) -> int:
    """Resume only a current, consecutive prefix of the future-only scan."""
    count = len(positions) - state["cycle_remaining"]
    if (
        type(state.get("pass_revision")) is not int
        or state["pass_revision"] != state["selection_revision"]
        or not 0 < count < len(positions)
        or positions[count - 1] != state["cursor_position"]
    ):
        return 0
    slots = state["active_slots"]
    # All positions have known future timestamps when the ready order is empty.
    earliest = min((slots[str(pos)]["due_at"] for pos in positions[:count]), key=_parse_utc)
    return count if earliest == state["cycle_min_due"] else 0


def _restore_pass(state: dict[str, Any], saved_pass: tuple[Any, Any, Any, Any]) -> None:
    state["pass_revision"], state["cursor_position"], state["cycle_remaining"], state["cycle_min_due"] = saved_pass
    if state["pass_revision"] is None:
        state.pop("pass_revision", None)


def _select_result(
    descriptor: dict[str, Any] | None,
    next_due_at: str | None,
    more: bool,
    *,
    idle_blocking: bool = False,
    include_idle_blocking: bool,
    active_slots: dict[str, dict[str, Any]],
    include_active_keys: bool,
    local_order: list[list[Any]],
    chosen_queue_position: int | None = None,
    chosen_slot_due_at: str | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {"descriptor": descriptor, "next_due_at": next_due_at, "more": more}
    if include_idle_blocking:
        result["idle_blocking"] = idle_blocking
    if include_active_keys:
        result.update(
            active_keys={_identity_key(e["identity"]) for e in active_slots.values()},
            active_positions={int(p) for p in active_slots},
            local_order=local_order,
            chosen_queue_position=chosen_queue_position,
            chosen_slot_due_at=chosen_slot_due_at,
        )
    return result


def _classify_ready_slots(
    active_slots: dict[str, dict[str, Any]],
    ready: list[int],
    now: datetime,
    local_eligibility: Mapping[str, Any] | None,
) -> tuple[list[int], bool, datetime | None]:
    eligible_ready: list[int] = []
    has_local_deferral = False
    min_effective_due: datetime | None = None
    if local_eligibility:
        ready_set = set(ready)
        scan_keys = ready + [int(k) for k in active_slots if int(k) not in ready_set]
    else:
        scan_keys = ready
    for pos in scan_keys:
        effective_dt, deferred = _effective_slot_due(active_slots[str(pos)], now, local_eligibility)
        has_local_deferral |= deferred
        if effective_dt is None or effective_dt <= now:
            eligible_ready.append(pos)
        elif min_effective_due is None or effective_dt < min_effective_due:
            min_effective_due = effective_dt
    return eligible_ready, has_local_deferral, min_effective_due


def select_due_work(
    cfg: object,
    *,
    max_scan: int = 64,
    include_idle_blocking: bool = False,
    local_eligibility: Mapping[str, Any] | None = None,
    local_order: Sequence[tuple[int, str | None] | list[Any]] | None = None,
    include_active_keys: bool = False,
) -> dict[str, Any]:
    """Select one due descriptor in persisted queue order with bounded discovery."""
    if type(max_scan) is not int or max_scan <= 0:
        raise ValueError("max_scan must be a positive integer.")
    cache_key = Path(cfg.shared_root)
    with exclusive(_lock_path(cfg)):
        state = _load_queue_state_locked(cfg)
        saved_pass = (
            state.get("pass_revision"),
            state["cursor_position"],
            state["cycle_remaining"],
            state["cycle_min_due"],
        )
        now = datetime.now(timezone.utc)
        _refresh_ready_order(state, now)
        active_slots = state["active_slots"]
        ready = state["ready_order"]
        opts = dict(
            include_idle_blocking=include_idle_blocking,
            active_slots=active_slots,
            include_active_keys=include_active_keys,
        )
        if not active_slots:
            _SELECT_CACHE[cache_key] = (state["queue_epoch"], state["selection_revision"], None, False)
            return _select_result(None, None, False, local_order=[], **opts)

        eligible_ready, has_local_deferral, min_effective_due = _classify_ready_slots(
            active_slots, ready, now, local_eligibility
        )
        need_order = local_order is not None or include_active_keys
        effective_order = _refresh_local_order(active_slots, eligible_ready, local_order) if need_order else []

        # 1-turn terminating filtered pass: zero descriptor reads, zero queue.json writes.
        if has_local_deferral and not eligible_ready:
            return _select_result(
                None,
                min_effective_due.isoformat() if min_effective_due is not None else None,
                False,
                idle_blocking=_has_idle_blocking_active_work_locked(state),
                local_order=effective_order,
                **opts,
            )

        cached = _SELECT_CACHE.get(cache_key)
        cache_hit = not has_local_deferral and not ready and cached is not None
        if cache_hit and cached[:2] == (state["queue_epoch"], state["selection_revision"]):
            summary = _project_wait_summary_locked(state, now=now, local_eligibility=local_eligibility)
            if not summary["has_runnable"] and summary["next_due_at"] == cached[2]:
                return _select_result(
                    None, cached[2], False, idle_blocking=cached[3], local_order=effective_order, **opts
                )

        eligible_set = set(eligible_ready)
        positions = (
            [p for p, _ in effective_order if p in eligible_set]
            if (local_order is not None and eligible_ready)
            else (eligible_ready or sorted(int(pos) for pos in active_slots))
        )
        prefix = 0 if (eligible_ready or has_local_deferral) else _verified_prefix(state, positions)
        minimum = state["cycle_min_due"] if prefix else None
        minimum_dt = _parse_utc(minimum)
        pass_revision = state["selection_revision"]
        if not has_local_deferral:
            _reset_pass(state)
        queue_dirty = False
        for position in positions[prefix : prefix + max_scan]:
            entry = active_slots.get(str(position))
            if entry is None:
                continue
            record, position = _candidate_record(cfg, state, position, entry["identity"], entry["filename"])
            if record is None:
                queue_dirty = True
                continue
            if record["state"] in _TERMINAL_STATES:
                _change_work(
                    cfg,
                    record,
                    state=record["state"],
                    retirement_proof=record.get("retirement_proof") or {"source": "terminal_descriptor_recovery"},
                    queue_state=state,
                )
                queue_dirty = True
                continue
            if entry.get("state") != record["state"] or entry.get("due_at") != record["due_at"]:
                active_slots[str(position)] = _slot_entry(
                    entry["identity"], entry["filename"], state=record["state"], due_at=record["due_at"]
                )
                state["selection_revision"] += 1
                queue_dirty = True
            due = _parse_utc(record["due_at"])
            if due is None or due <= datetime.now(timezone.utc):
                if has_local_deferral:
                    if queue_dirty:
                        _restore_pass(state, saved_pass)
                        _write_queue_state_locked(cfg, state)
                else:
                    _refresh_ready_order(state, datetime.now(timezone.utc))
                    order = state["ready_order"]
                    if position in order:
                        order.remove(position)
                    order.append(position)
                    _write_queue_state_locked(cfg, state)
                if due is None:
                    return _select_result(None, None, True, local_order=effective_order, **opts)
                return _select_result(
                    record,
                    None,
                    False,
                    include_idle_blocking=False,
                    active_slots=active_slots,
                    include_active_keys=include_active_keys,
                    local_order=effective_order,
                    chosen_queue_position=position,
                    chosen_slot_due_at=record["due_at"],
                )
            if minimum_dt is None or due < minimum_dt:
                minimum_dt, minimum = due, record["due_at"]
            prefix += 1

        complete = not active_slots
        if has_local_deferral:
            if queue_dirty:
                _restore_pass(state, saved_pass)
                _write_queue_state_locked(cfg, state)
            complete = complete or prefix == len(positions)
        else:
            if not eligible_ready and pass_revision == state["selection_revision"]:
                complete = prefix == len(positions)
                if not complete and prefix:
                    state.update(
                        pass_revision=pass_revision,
                        cursor_position=positions[prefix - 1],
                        cycle_remaining=len(positions) - prefix,
                        cycle_min_due=minimum,
                    )
            _write_queue_state_locked(cfg, state)
        next_due, idle_blocking = None, False
        if complete:
            summary = _project_wait_summary_locked(
                state, now=datetime.now(timezone.utc), local_eligibility=local_eligibility
            )
            complete = not summary["has_runnable"]
            if complete:
                next_due, idle_blocking = summary["next_due_at"], summary["idle_blocking"]
                if not has_local_deferral:
                    _SELECT_CACHE[cache_key] = (
                        state["queue_epoch"],
                        state["selection_revision"],
                        next_due,
                        idle_blocking,
                    )
        return _select_result(
            None, next_due, not complete, idle_blocking=idle_blocking, local_order=effective_order, **opts
        )


def has_idle_blocking_waiting_work(cfg: object) -> bool:
    """Return whether any active outbox descriptor requires idle-blocking waits under the outbox lock."""
    cache_key = Path(cfg.shared_root)
    with exclusive(_lock_path(cfg)):
        state = _load_queue_state_locked(cfg)
        cached = _SELECT_CACHE.get(cache_key)
        if cached is not None and cached[0] == state["queue_epoch"] and cached[1] == state["selection_revision"]:
            return cached[3]
        return _has_idle_blocking_active_work_locked(state)


def project_wait_summary(
    cfg: object,
    *,
    fallback_due_at: str | None = None,
    fallback_idle_blocking: bool = False,
    checked_descriptor: dict[str, Any] | None = None,
    local_eligibility: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return earliest due time, runnable-work hint, and idle-blocking status across active slots."""
    with exclusive(_lock_path(cfg)):
        state = _load_queue_state_locked(cfg)
        summary = _project_wait_summary_locked(
            state,
            now=datetime.now(timezone.utc),
            fallback_due_at=fallback_due_at,
            fallback_idle_blocking=fallback_idle_blocking,
            local_eligibility=local_eligibility,
        )
        if checked_descriptor is not None:
            # A just-committed handoff can cover the entire roster in one turn.
            slots = state["active_slots"]
            slot = slots.get(str(checked_descriptor["queue_position"]))
            summary["confirmed"] = bool(
                not summary["has_runnable"]
                and len(slots) == 1
                and slot
                and all(slot.get(key) == checked_descriptor[key] for key in ("identity", "state", "due_at"))
            )
        return summary


def retire_work(
    cfg: object,
    *,
    kind: str,
    target_id: str,
    work_generation: str,
    state: str = "completed",
    proof: dict[str, Any],
    expected_revision: int | None = None,
) -> dict[str, Any]:
    """Persist authoritative completion or intervention evidence and leave hot service."""
    if state not in {"completed", "intervention", "superseded"}:
        raise ValueError("maintenance retirement state is invalid.")
    return update_work(
        cfg,
        kind=kind,
        target_id=target_id,
        work_generation=work_generation,
        state=state,
        retirement_proof=proof,
        expected_revision=expected_revision,
        retry_count=0 if state != "intervention" else None,
        failure=None if state != "intervention" else _Unchanged.VALUE,
        meaningful_progress=True,
        publish_activation=False,
    )


def maintenance_status(cfg: object, *, max_scan: int = 64) -> dict[str, Any]:
    """Return bounded active descriptor counts and the next due timestamp."""
    if type(max_scan) is not int or max_scan <= 0:
        raise ValueError("max_scan must be a positive integer.")
    root = _active_root(cfg)
    if not root.is_dir():
        return {"active_count": 0, "scanned": 0, "has_more": False, "next_due_at": None}
    offset = 0
    count = 0
    next_due: str | None = None
    for _ in range(max_scan):
        name, offset = read_directory_entry(root, offset)
        if name is None:
            return {"active_count": count, "scanned": count, "has_more": False, "next_due_at": next_due}
        if not name.endswith(".json"):
            continue
        count += 1
        record = read_json_limited(root / name, max_bytes=DESCRIPTOR_MAX_BYTES, record_type="maintenance_descriptor")
        if type(record) is not dict:
            raise ValueError(f"maintenance descriptor is invalid: {root / name}")
        due_at = record.get("due_at") if type(record) is dict else None
        if isinstance(due_at, str) and (next_due is None or due_at < next_due):
            next_due = due_at
    return {"active_count": count, "scanned": count, "has_more": True, "next_due_at": next_due}


__all__ = [
    "DESCRIPTOR_SCHEMA_VERSION",
    "activate_work",
    "has_idle_blocking_waiting_work",
    "maintenance_status",
    "prepare_work",
    "project_wait_summary",
    "read_work",
    "retire_work",
    "rotate_local_order",
    "select_due_work",
    "update_work",
]
