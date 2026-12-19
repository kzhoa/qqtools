"""Outbox-selected bounded maintenance advancement."""

from __future__ import annotations

import hashlib
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ..config_types import RootConfig
from ..runtime.directory_capture import directory_stream
from ..runtime.group_activity import has_any_activity_repair
from ..runtime.group_control_step import GroupSettlementPending
from ..runtime.group_working_set import GroupWorkingSetUnavailable, is_index_initialized, next_check_time
from ..runtime.group_working_set_expiry import expire_due_groups
from ..runtime.locks import exclusive as local_exclusive_lock
from ..runtime.maintenance_outbox import (
    _identity_key,
    activate_work,
    has_idle_blocking_waiting_work,
    next_descriptor_retry,
    project_wait_summary,
    read_work,
    retire_work,
    rotate_local_order,
    select_due_work,
    update_work,
)
from ..runtime.observation.projection import inspect_observation
from ..runtime.operation_store import locate_operation_path
from ..runtime.paths import local_paths, shared_paths, submission_path, task_path
from ..runtime.records import AttemptRecord, TaskRecord, utc_now, validate_identifier
from ..runtime.responsibility_capture import CaptureBusy, cleanup_runtime_guard
from ..runtime.store import atomic_replace, read_json, read_json_limited, read_regular_json_limited
from ..runtime.submission_control import inspect_submission_control
from . import cleanup_maintenance, maintenance_full_audit, maintenance_steps

_NON_IDLE_BLOCKING_WAIT_KINDS = frozenset({"group_cancel"})
_ELIGIBILITY_FORMAT = "outbox-eligibility-v1"
_ELIGIBILITY_MAX_BYTES = 1_048_576
_PEER_LOCAL_REVISIT_SECONDS = 15.0
_LOCAL_BLOCKER_REVISIT_SECONDS = 5.0
_CAPTURE_BUSY_REVISIT_SECONDS = 5.0
_CLEANUP_LOCAL_OPS = 32


def _project_key(cfg_or_root: RootConfig | Path) -> str:
    root = getattr(cfg_or_root, "shared_root", cfg_or_root)
    return hashlib.sha256(str(Path(root).resolve()).encode("utf-8")).hexdigest()[:16]


def _eligibility_identity(cfg: RootConfig, local_identity: dict[str, Any] | None) -> dict[str, Any]:
    if cfg is None or not hasattr(cfg, "machine_name") or not hasattr(cfg, "runtime_root"):
        return {"machine_name": None, "runtime_id": None, "registration_generation": None}
    full = cleanup_maintenance.build_local_identity(cfg, local_identity)
    return {
        "machine_name": full["machine_name"],
        "runtime_id": full["runtime_id"],
        "registration_generation": full["registration_generation"],
    }


def _eligibility_matches(stored: Any, expected: dict[str, Any], *, require_all: bool = True) -> bool:
    if not isinstance(stored, dict):
        return False
    for field in ("machine_name", "runtime_id", "registration_generation"):
        val = expected.get(field)
        if not require_all and val is None:
            continue
        if stored.get(field) != val:
            return False
    return True


def _eligibility_paths(cfg: RootConfig) -> tuple[Path, Path]:
    paths = local_paths(Path(cfg.runtime_root))
    return (
        paths["maintenance_cursors"] / f"outbox-eligibility-{_project_key(cfg.shared_root)}.json",
        paths["locks"] / "maintenance-local-eligibility.lock",
    )


def _entry_rev(entry: Any) -> tuple[int, int]:
    if not isinstance(entry, dict):
        return (-1, -1)
    pr = entry.get("observed_progress_revision")
    cr = entry.get("observed_cleanup_revision")
    return (pr if type(pr) is int else -1, cr if type(cr) is int else -1)


def _empty_eligibility(expected: dict[str, Any]) -> dict[str, Any]:
    return {"format": _ELIGIBILITY_FORMAT, "identity": dict(expected), "merge_seq": 0, "local_order": [], "entries": {}}


def _is_valid_task_id(task_id: Any) -> bool:
    if not isinstance(task_id, str) or not task_id:
        return False
    try:
        validate_identifier(task_id, "task_id")
    except ValueError:
        return False
    return True


def is_cleanup_blocker_still_valid(
    entry: dict[str, Any],
    shared_root: Path,
    machine_name: str | None,
) -> bool:
    """Return False when the underlying cleanup operation proves a local blocker is stale."""
    task_id = entry.get("pending_task_id")
    if not _is_valid_task_id(task_id):
        return True
    op_id = entry.get("pending_operation_id")
    obs_rev = entry.get("observed_cleanup_revision")
    root = Path(shared_root) / "operations" / "cleanup"
    for directory in (root / "active", root / "archive", root):
        try:
            doc = read_regular_json_limited(
                directory / f"{task_id}.json",
                max_bytes=maintenance_steps.SOURCE_RECORD_MAX_BYTES,
                record_type="cleanup_operation",
            )
        except FileNotFoundError:
            continue
        except (OSError, RuntimeError, TypeError, ValueError, RecursionError):
            return True
        if not isinstance(doc, dict):
            continue
        cleanup = doc.get("cleanup")
        if not isinstance(cleanup, dict):
            continue
        if isinstance(op_id, str) and op_id and cleanup.get("operation_id") != op_id:
            return False
        if cleanup.get("state") in {"completed", "superseded"}:
            return False
        acks = cleanup.get("acknowledgements")
        if isinstance(machine_name, str) and isinstance(acks, dict) and machine_name in acks:
            return False
        meta = doc.get("meta")
        cur_rev = meta.get("revision") if isinstance(meta, dict) else None
        if type(obs_rev) is int and type(cur_rev) is int and cur_rev > obs_rev:
            return False
        return True
    return False


def _decode_eligibility(
    path: Path,
    expected: dict[str, Any] | None,
    *,
    require_all: bool = True,
) -> tuple[dict[str, Any], bool, str | None]:
    """Read and validate outbox-eligibility JSON; return (doc, exists, error_reason)."""
    fallback_id = (
        dict(expected)
        if isinstance(expected, dict)
        else {"machine_name": None, "runtime_id": None, "registration_generation": None}
    )
    try:
        raw = read_regular_json_limited(
            path,
            max_bytes=_ELIGIBILITY_MAX_BYTES,
            record_type="outbox_eligibility",
        )
    except FileNotFoundError:
        return _empty_eligibility(fallback_id), False, None
    except (OSError, RuntimeError, TypeError, ValueError, RecursionError) as exc:
        return _empty_eligibility(fallback_id), False, type(exc).__name__
    if not isinstance(raw, dict) or raw.get("format") != _ELIGIBILITY_FORMAT:
        return _empty_eligibility(fallback_id), False, "outbox_eligibility_malformed"
    stored_id = raw.get("identity")
    if isinstance(expected, dict) and not _eligibility_matches(stored_id, expected, require_all=require_all):
        return _empty_eligibility(fallback_id), False, None
    entries = raw.get("entries")
    if not isinstance(entries, dict):
        return _empty_eligibility(fallback_id), False, "outbox_eligibility_malformed"
    seq = raw.get("merge_seq")
    raw_order = raw.get("local_order")
    order_error: str | None = None
    clean_order: list[list[Any]] = []
    if raw_order is not None:
        if not isinstance(raw_order, list):
            order_error = "eligibility_local_order_malformed"
        else:
            for item in raw_order:
                if (
                    isinstance(item, list)
                    and len(item) == 2
                    and type(item[0]) is int
                    and item[0] > 0
                    and (item[1] is None or isinstance(item[1], str))
                ):
                    clean_order.append(list(item))
                else:
                    order_error = "eligibility_local_order_malformed"
    return (
        {
            "format": _ELIGIBILITY_FORMAT,
            "identity": dict(stored_id) if isinstance(stored_id, dict) else fallback_id,
            "merge_seq": seq if type(seq) is int and seq >= 0 else 0,
            "local_order": clean_order,
            "entries": {k: v for k, v in entries.items() if isinstance(k, str) and isinstance(v, dict)},
        },
        True,
        order_error,
    )


def read_local_eligibility_view(
    runtime_root: Path,
    shared_root: Path,
    *,
    local_identity: dict[str, Any] | None = None,
    max_validations: int = 16,
) -> tuple[dict[str, dict[str, Any]], str | None]:
    """Read host-local eligibility entries with bounded lazy validation and explicit errors."""
    elig_path = local_paths(Path(runtime_root))["maintenance_cursors"] / (
        f"outbox-eligibility-{_project_key(shared_root)}.json"
    )
    doc, _exists, error_reason = _decode_eligibility(elig_path, local_identity, require_all=False)
    if error_reason is not None and not doc["entries"]:
        return {}, error_reason
    machine_name = doc["identity"].get("machine_name") if isinstance(doc.get("identity"), dict) else None
    valid: dict[str, dict[str, Any]] = {}
    validations = 0
    truncated_error: str | None = error_reason
    for key, entry in doc["entries"].items():
        if entry.get("scope") == "local_blocker" and entry.get("kind") in {"cleanup", "full_audit"}:
            if validations >= max_validations:
                truncated_error = "eligibility_validation_truncated"
                continue
            validations += 1
            if not is_cleanup_blocker_still_valid(entry, shared_root, machine_name):
                continue
        valid[key] = entry
    return valid, truncated_error


def _read_eligibility_unlocked(path: Path, expected: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    doc, exists, _error = _decode_eligibility(path, expected)
    return doc, exists


def _snapshot_eligibility(cfg: RootConfig, expected: dict[str, Any]) -> dict[str, Any]:
    """Strictly O(1) snapshot read of host-local eligibility (no shared cleanup JSON reads)."""
    runtime_root = getattr(cfg, "runtime_root", None)
    if runtime_root is None or not Path(runtime_root).is_dir():
        return _empty_eligibility(expected)
    store_path, lock_file = _eligibility_paths(cfg)
    with local_exclusive_lock(lock_file, blocking=True, create=True):
        doc, _ = _read_eligibility_unlocked(store_path, expected)
    return doc


def _should_clear_entry(
    existing: dict[str, Any],
    obs_prog: int,
    obs_clean: int | None,
    *,
    force_clear: bool = False,
) -> bool:
    if force_clear:
        return True
    stored_prog, stored_clean = _entry_rev(existing)
    if obs_prog > stored_prog:
        return True
    if obs_prog == stored_prog:
        return obs_clean is not None and obs_clean >= stored_clean
    return False


def _merge_eligibility(
    cfg: RootConfig,
    expected: dict[str, Any],
    snap: dict[str, Any],
    *,
    active_keys: set[str] | None = None,
    active_positions: set[int] | None = None,
    local_order_update: list[list[Any]] | None = None,
    rotate_choice: tuple[int, str | None] | None = None,
    set_entry: tuple[str, dict[str, Any]] | None = None,
    clear_key: tuple[str, int, int | None] | tuple[str, int, int | None, bool] | None = None,
) -> dict[str, Any]:
    runtime_root = getattr(cfg, "runtime_root", None)
    if runtime_root is None or not Path(runtime_root).is_dir():
        return snap["entries"]
    store_path, lock_file = _eligibility_paths(cfg)
    with local_exclusive_lock(lock_file, blocking=True, create=True):
        current, exists = _read_eligibility_unlocked(store_path, expected)
        snap_seq, cur_seq = snap["merge_seq"], current["merge_seq"]
        same_state = (cur_seq == snap_seq) and (current["local_order"] == snap["local_order"])
        entries = dict(current["entries"])
        entries_changed = False
        bump_seq = False
        if active_keys is not None:
            for key in list(snap["entries"]):
                if key not in active_keys and key in entries:
                    del entries[key]
                    entries_changed = True
        if set_entry is not None:
            key, incoming = set_entry
            if cur_seq == snap_seq or (key in entries and _entry_rev(entries[key]) <= _entry_rev(incoming)):
                entries[key] = incoming
                entries_changed = True
        if clear_key is not None:
            key, obs_prog, obs_clean = clear_key[:3]
            force_clear = bool(clear_key[3]) if len(clear_key) > 3 else False
            bump_seq = True
            if key in entries and _should_clear_entry(entries[key], obs_prog, obs_clean, force_clear=force_clear):
                del entries[key]
                entries_changed = True
        if rotate_choice is not None:
            base = local_order_update if same_state and local_order_update is not None else current["local_order"]
            next_order = rotate_local_order(base, rotate_choice[0], rotate_choice[1], active_positions=None)
        elif same_state and local_order_update is not None:
            next_order = local_order_update
        else:
            next_order = current["local_order"]
        if active_positions is not None:
            snap_positions = {item[0] for item in snap["local_order"]}
            next_order = [item for item in next_order if item[0] in active_positions or item[0] not in snap_positions]
        order_changed = next_order != current["local_order"]
        if entries_changed or bump_seq or order_changed or (not exists and (entries or next_order)):
            next_seq = cur_seq + 1 if (entries_changed or bump_seq or order_changed) else cur_seq
            atomic_replace(
                store_path,
                {
                    "format": _ELIGIBILITY_FORMAT,
                    "identity": dict(expected),
                    "merge_seq": next_seq,
                    "local_order": next_order,
                    "entries": entries,
                },
            )
        return entries


def _capture_busy_response(budget: dict[str, Any] | None = None) -> dict[str, Any]:
    due = (datetime.now(timezone.utc) + timedelta(seconds=_CAPTURE_BUSY_REVISIT_SECONDS)).isoformat()
    result: dict[str, Any] = {
        "maintenance_state": "waiting",
        "next_due_at": due,
        "more": False,
        "idle_blocking": True,
        "skip_local_partition_writes": True,
        "reason": "writer_capture_pending",
    }
    if budget is not None:
        result["budget"] = budget
    return result


def _charge_destructive_sweep(ledger: Any | None, admission: Any | None) -> None:
    cost = maintenance_full_audit.PHASE_OPERATION_RESERVATIONS["cleanup"]
    if admission is not None and getattr(admission, "_active", False):
        admission.commit(actual_operations=cost)
    elif ledger is not None:
        ledger.charge_operations(operations=cost)
    if ledger is not None and getattr(ledger, "semantic_items_remaining", 0) > 0:
        ledger.consume_semantic_item()


def _sweep_one_stale_cleanup_cursor(
    cfg: RootConfig,
    local_identity: dict[str, Any] | None,
    *,
    reservation_runtime_root: Path | None = None,
    ledger: Any | None = None,
    admission: Any | None = None,
) -> bool | str:
    """Drain and unlink at most one stale cleanup-local cursor per turn (max 8 dir entries)."""
    runtime_root = getattr(cfg, "runtime_root", None)
    if runtime_root is None or not Path(runtime_root).is_dir():
        return False
    cursor_dir = local_paths(Path(runtime_root))["maintenance_cursors"]
    if not cursor_dir.is_dir():
        return False
    offset_file = cursor_dir / "cleanup-sweep-offset.json"
    try:
        offset_doc = read_json(offset_file)
        offset = offset_doc.get("offset", 0) if isinstance(offset_doc, dict) else 0
        offset = offset if type(offset) is int and offset >= 0 else 0
    except (FileNotFoundError, OSError, ValueError, TypeError):
        offset = 0
    next_offset = offset
    result: bool | str = False
    try:
        with directory_stream(cursor_dir, offset) as next_entry:
            entries_seen = 0
            while entries_seen < 8:
                name, after_offset = next_entry()
                next_offset = after_offset
                if name is None:
                    next_offset = 0
                    break
                entries_seen += 1
                if not (name.startswith("cleanup-local-") and name.endswith(".json")):
                    continue
                op_id = name.removeprefix("cleanup-local-").removesuffix(".json")
                if not op_id:
                    continue
                try:
                    doc = read_json_limited(
                        cursor_dir / name,
                        max_bytes=maintenance_steps.SOURCE_RECORD_MAX_BYTES,
                        record_type="cleanup_local_cursor",
                    )
                except (OSError, ValueError, TypeError, RuntimeError):
                    continue
                if not isinstance(doc, dict):
                    continue
                resolved_cleanup, _err, is_live_for_me = cleanup_maintenance.resolve_cleanup_handoff_authority(
                    cfg,
                    op_id,
                    doc,
                    reservation_runtime_root=reservation_runtime_root,
                )
                if is_live_for_me:
                    continue
                try:
                    res = cleanup_maintenance.drain_local_cleanup_handoff(
                        cfg,
                        op_id,
                        cleanup=resolved_cleanup,
                        local_identity=local_identity,
                        reservation_runtime_root=reservation_runtime_root,
                        max_local_ops=_CLEANUP_LOCAL_OPS,
                        unlink_cursor=True,
                    )
                    if res.get("skip_local_partition_writes"):
                        return "capture_busy"
                    if (
                        res.get("destructive_attempted")
                        or res.get("drained")
                        or res.get("state") in {"in_progress", "waiting", "intervention"}
                        or bool(res.get("removed"))
                    ):
                        _charge_destructive_sweep(ledger, admission)
                        result = "drained"
                except CaptureBusy:
                    return "capture_busy"
                except (OSError, ValueError, TypeError, RuntimeError):
                    _charge_destructive_sweep(ledger, admission)
                    result = "drained"
                break
    except (FileNotFoundError, OSError):
        return False
    if next_offset != offset:
        try:
            atomic_replace(offset_file, {"offset": next_offset})
        except (OSError, ValueError, TypeError):
            pass
    return result


def _descriptor_wait_is_idle_blocking(descriptor: dict[str, Any]) -> bool:
    if descriptor.get("state") == "prepared":
        return False
    identity = descriptor.get("identity")
    kind = identity.get("kind") if isinstance(identity, dict) else None
    return kind not in _NON_IDLE_BLOCKING_WAIT_KINDS


def _project_wait_state(
    cfg: RootConfig | None,
    descriptor: dict[str, Any],
    *,
    due_at: str | None,
    local_eligibility: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve project-wide earliest retry deadline, runnable hint, and idle-blocking status."""
    fallback_idle_blocking = _descriptor_wait_is_idle_blocking(descriptor)
    if cfg is None or not hasattr(cfg, "shared_root"):
        return {
            "next_due_at": due_at,
            "idle_blocking": fallback_idle_blocking,
            "more": False,
        }
    kwargs: dict[str, Any] = {
        "fallback_due_at": due_at,
        "fallback_idle_blocking": fallback_idle_blocking,
        "checked_descriptor": descriptor,
    }
    if local_eligibility:
        kwargs["local_eligibility"] = local_eligibility
    summary = project_wait_summary(cfg, **kwargs)
    return {
        "next_due_at": summary["next_due_at"],
        "idle_blocking": summary["idle_blocking"],
        "more": summary["has_runnable"],
        "needs_confirmation": not summary.get("confirmed", False),
    }


def _work_operation_path(cfg: RootConfig, descriptor: dict[str, Any]) -> Path | None:
    identity = descriptor["identity"]
    kind = identity["kind"]
    operation_key = descriptor["cursor"].get("operation_key")
    if kind == "submission":
        return submission_path(cfg.shared_root, identity["target_id"])
    if kind not in {"cleanup", "group_cancel"}:
        return None
    if not isinstance(operation_key, str):
        return None
    operation_kind = "group_control" if kind == "group_cancel" else kind
    return locate_operation_path(cfg, operation_kind, operation_key)


def _operation_section(kind: str) -> str:
    return "group_control" if kind == "group_cancel" else kind


def _advance_operation_work(
    cfg: RootConfig,
    descriptor: dict[str, Any],
    *,
    reservation_runtime_root: Path | None,
    local_identity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    identity = descriptor["identity"]
    kind = identity["kind"]
    operation_id = identity["target_id"]
    path = _work_operation_path(cfg, descriptor)
    if path is None:
        return {"state": "intervention", "reason": "maintenance_operation_key_missing"}
    try:
        operation = read_json_limited(
            path,
            max_bytes=maintenance_steps.SOURCE_RECORD_MAX_BYTES,
            record_type=f"maintenance_{kind}_operation",
        )
    except FileNotFoundError:
        return {"state": "intervention", "reason": "maintenance_operation_missing_after_prepare"}
    section = operation.get(_operation_section(kind)) if type(operation) is dict else None
    if type(section) is not dict or section.get("operation_id") != operation_id:
        return {"state": "intervention", "reason": "maintenance_operation_identity_mismatch"}
    state = section.get("state")
    if state in {"completed", "superseded"}:
        return {"state": "completed", "proof": {"operation_state": state, "operation_id": operation_id}}
    if state == "blocked" and kind != "group_cancel":
        return {
            "state": "intervention",
            "reason": section.get("blocked_reason") or "maintenance_operation_blocked",
        }

    cursor = descriptor["cursor"]
    if kind == "cleanup":
        from . import cleanup_maintenance

        task_id = section.get("task_id")
        if not isinstance(task_id, str):
            return {"state": "intervention", "reason": "cleanup_operation_task_identity_missing"}
        outcome = cleanup_maintenance.advance_cleanup_maintenance_step(
            cfg,
            task_id,
            operation_id,
            cursor.get("child") if isinstance(cursor.get("child"), dict) else {},
            reservation_runtime_root=reservation_runtime_root,
            max_local_ops=_CLEANUP_LOCAL_OPS,
            local_identity=local_identity,
        )
        if outcome.get("state") == "completed":
            return {"state": "completed", "proof": {"operation_id": operation_id, "source": "cleanup_step"}}
        if outcome.get("state") == "intervention":
            return {"state": "intervention", "reason": outcome.get("reason") or "cleanup_intervention"}
        next_cursor = dict(cursor)
        next_cursor["child"] = outcome.get("cursor", next_cursor.get("child", {}))
        return {
            "state": "waiting" if outcome.get("state") == "waiting" else "running",
            "cursor": next_cursor,
            "reason": outcome.get("reason"),
            "wait_scope": outcome.get("wait_scope"),
            "progress_scope": outcome.get("progress_scope"),
            "meaningful_progress": bool(outcome.get("meaningful_progress", next_cursor != cursor)),
            "skip_local_partition_writes": bool(outcome.get("skip_local_partition_writes")),
            "pending_operation_id": outcome.get("pending_operation_id") or operation_id,
            "pending_task_id": outcome.get("pending_task_id") or task_id,
            "observed_cleanup_revision": outcome.get("observed_cleanup_revision"),
        }

    if kind == "submission":
        from ..runtime.submission import advance_submission_cleanup_step

        outcome = advance_submission_cleanup_step(cfg, operation_id)
        if outcome.get("state") == "waiting":
            return {"state": "waiting", "reason": outcome["stage"]}
        if outcome.get("state") == "completed":
            return {"state": "completed", "proof": {"operation_id": operation_id, "source": "submission_finalizer"}}
        if outcome.get("state") == "intervention":
            return {"state": "intervention", "reason": outcome.get("reason") or "submission_intervention"}
        return {
            "state": "running",
            "reason": outcome.get("stage"),
            "meaningful_progress": True,
        }

    operation_type = section.get("operation_type")
    if operation_type == "worker_remove_v2":
        from .worker_removal import reconcile_worker_removal

        outcome = reconcile_worker_removal(
            cfg,
            path,
            None,
            reservation_runtime_root=reservation_runtime_root,
            retire_blocked=True,
        )
        if outcome is None:
            return {"state": "waiting", "reason": "worker_removal_lock_or_state"}
        if outcome.get("state") in {"completed", "superseded"}:
            return {"state": "completed", "proof": {"operation_id": operation_id, "source": "worker_removal"}}
        return {"state": "registered"}
    if operation_type != "cancel":
        return {"state": "intervention", "reason": "legacy_worker_removal_requires_scoped_reconstruction"}
    if state not in {"preparing", "converging", "waiting_ack", "blocked"}:
        return {"state": "intervention", "reason": "group_cancel_operation_state_unknown"}
    from .group_cancellation import advance_indexed_cancel

    outcome = advance_indexed_cancel(
        cfg,
        path,
        reservation_runtime_root=reservation_runtime_root,
        retire_blocked=True,
    )
    if outcome is None:
        current = locate_operation_path(cfg, "group_control", operation_id)
        if not current.exists():
            return {"state": "intervention", "reason": "group_cancel_operation_missing_after_prepare"}
        return {"state": "waiting", "reason": "group_cancel_no_progress"}
    if outcome.get("state") in {"completed", "superseded"}:
        return {"state": "completed", "proof": {"operation_id": operation_id, "source": "indexed_cancel"}}
    if outcome.get("state") == "blocked" and outcome.get("blocked_reason") in {
        "operation_group_missing",
        "operation_identity_mismatch",
        "operation_id_invalid",
    }:
        return {"state": "intervention", "reason": outcome["blocked_reason"]}
    return {"state": "registered"}


def _advance_projection_work(
    cfg: RootConfig,
    descriptor: dict[str, Any],
    *,
    reservation_runtime_root: Path | None,
) -> dict[str, Any]:
    kind = descriptor["identity"]["kind"]
    if kind == "rank_authority":
        result = maintenance_steps.advance_rank_authority_step(
            cfg,
            cursor=descriptor["cursor"],
        )
        return {
            "state": "intervention" if result.failure is not None else "completed" if result.completed else "running",
            "cursor": result.cursor,
            "proof": {"source": "rank_authority_fence", "repaired": list(result.repaired)},
            "reason": None if result.failure is None else result.failure["code"],
            "meaningful_progress": result.meaningful_progress,
        }
    if kind == "ready_v3":
        try:
            result = maintenance_steps.advance_ready_v3_step(
                cfg,
                cursor=descriptor["cursor"],
                prior_degraded_reasons=[],
            )
        except maintenance_steps.ReadyV3StepError as exc:
            raise exc.cause
        return {
            "state": "intervention" if result.failure is not None else "completed" if result.completed else "running",
            "cursor": result.cursor,
            "proof": {"source": "ready_v3_fence", "repaired": list(result.repaired)},
            "reason": None if result.failure is None else result.failure["code"],
            "meaningful_progress": result.meaningful_progress,
        }
    if kind == "task_observation":
        result = maintenance_steps.advance_task_observation_step(cfg, cursor=descriptor["cursor"])
        return {
            "state": "intervention"
            if result.failure is not None
            else "completed"
            if result.completed
            else ("waiting" if result.detail.get("state") == "waiting" else "running"),
            "cursor": result.cursor,
            "reason": result.failure["code"] if result.failure else result.detail.get("reason"),
            "meaningful_progress": result.meaningful_progress,
        }
    if kind == "submission_control":
        result = maintenance_steps.advance_submission_control_step(cfg, cursor=descriptor["cursor"])
        return {
            "state": "intervention"
            if result.failure is not None
            else "completed"
            if result.completed
            else ("waiting" if result.detail.get("state") == "waiting" else "running"),
            "cursor": result.cursor,
            "reason": result.failure["code"] if result.failure else result.detail.get("reason"),
            "meaningful_progress": result.meaningful_progress,
        }
    if kind == "orphan_recovery":
        cursor = descriptor["cursor"]
        task_id = cursor.get("task_id")
        attempt_id = descriptor["identity"]["target_id"]
        attempt_number = cursor.get("attempt_number")
        fencing_token = cursor.get("fencing_token")
        if (
            not isinstance(task_id, str)
            or cursor.get("attempt_id") != attempt_id
            or type(attempt_number) is not int
            or attempt_number < 0
            or type(fencing_token) is not int
            or fencing_token < 0
        ):
            return {"state": "intervention", "reason": "orphan_attempt_descriptor_invalid"}
        attempt_path_value = shared_paths(cfg.shared_root)["attempts"] / task_id / f"{attempt_number}.json"
        try:
            attempt = AttemptRecord.from_dict(
                read_json_limited(
                    attempt_path_value,
                    max_bytes=maintenance_steps.SOURCE_RECORD_MAX_BYTES,
                    record_type="maintenance_known_attempt",
                )
            )
            task = TaskRecord.from_dict(
                read_json_limited(
                    task_path(cfg.shared_root, task_id),
                    max_bytes=maintenance_steps.SOURCE_RECORD_MAX_BYTES,
                    record_type="maintenance_known_attempt_task",
                )
            )
        except FileNotFoundError:
            return {"state": "intervention", "reason": "orphan_attempt_truth_missing"}
        if attempt.task_id != task_id or attempt.attempt_number != attempt_number or attempt.attempt_id != attempt_id:
            return {"state": "intervention", "reason": "orphan_attempt_identity_mismatch"}
        active_claim = task.claim_control.get("active_claim") or {}
        if attempt.phase != "orphaned":
            if (
                task.state.get("projection") == "running"
                and active_claim.get("attempt_id") != attempt_id
                and type(active_claim.get("fencing_token")) is int
                and active_claim["fencing_token"] > fencing_token
            ):
                return {
                    "state": "completed",
                    "proof": {
                        "source": "attempt_recovery_superseded",
                        "attempt_id": attempt_id,
                        "fencing_token": active_claim["fencing_token"],
                    },
                }
            return {"state": "intervention", "reason": "orphan_attempt_truth_not_committed"}
        if (
            task.attempt_control.get("current_attempt_number") != attempt_number
            or task.state.get("projection") != "blocked"
            or active_claim
        ):
            return {"state": "intervention", "reason": "orphan_task_authority_mismatch"}
        child = {
            key: cursor[key]
            for key in (
                "stage",
                "task_id",
                "attempt_number",
                "attempt_id",
                "fencing_token",
                "attempt_process_identity",
                "was_terminated",
            )
            if key in cursor
        }
        result = maintenance_steps.advance_orphan_recovery_step(
            cfg,
            cursor={"orphan": child},
            reservation_runtime_root=reservation_runtime_root,
        )
        child_after = result.cursor.get("orphan")
        if result.failure is not None:
            return {"state": "intervention", "reason": result.failure["code"]}
        if result.completed or child_after is None:
            return {
                "state": "completed",
                "proof": {
                    "source": "known_attempt_fence",
                    "attempt_id": attempt_id,
                    "repaired": list(result.repaired),
                },
                "meaningful_progress": True,
            }
        return {
            "state": "running",
            "cursor": {**cursor, **child_after},
            "reason": "known_attempt_recovery_pending",
            "meaningful_progress": result.meaningful_progress,
        }
    return {"state": "intervention", "reason": "maintenance_descriptor_kind_unknown"}


def _prepared_truth_committed(cfg: RootConfig, descriptor: dict[str, Any]) -> bool:
    """Recognize producer handoff from authoritative truth, never from elapsed time."""
    identity = descriptor["identity"]
    kind = identity["kind"]
    if kind in {"cleanup", "group_cancel", "submission"}:
        path = _work_operation_path(cfg, descriptor)
        if path is None:
            return False
        try:
            operation = read_json_limited(path, max_bytes=maintenance_steps.SOURCE_RECORD_MAX_BYTES)
        except FileNotFoundError:
            return False
        section = operation.get(_operation_section(kind)) if type(operation) is dict else None
        return type(section) is dict and section.get("operation_id") == identity["target_id"]
    if kind == "ready_v3":
        from .ready_v3 import ReadyIndex, read_ready_v3_state

        status = read_ready_v3_state(cfg)
        expected = descriptor["cursor"].get("build_id")
        if isinstance(expected, str) and isinstance(status, dict):
            return status.get("build_id") == expected
        if status is None or status.get("state") != "active":
            return True
        return any(item.code.startswith("ready_v3_") for item in ReadyIndex(cfg).inspect_health())
    if kind == "task_observation":
        status = inspect_observation(cfg)
        return status.get("state") in {"building", "degraded"} or bool(status.get("dirty"))
    if kind == "submission_control":
        return inspect_submission_control(cfg).get("state") in {"building", "degraded"}
    if kind == "orphan_recovery":
        cursor = descriptor["cursor"]
        task_id = cursor.get("task_id")
        attempt_number = cursor.get("attempt_number")
        if not isinstance(task_id, str) or type(attempt_number) is not int:
            return False
        try:
            attempt = AttemptRecord.from_dict(
                read_json_limited(
                    shared_paths(cfg.shared_root)["attempts"] / task_id / f"{attempt_number}.json",
                    max_bytes=maintenance_steps.SOURCE_RECORD_MAX_BYTES,
                )
            )
            task = TaskRecord.from_dict(
                read_json_limited(
                    task_path(cfg.shared_root, task_id),
                    max_bytes=maintenance_steps.SOURCE_RECORD_MAX_BYTES,
                )
            )
        except FileNotFoundError:
            return False
        return (
            attempt.attempt_id == identity["target_id"]
            and attempt.attempt_number == attempt_number
            and attempt.phase == "orphaned"
            and task.attempt_control.get("current_attempt_number") == attempt_number
            and task.attempt_control.get("current_attempt_id") is None
            and task.state.get("projection") == "blocked"
            and task.state.get("reason") == "orphaned_attempt_requires_recovery"
            and not task.claim_control.get("active_claim")
        )
    return kind in {"rank_authority", "full_audit"}


def _advance_maintenance_body(
    cfg: RootConfig,
    *,
    reservation_runtime_root: Path | None,
    max_scan: int,
    local_identity: dict[str, Any] | None,
) -> dict[str, Any]:
    ledger = maintenance_full_audit.create_invocation_ledger(1)
    if getattr(ledger, "operations_remaining", 0) >= 32:
        ledger.charge_operations(operations=32)
    admission = ledger.reserve_operations(maximum_operations=maintenance_full_audit.FULL_AUDIT_OPERATION_RESERVATION)
    if admission is None:
        return {
            "maintenance_state": "waiting",
            "next_due_at": (datetime.now(timezone.utc) + timedelta(seconds=_LOCAL_BLOCKER_REVISIT_SECONDS)).isoformat(),
            "more": False,
            "idle_blocking": True,
            "budget": ledger.report(),
        }
    try:
        group_check_at = _advance_group_working_set(cfg)
        gather_check_at, gather_more = _advance_gather_recovery(cfg)
        sweep_status = _sweep_one_stale_cleanup_cursor(
            cfg,
            local_identity,
            reservation_runtime_root=reservation_runtime_root,
            ledger=ledger,
            admission=admission,
        )
        if sweep_status == "capture_busy":
            if admission is not None and getattr(admission, "_active", False):
                admission.release()
            return _capture_busy_response(ledger.report())
        if sweep_status == "drained":
            return {
                "maintenance_state": "running",
                "next_due_at": None,
                "more": True,
                "idle_blocking": False,
                "budget": ledger.report(),
            }
        progress = _advance_outbox(
            cfg,
            reservation_runtime_root=reservation_runtime_root,
            max_scan=max_scan,
            local_identity=local_identity,
            ledger=ledger,
            admission=admission,
        )
    finally:
        if admission is not None and getattr(admission, "_active", False):
            admission.release()
    if gather_more and progress["maintenance_state"] == "idle":
        return {
            **progress,
            "maintenance_state": "pending",
            "more": True,
            "idle_blocking": False,
        }
    periodic_check_at = group_check_at
    if gather_check_at is not None:
        periodic_check_at = gather_check_at if periodic_check_at is None else min(periodic_check_at, gather_check_at)
    if periodic_check_at is None or progress["maintenance_state"] not in {"idle", "waiting"}:
        return progress
    existing_due = progress.get("next_due_at")
    if isinstance(existing_due, str):
        existing_due = datetime.fromisoformat(existing_due.replace("Z", "+00:00"))
        periodic_check_at = min(periodic_check_at, existing_due)
    return {
        **progress,
        "maintenance_state": "waiting",
        "next_due_at": periodic_check_at.isoformat(),
        "idle_blocking": progress.get("idle_blocking", False),
    }


def advance_maintenance_work(
    cfg: RootConfig,
    *,
    reservation_runtime_root: Path | None,
    max_scan: int = 1,
    local_identity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Advance Group working-set expiry, Gather sidecar reconciliation, and Project maintenance outbox."""
    runtime_root = getattr(cfg, "runtime_root", None)
    if runtime_root is None:
        return _advance_maintenance_body(
            cfg,
            reservation_runtime_root=reservation_runtime_root,
            max_scan=max_scan,
            local_identity=local_identity,
        )
    rt = Path(runtime_root)
    if not rt.resolve().parent.is_dir():
        return _capture_busy_response()
    try:
        guard = cleanup_runtime_guard(rt)
        guard.__enter__()
    except (CaptureBusy, FileNotFoundError):
        return _capture_busy_response()
    try:
        return _advance_maintenance_body(
            cfg,
            reservation_runtime_root=reservation_runtime_root,
            max_scan=max_scan,
            local_identity=local_identity,
        )
    finally:
        guard.__exit__(None, None, None)


def _gather_recovery_cursor_path(cfg: RootConfig) -> Path | None:
    runtime_root = getattr(cfg, "runtime_root", None)
    if runtime_root is None:
        return None
    project_key = hashlib.sha256(str(Path(cfg.shared_root).resolve()).encode("utf-8")).hexdigest()[:16]
    return local_paths(Path(runtime_root))["maintenance_cursors"] / f"gather-recovery-{project_key}.json"


def _load_gather_recovery_cursor(cfg: RootConfig) -> dict[str, Any]:
    runtime_root = getattr(cfg, "runtime_root", None)
    if runtime_root is None or not Path(runtime_root).is_dir():
        return {}
    cursor_path = _gather_recovery_cursor_path(cfg)
    if cursor_path is None:
        return {}
    try:
        doc = read_json(cursor_path)
    except (FileNotFoundError, OSError, ValueError, TypeError):
        return {}
    cursor = doc.get("gather_recovery_cursor") if isinstance(doc, dict) else None
    return dict(cursor) if isinstance(cursor, dict) else {}


def _save_gather_recovery_cursor(cfg: RootConfig, cursor: dict[str, Any]) -> None:
    runtime_root = getattr(cfg, "runtime_root", None)
    if runtime_root is None or not Path(runtime_root).is_dir():
        return
    cursor_path = _gather_recovery_cursor_path(cfg)
    if cursor_path is None:
        return
    try:
        atomic_replace(cursor_path, {"gather_recovery_cursor": dict(cursor)})
    except (OSError, ValueError, TypeError):
        pass


def _advance_gather_recovery(cfg: RootConfig) -> tuple[datetime | None, bool]:
    if cfg is None or not hasattr(cfg, "shared_root"):
        return None, False
    cursor = _load_gather_recovery_cursor(cfg)
    try:
        result = maintenance_steps.advance_gather_recovery_step(cfg, cursor=cursor)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        return datetime.fromtimestamp(time.time() + 5.0, timezone.utc), False
    if result.failure is None and result.cursor != cursor:
        _save_gather_recovery_cursor(cfg, result.cursor)
    return result.next_check_at, result.more


def _advance_group_working_set(cfg: RootConfig) -> datetime | None:
    root = cfg.shared_root
    next_check = None
    try:
        if not is_index_initialized(root):
            return None
        expire_due_groups(cfg, limit=1)
        next_check = next_check_time(root, blocking=False)
        if next_check is None and not has_any_activity_repair(root):
            return None
    except (GroupWorkingSetUnavailable, OSError, ValueError, KeyError, TypeError):
        # The outbox and Group service retain their independent authorities.
        # Retry a temporarily unavailable working set through the idle wake.
        pass
    # Another producer can create an earlier check or leave an activity intent
    # while this partition is active. The first producer wakes an idle Project.
    now = time.time()
    wake_at = now + 60 if next_check is None else min(now + 60, max(now + 1, next_check))
    return datetime.fromtimestamp(wake_at, timezone.utc)


def _build_eligibility_entry(
    descriptor: dict[str, Any],
    phase: str,
    wait_scope: str,
    outcome: dict[str, Any],
    expected_revision: int,
) -> dict[str, Any]:
    identity = descriptor["identity"]
    seconds = _PEER_LOCAL_REVISIT_SECONDS if wait_scope == "peer_local" else _LOCAL_BLOCKER_REVISIT_SECONDS
    cursor = descriptor.get("cursor")
    fallback_task = cursor.get("operation_key") if identity["kind"] == "cleanup" and isinstance(cursor, dict) else None
    return {
        "revisit_at": (datetime.now(timezone.utc) + timedelta(seconds=seconds)).isoformat(),
        "scope": wait_scope,
        "reason": str(outcome.get("reason") or wait_scope),
        "kind": identity["kind"],
        "target_id": identity["target_id"],
        "work_generation": identity["work_generation"],
        "phase": phase,
        "observed_progress_revision": expected_revision,
        "pending_operation_id": outcome.get("pending_operation_id") or identity["target_id"],
        "pending_task_id": outcome.get("pending_task_id") or fallback_task,
        "observed_cleanup_revision": outcome.get("observed_cleanup_revision"),
        "updated_at": utc_now(),
    }


def _finish_local_eligibility(
    cfg: RootConfig,
    *,
    has_runtime: bool,
    expected_id: dict[str, Any],
    snap: dict[str, Any],
    active_keys: set[str] | None,
    active_positions: set[int] | None,
    base_order: list[list[Any]],
    chosen_pos: int | None,
    chosen_due: str | None,
    set_entry: tuple[str, dict[str, Any]] | None = None,
    clear_key: tuple[str, int, int | None] | None = None,
) -> dict[str, Any]:
    if not has_runtime:
        return {}
    return _merge_eligibility(
        cfg,
        expected_id,
        snap,
        active_keys=active_keys,
        active_positions=active_positions,
        local_order_update=base_order,
        rotate_choice=(chosen_pos, chosen_due) if chosen_pos is not None else None,
        set_entry=set_entry,
        clear_key=clear_key,
    )


def _settle_committed_eligibility(
    cfg: RootConfig,
    finish_ctx: dict[str, Any],
    *,
    key: str,
    committed_due: str | None,
    committed_prog_rev: int,
    expected_revision: int,
    target_state: str | None,
    outcome: dict[str, Any],
    is_full_audit: bool = False,
) -> dict[str, Any]:
    terminal = target_state in {"completed", "intervention"}
    should_clear = (
        terminal
        or bool(outcome.get("meaningful_progress"))
        or (committed_prog_rev > expected_revision if is_full_audit else outcome.get("progress_scope") == "shared")
    )
    clear = (key, committed_prog_rev, outcome.get("observed_cleanup_revision"), terminal) if should_clear else None
    return _finish_local_eligibility(cfg, **{**finish_ctx, "chosen_due": committed_due}, clear_key=clear)


def _settle_local_wait(
    cfg: RootConfig,
    descriptor: dict[str, Any],
    key: str,
    outcome: dict[str, Any],
    budget: dict[str, Any],
    finish_ctx: dict[str, Any],
    *,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    wait_scope = str(outcome["wait_scope"])
    entry = _build_eligibility_entry(
        descriptor,
        str(outcome.get("phase") or descriptor["phase"]),
        wait_scope,
        outcome,
        descriptor.get("progress_revision", 0),
    )
    merged = _finish_local_eligibility(cfg, **finish_ctx, set_entry=(key, entry))
    wait_state = _project_wait_state(cfg, descriptor, due_at=entry["revisit_at"], local_eligibility=merged or None)
    base: dict[str, Any] = {
        **(extra or {}),
        "maintenance_state": "waiting",
        "descriptor": descriptor,
        "descriptor_identity": descriptor["identity"],
        "phase": descriptor["phase"],
        "cursor": descriptor["cursor"],
        "next_due_at": wait_state["next_due_at"] or entry["revisit_at"],
        "idle_blocking": wait_state["idle_blocking"],
        "more": wait_state["more"],
        "needs_confirmation": wait_state.get("needs_confirmation", extra is not None),
        "reason": entry["reason"],
        "budget": budget,
    }
    if extra is not None:
        base["local_eligibility"] = merged
    return base


def _select_work_with_local_state(
    cfg: RootConfig,
    *,
    max_scan: int,
    has_runtime: bool,
    snap: dict[str, Any],
) -> dict[str, Any]:
    if not has_runtime:
        return select_due_work(cfg, max_scan=max_scan, include_idle_blocking=True)
    kwargs: dict[str, Any] = {
        "max_scan": max_scan,
        "include_idle_blocking": True,
        "include_active_keys": True,
    }
    if snap["entries"]:
        kwargs["local_eligibility"] = snap["entries"]
    if snap["local_order"]:
        kwargs["local_order"] = snap["local_order"]
    return select_due_work(cfg, **kwargs)


def _advance_outbox(
    cfg: RootConfig,
    *,
    reservation_runtime_root: Path | None,
    max_scan: int,
    local_identity: dict[str, Any] | None = None,
    ledger: Any | None = None,
    admission: Any | None = None,
) -> dict[str, Any]:
    has_runtime = getattr(cfg, "runtime_root", None) is not None
    expected_id = _eligibility_identity(cfg, local_identity)
    snap = _snapshot_eligibility(cfg, expected_id) if has_runtime else _empty_eligibility(expected_id)
    ledger = ledger or maintenance_full_audit.create_invocation_ledger(1)
    actual_cost = maintenance_full_audit.FULL_AUDIT_OPERATION_RESERVATION
    if admission is not None:
        reservation = admission
    else:
        ledger.charge_operations(operations=32)
        reservation = ledger.reserve_operations(maximum_operations=actual_cost)
    try:
        selection = _select_work_with_local_state(cfg, max_scan=max_scan, has_runtime=has_runtime, snap=snap)
        finish_ctx: dict[str, Any] = {
            "has_runtime": has_runtime,
            "expected_id": expected_id,
            "snap": snap,
            "active_keys": selection.get("active_keys") if has_runtime else None,
            "active_positions": selection.get("active_positions") if has_runtime else None,
            "base_order": list(selection["local_order"]) if "local_order" in selection else list(snap["local_order"]),
            "chosen_pos": selection.get("chosen_queue_position"),
            "chosen_due": selection.get("chosen_slot_due_at"),
        }
        descriptor = selection["descriptor"]
        if descriptor is None:
            if reservation is not None:
                reservation.release()
            _finish_local_eligibility(cfg, **{**finish_ctx, "chosen_pos": None})
            state = "pending" if selection.get("more") else "waiting" if selection.get("next_due_at") else "idle"
            idle_blocking = (
                state == "waiting" and bool(selection.get("idle_blocking"))
                if "idle_blocking" in selection
                else (
                    state == "waiting"
                    and (
                        has_idle_blocking_waiting_work(cfg) if cfg is not None and hasattr(cfg, "shared_root") else True
                    )
                )
            )
            return {
                "maintenance_state": state,
                "next_due_at": selection.get("next_due_at"),
                "more": selection.get("more", False),
                "idle_blocking": idle_blocking,
                "budget": ledger.report(),
            }

        identity = descriptor["identity"]
        kind = identity["kind"]
        key = _identity_key(identity)
        if descriptor["state"] == "prepared":
            if _prepared_truth_committed(cfg, descriptor):
                cursor = descriptor.get("cursor")
                has_business_wake = isinstance(cursor, dict) and cursor.get("activation_mode") == "business"
                descriptor = activate_work(cfg, descriptor, publish_activation=not has_business_wake)
            else:
                due_at = (datetime.now(timezone.utc) + timedelta(seconds=1)).isoformat()
                committed = update_work(
                    cfg,
                    kind=kind,
                    target_id=identity["target_id"],
                    work_generation=identity["work_generation"],
                    state="prepared",
                    due_at=due_at,
                    failure={"code": "producer_handoff_pending", "type": "TransientWait"},
                    publish_activation=False,
                    expected_revision=descriptor["progress_revision"],
                )
                if reservation is not None:
                    reservation.release()
                merged = _finish_local_eligibility(cfg, **{**finish_ctx, "chosen_due": committed.get("due_at")})
                return _descriptor_progress(cfg, committed, ledger.report(), local_eligibility=merged or None)

        if kind == "full_audit":
            audit_kwargs: dict[str, Any] = {
                "reservation_runtime_root": reservation_runtime_root,
                "max_work_items": 1,
                "ledger": ledger,
                "admission": reservation,
                "create_if_missing": False,
                "create_successor": False,
                "create_successor_on_change": True,
            }
            if local_identity is not None:
                audit_kwargs["local_identity"] = local_identity
            progress = maintenance_full_audit.advance_full_audit(cfg, **audit_kwargs)
            if progress.get("skip_local_partition_writes"):
                return _capture_busy_response(ledger.report())
            target_state = progress.get("maintenance_state")
            wait_scope = progress.get("wait_scope")
            if wait_scope in {"peer_local", "local_blocker"}:
                return _settle_local_wait(cfg, descriptor, key, progress, ledger.report(), finish_ctx, extra=progress)
            if target_state == "idle":
                retire_work(
                    cfg,
                    kind=kind,
                    target_id=identity["target_id"],
                    work_generation=identity["work_generation"],
                    expected_revision=descriptor["progress_revision"],
                    proof={"source": "full_audit_scope_absent"},
                )
            elif target_state == "completed":
                retire_work(
                    cfg,
                    kind=kind,
                    target_id=identity["target_id"],
                    work_generation=identity["work_generation"],
                    proof={"source": "full_audit", "capture_id": progress.get("scope", {}).get("capture_id")},
                )
            elif target_state == "intervention":
                retire_work(
                    cfg,
                    kind=kind,
                    target_id=identity["target_id"],
                    work_generation=identity["work_generation"],
                    state="intervention",
                    proof={"failure": progress.get("failure") or progress.get("intervention")},
                )
            committed_audit = (
                read_work(
                    cfg,
                    kind=kind,
                    target_id=identity["target_id"],
                    work_generation=identity["work_generation"],
                )
                if finish_ctx["has_runtime"]
                else None
            )
            committed_due = committed_audit.get("due_at") if committed_audit is not None else finish_ctx["chosen_due"]
            committed_rev = (
                committed_audit.get("progress_revision", descriptor.get("progress_revision", 0))
                if committed_audit is not None
                else descriptor.get("progress_revision", 0)
            )
            _settle_committed_eligibility(
                cfg,
                finish_ctx,
                key=key,
                committed_due=committed_due,
                committed_prog_rev=committed_rev,
                expected_revision=descriptor.get("progress_revision", 0),
                target_state=target_state,
                outcome=progress,
                is_full_audit=True,
            )
            if target_state in {"idle", "waiting"}:
                return {**progress, "needs_confirmation": True}
            return progress

        actual_cost = maintenance_full_audit.PHASE_OPERATION_RESERVATIONS.get(kind, 128)
        if reservation is None:
            if kind == "group_cancel" and descriptor["state"] in {"pending", "running"}:
                return {"maintenance_state": "pending", "descriptor": descriptor, "budget": ledger.report()}
            due = (datetime.now(timezone.utc) + timedelta(seconds=_LOCAL_BLOCKER_REVISIT_SECONDS)).isoformat()
            return {
                "maintenance_state": "waiting",
                "next_due_at": due,
                "more": False,
                "idle_blocking": True,
                "budget": ledger.report(),
            }
        ledger.consume_semantic_item()
        try:
            if kind in {"cleanup", "group_cancel", "submission"}:
                outcome = _advance_operation_work(
                    cfg,
                    descriptor,
                    reservation_runtime_root=reservation_runtime_root,
                    local_identity=local_identity,
                )
            else:
                outcome = _advance_projection_work(
                    cfg,
                    descriptor,
                    reservation_runtime_root=reservation_runtime_root,
                )
        except GroupSettlementPending:
            outcome = {"state": "registered"}
        except CaptureBusy:
            return _capture_busy_response(ledger.report())
        except (AttributeError, FileNotFoundError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
            if maintenance_steps.is_transient_failure(exc):
                outcome = {"state": "waiting", "reason": type(exc).__name__, "deferred": True}
            else:
                outcome = {"state": "intervention", "reason": type(exc).__name__}
    finally:
        if reservation is not None and getattr(reservation, "_active", False):
            reservation.commit(actual_operations=actual_cost)

    if outcome.get("skip_local_partition_writes"):
        return _capture_busy_response(ledger.report())

    state = outcome.get("state")
    wait_scope = outcome.get("wait_scope")
    progress_scope = outcome.get("progress_scope")
    expected_revision = descriptor["progress_revision"]
    if state == "waiting" and wait_scope in {"peer_local", "local_blocker"}:
        return _settle_local_wait(cfg, descriptor, key, outcome, ledger.report(), finish_ctx)

    if (
        state == "running"
        and progress_scope == "local"
        and descriptor["state"] == "running"
        and descriptor.get("retry_count", 0) == 0
        and descriptor.get("failure") is None
    ):
        _finish_local_eligibility(
            cfg, **finish_ctx, clear_key=(key, expected_revision, outcome.get("observed_cleanup_revision"))
        )
        return {
            "maintenance_state": "running",
            "descriptor": descriptor,
            "descriptor_identity": identity,
            "phase": descriptor["phase"],
            "cursor": descriptor["cursor"],
            "next_due_at": None,
            "idle_blocking": False,
            "more": True,
            "budget": ledger.report(),
        }

    latest = read_work(
        cfg,
        kind=kind,
        target_id=identity["target_id"],
        work_generation=identity["work_generation"],
    )
    if latest is not None and (
        latest["state"] in {"completed", "intervention", "superseded"}
        or state == "registered"
        or latest["progress_revision"] != expected_revision
    ):
        merged = _finish_local_eligibility(
            cfg,
            **{**finish_ctx, "chosen_due": latest.get("due_at")},
            clear_key=(key, latest["progress_revision"], outcome.get("observed_cleanup_revision")),
        )
        return _descriptor_progress(cfg, latest, ledger.report(), local_eligibility=merged or None)
    if state == "completed":
        committed = retire_work(
            cfg,
            kind=kind,
            target_id=identity["target_id"],
            work_generation=identity["work_generation"],
            expected_revision=expected_revision,
            proof=outcome.get("proof") or {"source": "maintenance_completion_fence"},
        )
    elif state == "intervention":
        committed = retire_work(
            cfg,
            kind=kind,
            target_id=identity["target_id"],
            work_generation=identity["work_generation"],
            state="intervention",
            expected_revision=expected_revision,
            proof={"code": outcome.get("reason") or "maintenance_intervention"},
        )
    elif state == "waiting":
        due_at, retry_count, failure = next_descriptor_retry(descriptor, outcome.get("reason"))
        committed = update_work(
            cfg,
            kind=kind,
            target_id=identity["target_id"],
            work_generation=identity["work_generation"],
            state="waiting",
            phase=str(outcome.get("phase") or descriptor["phase"]),
            cursor=outcome.get("cursor", descriptor["cursor"]),
            due_at=due_at,
            retry_count=None if kind == "group_cancel" and outcome.get("deferred") else retry_count,
            failure=failure,
            expected_revision=expected_revision,
            meaningful_progress=bool(outcome.get("meaningful_progress")),
        )
    else:
        committed = update_work(
            cfg,
            kind=kind,
            target_id=identity["target_id"],
            work_generation=identity["work_generation"],
            state="running",
            phase=str(outcome.get("phase") or descriptor["phase"]),
            cursor=outcome.get("cursor", descriptor["cursor"]),
            due_at=utc_now(),
            retry_count=0 if outcome.get("meaningful_progress") else descriptor["retry_count"],
            failure=None if outcome.get("meaningful_progress") else descriptor.get("failure"),
            expected_revision=expected_revision,
            meaningful_progress=bool(outcome.get("meaningful_progress")),
        )
    merged_entries = _settle_committed_eligibility(
        cfg,
        finish_ctx,
        key=key,
        committed_due=committed.get("due_at"),
        committed_prog_rev=committed.get("progress_revision", expected_revision),
        expected_revision=expected_revision,
        target_state=state,
        outcome=outcome,
    )
    return _descriptor_progress(cfg, committed, ledger.report(), local_eligibility=merged_entries or None)


def _descriptor_progress(
    cfg: RootConfig,
    record: dict[str, Any],
    budget: dict[str, Any],
    *,
    local_eligibility: dict[str, Any] | None = None,
) -> dict[str, Any]:
    state = "waiting" if record["state"] == "prepared" else record["state"]
    result = {
        "maintenance_state": state,
        "descriptor": record,
        "descriptor_identity": record["identity"],
        "phase": record["phase"],
        "cursor": record["cursor"],
        "next_due_at": None,
        "idle_blocking": False,
        "budget": budget,
    }
    if state == "waiting":
        result.update(_project_wait_state(cfg, record, due_at=record["due_at"], local_eligibility=local_eligibility))
    return result
