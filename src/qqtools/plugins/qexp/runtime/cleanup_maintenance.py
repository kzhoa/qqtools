"""Runtime-owned bounded cleanup maintenance."""

from __future__ import annotations

import errno
import json
import os
import shutil
import stat
from collections.abc import Callable, Iterable
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

from ..config_types import RootConfig
from .claims import reconcile_claim_archives
from .cleanup_waivers import (
    apply_unregistered_machine_waivers,
    preview_automatic_cleanup_waivers,
    resolve_automatic_cleanup_waivers,
)
from .dependency_projection import (
    ProjectionUnavailable,
    begin_mutation,
    complete_mutation,
    mark_degraded,
    projected_dependents,
    remove_task_from_projection,
)
from .directory_capture import directory_stream, read_directory_entry
from .events import write_event
from .group_discovery.task_change_journal import record_task_change
from .group_namespace import read_group
from .locks import dependency_lock, exclusive, schema_writer_lock, sorted_group_task_locks
from .maintenance_hooks import current_maintenance_hooks
from .operation_store import active_operation_path, archive_operation, archived_operation_path, locate_operation_path
from .paths import attempt_path, local_paths, shared_paths, task_path
from .progress import cleanup_shared_progress
from .progress_cleanup_v3 import cleanup_shared_progress_v3
from .progress_v2 import cleanup_shared_progress_v2
from .records import AttemptRecord, TaskRecord, utc_now, validate_identifier
from .responsibility import responsibility_root
from .responsibility_capture import CaptureBusy, capture_cleanup_guard, cleanup_runtime_guard
from .responsibility_cleanup import (
    CLEANUP_FORMAT,
    FLAT_EVIDENCE,
    CleanupRequest,
    complete_cleanup,
    writers_are_quiescent,
)
from .responsibility_store import Conflict, Ledger, Unavailable
from .store import CASConflict, atomic_replace, create_if_absent, persisted_json_bytes, read_json, read_json_limited
from .tasks import delete_task, load_task, save_task

_LOCAL_CURSOR_FORMAT = "qexp-cleanup-local-cursor-v1"
_MAX_LOCAL_HARD_OPS = 256
_MAX_MAILBOX_CHILDREN_PER_SLICE = 16
_MAX_OPERATION_BYTES = 1_048_576
_MAX_CHURN_RETRIES = 2
_FINALIZATION_STAGES = frozenset(
    {
        "await_ack",
        "dependency_scan",
        "claim_archives",
        "group_snapshot_task",
        "group_snapshot_attempt",
        "attempts_delete",
        "logs_delete",
        "progress_delete",
        "progress_v2_delete",
        "deadline_index",
        "task_delete",
    }
)
_SHARED_WAIT_REASONS = frozenset({"schema_lock_busy", "dependency_lock_busy", "progress_lock_busy"})
_LOCAL_BLOCKER_PREFIXES = (
    "writer_capture_pending",
    "local_writer_unresolved:",
    "local_cleanup_pending:",
    "local_attempt_not_terminal:",
    "unmatched_local_cleanup_pending",
    "local_directory_churn_retry",
)
_RESERVATION_KINDS = ("active", "provisional", "cpu_active", "cpu_provisional")


def _local_cursor_path(runtime_root: Path, operation_id: str) -> Path:
    validate_identifier(operation_id, "operation_id")
    return runtime_root / "maintenance-cursors" / f"cleanup-local-{operation_id}.json"


def build_local_identity(cfg: RootConfig, local_identity: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return canonical machine-local continuation/eligibility identity dict."""
    raw = local_identity if isinstance(local_identity, dict) else {}
    return {
        "machine_name": cfg.machine_name,
        "runtime_root": str(cfg.runtime_root),
        "runtime_id": raw.get("runtime_id") if isinstance(raw.get("runtime_id"), str) else None,
        "registration_generation": raw.get("registration_generation")
        if isinstance(raw.get("registration_generation"), str)
        else None,
    }


def _identity_matches(stored: dict[str, Any], expected: dict[str, Any]) -> bool:
    if stored.get("machine_name") != expected["machine_name"] or stored.get("runtime_root") != expected["runtime_root"]:
        return False
    return all(
        expected[k] is None or stored.get(k) is None or stored.get(k) == expected[k]
        for k in ("runtime_id", "registration_generation")
    )


def _dir_stamp(directory: Path) -> list[int] | None:
    try:
        st = os.stat(directory, follow_symlinks=False)
    except FileNotFoundError:
        return None
    return [st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size]


def _res(
    state: str,
    reason: str | None = None,
    *,
    cursor: dict[str, Any] | None = None,
    wait_scope: str | None = None,
    progress_scope: str | None = None,
    meaningful_progress: bool = False,
    skip_local_partition_writes: bool = False,
    op_id: str | None = None,
    task_id: str | None = None,
    rev: int | None = None,
    detail: str | None = None,
    **extra: Any,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "state": state,
        "wait_scope": wait_scope,
        "progress_scope": progress_scope,
        "meaningful_progress": meaningful_progress,
        "skip_local_partition_writes": skip_local_partition_writes,
        "pending_operation_id": op_id,
        "pending_task_id": task_id,
        "observed_cleanup_revision": rev,
        **extra,
    }
    if reason is not None:
        out["reason"] = reason
    if cursor is not None:
        out["cursor"] = cursor
    if detail is not None:
        out["detail"] = detail
    return out


def _unlink_record(path: Path, removed: list[str] | None = None) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        return
    if removed is not None:
        removed.append(str(path))


def _drain_mailbox_children(
    mailbox: Path,
    *,
    offset: int = 0,
    dir_stamp: list[int] | None = None,
    saw_unlink: bool = False,
    max_ops: int | None = None,
    removed: list[str] | None = None,
) -> tuple[bool, int, list[int] | None, bool, str | None]:
    """Bounded context-first mailbox drain with unchanged-stamp EOF proof.

    Returns ``(complete, next_offset, dir_stamp, saw_unlink, error_reason)``.
    """
    budget = min(max_ops, _MAX_LOCAL_HARD_OPS) if (type(max_ops) is int and max_ops > 0) else None
    ops = 0
    if offset == 0 and dir_stamp is None:
        dir_stamp = _dir_stamp(mailbox)
    try:
        while True:
            with directory_stream(mailbox, offset) as advance:
                name, _ = advance()
                while name is not None:
                    child = mailbox / name
                    if child.is_dir() and not child.is_symlink():
                        return False, offset, dir_stamp, saw_unlink, "local_progress_mailbox_nested"
                    _unlink_record(child, removed)
                    saw_unlink = True
                    ops += 1
                    if budget is not None and ops >= budget:
                        return False, 0, _dir_stamp(mailbox), True, None
                    name, _ = advance()
            cur_stamp = _dir_stamp(mailbox)
            if not saw_unlink and (dir_stamp is None or cur_stamp is None or cur_stamp == dir_stamp):
                break
            offset, saw_unlink, dir_stamp = 0, False, cur_stamp
            ops += 1
            if budget is not None and ops >= budget:
                return False, 0, dir_stamp, False, None
    except FileNotFoundError:
        return True, 0, None, False, None
    try:
        mailbox.rmdir()
    except FileNotFoundError:
        pass
    except OSError as exc:
        if exc.errno in {errno.ENOTEMPTY, errno.EEXIST}:
            return False, 0, None, False, None
        raise
    else:
        if removed is not None:
            removed.append(str(mailbox))
    return True, 0, None, False, None


def cleanup_known_attempt_local_progress(
    cfg: RootConfig, attempt_id: str, *, max_mailbox_children: int | None = None
) -> tuple[list[str], bool]:
    """O(1) context-first local progress cleanup for one known Attempt (no context globs)."""
    validate_identifier(attempt_id, "attempt_id")
    if attempt_id in {".", ".."}:
        raise ValueError("attempt_id must be a valid identifier")
    rt, removed = Path(cfg.runtime_root), []
    # Context-first per qexp_live_progress.md: contexts -> coordinator -> mailbox -> observed/diagnostics.
    for ctx_dir in ("progress-v3-contexts", "progress-v2-contexts", "progress-contexts"):
        _unlink_record(rt / ctx_dir / f"{attempt_id}.json", removed)
    for version in (3, 2, 1):
        _unlink_record(rt / "progress-coordinator" / f"v{version}" / f"{attempt_id}.json", removed)
    complete, *_ = _drain_mailbox_children(rt / "progress" / attempt_id, max_ops=max_mailbox_children, removed=removed)
    if complete:
        for obs in ("progress-v3-observed", "progress-v2-observed", "progress-observed", "progress-diagnostics"):
            _unlink_record(rt / obs / f"{attempt_id}.json", removed)
    return removed, complete


def _load_local_cursor(
    cfg: RootConfig, operation_id: str, expected: dict[str, Any]
) -> tuple[dict[str, Any] | None, str | None, bool]:
    path = _local_cursor_path(cfg.runtime_root, operation_id)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, None, False
    except (ValueError, TypeError):
        return None, "cleanup_local_cursor_corrupt", True
    if (
        not isinstance(data, dict)
        or data.get("format") != _LOCAL_CURSOR_FORMAT
        or data.get("operation_id") != operation_id
        or not isinstance(data.get("cursor"), dict)
        or not isinstance(data.get("identity"), dict)
        or (data.get("active_handoff") is not None and not isinstance(data.get("active_handoff"), dict))
    ):
        return None, "cleanup_local_cursor_corrupt", True
    identity = data["identity"]
    if _identity_matches(identity, expected):
        return data, None, True
    if (
        identity.get("machine_name") == expected["machine_name"]
        and identity.get("runtime_root") == expected["runtime_root"]
        and (
            data.get("active_handoff") is not None
            or data.get("queued_handoffs")
            or data.get("consumed_legacy_handoffs")
        )
    ):
        return (
            {
                "format": _LOCAL_CURSOR_FORMAT,
                "operation_id": operation_id,
                **({"task_id": data["task_id"]} if isinstance(data.get("task_id"), str) else {}),
                "identity": expected,
                "cursor": {"operation_id": operation_id, "stage": "attempts", "offset": 0},
                "active_handoff": data.get("active_handoff"),
                **(
                    {"queued_handoffs": data["queued_handoffs"]}
                    if isinstance(data.get("queued_handoffs"), list) and data["queued_handoffs"]
                    else {}
                ),
                **(
                    {"consumed_legacy_handoffs": data["consumed_legacy_handoffs"]}
                    if isinstance(data.get("consumed_legacy_handoffs"), list) and data["consumed_legacy_handoffs"]
                    else {}
                ),
            },
            None,
            True,
        )
    return None, None, True


def _save_local_cursor(cfg: RootConfig, operation_id: str, local_cursor: dict[str, Any]) -> None:
    atomic_replace(_local_cursor_path(cfg.runtime_root, operation_id), local_cursor)


def _unlink_local_cursor_if_drained(cfg: RootConfig, operation_id: str) -> bool:
    """Unlink local continuation only when it has no durable ``active_handoff`` or ``queued_handoffs``."""
    path = _local_cursor_path(cfg.runtime_root, operation_id)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return True
    except (ValueError, TypeError, OSError):
        return False
    if isinstance(data, dict) and (data.get("active_handoff") is not None or data.get("queued_handoffs")):
        return False
    path.unlink(missing_ok=True)
    return True


def _load_authoritative_cleanup(cfg: RootConfig, task_id: str, operation_id: str) -> dict[str, Any] | None:
    """Load real active or archived cleanup operation matching ``operation_id``."""
    for candidate in (active_operation_path(cfg, "cleanup", task_id), archived_operation_path(cfg, "cleanup", task_id)):
        if not candidate.exists():
            continue
        try:
            cleanup = read_json_limited(
                candidate, max_bytes=_MAX_OPERATION_BYTES, record_type="maintenance_cleanup"
            ).get("cleanup", {})
        except (OSError, ValueError, TypeError):
            return None
        if isinstance(cleanup, dict) and cleanup.get("operation_id") == operation_id:
            return cleanup
    return None


def _handoff_task_id(handoff: dict[str, Any] | None) -> str | None:
    if not isinstance(handoff, dict):
        return None
    direct = handoff.get("task_id")
    if isinstance(direct, str) and direct:
        return direct
    payload = handoff.get("payload")
    if isinstance(payload, dict) and isinstance(payload.get("task_id"), str) and payload["task_id"]:
        return payload["task_id"]
    return None


def resolve_cleanup_handoff_authority(
    cfg: RootConfig,
    operation_id: str,
    local_cursor: dict[str, Any] | None,
    *,
    cleanup: dict[str, Any] | None = None,
    reservation_runtime_root: Path | None = None,
) -> tuple[dict[str, Any] | None, str | None, bool]:
    """Validate ownership of a local cleanup handoff against active/archived truth.

    Rejects ANY contradiction across ``operation_id``, ``local_cursor.task_id``,
    ``handoff.operation_id``, ``handoff.task_id``, and ``handoff.payload.task_id``
    (P1-3). Returns ``(cleanup, error_or_wait_reason, is_live_pending_for_me)``.
    """
    _ = reservation_runtime_root
    handoff = local_cursor.get("active_handoff") if isinstance(local_cursor, dict) else None
    cursor_tid = (
        local_cursor.get("task_id")
        if isinstance(local_cursor, dict) and isinstance(local_cursor.get("task_id"), str)
        else None
    )
    handoff_op = (
        handoff.get("operation_id")
        if isinstance(handoff, dict) and isinstance(handoff.get("operation_id"), str)
        else None
    )
    handoff_direct_tid = (
        handoff.get("task_id") if isinstance(handoff, dict) and isinstance(handoff.get("task_id"), str) else None
    )
    raw_payload = handoff.get("payload") if isinstance(handoff, dict) else None
    handoff_payload_tid = (
        raw_payload.get("task_id")
        if isinstance(raw_payload, dict) and isinstance(raw_payload.get("task_id"), str)
        else None
    )
    cleanup_tid = (
        cleanup.get("task_id") if isinstance(cleanup, dict) and isinstance(cleanup.get("task_id"), str) else None
    )
    # Reject contradictions between ANY present task_id or operation_id fields.
    present_tids = {t for t in (cursor_tid, handoff_direct_tid, handoff_payload_tid, cleanup_tid) if t}
    if len(present_tids) > 1 or (handoff_op is not None and handoff_op != operation_id):
        return None, "cleanup_handoff_identity_mismatch", False
    task_id = next(iter(present_tids), None)
    if not isinstance(task_id, str) or not task_id:
        return None, "cleanup_operation_unavailable", False
    if cleanup is None:
        cleanup = _load_authoritative_cleanup(cfg, task_id, operation_id)
    if not isinstance(cleanup, dict):
        return None, "cleanup_operation_unavailable", False
    if cleanup.get("operation_id") != operation_id or cleanup.get("task_id") != task_id:
        return None, "cleanup_handoff_identity_mismatch", False
    required = cleanup.get("required_machines", [])
    if not isinstance(required, list) or cfg.machine_name not in required:
        return None, "cleanup_handoff_identity_mismatch", False
    acks = cleanup.get("acknowledgements", {})
    is_live = cleanup.get("state") in {"preparing", "waiting_ack"} and (
        not isinstance(acks, dict) or cfg.machine_name not in acks
    )
    return cleanup, None, is_live


def _handoff_covers(existing: dict[str, Any], incoming: dict[str, Any]) -> bool:
    """Return True if ``existing`` already covers ``incoming`` (version-aware for progress, P1-4)."""
    if existing == incoming:
        return True
    if existing.get("kind") != incoming.get("kind"):
        return False
    if existing.get("attempt_id") != incoming.get("attempt_id") or _handoff_task_id(existing) != _handoff_task_id(
        incoming
    ):
        return False
    if existing.get("kind") == "progress_artifacts":
        if existing.get("all_versions"):
            return True
        if incoming.get("all_versions"):
            return False
        return (existing.get("version"), existing.get("extended_progress_version", 2)) == (
            incoming.get("version"),
            incoming.get("extended_progress_version", 2),
        )
    return True


def _enqueue_handoff(local_cursor: dict[str, Any], handoff: dict[str, Any]) -> None:
    """Set ``active_handoff`` or append to ``queued_handoffs`` (version-aware dedup)."""
    active = local_cursor.get("active_handoff")
    if active is None:
        local_cursor["active_handoff"] = handoff
        return
    if _handoff_covers(active, handoff):
        return
    queued = local_cursor.setdefault("queued_handoffs", [])
    if isinstance(queued, list) and not any(isinstance(q, dict) and _handoff_covers(q, handoff) for q in queued):
        queued.append(handoff)


def _advance_queued_handoff(local_cursor: dict[str, Any]) -> bool:
    """Pop next queued handoff into ``active_handoff``. Returns True if another handoff remains."""
    queued = local_cursor.get("queued_handoffs")
    if isinstance(queued, list) and queued:
        local_cursor["active_handoff"] = queued.pop(0)
        if not queued:
            local_cursor.pop("queued_handoffs", None)
        return True
    local_cursor["active_handoff"] = None
    return False


def _has_known_attempt_progress_artifacts(cfg: RootConfig, attempt_id: str) -> bool:
    rt = Path(cfg.runtime_root)
    return (
        any(
            (rt / name / f"{attempt_id}.json").exists()
            for name in (
                "progress-v3-contexts",
                "progress-v2-contexts",
                "progress-contexts",
                "progress-coordinator/v3",
                "progress-coordinator/v2",
                "progress-coordinator/v1",
                "progress-v3-observed",
                "progress-v2-observed",
                "progress-observed",
                "progress-diagnostics",
            )
        )
        or (rt / "progress" / attempt_id).exists()
    )


def _drain_progress_handoff(
    cfg: RootConfig, handoff: dict[str, Any], *, max_local_ops: int | None = None
) -> tuple[dict[str, Any] | None, list[str], str | None]:
    attempt_id = handoff.get("attempt_id")
    all_versions = bool(handoff.get("all_versions"))
    version = handoff.get("version")
    if not isinstance(attempt_id, str) or attempt_id in {".", ".."} or (not all_versions and version not in {1, 2}):
        return handoff, [], "local_progress_identity_invalid"
    try:
        validate_identifier(attempt_id, "progress_attempt_id")
    except (TypeError, ValueError):
        return handoff, [], "local_progress_identity_invalid"
    rt = Path(cfg.runtime_root)
    if all_versions:
        ctx_paths = [
            rt / d / f"{attempt_id}.json" for d in ("progress-v3-contexts", "progress-v2-contexts", "progress-contexts")
        ]
        coord_paths = [rt / "progress-coordinator" / f"v{v}" / f"{attempt_id}.json" for v in (3, 2, 1)]
        tail_paths = [
            rt / d / f"{attempt_id}.json"
            for d in ("progress-v3-observed", "progress-v2-observed", "progress-observed", "progress-diagnostics")
        ]
    else:
        ext = handoff.get("extended_progress_version", 2) if version == 2 else 1
        if version == 2 and (type(ext) is not int or ext not in {2, 3}):
            return handoff, [], "local_progress_cursor_invalid"
        ctx_name = f"progress-v{ext}-contexts" if version == 2 else "progress-contexts"
        obs_name = f"progress-v{ext}-observed" if version == 2 else "progress-observed"
        ctx_paths = [rt / ctx_name / f"{attempt_id}.json"]
        coord_paths = [rt / "progress-coordinator" / f"v{ext}" / f"{attempt_id}.json"]
        tail_paths = [rt / obs_name / f"{attempt_id}.json", rt / "progress-diagnostics" / f"{attempt_id}.json"]
    removed: list[str] = []
    if not handoff.get("context_unlinked"):
        # Context FIRST, then coordinator cadence files (qexp_live_progress.md).
        for path in ctx_paths:
            _unlink_record(path, removed)
        for path in coord_paths:
            _unlink_record(path, removed)
        handoff["context_unlinked"], handoff["artifact_index"] = True, 1
        if max_local_ops == 0:
            return handoff, removed, None
    mb_cap = (
        min(max_local_ops, _MAX_MAILBOX_CHILDREN_PER_SLICE)
        if (type(max_local_ops) is int and max_local_ops > 0)
        else _MAX_MAILBOX_CHILDREN_PER_SLICE
    )
    complete, next_off, stamp, saw_unlink, err = _drain_mailbox_children(
        rt / "progress" / attempt_id,
        offset=max(0, int(handoff.get("mailbox_offset", 0))),
        dir_stamp=handoff.get("mailbox_dir_stamp"),
        saw_unlink=bool(handoff.get("mailbox_saw_unlink", False)),
        max_ops=mb_cap,
        removed=removed,
    )
    if err is not None:
        return handoff, removed, err
    if not complete:
        handoff.update({"mailbox_offset": next_off, "mailbox_dir_stamp": stamp, "mailbox_saw_unlink": saw_unlink})
        return handoff, removed, None
    for path in tail_paths:
        _unlink_record(path, removed)
    return None, removed, None


def _drain_known_or_receipt_handoff(
    cfg: RootConfig,
    handoff: dict[str, Any],
    cleanup: dict[str, Any],
    *,
    attempt_id: str,
    payload: dict[str, Any],
) -> tuple[dict[str, Any] | None, str, str | None, list[str]]:
    """Unified executor for ``known_attempt_verify`` and ``receipt_child`` handoffs (P1-5)."""
    from .responsibility_task_cleanup import cleanup_unmatched_attempt_evidence_step

    task_id = payload.get("task_id")
    if not isinstance(task_id, str) or not task_id:
        return handoff, "intervention", "cleanup_receipt_cursor_invalid", []
    number = payload.get("attempt_number")
    if type(number) is int and number > 0:
        attempt_file = attempt_path(cfg.shared_root, task_id, number)
        if attempt_file.exists():
            attempt = AttemptRecord.from_dict(read_json(attempt_file))
            if attempt.attempt_id != attempt_id or attempt.task_id != task_id:
                return handoff, "intervention", "cleanup_receipt_attempt_mismatch", []
            if attempt.machine_name != cfg.machine_name:
                return handoff, "intervention", "local_attempt_owner_mismatch", []
            try:
                removed, blockers, next_page_cursor = _cleanup_known_attempt_step(
                    cfg,
                    attempt,
                    max_mailbox_children=_MAX_MAILBOX_CHILDREN_PER_SLICE,
                    bucket_page_cursor=handoff.get("bucket_page_cursor"),
                    max_pages=1,
                    clean_progress=False,
                    is_replay=True,
                )
            except Conflict as exc:
                return handoff, "intervention", f"cleanup_receipt_{type(exc).__name__}", []
            if next_page_cursor is not None:
                return {**handoff, "bucket_page_cursor": next_page_cursor}, "in_progress", None, removed
            if blockers:
                return handoff, "waiting", blockers[0], removed
            return None, "completed", None, removed
    # Shared Attempt missing (or no attempt_number): fall through to unmatched/dense-page check (P1-2/P1-5).
    try:
        outcome = cleanup_unmatched_attempt_evidence_step(
            cfg,
            cleanup,
            attempt_id,
            payload,
            bucket_page_cursor=handoff.get("bucket_page_cursor"),
            max_pages=1,
            allow_completed_cleanup=cleanup.get("state") == "completed",
        )
    except (Conflict, OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        return handoff, "intervention", f"cleanup_receipt_{type(exc).__name__}", []
    if outcome.get("complete"):
        return None, "completed", None, []
    if outcome.get("state") == "in_progress":
        return {**handoff, "bucket_page_cursor": outcome.get("bucket_page_cursor")}, "in_progress", None, []
    return handoff, "waiting", str(outcome.get("reason") or "unmatched_local_cleanup_pending"), []


def _drain_active_handoff(
    cfg: RootConfig,
    handoff: dict[str, Any],
    *,
    local_cursor: dict[str, Any] | None = None,
    cleanup: dict[str, Any] | None = None,
    operation_id: str | None = None,
    max_local_ops: int | None = None,
) -> tuple[dict[str, Any] | None, str, str | None, list[str]]:
    """Drain one ``progress_artifacts``, ``receipt_child``, or ``known_attempt_verify`` handoff."""
    # P1-3: mandatory authority check using the ACTUAL persisted local_cursor.
    op_id = operation_id or (handoff.get("operation_id") if isinstance(handoff.get("operation_id"), str) else None)
    if not isinstance(op_id, str) or not op_id:
        op_id = (
            cleanup.get("operation_id")
            if isinstance(cleanup, dict) and isinstance(cleanup.get("operation_id"), str)
            else None
        )
    if isinstance(op_id, str) and op_id:
        cursor_for_auth = local_cursor if isinstance(local_cursor, dict) else {"active_handoff": handoff}
        cleanup, auth_err, _ = resolve_cleanup_handoff_authority(cfg, op_id, cursor_for_auth, cleanup=cleanup)
        if auth_err is not None:
            is_mismatch = auth_err in {"cleanup_operation_identity_mismatch", "cleanup_handoff_identity_mismatch"}
            return handoff, ("intervention" if is_mismatch else "waiting"), auth_err, []
    kind = handoff.get("kind")
    if kind == "progress_artifacts":
        updated, removed, err = _drain_progress_handoff(cfg, handoff, max_local_ops=max_local_ops)
        if err is not None:
            return handoff, "intervention", err, removed
        return updated, ("in_progress" if updated is not None else "completed"), None, removed
    if kind == "known_attempt_verify":
        task_id, number, attempt_id = handoff.get("task_id"), handoff.get("attempt_number"), handoff.get("attempt_id")
        if not isinstance(task_id, str) or type(number) is not int or not isinstance(attempt_id, str):
            return handoff, "intervention", "cleanup_known_attempt_cursor_invalid", []
        payload: dict[str, Any] = {"task_id": task_id, "attempt_number": number}
    elif kind == "receipt_child":
        attempt_id, raw_payload = handoff.get("attempt_id"), handoff.get("payload")
        if (
            not isinstance(attempt_id, str)
            or type(raw_payload) is not dict
            or not isinstance(raw_payload.get("task_id"), str)
        ):
            return handoff, "intervention", "cleanup_receipt_cursor_invalid", []
        payload = raw_payload
    else:
        return handoff, "intervention", "cleanup_local_cursor_corrupt", []
    if not isinstance(cleanup, dict):
        return handoff, "waiting", "cleanup_operation_unavailable", []
    return _drain_known_or_receipt_handoff(cfg, handoff, cleanup, attempt_id=attempt_id, payload=payload)


def drain_local_cleanup_handoff(
    cfg: RootConfig,
    operation_id: str,
    *,
    cleanup: dict[str, Any] | None = None,
    local_identity: dict[str, Any] | None = None,
    reservation_runtime_root: Path | None = None,
    max_local_ops: int | None = None,
    unlink_cursor: bool = False,
) -> dict[str, Any]:
    """Drain durable ``active_handoff`` inside ``cleanup_runtime_guard`` before unlink/CLI ack."""
    validate_identifier(operation_id, "operation_id")
    expected = build_local_identity(cfg, local_identity)
    task_id_hint = cleanup.get("task_id") if isinstance(cleanup, dict) else None
    busy_res = lambda: _res(  # noqa: E731
        "waiting",
        "writer_capture_pending",
        wait_scope="local_blocker",
        skip_local_partition_writes=True,
        op_id=operation_id,
        task_id=task_id_hint if isinstance(task_id_hint, str) else None,
        drained=False,
        destructive_attempted=False,
        removed=[],
        cursor_exists=True,
    )
    if not Path(cfg.runtime_root).parent.is_dir():
        return busy_res()
    try:
        with cleanup_runtime_guard(cfg.runtime_root):
            if not Path(cfg.runtime_root).is_dir():
                return busy_res()
            local_cursor, err, existed = _load_local_cursor(cfg, operation_id, expected)
            if err is not None:
                return _res(
                    "intervention",
                    err,
                    op_id=operation_id,
                    drained=False,
                    destructive_attempted=False,
                    removed=[],
                    cursor_exists=existed,
                )
            if local_cursor is None or (
                local_cursor.get("active_handoff") is None and not local_cursor.get("queued_handoffs")
            ):
                if local_cursor is not None and unlink_cursor:
                    _unlink_local_cursor_if_drained(cfg, operation_id)
                    existed = False
                return _res(
                    "completed",
                    op_id=operation_id,
                    drained=False,
                    destructive_attempted=False,
                    removed=[],
                    cursor_exists=existed,
                )
            if local_cursor.get("active_handoff") is None:
                _advance_queued_handoff(local_cursor)
            # P1-2: validate ownership BEFORE dispatching ANY destructive handoff.
            resolved_cleanup, auth_err, _is_live = resolve_cleanup_handoff_authority(
                cfg, operation_id, local_cursor, cleanup=cleanup, reservation_runtime_root=reservation_runtime_root
            )
            cursor_tid = local_cursor.get("task_id") if isinstance(local_cursor.get("task_id"), str) else None
            if auth_err is not None:
                is_mismatch = auth_err in {"cleanup_operation_identity_mismatch", "cleanup_handoff_identity_mismatch"}
                return _res(
                    "intervention" if is_mismatch else "waiting",
                    auth_err,
                    wait_scope="local_blocker" if not is_mismatch else None,
                    op_id=operation_id,
                    task_id=cursor_tid,
                    drained=False,
                    destructive_attempted=False,
                    removed=[],
                    cursor_exists=True,
                )
            capture_roots = _cleanup_capture_roots(cfg, reservation_runtime_root)
            with capture_cleanup_guard(*capture_roots) as can_cleanup:
                if not can_cleanup:
                    return _res(
                        "waiting",
                        "writer_capture_pending",
                        wait_scope="local_blocker",
                        op_id=operation_id,
                        task_id=cursor_tid,
                        drained=False,
                        destructive_attempted=False,
                        removed=[],
                        cursor_exists=True,
                    )
                updated, state, reason, removed = _drain_active_handoff(
                    cfg,
                    local_cursor["active_handoff"],
                    local_cursor=local_cursor,
                    cleanup=resolved_cleanup,
                    operation_id=operation_id,
                    max_local_ops=max_local_ops,
                )
            if state == "intervention":
                return _res(
                    "intervention",
                    reason,
                    op_id=operation_id,
                    task_id=cursor_tid,
                    drained=False,
                    destructive_attempted=True,
                    removed=removed,
                    cursor_exists=True,
                )
            if state == "completed":
                has_more = _advance_queued_handoff(local_cursor)
                if has_more:
                    _save_local_cursor(cfg, operation_id, local_cursor)
                    return _res(
                        "in_progress",
                        progress_scope="local",
                        meaningful_progress=True,
                        op_id=operation_id,
                        task_id=cursor_tid,
                        drained=False,
                        destructive_attempted=True,
                        removed=removed,
                        cursor_exists=True,
                    )
                if unlink_cursor:
                    _local_cursor_path(cfg.runtime_root, operation_id).unlink(missing_ok=True)
                else:
                    _save_local_cursor(cfg, operation_id, local_cursor)
                return _res(
                    "completed",
                    progress_scope="local",
                    meaningful_progress=True,
                    op_id=operation_id,
                    task_id=cursor_tid,
                    drained=True,
                    destructive_attempted=True,
                    removed=removed,
                    cursor_exists=not unlink_cursor,
                )
            local_cursor["active_handoff"] = updated
            _save_local_cursor(cfg, operation_id, local_cursor)
            return _res(
                state,
                reason,
                wait_scope="local_blocker" if state == "waiting" else None,
                progress_scope="local" if state == "in_progress" else None,
                meaningful_progress=state == "in_progress",
                op_id=operation_id,
                task_id=cursor_tid,
                drained=False,
                destructive_attempted=True,
                removed=removed,
                cursor_exists=True,
            )
    except (CaptureBusy, FileNotFoundError):
        return busy_res()


def reconcile_cleanup_acknowledgements_locked(
    cfg: RootConfig,
    operation_path: Path,
    operation: dict[str, Any],
    *,
    waived_unregistered_machines: Iterable[str] | None = None,
    now: str | None = None,
    local_ack: tuple[str, dict[str, Any]] | None = None,
    target_state: str | None = None,
    task: TaskRecord | None = None,
    sync_task: bool = True,
    write_operation: Callable[[Path, dict[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    """Reconcile cleanup acks/waivers/Task mirror under lock; write ONLY on actual mutation."""
    timestamp = now or utc_now()
    cleanup = operation["cleanup"]
    required = list(cleanup.get("required_machines", []))
    acknowledgements = cleanup.setdefault("acknowledgements", {})
    op_mutated = False
    if local_ack is not None and local_ack[0] not in acknowledgements:
        acknowledgements[local_ack[0]] = local_ack[1]
        op_mutated = True
    auto_waived = resolve_automatic_cleanup_waivers(cfg, required, acknowledgements, now=timestamp)
    manual_waived = (
        apply_unregistered_machine_waivers(cfg, required, acknowledgements, waived_unregistered_machines, now=timestamp)
        if waived_unregistered_machines
        else {}
    )
    pending = sorted(set(required) - set(acknowledgements))
    if target_state is not None and cleanup.get("state") != target_state:
        cleanup["state"] = target_state
        op_mutated = True
    if cleanup.get("pending_machines") != pending:
        cleanup["pending_machines"] = pending
        op_mutated = True
    op_mutated = op_mutated or bool(auto_waived) or bool(manual_waived)
    if op_mutated:
        operation["meta"]["revision"] += 1
        operation["meta"]["updated_at"] = timestamp
        _write_operation_checked(operation_path, operation, writer=write_operation or atomic_replace)

    task_mutated = False
    if sync_task:
        task_id, op_id = cleanup.get("task_id"), cleanup.get("operation_id")
        target_task = task
        if target_task is None and isinstance(task_id, str) and task_path(cfg.shared_root, task_id).exists():
            target_task = load_task(cfg, task_id)
        if target_task is not None and (task is not None or target_task.control.get("cleanup_operation_id") == op_id):
            new_state = cleanup.get("state")
            if (
                target_task.control.get("cleanup_operation_id") != op_id
                or target_task.control.get("cleanup_state") != new_state
            ):
                target_task.control["cleanup_operation_id"] = op_id
                target_task.control["cleanup_state"] = new_state
                target_task.meta["revision"] += 1
                target_task.meta["updated_at"] = timestamp
                save_task(cfg, target_task)
                task_mutated = True
    return {
        "operation_mutated": op_mutated,
        "task_mutated": task_mutated,
        "auto_waived": auto_waived,
        "manual_waived": manual_waived,
        "pending_machines": pending,
    }


def _machine_project_id(cfg: RootConfig, reservation_runtime_root: Path) -> str | None:
    if reservation_runtime_root == cfg.runtime_root:
        return None
    identity_path = shared_paths(cfg.shared_root)["project"] / "identity.json"
    if not identity_path.exists():
        return None
    value = read_json(identity_path).get("project", {}).get("project_id")
    return value if isinstance(value, str) else None


def _reservation_matches_task(reservation: dict[str, Any], task_id: str, machine_project_id: str | None) -> bool:
    return reservation.get("task_id") == task_id and (
        machine_project_id is None or reservation.get("project_id") == machine_project_id
    )


@contextmanager
def _cleanup_dependency_locks(cfg: RootConfig, task_id: str, group_name: str | None, *, blocking: bool) -> Any:
    with dependency_lock(cfg.shared_root, blocking=blocking) as has_dependency_lock:
        if not has_dependency_lock:
            yield False
            return
        if task_path(cfg.shared_root, task_id).exists():
            try:
                dependents = projected_dependents(cfg, task_id)
            except ProjectionUnavailable as exc:
                try:
                    mark_degraded(cfg, f"cleanup projection validation failed: {exc}")
                except (OSError, ProjectionUnavailable, TypeError, ValueError):
                    pass
                yield None
                return
        else:
            dependents = []
        groups = {group_name} if group_name else set()
        task_ids = {task_id}
        for dependent_id in dependents:
            dependent = load_task(cfg, dependent_id)
            task_ids.add(dependent.task_id)
            if dependent.group_name:
                groups.add(dependent.group_name)
        with sorted_group_task_locks(cfg.shared_root, groups, task_ids, blocking=blocking) as locks_acquired:
            yield bool(locks_acquired)


def _dependency_references(cfg: RootConfig, task: TaskRecord) -> list[str]:
    return projected_dependents(cfg, task.task_id)


def _cleanup_known_attempt_step(
    cfg: RootConfig,
    attempt: AttemptRecord,
    *,
    max_mailbox_children: int | None = _MAX_MAILBOX_CHILDREN_PER_SLICE,
    bucket_page_cursor: dict[str, Any] | None = None,
    max_pages: int | None = 1,
    clean_progress: bool = True,
    is_replay: bool = False,
) -> tuple[list[str], list[str], dict[str, Any] | None]:
    """Bounded known-Attempt cleanup returning ``(removed, blockers, next_page_cursor)``.

    Verifies missing-locator dense-page absence whenever ``ledger.find`` returns
    ``None`` over surviving local evidence, during replay, or when
    ``bucket_page_cursor`` is already active (P1-5/P1-7).
    """
    from .responsibility_task_cleanup import verify_missing_locator_absent

    progress_removed: list[str] = []
    progress_complete = True
    if clean_progress and attempt.phase in {"succeeded", "failed", "cancelled"}:
        progress_removed, progress_complete = cleanup_known_attempt_local_progress(
            cfg, attempt.attempt_id, max_mailbox_children=max_mailbox_children
        )
    paths = local_paths(cfg.runtime_root)
    evidence = [paths[name] / f"{attempt.attempt_id}.json" for name in FLAT_EVIDENCE]
    evidence.append(paths["termination_decisions"] / attempt.attempt_id)
    existing = [path for path in evidence if path.exists()]
    root = responsibility_root(cfg.runtime_root)
    ledger = Ledger(root) if root.exists() else None
    entry = ledger.find(attempt.attempt_id) if ledger is not None else None
    # P1-5 / P1-7: always run dense-page proof on replay, surviving evidence, or active cursor.
    if entry is None and ledger is not None and (is_replay or existing or bucket_page_cursor is not None):
        more_pages, next_cursor = verify_missing_locator_absent(
            ledger, attempt.attempt_id, bucket_page_cursor=bucket_page_cursor, max_pages=max_pages
        )
        if more_pages:
            return progress_removed, [], next_cursor
    if not existing and entry is None:
        if is_replay and not writers_are_quiescent(cfg.runtime_root, attempt.task_id, attempt.attempt_id):
            return progress_removed, [f"local_writer_unresolved:{attempt.attempt_id}"], None
        return progress_removed, ([] if progress_complete else [f"local_cleanup_pending:{attempt.attempt_id}"]), None
    if attempt.phase not in {"succeeded", "failed", "cancelled"}:
        return [], [f"local_attempt_not_terminal:{attempt.attempt_id}"], None
    payload = {"task_id": attempt.task_id, "attempt_number": attempt.attempt_number}
    if entry is not None and entry["payload"] != payload:
        if not (
            entry["stage"] == "active"
            and set(entry["payload"]) == set(payload)
            and all(entry["payload"][k] in (None, v) for k, v in payload.items())
        ):
            raise Conflict("cleanup membership does not match Attempt truth")
    request = CleanupRequest.from_entry(entry) if entry is not None else None
    if request is None:
        if not writers_are_quiescent(cfg.runtime_root, attempt.task_id, attempt.attempt_id):
            return [], [f"local_writer_unresolved:{attempt.attempt_id}"], None
        request = CleanupRequest(
            attempt.attempt_id,
            payload,
            {
                "format": CLEANUP_FORMAT,
                "task_id": attempt.task_id,
                "attempt_id": attempt.attempt_id,
                "basis": "terminal_attempt",
            },
        )
    # P1-4: always open via Ledger.open_or_create under init lock; in bounded
    # mode split cold 16-bucket init (~97 ops) from complete_cleanup (~91 ops).
    was_cold = not root.exists()
    with exclusive(cfg.runtime_root / "locks" / "responsibility-initialize.lock"):
        ledger = Ledger.open_or_create(root)
    if was_cold and max_pages is not None:
        return (
            progress_removed,
            [],
            {"instance": ledger.instance, "bucket": 0, "revision": -1, "next_page": 0},
        )
    try:
        is_complete = complete_cleanup(ledger, cfg.runtime_root, request) and progress_complete
    except (Unavailable, FileNotFoundError):
        if ledger.find(attempt.attempt_id) is None:
            more_pages, next_cursor = verify_missing_locator_absent(
                ledger, attempt.attempt_id, bucket_page_cursor=None, max_pages=max_pages
            )
            if more_pages:
                return progress_removed, [], next_cursor
            if not any(path.exists() for path in evidence) and writers_are_quiescent(
                cfg.runtime_root, attempt.task_id, attempt.attempt_id
            ):
                return (
                    progress_removed,
                    ([] if progress_complete else [f"local_cleanup_pending:{attempt.attempt_id}"]),
                    None,
                )
        raise
    removed = progress_removed + [str(path) for path in existing if not path.exists()]
    return removed, ([] if is_complete else [f"local_cleanup_pending:{attempt.attempt_id}"]), None


def _cleanup_known_attempt(cfg: RootConfig, attempt: AttemptRecord) -> tuple[list[str], list[str]]:
    """Retain terminal proof before deletion; caller holds the Task cleanup fence."""
    removed, blockers, _ = _cleanup_known_attempt_step(cfg, attempt, max_mailbox_children=None, max_pages=None)
    return removed, blockers


def _cleanup_capture_roots(cfg: RootConfig, reservation_runtime_root: Path | None) -> list[Path]:
    if reservation_runtime_root is None or reservation_runtime_root == cfg.runtime_root:
        return [cfg.runtime_root]
    resolver = current_maintenance_hooks().capture_roots_resolver
    if resolver is None:
        raise RuntimeError("managed cleanup requires a bound capture_roots_resolver maintenance hook")
    return resolver(cfg, reservation_runtime_root)


def _validate_group_discovery_outcome(existing: Any, task_record: dict[str, Any]) -> None:
    if not isinstance(existing, dict) or not isinstance(existing.get("task"), dict):
        raise Conflict("cleanup Group discovery outcome is malformed")
    existing_task = existing["task"].get("task")
    if not isinstance(existing_task, dict):
        raise Conflict("cleanup Group discovery outcome Task is malformed")
    if existing_task.get("task_id") != task_record.get("task_id") or existing_task.get(
        "submission_operation_id"
    ) != task_record.get("submission_operation_id"):
        raise Conflict("cleanup Group discovery outcome does not match Task truth")


def _validate_attempt_snapshot(
    attempt_doc: Any,
    task_id: str,
    *,
    expected_attempt_number: int | None = None,
    expected_attempt_id: str | None = None,
) -> dict[str, Any]:
    """Shared validator for surviving Attempt files and sibling witness records."""
    if not isinstance(attempt_doc, dict):
        raise Conflict("cleanup_attempt_witness_corrupt")
    try:
        record = AttemptRecord.from_dict(attempt_doc)
    except (KeyError, TypeError, ValueError) as exc:
        raise Conflict("cleanup_attempt_witness_corrupt") from exc
    if (
        type(record.attempt_number) is not int
        or record.attempt_number <= 0
        or not isinstance(record.attempt_id, str)
        or not record.attempt_id
        or record.task_id != task_id
        or (expected_attempt_number is not None and record.attempt_number != expected_attempt_number)
        or (expected_attempt_id is not None and record.attempt_id != expected_attempt_id)
    ):
        raise Conflict("cleanup_attempt_witness_corrupt")
    return attempt_doc


def _read_optional_attempt(
    cfg: RootConfig,
    task_id: str,
    attempt_number: Any,
    *,
    expected_attempt_id: str | None = None,
) -> dict[str, Any] | None:
    if type(attempt_number) is not int:
        return None
    try:
        doc = read_json(attempt_path(cfg.shared_root, task_id, attempt_number))
    except FileNotFoundError:
        return None
    return _validate_attempt_snapshot(
        doc, task_id, expected_attempt_number=attempt_number, expected_attempt_id=expected_attempt_id
    )


def _witness_path(cfg: RootConfig, task_id: str, operation_id: str) -> Path:
    validate_identifier(operation_id, "operation_id")
    return active_operation_path(cfg, "cleanup", task_id).parent.parent / "witness" / f"{operation_id}.json"


def _read_witness_attempt(
    cfg: RootConfig,
    task_id: str,
    operation_id: str,
    *,
    expected_attempt_number: int | None = None,
    expected_attempt_id: str | None = None,
) -> dict[str, Any] | None:
    path = _witness_path(cfg, task_id, operation_id)
    if not path.exists():
        return None
    try:
        doc = read_json(path)
    except (OSError, ValueError, TypeError) as exc:
        raise Conflict("cleanup_attempt_witness_corrupt") from exc
    if not isinstance(doc, dict) or doc.get("operation_id") != operation_id or doc.get("task_id") != task_id:
        raise Conflict("cleanup_attempt_witness_corrupt")
    return _validate_attempt_snapshot(
        doc.get("attempt"),
        task_id,
        expected_attempt_number=expected_attempt_number,
        expected_attempt_id=expected_attempt_id,
    )


def _admit_terminal_operation_size(operation: dict[str, Any], *, extra_revisions: int = 0) -> None:
    """Reject cleanup operations whose terminal archive would exceed 1 MiB (P1-1/P1-4)."""
    now = utc_now()
    cur_rev = operation.get("meta", {}).get("revision", 0)
    prospective = {
        "meta": {**operation.get("meta", {}), "revision": cur_rev + 1 + extra_revisions, "updated_at": now},
        "cleanup": {**operation.get("cleanup", {}), "state": "completed", "completed_at": now},
    }
    if len(persisted_json_bytes(prospective)) > _MAX_OPERATION_BYTES:
        raise Conflict("cleanup_operation_oversized")


def _write_witness_attempt(cfg: RootConfig, task_id: str, operation_id: str, attempt: dict[str, Any]) -> None:
    atomic_replace(
        _witness_path(cfg, task_id, operation_id),
        {"operation_id": operation_id, "task_id": task_id, "attempt": attempt},
    )


def _write_operation_checked(
    operation_path: Path,
    operation: dict[str, Any],
    *,
    writer: Callable[[Path, dict[str, Any]], Any] = atomic_replace,
) -> None:
    if len(persisted_json_bytes(operation)) > _MAX_OPERATION_BYTES:
        raise Conflict("cleanup_operation_oversized")
    writer(operation_path, operation)


def _ensure_monotonic_group_discovery_snapshot(
    cfg: RootConfig,
    cleanup: dict[str, Any],
    task: TaskRecord | None,
    *,
    attempt_number: Any = None,
    capture_attempt: bool = True,
) -> tuple[bool, bool]:
    """Shared monotonic discovery snapshot + sibling witness helper (P1-8).

    Returns ``(snapshot_mutated, attempt_already_present)``.
    """
    task_id, op_id = cleanup["task_id"], cleanup["operation_id"]
    existing = cleanup.get("group_discovery_outcome")
    # Extract expected Attempt number/id from live Task OR frozen Task snapshot (P2-1).
    attempt_ctrl: dict[str, Any] = {}
    if task is not None and isinstance(task.attempt_control, dict):
        attempt_ctrl = task.attempt_control
    elif isinstance(existing, dict) and isinstance(existing.get("task"), dict):
        task_body = existing["task"]["task"] if isinstance(existing["task"].get("task"), dict) else existing["task"]
        if isinstance(task_body.get("attempt_control"), dict):
            attempt_ctrl = task_body["attempt_control"]
    task_num = attempt_ctrl.get("current_attempt_number")
    task_num_hint: int | None = task_num if type(task_num) is int and task_num > 0 else None
    if attempt_number is not None:
        if type(attempt_number) is not int or attempt_number <= 0:
            raise Conflict("cleanup_attempt_witness_corrupt")
        if task_num_hint is not None and attempt_number != task_num_hint:
            raise Conflict("cleanup_attempt_witness_corrupt")
        num_hint: int | None = attempt_number
    else:
        num_hint = task_num_hint
    raw_aid = attempt_ctrl.get("current_attempt_id")
    aid_hint: str | None = raw_aid if isinstance(raw_aid, str) and raw_aid else None

    def _load_consistent_attempt(primary: Any = None) -> dict[str, Any] | None:
        validated_primary = (
            _validate_attempt_snapshot(primary, task_id, expected_attempt_number=num_hint, expected_attempt_id=aid_hint)
            if primary is not None
            else None
        )
        surviving = _read_optional_attempt(cfg, task_id, num_hint, expected_attempt_id=aid_hint)
        witness = _read_witness_attempt(
            cfg, task_id, op_id, expected_attempt_number=num_hint, expected_attempt_id=aid_hint
        )
        identities = {
            (rec.task_id, rec.attempt_number, rec.attempt_id)
            for doc in (validated_primary, surviving, witness)
            if doc is not None
            for rec in (AttemptRecord.from_dict(doc),)
        }
        if len(identities) > 1:
            raise Conflict("cleanup_attempt_witness_corrupt")
        if validated_primary is not None:
            return validated_primary
        return surviving if surviving is not None else witness

    mutated = False
    if existing is not None:
        if task is not None:
            _validate_group_discovery_outcome(existing, task.to_dict().get("task", {}))
        elif not isinstance(existing, dict) or not isinstance(existing.get("task"), dict):
            raise Conflict("cleanup Group discovery outcome is malformed")
        if existing.get("attempt") is not None:
            agreed = _load_consistent_attempt(existing["attempt"])
            if _read_witness_attempt(
                cfg, task_id, op_id, expected_attempt_number=num_hint, expected_attempt_id=aid_hint
            ) is None and isinstance(agreed, dict):
                _write_witness_attempt(cfg, task_id, op_id, agreed)
            return False, True
        if capture_attempt:
            attempt = _load_consistent_attempt()
            if attempt is not None:
                existing["attempt"] = attempt
                _write_witness_attempt(cfg, task_id, op_id, attempt)
                return True, True
        return False, False
    if task is None:
        return False, False
    task_value = task.to_dict()
    if not isinstance(task_value.get("task", {}), dict):
        raise ValueError("Task serialization is malformed")
    attempt: dict[str, Any] | None = None
    if capture_attempt:
        attempt = _load_consistent_attempt()
        if attempt is not None:
            _write_witness_attempt(cfg, task_id, op_id, attempt)
    cleanup["group_discovery_outcome"] = {"task": task_value, "attempt": attempt}
    mutated = True
    return mutated, attempt is not None


def _finalize_cleanup_operation(cfg: RootConfig, operation: dict[str, Any]) -> list[str]:
    cleanup = operation["cleanup"]
    task_id, group_name = cleanup["task_id"], cleanup.get("group_name")
    if isinstance(group_name, str) and group_name:
        from .group_discovery.discovery import publish_group_locator_for_transition

        publish_group_locator_for_transition(cfg, group_name, "maintenance", "metadata_cleanup")
    path = task_path(cfg.shared_root, task_id)
    task = load_task(cfg, task_id) if path.exists() else None
    if task is not None:
        references = _dependency_references(cfg, task)
        if references:
            raise RuntimeError(
                f"Task {task_id!r} cleanup retained truth because it is referenced by: {', '.join(references)}"
            )
    if not reconcile_claim_archives(cfg, task_id):
        return []
    removed: list[str] = []
    # P1-9: validate and restore attempt snapshot even when Task JSON was deleted
    # or when existing["attempt"] is already populated.
    if task is not None or isinstance(cleanup.get("group_discovery_outcome"), dict):
        snapshot_mutated, _ = _ensure_monotonic_group_discovery_snapshot(cfg, cleanup, task, capture_attempt=True)
        if snapshot_mutated:
            operation["meta"]["revision"] += 1
            operation["meta"]["updated_at"] = utc_now()
            _write_operation_checked(active_operation_path(cfg, "cleanup", task_id), operation)
    # P1-4: admit terminal operation size BEFORE any destructive shared deletion.
    _admit_terminal_operation_size(operation)
    projection_started = task is not None
    if projection_started:
        begin_mutation(cfg, allow_degraded=False)
    change_ctx = (
        record_task_change(cfg, task, "cleanup", details={"cleanup_operation_id": cleanup["operation_id"]})
        if task is not None
        else nullcontext()
    )
    with change_ctx:
        if path.exists():
            delete_task(cfg, task_id, permanent=True)
            removed.append(str(path))
        if projection_started:
            remove_task_from_projection(cfg, task_id, before=task)
        for key in ("attempts", "logs"):
            target_dir = shared_paths(cfg.shared_root)[key] / task_id
            if target_dir.exists():
                shutil.rmtree(target_dir)
                removed.append(str(target_dir))
        removed.extend(cleanup_shared_progress(cfg, task_id))
        removed.extend(cleanup_shared_progress_v2(cfg, task_id))
        removed.extend(cleanup_shared_progress_v3(cfg, task_id))
        write_event(
            cfg,
            "task_cleaned",
            task_id=task_id,
            details={
                "operation_id": cleanup["operation_id"],
                "group_name": cleanup.get("group_name"),
                "submission_operation_id": cleanup.get("submission_operation_id"),
                "terminal_state": cleanup.get("terminal_state"),
            },
        )
        cleanup.update({"state": "completed", "completed_at": utc_now()})
        operation["meta"]["revision"] += 1
        operation["meta"]["updated_at"] = utc_now()
        if len(persisted_json_bytes(operation)) > _MAX_OPERATION_BYTES:
            raise Conflict("cleanup_operation_oversized")
        archive_operation(cfg, "cleanup", task_id, operation)
        _witness_path(cfg, task_id, cleanup["operation_id"]).unlink(missing_ok=True)
        if projection_started:
            complete_mutation(cfg)
    return removed


def advance_cleanup_maintenance_step(
    cfg: RootConfig,
    task_id: str,
    operation_id: str,
    cursor: dict[str, Any],
    *,
    reservation_runtime_root: Path | None = None,
    max_local_ops: int | None = None,
    local_identity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Advance one persisted cleanup child or bounded finalization record."""
    reservation_runtime_root = reservation_runtime_root or cfg.runtime_root
    validate_identifier(task_id, "task_id")
    validate_identifier(operation_id, "operation_id")
    rev: int | None = None

    def _r(state: str, reason: str | None = None, **kw: Any) -> dict[str, Any]:
        return _res(state, reason, op_id=operation_id, task_id=task_id, rev=rev, **kw)

    operation_path = locate_operation_path(cfg, "cleanup", task_id)
    if not operation_path.exists():
        return _r("intervention", "cleanup_operation_missing")
    try:
        cursor = dict(cursor)
    except (TypeError, ValueError):
        return _r("intervention", "cleanup_child_cursor_invalid")
    operation = read_json_limited(operation_path, max_bytes=1_048_576, record_type="maintenance_cleanup")
    rev = operation.get("meta", {}).get("revision") if isinstance(operation.get("meta"), dict) else None
    cleanup = operation.get("cleanup", {})
    if cleanup.get("operation_id") != operation_id or cleanup.get("task_id") != task_id:
        return _r("intervention", "cleanup_operation_identity_mismatch")
    if cleanup.get("state") == "completed":
        return _r("completed", cursor={})
    if cleanup.get("state") not in {"preparing", "waiting_ack"}:
        return _r("intervention", "cleanup_operation_state_unknown")

    required, acks = cleanup.get("required_machines"), cleanup.get("acknowledgements")
    if (
        not isinstance(required, list)
        or any(not isinstance(m, str) or not m for m in required)
        or not isinstance(acks, dict)
    ):
        return _r("intervention", "cleanup_acknowledgement_state_invalid")
    if cursor.get("operation_id") != operation_id:
        cursor = {"operation_id": operation_id, "stage": "await_ack", "offset": 0}
    local_required = cfg.machine_name in required

    if not local_required or cfg.machine_name in acks:
        pending_preview = sorted(set(required) - set(acks))
        if (
            pending_preview
            and cleanup.get("pending_machines") == pending_preview
            and not preview_automatic_cleanup_waivers(cfg, required, acks)
        ):
            return _r(
                "waiting",
                "cleanup_acknowledgement_pending",
                cursor=cursor,
                wait_scope="peer_local",
            )

    expected = build_local_identity(cfg, local_identity)
    pending_local = local_required and cfg.machine_name not in acks
    if pending_local and not Path(cfg.runtime_root).parent.is_dir():
        return _r(
            "waiting",
            "writer_capture_pending",
            cursor=cursor,
            wait_scope="local_blocker",
            skip_local_partition_writes=True,
        )
    try:
        with cleanup_runtime_guard(cfg.runtime_root):
            if pending_local and not Path(cfg.runtime_root).is_dir():
                return _r(
                    "waiting",
                    "writer_capture_pending",
                    cursor=cursor,
                    wait_scope="local_blocker",
                    skip_local_partition_writes=True,
                )
            with capture_cleanup_guard(*_cleanup_capture_roots(cfg, reservation_runtime_root)) as can_cleanup:
                if local_required and cfg.machine_name not in acks and not can_cleanup:
                    return _r("waiting", "writer_capture_pending", cursor=cursor, wait_scope="local_blocker")
                with schema_writer_lock(cfg, blocking=False, require_narrow=True) as has_schema_lock:
                    if not has_schema_lock:
                        return _r(
                            "waiting",
                            "schema_lock_busy",
                            cursor=cursor,
                            wait_scope="shared",
                        )
                    with _cleanup_dependency_locks(cfg, task_id, cleanup.get("group_name"), blocking=False) as has_dep:
                        if has_dep is None:
                            return _r(
                                "intervention",
                                "task_dependency_projection_unavailable",
                                cursor=cursor,
                            )
                        if not has_dep:
                            return _r(
                                "waiting",
                                "dependency_lock_busy",
                                cursor=cursor,
                                wait_scope="shared",
                            )
                        operation = read_json_limited(
                            operation_path, max_bytes=1_048_576, record_type="maintenance_cleanup"
                        )
                        rev = (
                            operation.get("meta", {}).get("revision")
                            if isinstance(operation.get("meta"), dict)
                            else None
                        )
                        cleanup = operation.get("cleanup", {})
                        if cleanup.get("operation_id") != operation_id or cleanup.get("task_id") != task_id:
                            return _r("intervention", "cleanup_operation_identity_mismatch")
                        if cleanup.get("state") == "completed":
                            _unlink_local_cursor_if_drained(cfg, operation_id)
                            return _r("completed", cursor={})
                        acks, required = (
                            cleanup.setdefault("acknowledgements", {}),
                            cleanup.get("required_machines", []),
                        )

                        if cfg.machine_name in required and cfg.machine_name not in acks:
                            if not can_cleanup:
                                return _r(
                                    "waiting", "writer_capture_pending", cursor=cursor, wait_scope="local_blocker"
                                )
                            local_cursor, c_err, _ = _load_local_cursor(cfg, operation_id, expected)
                            if c_err is not None:
                                return _r("intervention", c_err, cursor=cursor)
                            # QQTOOLS-COMPAT-0041: preserve legacy v1.4.10 machine_scope handoffs for
                            # another still-pending peer; adopt matching ones (incl. receipt_child and
                            # local_progress_artifacts) EVEN WHEN local_cursor already exists (P1-1).
                            legacy = cursor.get("machine_scope")
                            other_pending = (
                                isinstance(legacy, dict)
                                and legacy.get("machine_name") != cfg.machine_name
                                and legacy.get("machine_name") in (set(required) - set(acks))
                            )
                            owns_legacy = (
                                isinstance(legacy, dict)
                                and legacy.get("machine_name") == cfg.machine_name
                                and legacy.get("runtime_root") == str(cfg.runtime_root)
                                and cursor.get("stage") != "await_ack"
                            )
                            legacy_handoff: dict[str, Any] | None = None
                            if owns_legacy:
                                raw_receipt = cursor.get("receipt_child")
                                if raw_receipt is not None:
                                    if (
                                        not isinstance(raw_receipt, dict)
                                        or not isinstance(raw_receipt.get("attempt_id"), str)
                                        or type(raw_receipt.get("payload")) is not dict
                                        or raw_receipt["payload"].get("task_id") != task_id
                                    ):
                                        return _r("intervention", "cleanup_receipt_cursor_invalid", cursor=cursor)
                                    legacy_handoff = {
                                        "kind": "receipt_child",
                                        "operation_id": operation_id,
                                        "task_id": task_id,
                                        "attempt_id": raw_receipt["attempt_id"],
                                        "payload": raw_receipt["payload"],
                                        "bucket_page_cursor": None,
                                    }
                                elif cursor.get("stage") == "local_progress_artifacts" and isinstance(
                                    cursor.get("progress_attempt_id"), str
                                ):
                                    legacy_handoff = {
                                        "kind": "progress_artifacts",
                                        "operation_id": operation_id,
                                        "task_id": task_id,
                                        "version": cursor.get("progress_version"),
                                        "extended_progress_version": cursor.get("extended_progress_version", 2),
                                        "attempt_id": cursor.get("progress_attempt_id"),
                                        "context_unlinked": cursor.get("progress_artifact", 0) > 0,
                                        "artifact_index": cursor.get("progress_artifact", 0),
                                        "mailbox_offset": cursor.get("progress_mailbox_offset", 0),
                                        "mailbox_dir_stamp": None,
                                        "mailbox_saw_unlink": False,
                                    }
                            if local_cursor is None:
                                init_state = (
                                    {
                                        **{
                                            k: v
                                            for k, v in cursor.items()
                                            if k not in {"machine_scope", "receipt_child"}
                                        },
                                        "operation_id": operation_id,
                                    }
                                    if owns_legacy and legacy_handoff is None
                                    else {"operation_id": operation_id, "stage": "attempts", "offset": 0}
                                )
                                local_cursor = {
                                    "format": _LOCAL_CURSOR_FORMAT,
                                    "operation_id": operation_id,
                                    "task_id": task_id,
                                    "identity": expected,
                                    "cursor": init_state,
                                    "active_handoff": None,
                                }
                            if legacy_handoff is not None:
                                fp = json.dumps(legacy_handoff, sort_keys=True)
                                consumed = local_cursor.setdefault("consumed_legacy_handoffs", [])
                                if fp not in consumed:
                                    consumed.append(fp)
                                    _enqueue_handoff(local_cursor, legacy_handoff)
                            if (
                                local_cursor["cursor"].get("operation_id") != operation_id
                                or local_cursor["cursor"].get("stage") == "await_ack"
                            ):
                                local_cursor["cursor"] = {
                                    "operation_id": operation_id,
                                    "stage": "attempts",
                                    "offset": 0,
                                }
                            outcome = _advance_cleanup_local_step(
                                cfg,
                                cleanup,
                                local_cursor,
                                reservation_runtime_root=reservation_runtime_root,
                                max_local_ops=max_local_ops,
                            )
                            shared_cur = (
                                cursor
                                if other_pending
                                else {"operation_id": operation_id, "stage": "local", "offset": 0}
                            )
                            if outcome is not None:
                                state, reason = str(outcome.get("state", "in_progress")), outcome.get("reason")
                                if state == "intervention":
                                    return _r(
                                        "intervention",
                                        reason,
                                        cursor=shared_cur,
                                        detail=outcome.get("detail"),
                                    )
                                _save_local_cursor(cfg, operation_id, local_cursor)
                                if state == "waiting":
                                    scope = outcome.get("wait_scope") or (
                                        "local_blocker"
                                        if isinstance(reason, str) and reason.startswith(_LOCAL_BLOCKER_PREFIXES)
                                        else "shared"
                                    )
                                    return _r(
                                        "waiting",
                                        reason,
                                        cursor=shared_cur,
                                        wait_scope=scope,
                                    )
                                return _r(
                                    "in_progress",
                                    cursor=shared_cur,
                                    progress_scope="local",
                                    meaningful_progress=bool(outcome.get("meaningful_progress", True)),
                                )
                            rec = reconcile_cleanup_acknowledgements_locked(
                                cfg,
                                operation_path,
                                operation,
                                local_ack=(cfg.machine_name, {"acknowledged_at": utc_now(), "removed": []}),
                                target_state="waiting_ack",
                                sync_task=True,
                            )
                            rev = operation.get("meta", {}).get("revision", rev)
                            _unlink_local_cursor_if_drained(cfg, operation_id)
                            return _r(
                                "in_progress",
                                cursor=cursor
                                if other_pending
                                else {"operation_id": operation_id, "stage": "await_ack", "offset": 0},
                                progress_scope="shared",
                                meaningful_progress=bool(rec["operation_mutated"] or rec["task_mutated"]),
                            )

                        rec = reconcile_cleanup_acknowledgements_locked(cfg, operation_path, operation, sync_task=False)
                        rev = operation.get("meta", {}).get("revision", rev)
                        if rec["pending_machines"]:
                            return _r(
                                "waiting",
                                "cleanup_acknowledgement_pending",
                                cursor=cursor,
                                wait_scope="peer_local",
                                progress_scope="shared" if rec["operation_mutated"] else None,
                                meaningful_progress=bool(rec["operation_mutated"]),
                            )
                        if cursor.get("stage") not in _FINALIZATION_STAGES:
                            cursor = {"operation_id": operation_id, "stage": "await_ack", "offset": 0}
                        before = json.dumps(cleanup, sort_keys=True)
                        outcome = _advance_cleanup_finalization_with_fence(
                            cfg, operation_path, operation, cleanup, cursor
                        )
                        state, next_cur = str(outcome.get("state", "in_progress")), outcome.get("cursor", cursor)
                        if state == "completed":
                            _unlink_local_cursor_if_drained(cfg, operation_id)
                            return _r(
                                "completed",
                                cursor={},
                                progress_scope="shared",
                                meaningful_progress=True,
                            )
                        if json.dumps(cleanup, sort_keys=True) != before:
                            operation["meta"]["revision"] += 1
                            operation["meta"]["updated_at"] = utc_now()
                            try:
                                _write_operation_checked(operation_path, operation)
                            except Conflict as exc:
                                return _r("intervention", str(exc), cursor=next_cur)
                            rev = operation["meta"]["revision"]
                        reason = outcome.get("reason")
                        if state == "intervention":
                            return _r(
                                "intervention",
                                reason,
                                cursor=next_cur,
                                detail=outcome.get("detail"),
                            )
                        if state == "waiting":
                            return _r(
                                "waiting",
                                reason,
                                cursor=next_cur,
                                wait_scope="shared" if reason in _SHARED_WAIT_REASONS else "local_blocker",
                            )
                        return _r(
                            "in_progress",
                            cursor=next_cur,
                            progress_scope="shared",
                            meaningful_progress=True,
                        )
    except (CaptureBusy, FileNotFoundError):
        return _r(
            "waiting",
            "writer_capture_pending",
            cursor=cursor,
            wait_scope="local_blocker",
            skip_local_partition_writes=True,
        )


def _advance_cleanup_finalization_with_fence(
    cfg: RootConfig, operation_path: Path, operation: dict[str, Any], cleanup: dict[str, Any], cursor: dict[str, Any]
) -> dict[str, Any]:
    try:
        return _advance_cleanup_finalization_step(cfg, operation_path, operation, cleanup, cursor)
    except ProjectionUnavailable as exc:
        return {"state": "intervention", "reason": "task_dependency_projection_unavailable", "detail": str(exc)}


def _read_cleanup_child(directory: Path, offset: int) -> tuple[str | None, int]:
    try:
        return read_directory_entry(directory, offset)
    except FileNotFoundError:
        return None, offset


def _eof_advance(directory: Path, cursor: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    cur_stamp, saved = _dir_stamp(directory), cursor.get("stage_dir_stamp")
    if cursor.pop("stage_saw_unlink", False):
        cursor.update({"offset": 0, "stage_dir_stamp": cur_stamp})
        return {"state": "in_progress", "meaningful_progress": True}
    if saved is not None and cur_stamp is not None and cur_stamp != saved:
        retries = int(cursor.get("stage_churn_retries", 0)) + 1
        cursor.update({"offset": 0, "stage_dir_stamp": cur_stamp, "stage_churn_retries": retries})
        if retries >= _MAX_CHURN_RETRIES:
            return {
                "state": "waiting",
                "wait_scope": "local_blocker",
                "reason": "local_directory_churn_retry",
                "meaningful_progress": False,
            }
        return {"state": "in_progress", "meaningful_progress": False}
    for k in ("stage_dir_stamp", "stage_churn_retries"):
        cursor.pop(k, None)
    cursor.update(update)
    return {"state": "in_progress", "meaningful_progress": True}


def _scan_local_directory(
    directory: Path,
    cursor: dict[str, Any],
    next_update: dict[str, Any],
    op_budget: int | None,
    ops_used: int,
    handle: Callable[[str], tuple[dict[str, Any] | None, int]],
    *,
    ops_state: dict[str, int] | None = None,
) -> tuple[dict[str, Any] | None, int]:
    """Scan one directory using a single stream.

    ``handle(name)`` returns ``(terminal_or_action_outcome, op_cost)``.
    When ``outcome is None`` scanning continues within ``op_budget``; when
    ``outcome`` is returned, scanning pauses immediately for this slice.
    Returns ``(outcome_or_None_if_EOF_advanced, total_ops_used)``.
    """
    offset = cursor.get("offset", 0)
    if offset == 0 and cursor.get("stage_dir_stamp") is None:
        cursor["stage_dir_stamp"] = _dir_stamp(directory)
    # Finding #4: catch FileNotFoundError ONLY when opening the directory stream itself.
    stream_cm = directory_stream(directory, offset)
    try:
        advance = stream_cm.__enter__()
    except FileNotFoundError:
        for k in ("stage_dir_stamp", "stage_saw_unlink", "stage_churn_retries"):
            cursor.pop(k, None)
        cursor.update(next_update)
        if op_budget is None:
            return {"state": "in_progress", "meaningful_progress": True}, ops_used + 1
        return None, ops_used
    try:
        while True:
            name, next_offset = advance()
            if name is None:
                res = _eof_advance(directory, cursor, next_update)
                ops_used += 1
                if (
                    res["state"] == "waiting"
                    or op_budget is None
                    or (ops_used >= op_budget and cursor.get("stage") != "ack_local")
                    or (
                        cursor.get("offset", 0) == 0
                        and res["state"] == "in_progress"
                        and cursor.get("stage_dir_stamp") is not None
                        and "stage_churn_retries" in cursor
                    )
                ):
                    return res, ops_used
                return None, ops_used
            cursor["offset"] = next_offset
            if ops_state is not None:
                ops_state["ops_used"] = ops_used
            outcome, cost = handle(name)
            ops_used += cost
            if ops_state is not None:
                ops_state["ops_used"] = ops_used
            if outcome is not None:
                return outcome, ops_used
            if op_budget is None or ops_used >= op_budget:
                return {"state": "in_progress", "meaningful_progress": True}, ops_used
    finally:
        stream_cm.__exit__(None, None, None)


def _advance_cleanup_local_step(
    cfg: RootConfig,
    cleanup: dict[str, Any],
    local_cursor: dict[str, Any],
    *,
    reservation_runtime_root: Path,
    max_local_ops: int | None = None,
) -> dict[str, Any] | None:
    from .resources.reservations import release
    from .responsibility_evidence import RECORD_KEYS, recovery_locator

    is_wrapped = "cursor" in local_cursor and isinstance(local_cursor.get("cursor"), dict)
    cursor = local_cursor["cursor"] if is_wrapped else local_cursor
    op_id, task_id = cleanup.get("operation_id"), cleanup["task_id"]
    op_budget = min(max_local_ops, _MAX_LOCAL_HARD_OPS) if (type(max_local_ops) is int and max_local_ops > 0) else None
    ops_used = 0
    ops_state = {"ops_used": 0}

    if is_wrapped and local_cursor.get("active_handoff") is None and local_cursor.get("queued_handoffs"):
        _advance_queued_handoff(local_cursor)

    if is_wrapped and isinstance(local_cursor.get("active_handoff"), dict):
        finished_kind = local_cursor["active_handoff"].get("kind")
        updated, state, reason, _ = _drain_active_handoff(
            cfg,
            local_cursor["active_handoff"],
            local_cursor=local_cursor,
            cleanup=cleanup,
            operation_id=op_id if isinstance(op_id, str) else None,
            max_local_ops=op_budget,
        )
        if state == "intervention":
            return {"state": "intervention", "reason": reason}
        if state == "completed":
            _advance_queued_handoff(local_cursor)
            # Do NOT reset offset=0 on the read-only shared `attempts` directory
            # when finishing `known_attempt_verify` (avoids cold-Ledger deferral livelock).
            if not (finished_kind == "known_attempt_verify" and cursor.get("stage") == "attempts"):
                cursor["offset"] = 0
                cursor.pop("stage_dir_stamp", None)
                cursor.pop("stage_saw_unlink", None)
            return {"state": "in_progress", "meaningful_progress": True}
        local_cursor["active_handoff"] = updated
        return {"state": state, "reason": reason, "meaningful_progress": state == "in_progress"}

    if cursor.get("stage") == "local_progress_artifacts":
        handoff = {
            "kind": "progress_artifacts",
            "version": cursor.get("progress_version"),
            "extended_progress_version": cursor.get("extended_progress_version", 2),
            "attempt_id": cursor.get("progress_attempt_id"),
            "context_unlinked": cursor.get("progress_artifact", 0) > 0,
            "artifact_index": cursor.get("progress_artifact", 0),
            "mailbox_offset": cursor.get("progress_mailbox_offset", 0),
            "mailbox_dir_stamp": None,
            "mailbox_saw_unlink": False,
        }
        updated, _, err = _drain_progress_handoff(cfg, handoff, max_local_ops=op_budget)
        if err is not None:
            return {"state": "intervention", "reason": err}
        if updated is not None:
            if is_wrapped:
                local_cursor["active_handoff"] = updated
            return {"state": "in_progress", "meaningful_progress": True}
        version = cursor.get("progress_version")
        cursor.update(
            {
                "stage": "local_progress_v1" if version == 1 else "local_progress_v2",
                "offset": 0,
                "stage_saw_unlink": True,
            }
        )
        for k in ("progress_version", "progress_attempt_id", "progress_artifact", "progress_mailbox_offset"):
            cursor.pop(k, None)
        return {"state": "in_progress", "meaningful_progress": True}

    evidence_names = tuple(RECORD_KEYS)
    while True:
        stage, offset = cursor.get("stage", "attempts"), cursor.get("offset", 0)
        if type(offset) is not int or offset < 0:
            return {"state": "intervention", "reason": "cleanup_child_cursor_invalid"}
        if stage == "ack_local":
            return None

        if stage == "attempts":
            directory = shared_paths(cfg.shared_root)["attempts"] / task_id
            prev_off = offset

            def _h_attempt(name: str) -> tuple[dict[str, Any] | None, int]:
                if not name.endswith(".json"):
                    return None, 1
                attempt = AttemptRecord.from_dict(read_json(directory / name))
                if attempt.task_id != task_id:
                    return {"state": "intervention", "reason": "cleanup_attempt_identity_mismatch"}, 2
                if attempt.machine_name == cfg.machine_name:
                    rem = None if op_budget is None else max(0, op_budget - ops_state["ops_used"])
                    # P1-7: persist durable all-version progress handoff BEFORE unlinking contexts
                    # in maintenance mode so a mid-mailbox v1.4.10 downgrade never strands artifacts.
                    if (
                        is_wrapped
                        and isinstance(op_id, str)
                        and attempt.phase in {"succeeded", "failed", "cancelled"}
                        and _has_known_attempt_progress_artifacts(cfg, attempt.attempt_id)
                    ):
                        handoff = {
                            "kind": "progress_artifacts",
                            "all_versions": True,
                            "operation_id": op_id,
                            "task_id": task_id,
                            "attempt_id": attempt.attempt_id,
                            "context_unlinked": False,
                            "artifact_index": 0,
                            "mailbox_offset": 0,
                            "mailbox_dir_stamp": None,
                            "mailbox_saw_unlink": False,
                        }
                        saved_next = cursor["offset"]
                        cursor["offset"] = prev_off
                        local_cursor["active_handoff"] = handoff
                        _save_local_cursor(cfg, op_id, local_cursor)
                        mb_rem = None if rem is None else max(0, rem - 2)
                        updated, _, err = _drain_progress_handoff(cfg, handoff, max_local_ops=mb_rem)
                        if err is not None:
                            return {"state": "intervention", "reason": err}, 2
                        local_cursor["active_handoff"] = updated
                        if updated is not None:
                            return {"state": "in_progress", "meaningful_progress": True}, 2
                        cursor["offset"] = saved_next
                        # Defer cold Ledger creation to a fresh slice after mailbox unlinks (P1-3).
                        if not responsibility_root(cfg.runtime_root).exists():
                            return {"state": "in_progress", "meaningful_progress": True}, 2
                    # P1-1 / P1-3 / P1-5: defer cold 16-bucket Ledger.open_or_create() to a fresh
                    # slice ONLY when local evidence actually exists for this Attempt.
                    _lpaths = local_paths(cfg.runtime_root)
                    _has_ev = (
                        any((_lpaths[n] / f"{attempt.attempt_id}.json").exists() for n in FLAT_EVIDENCE)
                        or (_lpaths["termination_decisions"] / attempt.attempt_id).exists()
                    )
                    if (
                        not responsibility_root(cfg.runtime_root).exists()
                        and _has_ev
                        and (rem is not None and op_budget is not None and rem < op_budget)
                    ):
                        if is_wrapped and isinstance(op_id, str):
                            _enqueue_handoff(
                                local_cursor,
                                {
                                    "kind": "known_attempt_verify",
                                    "operation_id": op_id,
                                    "task_id": task_id,
                                    "attempt_id": attempt.attempt_id,
                                    "attempt_number": attempt.attempt_number,
                                    "bucket_page_cursor": None,
                                },
                            )
                        else:
                            cursor["offset"] = prev_off
                        return {"state": "in_progress", "meaningful_progress": True}, 0
                    try:
                        _, blockers, next_page_cursor = _cleanup_known_attempt_step(
                            cfg,
                            attempt,
                            max_mailbox_children=_MAX_MAILBOX_CHILDREN_PER_SLICE,
                            max_pages=1,
                            clean_progress=not is_wrapped,
                        )
                    except Conflict as exc:
                        return {"state": "intervention", "reason": f"cleanup_receipt_{type(exc).__name__}"}, 2
                    if next_page_cursor is not None and is_wrapped and isinstance(op_id, str):
                        local_cursor["active_handoff"] = {
                            "kind": "known_attempt_verify",
                            "operation_id": op_id,
                            "task_id": task_id,
                            "attempt_id": attempt.attempt_id,
                            "attempt_number": attempt.attempt_number,
                            "bucket_page_cursor": next_page_cursor,
                        }
                        return {"state": "in_progress", "meaningful_progress": True}, 2
                    if blockers:
                        cursor["offset"] = prev_off
                        return {"state": "waiting", "wait_scope": "local_blocker", "reason": blockers[0]}, 2
                    return {"state": "in_progress", "meaningful_progress": True}, 2
                return None, 2

            out, ops_used = _scan_local_directory(
                directory,
                cursor,
                {"stage": "local_evidence", "offset": 0, "evidence_kind": 0},
                op_budget,
                ops_used,
                _h_attempt,
                ops_state=ops_state,
            )
            if out is not None:
                return out
            continue

        if stage == "local_evidence":
            idx = cursor.get("evidence_kind", 0)
            if type(idx) is not int or not 0 <= idx <= len(evidence_names):
                return {"state": "intervention", "reason": "cleanup_evidence_cursor_invalid"}
            if idx >= len(evidence_names):
                cursor.update({"stage": "reservations", "offset": 0, "reservation_kind": 0})
                continue
            kind = evidence_names[idx]
            directory = local_paths(cfg.runtime_root)[kind]

            def _enqueue_receipt(identity: str, payload: dict[str, Any]) -> dict[str, Any]:
                if is_wrapped and isinstance(op_id, str):
                    local_cursor["active_handoff"] = {
                        "kind": "receipt_child",
                        "operation_id": op_id,
                        "task_id": task_id,
                        "attempt_id": identity,
                        "payload": payload,
                        "bucket_page_cursor": None,
                    }
                return {"state": "in_progress", "meaningful_progress": True}

            def _h_evidence(name: str) -> tuple[dict[str, Any] | None, int]:
                path = directory / name
                if kind == "termination_decisions" and not name.endswith(".json"):
                    try:
                        md = path.lstat()
                    except FileNotFoundError:
                        return None, 1
                    if stat.S_ISLNK(md.st_mode):
                        return {"state": "intervention", "reason": "cleanup_evidence_symlink"}, 1
                    if not stat.S_ISDIR(md.st_mode):
                        return None, 1
                    rp = responsibility_root(cfg.runtime_root)
                    entry = Ledger(rp).find(name) if rp.exists() else None
                    payload = recovery_locator(name, entry["payload"] if isinstance(entry, dict) else {})
                    if payload.get("task_id") != task_id:
                        if name.startswith(f"{task_id}-attempt-"):
                            return {"state": "intervention", "reason": "unmatched_local_evidence_identity_unknown"}, 2
                        return None, 2
                    return _enqueue_receipt(name, payload), 2
                if not name.endswith(".json"):
                    return None, 1
                try:
                    record = read_json(path).get(RECORD_KEYS[kind])
                except FileNotFoundError:
                    return None, 1
                if not isinstance(record, dict):
                    return {"state": "intervention", "reason": "local_cleanup_evidence_malformed"}, 2
                identity = path.parent.name if kind == "termination_decisions" else path.stem
                payload = recovery_locator(identity, record)
                return (_enqueue_receipt(identity, payload), 2) if payload.get("task_id") == task_id else (None, 2)

            out, ops_used = _scan_local_directory(
                directory, cursor, {"evidence_kind": idx + 1, "offset": 0}, op_budget, ops_used, _h_evidence
            )
            if out is not None:
                return out
            continue

        if stage == "reservations":
            idx = cursor.get("reservation_kind", 0)
            if type(idx) is not int or not 0 <= idx <= len(_RESERVATION_KINDS):
                return {"state": "intervention", "reason": "cleanup_reservation_cursor_invalid"}
            if idx >= len(_RESERVATION_KINDS):
                cursor.update({"stage": "local_logs", "offset": 0})
                continue
            directory = local_paths(reservation_runtime_root)[_RESERVATION_KINDS[idx]]
            proj_id = _machine_project_id(cfg, reservation_runtime_root)

            def _h_res(name: str) -> tuple[dict[str, Any] | None, int]:
                if not name.endswith(".json"):
                    return None, 1
                try:
                    res = read_json(directory / name).get("reservation", {})
                except FileNotFoundError:
                    return None, 1
                if _reservation_matches_task(res, task_id, proj_id):
                    release(reservation_runtime_root, res["reservation_id"], "task_cleanup")
                    cursor["offset"], cursor["stage_saw_unlink"] = 0, True
                    return {"state": "in_progress", "meaningful_progress": True}, 2
                return None, 2

            out, ops_used = _scan_local_directory(
                directory, cursor, {"reservation_kind": idx + 1, "offset": 0}, op_budget, ops_used, _h_res
            )
            if out is not None:
                return out
            continue

        if stage == "local_logs":
            directory = cfg.runtime_root / "logs"

            def _h_log(name: str) -> tuple[dict[str, Any] | None, int]:
                if name.startswith(f"{task_id}-") and name.endswith(".log"):
                    (directory / name).unlink(missing_ok=True)
                    cursor["offset"], cursor["stage_saw_unlink"] = 0, True
                    return {"state": "in_progress", "meaningful_progress": True}, 1
                return None, 1

            out, ops_used = _scan_local_directory(
                directory, cursor, {"stage": "local_progress_v1", "offset": 0}, op_budget, ops_used, _h_log
            )
            if out is not None:
                return out
            continue

        if stage in {"local_progress_v1", "local_progress_v2"}:
            v2 = stage == "local_progress_v2"
            ext = cursor.get("extended_progress_version", 2) if v2 else None
            if v2 and (type(ext) is not int or ext not in {2, 3}):
                return {"state": "intervention", "reason": "local_progress_cursor_invalid"}
            directory = cfg.runtime_root / (f"progress-v{ext}-contexts" if v2 else "progress-contexts")
            next_upd: dict[str, Any] = (
                {"extended_progress_version": 3, "offset": 0}
                if (v2 and ext == 2)
                else {"stage": "local_progress_v2" if not v2 else "ack_local", "offset": 0}
            )

            def _h_prog(name: str) -> tuple[dict[str, Any] | None, int]:
                if not name.endswith(".json"):
                    return None, 1
                try:
                    ctx = read_json(directory / name)
                except FileNotFoundError:
                    return None, 1
                if ctx.get("task_id") != task_id:
                    return None, 2
                attempt_id = Path(name).stem
                try:
                    validate_identifier(attempt_id, "attempt_id")
                except (TypeError, ValueError):
                    return {"state": "intervention", "reason": "local_progress_identity_invalid"}, 2
                handoff = {
                    "kind": "progress_artifacts",
                    "operation_id": op_id,
                    "task_id": task_id,
                    "version": 2 if v2 else 1,
                    "extended_progress_version": ext if v2 else 1,
                    "attempt_id": attempt_id,
                    "context_unlinked": False,
                    "artifact_index": 0,
                    "mailbox_offset": 0,
                    "mailbox_dir_stamp": None,
                    "mailbox_saw_unlink": False,
                }
                if is_wrapped and isinstance(op_id, str):
                    local_cursor["active_handoff"] = handoff
                    _save_local_cursor(cfg, op_id, local_cursor)
                rem = None if op_budget is None else max(0, op_budget - ops_state["ops_used"] - 2)
                updated, _, err = _drain_progress_handoff(cfg, handoff, max_local_ops=rem)
                if err is not None:
                    return {"state": "intervention", "reason": err}, 2
                if is_wrapped:
                    local_cursor["active_handoff"] = updated
                if updated is None:
                    # Finding #16: reset offset=0 and clear stage_dir_stamp without
                    # stage_saw_unlink so the fresh pass from 0 IS the single verifying pass.
                    cursor["offset"] = 0
                    cursor.pop("stage_dir_stamp", None)
                    cursor.pop("stage_saw_unlink", None)
                return {"state": "in_progress", "meaningful_progress": True}, 2

            out, ops_used = _scan_local_directory(
                directory, cursor, next_upd, op_budget, ops_used, _h_prog, ops_state=ops_state
            )
            if v2 and ext == 3 and cursor.get("stage") == "ack_local":
                cursor.pop("extended_progress_version", None)
            if out is not None:
                return out
            continue

        return {"state": "intervention", "reason": "cleanup_local_stage_invalid"}


def _restore_and_admit_before_delete(
    cfg: RootConfig, operation: dict[str, Any], cursor: dict[str, Any]
) -> dict[str, Any] | None:
    """Restore any missing Attempt snapshot and admit terminal archive size before deletion."""
    cleanup = operation["cleanup"]
    try:
        mutated = False
        if isinstance(cleanup.get("group_discovery_outcome"), dict):
            mutated, _ = _ensure_monotonic_group_discovery_snapshot(
                cfg, cleanup, None, attempt_number=cursor.get("snapshot_attempt_number"), capture_attempt=True
            )
        _admit_terminal_operation_size(operation, extra_revisions=1 if mutated else 0)
    except Conflict as exc:
        return {"state": "intervention", "reason": str(exc), "cursor": cursor}
    return None


def _advance_cleanup_finalization_step(
    cfg: RootConfig, operation_path: Path, operation: dict[str, Any], cleanup: dict[str, Any], cursor: dict[str, Any]
) -> dict[str, Any]:
    task_id, stage, offset = cleanup["task_id"], cursor.get("stage", "dependency_scan"), cursor.get("offset", 0)
    if type(offset) is not int or offset < 0:
        return {"state": "intervention", "reason": "cleanup_finalization_cursor_invalid"}
    if stage == "await_ack":
        cursor.update({"stage": "dependency_scan", "offset": 0})
        if group_name := cleanup.get("group_name"):
            cursor["group_revision"] = read_group(cfg.shared_root, group_name).get("meta", {}).get("revision")
        return {"state": "in_progress", "cursor": cursor}
    if stage == "dependency_scan":
        if task_path(cfg.shared_root, task_id).exists():
            try:
                refs = projected_dependents(cfg, task_id)
            except ProjectionUnavailable as exc:
                try:
                    mark_degraded(cfg, f"cleanup projection validation failed: {exc}")
                except (OSError, ProjectionUnavailable, TypeError, ValueError):
                    pass
                return {"state": "intervention", "reason": "task_dependency_projection_unavailable", "detail": str(exc)}
            if refs:
                return {"state": "intervention", "reason": "cleanup_task_still_referenced", "cursor": cursor}
        cursor.update({"stage": "claim_archives", "offset": 0})
        return {"state": "in_progress", "cursor": cursor}
    if stage == "claim_archives":
        pending_root = shared_paths(cfg.shared_root)["claim_pending"] / task_id
        name, next_offset = _read_cleanup_child(pending_root, offset)
        if name is None:
            cursor.update({"stage": "group_snapshot_task", "offset": 0})
            return {"state": "in_progress", "cursor": cursor}
        cursor["offset"] = next_offset
        if name.endswith(".json"):
            pending_path = pending_root / name
            record = read_json(pending_path)
            archive = record.get("claim_archive", {})
            if archive.get("task_id") != task_id or type(archive.get("fencing_token")) is not int:
                return {"state": "intervention", "reason": "claim_archive_identity_invalid", "cursor": cursor}
            try:
                create_if_absent(
                    shared_paths(cfg.shared_root)["claim_archive"] / task_id / f"{archive['fencing_token']}.json",
                    record,
                )
            except CASConflict:
                pass
            pending_path.unlink(missing_ok=True)
            cursor["offset"] = 0
        return {"state": "in_progress", "cursor": cursor}
    if stage == "group_snapshot_task":
        if not task_path(cfg.shared_root, task_id).exists():
            blocked = _restore_and_admit_before_delete(cfg, operation, cursor)
            if blocked is not None:
                return blocked
            cursor.update({"stage": "attempts_delete", "offset": 0})
            return {"state": "in_progress", "cursor": cursor}
        task = load_task(cfg, task_id)
        if task.control.get("cleanup_operation_id") != cleanup.get("operation_id"):
            return {"state": "intervention", "reason": "cleanup_task_owner_mismatch", "cursor": cursor}
        try:
            mutated, attempt_present = _ensure_monotonic_group_discovery_snapshot(
                cfg, cleanup, task, capture_attempt=False
            )
        except Conflict:
            return {"state": "intervention", "reason": "cleanup_group_discovery_mismatch", "cursor": cursor}
        if attempt_present:
            try:
                _admit_terminal_operation_size(operation, extra_revisions=1 if mutated else 0)
            except Conflict as exc:
                return {"state": "intervention", "reason": str(exc), "cursor": cursor}
            cursor.update({"stage": "attempts_delete", "offset": 0})
            return {"state": "in_progress", "cursor": cursor}
        cursor.update(
            {
                "stage": "group_snapshot_attempt",
                "snapshot_attempt_number": task.attempt_control.get("current_attempt_number"),
            }
        )
        return {"state": "in_progress", "cursor": cursor}
    if stage == "group_snapshot_attempt":
        if not isinstance(cleanup.get("group_discovery_outcome"), dict):
            cursor.update({"stage": "group_snapshot_task", "offset": 0})
            return {"state": "in_progress", "cursor": cursor}
        try:
            mutated, _ = _ensure_monotonic_group_discovery_snapshot(
                cfg,
                cleanup,
                None,
                attempt_number=cursor.get("snapshot_attempt_number"),
                capture_attempt=True,
            )
            _admit_terminal_operation_size(operation, extra_revisions=1 if mutated else 0)
        except Conflict as exc:
            return {"state": "intervention", "reason": str(exc), "cursor": cursor}
        cursor.update({"stage": "attempts_delete", "offset": 0})
        return {"state": "in_progress", "cursor": cursor}
    if stage in {"progress_delete", "progress_v2_delete"}:
        from .progress import _progress_lock_path

        with exclusive(_progress_lock_path(cfg.shared_root, task_id), blocking=False) as acquired:
            if not acquired:
                return {"state": "waiting", "reason": "progress_lock_busy", "cursor": cursor}
            ext = cursor.get("extended_progress_version", 2) if stage == "progress_v2_delete" else None
            if stage == "progress_v2_delete" and (type(ext) is not int or ext not in {2, 3}):
                return {"state": "intervention", "reason": "cleanup_shared_cursor_invalid", "cursor": cursor}
            directory = (
                Path(cfg.shared_root) / ("progress" if stage == "progress_delete" else f"progress-v{ext}") / task_id
            )
            name, next_offset = _read_cleanup_child(directory, offset)
            if name is not None:
                cursor["offset"] = next_offset
                child = directory / name
                if child.is_symlink() or not child.is_file():
                    return {"state": "intervention", "reason": "cleanup_shared_child_unsafe", "cursor": cursor}
                child.unlink(missing_ok=True)
                cursor["offset"] = 0
                return {"state": "in_progress", "cursor": cursor}
            if directory.exists():
                directory.rmdir()
            if stage == "progress_delete" or ext == 3:
                cursor.pop("extended_progress_version", None)
                cursor.update(
                    {"stage": "progress_v2_delete" if stage == "progress_delete" else "task_delete", "offset": 0}
                )
            else:
                cursor.update({"extended_progress_version": 3, "offset": 0})
            return {"state": "in_progress", "cursor": cursor}
    if stage in {"attempts_delete", "logs_delete"}:
        if stage == "attempts_delete":
            blocked = _restore_and_admit_before_delete(cfg, operation, cursor)
            if blocked is not None:
                return blocked
        directory = shared_paths(cfg.shared_root)["attempts" if stage == "attempts_delete" else "logs"] / task_id
        name, next_offset = _read_cleanup_child(directory, offset)
        if name is not None:
            cursor["offset"] = next_offset
            child = directory / name
            if child.is_symlink() or not child.is_file():
                return {"state": "intervention", "reason": "cleanup_shared_child_unsafe", "cursor": cursor}
            if stage == "attempts_delete" and AttemptRecord.from_dict(read_json(child)).task_id != task_id:
                return {"state": "intervention", "reason": "cleanup_attempt_identity_mismatch", "cursor": cursor}
            child.unlink(missing_ok=True)
            cursor["offset"] = 0
            return {"state": "in_progress", "cursor": cursor}
        if directory.exists():
            directory.rmdir()
        cursor.update({"stage": "logs_delete" if stage == "attempts_delete" else "progress_delete", "offset": 0})
        return {"state": "in_progress", "cursor": cursor}
    if stage == "deadline_index":
        cursor.update({"stage": "task_delete", "offset": 0})
        return {"state": "in_progress", "cursor": cursor}
    if stage == "task_delete":
        if group_name := cleanup.get("group_name"):
            group_rev = read_group(cfg.shared_root, group_name).get("meta", {}).get("revision")
            if group_rev != cursor.get("group_revision"):
                cursor.update({"stage": "dependency_scan", "offset": 0, "group_revision": group_rev})
                return {"state": "in_progress", "cursor": cursor}
        _finalize_cleanup_operation(cfg, operation)
        finalized_path = locate_operation_path(cfg, "cleanup", task_id)
        if not finalized_path.exists():
            return {"state": "intervention", "reason": "cleanup_finalization_truth_missing", "cursor": cursor}
        finalized = read_json_limited(
            finalized_path, max_bytes=1_048_576, record_type="maintenance_cleanup_finalization"
        ).get("cleanup", {})
        if finalized.get("state") != "completed":
            return {"state": "waiting", "reason": "cleanup_finalization_pending", "cursor": cursor}
        return {"state": "completed", "operation_id": cleanup.get("operation_id"), "cursor": {}}
    return {"state": "intervention", "reason": "cleanup_finalization_stage_invalid", "cursor": cursor}
