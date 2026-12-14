"""Bounded, atomic Plumbing command workflows for qexp."""

from __future__ import annotations

import base64
import binascii
import json
import os
import re
import shlex
import stat
from pathlib import Path
from typing import Any

from .. import observer
from ..agent.config import load_agent_config
from ..agent.context import MachineRuntime, _effective_runtime_id
from ..agent.identity import MachineRuntimeIdentityError, load_identity_record
from ..agent.inventory import (
    BindingIndex,
    canonical_shared_root,
    find_inventory_entries,
    inventory_selection_error,
    load_inventory,
)
from ..agent.machine_naming import NAME_MISMATCH, name_mismatch_details
from ..config_types import RootConfig
from ..gpu_policy import show_gpu_policy
from ..layout import project_id
from ..runtime.observation.api import ObservationError
from ..runtime.observation.projection import inspect_observation, read_prefix_candidates
from ..runtime.paths import attempt_path, machine_registration_path, shared_log_path, shared_paths, task_path
from ..runtime.project_format import RANKED_QUEUE_CAPABILITY
from ..runtime.rank_authority import rank_authority_path, read_rank_authority
from ..runtime.ready_v3 import (
    ReadyIndex,
    ReadyV3StorageError,
    list_dirty_markers,
    read_owner_manifest,
    read_ready_v3_owners,
    read_ready_v3_state,
    ready_v3_state_path,
)
from ..runtime.ready_v3.layout import ready_v3_build_path
from ..runtime.records import TASK_ID_PATTERN, AttemptRecord, TaskRecord, validate_identifier
from ..runtime.registration_authority import registration_state
from ..runtime.registration_protocol import MAX_REGISTRATION_RECORD_BYTES, validate_registration
from ..runtime.resources.reservations import snapshot_with_cpu_policy
from ..runtime.store import bounded_json_files, iter_json, read_json
from ..runtime.tasks import load_task
from . import context as context_commands
from .logs import LogUnavailableError, _confined_log_path, _latest_attempt_for_logs, _open_confined_log

_DURATION_PATTERN = re.compile(r"^([0-9]+)([smhd])?$")
_ATTEMPT_CURSOR_FIELDS = frozenset({"v", "task_id", "after"})
_CANONICAL_BASE64_PATTERN = re.compile(r"^(?:[A-Za-z0-9_-]{4})*(?:[A-Za-z0-9_-]{2}(?:==)?|[A-Za-z0-9_-]{3}=?){0,1}$")
_FALLBACK_SCAN_LIMIT = 200
_MAX_LOG_READ_BYTES = 1_048_576
_CURSOR_LIMIT_MAX = 200
_ATTEMPT_LIMIT_MAX = 100


def parse_duration_seconds(value: object) -> int:
    """Parse a duration token (`<int>[s|m|h|d]`, bare integer = seconds)."""
    if type(value) is int:
        if value < 0:
            raise ValueError("duration must be non-negative.")
        return value
    if not isinstance(value, str):
        raise ValueError("duration must be a non-negative integer or <num>[s|m|h|d].")
    text = value.strip()
    matched = _DURATION_PATTERN.fullmatch(text)
    if matched is None:
        raise ValueError("duration must be a non-negative integer optionally followed by s, m, h, or d.")
    amount = int(matched.group(1), 10)
    unit = matched.group(2) or "s"
    multiplier = {"s": 1, "m": 60, "h": 3600, "d": 86400}[unit]
    return amount * multiplier


def _read_only_machine_runtime(runtime_root: str | Path | None) -> dict[str, Any]:
    runtime = MachineRuntime(runtime_root)
    info: dict[str, Any] = {
        "machine_runtime_root": str(runtime.root),
        "initialized": False,
        "identity_state": "uninitialized",
        "machine_name": None,
        "runtime_id": None,
        "identity_error": None,
    }
    identity_path = runtime.paths["identity"]
    if not identity_path.exists():
        return info
    try:
        record = load_identity_record(identity_path)
    except (OSError, RuntimeError, TypeError, ValueError, MachineRuntimeIdentityError) as exc:
        info["identity_state"] = "damaged"
        info["identity_error"] = str(exc)
        return info
    if record is None:
        return info
    runtime_id = _effective_runtime_id(record["instance_id"], record.get("runtime_id"))
    info["runtime_id"] = runtime_id
    try:
        agent_cfg = load_agent_config(runtime, require_initialized=False)
    except (OSError, RuntimeError, TypeError, ValueError, KeyError) as exc:
        info["identity_state"] = "damaged"
        info["identity_error"] = str(exc)
        return info
    info["initialized"] = True
    info["identity_state"] = "initialized"
    info["machine_name"] = agent_cfg.name
    return info


def _bounded_fallback_prefix(cfg: RootConfig, prefix: str, *, limit: int = 21) -> tuple[list[str], bool]:
    tasks_dir = shared_paths(cfg.shared_root)["tasks"]
    if not tasks_dir.is_dir():
        return [], True
    candidates, truncated = bounded_json_files(tasks_dir, _FALLBACK_SCAN_LIMIT)
    matches: list[str] = []
    corrupt = False
    for path in candidates:
        try:
            task = load_task(cfg, path.stem)
        except (OSError, AttributeError, RuntimeError, ValueError, TypeError, KeyError):
            corrupt = True
            continue
        if task.task_id != path.stem:
            corrupt = True
            continue
        if task.task_id.startswith(prefix):
            matches.append(task.task_id)
            if len(matches) >= limit:
                return matches, False
    return matches, not truncated and not corrupt


def _bounded_fallback_exact_name(cfg: RootConfig, name: str, *, limit: int = 21) -> tuple[list[str], bool]:
    tasks_dir = shared_paths(cfg.shared_root)["tasks"]
    if not tasks_dir.is_dir():
        return [], True
    paths, truncated = bounded_json_files(tasks_dir, _FALLBACK_SCAN_LIMIT)
    matches: list[str] = []
    corrupt = False
    for path in paths[:_FALLBACK_SCAN_LIMIT]:
        try:
            task = load_task(cfg, path.stem)
        except (OSError, AttributeError, RuntimeError, ValueError, TypeError, KeyError):
            corrupt = True
            continue
        if task.task_id != path.stem:
            corrupt = True
            continue
        if task.name == name:
            matches.append(task.task_id)
            if len(matches) >= limit:
                return matches, False
    return matches, not truncated and not corrupt


def _resolve_target_selector(cfg: RootConfig, target: str) -> tuple[dict[str, Any], int]:
    if not isinstance(target, str) or not target:
        raise ValueError("target selector must be a non-empty string.")
    if len(target) > 250:
        raise ValueError("target selector must be at most 250 characters.")

    valid_id_chars = TASK_ID_PATTERN.fullmatch(target) is not None
    if valid_id_chars and task_path(cfg.shared_root, target).is_file():
        load_task(cfg, target)
        return (
            {
                "query": target,
                "status": "resolved",
                "match_kind": "exact_id",
                "task_id": target,
                "candidates": [target],
                "complete": True,
            },
            0,
        )

    if valid_id_chars:
        try:
            page = read_prefix_candidates(cfg, target, max_candidates=21)
            matches = list(page.keys)
            complete = page.exhausted
        except ObservationError as exc:
            if exc.code not in {"index_not_ready", "index_unavailable"}:
                raise
            matches, complete = _bounded_fallback_prefix(cfg, target, limit=21)
        if len(matches) == 1 and complete:
            return (
                {
                    "query": target,
                    "status": "resolved",
                    "match_kind": "unique_prefix",
                    "task_id": matches[0],
                    "candidates": matches,
                    "complete": True,
                },
                0,
            )
        if matches or not complete:
            return (
                {
                    "query": target,
                    "status": "ambiguous",
                    "match_kind": "prefix",
                    "task_id": None,
                    "candidates": matches[:20],
                    "complete": complete,
                },
                2,
            )

    try:
        name_page = observer.list_tasks_page(cfg, name=target, page_size=20)
        name_matches = [str(item["task_id"]) for item in name_page.get("items", ()) if isinstance(item, dict)]
        name_complete = name_page.get("next_cursor") is None
    except ObservationError as exc:
        if exc.code not in {"index_not_ready", "index_unavailable"}:
            raise
        name_matches, name_complete = _bounded_fallback_exact_name(cfg, target, limit=20)

    if len(name_matches) == 1 and name_complete:
        return (
            {
                "query": target,
                "status": "resolved",
                "match_kind": "exact_name",
                "task_id": name_matches[0],
                "candidates": name_matches,
                "complete": True,
            },
            0,
        )
    if name_matches or not name_complete:
        return (
            {
                "query": target,
                "status": "ambiguous",
                "match_kind": "name",
                "task_id": None,
                "candidates": name_matches[:20],
                "complete": name_complete,
            },
            2,
        )

    return (
        {
            "query": target,
            "status": "not_found",
            "match_kind": None,
            "task_id": None,
            "candidates": [],
            "complete": True,
        },
        1,
    )


def resolve_context(
    *,
    explicit_project: str | None = None,
    target: str | None = None,
    machine_runtime_root: str | Path | None = None,
    invocation_cwd: Path | None = None,
) -> tuple[dict[str, Any], int]:
    """Deterministically inspect MachineRuntime, Project, and optional target selector."""
    cwd = Path.cwd().expanduser().resolve() if invocation_cwd is None else Path(invocation_cwd).expanduser().resolve()
    machine_info = _read_only_machine_runtime(machine_runtime_root)

    selection: context_commands.ProjectSelection | None = None
    try:
        selection = context_commands.resolve_project(explicit_project, invocation_cwd=cwd)
    except context_commands.ProjectSelectionError as exc:
        if explicit_project is None and target is None and str(exc).startswith("Project is required;"):
            selection = None
        else:
            raise

    project_info: dict[str, Any] | None = None
    target_info: dict[str, Any] | None = None
    exit_code = 0
    if selection is not None:
        shared_root = selection.shared_root
        project_info = {
            "project_root": str(shared_root.parent),
            "shared_root": str(shared_root),
            "project_id": project_id(shared_root),
            "selection_source": selection.source,
        }
        if target is not None:
            machine_name = machine_info["machine_name"] or "unbound"
            cfg = context_commands.config_for_selection(
                selection,
                machine_name=machine_name,
                runtime_root=machine_runtime_root,
                require_initialized=True,
            )
            target_info, exit_code = _resolve_target_selector(cfg, target)
    elif target is not None:
        raise context_commands.ProjectSelectionError(
            "Project is required to resolve a Task target; pass --project PATH or run 'qexp use --project PATH'."
        )

    return (
        {
            "schema_version": 1,
            "machine_runtime": machine_info,
            "project": project_info,
            "target": target_info,
        },
        exit_code,
    )


def _encode_attempt_cursor(task_id: str, after: int) -> str:
    encoded = json.dumps({"after": after, "task_id": task_id, "v": 1}, ensure_ascii=True, separators=(",", ":"))
    return base64.urlsafe_b64encode(encoded.encode("utf-8")).decode("ascii").rstrip("=")


def _decode_attempt_cursor(cursor: str, *, task_id: str) -> int:
    if (
        not isinstance(cursor, str)
        or not cursor
        or len(cursor) > 4096
        or "=" in cursor
        or _CANONICAL_BASE64_PATTERN.fullmatch(cursor) is None
    ):
        raise ValueError("attempt cursor is invalid; restart without --cursor.")
    try:
        raw = cursor.encode("ascii")
        decoded = base64.b64decode(raw + b"=" * (-len(raw) % 4), altchars=b"-_", validate=True)
        if base64.urlsafe_b64encode(decoded).decode("ascii").rstrip("=") != cursor:
            raise ValueError("non-canonical cursor")
        payload = json.loads(decoded.decode("utf-8"))
    except (ValueError, UnicodeDecodeError, binascii.Error) as exc:
        raise ValueError("attempt cursor is invalid; restart without --cursor.") from exc
    if not isinstance(payload, dict) or frozenset(payload) != _ATTEMPT_CURSOR_FIELDS:
        raise ValueError("attempt cursor is invalid; restart without --cursor.")
    if type(payload["v"]) is not int or payload["v"] != 1 or payload["task_id"] != task_id:
        raise ValueError("attempt cursor does not match this Task; restart without --cursor.")
    after = payload["after"]
    if type(after) is not int or after < 1:
        raise ValueError("attempt cursor is invalid; restart without --cursor.")
    return after


def _attempt_view(
    cfg: RootConfig,
    task: Any,
    attempt: AttemptRecord,
    *,
    include_raw: bool = False,
) -> dict[str, Any]:
    process = attempt.process if isinstance(attempt.process, dict) else {}
    timestamps = attempt.timestamps if isinstance(attempt.timestamps, dict) else {}
    result = attempt.result if isinstance(attempt.result, dict) else {}
    lease = attempt.lease if isinstance(attempt.lease, dict) else {}
    refs = process.get("log_references") or []
    log_path = str(refs[0]) if refs else str(shared_log_path(cfg.shared_root, task.task_id, attempt.attempt_id))
    is_cpu = bool(not attempt.assigned_gpus and task.spec.requested_cpus)
    view: dict[str, Any] = {
        "task_id": attempt.task_id,
        "attempt_number": attempt.attempt_number,
        "attempt_id": attempt.attempt_id,
        "phase": attempt.phase,
        "machine_name": attempt.machine_name,
        "lane": "cpu" if is_cpu else "gpu",
        "assigned_gpus": list(attempt.assigned_gpus),
        "requested_cpus": task.spec.requested_cpus if is_cpu else None,
        "reservation_id": attempt.reservation_id,
        "authority_mode": attempt.authority_mode,
        "current_fencing_token": attempt.current_fencing_token,
        "token_history": list(attempt.token_history),
        "wrapper_pid": process.get("wrapper_pid"),
        "process_group_id": process.get("process_group_id"),
        "exit_code": result.get("exit_code"),
        "signal": result.get("signal"),
        "result_category": result.get("category"),
        "result_reason": result.get("reason"),
        "claimed_at": lease.get("claimed_at"),
        "launch_authorized_at": timestamps.get("launch_authorized_at"),
        "process_created_at": timestamps.get("process_created_at"),
        "running_at": timestamps.get("running_at"),
        "orphaned_at": timestamps.get("orphaned_at"),
        "recovered_at": timestamps.get("recovered_at"),
        "finished_at": timestamps.get("finished_at"),
        "log_path": log_path,
        "show_command": shlex.join(
            [
                "qexp",
                "admin",
                "attempts",
                task.task_id,
                str(attempt.attempt_number),
                "--project",
                str(cfg.project_root),
            ]
        ),
    }
    if include_raw:
        view.update(
            {
                "schema_version": 1,
                "project_root": str(cfg.project_root),
                "lease": dict(lease),
                "authorization": dict(attempt.authorization),
                "process": dict(process),
                "termination": dict(attempt.termination),
                "timestamps": dict(timestamps),
                "result": dict(result),
                "meta": dict(attempt.meta),
            }
        )
    return view


def _attempt_unavailable_view(
    cfg: RootConfig,
    task: Any,
    attempt_number: int,
    *,
    phase: str,
    record_state: str,
    error_code: str,
    error_message: str,
) -> dict[str, Any]:
    """Return the stable summary shape for an Attempt whose evidence is incomplete."""
    return {
        "task_id": task.task_id,
        "attempt_number": attempt_number,
        "attempt_id": None,
        "phase": phase,
        "machine_name": None,
        "lane": "unknown",
        "assigned_gpus": [],
        "reservation_id": None,
        "authority_mode": None,
        "current_fencing_token": None,
        "log_path": None,
        "show_command": shlex.join(
            [
                "qexp",
                "admin",
                "attempts",
                task.task_id,
                str(attempt_number),
                "--project",
                str(cfg.project_root),
            ]
        ),
        "record_state": record_state,
        "error": {"code": error_code, "message": error_message},
    }


def _load_task_for_attempt_inspection(cfg: RootConfig, task_id: str) -> TaskRecord:
    validate_identifier(task_id, "task_id")
    if task_id in {".", ".."}:
        raise ValueError("task_id must identify a Task.")
    if task_path(cfg.shared_root, task_id).is_symlink():
        raise ValueError("Task record must be a regular file.")
    task = load_task(cfg, task_id)
    if task.task_id != task_id:
        raise ValueError(f"Task record identity does not match {task_id!r}.")
    return task


def list_task_attempts(
    cfg: RootConfig,
    task_id: str,
    *,
    limit: int = 20,
    cursor: str | None = None,
) -> dict[str, Any]:
    """List bounded Task Attempts ordered by ascending numeric Attempt number."""
    if type(limit) is not int or not 1 <= limit <= _ATTEMPT_LIMIT_MAX:
        raise ValueError(f"--limit must be an integer from 1 through {_ATTEMPT_LIMIT_MAX}.")
    after = _decode_attempt_cursor(cursor, task_id=task_id) if cursor is not None else 0
    task = _load_task_for_attempt_inspection(cfg, task_id)
    next_attempt_number = task.attempt_control.get("next_attempt_number")
    if type(next_attempt_number) is not int or next_attempt_number < 1:
        raise ValueError("Task attempt control has an invalid next_attempt_number.")

    # ``next_attempt_number`` is the authoritative high-water mark.  Attempt
    # records can be absent after a claim/materialization failure, so do not
    # infer the range from the directory.  Reading only the requested numeric
    # paths keeps this page bounded even when historical evidence is large or
    # the directory contains unrelated files.
    last_expected_number = next_attempt_number - 1
    first_number = max(1, after + 1)
    last_number = min(last_expected_number, first_number + limit - 1)
    page_numbers = range(first_number, last_number + 1) if first_number <= last_number else range(0)
    has_more = last_number < last_expected_number
    items = []
    for number in page_numbers:
        path = attempt_path(cfg.shared_root, task_id, number)
        try:
            record = AttemptRecord.from_dict(read_json(path))
        except FileNotFoundError as exc:
            items.append(
                _attempt_unavailable_view(
                    cfg,
                    task,
                    number,
                    phase="unavailable",
                    record_state="missing",
                    error_code="attempt_record_missing",
                    error_message=str(exc),
                )
            )
            continue
        except (OSError, TypeError, ValueError, KeyError, AttributeError) as exc:
            items.append(
                _attempt_unavailable_view(
                    cfg,
                    task,
                    number,
                    phase="error",
                    record_state="unreadable",
                    error_code="attempt_record_unreadable",
                    error_message=str(exc),
                )
            )
            continue
        if record.task_id != task_id or record.attempt_number != number:
            items.append(
                _attempt_unavailable_view(
                    cfg,
                    task,
                    number,
                    phase="error",
                    record_state="identity_mismatch",
                    error_code="attempt_identity_mismatch",
                    error_message=f"Attempt record identity does not match Task {task_id!r} number {number}.",
                )
            )
            continue
        items.append(_attempt_view(cfg, task, record))
    next_cursor = _encode_attempt_cursor(task_id, last_number) if has_more and items else None
    return {
        "schema_version": 1,
        "task_id": task_id,
        "project_root": str(cfg.project_root),
        "items": items,
        "next_cursor": next_cursor,
        "total_observed": last_expected_number,
        "truncated": has_more,
    }


def show_task_attempt(cfg: RootConfig, task_id: str, attempt_number: int) -> dict[str, Any]:
    """Perform an O(1) read of one exact `<task_id>/<number>.json` Attempt."""
    if type(attempt_number) is not int or attempt_number < 1:
        raise ValueError("attempt number must be a positive integer.")
    task = _load_task_for_attempt_inspection(cfg, task_id)
    path = attempt_path(cfg.shared_root, task_id, attempt_number)
    if not path.is_file():
        raise FileNotFoundError(f"Attempt #{attempt_number} for Task {task_id!r} was not found.")
    attempt = AttemptRecord.from_dict(read_json(path))
    if attempt.task_id != task_id or attempt.attempt_number != attempt_number:
        raise ValueError(f"Attempt record identity does not match Task {task_id!r} number {attempt_number}.")
    return _attempt_view(cfg, task, attempt, include_raw=True)


def read_task_log_range(
    cfg: RootConfig,
    task_id: str,
    *,
    offset: int = 0,
    max_bytes: int = 65536,
    attempt_number: int | None = None,
) -> dict[str, Any]:
    """Read a bounded byte range from a Task Attempt log for agent/plumbing consumption."""
    if type(offset) is not int or offset < 0:
        raise ValueError("--offset must be a non-negative integer.")
    if type(max_bytes) is not int or not 1 <= max_bytes <= _MAX_LOG_READ_BYTES:
        raise ValueError(f"--bytes must be an integer from 1 through {_MAX_LOG_READ_BYTES}.")
    if attempt_number is not None and (type(attempt_number) is not int or attempt_number < 1):
        raise ValueError("--attempt must be a positive integer.")

    task = _load_task_for_attempt_inspection(cfg, task_id)
    if attempt_number is not None:
        path = attempt_path(cfg.shared_root, task_id, attempt_number)
        try:
            attempt = AttemptRecord.from_dict(read_json(path))
        except FileNotFoundError as exc:
            raise LogUnavailableError(
                f"Attempt #{attempt_number} record for Task {task_id!r} was not found.",
                task_id=task_id,
                code="attempt_not_found",
            ) from exc
    else:
        attempt = _latest_attempt_for_logs(cfg, task)

    process = attempt.process if isinstance(attempt.process, dict) else {}
    log_path = _confined_log_path(cfg, task_id, attempt.attempt_id, process.get("log_references"))
    if not log_path.exists():
        raise LogUnavailableError(
            f"log for Task {task_id!r} Attempt {attempt.attempt_id!r} on machine "
            f"{attempt.machine_name!r} was not found at {log_path}",
            task_id=task_id,
            code="log_not_found",
        )
    with _open_confined_log(log_path, shared_paths(cfg.shared_root)["logs"]) as handle:
        file_stat = os.fstat(handle.fileno())
        file_size = file_stat.st_size
        if offset >= file_size:
            raw = b""
            next_offset = offset
            eof = True
        else:
            handle.seek(offset)
            raw = handle.read(max_bytes)
            next_offset = offset + len(raw)
            eof = next_offset >= file_size
    return {
        "schema_version": 1,
        "task_id": task_id,
        "attempt_number": attempt.attempt_number,
        "attempt_id": attempt.attempt_id,
        "log_path": str(log_path),
        "offset": offset,
        "bytes_read": len(raw),
        "next_offset": next_offset,
        "file_size": file_size,
        "eof": eof,
        "content": raw.decode("utf-8", errors="replace"),
    }


def inspect_agent_reservations(
    runtime: MachineRuntime,
    *,
    lane: str = "all",
    project_id_filter: str | None = None,
) -> dict[str, Any]:
    """Read local active, provisional, and draining GPU/CPU reservations without mutating state."""
    if lane not in {"all", "gpu", "cpu"}:
        raise ValueError("--lane must be one of: all, gpu, cpu.")
    runtime.require_initialized()
    machine_name = load_agent_config(runtime).name
    runtime_id = runtime.observe_instance_id()
    gpu_policy = show_gpu_policy(runtime, read_only=True)
    draining_gpu_ids = set(gpu_policy.get("draining_gpu_ids") or ())
    snapshot, cpu_policy = snapshot_with_cpu_policy(
        runtime.root,
        blocking=True,
        reconcile_cpu=False,
        reconcile_gpu=False,
    )

    records: list[dict[str, Any]] = []
    cpu_reserved = 0
    for default_state, collection in (("active", snapshot.active), ("provisional", snapshot.provisional)):
        for reservation in collection:
            is_cpu = reservation.get("cpu_slots") is not None
            rec_lane = "cpu" if is_cpu else "gpu"
            if is_cpu:
                cpu_reserved += int(reservation.get("cpu_slots") or 0)
            if lane != "all" and rec_lane != lane:
                continue
            if project_id_filter is not None and reservation.get("project_id") != project_id_filter:
                continue
            raw_state = str(reservation.get("state") or default_state)
            gpu_ids = [int(item) for item in (reservation.get("gpu_ids") or ())]
            is_draining = rec_lane == "gpu" and bool(set(gpu_ids) & draining_gpu_ids)
            effective_state = "draining" if is_draining else raw_state
            records.append(
                {
                    "reservation_id": reservation.get("reservation_id"),
                    "lane": rec_lane,
                    "state": effective_state,
                    "raw_state": raw_state,
                    "project_id": reservation.get("project_id"),
                    "shared_root": reservation.get("shared_root"),
                    "task_id": reservation.get("task_id"),
                    "attempt_id": reservation.get("attempt_id"),
                    "fencing_token": reservation.get("fencing_token"),
                    "gpu_ids": gpu_ids,
                    "cpu_slots": reservation.get("cpu_slots"),
                    "created_at": reservation.get("created_at"),
                    "expires_at": reservation.get("expires_at"),
                    "safe_reconciliation_at": reservation.get("safe_at") or reservation.get("safe_reconciliation_at"),
                    "executor_owner": reservation.get("executor_owner"),
                }
            )
    records.sort(key=lambda item: (str(item["lane"]), str(item["state"]), str(item["reservation_id"] or "")))
    counts = {
        "active": sum(1 for item in records if item["state"] == "active"),
        "provisional": sum(1 for item in records if item["state"] == "provisional"),
        "draining": sum(1 for item in records if item["state"] == "draining"),
        "total": len(records),
    }
    return {
        "schema_version": 1,
        "machine_name": machine_name,
        "machine_runtime_root": str(runtime.root),
        "runtime_id": runtime_id,
        "gpu_policy": {
            "mode": gpu_policy.get("mode"),
            "source": gpu_policy.get("source"),
            "visible_gpu_ids": gpu_policy.get("visible_gpu_ids"),
            "reserved_gpu_ids": gpu_policy.get("reserved_gpu_ids"),
            "unreserved_gpu_ids": gpu_policy.get("unreserved_gpu_ids"),
            "draining_gpu_ids": gpu_policy.get("draining_gpu_ids"),
            **({"external_vram": gpu_policy["external_vram"]} if "external_vram" in gpu_policy else {}),
        },
        "cpu_lane": {
            "capacity": cpu_policy.capacity,
            "reserved_slots": cpu_reserved,
            "free_slots": max(0, cpu_policy.capacity - cpu_reserved),
            "revision": cpu_policy.revision,
        },
        "counts": counts,
        "reservations": records,
    }


def _read_ready_v3_build_info(root: Path) -> dict[str, Any] | None:
    build_path = ready_v3_build_path(root)
    if not build_path.exists():
        return None
    try:
        raw = read_json(build_path)
        body = raw.get("build") if isinstance(raw, dict) else None
        if not isinstance(body, dict):
            return {"state": "unreadable"}
        return dict(body)
    except (OSError, TypeError, ValueError):
        return {"state": "unreadable"}


def _read_rank_authority_status(cfg: RootConfig) -> dict[str, Any]:
    path = rank_authority_path(cfg.shared_root)
    if not path.exists():
        return {"state": "absent", "min_rank": None, "max_rank": None, "revision": None}
    try:
        authority = read_rank_authority(cfg)
        return {
            "state": "active",
            "min_rank": authority["min_rank"],
            "max_rank": authority["max_rank"],
            "revision": authority["revision"],
        }
    except (OSError, TypeError, ValueError, KeyError) as exc:
        return {"state": "degraded", "min_rank": None, "max_rank": None, "revision": None, "error": str(exc)}


def inspect_ready_index(cfg: RootConfig, *, cursor_limit: int = 50) -> dict[str, Any]:
    """Read ready_v3 state, bounded bucket catalog, rank authority, and observation health."""
    if type(cursor_limit) is not int or not 1 <= cursor_limit <= _CURSOR_LIMIT_MAX:
        raise ValueError(f"--limit must be an integer from 1 through {_CURSOR_LIMIT_MAX}.")
    root = cfg.shared_root
    state_path = ready_v3_state_path(root)
    rv3_state = read_ready_v3_state(cfg) if state_path.exists() else None
    if not state_path.exists():
        state_name = "absent"
        index_rev = None
        rebuild_gen = None
    elif rv3_state is None:
        state_name = "degraded"
        index_rev = None
        rebuild_gen = None
    else:
        state_name = str(rv3_state["state"])
        index_rev = int(rv3_state["index_revision"])
        rebuild_gen = int(rv3_state["rebuild_generation"])

    build_info = _read_ready_v3_build_info(root)
    dirty_files = [path.name for path in list_dirty_markers(cfg)]
    findings = ReadyIndex(cfg).inspect_health()
    error_findings = [finding for finding in findings if finding.severity == "error"]

    owners_rev: int | None = None
    owner_count = 0
    total_buckets = 0
    buckets_sample: list[dict[str, Any]] = []
    try:
        owners_doc = read_ready_v3_owners(cfg, require_present=state_path.exists())
        owners_rev = int(owners_doc.get("revision", 0))
        owners_entries = owners_doc.get("entries", {})
        if isinstance(owners_entries, dict):
            owner_count = len(owners_entries)
            for owner_key in sorted(owners_entries):
                try:
                    manifest = read_owner_manifest(root, owner_key, require_present=True)
                except (ReadyV3StorageError, OSError, ValueError):
                    continue
                manifest_buckets = manifest.get("buckets", {})
                if not isinstance(manifest_buckets, dict):
                    continue
                for bucket_name, bmeta in sorted(manifest_buckets.items()):
                    if not isinstance(bmeta, dict):
                        continue
                    total_buckets += 1
                    if len(buckets_sample) < cursor_limit:
                        buckets_sample.append(
                            {
                                "owner_key": owner_key,
                                "bucket_name": bucket_name,
                                "bucket_key": f"{owner_key}/{bucket_name}",
                                "eligibility_key": bmeta.get("eligibility_key"),
                                "lane": bmeta.get("lane"),
                                "width": bmeta.get("width"),
                                "revision": bmeta.get("revision"),
                                "page_count": bmeta.get("page_count"),
                                "entry_count": bmeta.get("entry_count"),
                            }
                        )
    except (ReadyV3StorageError, OSError, ValueError):
        pass

    degraded_reasons: list[str] = []
    if rv3_state is not None and rv3_state.get("degraded_reason"):
        degraded_reasons.append(str(rv3_state["degraded_reason"]))
    for finding in findings:
        if finding.code not in degraded_reasons and (
            finding.severity == "error" or finding.code == "ready_v3_dirty_markers"
        ):
            degraded_reasons.append(finding.code)

    ready_status: dict[str, Any] = {
        "format": "ready_v3",
        "state": state_name,
        "revision": index_rev,
        "index_revision": index_rev,
        "rebuild_generation": rebuild_gen,
        "updated_at": rv3_state.get("updated_at") if rv3_state is not None else None,
        "writer_capability": RANKED_QUEUE_CAPABILITY,
        "build": build_info,
        "dirty_marker_count": len(dirty_files),
        "dirty_markers": dirty_files[:cursor_limit],
        "owners_revision": owners_rev,
        "owner_count": owner_count,
        "bucket_count": total_buckets,
        "degraded_reasons": degraded_reasons,
        "findings": [finding.to_dict() for finding in findings],
    }
    rank_authority_status = _read_rank_authority_status(cfg)
    obs_status = inspect_observation(cfg)

    healthy = bool(
        state_name == "active"
        and not error_findings
        and not dirty_files
        and rank_authority_status.get("state") == "active"
        and obs_status.get("state") == "active"
        and not obs_status.get("dirty")
    )
    return {
        "schema_version": 1,
        "project_root": str(cfg.project_root),
        "shared_root": str(cfg.shared_root),
        "project_id": project_id(cfg.shared_root),
        "scheduling_model": "ranked_queue_v1",
        "healthy": healthy,
        "ready_index": ready_status,
        "ready_v3": ready_status,
        "rank_authority": rank_authority_status,
        "buckets": buckets_sample,
        "buckets_truncated": total_buckets > cursor_limit,
        "total_buckets": total_buckets,
        "primary_ready_index": {"state": "retired", "completed_build_id": None, "updated_at": None},
        "observation_index": obs_status,
        "route_cursors": [],
        "cursors_truncated": False,
        "total_cursor_files": 0,
    }


def _select_binding_target(
    selector: str | None,
    explicit_project: str | None,
    entries: list[Any],
    bindings: tuple[Any, ...],
    *,
    invocation_cwd: Path,
) -> tuple[str | None, Path]:
    if selector is not None and explicit_project is not None:
        raise ValueError("pass either positional SELECTOR or --project PATH, not both.")
    candidate = selector if selector is not None else explicit_project
    if candidate is not None:
        locators = {(item.project_id, item.shared_root): item for item in (*entries, *bindings)}
        matches = find_inventory_entries(
            locators.values(), candidate, cwd=invocation_cwd, path_only=explicit_project is not None
        )
        if len(matches) > 1:
            raise ValueError(inventory_selection_error(candidate, matches, locators.values()))
        if matches:
            return matches[0].project_id, matches[0].shared_root
        shared_root = canonical_shared_root(Path(candidate).expanduser(), cwd=invocation_cwd)
        return (project_id(shared_root) if shared_root.is_dir() else None), shared_root
    selection = context_commands.resolve_project(None, invocation_cwd=invocation_cwd)
    return project_id(selection.shared_root), selection.shared_root


def inspect_project_binding(
    runtime: MachineRuntime,
    selector: str | None = None,
    *,
    explicit_project: str | None = None,
    invocation_cwd: Path | None = None,
) -> dict[str, Any]:
    """Compare local registry, local inventory mirror, and shared registration."""
    cwd = Path.cwd().expanduser().resolve() if invocation_cwd is None else Path(invocation_cwd).expanduser().resolve()
    runtime.require_initialized()
    default_machine_name = load_agent_config(runtime).name
    runtime_id = runtime.observe_instance_id()

    registry_error: str | None = None
    bindings: tuple[Any, ...] = ()
    try:
        _reg_rev, bindings = runtime.load_registry_snapshot()
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        registry_error = str(exc)

    inventory_error: str | None = None
    entries: list[Any] = []
    try:
        _inv_rev, entries = load_inventory(runtime)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        inventory_error = str(exc)

    target_project_id, shared_root = _select_binding_target(
        selector,
        explicit_project,
        entries,
        bindings,
        invocation_cwd=cwd,
    )
    if target_project_id is None and shared_root.is_dir():
        try:
            target_project_id = project_id(shared_root)
        except (OSError, TypeError, ValueError):
            target_project_id = None

    matching_bindings = [
        item
        for item in bindings
        if (target_project_id is not None and item.project_id == target_project_id) or item.shared_root == shared_root
    ]
    matching_entries = [
        item
        for item in entries
        if (target_project_id is not None and item.project_id == target_project_id) or item.shared_root == shared_root
    ]
    binding = matching_bindings[0] if len(matching_bindings) == 1 else None
    entry = matching_entries[0] if len(matching_entries) == 1 else None
    if target_project_id is None:
        if binding is not None:
            target_project_id = binding.project_id
        elif entry is not None:
            target_project_id = entry.project_id

    machine_name = binding.machine_name if binding is not None else default_machine_name

    local_registry: dict[str, Any] = {
        "present": binding is not None,
        "conflict": len(matching_bindings) > 1 or bool(registry_error),
        "error": registry_error
        or ("multiple conflicting registry entries matched" if len(matching_bindings) > 1 else None),
        "machine_name": binding.machine_name if binding is not None else None,
        "enabled": binding.enabled if binding is not None else None,
        "registration_generation": binding.registration_generation if binding is not None else None,
        "runtime_instance_id": binding.runtime_instance_id if binding is not None else None,
        "runtime_root": binding.runtime_root if binding is not None else None,
    }
    local_inventory: dict[str, Any] = {
        "present": entry is not None,
        "conflict": len(matching_entries) > 1 or bool(inventory_error),
        "error": inventory_error
        or ("multiple conflicting inventory entries matched" if len(matching_entries) > 1 else None),
        "enabled": entry.enabled if entry is not None else None,
    }

    reg_path = machine_registration_path(shared_root, machine_name)
    shared_registration: dict[str, Any] = {
        "accessible": shared_root.is_dir(),
        "present": False,
        "machine_name": machine_name,
        "registration_generation": None,
        "runtime_instance_id": None,
        "runtime_root": None,
        "write_eligibility": None,
        "error": None,
    }
    if not shared_root.is_dir():
        shared_registration["error"] = f"shared root is inaccessible: {shared_root}"
    elif reg_path.exists():
        try:
            metadata = reg_path.lstat()
            if not stat.S_ISREG(metadata.st_mode):
                raise ValueError("shared registration record must be a regular file.")
            if metadata.st_size > MAX_REGISTRATION_RECORD_BYTES:
                raise ValueError("shared registration record exceeds size limit.")
            raw = read_json(reg_path)
            registration = raw.get("registration") if isinstance(raw, dict) else None
            if not isinstance(registration, dict):
                raise ValueError("shared registration record is malformed.")
            shared_registration["present"] = True
            shared_registration["registration_generation"] = registration.get("generation")
            shared_registration["runtime_instance_id"] = registration.get("runtime_instance_id")
            shared_registration["runtime_root"] = registration.get("runtime_root")
            reg_cfg = RootConfig.from_canonical_paths(shared_root, shared_root.parent, machine_name, runtime.root)
            if target_project_id is not None:
                validate_registration(registration, target_project_id, reg_cfg)
            shared_registration["write_eligibility"] = registration_state(registration)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            shared_registration["error"] = str(exc)

    reasons: list[str] = []
    if local_registry["conflict"] or local_inventory["conflict"]:
        status = "conflict"
        if local_registry["error"]:
            reasons.append(local_registry["error"])
        if local_inventory["error"]:
            reasons.append(local_inventory["error"])
    elif binding is not None and binding.machine_name != default_machine_name:
        status = NAME_MISMATCH
        reasons.append("binding_machine_name_mismatch")
    elif not shared_registration["accessible"]:
        status = "inaccessible"
        reasons.append("shared_root_inaccessible")
    elif shared_registration["error"]:
        status = "conflict"
        reasons.append("shared_registration_invalid")
    elif binding is None and entry is None:
        if shared_registration["present"]:
            status = "registration_only"
            reasons.extend(("missing_local_binding", "missing_inventory_entry"))
        else:
            status = "unregistered"
            reasons.append("not_enrolled")
    elif binding is None and entry is not None:
        status = "inventory_only"
        reasons.append("missing_local_binding")
    elif binding is not None and entry is None:
        status = "registry_only"
        reasons.append("missing_inventory_entry")
        if not shared_registration["present"]:
            reasons.append("missing_shared_registration")
    elif binding is not None and not shared_registration["present"]:
        status = "registry_only"
        reasons.append("missing_shared_registration")
    elif binding is not None and (binding.registration_generation != shared_registration["registration_generation"]):
        status = "generation_mismatch"
        reasons.append("registration_generation_mismatch")
    elif binding is not None and (
        binding.runtime_instance_id != runtime_id
        or shared_registration["runtime_instance_id"] != runtime_id
        or binding.runtime_root not in {None, str(runtime.root)}
        or shared_registration["runtime_root"] != str(runtime.root)
    ):
        status = "runtime_mismatch"
        reasons.append("runtime_identity_mismatch")
    elif binding is not None and (not binding.enabled or (entry is not None and not entry.enabled)):
        status = "disabled"
        reasons.append("binding_disabled")
    elif shared_registration["write_eligibility"] == "expired":
        status = "expired"
        reasons.append("shared_registration_expired")
    else:
        status = "converged"
        if shared_registration["write_eligibility"] != "eligible":
            status = "disabled"
            reasons.append(f"shared_registration_{shared_registration['write_eligibility']}")

    write_eligible = bool(status == "converged" and shared_registration["write_eligibility"] == "eligible")
    result: dict[str, Any] = {
        "schema_version": 1,
        "machine_runtime_root": str(runtime.root),
        "machine_name": default_machine_name,
        "runtime_id": runtime_id,
        "project_id": target_project_id,
        "project_root": str(shared_root.parent),
        "shared_root": str(shared_root),
        "local_registry": local_registry,
        "local_inventory": local_inventory,
        "shared_registration": shared_registration,
        "convergence": {
            "status": status,
            "write_eligible": write_eligible,
            "reasons": reasons,
        },
    }
    if status == NAME_MISMATCH:
        result["name_mismatch"] = name_mismatch_details(
            runtime.root, shared_root, binding.machine_name, default_machine_name
        )
    return result


__all__ = [
    "inspect_agent_reservations",
    "inspect_project_binding",
    "inspect_ready_index",
    "list_task_attempts",
    "parse_duration_seconds",
    "read_task_log_range",
    "resolve_context",
    "show_task_attempt",
]
