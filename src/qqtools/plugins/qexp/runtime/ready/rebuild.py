"""Build, audit, and repair orchestration for the ready projection."""

from __future__ import annotations

import os
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..dependencies import DependencyGate
from ..directory_capture import read_directory_entry
from ..locks import exclusive, schema_lock, schema_writer_lock
from ..paths import ready_state_path, shared_paths, task_path
from ..records import TaskRecord, utc_now, validate_identifier
from ..store import atomic_replace, check_mutation_fence, iter_json, read_json
from . import primary_candidates, routes, state
from .diagnostics import (
    ReadyDiagnostic,
    build_diagnostic,
    diagnostic,
    doctor_diagnostic,
    serialize_reason,
    writer_diagnostic,
)
from .index import (
    begin_primary_ready_index_rebuild,
    classify_ready_marker,
    commit_ready_publication,
    delete_ready_marker,
    prepare_ready_transition,
    retire_previous_ready_generation,
    task_should_have_ready_marker,
)

READY_BUILD_PAGE_SIZE = 64


def _build_root(cfg: object, build_id: str) -> Path:
    validate_identifier(build_id, "ready build id")
    return shared_paths(cfg.shared_root)["ready_builds"] / build_id


def _build_page_path(cfg: object, build_id: str, page: int) -> Path:
    return _build_root(cfg, build_id) / "watermark" / f"{page:016d}.json"


def _write_build_page(
    cfg: object,
    build_id: str,
    page: int,
    task_ids: list[str],
) -> None:
    atomic_replace(
        _build_page_path(cfg, build_id, page),
        {
            "ready_build_page": {
                "schema_version": state.READY_PROTOCOL_VERSION,
                "build_id": build_id,
                "page": page,
                "task_ids": list(task_ids),
            }
        },
    )


def _capture_build_watermark(cfg: object, record: dict[str, Any], *, max_entries: int | None) -> None:
    """Capture one bounded Task-directory page into durable build inventory."""
    build = record["build"]
    build_id = build["build_id"]
    tasks = shared_paths(cfg.shared_root)["tasks"]
    directory = tasks.stat()
    watermark = build.get("watermark")
    if not isinstance(watermark, dict):
        raise ValueError("ready build watermark is invalid.")
    capture = watermark.get("capture")
    if capture is None:
        capture = {
            "device": directory.st_dev,
            "inode": directory.st_ino,
            "offset": 0,
            "page": watermark.get("page_count", 0),
            "pending_task_ids": [],
            "task_count": watermark.get("task_count", 0),
        }
    if (
        not isinstance(capture, dict)
        or capture.get("device") != directory.st_dev
        or capture.get("inode") != directory.st_ino
        or type(capture.get("offset")) is not int
        or capture["offset"] < 0
        or type(capture.get("page")) is not int
        or capture["page"] < 0
        or not isinstance(capture.get("pending_task_ids"), list)
        or len(capture["pending_task_ids"]) >= READY_BUILD_PAGE_SIZE
        or not all(isinstance(task_id, str) for task_id in capture["pending_task_ids"])
        or type(capture.get("task_count")) is not int
        or capture["task_count"] < 0
    ):
        raise ValueError("ready build watermark capture cursor is invalid.")

    task_ids = list(capture["pending_task_ids"])
    page = capture["page"]
    task_count = capture["task_count"]
    offset = capture["offset"]
    scanned = 0
    complete = False
    while max_entries is None or scanned < max_entries:
        name, offset = read_directory_entry(tasks, offset)
        if name is None:
            complete = True
            break
        scanned += 1
        if not name.endswith(".json") or not (tasks / name).is_file():
            continue
        task_ids.append(name[:-5])
        task_count += 1
        if len(task_ids) == READY_BUILD_PAGE_SIZE:
            _write_build_page(cfg, build_id, page, task_ids)
            page += 1
            task_ids = []
    if complete and task_ids:
        _write_build_page(cfg, build_id, page, task_ids)
        page += 1

    build["watermark"] = {
        "page_count": page,
        "task_count": task_count,
        "captured_at": utc_now() if complete else None,
        "is_complete": complete,
        "capture": None
        if complete
        else {
            "device": directory.st_dev,
            "inode": directory.st_ino,
            "offset": offset,
            "page": page,
            "pending_task_ids": task_ids,
            "task_count": task_count,
        },
    }
    if complete:
        build["phase"] = "backfill"


def _reset_ready_projection_for_repair(cfg: object, build_id: str) -> None:
    """Move the damaged advisory projection aside before a truth-based rebuild."""
    paths = shared_paths(cfg.shared_root)
    archive = _build_root(cfg, build_id) / "replaced-projection"
    if not archive.exists():
        check_mutation_fence(archive)
        archive.mkdir(parents=True, exist_ok=True)
    targets = {
        "home": paths["ready_home"],
        "shared": paths["ready_shared"],
        "catalogs": paths["ready_catalogs"],
        "reservations": paths["ready_reservations"],
        "cursors": paths["ready_cursors"],
        "allocators": paths["ready"] / "allocators",
    }
    for name, target in targets.items():
        archived = archive / name
        if archived.exists():
            if not target.exists():
                check_mutation_fence(target)
                target.mkdir(parents=True, exist_ok=True)
            continue
        if target.exists():
            check_mutation_fence(target)
            os.replace(target, archived)
        if not target.exists():
            check_mutation_fence(target)
            target.mkdir(parents=True, exist_ok=True)


def begin_ready_index_build(
    cfg: object,
    *,
    is_repair: bool = False,
    max_tasks: int = READY_BUILD_PAGE_SIZE,
    bounded_initialization: bool = False,
) -> dict[str, Any]:
    """Start or resume the single durable ready-index build."""
    from ..project_format import validate_project_format

    validate_project_format(cfg)
    if type(max_tasks) is not int or not 1 <= max_tasks <= READY_BUILD_PAGE_SIZE:
        raise ValueError(f"max_tasks must be between 1 and {READY_BUILD_PAGE_SIZE}.")
    if ready_state_path(cfg.shared_root).exists():
        _, record = state.read_state_record(cfg)
        writer = record.get("writer_capability")
        if writer is not None and writer not in state.SUPPORTED_READY_WRITERS:
            raise RuntimeError("ready repair cannot replace an unknown writer capability.")
    state.ensure_ready_layout(cfg)
    current_state = state.read_ready_index_state(cfg)
    if current_state == "active" or (current_state == "degraded" and not is_repair):
        return state.read_ready_index_status(cfg)
    from ..maintenance_outbox import activate_work, prepare_target_work

    if current_state == "building":
        existing = state.read_ready_index_status(cfg)
        build = existing.get("build") if isinstance(existing.get("build"), dict) else {}
        if build.get("phase") == "reset-projection":
            with schema_lock(cfg.shared_root):
                with exclusive(state.state_lock_path(cfg)):
                    path = ready_state_path(cfg.shared_root)
                    value, record = state.read_state_record(cfg)
                    build = record.get("build") if isinstance(record.get("build"), dict) else {}
                    if record.get("state") == "building" and build.get("phase") == "reset-projection":
                        _reset_ready_projection_for_repair(cfg, build["build_id"])
                        build["phase"] = "inventory"
                        state.commit_state_under_lock(path, value, record)
            existing = state.read_ready_index_status(cfg)
            build = existing.get("build") if isinstance(existing.get("build"), dict) else {}
        descriptor = prepare_target_work(
            cfg,
            kind="ready_index",
            target_id="project",
            phase="build",
            cursor={"mode": "build", "build_id": build.get("build_id")},
        )
        if descriptor["state"] == "prepared":
            activate_work(cfg, descriptor)
    initialized = False
    descriptor = None
    if current_state in {"absent", "degraded"}:
        with schema_lock(cfg.shared_root):
            with exclusive(state.state_lock_path(cfg)):
                path = ready_state_path(cfg.shared_root)
                value, record = state.read_state_record(cfg)
                current_state = record["state"]
                if current_state == "active" or (current_state == "degraded" and not is_repair):
                    return record
                if current_state in {"absent", "degraded"}:
                    recorded = record.get("writer_capability")
                    if recorded is not None and recorded != state.READY_WRITER_CAPABILITY:
                        raise RuntimeError("ready repair cannot replace an unknown writer capability.")
                    build_id = uuid.uuid4().hex
                    descriptor = prepare_target_work(
                        cfg,
                        kind="ready_index",
                        target_id="project",
                        phase="build",
                        cursor={"mode": "build", "build_id": build_id},
                    )

                    reset_projection = current_state == "degraded" and is_repair
                    record["state"] = "building"
                    record["writer_capability"] = state.CURRENT_READY_WRITER_CAPABILITY
                    record["build"] = {
                        "build_id": build_id,
                        "phase": "reset-projection" if reset_projection else "inventory",
                        "is_repair": is_repair,
                        "watermark": {
                            "page_count": 0,
                            "task_count": 0,
                            "captured_at": None,
                            "is_complete": False,
                        },
                        "cursor": {"page": 0, "offset": 0},
                        "audit_cursor": {"page": 0, "offset": 0},
                        "processed": 0,
                        "repaired": 0,
                        "stale_removed": 0,
                        "started_at": utc_now(),
                        "completed_at": None,
                    }
                    state.commit_state_under_lock(path, value, record)
                    if reset_projection:
                        _reset_ready_projection_for_repair(cfg, build_id)
                        record["build"]["phase"] = "inventory"
                        state.commit_state_under_lock(path, value, record)
                    if descriptor["state"] == "prepared":
                        activate_work(cfg, descriptor)
                    initialized = True
    if initialized and bounded_initialization:
        return state.read_ready_index_status(cfg)
    # Once inventory capture is complete, advancing the build must acquire the
    # schema-writer fence directly.  Re-entering the broader schema lock here
    # would restore the state/schema lock-order inversion this rebuild path is
    # designed to avoid.
    _, existing_record = state.read_state_record(cfg)
    existing_build = existing_record.get("build")
    if existing_record.get("state") == "active" or (existing_record.get("state") == "degraded" and not is_repair):
        return existing_record
    if isinstance(existing_build, dict) and existing_build.get("watermark", {}).get("is_complete"):
        return existing_record
    with schema_lock(cfg.shared_root):
        with exclusive(state.state_lock_path(cfg)):
            path = ready_state_path(cfg.shared_root)
            value, record = state.read_state_record(cfg)
            current_state = record["state"]
            if current_state == "active":
                return record
            if current_state == "degraded" and not is_repair:
                return record
            build = record.get("build")
            if not isinstance(build, dict):
                raise RuntimeError("ready index build state is missing.")
            if not build.get("watermark", {}).get("is_complete"):
                _capture_build_watermark(
                    cfg,
                    record,
                    max_entries=max_tasks if bounded_initialization else None,
                )
                state.commit_state_under_lock(path, value, record)
            return record


def _rebuild_candidate_sort_key(task: TaskRecord) -> tuple[str, str]:
    queued_at = task.placement_runtime.get("queued_home_at")
    created_at = task.meta.get("created_at")
    timestamp = (
        queued_at
        if isinstance(queued_at, str) and queued_at
        else created_at
        if isinstance(created_at, str) and created_at
        else ""
    )
    return (timestamp, task.task_id)


def rebuild_primary_ready_index(cfg: object) -> None:
    """Rebuild primary candidates from authoritative queued Task records."""
    state.ensure_ready_layout(cfg)
    with primary_candidates.projection_lock(cfg):
        build_id = uuid.uuid4().hex
        atomic_replace(
            primary_candidates.projection_state_path(cfg),
            {
                "primary_ready_index": {
                    "schema_version": primary_candidates.PRIMARY_READY_PROTOCOL_VERSION,
                    "state": "rebuilding",
                    "build_id": build_id,
                    "cleared": False,
                    "updated_at": utc_now(),
                }
            },
        )
        primary_candidates.park_projection_under_lock(cfg, build_id)
        atomic_replace(
            primary_candidates.projection_state_path(cfg),
            {
                "primary_ready_index": {
                    "schema_version": primary_candidates.PRIMARY_READY_PROTOCOL_VERSION,
                    "state": "rebuilding",
                    "build_id": build_id,
                    "cleared": True,
                    "updated_at": utc_now(),
                }
            },
        )
        candidates: list[TaskRecord] = []
        for path in iter_json(shared_paths(cfg.shared_root)["tasks"]):
            task = TaskRecord.from_dict(read_json(path))
            if task_should_have_ready_marker(task):
                candidates.append(task)
        candidates.sort(key=_rebuild_candidate_sort_key)
        for task in candidates:
            reference = routes.reference_for_generation(cfg, task.task_id, task.ready_generation)
            if reference is not None:
                primary_candidates.sync_task_candidate_under_lock(cfg, task, reference, should_require_active=False)
        atomic_replace(
            primary_candidates.projection_state_path(cfg),
            {
                "primary_ready_index": {
                    "schema_version": primary_candidates.PRIMARY_READY_PROTOCOL_VERSION,
                    "state": "active",
                    "completed_build_id": build_id,
                    "updated_at": utc_now(),
                }
            },
        )


def _repair_task_ready_projection(cfg: object, task_id: str) -> tuple[int, int]:
    """Repair one Task projection under its authority lock."""
    from ..locks import task_writer_lock
    from ..tasks import load_task, save_task

    repaired = 0
    stale_removed = 0
    try:
        initial = load_task(cfg, task_id)
    except FileNotFoundError:
        return repaired, stale_removed
    # This is a schema-fenced doctor repair.  It must be able to restore Task
    # ready truth while the derived Group projection is degraded; ordinary
    # callers continue to require the narrow writer protocol.
    with task_writer_lock(cfg, task_id, initial.group_name, require_narrow=False):
        try:
            task = load_task(cfg, task_id)
        except FileNotFoundError:
            return repaired, stale_removed
        reference = routes.reference_for_generation(cfg, task.task_id, task.ready_generation)
        classification = (
            classify_ready_marker(cfg, reference).classification
            if reference is not None and routes.is_reference_indexed(cfg, reference)
            else None
        )
        if task_should_have_ready_marker(task):
            if classification in {"claimable", "temporarily_unavailable"}:
                return repaired, stale_removed
            old_generation, _new_generation = prepare_ready_transition(cfg, task, "ready_index_rebuild")
            task.meta["revision"] += 1
            task.meta["updated_at"] = utc_now()
            save_task(cfg, task)
            commit_ready_publication(cfg, task)
            retire_previous_ready_generation(cfg, old_generation, task)
            return 1, int(old_generation > 0)
        if reference is not None and delete_ready_marker(cfg, task.task_id, task.ready_generation):
            stale_removed += 1
        return repaired, stale_removed


def _load_build_page(cfg: object, build_id: str, page: int) -> list[str]:
    record = read_json(_build_page_path(cfg, build_id, page))["ready_build_page"]
    task_ids = record.get("task_ids")
    if (
        record.get("schema_version") != state.READY_PROTOCOL_VERSION
        or record.get("build_id") != build_id
        or record.get("page") != page
        or not isinstance(task_ids, list)
        or len(task_ids) > READY_BUILD_PAGE_SIZE
        or not all(isinstance(task_id, str) for task_id in task_ids)
    ):
        raise ValueError("ready build watermark page is invalid.")
    return task_ids


def _advance_build_cursor(
    cursor: dict[str, Any],
    *,
    item_count: int,
    page_count: int,
) -> bool:
    cursor["offset"] += 1
    if cursor["offset"] < item_count:
        return False
    cursor["page"] += 1
    cursor["offset"] = 0
    return cursor["page"] >= page_count


def _active_incompatible_writers(cfg: object) -> list[str]:
    """Return active agents whose advertised writer cannot maintain the current index."""
    incompatible: list[str] = []
    machines = shared_paths(cfg.shared_root)["machines"]
    try:
        entries = os.scandir(machines)
    except FileNotFoundError:
        return incompatible
    now = datetime.now(timezone.utc)
    with entries:
        for entry in entries:
            if not entry.is_dir():
                continue
            path = Path(entry.path) / "state" / "agent.json"
            try:
                agent = read_json(path)["agent"]
                heartbeat = datetime.fromisoformat(agent["heartbeat_at"].replace("Z", "+00:00"))
                interval = float(agent["heartbeat_interval_seconds"])
            except (FileNotFoundError, KeyError, TypeError, ValueError):
                continue
            if agent.get("observed_state") not in {"active", "idle"}:
                continue
            if (now - heartbeat).total_seconds() > max(30.0, interval * 3.0):
                continue
            if agent.get("writer_capability") != state.READY_WRITER_CAPABILITY:
                incompatible.append(entry.name)
    return sorted(incompatible)


def _audit_task_ready_projection(
    cfg: object,
    task_id: str,
    *,
    scan_dependencies: Callable[[TaskRecord], DependencyGate] | None = None,
) -> ReadyDiagnostic | None:
    try:
        task = TaskRecord.from_dict(read_json(task_path(cfg.shared_root, task_id)))
    except FileNotFoundError:
        return None
    except (KeyError, OSError, TypeError, ValueError) as exc:
        return build_diagnostic(
            "build_invalid", stage="build_audit", object_name="task", task_id=task_id, exception=exc
        )
    reference = routes.reference_for_generation(cfg, task.task_id, task.ready_generation)
    if task_should_have_ready_marker(task):
        if reference is None:
            return diagnostic(
                "marker_missing",
                stage="build_audit",
                task_id=task_id,
                generation=task.ready_generation,
                indexed=False,
                task_projection=task.state.get("projection", "unobserved"),
                active_claim=bool(task.claim_control.get("active_claim")),
            )
        if not routes.is_reference_indexed(cfg, reference):
            return diagnostic(
                "marker_missing",
                stage="build_audit",
                task_id=task_id,
                generation=task.ready_generation,
                indexed=False,
                task_projection=task.state.get("projection", "unobserved"),
                active_claim=bool(task.claim_control.get("active_claim")),
            )
        result = classify_ready_marker(cfg, reference, scan_dependencies=scan_dependencies)
        if result.classification not in {"claimable", "temporarily_unavailable"}:
            if result.diagnostic is not None:
                return result.diagnostic
            return doctor_diagnostic(task_id, result.reason, generation=task.ready_generation)
    elif reference is not None:
        return diagnostic(
            "record_invalid",
            object="marker",
            stage="build_audit",
            issue_code="marker_stale",
            task_id=task_id,
            generation=task.ready_generation,
        )
    return None


def ready_task_projection_issue(
    cfg: object,
    task_id: str,
    *,
    scan_dependencies: Callable[[TaskRecord], DependencyGate] | None = None,
) -> str | None:
    """Return the ready projection defect for one authoritative Task, if any."""
    issue = _audit_task_ready_projection(cfg, task_id, scan_dependencies=scan_dependencies)
    if issue is None:
        return None
    issue_code = issue.as_dict().get("issue_code") or issue.reason_code
    if issue.reason_code == "build_invalid" and issue.as_dict().get("object") == "task":
        issue_code = "task_invalid"
    if issue_code not in {
        "marker_invalid",
        "marker_missing",
        "marker_unindexed",
        "marker_stale",
        "task_invalid",
    }:
        issue_code = "marker_invalid"
    generation = issue.as_dict().get("generation")
    return serialize_reason(cfg, "doctor_repair", doctor_diagnostic(task_id, issue_code, generation=generation))


def advance_ready_index_build(
    cfg: object,
    *,
    max_tasks: int = READY_BUILD_PAGE_SIZE,
    is_repair: bool = False,
    bounded_initialization: bool = False,
) -> dict[str, Any]:
    """Advance at most ``max_tasks`` durable rebuild or audit records."""
    if type(max_tasks) is not int or not 1 <= max_tasks <= READY_BUILD_PAGE_SIZE:
        raise ValueError(f"max_tasks must be between 1 and {READY_BUILD_PAGE_SIZE}.")
    initialized = begin_ready_index_build(
        cfg,
        is_repair=is_repair,
        max_tasks=max_tasks,
        bounded_initialization=bounded_initialization,
    )
    initialized_build = initialized.get("build")
    if (
        bounded_initialization
        and initialized.get("state") == "building"
        and (not isinstance(initialized_build, dict) or not initialized_build.get("watermark", {}).get("is_complete"))
    ):
        return initialized
    # A rebuild can repair Task truth.  Hold the schema fence before the ready
    # state lock so its nested Task writer follows Schema -> state -> Group -> Task.
    with schema_writer_lock(cfg):
        with exclusive(state.state_lock_path(cfg)):
            path = ready_state_path(cfg.shared_root)
            value, record = state.read_state_record(cfg)
            if record["state"] != "building":
                return record
            build = record.get("build")
            if not isinstance(build, dict):
                state.degrade_state_record(
                    record,
                    build_diagnostic("build_invalid", stage="build_state", object_name="build"),
                    cfg=cfg,
                )
                state.commit_state_under_lock(path, value, record)
                return record
            watermark = build.get("watermark", {})
            page_count = watermark.get("page_count")
            if type(page_count) is not int or page_count < 0 or not watermark.get("is_complete"):
                state.degrade_state_record(
                    record,
                    build_diagnostic("build_invalid", stage="build_watermark", object_name="watermark"),
                    cfg=cfg,
                )
                state.commit_state_under_lock(path, value, record)
                return record
            phase = build.get("phase")
            cursor_name = {
                "backfill": "cursor",
                "audit": "audit_cursor",
                "primary-rebuild": "primary_cursor",
            }.get(phase)
            if cursor_name is None:
                state.degrade_state_record(
                    record,
                    build_diagnostic("build_invalid", stage="build_phase", object_name="build"),
                    cfg=cfg,
                )
                state.commit_state_under_lock(path, value, record)
                return record
            cursor = build.get(cursor_name)
            if not isinstance(cursor, dict):
                state.degrade_state_record(
                    record,
                    build_diagnostic("build_invalid", stage="build_cursor", object_name="cursor"),
                    cfg=cfg,
                )
                state.commit_state_under_lock(path, value, record)
                return record
            processed_now = 0
            try:
                if phase == "primary-rebuild":
                    begin_primary_ready_index_rebuild(cfg, build["build_id"])
                while processed_now < max_tasks and cursor["page"] < page_count:
                    task_ids = _load_build_page(cfg, build["build_id"], cursor["page"])
                    if cursor["offset"] >= len(task_ids):
                        cursor["page"] += 1
                        cursor["offset"] = 0
                        continue
                    task_id = task_ids[cursor["offset"]]
                    if phase == "backfill":
                        repaired, stale_removed = _repair_task_ready_projection(cfg, task_id)
                        build["repaired"] += repaired
                        build["stale_removed"] += stale_removed
                        build["processed"] += 1
                    elif phase == "audit":
                        issue = _audit_task_ready_projection(cfg, task_id)
                        if issue is not None:
                            state.degrade_state_record(record, issue, cfg=cfg)
                            break
                    else:
                        try:
                            task = TaskRecord.from_dict(read_json(task_path(cfg.shared_root, task_id)))
                        except FileNotFoundError:
                            task = None
                        if task is not None and task_should_have_ready_marker(task):
                            reference = routes.reference_for_generation(
                                cfg,
                                task.task_id,
                                task.ready_generation,
                            )
                            if reference is None:
                                state.degrade_state_record(
                                    record,
                                    diagnostic(
                                        "marker_missing",
                                        stage="primary_rebuild",
                                        task_id=task.task_id,
                                        generation=task.ready_generation,
                                        indexed=False,
                                        task_projection=task.state.get("projection", "unobserved"),
                                        active_claim=bool(task.claim_control.get("active_claim")),
                                    ),
                                    cfg=cfg,
                                )
                                break
                            primary_candidates.rebuild_primary_ready_candidate(cfg, build["build_id"], task, reference)
                    processed_now += 1
                    _advance_build_cursor(cursor, item_count=len(task_ids), page_count=page_count)
                if record["state"] == "building" and cursor["page"] >= page_count:
                    if phase == "backfill":
                        build["phase"] = "audit"
                    elif phase == "audit":
                        build["phase"] = "primary-rebuild"
                        build["primary_cursor"] = {"page": 0, "offset": 0}
                    else:
                        primary_candidates.complete_primary_ready_index_rebuild(cfg, build["build_id"])
                        state.assert_ready_writer_compatible(cfg)
                        incompatible = _active_incompatible_writers(cfg)
                        if incompatible:
                            state.degrade_state_record(
                                record,
                                writer_diagnostic(incompatible, stage="completion_writer_gate"),
                                cfg=cfg,
                            )
                        else:
                            record["state"] = "active"
                            record["degraded_reasons"] = []
                            build["phase"] = "completed"
                            build["completed_at"] = utc_now()
            except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
                state.degrade_state_record(
                    record,
                    build_diagnostic(
                        "build_failed",
                        stage={
                            "backfill": "build_backfill",
                            "audit": "build_audit",
                            "primary-rebuild": "primary_rebuild",
                        }.get(phase, "build_state"),
                        exception=exc,
                    ),
                    cfg=cfg,
                )
            state.commit_state_under_lock(path, value, record)
            return record


def repair_ready_index(
    cfg: object,
    *,
    max_tasks: int = READY_BUILD_PAGE_SIZE,
    bounded_initialization: bool = False,
) -> dict[str, Any]:
    """Start degraded recovery and advance one bounded repair slice."""
    return advance_ready_index_build(
        cfg,
        max_tasks=max_tasks,
        is_repair=True,
        bounded_initialization=bounded_initialization,
    )
