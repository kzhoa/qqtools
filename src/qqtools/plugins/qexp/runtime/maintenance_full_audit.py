"""Durable bounded advancement for explicit whole-project maintenance."""

from __future__ import annotations

import random
import stat
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

from ..config_types import RootConfig
from ..runtime.dependency_projection import advance_rebuild, inspect_projection
from ..runtime.directory_capture import read_directory_entry
from ..runtime.group_control_step import GroupSettlementPending
from ..runtime.locks import dependency_lock, exclusive, schema_lock
from ..runtime.maintenance_outbox import prepare_work, read_work, retire_work, update_work
from ..runtime.observation.projection import inspect_observation
from ..runtime.operation_store import locate_operation_path
from ..runtime.paths import shared_paths
from ..runtime.records import new_id, utc_now, validate_identifier
from ..runtime.store import atomic_replace, read_json_limited, require_json_size
from ..runtime.submission_control import inspect_submission_control
from ..runtime.work_budget import InvocationLedger, OperationReservation
from . import maintenance_steps
from .project_format import project_id

PHASES = (
    "submission",
    "cleanup",
    "group_cancel",
    "rank_authority",
    "ready_v3",
    "task_observation",
    "submission_control",
    "final_verification",
)

V2_DESCRIPTOR_SCHEMA_VERSION = 2
V2_PHASES = (
    "submission",
    "cleanup",
    "group_cancel",
    "orphan_recovery",
    "rank_authority",
    "ready_v3",
    "task_observation",
    "submission_control",
    "final_verification",
)

DESCRIPTOR_SCHEMA_VERSION = 3
_SUPPORTED_SCHEMA_VERSIONS = frozenset({V2_DESCRIPTOR_SCHEMA_VERSION, DESCRIPTOR_SCHEMA_VERSION})
DESCRIPTOR_MAX_BYTES = 64 * 1024
_MAX_SOURCE_RECORD_BYTES = maintenance_steps.SOURCE_RECORD_MAX_BYTES
_MAX_CURSOR_BYTES = 8 * 1024
_OPERATION_LIMIT = 256
_DEADLINE_MS = 50
_SETUP_OPERATIONS = 20
_EXIT_RESERVATION_OPERATIONS = 16
CONTEXT_RESOLUTION_OPERATIONS = 24

# Worst-case operation reservations include bounded source I/O, helper locks,
# helper commits, and the descriptor checkpoint. Keep every one-step cost below
# the invocation hard limit so every phase remains reachable on a fresh slice.
PHASE_OPERATION_RESERVATIONS = {
    "descriptor_initialization": 24,
    "submission": 24,
    "cleanup": 176,
    "group_cancel": 112,
    "rank_authority": 112,
    "ready_v3": 176,
    "task_observation": 112,
    "submission_control": 112,
    "final_verification": 176,
}
FULL_AUDIT_OPERATION_RESERVATION = (
    _SETUP_OPERATIONS + _EXIT_RESERVATION_OPERATIONS + max(PHASE_OPERATION_RESERVATIONS.values())
)


_IDENTITY_FIELDS = frozenset({"project_id", "kind", "target_id", "work_generation"})
_RECORD_FIELDS = frozenset(
    {
        "schema_version",
        "identity",
        "capture_id",
        "source_capture",
        "source_revision",
        "build_identity",
        "state",
        "phase",
        "cursor",
        "progress_revision",
        "completed_phases",
        "phase_evidence",
        "prior_degraded_reasons",
        "last_progress_at",
        "meaningful_progress_at",
        "created_at",
        "due_at",
        "retry_count",
        "failure",
    }
)
_POINTER_FIELDS = frozenset({"schema_version", "identity", "descriptor_file", "progress_revision"})


@dataclass(frozen=True)
class FullAuditStepResult:
    cursor: dict[str, Any]
    completed: bool
    repaired: tuple[str, ...]
    blocked: tuple[str, ...]
    failure: dict[str, str] | None
    detail: dict[str, Any] | None
    meaningful_progress: bool | None


@contextmanager
def _repair_lock(cfg: RootConfig) -> Iterator[bool]:
    path = shared_paths(cfg.shared_root)["locks"] / "maintenance-v1.lock"
    with exclusive(path, blocking=False) as acquired:
        yield acquired


def _maintenance_root(cfg: RootConfig) -> Path:
    return shared_paths(cfg.shared_root)["submissions"].parent / "maintenance-v1"


def _current_path(cfg: RootConfig) -> Path:
    return _maintenance_root(cfg) / "full-audit.current.json"


def _descriptor_path(cfg: RootConfig, generation: str) -> Path:
    validate_identifier(generation, "work_generation")
    return _maintenance_root(cfg) / f"{generation}.json"


def _expected_identity(cfg: RootConfig, generation: str) -> dict[str, str]:
    return {
        "project_id": project_id(cfg.shared_root),
        "kind": "full_audit",
        "target_id": "project",
        "work_generation": generation,
    }


def _validate_identity(value: object, *, cfg: RootConfig) -> dict[str, str]:
    if type(value) is not dict or set(value) != _IDENTITY_FIELDS:
        raise ValueError("maintenance identity is invalid.")
    project = value.get("project_id")
    kind = value.get("kind")
    target = value.get("target_id")
    generation = value.get("work_generation")
    if (
        type(project) is not str
        or project != project_id(cfg.shared_root)
        or kind != "full_audit"
        or target != "project"
    ):
        raise ValueError("maintenance identity does not match this Project.")
    validate_identifier(generation, "work_generation")
    return {"project_id": project, "kind": kind, "target_id": target, "work_generation": generation}


def _read_bounded_record(path: Path, record_type: str) -> dict[str, Any]:
    metadata = path.lstat()
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_size > DESCRIPTOR_MAX_BYTES:
        raise ValueError(f"{record_type} is not a bounded regular file.")
    return read_json_limited(path, max_bytes=DESCRIPTOR_MAX_BYTES, record_type=record_type)


class _LegacyDescriptorNonTerminalError(ValueError):
    """Non-terminal schema-v2 full_audit descriptor cannot be resumed under schema v3."""


def _read_pointer(cfg: RootConfig) -> dict[str, Any] | None:
    path = _current_path(cfg)
    try:
        pointer = _read_bounded_record(path, "maintenance_current")
    except FileNotFoundError:
        return None
    schema_version = pointer.get("schema_version")
    if (
        set(pointer) != _POINTER_FIELDS
        or type(schema_version) is not int
        or schema_version not in _SUPPORTED_SCHEMA_VERSIONS
    ):
        raise ValueError("maintenance current pointer is malformed.")
    identity = _validate_identity(pointer.get("identity"), cfg=cfg)
    if pointer.get("descriptor_file") != f"{identity['work_generation']}.json":
        raise ValueError("maintenance current pointer target is invalid.")
    revision = pointer.get("progress_revision")
    if type(revision) is not int or revision < 0:
        raise ValueError("maintenance current pointer revision is invalid.")
    return {**pointer, "identity": identity}


def _validate_record(value: dict[str, Any], *, cfg: RootConfig, identity: dict[str, str]) -> dict[str, Any]:
    schema_version = value.get("schema_version")
    if (
        set(value) != _RECORD_FIELDS
        or type(schema_version) is not int
        or schema_version not in _SUPPORTED_SCHEMA_VERSIONS
    ):
        raise ValueError("maintenance descriptor schema is invalid.")
    phases = V2_PHASES if schema_version == V2_DESCRIPTOR_SCHEMA_VERSION else PHASES
    record_identity = _validate_identity(value.get("identity"), cfg=cfg)
    if record_identity != identity or value.get("capture_id") != identity["work_generation"]:
        raise ValueError("maintenance descriptor identity does not match its current target.")
    state = value.get("state")
    if state not in {"pending", "running", "waiting", "completed", "intervention"}:
        raise ValueError("maintenance descriptor state is invalid.")
    phase = value.get("phase")
    if phase not in phases:
        raise ValueError("maintenance descriptor phase is invalid.")
    cursor = value.get("cursor")
    if type(cursor) is not dict:
        raise ValueError("maintenance descriptor cursor is invalid.")
    require_json_size({"cursor": cursor}, max_bytes=_MAX_CURSOR_BYTES, record_type="maintenance_cursor")
    revision = value.get("progress_revision")
    if type(revision) is not int or revision < 0:
        raise ValueError("maintenance descriptor progress revision is invalid.")
    completed = value.get("completed_phases")
    if type(completed) is not list or not all(type(item) is str for item in completed):
        raise ValueError("maintenance descriptor completion evidence is invalid.")
    if completed != list(phases[: len(completed)]) or len(completed) > len(phases):
        raise ValueError("maintenance descriptor completion evidence is not a phase prefix.")
    if state == "completed" and completed != list(phases):
        raise ValueError("completed maintenance descriptor lacks full phase evidence.")
    if state != "completed" and len(completed) >= len(phases):
        raise ValueError("nonterminal maintenance descriptor has terminal phase evidence.")
    if schema_version == V2_DESCRIPTOR_SCHEMA_VERSION and state != "completed":
        raise _LegacyDescriptorNonTerminalError(
            "non-terminal schema v2 full_audit descriptor cannot be resumed under schema v3; "
            "settle it under v1.4.11 before upgrading to v1.4.12."
        )
    evidence = value.get("phase_evidence")
    if type(evidence) is not dict or set(evidence) != set(completed):
        raise ValueError("maintenance descriptor phase evidence is invalid.")
    prior_reasons = value.get("prior_degraded_reasons")
    if type(prior_reasons) is not list or not all(type(reason) is str for reason in prior_reasons):
        raise ValueError("maintenance descriptor prior degradation evidence is invalid.")
    source_capture = value.get("source_capture")
    if (
        type(source_capture) is not dict
        or set(source_capture) != {"identity", "epoch", "sequence"}
        or source_capture.get("identity") != identity["project_id"]
        or (source_capture.get("epoch") is not None and type(source_capture.get("epoch")) is not str)
        or (
            source_capture.get("sequence") is not None
            and (type(source_capture.get("sequence")) is not int or source_capture["sequence"] < 1)
        )
    ):
        raise ValueError("maintenance source capture identity is invalid.")
    source_revision = value.get("source_revision")
    if source_revision is not None and (
        type(source_revision) is not dict
        or set(source_revision) != {"epoch", "sequence"}
        or type(source_revision.get("epoch")) is not str
        or type(source_revision.get("sequence")) is not int
        or source_revision["sequence"] < 0
    ):
        raise ValueError("maintenance source revision is invalid.")
    if source_revision is None:
        if source_capture.get("epoch") is not None or source_capture.get("sequence") is not None:
            raise ValueError("maintenance capture and source revision disagree.")
    elif (
        source_capture.get("epoch") != source_revision["epoch"]
        or source_capture.get("sequence") != source_revision["sequence"]
    ):
        raise ValueError("maintenance capture and source revision disagree.")
    build_identity = value.get("build_identity")
    if build_identity is not None and (
        type(build_identity) is not dict
        or any(type(key) is not str or type(item) is not str for key, item in build_identity.items())
    ):
        raise ValueError("maintenance build identity is invalid.")
    for timestamp in (
        value.get("last_progress_at"),
        value.get("meaningful_progress_at"),
        value.get("created_at"),
        value.get("due_at"),
    ):
        if type(timestamp) is not str or not timestamp:
            raise ValueError("maintenance descriptor timestamp is invalid.")
        try:
            parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("maintenance descriptor timestamp is invalid.") from exc
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError("maintenance descriptor timestamp must include a timezone.")
    retry_count = value.get("retry_count")
    if type(retry_count) is not int or retry_count < 0:
        raise ValueError("maintenance retry count is invalid.")
    failure = value.get("failure")
    if failure is not None and (
        type(failure) is not dict
        or set(failure) != {"code", "phase", "type"}
        or any(type(failure.get(key)) is not str or not failure[key] for key in ("code", "phase", "type"))
    ):
        raise ValueError("maintenance descriptor failure is invalid.")
    if state == "intervention" and failure is None:
        raise ValueError("intervention descriptor is missing its failure code.")
    return value


def _load_descriptor(cfg: RootConfig, pointer: dict[str, Any]) -> dict[str, Any]:
    identity = pointer["identity"]
    value = _read_bounded_record(_descriptor_path(cfg, identity["work_generation"]), "maintenance_descriptor")
    record = _validate_record(value, cfg=cfg, identity=identity)
    revision = record["progress_revision"]
    if revision not in (pointer["progress_revision"], pointer["progress_revision"] + 1):
        raise ValueError("maintenance current pointer revision does not match its descriptor.")
    if pointer["progress_revision"] != revision or pointer["schema_version"] != record["schema_version"]:
        _publish_pointer(cfg, record)
        pointer.update(schema_version=record["schema_version"], progress_revision=revision)
    return record


def _write_record(path: Path, record: dict[str, Any]) -> None:
    require_json_size(record, max_bytes=DESCRIPTOR_MAX_BYTES, record_type="maintenance_descriptor")
    atomic_replace(path, record)


def _publish_pointer(cfg: RootConfig, record: dict[str, Any]) -> None:
    identity = record["identity"]
    pointer = {
        "schema_version": record["schema_version"],
        "identity": identity,
        "descriptor_file": f"{identity['work_generation']}.json",
        "progress_revision": record["progress_revision"],
    }
    require_json_size(pointer, max_bytes=DESCRIPTOR_MAX_BYTES, record_type="maintenance_current")
    atomic_replace(_current_path(cfg), pointer)


def _read_source_revision(cfg: RootConfig) -> dict[str, Any]:
    from .project_activation import read_project_activation

    checkpoint = read_project_activation(cfg.shared_root)
    if checkpoint is None:
        return {"epoch": None, "sequence": None}
    activation = checkpoint["project_activation"]
    return {"epoch": activation["epoch"], "sequence": activation["sequence"]}


def _source_changed(cfg: RootConfig, record: dict[str, Any]) -> bool:
    """Whether activation publication proves source changes after this capture."""
    from ..runtime.project_activation import activation_pending_path

    try:
        activation_pending_path(cfg.shared_root).lstat()
    except FileNotFoundError:
        pass
    else:
        return True
    captured = record["source_revision"]
    current = _read_source_revision(cfg)
    if current["epoch"] is None:
        return captured is not None
    if captured is None:
        return True
    if current["epoch"] != captured["epoch"]:
        return True
    return current["sequence"] > captured["sequence"]


def _initialize_descriptor(
    cfg: RootConfig,
    record: dict[str, Any],
    ledger: InvocationLedger,
    reservation: OperationReservation | None = None,
) -> bool:
    reservation = reservation or ledger.reserve_operations(
        maximum_operations=PHASE_OPERATION_RESERVATIONS["descriptor_initialization"]
    )
    if reservation is None:
        return False
    semantic_before = ledger.semantic_items_consumed
    try:
        ledger.consume_semantic_item()
        identity = record["identity"]
        work = prepare_work(
            cfg,
            kind="full_audit",
            target_id="project",
            work_generation=identity["work_generation"],
            phase=record["phase"],
            cursor=record["cursor"],
        )
        activation_reason = f"mw:full_audit:project:{identity['work_generation']}:{work['progress_revision'] + 1}"
        from .project_activation import project_activation_transaction

        with project_activation_transaction(cfg, activation_reason) as activation_record:
            activation = activation_record["project_activation"]
            source_revision = {"epoch": activation["epoch"], "sequence": activation["sequence"]}
            record["source_capture"] = {
                "identity": record["identity"]["project_id"],
                **source_revision,
            }
            record["source_revision"] = source_revision
            update_work(
                cfg,
                kind="full_audit",
                target_id="project",
                work_generation=identity["work_generation"],
                state="pending",
                phase=record["phase"],
                cursor=record["cursor"],
                publish_activation=False,
            )
            _write_record(_descriptor_path(cfg, record["identity"]["work_generation"]), record)
            _publish_pointer(cfg, record)
        return True
    finally:
        if reservation._active:
            if ledger.semantic_items_consumed > semantic_before:
                reservation.commit(actual_operations=PHASE_OPERATION_RESERVATIONS["descriptor_initialization"])
            else:
                reservation.release()


def _persist_progress(cfg: RootConfig, record: dict[str, Any], *, meaningful_progress: bool) -> None:
    pointer = _read_pointer(cfg)
    if pointer is None or pointer["identity"] != record["identity"]:
        raise ValueError("maintenance target was superseded.")
    current = _load_descriptor(cfg, pointer)
    if current["progress_revision"] != record["progress_revision"]:
        raise ValueError("maintenance progress was superseded.")
    record["progress_revision"] += 1
    now = utc_now()
    record["last_progress_at"] = now
    if meaningful_progress:
        record["meaningful_progress_at"] = now
        if record["state"] not in {"waiting", "intervention"}:
            record["retry_count"] = 0
            record["due_at"] = now
            record["failure"] = None
    _write_record(_descriptor_path(cfg, record["identity"]["work_generation"]), record)
    _publish_pointer(cfg, record)
    work = read_work(
        cfg,
        kind="full_audit",
        target_id="project",
        work_generation=record["identity"]["work_generation"],
    )
    if work is None:
        work = prepare_work(
            cfg,
            kind="full_audit",
            target_id="project",
            work_generation=record["identity"]["work_generation"],
            phase=record["phase"],
            cursor=record["cursor"],
        )
    if record["state"] == "completed":
        retire_work(
            cfg,
            kind="full_audit",
            target_id="project",
            work_generation=record["identity"]["work_generation"],
            proof={
                "source": "full_audit_completion_fence",
                "capture_id": record["capture_id"],
                "source_revision": record["source_revision"],
            },
        )
    elif record["state"] == "intervention":
        retire_work(
            cfg,
            kind="full_audit",
            target_id="project",
            work_generation=record["identity"]["work_generation"],
            state="intervention",
            proof={"failure": record.get("failure")},
        )
    else:
        update_work(
            cfg,
            kind="full_audit",
            target_id="project",
            work_generation=record["identity"]["work_generation"],
            state="waiting" if record["state"] == "waiting" else "running",
            phase=record["phase"],
            cursor=record["cursor"],
            due_at=record["due_at"],
            retry_count=record["retry_count"],
            failure=record.get("failure"),
            meaningful_progress=meaningful_progress,
            publish_activation=False,
        )


def _retry_due(record: dict[str, Any], *, now: datetime | None = None) -> bool:
    due_at = datetime.fromisoformat(record["due_at"].replace("Z", "+00:00"))
    return due_at <= (now or datetime.now(timezone.utc))


def _schedule_retry(record: dict[str, Any], failure: dict[str, str]) -> None:
    retry_count = record["retry_count"] + 1
    base_delay = min(60.0, float(2 ** min(retry_count - 1, 6)))
    delay = random.SystemRandom().uniform(0.8 * base_delay, base_delay)
    record["retry_count"] = retry_count
    record["state"] = "waiting"
    record["failure"] = failure
    record["due_at"] = (datetime.now(timezone.utc) + timedelta(seconds=delay)).isoformat()


def _new_descriptor(cfg: RootConfig) -> dict[str, Any]:
    generation = new_id()
    identity = _expected_identity(cfg, generation)
    now = utc_now()
    source_revision = _read_source_revision(cfg)
    prior_degraded_reasons: list[str] = []
    try:
        from .ready_v3 import read_ready_v3_state

        rv3_state = read_ready_v3_state(cfg)
        if isinstance(rv3_state, dict) and isinstance(rv3_state.get("degraded_reason"), str):
            prior_degraded_reasons.append(rv3_state["degraded_reason"])
    except (AttributeError, FileNotFoundError, KeyError, OSError, RuntimeError, TypeError, ValueError):
        prior_degraded_reasons = []
    return {
        "schema_version": DESCRIPTOR_SCHEMA_VERSION,
        "identity": identity,
        "capture_id": generation,
        "source_capture": {
            "identity": identity["project_id"],
            "epoch": source_revision["epoch"],
            "sequence": source_revision["sequence"],
        },
        "source_revision": source_revision if source_revision["epoch"] is not None else None,
        "build_identity": None,
        "state": "pending",
        "phase": PHASES[0],
        "cursor": {"offset": 0},
        "progress_revision": 0,
        "completed_phases": [],
        "phase_evidence": {},
        "prior_degraded_reasons": prior_degraded_reasons,
        "last_progress_at": now,
        "meaningful_progress_at": now,
        "created_at": now,
        "due_at": now,
        "retry_count": 0,
        "failure": None,
    }


def _new_operation_cursor(kind: str) -> dict[str, Any]:
    return {
        "kind": kind,
        "cycle": 0,
        "active_offset": 0,
    }


def _advance_operation_phase(
    cfg: RootConfig,
    record: dict[str, Any],
    phase: str,
    *,
    reservation_runtime_root: Path | None,
    local_identity: dict[str, Any] | None = None,
) -> tuple[
    dict[str, Any],
    bool,
    list[str],
    list[str],
    dict[str, str] | None,
    dict[str, Any] | None,
]:
    kind = {"cleanup": "cleanup", "group_cancel": "group_control"}[phase]
    phase_cursor = dict(record["cursor"])
    before = phase_cursor.get("operation_cursor")
    if type(before) is not dict or before.get("kind") != kind:
        before = _new_operation_cursor(kind)
    else:
        before = dict(before)
    operation_cursor = dict(before)
    repaired: list[str] = []
    blocked: list[str] = []
    phase_result: dict[str, Any] | None = None
    if phase == "cleanup":
        from ..runtime.operation_store import iter_active_operation_paths
        from . import cleanup_maintenance

        pending_id = phase_cursor.get("pending_operation_id")
        pending_task_id = phase_cursor.get("pending_task_id")
        child_cursor = phase_cursor.get("cleanup_child")
        if isinstance(pending_id, str):
            if not isinstance(pending_task_id, str):
                blocked.append(pending_id)
                return (
                    phase_cursor,
                    False,
                    repaired,
                    blocked,
                    {
                        "code": "cleanup_pending_task_identity_missing",
                        "phase": phase,
                        "type": "Intervention",
                    },
                    None,
                )
            outcome = cleanup_maintenance.advance_cleanup_maintenance_step(
                cfg,
                pending_task_id,
                pending_id,
                child_cursor if isinstance(child_cursor, dict) else {},
                reservation_runtime_root=reservation_runtime_root,
                local_identity=local_identity,
            )
            if outcome.get("state") == "intervention":
                blocked.append(pending_id)
                return (
                    phase_cursor,
                    False,
                    repaired,
                    blocked,
                    {
                        "code": str(outcome.get("reason") or "cleanup_operation_incomplete"),
                        "phase": phase,
                        "type": "Intervention",
                    },
                    {
                        "pending_operation_id": outcome.get("pending_operation_id") or pending_id,
                        "pending_task_id": outcome.get("pending_task_id") or pending_task_id,
                        "observed_cleanup_revision": outcome.get("observed_cleanup_revision"),
                    },
                )
            if outcome.get("state") == "completed":
                repaired.append(pending_id)
                phase_cursor.pop("pending_operation_id", None)
                phase_cursor.pop("pending_task_id", None)
                phase_cursor.pop("cleanup_child", None)
                phase_result = {
                    "pending_operation_id": outcome.get("pending_operation_id") or pending_id,
                    "pending_task_id": outcome.get("pending_task_id") or pending_task_id,
                    "observed_cleanup_revision": outcome.get("observed_cleanup_revision"),
                    "meaningful_progress": bool(outcome.get("meaningful_progress")),
                }
            else:
                phase_cursor["cleanup_child"] = outcome.get("cursor", child_cursor or {})
                wait_scope = outcome.get("wait_scope")
                phase_result = {
                    "pending_operation_id": outcome.get("pending_operation_id") or pending_id,
                    "pending_task_id": outcome.get("pending_task_id") or pending_task_id,
                    "observed_cleanup_revision": outcome.get("observed_cleanup_revision"),
                    "progress_scope": outcome.get("progress_scope"),
                    "meaningful_progress": bool(outcome.get("meaningful_progress")),
                }
                if wait_scope in {"peer_local", "local_blocker"}:
                    phase_result.update(
                        {
                            "state": "waiting",
                            "wait_scope": wait_scope,
                            "reason": outcome.get("reason"),
                            "skip_local_partition_writes": bool(outcome.get("skip_local_partition_writes")),
                        }
                    )
                elif outcome.get("state") == "waiting":
                    phase_result.update({"state": "waiting", "reason": outcome.get("reason")})
            return phase_cursor, False, repaired, blocked, None, phase_result

        operation_path = next(
            iter(
                iter_active_operation_paths(
                    cfg,
                    "cleanup",
                    limit=1,
                    cursor=operation_cursor,
                )
            ),
            None,
        )
        if operation_path is not None:
            operation = read_json_limited(
                operation_path,
                max_bytes=_MAX_SOURCE_RECORD_BYTES,
                record_type="maintenance_cleanup",
            )
            cleanup = operation.get("cleanup", {})
            if cleanup.get("state") in {"preparing", "waiting_ack"}:
                operation_id = cleanup.get("operation_id")
                task_id = cleanup.get("task_id")
                if not isinstance(operation_id, str) or not isinstance(task_id, str):
                    blocked.append(operation_path.stem)
                    return (
                        phase_cursor,
                        False,
                        repaired,
                        blocked,
                        {
                            "code": "cleanup_operation_identity_invalid",
                            "phase": phase,
                            "type": "Intervention",
                        },
                        None,
                    )
                phase_cursor["pending_operation_id"] = operation_id
                phase_cursor["pending_task_id"] = task_id
                phase_cursor["cleanup_child"] = {}
        after = operation_cursor
        phase_cursor["operation_cursor"] = after
        phase_done = (
            operation_path is None
            and type(before.get("cycle")) is int
            and type(after.get("cycle")) is int
            and after["cycle"] > before["cycle"]
        )
        return phase_cursor, phase_done, repaired, blocked, None, None

    from ..runtime.operation_store import iter_active_operation_paths
    from .group_cancellation import advance_indexed_cancel

    pending_id = phase_cursor.get("pending_operation_id")
    if isinstance(pending_id, str):
        path = locate_operation_path(cfg, "group_control", pending_id)
        if not path.exists():
            outcome = {"state": "intervention", "reason": "group_cancel_operation_missing"}
        else:
            operation = read_json_limited(
                path,
                max_bytes=_MAX_SOURCE_RECORD_BYTES,
                record_type="maintenance_group_cancel",
            )
            control = operation.get("group_control", {})
            key = dict(kind="group_cancel", target_id=pending_id, work_generation=pending_id)
            registered = read_work(cfg, **key) if control.get("state") == "blocked" else None
            work_state = registered["state"] if registered else None
            if control.get("state") != "blocked" or work_state in {"running", "pending"}:
                control = advance_indexed_cancel(cfg, path, reservation_runtime_root=reservation_runtime_root)
                registered = read_work(cfg, **key) if control and control.get("state") != "completed" else None
                work_state = registered["state"] if registered else None
            if control is None or control.get("state") == "completed":
                outcome = {"state": "completed"}
            elif control.get("state") == "blocked" and work_state not in {"running", "pending"}:
                outcome = {
                    "state": "intervention",
                    "reason": control.get("blocked_reason") or "group_cancel_blocked",
                }
            else:
                outcome = {
                    "state": work_state or "intervention",
                    "reason": control.get("blocked_reason"),
                }
        if outcome.get("state") == "intervention":
            blocked.append(pending_id)
            return (
                phase_cursor,
                False,
                repaired,
                blocked,
                {
                    "code": str(outcome.get("reason") or "group_cancel_operation_incomplete"),
                    "phase": phase,
                    "type": "Intervention",
                },
                None,
            )
        if outcome.get("state") == "completed":
            repaired.append(pending_id)
            phase_cursor.pop("pending_operation_id", None)
            phase_cursor.pop("group_cancel_child", None)
        else:
            phase_result = {"state": "waiting"} if outcome.get("state") == "waiting" else None
        return phase_cursor, False, repaired, blocked, None, phase_result

    operation_path = next(
        iter(
            iter_active_operation_paths(
                cfg,
                "group_control",
                limit=1,
                cursor=operation_cursor,
            )
        ),
        None,
    )
    if operation_path is not None:
        operation = read_json_limited(
            operation_path,
            max_bytes=_MAX_SOURCE_RECORD_BYTES,
            record_type="maintenance_group_cancel",
        )
        control = operation.get("group_control", {})
        if (
            control.get("operation_type") == "cancel"
            and control.get("state") in {"preparing", "converging", "waiting_ack", "blocked"}
            and isinstance(control.get("operation_id"), str)
        ):
            phase_cursor["pending_operation_id"] = control["operation_id"]
    after = operation_cursor
    phase_cursor["operation_cursor"] = after
    phase_done = (
        operation_path is None
        and type(before.get("cycle")) is int
        and type(after.get("cycle")) is int
        and after["cycle"] > before["cycle"]
    )
    return phase_cursor, phase_done, repaired, blocked, None, None


def _advance_submission_phase(
    cfg: RootConfig,
    record: dict[str, Any],
) -> tuple[dict[str, Any], bool, list[str], list[str], dict[str, str] | None]:
    cursor = record["cursor"]
    pending_id = cursor.get("pending_submission_id")
    if isinstance(pending_id, str):
        from ..runtime.submission import advance_submission_cleanup_step

        try:
            outcome = advance_submission_cleanup_step(cfg, pending_id)
        except (KeyError, RuntimeError, TypeError, ValueError):
            return (
                cursor,
                False,
                [],
                [pending_id],
                {
                    "code": "submission_cleanup_invalid",
                    "phase": "submission",
                    "type": "Intervention",
                },
            )
        if outcome.get("state") == "intervention":
            return (
                cursor,
                False,
                [],
                [pending_id],
                {
                    "code": str(outcome.get("reason") or "submission_cleanup_intervention"),
                    "phase": "submission",
                    "type": "Intervention",
                },
            )
        if outcome.get("state") == "completed":
            return (
                {key: value for key, value in cursor.items() if key != "pending_submission_id"},
                False,
                [pending_id],
                [],
                None,
            )
        return cursor, False, [], [], None
    offset = cursor.get("offset", 0)
    if type(offset) is not int or offset < 0:
        raise ValueError("Submission audit cursor is invalid.")
    directory = shared_paths(cfg.shared_root)["submissions"]
    name, next_offset = read_directory_entry(directory, offset)
    if name is None:
        return {"offset": next_offset}, True, [], [], None
    next_cursor = {"offset": next_offset}
    if not name.endswith(".json"):
        return next_cursor, False, [], [], None
    path = directory / name
    operation = read_json_limited(
        path,
        max_bytes=_MAX_SOURCE_RECORD_BYTES,
        record_type="maintenance_submission",
    ).get("submission")
    if type(operation) is not dict:
        raise ValueError("Submission operation record is malformed.")
    operation_id = operation.get("operation_id") or path.stem
    validate_identifier(operation_id, "submission operation_id")
    state = operation.get("state")
    if state == "blocked":
        return (
            next_cursor,
            False,
            [],
            [operation_id],
            {
                "code": "submission_authority_blocked",
                "phase": "submission",
                "type": "Intervention",
            },
        )
    if state == "committed":
        # Committed Submission recovery only replays the bounded Group
        # finalizer; it never decodes or enumerates the immutable Task plan.
        from ..runtime.submission import _finalize_committed_submission

        _finalize_committed_submission(cfg, operation)
        return next_cursor, False, [operation_id], [], None
    if state in {"preparing", "committing", "aborted"}:
        # Child cleanup starts on the next invocation. The operation identity
        # and source cursor make that continuation independent of the local
        # runtime root and bound each following turn to one Group or Task child.
        return {**next_cursor, "pending_submission_id": operation_id}, False, [], [], None
    return (
        next_cursor,
        False,
        [],
        [operation_id],
        {"code": "submission_state_invalid", "phase": "submission", "type": "Intervention"},
    )


def _advance_rank_authority_phase(cfg: RootConfig, record: dict[str, Any]) -> maintenance_steps.RankAuthorityStepResult:
    return maintenance_steps.advance_rank_authority_step(cfg, cursor=record["cursor"])


def _advance_ready_v3_phase(cfg: RootConfig, record: dict[str, Any]) -> maintenance_steps.ReadyV3StepResult:
    try:
        return maintenance_steps.advance_ready_v3_step(
            cfg,
            cursor=record["cursor"],
            prior_degraded_reasons=record["prior_degraded_reasons"],
        )
    except maintenance_steps.ReadyV3StepError as exc:
        record["prior_degraded_reasons"] = list(exc.prior_degraded_reasons)
        raise exc.cause


def _advance_observation_phase(cfg: RootConfig, record: dict[str, Any]) -> maintenance_steps.TaskObservationStepResult:
    return maintenance_steps.advance_task_observation_step(cfg, cursor=record["cursor"])


def _advance_submission_control_phase(
    cfg: RootConfig, record: dict[str, Any]
) -> maintenance_steps.SubmissionControlStepResult:
    return maintenance_steps.advance_submission_control_step(cfg, cursor=record["cursor"])


def _full_audit_step_result(
    cursor: dict[str, Any],
    completed: bool,
    repaired: list[str] | tuple[str, ...],
    blocked: list[str] | tuple[str, ...],
    failure: dict[str, str] | None,
    detail: dict[str, Any] | None,
    meaningful_progress: bool | None = None,
) -> FullAuditStepResult:
    return FullAuditStepResult(
        cursor=dict(cursor),
        completed=completed,
        repaired=tuple(repaired),
        blocked=tuple(blocked),
        failure=None if failure is None else dict(failure),
        detail=None if detail is None else dict(detail),
        meaningful_progress=meaningful_progress,
    )


def _cursor_made_meaningful_progress(
    step: FullAuditStepResult | None,
    *,
    current_cursor: dict[str, Any],
    previous_cursor: dict[str, Any],
) -> bool:
    if step is not None and step.meaningful_progress is not None:
        return step.meaningful_progress
    return current_cursor != previous_cursor


def _advance_phase(
    cfg: RootConfig,
    record: dict[str, Any],
    *,
    reservation_runtime_root: Path | None,
    local_identity: dict[str, Any] | None = None,
) -> FullAuditStepResult:
    phase = record["phase"]
    if phase == "submission":
        cursor, done, repaired, blocked, failure = _advance_submission_phase(cfg, record)
        return _full_audit_step_result(cursor, done, repaired, blocked, failure, None)
    if phase in {"cleanup", "group_cancel"}:
        cursor, done, repaired, blocked, failure, phase_result = _advance_operation_phase(
            cfg, record, phase, reservation_runtime_root=reservation_runtime_root, local_identity=local_identity
        )
        mp = phase_result.get("meaningful_progress") if isinstance(phase_result, dict) else None
        return _full_audit_step_result(cursor, done, repaired, blocked, failure, phase_result, meaningful_progress=mp)
    if phase == "rank_authority":
        result = _advance_rank_authority_phase(cfg, record)
        return _full_audit_step_result(
            result.cursor,
            result.completed,
            result.repaired,
            result.blocked,
            result.failure,
            None,
            result.meaningful_progress,
        )
    if phase == "ready_v3":
        result = _advance_ready_v3_phase(cfg, record)
        record["prior_degraded_reasons"] = list(result.prior_degraded_reasons)
        record["build_identity"] = None if result.build_identity is None else dict(result.build_identity)
        return _full_audit_step_result(
            result.cursor,
            result.completed,
            result.repaired,
            result.blocked,
            result.failure,
            None,
            result.meaningful_progress,
        )
    if phase == "task_observation":
        result = _advance_observation_phase(cfg, record)
        return _full_audit_step_result(result.cursor, result.completed, [], [], result.failure, result.detail)
    if phase == "submission_control":
        result = _advance_submission_control_phase(cfg, record)
        return _full_audit_step_result(result.cursor, result.completed, [], [], result.failure, result.detail)
    if phase == "final_verification":
        completed = record.get("completed_phases")
        if completed != list(PHASES[:-1]) or record.get("failure") is not None:
            raise ValueError("full-audit completion evidence is incomplete.")
        with dependency_lock(cfg.shared_root, blocking=False) as acquired:
            if not acquired:
                return _full_audit_step_result(
                    {}, False, [], [], None, {"state": "waiting", "reason": "dependency_lock_busy"}
                )
            if inspect_projection(cfg)["state"] != "active":
                rebuilt = advance_rebuild(cfg, max_items=1)
                if rebuilt["state"] != "complete":
                    return _full_audit_step_result({}, False, [], [], None, None, meaningful_progress=True)
                return _full_audit_step_result({}, True, ["task_dependency_projection"], [], None, {"complete": True})
        return _full_audit_step_result({}, True, [], [], None, {"complete": True})
    raise ValueError("maintenance phase is invalid.")


def _advance_phase_name(record: dict[str, Any], *, done: bool) -> None:
    if not done:
        return
    phase = record["phase"]
    index = PHASES.index(phase)
    record["completed_phases"].append(phase)
    record["phase_evidence"][phase] = {"completed_at": utc_now()}
    if phase == "final_verification":
        record["state"] = "completed"
        record["cursor"] = {}
        return
    record["phase"] = PHASES[index + 1]
    record["cursor"] = {}


def _intervene(record: dict[str, Any], failure: dict[str, str]) -> None:
    record["state"] = "intervention"
    record["failure"] = failure


def _public_progress(
    cfg: RootConfig,
    record: dict[str, Any] | None,
    ledger: InvocationLedger,
    *,
    repaired: list[str],
    blocked: list[str],
    observations: dict[str, Any] | None,
    submission_control: dict[str, Any] | None,
    intervention: dict[str, str] | None,
    busy: bool = False,
) -> dict[str, Any]:
    phase = record.get("phase") if record is not None else PHASES[0]
    phase_index = PHASES.index(phase) if phase in PHASES else 0
    deferred = [] if record is not None and record.get("state") == "completed" else list(PHASES[phase_index:])[:12]
    ready_v3_status: dict[str, Any] = {}
    rank_authority_status: dict[str, Any] = {}
    prior_reasons = list(record.get("prior_degraded_reasons", [])) if record is not None else []
    try:
        from .ready_v3 import read_ready_v3_state

        rv3 = read_ready_v3_state(cfg)
        ready_v3_status = dict(rv3) if isinstance(rv3, dict) else {"state": "missing"}
        if record is None and isinstance(ready_v3_status.get("degraded_reason"), str):
            prior_reasons = [ready_v3_status["degraded_reason"]]
    except (AttributeError, FileNotFoundError, KeyError, OSError, RuntimeError, TypeError, ValueError):
        ready_v3_status = {"state": "unavailable"}
    try:
        from .rank_authority import rank_authority_path, read_rank_authority

        if not rank_authority_path(cfg.shared_root).exists():
            rank_authority_status = {"state": "missing"}
        else:
            rank_authority_status = {"state": "active", **read_rank_authority(cfg)}
    except (AttributeError, FileNotFoundError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        rank_authority_status = {"state": "unavailable", "detail": str(exc)}
    if observations is None:
        try:
            observations = inspect_observation(cfg)
        except (OSError, RuntimeError, TypeError, ValueError):
            observations = {"state": "unavailable"}
    if submission_control is None:
        try:
            submission_control = inspect_submission_control(cfg)
        except (OSError, RuntimeError, TypeError, ValueError):
            submission_control = {"state": "unavailable"}
    complete = record is not None and record.get("state") == "completed"
    if record is None:
        scope = {"kind": "full_audit", "capture_id": None, "work_generation": None}
        cursor: dict[str, Any] = {}
        state = "intervention" if intervention is not None else "running"
    else:
        identity = record["identity"]
        scope = {
            "kind": "full_audit",
            "capture_id": record["capture_id"],
            "work_generation": identity["work_generation"],
        }
        cursor = dict(record["cursor"])
        state = record["state"]
    budget = ledger.report()
    if busy and budget["exhaustion_reason"] is None:
        budget["exhaustion_reason"] = None
    return {
        "repaired": repaired[:64],
        "blocked": blocked[:64],
        "complete": complete,
        "scope": scope,
        "budget": budget,
        "phase": phase,
        "cursor": cursor,
        "deferred_phases": deferred,
        "deferred_phase_count": 0
        if record is not None and record.get("state") == "completed"
        else len(PHASES[phase_index:]),
        "next_due_at": None if complete or intervention is not None or record is None else record["due_at"],
        "remaining_work": None,
        "maintenance_state": state,
        "source_capture": None if record is None else record["source_capture"],
        "source_revision": None if record is None else record["source_revision"],
        "build_identity": None if record is None else record["build_identity"],
        "due_at": None if record is None else record["due_at"],
        "retry_count": 0 if record is None else record["retry_count"],
        "meaningful_progress_at": None if record is None else record["meaningful_progress_at"],
        "failure": None if record is None else record["failure"],
        "intervention": intervention,
        "ready_v3": ready_v3_status,
        "rank_authority": rank_authority_status,
        "prior_degraded_reasons": prior_reasons,
        "task_observation": observations,
        "submission_control": submission_control,
    }


def create_invocation_ledger(max_work_items: int) -> InvocationLedger:
    """Create the single ledger before any repair context resolution."""
    if type(max_work_items) is not int or not 1 <= max_work_items <= 64:
        raise ValueError("max_work_items must be between 1 and 64.")
    return InvocationLedger(
        semantic_item_limit=max_work_items,
        operation_limit=_OPERATION_LIMIT,
        deadline_ms=_DEADLINE_MS,
    )


def advance_full_audit(
    cfg: RootConfig,
    *,
    reservation_runtime_root: Path | None,
    max_work_items: int,
    ledger: InvocationLedger | None = None,
    admission: OperationReservation | None = None,
    create_if_missing: bool = True,
    create_successor: bool = True,
    create_successor_on_change: bool = False,
    retry_intervention: bool = False,
    local_identity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Attach to or advance one durable full-project audit within one ledger."""
    if type(max_work_items) is not int or not 1 <= max_work_items <= 64:
        raise ValueError("max_work_items must be between 1 and 64.")
    ledger = ledger or create_invocation_ledger(max_work_items)
    if ledger.semantic_item_limit != max_work_items:
        raise ValueError("invocation ledger semantic-item limit does not match max_work_items.")
    admission = admission or ledger.reserve_operations(maximum_operations=FULL_AUDIT_OPERATION_RESERVATION)
    first_reservation = admission
    exit_reservation = None
    if admission is not None:
        setup_reservation = ledger.split_reservation(admission, operations=_SETUP_OPERATIONS)
        setup_reservation.commit(actual_operations=_SETUP_OPERATIONS)
        exit_reservation = ledger.split_reservation(admission, operations=_EXIT_RESERVATION_OPERATIONS)
    is_scope_absent = False
    record: dict[str, Any] | None = None
    repaired: list[str] = []
    blocked: list[str] = []
    observations: dict[str, Any] | None = None
    submission_control: dict[str, Any] | None = None
    intervention: dict[str, str] | None = None
    local_wait: dict[str, Any] | None = None
    local_progress: dict[str, Any] | None = None
    cleanup_meta: dict[str, Any] | None = None
    busy = False
    try:
        if exit_reservation is not None:
            try:
                with _repair_lock(cfg) as acquired:
                    if not acquired:
                        busy = True
                    else:
                        root = _maintenance_root(cfg)
                        root.mkdir(parents=True, exist_ok=True)
                        metadata = root.lstat()
                        if not stat.S_ISDIR(metadata.st_mode):
                            raise ValueError("maintenance descriptor root is not a directory.")
                        pointer = _read_pointer(cfg)
                        if pointer is None:
                            is_scope_absent = True
                            if create_if_missing:
                                pending = _new_descriptor(cfg)
                                record = (
                                    pending if _initialize_descriptor(cfg, pending, ledger, first_reservation) else None
                                )
                                first_reservation = None
                        else:
                            try:
                                record = _load_descriptor(cfg, pointer)
                            except _LegacyDescriptorNonTerminalError as exc:
                                intervention = {
                                    "code": "maintenance_descriptor_v2_nonterminal",
                                    "phase": "descriptor_resolution",
                                    "type": type(exc).__name__,
                                    "message": str(exc),
                                }
                                blocked.append(intervention["code"])
                            except (OSError, RuntimeError, TypeError, ValueError, KeyError) as exc:
                                intervention = {
                                    "code": "maintenance_descriptor_untrusted",
                                    "phase": "descriptor_resolution",
                                    "type": type(exc).__name__,
                                }
                                blocked.append(intervention["code"])
                            source_changed = (
                                record is not None
                                and record["state"] == "completed"
                                and create_successor_on_change
                                and _source_changed(cfg, record)
                            )
                            if (
                                record is not None
                                and record["state"] == "completed"
                                and (create_successor or source_changed)
                            ):
                                successor = _new_descriptor(cfg)
                                record = (
                                    successor
                                    if _initialize_descriptor(cfg, successor, ledger, first_reservation)
                                    else None
                                )
                                first_reservation = None

                        if record is not None and record["state"] == "intervention" and retry_intervention:
                            successor = _new_descriptor(cfg)
                            record = (
                                successor if _initialize_descriptor(cfg, successor, ledger, first_reservation) else None
                            )
                            first_reservation = None

                        if record is not None and record["state"] == "intervention":
                            intervention = record["failure"]
                            code = intervention.get("code") if isinstance(intervention, dict) else None
                            if isinstance(code, str):
                                blocked.append(code)
                        if record is not None and record["state"] == "waiting" and _retry_due(record):
                            record["state"] = "running"
                        while record is not None and record["state"] in {"pending", "running"}:
                            phase_lock = None
                            phase_lock_entered = False
                            try:
                                if record["phase"] == "final_verification":
                                    phase_lock = schema_lock(cfg.shared_root, blocking=False)
                                    has_schema_lock = phase_lock.__enter__()
                                    phase_lock_entered = True
                                    if not has_schema_lock:
                                        phase_lock.__exit__(None, None, None)
                                        phase_lock = None
                                        phase_lock_entered = False
                                        busy = True
                                        break
                                reservation_cost = PHASE_OPERATION_RESERVATIONS[record["phase"]]
                                reservation = first_reservation or ledger.reserve_operations(
                                    maximum_operations=reservation_cost
                                )
                                first_reservation = None
                                if reservation is None:
                                    break
                                try:
                                    ledger.consume_semantic_item()
                                    previous_phase = record["phase"]
                                    previous_cursor = dict(record["cursor"])
                                    previous_build_identity = (
                                        dict(record["build_identity"])
                                        if isinstance(record.get("build_identity"), dict)
                                        else None
                                    )
                                    previous_completed = len(record["completed_phases"])
                                    step: FullAuditStepResult | None = None
                                    try:
                                        step = _advance_phase(
                                            cfg,
                                            record,
                                            reservation_runtime_root=reservation_runtime_root,
                                            local_identity=local_identity,
                                        )
                                        cursor = step.cursor
                                        phase_done = step.completed
                                        step_repaired = step.repaired
                                        step_blocked = step.blocked
                                        failure = step.failure
                                        phase_result = step.detail
                                        record["cursor"] = cursor
                                        record["state"] = "running"
                                        repaired.extend(step_repaired)
                                        blocked.extend(step_blocked)
                                        if phase_result is not None:
                                            if record["phase"] == "task_observation":
                                                observations = phase_result
                                            elif record["phase"] == "submission_control":
                                                submission_control = phase_result
                                            elif record["phase"] == "cleanup":
                                                cleanup_meta = {
                                                    k: phase_result[k]
                                                    for k in (
                                                        "pending_operation_id",
                                                        "pending_task_id",
                                                        "observed_cleanup_revision",
                                                    )
                                                    if k in phase_result
                                                }
                                        shared_cursor_changed = previous_phase != record["phase"] or {
                                            k: v for k, v in cursor.items() if k != "cleanup_child"
                                        } != {k: v for k, v in previous_cursor.items() if k != "cleanup_child"}
                                        prev_child = previous_cursor.get("cleanup_child")
                                        cur_child = cursor.get("cleanup_child")
                                        is_default_child = (
                                            not prev_child
                                            and isinstance(cur_child, dict)
                                            and set(cur_child) <= {"operation_id", "stage", "offset"}
                                            and cur_child.get("stage", "await_ack") in {"await_ack", "local"}
                                            and cur_child.get("offset", 0) == 0
                                        )
                                        if (
                                            failure is None
                                            and isinstance(phase_result, dict)
                                            and phase_result.get("wait_scope") in {"peer_local", "local_blocker"}
                                        ):
                                            local_wait = {
                                                "wait_scope": phase_result["wait_scope"],
                                                "reason": phase_result.get("reason"),
                                                "pending_operation_id": phase_result.get("pending_operation_id"),
                                                "pending_task_id": phase_result.get("pending_task_id"),
                                                "observed_cleanup_revision": phase_result.get(
                                                    "observed_cleanup_revision"
                                                ),
                                                "skip_local_partition_writes": bool(
                                                    phase_result.get("skip_local_partition_writes")
                                                ),
                                                "meaningful_progress": bool(phase_result.get("meaningful_progress")),
                                            }
                                            if shared_cursor_changed or (
                                                cur_child != prev_child and not is_default_child
                                            ):
                                                _persist_progress(
                                                    cfg,
                                                    record,
                                                    meaningful_progress=bool(phase_result.get("meaningful_progress")),
                                                )
                                            break
                                        if (
                                            failure is None
                                            and isinstance(phase_result, dict)
                                            and phase_result.get("progress_scope") == "local"
                                            and not shared_cursor_changed
                                            and not phase_done
                                        ):
                                            local_progress = {
                                                "progress_scope": "local",
                                                "meaningful_progress": bool(phase_result.get("meaningful_progress")),
                                                "pending_operation_id": phase_result.get("pending_operation_id"),
                                                "pending_task_id": phase_result.get("pending_task_id"),
                                                "observed_cleanup_revision": phase_result.get(
                                                    "observed_cleanup_revision"
                                                ),
                                            }
                                            break
                                        cursor_progress = _cursor_made_meaningful_progress(
                                            step,
                                            current_cursor=cursor,
                                            previous_cursor=previous_cursor,
                                        )
                                        meaningful_progress = (
                                            cursor_progress
                                            or record["build_identity"] != previous_build_identity
                                            or phase_done
                                            or len(record["completed_phases"]) != previous_completed
                                            or bool(step_repaired)
                                        )
                                        transient_wait = (
                                            failure is None
                                            and isinstance(phase_result, dict)
                                            and phase_result.get("state") == "waiting"
                                        )
                                        if transient_wait:
                                            retry_failure = {
                                                "code": str(phase_result.get("reason") or "maintenance_waiting"),
                                                "phase": record["phase"],
                                                "type": "TransientWait",
                                            }
                                            if meaningful_progress:
                                                record["retry_count"] = 0
                                                record["meaningful_progress_at"] = utc_now()
                                            _schedule_retry(record, retry_failure)
                                        elif failure is not None:
                                            _intervene(record, failure)
                                            intervention = failure
                                        elif phase_done:
                                            _advance_phase_name(record, done=True)
                                        meaningful_progress = meaningful_progress or previous_phase != record["phase"]
                                        _persist_progress(
                                            cfg,
                                            record,
                                            meaningful_progress=meaningful_progress,
                                        )
                                    except (
                                        AttributeError,
                                        FileNotFoundError,
                                        KeyError,
                                        OSError,
                                        RuntimeError,
                                        TypeError,
                                        ValueError,
                                    ) as exc:
                                        failure = {
                                            "code": "maintenance_phase_failed",
                                            "phase": record["phase"],
                                            "type": type(exc).__name__,
                                        }
                                        meaningful_progress = (
                                            _cursor_made_meaningful_progress(
                                                step,
                                                current_cursor=record["cursor"],
                                                previous_cursor=previous_cursor,
                                            )
                                            or len(record["completed_phases"]) != previous_completed
                                        )
                                        if isinstance(
                                            exc, GroupSettlementPending
                                        ) or maintenance_steps.is_transient_failure(exc):
                                            if meaningful_progress:
                                                record["retry_count"] = 0
                                                record["meaningful_progress_at"] = utc_now()
                                            _schedule_retry(record, failure)
                                        else:
                                            _intervene(record, failure)
                                            intervention = failure
                                        try:
                                            _persist_progress(
                                                cfg,
                                                record,
                                                meaningful_progress=meaningful_progress,
                                            )
                                        except (
                                            AttributeError,
                                            FileNotFoundError,
                                            KeyError,
                                            OSError,
                                            RuntimeError,
                                            TypeError,
                                            ValueError,
                                        ):
                                            blocked.append("maintenance_progress_commit_failed")
                                finally:
                                    if reservation._active:
                                        reservation.commit(actual_operations=reservation_cost)
                            finally:
                                if phase_lock is not None and phase_lock_entered:
                                    phase_lock.__exit__(None, None, None)
                            if intervention is not None or local_wait is not None or record["state"] == "completed":
                                break
            except (OSError, RuntimeError, TypeError, ValueError, KeyError) as exc:
                intervention = {
                    "code": "maintenance_descriptor_failed",
                    "phase": "descriptor_resolution",
                    "type": type(exc).__name__,
                }
                blocked.append(intervention["code"])
    finally:
        # Keep the bounded exit reservation live through status collection and
        # rendering below; it is committed only after those reads finish.
        if first_reservation is not None and first_reservation._active:
            first_reservation.release()
    if intervention is not None and record is not None and record.get("failure") is None:
        record["failure"] = intervention
        record["state"] = "intervention"
    if intervention is not None and not blocked:
        blocked.append(intervention["code"])
    try:
        progress = _public_progress(
            cfg,
            record,
            ledger,
            repaired=repaired,
            blocked=blocked,
            observations=observations,
            submission_control=submission_control,
            intervention=intervention,
            busy=busy,
        )
    finally:
        if exit_reservation is not None and exit_reservation._active:
            exit_reservation.commit(actual_operations=_EXIT_RESERVATION_OPERATIONS)
    progress["budget"] = ledger.report()
    if not create_if_missing and is_scope_absent and record is None and intervention is None:
        progress["maintenance_state"] = "idle"
        progress["next_due_at"] = None
    if cleanup_meta is not None:
        progress.update(cleanup_meta)
    if local_progress is not None:
        progress.update(local_progress)
    if local_wait is not None:
        progress.update(local_wait)
    return progress


__all__ = [
    "CONTEXT_RESOLUTION_OPERATIONS",
    "FULL_AUDIT_OPERATION_RESERVATION",
    "PHASES",
    "PHASE_OPERATION_RESERVATIONS",
    "advance_full_audit",
    "create_invocation_ledger",
]
