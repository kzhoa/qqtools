"""Outbox-selected bounded maintenance advancement."""

from __future__ import annotations

import hashlib
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ..config_types import RootConfig
from ..runtime.group_activity import has_any_activity_repair
from ..runtime.group_control_step import GroupSettlementPending
from ..runtime.group_working_set import GroupWorkingSetUnavailable, is_index_initialized, next_check_time
from ..runtime.group_working_set_expiry import expire_due_groups
from ..runtime.maintenance_outbox import (
    activate_work,
    has_idle_blocking_waiting_work,
    next_descriptor_retry,
    project_wait_summary,
    read_work,
    retire_work,
    select_due_work,
    update_work,
)
from ..runtime.observation.projection import inspect_observation
from ..runtime.operation_store import locate_operation_path
from ..runtime.paths import local_paths, shared_paths, submission_path, task_path
from ..runtime.records import AttemptRecord, TaskRecord, utc_now
from ..runtime.store import atomic_replace, read_json, read_json_limited
from ..runtime.submission_control import inspect_submission_control
from . import maintenance_full_audit, maintenance_steps

_NON_IDLE_BLOCKING_WAIT_KINDS = frozenset({"group_cancel"})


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
) -> dict[str, Any]:
    """Resolve project-wide earliest retry deadline, runnable hint, and idle-blocking status."""
    fallback_idle_blocking = _descriptor_wait_is_idle_blocking(descriptor)
    if cfg is None or not hasattr(cfg, "shared_root"):
        return {
            "next_due_at": due_at,
            "idle_blocking": fallback_idle_blocking,
            "more": False,
        }
    summary = project_wait_summary(
        cfg,
        fallback_due_at=due_at,
        fallback_idle_blocking=fallback_idle_blocking,
    )
    return {
        "next_due_at": summary["next_due_at"],
        "idle_blocking": summary["idle_blocking"],
        "more": summary["has_runnable"],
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
            "meaningful_progress": next_cursor != cursor,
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


def advance_maintenance_work(
    cfg: RootConfig,
    *,
    reservation_runtime_root: Path | None,
    max_scan: int = 1,
) -> dict[str, Any]:
    """Advance Group working-set expiry, Gather sidecar reconciliation, and Project maintenance outbox."""
    group_check_at = _advance_group_working_set(cfg)
    gather_check_at, gather_more = _advance_gather_recovery(cfg)
    progress = _advance_outbox(cfg, reservation_runtime_root=reservation_runtime_root, max_scan=max_scan)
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


def _gather_recovery_cursor_path(cfg: RootConfig) -> Path | None:
    runtime_root = getattr(cfg, "runtime_root", None)
    if runtime_root is None:
        return None
    project_key = hashlib.sha256(str(Path(cfg.shared_root).resolve()).encode("utf-8")).hexdigest()[:16]
    return local_paths(Path(runtime_root))["maintenance_cursors"] / f"gather-recovery-{project_key}.json"


def _load_gather_recovery_cursor(cfg: RootConfig) -> dict[str, Any]:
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


def _advance_outbox(
    cfg: RootConfig,
    *,
    reservation_runtime_root: Path | None,
    max_scan: int,
) -> dict[str, Any]:
    ledger = maintenance_full_audit.create_invocation_ledger(1)
    ledger.charge_operations(operations=32)
    # Admit one bounded descriptor step before queue I/O can exhaust the soft
    # deadline. Selection and its checkpoint belong to the same admitted step.
    reservation = ledger.reserve_operations(maximum_operations=maintenance_full_audit.FULL_AUDIT_OPERATION_RESERVATION)
    selection = select_due_work(cfg, max_scan=max_scan, include_idle_blocking=True)
    descriptor = selection["descriptor"]
    if descriptor is None:
        if reservation is not None:
            reservation.release()
        state = "pending" if selection.get("more") else "waiting" if selection.get("next_due_at") else "idle"
        idle_blocking = (
            state == "waiting" and bool(selection.get("idle_blocking"))
            if "idle_blocking" in selection
            else (
                state == "waiting"
                and (has_idle_blocking_waiting_work(cfg) if cfg is not None and hasattr(cfg, "shared_root") else True)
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
    if descriptor["state"] == "prepared":
        if _prepared_truth_committed(cfg, descriptor):
            cursor = descriptor.get("cursor")
            has_business_wake = isinstance(cursor, dict) and cursor.get("activation_mode") == "business"
            descriptor = activate_work(cfg, descriptor, publish_activation=not has_business_wake)
        else:
            due_at = (datetime.now(timezone.utc) + timedelta(seconds=1)).isoformat()
            update_work(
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
            wait_state = _project_wait_state(cfg, descriptor, due_at=due_at)
            return {
                "maintenance_state": "waiting",
                "next_due_at": wait_state["next_due_at"],
                "more": wait_state["more"],
                "idle_blocking": wait_state["idle_blocking"],
                "budget": ledger.report(),
            }

    if kind == "full_audit":
        progress = maintenance_full_audit.advance_full_audit(
            cfg,
            reservation_runtime_root=reservation_runtime_root,
            max_work_items=1,
            ledger=ledger,
            admission=reservation,
            create_if_missing=False,
            create_successor=False,
            create_successor_on_change=True,
        )
        target_state = progress.get("maintenance_state")
        if target_state == "completed":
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
        # The audit owns its durable checkpoints and outbox synchronization.
        # A yielded invocation must not manufacture another progress revision.
        return progress

    reservation_cost = maintenance_full_audit.PHASE_OPERATION_RESERVATIONS.get(kind, 128)
    if reservation is None:
        if kind == "group_cancel" and descriptor["state"] in {"pending", "running"}:
            return {"maintenance_state": "pending", "descriptor": descriptor, "budget": ledger.report()}
        due_at, retry_count, failure = next_descriptor_retry(descriptor, "maintenance_budget_unavailable")
        update_work(
            cfg,
            kind=kind,
            target_id=identity["target_id"],
            work_generation=identity["work_generation"],
            state="waiting",
            due_at=due_at,
            retry_count=None if kind == "group_cancel" else retry_count,
            expected_revision=descriptor["progress_revision"],
            failure=failure,
        )
        wait_state = _project_wait_state(cfg, descriptor, due_at=due_at)
        return {
            "maintenance_state": "waiting",
            "next_due_at": wait_state["next_due_at"],
            "more": wait_state["more"],
            "idle_blocking": wait_state["idle_blocking"],
            "budget": ledger.report(),
        }
    ledger.consume_semantic_item()
    try:
        if kind in {"cleanup", "group_cancel", "submission"}:
            outcome = _advance_operation_work(
                cfg,
                descriptor,
                reservation_runtime_root=reservation_runtime_root,
            )
        else:
            outcome = _advance_projection_work(
                cfg,
                descriptor,
                reservation_runtime_root=reservation_runtime_root,
            )
    except GroupSettlementPending:
        outcome = {"state": "registered"}
    except (AttributeError, FileNotFoundError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        if maintenance_steps.is_transient_failure(exc):
            outcome = {"state": "waiting", "reason": type(exc).__name__, "deferred": True}
        else:
            outcome = {"state": "intervention", "reason": type(exc).__name__}
    finally:
        if reservation._active:
            reservation.commit(actual_operations=reservation_cost)

    latest = read_work(
        cfg,
        kind=kind,
        target_id=identity["target_id"],
        work_generation=identity["work_generation"],
    )
    if latest is not None and latest["state"] in {"completed", "intervention", "superseded"}:
        return {"maintenance_state": latest["state"], "descriptor": latest}
    state = outcome.get("state")
    if latest is not None and (
        state == "registered"
        or (kind == "group_cancel" and latest["progress_revision"] != descriptor["progress_revision"])
    ):
        if latest["state"] == "waiting":
            wait_state = _project_wait_state(cfg, latest, due_at=latest["due_at"])
            return {
                "maintenance_state": "waiting",
                "descriptor": latest,
                "next_due_at": wait_state["next_due_at"],
                "more": wait_state["more"],
                "idle_blocking": wait_state["idle_blocking"],
                "budget": ledger.report(),
            }
        return {
            "maintenance_state": latest["state"],
            "descriptor": latest,
            "next_due_at": latest["due_at"],
            "idle_blocking": False,
            "budget": ledger.report(),
        }
    if state == "completed":
        retire_work(
            cfg,
            kind=kind,
            target_id=identity["target_id"],
            work_generation=identity["work_generation"],
            expected_revision=descriptor["progress_revision"] if kind == "group_cancel" else None,
            proof=outcome.get("proof") or {"source": "maintenance_completion_fence"},
        )
    elif state == "intervention":
        retire_work(
            cfg,
            kind=kind,
            target_id=identity["target_id"],
            work_generation=identity["work_generation"],
            state="intervention",
            expected_revision=descriptor["progress_revision"] if kind == "group_cancel" else None,
            proof={"code": outcome.get("reason") or "maintenance_intervention"},
        )
    elif state == "waiting":
        due_at, retry_count, failure = next_descriptor_retry(descriptor, outcome.get("reason"))
        update_work(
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
            expected_revision=descriptor["progress_revision"] if kind == "group_cancel" else None,
            meaningful_progress=bool(outcome.get("meaningful_progress")),
        )
    else:
        update_work(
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
            expected_revision=descriptor["progress_revision"] if kind == "group_cancel" else None,
            meaningful_progress=bool(outcome.get("meaningful_progress")),
        )
    if state == "waiting":
        wait_state = _project_wait_state(cfg, descriptor, due_at=due_at)
        return {
            "maintenance_state": "waiting",
            "descriptor_identity": identity,
            "phase": outcome.get("phase") or descriptor["phase"],
            "cursor": outcome.get("cursor", descriptor["cursor"]),
            "next_due_at": wait_state["next_due_at"],
            "more": wait_state["more"],
            "idle_blocking": wait_state["idle_blocking"],
            "budget": ledger.report(),
        }
    return {
        "maintenance_state": state or "running",
        "descriptor_identity": identity,
        "phase": outcome.get("phase") or descriptor["phase"],
        "cursor": outcome.get("cursor", descriptor["cursor"]),
        "next_due_at": None,
        "idle_blocking": False,
        "budget": ledger.report(),
    }
