"""Durable identity of an explicit Attempt supersession and its historical evidence."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from .paths import shared_paths
from .records import AttemptRecord, TaskRecord, validate_identifier
from .store import read_json


def _same_json_record(left: object, right: object) -> bool:
    # Python dict equality treats a boolean as the corresponding integer.
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def has_supersession_annotation(attempt: AttemptRecord, task_id: str, receipt: dict) -> bool:
    """Return whether both evidence fields exist. Reject conflicting identity or evidence."""
    if not (
        attempt.task_id == task_id
        and attempt.attempt_id == receipt["attempt_id"]
        and type(attempt.attempt_number) is int
        and attempt.attempt_number == receipt["attempt_number"]
        and type(attempt.current_fencing_token) is int
        and attempt.current_fencing_token == receipt["fencing_token"]
        and attempt.machine_name == receipt["old_machine"]
        and attempt.reservation_id == receipt["reservation_id"]
    ):
        raise ValueError("historical Attempt identity conflicts with the supersession receipt.")
    if not isinstance(attempt.authorization, dict):
        raise ValueError("historical Attempt authorization evidence is malformed.")
    annotation = attempt.authorization.get("ownership_superseded")
    saved = attempt.authorization.get("supersession_receipt")
    if annotation is not None and not _same_json_record(annotation, supersession_annotation(receipt)):
        raise ValueError("historical Attempt has a conflicting ownership annotation.")
    if saved is not None and saved is not receipt and not _same_json_record(saved, receipt):
        raise ValueError("historical Attempt has a conflicting supersession receipt.")
    return annotation is not None and saved is not None


def supersession_operation_id(task_id: str, attempt_id: str, fencing_token: int, source_revision: int) -> str:
    """Build the stable operation identity for one exact supersession request."""
    identity = {
        "task_id": task_id,
        "attempt_id": attempt_id,
        "fencing_token": fencing_token,
        "source_task_revision": source_revision,
    }
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def supersession_annotation(receipt: dict[str, Any]) -> dict[str, Any]:
    """Build the bounded historical Attempt annotation from its Task receipt."""
    return {
        "operation_id": receipt["operation_id"],
        "task_id": receipt["task_id"],
        "attempt_id": receipt["attempt_id"],
        "attempt_number": receipt["attempt_number"],
        "fencing_token": receipt["fencing_token"],
        "reservation_id": receipt["reservation_id"],
        "old_machine": receipt["old_machine"],
        "timestamp": receipt["timestamp"],
    }


def supersession_target_state(receipt: Mapping[str, Any]) -> Literal["queued", "cancelled"]:
    """Return the committed supersession target state, defaulting legacy receipts to ``queued``."""
    target = receipt.get("target_state")
    if target is None or target == "queued":
        return "queued"
    if target == "cancelled":
        return "cancelled"
    raise ValueError("Task has a malformed attempt supersession receipt.")


def validate_supersession_receipt(
    task_id: str, requested_attempt_id: str, receipt: dict[str, Any] | None
) -> dict[str, Any] | None:
    """Return a valid replay receipt for the requested old Attempt, if present."""
    if receipt is None:
        return None
    if not isinstance(receipt, dict):
        raise ValueError("Task has a malformed attempt supersession receipt.")
    if receipt.get("attempt_id") != requested_attempt_id:
        return None
    required = {
        "operation_id",
        "task_id",
        "operator_machine",
        "timestamp",
        "source_task_revision",
        "old_machine",
        "attempt_id",
        "attempt_number",
        "fencing_token",
        "reservation_id",
        "last_observation",
        "observation_uncertain",
        "duplicate_risk_acknowledged",
        "terminate_old_process",
    }
    if not required.issubset(receipt):
        raise ValueError("Task has a malformed attempt supersession receipt.")
    if (
        receipt.get("task_id") != task_id
        or receipt.get("attempt_id") != requested_attempt_id
        or type(receipt.get("source_task_revision")) is not int
        or receipt["source_task_revision"] < 0
        or type(receipt.get("attempt_number")) is not int
        or receipt["attempt_number"] < 1
        or type(receipt.get("fencing_token")) is not int
        or receipt["fencing_token"] < 1
        or type(receipt.get("observation_uncertain")) is not bool
        or receipt.get("duplicate_risk_acknowledged") is not True
        or receipt.get("terminate_old_process") is not False
        or not isinstance(receipt.get("last_observation"), dict)
        or not isinstance(receipt.get("timestamp"), str)
        or not receipt["timestamp"]
        or ("target_state" in receipt and receipt["target_state"] not in {"queued", "cancelled"})
    ):
        raise ValueError("Task has a malformed attempt supersession receipt.")
    timestamp = receipt["timestamp"]
    if (
        len(timestamp) < 10
        or timestamp[4] != "-"
        or timestamp[7] != "-"
        or not timestamp[:4].isdigit()
        or not timestamp[5:7].isdigit()
        or not timestamp[8:10].isdigit()
    ):
        raise ValueError("supersession receipt timestamp is malformed.")
    try:
        validate_identifier(receipt["operation_id"], "supersession operation_id")
        validate_identifier(receipt["operator_machine"], "supersession operator machine")
        validate_identifier(receipt["old_machine"], "supersession old machine")
        validate_identifier(receipt["reservation_id"], "supersession reservation_id")
    except (TypeError, ValueError) as exc:
        raise ValueError("Task has a malformed attempt supersession receipt.") from exc
    if receipt["operation_id"] != supersession_operation_id(
        task_id,
        requested_attempt_id,
        receipt["fencing_token"],
        receipt["source_task_revision"],
    ):
        raise ValueError("Task has a conflicting attempt supersession operation ID.")
    return receipt


def resolve_supersession_receipt(
    root: Path, task_id: str, attempt_id: str, receipt: dict[str, Any] | None
) -> dict[str, Any] | None:
    """Resolve a named operation on the current Task and verify its original operation identity."""
    original_id = task_id
    if isinstance(receipt, dict) and receipt.get("attempt_id") == attempt_id and receipt.get("task_id") != task_id:
        original_id = validate_identifier(receipt.get("task_id"), "supersession Task ID")
        try:
            mapping = read_json(root / "upgrades/task-id-v140/rename_map.json")
        except FileNotFoundError:
            mapping = {}
        if mapping.get(original_id) != task_id:
            raise ValueError("supersession receipt belongs to another Task.")
    return validate_supersession_receipt(original_id, attempt_id, receipt)


def inspect_supersession_event(root: Path, receipt: dict[str, Any]) -> tuple[Path, dict[str, Any], bool]:
    """Resolve the original audit target, rejecting a conflicting event before replay or cutover."""
    timestamp = receipt["timestamp"]
    operation_id = receipt["operation_id"]
    path = shared_paths(root)["events"] / timestamp[:10] / f"{operation_id}.json"
    details = {
        "operation_id": operation_id,
        "attempt_id": receipt["attempt_id"],
        "attempt_number": receipt["attempt_number"],
        "fencing_token": receipt["fencing_token"],
        "reservation_id": receipt["reservation_id"],
        "old_machine": receipt["old_machine"],
        "operator_machine": receipt["operator_machine"],
        "operator": receipt["operator_machine"],
        "source_task_revision": receipt["source_task_revision"],
        "timestamp": timestamp,
        "duplicate_execution_risk": True,
        "duplicate_risk_acknowledged": True,
        "terminate_old_process": False,
    }
    event_type = (
        "attempt_superseded_by_cancel"
        if supersession_target_state(receipt) == "cancelled"
        else "attempt_superseded_by_retry"
    )
    event = {
        "event_id": operation_id,
        "event_type": event_type,
        "task_id": receipt["task_id"],
        "machine_name": receipt["operator_machine"],
        "timestamp": timestamp,
        "details": details,
    }
    try:
        existing = read_json(path)
    except FileNotFoundError:
        return path, event, False
    if not _same_json_record({key: existing.get(key) for key in event}, event):
        raise ValueError(f"supersession audit event conflicts with the committed receipt at {path}.")
    return path, event, True


def has_superseded_ownership(root: Path, task: TaskRecord, attempt: AttemptRecord) -> bool:
    """Prove historical ownership supersession from committed shared receipts, never age."""
    receipt = task.attempt_control.get("last_supersession")
    has_task_receipt = isinstance(receipt, dict) and receipt.get("attempt_id") == attempt.attempt_id
    if not has_task_receipt:
        if not isinstance(attempt.authorization, dict):
            return False
        receipt = attempt.authorization.get("supersession_receipt")
    try:
        resolved = resolve_supersession_receipt(root, task.task_id, attempt.attempt_id, receipt)
        if resolved is None:
            return False
        # Task-first commit can precede the annotation. Conflicting evidence
        # cannot establish detached ownership even in that crash window.
        if not has_supersession_annotation(attempt, task.task_id, resolved) and not has_task_receipt:
            return False
    except ValueError:
        return False
    return (
        task.attempt_control.get("current_attempt_id") != attempt.attempt_id
        and (task.claim_control.get("active_claim") or {}).get("attempt_id") != attempt.attempt_id
        and task.claim_control.get("fencing_epoch", 0) > attempt.current_fencing_token
    )


def is_attempt_superseded_by_cancel(root: Path, task: TaskRecord, attempt: AttemptRecord) -> bool:
    """Return whether ``attempt`` is the exact Attempt superseded by the Task's committed cancel supersession."""
    if task.state.get("projection") != "cancelled":
        return False
    receipt = task.attempt_control.get("last_supersession")
    if not isinstance(receipt, dict) or receipt.get("attempt_id") != attempt.attempt_id:
        return False
    if supersession_target_state(receipt) != "cancelled":
        return False
    return has_superseded_ownership(root, task, attempt)


def is_attempt_detached_from_task(root: Path, task: TaskRecord, attempt: AttemptRecord) -> bool:
    """Return whether a non-terminal Attempt is durably detached from Task authority."""
    fencing_epoch = task.claim_control.get("fencing_epoch")
    current_attempt_number = task.attempt_control.get("current_attempt_number")
    if attempt.phase == "orphaned" and (
        task.claim_control.get("active_claim") is None
        and task.attempt_control.get("current_attempt_id") != attempt.attempt_id
        and type(fencing_epoch) is int
        and type(attempt.current_fencing_token) is int
        and fencing_epoch > attempt.current_fencing_token
        and (
            task.state.get("reason") in {"cancelled_by_user", "orphan_superseded_by_retry"}
            or (
                type(current_attempt_number) is int
                and type(attempt.attempt_number) is int
                and current_attempt_number > attempt.attempt_number
            )
        )
    ):
        return True
    return has_superseded_ownership(root, task, attempt)
