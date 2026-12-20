"""Pure, I/O-free claim, attempt, fencing, and process-identity invariants."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime, timedelta, timezone
from typing import Any

from ..runtime.durable_ownership import process_identity_matches as process_identity_matches
from ..runtime.records import AUTHORITY_MODES, AttemptRecord, TaskRecord, validate_identifier

PROCESS_IDENTITY_FIELDS = (
    "wrapper_pid",
    "wrapper_start_time_ticks",
    "process_group_id",
    "process_group_start_time_ticks",
)
LAUNCH_CLAIM_IDENTITY_FIELDS = frozenset({"task_id", "attempt_id", "attempt_number", "fencing_token", "reservation_id"})
TERMINAL_PROJECTIONS = frozenset({"succeeded", "failed", "cancelled"})
_ACTIVE_ATTEMPT_PHASES = frozenset({"claimed", "starting", "running"})


def valid_utc_timestamp(value: object) -> bool:
    """Return whether *value* is a bounded ISO-8601 UTC timestamp string."""
    if not isinstance(value, str) or not value or len(value) > 40:
        return False
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
    except ValueError:
        return False
    return parsed.tzinfo is not None and parsed.utcoffset() == timedelta(0)


def bounded_lease_is_current(
    claim: Mapping[str, Any],
    attempt: AttemptRecord,
    *,
    now_utc: datetime | None = None,
) -> bool:
    """Return whether a bounded lease has a matching, unexpired holder-safe deadline."""
    claim_expiry = claim.get("lease_expires_at")
    attempt_expiry = attempt.lease.get("expires_at")
    if claim_expiry != attempt_expiry or not valid_utc_timestamp(claim_expiry):
        return False
    holder_bound = claim.get("clock_error_bound_seconds")
    if type(holder_bound) not in {int, float} or holder_bound < 0 or not float(holder_bound) < float("inf"):
        return False
    try:
        expires_at = datetime.fromisoformat(
            claim_expiry[:-1] + "+00:00" if claim_expiry.endswith("Z") else claim_expiry
        )
    except ValueError:
        return False
    reference = datetime.now(timezone.utc) if now_utc is None else now_utc
    return expires_at - timedelta(seconds=float(holder_bound)) > reference


def process_identity_fields_match(
    attempt: AttemptRecord,
    process_identity: Mapping[str, Any],
    *,
    fields: tuple[str, ...] | None = None,
) -> bool:
    """Return whether *attempt.process* matches *process_identity* on *fields* (or all provided keys)."""
    if not isinstance(process_identity, Mapping):
        return False
    target_fields = process_identity.keys() if fields is None else fields
    return all(attempt.process.get(field) == process_identity.get(field) for field in target_fields)


def validate_launch_claim_identity(claim_identity: object) -> dict[str, Any]:
    """Validate and return a normalized launch-authorization claim identity dict."""
    if not isinstance(claim_identity, Mapping) or set(claim_identity) != LAUNCH_CLAIM_IDENTITY_FIELDS:
        raise ValueError("launch authorization identity has missing or unknown fields.")
    identity = dict(claim_identity)
    for field in ("task_id", "attempt_id", "reservation_id"):
        validate_identifier(identity[field], f"claim_identity.{field}")
    for field in ("attempt_number", "fencing_token"):
        if type(identity[field]) is not int or identity[field] < 1:
            raise ValueError(f"claim_identity.{field} must be a positive integer.")
    if identity["attempt_id"] != f"{identity['task_id']}-attempt-{identity['attempt_number']}":
        raise ValueError("launch authorization attempt identity is inconsistent.")
    return identity


def claim_matches_attempt_identity(
    task: TaskRecord,
    claim: Mapping[str, Any],
    *,
    attempt_id: str,
    fencing_token: int,
    machine_name: str,
    task_id: str | None = None,
    attempt_number: int | None = None,
    reservation_id: str | None = None,
    require_reservation_id: bool = False,
) -> bool:
    """Return whether *task* and its active *claim* match the expected attempt & fencing identity."""
    if task_id is not None and task.task_id != task_id:
        return False
    if task.attempt_control.get("current_attempt_id") != attempt_id:
        return False
    if attempt_number is not None and (
        task.attempt_control.get("current_attempt_number") != attempt_number
        or claim.get("attempt_number") != attempt_number
    ):
        return False
    if (
        claim.get("attempt_id") != attempt_id
        or claim.get("fencing_token") != fencing_token
        or claim.get("machine_name") != machine_name
    ):
        return False
    if require_reservation_id and claim.get("reservation_id") != reservation_id:
        return False
    return True


def attempt_matches_identity(
    attempt: AttemptRecord,
    *,
    task_id: str,
    attempt_id: str,
    attempt_number: int,
    fencing_token: int,
    machine_name: str,
    reservation_id: str | None = None,
    require_reservation_id: bool = False,
) -> bool:
    """Return whether *attempt* matches the exact task, attempt, fencing token, and machine."""
    if (
        attempt.task_id != task_id
        or attempt.attempt_number != attempt_number
        or attempt.attempt_id != attempt_id
        or attempt.current_fencing_token != fencing_token
        or attempt.machine_name != machine_name
    ):
        return False
    if require_reservation_id and attempt.reservation_id != reservation_id:
        return False
    return True


def has_valid_authority_mode(claim: Mapping[str, Any], attempt: AttemptRecord) -> bool:
    """Return whether *claim* and *attempt* agree on a recognized authority mode."""
    mode = claim.get("authority_mode")
    return mode in AUTHORITY_MODES and attempt.authority_mode == mode


def has_termination_request(
    task: TaskRecord,
    claim: Mapping[str, Any],
    attempt: AttemptRecord,
) -> bool:
    """Return whether cancellation or termination has been requested for the active attempt."""
    return (
        task.control.get("terminate_running") is True
        or task.control.get("cancellation_requested_at") is not None
        or claim.get("termination_decision_id") is not None
        or attempt.termination.get("requested_at") is not None
        or attempt.termination.get("requested_by_operation_id") is not None
    )


def is_cleanup_pending_on_task(task: TaskRecord) -> bool:
    """Return whether a task has in-progress cleanup metadata."""
    return bool(task.control.get("cleanup_operation_id") or task.control.get("cleanup_state"))


def is_terminal_task_attempt_pair(
    task: TaskRecord,
    attempt: AttemptRecord,
    attempt_number: int,
    *,
    require_matching_termination_result: bool = False,
) -> bool:
    """Return whether *task* and *attempt* form a settled terminal pair for *attempt_number*."""
    projection = task.state.get("projection")
    if projection not in TERMINAL_PROJECTIONS:
        return False
    if (
        task.attempt_control.get("current_attempt_id") is not None
        or task.attempt_control.get("current_attempt_number") != attempt_number
        or bool(task.claim_control.get("active_claim"))
        or attempt.phase != projection
        or task.state.get("reason") != attempt.result.get("reason")
    ):
        return False
    if require_matching_termination_result and task.control.get("termination_result") != attempt.termination.get(
        "result"
    ):
        return False
    return True


def claim_matches_launch_envelope(
    claim: object,
    *,
    attempt_id: str,
    fencing_token: int,
    launch_id: str,
    machine_name: str,
) -> bool:
    """Return whether *claim* authorizes launch for the given attempt, token, launch_id, and machine."""
    return (
        isinstance(claim, Mapping)
        and claim.get("attempt_id") == attempt_id
        and claim.get("fencing_token") == fencing_token
        and claim.get("launch_id") == launch_id
        and claim.get("machine_name") == machine_name
        and claim.get("launch_state") == "starting"
    )


def offer_matches_claim_candidate(
    candidate: Mapping[str, Any],
    offer: Mapping[str, Any],
    *,
    project_id: str,
    shared_root: str,
    registration_generation: str,
    admission_role: str,
) -> bool:
    """Return whether a local reservation *offer* matches the observed claim *candidate*."""
    task_id = candidate.get("task_id")
    return (
        offer.get("project_id") == project_id
        and offer.get("shared_root") == shared_root
        and offer.get("registration_generation") == registration_generation
        and offer.get("task_id") == task_id
        and offer.get("lane") == candidate.get("lane")
        and offer.get("attempt_id") == candidate.get("attempt_id")
        and offer.get("attempt_number") == candidate.get("attempt_number")
        and offer.get("fencing_token") == candidate.get("fencing_token")
        and offer.get("group_name") == candidate.get("group_name")
        and offer.get("admitted_as_borrow") is (admission_role == "borrow")
        and all(
            offer.get(field) == candidate.get(field)
            for field in (
                "group_dispatch_epoch",
                "group_worker_set_epoch",
                "worker_state_epoch",
                "worker_scheduling_role",
                "gpu_limit_gpus",
            )
        )
        and isinstance(offer.get("reservation_id"), str)
    )


def validate_current_attempt_identity(
    task: TaskRecord,
    attempt: AttemptRecord,
    *,
    current_number: int,
    is_superseded: bool | Callable[[], bool] = False,
    require_claimed_reservation_match: bool = False,
) -> tuple[bool, str | None]:
    """Validate post-load current-attempt identity against Task truth."""
    projection, current_id = task.state.get("projection"), task.attempt_control.get("current_attempt_id")
    n = attempt.attempt_number
    if attempt.task_id != task.task_id or type(n) is not int or n < 1 or n != current_number:
        return False, "attempt_identity_mismatch"
    if current_id is not None and attempt.attempt_id != current_id:
        return False, "attempt_id_mismatch"
    if projection == "running":
        c = task.claim_control.get("active_claim") or {}
        claim_ok = (
            current_id is not None
            and attempt.phase in _ACTIVE_ATTEMPT_PHASES
            and (c.get("attempt_id"), c.get("attempt_number"), c.get("fencing_token"), c.get("machine_name"))
            == (attempt.attempt_id, n, attempt.current_fencing_token, attempt.machine_name)
            and (
                not require_claimed_reservation_match
                or attempt.phase != "claimed"
                or c.get("reservation_id") == attempt.reservation_id
            )
        )
        return (True, None) if claim_ok else (False, "active_claim_attempt_mismatch")
    if projection in TERMINAL_PROJECTIONS:
        if attempt.phase != projection:
            if projection == "cancelled" and (is_superseded() if callable(is_superseded) else is_superseded):
                return True, "superseded_terminal"
            return False, "terminal_phase_mismatch"
        return True, None
    if (
        projection == "queued" or (projection == "blocked" and current_id is not None)
    ) and attempt.phase in _ACTIVE_ATTEMPT_PHASES:
        return True, None
    return False, "identity_mismatch"


__all__ = [
    "LAUNCH_CLAIM_IDENTITY_FIELDS",
    "PROCESS_IDENTITY_FIELDS",
    "TERMINAL_PROJECTIONS",
    "attempt_matches_identity",
    "bounded_lease_is_current",
    "claim_matches_attempt_identity",
    "claim_matches_launch_envelope",
    "has_termination_request",
    "has_valid_authority_mode",
    "is_cleanup_pending_on_task",
    "is_terminal_task_attempt_pair",
    "offer_matches_claim_candidate",
    "process_identity_fields_match",
    "process_identity_matches",
    "valid_utc_timestamp",
    "validate_current_attempt_identity",
    "validate_launch_claim_identity",
]
