"""Project-scoped durable maintenance shared by qexp agents."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .config_types import RootConfig
from .events import flush_local_events
from .runtime.paths import attempt_path
from .runtime.records import AttemptRecord
from .runtime.resources.reservations import (
    ReservationIdentity,
    active_reservations,
    release_if_matches,
    retag_if_matches,
)
from .runtime.store import read_json
from .runtime.tasks import load_task
from .runtime.work_budget import diagnostic_span


@dataclass(frozen=True, slots=True)
class ReservationReconciliation:
    """Outcome of inspecting or reconciling one exact machine reservation."""

    outcome: Literal["retained", "prelaunch_retained", "recovered", "retag", "release", "isolated"]
    reason: Literal["task_missing", "claim_missing", "lease_expired_before_launch"] | None = None
    attempt_id: str | None = None
    fencing_token: int | None = None


def classify_reservation(
    cfg: RootConfig,
    identity: ReservationIdentity,
) -> ReservationReconciliation:
    """Classify an exact reservation using Project truth without local effects."""
    try:
        task = load_task(cfg, identity.task_id)
    except FileNotFoundError:
        return ReservationReconciliation("release", reason="task_missing")

    claim = task.claim_control.get("active_claim")
    if not isinstance(claim, dict):
        if task.state.get("projection") == "blocked":
            return ReservationReconciliation("isolated")
        return ReservationReconciliation("release", reason="claim_missing")

    reservation_id = claim.get("reservation_id")
    attempt_id = claim.get("attempt_id")
    fencing_token = claim.get("fencing_token")
    if (
        reservation_id == identity.reservation_id
        and attempt_id == identity.attempt_id
        and fencing_token == identity.fencing_token
    ):
        return ReservationReconciliation("retained")
    if task.state.get("projection") == "blocked":
        return ReservationReconciliation("isolated")

    current_number = task.attempt_control.get("current_attempt_number")
    if (
        reservation_id == identity.reservation_id
        and attempt_id == identity.attempt_id
        and isinstance(fencing_token, int)
        and not isinstance(fencing_token, bool)
        and fencing_token > identity.fencing_token
        and isinstance(current_number, int)
        and not isinstance(current_number, bool)
        and current_number > 0
    ):
        attempt_file = attempt_path(cfg.shared_root, task.task_id, current_number)
        try:
            attempt = AttemptRecord.from_dict(read_json(attempt_file))
        except FileNotFoundError:
            return ReservationReconciliation("isolated")
        if (
            attempt.task_id == identity.task_id
            and attempt.attempt_id == identity.attempt_id
            and attempt.attempt_number == current_number
            and attempt.reservation_id == identity.reservation_id
            and attempt.current_fencing_token == fencing_token
        ):
            return ReservationReconciliation(
                "retag",
                attempt_id=attempt.attempt_id,
                fencing_token=fencing_token,
            )
        return ReservationReconciliation("isolated")

    malformed_claim = (
        not isinstance(reservation_id, str)
        or not isinstance(attempt_id, str)
        or not isinstance(fencing_token, int)
        or isinstance(fencing_token, bool)
        or fencing_token <= 0
    )
    if malformed_claim:
        return ReservationReconciliation("isolated")
    return ReservationReconciliation("release", reason="claim_missing")


def advance_reservation_reconciliation(
    cfg: RootConfig,
    identity: ReservationIdentity,
    *,
    reservation_runtime_root: Path,
    runtime_id: str,
    before_mutation: Callable[[], None] | None = None,
) -> ReservationReconciliation:
    """Advance pre-launch expiry and return any legacy reservation classification."""
    from .prelaunch_recovery import reconcile_prelaunch

    # Observe generic cleanup first. A claim that expires concurrently can
    # then only be cleaned up through its recorded pre-launch transition.
    classification = classify_reservation(cfg, identity)
    result = reconcile_prelaunch(
        cfg,
        identity,
        runtime_root=reservation_runtime_root,
        runtime_id=runtime_id,
        apply=True,
        before_shared_mutation=before_mutation,
        defer_machine_release=True,
    )
    reason = result["reason"]
    if result["project_outcome"] in {"requeued", "already_requeued"}:
        if result["machine_outcome"] == "release_pending":
            return ReservationReconciliation("release", reason="lease_expired_before_launch")
        if result["machine_outcome"] == "already_released":
            return ReservationReconciliation("recovered")
        return ReservationReconciliation("isolated")
    if reason == "not_prelaunch":
        if classification.outcome == "retained":
            return ReservationReconciliation("prelaunch_retained")
        return classification
    if reason == "launch_authorized":
        return ReservationReconciliation("retained")
    if result["project_outcome"] == "retained" and classification.outcome == "retained":
        return ReservationReconciliation("prelaunch_retained")
    return ReservationReconciliation("isolated")


def maintain_project(
    cfg: RootConfig,
    *,
    reservation_runtime_root: Path | None = None,
    project_id: str | None = None,
    should_reconcile_reservations: bool = True,
) -> None:
    """Converge one project's durable state before its next dispatch attempt."""
    with diagnostic_span("maintain_project"):
        reservation_root = reservation_runtime_root or cfg.runtime_root
        if project_id is None and reservation_root != cfg.runtime_root:
            raise ValueError("a shared reservation runtime requires a project_id.")
        flush_local_events(cfg)
        if should_reconcile_reservations:
            reconcile_project_reservations(
                cfg,
                reservation_runtime_root=reservation_root,
                project_id=project_id,
            )


def reconcile_project_reservations(
    cfg: RootConfig,
    *,
    reservation_runtime_root: Path | None = None,
    project_id: str | None = None,
) -> None:
    """Release only this project's stale reservations from its resource backend."""
    reservation_root = reservation_runtime_root or cfg.runtime_root
    if project_id is None and reservation_root != cfg.runtime_root:
        raise ValueError("a shared reservation runtime requires a project_id.")
    for reservation in active_reservations(reservation_root):
        if project_id is not None and reservation.get("project_id") != project_id:
            continue
        reconcile_reservation(cfg, reservation, reservation_runtime_root=reservation_root)


def reconcile_reservation(
    cfg: RootConfig,
    reservation: dict[str, object],
    *,
    reservation_runtime_root: Path,
    runtime_id: str | None = None,
    before_mutation: Callable[[], None] | None = None,
) -> str:
    """Reconcile one snapshotted reservation through an identity-fenced mutation."""
    try:
        identity = ReservationIdentity.from_record(reservation)
    except ValueError:
        return "isolated"
    if runtime_id is None:
        result = classify_reservation(cfg, identity)
    else:
        result = advance_reservation_reconciliation(
            cfg,
            identity,
            reservation_runtime_root=reservation_runtime_root,
            runtime_id=runtime_id,
            before_mutation=before_mutation,
        )
    if result.outcome in {"retained", "prelaunch_retained"}:
        return "retained"
    if result.outcome == "recovered":
        return "released"
    if result.outcome == "isolated":
        return "isolated"
    if before_mutation is not None:
        before_mutation()
    if result.outcome == "retag":
        assert result.attempt_id is not None
        assert result.fencing_token is not None
        is_retagged = retag_if_matches(
            reservation_runtime_root,
            identity,
            result.attempt_id,
            result.fencing_token,
        )
        return "retagged" if is_retagged else "changed"
    assert result.reason is not None
    is_released = release_if_matches(reservation_runtime_root, identity, result.reason)
    return "released" if is_released else "changed"
