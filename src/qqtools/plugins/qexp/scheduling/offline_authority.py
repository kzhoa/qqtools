"""Allowlisted synchronous authority & CLI helpers (offline convergence, cancel, repair)."""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ..config_types import RootConfig
from ..domain.attempt_invariants import (
    attempt_matches_identity,
    bounded_lease_is_current,
    has_valid_authority_mode,
    is_cleanup_pending_on_task,
    process_identity_matches,
)
from ..domain.policies import group_allows
from ..infrastructure.clock import clock_evidence as _clock_evidence
from ..infrastructure.process import terminate_process_group as _terminate_process_group
from ..lifecycle import TerminalTransition, commit_terminal_transition_locked, dispatch_task_lifecycle_hooks_noexcept
from ..prelaunch_recovery import expire_standalone_claim
from ..runtime.attempt_recovery import finalize_orphaned_attempt as _finalize_orphaned_attempt
from ..runtime.attempt_recovery import recover_running_attempt
from ..runtime.authority_lock import authority_locks as authority_locks
from ..runtime.authority_scan import is_path_present
from ..runtime.durable_ownership import OwnershipTransitionConflict
from ..runtime.group_cancellation import has_active_cancellation, reconcile_group_cancel_operations
from ..runtime.group_discovery.changes import record_task_change
from ..runtime.group_namespace import read_group
from ..runtime.lease import (
    AuthorityResolution,
    AuthorityResolutionOutcome,
    LeaseFailureDetails,
    LeaseRenewalOutcome,
    LeaseRenewalResult,
    clock_capability,
    lease_expiry,
    load_lease_policy,
    persist_clock_observation,
)
from ..runtime.operation_store import operation_exists
from ..runtime.paths import attempt_path, local_paths, shared_paths
from ..runtime.process_evidence import inspect_group_identity, inspect_wrapper_identity
from ..runtime.records import AttemptRecord, TaskRecord, utc_now
from ..runtime.resources.cpu_lane import has_active_cpu_reservation, release_cpu
from ..runtime.resources.reservations import ReservationIdentity, release
from ..runtime.store import atomic_replace, iter_json, read_json
from ..runtime.tasks import load_task, save_task
from ..runtime.termination import (
    attempt_control_lock,
    commit_signal,
    decision_path,
    has_termination_authority,
    send_signals,
    update_decision,
)
from ..runtime.work_budget import diagnostic_increment
from .project_io_transitions import _persist_starting_pair_locked


def _reservation_root(cfg: RootConfig, value: Path | None = None) -> Path:
    return value if value is not None else cfg.runtime_root


def _has_local_launch_evidence(cfg: RootConfig, attempt_id: str) -> bool:
    paths = local_paths(cfg.runtime_root)
    return any(
        is_path_present(paths[directory] / f"{attempt_id}.json")
        for directory in ("launch_intents", "registrations", "processes", "observations")
    )


def _has_active_launch_reservation(
    task: TaskRecord,
    claim: dict[str, Any],
    reservation_runtime_root: Path,
) -> bool:
    if not task.spec.is_cpu_only:
        return True
    reservation_id = claim.get("reservation_id")
    attempt_id = claim.get("attempt_id")
    fencing_token = claim.get("fencing_token")
    return (
        isinstance(reservation_id, str)
        and isinstance(attempt_id, str)
        and isinstance(fencing_token, int)
        and has_active_cpu_reservation(
            reservation_runtime_root,
            reservation_id,
            task_id=task.task_id,
            attempt_id=attempt_id,
            fencing_token=fencing_token,
        )
    )


def _release_task_reservation(
    task: TaskRecord, reservation_runtime_root: Path, reservation_id: str, reason: str
) -> None:
    """Release the reservation backend selected by the Task lane."""
    if task.spec.is_cpu_only:
        release_cpu(reservation_runtime_root, reservation_id, reason)
    else:
        release(reservation_runtime_root, reservation_id, reason)


def _cancel_prelaunch_locked(cfg: RootConfig, task: TaskRecord, reason: str, attempt_phases: set[str] | None = None):
    claim = task.claim_control.get("active_claim") or {}
    attempt_id = task.attempt_control.get("current_attempt_id")
    if not attempt_id:
        return None
    return commit_terminal_transition_locked(
        cfg,
        task,
        TerminalTransition(
            task.task_id,
            attempt_id,
            task.attempt_control["current_attempt_number"],
            claim.get("fencing_token", 0),
            "cancelled",
            reason,
            None,
            frozenset({"running"}),
            frozenset(attempt_phases or {"claimed"}),
            "active",
            allow_missing_attempt=True,
        ),
    )


class ConditionalMutationSkipped(RuntimeError):
    """Raised when a locked pre-mutation check detects state changed since preview."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def cancel_task(
    cfg: RootConfig,
    task_id: str,
    *,
    terminate_running: bool = True,
    reservation_runtime_root: Path | None = None,
    expected_check: Any = None,
) -> TaskRecord:
    reservation_runtime_root = _reservation_root(cfg, reservation_runtime_root)
    task = load_task(cfg, task_id)
    cancel_result = None
    with authority_locks(cfg, task):
        task = load_task(cfg, task_id)
        if expected_check is not None:
            skip_reason = expected_check(task)
            if skip_reason is not None:
                raise ConditionalMutationSkipped(skip_reason)
        if is_cleanup_pending_on_task(task) or operation_exists(cfg, "cleanup", task_id):
            raise ValueError(f"Task {task_id!r} is being cleaned and cannot be cancelled.")
        if task.state["projection"] in {"succeeded", "failed", "cancelled"}:
            return task
        claim = task.claim_control.get("active_claim") or {}
        from ..runtime.admission_contexts import LockedMutationContext, WriteHandle
        from ..runtime.mutation_contracts import PublicationOutcome, TaskTransitionKind, TruthOutcome
        from ..runtime.mutation_coordinator import MutationCoordinator, TruthWriteStep
        from ..runtime.ready_v3 import task_is_ready_v3_indexable
        from ..runtime.scheduling_mutations import retire_task_scheduling

        pre_cancel = TaskRecord.from_dict(task.to_dict())
        has_saved_task = False
        task.control.update(
            {
                "cancellation_requested_at": utc_now(),
                "terminate_running": terminate_running,
                "requested_by": cfg.machine_name,
            }
        )
        # Prelaunch cancellation has its own terminal recovery owner. An outer
        # task_cancel record would block that owner at the ordered journal head.
        if claim and claim.get("launch_state") == "claimed":
            cancel_result = _cancel_prelaunch_locked(cfg, task, "cancelled_before_launch")
            has_saved_task = cancel_result is not None and cancel_result.outcome == "committed"
            result_task = load_task(cfg, task_id) if cancel_result is None else None
        else:
            result_task = None
        if not has_saved_task:
            with record_task_change(
                cfg,
                task,
                "task_cancel",
                details={"terminate_running": terminate_running, "expected_effect": "task_cancel"},
            ):
                if not claim and task.state["projection"] == "queued":
                    task.state.update({"projection": "cancelled", "reason": "cancelled_by_user"})
                    retire_task_scheduling(task)
                task.meta["revision"] += 1
                task.meta["updated_at"] = utc_now()
                if task_is_ready_v3_indexable(pre_cancel) or task.state["projection"] == "cancelled":
                    handle = WriteHandle(cfg)
                    locked_ctx = LockedMutationContext(cfg, lock_scope=(f"task:{task.task_id}",))
                    coordinator = MutationCoordinator(cfg)
                    plan = coordinator.plan_transition(
                        handle,
                        TaskTransitionKind.QUEUED_CANCELLATION,
                        previous_tasks=[pre_cancel],
                        current_tasks=[task],
                        expected_ready_gen={task.task_id: pre_cancel.ready_generation},
                    )
                    prepared = coordinator.prepare_locked(
                        locked_ctx,
                        plan,
                        before_tasks=[pre_cancel],
                        planned_after_tasks=[task],
                    )
                    truth_result = None
                    publication_result = None
                    clear_error = None
                    commit_started = False
                    try:
                        commit_started = True
                        truth_result = coordinator.commit_truth(
                            locked_ctx,
                            prepared,
                            write_steps=[TruthWriteStep("save_task", lambda: save_task(cfg, task))],
                        )
                        publication_result = coordinator.publish_locked(locked_ctx, prepared, truth_result)
                    finally:
                        if truth_result is None:
                            coordinator.clear_intent(
                                locked_ctx,
                                prepared.op_id,
                                (
                                    TruthOutcome.OUTCOME_UNKNOWN
                                    if commit_started
                                    else TruthOutcome.DEFINITELY_NOT_COMMITTED
                                ),
                                PublicationOutcome.UNKNOWN if commit_started else PublicationOutcome.NOT_PUBLISHED,
                            )
                        else:
                            if publication_result is not None:
                                pub_outcome = publication_result.outcome
                            elif truth_result.outcome is TruthOutcome.DEFINITELY_NOT_COMMITTED:
                                pub_outcome = PublicationOutcome.NOT_PUBLISHED
                            else:
                                pub_outcome = PublicationOutcome.UNKNOWN
                            _cleared, clear_error = coordinator.clear_intent(
                                locked_ctx,
                                prepared.op_id,
                                truth_result.outcome,
                                pub_outcome,
                            )
                    if truth_result.error is not None:
                        raise truth_result.error
                    if publication_result is not None and publication_result.error is not None:
                        raise publication_result.error
                    if clear_error is not None:
                        raise clear_error
                else:
                    save_task(cfg, task)
            pre_gather = pre_cancel.gather_state
            if isinstance(pre_gather, dict) and task.gather_state is None:
                from ..runtime.gather import unlink_gather_slot_if_matches
                from ..runtime.locks import gather_slot_lock

                target_machine = pre_gather.get("target_machine")
                gather_id = pre_gather.get("gather_id")
                generation = pre_gather.get("generation")
                if (
                    isinstance(target_machine, str)
                    and isinstance(gather_id, str)
                    and type(generation) is int
                    and generation >= 1
                ):
                    with gather_slot_lock(cfg.shared_root, target_machine):
                        unlink_gather_slot_if_matches(
                            cfg.shared_root,
                            target_machine,
                            gather_id=gather_id,
                            generation=generation,
                            task_id=task.task_id,
                        )
    if cancel_result is not None:
        if cancel_result.reservation_id and cancel_result.reservation_machine_name == cfg.machine_name:
            _release_task_reservation(
                task,
                reservation_runtime_root,
                cancel_result.reservation_id,
                cancel_result.reason or "cancelled_before_launch",
            )
        if cancel_result.event:
            dispatch_task_lifecycle_hooks_noexcept(cfg, cancel_result.event)
        return load_task(cfg, task_id)
    return result_task or load_task(cfg, task_id)


def resume_starting_attempt(
    cfg: RootConfig,
    task_id: str,
    *,
    reservation_runtime_root: Path | None = None,
    expected_reservation: ReservationIdentity | None = None,
) -> AttemptRecord | None:
    reservation_runtime_root = _reservation_root(cfg, reservation_runtime_root)
    task = load_task(cfg, task_id)
    if task.task_id != task_id:
        return None
    cancel_result = None
    with authority_locks(cfg, task):
        task = load_task(cfg, task_id)
        if task.task_id != task_id:
            return None
        claim = task.claim_control.get("active_claim") or {}
        attempt_id = claim.get("attempt_id")
        attempt_number = task.attempt_control.get("current_attempt_number")
        fencing_token = claim.get("fencing_token")
        if (
            task.state.get("projection") != "running"
            or claim.get("machine_name") != cfg.machine_name
            or claim.get("launch_state") not in {"claimed", "starting"}
            or not isinstance(attempt_id, str)
            or type(attempt_number) is not int
            or not isinstance(fencing_token, int)
            or _has_local_launch_evidence(cfg, attempt_id)
        ):
            return None
        if expected_reservation is not None and (
            expected_reservation.task_id != task_id
            or expected_reservation.attempt_id != attempt_id
            or expected_reservation.fencing_token != fencing_token
            or expected_reservation.reservation_id != claim.get("reservation_id")
        ):
            return None
        try:
            attempt = AttemptRecord.from_dict(read_json(attempt_path(cfg.shared_root, task_id, attempt_number)))
        except (FileNotFoundError, KeyError, ValueError):
            return None
        if (
            not attempt_matches_identity(
                attempt,
                task_id=task_id,
                attempt_id=attempt_id,
                attempt_number=attempt_number,
                fencing_token=fencing_token,
                machine_name=cfg.machine_name,
            )
            or type(attempt.attempt_number) is not int
            or attempt.phase not in {"claimed", "starting"}
            or not isinstance(attempt.authorization, dict)
        ):
            return None

        # A Task-first authorization may have reached durable storage while
        # the companion Attempt write was interrupted.  Replay that exact
        # receipt before evaluating ordinary mode/gate state; this is the
        # only path allowed to repair the stranded Attempt projection.
        if claim.get("launch_state") == "starting":
            try:
                _persist_starting_pair_locked(
                    cfg,
                    task,
                    attempt,
                    launch_id=claim.get("launch_id"),
                    authorized_at=claim.get("launch_authorized_at"),
                    launch_handoff_timeout_seconds=claim.get("launch_handoff_timeout_seconds"),
                )
            except (OwnershipTransitionConflict, TypeError, ValueError):
                return None
            claim = task.claim_control.get("active_claim") or {}
        launch_id = claim.get("launch_id")
        has_committed_authorization = (
            claim.get("launch_state") == "starting"
            and attempt.phase == "starting"
            and attempt.authority_mode == "holder_bound"
            and isinstance(launch_id, str)
            and bool(launch_id)
            and attempt.authorization.get("launch_id") == launch_id
        )
        if task.control.get("cancellation_requested_at") and (
            not has_committed_authorization or task.control.get("terminate_running")
        ):
            cancel_result = _cancel_prelaunch_locked(cfg, task, "cancelled_before_launch", {"claimed", "starting"})
        elif is_cleanup_pending_on_task(task):
            return None
        elif operation_exists(cfg, "cleanup", task.task_id):
            return None
        elif not _has_active_launch_reservation(task, claim, reservation_runtime_root):
            cancel_result = _cancel_prelaunch_locked(cfg, task, "launch_reservation_lost", {"claimed", "starting"})
        else:
            if task.group_name:
                group = read_group(cfg.shared_root, task.group_name)
                if has_active_cancellation(cfg, task, group, include_default=not has_committed_authorization):
                    cancel_result = _cancel_prelaunch_locked(
                        cfg, task, "group_cancelled_before_launch", {"claimed", "starting"}
                    )
                elif not has_committed_authorization and not group_allows(group, task, cfg.machine_name):
                    cancel_result = _cancel_prelaunch_locked(
                        cfg, task, "worker_or_dispatch_changed", {"claimed", "starting"}
                    )
            if cancel_result is None:
                if not (claim.get("authority_mode") != "bounded_lease" or clock_capability(cfg).is_healthy):
                    return None
                if claim.get("authority_mode") == "bounded_lease" and not bounded_lease_is_current(claim, attempt):
                    return None
                launch_id = launch_id if has_committed_authorization else uuid.uuid4().hex
                authorized_at = claim.get("launch_authorized_at") if has_committed_authorization else utc_now()
                change_context = (
                    nullcontext()
                    if has_committed_authorization
                    else record_task_change(
                        cfg,
                        task,
                        "launch",
                        details={
                            "attempt_id": attempt_id,
                            "attempt_number": attempt_number,
                            "fencing_token": fencing_token,
                            "launch_id": launch_id,
                        },
                    )
                )
                with change_context:
                    _persist_starting_pair_locked(
                        cfg,
                        task,
                        attempt,
                        launch_id=launch_id,
                        authorized_at=authorized_at,
                        launch_handoff_timeout_seconds=claim.get("launch_handoff_timeout_seconds"),
                    )
                return attempt
    if cancel_result is not None:
        if cancel_result.reservation_id and cancel_result.reservation_machine_name == cfg.machine_name:
            _release_task_reservation(
                task,
                reservation_runtime_root,
                cancel_result.reservation_id,
                cancel_result.reason or "cancelled_before_launch",
            )
        if cancel_result.event:
            dispatch_task_lifecycle_hooks_noexcept(cfg, cancel_result.event)
    return None


def renew_attempt_lease(
    cfg: RootConfig,
    task_id: str,
    attempt_id: str,
    fencing_token: int,
    lease_seconds: int | None = None,
    *,
    process_identity: Mapping[str, Any] | None = None,
) -> LeaseRenewalResult:
    """Renew an Attempt lease without collapsing errors into fencing decisions."""
    try:
        policy = load_lease_policy(cfg)
        task = load_task(cfg, task_id)
        with authority_locks(cfg, task):
            task = load_task(cfg, task_id)
            claim = task.claim_control.get("active_claim") or {}
            if claim.get("machine_name") != cfg.machine_name:
                return LeaseRenewalResult(
                    LeaseRenewalOutcome.AUTHORITY_CHANGED, attempt_id, observed_token=claim.get("fencing_token")
                )
            if claim.get("attempt_id") != attempt_id:
                if task.state.get("projection") == "blocked":
                    return LeaseRenewalResult(LeaseRenewalOutcome.ORPHANED_RECOVERY_REQUIRED, attempt_id)
                return LeaseRenewalResult(
                    LeaseRenewalOutcome.AUTHORITY_CHANGED, attempt_id, observed_token=claim.get("fencing_token")
                )
            if claim.get("fencing_token") != fencing_token:
                return LeaseRenewalResult(
                    LeaseRenewalOutcome.AUTHORITY_CHANGED, attempt_id, observed_token=claim.get("fencing_token")
                )
            path = attempt_path(cfg.shared_root, task_id, task.attempt_control["current_attempt_number"])
            attempt = AttemptRecord.from_dict(read_json(path))
            if attempt.current_fencing_token != fencing_token:
                return LeaseRenewalResult(
                    LeaseRenewalOutcome.AUTHORITY_CHANGED, attempt_id, observed_token=attempt.current_fencing_token
                )
            if not has_valid_authority_mode(claim, attempt) and claim.get("authority_mode") != attempt.authority_mode:
                return LeaseRenewalResult(LeaseRenewalOutcome.AUTHORITY_CHANGED, attempt_id)
            if claim.get("authority_mode") != attempt.authority_mode:
                return LeaseRenewalResult(LeaseRenewalOutcome.AUTHORITY_CHANGED, attempt_id)
            if task.control.get("terminate_running"):
                if process_identity is not None and not process_identity_matches(attempt, process_identity):
                    return LeaseRenewalResult(LeaseRenewalOutcome.AUTHORITY_CHANGED, attempt_id)
                return LeaseRenewalResult(LeaseRenewalOutcome.TERMINATION_REQUESTED, attempt_id)
            if claim.get("termination_decision_id"):
                # The committed stop must be reconciled with its exact local decision.
                return LeaseRenewalResult(LeaseRenewalOutcome.AUTHORITY_CHANGED, attempt_id)
            if attempt.authority_mode == "holder_bound":
                return LeaseRenewalResult(LeaseRenewalOutcome.NOT_REQUIRED, attempt_id, observed_token=fencing_token)
            if process_identity is not None and not process_identity_matches(attempt, process_identity):
                return LeaseRenewalResult(LeaseRenewalOutcome.AUTHORITY_CHANGED, attempt_id)
            if claim.get("launch_state") != "claimed" or attempt.phase != "claimed":
                return LeaseRenewalResult(
                    LeaseRenewalOutcome.RETRYABLE_ERROR,
                    attempt_id,
                    error=LeaseFailureDetails(
                        "InvalidAuthorityMode",
                        "post-launch ownership requires a holder-bound Attempt",
                    ),
                )
            capability = clock_capability(cfg, policy)
            if not capability.is_healthy or capability.observation is None:
                return LeaseRenewalResult(
                    LeaseRenewalOutcome.RETRYABLE_ERROR,
                    attempt_id,
                    error=LeaseFailureDetails("ClockHealthError", capability.reason),
                )
            persist_clock_observation(cfg, capability.observation)
            evidence = _clock_evidence(capability.observation)
            expires = (
                lease_expiry(policy)
                if lease_seconds is None
                else (datetime.now(timezone.utc) + timedelta(seconds=lease_seconds))
                .replace(microsecond=0)
                .isoformat()
                .replace("+00:00", "Z")
            )
            claim["lease_expires_at"] = expires
            claim.update(
                {
                    "clock_error_bound_seconds": evidence["clock_error_bound_seconds"],
                    "clock_provider": evidence["provider"],
                    "clock_observation_id": evidence["observation_id"],
                }
            )
            attempt.lease.update({"renewed_at": utc_now(), "expires_at": expires, "clock_evidence": evidence})
            atomic_replace(path, attempt.to_dict())
            task.meta["revision"] += 1
            task.meta["updated_at"] = utc_now()
            save_task(cfg, task)
            return LeaseRenewalResult(
                LeaseRenewalOutcome.RENEWED, attempt_id, observed_token=fencing_token, lease_expires_at=expires
            )
    except (OSError, ValueError, RuntimeError) as exc:
        return LeaseRenewalResult(
            LeaseRenewalOutcome.RETRYABLE_ERROR,
            attempt_id,
            error=LeaseFailureDetails(type(exc).__name__, str(exc), getattr(exc, "errno", None)),
        )


def resolve_execution_authority(
    cfg: RootConfig,
    task_id: str,
    attempt_id: str,
    fencing_token: int,
    decision_id: str,
    *,
    reservation_runtime_root: Path | None = None,
    defer_recovery: bool = False,
) -> AuthorityResolution:
    """Perform the final authoritative renewal/recovery decision for a live process."""
    try:
        result = renew_attempt_lease(cfg, task_id, attempt_id, fencing_token)
    except Exception as exc:  # defensive: resolver is the sole fail-closed authority boundary
        return AuthorityResolution(
            AuthorityResolutionOutcome.AUTHORITY_UNAVAILABLE,
            decision_id,
            attempt_id,
            fencing_token,
            reason=type(exc).__name__,
        )
    if result.outcome in {LeaseRenewalOutcome.RENEWED, LeaseRenewalOutcome.NOT_REQUIRED}:
        return AuthorityResolution(
            AuthorityResolutionOutcome.RENEWED,
            decision_id,
            attempt_id,
            fencing_token,
            fencing_token,
            result.lease_expires_at,
        )
    if result.outcome is LeaseRenewalOutcome.ORPHANED_RECOVERY_REQUIRED:
        if defer_recovery:
            return AuthorityResolution(
                AuthorityResolutionOutcome.AUTHORITY_UNAVAILABLE,
                decision_id,
                attempt_id,
                fencing_token,
                reason="recovery_deferred",
            )
        token = recover_running_attempt(
            cfg,
            task_id,
            attempt_id,
            fencing_token,
            reservation_runtime_root=reservation_runtime_root,
        )
        if token is not None:
            return AuthorityResolution(
                AuthorityResolutionOutcome.RECOVERED, decision_id, attempt_id, fencing_token, token
            )
        return AuthorityResolution(
            AuthorityResolutionOutcome.TERMINATION_REQUIRED,
            decision_id,
            attempt_id,
            fencing_token,
            reason="lease_recovery_rejected",
        )
    if result.outcome is LeaseRenewalOutcome.RETRYABLE_ERROR:
        return AuthorityResolution(
            AuthorityResolutionOutcome.AUTHORITY_UNAVAILABLE,
            decision_id,
            attempt_id,
            fencing_token,
            reason=result.error.error_type if result.error else None,
        )
    return AuthorityResolution(
        AuthorityResolutionOutcome.TERMINATION_REQUIRED,
        decision_id,
        attempt_id,
        fencing_token,
        reason=result.outcome.value,
    )


def commit_shared_termination(
    cfg: RootConfig, task_id: str, attempt_id: str, fencing_token: int, decision_id: str
) -> bool:
    """Fence Recovery before an externally visible termination signal is issued."""
    task = load_task(cfg, task_id)
    with authority_locks(cfg, task):
        task = load_task(cfg, task_id)
        claim = task.claim_control.get("active_claim") or {}
        if claim.get("attempt_id") != attempt_id or claim.get("fencing_token") != fencing_token:
            return False
        existing = claim.get("termination_decision_id")
        if existing not in {None, decision_id}:
            return False
        claim.update(
            {
                "termination_decision_id": decision_id,
                "termination_decision_token": fencing_token,
                "termination_committed_at": utc_now(),
            }
        )
        task.meta["revision"] += 1
        task.meta["updated_at"] = utc_now()
        save_task(cfg, task)
        return True


def _continue_committed_termination(cfg: RootConfig, task_id: str, attempt_id: str, fencing_token: int) -> bool:
    """Let an agent finish a runner's shared termination commitment after a crash."""
    with attempt_control_lock(cfg, attempt_id):
        task = load_task(cfg, task_id)
        with authority_locks(cfg, task):
            task = load_task(cfg, task_id)
            claim = task.claim_control.get("active_claim") or {}
            decision_id = claim.get("termination_decision_id")
            if (
                claim.get("attempt_id") != attempt_id
                or claim.get("fencing_token") != fencing_token
                or claim.get("termination_decision_token") != fencing_token
                or not isinstance(decision_id, str)
            ):
                return False
        path = decision_path(cfg, attempt_id, decision_id)
        if not path.exists():
            return False
        decision = read_json(path).get("termination_decision", {})
        if decision.get("decision_token") != fencing_token or not has_termination_authority(decision):
            return False
        if decision.get("state") == "pending":
            update_decision(cfg, attempt_id, decision_id, shared_commitment="committed")
            commit_signal(cfg, attempt_id, decision_id)
        if decision.get("state") not in {"confirmed", "superseded"}:
            send_signals(cfg, attempt_id, decision_id)
    return True


def expire_claim(
    cfg: RootConfig,
    task_id: str,
    attempt_id: str,
    fencing_token: int,
    *,
    reservation_runtime_root: Path | None = None,
) -> bool:
    """Converge an expired claim without creating replacement execution authority."""
    return expire_standalone_claim(
        cfg,
        task_id,
        attempt_id,
        fencing_token,
        _reservation_root(cfg, reservation_runtime_root),
        acquire_clock=clock_capability,
        task_writer=save_task,
    )


def fail_attempt(
    cfg: RootConfig,
    task_id: str,
    attempt_id: str,
    fencing_token: int,
    reason: str,
    *,
    reservation_runtime_root: Path | None = None,
    should_require_unstarted: bool = False,
) -> bool:
    """Commit failure; launch compensation must require absent local execution evidence."""
    reservation_runtime_root = _reservation_root(cfg, reservation_runtime_root)
    task = load_task(cfg, task_id)
    result = None
    with authority_locks(cfg, task):
        task = load_task(cfg, task_id)
        claim = task.claim_control.get("active_claim") or {}
        if claim.get("attempt_id") != attempt_id or claim.get("fencing_token") != fencing_token:
            return False
        if should_require_unstarted and (
            claim.get("machine_name") != cfg.machine_name or _has_local_launch_evidence(cfg, attempt_id)
        ):
            diagnostic_increment("scheduler.launch_failure.deferred")
            return False
        result = commit_terminal_transition_locked(
            cfg,
            task,
            TerminalTransition(
                task_id,
                attempt_id,
                task.attempt_control["current_attempt_number"],
                fencing_token,
                "failed",
                reason,
                None,
                frozenset({"running"}),
                frozenset({"claimed", "starting", "running"}),
                "active",
            ),
        )
    if result.outcome != "committed":
        return False
    if result.reservation_id and result.reservation_machine_name == cfg.machine_name:
        _release_task_reservation(task, reservation_runtime_root, result.reservation_id, reason)
    if result.event:
        dispatch_task_lifecycle_hooks_noexcept(cfg, result.event)
    return True


def finalize_agent_supervised_attempt(
    cfg: RootConfig,
    task_id: str,
    attempt_id: str,
    fencing_token: int,
    *,
    was_terminated: bool,
    reservation_runtime_root: Path | None = None,
) -> bool:
    """Publish terminal truth after the agent confirms a recovered process is absent."""
    reservation_runtime_root = _reservation_root(cfg, reservation_runtime_root)
    task = load_task(cfg, task_id)
    result = None
    with authority_locks(cfg, task):
        task = load_task(cfg, task_id)
        claim = task.claim_control.get("active_claim") or {}
        if claim.get("attempt_id") != attempt_id or claim.get("fencing_token") != fencing_token:
            return False
        number = task.attempt_control.get("current_attempt_number")
        if number is None:
            return False
        reason = "terminated_by_agent" if was_terminated else "process_exited_without_status"
        phase = "cancelled" if was_terminated else "failed"
        result = commit_terminal_transition_locked(
            cfg,
            task,
            TerminalTransition(
                task_id,
                attempt_id,
                number,
                fencing_token,
                phase,
                reason,
                None,
                frozenset({"running"}),
                frozenset({"claimed", "starting", "running"}),
                "active",
                "terminated" if was_terminated else None,
            ),
        )
    if result.outcome != "committed":
        return False
    if result.reservation_id and result.reservation_machine_name == cfg.machine_name:
        _release_task_reservation(task, reservation_runtime_root, result.reservation_id, reason)
    if result.event:
        dispatch_task_lifecycle_hooks_noexcept(cfg, result.event)
    return True


def finalize_orphaned_attempt(
    cfg: RootConfig,
    task_id: str,
    attempt_id: str,
    fencing_token: int,
    *,
    exit_code: int | None,
    was_terminated: bool,
    reservation_runtime_root: Path | None = None,
) -> bool:
    """Resolve a blocked orphan after local evidence confirms its process is absent."""
    return _finalize_orphaned_attempt(
        cfg,
        task_id,
        attempt_id,
        fencing_token,
        exit_code=exit_code,
        was_terminated=was_terminated,
        reservation_runtime_root=reservation_runtime_root,
        on_lifecycle_event=dispatch_task_lifecycle_hooks_noexcept,
    )


def reconcile_running_tasks(
    cfg: RootConfig, *, executor: object | None = None, reservation_runtime_root: Path | None = None
) -> list[str]:
    """Reconcile local manifests and persistent cancellation intents offline."""
    del executor
    reservation_runtime_root = _reservation_root(cfg, reservation_runtime_root)
    reconciled: list[str] = []
    process_dir = cfg.runtime_root / "processes"
    for manifest in iter_json(process_dir):
        data = read_json(manifest).get("process", {})
        task_id = data.get("task_id")
        attempt_id = data.get("attempt_id")
        token = data.get("fencing_token")
        if not task_id or not attempt_id or token is None:
            continue
        task = load_task(cfg, task_id)
        claim = task.claim_control.get("active_claim") or {}
        if claim.get("attempt_id") != attempt_id or claim.get("fencing_token") != token:
            recovered = None
            pid = data.get("process_group_id")
            number = task.attempt_control.get("current_attempt_number")
            attempt = None
            if number is not None:
                path = attempt_path(cfg.shared_root, task_id, number)
                if path.exists():
                    attempt = AttemptRecord.from_dict(read_json(path))
            evidence_state = (
                inspect_group_identity(attempt.process, data).state
                if attempt is not None and attempt.attempt_id == attempt_id
                else "unknown"
            )
            if task.state["projection"] == "blocked" and evidence_state == "alive":
                recovered = recover_running_attempt(
                    cfg,
                    task_id,
                    attempt_id,
                    token,
                    manifest=data,
                    reservation_runtime_root=reservation_runtime_root,
                )
            elif task.state["projection"] == "blocked" and attempt is not None and evidence_state == "absent":
                was_terminated = bool(task.control.get("terminate_running"))
                if finalize_orphaned_attempt(
                    cfg,
                    task_id,
                    attempt_id,
                    attempt.current_fencing_token,
                    exit_code=data.get("exit_code"),
                    was_terminated=was_terminated,
                    reservation_runtime_root=reservation_runtime_root,
                ):
                    data.update(
                        {
                            "fencing_token": attempt.current_fencing_token,
                            "observed_state": "exited",
                            "termination_confirmed_at": utc_now() if was_terminated else None,
                        }
                    )
                    atomic_replace(manifest, {"process": data})
                    reconciled.append(task_id)
                    recovered = attempt.current_fencing_token
            elif evidence_state == "alive" and claim.get("attempt_id") == attempt_id:
                if attempt and attempt.current_fencing_token == claim.get("fencing_token"):
                    data.update(
                        {
                            "fencing_token": attempt.current_fencing_token,
                            "recovered_at": utc_now(),
                            "observed_state": "running",
                            "supervisor": ("runner" if inspect_wrapper_identity(data).state == "alive" else "agent"),
                        }
                    )
                    atomic_replace(manifest, {"process": data})
                    recovered = attempt.current_fencing_token
            if recovered is None:
                if pid and evidence_state == "alive":
                    _terminate_process_group(pid)
            continue
        supervisor = "runner" if inspect_wrapper_identity(data).state == "alive" else "agent"
        if data.get("supervisor") != supervisor:
            data["supervisor"] = supervisor
            atomic_replace(manifest, {"process": data})
        if supervisor != "agent":
            continue
        if isinstance(claim.get("termination_decision_id"), str):
            if _continue_committed_termination(cfg, task_id, attempt_id, token):
                reconciled.append(task_id)
            continue
        number = task.attempt_control.get("current_attempt_number")
        if number is None:
            continue
        path = attempt_path(cfg.shared_root, task_id, number)
        attempt = AttemptRecord.from_dict(read_json(path))
        evidence_state = inspect_group_identity(attempt.process, data).state
        if evidence_state == "unknown":
            continue
        pid = data.get("process_group_id")
        is_process_alive = evidence_state == "alive"
        was_terminated = bool(task.control.get("terminate_running"))
        if is_process_alive and was_terminated:
            is_process_alive = not _terminate_process_group(pid)
        if not is_process_alive:
            if finalize_agent_supervised_attempt(
                cfg,
                task_id,
                attempt_id,
                token,
                was_terminated=was_terminated,
                reservation_runtime_root=reservation_runtime_root,
            ):
                data.update(
                    {
                        "observed_state": "exited",
                        "exit_code": None,
                        "termination_confirmed_at": utc_now() if was_terminated else None,
                    }
                )
                atomic_replace(manifest, {"process": data})
                reconciled.append(task_id)
            continue
        renewal = renew_attempt_lease(cfg, task_id, attempt_id, token)
        if renewal is True or (
            isinstance(renewal, LeaseRenewalResult) and renewal.outcome is LeaseRenewalOutcome.RENEWED
        ):
            reconciled.append(task_id)
        elif (
            isinstance(renewal, LeaseRenewalResult)
            and renewal.outcome is LeaseRenewalOutcome.TERMINATION_REQUESTED
            and _continue_committed_termination(cfg, task_id, attempt_id, token)
        ):
            reconciled.append(task_id)
    for path in iter_json(shared_paths(cfg.shared_root)["tasks"]):
        task = load_task(cfg, path.stem)
        claim = task.claim_control.get("active_claim") or {}
        expires = claim.get("lease_expires_at")
        if not claim or not expires:
            continue
        if claim.get("authority_mode") == "bounded_lease" and datetime.fromisoformat(
            expires.replace("Z", "+00:00")
        ) <= datetime.now(timezone.utc):
            if expire_claim(
                cfg,
                task.task_id,
                claim["attempt_id"],
                claim["fencing_token"],
                reservation_runtime_root=reservation_runtime_root,
            ):
                reconciled.append(task.task_id)
    # Persist a Group termination acknowledgement at reconciliation time so
    # a later Group observer can report it without driving the operation.
    acknowledged_groups = set()
    for task_id in set(reconciled):
        task = load_task(cfg, task_id)
        if (
            task.group_name
            and task.control.get("cancellation_operation_id")
            and task.state["projection"] == "cancelled"
        ):
            acknowledged_groups.add(task.group_name)
    if acknowledged_groups:
        for name in sorted(acknowledged_groups):
            reconcile_group_cancel_operations(
                cfg,
                name,
                reservation_runtime_root=reservation_runtime_root,
                on_lifecycle_event=dispatch_task_lifecycle_hooks_noexcept,
            )
    return reconciled


__all__ = [
    "ConditionalMutationSkipped",
    "authority_locks",
    "cancel_task",
    "commit_shared_termination",
    "expire_claim",
    "fail_attempt",
    "finalize_agent_supervised_attempt",
    "finalize_orphaned_attempt",
    "reconcile_running_tasks",
    "renew_attempt_lease",
    "resolve_execution_authority",
    "resume_starting_attempt",
]
