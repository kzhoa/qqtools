"""Authority observation, renewal, running publication, orphan recovery, and termination handlers."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from ....domain.attempt_invariants import attempt_matches_identity, process_identity_fields_match
from ....layout import load_root_config
from ....runtime.authority_lock import authority_locks
from ....runtime.paths import attempt_path, local_paths, machine_project_paths
from ....runtime.records import AttemptRecord
from ....runtime.store import fenced_mutations, read_json
from ....runtime.tasks import load_task
from ..fence import AuthorityReplayBlocked, BindingAuthorityChanged, MutationFence, claim_binding_is_current
from ..protocol import ProjectIORequest, authority_terminal_transition_digest


def _authority_service_observe(
    request: ProjectIORequest,
    runtime_root: Path,
    _paths: dict[str, Path],
    fence: MutationFence,
) -> dict[str, Any]:
    """Observe one Task/Attempt pair without granting reusable authority.

    The evidence is point-in-time only. Any follow-on mutation or local process
    action must revalidate the returned revisions and every authority fence in
    its own typed operation immediately before applying effects.
    """
    parameters = request.parameters
    cfg = load_root_config(Path(request.canonical_shared_root), parameters["machine_name"])
    cfg = replace(cfg, runtime_root=machine_project_paths(runtime_root, request.project_id)["root"])

    def evidence(
        outcome: str,
        reason: str | None,
        *,
        task_revision: int | None = None,
        attempt_digest: str | None = None,
        attempt_phase: str | None = None,
    ) -> dict[str, Any]:
        return {
            "outcome": outcome,
            "reason": reason,
            "runtime_id": request.runtime_id,
            "executor_epoch": request.executor_epoch,
            "project_id": request.project_id,
            "canonical_shared_root": request.canonical_shared_root,
            "registration_generation": request.registration_generation,
            "registry_revision": request.registry_revision,
            "machine_name": parameters["machine_name"],
            "service_action": parameters["service_action"],
            "task_id": parameters["task_id"],
            "attempt_id": parameters["attempt_id"],
            "attempt_number": parameters["attempt_number"],
            "fencing_token": parameters["fencing_token"],
            "reservation_id": parameters["reservation_id"],
            "process_identity": dict(parameters["process_identity"]),
            "source_revisions": {"task": task_revision, "attempt_digest": attempt_digest},
            "attempt_phase": attempt_phase,
            "authority_granted": False,
            "local_effects": [],
        }

    def load_records() -> tuple[Any | None, AttemptRecord | None, str | None]:
        try:
            task = load_task(cfg, parameters["task_id"])
        except FileNotFoundError:
            return None, None, None
        try:
            raw_attempt = attempt_path(
                cfg.shared_root,
                parameters["task_id"],
                parameters["attempt_number"],
            ).read_bytes()
            attempt_value = json.loads(raw_attempt.decode("utf-8"))
            if not isinstance(attempt_value, dict):
                raise ValueError("Attempt record must contain a JSON object.")
            attempt = AttemptRecord.from_dict(attempt_value)
            attempt_digest = hashlib.sha256(raw_attempt).hexdigest()
        except FileNotFoundError:
            attempt = None
            attempt_digest = None
        return task, attempt, attempt_digest

    def records_payload(records: tuple[Any | None, AttemptRecord | None, str | None]) -> tuple[Any, Any, str | None]:
        task, attempt, attempt_digest = records
        return (
            None if task is None else task.to_dict(),
            None if attempt is None else attempt.to_dict(),
            attempt_digest,
        )

    fence.check_epoch()
    if not claim_binding_is_current(request, runtime_root, cfg):
        return evidence("observed_stale", "binding_fence")

    try:
        initial_task = load_task(cfg, parameters["task_id"])
    except FileNotFoundError:
        first_missing = load_records()
        second_missing = load_records()
        if records_payload(first_missing) != records_payload(second_missing):
            raise RuntimeError("Task changed during authority observation.")
        initial_task = second_missing[0]
        if initial_task is None:
            fence.check_epoch()
            if not claim_binding_is_current(request, runtime_root, cfg):
                return evidence("observed_stale", "binding_fence")
            return evidence("observed_stale", "task_changed")
    with authority_locks(cfg, initial_task):
        first = load_records()
        if first[0] is not None and first[0].depends_on_task_ids != initial_task.depends_on_task_ids:
            raise RuntimeError("Task dependency identity changed while authority locks were acquired.")
        second = load_records()
        if records_payload(first) != records_payload(second):
            raise RuntimeError("Task or Attempt changed during authority observation.")
        task, attempt, attempt_digest = second
        task_revision = None if task is None else task.meta.get("revision")
        if task_revision is not None and type(task_revision) is not int:
            raise ValueError("Task revision is malformed.")

        stale_reason: str | None = None
        if task is None:
            stale_reason = "task_changed"
        else:
            claim = task.claim_control.get("active_claim") or {}
            if (
                task.attempt_control.get("current_attempt_id") != parameters["attempt_id"]
                or task.attempt_control.get("current_attempt_number") != parameters["attempt_number"]
                or claim.get("attempt_id") != parameters["attempt_id"]
                or claim.get("attempt_number") != parameters["attempt_number"]
                or claim.get("fencing_token") != parameters["fencing_token"]
                or claim.get("machine_name") != parameters["machine_name"]
                or (attempt is not None and attempt.machine_name != parameters["machine_name"])
            ):
                stale_reason = "task_changed"
            elif (
                attempt is None
                or attempt.task_id != parameters["task_id"]
                or attempt.attempt_id != parameters["attempt_id"]
                or attempt.attempt_number != parameters["attempt_number"]
                or attempt.current_fencing_token != parameters["fencing_token"]
            ):
                stale_reason = "attempt_changed"
            elif (
                parameters["reservation_id"] is not None and attempt.reservation_id != parameters["reservation_id"]
            ) or claim.get("reservation_id") != attempt.reservation_id:
                stale_reason = "reservation_changed"
            elif any(
                attempt.process.get(field) != parameters["process_identity"][field]
                for field in (
                    "wrapper_pid",
                    "wrapper_start_time_ticks",
                    "process_group_id",
                    "process_group_start_time_ticks",
                )
            ):
                stale_reason = "process_changed"
            elif attempt.phase != "running":
                stale_reason = "attempt_not_running"
            elif (
                task.control.get("terminate_running") is True
                or task.control.get("cancellation_requested_at") is not None
                or attempt.termination.get("requested_at") is not None
                or attempt.termination.get("requested_by_operation_id") is not None
            ):
                stale_reason = "termination_pending"

        fence.check_epoch()
        if not claim_binding_is_current(request, runtime_root, cfg):
            return evidence(
                "observed_stale",
                "binding_fence",
                task_revision=task_revision,
                attempt_digest=attempt_digest,
            )
        if stale_reason is not None:
            return evidence(
                "observed_stale",
                stale_reason,
                task_revision=task_revision,
                attempt_digest=attempt_digest,
                attempt_phase=None if attempt is None else attempt.phase,
            )
        return evidence(
            "observed_current",
            None,
            task_revision=task_revision,
            attempt_digest=attempt_digest,
            attempt_phase=attempt.phase if attempt is not None else None,
        )


def _authority_renewal(
    request: ProjectIORequest,
    runtime_root: Path,
    _paths: dict[str, Path],
    fence: MutationFence,
) -> dict[str, Any]:
    """Check the exact current holder's lease requirement without writes."""
    parameters = request.parameters
    cfg = load_root_config(Path(request.canonical_shared_root), parameters["machine_name"])
    cfg = replace(cfg, runtime_root=machine_project_paths(runtime_root, request.project_id)["root"])
    fence.binding_checker = lambda: claim_binding_is_current(request, runtime_root, cfg)

    from ....scheduling.project_io_transitions import renew_project_io_attempt_lease

    fence.require_current()
    result = renew_project_io_attempt_lease(
        cfg,
        task_id=parameters["task_id"],
        attempt_id=parameters["attempt_id"],
        attempt_number=parameters["attempt_number"],
        fencing_token=parameters["fencing_token"],
        reservation_id=parameters["reservation_id"],
        process_identity=parameters["process_identity"],
        expected_task_revision=request.source_revisions["task"],
        expected_attempt_digest=request.source_revisions["attempt_digest"],
    )
    fence.require_current()
    return {
        **result,
        "machine_name": parameters["machine_name"],
        "task_id": parameters["task_id"],
        "attempt_id": parameters["attempt_id"],
        "attempt_number": parameters["attempt_number"],
        "fencing_token": parameters["fencing_token"],
        "reservation_id": parameters["reservation_id"],
        "process_identity": dict(parameters["process_identity"]),
        "source_revisions": dict(request.source_revisions),
        "authority_granted": False,
        "local_effects": [],
    }


def _authority_terminal_publish_partial_target_matches(
    request: ProjectIORequest,
    cfg: object,
) -> bool:
    """Recognize the exact Attempt-first or fully committed terminal target."""
    parameters = request.parameters
    try:
        task = load_task(cfg, parameters["task_id"])
    except FileNotFoundError:
        return False
    try:
        attempt = AttemptRecord.from_dict(
            read_json(attempt_path(cfg.shared_root, parameters["task_id"], parameters["attempt_number"]))
        )
    except FileNotFoundError:
        return False
    if (
        not attempt_matches_identity(
            attempt,
            task_id=parameters["task_id"],
            attempt_id=parameters["attempt_id"],
            attempt_number=parameters["attempt_number"],
            fencing_token=parameters["fencing_token"],
            machine_name=parameters["machine_name"],
            reservation_id=parameters["reservation_id"],
            require_reservation_id=True,
        )
        or not process_identity_fields_match(attempt, parameters["process_identity"])
        or attempt.phase != parameters["phase"]
        or attempt.result.get("reason") != parameters["reason"]
        or attempt.result.get("exit_code") != parameters["exit_code"]
        or attempt.termination.get("result") != parameters["termination_result"]
        or attempt.termination.get("project_io_publication_id") != request.request_id
    ):
        return False
    task_phase = task.state.get("projection")
    active_claim = task.claim_control.get("active_claim") or {}
    from ..supervision.terminal_convergence import _has_superseded_ownership

    if parameters["mode"] == "active" and _has_superseded_ownership(cfg, task, attempt):
        return True
    if (
        task_phase == parameters["phase"]
        and task.state.get("reason") == parameters["reason"]
        and task.attempt_control.get("current_attempt_id") is None
        and task.attempt_control.get("current_attempt_number") == parameters["attempt_number"]
        and not active_claim
        and task.control.get("termination_result") == parameters["termination_result"]
        and task.control.get("project_io_publication_id") == request.request_id
    ):
        return True
    if parameters["mode"] == "active":
        return bool(
            task_phase == "running"
            and task.attempt_control.get("current_attempt_id") == parameters["attempt_id"]
            and task.attempt_control.get("current_attempt_number") == parameters["attempt_number"]
            and active_claim.get("attempt_id") == parameters["attempt_id"]
            and active_claim.get("attempt_number") == parameters["attempt_number"]
            and active_claim.get("fencing_token") == parameters["fencing_token"]
            and active_claim.get("machine_name") == parameters["machine_name"]
            and active_claim.get("reservation_id") == parameters["reservation_id"]
        )
    return bool(
        parameters["mode"] == "detached_orphan"
        and task_phase == "blocked"
        and not active_claim
        and task.attempt_control.get("current_attempt_id") is None
        and task.attempt_control.get("current_attempt_number") == parameters["attempt_number"]
        and task.attempt_control.get("next_attempt_number") == parameters["attempt_number"] + 1
    )


def _authority_orphan_recovery(
    request: ProjectIORequest,
    runtime_root: Path,
    _paths: dict[str, Path],
    fence: MutationFence,
    *,
    replay_only: bool = False,
    active_executor_epoch: str | None = None,
) -> dict[str, Any]:
    """Commit shared orphan recovery; MachineRuntime effects stay in controller."""
    parameters = request.parameters
    cfg = load_root_config(Path(request.canonical_shared_root), parameters["machine_name"])
    cfg = replace(cfg, runtime_root=machine_project_paths(runtime_root, request.project_id)["root"])
    if replay_only and active_executor_epoch is not None:
        fence.expected_epoch = active_executor_epoch
    fence.binding_checker = None if replay_only else (lambda: claim_binding_is_current(request, runtime_root, cfg))

    from ....scheduling.project_io_transitions import recover_project_io_orphaned_attempt

    source = request.source_revisions
    with fence.scope(cfg.shared_root):
        result = recover_project_io_orphaned_attempt(
            cfg,
            machine_name=parameters["machine_name"],
            task_id=parameters["task_id"],
            attempt_id=parameters["attempt_id"],
            attempt_number=parameters["attempt_number"],
            fencing_token=parameters["fencing_token"],
            reservation_id=parameters["reservation_id"],
            process_identity=parameters["process_identity"],
            binding_signature=parameters["binding_signature"],
            expected_task_revision=source.get("task"),
            expected_attempt_digest=source.get("attempt_digest"),
            mutation_fence=fence.before_write,
            replay_only=replay_only or parameters["replay_only"],
        )
    if not replay_only:
        fence.require_current()
    return result


def _authority_termination_commit(
    request: ProjectIORequest,
    runtime_root: Path,
    _paths: dict[str, Path],
    fence: MutationFence,
    *,
    replay_only: bool = False,
    active_executor_epoch: str | None = None,
) -> dict[str, Any]:
    """Commit the exact Task termination marker without signaling processes."""
    parameters = request.parameters
    cfg = load_root_config(Path(request.canonical_shared_root), parameters["machine_name"])
    cfg = replace(cfg, runtime_root=machine_project_paths(runtime_root, request.project_id)["root"])
    if replay_only and active_executor_epoch is not None:
        fence.expected_epoch = active_executor_epoch
    if replay_only:
        # An exact Task marker returns before the first write boundary.
        def reject_replay_write() -> None:
            raise AuthorityReplayBlocked

        fence.before_mark_write = reject_replay_write
        fence.binding_checker = None
    else:
        fence.binding_checker = lambda: claim_binding_is_current(request, runtime_root, cfg)

    from ....scheduling.project_io_transitions import commit_project_io_shared_termination

    with fence.scope(cfg.shared_root):
        result = commit_project_io_shared_termination(
            cfg,
            machine_name=parameters["machine_name"],
            task_id=parameters["task_id"],
            attempt_id=parameters["attempt_id"],
            attempt_number=parameters["attempt_number"],
            fencing_token=parameters["fencing_token"],
            reservation_id=parameters["reservation_id"],
            decision_id=parameters["decision_id"],
            decision_token=parameters["decision_token"],
            authority_outcome=parameters["authority_outcome"],
            reason=parameters["reason"],
            process_identity=parameters["process_identity"],
            expected_task_revision=request.source_revisions["task"],
            expected_attempt_digest=request.source_revisions["attempt_digest"],
            mutation_fence=fence.before_write,
        )
    if not replay_only:
        fence.require_current()
    return result


def _authority_terminal_observe(
    request: ProjectIORequest,
    runtime_root: Path,
    _paths: dict[str, Path],
    fence: MutationFence,
) -> dict[str, Any]:
    """Observe one active or orphaned Attempt without granting reusable authority."""
    parameters = request.parameters
    cfg = load_root_config(Path(request.canonical_shared_root), parameters["machine_name"])
    cfg = replace(cfg, runtime_root=machine_project_paths(runtime_root, request.project_id)["root"])

    fence.check_epoch()
    from ..supervision.terminal_convergence import observe_project_io_terminal_state

    evidence = observe_project_io_terminal_state(
        cfg,
        machine_name=parameters["machine_name"],
        task_id=parameters["task_id"],
        attempt_id=parameters["attempt_id"],
        attempt_number=parameters["attempt_number"],
        fencing_token=parameters["fencing_token"],
        reservation_id=parameters["reservation_id"],
        process_identity=parameters["process_identity"],
        mode=parameters["mode"],
    )
    if not claim_binding_is_current(request, runtime_root, cfg):
        evidence.update({"outcome": "stale", "reason": "binding_fence"})
    fence.check_epoch()
    return evidence


def _authority_terminal_publish(
    request: ProjectIORequest,
    runtime_root: Path,
    _paths: dict[str, Path],
    fence: MutationFence,
    *,
    replay_only: bool = False,
    active_executor_epoch: str | None = None,
) -> dict[str, Any]:
    """Publish a canonical terminal transition through shared domain helpers."""
    parameters = request.parameters
    computed_digest = authority_terminal_transition_digest(
        mode=parameters["mode"],
        task_id=parameters["task_id"],
        attempt_id=parameters["attempt_id"],
        attempt_number=parameters["attempt_number"],
        fencing_token=parameters["fencing_token"],
        machine_name=parameters["machine_name"],
        reservation_id=parameters["reservation_id"],
        process_identity=parameters["process_identity"],
        phase=parameters["phase"],
        reason=parameters["reason"],
        exit_code=parameters["exit_code"],
        termination_result=parameters["termination_result"],
    )
    if parameters["transition_digest"] != computed_digest:
        raise ValueError("terminal transition digest differs from canonical semantic fields.")
    cfg = load_root_config(Path(request.canonical_shared_root), parameters["machine_name"])
    cfg = replace(cfg, runtime_root=machine_project_paths(runtime_root, request.project_id)["root"])
    if replay_only and active_executor_epoch is not None:
        fence.expected_epoch = active_executor_epoch
    if replay_only and not _authority_terminal_publish_partial_target_matches(request, cfg):
        raise AuthorityReplayBlocked

    if replay_only:

        def require_partial_target() -> None:
            if not _authority_terminal_publish_partial_target_matches(request, cfg):
                raise AuthorityReplayBlocked

        fence.before_mark_write = require_partial_target
        fence.binding_checker = None
    else:
        fence.binding_checker = lambda: claim_binding_is_current(request, runtime_root, cfg)

    from ..supervision.terminal_convergence import publish_project_io_terminal_transition

    with fence.scope(cfg.shared_root):
        result = publish_project_io_terminal_transition(
            cfg,
            request_id=request.request_id,
            machine_name=parameters["machine_name"],
            task_id=parameters["task_id"],
            attempt_id=parameters["attempt_id"],
            attempt_number=parameters["attempt_number"],
            fencing_token=parameters["fencing_token"],
            reservation_id=parameters["reservation_id"],
            process_identity=parameters["process_identity"],
            mode=parameters["mode"],
            phase=parameters["phase"],
            reason=parameters["reason"],
            exit_code=parameters["exit_code"],
            termination_result=parameters["termination_result"],
            expected_task_revision=request.source_revisions["task"],
            expected_attempt_digest=request.source_revisions["attempt_digest"],
            transition_digest=parameters["transition_digest"],
            mutation_fence=fence.before_write,
        )
    if result.get("outcome") in {"committed", "already_committed"} and result.get("lifecycle_event") is not None:
        from ....lifecycle import TaskLifecycleEvent, dispatch_task_lifecycle_hooks_noexcept
        from ....notifications import notification_delivery_fence, notification_runtime

        def notification_fence() -> None:
            fence.before_write()
            # Exact old terminal recovery does not authorize a new external
            # side effect after its registration or registry revision changed.
            if not claim_binding_is_current(request, runtime_root, cfg):
                raise BindingAuthorityChanged

        try:
            with (
                notification_runtime(
                    runtime_root,
                    project_id=request.project_id,
                ),
                notification_delivery_fence(notification_fence),
                fenced_mutations(cfg.shared_root, notification_fence),
            ):
                notification_fence()
                dispatch_task_lifecycle_hooks_noexcept(cfg, TaskLifecycleEvent(**result["lifecycle_event"]))
        except BindingAuthorityChanged:
            if not replay_only:
                raise
            # Recovery has proven the old shared transaction complete. Skipping
            # an obsolete notification must not make that proof ambiguous again.
    if not replay_only:
        fence.require_current()
    return result


def _authority_running_publish(
    request: ProjectIORequest,
    runtime_root: Path,
    _paths: dict[str, Path],
    fence: MutationFence,
) -> dict[str, Any]:
    """Publish the exact registered process as running through shared domain logic."""
    parameters = request.parameters
    cfg = load_root_config(Path(request.canonical_shared_root), parameters["machine_name"])
    cfg = replace(cfg, runtime_root=machine_project_paths(runtime_root, request.project_id)["root"])
    manifest = local_paths(cfg.runtime_root)["processes"] / f"{parameters['attempt_id']}.json"
    registration = {
        "task_id": parameters["task_id"],
        "attempt_id": parameters["attempt_id"],
        "fencing_token": parameters["fencing_token"],
        "reservation_id": parameters["reservation_id"],
        **dict(parameters["process_identity"]),
        "process_created_at": parameters["process_created_at"],
    }

    fence.binding_checker = lambda: claim_binding_is_current(request, runtime_root, cfg)
    fence.require_current()
    from ....runtime.running_publication import publish_running_registration

    with fence.scope(cfg.shared_root):
        transitioned_to_running = publish_running_registration(
            cfg,
            registration,
            manifest,
            mutation_fence=fence.before_write,
        )
    fence.require_current()
    return {
        "machine_name": parameters["machine_name"],
        "task_id": parameters["task_id"],
        "attempt_id": parameters["attempt_id"],
        "attempt_number": parameters["attempt_number"],
        "fencing_token": parameters["fencing_token"],
        "reservation_id": parameters["reservation_id"],
        "process_identity": dict(parameters["process_identity"]),
        "process_created_at": parameters["process_created_at"],
        "outcome": "processed",
        "reason": None,
        "transitioned_to_running": transitioned_to_running,
        "authority_granted": False,
        "local_effects": [],
    }


def _authority_replay_blocked_evidence(request: ProjectIORequest) -> dict[str, Any]:
    """Return bounded stale evidence when an old epoch has no target to finish."""
    parameters = request.parameters
    revisions = dict(request.source_revisions)
    if request.operation_kind == "authority_termination_commit":
        return {
            "outcome": "stale",
            "reason": "executor_epoch_fence",
            "machine_name": parameters["machine_name"],
            "task_id": parameters["task_id"],
            "attempt_id": parameters["attempt_id"],
            "attempt_number": parameters["attempt_number"],
            "fencing_token": parameters["fencing_token"],
            "reservation_id": parameters["reservation_id"],
            "decision_id": parameters["decision_id"],
            "decision_token": parameters["decision_token"],
            "authority_outcome": parameters["authority_outcome"],
            "decision_reason": parameters["reason"],
            "process_identity": dict(parameters["process_identity"]),
            "source_revisions": revisions,
            "committed_revisions": revisions,
            "shared_commitment": None,
            "authority_granted": False,
            "local_effects": [],
        }
    return {
        "outcome": "stale",
        "reason": "executor_epoch_fence",
        "machine_name": parameters["machine_name"],
        "task_id": parameters["task_id"],
        "attempt_id": parameters["attempt_id"],
        "attempt_number": parameters["attempt_number"],
        "fencing_token": parameters["fencing_token"],
        "reservation_id": parameters["reservation_id"],
        "reservation_machine_name": parameters["machine_name"],
        "process_identity": dict(parameters["process_identity"]),
        "mode": parameters["mode"],
        "phase": parameters["phase"],
        "transition_reason": parameters["reason"],
        "exit_code": parameters["exit_code"],
        "termination_result": parameters["termination_result"],
        "source_revisions": revisions,
        "committed_revisions": revisions,
        "lifecycle_event": None,
        "transition_digest": parameters["transition_digest"],
        "authority_granted": False,
        "local_effects": [],
    }
