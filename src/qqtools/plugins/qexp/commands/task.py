"""Task command workflows for qexp."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from ..config_types import RootConfig
from ..layout import ensure_machine_layout, ensure_shared_layout, validate_root_contract
from ..runtime.admission_contexts import LockedMutationContext, WriteHandle
from ..runtime.claims import archive_claim
from ..runtime.dependencies import (
    dependency_gate,
    is_committed_submission_task,
    normalize_dependency_ids,
    resolve_affected_dependency_locks,
    validate_group_dependencies,
)
from ..runtime.dependency_projection import begin_mutation, complete_mutation, synchronize_task_edges
from ..runtime.gather import unlink_gather_slot_if_matches
from ..runtime.group_discovery.changes import record_task_change
from ..runtime.locks import dependency_lock, gather_slot_lock, schema_writer_lock, sorted_group_locks, task_locks
from ..runtime.mutation_contracts import PublicationOutcome, TaskTransitionKind, TruthOutcome
from ..runtime.mutation_coordinator import MutationCoordinator, PreparedTransition, TruthCommitSession
from ..runtime.operation_store import has_cleanup_operation as has_cleanup_operation
from ..runtime.operation_store import is_cleanup_blocked as is_cleanup_blocked
from ..runtime.paths import attempt_path
from ..runtime.placement import base_placement
from ..runtime.rank_authority import allocate_back
from ..runtime.records import AttemptRecord, TaskRecord, utc_now, validate_group_name, validate_identifier
from ..runtime.scheduling_mutations import GatherOverlay, build_placement, clear_gather_overlay, reset_task_for_retry
from ..runtime.store import atomic_replace, read_json
from ..runtime.submission import RuntimeSubmissionResult, submit_specs
from ..runtime.supersession import (
    has_supersession_annotation,
    inspect_supersession_event,
    resolve_supersession_receipt,
    supersession_annotation,
    supersession_operation_id,
)
from ..runtime.tasks import load_task, save_task
from ..submission_contracts import UNSET, SubmissionRequest

if TYPE_CHECKING:
    from ..agent.context import ExecutionContext


def _stage_ranked_retry(cfg: RootConfig, task: TaskRecord) -> tuple[dict[str, Any], str]:
    """Compute ranked placement and atomically pre-stage ready_v3 dirty marker before retry/supersession truth writes."""
    target_placement = base_placement(task).to_dict()
    staged = TaskRecord.from_dict(task.to_dict())
    staged.claim_control["active_claim"] = None
    staged.control["cancellation_requested_at"] = None
    staged.state = {
        **task.state,
        "projection": "queued",
        "reason": None,
        "phase_changed_at": task.state.get("phase_changed_at") or utc_now(),
    }
    reset_task_for_retry(staged, queue_rank=0, placement=target_placement)
    handle = WriteHandle(cfg)
    locked_ctx = LockedMutationContext(cfg, lock_scope=(f"task:{task.task_id}",))
    coordinator = MutationCoordinator(cfg)
    plan = coordinator.plan_transition(
        handle,
        TaskTransitionKind.ORDINARY_QUEUE_CONTROL,
        previous_tasks=(),
        current_tasks=[staged],
    )
    prepared = coordinator.prepare_locked(
        locked_ctx,
        plan,
        before_tasks=(),
        planned_after_tasks=[staged],
    )
    return target_placement, prepared.op_id


def _commit_ranked_retry_state(
    cfg: RootConfig,
    task: TaskRecord,
    target_placement: dict[str, Any],
    dirty_op: str,
    save_fn: Callable[[RootConfig, TaskRecord], None] | None = None,
    allocate_back_fn: Callable[..., list[int]] | None = None,
) -> None:
    """Allocate a fresh back rank, persist Task truth, and publish ready_v3 membership under staged dirty marker."""
    handle = WriteHandle(cfg)
    locked_ctx = LockedMutationContext(cfg, lock_scope=(f"task:{task.task_id}",))
    coordinator = MutationCoordinator(cfg)
    plan = coordinator.plan_transition(
        handle,
        TaskTransitionKind.ORDINARY_QUEUE_CONTROL,
        previous_tasks=(),
        current_tasks=[task],
        op_id=dirty_op,
    )
    prepared = PreparedTransition(
        plan=plan,
        op_id=dirty_op,
        policy=plan.policy,
        before_tasks=(),
        planned_after_tasks=(task,),
    )

    def _commit_fn(session: TruthCommitSession) -> None:
        allocator = allocate_back_fn or allocate_back
        fence_fn = locked_ctx.fence.before_write if locked_ctx.fence is not None else None
        fresh_rank = session.perform_write(
            "allocate_rank_back",
            lambda: tuple(allocator(cfg, count=1, mutation_fence=fence_fn)),
        )[0]
        reset_task_for_retry(task, queue_rank=fresh_rank, placement=target_placement)
        task.meta["revision"] += 1
        task.meta["updated_at"] = utc_now()
        session.perform_write("save_task", lambda: (save_fn or save_task)(cfg, task))

    truth_result = coordinator.commit_truth(
        locked_ctx,
        prepared,
        commit_fn=_commit_fn,
        after_tasks=[task],
    )
    publication_result = coordinator.publish_locked(locked_ctx, prepared, truth_result)
    _cleared, clear_error = coordinator.clear_intent(
        locked_ctx,
        prepared.op_id,
        truth_result.outcome,
        publication_result.outcome,
    )
    if truth_result.error is not None:
        raise truth_result.error
    if publication_result.error is not None:
        raise publication_result.error
    if clear_error is not None:
        raise clear_error


def reject_cleanup_blocked(cfg: RootConfig, task: TaskRecord, action: str) -> None:
    if is_cleanup_blocked(task) or has_cleanup_operation(cfg, task.task_id):
        raise ValueError(f"Task {task.task_id!r} is being cleaned and cannot be {action}.")


def submit(
    cfg: RootConfig,
    command: list[str],
    requested_gpus: int = 1,
    requested_cpus: int | None = None,
    task_id: str | None = None,
    name: str | None = None,
    group: str | None = None,
    working_dir: str | Path | None = None,
    placement: Mapping[str, Any] | None = None,
    position_intent: str | None = None,
    depends_on_task_ids: list[str] | None = None,
    idempotency_key: str | None = None,
    on_prepared: Callable[[str, str], None] | None = None,
) -> TaskRecord:
    validate_root_contract(cfg)
    ensure_shared_layout(cfg)
    ensure_machine_layout(cfg)
    effective_group = validate_group_name(group)
    if placement is not None:
        effective_placement = dict(placement)
    elif effective_group is not None:
        effective_placement = build_placement("group", group_name=effective_group)
    else:
        effective_placement = build_placement("machines", ["current"])
    item: dict[str, Any] = {
        "task_id": task_id,
        "name": name,
        "command": list(command),
        "requested_gpus": requested_gpus,
        "requested_cpus": requested_cpus,
        "working_directory": str(Path(working_dir or Path.cwd()).resolve()),
        "placement": effective_placement,
        "depends_on_task_ids": depends_on_task_ids or [],
    }
    return submit_specs(
        cfg,
        [item],
        group_name=effective_group,
        idempotency_key=idempotency_key,
        position_intent=position_intent,
        default_grouped_placement="group" if (effective_group is not None and placement is None) else None,
        on_prepared=on_prepared,
    )[0]


def submit_request(
    cfg: RootConfig,
    request: SubmissionRequest,
    *,
    on_prepared: Callable[[str, str], None] | None = None,
) -> RuntimeSubmissionResult | Any:
    """Enter the single submission workflow for command and file requests."""
    if not isinstance(request, SubmissionRequest):
        raise TypeError("request must be a qexp SubmissionRequest.")
    validate_root_contract(cfg)
    if request.dry_run:
        # Preview is an explicitly separate runtime entry point.  Do not fall
        # back to submit_specs: a preview must not reserve an idempotency key or
        # create durable Task/operation truth.
        from ..runtime.submission import preview_specs

        return preview_specs(
            cfg,
            request.normalized_specs,
            group_name=request.group_name,
            idempotency_key=request.idempotency_key,
            kind="single" if request.mode == "command" else "bulk",
            worker_set=request.worker_set if request.workers_declared else None,
            position_intent=request.position_intent,
            default_grouped_placement=request.default_grouped_placement,
        )
    ensure_shared_layout(cfg)
    ensure_machine_layout(cfg)
    return submit_specs(
        cfg,
        request.normalized_specs,
        group_name=request.group_name,
        idempotency_key=request.idempotency_key,
        kind="single" if request.mode == "command" else "bulk",
        worker_set=request.worker_set if request.workers_declared else None,
        position_intent=request.position_intent,
        default_grouped_placement=request.default_grouped_placement,
        on_prepared=on_prepared,
    )


def batch_submit(
    cfg: RootConfig,
    manifest_path: Path,
    *,
    group: str | None = None,
    idempotency_key: str | None = None,
    position_intent: str | None = None,
    on_prepared: Callable[[str, str], None] | None = None,
) -> RuntimeSubmissionResult:
    from ..manifest import parse_submission_manifest

    group_name = validate_group_name(group)
    manifest = parse_submission_manifest(
        Path(manifest_path),
        group_name=group_name if group_name is not None else UNSET,
    )
    validate_root_contract(cfg)
    return submit_specs(
        cfg,
        list(manifest.specs),
        group_name=manifest.group_name,
        idempotency_key=idempotency_key,
        kind="bulk",
        worker_set=manifest.workers if manifest.workers_declared else None,
        position_intent=position_intent,
        on_prepared=on_prepared,
    )


def cancel(
    cfg: RootConfig,
    task_id: str,
    *,
    terminate_running: bool = True,
    reservation_runtime_root: Path | None = None,
) -> TaskRecord:
    from ..agent.context import resolve_execution_context
    from ..scheduling.offline_authority import cancel_task

    reservation_runtime_root = reservation_runtime_root or resolve_execution_context(cfg).reservation_root
    return cancel_task(
        cfg,
        task_id,
        terminate_running=terminate_running,
        reservation_runtime_root=reservation_runtime_root,
    )


def recover_prelaunch(
    context: ExecutionContext,
    task_id: str,
    *,
    expected_target: str,
) -> dict[str, Any]:
    """Apply recovery only to the exact live owner record addressed by the token."""
    from ..prelaunch_observation import recovery_owner_available, resolve_prelaunch_target
    from ..prelaunch_recovery import BindingEligibilityChanged, reconcile_prelaunch

    cfg = context.local_cfg
    runtime = context.machine_runtime
    binding = context.binding
    result: dict[str, Any] = {
        "action": "recover-prelaunch",
        "outcome": "changed_target",
        "reason": "changed_target",
        "task_id": task_id,
        "project_outcome": "no_change",
        "machine_outcome": "no_change",
        "expected_target": expected_target,
    }
    identity = resolve_prelaunch_target(cfg, runtime, binding, task_id, expected_target)
    if identity is None or binding is None:
        return result
    with runtime.binding_commit_guard(binding, blocking=False) as acquired:
        if not acquired:
            result.update(outcome="deferred", reason="binding_commit_busy", machine_outcome="retained")
            return result
        _, current_bindings = runtime.load_registry_snapshot()
        if binding not in current_bindings:
            return result
        is_owner_available = recovery_owner_available(runtime, binding)

        def before_mutation() -> None:
            if not runtime.binding_write_eligible(binding):
                raise BindingEligibilityChanged("runtime binding eligibility changed")

        try:
            recovery = reconcile_prelaunch(
                cfg,
                identity,
                runtime_root=runtime.root,
                runtime_id=binding.runtime_instance_id,
                apply=is_owner_available,
                before_shared_mutation=before_mutation,
            )
        except BindingEligibilityChanged:
            recovery = reconcile_prelaunch(
                cfg, identity, runtime_root=runtime.root, runtime_id=binding.runtime_instance_id, apply=False
            )
            recovery.update(reason="runtime_binding_changed", actionable=False)
    if not is_owner_available:
        return {
            **result,
            **recovery,
            "outcome": "deferred",
            "reason": "owner_runtime_unavailable",
            "actionable": False,
            "expected_target": expected_target,
        }
    if recovery["machine_outcome"] in {"released", "already_released"}:
        outcome = "completed"
    elif recovery["machine_outcome"] == "cleanup_pending":
        outcome = "cleanup_pending"
    elif recovery["reason"] in {
        "changed_target",
        "not_prelaunch",
        "reservation_identity_changed",
        "reservation_missing",
    }:
        outcome = "changed_target"
    else:
        outcome = "deferred"
    result.update(recovery, outcome=outcome, expected_target=expected_target)
    return result


SUPERSESSION_WARNING = (
    "The old process may still be running and may continue external output writes; duplicate execution is possible."
)


def _supersession_observation(attempt: AttemptRecord) -> dict[str, Any]:
    """Keep a bounded summary of the Attempt evidence visible at supersession."""
    process = attempt.process
    result = attempt.result
    timestamps = attempt.timestamps
    return {
        "phase": attempt.phase,
        "process": {
            key: process.get(key)
            for key in (
                "wrapper_pid",
                "wrapper_start_time_ticks",
                "process_group_id",
                "process_group_start_time_ticks",
            )
        },
        "result": {key: result.get(key) for key in ("exit_code", "signal", "category", "reason")},
        "timestamps": {
            key: timestamps.get(key)
            for key in (
                "launch_authorized_at",
                "process_created_at",
                "running_at",
                "orphaned_at",
                "recovered_at",
                "finished_at",
            )
        },
    }


def _validate_active_supersession(
    task: TaskRecord,
    requested_attempt_id: str,
    attempt: AttemptRecord,
) -> tuple[dict[str, Any], int, int]:
    """Validate the exact active durable ownership eligible for supersession."""
    if task.state.get("projection") != "running":
        raise ValueError("attempt supersession requires a running Task.")
    current_id = task.attempt_control.get("current_attempt_id")
    current_number = task.attempt_control.get("current_attempt_number")
    if current_id != requested_attempt_id:
        raise ValueError("--supersede-attempt must match the current Attempt ID.")
    if type(current_number) is not int or current_number < 1:
        raise ValueError("Task has no valid current Attempt number for supersession.")
    claim = task.claim_control.get("active_claim")
    if not isinstance(claim, dict):
        raise ValueError("attempt supersession requires an exact current active claim.")
    if claim.get("attempt_id") != requested_attempt_id:
        raise ValueError("--supersede-attempt must match the current active claim Attempt ID.")
    if claim.get("attempt_number") != current_number:
        raise ValueError("active claim and current Attempt number conflict.")
    if attempt.task_id != task.task_id or attempt.attempt_id != requested_attempt_id:
        raise ValueError("current Attempt identity does not match --supersede-attempt.")
    if attempt.attempt_number != current_number:
        raise ValueError("current Attempt number does not match the active claim.")
    if attempt.phase not in {"starting", "running"}:
        if attempt.phase == "claimed":
            raise ValueError("pre-launch claimed Attempts cannot be superseded.")
        raise ValueError(f"Attempt phase {attempt.phase!r} cannot be superseded.")
    if claim.get("authority_mode") != "holder_bound" or attempt.authority_mode != "holder_bound":
        raise ValueError("attempt supersession requires holder_bound ownership on the claim and Attempt.")
    token = claim.get("fencing_token")
    if type(token) is not int or token < 1:
        raise ValueError("active claim has an invalid fencing token.")
    if attempt.current_fencing_token != token:
        raise ValueError("active claim and Attempt fencing tokens conflict.")
    machine_name = claim.get("machine_name")
    if not isinstance(machine_name, str) or not machine_name or attempt.machine_name != machine_name:
        raise ValueError("active claim and Attempt machine identities conflict.")
    reservation_id = claim.get("reservation_id")
    if not isinstance(reservation_id, str) or not reservation_id or attempt.reservation_id != reservation_id:
        raise ValueError("active claim and Attempt reservation identities conflict.")
    if claim.get("claim_id") not in {None, requested_attempt_id}:
        raise ValueError("active claim identity evidence conflicts with the current Attempt.")
    if claim.get("launch_state") not in {"starting", "running"}:
        raise ValueError("active claim is not in a starting or running launch state.")
    launch_id = claim.get("launch_id")
    if not isinstance(launch_id, str) or not launch_id:
        raise ValueError("active claim is missing its durable launch identity.")
    ownership_transition = claim.get("ownership_transition")
    if ownership_transition is not None:
        if not isinstance(ownership_transition, dict):
            raise ValueError("active claim ownership transition evidence is malformed.")
        if any(
            ownership_transition.get(field) != expected
            for field, expected in (
                ("task_id", task.task_id),
                ("attempt_id", requested_attempt_id),
                ("attempt_number", current_number),
                ("fencing_token", token),
                ("machine_name", machine_name),
                ("reservation_id", reservation_id),
                ("launch_id", launch_id),
                ("target_authority_mode", "holder_bound"),
            )
        ):
            raise ValueError("active claim ownership transition identity conflicts with the Attempt.")
        if not isinstance(ownership_transition.get("source_active_lease_evidence"), dict):
            raise ValueError("active claim ownership transition lease evidence is malformed.")
    authorization = attempt.authorization
    if not isinstance(authorization, dict):
        raise ValueError("Attempt authorization evidence is malformed.")
    if authorization.get("launch_id") != launch_id:
        raise ValueError("active claim and Attempt launch identities conflict.")
    lease = attempt.lease
    if not isinstance(lease, dict) or lease.get("expires_at") is not None or lease.get("clock_evidence") is not None:
        raise ValueError("holder_bound Attempt contains conflicting lease evidence.")
    if any(
        claim.get(key) is not None
        for key in ("clock_error_bound_seconds", "clock_provider", "clock_observation_id", "lease_expires_at")
    ):
        raise ValueError("holder_bound claim contains conflicting lease evidence.")
    if authorization.get("ownership_superseded") is not None:
        raise ValueError("active Attempt already contains conflicting supersession evidence.")
    if (
        not isinstance(attempt.process, dict)
        or not isinstance(attempt.result, dict)
        or not isinstance(attempt.timestamps, dict)
    ):
        raise ValueError("Attempt observation evidence is malformed.")
    if not isinstance(attempt.termination, dict):
        raise ValueError("Attempt termination evidence is malformed.")
    if (
        not isinstance(attempt.token_history, list)
        or any(type(value) is not int or value < 1 for value in attempt.token_history)
        or token not in attempt.token_history
    ):
        raise ValueError("Attempt token history is malformed or conflicts with the active claim.")
    if not set(("expires_at", "clock_evidence")).issubset(lease):
        raise ValueError("holder_bound Attempt lease evidence is incomplete.")
    if any(
        attempt.termination.get(key) is not None
        for key in ("requested_by_operation_id", "requested_at", "acknowledged_at", "result")
    ):
        raise ValueError("Attempt has unresolved termination evidence.")
    if any(
        claim.get(key) is not None
        for key in ("termination_decision_id", "termination_decision_token", "termination_committed_at")
    ):
        raise ValueError("active claim has unresolved termination evidence.")
    if any(attempt.result.get(key) is not None for key in ("exit_code", "signal", "category", "reason")):
        raise ValueError("active Attempt contains conflicting terminal result evidence.")
    if (
        any(
            task.control.get(key) is not None and task.control.get(key) is not False
            for key in (
                "cancellation_requested_at",
                "cancellation_operation_id",
                "termination_acknowledged_at",
                "termination_result",
                "removal_operation_id",
                "removal_state",
            )
        )
        or task.control.get("terminate_running") is True
    ):
        raise ValueError("Task has unresolved cancellation or termination control.")
    fencing_epoch = task.claim_control.get("fencing_epoch")
    if type(fencing_epoch) is not int or fencing_epoch != token:
        raise ValueError("Task fencing epoch conflicts with the active Attempt.")
    attempt_revision = attempt.meta.get("revision") if isinstance(attempt.meta, dict) else None
    if type(attempt_revision) is not int or attempt_revision < 0:
        raise ValueError("Attempt metadata revision is malformed.")
    return claim, current_number, token


def _project_supersession_annotation(cfg: RootConfig, task_id: str, receipt: dict[str, Any]) -> None:
    """Atomically add only the matching ownership annotation to historical truth."""
    path = attempt_path(cfg.shared_root, task_id, receipt["attempt_number"])
    try:
        stored = read_json(path)
    except FileNotFoundError as exc:
        raise ValueError("historical Attempt is missing; cannot repair supersession evidence.") from exc
    try:
        attempt = AttemptRecord.from_dict(stored)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError("historical Attempt is malformed; cannot repair supersession evidence.") from exc
    if has_supersession_annotation(attempt, task_id, receipt):
        return
    attempt.authorization["supersession_receipt"] = dict(receipt)
    attempt.authorization["ownership_superseded"] = supersession_annotation(receipt)
    if not isinstance(attempt.meta, dict) or type(attempt.meta.get("revision")) is not int:
        raise ValueError("historical Attempt metadata is malformed.")
    attempt.meta["revision"] += 1
    attempt.meta["updated_at"] = utc_now()
    if atomic_replace(path, attempt.to_dict()) is None:
        raise OSError("historical Attempt supersession projection durability is unknown.")


def _emit_supersession_event(cfg: RootConfig, receipt: dict[str, Any]) -> None:
    """Publish one deterministic audit event and repair it idempotently on replay."""
    path, event, exists = inspect_supersession_event(cfg.shared_root, receipt)
    if exists:
        return
    if atomic_replace(path, event) is None:
        raise OSError("supersession audit event durability is unknown.")


def _retry_superseded_attempt(cfg: RootConfig, task_id: str, requested_attempt_id: str) -> TaskRecord:
    """Explicitly abandon one exact active durable Attempt and queue a successor."""
    validate_identifier(requested_attempt_id, "supersede_attempt")
    initial = load_task(cfg, task_id)
    reserved_generation: int | None = None
    dirty_op: str | None = None
    is_committed = False
    try:
        from ..runtime.authority_lock import authority_locks

        with authority_locks(cfg, initial):
            task = load_task(cfg, task_id)
            saved = task.attempt_control.get("last_supersession")
            receipt = resolve_supersession_receipt(cfg.shared_root, task_id, requested_attempt_id, saved)
            if receipt is None:
                from ..runtime.terminal_evidence import canonical_attempt_number

                # A renamed Task retains the original Attempt IDs. The numbered
                # file is only a locator until its receipt is bound to this Task.
                owner, _, _ = requested_attempt_id.rpartition("-attempt-")
                number = canonical_attempt_number(owner, requested_attempt_id)
                if number is not None:
                    try:
                        historical = AttemptRecord.from_dict(read_json(attempt_path(cfg.shared_root, task_id, number)))
                    except FileNotFoundError:
                        historical = None
                    if historical is not None and historical.attempt_id == requested_attempt_id:
                        saved = historical.authorization.get("supersession_receipt")
                        if isinstance(saved, dict):
                            receipt = resolve_supersession_receipt(
                                cfg.shared_root, task_id, requested_attempt_id, saved
                            )
            active_claim = task.claim_control.get("active_claim")
            if receipt is not None:
                if isinstance(active_claim, dict) and active_claim.get("attempt_id") == requested_attempt_id:
                    raise ValueError("Task supersession receipt conflicts with an active claim for the same Attempt.")
                _project_supersession_annotation(cfg, task_id, receipt)
                _emit_supersession_event(cfg, receipt)
                task.attempt_control["last_supersession"] = receipt
                return task

            reject_cleanup_blocked(cfg, task, "retried")
            previous = task.attempt_control.get("last_supersession")
            if isinstance(previous, dict):
                # Preserve the previous operation at its immutable Attempt
                # locator before replacing the bounded current Task receipt.
                resolve_supersession_receipt(cfg.shared_root, task_id, previous["attempt_id"], previous)
                _project_supersession_annotation(cfg, task_id, previous)
                _emit_supersession_event(cfg, previous)
            current_number = task.attempt_control.get("current_attempt_number")
            if type(current_number) is not int or current_number < 1:
                raise ValueError("Task has no current Attempt to supersede.")
            try:
                current = AttemptRecord.from_dict(read_json(attempt_path(cfg.shared_root, task_id, current_number)))
            except FileNotFoundError as exc:
                raise ValueError("current Attempt is missing; supersession cannot proceed.") from exc
            except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
                raise ValueError("current Attempt is malformed; supersession cannot proceed.") from exc
            claim, attempt_number, fencing_token = _validate_active_supersession(task, requested_attempt_id, current)
            source_revision = task.meta.get("revision")
            if type(source_revision) is not int or source_revision < 0:
                raise ValueError("Task metadata revision is malformed.")

            reserved_generation = task.ready_generation + 1

            # Re-read the authoritative pair so the receipt cannot bind a
            # changed Task or Attempt identity.
            rechecked_task = load_task(cfg, task_id)
            if rechecked_task.meta.get("revision") != source_revision:
                raise ValueError("Task changed while preparing attempt supersession.")
            rechecked_number = rechecked_task.attempt_control.get("current_attempt_number")
            if rechecked_number != attempt_number or rechecked_task.ready_generation + 1 != reserved_generation:
                raise ValueError("Task Attempt identity changed while preparing supersession.")
            try:
                rechecked = AttemptRecord.from_dict(read_json(attempt_path(cfg.shared_root, task_id, rechecked_number)))
            except FileNotFoundError as exc:
                raise ValueError("current Attempt disappeared while preparing supersession.") from exc
            except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
                raise ValueError("current Attempt became malformed while preparing supersession.") from exc
            _validate_active_supersession(rechecked_task, requested_attempt_id, rechecked)
            if (
                rechecked.current_fencing_token != fencing_token
                or rechecked.machine_name != current.machine_name
                or rechecked.reservation_id != current.reservation_id
            ):
                raise ValueError("Attempt identity changed while preparing supersession.")
            task = rechecked_task
            current = rechecked
            claim = task.claim_control["active_claim"]
            timestamp = utc_now()
            operation_id = supersession_operation_id(task_id, requested_attempt_id, fencing_token, source_revision)
            receipt = {
                "operation_id": operation_id,
                "task_id": task_id,
                "operator_machine": cfg.machine_name,
                "timestamp": timestamp,
                "source_task_revision": source_revision,
                "old_machine": current.machine_name,
                "attempt_id": requested_attempt_id,
                "attempt_number": attempt_number,
                "fencing_token": fencing_token,
                "reservation_id": current.reservation_id,
                "last_observation": _supersession_observation(current),
                "observation_uncertain": True,
                "duplicate_risk_acknowledged": True,
                "terminate_old_process": False,
            }
            target_placement, dirty_op = _stage_ranked_retry(cfg, task)
            with record_task_change(
                cfg,
                task,
                "retry",
                details={
                    "reserved_generation": reserved_generation,
                    "ready_v3_op_id": dirty_op,
                    "placement": target_placement,
                    "operation_id": operation_id,
                    "attempt_id": requested_attempt_id,
                    "attempt_number": attempt_number,
                    "fencing_token": fencing_token,
                    "transition": "attempt_superseded_by_retry",
                },
            ):
                archive_claim(cfg, task_id, claim, "attempt_superseded_by_retry")
                task.claim_control["active_claim"] = None
                task.claim_control["fencing_epoch"] += 1
                task.attempt_control["last_supersession"] = receipt
                task.attempt_control["current_attempt_id"] = None
                task.state = {"projection": "queued", "reason": "attempt_superseded_by_retry"}
                task.control.update(
                    {
                        "cancellation_requested_at": None,
                        "cancellation_operation_id": None,
                        "terminate_running": False,
                        "requested_by": None,
                        "termination_acknowledged_at": None,
                        "termination_result": None,
                    }
                )
                is_committed = True
                _commit_ranked_retry_state(cfg, task, target_placement, dirty_op)
            _project_supersession_annotation(cfg, task_id, receipt)
            _emit_supersession_event(cfg, receipt)
            return task
    finally:
        if not is_committed and dirty_op is not None and reserved_generation is not None:
            try:
                from ..runtime.authority_lock import authority_locks

                with authority_locks(cfg, initial):
                    try:
                        current_task = load_task(cfg, task_id)
                    except FileNotFoundError:
                        current_task = None
                    if current_task is None or current_task.ready_generation != reserved_generation:
                        MutationCoordinator(cfg).clear_intent(
                            LockedMutationContext(cfg, lock_scope=(f"task:{task_id}",)),
                            dirty_op,
                            TruthOutcome.DEFINITELY_NOT_COMMITTED,
                            PublicationOutcome.NOT_PUBLISHED,
                        )
            except (OSError, KeyError, TypeError, ValueError, RuntimeError):
                pass


@dataclass(frozen=True, slots=True)
class _GroupRetrySelection:
    task_id: str
    group_name: str
    membership_sequence: int
    submission_operation_id: str | None
    task_revision: int
    attempt_number: int
    attempt_id: str
    task_attempt_id: str | None

    def require_current_task(self, task: TaskRecord) -> None:
        attempt_number = task.attempt_control.get("current_attempt_number")
        if (
            task.task_id != self.task_id
            or task.group_name != self.group_name
            or type(task.group_membership_sequence) is not int
            or task.group_membership_sequence != self.membership_sequence
            or task.submission_operation_id != self.submission_operation_id
            or task.meta["revision"] != self.task_revision
            or task.state["projection"] != "failed"
            or type(attempt_number) is not int
            or attempt_number != self.attempt_number
            or task.attempt_control.get("current_attempt_id") != self.task_attempt_id
        ):
            raise ValueError(f"Task {self.task_id!r} changed after Group retry selection.")

    def require_current_attempt(self, attempt: AttemptRecord) -> None:
        if (
            attempt.task_id != self.task_id
            or type(attempt.attempt_number) is not int
            or attempt.attempt_number != self.attempt_number
            or attempt.attempt_id != self.attempt_id
            or attempt.phase != "failed"
        ):
            raise ValueError(f"Task {self.task_id!r} Attempt changed after Group retry selection.")


def retry(
    cfg: RootConfig,
    task_id: str,
    *,
    supersede_attempt: str | None = None,
    group_selection: _GroupRetrySelection | None = None,
    expected_check: Any = None,
) -> TaskRecord:
    """Queue the next Attempt after a failed or orphaned current Attempt."""
    if supersede_attempt is not None:
        if group_selection is not None:
            raise ValueError("Group retry cannot supersede an active Attempt.")
        return _retry_superseded_attempt(cfg, task_id, supersede_attempt)
    from ..runtime.authority_lock import authority_locks
    from ..scheduling.offline_authority import ConditionalMutationSkipped

    initial = load_task(cfg, task_id)
    if group_selection is not None:
        # Avoid staging ready_v3 work for a selection already known to be stale.
        group_selection.require_current_task(initial)
    elif initial.state["projection"] == "cancelled":
        with authority_locks(cfg, initial):
            task = load_task(cfg, task_id)
            if task.state["projection"] == "cancelled":
                from ..runtime.historical_retry import HistoricalRetryError, reject_cancelled_retry

                if is_cleanup_blocked(task) or has_cleanup_operation(cfg, task.task_id):
                    raise HistoricalRetryError(
                        "termination_recovery_pending",
                        task_id,
                        task.attempt_control.get("current_attempt_id"),
                        "Task cleanup is unresolved; inspect recovery before any replacement execution",
                    )

                number = task.attempt_control.get("current_attempt_number")
                current = None
                if type(number) is int and number > 0:
                    try:
                        current = AttemptRecord.from_dict(read_json(attempt_path(cfg.shared_root, task_id, number)))
                    except FileNotFoundError:
                        pass
                    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
                        raise HistoricalRetryError(
                            "termination_evidence_conflict",
                            task_id,
                            task.attempt_control.get("current_attempt_id"),
                            "current Attempt evidence is unreadable or malformed; preserve it and investigate",
                        ) from exc
                reject_cancelled_retry(task, current)

    reserved_generation = initial.ready_generation + 1
    dirty_op: str | None = None
    is_committed = False
    try:
        with authority_locks(cfg, initial):
            task = load_task(cfg, task_id)
            if group_selection is not None:
                group_selection.require_current_task(task)
            number = task.attempt_control.get("current_attempt_number")
            current = None
            current_error: Exception | None = None
            if type(number) is int and number > 0:
                try:
                    current = AttemptRecord.from_dict(read_json(attempt_path(cfg.shared_root, task_id, number)))
                except (FileNotFoundError, OSError, KeyError, TypeError, ValueError) as exc:
                    current_error = exc
            if expected_check is not None:
                skip_reason = expected_check(task, current)
                if skip_reason is not None:
                    raise ConditionalMutationSkipped(skip_reason)
            reject_cleanup_blocked(cfg, task, "retried")
            if task.claim_control.get("active_claim"):
                raise ValueError("a Task with an active claim cannot be retried.")
            if number is None:
                raise ValueError("Task has no current Attempt to retry.")
            if current_error is not None:
                raise current_error
            if current is None:
                current_path = attempt_path(cfg.shared_root, task_id, number)
                current = AttemptRecord.from_dict(read_json(current_path))
            if group_selection is not None:
                group_selection.require_current_attempt(current)
            if task.state["projection"] == "failed" and current.phase == "failed":
                retry_mode = "failed"
            elif task.state["projection"] == "blocked" and current.phase == "orphaned":
                retry_mode = "orphaned"
            else:
                raise ValueError(
                    "only a failed Task or a blocked Task with an orphaned current Attempt can be retried."
                )
            reserved_generation = task.ready_generation + 1
            target_placement, dirty_op = _stage_ranked_retry(cfg, task)
            with record_task_change(
                cfg,
                task,
                "retry",
                details={
                    "reserved_generation": reserved_generation,
                    "ready_v3_op_id": dirty_op,
                    "placement": target_placement,
                },
            ):
                if retry_mode == "failed":
                    task.state = {"projection": "queued", "reason": None}
                else:
                    superseded_at = utc_now()
                    task.claim_control["fencing_epoch"] += 1
                    from ..events import write_event

                    write_event(
                        cfg,
                        "orphan_superseded_by_retry",
                        task_id=task_id,
                        details={
                            "attempt_id": current.attempt_id,
                            "fencing_token": current.current_fencing_token,
                            "operator": cfg.machine_name,
                            "timestamp": superseded_at,
                        },
                    )
                    task.state = {"projection": "queued", "reason": "orphan_superseded_by_retry"}
                task.control.update(
                    {
                        "cancellation_requested_at": None,
                        "cancellation_operation_id": None,
                        "terminate_running": False,
                        "requested_by": None,
                        "termination_acknowledged_at": None,
                        "termination_result": None,
                    }
                )
                task.attempt_control["current_attempt_id"] = None
                is_committed = True
                _commit_ranked_retry_state(cfg, task, target_placement, dirty_op)
                return task
    finally:
        if not is_committed and dirty_op is not None:
            try:
                with authority_locks(cfg, initial):
                    try:
                        current_task = load_task(cfg, task_id)
                    except FileNotFoundError:
                        current_task = None
                    if current_task is None or current_task.ready_generation != reserved_generation:
                        MutationCoordinator(cfg).clear_intent(
                            LockedMutationContext(cfg, lock_scope=(f"task:{task_id}",)),
                            dirty_op,
                            TruthOutcome.DEFINITELY_NOT_COMMITTED,
                            PublicationOutcome.NOT_PUBLISHED,
                        )
            except (OSError, KeyError, TypeError, ValueError, RuntimeError):
                pass


def edit_dependencies(
    cfg: RootConfig,
    task_id: str,
    dependency_ids: list[str],
    *,
    action: str = "replace",
) -> TaskRecord:
    """Atomically replace, add, or remove dependencies from an unstarted Task."""
    validate_root_contract(cfg)
    requested = normalize_dependency_ids(dependency_ids)

    def edited_candidate(task: TaskRecord) -> TaskRecord:
        candidate = TaskRecord.from_dict(task.to_dict())
        if action == "replace":
            candidate.depends_on_task_ids = requested
        elif action == "add":
            candidate.depends_on_task_ids = sorted(set(candidate.depends_on_task_ids) | set(requested))
        elif action == "remove":
            candidate.depends_on_task_ids = sorted(set(candidate.depends_on_task_ids) - set(requested))
        else:
            raise ValueError(f"unknown dependency edit action {action!r}.")
        return candidate

    def edit_locked(expected: TaskRecord) -> TaskRecord:
        task = load_task(cfg, task_id)
        reject_cleanup_blocked(cfg, task, "have dependencies edited")
        if not is_committed_submission_task(cfg, task):
            raise ValueError("a Task whose submission is not committed cannot have dependencies edited.")
        if task.group_name != expected.group_name:
            raise RuntimeError("Task Group changed while editing dependencies.")
        if task.depends_on_task_ids != expected.depends_on_task_ids:
            raise RuntimeError("Task dependencies changed while dependency locks were acquired.")
        if task.state["projection"] in {"succeeded", "failed", "cancelled"}:
            raise ValueError("terminal tasks cannot have dependencies edited.")
        if task.claim_control.get("active_claim") or task.attempt_control["next_attempt_number"] != 1:
            raise ValueError("a Task that has created an Attempt cannot have dependencies edited.")
        edited = edited_candidate(task)
        updated = edited.depends_on_task_ids
        validate_group_dependencies(cfg, task.group_name, [edited])
        before = TaskRecord.from_dict(task.to_dict())
        released_overlay: GatherOverlay | None = None
        if action in {"add", "replace"} and task.gather_state is not None and not dependency_gate(cfg, edited).is_ready:
            released_overlay = GatherOverlay.from_dict(task.gather_state)

        if released_overlay is None:
            begin_mutation(cfg)
            with record_task_change(cfg, task, "dependency_edit", details={"action": action}):
                task.depends_on_task_ids = updated
                task.meta["revision"] += 1
                task.meta["updated_at"] = utc_now()
                save_task(cfg, task)
            synchronize_task_edges(cfg, before, task)
            complete_mutation(cfg)
            return task

        task.depends_on_task_ids = updated
        clear_gather_overlay(task)
        task.meta["revision"] += 1
        task.meta["updated_at"] = utc_now()

        with gather_slot_lock(cfg.shared_root, released_overlay.target_machine):
            if task.is_ranked_queue and task.state.get("projection") == "queued":
                handle = WriteHandle(cfg)
                locked_ctx = LockedMutationContext(cfg, lock_scope=(f"task:{task.task_id}",))
                coordinator = MutationCoordinator(cfg)
                plan = coordinator.plan_transition(
                    handle,
                    TaskTransitionKind.ORDINARY_QUEUE_CONTROL,
                    previous_tasks=[before],
                    current_tasks=[task],
                )
                prepared = coordinator.prepare_locked(
                    locked_ctx,
                    plan,
                    before_tasks=[before],
                    planned_after_tasks=[task],
                )

                def _commit_dep_and_gather(session: TruthCommitSession) -> None:
                    def _write() -> None:
                        begin_mutation(cfg)
                        with record_task_change(cfg, task, "dependency_edit", details={"action": action}):
                            save_task(cfg, task)
                        synchronize_task_edges(cfg, before, task)
                        complete_mutation(cfg)

                    session.perform_write("save_task", _write)

                truth_result = None
                publication_result = None
                clear_error: BaseException | None = None
                commit_started = False
                try:
                    commit_started = True
                    truth_result = coordinator.commit_truth(locked_ctx, prepared, commit_fn=_commit_dep_and_gather)
                    if truth_result.error is not None:
                        raise truth_result.error
                    publication_result = coordinator.publish_locked(locked_ctx, prepared, truth_result)
                    if publication_result.error is not None:
                        raise publication_result.error
                finally:
                    if truth_result is None:
                        coordinator.clear_intent(
                            locked_ctx,
                            prepared.op_id,
                            TruthOutcome.OUTCOME_UNKNOWN if commit_started else TruthOutcome.DEFINITELY_NOT_COMMITTED,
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
                if clear_error is not None:
                    raise clear_error
            else:
                begin_mutation(cfg)
                with record_task_change(cfg, task, "dependency_edit", details={"action": action}):
                    save_task(cfg, task)
                synchronize_task_edges(cfg, before, task)
                complete_mutation(cfg)

            unlink_gather_slot_if_matches(
                cfg.shared_root,
                released_overlay.target_machine,
                gather_id=released_overlay.gather_id,
                generation=released_overlay.generation,
                task_id=task.task_id,
            )
        return task

    with schema_writer_lock(cfg, require_narrow=True):
        with dependency_lock(cfg.shared_root):
            initial = load_task(cfg, task_id)
            candidate = edited_candidate(initial)
            lock_groups, lock_tasks = resolve_affected_dependency_locks(cfg, [initial, candidate])
            with sorted_group_locks(cfg.shared_root, lock_groups):
                with task_locks(cfg.shared_root, lock_tasks):
                    return edit_locked(initial)
