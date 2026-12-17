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
from ..runtime.attempt_supersession import SUPERSESSION_WARNING as SUPERSESSION_WARNING
from ..runtime.attempt_supersession import queue_retry_locked, supersede_active_attempt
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
from ..runtime.mutation_cleanup import clear_after_attempt
from ..runtime.mutation_contracts import TaskTransitionKind
from ..runtime.mutation_coordinator import MutationCoordinator, TruthCommitSession
from ..runtime.operation_store import has_cleanup_operation as has_cleanup_operation
from ..runtime.operation_store import is_cleanup_blocked as is_cleanup_blocked
from ..runtime.paths import attempt_path
from ..runtime.records import AttemptRecord, TaskRecord, utc_now, validate_group_name
from ..runtime.scheduling_mutations import GatherOverlay, build_placement, clear_gather_overlay
from ..runtime.store import read_json
from ..runtime.submission import RuntimeSubmissionResult, submit_specs
from ..runtime.tasks import load_task, save_task
from ..submission_contracts import UNSET, SubmissionRequest
from .retry_outcome import GuardedRetryCheck, _RetryCommittedWithIndexError

if TYPE_CHECKING:
    from ..agent.context import ExecutionContext


def _queue_retry_locked(
    cfg: RootConfig,
    before: TaskRecord,
    *,
    selection: object = None,
    orphan: AttemptRecord | None = None,
    receipt: dict[str, Any] | None = None,
) -> TaskRecord:
    """Prepare and commit one successor under the original authority locks."""
    on_before_commit = None
    if receipt is None and orphan is not None:

        def _emit_orphan_event() -> None:
            from ..events import write_event

            write_event(
                cfg,
                "orphan_superseded_by_retry",
                task_id=before.task_id,
                details={
                    "attempt_id": orphan.attempt_id,
                    "fencing_token": orphan.current_fencing_token,
                    "operator": cfg.machine_name,
                    "timestamp": utc_now(),
                },
            )

        on_before_commit = _emit_orphan_event

    wrap_index_error = (
        (lambda _exc: _RetryCommittedWithIndexError())
        if isinstance(selection, (GuardedRetryCheck, _GroupRetrySelection))
        else None
    )
    return queue_retry_locked(
        cfg,
        before,
        orphan=orphan,
        receipt=receipt,
        on_before_commit=on_before_commit,
        wrap_committed_index_error=wrap_index_error,
    )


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
    supersede_attempt: str | None = None,
) -> TaskRecord:
    if supersede_attempt is not None:
        from ..lifecycle import dispatch_task_lifecycle_hooks_noexcept

        task, event = supersede_active_attempt(cfg, task_id, supersede_attempt, target_state="cancelled")
        if event is not None:
            dispatch_task_lifecycle_hooks_noexcept(cfg, event)
        return task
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
        task, _ = supersede_active_attempt(cfg, task_id, supersede_attempt, target_state="queued")
        return task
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
                reject_cancelled_retry(task, current, shared_root=cfg.shared_root)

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
            return _queue_retry_locked(cfg, task, selection=group_selection or expected_check)
        if task.state["projection"] == "blocked" and current.phase == "orphaned":
            return _queue_retry_locked(cfg, task, orphan=current, selection=expected_check)
        raise ValueError("only a failed Task or a blocked Task with an orphaned current Attempt can be retried.")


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
                try:
                    truth_result = coordinator.commit_truth(locked_ctx, prepared, commit_fn=_commit_dep_and_gather)
                    if truth_result.error is not None:
                        raise truth_result.error
                    publication_result = coordinator.publish_locked(locked_ctx, prepared, truth_result)
                    if publication_result.error is not None:
                        raise publication_result.error
                finally:
                    clear_error = clear_after_attempt(
                        coordinator, locked_ctx, prepared, truth_result, publication_result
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
