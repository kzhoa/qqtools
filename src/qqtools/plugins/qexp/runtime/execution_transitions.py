"""Kernel-owned Claim, PrelaunchRequeue, and AttemptTerminal transitions."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

from ..config_types import RootConfig
from .admission_contexts import LockedMutationContext
from .admission_factories import open_locked_mutation_context, open_write_handle
from .claims import archive_claim
from .gather import unlink_gather_slot_if_matches
from .group_discovery.task_change_journal import record_task_change
from .locks import gather_slot_lock
from .mutation_cleanup import clear_after_attempt
from .mutation_contracts import MutationFenceCapability, PublicationOutcome, TaskTransitionKind, TruthOutcome
from .mutation_coordinator import (
    MutationCoordinator,
    MutationTransactionResult,
    PreparedTransition,
    TruthCommitResult,
    TruthCommitSession,
    TruthWriteStep,
)
from .ready_v3.store import read_ready_v3_state
from .records import AttemptRecord, TaskRecord, utc_now
from .scheduling_mutations import clear_gather_overlay, retire_task_scheduling
from .store import atomic_replace
from .tasks import save_task


def retire_gather_sidecar_if_cleared(
    cfg: RootConfig,
    before_task: TaskRecord,
    after_task: TaskRecord,
    *,
    slot_lock_held: bool = False,
) -> None:
    """Conditionally unlink the Gather sidecar after authoritative Task retirement."""
    before_gather = before_task.gather_state
    if not isinstance(before_gather, dict) or after_task.gather_state is not None:
        return
    target_machine = before_gather.get("target_machine")
    gather_id = before_gather.get("gather_id")
    generation = before_gather.get("generation")
    if isinstance(target_machine, str) and isinstance(gather_id, str) and type(generation) is int and generation >= 1:
        if slot_lock_held:
            unlink_gather_slot_if_matches(
                cfg.shared_root,
                target_machine,
                gather_id=gather_id,
                generation=generation,
                task_id=after_task.task_id,
            )
            return
        with gather_slot_lock(cfg.shared_root, target_machine):
            unlink_gather_slot_if_matches(
                cfg.shared_root,
                target_machine,
                gather_id=gather_id,
                generation=generation,
                task_id=after_task.task_id,
            )


def commit_prepared_cancellation_locked(
    coordinator: MutationCoordinator,
    locked_ctx: LockedMutationContext,
    prepared: PreparedTransition,
) -> None:
    """Commit, publish, and clear a prepared single-task cancellation transition."""
    if prepared.plan.transition_kind is not TaskTransitionKind.QUEUED_CANCELLATION:
        raise ValueError(f"Expected QUEUED_CANCELLATION prepared transition, got {prepared.plan.transition_kind!r}.")
    if len(prepared.before_tasks) != 1 or len(prepared.planned_after_tasks) != 1:
        raise ValueError("Prepared cancellation transition must target exactly one task.")
    after_task = prepared.planned_after_tasks[0]
    if prepared.before_tasks[0].task_id != after_task.task_id:
        raise ValueError("Prepared cancellation before/after tasks must share task_id.")
    cfg = locked_ctx.config
    truth_result: TruthCommitResult | None = None
    publication_result = None
    clear_error: BaseException | None = None
    try:
        truth_result = coordinator.commit_truth(
            locked_ctx,
            prepared,
            write_steps=[TruthWriteStep("save_task", lambda: save_task(cfg, after_task))],
        )
        publication_result = coordinator.publish_locked(locked_ctx, prepared, truth_result)
    finally:
        clear_error = clear_after_attempt(coordinator, locked_ctx, prepared, truth_result, publication_result)
    if truth_result is not None and truth_result.error is not None:
        raise truth_result.error
    if publication_result is not None and publication_result.error is not None:
        raise publication_result.error
    if clear_error is not None:
        raise clear_error


class CallableMutationFence:
    """Adapter wrapping a plain callable fence into MutationFenceCapability."""

    def __init__(self, fn: Callable[[], None]) -> None:
        if not callable(fn):
            raise TypeError(f"Expected callable mutation fence, got {type(fn).__name__}.")
        self._fn = fn

    def before_write(self) -> None:
        self._fn()


def coerce_mutation_fence(
    fence: MutationFenceCapability | Callable[[], None] | None,
) -> MutationFenceCapability | None:
    """Normalize *fence* into a MutationFenceCapability or None."""
    if fence is None:
        return None
    if isinstance(fence, MutationFenceCapability):
        return fence
    if callable(fence):
        return CallableMutationFence(fence)
    raise TypeError(f"fence must be MutationFenceCapability, callable, or None, got {type(fence).__name__}.")


@dataclass(frozen=True, slots=True)
class ExecutionTransitionResult:
    """Result of executing a Claim, PrelaunchRequeue, or AttemptTerminal transition."""

    transition_kind: TaskTransitionKind
    truth_outcome: TruthOutcome
    publication_outcome: PublicationOutcome
    marker_cleared: bool
    index_revision: int | None = None
    transaction: MutationTransactionResult | None = None
    truth_result: TruthCommitResult | None = None
    error: BaseException | None = None


def _result_from_transaction(tx: MutationTransactionResult) -> ExecutionTransitionResult:
    error: BaseException | None = None
    if tx.truth_result is not None and tx.truth_result.error is not None:
        error = tx.truth_result.error
    elif tx.publication_result is not None and tx.publication_result.error is not None:
        error = tx.publication_result.error
    elif tx.clear_error is not None:
        error = tx.clear_error
    return ExecutionTransitionResult(
        transition_kind=tx.transition_kind,
        truth_outcome=tx.truth_outcome,
        publication_outcome=tx.publication_outcome,
        marker_cleared=tx.marker_cleared,
        index_revision=tx.index_revision,
        transaction=tx,
        truth_result=tx.truth_result,
        error=error,
    )


def execute_claim_transition(
    cfg: RootConfig,
    *,
    before_task: TaskRecord,
    after_task: TaskRecord,
    attempt: AttemptRecord,
    attempt_file: Path,
    fence: MutationFenceCapability | Callable[[], None] | None = None,
    change_details: Mapping[str, Any] | None = None,
    lock_scope: tuple[str, ...] = ("authority",),
    task_writer: Callable[[RootConfig, TaskRecord], None] = save_task,
    slot_lock_held: bool = False,
) -> ExecutionTransitionResult:
    """Execute a Claim transition via MutationCoordinator under EXISTING ready_generation."""
    if before_task.task_id != after_task.task_id:
        raise ValueError("Claim transition before_task and after_task must share task_id.")
    if after_task.ready_generation != before_task.ready_generation:
        raise ValueError(
            "Claim transition must not bump ready_generation "
            f"({before_task.ready_generation} -> {after_task.ready_generation})."
        )
    if after_task.is_ranked_queue and after_task.gather_state is not None:
        clear_gather_overlay(after_task, bump_ready_generation=False)

    fence_cap = coerce_mutation_fence(fence)
    fence_fn = fence_cap.before_write if fence_cap is not None else None
    handle = open_write_handle(cfg, fence=fence_cap, require_fence=False, validate_format=False)
    locked_ctx = open_locked_mutation_context(
        cfg,
        lock_scope=lock_scope,
        fence=fence_cap,
        require_fence=False,
        validate_format=False,
    )
    coordinator = MutationCoordinator(cfg)
    details = dict(change_details or {})

    def _commit_claim(session: TruthCommitSession) -> None:
        def _write_attempt() -> None:
            atomic_replace(
                attempt_file,
                attempt.to_dict(),
                before_replace=(lambda _stat: fence_fn()) if fence_fn is not None else None,
                verify_inode=False,
            )

        with record_task_change(cfg, after_task, "claim", details=details):
            session.perform_write("save_task", lambda: task_writer(cfg, after_task))
            session.perform_write("write_attempt", _write_attempt)

    tx = coordinator.execute_transition(
        handle,
        locked_ctx,
        TaskTransitionKind.CLAIM,
        previous_tasks=(before_task,),
        current_tasks=(after_task,),
        expected_ready_gen={before_task.task_id: int(before_task.ready_generation)},
        commit_fn=_commit_claim,
    )
    if tx.truth_outcome is TruthOutcome.COMMITTED:
        retire_gather_sidecar_if_cleared(cfg, before_task, after_task, slot_lock_held=slot_lock_held)
    return _result_from_transaction(tx)


def execute_prelaunch_requeue_transition(
    cfg: RootConfig,
    *,
    before_task: TaskRecord,
    after_task: TaskRecord,
    attempt: AttemptRecord,
    attempt_file: Path,
    fence: MutationFenceCapability | Callable[[], None] | None = None,
    change_details: Mapping[str, Any] | None = None,
    lock_scope: tuple[str, ...] = ("authority",),
    task_writer: Callable[[RootConfig, TaskRecord], None] = save_task,
    slot_lock_held: bool = False,
) -> ExecutionTransitionResult:
    """Execute a PrelaunchRequeue transition, bypassing subset caps (degraded allowed)."""
    if before_task.task_id != after_task.task_id:
        raise ValueError("PrelaunchRequeue before_task and after_task must share task_id.")
    if after_task.ready_generation != before_task.ready_generation + 1:
        raise ValueError(
            "PrelaunchRequeue must bump ready_generation by 1 "
            f"({before_task.ready_generation} -> {after_task.ready_generation})."
        )
    if after_task.is_ranked_queue and after_task.gather_state is not None:
        clear_gather_overlay(after_task, bump_ready_generation=False)

    fence_cap = coerce_mutation_fence(fence)
    fence_fn = fence_cap.before_write if fence_cap is not None else None
    handle = open_write_handle(cfg, fence=fence_cap, require_fence=False, validate_format=False)
    locked_ctx = open_locked_mutation_context(
        cfg,
        lock_scope=lock_scope,
        fence=fence_cap,
        require_fence=False,
        validate_format=False,
    )
    coordinator = MutationCoordinator(cfg)
    details = dict(change_details or {})

    def _commit_requeue(session: TruthCommitSession) -> None:
        def _write_cancel_attempt() -> None:
            atomic_replace(
                attempt_file,
                attempt.to_dict(),
                before_replace=(lambda _stat: fence_fn()) if fence_fn is not None else None,
                verify_inode=False,
            )

        with record_task_change(cfg, after_task, "claim_loss", details=details):
            if attempt.phase == "claimed":
                attempt.phase = "cancelled"
                attempt.result["reason"] = "lease_expired_before_launch"
                attempt.timestamps["finished_at"] = utc_now()
                session.perform_write("cancel_attempt", _write_cancel_attempt)
            session.perform_write("save_task", lambda: task_writer(cfg, after_task))

    rv3_state = read_ready_v3_state(cfg)
    if after_task.is_ranked_queue and rv3_state is not None:
        tx = coordinator.execute_transition(
            handle,
            locked_ctx,
            TaskTransitionKind.PRELAUNCH_REQUEUE,
            previous_tasks=(before_task,),
            current_tasks=(after_task,),
            expected_ready_gen={after_task.task_id: int(after_task.ready_generation)},
            commit_fn=_commit_requeue,
        )
        if tx.truth_outcome is TruthOutcome.COMMITTED:
            retire_gather_sidecar_if_cleared(cfg, before_task, after_task, slot_lock_held=slot_lock_held)
        return _result_from_transaction(tx)

    plan = coordinator.plan_transition(
        handle,
        TaskTransitionKind.PRELAUNCH_REQUEUE,
        previous_tasks=(before_task,),
        current_tasks=(after_task,),
        expected_ready_gen={after_task.task_id: int(after_task.ready_generation)},
    )
    prepared = PreparedTransition(
        plan=plan,
        op_id=plan.op_id,
        policy=plan.policy,
        before_tasks=(before_task,),
        planned_after_tasks=(after_task,),
    )
    truth_result = coordinator.commit_truth(
        locked_ctx,
        prepared,
        commit_fn=_commit_requeue,
        after_tasks=(after_task,),
    )
    pub_outcome = (
        PublicationOutcome.NOT_PUBLISHED
        if truth_result.outcome is TruthOutcome.DEFINITELY_NOT_COMMITTED
        else PublicationOutcome.UNKNOWN
    )
    if truth_result.outcome is TruthOutcome.COMMITTED:
        pub_outcome = PublicationOutcome.PUBLISHED
        retire_gather_sidecar_if_cleared(cfg, before_task, after_task, slot_lock_held=slot_lock_held)
    return ExecutionTransitionResult(
        transition_kind=TaskTransitionKind.PRELAUNCH_REQUEUE,
        truth_outcome=truth_result.outcome,
        publication_outcome=pub_outcome,
        marker_cleared=True,
        index_revision=None,
        transaction=None,
        truth_result=truth_result,
        error=truth_result.error,
    )


def execute_attempt_terminal_transition(
    cfg: RootConfig,
    *,
    before_task: TaskRecord,
    after_task: TaskRecord,
    attempt: AttemptRecord | None = None,
    attempt_file: Path | None = None,
    write_attempt: bool = False,
    archive_claim_payload: Mapping[str, Any] | None = None,
    archive_reason: str | None = None,
    fence: MutationFenceCapability | Callable[[], None] | None = None,
    change_details: Mapping[str, Any] | None = None,
    lock_scope: tuple[str, ...] = ("authority",),
    task_writer: Callable[[RootConfig, TaskRecord], None] = save_task,
    attempt_writer: Callable[..., Any] = atomic_replace,
    slot_lock_held: bool = False,
) -> ExecutionTransitionResult:
    """Execute ordered AttemptTerminal: Attempt result -> claim archive -> Task terminal projection."""
    if before_task.task_id != after_task.task_id:
        raise ValueError("AttemptTerminal before_task and after_task must share task_id.")
    if after_task.ready_generation != before_task.ready_generation:
        raise ValueError(
            "AttemptTerminal must not rewrite ready_generation "
            f"({before_task.ready_generation} -> {after_task.ready_generation})."
        )
    if after_task.is_ranked_queue and after_task.gather_state is not None:
        retire_task_scheduling(after_task, clear_gather=True)

    fence_cap = coerce_mutation_fence(fence)
    fence_fn = fence_cap.before_write if fence_cap is not None else None
    handle = open_write_handle(cfg, fence=fence_cap, require_fence=False, validate_format=False)
    locked_ctx = open_locked_mutation_context(
        cfg,
        lock_scope=lock_scope,
        fence=fence_cap,
        require_fence=False,
        validate_format=False,
    )
    coordinator = MutationCoordinator(cfg)
    details = dict(change_details or {})
    archive_dict = dict(archive_claim_payload) if archive_claim_payload is not None else None

    def _commit_terminal(session: TruthCommitSession) -> None:
        with record_task_change(
            cfg,
            after_task,
            "terminal",
            details=details,
            mutation_fence=fence_fn,
        ):
            if write_attempt and attempt is not None and attempt_file is not None:

                def _write_attempt_result() -> None:
                    attempt_writer(
                        attempt_file,
                        attempt.to_dict(),
                        before_replace=(lambda _stat: fence_fn()) if fence_fn is not None else None,
                        verify_inode=False,
                    )

                session.perform_write("attempt_result", _write_attempt_result)
            if archive_dict and archive_reason is not None:
                session.perform_write(
                    "claim_archive",
                    lambda: archive_claim(
                        cfg,
                        after_task.task_id,
                        archive_dict,
                        archive_reason,
                        mutation_fence=fence_fn,
                    ),
                )
            session.perform_write(
                "task_terminal_projection",
                lambda: task_writer(cfg, after_task),
            )

    rv3_state = read_ready_v3_state(cfg)
    use_coordinator = after_task.is_ranked_queue and rv3_state is not None and rv3_state.get("state") == "active"
    if use_coordinator:
        tx = coordinator.execute_transition(
            handle,
            locked_ctx,
            TaskTransitionKind.ATTEMPT_TERMINAL,
            previous_tasks=(before_task,),
            current_tasks=(after_task,),
            expected_ready_gen={before_task.task_id: int(before_task.ready_generation)},
            commit_fn=_commit_terminal,
        )
        if tx.truth_outcome is TruthOutcome.COMMITTED:
            retire_gather_sidecar_if_cleared(cfg, before_task, after_task, slot_lock_held=slot_lock_held)
        return _result_from_transaction(tx)

    plan = coordinator.plan_transition(
        handle,
        TaskTransitionKind.ATTEMPT_TERMINAL,
        previous_tasks=(before_task,),
        current_tasks=(after_task,),
        expected_ready_gen={before_task.task_id: int(before_task.ready_generation)},
    )
    prepared = PreparedTransition(
        plan=plan,
        op_id=plan.op_id,
        policy=plan.policy,
        before_tasks=(before_task,),
        planned_after_tasks=(after_task,),
    )
    truth_result = coordinator.commit_truth(
        locked_ctx,
        prepared,
        commit_fn=_commit_terminal,
        after_tasks=(after_task,),
    )
    pub_outcome = (
        PublicationOutcome.NOT_PUBLISHED
        if truth_result.outcome is TruthOutcome.DEFINITELY_NOT_COMMITTED
        else PublicationOutcome.UNKNOWN
    )
    if truth_result.outcome is TruthOutcome.COMMITTED:
        pub_outcome = PublicationOutcome.PUBLISHED
        retire_gather_sidecar_if_cleared(cfg, before_task, after_task, slot_lock_held=slot_lock_held)
    return ExecutionTransitionResult(
        transition_kind=TaskTransitionKind.ATTEMPT_TERMINAL,
        truth_outcome=truth_result.outcome,
        publication_outcome=pub_outcome,
        marker_cleared=True,
        index_revision=None,
        transaction=None,
        truth_result=truth_result,
        error=truth_result.error,
    )


def raise_transition_error(result_box: list[ExecutionTransitionResult], fallback_message: str) -> NoReturn:
    """Re-raise a boxed transition error without retaining frame-traceback cycles."""
    result = result_box[0]
    err = result.error
    result = None
    if err is not None:
        err.__traceback__ = None
        err.__cause__ = None
        err.__context__ = None
        err = None
        raise result_box.pop().error  # type: ignore[misc]
    result_box.clear()
    raise RuntimeError(fallback_message)


__all__ = [
    "CallableMutationFence",
    "ExecutionTransitionResult",
    "coerce_mutation_fence",
    "commit_prepared_cancellation_locked",
    "execute_attempt_terminal_transition",
    "execute_claim_transition",
    "execute_prelaunch_requeue_transition",
    "raise_transition_error",
    "retire_gather_sidecar_if_cleared",
]
