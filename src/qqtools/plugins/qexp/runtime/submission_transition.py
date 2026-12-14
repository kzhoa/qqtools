"""Kernel-owned write-ahead transition helpers for Submission staging, commit, publish, and recovery."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from ..config_types import RootConfig
from .admission_contexts import LockedMutationContext, WriteHandle
from .admission_factories import open_locked_mutation_context, open_write_handle
from .mutation_contracts import MutationFenceCapability, PublicationOutcome, TaskTransitionKind, TruthOutcome
from .mutation_coordinator import (
    MutationCoordinator,
    PreparedTransition,
    PublicationResult,
    TransitionPlan,
    TransitionPolicy,
    TruthCommitResult,
    TruthCommitSession,
    allocate_ranks_for_transition,
    get_transition_policy,
)
from .paths import submission_path
from .ready_v3 import ReadyIndex
from .ready_v3.store import ReadyV3StorageError
from .records import TaskRecord
from .store import read_json

SUBMISSION_TRANSITION_POLICY: TransitionPolicy = get_transition_policy(TaskTransitionKind.SUBMISSION)


def submission_dirty_op_id(operation_id: str) -> str:
    """Return the canonical ready_v3 dirty-marker op_id for a Submission."""
    return f"sub_{operation_id}"


def open_submission_contexts(
    cfg: RootConfig,
    *,
    lock_scope: tuple[str, ...] = ("schema_writer_lock", "idempotency_lock", "dependency_lock"),
    fence: MutationFenceCapability | None = None,
) -> tuple[WriteHandle, LockedMutationContext]:
    """Construct scoped WriteHandle and LockedMutationContext for Submission transitions."""
    handle = open_write_handle(
        cfg,
        fence=fence,
        require_fence=False,
        validate_format=False,
    )
    locked_ctx = open_locked_mutation_context(
        cfg,
        lock_scope=lock_scope,
        fence=fence,
        require_fence=False,
        validate_format=False,
    )
    return handle, locked_ctx


def allocate_submission_ranks(
    cfg: RootConfig,
    *,
    count: int,
    position_intent: str | None = None,
    locked_ctx: LockedMutationContext | None = None,
    session: TruthCommitSession | None = None,
) -> list[int]:
    """Allocate delayed queue_rank values for a Submission under rank_authority.lock."""
    ctx = locked_ctx if locked_ctx is not None else open_locked_mutation_context(cfg, validate_format=False)
    direction = "front" if position_intent == "front" else "back"
    ranks = allocate_ranks_for_transition(
        ctx,
        count=count,
        direction=direction,
        session=session,
    )
    return list(ranks)


def _read_persisted_submission_state(cfg: RootConfig, operation_id: str) -> str | None:
    sub_file = submission_path(cfg.shared_root, operation_id)
    if not sub_file.exists():
        return None
    sdoc = read_json(sub_file)
    sub_op = (sdoc.get("submission") or sdoc.get("operation")) if isinstance(sdoc, dict) else None
    sub_state = sub_op.get("state") if isinstance(sub_op, dict) else None
    return sub_state if isinstance(sub_state, str) else None


def require_submission_abortable(
    cfg: RootConfig,
    operation_id: str,
    *,
    outcome_unknown: bool = False,
) -> None:
    """Enforce the durable-commit guard before any Submission abort or rollback."""
    if outcome_unknown:
        raise ReadyV3StorageError(
            f"Refusing to abort ready_v3 for Submission {operation_id!r} with OutcomeUnknown state."
        )
    sub_file = submission_path(cfg.shared_root, operation_id)
    if sub_file.exists():
        try:
            sub_state = _read_persisted_submission_state(cfg, operation_id)
        except (OSError, ValueError) as exc:
            raise ReadyV3StorageError(
                f"Refusing to abort ready_v3 for Submission {operation_id!r}: unreadable record: {exc}"
            ) from exc
        if sub_state == "committed":
            raise ReadyV3StorageError(f"Refusing to abort ready_v3 for already-committed Submission {operation_id!r}.")


@dataclass(frozen=True, slots=True)
class SubmissionTransactionOutcome:
    """Result of executing Submission's prepare/commit/publish/clear_intent lifecycle."""

    prepared: PreparedTransition
    truth_result: TruthCommitResult
    publication_result: PublicationResult
    marker_cleared: bool
    clear_error: BaseException | None = None


def prepare_submission_transition(
    cfg: RootConfig,
    operation_id: str,
    candidates: Sequence[TaskRecord],
    *,
    fence: MutationFenceCapability | None = None,
) -> tuple[MutationCoordinator, LockedMutationContext, TransitionPlan, PreparedTransition]:
    """Steps 1 & 2: Plan and persist the Submission write-ahead dirty marker."""
    coordinator = MutationCoordinator(cfg)
    handle, locked_ctx = open_submission_contexts(cfg, fence=fence)
    op_id = submission_dirty_op_id(operation_id)
    plan = coordinator.plan_transition(
        handle,
        TaskTransitionKind.SUBMISSION,
        current_tasks=candidates,
        op_id=op_id,
        submission_op_id=operation_id,
    )
    locked_ctx.before_write()
    prepared_op_id = coordinator.index.prepare_submission(operation_id, candidates)
    prepared = PreparedTransition(
        plan=plan,
        op_id=prepared_op_id,
        policy=plan.policy,
        before_tasks=(),
        planned_after_tasks=tuple(candidates),
    )
    return coordinator, locked_ctx, plan, prepared


def _publish_committed_submission(
    coordinator: MutationCoordinator,
    locked_ctx: LockedMutationContext,
    prepared: PreparedTransition,
    truth_result: TruthCommitResult,
    *,
    verify: bool = True,
) -> PublicationResult:
    """Publish committed Submission tasks via ReadyIndex.commit_submission."""
    if truth_result.outcome is TruthOutcome.DEFINITELY_NOT_COMMITTED:
        return PublicationResult(outcome=PublicationOutcome.NOT_PUBLISHED)
    if truth_result.outcome is TruthOutcome.OUTCOME_UNKNOWN:
        return PublicationResult(outcome=PublicationOutcome.UNKNOWN)

    fence_fn = locked_ctx.fence.before_write if locked_ctx.fence is not None else None
    try:
        locked_ctx.before_write()
    except Exception as exc:
        return PublicationResult(outcome=PublicationOutcome.UNPUBLISHED, error=exc)

    operation_id = prepared.plan.submission_op_id or prepared.op_id.removeprefix("sub_")
    try:
        if fence_fn is not None:
            new_rev = coordinator.index.commit_submission(
                operation_id,
                truth_result.after_tasks,
                op_id=prepared.op_id,
                verify=verify,
                mutation_fence=fence_fn,
            )
        else:
            new_rev = coordinator.index.commit_submission(
                operation_id,
                truth_result.after_tasks,
                op_id=prepared.op_id,
                verify=verify,
            )
    except Exception as exc:
        return PublicationResult(outcome=PublicationOutcome.UNKNOWN, error=exc)
    return PublicationResult(outcome=PublicationOutcome.PUBLISHED, index_revision=new_rev)


def execute_prepared_submission_transition(
    coordinator: MutationCoordinator,
    locked_ctx: LockedMutationContext,
    prepared: PreparedTransition,
    *,
    commit_fn: Callable[[TruthCommitSession], Sequence[TaskRecord]],
    has_preexisting_committing_evidence: bool = False,
    verify_publication: bool = True,
) -> SubmissionTransactionOutcome:
    """Steps 3, 4 & 5: Execute truth commit, ReadyIndex publication, and intent retirement."""
    truth_result = coordinator.commit_truth(
        locked_ctx,
        prepared,
        commit_fn=commit_fn,
        has_preexisting_committing_evidence=has_preexisting_committing_evidence,
    )
    if truth_result.outcome is TruthOutcome.COMMITTED and truth_result.value is not None:
        committed_tasks = tuple(truth_result.value)
        truth_result = replace(truth_result, after_tasks=committed_tasks)

    publication_result = _publish_committed_submission(
        coordinator,
        locked_ctx,
        prepared,
        truth_result,
        verify=verify_publication,
    )
    marker_cleared, clear_error = coordinator.clear_intent(
        locked_ctx,
        prepared.op_id,
        truth_result.outcome,
        publication_result.outcome,
    )
    return SubmissionTransactionOutcome(
        prepared=prepared,
        truth_result=truth_result,
        publication_result=publication_result,
        marker_cleared=marker_cleared,
        clear_error=clear_error,
    )


def recover_committed_submission_index(
    cfg: RootConfig,
    operation_id: str,
    tasks: Sequence[TaskRecord],
    *,
    fence: MutationFenceCapability | None = None,
    verify: bool = True,
) -> PublicationResult:
    """Finish ReadyIndex publication and clear the dirty marker for a committed Submission."""
    sub_file = submission_path(cfg.shared_root, operation_id)
    if sub_file.exists():
        try:
            sub_state = _read_persisted_submission_state(cfg, operation_id)
        except (OSError, ValueError) as exc:
            raise ReadyV3StorageError(
                f"Cannot commit ready_v3 for Submission {operation_id!r}: unreadable record: {exc}"
            ) from exc
        if sub_state != "committed":
            raise ReadyV3StorageError(f"Cannot commit ready_v3 for Submission {operation_id!r} in state {sub_state!r}.")

    coordinator = MutationCoordinator(cfg)
    handle, locked_ctx = open_submission_contexts(cfg, fence=fence)
    op_id = submission_dirty_op_id(operation_id)
    plan = coordinator.plan_transition(
        handle,
        TaskTransitionKind.SUBMISSION,
        current_tasks=tasks,
        op_id=op_id,
        submission_op_id=operation_id,
    )
    prepared = PreparedTransition(
        plan=plan,
        op_id=plan.op_id,
        policy=plan.policy,
        before_tasks=(),
        planned_after_tasks=tuple(tasks),
    )
    truth_result = TruthCommitResult(
        outcome=TruthOutcome.COMMITTED,
        after_tasks=tuple(tasks),
    )
    publication_result = _publish_committed_submission(
        coordinator,
        locked_ctx,
        prepared,
        truth_result,
        verify=verify,
    )
    marker_cleared, clear_error = coordinator.clear_intent(
        locked_ctx,
        prepared.op_id,
        truth_result.outcome,
        publication_result.outcome,
    )
    if publication_result.outcome is not PublicationOutcome.PUBLISHED:
        if publication_result.error is not None:
            raise publication_result.error
        raise ReadyV3StorageError(
            f"ReadyIndex publication for committed Submission {operation_id!r} "
            f"ended with {publication_result.outcome!r}."
        )
    if not marker_cleared and clear_error is not None:
        raise clear_error
    return publication_result


def retire_aborted_submission_task_index(cfg: RootConfig, task: TaskRecord) -> int:
    """Retire one staged Task from ReadyIndex during proven-non-committed abort cleanup."""
    return ReadyIndex(cfg).publish_locked(
        previous_task=task,
        current_task=None,
        allow_committed_recovery=True,
    )


def abort_submission_index(
    cfg: RootConfig,
    operation_id: str,
    tasks: Sequence[TaskRecord] = (),
    *,
    outcome_unknown: bool = False,
) -> int:
    """Abort staged ReadyIndex state for a proven non-committed Submission."""
    require_submission_abortable(cfg, operation_id, outcome_unknown=outcome_unknown)
    return ReadyIndex(cfg).abort_submission(
        operation_id,
        tasks,
        op_id=submission_dirty_op_id(operation_id),
        outcome_unknown=False,
    )


__all__ = [
    "SUBMISSION_TRANSITION_POLICY",
    "SubmissionTransactionOutcome",
    "abort_submission_index",
    "allocate_submission_ranks",
    "execute_prepared_submission_transition",
    "open_submission_contexts",
    "prepare_submission_transition",
    "recover_committed_submission_index",
    "require_submission_abortable",
    "retire_aborted_submission_task_index",
    "submission_dirty_op_id",
]
