"""Write-ahead 5-step mutation coordinator for readiness-affecting qexp transitions."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, TypeVar

from ..config_types import RootConfig
from .admission_contexts import LockedMutationContext, WriteHandle
from .mutation_contracts import (
    MutationFenceCapability,
    PublicationOutcome,
    TaskTransitionKind,
    TruthOutcome,
    should_clear_intent,
)
from .rank_authority import allocate_back, allocate_front
from .ready_v3.facade import ReadyIndex
from .ready_v3.layout import BucketAddress, bucket_address_for_task, task_is_ready_v3_indexable
from .ready_v3.store import BucketEntry, BucketMutation
from .records import TaskRecord, new_id
from .store import AtomicReplaceError, fenced_mutations

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class TransitionPolicy:
    """Per-TaskTransitionKind transaction, subset-cap, and generation policy."""

    kind: TaskTransitionKind
    allow_subset_cap_overflow: bool = False
    allow_degraded_index: bool = False
    allocates_rank: bool = False
    bumps_ready_generation: bool = False
    retires_index_only: bool = False
    uses_operation_commit_point: bool = False


TRANSITION_POLICIES: Mapping[TaskTransitionKind, TransitionPolicy] = MappingProxyType(
    {
        TaskTransitionKind.ORDINARY_QUEUE_CONTROL: TransitionPolicy(
            kind=TaskTransitionKind.ORDINARY_QUEUE_CONTROL,
            allow_subset_cap_overflow=False,
            allow_degraded_index=False,
            allocates_rank=False,
            bumps_ready_generation=True,
            retires_index_only=False,
            uses_operation_commit_point=False,
        ),
        TaskTransitionKind.PRELAUNCH_REQUEUE: TransitionPolicy(
            kind=TaskTransitionKind.PRELAUNCH_REQUEUE,
            allow_subset_cap_overflow=True,
            allow_degraded_index=True,
            allocates_rank=False,
            bumps_ready_generation=True,
            retires_index_only=False,
            uses_operation_commit_point=False,
        ),
        TaskTransitionKind.SUBMISSION: TransitionPolicy(
            kind=TaskTransitionKind.SUBMISSION,
            allow_subset_cap_overflow=False,
            allow_degraded_index=False,
            allocates_rank=True,
            bumps_ready_generation=False,
            retires_index_only=False,
            uses_operation_commit_point=True,
        ),
        TaskTransitionKind.CLAIM: TransitionPolicy(
            kind=TaskTransitionKind.CLAIM,
            allow_subset_cap_overflow=False,
            allow_degraded_index=False,
            allocates_rank=False,
            bumps_ready_generation=False,
            retires_index_only=True,
            uses_operation_commit_point=False,
        ),
        TaskTransitionKind.QUEUED_CANCELLATION: TransitionPolicy(
            kind=TaskTransitionKind.QUEUED_CANCELLATION,
            allow_subset_cap_overflow=False,
            allow_degraded_index=False,
            allocates_rank=False,
            bumps_ready_generation=False,
            retires_index_only=True,
            uses_operation_commit_point=False,
        ),
        TaskTransitionKind.ATTEMPT_TERMINAL: TransitionPolicy(
            kind=TaskTransitionKind.ATTEMPT_TERMINAL,
            allow_subset_cap_overflow=False,
            allow_degraded_index=False,
            allocates_rank=False,
            bumps_ready_generation=False,
            retires_index_only=True,
            uses_operation_commit_point=False,
        ),
    }
)


def get_transition_policy(transition_kind: TaskTransitionKind) -> TransitionPolicy:
    """Return the immutable TransactionPolicy for *transition_kind*."""
    if not isinstance(transition_kind, TaskTransitionKind):
        raise TypeError(f"transition_kind must be TaskTransitionKind, got {transition_kind!r}")
    return TRANSITION_POLICIES[transition_kind]


@dataclass(frozen=True, slots=True)
class TransitionPlan:
    """Step 1 output: optimistic pre-flight plan for a readiness-affecting transition."""

    transition_kind: TaskTransitionKind
    policy: TransitionPolicy
    op_id: str
    task_ids: tuple[str, ...]
    old_bucket_keys: tuple[str, ...]
    new_buckets: tuple[BucketAddress, ...]
    expected_ready_gen: Mapping[str, int]
    submission_op_id: str | None = None
    removals_by_bucket: Mapping[str, frozenset[str]] | None = None


@dataclass(frozen=True, slots=True)
class PreparedTransition:
    """Step 2 output: authoritative locked plan with persisted write-ahead dirty marker."""

    plan: TransitionPlan
    op_id: str
    policy: TransitionPolicy
    before_tasks: tuple[TaskRecord, ...] = ()
    planned_after_tasks: tuple[TaskRecord, ...] = ()


@dataclass(frozen=True, slots=True)
class TruthWriteStep:
    """One independent shared-truth write step executed under CW-27 per-write fencing."""

    name: str
    execute: Callable[[], Any]


class _FencedBeforeFirstWriteError(RuntimeError):
    """Internal signal that fencing aborted before any shared-truth write was issued."""

    def __init__(self, cause: BaseException) -> None:
        super().__init__(str(cause))
        self.cause = cause


class _FencedAfterPartialWriteError(RuntimeError):
    """Internal signal that fencing aborted after at least one shared-truth write or committing evidence."""

    def __init__(self, cause: BaseException, step_name: str) -> None:
        super().__init__(f"Fenced after partial write before step {step_name!r}: {cause}")
        self.cause = cause
        self.step_name = step_name


class _PreReplaceWriteError(RuntimeError):
    """The first callback failed before one replacement, possibly after earlier writes."""

    def __init__(self, cause: BaseException) -> None:
        super().__init__(str(cause))
        self.cause = cause


class TruthCommitSession:
    """Per-write CW-27 fencing and side-effect tracker for Step 3 (commit_truth)."""

    def __init__(
        self,
        locked_ctx: LockedMutationContext,
        *,
        has_preexisting_committing_evidence: bool = False,
    ) -> None:
        self._locked_ctx = locked_ctx
        self._has_preexisting_committing_evidence = bool(has_preexisting_committing_evidence)
        self.writes_attempted: int = 0
        self.writes_completed: int = 0
        self.completed_steps: list[str] = []

    @property
    def has_preexisting_committing_evidence(self) -> bool:
        """Return True when replay observed pre-existing committing Operation/truth evidence."""
        return self._has_preexisting_committing_evidence

    def perform_write(self, step_name: str, fn: Callable[[], T]) -> T:
        """Verify fence, then execute one independent shared-truth write."""
        fence_fn = self._locked_ctx.fence.before_write if self._locked_ctx.fence is not None else None
        try:
            self._locked_ctx.before_write()
        except Exception as exc:
            if self.writes_attempted == 0 and not self._has_preexisting_committing_evidence:
                raise _FencedBeforeFirstWriteError(exc) from exc
            raise _FencedAfterPartialWriteError(exc, step_name) from exc

        is_first_write = self.writes_attempted == 0 and not self._has_preexisting_committing_evidence
        self.writes_attempted += 1
        try:
            with fenced_mutations(self._locked_ctx.config.shared_root, fence_fn):
                result = fn()
        except AtomicReplaceError as exc:
            if is_first_write and exc.stage == "pre_replace":
                raise _PreReplaceWriteError(exc) from exc
            raise
        self.writes_completed += 1
        self.completed_steps.append(step_name)
        return result


@dataclass(frozen=True, slots=True)
class TruthCommitResult:
    """Step 3 output: orthogonal TruthOutcome + committed Task/rank evidence."""

    outcome: TruthOutcome
    after_tasks: tuple[TaskRecord, ...] = ()
    mutations: tuple[BucketMutation, ...] | None = None
    allocated_ranks: tuple[int, ...] = ()
    writes_attempted: int = 0
    writes_completed: int = 0
    completed_steps: tuple[str, ...] = ()
    value: Any = None
    error: BaseException | None = None


@dataclass(frozen=True, slots=True)
class PublicationResult:
    """Step 4 output: sidecar ReadyIndex publication outcome and resulting index_revision."""

    outcome: PublicationOutcome
    index_revision: int | None = None
    error: BaseException | None = None


@dataclass(frozen=True, slots=True)
class MutationTransactionResult:
    """End-to-end 5-step write-ahead transaction outcome."""

    op_id: str
    transition_kind: TaskTransitionKind
    truth_outcome: TruthOutcome
    publication_outcome: PublicationOutcome
    marker_cleared: bool
    index_revision: int | None = None
    before_tasks: tuple[TaskRecord, ...] = ()
    after_tasks: tuple[TaskRecord, ...] = ()
    allocated_ranks: tuple[int, ...] = ()
    truth_result: TruthCommitResult | None = None
    publication_result: PublicationResult | None = None
    clear_error: BaseException | None = None


def _derive_bucket_scope_from_tasks(
    previous_tasks: Sequence[TaskRecord],
    current_tasks: Sequence[TaskRecord],
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[BucketAddress, ...], dict[str, int], dict[str, set[str]]]:
    task_ids: list[str] = []
    seen_ids: set[str] = set()
    old_bkeys: set[str] = set()
    new_buckets_by_key: dict[str, BucketAddress] = {}
    expected_gen: dict[str, int] = {}
    removals: dict[str, set[str]] = {}

    for task in previous_tasks:
        if task.task_id not in seen_ids:
            seen_ids.add(task.task_id)
            task_ids.append(task.task_id)
        if task_is_ready_v3_indexable(task):
            bkey = bucket_address_for_task(task).bucket_key
            old_bkeys.add(bkey)
            removals.setdefault(bkey, set()).add(task.task_id)

    for task in current_tasks:
        if task.task_id not in seen_ids:
            seen_ids.add(task.task_id)
            task_ids.append(task.task_id)
        expected_gen[task.task_id] = int(task.ready_generation)
        if task_is_ready_v3_indexable(task):
            addr = bucket_address_for_task(task)
            new_buckets_by_key[addr.bucket_key] = addr

    for tid in task_ids:
        expected_gen.setdefault(tid, 0)

    return (
        tuple(task_ids),
        tuple(sorted(old_bkeys)),
        tuple(new_buckets_by_key[k] for k in sorted(new_buckets_by_key)),
        expected_gen,
        removals,
    )


def _build_bucket_mutations(
    previous_tasks: Sequence[TaskRecord],
    current_tasks: Sequence[TaskRecord],
) -> list[BucketMutation]:
    prev_by_id = {task.task_id: task for task in previous_tasks}
    curr_by_id = {task.task_id: task for task in current_tasks}
    ordered_ids = sorted(set(prev_by_id) | set(curr_by_id))
    mutations: list[BucketMutation] = []
    for tid in ordered_ids:
        prev = prev_by_id.get(tid)
        curr = curr_by_id.get(tid)
        old_bkey = (
            bucket_address_for_task(prev).bucket_key if prev is not None and task_is_ready_v3_indexable(prev) else None
        )
        new_addr = bucket_address_for_task(curr) if curr is not None and task_is_ready_v3_indexable(curr) else None
        new_entry = (
            BucketEntry(
                queue_rank=int(curr.queue_rank),
                task_id=curr.task_id,
                ready_gen=int(curr.ready_generation),
            )
            if curr is not None and new_addr is not None and curr.queue_rank is not None
            else None
        )
        if old_bkey is None and new_addr is None:
            continue
        mutations.append(
            BucketMutation(
                task_id=tid,
                old_bucket_key=old_bkey,
                new_bucket=new_addr,
                new_entry=new_entry,
            )
        )
    return mutations


def allocate_ranks_for_transition(
    locked_ctx: LockedMutationContext,
    *,
    count: int = 1,
    direction: Literal["back", "front"] = "back",
    session: TruthCommitSession | None = None,
) -> tuple[int, ...]:
    """Allocate delayed queue_rank values under independent short-lived rank_authority.lock."""
    if direction not in {"back", "front"}:
        raise ValueError(f"direction must be 'back' or 'front', got {direction!r}")
    allocator = allocate_back if direction == "back" else allocate_front
    fence_fn = locked_ctx.fence.before_write if locked_ctx.fence is not None else None

    def _do_allocate() -> tuple[int, ...]:
        return tuple(allocator(locked_ctx.config, count=count, mutation_fence=fence_fn))

    if session is not None:
        return session.perform_write(f"allocate_rank_{direction}", _do_allocate)
    locked_ctx.before_write()
    return _do_allocate()


class MutationCoordinator:
    """Kernel-owned 5-step write-ahead coordinator for readiness-affecting Task/Group mutations."""

    def __init__(self, cfg: RootConfig) -> None:
        if not isinstance(cfg, RootConfig):
            raise TypeError(f"MutationCoordinator requires RootConfig, got {type(cfg).__name__}.")
        self.cfg = cfg
        self.index = ReadyIndex(cfg)

    def _validate_locked_context(self, locked_ctx: LockedMutationContext) -> None:
        if not isinstance(locked_ctx, LockedMutationContext):
            raise TypeError(f"Expected LockedMutationContext, got {type(locked_ctx).__name__}.")
        if locked_ctx.config.shared_root != self.cfg.shared_root:
            raise ValueError("LockedMutationContext.config.shared_root does not match MutationCoordinator.cfg.")

    def plan_transition(
        self,
        handle: WriteHandle,
        transition_kind: TaskTransitionKind,
        *,
        previous_tasks: Sequence[TaskRecord] = (),
        current_tasks: Sequence[TaskRecord] = (),
        task_ids: Sequence[str] | None = None,
        old_bucket_keys: Sequence[str] = (),
        new_buckets: Sequence[BucketAddress] = (),
        expected_ready_gen: Mapping[str, int] | None = None,
        op_id: str | None = None,
        submission_op_id: str | None = None,
        removals_by_bucket: Mapping[str, Sequence[str] | set[str] | frozenset[str]] | None = None,
    ) -> TransitionPlan:
        """Step 1: Optimistic pre-flight target discovery and policy resolution."""
        if not isinstance(handle, WriteHandle):
            raise TypeError(f"Expected WriteHandle, got {type(handle).__name__}.")
        if handle.config.shared_root != self.cfg.shared_root:
            raise ValueError("WriteHandle.config.shared_root does not match MutationCoordinator.cfg.")
        policy = get_transition_policy(transition_kind)
        resolved_op_id = op_id or new_id()

        if task_ids is None:
            if not previous_tasks and not current_tasks:
                raise ValueError("plan_transition requires either task_ids or previous_tasks/current_tasks.")
            t_ids, old_keys, new_addrs, gen_map, derived_removals = _derive_bucket_scope_from_tasks(
                previous_tasks,
                current_tasks,
            )
            if expected_ready_gen is not None:
                gen_map = dict(expected_ready_gen)
            if removals_by_bucket is not None:
                frozen_removals: Mapping[str, frozenset[str]] | None = {
                    k: frozenset(v) for k, v in removals_by_bucket.items()
                }
            else:
                frozen_removals = {k: frozenset(v) for k, v in derived_removals.items()} if derived_removals else None
        else:
            t_ids = tuple(task_ids)
            old_keys = tuple(sorted({k for k in old_bucket_keys if k}))
            new_addrs = tuple(new_buckets)
            gen_map = dict(expected_ready_gen or {})
            frozen_removals = (
                {k: frozenset(v) for k, v in removals_by_bucket.items()} if removals_by_bucket is not None else None
            )

        return TransitionPlan(
            transition_kind=transition_kind,
            policy=policy,
            op_id=resolved_op_id,
            task_ids=t_ids,
            old_bucket_keys=old_keys,
            new_buckets=new_addrs,
            expected_ready_gen=MappingProxyType(dict(gen_map)),
            submission_op_id=submission_op_id,
            removals_by_bucket=MappingProxyType(dict(frozen_removals)) if frozen_removals is not None else None,
        )

    def prepare_locked(
        self,
        locked_ctx: LockedMutationContext,
        plan: TransitionPlan,
        *,
        before_tasks: Sequence[TaskRecord] = (),
        planned_after_tasks: Sequence[TaskRecord] = (),
    ) -> PreparedTransition:
        """Step 2: Authoritative prepare under projection leaf locks; persists dirty marker and releases leaf locks."""
        self._validate_locked_context(locked_ctx)
        fence_fn = locked_ctx.fence.before_write if locked_ctx.fence is not None else None
        locked_ctx.before_write()

        removals_arg = (
            {k: set(v) for k, v in plan.removals_by_bucket.items()} if plan.removals_by_bucket is not None else None
        )
        op_id = self.index.prepare_locked(
            task_ids=plan.task_ids,
            old_bucket_keys=plan.old_bucket_keys,
            new_buckets=plan.new_buckets,
            expected_ready_gen=plan.expected_ready_gen,
            op_id=plan.op_id,
            submission_op_id=plan.submission_op_id,
            removals_by_bucket=removals_arg,
            allow_subset_cap_overflow=plan.policy.allow_subset_cap_overflow,
            mutation_fence=fence_fn,
        )
        return PreparedTransition(
            plan=plan,
            op_id=op_id,
            policy=plan.policy,
            before_tasks=tuple(before_tasks),
            planned_after_tasks=tuple(planned_after_tasks),
        )

    def _pre_replace_outcome(self, prepared: PreparedTransition) -> TruthOutcome:
        # A callback may save the Task before a later checkpoint or projection replace fails.
        from .tasks import load_task

        plan = prepared.plan
        if not prepared.before_tasks or plan.transition_kind not in (
            TaskTransitionKind.ORDINARY_QUEUE_CONTROL,
            TaskTransitionKind.QUEUED_CANCELLATION,
        ):
            return TruthOutcome.DEFINITELY_NOT_COMMITTED
        try:
            (task_id,) = plan.task_ids
            (before,) = prepared.before_tasks
            (after,) = prepared.planned_after_tasks
            if before is after or not before.task_id == after.task_id == task_id:
                return TruthOutcome.OUTCOME_UNKNOWN
            original = before.to_dict()
            if original != after.to_dict():
                current = load_task(self.cfg, task_id)
                if current.task_id == task_id and current.to_dict() == original:
                    return TruthOutcome.DEFINITELY_NOT_COMMITTED
        except Exception:
            # Evidence failure must not replace the original write error.
            return TruthOutcome.OUTCOME_UNKNOWN
        return TruthOutcome.OUTCOME_UNKNOWN

    def commit_truth(
        self,
        locked_ctx: LockedMutationContext,
        prepared: PreparedTransition,
        *,
        commit_fn: Callable[[TruthCommitSession], Any] | None = None,
        write_steps: Sequence[TruthWriteStep] = (),
        after_tasks: Sequence[TaskRecord] | None = None,
        mutations: Sequence[BucketMutation] | None = None,
        has_preexisting_committing_evidence: bool = False,
    ) -> TruthCommitResult:
        """Step 3: Execute authoritative truth writes with CW-27 per-write fencing and 3-way TruthOutcome."""
        self._validate_locked_context(locked_ctx)
        if commit_fn is not None and write_steps:
            raise ValueError("commit_truth accepts either commit_fn or write_steps, not both.")

        session = TruthCommitSession(
            locked_ctx,
            has_preexisting_committing_evidence=has_preexisting_committing_evidence,
        )
        result_value: Any = None
        try:
            if commit_fn is not None:
                result_value = commit_fn(session)
            else:
                for step in write_steps:
                    result_value = session.perform_write(step.name, step.execute)
        except _FencedBeforeFirstWriteError as exc:
            return TruthCommitResult(
                outcome=TruthOutcome.DEFINITELY_NOT_COMMITTED,
                writes_attempted=session.writes_attempted,
                writes_completed=session.writes_completed,
                completed_steps=tuple(session.completed_steps),
                error=exc.cause,
            )
        except _PreReplaceWriteError as exc:
            return TruthCommitResult(
                outcome=self._pre_replace_outcome(prepared),
                writes_attempted=session.writes_attempted,
                writes_completed=session.writes_completed,
                completed_steps=tuple(session.completed_steps),
                error=exc.cause,
            )
        except _FencedAfterPartialWriteError as exc:
            return TruthCommitResult(
                outcome=TruthOutcome.OUTCOME_UNKNOWN,
                writes_attempted=session.writes_attempted,
                writes_completed=session.writes_completed,
                completed_steps=tuple(session.completed_steps),
                error=exc.cause,
            )
        except Exception as exc:
            return TruthCommitResult(
                outcome=TruthOutcome.OUTCOME_UNKNOWN,
                writes_attempted=session.writes_attempted,
                writes_completed=session.writes_completed,
                completed_steps=tuple(session.completed_steps),
                error=exc,
            )

        resolved_after = tuple(after_tasks) if after_tasks is not None else prepared.planned_after_tasks
        resolved_mutations = tuple(mutations) if mutations is not None else None
        return TruthCommitResult(
            outcome=TruthOutcome.COMMITTED,
            after_tasks=resolved_after,
            mutations=resolved_mutations,
            writes_attempted=session.writes_attempted,
            writes_completed=session.writes_completed,
            completed_steps=tuple(session.completed_steps),
            value=result_value,
        )

    def publish_locked(
        self,
        locked_ctx: LockedMutationContext,
        prepared: PreparedTransition,
        truth_result: TruthCommitResult,
        *,
        verify: bool = True,
        always_bump_index_revision: bool = True,
    ) -> PublicationResult:
        """Step 4: Update ReadyIndex under peer projection leaf locks and release them before returning."""
        self._validate_locked_context(locked_ctx)
        if truth_result.outcome is TruthOutcome.DEFINITELY_NOT_COMMITTED:
            return PublicationResult(outcome=PublicationOutcome.NOT_PUBLISHED)
        if truth_result.outcome is TruthOutcome.OUTCOME_UNKNOWN:
            return PublicationResult(outcome=PublicationOutcome.UNKNOWN)

        fence_fn = locked_ctx.fence.before_write if locked_ctx.fence is not None else None
        try:
            locked_ctx.before_write()
        except Exception as exc:
            return PublicationResult(outcome=PublicationOutcome.UNPUBLISHED, error=exc)

        if truth_result.mutations is not None:
            mutations_list = list(truth_result.mutations)
        else:
            mutations_list = _build_bucket_mutations(prepared.before_tasks, truth_result.after_tasks)

        try:
            new_rev = self.index.publish_locked(
                mutations=mutations_list,
                op_id=prepared.op_id,
                delete_marker=False,
                verify=verify,
                always_bump_index_revision=always_bump_index_revision,
                allow_committed_recovery=prepared.policy.uses_operation_commit_point,
                allow_subset_cap_overflow=prepared.policy.allow_subset_cap_overflow,
                mutation_fence=fence_fn,
            )
        except Exception as exc:
            return PublicationResult(outcome=PublicationOutcome.UNKNOWN, error=exc)

        return PublicationResult(outcome=PublicationOutcome.PUBLISHED, index_revision=new_rev)

    def clear_intent(
        self,
        locked_ctx: LockedMutationContext,
        op_id: str,
        truth_outcome: TruthOutcome,
        publication_outcome: PublicationOutcome,
    ) -> tuple[bool, BaseException | None]:
        """Step 5: Retire ONLY this operation's intent marker strictly by (truth_outcome, publication_outcome)."""
        self._validate_locked_context(locked_ctx)
        if not should_clear_intent(truth_outcome, publication_outcome):
            return False, None

        fence_fn = locked_ctx.fence.before_write if locked_ctx.fence is not None else None
        try:
            locked_ctx.before_write()
            self.index.clear_dirty(op_id, mutation_fence=fence_fn)
        except Exception as exc:
            return False, exc
        return True, None

    def execute_transition(
        self,
        handle: WriteHandle,
        locked_ctx: LockedMutationContext,
        transition_kind: TaskTransitionKind,
        *,
        previous_tasks: Sequence[TaskRecord] = (),
        current_tasks: Sequence[TaskRecord] = (),
        task_ids: Sequence[str] | None = None,
        old_bucket_keys: Sequence[str] = (),
        new_buckets: Sequence[BucketAddress] = (),
        expected_ready_gen: Mapping[str, int] | None = None,
        op_id: str | None = None,
        submission_op_id: str | None = None,
        removals_by_bucket: Mapping[str, Sequence[str] | set[str] | frozenset[str]] | None = None,
        commit_fn: Callable[[TruthCommitSession], Any] | None = None,
        write_steps: Sequence[TruthWriteStep] = (),
        mutations: Sequence[BucketMutation] | None = None,
        has_preexisting_committing_evidence: bool = False,
        verify_publication: bool = True,
    ) -> MutationTransactionResult:
        """Execute the full 5-step write-ahead skeleton with strict marker cleanup semantics."""
        plan = self.plan_transition(
            handle,
            transition_kind,
            previous_tasks=previous_tasks,
            current_tasks=current_tasks,
            task_ids=task_ids,
            old_bucket_keys=old_bucket_keys,
            new_buckets=new_buckets,
            expected_ready_gen=expected_ready_gen,
            op_id=op_id,
            submission_op_id=submission_op_id,
            removals_by_bucket=removals_by_bucket,
        )
        prepared = self.prepare_locked(
            locked_ctx,
            plan,
            before_tasks=previous_tasks,
            planned_after_tasks=current_tasks,
        )
        truth_result = self.commit_truth(
            locked_ctx,
            prepared,
            commit_fn=commit_fn,
            write_steps=write_steps,
            after_tasks=current_tasks if commit_fn is None else None,
            mutations=mutations,
            has_preexisting_committing_evidence=has_preexisting_committing_evidence,
        )
        publication_result = self.publish_locked(
            locked_ctx,
            prepared,
            truth_result,
            verify=verify_publication,
        )
        marker_cleared, clear_error = self.clear_intent(
            locked_ctx,
            prepared.op_id,
            truth_result.outcome,
            publication_result.outcome,
        )
        return MutationTransactionResult(
            op_id=prepared.op_id,
            transition_kind=transition_kind,
            truth_outcome=truth_result.outcome,
            publication_outcome=publication_result.outcome,
            marker_cleared=marker_cleared,
            index_revision=publication_result.index_revision,
            before_tasks=prepared.before_tasks,
            after_tasks=truth_result.after_tasks,
            allocated_ranks=truth_result.allocated_ranks,
            truth_result=truth_result,
            publication_result=publication_result,
            clear_error=clear_error,
        )


__all__ = [
    "MutationCoordinator",
    "MutationFenceCapability",
    "MutationTransactionResult",
    "PreparedTransition",
    "PublicationResult",
    "TRANSITION_POLICIES",
    "TransitionPlan",
    "TransitionPolicy",
    "TruthCommitResult",
    "TruthCommitSession",
    "TruthWriteStep",
    "allocate_ranks_for_transition",
    "get_transition_policy",
]
