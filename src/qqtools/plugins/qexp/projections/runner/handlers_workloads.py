"""Stateless Phase-2 workload obligation handlers for ``projections/runner``.

All four handlers execute with zero persisted leases and zero held shared locks
(in particular zero ``OBLIGATIONS(70)`` lock). Every authoritative state mutation
is delegated to idempotent, stale-safe ``ProjectStore`` primitives.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final, Literal

from ... import kernel, project
from .. import coverage as _cov
from .contracts import ProgressScope, RunnerContext, WaitScope, WorkBudget

WorkloadObligationKind = Literal[
    "submission_finalize",
    "group_cancel",
    "worker_remove",
    "gather_recovery",
]
WorkloadStepStatus = Literal[
    "progressed",
    "completed",
    "waiting",
    "noop_stale",
    "intervention",
    "superseded",
]

_BUDGET_RETRY_SECONDS: Final[int] = 1
_LOCK_RETRY_SECONDS: Final[int] = 1
_SHARED_RETRY_SECONDS: Final[int] = 2
_BACKOFF_RETRY_SECONDS: Final[int] = 5

_RETRY_AFTER_BY_WAIT_SCOPE: Final[dict[WaitScope, int]] = {
    WaitScope.BUDGET_EXHAUSTED: _BUDGET_RETRY_SECONDS,
    WaitScope.LOCK_CONTENDED: _LOCK_RETRY_SECONDS,
    WaitScope.SHARED: _SHARED_RETRY_SECONDS,
    WaitScope.RETRY_BACKOFF: _BACKOFF_RETRY_SECONDS,
}


def _freeze_mapping(mapping: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if mapping is None:
        return MappingProxyType({})
    return MappingProxyType(dict(mapping))


def _require_mapping_field(payload: Mapping[str, Any], key: str, *, context: str) -> Any:
    if key not in payload:
        raise kernel.ValidationError(f"missing_{key}", f"{context} payload is missing required key {key!r}.")
    return payload[key]


def _parse_progress_scope(cursor: Mapping[str, Any] | None, *, default: ProgressScope) -> ProgressScope:
    if not cursor:
        return default
    raw = cursor.get("progress_scope")
    if raw is None:
        return default
    if type(raw) is ProgressScope:
        return raw
    if type(raw) is str:
        try:
            return ProgressScope(raw)
        except ValueError:
            return default
    return default


def _retry_after_for_wait(wait_scope: WaitScope) -> int | None:
    return _RETRY_AFTER_BY_WAIT_SCOPE.get(wait_scope)


def _assert_phase2_lock_free(ctx: RunnerContext) -> None:
    """Enforce zero held locks (including ``OBLIGATIONS(70)``) on Phase-2 entry."""
    if ctx.locks is not None:
        ctx.locks.assert_stack_empty()
    ctx.store.locks.assert_stack_empty()


def _validate_common(
    ctx: RunnerContext,
    obligation: project.ObligationRecord,
    budget: WorkBudget,
    actor: kernel.VerifiedActor,
    *,
    expected_kind: WorkloadObligationKind,
) -> None:
    if type(ctx) is not RunnerContext:
        raise kernel.ValidationError("invalid_runner_context", "ctx must be a RunnerContext.")
    if type(obligation) is not project.ObligationRecord:
        raise kernel.ValidationError("invalid_obligation", "obligation must be a project.ObligationRecord.")
    if type(budget) is not WorkBudget:
        raise kernel.ValidationError("invalid_work_budget", "budget must be a kernel.WorkBudget.")
    if type(actor) is not kernel.VerifiedActor:
        raise kernel.ValidationError("invalid_actor", "actor must be a kernel.VerifiedActor.")
    actor.require(kernel.PrincipalCapabilities.ADVANCE_OBLIGATION, operation=f"handle_{expected_kind}")
    if obligation.obligation_kind != expected_kind:
        raise kernel.ValidationError(
            "obligation_kind_mismatch",
            f"Expected obligation_kind={expected_kind!r}, got {obligation.obligation_kind!r}.",
        )
    _assert_phase2_lock_free(ctx)


@dataclass(frozen=True, slots=True)
class WorkloadStepResult:
    """Uniform structured result returned by all four Phase-2 workload handlers."""

    obligation_id: kernel.OperationId
    obligation_kind: WorkloadObligationKind
    status: WorkloadStepStatus
    progress_scope: ProgressScope
    wait_scope: WaitScope
    completed: bool
    next_phase: str
    next_cursor: Mapping[str, Any]
    items_processed: int = 0
    idle_blocking: bool = True
    retry_after_seconds: int | None = None
    retirement_proof: Mapping[str, Any] | None = None
    reason: kernel.ReasonRef | None = None
    business_result: project.ObligationBusinessStepResult | None = None
    gather_outcome: project.GatherReconcileOutcome | None = None

    def __post_init__(self) -> None:
        if type(self.obligation_id) is not kernel.OperationId:
            raise kernel.ValidationError("invalid_obligation_id", "obligation_id must be OperationId.")
        if type(self.progress_scope) is not ProgressScope:
            raise kernel.ValidationError("invalid_progress_scope", "progress_scope must be ProgressScope.")
        if type(self.wait_scope) is not WaitScope:
            raise kernel.ValidationError("invalid_wait_scope", "wait_scope must be WaitScope.")
        kernel.require_strict_bool(self.completed, "completed")
        kernel.require_identifier(self.next_phase, "next_phase")
        kernel.require_strict_int(self.items_processed, "items_processed", min_value=0)
        kernel.require_strict_bool(self.idle_blocking, "idle_blocking")
        if self.retry_after_seconds is not None:
            kernel.require_strict_int(self.retry_after_seconds, "retry_after_seconds", min_value=1)
        if self.reason is not None and type(self.reason) is not kernel.ReasonRef:
            raise kernel.ValidationError("invalid_reason", "reason must be ReasonRef or None.")
        object.__setattr__(self, "next_cursor", _freeze_mapping(self.next_cursor))
        if self.retirement_proof is not None:
            object.__setattr__(self, "retirement_proof", _freeze_mapping(self.retirement_proof))


def _early_gate_result(
    ctx: RunnerContext,
    obligation: project.ObligationRecord,
    *,
    kind: WorkloadObligationKind,
) -> WorkloadStepResult | None:
    if obligation.state in project.TERMINAL_OBLIGATION_STATES:
        return WorkloadStepResult(
            obligation_id=obligation.obligation_id,
            obligation_kind=kind,
            status="noop_stale",
            progress_scope=ProgressScope.NONE,
            wait_scope=WaitScope.NONE,
            completed=False,
            next_phase="done",
            next_cursor=obligation.cursor,
            items_processed=0,
            idle_blocking=False,
            retry_after_seconds=None,
            reason=project.project_reason(project.ProjectReasonCode.OBLIGATION_CONFLICT),
        )
    if ctx.draining_only:
        return WorkloadStepResult(
            obligation_id=obligation.obligation_id,
            obligation_kind=kind,
            status="waiting",
            progress_scope=ProgressScope.NONE,
            wait_scope=WaitScope.DRAINING_ONLY,
            completed=False,
            next_phase=obligation.phase,
            next_cursor=obligation.cursor,
            items_processed=0,
            idle_blocking=True,
            retry_after_seconds=_SHARED_RETRY_SECONDS,
            reason=_cov.ProjectionReasonCode.INDEX_NOT_READY.to_ref()
            if obligation.phase == "repair"
            else project.project_reason(project.ProjectReasonCode.OBLIGATION_CONFLICT),
        )
    return None


def _budget_exhausted_result(
    obligation: project.ObligationRecord,
    *,
    kind: WorkloadObligationKind,
    items_processed: int = 0,
) -> WorkloadStepResult:
    return WorkloadStepResult(
        obligation_id=obligation.obligation_id,
        obligation_kind=kind,
        status="waiting",
        progress_scope=ProgressScope.NONE,
        wait_scope=WaitScope.BUDGET_EXHAUSTED,
        completed=False,
        next_phase=obligation.phase,
        next_cursor=obligation.cursor,
        items_processed=items_processed,
        idle_blocking=True,
        retry_after_seconds=_BUDGET_RETRY_SECONDS,
    )


def _from_business_result(
    obligation: project.ObligationRecord,
    res: project.ObligationBusinessStepResult,
    *,
    kind: WorkloadObligationKind,
    items_processed: int,
) -> WorkloadStepResult:
    next_phase = res.next_phase if res.next_phase is not None else obligation.phase
    next_cursor = res.next_cursor if res.next_cursor is not None else obligation.cursor
    processed = max(0, items_processed)

    if res.status in {"completed", "superseded"}:
        return WorkloadStepResult(
            obligation_id=obligation.obligation_id,
            obligation_kind=kind,
            status=res.status,
            progress_scope=ProgressScope.OBLIGATION_COMPLETE,
            wait_scope=WaitScope.NONE,
            completed=True,
            next_phase=next_phase,
            next_cursor=next_cursor,
            items_processed=processed,
            idle_blocking=False,
            retry_after_seconds=None,
            retirement_proof=res.retirement_proof,
            reason=res.reason,
            business_result=res,
        )
    if res.status == "noop_stale":
        return WorkloadStepResult(
            obligation_id=obligation.obligation_id,
            obligation_kind=kind,
            status="noop_stale",
            progress_scope=ProgressScope.NONE,
            wait_scope=WaitScope.NONE,
            completed=False,
            next_phase=next_phase,
            next_cursor=next_cursor,
            items_processed=processed,
            idle_blocking=False,
            retry_after_seconds=None,
            retirement_proof=res.retirement_proof,
            reason=res.reason,
            business_result=res,
        )
    if res.status == "intervention":
        wait_scope = res.wait_scope if res.wait_scope is not None else WaitScope.SHARED
        return WorkloadStepResult(
            obligation_id=obligation.obligation_id,
            obligation_kind=kind,
            status="intervention",
            progress_scope=ProgressScope.NONE,
            wait_scope=wait_scope,
            completed=False,
            next_phase=next_phase,
            next_cursor=next_cursor,
            items_processed=processed,
            idle_blocking=True,
            retry_after_seconds=None,
            retirement_proof=res.retirement_proof,
            reason=res.reason,
            business_result=res,
        )
    if res.status == "progressed":
        progress_scope = _parse_progress_scope(res.next_cursor, default=ProgressScope.SHARED)
        wait_scope = res.wait_scope if res.wait_scope is not None else WaitScope.NONE
        return WorkloadStepResult(
            obligation_id=obligation.obligation_id,
            obligation_kind=kind,
            status="progressed",
            progress_scope=progress_scope,
            wait_scope=wait_scope,
            completed=False,
            next_phase=next_phase,
            next_cursor=next_cursor,
            items_processed=processed,
            idle_blocking=res.idle_blocking,
            retry_after_seconds=_retry_after_for_wait(wait_scope),
            retirement_proof=res.retirement_proof,
            reason=res.reason,
            business_result=res,
        )

    # status == "waiting"
    progress_scope = _parse_progress_scope(res.next_cursor, default=ProgressScope.NONE)
    wait_scope = res.wait_scope if res.wait_scope is not None else WaitScope.SHARED
    return WorkloadStepResult(
        obligation_id=obligation.obligation_id,
        obligation_kind=kind,
        status="waiting",
        progress_scope=progress_scope,
        wait_scope=wait_scope,
        completed=False,
        next_phase=next_phase,
        next_cursor=next_cursor,
        items_processed=processed,
        idle_blocking=res.idle_blocking,
        retry_after_seconds=_retry_after_for_wait(wait_scope),
        retirement_proof=res.retirement_proof,
        reason=res.reason,
        business_result=res,
    )


def _extract_submission_operation_id(obligation: project.ObligationRecord) -> kernel.OperationId:
    target_op_id = kernel.OperationId(obligation.target_id)
    if "operation_id" in obligation.payload and obligation.payload["operation_id"] is not None:
        payload_op_id = kernel.OperationId(obligation.payload["operation_id"])
        if payload_op_id != target_op_id:
            raise kernel.ValidationError(
                "submission_operation_id_mismatch",
                f"Obligation payload operation_id {payload_op_id.value!r} != target_id {target_op_id.value!r}.",
            )
    return target_op_id


def _extract_group_cancel_target(obligation: project.ObligationRecord) -> kernel.GroupName:
    payload = obligation.payload
    raw_group = payload.get("group_name", obligation.target_id)
    group_name = kernel.GroupName(raw_group)
    target_group = kernel.GroupName(obligation.target_id)
    if group_name != target_group:
        raise kernel.ValidationError(
            "group_cancel_target_mismatch",
            f"Obligation payload group_name {group_name.value!r} != target_id {target_group.value!r}.",
        )
    if "obligation_id" in payload:
        payload_obl_id = kernel.OperationId(payload["obligation_id"])
        if payload_obl_id != obligation.obligation_id:
            raise kernel.ValidationError(
                "group_cancel_obligation_mismatch",
                f"Payload obligation_id {payload_obl_id.value!r} != {obligation.obligation_id.value!r}.",
            )
    if "high_watermark" in payload:
        kernel.require_strict_int(payload["high_watermark"], "payload.high_watermark", min_value=0)
    if "terminate_running" in payload:
        kernel.require_strict_bool(payload["terminate_running"], "payload.terminate_running")
    raw_intervals = payload.get("member_intervals")
    if raw_intervals is not None:
        if isinstance(raw_intervals, (str, bytes, bytearray)) or not isinstance(raw_intervals, (list, tuple)):
            raise kernel.ValidationError("invalid_member_intervals", "payload.member_intervals must be a sequence.")
        for entry in raw_intervals:
            project.GroupMemberInterval.from_dict(entry)
    return group_name


def _extract_worker_remove_request(
    obligation: project.ObligationRecord,
    *,
    updated_at: Any,
) -> project.WorkerRemovalStepRequest:
    payload = obligation.payload
    group_name = kernel.GroupName(_require_mapping_field(payload, "group_name", context="worker_remove"))
    machine_name = kernel.MachineName(_require_mapping_field(payload, "machine_name", context="worker_remove"))
    removal_obl_id = kernel.OperationId(
        _require_mapping_field(payload, "removal_obligation_id", context="worker_remove")
    )
    expected_epoch = kernel.require_strict_int(
        _require_mapping_field(payload, "expected_worker_state_epoch", context="worker_remove"),
        "payload.expected_worker_state_epoch",
        min_value=0,
    )
    terminate_running = kernel.require_strict_bool(
        payload.get("terminate_running", False),
        "payload.terminate_running",
    )
    if removal_obl_id != obligation.obligation_id:
        raise kernel.ValidationError(
            "worker_removal_obligation_mismatch",
            f"Payload removal_obligation_id {removal_obl_id.value!r} != {obligation.obligation_id.value!r}.",
        )
    expected_target = f"{group_name.value}:{machine_name.value}"
    if obligation.target_id != expected_target:
        raise kernel.ValidationError(
            "worker_removal_target_mismatch",
            f"Obligation target_id {obligation.target_id!r} != expected {expected_target!r}.",
        )
    return project.WorkerRemovalStepRequest(
        group_name=group_name,
        machine_name=machine_name,
        obligation_id=removal_obl_id,
        expected_worker_state_epoch=expected_epoch,
        terminate_running=terminate_running,
        cursor=dict(obligation.cursor),
        updated_at=updated_at,
    )


def _extract_gather_recovery_target(
    obligation: project.ObligationRecord,
) -> tuple[kernel.MachineName, kernel.Generation]:
    payload = obligation.payload
    machine_name = kernel.MachineName(_require_mapping_field(payload, "machine_name", context="gather_recovery"))
    expected_gen = kernel.Generation(_require_mapping_field(payload, "generation", context="gather_recovery"))
    if obligation.target_id and obligation.target_id != machine_name.value:
        raise kernel.ValidationError(
            "gather_recovery_target_mismatch",
            f"Obligation target_id {obligation.target_id!r} != machine_name {machine_name.value!r}.",
        )
    return machine_name, expected_gen


def handle_submission_finalize(
    ctx: RunnerContext,
    obligation: project.ObligationRecord,
    budget: WorkBudget,
    *,
    actor: kernel.VerifiedActor,
) -> WorkloadStepResult:
    """Advance a ``submission_finalize`` obligation for ``COMMITTED`` or ``ABORTED`` manifests."""
    _validate_common(ctx, obligation, budget, actor, expected_kind="submission_finalize")
    if (early := _early_gate_result(ctx, obligation, kind="submission_finalize")) is not None:
        return early

    op_id = _extract_submission_operation_id(obligation)
    if not budget.can_admit(max_operations=1, allow_first_overrun=False):
        return _budget_exhausted_result(obligation, kind="submission_finalize")

    items_before = budget.snapshot().items_consumed
    req = project.FinalizeSubmissionStepRequest(
        operation_id=op_id,
        obligation_id=obligation.obligation_id,
        cursor=dict(obligation.cursor),
        updated_at=ctx.now_utc(),
    )
    res = ctx.store.finalize_submission_step(
        req,
        budget=budget,
        actor=actor,
        fence=ctx.mutation_fence,
    )
    return _from_business_result(
        obligation,
        res,
        kind="submission_finalize",
        items_processed=budget.snapshot().items_consumed - items_before,
    )


def handle_group_cancel(
    ctx: RunnerContext,
    obligation: project.ObligationRecord,
    budget: WorkBudget,
    *,
    actor: kernel.VerifiedActor,
) -> WorkloadStepResult:
    """Advance a ``group_cancel`` obligation strictly across immutable intervals ``[1..H]``."""
    _validate_common(ctx, obligation, budget, actor, expected_kind="group_cancel")
    if (early := _early_gate_result(ctx, obligation, kind="group_cancel")) is not None:
        return early

    group_name = _extract_group_cancel_target(obligation)
    if not budget.can_admit(max_operations=2, allow_first_overrun=False):
        return _budget_exhausted_result(obligation, kind="group_cancel")

    items_before = budget.snapshot().items_consumed
    req = project.GroupCancelStepRequest(
        group_name=group_name,
        obligation_id=obligation.obligation_id,
        cursor=dict(obligation.cursor),
        updated_at=ctx.now_utc(),
    )
    res = ctx.store.advance_group_cancel_step(
        req,
        budget=budget,
        actor=actor,
        fence=ctx.mutation_fence,
    )
    return _from_business_result(
        obligation,
        res,
        kind="group_cancel",
        items_processed=budget.snapshot().items_consumed - items_before,
    )


def handle_worker_remove(
    ctx: RunnerContext,
    obligation: project.ObligationRecord,
    budget: WorkBudget,
    *,
    actor: kernel.VerifiedActor,
) -> WorkloadStepResult:
    """Advance a ``worker_remove`` obligation under ``expected_worker_state_epoch`` guards."""
    _validate_common(ctx, obligation, budget, actor, expected_kind="worker_remove")
    if (early := _early_gate_result(ctx, obligation, kind="worker_remove")) is not None:
        return early

    req = _extract_worker_remove_request(obligation, updated_at=ctx.now_utc())
    if not budget.can_admit(max_operations=2, allow_first_overrun=False):
        return _budget_exhausted_result(obligation, kind="worker_remove")

    items_before = budget.snapshot().items_consumed
    res = ctx.store.complete_worker_removal_step(
        req,
        budget=budget,
        actor=actor,
        fence=ctx.mutation_fence,
    )
    items_processed = budget.snapshot().items_consumed - items_before
    if res.status == "noop_stale":
        resv = budget.reserve(max_operations=3, allow_first_overrun=False)
        if resv is None:
            return _budget_exhausted_result(obligation, kind="worker_remove", items_processed=items_processed)
        ops_used = 0
        try:
            ops_used += 1
            grp = ctx.reader.read_group(req.group_name, ensure_durable=True)
            w = grp.worker_set.get(req.machine_name.value) if grp is not None else None
            if (
                w is not None
                and w.state == "removing"
                and w.state_epoch == req.expected_worker_state_epoch + 1
                and w.removal_obligation_id is None
            ):
                ops_used += 1
                durable_obl = ctx.reader.read_obligation_item(obligation.obligation_id, ensure_durable=True)
                if (
                    durable_obl is not None
                    and durable_obl.state not in project.TERMINAL_OBLIGATION_STATES
                    and durable_obl.obligation_kind == "worker_remove"
                    and durable_obl.target_id == obligation.target_id
                    and durable_obl.payload.get("removal_obligation_id") == obligation.obligation_id.value
                    and durable_obl.payload.get("expected_worker_state_epoch") == req.expected_worker_state_epoch
                    and durable_obl.payload.get("terminate_running") == req.terminate_running
                ):
                    ops_used += 1
                    if ctx.store.verify_worker_removal_obligation_binding(
                        obligation_id=obligation.obligation_id,
                        group_name=req.group_name,
                        machine_name=req.machine_name,
                        expected_worker_state_epoch=req.expected_worker_state_epoch,
                        terminate_running=req.terminate_running,
                        cursor=durable_obl.cursor,
                    ):
                        return WorkloadStepResult(
                            obligation_id=obligation.obligation_id,
                            obligation_kind="worker_remove",
                            status="completed",
                            progress_scope=ProgressScope.OBLIGATION_COMPLETE,
                            wait_scope=WaitScope.NONE,
                            completed=True,
                            next_phase="done",
                            next_cursor=obligation.cursor,
                            items_processed=items_processed,
                            idle_blocking=False,
                            retry_after_seconds=None,
                            retirement_proof={
                                "group_name": req.group_name.value,
                                "machine_name": req.machine_name.value,
                                "obligation_id": obligation.obligation_id.value,
                                "removed_worker_state_epoch": req.expected_worker_state_epoch,
                            },
                            reason=None,
                            business_result=res,
                        )
        finally:
            resv.commit(actual_operations=ops_used)
    return _from_business_result(
        obligation,
        res,
        kind="worker_remove",
        items_processed=items_processed,
    )


def handle_gather_recovery(
    ctx: RunnerContext,
    obligation: project.ObligationRecord,
    budget: WorkBudget,
    *,
    actor: kernel.VerifiedActor,
) -> WorkloadStepResult:
    """Recover crashed ``ARMING`` gather slots or release offline/infeasible ``ACTIVE`` slots."""
    _validate_common(ctx, obligation, budget, actor, expected_kind="gather_recovery")
    if (early := _early_gate_result(ctx, obligation, kind="gather_recovery")) is not None:
        return early

    machine_name, expected_gen = _extract_gather_recovery_target(obligation)
    reservation = budget.reserve(max_operations=1, allow_first_overrun=False)
    if reservation is None:
        return _budget_exhausted_result(obligation, kind="gather_recovery")

    try:
        outcome = ctx.store.reconcile_gather_slot(
            machine_name,
            now_utc=ctx.now_utc(),
            expected_gather_generation=expected_gen,
            actor=actor,
            fence=ctx.mutation_fence,
        )
    finally:
        reservation.commit(actual_operations=1)

    if outcome.action in {"completed_to_active", "rolled_back_to_idle", "released_to_idle"}:
        budget.consume_item()
        proof = {
            "machine_name": machine_name.value,
            "expected_generation": expected_gen.value,
            "action": outcome.action,
            "slot_phase": outcome.slot.phase,
            "slot_generation": outcome.slot.generation,
            "cleared_task_ids": [tid.value for tid in outcome.cleared_task_ids],
        }
        next_cursor = {
            "machine_name": machine_name.value,
            "generation": expected_gen.value,
            "action": outcome.action,
            "slot_phase": outcome.slot.phase,
            "slot_generation": outcome.slot.generation,
            "progress_scope": ProgressScope.OBLIGATION_COMPLETE.value,
        }
        return WorkloadStepResult(
            obligation_id=obligation.obligation_id,
            obligation_kind="gather_recovery",
            status="completed",
            progress_scope=ProgressScope.OBLIGATION_COMPLETE,
            wait_scope=WaitScope.NONE,
            completed=True,
            next_phase="done",
            next_cursor=next_cursor,
            items_processed=1,
            idle_blocking=False,
            retry_after_seconds=None,
            retirement_proof=proof,
            reason=outcome.reason,
            gather_outcome=outcome,
        )

    if outcome.action in {"noop_already_idle", "noop_generation_mismatch", "noop_still_active"}:
        return WorkloadStepResult(
            obligation_id=obligation.obligation_id,
            obligation_kind="gather_recovery",
            status="noop_stale",
            progress_scope=ProgressScope.NONE,
            wait_scope=WaitScope.NONE,
            completed=False,
            next_phase="done",
            next_cursor=obligation.cursor,
            items_processed=0,
            idle_blocking=False,
            retry_after_seconds=None,
            reason=outcome.reason,
            gather_outcome=outcome,
        )

    wait_scope = WaitScope.LOCK_CONTENDED if outcome.action == "conflict" else WaitScope.RETRY_BACKOFF
    return WorkloadStepResult(
        obligation_id=obligation.obligation_id,
        obligation_kind="gather_recovery",
        status="waiting",
        progress_scope=ProgressScope.NONE,
        wait_scope=wait_scope,
        completed=False,
        next_phase=obligation.phase,
        next_cursor=obligation.cursor,
        items_processed=0,
        idle_blocking=True,
        retry_after_seconds=_retry_after_for_wait(wait_scope),
        reason=outcome.reason,
        gather_outcome=outcome,
    )


__all__ = (
    "WorkloadObligationKind",
    "WorkloadStepResult",
    "WorkloadStepStatus",
    "handle_gather_recovery",
    "handle_group_cancel",
    "handle_submission_finalize",
    "handle_worker_remove",
)
