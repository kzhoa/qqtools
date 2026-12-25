"""Group cancellation barrier state machine (Phase-1 begin + Phase-2 bounded step).

Tier 3D-2 module: disjoint sibling of ``_group_control_worker_removal.py``. Declares zero
lock ranks and is never imported by Tier 0-3C modules.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import datetime
from types import MappingProxyType
from typing import Any, Literal

from .. import storage as storage_mod
from ..kernel import (
    CancellationBarrier,
    ConflictError,
    GroupName,
    OperationId,
    PrincipalCapabilities,
    ProgressScope,
    Revision,
    ScopeKey,
    TaskId,
    TxId,
    ValidationError,
    VerifiedActor,
    WaitScope,
    WorkBudget,
    require_strict_bool,
    require_strict_int,
)
from . import _group_control_scan as _gc_scan
from ._group_control_tx import _GroupControlRuntime
from ._group_control_types import (
    _MAX_CAS_RETRIES,
    _TERMINAL_TASK_PHASES,
    GroupCancelStarted,
    GroupCancelStepRequest,
    _CancelMemberOutcome,
    _ensure_tx_error,
    _fail,
    _generate_obligation_id,
    _generate_tx_id,
    _group_scope_key,
    _hash_tx_id,
    _noop_stale_result,
    _normalize_utc,
    _parse_scan_cursor,
    _require_type,
    _ScanCursor,
    _ScanStepState,
)
from .events import DomainEvent, ProjectReasonCode, project_reason
from .group_cell import GroupAggregate, GroupMemberInterval
from .layout import ready_owner_scope_key
from .locks import LockSpec
from .obligations import ObligationBusinessStepResult, ObligationStepOutcome
from .tx import TxCommitResult


def _find_barrier(group: GroupAggregate, obligation_id: OperationId) -> CancellationBarrier | None:
    return next((b for b in group.cancellation_barriers if b.obligation_id == obligation_id), None)


def _validate_group_cancel_replay(
    *,
    obl_id: OperationId,
    group_name: GroupName,
    terminate_running: bool,
    obligation_kind: str,
    target_id: str,
    payload: Mapping[str, Any],
) -> int:
    if obligation_kind != "group_cancel" or target_id != group_name.value:
        raise ConflictError(
            "obligation_id_conflict",
            f"Obligation {obl_id.value!r} already exists for kind={obligation_kind!r}, target_id={target_id!r}.",
            reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
        )
    if payload.get("terminate_running") != terminate_running:
        raise ConflictError(
            "obligation_id_conflict",
            f"Obligation {obl_id.value!r} already exists with terminate_running={payload.get('terminate_running')!r}.",
            reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
        )
    return require_strict_int(payload.get("high_watermark"), "payload.high_watermark", min_value=0)


def _read_group_header_for_cancel_guard(
    rt: _GroupControlRuntime,
    group_name: GroupName,
    obligation_id: OperationId,
) -> tuple[GroupAggregate, CancellationBarrier] | None:
    locks = (
        LockSpec(rt.deps.locks.schema_key(), mode="shared", create=False),
        LockSpec(rt.deps.locks.group_key(group_name), mode="exclusive"),
    )
    with rt.deps.locks.acquire_specs(locks) as acquisitions:
        if not acquisitions or any(not acq.acquired for acq in acquisitions):
            _ensure_tx_error(
                "group_lock_unavailable",
                f"Failed to lock group {group_name.value!r} for epoch guard.",
            )
        group = rt.deps.groups.read_group(group_name, ensure_durable=True)
        if group is None:
            return None
        barrier = _find_barrier(group, obligation_id)
        if barrier is None or barrier.state != "active":
            return None
        return group, barrier


def _reconcile_pinned_pending_for_cancel(
    rt: _GroupControlRuntime,
    group_name: GroupName,
    pinned_op_id: OperationId,
    *,
    actor: VerifiedActor,
    updated_at: str,
    fence: storage_mod.MutationFence | None,
) -> None:
    """Reconcile ONLY ``pinned_op_id`` so a replay can never abort a newer ``PREPARED`` submission."""
    manifest = rt.deps.pages.read_manifest(pinned_op_id, ensure_durable=True)
    if manifest is None:
        _ensure_tx_error(
            "pending_submission_manifest_missing",
            f"Manifest missing for pending submission {pinned_op_id.value!r}.",
        )
    if manifest.state == "PREPARED":
        mrev = manifest.rev if manifest.rev is not None else Revision(manifest.prepared_rev)
        try:
            rt.deps.pages.transition_manifest_state(
                pinned_op_id,
                expected_rev=mrev.value,
                target_state="ABORTED",
                tx_id=_hash_tx_id("gcancel-abort", pinned_op_id.value),
                aborted_reason=f"project:{ProjectReasonCode.CAS_CONFLICT.value}",
                actor=actor,
                updated_at=updated_at,
                mutation_fence=fence,
                ensure_durable=True,
            )
        except ConflictError:
            pass
    cur_group = rt.deps.groups.read_group(group_name, ensure_durable=True)
    if cur_group is None or cur_group.pending_submission is None or cur_group.pending_submission.op_id != pinned_op_id:
        return
    m_after = rt.deps.pages.read_manifest(pinned_op_id, ensure_durable=True)
    if m_after is not None and m_after.state in {"COMMITTED", "ABORTED"}:
        rt.deps.submission.reconcile_group_pending_submission(
            group_name,
            actor=actor,
            abort_if_prepared=False,
            updated_at=updated_at,
            mutation_fence=fence,
        )


def _enqueue_group_cancel_obligation(
    rt: _GroupControlRuntime,
    *,
    group_name: GroupName,
    barrier: CancellationBarrier,
    actor: VerifiedActor,
    now_str: str,
    fence: storage_mod.MutationFence | None,
) -> ObligationStepOutcome:
    mac_key = rt.claim_obligation_intent(
        barrier.obligation_id,
        obligation_kind="group_cancel",
        group_name=group_name,
        machine_name=None,
        terminate_running=barrier.terminate_running,
        created_at=now_str,
        fence=fence,
    )
    initial_cursor = _ScanCursor().bound(
        obligation_id=barrier.obligation_id,
        group_name=group_name,
        generation=barrier.high_watermark,
    )
    return rt.deps.obligations.enqueue_obligation(
        obligation_id=barrier.obligation_id,
        obligation_kind="group_cancel",
        target_id=group_name.value,
        tx_id=_hash_tx_id("gcancel-obl", barrier.obligation_id.value),
        actor=actor,
        phase="scan_intervals",
        cursor=initial_cursor.to_dict(mac_key=mac_key),
        payload={
            "group_name": group_name.value,
            "obligation_id": barrier.obligation_id.value,
            "high_watermark": barrier.high_watermark,
            "terminate_running": barrier.terminate_running,
        },
        due_at=now_str,
        created_at=now_str,
        mutation_fence=fence,
    )


def _cleanup_orphan_barrier(
    rt: _GroupControlRuntime,
    group_name: GroupName,
    obligation_id: OperationId,
    *,
    actor: VerifiedActor,
    updated_at: str,
    fence: storage_mod.MutationFence | None,
) -> GroupAggregate | None:
    group_scope = _group_scope_key(group_name)
    locks = (
        LockSpec(rt.deps.locks.group_key(group_name), mode="exclusive"),
        LockSpec(rt.deps.locks.scope_key(group_scope), mode="exclusive"),
    )
    for attempt in range(_MAX_CAS_RETRIES):
        attempt_tx_id = _hash_tx_id("gcancel-clean", obligation_id.value, str(attempt))

        def _clean(
            _tx_id: TxId = attempt_tx_id,
        ) -> tuple[GroupAggregate | None, list[DomainEvent]] | TxCommitResult[GroupAggregate | None]:
            current = rt.deps.groups.read_group(group_name, ensure_durable=True)
            if current is None:
                return None, []
            if _find_barrier(current, obligation_id) is None:
                return current, []
            remaining = tuple(b for b in current.cancellation_barriers if b.obligation_id != obligation_id)
            return rt.publish_group_locked(
                current,
                tx_id=_tx_id,
                op_kind="cleanup_orphan_barrier",
                updated_at=updated_at,
                actor=actor,
                fence=fence,
                updates={
                    "dispatch_epoch": current.dispatch_epoch + 1,
                    "cancellation_barriers": remaining,
                },
            )

        res = rt.deps.tx.run_locked_tx(
            locks=locks,
            scope_touches=(),
            tx_id=attempt_tx_id,
            action=_clean,
            actor=actor,
            updated_at=updated_at,
            mutation_fence=fence,
        )
        if res.outcome == "won":
            return res.value
    return None


def begin_group_cancel(
    rt: _GroupControlRuntime,
    group_name: GroupName,
    *,
    terminate_running: bool,
    actor: VerifiedActor,
    obligation_id: OperationId | None = None,
    tx_id: TxId | None = None,
    updated_at: datetime | str | None = None,
    fence: storage_mod.MutationFence | None = None,
    failpoint: Callable[[str], None] | None = None,
) -> GroupCancelStarted:
    """Reconcile any pinned ``pending_submission`` (Breakpoint 1B), open barrier ``H``, and enqueue."""
    _require_type("group_name", group_name, GroupName)
    require_strict_bool(terminate_running, "terminate_running")
    _require_type("actor", actor, VerifiedActor)
    _require_type("obligation_id", obligation_id, OperationId, optional=True)
    _require_type("tx_id", tx_id, TxId, optional=True)
    _require_type("fence", fence, storage_mod.MutationFence, optional=True)
    if failpoint is not None and not callable(failpoint):
        raise ValidationError("invalid_failpoint", "failpoint must be callable or None.")
    actor.require(PrincipalCapabilities.MUTATE_QUEUE_CONTROL, operation="begin_group_cancel")
    actor.require(PrincipalCapabilities.ADVANCE_OBLIGATION, operation="begin_group_cancel")

    obl_id = obligation_id if obligation_id is not None else _generate_obligation_id("obl-gcancel")
    base_tx_id = tx_id if tx_id is not None else _generate_tx_id("gcancel-begin")
    now_str = _normalize_utc(updated_at)

    group_scope = _group_scope_key(group_name)
    locks = (
        LockSpec(rt.deps.locks.group_key(group_name), mode="exclusive"),
        LockSpec(rt.deps.locks.obligations_key(), mode="shared", create=False),
        LockSpec(rt.deps.locks.scope_key(group_scope), mode="exclusive"),
    )

    for attempt in range(_MAX_CAS_RETRIES):
        if failpoint is not None and attempt == 0:
            failpoint("before_cancel_attempt")

        attempt_tx_id = base_tx_id if attempt == 0 else _hash_tx_id("gcancel-begin", base_tx_id.value, str(attempt))
        replay_result: list[GroupCancelStarted] = []
        unlinked_to_heal: list[CancellationBarrier] = []
        adopted_barrier: list[CancellationBarrier] = []
        pinned_pending_op: list[OperationId] = []
        created_barrier: list[CancellationBarrier] = []

        def _action(
            _tx_id: TxId = attempt_tx_id,
        ) -> tuple[GroupAggregate | None, list[DomainEvent]] | TxCommitResult[GroupAggregate | None]:
            current = rt.deps.groups.read_group(group_name, ensure_durable=True)
            if current is None:
                raise ConflictError("group_not_found", f"Group {group_name.value!r} does not exist.")

            if obligation_id is not None:
                existing_obl = rt.deps.obligations.read_obligation_item(obl_id, ensure_durable=True)
                if existing_obl is not None:
                    orig_hwm = _validate_group_cancel_replay(
                        obl_id=obl_id,
                        group_name=group_name,
                        terminate_running=terminate_running,
                        obligation_kind=existing_obl.obligation_kind,
                        target_id=existing_obl.target_id,
                        payload=existing_obl.payload,
                    )
                    replay_result.append(
                        GroupCancelStarted(
                            group_name=group_name,
                            obligation_id=obl_id,
                            high_watermark=orig_hwm,
                            terminate_running=terminate_running,
                            group=current,
                            tx_id=_tx_id,
                            replayed=True,
                        )
                    )
                    return current, []

                retired = rt.read_retired_obligation(obl_id)
                if retired is not None:
                    orig_hwm = _validate_group_cancel_replay(
                        obl_id=obl_id,
                        group_name=group_name,
                        terminate_running=terminate_running,
                        obligation_kind=str(retired.get("obligation_kind", "")),
                        target_id=str(retired.get("target_id", "")),
                        payload=retired.get("payload", {}),
                    )
                    replay_result.append(
                        GroupCancelStarted(
                            group_name=group_name,
                            obligation_id=obl_id,
                            high_watermark=orig_hwm,
                            terminate_running=terminate_running,
                            group=current,
                            tx_id=_tx_id,
                            replayed=True,
                        )
                    )
                    return current, []

                existing_barrier = _find_barrier(current, obl_id)
                if existing_barrier is not None:
                    if existing_barrier.terminate_running != terminate_running:
                        raise ConflictError(
                            "cancellation_barrier_conflict",
                            f"Barrier {obl_id.value!r} already exists with terminate_running="
                            f"{existing_barrier.terminate_running}.",
                        )
                    unlinked_to_heal.append(existing_barrier)
                    adopted_barrier.append(existing_barrier)
                    return current, []

            for b in current.cancellation_barriers:
                if b.state != "active":
                    continue
                existing_b_obl = rt.deps.obligations.read_obligation_item(b.obligation_id, ensure_durable=True)
                if existing_b_obl is not None:
                    if existing_b_obl.obligation_kind != "group_cancel" or existing_b_obl.target_id != group_name.value:
                        raise ConflictError(
                            "obligation_id_conflict",
                            f"Active barrier {b.obligation_id.value!r} collides with unrelated obligation "
                            f"({existing_b_obl.obligation_kind!r}, {existing_b_obl.target_id!r}).",
                            reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
                        )
                    continue
                retired_b = rt.read_retired_obligation(b.obligation_id)
                if retired_b is not None:
                    if (
                        str(retired_b.get("obligation_kind", "")) != "group_cancel"
                        or str(retired_b.get("target_id", "")) != group_name.value
                    ):
                        raise ConflictError(
                            "obligation_id_conflict",
                            f"Active barrier {b.obligation_id.value!r} collides with unrelated retired obligation.",
                            reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
                        )
                    continue
                unlinked_to_heal.append(b)
                if (
                    obligation_id is None
                    and not adopted_barrier
                    and b.terminate_running == terminate_running
                    and b.high_watermark >= current.next_seq - 1
                ):
                    adopted_barrier.append(b)

            if unlinked_to_heal:
                return current, []

            # Validate/claim explicit obligation_id ownership before pinning/aborting any pending_submission.
            if obligation_id is not None:
                rt.claim_obligation_intent(
                    obl_id,
                    obligation_kind="group_cancel",
                    group_name=group_name,
                    machine_name=None,
                    terminate_running=terminate_running,
                    created_at=now_str,
                    fence=fence,
                )

            if current.pending_submission is not None:
                pinned_pending_op.append(current.pending_submission.op_id)
                return TxCommitResult(outcome="lost", value=None)

            # Claim project-wide unique obligation ownership before publishing Group barrier.
            if obligation_id is None:
                rt.claim_obligation_intent(
                    obl_id,
                    obligation_kind="group_cancel",
                    group_name=group_name,
                    machine_name=None,
                    terminate_running=terminate_running,
                    created_at=now_str,
                    fence=fence,
                )
            hwm = current.next_seq - 1
            barrier = CancellationBarrier(
                obligation_id=obl_id,
                high_watermark=hwm,
                terminate_running=terminate_running,
                state="active",
            )
            created_barrier.append(barrier)
            return rt.publish_group_locked(
                current,
                tx_id=_tx_id,
                op_kind="begin_group_cancel",
                updated_at=now_str,
                actor=actor,
                fence=fence,
                updates={
                    "dispatch_epoch": current.dispatch_epoch + 1,
                    "cancellation_barriers": (*current.cancellation_barriers, barrier),
                },
            )

        res = rt.deps.tx.run_locked_tx(
            locks=locks,
            scope_touches=(),
            tx_id=attempt_tx_id,
            action=_action,
            actor=actor,
            updated_at=now_str,
            mutation_fence=fence,
        )
        rt.deps.locks.assert_stack_empty()

        if replay_result:
            return replay_result[0]

        if unlinked_to_heal:
            for b in unlinked_to_heal:
                enqueue_outcome = _enqueue_group_cancel_obligation(
                    rt,
                    group_name=group_name,
                    barrier=b,
                    actor=actor,
                    now_str=now_str,
                    fence=fence,
                )
                if enqueue_outcome.status not in {"committed", "already_terminal"}:
                    _fail(
                        "group_cancel_enqueue_failed",
                        f"Failed to heal group_cancel obligation {b.obligation_id.value!r}: {enqueue_outcome.status}",
                        ProjectReasonCode.OBLIGATION_CONFLICT,
                    )
            if adopted_barrier:
                chosen = adopted_barrier[0]
                assert res.value is not None
                return GroupCancelStarted(
                    group_name=group_name,
                    obligation_id=chosen.obligation_id,
                    high_watermark=chosen.high_watermark,
                    terminate_running=chosen.terminate_running,
                    group=res.value,
                    tx_id=attempt_tx_id,
                    replayed=True,
                )
            continue

        if pinned_pending_op:
            _reconcile_pinned_pending_for_cancel(
                rt,
                group_name,
                pinned_pending_op[0],
                actor=actor,
                updated_at=now_str,
                fence=fence,
            )
            continue

        if res.outcome == "won" and res.value is not None and created_barrier:
            barrier = created_barrier[0]
            if failpoint is not None:
                failpoint("after_group_cas_before_enqueue")
            enqueue_outcome = _enqueue_group_cancel_obligation(
                rt,
                group_name=group_name,
                barrier=barrier,
                actor=actor,
                now_str=now_str,
                fence=fence,
            )
            status = enqueue_outcome.status
            if status == "already_terminal":
                cleaned = _cleanup_orphan_barrier(
                    rt, group_name, barrier.obligation_id, actor=actor, updated_at=now_str, fence=fence
                )
                if enqueue_outcome.record is None:
                    _fail(
                        "unknown_retired_generation",
                        f"Retired obligation {barrier.obligation_id.value!r} reported already_terminal without record.",
                        ProjectReasonCode.OBLIGATION_CONFLICT,
                    )
                retired = rt.read_retired_obligation(
                    barrier.obligation_id,
                    generation=enqueue_outcome.record.generation,
                )
                if retired is not None:
                    orig_hwm = _validate_group_cancel_replay(
                        obl_id=barrier.obligation_id,
                        group_name=group_name,
                        terminate_running=terminate_running,
                        obligation_kind=str(retired.get("obligation_kind", "")),
                        target_id=str(retired.get("target_id", "")),
                        payload=retired.get("payload", {}),
                    )
                    return GroupCancelStarted(
                        group_name=group_name,
                        obligation_id=barrier.obligation_id,
                        high_watermark=orig_hwm,
                        terminate_running=terminate_running,
                        group=cleaned if cleaned is not None else res.value,
                        tx_id=attempt_tx_id,
                        replayed=True,
                    )
            if status == "conflict":
                _cleanup_orphan_barrier(
                    rt, group_name, barrier.obligation_id, actor=actor, updated_at=now_str, fence=fence
                )
                raise ConflictError(
                    "obligation_id_conflict",
                    f"Group cancel obligation {barrier.obligation_id.value!r} conflicted at enqueue.",
                    reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
                )
            if status != "committed":
                _fail(
                    "group_cancel_enqueue_failed",
                    f"Failed to enqueue group_cancel obligation {barrier.obligation_id.value!r}: {status}",
                    ProjectReasonCode.OBLIGATION_CONFLICT,
                )
            return GroupCancelStarted(
                group_name=group_name,
                obligation_id=barrier.obligation_id,
                high_watermark=barrier.high_watermark,
                terminate_running=barrier.terminate_running,
                group=res.value,
                tx_id=attempt_tx_id,
                replayed=False,
            )

    raise ConflictError(
        "group_cancel_cas_conflict",
        f"Exceeded retries opening cancellation barrier for group {group_name.value!r}.",
    )


def advance_group_cancel_step(
    rt: _GroupControlRuntime,
    scanner: _gc_scan._GroupIntervalScanner,
    req: GroupCancelStepRequest,
    *,
    budget: WorkBudget,
    actor: VerifiedActor,
    fence: storage_mod.MutationFence | None = None,
) -> ObligationBusinessStepResult:
    """Advance a ``group_cancel`` barrier lazily over ``member_intervals`` within ``WorkBudget``.

    Phase-2 guard: verifies ``barrier.state == "active"`` under ``10(SH) -> 40(EX)``
    before reading obligation cursor, interval/submission pages, or mutating any Task/ScopeFence.
    """
    _require_type("req", req, GroupCancelStepRequest)
    _require_type("budget", budget, WorkBudget)
    _require_type("actor", actor, VerifiedActor)
    _require_type("fence", fence, storage_mod.MutationFence, optional=True)
    actor.require(PrincipalCapabilities.ADVANCE_OBLIGATION, operation="advance_group_cancel_step")
    _gc_scan._require_min_step_budget(budget)

    now_str = _normalize_utc(req.updated_at)
    raw_cursor_obj = _parse_scan_cursor(req.cursor)

    # Phase-2 guard (header-only; zero cold reads and zero Rank-70 lock)
    guard_snapshot = _read_group_header_for_cancel_guard(rt, req.group_name, req.obligation_id)
    if guard_snapshot is None:
        return _noop_stale_result(raw_cursor_obj)
    group, barrier = guard_snapshot
    high_watermark = barrier.high_watermark
    terminate_running = barrier.terminate_running

    obl_rec = rt.read_obligation_record_lock_free(req.obligation_id)
    auth_terminate, cursor_hmac_key = rt.require_obligation_intent(
        req.obligation_id,
        obligation_kind="group_cancel",
        group_name=req.group_name,
        machine_name=None,
    )
    if auth_terminate is not terminate_running:
        _fail(
            "corrupt_obligation_intent",
            f"Obligation intent terminate_running={auth_terminate!r} disagrees with barrier "
            f"{terminate_running!r} for {req.obligation_id.value!r}.",
        )
    cur = rt.bind_and_validate_cursor(
        req.cursor,
        obligation_id=req.obligation_id,
        group_name=req.group_name,
        expected_generation=high_watermark,
        group=group,
        obl_rec=obl_rec,
        mac_key=cursor_hmac_key,
    )

    def _guard_check(cur_group: GroupAggregate | None) -> bool:
        if cur_group is None:
            return False
        cur_barrier = _find_barrier(cur_group, req.obligation_id)
        return cur_barrier is not None and cur_barrier.state == "active"

    state = _ScanStepState(cur=cur)
    cancelled_count = 0

    def _record_active(c: _ScanCursor) -> _ScanCursor:
        if c.earliest_active is None:
            return replace(c, earliest_active=MappingProxyType(c.base_position()))
        return c

    def _is_task_non_terminal(task: Any | None) -> bool:
        if task is None:
            return False
        return (
            task.active_claim is not None or task.current_attempt is not None or task.phase not in _TERMINAL_TASK_PHASES
        )

    def _cancel_one_staged(
        task_id: TaskId,
        c: _ScanCursor,
        interval: GroupMemberInterval,
        *,
        allow_first_overrun: bool,
    ) -> tuple[
        Literal["cancelled", "unchanged", "guard_failed", "retry", "budget_exhausted", "staged", "budget"],
        _ScanCursor,
    ]:
        # 1-read-per-step staging: if owner_scope is already staged, skip unlocked pre-read.
        if c.staged_owner_scope is not None:
            owner_scope = ScopeKey(c.staged_owner_scope)
            for attempt in range(_MAX_CAS_RETRIES):
                committed_active = False

                def _on_committed_active(is_active: bool) -> None:
                    nonlocal committed_active
                    committed_active = is_active

                out = scanner.run_cancel_staged_task_budgeted(
                    group_name=req.group_name,
                    task_id=task_id,
                    obligation_id=req.obligation_id,
                    terminate_running=terminate_running,
                    tx_prefix="gcancel-task",
                    owner_scope=owner_scope,
                    now_str=now_str,
                    actor=actor,
                    fence=fence,
                    guard_check=_guard_check,
                    op_kind="group_cancel_task",
                    budget=budget,
                    allow_first_overrun=(allow_first_overrun and attempt == 0),
                    expected_interval=interval,
                    expected_high_watermark=high_watermark,
                    on_committed_active=_on_committed_active,
                )
                if out == "budget":
                    return "budget", c
                if out != "retry":
                    assert out != "claim_changed"
                    next_c = c.cleared_staged_plan()
                    if terminate_running and (out == "unchanged" or (out == "cancelled" and committed_active)):
                        next_c = _record_active(next_c)
                    return out, next_c
                c = c.cleared_staged_plan()
                state.cursor_advanced = True
                r_stat, head = scanner.read_task_budgeted(task_id, budget=budget, allow_first_overrun=False)
                if r_stat == "budget":
                    return "budget_exhausted", c
                if not _is_task_non_terminal(head):
                    return "unchanged", c
                assert head is not None
                scanner.assert_task_membership(
                    head,
                    task_id=task_id,
                    group_name=req.group_name,
                    expected_interval=interval,
                    expected_high_watermark=high_watermark,
                )
                if (
                    (head.active_claim is not None or head.current_attempt is not None)
                    and head.control.cancellation_requested_at is not None
                    and (not terminate_running or head.control.terminate_running)
                ):
                    return "unchanged", (_record_active(c) if terminate_running else c)
                owner_scope = ready_owner_scope_key(head.placement, group_name=head.group_name)
                c = replace(
                    c,
                    staged_task_rev=None if head.rev is None else head.rev.value,
                    staged_task_incarnation=None if head.cell_incarnation is None else head.cell_incarnation.value,
                    staged_owner_scope=owner_scope.value,
                )
            return "retry", c

        r_stat, head = scanner.read_task_budgeted(task_id, budget=budget, allow_first_overrun=allow_first_overrun)
        if r_stat == "budget":
            return "budget", c
        if head is None or head.phase in _TERMINAL_TASK_PHASES:
            if terminate_running and _is_task_non_terminal(head):
                return "unchanged", _record_active(c)
            return "unchanged", c
        scanner.assert_task_membership(
            head,
            task_id=task_id,
            group_name=req.group_name,
            expected_interval=interval,
            expected_high_watermark=high_watermark,
        )
        if (
            (head.active_claim is not None or head.current_attempt is not None)
            and head.control.cancellation_requested_at is not None
            and (not terminate_running or head.control.terminate_running)
        ):
            return "unchanged", (_record_active(c) if terminate_running else c)
        owner_scope = ready_owner_scope_key(head.placement, group_name=head.group_name)
        staged_c = replace(
            c,
            staged_task_rev=None if head.rev is None else head.rev.value,
            staged_task_incarnation=None if head.cell_incarnation is None else head.cell_incarnation.value,
            staged_owner_scope=owner_scope.value,
        )
        committed_active = False

        def _on_committed_active(is_active: bool) -> None:
            nonlocal committed_active
            committed_active = is_active

        out = scanner.run_cancel_staged_task_budgeted(
            group_name=req.group_name,
            task_id=task_id,
            obligation_id=req.obligation_id,
            terminate_running=terminate_running,
            tx_prefix="gcancel-task",
            owner_scope=owner_scope,
            now_str=now_str,
            actor=actor,
            fence=fence,
            guard_check=_guard_check,
            op_kind="group_cancel_task",
            budget=budget,
            allow_first_overrun=False,
            expected_interval=interval,
            expected_high_watermark=high_watermark,
            on_committed_active=_on_committed_active,
        )
        if out == "budget":
            state.cursor_advanced = True
            return "staged", staged_c
        if out != "retry":
            assert out != "claim_changed"
            next_c = c.cleared_staged_plan()
            if terminate_running and (out == "unchanged" or (out == "cancelled" and committed_active)):
                next_c = _record_active(next_c)
            return out, next_c
        return _cancel_one_staged(task_id, staged_c, interval, allow_first_overrun=False)

    def _handle_cancel_item(
        task_id: TaskId,
        item_seq: int | None,
        page_len: int,
        interval: GroupMemberInterval,
        *,
        page_iv_count: int,
        prev_cold_ref: str | None,
        prev_cold_digest: str | None,
        from_pending: bool,
        allow_first_overrun: bool,
    ) -> tuple[
        Literal[
            "advance",
            "continue_outer",
            "continue_inner",
            "done_all",
            "yield_budget",
            "yield_unresolved",
            "noop_stale",
        ],
        _ScanCursor,
        _CancelMemberOutcome | None,
    ]:
        nonlocal cancelled_count
        if not from_pending and item_seq is not None and item_seq > high_watermark:
            state.cursor_advanced = True
            return "advance", state.cur, None
        outcome, next_cur = _cancel_one_staged(
            task_id,
            state.cur,
            interval,
            allow_first_overrun=allow_first_overrun,
        )
        if outcome in {"budget", "staged"}:
            if not from_pending:
                next_cur = replace(
                    next_cur,
                    pending_task_id=task_id.value,
                    pending_task_seq=item_seq,
                    pending_page_item_count=page_len,
                )
                state.cursor_advanced = True
            return "yield_budget", next_cur, None
        if outcome == "guard_failed":
            return "noop_stale", next_cur, None
        if outcome in {"retry", "budget_exhausted"}:
            if not from_pending:
                next_cur = replace(
                    next_cur,
                    pending_task_id=task_id.value,
                    pending_task_seq=item_seq,
                    pending_page_item_count=page_len,
                )
            return "yield_unresolved", next_cur, outcome
        budget.consume_item()
        if outcome == "cancelled":
            cancelled_count += 1
        state.processed += 1
        state.cursor_advanced = True
        return "advance", next_cur, None

    early_result = scanner.run_outer_interval_scan(
        group,
        state,
        group_name=req.group_name,
        budget=budget,
        next_phase="scan_intervals",
        cursor_hmac_key=cursor_hmac_key,
        keep_earliest_active=terminate_running,
        high_watermark=high_watermark,
        handle_item=_handle_cancel_item,
    )
    if early_result is not None:
        merged_updates = dict(early_result.payload_updates or {})
        merged_updates["cancelled_tasks"] = cancelled_count
        return replace(early_result, payload_updates=merged_updates)
    cur = state.cur

    # When terminate_running=True, wrap back to earliest_active until all targeted tasks reach terminal state.
    if terminate_running and cur.earliest_active is not None:
        wrap_cursor = _ScanCursor(**cur.earliest_active).bound(
            obligation_id=req.obligation_id,
            group_name=req.group_name,
            generation=high_watermark,
        )
        return ObligationBusinessStepResult(
            status="waiting",
            next_phase="scan_intervals",
            next_cursor=wrap_cursor.to_dict(progress_scope=ProgressScope.NONE, mac_key=cursor_hmac_key),
            wait_scope=WaitScope.SHARED,
            idle_blocking=True,
            payload_updates={"cancelled_tasks": cancelled_count},
        )

    # Complete barrier and compact completed_high_watermark under 10(SH) -> 40(EX) -> 81(EX).
    complete_tx_id = req.tx_id if req.tx_id is not None else _hash_tx_id("gcancel-done", req.obligation_id.value)
    group_scope = _group_scope_key(req.group_name)
    locks = (
        LockSpec(rt.deps.locks.group_key(req.group_name), mode="exclusive"),
        LockSpec(rt.deps.locks.scope_key(group_scope), mode="exclusive"),
    )
    completed_guard_failed = False

    for attempt in range(_MAX_CAS_RETRIES):
        attempt_tx_id = (
            complete_tx_id if attempt == 0 else _hash_tx_id("gcancel-done", complete_tx_id.value, str(attempt))
        )

        def _complete_action(
            _tx_id: TxId = attempt_tx_id,
        ) -> tuple[GroupAggregate | None, list[DomainEvent]] | TxCommitResult[GroupAggregate | None]:
            nonlocal completed_guard_failed
            current = rt.deps.groups.read_group(req.group_name, ensure_durable=True)
            if current is None:
                completed_guard_failed = True
                return TxCommitResult(outcome="lost", value=None)
            cur_barrier = _find_barrier(current, req.obligation_id)
            if cur_barrier is None or cur_barrier.state != "active":
                completed_guard_failed = True
                return TxCommitResult(outcome="lost", value=None)
            updated_barriers = tuple(
                CancellationBarrier(
                    obligation_id=b.obligation_id,
                    high_watermark=b.high_watermark,
                    terminate_running=b.terminate_running,
                    state="completed" if b.obligation_id == req.obligation_id else b.state,
                )
                for b in current.cancellation_barriers
            )
            return rt.publish_group_locked(
                current,
                tx_id=_tx_id,
                op_kind="complete_group_cancel",
                updated_at=now_str,
                actor=actor,
                fence=fence,
                updates={
                    "dispatch_epoch": current.dispatch_epoch + 1,
                    "cancellation_barriers": updated_barriers,
                },
            )

        res = rt.deps.tx.run_locked_tx(
            locks=locks,
            scope_touches=(),
            tx_id=attempt_tx_id,
            action=_complete_action,
            actor=actor,
            updated_at=now_str,
            mutation_fence=fence,
        )
        if completed_guard_failed:
            return _noop_stale_result(cur)
        if res.outcome == "won":
            done_cursor = _ScanCursor(interval_source=cur.interval_source).bound(
                obligation_id=req.obligation_id,
                group_name=req.group_name,
                generation=high_watermark,
            )
            return ObligationBusinessStepResult(
                status="completed",
                next_phase="done",
                next_cursor=done_cursor.to_dict(
                    progress_scope=ProgressScope.OBLIGATION_COMPLETE,
                    mac_key=cursor_hmac_key,
                ),
                retirement_proof={
                    "group_name": req.group_name.value,
                    "obligation_id": req.obligation_id.value,
                    "high_watermark": high_watermark,
                    "cancelled_tasks": cancelled_count,
                },
            )
    raise ConflictError(
        "group_cancel_complete_conflict",
        f"Exceeded retries completing cancellation barrier {req.obligation_id.value!r}.",
    )
