"""Generational worker removal state machine (Phase-1 begin + Phase-2 bounded drain/complete).

Tier 3D-2 module: disjoint sibling of ``_group_control_cancel.py``. Declares zero lock ranks
and is never imported by Tier 0-3C modules.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import datetime
from types import MappingProxyType
from typing import Any, Literal

from .. import storage as storage_mod
from ..kernel import (
    AttemptId,
    ConflictError,
    Digest,
    FencingToken,
    GroupName,
    Lane,
    MachineName,
    OperationId,
    PlacementMode,
    PrincipalCapabilities,
    ProgressScope,
    ScopeKey,
    TaskId,
    TxId,
    ValidationError,
    VerifiedActor,
    WaitScope,
    WorkBudget,
    fits_worker_gpu_limit,
    require_strict_bool,
    require_strict_int,
)
from . import _group_control_scan as _gc_scan
from ._group_control_tx import _GroupControlRuntime
from ._group_control_types import (
    _MAX_CAS_RETRIES,
    WorkerRemovalStarted,
    WorkerRemovalStepRequest,
    _baseline_matches_group,
    _build_ready_scope_header,
    _build_worker_removal_scan_baseline,
    _CancelMemberOutcome,
    _ensure_tx_error,
    _fail,
    _generate_obligation_id,
    _generate_tx_id,
    _group_scope_key,
    _hash_tx_id,
    _is_initial_cursor,
    _noop_stale_result,
    _normalize_utc,
    _parse_scan_cursor,
    _require_type,
    _ScanCursor,
    _ScanStepState,
    _worker_target_id,
)
from .events import DomainEvent, ProjectReasonCode, project_reason
from .group_cell import GroupAggregate, GroupMemberInterval, GroupWorkerEntry
from .layout import ready_owner_scope_key
from .locks import LockSpec
from .obligations import (
    TERMINAL_OBLIGATION_STATES,
    CommitObligationStepRequest,
    ObligationBusinessStepResult,
    ObligationRecord,
)
from .task_cell import TaskAggregate
from .tx import TxCommitResult


def _check_worker_removal_guard(
    group: GroupAggregate | None,
    req: WorkerRemovalStepRequest,
) -> GroupWorkerEntry | None:
    if group is None:
        return None
    worker = group.worker_set.get(req.machine_name.value)
    if worker is None:
        return None
    if worker.state != "draining":
        return None
    if worker.removal_obligation_id != req.obligation_id:
        return None
    if worker.state_epoch != req.expected_worker_state_epoch:
        return None
    return worker


def _task_active_on_machine(task: TaskAggregate, machine_name: MachineName) -> bool:
    return task.active_claim is not None and task.active_claim.machine_name == machine_name


def _is_task_stranded_after_worker_removal(
    task: Any,
    group: GroupAggregate,
    removing_machine: MachineName,
) -> bool:
    """Return True if an unclaimed queued member has no surviving eligible active worker."""
    if task.phase != "queued" or task.active_claim is not None or task.current_attempt is not None:
        return False
    if (
        task.control.cancellation_requested_at is not None
        or task.control.cancellation_op_id is not None
        or task.control.cleanup_pending
        or task.control.cleanup_op_id is not None
    ):
        return False
    for m_name, entry in group.worker_set.items():
        if m_name == removing_machine.value:
            continue
        if entry.state != "active":
            continue
        if task.placement.mode is PlacementMode.MACHINES and MachineName(m_name) not in task.placement.machines:
            continue
        if task.spec_ref.lane is Lane.GPU and not fits_worker_gpu_limit(
            task.spec_ref.requested_gpus, entry.gpu_limit_gpus
        ):
            continue
        return False
    return True


def _worker_remove_identity_matches(
    record: ObligationRecord,
    *,
    group_name: GroupName,
    machine_name: MachineName,
    obligation_id: OperationId,
    expected_epoch: int,
) -> bool:
    payload = record.payload
    return (
        record.obligation_kind == "worker_remove"
        and record.target_id == _worker_target_id(group_name, machine_name)
        and payload.get("group_name") == group_name.value
        and payload.get("machine_name") == machine_name.value
        and payload.get("removal_obligation_id") == obligation_id.value
        and payload.get("expected_worker_state_epoch") == expected_epoch
    )


def _validate_worker_remove_replay(
    *,
    obl_id: OperationId,
    group_name: GroupName,
    machine_name: MachineName,
    terminate_running: bool,
    obligation_kind: str,
    target_id: str,
    payload: Mapping[str, Any],
) -> int:
    expected_target = _worker_target_id(group_name, machine_name)
    if obligation_kind != "worker_remove" or target_id != expected_target:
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
    return require_strict_int(
        payload.get("expected_worker_state_epoch"),
        "payload.expected_worker_state_epoch",
        min_value=0,
    )


def classify_worker_removal_stale_outcome(
    *,
    group: GroupAggregate | None,
    read_durable_obligation: Callable[[], ObligationRecord | None],
    obligation_id: OperationId,
    group_name: GroupName,
    machine_name: MachineName,
    expected_worker_state_epoch: int,
    terminate_running: bool,
    verify_binding: Callable[[Mapping[str, Any]], bool],
    raw_result: ObligationBusinessStepResult,
) -> ObligationBusinessStepResult:
    """Classify a ``worker_remove`` ``noop_stale`` outcome using durable authority proofs.

    Recovers ``status="completed"`` with the original ``retirement_proof`` if and only if:
    1. ``machine_name`` is ``removing`` at ``expected_worker_state_epoch + 1`` with
       ``removal_obligation_id is None``.
    2. The durable obligation record is non-terminal and matches every immutable identity
       and policy field.
    3. ``verify_binding(durable_obligation.cursor)`` verifies the durable intent and
       HMAC-signed cursor ownership binding.

    Otherwise fails closed by returning ``raw_result`` (never guessing completion or
    supersession).
    """
    if raw_result.status != "noop_stale":
        return raw_result
    worker = group.worker_set.get(machine_name.value) if group is not None else None
    if (
        worker is None
        or worker.state != "removing"
        or worker.state_epoch != expected_worker_state_epoch + 1
        or worker.removal_obligation_id is not None
    ):
        return raw_result
    durable_obligation = read_durable_obligation()
    if (
        durable_obligation is None
        or durable_obligation.state in TERMINAL_OBLIGATION_STATES
        or durable_obligation.obligation_id != obligation_id
        or not _worker_remove_identity_matches(
            durable_obligation,
            group_name=group_name,
            machine_name=machine_name,
            obligation_id=obligation_id,
            expected_epoch=expected_worker_state_epoch,
        )
        or type(durable_obligation.payload.get("expected_worker_state_epoch")) is not int
        or type(durable_obligation.payload.get("terminate_running")) is not bool
        or durable_obligation.payload.get("terminate_running") is not terminate_running
    ):
        return raw_result
    if not verify_binding(durable_obligation.cursor):
        return raw_result
    return ObligationBusinessStepResult(
        status="completed",
        next_phase="done",
        next_cursor=durable_obligation.cursor,
        payload_updates=None,
        retirement_proof={
            "group_name": group_name.value,
            "machine_name": machine_name.value,
            "obligation_id": obligation_id.value,
            "removed_worker_state_epoch": expected_worker_state_epoch,
        },
        reason=None,
    )


def _baseline_reset_result(
    req: WorkerRemovalStepRequest,
    baseline: Mapping[str, Any] | None,
    *,
    mac_key: str,
) -> ObligationBusinessStepResult:
    reset_cursor = _ScanCursor(scan_baseline=baseline).bound(
        obligation_id=req.obligation_id,
        group_name=req.group_name,
        generation=req.expected_worker_state_epoch,
    )
    return ObligationBusinessStepResult(
        status="waiting",
        next_phase="drain_worker",
        next_cursor=reset_cursor.to_dict(progress_scope=ProgressScope.NONE, mac_key=mac_key),
        wait_scope=WaitScope.SHARED,
        idle_blocking=True,
        payload_updates={"blocking_task_ids": ()},
        reason=project_reason(ProjectReasonCode.CAS_CONFLICT),
    )


def _read_group_header_for_worker_removal_guard(
    rt: _GroupControlRuntime,
    req: WorkerRemovalStepRequest,
) -> tuple[GroupAggregate, GroupWorkerEntry, Mapping[str, Any]] | None:
    group_scope = _group_scope_key(req.group_name)
    locks = (
        LockSpec(rt.deps.locks.schema_key(), mode="shared", create=False),
        LockSpec(rt.deps.locks.group_key(req.group_name), mode="exclusive"),
        LockSpec(rt.deps.locks.scope_key(group_scope), mode="shared"),
    )
    with rt.deps.locks.acquire_specs(locks) as acquisitions:
        if not acquisitions or any(not acq.acquired for acq in acquisitions):
            _ensure_tx_error(
                "group_lock_unavailable",
                f"Failed to lock group {req.group_name.value!r} for epoch guard.",
            )
        group = rt.deps.groups.read_group(req.group_name, ensure_durable=True)
        worker = _check_worker_removal_guard(group, req)
        if worker is None:
            return None
        assert group is not None
        scope_snap = rt.deps.scope_fences.read_scope_fence(group_scope, ensure_durable=True)
        baseline = _build_worker_removal_scan_baseline(group, worker, req.obligation_id, group_scope, scope_snap)
        return group, worker, baseline


def _rollback_unlinked_worker_removal(
    rt: _GroupControlRuntime,
    group_name: GroupName,
    machine_name: MachineName,
    obligation_id: OperationId,
    expected_epoch: int,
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
        attempt_tx_id = _hash_tx_id("wrem-rb", obligation_id.value, str(attempt))

        def _rollback(
            _tx_id: TxId = attempt_tx_id,
        ) -> tuple[GroupAggregate | None, list[DomainEvent]] | TxCommitResult[GroupAggregate | None]:
            current = rt.deps.groups.read_group(group_name, ensure_durable=True)
            if current is None:
                return None, []
            worker = current.worker_set.get(machine_name.value)
            if (
                worker is None
                or worker.state != "draining"
                or worker.removal_obligation_id != obligation_id
                or worker.state_epoch != expected_epoch
            ):
                return current, []
            next_workers = dict(current.worker_set)
            next_workers[machine_name.value] = GroupWorkerEntry(
                state="active",
                scheduling_role=worker.scheduling_role,
                gpu_limit_gpus=worker.gpu_limit_gpus,
                state_epoch=worker.state_epoch + 1,
                removal_obligation_id=None,
            )
            return rt.publish_group_locked(
                current,
                tx_id=_tx_id,
                op_kind="rollback_worker_removal",
                updated_at=updated_at,
                actor=actor,
                fence=fence,
                updates={
                    "worker_set": next_workers,
                    "worker_set_epoch": current.worker_set_epoch + 1,
                },
            )

        res = rt.deps.tx.run_locked_tx(
            locks=locks,
            scope_touches=(),
            tx_id=attempt_tx_id,
            action=_rollback,
            actor=actor,
            updated_at=updated_at,
            mutation_fence=fence,
        )
        if res.outcome == "won":
            return res.value
    return None


def begin_worker_removal(
    rt: _GroupControlRuntime,
    group_name: GroupName,
    machine_name: MachineName,
    *,
    terminate_running: bool,
    actor: VerifiedActor,
    obligation_id: OperationId | None = None,
    tx_id: TxId | None = None,
    updated_at: datetime | str | None = None,
    fence: storage_mod.MutationFence | None = None,
    failpoint: Callable[[str], None] | None = None,
) -> WorkerRemovalStarted:
    """Transition ``machine_name`` to ``draining``, bind ``removal_obligation_id``, and enqueue obligation."""
    _require_type("group_name", group_name, GroupName)
    _require_type("machine_name", machine_name, MachineName)
    require_strict_bool(terminate_running, "terminate_running")
    _require_type("actor", actor, VerifiedActor)
    _require_type("obligation_id", obligation_id, OperationId, optional=True)
    _require_type("tx_id", tx_id, TxId, optional=True)
    _require_type("fence", fence, storage_mod.MutationFence, optional=True)
    if failpoint is not None and not callable(failpoint):
        raise ValidationError("invalid_failpoint", "failpoint must be callable or None.")
    actor.require(PrincipalCapabilities.MUTATE_GROUP_WORKERS, operation="begin_worker_removal")
    actor.require(PrincipalCapabilities.ADVANCE_OBLIGATION, operation="begin_worker_removal")

    obl_id = obligation_id if obligation_id is not None else _generate_obligation_id("obl-wrem")
    base_tx_id = tx_id if tx_id is not None else _generate_tx_id("wrem-begin")
    now_str = _normalize_utc(updated_at)

    group_scope = _group_scope_key(group_name)
    # Hold 10(SH) -> 40(EX) -> 70(SH, create=False) -> 81(EX) so replay checks
    # cannot race against a concurrent start/complete + worker re-add!
    locks = (
        LockSpec(rt.deps.locks.group_key(group_name), mode="exclusive"),
        LockSpec(rt.deps.locks.obligations_key(), mode="shared", create=False),
        LockSpec(rt.deps.locks.scope_key(group_scope), mode="exclusive"),
    )

    def _adopt_winning_removal(winning_obl_id: OperationId) -> tuple[bool, str]:
        winning_terminate, winning_mac_key = rt.require_obligation_intent(
            winning_obl_id,
            obligation_kind="worker_remove",
            group_name=group_name,
            machine_name=machine_name,
            ensure_durable=True,
        )
        if obligation_id is not None and winning_terminate != terminate_running:
            raise ConflictError(
                "worker_removal_intent_conflict",
                f"Existing removal intent for {winning_obl_id.value!r} has terminate_running={winning_terminate!r}.",
                reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
            )
        return winning_terminate, winning_mac_key

    published_group: GroupAggregate | None = None
    bound_obl_id = obl_id
    expected_epoch = 0
    effective_terminate = terminate_running
    replayed = False
    adopted_mac_key: str | None = None
    used_tx_id = base_tx_id

    for attempt in range(_MAX_CAS_RETRIES):
        if failpoint is not None and attempt == 0:
            failpoint("before_worker_removal_attempt")

        attempt_tx_id = base_tx_id if attempt == 0 else _hash_tx_id("wrem-begin", base_tx_id.value, str(attempt))
        retry_for_pending = False
        replay_holder: list[tuple[WorkerRemovalStarted, str]] = []
        direct_replay_return: list[WorkerRemovalStarted] = []

        def _action(
            _tx_id: TxId = attempt_tx_id,
        ) -> tuple[GroupAggregate | None, list[DomainEvent]] | TxCommitResult[GroupAggregate | None]:
            nonlocal retry_for_pending
            current = rt.deps.groups.read_group(group_name, ensure_durable=True)
            if current is None:
                raise ConflictError("group_not_found", f"Group {group_name.value!r} does not exist.")

            # In-lock active/retired obligation replay check before mutating active worker.
            if obligation_id is not None:
                existing_obl = rt.deps.obligations.read_obligation_item(obl_id, ensure_durable=True)
                if existing_obl is not None:
                    orig_epoch = _validate_worker_remove_replay(
                        obl_id=obl_id,
                        group_name=group_name,
                        machine_name=machine_name,
                        terminate_running=terminate_running,
                        obligation_kind=existing_obl.obligation_kind,
                        target_id=existing_obl.target_id,
                        payload=existing_obl.payload,
                    )
                    direct_replay_return.append(
                        WorkerRemovalStarted(
                            group_name=group_name,
                            machine_name=machine_name,
                            obligation_id=obl_id,
                            expected_worker_state_epoch=orig_epoch,
                            terminate_running=terminate_running,
                            group=current,
                            tx_id=_tx_id,
                            replayed=True,
                        )
                    )
                    return current, []

                retired = rt.read_retired_obligation(obl_id)
                if retired is not None:
                    orig_epoch = _validate_worker_remove_replay(
                        obl_id=obl_id,
                        group_name=group_name,
                        machine_name=machine_name,
                        terminate_running=terminate_running,
                        obligation_kind=str(retired.get("obligation_kind", "")),
                        target_id=str(retired.get("target_id", "")),
                        payload=retired.get("payload", {}),
                    )
                    direct_replay_return.append(
                        WorkerRemovalStarted(
                            group_name=group_name,
                            machine_name=machine_name,
                            obligation_id=obl_id,
                            expected_worker_state_epoch=orig_epoch,
                            terminate_running=terminate_running,
                            group=current,
                            tx_id=_tx_id,
                            replayed=True,
                        )
                    )
                    return current, []

            # Validate/claim explicit obligation_id ownership before pending_submission reconcile / mutation.
            if obligation_id is not None:
                rt.claim_obligation_intent(
                    obl_id,
                    obligation_kind="worker_remove",
                    group_name=group_name,
                    machine_name=machine_name,
                    terminate_running=terminate_running,
                    created_at=now_str,
                    fence=fence,
                )

            # Reconcile COMMITTED/ABORTED pending_submission before checking worker membership.
            if rt.pending_needs_reconcile_locked(current):
                retry_for_pending = True
                return TxCommitResult(outcome="lost", value=None)

            worker = current.worker_set.get(machine_name.value)
            if worker is None:
                raise ConflictError(
                    "group_worker_not_found",
                    f"Worker {machine_name.value!r} is not a member of group {group_name.value!r}.",
                )
            if worker.state == "draining" and worker.removal_obligation_id is not None:
                if obligation_id is not None and worker.removal_obligation_id != obligation_id:
                    raise ConflictError(
                        "worker_removal_already_active",
                        f"Worker {machine_name.value!r} already has active removal obligation "
                        f"{worker.removal_obligation_id.value!r}.",
                    )
                winning_terminate, winning_mac_key = _adopt_winning_removal(worker.removal_obligation_id)
                replay_holder.append(
                    (
                        WorkerRemovalStarted(
                            group_name=group_name,
                            machine_name=machine_name,
                            obligation_id=worker.removal_obligation_id,
                            expected_worker_state_epoch=worker.state_epoch,
                            terminate_running=winning_terminate,
                            group=current,
                            tx_id=_tx_id,
                            replayed=True,
                        ),
                        winning_mac_key,
                    )
                )
                return current, []
            if worker.state == "removing":
                raise ConflictError(
                    "worker_already_removing",
                    f"Worker {machine_name.value!r} is already removing from group {group_name.value!r}.",
                )

            # Claim project-wide unique obligation ownership before publishing Group draining.
            if obligation_id is None:
                rt.claim_obligation_intent(
                    obl_id,
                    obligation_kind="worker_remove",
                    group_name=group_name,
                    machine_name=machine_name,
                    terminate_running=terminate_running,
                    created_at=now_str,
                    fence=fence,
                )
            next_workers = dict(current.worker_set)
            next_workers[machine_name.value] = GroupWorkerEntry(
                state="draining",
                scheduling_role=worker.scheduling_role,
                gpu_limit_gpus=worker.gpu_limit_gpus,
                state_epoch=worker.state_epoch + 1,
                removal_obligation_id=obl_id,
            )
            return rt.publish_group_locked(
                current,
                tx_id=_tx_id,
                op_kind="begin_worker_removal",
                updated_at=now_str,
                actor=actor,
                fence=fence,
                updates={
                    "worker_set": next_workers,
                    "worker_set_epoch": current.worker_set_epoch + 1,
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

        if direct_replay_return:
            return direct_replay_return[0]
        if retry_for_pending:
            rt.reconcile_committed_pending_if_present(group_name, actor=actor, updated_at=now_str, fence=fence)
            continue
        if replay_holder:
            started, adopted_mac_key = replay_holder[0]
            published_group = started.group
            bound_obl_id = started.obligation_id
            expected_epoch = started.expected_worker_state_epoch
            effective_terminate = started.terminate_running
            replayed = True
            used_tx_id = started.tx_id
            break
        if res.outcome == "won" and res.value is not None:
            published_group = res.value
            updated_worker = published_group.worker_set[machine_name.value]
            assert updated_worker.removal_obligation_id is not None
            bound_obl_id = updated_worker.removal_obligation_id
            expected_epoch = updated_worker.state_epoch
            used_tx_id = attempt_tx_id
            break

    if published_group is None:
        raise ConflictError(
            "worker_removal_cas_conflict",
            f"Exceeded retries starting removal for worker {machine_name.value!r}.",
        )

    rt.deps.locks.assert_stack_empty()
    if failpoint is not None:
        failpoint("after_group_cas_before_enqueue")

    if replayed:
        assert adopted_mac_key is not None
        mac_key = adopted_mac_key
        existing_obl = rt.deps.obligations.read_obligation_item(bound_obl_id, ensure_durable=True)
        if existing_obl is not None and existing_obl.state in {"PREPARED", "PENDING", "WAITING"}:
            if not _worker_remove_identity_matches(
                existing_obl,
                group_name=group_name,
                machine_name=machine_name,
                obligation_id=bound_obl_id,
                expected_epoch=expected_epoch,
            ):
                raise ConflictError(
                    "obligation_id_conflict",
                    f"Active worker_remove obligation {bound_obl_id.value!r} disagrees with adopted worker identity.",
                    reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
                )
            return WorkerRemovalStarted(
                group_name=group_name,
                machine_name=machine_name,
                obligation_id=bound_obl_id,
                expected_worker_state_epoch=expected_epoch,
                terminate_running=effective_terminate,
                group=published_group,
                tx_id=used_tx_id,
                replayed=True,
            )
    else:
        mac_key = rt.claim_obligation_intent(
            bound_obl_id,
            obligation_kind="worker_remove",
            group_name=group_name,
            machine_name=machine_name,
            terminate_running=effective_terminate,
            created_at=now_str,
            fence=fence,
        )
    initial_cursor = _ScanCursor().bound(
        obligation_id=bound_obl_id,
        group_name=group_name,
        generation=expected_epoch,
    )
    enqueue_outcome = rt.deps.obligations.enqueue_obligation(
        obligation_id=bound_obl_id,
        obligation_kind="worker_remove",
        target_id=_worker_target_id(group_name, machine_name),
        tx_id=_hash_tx_id("wrem-obl", bound_obl_id.value),
        actor=actor,
        phase="drain_worker",
        cursor=initial_cursor.to_dict(mac_key=mac_key),
        payload={
            "group_name": group_name.value,
            "machine_name": machine_name.value,
            "removal_obligation_id": bound_obl_id.value,
            "expected_worker_state_epoch": expected_epoch,
            "terminate_running": effective_terminate,
        },
        due_at=now_str,
        created_at=now_str,
        mutation_fence=fence,
    )
    if enqueue_outcome.status == "already_terminal":
        if not replayed:
            rolled_back = _rollback_unlinked_worker_removal(
                rt,
                group_name,
                machine_name,
                bound_obl_id,
                expected_epoch,
                actor=actor,
                updated_at=now_str,
                fence=fence,
            )
            if enqueue_outcome.record is None:
                _fail(
                    "unknown_retired_generation",
                    f"Retired obligation {bound_obl_id.value!r} reported already_terminal without record.",
                    ProjectReasonCode.OBLIGATION_CONFLICT,
                )
            retired = rt.read_retired_obligation(
                bound_obl_id,
                generation=enqueue_outcome.record.generation,
            )
            if retired is not None:
                orig_epoch = _validate_worker_remove_replay(
                    obl_id=bound_obl_id,
                    group_name=group_name,
                    machine_name=machine_name,
                    terminate_running=effective_terminate,
                    obligation_kind=str(retired.get("obligation_kind", "")),
                    target_id=str(retired.get("target_id", "")),
                    payload=retired.get("payload", {}),
                )
                return WorkerRemovalStarted(
                    group_name=group_name,
                    machine_name=machine_name,
                    obligation_id=bound_obl_id,
                    expected_worker_state_epoch=orig_epoch,
                    terminate_running=effective_terminate,
                    group=rolled_back if rolled_back is not None else published_group,
                    tx_id=used_tx_id,
                    replayed=True,
                )
            _fail(
                "worker_removal_obligation_terminal",
                f"Worker removal obligation {bound_obl_id.value!r} already terminal on new drain.",
                ProjectReasonCode.OBLIGATION_CONFLICT,
            )
    elif enqueue_outcome.status == "conflict":
        conflict_rec = enqueue_outcome.record
        if (
            conflict_rec is not None
            and conflict_rec.state in {"PREPARED", "PENDING", "WAITING"}
            and _worker_remove_identity_matches(
                conflict_rec,
                group_name=group_name,
                machine_name=machine_name,
                obligation_id=bound_obl_id,
                expected_epoch=expected_epoch,
            )
        ):
            conflict_term = conflict_rec.payload.get("terminate_running")
            eff_term = conflict_term if type(conflict_term) is bool else effective_terminate
            return WorkerRemovalStarted(
                group_name=group_name,
                machine_name=machine_name,
                obligation_id=bound_obl_id,
                expected_worker_state_epoch=expected_epoch,
                terminate_running=eff_term,
                group=published_group,
                tx_id=used_tx_id,
                replayed=True,
            )
        if not replayed:
            _rollback_unlinked_worker_removal(
                rt,
                group_name,
                machine_name,
                bound_obl_id,
                expected_epoch,
                actor=actor,
                updated_at=now_str,
                fence=fence,
            )
        raise ConflictError(
            "obligation_id_conflict",
            f"Worker removal obligation {bound_obl_id.value!r} conflicted at enqueue.",
            reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
        )
    elif enqueue_outcome.status != "committed":
        _fail(
            "worker_removal_enqueue_failed",
            f"Failed to enqueue worker_remove obligation {bound_obl_id.value!r}: {enqueue_outcome.status}",
            ProjectReasonCode.OBLIGATION_CONFLICT,
        )

    return WorkerRemovalStarted(
        group_name=group_name,
        machine_name=machine_name,
        obligation_id=bound_obl_id,
        expected_worker_state_epoch=expected_epoch,
        terminate_running=effective_terminate,
        group=published_group,
        tx_id=used_tx_id,
        replayed=replayed,
    )


def escalate_worker_removal_terminate(
    rt: _GroupControlRuntime,
    group_name: GroupName,
    machine_name: MachineName,
    obligation_id: OperationId,
    *,
    expected_worker_state_epoch: int,
    actor: VerifiedActor,
    tx_id: TxId | None = None,
    updated_at: datetime | str | None = None,
    fence: storage_mod.MutationFence | None = None,
) -> bool:
    """Monotonically escalate an active ``worker_remove`` obligation from drain to ``terminate_running=True``."""
    _require_type("group_name", group_name, GroupName)
    _require_type("machine_name", machine_name, MachineName)
    _require_type("obligation_id", obligation_id, OperationId)
    require_strict_int(expected_worker_state_epoch, "expected_worker_state_epoch", min_value=0)
    _require_type("actor", actor, VerifiedActor)
    actor.require(PrincipalCapabilities.MUTATE_GROUP_WORKERS, operation="escalate_worker_removal_terminate")
    actor.require(PrincipalCapabilities.ADVANCE_OBLIGATION, operation="escalate_worker_removal_terminate")

    now_str = _normalize_utc(updated_at)
    base_tx_id = tx_id if tx_id is not None else _generate_tx_id("wrem-esc")
    obligations = rt.deps.obligations

    # Validate the active obligation identity BEFORE mutating intent.json.
    initial_rec = obligations.read_obligation_item(obligation_id, ensure_durable=True)
    if initial_rec is None or initial_rec.state in {"COMPLETED", "INTERVENTION", "SUPERSEDED"}:
        return False
    if not _worker_remove_identity_matches(
        initial_rec,
        group_name=group_name,
        machine_name=machine_name,
        obligation_id=obligation_id,
        expected_epoch=expected_worker_state_epoch,
    ):
        raise ConflictError(
            "obligation_id_conflict",
            f"Active worker_remove obligation {obligation_id.value!r} disagrees with worker identity.",
            reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
        )

    _, hmac_key = rt.escalate_obligation_intent_terminate(
        obligation_id,
        group_name=group_name,
        machine_name=machine_name,
        fence=fence,
    )
    initial_cursor = _ScanCursor().bound(
        obligation_id=obligation_id,
        group_name=group_name,
        generation=expected_worker_state_epoch,
    )
    signed_cursor = initial_cursor.to_dict(mac_key=hmac_key)
    for attempt in range(_MAX_CAS_RETRIES):
        record = initial_rec if attempt == 0 else obligations.read_obligation_item(obligation_id, ensure_durable=True)
        if record is None or record.state in {"COMPLETED", "INTERVENTION", "SUPERSEDED"}:
            return False
        if record.payload.get("terminate_running") is True:
            return True
        if not _worker_remove_identity_matches(
            record,
            group_name=group_name,
            machine_name=machine_name,
            obligation_id=obligation_id,
            expected_epoch=expected_worker_state_epoch,
        ):
            raise ConflictError(
                "obligation_id_conflict",
                f"Active worker_remove obligation {obligation_id.value!r} disagrees with worker identity.",
                reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
            )
        attempt_tx_id = base_tx_id if attempt == 0 else _hash_tx_id("wrem-esc", base_tx_id.value, str(attempt))
        outcome = obligations.commit_obligation_step(
            CommitObligationStepRequest(
                expected_key=record.key,
                tx_id=attempt_tx_id,
                next_state="PENDING",
                next_phase="drain_worker",
                next_cursor=signed_cursor,
                next_due_at=now_str,
                payload_updates={"terminate_running": True},
            ),
            actor=actor,
            mutation_fence=fence,
        )
        if outcome.status == "committed":
            return True
        if outcome.status == "already_terminal":
            return False
        if outcome.status != "conflict":
            return False
    raise ConflictError(
        "worker_removal_escalation_conflict",
        f"Exceeded retries escalating terminate_running for obligation {obligation_id.value!r}.",
    )


def complete_worker_removal_step(
    rt: _GroupControlRuntime,
    scanner: _gc_scan._GroupIntervalScanner,
    req: WorkerRemovalStepRequest,
    *,
    budget: WorkBudget,
    actor: VerifiedActor,
    fence: storage_mod.MutationFence | None = None,
) -> ObligationBusinessStepResult:
    """Verify draining worker has zero live attempts, then transition it to ``removing``."""
    _require_type("req", req, WorkerRemovalStepRequest)
    _require_type("budget", budget, WorkBudget)
    _require_type("actor", actor, VerifiedActor)
    _require_type("fence", fence, storage_mod.MutationFence, optional=True)
    actor.require(PrincipalCapabilities.ADVANCE_OBLIGATION, operation="complete_worker_removal_step")
    _gc_scan._require_min_step_budget(budget)

    now_str = _normalize_utc(req.updated_at)
    raw_cursor_obj = _parse_scan_cursor(req.cursor)

    # Phase-2 guard (header-only; zero writes, zero cold reads, zero Rank-70 lock).
    # Capture fixed-size Group + Ready ScopeEvidence baseline atomically under 10(SH)->40(EX)->81(SH).
    guard_snapshot = _read_group_header_for_worker_removal_guard(rt, req)
    if guard_snapshot is None:
        return _noop_stale_result(raw_cursor_obj)
    group, _worker, fresh_baseline = guard_snapshot

    # Single immutable intent validation before any reconciliation or Group mutation.
    auth_terminate, cursor_hmac_key = rt.require_obligation_intent(
        req.obligation_id,
        obligation_kind="worker_remove",
        group_name=req.group_name,
        machine_name=req.machine_name,
    )
    obl_rec = rt.read_obligation_record_lock_free(req.obligation_id)
    if obl_rec is not None:
        obl_terminate = obl_rec.payload.get("terminate_running")
        if obl_rec.obligation_kind != "worker_remove" or obl_rec.target_id != _worker_target_id(
            req.group_name, req.machine_name
        ):
            _fail(
                "worker_removal_policy_corrupt",
                f"Obligation {req.obligation_id.value!r} disagrees with durable removal intent.",
                ProjectReasonCode.OBLIGATION_CONFLICT,
            )
        if obl_terminate is False and auth_terminate is True:
            # Reconcile an interrupted monotonic False -> True escalation (intent flipped before obligation commit).
            reset_cursor = _ScanCursor().bound(
                obligation_id=req.obligation_id,
                group_name=req.group_name,
                generation=req.expected_worker_state_epoch,
            )
            return ObligationBusinessStepResult(
                status="progressed",
                next_phase="drain_worker",
                next_cursor=reset_cursor.to_dict(progress_scope=ProgressScope.SHARED, mac_key=cursor_hmac_key),
                payload_updates={"terminate_running": True},
            )
        if obl_terminate is True and auth_terminate is False:
            # Re-read intent once to distinguish a concurrent False -> True escalation from corruption.
            auth_terminate, cursor_hmac_key = rt.require_obligation_intent(
                req.obligation_id,
                obligation_kind="worker_remove",
                group_name=req.group_name,
                machine_name=req.machine_name,
                ensure_durable=True,
            )
        if obl_terminate != auth_terminate:
            _fail(
                "worker_removal_policy_corrupt",
                f"Obligation {req.obligation_id.value!r} disagrees with durable removal intent.",
                ProjectReasonCode.OBLIGATION_CONFLICT,
            )
    if req.terminate_running != auth_terminate:
        raise ConflictError(
            "worker_removal_policy_mismatch",
            f"req.terminate_running={req.terminate_running!r} does not match authoritative "
            f"terminate_running={auth_terminate!r} for {req.obligation_id.value!r}.",
            reason=project_reason(ProjectReasonCode.OBLIGATION_CONFLICT),
        )

    # Reconcile any COMMITTED/ABORTED pending_submission before validating/scanning intervals.
    if group.pending_submission is not None:
        reconciled = rt.reconcile_committed_pending_if_present(
            req.group_name, actor=actor, updated_at=now_str, fence=fence
        )
        if reconciled:
            guard_snapshot = _read_group_header_for_worker_removal_guard(rt, req)
            if guard_snapshot is None:
                return _noop_stale_result(raw_cursor_obj)
            group, _worker, fresh_baseline = guard_snapshot

    cur = rt.bind_and_validate_cursor(
        req.cursor,
        obligation_id=req.obligation_id,
        group_name=req.group_name,
        expected_generation=req.expected_worker_state_epoch,
        group=group,
        obl_rec=obl_rec,
        mac_key=cursor_hmac_key,
    )
    group_scope = _group_scope_key(req.group_name)
    if cur.scan_baseline is None:
        if _is_initial_cursor(cur):
            cur = replace(cur, scan_baseline=fresh_baseline)
        else:
            # Never attach a fresh baseline to an already-advanced legacy cursor; restart cleanly.
            return _baseline_reset_result(req, fresh_baseline, mac_key=cursor_hmac_key)
    else:
        baseline_header = cur.scan_baseline.get("ready_scope_header")
        baseline_scope_key = baseline_header.get("scope_key") if isinstance(baseline_header, Mapping) else None
        if (
            cur.scan_baseline.get("obligation_id") != req.obligation_id.value
            or cur.scan_baseline.get("worker_state_epoch") != req.expected_worker_state_epoch
            or baseline_scope_key != group_scope.value
        ):
            return _baseline_reset_result(req, fresh_baseline, mac_key=cursor_hmac_key)
        if _is_initial_cursor(replace(cur, scan_baseline=None, interval_op_id=None)):
            # Starting a fresh full pass from item 0 (e.g. after wrap-back to earliest_active at index 0):
            # bind to the freshly captured 40(EX)->81(SH) baseline so drain-wait settlements prior to
            # this pass do not trigger a spurious reset after scanning every item.
            cur = replace(cur, scan_baseline=fresh_baseline)

    def _guard_check(cur_group: GroupAggregate | None) -> bool:
        return _check_worker_removal_guard(cur_group, req) is not None

    state = _ScanStepState(cur=cur)

    stranded_result: ObligationBusinessStepResult | None = None

    def _record_active(c: _ScanCursor) -> _ScanCursor:
        if c.earliest_active is None:
            return replace(c, earliest_active=MappingProxyType(c.base_position()))
        return c

    def _run_detached_page(
        task_id: TaskId,
        c: _ScanCursor,
        interval: GroupMemberInterval,
        *,
        page_item_count: int,
        page_iv_count: int,
        prev_cold_ref: str | None,
        prev_cold_digest: str | None,
    ) -> tuple[Literal["continue", "done", "budget"], _ScanCursor]:
        assert c.detached_page_ref is not None
        det_path = rt.deps.layout.task_dir(task_id) / c.detached_page_ref
        det_bytes = _gc_scan._file_size_or_zero(det_path)
        res_det = _gc_scan._reserve_read(
            budget, det_bytes, allow_first_overrun=(state.processed == 0 and not state.cursor_advanced)
        )
        if res_det is None:
            return "budget", c
        try:
            det_page = rt.deps.tasks.read_detached_attempts_page(
                task_id,
                c.detached_page_ref,
                expected_digest=(None if c.detached_page_digest is None else Digest(c.detached_page_digest)),
                ensure_durable=True,
            )
        finally:
            _gc_scan._commit_read(budget, res_det, max(det_bytes, _gc_scan._file_size_or_zero(det_path)))
        found_det = any(e.machine_name == req.machine_name and e.settled_ref is None for e in det_page.items)
        if found_det:
            c = _record_active(c)
            budget.consume_item()
            state.processed += 1
            state.cursor_advanced = True
            nxt, done_all = scanner.advance_past_item(
                group,
                c,
                interval,
                page_item_count=page_item_count,
                page_interval_count=page_iv_count,
                prev_cold_ref=prev_cold_ref,
                prev_cold_digest=prev_cold_digest,
                keep_earliest_active=True,
            )
            return ("done", c) if done_all else ("continue", nxt if nxt is not None else c)
        if det_page.prev_page is not None:
            c = replace(
                c,
                detached_page_ref=det_page.prev_page.page_ref,
                detached_page_digest=det_page.prev_page.digest.value,
            )
            state.processed += 1
            state.cursor_advanced = True
            return "continue", c
        budget.consume_item()
        state.processed += 1
        state.cursor_advanced = True
        nxt, done_all = scanner.advance_past_item(
            group,
            c,
            interval,
            page_item_count=page_item_count,
            page_interval_count=page_iv_count,
            prev_cold_ref=prev_cold_ref,
            prev_cold_digest=prev_cold_digest,
            keep_earliest_active=True,
        )
        return ("done", c) if done_all else ("continue", nxt if nxt is not None else c)

    def _check_one_task(
        task_id: TaskId,
        c: _ScanCursor,
        *,
        expected_interval: GroupMemberInterval,
        allow_first_overrun: bool,
    ) -> tuple[
        Literal["done_item", "detached", "guard_failed", "retry", "budget_exhausted", "staged", "budget"],
        _ScanCursor,
    ]:
        nonlocal stranded_result
        # Fast staged path: skip unlocked pre-read completely when claim is already staged.
        if (
            auth_terminate
            and c.staged_owner_scope is not None
            and c.staged_claim_machine is not None
            and c.staged_claim_attempt_id is not None
            and c.staged_claim_fencing_token is not None
        ):
            cancel_outcome = scanner.run_cancel_staged_task_budgeted(
                group_name=req.group_name,
                task_id=task_id,
                obligation_id=req.obligation_id,
                terminate_running=True,
                tx_prefix="wrem-task",
                owner_scope=ScopeKey(c.staged_owner_scope),
                now_str=now_str,
                actor=actor,
                fence=fence,
                guard_check=_guard_check,
                op_kind="worker_remove_cancel_task",
                budget=budget,
                allow_first_overrun=allow_first_overrun,
                expected_machine_name=MachineName(c.staged_claim_machine),
                expected_attempt_id=AttemptId.parse(c.staged_claim_attempt_id),
                expected_fencing_token=FencingToken(c.staged_claim_fencing_token),
                expected_interval=expected_interval,
            )
            if cancel_outcome == "budget":
                return "budget", c
            if cancel_outcome == "guard_failed":
                return "guard_failed", c.cleared_staged_plan()
            if cancel_outcome in {"retry", "budget_exhausted"}:
                return cancel_outcome, c.cleared_staged_plan()
            if cancel_outcome in {"cancelled", "unchanged"}:
                return "done_item", _record_active(c.cleared_staged_plan())
            c = c.cleared_staged_plan()
            state.cursor_advanced = True
            return _check_one_task(task_id, c, expected_interval=expected_interval, allow_first_overrun=False)

        r_stat, task = scanner.read_task_budgeted(task_id, budget=budget, allow_first_overrun=allow_first_overrun)
        if r_stat == "budget":
            return "budget", c
        if task is None:
            return "done_item", c.cleared_staged_plan()
        scanner.assert_task_membership(
            task,
            task_id=task_id,
            group_name=req.group_name,
            expected_interval=expected_interval,
            expected_high_watermark=None,
        )
        active_on_machine = _task_active_on_machine(task, req.machine_name)
        detached_hot_on_machine = any(
            entry.machine_name == req.machine_name and entry.settled_ref is None
            for entry in task.detached_live_attempts.hot
        )
        if active_on_machine and auth_terminate:
            assert task.active_claim is not None
            if not task.control.terminate_running or task.control.cancellation_requested_at is None:
                owner_scope = ready_owner_scope_key(task.placement, group_name=task.group_name)
                staged_c = replace(
                    c,
                    staged_task_rev=None if task.rev is None else task.rev.value,
                    staged_task_incarnation=None if task.cell_incarnation is None else task.cell_incarnation.value,
                    staged_owner_scope=owner_scope.value,
                    staged_claim_machine=task.active_claim.machine_name.value,
                    staged_claim_attempt_id=task.active_claim.attempt_id.value,
                    staged_claim_fencing_token=task.active_claim.fencing_token.value,
                )
                cancel_outcome = scanner.run_cancel_staged_task_budgeted(
                    group_name=req.group_name,
                    task_id=task_id,
                    obligation_id=req.obligation_id,
                    terminate_running=True,
                    tx_prefix="wrem-task",
                    owner_scope=owner_scope,
                    now_str=now_str,
                    actor=actor,
                    fence=fence,
                    guard_check=_guard_check,
                    op_kind="worker_remove_cancel_task",
                    budget=budget,
                    allow_first_overrun=False,
                    expected_machine_name=req.machine_name,
                    expected_attempt_id=task.active_claim.attempt_id,
                    expected_fencing_token=task.active_claim.fencing_token,
                    expected_interval=expected_interval,
                )
                if cancel_outcome == "budget":
                    state.cursor_advanced = True
                    return "staged", staged_c
                if cancel_outcome == "guard_failed":
                    return "guard_failed", c.cleared_staged_plan()
                if cancel_outcome in {"retry", "budget_exhausted"}:
                    return cancel_outcome, c.cleared_staged_plan()
                if cancel_outcome == "claim_changed":
                    c = c.cleared_staged_plan()
                    state.cursor_advanced = True
                    r_rr, reread = scanner.read_task_budgeted(task_id, budget=budget, allow_first_overrun=False)
                    if r_rr == "budget":
                        return "staged", c
                    active_on_machine = reread is not None and _task_active_on_machine(reread, req.machine_name)
                    detached_hot_on_machine = reread is not None and any(
                        entry.machine_name == req.machine_name and entry.settled_ref is None
                        for entry in reread.detached_live_attempts.hot
                    )
                    task = reread
        if active_on_machine or detached_hot_on_machine:
            return "done_item", _record_active(c.cleared_staged_plan())
        if task is not None and _is_task_stranded_after_worker_removal(task, group, req.machine_name):
            resumable_cursor = _record_active(c.cleared_staged_plan()).bound(
                obligation_id=req.obligation_id,
                group_name=req.group_name,
                generation=req.expected_worker_state_epoch,
            )
            stranded_result = ObligationBusinessStepResult(
                status="waiting",
                next_phase="drain_worker",
                next_cursor=resumable_cursor.to_dict(progress_scope=ProgressScope.NONE, mac_key=cursor_hmac_key),
                wait_scope=WaitScope.SHARED,
                idle_blocking=True,
                payload_updates={"blocking_task_ids": (task_id.value,)},
                reason=project_reason(ProjectReasonCode.VALIDATION_FAILED),
            )
            return "guard_failed", resumable_cursor
        if task is not None and task.detached_live_attempts.detached_attempts_root is not None:
            det_root = task.detached_live_attempts.detached_attempts_root
            return "detached", replace(
                c.cleared_staged_plan(),
                detached_page_ref=det_root.page_ref,
                detached_page_digest=det_root.digest.value,
            )
        return "done_item", c.cleared_staged_plan()

    def _handle_worker_item(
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
        cur_item = state.cur
        if cur_item.detached_page_ref is not None:
            if not from_pending:
                cur_item = replace(cur_item, pending_task_id=task_id.value, pending_page_item_count=page_len)
            det_status, nxt_cur = _run_detached_page(
                task_id,
                cur_item,
                interval,
                page_item_count=page_len,
                page_iv_count=page_iv_count,
                prev_cold_ref=prev_cold_ref,
                prev_cold_digest=prev_cold_digest,
            )
            if det_status == "budget":
                return "yield_budget", nxt_cur, None
            if det_status == "done":
                return "done_all", nxt_cur, None
            if not from_pending and nxt_cur.detached_page_ref is not None:
                return "continue_inner", nxt_cur, None
            return "continue_outer", nxt_cur, None

        chk_status, next_cur = _check_one_task(
            task_id,
            cur_item,
            expected_interval=interval,
            allow_first_overrun=allow_first_overrun,
        )
        if chk_status in {"budget", "staged"}:
            if not from_pending:
                next_cur = replace(next_cur, pending_task_id=task_id.value, pending_page_item_count=page_len)
                state.cursor_advanced = True
            return "yield_budget", next_cur, None
        if chk_status == "guard_failed":
            return "noop_stale", next_cur, None
        if chk_status in {"retry", "budget_exhausted"}:
            if not from_pending:
                next_cur = replace(next_cur, pending_task_id=task_id.value, pending_page_item_count=page_len)
            return "yield_unresolved", next_cur, chk_status
        if chk_status == "detached":
            if not from_pending:
                next_cur = replace(next_cur, pending_task_id=task_id.value, pending_page_item_count=page_len)
            state.processed += 1
            state.cursor_advanced = True
            return "continue_outer" if from_pending else "continue_inner", next_cur, None
        budget.consume_item()
        state.processed += 1
        state.cursor_advanced = True
        return "advance", next_cur, None

    early_result = scanner.run_outer_interval_scan(
        group,
        state,
        group_name=req.group_name,
        budget=budget,
        next_phase="drain_worker",
        cursor_hmac_key=cursor_hmac_key,
        keep_earliest_active=True,
        high_watermark=None,
        handle_item=_handle_worker_item,
    )
    if stranded_result is not None:
        return stranded_result
    if early_result is not None:
        if early_result.status != "noop_stale" and early_result.payload_updates is None:
            return replace(early_result, payload_updates={"blocking_task_ids": ()})
        return early_result
    cur = state.cur

    # Wrap back to earliest_active instead of completing if any active/detached member was seen.
    if cur.earliest_active is not None:
        is_peer = req.machine_name != actor.machine_name
        wrap_cursor = _ScanCursor(**cur.earliest_active, scan_baseline=cur.scan_baseline).bound(
            obligation_id=req.obligation_id,
            group_name=req.group_name,
            generation=req.expected_worker_state_epoch,
        )
        return ObligationBusinessStepResult(
            status="waiting",
            next_phase="drain_worker",
            next_cursor=wrap_cursor.to_dict(progress_scope=ProgressScope.NONE, mac_key=cursor_hmac_key),
            wait_scope=WaitScope.PEER_LOCAL if is_peer else WaitScope.SHARED,
            idle_blocking=not is_peer,
            payload_updates={"blocking_task_ids": ()},
        )

    # Zero live attempts remain on req.machine_name: re-verify all 3 epoch guards, Group boundary,
    # and Ready ScopeEvidence before transitioning draining -> removing.
    complete_tx_id = req.tx_id if req.tx_id is not None else _hash_tx_id("wrem-done", req.obligation_id.value)
    locks = (
        LockSpec(rt.deps.locks.group_key(req.group_name), mode="exclusive"),
        LockSpec(rt.deps.locks.scope_key(group_scope), mode="exclusive"),
    )
    completed_guard_failed = False
    baseline_drifted = False
    drift_baseline: Mapping[str, Any] | None = None
    scan_baseline = cur.scan_baseline

    for attempt in range(_MAX_CAS_RETRIES):
        attempt_tx_id = complete_tx_id if attempt == 0 else _hash_tx_id("wrem-done", complete_tx_id.value, str(attempt))
        retry_for_pending = False

        def _complete_action(
            _tx_id: TxId = attempt_tx_id,
        ) -> tuple[GroupAggregate | None, list[DomainEvent]] | TxCommitResult[GroupAggregate | None]:
            nonlocal completed_guard_failed, retry_for_pending, baseline_drifted, drift_baseline
            current = rt.deps.groups.read_group(req.group_name, ensure_durable=True)
            worker = _check_worker_removal_guard(current, req)
            if worker is None:
                completed_guard_failed = True
                return TxCommitResult(outcome="lost", value=None)
            assert current is not None
            if rt.pending_needs_reconcile_locked(current):
                retry_for_pending = True
                return TxCommitResult(outcome="lost", value=None)
            # Revalidate fixed-size O(1) scan baseline (Group boundaries + Ready header) under 40(EX)->81(EX).
            baseline_invalid = scan_baseline is None or not _baseline_matches_group(
                scan_baseline, current, worker, req.obligation_id
            )
            live_scope_snap = None
            if not baseline_invalid:
                assert scan_baseline is not None
                live_scope_snap = rt.deps.scope_fences.read_scope_fence(group_scope, ensure_durable=True)
                live_header = _build_ready_scope_header(group_scope, live_scope_snap)
                if live_header != scan_baseline["ready_scope_header"]:
                    baseline_invalid = True
            if baseline_invalid:
                if live_scope_snap is None:
                    live_scope_snap = rt.deps.scope_fences.read_scope_fence(group_scope, ensure_durable=True)
                drift_baseline = _build_worker_removal_scan_baseline(
                    current, worker, req.obligation_id, group_scope, live_scope_snap
                )
                baseline_drifted = True
                return TxCommitResult(outcome="lost", value=None)
            next_workers = dict(current.worker_set)
            next_workers[req.machine_name.value] = GroupWorkerEntry(
                state="removing",
                scheduling_role=worker.scheduling_role,
                gpu_limit_gpus=worker.gpu_limit_gpus,
                state_epoch=worker.state_epoch + 1,
                removal_obligation_id=None,
            )
            return rt.publish_group_locked(
                current,
                tx_id=_tx_id,
                op_kind="complete_worker_removal",
                updated_at=now_str,
                actor=actor,
                fence=fence,
                updates={
                    "worker_set": next_workers,
                    "worker_set_epoch": current.worker_set_epoch + 1,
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
        if baseline_drifted:
            return _baseline_reset_result(req, drift_baseline, mac_key=cursor_hmac_key)
        if retry_for_pending:
            rt.reconcile_committed_pending_if_present(req.group_name, actor=actor, updated_at=now_str, fence=fence)
            continue
        if res.outcome == "won":
            done_cursor = _ScanCursor(interval_source=cur.interval_source).bound(
                obligation_id=req.obligation_id,
                group_name=req.group_name,
                generation=req.expected_worker_state_epoch,
            )
            proof: dict[str, Any] = {
                "group_name": req.group_name.value,
                "machine_name": req.machine_name.value,
                "obligation_id": req.obligation_id.value,
                "removed_worker_state_epoch": req.expected_worker_state_epoch,
            }
            if res.value is not None:
                proof["worker_set_epoch"] = res.value.worker_set_epoch
            return ObligationBusinessStepResult(
                status="completed",
                next_phase="done",
                next_cursor=done_cursor.to_dict(
                    progress_scope=ProgressScope.OBLIGATION_COMPLETE,
                    mac_key=cursor_hmac_key,
                ),
                payload_updates={"blocking_task_ids": ()},
                retirement_proof=proof,
            )
    raise ConflictError(
        "worker_removal_complete_conflict",
        f"Exceeded retries completing removal for worker {req.machine_name.value!r}.",
    )
