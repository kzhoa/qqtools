"""Stateless lifecycle, projection-repair, and closed-GC obligation handlers.

Never holds ``OBLIGATIONS(70)`` or nests cross-authority locks; never imports
``machine/``, ``execution/``, ``isolation/``, ``agent/``, or ``app/``.
"""

from __future__ import annotations

import os
import stat
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any, Final

from ... import kernel, project
from ... import storage as _storage
from ...project.cleanup import build_waiver_acknowledgement
from .. import coverage as _cov
from .. import dependencies as _deps
from .. import observation as _obs
from .. import ready as _ready
from .contracts import (
    LocalCleanupAckEvidence,
    LocalCleanupIntent,
    LocalCleanupPort,
    LocalCleanupStepResult,
    ProgressScope,
    RunnerContext,
    SharedProofKind,
    WaitScope,
    WorkBudget,
)

DEFAULT_COW_GRACE_SECONDS: Final[float] = 60.0
DEFAULT_RETAIN_MANIFESTS: Final[int] = 2
DEFAULT_REPAIR_MAX_INTENTS: Final[int] = 8
LOCAL_BLOCKER_RETRY_SECONDS: Final[float] = 5.0
PEER_LOCAL_RETRY_SECONDS: Final[float] = 15.0
SHARED_RETRY_SECONDS: Final[float] = 5.0

_EXEMPT_MACHINE_STATUSES: Final[frozenset[str]] = frozenset({"retired", "superseded"})
_ALL_STATES: Final = project.ACTIVE_OBLIGATION_STATES | project.TERMINAL_OBLIGATION_STATES
_TERMINAL_STATES: Final = project.TERMINAL_OBLIGATION_STATES
_GC_STAGES: Final[tuple[str, ...]] = (
    "unreferenced_blobs",
    "orphan_task_artifacts",
    "compact_cells",
    "closed_tmp_generations",
    "cow_pages",
)
_STAMP_KEYS: Final[frozenset[str]] = frozenset({"dev", "ino", "ctime_ns"})
_PROOF_KEYS: Final[frozenset[str]] = frozenset(
    {"audit_id", "captured_at", "submissions_dir_stamp", "unreferenced_digests"}
)
_SPILL_KEYS: Final[tuple[str, ...]] = ("bucket_catalog_refs", "subset_catalog_refs", "deletion_floor_refs")
_NO_LEAF_SCOPES: Final[frozenset[str]] = frozenset({"ready:catalog", "dep:graph"})
_PASSTHROUGH_ERRORS = (
    _storage.IoBoundaryViolationError,
    _storage.ReadOnlyViolationError,
    _storage.LockOrderViolationError,
)
_PROOF_ERRORS = (_cov.ProjectionUnavailableError, kernel.FailClosedError, _storage.StorageError, OSError)
_CLEANUP_CAPABILITIES: Final = (
    kernel.PrincipalCapabilities.ADVANCE_OBLIGATION | kernel.PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP
)


def _require_type(name: str, val: object, typ: type[Any], *, optional: bool = False) -> None:
    if not (optional and val is None) and type(val) is not typ:
        raise kernel.ValidationError(f"invalid_{name}", f"{name} must be {typ.__name__}.")


@dataclass(frozen=True, slots=True)
class LifecycleStepResult:
    """Structured lifecycle step outcome consumable by ``ObligationRunner``."""

    obligation_id: kernel.OperationId
    progress_scope: ProgressScope
    wait_scope: WaitScope
    completed: bool
    next_state: project.ObligationState
    next_phase: str
    next_cursor: Mapping[str, Any]
    items_processed: int = 0
    retry_after_seconds: float | None = None
    local_cleanup_intent: LocalCleanupIntent | None = None
    retirement_proof: Mapping[str, Any] | None = None
    payload_updates: Mapping[str, Any] | None = None
    reason: kernel.ReasonRef | None = None
    idle_blocking: bool = True
    already_terminal: bool = False
    recorded_local_acks: tuple[LocalCleanupAckEvidence, ...] = ()

    def __post_init__(self) -> None:
        _require_type("obligation_id", self.obligation_id, kernel.OperationId)
        _require_type("progress_scope", self.progress_scope, ProgressScope)
        _require_type("wait_scope", self.wait_scope, WaitScope)
        _require_type("local_cleanup_intent", self.local_cleanup_intent, LocalCleanupIntent, optional=True)
        _require_type("reason", self.reason, kernel.ReasonRef, optional=True)
        if type(self.recorded_local_acks) is not tuple or any(
            type(ack) is not LocalCleanupAckEvidence for ack in self.recorded_local_acks
        ):
            raise kernel.ValidationError("invalid_recorded_local_acks", "recorded_local_acks must be ack tuple.")
        for flag_name in ("completed", "idle_blocking", "already_terminal"):
            kernel.require_strict_bool(getattr(self, flag_name), flag_name)
        if self.next_state not in _ALL_STATES:
            raise kernel.ValidationError("invalid_next_state", f"Invalid next_state: {self.next_state!r}.")
        kernel.require_identifier(self.next_phase, "next_phase")
        kernel.require_strict_int(self.items_processed, "items_processed", min_value=0)
        delay = self.retry_after_seconds
        if delay is not None and kernel.require_finite_float(delay, "retry_after_seconds") < 0.0:
            raise kernel.ValidationError("invalid_retry_after_seconds", "retry_after_seconds must be >= 0.")
        if self.wait_scope is WaitScope.LOCAL_BLOCKER and not self.idle_blocking:
            raise kernel.ValidationError("invalid_idle_blocking", "LOCAL_BLOCKER requires idle_blocking=True.")
        if self.next_state in project.ACTIVE_OBLIGATION_STATES and not self.idle_blocking:
            if (self.next_state, self.wait_scope) != ("WAITING", WaitScope.PEER_LOCAL):
                raise kernel.ValidationError("invalid_idle_blocking", "Non-blocking requires WAITING+PEER_LOCAL.")
        for mapping_name in ("next_cursor", "retirement_proof", "payload_updates"):
            val = getattr(self, mapping_name)
            if val is not None:
                object.__setattr__(self, mapping_name, _storage.freeze_json_value(val, field_name=mapping_name))

    def to_commit_request(
        self,
        *,
        expected_key: kernel.ObligationKey,
        tx_id: kernel.TxId,
        next_due_at: str,
        updated_at: Any = None,
    ) -> project.CommitObligationStepRequest:
        """Convert this step result into a Phase-3 ``CommitObligationStepRequest``."""
        return project.CommitObligationStepRequest(
            expected_key=expected_key,
            tx_id=tx_id,
            next_state=self.next_state,
            next_phase=self.next_phase,
            next_cursor=dict(self.next_cursor),
            next_due_at=next_due_at,
            idle_blocking=self.idle_blocking,
            wait_scope=None if self.wait_scope is WaitScope.NONE else self.wait_scope,
            payload_updates=None if self.payload_updates is None else dict(self.payload_updates),
            retirement_proof=None if self.retirement_proof is None else dict(self.retirement_proof),
            updated_at=updated_at,
        )


def _step_result(
    obligation: project.ObligationRecord,
    next_state: project.ObligationState,
    next_phase: str,
    next_cursor: Mapping[str, Any],
    *,
    progress_scope: ProgressScope = ProgressScope.NONE,
    wait_scope: WaitScope = WaitScope.NONE,
    items_processed: int = 0,
    retry_after_seconds: float | None = None,
    local_cleanup_intent: LocalCleanupIntent | None = None,
    retirement_proof: Mapping[str, Any] | None = None,
    payload_updates: Mapping[str, Any] | None = None,
    reason: kernel.ReasonRef | None = None,
    idle_blocking: bool = True,
    already_terminal: bool = False,
    recorded_local_acks: tuple[LocalCleanupAckEvidence, ...] = (),
) -> LifecycleStepResult:
    return LifecycleStepResult(
        obligation_id=obligation.obligation_id,
        progress_scope=progress_scope,
        wait_scope=wait_scope,
        completed=next_state in {"COMPLETED", "SUPERSEDED"},
        next_state=next_state,
        next_phase=next_phase,
        next_cursor=next_cursor,
        items_processed=items_processed,
        retry_after_seconds=retry_after_seconds,
        local_cleanup_intent=local_cleanup_intent,
        retirement_proof=retirement_proof,
        payload_updates=payload_updates,
        reason=reason,
        idle_blocking=idle_blocking,
        already_terminal=already_terminal,
        recorded_local_acks=recorded_local_acks,
    )


def _already_terminal_result(obligation: project.ObligationRecord) -> LifecycleStepResult:
    return _step_result(
        obligation,
        obligation.state,
        obligation.phase,
        obligation.cursor,
        idle_blocking=obligation.state == "INTERVENTION",
        already_terminal=True,
    )


def _assert_no_locks_held(ctx: RunnerContext) -> None:
    ctx.store.locks.assert_stack_empty()
    if ctx.locks is not None and ctx.locks is not ctx.store.locks.hierarchy:
        ctx.locks.assert_stack_empty()


def _validate_handler_args(
    ctx: RunnerContext,
    obligation: project.ObligationRecord,
    budget: WorkBudget,
    actor: kernel.VerifiedActor,
    expected_kind: str,
) -> None:
    _require_type("ctx", ctx, RunnerContext)
    _require_type("obligation", obligation, project.ObligationRecord)
    _require_type("budget", budget, WorkBudget)
    _require_type("actor", actor, kernel.VerifiedActor)
    if obligation.obligation_kind != expected_kind:
        raise kernel.ValidationError(
            "obligation_kind_mismatch",
            f"Expected {expected_kind!r}, got {obligation.obligation_kind!r}.",
        )
    _assert_no_locks_held(ctx)


def _admit_budget_op(budget: WorkBudget, fn: Callable[[kernel.BudgetReservation], Any]) -> tuple[bool, Any]:
    reservation = budget.reserve(max_operations=1)
    if reservation is None:
        return False, None
    try:
        out = fn(reservation)
    except BaseException:
        budget.release(reservation)
        raise
    budget.consume_item()
    budget.commit(reservation, actual_operations=1)
    return True, out


def _parse_expected_attempts(
    payload: Mapping[str, Any], task_id: kernel.TaskId
) -> dict[str, tuple[kernel.AttemptId, ...]]:
    raw = payload.get("expected_attempt_ids_by_machine", {})
    if not isinstance(raw, Mapping):
        raise kernel.ValidationError("invalid_expected_attempts", "expected_attempt_ids_by_machine must be a mapping.")
    out: dict[str, tuple[kernel.AttemptId, ...]] = {}
    for machine_key, vals in raw.items():
        if isinstance(vals, (str, bytes, bytearray)) or not isinstance(vals, Sequence):
            raise kernel.ValidationError(
                "invalid_expected_attempts", f"Attempts for {machine_key!r} must be a sequence."
            )
        ids = tuple(sorted({kernel.AttemptId.parse(str(item)) for item in vals}, key=lambda a: a.value))
        if any(attempt_id.task_id != task_id for attempt_id in ids):
            raise kernel.ValidationError("attempt_task_mismatch", f"Attempt does not belong to {task_id.value!r}.")
        out[kernel.MachineName(str(machine_key)).value] = ids
    return out


def _cleanup_shared_proof(
    ctx: RunnerContext,
    obligation: project.ObligationRecord,
    task_id: kernel.TaskId,
) -> tuple[SharedProofKind, str, kernel.Digest]:
    tombstone = ctx.reader.read_task_tombstone(task_id, ensure_durable=True)
    if tombstone is not None:
        digest = _storage.canonical_json_digest(tombstone.to_dict())
        return ("task_tombstone", f"tombstones/{task_id.value}.json", kernel.Digest(digest))
    task = ctx.reader.read_task(task_id, ensure_durable=True)
    if task is not None and task.phase in kernel.TERMINAL_TASK_PHASES:
        ref = f"tasks/{task_id.value}/v{task.rev.value}.json" if task.rev is not None else f"tasks/{task_id.value}"
        return ("task_terminal", ref, kernel.Digest(_storage.canonical_json_digest(task.to_payload())))
    plan_ref = obligation.payload.get("plan_blob_ref")
    plan_digest = obligation.payload.get("plan_digest")
    if type(plan_ref) is str and plan_ref and type(plan_digest) is str:
        return ("cleanup_operation", plan_ref, kernel.Digest(plan_digest))
    ref = f"obligations/items/{obligation.obligation_id.value}/v{obligation.rev.value}.json"
    return ("cleanup_operation", ref, kernel.Digest(_storage.canonical_json_digest(obligation.to_payload())))


def _record_local_ack(
    ctx: RunnerContext,
    ack: LocalCleanupAckEvidence,
    expected_attempts: Mapping[str, tuple[kernel.AttemptId, ...]],
    actor: kernel.VerifiedActor,
) -> bool:
    request = ack.to_cleanup_ack_request(expected_attempt_ids=expected_attempts.get(ack.machine_name.value, ()))
    outcome = ctx.store.record_cleanup_ack(request, actor=actor, fence=ctx.mutation_fence)
    if outcome.status == "rejected":
        msg = f"Ack rejected for {ack.machine_name.value}."
        raise kernel.FailClosedError(
            "cleanup_ack_rejected",
            msg,
            reason=outcome.reason or _cov.ProjectionReasonCode.INDEX_UNAVAILABLE.to_ref(),
        )
    return outcome.status == "recorded"


def _prove_zero_dependents(
    ctx: RunnerContext,
    task_id: kernel.TaskId,
    durable: _storage.DurableStore,
) -> tuple[bool, kernel.ReasonRef | None]:
    locks = ctx.store.locks
    specs = (
        project.LockSpec(locks.schema_key(), "shared", create=False),
        project.LockSpec(locks.dependency_graph_key(), "exclusive"),
    )
    try:
        with locks.acquire_specs(specs) as acquisitions:
            if any(not acq.acquired for acq in acquisitions):
                return False, _cov.ProjectionReasonCode.INDEX_UNAVAILABLE.to_ref()
            dep_index = _deps.DependencyIndex(
                ctx.layout,
                project_id=ctx.project_id,
                storage=durable,
                locks=ctx.store.locks,
                reader=ctx.reader,
                project_store=ctx.store,
            )
            dependents = dep_index.prove_dependents_for_cleanup(task_id)
    except _PASSTHROUGH_ERRORS:
        raise
    except _PROOF_ERRORS as exc:
        reason = getattr(exc, "reason", None)
        return (
            False,
            reason if type(reason) is kernel.ReasonRef else _cov.ProjectionReasonCode.INDEX_UNAVAILABLE.to_ref(),
        )
    finally:
        locks.assert_stack_empty()
    if dependents:
        return False, kernel.ReasonRef(_cov.PROJECTIONS_REASON_NAMESPACE, "task_has_live_dependents")
    return True, None


def handle_task_cleanup(
    ctx: RunnerContext,
    obligation: project.ObligationRecord,
    budget: WorkBudget,
    *,
    actor: kernel.VerifiedActor,
    local_cleanup_port: LocalCleanupPort | None = None,
    completed_local_acks: Sequence[LocalCleanupAckEvidence] = (),
) -> LifecycleStepResult:
    """Advance one ``task_cleanup`` step with zero Rank-70 hold and fail-closed dep proof."""
    _validate_handler_args(ctx, obligation, budget, actor, "task_cleanup")
    drain_ok = obligation.draining_eligible and actor.principal in {
        kernel.PrincipalKind.CLI_DRAIN,
        kernel.PrincipalKind.WORKER,
    }
    if kernel.PrincipalCapabilities.ADVANCE_OBLIGATION not in actor.capabilities:
        if not (drain_ok and (actor.capabilities.value & _CLEANUP_CAPABILITIES.value)):
            actor.require(kernel.PrincipalCapabilities.ADVANCE_OBLIGATION, operation="handle_task_cleanup")
    if isinstance(completed_local_acks, (str, bytes, bytearray)) or not isinstance(completed_local_acks, Sequence):
        raise kernel.ValidationError("invalid_completed_local_acks", "completed_local_acks must be a sequence.")
    if obligation.state in _TERMINAL_STATES:
        return _already_terminal_result(obligation)

    task_id = kernel.TaskId(obligation.target_id)
    if obligation.payload.get("task_id") not in (None, task_id.value):
        raise kernel.ConflictError("cleanup_task_mismatch", "target_id disagrees with payload.task_id.")
    raw_rev = obligation.payload.get("cleanup_revision", obligation.payload.get("final_task_rev"))
    cleanup_rev = kernel.Revision(kernel.require_strict_int(raw_rev, "cleanup_revision", min_value=1))
    expected_attempts = _parse_expected_attempts(obligation.payload, task_id)
    items_processed = 0
    recorded_acks: list[LocalCleanupAckEvidence] = []

    def _result(
        target_obl: project.ObligationRecord,
        next_state: project.ObligationState,
        next_phase: str,
        next_cursor: Mapping[str, Any],
        *,
        progress_scope: ProgressScope = ProgressScope.NONE,
        wait_scope: WaitScope = WaitScope.NONE,
        items: int = 0,
        retry_after: float | None = None,
        local_cleanup_intent: LocalCleanupIntent | None = None,
        retirement_proof: Mapping[str, Any] | None = None,
        payload_updates: Mapping[str, Any] | None = None,
        reason: kernel.ReasonRef | None = None,
        idle_blocking: bool = True,
        already_terminal: bool = False,
    ) -> LifecycleStepResult:
        return _step_result(
            target_obl,
            next_state,
            next_phase,
            next_cursor,
            progress_scope=progress_scope,
            wait_scope=wait_scope,
            items_processed=items,
            retry_after_seconds=retry_after,
            local_cleanup_intent=local_cleanup_intent,
            retirement_proof=retirement_proof,
            payload_updates=payload_updates,
            reason=reason,
            idle_blocking=idle_blocking,
            already_terminal=already_terminal,
            recorded_local_acks=tuple(recorded_acks),
        )

    for ack in completed_local_acks:
        _require_type("cleanup_ack", ack, LocalCleanupAckEvidence)
        if ack.obligation_id != obligation.obligation_id:
            continue
        if ack.task_id != task_id or ack.cleanup_revision != cleanup_rev:
            raise kernel.ConflictError("cleanup_ack_mismatch", "Ack task_id/cleanup_revision mismatch.")
        items_processed += 1
        if _record_local_ack(ctx, ack, expected_attempts, actor):
            recorded_acks.append(ack)

    current = (
        ctx.reader.read_obligation_item(obligation.obligation_id, ensure_durable=True)
        if items_processed
        else obligation
    )
    if current is None or current.state in _TERMINAL_STATES:
        return _already_terminal_result(current or obligation)

    required_machines = tuple(kernel.MachineName(str(m)) for m in current.payload.get("required_machines", ()))
    exempt_machines = {str(m): dict(v) for m, v in current.payload.get("exempted_machines", {}).items()}
    acks_by_machine = {str(m): dict(v) for m, v in current.payload.get("acknowledgements", {}).items()}
    newly_waived = 0
    for machine in required_machines:
        if (
            machine != ctx.local_machine_name
            and machine.value not in acks_by_machine
            and machine.value not in exempt_machines
        ):
            reg = ctx.reader.read_machine_registration(machine, ensure_durable=True)
            if reg is not None and reg.status in _EXEMPT_MACHINE_STATUSES:
                waived_reason = "machine_retired" if reg.status == "retired" else "machine_superseded"
                acks_by_machine[machine.value] = build_waiver_acknowledgement(
                    acknowledged_at=kernel.format_utc_seconds(ctx.now_utc()),
                    waived_reason=waived_reason,
                    waived_by_machine=ctx.local_machine_name,
                    retired_at=reg.retired_at,
                    superseded_at=reg.updated_at,
                    registration_generation=reg.registration_generation.value,
                    superseded_by_generation=(
                        None if reg.superseded_by_generation is None else reg.superseded_by_generation.value
                    ),
                )
                newly_waived += 1

    cursor = current.cursor
    if newly_waived:
        unacked_after = [
            m for m in required_machines if m.value not in acks_by_machine and m.value not in exempt_machines
        ]
        updates = {"acknowledgements": acks_by_machine}
        if not unacked_after:
            return _result(
                current,
                "PENDING",
                "ready_to_finalize",
                cursor,
                progress_scope=ProgressScope.SHARED,
                wait_scope=WaitScope.NONE,
                items=items_processed + newly_waived,
                payload_updates=updates,
            )
        if ctx.local_machine_name in unacked_after:
            return _result(
                current,
                "PENDING",
                "awaiting_acks",
                cursor,
                progress_scope=ProgressScope.SHARED,
                wait_scope=WaitScope.NONE,
                items=items_processed + newly_waived,
                payload_updates=updates,
                idle_blocking=True,
            )
        return _result(
            current,
            "WAITING",
            "awaiting_acks",
            cursor,
            progress_scope=ProgressScope.SHARED,
            wait_scope=WaitScope.PEER_LOCAL,
            items=items_processed + newly_waived,
            retry_after=PEER_LOCAL_RETRY_SECONDS,
            payload_updates=updates,
            idle_blocking=False,
        )

    unacked = [m for m in required_machines if m.value not in acks_by_machine and m.value not in exempt_machines]
    if ctx.local_machine_name in unacked:
        expected_local_attempts = expected_attempts.get(ctx.local_machine_name.value, ())
        if local_cleanup_port is None:
            proof_kind, proof_ref, proof_digest = _cleanup_shared_proof(ctx, current, task_id)
            intent = LocalCleanupIntent(
                obligation_id=current.obligation_id,
                task_id=task_id,
                cleanup_revision=cleanup_rev,
                required_local_machine=ctx.local_machine_name,
                expected_attempt_ids=expected_local_attempts,
                shared_proof_kind=proof_kind,
                shared_proof_ref=proof_ref,
                shared_proof_digest=proof_digest,
            )
            progress = ProgressScope.SHARED if recorded_acks else ProgressScope.NONE
            return _result(
                current,
                "WAITING",
                "awaiting_acks",
                cursor,
                progress_scope=progress,
                wait_scope=WaitScope.LOCAL_BLOCKER,
                items=items_processed,
                retry_after=LOCAL_BLOCKER_RETRY_SECONDS,
                local_cleanup_intent=intent,
                reason=_cov.ProjectionReasonCode.LOCAL_CLEANUP_PORT_UNAVAILABLE.to_ref(),
            )

        _assert_no_locks_held(ctx)

        def _advance_local(reservation: kernel.BudgetReservation) -> LocalCleanupStepResult:
            return local_cleanup_port.advance_local_cleanup(
                current.obligation_id,
                task_id,
                machine_name=ctx.local_machine_name,
                expected_attempt_ids=expected_local_attempts,
                max_local_ops=reservation.operations,
            )

        admitted, local_step = _admit_budget_op(budget, _advance_local)
        if not admitted:
            return _result(
                current,
                "PENDING",
                current.phase,
                cursor,
                progress_scope=ProgressScope.NONE,
                wait_scope=WaitScope.BUDGET_EXHAUSTED,
                items=items_processed,
                retry_after=LOCAL_BLOCKER_RETRY_SECONDS,
            )
        _require_type("local_cleanup_step", local_step, LocalCleanupStepResult)
        items_processed += 1
        if local_step.status != "ready_to_ack":
            if local_step.status == "in_progress":
                next_state: project.ObligationState = "PENDING"
                wait_scope = WaitScope.BUDGET_EXHAUSTED
                progress_scope = ProgressScope.LOCAL
            else:
                next_state = "INTERVENTION" if local_step.status == "intervention" else "WAITING"
                wait_scope = WaitScope.LOCAL_BLOCKER
                progress_scope = ProgressScope.NONE
            return _result(
                current,
                next_state,
                "awaiting_acks",
                cursor,
                progress_scope=progress_scope,
                wait_scope=wait_scope,
                items=items_processed,
                retry_after=LOCAL_BLOCKER_RETRY_SECONDS,
                reason=local_step.reason,
            )

        ack_evidence = local_step.ack_evidence
        assert ack_evidence is not None
        got_identity = (
            ack_evidence.obligation_id,
            ack_evidence.task_id,
            ack_evidence.cleanup_revision,
            ack_evidence.machine_name,
        )
        if got_identity != (current.obligation_id, task_id, cleanup_rev, ctx.local_machine_name):
            raise kernel.ConflictError("cleanup_ack_mismatch", "LocalCleanupPort returned mismatched ack evidence.")
        if _record_local_ack(ctx, ack_evidence, expected_attempts, actor):
            recorded_acks.append(ack_evidence)
        refreshed = ctx.reader.read_obligation_item(current.obligation_id, ensure_durable=True)
        if refreshed is None or refreshed.state in _TERMINAL_STATES:
            return _already_terminal_result(refreshed or obligation)
        current = refreshed
        cursor = current.cursor
        acks_by_machine = {str(m): dict(v) for m, v in current.payload.get("acknowledgements", {}).items()}
        unacked = [m for m in required_machines if m.value not in acks_by_machine and m.value not in exempt_machines]

    progress_so_far = ProgressScope.SHARED if recorded_acks else ProgressScope.NONE
    if unacked:
        return _result(
            current,
            "WAITING",
            "awaiting_acks",
            cursor,
            progress_scope=progress_so_far,
            wait_scope=WaitScope.PEER_LOCAL,
            items=items_processed,
            retry_after=PEER_LOCAL_RETRY_SECONDS,
            idle_blocking=False,
        )

    if not (cursor.get("fences_pushed") and ctx.reader.read_task_tombstone(task_id, ensure_durable=True)):
        zero_deps_ok, why = _prove_zero_dependents(ctx, task_id, _storage.DurableStore())
        if not zero_deps_ok:
            return _result(
                current,
                "WAITING",
                "ready_to_finalize",
                cursor,
                progress_scope=progress_so_far,
                wait_scope=WaitScope.SHARED,
                items=items_processed,
                retry_after=SHARED_RETRY_SECONDS,
                reason=why,
            )

    _assert_no_locks_held(ctx)
    finalize_req = project.FinalizeTaskCleanupStepRequest(current.obligation_id, task_id, cleaned_at=ctx.now_utc())
    finalize_res = ctx.store.finalize_task_cleanup_step(
        finalize_req, budget=budget, actor=actor, fence=ctx.mutation_fence
    )
    next_cursor = cursor if finalize_res.next_cursor is None else finalize_res.next_cursor
    next_phase = current.phase if finalize_res.next_phase is None else finalize_res.next_phase
    updates = finalize_res.payload_updates
    reason = finalize_res.reason

    if finalize_res.status == "completed":
        return _result(
            current,
            "COMPLETED",
            next_phase,
            next_cursor,
            progress_scope=ProgressScope.OBLIGATION_COMPLETE,
            wait_scope=WaitScope.NONE,
            items=items_processed + 1,
            retirement_proof=finalize_res.retirement_proof,
            payload_updates=updates,
            idle_blocking=False,
        )
    if finalize_res.status == "progressed":
        return _result(
            current,
            "PENDING",
            next_phase,
            next_cursor,
            progress_scope=ProgressScope.SHARED,
            wait_scope=finalize_res.wait_scope or WaitScope.BUDGET_EXHAUSTED,
            items=items_processed + 1,
            retry_after=SHARED_RETRY_SECONDS,
            payload_updates=updates,
            reason=reason,
        )
    if finalize_res.status == "waiting":
        wait_scope = finalize_res.wait_scope or WaitScope.SHARED
        wait_progress = ProgressScope.SHARED if items_processed else ProgressScope.NONE
        retry_seconds = PEER_LOCAL_RETRY_SECONDS if wait_scope is WaitScope.PEER_LOCAL else SHARED_RETRY_SECONDS
        return _result(
            current,
            "WAITING",
            next_phase,
            next_cursor,
            progress_scope=wait_progress,
            wait_scope=wait_scope,
            items=items_processed,
            retry_after=retry_seconds,
            payload_updates=updates,
            reason=reason,
            idle_blocking=finalize_res.idle_blocking,
        )
    if finalize_res.status in {"noop_stale", "superseded"}:
        return _result(
            current,
            "SUPERSEDED",
            next_phase,
            next_cursor,
            items=items_processed,
            reason=reason,
            idle_blocking=False,
            already_terminal=finalize_res.status == "noop_stale",
        )
    return _result(
        current,
        "INTERVENTION",
        next_phase,
        next_cursor,
        progress_scope=ProgressScope.NONE,
        wait_scope=WaitScope.SHARED,
        items=items_processed,
        reason=reason,
    )


class _SealedOnlyApplier:
    def __init__(self) -> None:
        self.floors_need_clear = False

    def apply_to_leaf(
        self,
        manifest: Mapping[str, Any] | None,
        deltas: Sequence[_cov.MonotonicDelta],
        *,
        clear_all_floors: bool,
    ) -> _cov.LeafApplyResult:
        if deltas:
            raise kernel.InvariantViolationError("unexpected_repair_deltas", "Sealed-only applier forbids deltas.")
        if clear_all_floors and manifest is not None:
            raw_view_counts = manifest.get("view_counts")
            v5_count = (
                int(raw_view_counts.get("5", 0))
                if isinstance(raw_view_counts, Mapping) and isinstance(raw_view_counts.get("5", 0), int)
                else 0
            )
            has_floors = bool(manifest.get("deletion_floors")) or v5_count > 0
            if has_floors:
                self.floors_need_clear = True
        return _cov.LeafApplyResult(None, None, False)


def _compact_ready(
    ctx: RunnerContext,
    scope_key: kernel.ScopeKey,
    ready_index: _ready.ReadyIndex,
    budget: WorkBudget,
    actor: kernel.VerifiedActor,
) -> tuple[int, bool]:
    manifest = ready_index.read_owner_manifest(scope_key)
    if manifest is None:
        return 0, False
    compacted_count = 0
    for bucket_name, meta in sorted(manifest.buckets.items()):
        dead_entries: list[_ready.BucketEntry] = []
        for entry in ready_index.iter_bucket_entries(scope_key, bucket_name, manifest=manifest):

            def _read_entry_task(
                _res: kernel.BudgetReservation,
                target_entry: _ready.BucketEntry = entry,
            ) -> project.TaskAggregate | None:
                return ctx.reader.read_task(target_entry.task_id, ensure_durable=True)

            admitted, task = _admit_budget_op(budget, _read_entry_task)
            if not admitted:
                return compacted_count, True
            is_stale = (
                task is None
                or task.phase != "queued"
                or task.scheduling.paused
                or task.control.cancellation_requested_at is not None
                or task.control.terminate_running
                or task.rev is None
                or (task.rev.value, task.scheduling.ready_generation) != (entry.source_task_rev, entry.ready_generation)
                or project.ready_owner_scope_key(task.placement, group_name=task.group_name) != scope_key
            )
            if is_stale:
                dead_entries.append(entry)
            elif dead_entries:
                break
        if len(dead_entries) >= _ready.READY_STALE_PREFIX_COMPACT_THRESHOLD:

            def _compact_bucket(
                _res: kernel.BudgetReservation,
                bname: str = bucket_name,
                dead: list[_ready.BucketEntry] = dead_entries,
                bucket_meta: _ready.BucketMeta = meta,
            ) -> bool:
                return ready_index.compact_stale_prefix(
                    scope_key,
                    bname,
                    dead_entries=dead,
                    expected_bucket_rev=bucket_meta.revision,
                    actor=actor,
                )

            admitted, did_compact = _admit_budget_op(budget, _compact_bucket)
            if not admitted:
                return compacted_count, True
            compacted_count += int(bool(did_compact))
    return compacted_count, False


def handle_projection_repair(
    ctx: RunnerContext,
    obligation: project.ObligationRecord,
    budget: WorkBudget,
    *,
    actor: kernel.VerifiedActor,
) -> LifecycleStepResult:
    """Repair stalled pending intents, compact stale ready prefixes, and rebuild boundedly."""
    _validate_handler_args(ctx, obligation, budget, actor, "projection_repair")
    actor.require(kernel.PrincipalCapabilities.ADVANCE_OBLIGATION, operation="handle_projection_repair")
    if obligation.state in _TERMINAL_STATES:
        return _already_terminal_result(obligation)

    scope_key = kernel.ScopeKey(obligation.payload["scope_key"])
    expected_incarnation = kernel.Incarnation(obligation.payload["scope_incarnation"])
    raw_after_tx = obligation.cursor.get("after_tx_id")
    after_tx = kernel.TxId(str(raw_after_tx)) if type(raw_after_tx) is str and raw_after_tx else None
    is_leaf = scope_key.value not in _NO_LEAF_SCOPES and not scope_key.value.startswith("ready:gather.")
    durable = _storage.DurableStore()
    domain = project.scope_domain(scope_key)
    publisher = _cov.MonotonicProjectionPublisher(
        ctx.store,
        project_id=ctx.project_id,
        storage=durable,
        locks=ctx.store.locks,
    )
    fence = ctx.reader.read_scope_fence(scope_key, ensure_durable=True)
    if fence is not None and fence.scope_incarnation != expected_incarnation:
        return _step_result(
            obligation,
            "SUPERSEDED",
            "superseded",
            {"stage": "superseded", "after_tx_id": None},
            idle_blocking=False,
        )

    items_processed = 0
    has_unresolved = False
    needs_rebuild = (
        obligation.cursor.get("stage") == "rebuilding"
        or fence is None
        or (is_leaf and fence.covered_rev < fence.rev.value)
    )
    applier = _SealedOnlyApplier() if is_leaf else None

    def _yield_budget(stage: str) -> LifecycleStepResult:
        next_cur = {"stage": stage, "after_tx_id": None if after_tx is None else after_tx.value}
        return _step_result(
            obligation,
            "PENDING",
            stage,
            next_cur,
            progress_scope=ProgressScope.SHARED if items_processed else ProgressScope.NONE,
            wait_scope=WaitScope.BUDGET_EXHAUSTED,
            items_processed=items_processed,
            retry_after_seconds=SHARED_RETRY_SECONDS,
        )

    if fence is not None and not fence.pending_empty:
        seen_tx_ids: set[str] = set()
        pending_count = len(publisher.read_all_pending_intents(fence, ensure_durable=True))
        for _ in range(min(DEFAULT_REPAIR_MAX_INTENTS, pending_count)):

            def _reconcile_one(_res: kernel.BudgetReservation) -> Sequence[Any]:
                return publisher.reconcile_stalled_pending(
                    scope_key,
                    actor=actor,
                    max_intents=1,
                    after_tx_id=after_tx,
                    project_reader=ctx.reader,
                    applier=applier,
                )

            admitted, batch = _admit_budget_op(budget, _reconcile_one)
            if not admitted:
                return _yield_budget("reconciling")
            if not batch:
                break
            entry = batch[0]
            after_tx = entry.tx_id
            items_processed += 1
            needs_rebuild = needs_rebuild or entry.action == "skipped_unmaterializable"
            has_unresolved = has_unresolved or entry.action in {"skipped_unknown", "skipped_pending"}
            if entry.tx_id.value in seen_tx_ids:
                break
            seen_tx_ids.add(entry.tx_id.value)

    needs_rebuild = needs_rebuild or bool(applier is not None and applier.floors_need_clear)
    cursor_after_tx = None if after_tx is None else after_tx.value

    if is_leaf and domain == "ready" and not needs_rebuild:
        ready_index = _ready.ReadyIndex(
            ctx.layout,
            project_id=ctx.project_id,
            storage=durable,
            locks=ctx.store.locks,
            reader=ctx.reader,
            project_store=ctx.store,
        )
        compacted, exhausted = _compact_ready(ctx, scope_key, ready_index, budget, actor)
        items_processed += compacted
        if exhausted:
            return _yield_budget("compacting")

    if is_leaf and needs_rebuild:

        def _rebuild_leaf(_res: kernel.BudgetReservation) -> None:
            if domain == "observation":
                _obs.ObservationIndex(
                    ctx.layout,
                    project_id=ctx.project_id,
                    storage=durable,
                    locks=ctx.store.locks,
                    reader=ctx.reader,
                    project_store=ctx.store,
                ).rebuild_shard(
                    scope_key.value.removeprefix("obs:"),
                    actor=actor,
                    updated_at=ctx.now_utc(),
                )
            elif domain == "dependency":
                _deps.DependencyIndex(
                    ctx.layout,
                    project_id=ctx.project_id,
                    storage=durable,
                    locks=ctx.store.locks,
                    reader=ctx.reader,
                    project_store=ctx.store,
                ).rebuild_shard(
                    scope_key.value.removeprefix("dep:"),
                    actor=actor,
                    updated_at=ctx.now_utc(),
                )
            else:
                _ready.ReadyIndex(
                    ctx.layout,
                    project_id=ctx.project_id,
                    storage=durable,
                    locks=ctx.store.locks,
                    reader=ctx.reader,
                    project_store=ctx.store,
                ).rebuild_owner(scope_key, actor=actor, updated_at=ctx.now_utc())

        admitted, _ = _admit_budget_op(budget, _rebuild_leaf)
        if not admitted:
            return _yield_budget("rebuilding")
        items_processed += 1

    final_fence = ctx.reader.read_scope_fence(scope_key, ensure_durable=True)
    is_clean = (
        final_fence is not None and final_fence.pending_empty and final_fence.covered_rev == final_fence.rev.value
    )
    cursor_out = {"stage": "done" if is_clean else "reconciling", "after_tx_id": cursor_after_tx}
    if is_clean and not (applier is not None and applier.floors_need_clear and not needs_rebuild):
        proof = {"scope_key": scope_key.value, "covered_rev": final_fence.covered_rev}
        return _step_result(
            obligation,
            "COMPLETED",
            "repaired",
            cursor_out,
            progress_scope=ProgressScope.OBLIGATION_COMPLETE,
            wait_scope=WaitScope.NONE,
            items_processed=items_processed,
            retirement_proof=proof,
            idle_blocking=False,
        )

    reason_code = (
        _cov.ProjectionReasonCode.PENDING_WRITES if has_unresolved else _cov.ProjectionReasonCode.INDEX_NOT_READY
    )
    return _step_result(
        obligation,
        "WAITING",
        "reconciling",
        cursor_out,
        progress_scope=ProgressScope.SHARED if items_processed else ProgressScope.NONE,
        wait_scope=WaitScope.SHARED,
        items_processed=items_processed,
        retry_after_seconds=SHARED_RETRY_SECONDS,
        reason=reason_code.to_ref(),
    )


def _parse_dir_stamp(raw: object, name: str) -> _storage.DirectoryStamp:
    try:
        payload = _storage.require_mapping_exact_keys(raw, _STAMP_KEYS, record_type=name)
    except _storage.StrictJsonError as exc:
        raise kernel.ValidationError(f"invalid_{name}", str(exc)) from exc
    return _storage.DirectoryStamp(
        dev=kernel.require_strict_int(payload["dev"], f"{name}.dev", min_value=0),
        ino=kernel.require_strict_int(payload["ino"], f"{name}.ino", min_value=0),
        ctime_ns=kernel.require_strict_int(payload["ctime_ns"], f"{name}.ctime_ns", min_value=0),
    )


def _collect_live_cow_paths(
    cow: _cov.CowPageStore,
    domain: str,
    manifest_rel: str,
    expected_digest: kernel.Digest | None,
) -> set[str]:
    manifest = cow.read_manifest(manifest_rel, expected_digest=expected_digest)
    dirs = (
        {str(d["dir_path"]) for d in manifest.get("page_dir_refs", ())}
        if manifest.get("page_index_mode") == "two_level"
        else set()
    )
    live = {manifest_rel} | dirs
    if domain == "ready":
        for spill_key in _SPILL_KEYS:
            live.update(_cov.CowPageRef.from_dict(r).page_path for r in manifest.get(spill_key, ()))
    for ref in cow.iter_manifest_page_refs(manifest, verify_dir_digests=True):
        live.add(ref.page_path)
        if domain == "dependency":
            for item in cow.read_page(ref.page_path, expected_digest=ref.content_digest).entries:
                overflow_rel = item.get("overflow_page_rel")
                overflow_dig = item.get("overflow_page_digest")
                while overflow_rel is not None:
                    live.add(str(overflow_rel))
                    body = cow.read_page(str(overflow_rel), expected_digest=kernel.Digest(str(overflow_dig))).entries[0]
                    overflow_rel = body.get("next_overflow_rel")
                    overflow_dig = body.get("next_overflow_digest")
    return live


def _sweep_cow_pages(
    ctx: RunnerContext,
    scope_key: kernel.ScopeKey,
    durable: _storage.DurableStore,
    budget: WorkBudget,
    grace_seconds: float,
    retain_manifests: int,
) -> tuple[int, bool]:
    locks = ctx.store.locks
    domain = project.scope_domain(scope_key)
    base_dir = _cov.default_leaf_base_dir(ctx.layout, scope_key)
    now_seconds = ctx.now_utc().timestamp()
    deleted_total = 0
    leaf_lock_key = _cov.projection_leaf_lock_key(ctx.layout, scope_key)

    with ExitStack() as stack:
        lock_cms = (
            locks.shared(locks.schema_key(), create=False),
            locks.shared(locks.scope_key(scope_key), create=False),
            locks.hierarchy.exclusive(leaf_lock_key, create=True),
        )
        for cm in lock_cms:
            if not stack.enter_context(cm).acquired:
                return 0, False
        fence = ctx.reader.read_scope_fence(scope_key, ensure_durable=True)
        if fence is None or fence.view_root is None:
            return 0, False
        cow = _cov.CowPageStore(
            base_dir,
            project_id=ctx.project_id,
            domain=domain,
            scope_key=scope_key,
            storage=durable,
        )
        try:
            live_paths = _collect_live_cow_paths(cow, domain, fence.view_root, fence.view_root_digest)
            with _storage.open_directory_nofollow(base_dir / "manifests") as m_fd, os.scandir(m_fd) as entries:
                manifest_names = sorted(
                    (e.name for e in entries if stat.S_ISREG(os.lstat(e.name, dir_fd=m_fd).st_mode)),
                    reverse=True,
                )
            retained_rels = [
                f"manifests/{name}"
                for name in manifest_names
                if f"manifests/{name}" != fence.view_root
                and cow.read_manifest(f"manifests/{name}").get("incarnation") == fence.scope_incarnation.value
            ]
            for keep_rel in retained_rels[: max(0, retain_manifests - 1)]:
                live_paths.update(_collect_live_cow_paths(cow, domain, keep_rel, None))
        except _PASSTHROUGH_ERRORS:
            raise
        except _PROOF_ERRORS:
            return 0, False

        for subdir_name in ("pages", "dirs", "manifests"):
            subdir = base_dir / subdir_name
            changed = False
            try:
                with _storage.open_directory_nofollow(subdir) as fd:
                    try:
                        for entry_name in sorted(e.name for e in os.scandir(fd)):
                            if f"{subdir_name}/{entry_name}" in live_paths:
                                continue
                            try:
                                st_info = os.lstat(entry_name, dir_fd=fd)
                            except FileNotFoundError:
                                continue
                            if (
                                stat.S_ISLNK(st_info.st_mode)
                                or not stat.S_ISREG(st_info.st_mode)
                                or now_seconds - st_info.st_mtime < grace_seconds
                            ):
                                continue

                            def _unlink_file(
                                _res: kernel.BudgetReservation,
                                target_path: Any = subdir / entry_name,
                                target_stat: os.stat_result = st_info,
                            ) -> bool:
                                return durable.unlink_if_same_inode(
                                    target_path,
                                    target_stat.st_dev,
                                    target_stat.st_ino,
                                    sync_parent=False,
                                )

                            admitted, unlinked = _admit_budget_op(budget, _unlink_file)
                            if not admitted:
                                return deleted_total, True
                            changed = changed or bool(unlinked)
                            deleted_total += int(bool(unlinked))
                            if not budget.can_admit(max_operations=1):
                                return deleted_total, True
                    finally:
                        if changed:
                            os.fsync(fd)
            except FileNotFoundError:
                continue
    return deleted_total, False


def handle_closed_gc(
    ctx: RunnerContext,
    obligation: project.ObligationRecord,
    budget: WorkBudget,
    *,
    actor: kernel.VerifiedActor,
) -> LifecycleStepResult:
    """Run bounded closed GC across 4 ``ProjectStore`` primitives and retired CoW pages."""
    _validate_handler_args(ctx, obligation, budget, actor, "closed_gc")
    actor.require(kernel.PrincipalCapabilities.ADVANCE_OBLIGATION, operation="handle_closed_gc")
    if obligation.state in _TERMINAL_STATES:
        return _already_terminal_result(obligation)

    payload = obligation.payload
    items_processed = 0
    durable = _storage.DurableStore()
    raw_stage = obligation.cursor.get("stage", _GC_STAGES[0])
    start_idx = _GC_STAGES.index(raw_stage) if raw_stage in _GC_STAGES else 0
    stage_indices = {
        stage: kernel.require_strict_int(obligation.cursor.get(f"{stage}_idx", 0), f"{stage}_idx", min_value=0)
        for stage in _GC_STAGES
    }
    grace_seconds = kernel.require_finite_float(
        payload.get("grace_seconds", DEFAULT_COW_GRACE_SECONDS), "grace_seconds"
    )
    if grace_seconds < 0.0:
        raise kernel.ValidationError("invalid_grace_seconds", "grace_seconds must be >= 0.")
    retain_manifests = kernel.require_strict_int(
        payload.get("retain_manifests", DEFAULT_RETAIN_MANIFESTS), "retain_manifests", min_value=1
    )

    blobs = tuple(payload.get("unreferenced_blobs", ()))
    audit_proof: project.ClosedAuditProof | None = None
    if blobs:
        if "audit_proof" not in payload:
            raise kernel.ValidationError("missing_audit_proof", "unreferenced_blobs requires audit_proof.")
        try:
            raw_proof = _storage.require_mapping_exact_keys(
                payload["audit_proof"], _PROOF_KEYS, record_type="audit_proof"
            )
        except _storage.StrictJsonError as exc:
            raise kernel.ValidationError("invalid_audit_proof", str(exc)) from exc
        raw_digests = raw_proof["unreferenced_digests"]
        if isinstance(raw_digests, (str, bytes, bytearray)) or not isinstance(raw_digests, Sequence):
            raise kernel.ValidationError("invalid_audit_proof", "unreferenced_digests must be a sequence.")
        dir_stamp = _parse_dir_stamp(raw_proof["submissions_dir_stamp"], "audit_proof.submissions_dir_stamp")
        audit_proof = project.ClosedAuditProof(
            raw_proof["audit_id"],
            raw_proof["captured_at"],
            dir_stamp,
            frozenset(kernel.Digest(d) for d in raw_digests),
        )

    raw_cow_scopes = payload.get("cow_gc_scopes")
    if raw_cow_scopes is not None:
        cow_scopes = tuple(kernel.ScopeKey(str(s)) for s in raw_cow_scopes)
    elif any(payload.get(stage_key) for stage_key in _GC_STAGES[:-1]):
        cow_scopes = ()
    else:
        discovered: list[kernel.ScopeKey] = []
        roots = (
            (ctx.layout.observation_shards_dir, "obs:"),
            (ctx.layout.dependency_shards_dir, "dep:"),
            (ctx.layout.ready_indexes_dir / "owners", "ready:"),
        )
        for root, prefix in roots:
            try:
                with _storage.open_directory_nofollow(root) as fd, os.scandir(fd) as entries:
                    discovered.extend(
                        kernel.ScopeKey(f"{prefix}{entry.name}")
                        for entry in sorted(entries, key=lambda item: item.name)
                        if stat.S_ISDIR(os.lstat(entry.name, dir_fd=fd).st_mode)
                    )
            except FileNotFoundError:
                continue
        cow_scopes = tuple(sorted(set(discovered)))

    def _run_gc_item(stage: str, spec: Any) -> tuple[bool, int]:
        if stage == "unreferenced_blobs":
            assert audit_proof is not None
            if not isinstance(spec, Mapping):
                raise kernel.ValidationError("invalid_blob_gc_spec", "unreferenced_blobs entries must be mappings.")
            expected_stat = tuple(
                kernel.require_strict_int(val, "expected_stat", min_value=0) for val in spec["expected_stat"]
            )
            if len(expected_stat) != 3:
                raise kernel.ValidationError("invalid_expected_stat", "expected_stat must have 3 ints.")
            expected_stamp = (
                _parse_dir_stamp(spec["expected_submissions_dir_stamp"], "expected_submissions_dir_stamp")
                if "expected_submissions_dir_stamp" in spec
                else audit_proof.submissions_dir_stamp
            )

            def _gc_blob(_res: kernel.BudgetReservation) -> bool:
                return ctx.store.gc_unreferenced_blob(
                    spec["blob_ref"],
                    audit_proof=audit_proof,
                    expected_stat=expected_stat,  # type: ignore[arg-type]
                    expected_submissions_dir_stamp=expected_stamp,
                    actor=actor,
                    fence=ctx.mutation_fence,
                )

            admitted, deleted = _admit_budget_op(budget, _gc_blob)
            return admitted, int(bool(deleted))

        if stage == "orphan_task_artifacts":

            def _gc_artifact(_res: kernel.BudgetReservation) -> bool:
                return ctx.store.gc_orphan_task_artifact(
                    kernel.TaskId(spec["task_id"]),
                    spec["artifact_ref"],
                    actor=actor,
                    fence=ctx.mutation_fence,
                )

            admitted, deleted = _admit_budget_op(budget, _gc_artifact)
            return admitted, int(bool(deleted))

        if not budget.can_admit(max_operations=1):
            return False, 0

        if stage == "compact_cells":
            compacted = ctx.store.compact_authority_cell(
                spec["cell_kind"],
                spec["entity_id"],
                budget=budget,
                actor=actor,
                fence=ctx.mutation_fence,
            )
            return budget.can_admit(max_operations=1), compacted

        if stage == "closed_tmp_generations":
            removed = ctx.store.gc_closed_tmp_generation(
                spec["runtime_id"],
                spec["build_gen"],
                budget=budget,
                actor=actor,
                fence=ctx.mutation_fence,
            )
            return budget.can_admit(max_operations=1), removed

        swept, exhausted = _sweep_cow_pages(ctx, spec, durable, budget, grace_seconds, retain_manifests)
        return not exhausted, swept

    stage_items: dict[str, tuple[Any, ...]] = {
        **{stage: tuple(payload.get(stage, ())) for stage in _GC_STAGES[:-1]},
        "cow_pages": cow_scopes,
    }
    for stage in _GC_STAGES[start_idx:]:
        while stage_indices[stage] < len(stage_items[stage]):
            ok, processed = _run_gc_item(stage, stage_items[stage][stage_indices[stage]])
            items_processed += processed
            if not ok:
                yield_cursor = {"stage": stage, **{f"{s}_idx": stage_indices[s] for s in _GC_STAGES}}
                return _step_result(
                    obligation,
                    "PENDING",
                    stage,
                    yield_cursor,
                    progress_scope=ProgressScope.SHARED if items_processed else ProgressScope.NONE,
                    wait_scope=WaitScope.BUDGET_EXHAUSTED,
                    items_processed=items_processed,
                    retry_after_seconds=SHARED_RETRY_SECONDS,
                )
            stage_indices[stage] += 1

    done_cursor = {"stage": "done", **{f"{s}_idx": stage_indices[s] for s in _GC_STAGES}}
    return _step_result(
        obligation,
        "COMPLETED",
        "cleaned",
        done_cursor,
        progress_scope=ProgressScope.OBLIGATION_COMPLETE,
        wait_scope=WaitScope.NONE,
        items_processed=items_processed,
        retirement_proof={"items_processed": items_processed},
        idle_blocking=False,
    )


__all__ = (
    "DEFAULT_COW_GRACE_SECONDS",
    "DEFAULT_REPAIR_MAX_INTENTS",
    "DEFAULT_RETAIN_MANIFESTS",
    "LOCAL_BLOCKER_RETRY_SECONDS",
    "PEER_LOCAL_RETRY_SECONDS",
    "SHARED_RETRY_SECONDS",
    "LifecycleStepResult",
    "handle_closed_gc",
    "handle_projection_repair",
    "handle_task_cleanup",
)
