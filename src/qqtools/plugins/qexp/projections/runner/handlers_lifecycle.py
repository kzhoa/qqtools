"""Stateless lifecycle, projection-repair, and closed-GC obligation handlers.

Never holds ``OBLIGATIONS(70)`` or nests cross-authority locks; never imports
``machine/``, ``execution/``, ``isolation/``, ``agent/``, or ``app/``.
"""

from __future__ import annotations

import os
import re
import stat
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any, Final

from ... import kernel, project
from ... import storage as _storage
from ...project.cleanup import (
    build_waiver_acknowledgement,
    check_cleanup_ack_size,
    cleanup_cursor,
    is_valid_cleanup_acknowledgement,
    is_valid_waiver_acknowledgement,
)
from ...project.layout import DEPENDENCY_SHARD_COUNT, observation_shard_scope_key
from ...project.layout import OBLIGATION_ITEM_MAX_BYTES as _OBLIGATION_ITEM_MAX_BYTES
from ...project.layout import OBLIGATION_OUTBOX_MAX_BYTES as _OBLIGATION_OUTBOX_MAX_BYTES
from ...project.obligations import OBLIGATION_RETIRED_MAX_BYTES as _OBLIGATION_RETIRED_MAX_BYTES
from ...storage import journal as _journal
from .. import coverage as _cov
from .. import dependencies as _deps
from .. import observation as _obs
from .. import ready as _ready
from ..coverage.cow_pages import candidate_dir_rel as _candidate_dir_rel
from ..dependencies.index import DependencyRebuildCursor
from ..observation.index import MIN_REBUILD_STEP_OPS as _OBS_MIN_REBUILD_STEP_OPS
from ..observation.index import ObservationRebuildCursor
from ..ready.index import MIN_REBUILD_STEP_OPS as _READY_MIN_REBUILD_STEP_OPS
from ..ready.index import ReadyRebuildCursor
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
_SETTLEMENT_HEADROOM_OPS: Final[int] = 12
_SETTLEMENT_HEADROOM_BYTES: Final[int] = 64 * 1024
_SETTLEMENT_PENDING_INTENT_BYTES: Final[int] = 8 * 1024
_SETTLEMENT_DEADLINE_HEADROOM_MS: Final[int] = 5
_DEP_MIN_REBUILD_STEP_OPS: Final[int] = 6
_MIN_REBUILD_SUB_BYTES: Final[int] = 4096
_CAND_DEP_OVERFLOW_RE: Final[re.Pattern[str]] = re.compile(
    r"^dep_overflow\.[A-Za-z0-9_-]+\.(cand-[0-9]+-[0-9a-f]{12})\.[0-9]{4,}\.json\Z",
    re.ASCII,
)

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


def _record_local_ack_status(
    ctx: RunnerContext,
    ack: LocalCleanupAckEvidence,
    expected_attempts: Mapping[str, tuple[kernel.AttemptId, ...]],
    actor: kernel.VerifiedActor,
) -> str:
    request = ack.to_cleanup_ack_request(expected_attempt_ids=expected_attempts.get(ack.machine_name.value, ()))
    outcome = ctx.store.record_cleanup_ack(request, actor=actor, fence=ctx.mutation_fence)
    if outcome.status == "rejected":
        msg = f"Ack rejected for {ack.machine_name.value}."
        raise kernel.FailClosedError(
            "cleanup_ack_rejected",
            msg,
            reason=outcome.reason or _cov.ProjectionReasonCode.INDEX_UNAVAILABLE.to_ref(),
        )
    return outcome.status


def _record_local_ack(
    ctx: RunnerContext,
    ack: LocalCleanupAckEvidence,
    expected_attempts: Mapping[str, tuple[kernel.AttemptId, ...]],
    actor: kernel.VerifiedActor,
) -> bool:
    return _record_local_ack_status(ctx, ack, expected_attempts, actor) == "recorded"


def _prove_zero_dependents(
    ctx: RunnerContext,
    task_id: kernel.TaskId,
) -> kernel.ReasonRef | None:
    """Called under the graph lock protecting the first tombstone commit."""
    try:
        index = _deps.DependencyIndex(
            ctx.layout,
            project_id=ctx.project_id,
            storage=_storage.DurableStore(),
            locks=ctx.store.locks,
            reader=ctx.reader,
            project_store=ctx.store,
        )
        if index.prove_dependents_for_cleanup(task_id):
            return kernel.ReasonRef(_cov.PROJECTIONS_REASON_NAMESPACE, "task_has_live_dependents")
    except _PASSTHROUGH_ERRORS:
        raise
    except _PROOF_ERRORS as exc:
        reason = getattr(exc, "reason", None)
        return reason if type(reason) is kernel.ReasonRef else _cov.ProjectionReasonCode.INDEX_UNAVAILABLE.to_ref()
    return None


def _finish_cleanup_views(
    ctx: RunnerContext,
    record: project.ObligationRecord,
    proof: Mapping[str, Any],
    budget: WorkBudget,
    actor: kernel.VerifiedActor,
) -> dict[str, Any] | None:
    """Finish missed publications before retirement. Removed edges no longer identify their old shards."""
    tid = kernel.TaskId(record.target_id)
    tx = kernel.TxId(proof["tx_id"])
    owner = record.payload.get("previous_ready_owner")
    scopes = [observation_shard_scope_key(tid)]
    if owner:
        scopes.append(kernel.ScopeKey(owner))
    scopes.append(kernel.ScopeKey("dep:graph"))
    scopes.extend(kernel.ScopeKey(f"dep:{i:02x}") for i in range(DEPENDENCY_SHARD_COUNT))
    durable = _storage.DurableStore()
    publisher = _cov.MonotonicProjectionPublisher(
        ctx.store, project_id=ctx.project_id, storage=durable, locks=ctx.store.locks
    )

    def pending(scope: kernel.ScopeKey) -> bool:
        fence = ctx.reader.read_scope_fence(scope, ensure_durable=True)
        return (
            fence is not None
            and not fence.pending_empty
            and any(intent.tx_id == tx for intent in publisher.read_all_pending_intents(fence, ensure_durable=True))
        )

    start = kernel.require_strict_int(
        record.cursor.get("scope_index", 0), "scope_index", min_value=0, max_value=len(scopes) - 1
    )
    for i in range(start, len(scopes)):
        scope = scopes[i]
        raw = record.cursor.get("rebuild_cursor") if i == start else None
        admitted, dirty = _admit_budget_op(budget, lambda _, sc=scope: pending(sc))
        if not admitted:
            return cleanup_cursor(scope_index=i, rebuild_cursor=raw)
        if not dirty:
            continue
        domain = project.scope_domain(scope)
        if scope.value == "dep:graph":
            graph = ctx.reader.read_dependency_graph(ensure_durable=True)
            publisher.publish_deltas(
                scope, tx, (), actor=actor, domain_meta_updates={"covered_graph_rev": graph.graph_rev}
            )
        elif domain == "dependency":
            index = _deps.DependencyIndex(ctx.layout, project_store=ctx.store, storage=durable, publisher=publisher)
            if raw is None and index.settle_covered_cleanup(scope, tx, actor=actor):
                if pending(scope):
                    return cleanup_cursor(scope_index=i)
                continue
            parsed, raw = _parse_rebuild_cursor(domain, scope, raw)
            sub = _rebuild_budget(budget, domain)
            if sub is None:
                return cleanup_cursor(scope_index=i, rebuild_cursor=raw)
            status, raw, _, _ = _run_resumable_rebuild_step(ctx, scope, domain, durable, sub, parsed, actor, only_tx=tx)
            if status != "completed":
                return cleanup_cursor(scope_index=i, rebuild_cursor=raw)
        else:
            rev = proof["final_task_rev"]
            delta = _cov.MonotonicDelta(tx, tid.value, (rev, 1), "delete", tombstone_bit=1)
            if domain == "observation":
                apply = _obs.ObservationIndex(ctx.layout, project_store=ctx.store, storage=durable).apply_task_deltas
            else:
                apply = _ready.ReadyIndex(ctx.layout, project_store=ctx.store, storage=durable).apply_ready_deltas
            apply(scope, tx, (delta,), actor=actor)
        if pending(scope):
            return cleanup_cursor(scope_index=i)
    return None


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

    replayed_acks: list[LocalCleanupAckEvidence] = []
    for ack in completed_local_acks:
        _require_type("cleanup_ack", ack, LocalCleanupAckEvidence)
        if ack.obligation_id != obligation.obligation_id:
            continue
        if ack.task_id != task_id or ack.cleanup_revision != cleanup_rev:
            raise kernel.ConflictError("cleanup_ack_mismatch", "Ack task_id/cleanup_revision mismatch.")

        def _persist_ack(
            _res: kernel.BudgetReservation,
            target_ack: LocalCleanupAckEvidence = ack,
        ) -> str:
            return _record_local_ack_status(ctx, target_ack, expected_attempts, actor)

        admitted, ack_status = _admit_budget_op(budget, _persist_ack)
        if not admitted:
            return _result(
                obligation,
                "PENDING",
                obligation.phase,
                cleanup_cursor(**obligation.cursor),
                progress_scope=ProgressScope.SHARED if recorded_acks else ProgressScope.NONE,
                wait_scope=WaitScope.BUDGET_EXHAUSTED,
                items=items_processed,
                retry_after=None,
            )
        items_processed += 1
        if ack_status == "recorded":
            recorded_acks.append(ack)
        elif ack_status == "already_recorded":
            replayed_acks.append(ack)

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
    verified_existing_ack = any(
        isinstance(entry := acks_by_machine.get(ack.machine_name.value), Mapping)
        and (
            (entry.get("receipt_id") == ack.receipt_id and entry.get("receipt_digest") == ack.receipt_digest.value)
            or is_valid_waiver_acknowledgement(entry)
        )
        for ack in replayed_acks
    )
    raw_waiver_after = current.cursor.get("waiver_after_machine")
    waiver_after = raw_waiver_after if type(raw_waiver_after) is str and raw_waiver_after else None
    newly_waived = 0
    for machine in required_machines:
        if waiver_after is not None and machine.value <= waiver_after:
            continue
        if (
            machine != ctx.local_machine_name
            and machine.value not in acks_by_machine
            and machine.value not in exempt_machines
        ):

            def _read_reg(
                _res: kernel.BudgetReservation,
                target_machine: kernel.MachineName = machine,
            ) -> project.RegistrationRecord | None:
                return ctx.reader.read_machine_registration(target_machine, ensure_durable=True)

            admitted, reg = _admit_budget_op(budget, _read_reg)
            if not admitted:
                updates = {"acknowledgements": acks_by_machine} if newly_waived else None
                yield_cur = cleanup_cursor(**current.cursor)
                if waiver_after is not None:
                    yield_cur["waiver_after_machine"] = waiver_after
                return _result(
                    current,
                    "PENDING",
                    current.phase,
                    yield_cur,
                    progress_scope=ProgressScope.SHARED if (newly_waived or recorded_acks) else ProgressScope.NONE,
                    wait_scope=WaitScope.BUDGET_EXHAUSTED,
                    items=items_processed + newly_waived,
                    retry_after=None,
                    payload_updates=updates,
                )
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
                check_cleanup_ack_size(current, acks_by_machine, acks_by_machine[machine.value]["acknowledged_at"])
                newly_waived += 1
            waiver_after = machine.value

    # Full waiver pass finished without exhausting budget; clear cursor so earlier machines are re-checked next turn.
    cursor = cleanup_cursor(**current.cursor)
    cursor.pop("waiver_after_machine", None)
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

    def _has_malformed_ack(ack_map: Mapping[str, Mapping[str, Any]]) -> bool:
        for req_m in required_machines:
            if req_m.value in exempt_machines or req_m.value not in ack_map:
                continue
            if not is_valid_cleanup_acknowledgement(
                ack_map[req_m.value], task_id=task_id, expected_attempt_ids=expected_attempts.get(req_m.value, ())
            ):
                return True
        return False

    if _has_malformed_ack(acks_by_machine):
        return _result(
            current,
            "INTERVENTION",
            current.phase,
            cursor,
            progress_scope=ProgressScope.NONE,
            wait_scope=WaitScope.NONE,
            items=items_processed,
            idle_blocking=False,
            reason=project.project_reason(project.ProjectReasonCode.INVARIANT_VIOLATION),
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
                retry_after=None,
            )
        _require_type("local_cleanup_step", local_step, LocalCleanupStepResult)
        items_processed += 1
        if local_step.status != "ready_to_ack":
            if local_step.status == "in_progress":
                next_state: project.ObligationState = "PENDING"
                wait_scope = WaitScope.BUDGET_EXHAUSTED
                progress_scope = ProgressScope.LOCAL
                retry_after = None
            else:
                next_state = "INTERVENTION" if local_step.status == "intervention" else "WAITING"
                wait_scope = WaitScope.LOCAL_BLOCKER
                progress_scope = ProgressScope.NONE
                retry_after = LOCAL_BLOCKER_RETRY_SECONDS
            return _result(
                current,
                next_state,
                "awaiting_acks",
                cursor,
                progress_scope=progress_scope,
                wait_scope=wait_scope,
                items=items_processed,
                retry_after=retry_after,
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

        def _persist_local_ack(_res: kernel.BudgetReservation) -> bool:
            return _record_local_ack(ctx, ack_evidence, expected_attempts, actor)

        admitted_ack, did_record_ack = _admit_budget_op(budget, _persist_local_ack)
        if not admitted_ack:
            return _result(
                current,
                "PENDING",
                current.phase,
                cursor,
                progress_scope=ProgressScope.SHARED if recorded_acks else ProgressScope.NONE,
                wait_scope=WaitScope.BUDGET_EXHAUSTED,
                items=items_processed,
                retry_after=None,
            )
        if did_record_ack:
            recorded_acks.append(ack_evidence)
        refreshed = ctx.reader.read_obligation_item(current.obligation_id, ensure_durable=True)
        if refreshed is None or refreshed.state in _TERMINAL_STATES:
            return _already_terminal_result(refreshed or obligation)
        current = refreshed
        # Keep waiver_after_machine cleared after the full waiver pass above.
        cursor = cleanup_cursor(**current.cursor)
        cursor.pop("waiver_after_machine", None)
        acks_by_machine = {str(m): dict(v) for m, v in current.payload.get("acknowledgements", {}).items()}
        if _has_malformed_ack(acks_by_machine):
            return _result(
                current,
                "INTERVENTION",
                current.phase,
                cursor,
                progress_scope=ProgressScope.NONE,
                wait_scope=WaitScope.NONE,
                items=items_processed,
                idle_blocking=False,
                reason=project.project_reason(project.ProjectReasonCode.INVARIANT_VIOLATION),
            )
        unacked = [m for m in required_machines if m.value not in acks_by_machine and m.value not in exempt_machines]

    progress_so_far = ProgressScope.SHARED if (recorded_acks or verified_existing_ack) else ProgressScope.NONE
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

    _assert_no_locks_held(ctx)
    finalize_req = project.FinalizeTaskCleanupStepRequest(current.obligation_id, task_id, cleaned_at=ctx.now_utc())
    finalize_res = ctx.store.finalize_task_cleanup_step(
        finalize_req,
        budget=budget,
        actor=actor,
        fence=ctx.mutation_fence,
        verify_reverse_coverage=lambda tid: _prove_zero_dependents(ctx, tid),
    )
    next_cursor = cursor if finalize_res.next_cursor is None else finalize_res.next_cursor
    next_phase = current.phase if finalize_res.next_phase is None else finalize_res.next_phase
    updates = finalize_res.payload_updates
    reason = finalize_res.reason

    if finalize_res.status == "completed":
        assert finalize_res.retirement_proof is not None
        resume = _finish_cleanup_views(ctx, current, finalize_res.retirement_proof, budget, actor)
        if resume is not None:
            return _result(
                current,
                "PENDING",
                "cleaning_artifacts",
                resume,
                progress_scope=ProgressScope.SHARED,
                wait_scope=WaitScope.BUDGET_EXHAUSTED,
                items=items_processed + 1,
            )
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
            retry_after=None,
            payload_updates=updates,
            reason=reason,
        )
    if finalize_res.status == "waiting":
        wait_scope = finalize_res.wait_scope or WaitScope.SHARED
        wait_progress = ProgressScope.SHARED if items_processed else ProgressScope.NONE
        retry_seconds = PEER_LOCAL_RETRY_SECONDS if wait_scope is WaitScope.PEER_LOCAL else None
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


_READY_COMPACT_CHUNK_LIMIT: Final[int] = max(16, _ready.READY_STALE_PREFIX_COMPACT_THRESHOLD)


def _compact_ready(
    ctx: RunnerContext,
    scope_key: kernel.ScopeKey,
    ready_index: _ready.ReadyIndex,
    budget: WorkBudget,
    actor: kernel.VerifiedActor,
    *,
    start_bucket: str | None = None,
) -> tuple[int, bool, str | None]:
    admitted, manifest = _admit_budget_op(budget, lambda _res: ready_index.read_owner_manifest(scope_key))
    if not admitted:
        return 0, True, start_bucket
    if manifest is None:
        return 0, False, None
    compacted_count = 0
    threshold = _ready.READY_STALE_PREFIX_COMPACT_THRESHOLD
    for bucket_name, meta in sorted(manifest.buckets.items()):
        if start_bucket is not None and bucket_name < start_bucket:
            continue
        snap = budget.snapshot()
        rem_ops = budget.policy.operations_limit - snap.operations_consumed - snap.operations_reserved
        if rem_ops < 2 * threshold + 2:
            return compacted_count, True, bucket_name
        dead_entries: list[_ready.BucketEntry] = []
        exhausted_bucket = False
        # Always scan from entry 0 and break on the very first live entry to preserve prefix evidence.
        for entry in ready_index.iter_bucket_entries(scope_key, bucket_name, manifest=manifest):

            def _read_entry_task(
                _res: kernel.BudgetReservation,
                target_entry: _ready.BucketEntry = entry,
            ) -> project.TaskAggregate | None:
                return ctx.reader.read_task(target_entry.task_id, ensure_durable=True)

            admitted, task = _admit_budget_op(budget, _read_entry_task)
            if not admitted:
                exhausted_bucket = True
                break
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
                if len(dead_entries) >= threshold:
                    break
            else:
                break
        if len(dead_entries) >= threshold:
            compact_ops = max(1, len(dead_entries))
            res = budget.reserve(max_operations=compact_ops)
            if res is None:
                return compacted_count, True, bucket_name
            try:
                did_compact = ready_index.compact_stale_prefix(
                    scope_key,
                    bucket_name,
                    dead_entries=dead_entries,
                    expected_bucket_rev=meta.revision,
                    actor=actor,
                )
            except BaseException:
                budget.release(res)
                raise
            budget.consume_item()
            budget.commit(res, actual_operations=compact_ops)
            compacted_count += int(bool(did_compact))
        if exhausted_bucket:
            return compacted_count, True, bucket_name
    return compacted_count, False, None


def _parse_rebuild_cursor(
    domain: str,
    scope_key: kernel.ScopeKey,
    raw_cursor: object,
) -> tuple[Any | None, dict[str, Any] | None]:
    """Validate and canonicalize a persisted rebuild cursor; clear malformed/mismatched ones."""
    if not isinstance(raw_cursor, Mapping):
        return None, None
    try:
        if domain == "observation":
            cur = ObservationRebuildCursor.from_dict(raw_cursor)
            if cur.shard_hex != scope_key.value.removeprefix("obs:"):
                return None, None
            return cur, cur.to_dict()
        if domain == "dependency":
            cur = DependencyRebuildCursor.from_dict(raw_cursor)
            if cur.shard_hex != scope_key.value.removeprefix("dep:"):
                return None, None
            return cur, cur.to_dict()
        cur = ReadyRebuildCursor.from_dict(raw_cursor)
        if cur.owner_key != scope_key.value.removeprefix("ready:"):
            return None, None
        return cur, cur.to_dict()
    except (
        _cov.ProjectionUnavailableError,
        kernel.FailClosedError,
        kernel.ValidationError,
        _storage.StrictJsonError,
        TypeError,
        ValueError,
    ):
        return None, None


def _rebuild_budget(budget: WorkBudget, domain: str) -> WorkBudget | None:
    snap = budget.snapshot()
    rem_items = budget.policy.items_limit - snap.items_consumed
    rem_ops = budget.policy.operations_limit - snap.operations_consumed - snap.operations_reserved
    rem_bytes = budget.policy.bytes_limit - snap.bytes_consumed - snap.bytes_reserved
    # Align with project/obligations.py atomic settlement cost model:
    # pending intent + 2 * item max + 2 * outbox max + 2 * retired max (+ 16 KiB margin).
    full_reserve_bytes = (
        _SETTLEMENT_PENDING_INTENT_BYTES
        + 2 * _OBLIGATION_ITEM_MAX_BYTES
        + 2 * _OBLIGATION_OUTBOX_MAX_BYTES
        + 2 * _OBLIGATION_RETIRED_MAX_BYTES
        + 16 * 1024
    )
    settlement_reserve_bytes = (
        full_reserve_bytes
        if budget.policy.bytes_limit >= 192 * 1024
        else max(_SETTLEMENT_HEADROOM_BYTES, budget.policy.bytes_limit // 2)
    )
    settlement_ops = min(16, max(_SETTLEMENT_HEADROOM_OPS, rem_ops - 16))
    deadline_headroom_ms = min(_SETTLEMENT_DEADLINE_HEADROOM_MS, max(1, budget.policy.soft_deadline_ms // 10))
    sub_deadline_ms = budget.remaining_ms() - deadline_headroom_ms
    if sub_deadline_ms < 1:
        return None
    sub_ops = rem_ops - settlement_ops
    sub_bytes = rem_bytes - settlement_reserve_bytes
    min_ops = (
        _DEP_MIN_REBUILD_STEP_OPS
        if domain == "dependency"
        else (_OBS_MIN_REBUILD_STEP_OPS if domain == "observation" else _READY_MIN_REBUILD_STEP_OPS)
    )
    if rem_items < 1 or sub_ops < min_ops or sub_bytes < _MIN_REBUILD_SUB_BYTES:
        return None

    return budget.sub_budget(
        items_limit=rem_items,
        operations_limit=sub_ops,
        bytes_limit=sub_bytes,
        soft_deadline_ms=sub_deadline_ms,
    )


def _run_resumable_rebuild_step(
    ctx: RunnerContext,
    scope_key: kernel.ScopeKey,
    domain: str,
    durable: _storage.DurableStore,
    budget: WorkBudget,
    parsed_cursor: Any | None,
    actor: kernel.VerifiedActor,
    *,
    only_tx: kernel.TxId | None = None,
) -> tuple[str, dict[str, Any] | None, WaitScope, kernel.ReasonRef | None]:
    """Run one bounded rebuild step under a linked sub-budget reserving Phase-3/4 headroom."""
    if domain == "observation":
        step = _obs.ObservationIndex(
            ctx.layout,
            project_id=ctx.project_id,
            storage=durable,
            locks=ctx.store.locks,
            reader=ctx.reader,
            project_store=ctx.store,
        ).rebuild_shard_step(
            scope_key.value.removeprefix("obs:"),
            actor=actor,
            budget=budget,
            cursor=parsed_cursor,
            updated_at=ctx.now_utc(),
        )
        if step.status == "completed":
            return "completed", None, WaitScope.NONE, None
        if step.status == "incomplete":
            return (
                "incomplete",
                None if step.cursor is None else step.cursor.to_dict(),
                WaitScope.BUDGET_EXHAUSTED,
                None,
            )
        ws = WaitScope.LOCK_CONTENDED if step.reason == "candidate_in_use" else WaitScope.RETRY_BACKOFF
        return "conflict", None, ws, _cov.ProjectionReasonCode.INDEX_NOT_READY.to_ref()

    if domain == "dependency":
        step = _deps.DependencyIndex(
            ctx.layout,
            project_id=ctx.project_id,
            storage=durable,
            locks=ctx.store.locks,
            reader=ctx.reader,
            project_store=ctx.store,
        ).rebuild_shard_step(
            scope_key.value.removeprefix("dep:"),
            actor=actor,
            only_tx=only_tx,
            budget=budget,
            cursor=parsed_cursor,
            updated_at=ctx.now_utc(),
        )
        if step.status == "published":
            return "completed", None, WaitScope.NONE, None
        if step.status in {"in_progress", "budget_exhausted"}:
            return (
                "incomplete",
                None if step.cursor is None else step.cursor.to_dict(),
                WaitScope.BUDGET_EXHAUSTED,
                None,
            )
        in_use = step.status == "conflict" and "candidate_in_use" in (step.detail or "")
        ws = WaitScope.LOCK_CONTENDED if in_use else WaitScope.RETRY_BACKOFF
        return "conflict", None, ws, _cov.ProjectionReasonCode.INDEX_NOT_READY.to_ref()

    step = _ready.ReadyIndex(
        ctx.layout,
        project_id=ctx.project_id,
        storage=durable,
        locks=ctx.store.locks,
        reader=ctx.reader,
        project_store=ctx.store,
    ).rebuild_owner_step(
        scope_key,
        actor=actor,
        budget=budget,
        cursor=parsed_cursor,
        updated_at=ctx.now_utc(),
    )
    if step.status == "complete":
        return "completed", None, WaitScope.NONE, None
    if step.status == "incomplete":
        return (
            "incomplete",
            None if step.cursor is None else step.cursor.to_dict(),
            WaitScope.BUDGET_EXHAUSTED,
            None,
        )
    ws = WaitScope.LOCK_CONTENDED if step.conflict_code == "candidate_in_use" else WaitScope.RETRY_BACKOFF
    return "conflict", None, ws, _cov.ProjectionReasonCode.INDEX_NOT_READY.to_ref()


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
    parsed_rebuild_cursor, prev_rebuild_cursor_dict = _parse_rebuild_cursor(
        domain, scope_key, obligation.cursor.get("rebuild_cursor")
    )
    has_rebuild_cursor = parsed_rebuild_cursor is not None
    raw_compact_bucket = obligation.cursor.get("compact_bucket")
    compact_bucket = raw_compact_bucket if type(raw_compact_bucket) is str and raw_compact_bucket else None
    needs_rebuild = (
        has_rebuild_cursor
        or obligation.cursor.get("stage") == "rebuilding"
        or fence is None
        or (is_leaf and fence.covered_rev < fence.rev.value)
    )
    applier = _SealedOnlyApplier() if is_leaf else None

    def _yield_budget(
        stage: str,
        *,
        rebuild_cursor: Mapping[str, Any] | None = None,
        next_compact_bucket: str | None = None,
    ) -> LifecycleStepResult:
        next_cur: dict[str, Any] = {"stage": stage, "after_tx_id": None if after_tx is None else after_tx.value}
        if rebuild_cursor is not None:
            next_cur["rebuild_cursor"] = dict(rebuild_cursor)
        if next_compact_bucket is not None:
            next_cur["compact_bucket"] = next_compact_bucket
        return _step_result(
            obligation,
            "PENDING",
            stage,
            next_cur,
            progress_scope=ProgressScope.SHARED if items_processed else ProgressScope.NONE,
            wait_scope=WaitScope.BUDGET_EXHAUSTED,
            items_processed=items_processed,
            retry_after_seconds=None,
        )

    if not has_rebuild_cursor and fence is not None and not fence.pending_empty:
        snap_rec = budget.snapshot()
        rem_items_rec = budget.policy.items_limit - snap_rec.items_consumed
        rem_ops_rec = budget.policy.operations_limit - snap_rec.operations_consumed - snap_rec.operations_reserved
        max_batch = min(DEFAULT_REPAIR_MAX_INTENTS, rem_items_rec, rem_ops_rec)
        if max_batch < 1:
            return _yield_budget("reconciling")
        res_rec = budget.reserve(max_operations=max_batch)
        if res_rec is None:
            return _yield_budget("reconciling")
        try:
            batch = publisher.reconcile_stalled_pending(
                scope_key,
                actor=actor,
                max_intents=max_batch,
                after_tx_id=after_tx,
                project_reader=ctx.reader,
                applier=applier,
            )
        except BaseException:
            budget.release(res_rec)
            raise
        actual_ops = max(1, len(batch))
        for _ in range(len(batch)):
            budget.consume_item()
        budget.commit(res_rec, actual_operations=actual_ops)
        for entry in batch:
            after_tx = entry.tx_id
            items_processed += 1
            needs_rebuild = needs_rebuild or entry.action == "skipped_unmaterializable"
            has_unresolved = has_unresolved or entry.action in {"skipped_unknown", "skipped_pending"}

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
        compacted, exhausted, resume_bucket = _compact_ready(
            ctx,
            scope_key,
            ready_index,
            budget,
            actor,
            start_bucket=compact_bucket,
        )
        items_processed += compacted
        if exhausted:
            return _yield_budget(
                "compacting",
                next_compact_bucket=resume_bucket,
            )

    if is_leaf and needs_rebuild:
        rebuild_budget = _rebuild_budget(budget, domain)
        if rebuild_budget is None:
            return _yield_budget("rebuilding", rebuild_cursor=prev_rebuild_cursor_dict)
        items_before_rebuild = budget.snapshot().items_consumed
        rebuild_status, next_rebuild_cursor_dict, conflict_wait_scope, conflict_reason = _run_resumable_rebuild_step(
            ctx,
            scope_key,
            domain,
            durable,
            rebuild_budget,
            parsed_rebuild_cursor,
            actor,
        )
        step_items = max(0, budget.snapshot().items_consumed - items_before_rebuild)
        if rebuild_status == "incomplete":
            cursor_advanced = next_rebuild_cursor_dict is not None and (
                prev_rebuild_cursor_dict is None
                or _storage.canonical_json_digest(next_rebuild_cursor_dict)
                != _storage.canonical_json_digest(prev_rebuild_cursor_dict)
            )
            items_processed += step_items
            next_cur: dict[str, Any] = {"stage": "rebuilding", "after_tx_id": cursor_after_tx}
            if next_rebuild_cursor_dict is not None:
                next_cur["rebuild_cursor"] = next_rebuild_cursor_dict
            return _step_result(
                obligation,
                "PENDING",
                "rebuilding",
                next_cur,
                progress_scope=ProgressScope.SHARED if (cursor_advanced or items_processed) else ProgressScope.NONE,
                wait_scope=WaitScope.BUDGET_EXHAUSTED,
                items_processed=items_processed,
                retry_after_seconds=None,
            )
        if rebuild_status == "conflict":
            items_processed += step_items
            return _step_result(
                obligation,
                "WAITING",
                "reconciling",
                {"stage": "reconciling", "after_tx_id": cursor_after_tx},
                progress_scope=ProgressScope.SHARED if items_processed else ProgressScope.NONE,
                wait_scope=conflict_wait_scope,
                items_processed=items_processed,
                retry_after_seconds=None,
                reason=conflict_reason,
            )
        items_processed += max(1, step_items)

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
        retry_after_seconds=None,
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


def _gc_live_set_file(base_dir: Any) -> Any:
    return base_dir / ".gc-live-set.json"


def _live_set_digest(live_paths: set[str], retained_rels: list[str]) -> str:
    return _storage.canonical_json_digest(
        {
            "live_paths": sorted(live_paths),
            "retained_rels": list(retained_rels),
        }
    )


def _load_gc_live_set(
    base_dir: Any,
    durable: _storage.DurableStore,
    *,
    manifest_rel: str,
    manifest_digest: str,
    incarnation: str,
    require_complete: bool = False,
    expected_digest: str | None = None,
) -> tuple[set[str], list[str]] | None:
    path = _gc_live_set_file(base_dir)
    try:
        doc = durable.read_json_limited(path, max_bytes=16 * 1024 * 1024, record_type="gc_live_set")
    except (FileNotFoundError, OSError, _storage.StrictJsonError, _storage.RecordSizeError):
        return None
    if (
        isinstance(doc, Mapping)
        and doc.get("manifest_rel") == manifest_rel
        and doc.get("manifest_digest") == manifest_digest
        and doc.get("incarnation") == incarnation
        and isinstance(doc.get("live_paths"), list)
        and all(isinstance(p, str) for p in doc["live_paths"])
        and isinstance(doc.get("retained_rels", []), list)
        and all(isinstance(r, str) for r in doc.get("retained_rels", ()))
        and type(doc.get("collection_complete")) is bool
        and type(doc.get("live_set_digest")) is str
    ):
        if require_complete and doc["collection_complete"] is not True:
            return None
        live_set = {str(p) for p in doc["live_paths"]}
        retained = [str(r) for r in doc.get("retained_rels", ())]
        if manifest_rel not in live_set:
            return None
        actual_digest = _live_set_digest(live_set, retained)
        if doc["live_set_digest"] != actual_digest:
            return None
        if expected_digest is not None and actual_digest != expected_digest:
            return None
        return live_set, retained
    return None


def _save_gc_live_set(
    base_dir: Any,
    durable: _storage.DurableStore,
    live_paths: set[str],
    retained_rels: list[str],
    *,
    manifest_rel: str,
    manifest_digest: str,
    incarnation: str,
    collection_complete: bool = False,
) -> str:
    path = _gc_live_set_file(base_dir)
    digest = _live_set_digest(live_paths, retained_rels)
    payload = {
        "manifest_rel": manifest_rel,
        "manifest_digest": manifest_digest,
        "incarnation": incarnation,
        "collection_complete": bool(collection_complete),
        "live_set_digest": digest,
        "live_paths": sorted(live_paths),
        "retained_rels": list(retained_rels),
    }
    durable.atomic_replace_json(path, payload)
    return digest


def _unlink_gc_live_set(base_dir: Any) -> None:
    try:
        _gc_live_set_file(base_dir).unlink()
    except FileNotFoundError:
        pass


def _new_cow_scope_cursor(scope_key: kernel.ScopeKey, fence: Any) -> dict[str, Any]:
    return {
        "scope": scope_key.value,
        "manifest_rel": fence.view_root,
        "manifest_digest": fence.view_root_digest.value,
        "incarnation": fence.scope_incarnation.value,
        "phase": "collect",
        "collection_complete": False,
        "live_set_digest": None,
        "page_ref_idx": 0,
        "pending_overflows": [],
        "extra_m_cookie": None,
        "extra_m_done": False,
        "extra_man_idx": 0,
        "extra_page_ref_idx": 0,
        "extra_pending_overflows": [],
        "subdir_idx": 0,
        "dir_cookie": None,
        "dir_page_done": False,
        "pending_sweep_entries": [],
    }


def _scan_sweep_dir_page(
    subdir: Any,
    *,
    limit: int = 16,
    after_name: int | str | None = None,
) -> tuple[list[str], int | None, bool]:
    """Return up to ``limit`` non-symlink names using bounded ``getdents64`` without rejecting symlinks."""
    import ctypes
    import errno
    from pathlib import Path

    _journal._load_getdents64_syscall()
    target = Path(subdir)
    _storage.check_io_boundary(target)
    buf_bytes = _journal._MIN_GETDENTS_BUFFER_BYTES
    max_inspected = max(limit * 4, 64)
    names: list[str] = []
    entries_visited = 0
    last_cookie: int | None = None
    hit_eof = False
    with _storage.open_directory_nofollow(target) as dir_fd:
        if type(after_name) is int:
            os.lseek(dir_fd, after_name, os.SEEK_SET)
        buf = ctypes.create_string_buffer(buf_bytes)
        while len(names) < limit and entries_visited < max_inspected:
            n = _journal._getdents64_read(dir_fd, buf, buf_bytes, target)
            if n == 0:
                hit_eof = True
                break
            raw = buf.raw[:n]
            offset = 0
            while offset < n and len(names) < limit and entries_visited < max_inspected:
                if offset + _journal._DIRENT64_HEADER_SIZE > n:
                    raise OSError(errno.EIO, "truncated linux_dirent64 header", str(target))
                _d_ino, d_off, d_reclen, _d_type = _journal._DIRENT64_HEADER_STRUCT.unpack_from(raw, offset)
                if d_reclen < _journal._DIRENT64_HEADER_SIZE + 1 or d_reclen % 8 != 0 or offset + d_reclen > n:
                    raise OSError(errno.EIO, f"invalid linux_dirent64 d_reclen={d_reclen}", str(target))
                name_start = offset + _journal._DIRENT64_HEADER_SIZE
                try:
                    name_end = raw.index(b"\x00", name_start, offset + d_reclen)
                except ValueError as exc:
                    raise OSError(errno.EIO, "unterminated linux_dirent64 d_name", str(target)) from exc
                raw_name = raw[name_start:name_end]
                offset += d_reclen
                entries_visited += 1
                last_cookie = d_off
                if raw_name in (b".", b".."):
                    continue
                try:
                    entry_st = os.lstat(raw_name, dir_fd=dir_fd)
                except FileNotFoundError:
                    continue
                if stat.S_ISLNK(entry_st.st_mode):
                    continue
                name = os.fsdecode(raw_name)
                if type(after_name) is str and name <= after_name:
                    continue
                names.append(name)
    if hit_eof:
        return names, None, True
    return names, last_cookie, False


def _collect_live_cow_paths(
    cow: _cov.CowPageStore,
    domain: str,
    manifest_rel: str,
    expected_digest: kernel.Digest | None,
    *,
    budget: WorkBudget,
) -> tuple[set[str], bool]:
    """Single-step wrapper over :func:`_collect_live_cow_paths_resumable`."""
    live: set[str] = set()
    state: dict[str, Any] = {"idx": 0, "ovf": []}
    exhausted = _collect_live_cow_paths_resumable(
        cow,
        domain,
        manifest_rel,
        expected_digest,
        budget=budget,
        live=live,
        state=state,
        idx_key="idx",
        ovf_key="ovf",
    )
    return live, exhausted


def _collect_live_cow_paths_resumable(
    cow: _cov.CowPageStore,
    domain: str,
    manifest_rel: str,
    expected_digest: kernel.Digest | None,
    *,
    budget: WorkBudget,
    live: set[str],
    state: dict[str, Any],
    idx_key: str,
    ovf_key: str,
) -> bool:
    """Collect live CoW paths resumably; return ``True`` if budget exhausted."""
    admitted, manifest = _admit_budget_op(
        budget, lambda _res: cow.read_manifest(manifest_rel, expected_digest=expected_digest)
    )
    if not admitted:
        return True
    dirs = (
        {str(d["dir_path"]) for d in manifest.get("page_dir_refs", ())}
        if manifest.get("page_index_mode") == "two_level"
        else set()
    )
    live.add(manifest_rel)
    live.update(dirs)
    if domain == "ready":
        for spill_key in _SPILL_KEYS:
            live.update(_cov.CowPageRef.from_dict(r).page_path for r in manifest.get(spill_key, ()))
    pending_ovf: list[list[str]] = [
        [str(pair[0]), str(pair[1])] for pair in state.get(ovf_key, ()) if isinstance(pair, (list, tuple))
    ]

    def _drain_overflows() -> bool:
        while pending_ovf:
            rel_s, dig_s = pending_ovf[0]
            live.add(rel_s)
            admitted_ovf, ovf_env = _admit_budget_op(
                budget,
                lambda _res, rel=rel_s, dig=kernel.Digest(dig_s): cow.read_page(rel, expected_digest=dig),
            )
            if not admitted_ovf:
                state[ovf_key] = pending_ovf
                return True
            pending_ovf.pop(0)
            body = ovf_env.entries[0]
            nxt_rel = body.get("next_overflow_rel")
            nxt_dig = body.get("next_overflow_digest")
            if nxt_rel is not None:
                pending_ovf.append([str(nxt_rel), str(nxt_dig)])
        state[ovf_key] = []
        return False

    if _drain_overflows():
        return True

    mode = manifest.get("page_index_mode")
    dir_idx_key = f"{idx_key}_dir"
    if mode == "inline" and isinstance(manifest.get("page_refs"), list):
        ref_groups: list[tuple[tuple[str, kernel.Digest | None] | None, tuple[_cov.CowPageRef, ...] | None]] = [
            (None, tuple(_cov.CowPageRef.from_dict(item) for item in manifest["page_refs"]))
        ]
    elif mode == "two_level" and isinstance(manifest.get("page_dir_refs"), list):
        ref_groups = []
        for raw_dir in manifest["page_dir_refs"]:
            ref_groups.append(
                (
                    (str(raw_dir["dir_path"]), kernel.Digest(raw_dir["content_digest"])),
                    None,
                )
            )
    else:
        raise _cov.ProjectionUnavailableError(
            "corrupt_cow_manifest",
            f"Invalid page_index_mode or arrays: {mode!r}.",
            reason=_cov.ProjectionReasonCode.DIGEST_MISMATCH.to_ref(),
        )

    start_dir_idx = int(state.get(dir_idx_key, 0))
    start_ref_idx = int(state.get(idx_key, 0))
    for dir_idx in range(start_dir_idx, len(ref_groups)):
        dir_spec, inline_refs = ref_groups[dir_idx]
        if inline_refs is not None:
            refs = inline_refs
        else:
            assert dir_spec is not None
            dir_path, dir_digest = dir_spec
            admitted_dir, dir_node = _admit_budget_op(
                budget,
                lambda _res, dp=dir_path, dg=dir_digest: cow.read_dir_node(dp, expected_digest=dg),
            )
            if not admitted_dir:
                state[dir_idx_key] = dir_idx
                state[idx_key] = 0
                return True
            refs = dir_node.page_refs

        page_start = start_ref_idx if dir_idx == start_dir_idx else 0
        for ref_idx in range(page_start, len(refs)):
            ref = refs[ref_idx]
            live.add(ref.page_path)
            if domain == "dependency":
                admitted_pg, page_env = _admit_budget_op(
                    budget,
                    lambda _res, target_ref=ref: cow.read_page(
                        target_ref.page_path, expected_digest=target_ref.content_digest
                    ),
                )
                if not admitted_pg:
                    state[dir_idx_key] = dir_idx
                    state[idx_key] = ref_idx
                    return True
                for item in page_env.entries:
                    overflow_rel = item.get("overflow_page_rel")
                    overflow_dig = item.get("overflow_page_digest")
                    if overflow_rel is not None:
                        pending_ovf.append([str(overflow_rel), str(overflow_dig)])
                state[dir_idx_key] = dir_idx
                state[idx_key] = ref_idx + 1
                if _drain_overflows():
                    return True
            else:
                state[dir_idx_key] = dir_idx
                state[idx_key] = ref_idx + 1
        state[dir_idx_key] = dir_idx + 1
        state[idx_key] = 0
    state[dir_idx_key] = len(ref_groups)
    state[idx_key] = 0
    state[ovf_key] = []
    return False


def _sweep_cow_pages(
    ctx: RunnerContext,
    scope_key: kernel.ScopeKey,
    durable: _storage.DurableStore,
    budget: WorkBudget,
    grace_seconds: float,
    retain_manifests: int,
    scope_cursor: dict[str, Any] | None = None,
) -> tuple[int, bool]:
    locks = ctx.store.locks
    domain = project.scope_domain(scope_key)
    base_dir = _cov.default_leaf_base_dir(ctx.layout, scope_key)
    now_seconds = ctx.now_utc().timestamp()
    deleted_total = 0
    leaf_lock_key = _cov.projection_leaf_lock_key(ctx.layout, scope_key)
    keep_extra = max(0, retain_manifests - 1)
    cur = scope_cursor if scope_cursor is not None else {}

    with ExitStack() as stack:
        lock_cms = (
            locks.shared(locks.schema_key(), create=False),
            locks.shared(locks.scope_key(scope_key), create=False),
            locks.hierarchy.exclusive(leaf_lock_key, create=True),
        )
        for cm in lock_cms:
            if not stack.enter_context(cm).acquired:
                return 0, False
        admitted, fence = _admit_budget_op(
            budget, lambda _res: ctx.reader.read_scope_fence(scope_key, ensure_durable=True)
        )
        if not admitted:
            return 0, True
        if fence is None or fence.view_root is None:
            cur.clear()
            return 0, False

        # Validate resumable scope cursor against current manifest digest & incarnation.
        if not (
            cur.get("scope") == scope_key.value
            and cur.get("manifest_rel") == fence.view_root
            and cur.get("manifest_digest") == fence.view_root_digest.value
            and cur.get("incarnation") == fence.scope_incarnation.value
            and cur.get("phase") in {"collect", "sweep"}
        ):
            _unlink_gc_live_set(base_dir)
            cur.clear()
            cur.update(_new_cow_scope_cursor(scope_key, fence))

        cow = _cov.CowPageStore(
            base_dir,
            project_id=ctx.project_id,
            domain=domain,
            scope_key=scope_key,
            storage=durable,
        )
        expect_complete = cur.get("phase") == "sweep"
        resuming_with_progress = (
            cur.get("phase") == "sweep"
            or int(cur.get("page_ref_idx", 0)) > 0
            or int(cur.get("page_ref_idx_dir", 0)) > 0
            or bool(cur.get("primary_done", False))
            or int(cur.get("extra_man_idx", 0)) > 0
            or int(cur.get("extra_page_ref_idx_dir", 0)) > 0
            or cur.get("extra_m_cookie") is not None
        )
        expected_live_digest = cur.get("live_set_digest") if isinstance(cur.get("live_set_digest"), str) else None
        cursor_checkpoint_valid = (
            (expected_live_digest is not None and cur.get("collection_complete") is True)
            if expect_complete
            else (not resuming_with_progress or expected_live_digest is not None)
        )
        loaded_live = (
            _load_gc_live_set(
                base_dir,
                durable,
                manifest_rel=fence.view_root,
                manifest_digest=fence.view_root_digest.value,
                incarnation=fence.scope_incarnation.value,
                require_complete=expect_complete,
                expected_digest=expected_live_digest,
            )
            if cursor_checkpoint_valid
            else None
        )
        if loaded_live is None:
            if resuming_with_progress:
                _unlink_gc_live_set(base_dir)
                cur.clear()
                cur.update(_new_cow_scope_cursor(scope_key, fence))
            live_paths: set[str] = set()
            retained_rels: list[str] = []
        else:
            live_paths, retained_rels = loaded_live

        def _persist_live_set(*, complete: bool = False) -> None:
            digest = _save_gc_live_set(
                base_dir,
                durable,
                live_paths,
                retained_rels,
                manifest_rel=fence.view_root,
                manifest_digest=fence.view_root_digest.value,
                incarnation=fence.scope_incarnation.value,
                collection_complete=complete,
            )
            cur["collection_complete"] = bool(complete)
            cur["live_set_digest"] = digest

        if cur["phase"] == "collect":
            try:
                if not cur.get("primary_done", False):
                    exhausted = _collect_live_cow_paths_resumable(
                        cow,
                        domain,
                        fence.view_root,
                        fence.view_root_digest,
                        budget=budget,
                        live=live_paths,
                        state=cur,
                        idx_key="page_ref_idx",
                        ovf_key="pending_overflows",
                    )
                    _persist_live_set()
                    if exhausted:
                        return 0, True
                    cur["primary_done"] = True
                if keep_extra > 0:
                    m_cookie = cur.get("extra_m_cookie")
                    manifests_dir = base_dir / "manifests"
                    while not cur.get("extra_m_done", False) and len(retained_rels) < keep_extra:
                        try:
                            admitted, m_page = _admit_budget_op(
                                budget,
                                lambda _res, ck=m_cookie: _scan_sweep_dir_page(
                                    manifests_dir,
                                    limit=8,
                                    after_name=ck,
                                ),
                            )
                        except FileNotFoundError:
                            cur["extra_m_done"] = True
                            m_cookie = None
                            break
                        if not admitted:
                            cur["extra_m_cookie"] = m_cookie
                            _persist_live_set()
                            return 0, True
                        m_names, m_next_cookie, m_complete = m_page
                        for m_name in m_names:
                            rel = f"manifests/{m_name}"
                            if rel == fence.view_root or rel in retained_rels:
                                continue
                            admitted, man = _admit_budget_op(budget, lambda _res, r=rel: cow.read_manifest(r))
                            if not admitted:
                                cur["extra_m_cookie"] = m_cookie
                                _persist_live_set()
                                return 0, True
                            if man.get("incarnation") == fence.scope_incarnation.value:
                                retained_rels.append(rel)
                                if len(retained_rels) >= keep_extra:
                                    break
                        if m_complete or m_next_cookie is None:
                            cur["extra_m_done"] = True
                            m_cookie = None
                            break
                        m_cookie = m_next_cookie
                        cur["extra_m_cookie"] = m_cookie
                    cur["extra_m_cookie"] = m_cookie
                    extra_man_idx = int(cur.get("extra_man_idx", 0))
                    while extra_man_idx < len(retained_rels):
                        exhausted = _collect_live_cow_paths_resumable(
                            cow,
                            domain,
                            retained_rels[extra_man_idx],
                            None,
                            budget=budget,
                            live=live_paths,
                            state=cur,
                            idx_key="extra_page_ref_idx",
                            ovf_key="extra_pending_overflows",
                        )
                        _persist_live_set()
                        if exhausted:
                            cur["extra_man_idx"] = extra_man_idx
                            return 0, True
                        extra_man_idx += 1
                        cur["extra_man_idx"] = extra_man_idx
                        cur["extra_page_ref_idx"] = 0
                        cur["extra_page_ref_idx_dir"] = 0
                        cur["extra_pending_overflows"] = []
            except _PASSTHROUGH_ERRORS:
                raise
            except _PROOF_ERRORS:
                _unlink_gc_live_set(base_dir)
                cur.clear()
                return 0, False
            _persist_live_set(complete=True)
            cur["phase"] = "sweep"
            cur["subdir_idx"] = 0
            cur["dir_cookie"] = None
            cur["dir_page_done"] = False
            cur["pending_sweep_entries"] = []

        # Phase "sweep": manifest_digest was just revalidated against fence under the exclusive leaf lock.
        subdirs = ("pages", "dirs", "manifests")
        subdir_idx = int(cur.get("subdir_idx", 0))
        while subdir_idx < len(subdirs):
            subdir_name = subdirs[subdir_idx]
            subdir = base_dir / subdir_name
            pending_entries: list[str] = [str(n) for n in cur.get("pending_sweep_entries", ())]
            dir_cookie = cur.get("dir_cookie")
            dir_page_done = bool(cur.get("dir_page_done", False))
            if not pending_entries:
                if dir_page_done:
                    subdir_idx += 1
                    cur["subdir_idx"] = subdir_idx
                    cur["dir_cookie"] = None
                    cur["dir_page_done"] = False
                    cur["pending_sweep_entries"] = []
                    continue
                try:
                    admitted, d_page = _admit_budget_op(
                        budget,
                        lambda _res, target=subdir, ck=dir_cookie: _scan_sweep_dir_page(
                            target,
                            limit=16,
                            after_name=ck,
                        ),
                    )
                except FileNotFoundError:
                    subdir_idx += 1
                    cur["subdir_idx"] = subdir_idx
                    cur["dir_cookie"] = None
                    cur["dir_page_done"] = False
                    cur["pending_sweep_entries"] = []
                    continue
                if not admitted:
                    cur["subdir_idx"] = subdir_idx
                    return deleted_total, True
                pending_entries, next_ck, page_complete = d_page
                dir_page_done = page_complete or next_ck is None
                dir_cookie = None if dir_page_done else next_ck
                cur["dir_cookie"] = dir_cookie
                cur["dir_page_done"] = dir_page_done
                cur["pending_sweep_entries"] = pending_entries
                if not pending_entries:
                    continue

            changed = False
            try:
                with _storage.open_directory_nofollow(subdir) as fd:
                    try:
                        while pending_entries:
                            entry_name = pending_entries[0]
                            is_live = f"{subdir_name}/{entry_name}" in live_paths

                            def _inspect_and_unlink(
                                _res: kernel.BudgetReservation,
                                name: str = entry_name,
                                dir_fd: int = fd,
                                base_sub: Any = subdir,
                                skip_live: bool = is_live,
                            ) -> tuple[bool, bool]:
                                if skip_live:
                                    return False, False
                                if domain == "dependency" and subdir_name == "pages":
                                    ovf_match = _CAND_DEP_OVERFLOW_RE.fullmatch(name)
                                    if ovf_match is not None:
                                        cand_dir_path = base_dir / _candidate_dir_rel(ovf_match.group(1))
                                        cand_mtimes: list[float] = []
                                        for cand_probe in (
                                            cand_dir_path,
                                            cand_dir_path / "pages",
                                            cand_dir_path / "dirs",
                                        ):
                                            try:
                                                probe_st = os.lstat(cand_probe)
                                            except (FileNotFoundError, NotADirectoryError):
                                                continue
                                            if stat.S_ISDIR(probe_st.st_mode):
                                                cand_mtimes.append(probe_st.st_mtime)
                                        if cand_mtimes and now_seconds - max(cand_mtimes) < max(
                                            grace_seconds, DEFAULT_COW_GRACE_SECONDS
                                        ):
                                            return False, False
                                try:
                                    st_info = os.lstat(name, dir_fd=dir_fd)
                                except FileNotFoundError:
                                    return False, False
                                if (
                                    stat.S_ISLNK(st_info.st_mode)
                                    or not stat.S_ISREG(st_info.st_mode)
                                    or now_seconds - st_info.st_mtime < grace_seconds
                                ):
                                    return False, False
                                unlinked = durable.unlink_if_same_inode(
                                    base_sub / name,
                                    st_info.st_dev,
                                    st_info.st_ino,
                                    sync_parent=False,
                                )
                                return bool(unlinked), bool(unlinked)

                            admitted, outcome = _admit_budget_op(budget, _inspect_and_unlink)
                            if not admitted:
                                cur["subdir_idx"] = subdir_idx
                                cur["pending_sweep_entries"] = pending_entries
                                return deleted_total, True
                            pending_entries.pop(0)
                            cur["pending_sweep_entries"] = pending_entries
                            did_change, did_unlink = outcome
                            changed = changed or did_change
                            deleted_total += int(did_unlink)
                            if not budget.can_admit(max_operations=1):
                                cur["subdir_idx"] = subdir_idx
                                return deleted_total, True
                    finally:
                        if changed:
                            os.fsync(fd)
            except FileNotFoundError:
                subdir_idx += 1
                cur["subdir_idx"] = subdir_idx
                cur["dir_cookie"] = None
                cur["dir_page_done"] = False
                cur["pending_sweep_entries"] = []
                continue
    _unlink_gc_live_set(base_dir)
    cur.clear()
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
        cow_scopes: tuple[kernel.ScopeKey, ...] | None = tuple(kernel.ScopeKey(str(s)) for s in raw_cow_scopes)
    elif any(payload.get(stage_key) for stage_key in _GC_STAGES[:-1]):
        cow_scopes = ()
    else:
        cow_scopes = None

    raw_cow_root_idx = obligation.cursor.get("cow_disc_root_idx", 0)
    cow_disc_root_idx = raw_cow_root_idx if type(raw_cow_root_idx) is int and raw_cow_root_idx >= 0 else 0
    raw_cow_cookie = obligation.cursor.get("cow_disc_cookie")
    cow_disc_cookie = raw_cow_cookie if type(raw_cow_cookie) is int else None
    raw_cow_pending = obligation.cursor.get("cow_disc_pending")
    cow_disc_pending: list[str] = (
        [str(s) for s in raw_cow_pending]
        if isinstance(raw_cow_pending, Sequence) and not isinstance(raw_cow_pending, (str, bytes))
        else []
    )
    cow_roots = (
        (ctx.layout.observation_shards_dir, "obs:"),
        (ctx.layout.dependency_shards_dir, "dep:"),
        (ctx.layout.ready_indexes_dir / "owners", "ready:"),
    )

    def _discover_next_cow_page() -> tuple[list[str], bool, bool]:
        """Discover one resumable page of CoW scopes; return ``(scopes, all_done, exhausted)``."""
        nonlocal cow_disc_root_idx, cow_disc_cookie
        while cow_disc_root_idx < len(cow_roots):
            root, prefix = cow_roots[cow_disc_root_idx]
            try:
                admitted, page = _admit_budget_op(
                    budget,
                    lambda _res, target_root=root, cur_ck=cow_disc_cookie: _storage.scan_directory_resumable_page(
                        target_root,
                        limit=16,
                        resume_cookie=cur_ck,
                        suffix="",
                        select_dirs=True,
                    ),
                )
            except FileNotFoundError:
                cow_disc_root_idx += 1
                cow_disc_cookie = None
                continue
            if not admitted:
                return [], False, True
            found = [f"{prefix}{p.name}" for p in page.paths]
            if page.is_complete or page.next_cookie is None:
                cow_disc_root_idx += 1
                cow_disc_cookie = None
            else:
                cow_disc_cookie = page.next_cookie
            if found:
                return found, cow_disc_root_idx >= len(cow_roots), False
        return [], True, False

    raw_artifact_cursor = obligation.cursor.get("artifact_scan_cursor")
    artifact_scan_cursor: dict[str, Any] = dict(raw_artifact_cursor) if isinstance(raw_artifact_cursor, Mapping) else {}
    raw_cow_scope_cursor = obligation.cursor.get("cow_scope_cursor")
    cow_scope_cursor: dict[str, Any] = dict(raw_cow_scope_cursor) if isinstance(raw_cow_scope_cursor, Mapping) else {}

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
                return ctx.store._services().cleanup_service.gc_orphan_task_artifact(
                    kernel.TaskId(spec["task_id"]),
                    spec["artifact_ref"],
                    actor=actor,
                    fence=ctx.mutation_fence,
                    budget=budget,
                    scan_cursor=artifact_scan_cursor,
                )

            try:
                admitted, deleted = _admit_budget_op(budget, _gc_artifact)
            except kernel.FailClosedError as exc:
                if exc.code == "budget_exhausted":
                    return False, 0
                raise
            if admitted:
                artifact_scan_cursor.clear()
            return admitted, int(bool(deleted))

        if not budget.can_admit(max_operations=1):
            return False, 0

        if stage == "compact_cells":
            comp_out: list[project.CompactionOutcome] = []
            expected_pid = ctx.project_id if spec["cell_kind"] == "scope" else None
            compacted = ctx.store.compact_authority_cell(
                spec["cell_kind"],
                spec["entity_id"],
                budget=budget,
                actor=actor,
                fence=ctx.mutation_fence,
                result_out=comp_out,
                expected_scope_project_id=expected_pid,
            )
            if not comp_out:
                raise kernel.InvariantViolationError(
                    "compact_outcome_missing",
                    f"compact_authority_cell did not record CompactionOutcome for {spec['entity_id']}.",
                )
            outcome = comp_out[-1]
            done = not outcome.budget_exhausted and outcome.remaining_eligible == 0
            return done, compacted

        if stage == "closed_tmp_generations":
            removed = ctx.store.gc_closed_tmp_generation(
                spec["runtime_id"],
                spec["build_gen"],
                budget=budget,
                actor=actor,
                fence=ctx.mutation_fence,
            )
            return budget.can_admit(max_operations=1), removed

        swept, exhausted = _sweep_cow_pages(
            ctx, spec, durable, budget, grace_seconds, retain_manifests, scope_cursor=cow_scope_cursor
        )
        return not exhausted, swept

    stage_items: dict[str, tuple[Any, ...]] = {
        **{stage: tuple(payload.get(stage, ())) for stage in _GC_STAGES[:-1]},
        "cow_pages": () if cow_scopes is None else cow_scopes,
    }
    for stage in _GC_STAGES[start_idx:]:
        if stage == "cow_pages" and cow_scopes is None:
            while True:
                while cow_disc_pending:
                    target_scope = kernel.ScopeKey(cow_disc_pending[0])
                    swept, exhausted = _sweep_cow_pages(
                        ctx,
                        target_scope,
                        durable,
                        budget,
                        grace_seconds,
                        retain_manifests,
                        scope_cursor=cow_scope_cursor,
                    )
                    items_processed += swept
                    if exhausted:
                        yield_cur: dict[str, Any] = {
                            "stage": stage,
                            **{f"{s}_idx": stage_indices[s] for s in _GC_STAGES},
                            "cow_disc_root_idx": cow_disc_root_idx,
                            "cow_disc_cookie": cow_disc_cookie,
                            "cow_disc_pending": list(cow_disc_pending),
                        }
                        if cow_scope_cursor:
                            yield_cur["cow_scope_cursor"] = dict(cow_scope_cursor)
                        return _step_result(
                            obligation,
                            "PENDING",
                            stage,
                            yield_cur,
                            progress_scope=ProgressScope.SHARED if items_processed else ProgressScope.NONE,
                            wait_scope=WaitScope.BUDGET_EXHAUSTED,
                            items_processed=items_processed,
                            retry_after_seconds=None,
                        )
                    cow_disc_pending.pop(0)
                if cow_disc_root_idx >= len(cow_roots):
                    break
                found, _all_done, disc_exhausted = _discover_next_cow_page()
                if disc_exhausted:
                    yield_cur = {
                        "stage": stage,
                        **{f"{s}_idx": stage_indices[s] for s in _GC_STAGES},
                        "cow_disc_root_idx": cow_disc_root_idx,
                        "cow_disc_cookie": cow_disc_cookie,
                        "cow_disc_pending": list(cow_disc_pending),
                    }
                    if cow_scope_cursor:
                        yield_cur["cow_scope_cursor"] = dict(cow_scope_cursor)
                    return _step_result(
                        obligation,
                        "PENDING",
                        stage,
                        yield_cur,
                        progress_scope=ProgressScope.SHARED if items_processed else ProgressScope.NONE,
                        wait_scope=WaitScope.BUDGET_EXHAUSTED,
                        items_processed=items_processed,
                        retry_after_seconds=None,
                    )
                cow_disc_pending.extend(found)
            continue
        while stage_indices[stage] < len(stage_items[stage]):
            ok, processed = _run_gc_item(stage, stage_items[stage][stage_indices[stage]])
            items_processed += processed
            if not ok:
                yield_cursor: dict[str, Any] = {"stage": stage, **{f"{s}_idx": stage_indices[s] for s in _GC_STAGES}}
                if artifact_scan_cursor:
                    yield_cursor["artifact_scan_cursor"] = dict(artifact_scan_cursor)
                if cow_scope_cursor:
                    yield_cursor["cow_scope_cursor"] = dict(cow_scope_cursor)
                return _step_result(
                    obligation,
                    "PENDING",
                    stage,
                    yield_cursor,
                    progress_scope=ProgressScope.SHARED if items_processed else ProgressScope.NONE,
                    wait_scope=WaitScope.BUDGET_EXHAUSTED,
                    items_processed=items_processed,
                    retry_after_seconds=None,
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
