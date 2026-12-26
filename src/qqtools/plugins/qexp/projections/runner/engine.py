"""Stateless 4-phase ``ObligationRunner`` for project maintenance obligations.

Enforces zero Rank-70 hold during Phase 2, zero cross-domain lock nesting,
``WorkBudget`` admission, pinned ``ObligationKey`` routing, local
cleanup ack handling, and the idle-exit gate (``not more and not idle_blocking``).
"""

from __future__ import annotations

import hashlib
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Final

from ... import kernel, project
from ... import storage as _storage
from ...project.obligations import _admits_settlement_io, _items_only_exhausted
from .contracts import (
    LocalCleanupAckEvidence,
    LocalCleanupIntent,
    LocalCleanupPort,
    ObligationKey,
    ObligationStepReport,
    OutboxScanContinuation,
    OutboxTailProof,
    ProgressScope,
    RunnerContext,
    WaitScope,
    WorkBudget,
)
from .handlers_lifecycle import LifecycleStepResult, handle_closed_gc, handle_projection_repair, handle_task_cleanup
from .handlers_workloads import (
    WorkloadStepResult,
    handle_gather_recovery,
    handle_group_cancel,
    handle_submission_finalize,
    handle_worker_remove,
)
from .local_eligibility import LocalEligibilitySnapshot, LocalEligibilityStore, recheck_interval_for_wait_scope

_TERMINAL_STATES: Final = project.TERMINAL_OBLIGATION_STATES
_ACTIVE_STATES: Final = project.ACTIVE_OBLIGATION_STATES
_RETRY_INC_WAITS: Final = frozenset({WaitScope.RETRY_BACKOFF, WaitScope.SHARED})
_LOCAL_DEFER_WAITS: Final = frozenset({WaitScope.PEER_LOCAL, WaitScope.LOCAL_BLOCKER})
_SKIP_WAITS: Final = frozenset({WaitScope.DRAINING_ONLY, WaitScope.BUDGET_EXHAUSTED, WaitScope.LOCK_CONTENDED})
_SHARED_PROGRESS_SCOPES: Final = frozenset({ProgressScope.SHARED, ProgressScope.OBLIGATION_COMPLETE})
_DEFAULT_DELAYS: Final[dict[WaitScope, float]] = {
    WaitScope.LOCK_CONTENDED: 1.0,
    WaitScope.BUDGET_EXHAUSTED: 1.0,
}
_SETTLEMENT_HEADROOM_OPS: Final[int] = 8
_SETTLEMENT_HEADROOM_BYTES: Final[int] = 96 * 1024


def _build_selected_continuation(
    sel_continuation: project.obligations.OutboxScanCursor | None,
    *,
    sel_now: datetime,
    sel_def_digest: str,
) -> OutboxScanContinuation | None:
    """Wrap the selector's exact winning checkpoint without performing a second outbox read."""
    if sel_continuation is None or sel_continuation.mode != "select":
        return None
    return OutboxScanContinuation(cursor=sel_continuation, now_utc=sel_now, deferrals_digest=sel_def_digest)


SHARED_RETRY_BASE_SECONDS: Final[float] = 1.0
SHARED_RETRY_MAX_SECONDS: Final[float] = 60.0
SHARED_RETRY_JITTER_MIN_FACTOR: Final[float] = 0.8


def deterministic_retry_jitter(
    base_seconds: float,
    obligation_id: kernel.OperationId,
    progress_rev: kernel.Revision,
) -> float:
    """Return a deterministic jittered delay strictly within ``[0.8 * base, base]``.

    Uses SHA-256 of ``(obligation_id.value, progress_rev.value)`` so independent
    machines evaluating the same obligation revision compute the identical ``due_at``.
    """
    digest = hashlib.sha256(f"{obligation_id.value}:{progress_rev.value}".encode("utf-8")).digest()
    fraction = int.from_bytes(digest[:8], "big") / float(1 << 64)
    factor = SHARED_RETRY_JITTER_MIN_FACTOR + (1.0 - SHARED_RETRY_JITTER_MIN_FACTOR) * fraction
    return base_seconds * factor


def compute_shared_retry_delay(
    retry_count: int,
    obligation_id: kernel.OperationId,
    progress_rev: kernel.Revision,
) -> float:
    """Compute bounded exponential shared retry backoff with deterministic jitter.

    ``base = min(60.0, 1.0 * (2 ** k))``; result is strictly in ``[0.8 * base, base]``.
    """
    k = max(0, retry_count)
    base = SHARED_RETRY_MAX_SECONDS if k >= 6 else min(SHARED_RETRY_MAX_SECONDS, SHARED_RETRY_BASE_SECONDS * (2**k))
    return deterministic_retry_jitter(base, obligation_id, progress_rev)


@dataclass(frozen=True, slots=True)
class _Phase2Normalized:
    next_state: project.ObligationState
    next_phase: str
    next_cursor: Mapping[str, Any]
    progress_scope: ProgressScope
    wait_scope: WaitScope
    items_processed: int
    idle_blocking: bool
    already_terminal: bool
    skip_shared_commit: bool
    local_cleanup_intent: LocalCleanupIntent | None
    retirement_proof: Mapping[str, Any] | None
    payload_updates: Mapping[str, Any] | None
    reason: kernel.ReasonRef | None
    recorded_local_acks: tuple[LocalCleanupAckEvidence, ...] = ()


def _assert_stacks_empty(ctx: RunnerContext) -> None:
    ctx.store.locks.assert_stack_empty()
    if ctx.locks is not None and ctx.locks is not ctx.store.locks.hierarchy:
        ctx.locks.assert_stack_empty()
    _storage.assert_lock_stack_empty()


def _format_utc(dt: datetime) -> str:
    return kernel.format_utc_seconds(dt) if dt.microsecond == 0 else f"{dt:%Y-%m-%dT%H:%M:%S.%f}Z"


def _require_now_utc(ctx: RunnerContext) -> datetime:
    now = ctx.now_utc()
    if type(now) is not datetime or now.tzinfo is not timezone.utc:
        raise kernel.ValidationError("invalid_now_utc", "ctx.now_utc() must return a UTC-aware datetime.")
    return now


def _due_at(now_dt: datetime, delay_seconds: float | None) -> str:
    if delay_seconds is None or delay_seconds <= 0.0:
        return _format_utc(now_dt)
    return _format_utc(now_dt + timedelta(seconds=delay_seconds))


def _cursor_str(cursor: Mapping[str, Any] | None) -> str | None:
    if not cursor:
        return None
    raw = _storage.canonical_json_bytes(cursor).decode("utf-8")
    return (
        raw
        if len(raw.encode("utf-8")) <= kernel.ProtocolBounds.MAX_PATH_BYTES
        else _storage.canonical_json_digest(cursor)
    )


def _key_matches(expected: ObligationKey, record: project.ObligationRecord) -> bool:
    if (record.obligation_id, record.generation, record.phase) != (
        expected.obligation_id,
        expected.generation,
        expected.phase,
    ):
        return False
    if expected.expected_cursor_digest is not None and record.cursor_digest != expected.expected_cursor_digest:
        return False
    if expected.expected_progress_rev is not None and record.progress_rev != expected.expected_progress_rev:
        return False
    if expected.expected_cursor is not None:
        return expected.expected_cursor == _storage.canonical_json_bytes(record.cursor).decode("utf-8")
    return True


def _can_drain(actor: kernel.VerifiedActor) -> bool:
    return (
        actor.principal in {kernel.PrincipalKind.CLI_DRAIN, kernel.PrincipalKind.WORKER}
        and kernel.PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP in actor.capabilities
    )


def _validate_inputs(
    ctx: RunnerContext,
    budget: WorkBudget,
    actor: kernel.VerifiedActor,
    expected_key: ObligationKey | None,
    completed_local_acks: Sequence[LocalCleanupAckEvidence],
) -> tuple[LocalCleanupAckEvidence, ...]:
    for name, val, typ in (
        ("ctx", ctx, RunnerContext),
        ("budget", budget, WorkBudget),
        ("actor", actor, kernel.VerifiedActor),
    ):
        if type(val) is not typ:
            raise kernel.ValidationError(f"invalid_{name}", f"{name} must be {typ.__name__}.")
    if expected_key is not None and type(expected_key) is not ObligationKey:
        raise kernel.ValidationError("invalid_expected_key", "expected_key must be ObligationKey or None.")
    if isinstance(completed_local_acks, (str, bytes, bytearray)) or not isinstance(completed_local_acks, Sequence):
        raise kernel.ValidationError("invalid_completed_local_acks", "completed_local_acks must be a sequence.")
    acks = tuple(completed_local_acks)
    for ack in acks:
        if type(ack) is not LocalCleanupAckEvidence:
            raise kernel.ValidationError("invalid_completed_local_acks", "Expected LocalCleanupAckEvidence.")
        if expected_key is not None and ack.obligation_id != expected_key.obligation_id:
            raise kernel.ValidationError("cleanup_ack_obligation_mismatch", "Ack obligation_id != expected_key.")
    if kernel.PrincipalCapabilities.ADVANCE_OBLIGATION not in actor.capabilities and not _can_drain(actor):
        actor.require(kernel.PrincipalCapabilities.ADVANCE_OBLIGATION, operation="advance_step")
    return acks


def _validate_actor_for_record(actor: kernel.VerifiedActor, record: project.ObligationRecord) -> None:
    if kernel.PrincipalCapabilities.ADVANCE_OBLIGATION in actor.capabilities:
        return
    if record.obligation_kind == "task_cleanup" and record.draining_eligible and _can_drain(actor):
        return
    actor.require(kernel.PrincipalCapabilities.ADVANCE_OBLIGATION, operation="advance_step")


def _cleanup_rev(record: project.ObligationRecord) -> int | None:
    if record.obligation_kind != "task_cleanup":
        return None
    raw = record.payload.get("cleanup_revision", record.payload.get("final_task_rev"))
    return raw if type(raw) is int and raw >= 0 else None


def _blocking_tail(tail: OutboxTailProof, reason: kernel.ReasonRef | None) -> OutboxTailProof:
    return OutboxTailProof(
        True,
        True,
        False,
        tail.outbox_rev,
        tail.active_slot_count,
        tail.deferred_count,
        tail.reason if reason is None else reason,
        continuation=tail.continuation,
        budget_exhausted=tail.budget_exhausted,
    )


def _local_blocker_deferrals(snapshot: LocalEligibilitySnapshot | None, now_dt: datetime) -> dict[str, datetime]:
    # Omit PEER_LOCAL entries: shared slots already carry idle_blocking=False,
    # whereas confirm_outbox_tail forces idle_blocking=True for any entry passed here.
    if snapshot is None:
        return {}
    return {
        oid: due
        for oid, entry in snapshot.entries.items()
        if entry.wait_scope is WaitScope.LOCAL_BLOCKER and (due := kernel.parse_utc_strict(entry.defer_until)) > now_dt
    }


def _payload_changed(
    current_payload: Mapping[str, Any],
    payload_updates: Mapping[str, Any] | None,
) -> bool:
    if not payload_updates:
        return False
    merged = dict(current_payload)
    merged.update(payload_updates)
    return _storage.canonical_json_digest(current_payload) != _storage.canonical_json_digest(merged)


def _unchanged(
    record: project.ObligationRecord,
    state: project.ObligationState,
    phase: str,
    cursor: Mapping[str, Any],
    wait_scope: WaitScope,
    idle_blocking: bool,
    payload_updates: Mapping[str, Any] | None,
) -> bool:
    stored_wait = None if wait_scope is WaitScope.NONE else wait_scope
    return (
        (record.state, record.phase, record.wait_scope, record.idle_blocking)
        == (state, phase, stored_wait, idle_blocking)
        and not _payload_changed(record.payload, payload_updates)
        and _storage.canonical_json_digest(record.cursor) == _storage.canonical_json_digest(cursor)
    )


def _settle_retry_and_delay(
    record: project.ObligationRecord,
    phase2: _Phase2Normalized,
) -> tuple[int, float | None]:
    """Sole owner of shared retry count and due-at delay at Phase-3 settlement.

    Resets ``retry_count`` strictly on genuine forward shared progress
    (``ProgressScope.SHARED`` or ``ProgressScope.OBLIGATION_COMPLETE``).
    """
    if phase2.already_terminal or phase2.next_state in _TERMINAL_STATES:
        return 0, None
    ws = phase2.wait_scope
    progressed = phase2.progress_scope in _SHARED_PROGRESS_SCOPES
    if ws in _LOCAL_DEFER_WAITS:
        return (0 if progressed else record.retry_count), recheck_interval_for_wait_scope(ws)
    if ws in _SKIP_WAITS:
        if ws is WaitScope.BUDGET_EXHAUSTED and progressed:
            return 0, None
        return (0 if progressed else record.retry_count), _DEFAULT_DELAYS.get(ws)
    if ws in _RETRY_INC_WAITS:
        if progressed:
            return 0, compute_shared_retry_delay(0, record.obligation_id, record.progress_rev)
        delay = compute_shared_retry_delay(record.retry_count, record.obligation_id, record.progress_rev)
        return record.retry_count + 1, delay
    if progressed:
        return 0, None
    return record.retry_count, None


def _read_item_metered(
    ctx: RunnerContext,
    obligation_id: kernel.OperationId,
    budget: WorkBudget,
    *,
    ensure_durable: bool,
) -> tuple[bool, project.ObligationRecord | None]:
    """Read one obligation item strictly metered against ``budget`` (including parent chain)."""
    charge_unreserved = False
    res: kernel.BudgetReservation | None = None
    if _items_only_exhausted(budget):
        if not _admits_settlement_io(budget, max_operations=1, max_bytes=0):
            return False, None
        charge_unreserved = True
    else:
        res = budget.reserve(max_operations=1, max_bytes=0)
        if res is None:
            return False, None
    try:
        item = ctx.reader.read_obligation_item(obligation_id, ensure_durable=ensure_durable)
        return True, item
    finally:
        if res is not None:
            res.commit(actual_operations=1, actual_bytes=0)
        elif charge_unreserved:
            budget.charge_unreserved(operations=1, bytes_amount=0)


def _normalize_workload(record: project.ObligationRecord, res: WorkloadStepResult) -> _Phase2Normalized:
    payload_updates = res.business_result.payload_updates if res.business_result is not None else None
    st_map: dict[str, tuple[project.ObligationState, bool, WaitScope]] = {
        "completed": ("COMPLETED", False, WaitScope.NONE),
        "superseded": ("SUPERSEDED", False, WaitScope.NONE),
        "intervention": ("INTERVENTION", True, res.wait_scope),
        "progressed": ("PENDING", True, res.wait_scope),
    }
    already_term = res.status == "noop_stale" and record.state in _TERMINAL_STATES
    if res.status in st_map:
        next_state, idle_blocking, ws = st_map[res.status]
        skip = False
        proof = res.retirement_proof or ({"status": res.status} if next_state in _TERMINAL_STATES else None)
    elif res.status == "noop_stale":
        next_state = record.state if already_term else "SUPERSEDED"
        idle_blocking, ws, skip = False, WaitScope.NONE, already_term
        proof = None if already_term else (res.retirement_proof or {"status": "noop_stale"})
    else:
        next_state, ws = "WAITING", res.wait_scope
        idle_blocking = not (ws is WaitScope.PEER_LOCAL and not res.idle_blocking)
        skip = ws in _SKIP_WAITS or (
            ws in _LOCAL_DEFER_WAITS
            and _unchanged(record, next_state, res.next_phase, res.next_cursor, ws, idle_blocking, payload_updates)
        )
        proof = None
    # Shared retry backoff is owned exclusively by _settle_retry_and_delay at Phase-3 settlement.
    return _Phase2Normalized(
        next_state,
        res.next_phase,
        res.next_cursor,
        res.progress_scope,
        ws,
        res.items_processed,
        idle_blocking,
        already_term,
        skip,
        None,
        proof,
        payload_updates,
        res.reason,
    )


def _normalize_lifecycle(record: project.ObligationRecord, res: LifecycleStepResult) -> _Phase2Normalized:
    skip = res.already_terminal
    if not skip and (
        res.wait_scope in _LOCAL_DEFER_WAITS
        or (res.wait_scope is WaitScope.BUDGET_EXHAUSTED and res.items_processed == 0)
    ):
        skip = _unchanged(
            record,
            res.next_state,
            res.next_phase,
            res.next_cursor,
            res.wait_scope,
            res.idle_blocking,
            res.payload_updates,
        )
    proof = res.retirement_proof
    if res.next_state in _TERMINAL_STATES and proof is None and not res.already_terminal:
        proof = {"status": res.next_state.lower()}
    return _Phase2Normalized(
        res.next_state,
        res.next_phase,
        res.next_cursor,
        res.progress_scope,
        res.wait_scope,
        res.items_processed,
        res.idle_blocking,
        res.already_terminal,
        skip,
        res.local_cleanup_intent,
        proof,
        res.payload_updates,
        res.reason,
        res.recorded_local_acks,
    )


def _dispatch_phase2(
    ctx: RunnerContext,
    record: project.ObligationRecord,
    budget: WorkBudget,
    *,
    actor: kernel.VerifiedActor,
    local_cleanup_port: LocalCleanupPort | None,
    completed_local_acks: tuple[LocalCleanupAckEvidence, ...],
) -> _Phase2Normalized:
    kind = record.obligation_kind
    if kind == "submission_finalize":
        return _normalize_workload(record, handle_submission_finalize(ctx, record, budget, actor=actor))
    if kind == "group_cancel":
        return _normalize_workload(record, handle_group_cancel(ctx, record, budget, actor=actor))
    if kind == "worker_remove":
        return _normalize_workload(record, handle_worker_remove(ctx, record, budget, actor=actor))
    if kind == "gather_recovery":
        return _normalize_workload(record, handle_gather_recovery(ctx, record, budget, actor=actor))
    if kind == "task_cleanup":
        res = handle_task_cleanup(
            ctx,
            record,
            budget,
            actor=actor,
            local_cleanup_port=local_cleanup_port,
            completed_local_acks=completed_local_acks,
        )
        return _normalize_lifecycle(record, res)
    if kind == "projection_repair":
        return _normalize_lifecycle(record, handle_projection_repair(ctx, record, budget, actor=actor))
    if kind == "closed_gc":
        return _normalize_lifecycle(record, handle_closed_gc(ctx, record, budget, actor=actor))
    raise kernel.ValidationError("unsupported_obligation_kind", f"Unknown obligation_kind: {kind!r}.")


def _expected_ack_payload_match(
    record: project.ObligationRecord,
    latest: project.ObligationRecord,
    exact_acks: Mapping[str, LocalCleanupAckEvidence],
) -> bool:
    if (
        latest.state in _TERMINAL_STATES
        or latest.generation != record.generation
        or latest.progress_rev.value != record.progress_rev.value + len(exact_acks)
    ):
        return False
    old_acks = record.payload.get("acknowledgements", {})
    new_acks = latest.payload.get("acknowledgements", {})
    if set(new_acks) - set(old_acks) != set(exact_acks):
        return False
    if any(new_acks.get(k) != v for k, v in old_acks.items()):
        return False
    for key in set(record.payload) | set(latest.payload):
        if key != "acknowledgements" and record.payload.get(key) != latest.payload.get(key):
            return False
    for machine, ev in exact_acks.items():
        want = {
            "proof_kind": ev.proof_kind,
            "receipt_id": ev.receipt_id,
            "receipt_digest": ev.receipt_digest.value,
            "verified_attempt_ids": tuple(sorted(a.value for a in ev.verified_attempt_ids)),
            "acknowledged_at": ev.completed_at,
        }
        if dict(new_acks[machine]) != want:
            return False
    required = [str(m) for m in record.payload.get("required_machines", ())]
    exempted = record.payload.get("exempted_machines", {})
    exp_phase = "ready_to_finalize" if all(m in new_acks or m in exempted for m in required) else "awaiting_acks"
    exp_state = "PENDING" if exp_phase == "ready_to_finalize" else "WAITING"
    from ...project.cleanup import cleanup_cursor

    exp_cursor = cleanup_cursor()
    return (
        latest.state == exp_state
        and latest.phase == exp_phase
        and latest.cursor_digest.value == _storage.canonical_json_digest(exp_cursor)
    )


def _commit_expected_key(
    ctx: RunnerContext,
    record: project.ObligationRecord,
    recorded_acks: tuple[LocalCleanupAckEvidence, ...],
    budget: WorkBudget,
) -> tuple[bool, ObligationKey]:
    """Refresh ``expected_key`` iff ``latest`` matches our exact persisted acks."""
    if not recorded_acks or record.obligation_kind != "task_cleanup":
        return True, record.key
    exact_acks = {ev.machine_name.value: ev for ev in recorded_acks}
    if len(exact_acks) != len(recorded_acks):
        return True, record.key
    admitted, latest = _read_item_metered(ctx, record.obligation_id, budget, ensure_durable=True)
    if not admitted:
        return False, record.key
    if latest is None or not _expected_ack_payload_match(record, latest, exact_acks):
        return True, record.key
    return True, latest.key


def _deferrals_digest(deferrals: Mapping[str, datetime]) -> str:
    return _storage.canonical_json_digest({k: _format_utc(v) for k, v in sorted(deferrals.items())})


def _pending_sync_report(
    tail: OutboxTailProof,
    *,
    now_dt: datetime,
    progress_scope: ProgressScope = ProgressScope.NONE,
    wait_scope: WaitScope = WaitScope.NONE,
    reason: kernel.ReasonRef | None = None,
    shared_write_committed: bool = False,
    shared_write_effect: kernel.EffectStatus = kernel.EffectStatus.PROVEN_NO_EFFECT,
    tail_continuation: OutboxScanContinuation | None = None,
) -> ObligationStepReport:
    next_due = (
        _due_at(now_dt, _DEFAULT_DELAYS[WaitScope.BUDGET_EXHAUSTED])
        if wait_scope is WaitScope.BUDGET_EXHAUSTED
        else (_due_at(now_dt, SHARED_RETRY_BASE_SECONDS) if wait_scope is WaitScope.RETRY_BACKOFF else None)
    )
    eff_tail = _blocking_tail(tail, reason) if (tail.budget_exhausted or wait_scope is not WaitScope.NONE) else tail
    return ObligationStepReport(
        obligation_id=None,
        progress_scope=progress_scope,
        wait_scope=wait_scope,
        tail_proof=eff_tail,
        next_due_at=next_due,
        reason=reason,
        shared_write_committed=shared_write_committed,
        shared_write_effect=shared_write_effect,
        tail_continuation=tail_continuation,
    )


def _conflict_report(
    tail: OutboxTailProof,
    expected_key: ObligationKey,
    *,
    obligation_kind: str | None = None,
    now_dt: datetime | None = None,
    tail_continuation: OutboxScanContinuation | None = None,
) -> ObligationStepReport:
    if tail.budget_exhausted:
        budget_reason = kernel.ReasonRef("projections", "budget_exhausted")
        return ObligationStepReport(
            obligation_id=expected_key.obligation_id,
            progress_scope=ProgressScope.NONE,
            wait_scope=WaitScope.BUDGET_EXHAUSTED,
            tail_proof=_blocking_tail(tail, budget_reason),
            next_due_at=None if now_dt is None else _due_at(now_dt, _DEFAULT_DELAYS[WaitScope.BUDGET_EXHAUSTED]),
            expected_key=expected_key,
            obligation_kind=obligation_kind,
            reason=budget_reason,
            tail_continuation=tail_continuation,
        )
    return ObligationStepReport(
        obligation_id=expected_key.obligation_id,
        progress_scope=ProgressScope.NONE,
        wait_scope=WaitScope.NONE,
        tail_proof=tail,
        expected_key=expected_key,
        obligation_kind=obligation_kind,
        reason=project.project_reason(project.ProjectReasonCode.OBLIGATION_CONFLICT),
        tail_continuation=tail_continuation,
    )


class ObligationRunner:
    """Stateless 4-phase obligation engine enforcing zero Rank-70 inversion."""

    def __init__(self, *, local_eligibility_store: LocalEligibilityStore | None = None) -> None:
        if local_eligibility_store is not None and type(local_eligibility_store) is not LocalEligibilityStore:
            raise kernel.ValidationError("invalid_local_eligibility_store", "Expected LocalEligibilityStore or None.")
        self._eligibility_store = local_eligibility_store

    def _resolve_elig(self, ctx: RunnerContext) -> LocalEligibilityStore | None:
        if self._eligibility_store is not None:
            return self._eligibility_store
        if ctx.local_eligibility_path is None:
            return None
        parent = ctx.local_eligibility_path.parent
        root = parent.parent if parent.name == "maintenance-cursors" else parent
        return LocalEligibilityStore(
            root, project_key=ctx.project_id.value, locks=ctx.locks, file_path=ctx.local_eligibility_path
        )

    def _probe_tail(
        self,
        ctx: RunnerContext,
        now_dt: datetime,
        *,
        checked_slot: ObligationKey | None,
        snapshot: LocalEligibilitySnapshot | None,
        budget: WorkBudget | None = None,
        tail_continuation: OutboxScanContinuation | None = None,
    ) -> tuple[OutboxTailProof, OutboxScanContinuation | None]:
        _assert_stacks_empty(ctx)
        probe_now = now_dt
        cursor: project.obligations.OutboxScanCursor | None = None
        deferrals = _local_blocker_deferrals(snapshot, probe_now)
        def_digest = _deferrals_digest(deferrals)
        if tail_continuation is not None and tail_continuation.cursor.mode == "tail":
            cand_deferrals = _local_blocker_deferrals(snapshot, tail_continuation.now_utc)
            cand_digest = _deferrals_digest(cand_deferrals)
            if cand_digest == tail_continuation.deferrals_digest:
                probe_now = tail_continuation.now_utc
                deferrals = cand_deferrals
                def_digest = cand_digest
                cursor = tail_continuation.cursor
        proof = ctx.store.confirm_outbox_tail(
            now_utc=probe_now,
            checked_slot=checked_slot,
            local_deferrals=deferrals,
            local_machine_name=ctx.local_machine_name,
            budget=budget,
            cursor=cursor,
        )
        _assert_stacks_empty(ctx)
        next_cont = (
            OutboxScanContinuation(cursor=proof.continuation, now_utc=probe_now, deferrals_digest=def_digest)
            if (proof.budget_exhausted and proof.continuation is not None)
            else (
                OutboxScanContinuation(cursor=cursor, now_utc=probe_now, deferrals_digest=def_digest)
                if (proof.budget_exhausted and cursor is not None)
                else None
            )
        )
        return proof, next_cont

    def probe_outbox_tail(self, ctx: RunnerContext, *, budget: WorkBudget | None = None) -> OutboxTailProof:
        """Read-only tail probe returning the sealed ``project.OutboxTailProof``."""
        if type(ctx) is not RunnerContext:
            raise kernel.ValidationError("invalid_runner_context", "ctx must be a RunnerContext.")
        if budget is not None and type(budget) is not WorkBudget:
            raise kernel.ValidationError("invalid_budget", "budget must be a WorkBudget or None.")
        _assert_stacks_empty(ctx)
        now_dt = _require_now_utc(ctx)
        elig_store = self._resolve_elig(ctx)
        snap = None if elig_store is None else elig_store.read_local_eligibility_view(budget=budget)
        proof, _ = self._probe_tail(ctx, now_dt, checked_slot=None, snapshot=snap, budget=budget)
        return proof

    def _merge_elig(
        self,
        ctx: RunnerContext,
        elig_store: LocalEligibilityStore | None,
        snap: LocalEligibilitySnapshot | None,
        record: project.ObligationRecord,
        phase2: _Phase2Normalized,
        *,
        now_dt: datetime,
        became_terminal: bool,
        budget: WorkBudget | None = None,
    ) -> LocalEligibilitySnapshot | None:
        if elig_store is None or snap is None:
            return snap
        _assert_stacks_empty(ctx)
        kwargs: dict[str, Any] = {
            "obligation_id": record.obligation_id.value,
            "now_utc": now_dt,
            "expected_merge_seq": snap.merge_seq,
            "budget": budget,
        }
        if became_terminal:
            kwargs.update(wait_scope=None, rotate_to_back=False, clear_entry=True, forget_from_order=True)
        elif phase2.wait_scope in _LOCAL_DEFER_WAITS:
            kwargs.update(
                wait_scope=phase2.wait_scope,
                rotate_to_back=True,
                clear_entry=False,
                local_cleanup_revision=_cleanup_rev(record),
                reason=phase2.reason,
            )
        else:
            kwargs.update(wait_scope=None, rotate_to_back=True, clear_entry=True)
        res = elig_store.merge_step_result(**kwargs)
        _assert_stacks_empty(ctx)
        return res.snapshot

    def advance_step(
        self,
        ctx: RunnerContext,
        budget: WorkBudget,
        *,
        actor: kernel.VerifiedActor,
        expected_key: ObligationKey | None = None,
        local_cleanup_port: LocalCleanupPort | None = None,
        completed_local_acks: Sequence[LocalCleanupAckEvidence] = (),
        select_continuation: OutboxScanContinuation | None = None,
        tail_continuation: OutboxScanContinuation | None = None,
    ) -> ObligationStepReport:
        """Advance at most one obligation via the strict 4-phase unlocked-Phase-2 protocol."""
        acks = _validate_inputs(ctx, budget, actor, expected_key, completed_local_acks)
        _assert_stacks_empty(ctx)
        now_dt = _require_now_utc(ctx)
        elig_store = self._resolve_elig(ctx)
        elig_snap = None
        if elig_store is not None:
            try:
                elig_snap = elig_store.read_local_eligibility_view(budget=budget)
            except kernel.FailClosedError as exc:
                if exc.code != "local_eligibility_budget_exhausted":
                    raise
                tail, next_tail_cont = self._probe_tail(
                    ctx,
                    now_dt,
                    checked_slot=None,
                    snapshot=None,
                    budget=budget,
                    tail_continuation=tail_continuation,
                )
                return ObligationStepReport(
                    obligation_id=None if expected_key is None else expected_key.obligation_id,
                    progress_scope=ProgressScope.NONE,
                    wait_scope=WaitScope.BUDGET_EXHAUSTED,
                    tail_proof=_blocking_tail(tail, kernel.ReasonRef("projections", "budget_exhausted")),
                    next_due_at=_due_at(now_dt, _DEFAULT_DELAYS[WaitScope.BUDGET_EXHAUSTED]),
                    expected_key=expected_key,
                    select_continuation=select_continuation,
                    tail_continuation=next_tail_cont if next_tail_cont is not None else tail_continuation,
                )
        _assert_stacks_empty(ctx)

        # Phase 1: Paginated read-only selection under 10(SH) -> OBLIGATIONS(70, SH), sharing caller budget.
        sel_now = now_dt
        sel_deferrals = {} if elig_snap is None else elig_snap.active_deferrals(sel_now)
        sel_def_digest = _deferrals_digest(sel_deferrals)
        sel_cursor: project.obligations.OutboxScanCursor | None = None
        if select_continuation is not None and select_continuation.cursor.mode == "select":
            cand_deferrals = {} if elig_snap is None else elig_snap.active_deferrals(select_continuation.now_utc)
            cand_digest = _deferrals_digest(cand_deferrals)
            if cand_digest == select_continuation.deferrals_digest:
                sel_now = select_continuation.now_utc
                sel_deferrals = cand_deferrals
                sel_def_digest = cand_digest
                sel_cursor = select_continuation.cursor
        sel = ctx.store.select_due_obligation(
            now_utc=sel_now,
            local_deferrals=sel_deferrals,
            local_order=None if elig_snap is None else elig_snap.project_local_order(),
            draining_only=ctx.draining_only,
            target_obligation_id=None if expected_key is None else expected_key.obligation_id,
            budget=budget,
            cursor=sel_cursor,
        )
        _assert_stacks_empty(ctx)

        if sel.status == "incomplete" or sel.budget_exhausted:
            next_sel_cont = (
                OutboxScanContinuation(cursor=sel.continuation, now_utc=sel_now, deferrals_digest=sel_def_digest)
                if sel.continuation is not None
                else (
                    OutboxScanContinuation(cursor=sel_cursor, now_utc=sel_now, deferrals_digest=sel_def_digest)
                    if sel_cursor is not None
                    else None
                )
            )
            tail, next_tail_cont = self._probe_tail(
                ctx,
                now_dt,
                checked_slot=None,
                snapshot=elig_snap,
                budget=budget,
                tail_continuation=tail_continuation,
            )
            return ObligationStepReport(
                obligation_id=None if expected_key is None else expected_key.obligation_id,
                progress_scope=ProgressScope.NONE,
                wait_scope=WaitScope.BUDGET_EXHAUSTED,
                tail_proof=_blocking_tail(tail, kernel.ReasonRef("projections", "budget_exhausted")),
                next_due_at=_due_at(now_dt, _DEFAULT_DELAYS[WaitScope.BUDGET_EXHAUSTED]),
                expected_key=expected_key,
                select_continuation=next_sel_cont,
                tail_continuation=next_tail_cont,
            )

        if sel.status == "empty":
            tail, next_tail_cont = self._probe_tail(
                ctx,
                now_dt,
                checked_slot=None,
                snapshot=elig_snap,
                budget=budget,
                tail_continuation=tail_continuation,
            )
            if tail.budget_exhausted:
                return ObligationStepReport(
                    obligation_id=None if expected_key is None else expected_key.obligation_id,
                    progress_scope=ProgressScope.NONE,
                    wait_scope=WaitScope.BUDGET_EXHAUSTED,
                    tail_proof=_blocking_tail(tail, kernel.ReasonRef("projections", "budget_exhausted")),
                    next_due_at=_due_at(now_dt, _DEFAULT_DELAYS[WaitScope.BUDGET_EXHAUSTED]),
                    expected_key=expected_key,
                    select_continuation=select_continuation,
                    tail_continuation=next_tail_cont if next_tail_cont is not None else tail_continuation,
                )
            if expected_key is not None:
                return _conflict_report(tail, expected_key, now_dt=now_dt, tail_continuation=next_tail_cont)
            drained = (not tail.more) and (not tail.idle_blocking) and tail.confirmed_global_empty
            if not drained:
                pending_sync_path = ctx.store.layout.obligation_outbox_dir / project.OBLIGATION_PENDING_SYNC_FILENAME
                try:
                    has_pending_sync = pending_sync_path.exists()
                except OSError:
                    has_pending_sync = False
                if has_pending_sync:
                    _assert_stacks_empty(ctx)
                    try:
                        reconciled = ctx.store.reconcile_pending_sync(
                            actor=actor,
                            fence=ctx.mutation_fence,
                            budget=budget,
                        )
                    except kernel.BudgetExhaustedError:
                        _assert_stacks_empty(ctx)
                        return _pending_sync_report(
                            tail,
                            now_dt=now_dt,
                            wait_scope=WaitScope.BUDGET_EXHAUSTED,
                            reason=kernel.ReasonRef("projections", "budget_exhausted"),
                            tail_continuation=next_tail_cont,
                        )
                    except PermissionError:
                        _assert_stacks_empty(ctx)
                        raise
                    except (kernel.FailClosedError, _storage.StorageError, OSError) as exc:
                        _assert_stacks_empty(ctx)
                        reason = getattr(exc, "reason", None) or project.project_reason(
                            project.ProjectReasonCode.TX_INDETERMINATE
                        )
                        return _pending_sync_report(
                            tail,
                            now_dt=now_dt,
                            wait_scope=WaitScope.RETRY_BACKOFF,
                            reason=reason,
                            shared_write_effect=kernel.EffectStatus.UNKNOWN,
                            tail_continuation=next_tail_cont,
                        )
                    _assert_stacks_empty(ctx)
                    tail, next_tail_cont = self._probe_tail(
                        ctx,
                        now_dt,
                        checked_slot=None,
                        snapshot=elig_snap,
                        budget=budget,
                        tail_continuation=None,
                    )
                    effect = kernel.EffectStatus.COMMITTED if reconciled else kernel.EffectStatus.PROVEN_NO_EFFECT
                    if tail.budget_exhausted:
                        return _pending_sync_report(
                            tail,
                            now_dt=now_dt,
                            progress_scope=ProgressScope.SHARED if reconciled else ProgressScope.NONE,
                            wait_scope=WaitScope.BUDGET_EXHAUSTED,
                            reason=kernel.ReasonRef("projections", "budget_exhausted"),
                            shared_write_committed=reconciled,
                            shared_write_effect=effect,
                            tail_continuation=next_tail_cont,
                        )
                    drained = (not tail.more) and (not tail.idle_blocking) and tail.confirmed_global_empty
                    scope = (
                        ProgressScope.OUTBOX_DRAINED
                        if drained
                        else (ProgressScope.SHARED if reconciled else ProgressScope.NONE)
                    )
                    return _pending_sync_report(
                        tail,
                        now_dt=now_dt,
                        progress_scope=scope,
                        shared_write_committed=reconciled,
                        shared_write_effect=effect,
                        tail_continuation=next_tail_cont,
                    )
            scope = ProgressScope.OUTBOX_DRAINED if drained else ProgressScope.NONE
            return ObligationStepReport(None, scope, WaitScope.NONE, tail, tail_continuation=next_tail_cont)

        if sel.status == "deferred_only":
            if expected_key is not None:
                admitted, item = _read_item_metered(ctx, expected_key.obligation_id, budget, ensure_durable=False)
                if not admitted:
                    tail, next_tail_cont = self._probe_tail(
                        ctx,
                        now_dt,
                        checked_slot=None,
                        snapshot=elig_snap,
                        budget=budget,
                        tail_continuation=tail_continuation,
                    )
                    return ObligationStepReport(
                        obligation_id=expected_key.obligation_id,
                        progress_scope=ProgressScope.NONE,
                        wait_scope=WaitScope.BUDGET_EXHAUSTED,
                        tail_proof=_blocking_tail(tail, kernel.ReasonRef("projections", "budget_exhausted")),
                        next_due_at=_due_at(now_dt, _DEFAULT_DELAYS[WaitScope.BUDGET_EXHAUSTED]),
                        expected_key=expected_key,
                        tail_continuation=next_tail_cont,
                    )
                if item is None or item.state in _TERMINAL_STATES or not _key_matches(expected_key, item):
                    tail, next_tail_cont = self._probe_tail(
                        ctx,
                        now_dt,
                        checked_slot=None,
                        snapshot=elig_snap,
                        budget=budget,
                        tail_continuation=tail_continuation,
                    )
                    return _conflict_report(
                        tail,
                        expected_key,
                        obligation_kind=None if item is None else item.obligation_kind,
                        now_dt=now_dt,
                        tail_continuation=next_tail_cont,
                    )
            tail, next_tail_cont = self._probe_tail(
                ctx,
                now_dt,
                checked_slot=None,
                snapshot=elig_snap,
                budget=budget,
                tail_continuation=tail_continuation,
            )
            if tail.budget_exhausted:
                return ObligationStepReport(
                    obligation_id=None if expected_key is None else expected_key.obligation_id,
                    progress_scope=ProgressScope.NONE,
                    wait_scope=WaitScope.BUDGET_EXHAUSTED,
                    tail_proof=_blocking_tail(tail, kernel.ReasonRef("projections", "budget_exhausted")),
                    next_due_at=_due_at(now_dt, _DEFAULT_DELAYS[WaitScope.BUDGET_EXHAUSTED]),
                    expected_key=expected_key,
                    select_continuation=select_continuation,
                    tail_continuation=next_tail_cont if next_tail_cont is not None else tail_continuation,
                )
            ws = WaitScope.PEER_LOCAL if ((not tail.more) and (not tail.idle_blocking)) else WaitScope.RETRY_BACKOFF
            return ObligationStepReport(
                obligation_id=None if expected_key is None else expected_key.obligation_id,
                progress_scope=ProgressScope.NONE,
                wait_scope=ws,
                tail_proof=tail,
                next_due_at=sel.next_due_at,
                expected_key=expected_key,
                tail_continuation=next_tail_cont,
            )

        record = sel.record
        assert record is not None
        if expected_key is not None and not _key_matches(expected_key, record):
            tail, next_tail_cont = self._probe_tail(
                ctx,
                now_dt,
                checked_slot=None,
                snapshot=elig_snap,
                budget=budget,
                tail_continuation=tail_continuation,
            )
            return _conflict_report(
                tail,
                expected_key,
                obligation_kind=record.obligation_kind,
                now_dt=now_dt,
                tail_continuation=next_tail_cont,
            )
        if acks and record.obligation_kind != "task_cleanup" and expected_key is not None:
            raise kernel.ValidationError("cleanup_ack_kind_mismatch", f"Got {record.obligation_kind!r}.")
        _validate_actor_for_record(actor, record)

        # R2-5 / T2-P0-1: If outbox selection consumed settlement headroom, preserve the revision-validated winner
        # so the next invocation proceeds straight to settlement without re-scanning.
        snap_before_p2 = budget.snapshot()
        req_headroom_bytes = _SETTLEMENT_HEADROOM_BYTES
        if record.obligation_kind == "projection_repair":
            if budget.policy.bytes_limit >= 224 * 1024:
                req_headroom_bytes = 220 * 1024
            elif budget.policy.bytes_limit >= 192 * 1024:
                req_headroom_bytes = 128 * 1024
        if (
            budget.policy.bytes_limit >= 128 * 1024
            and (snap_before_p2.bytes_consumed > 0 or snap_before_p2.operations_consumed > 0)
            and not _admits_settlement_io(
                budget,
                max_operations=_SETTLEMENT_HEADROOM_OPS,
                max_bytes=req_headroom_bytes,
            )
            and (sel_cursor is None or sel_cursor.best_slot_id != record.obligation_id)
        ):
            winner_cont = _build_selected_continuation(
                sel.continuation,
                sel_now=sel_now,
                sel_def_digest=sel_def_digest,
            )
            if winner_cont is not None:
                tail = project.OutboxTailProof(
                    True,
                    True,
                    False,
                    sel.outbox_rev,
                    0,
                    0,
                    kernel.ReasonRef("projections", "budget_exhausted"),
                )
                return ObligationStepReport(
                    obligation_id=record.obligation_id,
                    progress_scope=ProgressScope.NONE,
                    wait_scope=WaitScope.BUDGET_EXHAUSTED,
                    tail_proof=_blocking_tail(tail, kernel.ReasonRef("projections", "budget_exhausted")),
                    next_due_at=_due_at(now_dt, _DEFAULT_DELAYS[WaitScope.BUDGET_EXHAUSTED]),
                    expected_key=record.key,
                    obligation_kind=record.obligation_kind,
                    reason=kernel.ReasonRef("projections", "budget_exhausted"),
                    select_continuation=winner_cont,
                    tail_continuation=tail_continuation,
                )

        # Phase 2: Business step strictly unlocked on Rank 70.
        phase2 = _dispatch_phase2(
            ctx,
            record,
            budget,
            actor=actor,
            local_cleanup_port=local_cleanup_port,
            completed_local_acks=acks,
        )
        _assert_stacks_empty(ctx)

        if (
            phase2.wait_scope is WaitScope.BUDGET_EXHAUSTED
            and phase2.progress_scope is ProgressScope.NONE
            and snap_before_p2.bytes_consumed > 0
            and (sel_cursor is None or sel_cursor.best_slot_id != record.obligation_id)
            and (
                phase2.skip_shared_commit
                or (
                    phase2.next_cursor == record.cursor
                    and phase2.next_state == record.state
                    and phase2.next_phase == record.phase
                    and phase2.items_processed == 0
                    and not phase2.recorded_local_acks
                    and phase2.local_cleanup_intent is None
                    and phase2.retirement_proof is None
                    and not phase2.payload_updates
                )
            )
        ):
            winner_cont = _build_selected_continuation(
                sel.continuation,
                sel_now=sel_now,
                sel_def_digest=sel_def_digest,
            )
            if winner_cont is not None:
                tail = project.OutboxTailProof(
                    True,
                    True,
                    False,
                    sel.outbox_rev,
                    0,
                    0,
                    kernel.ReasonRef("projections", "budget_exhausted"),
                )
                return ObligationStepReport(
                    obligation_id=record.obligation_id,
                    progress_scope=ProgressScope.NONE,
                    wait_scope=WaitScope.BUDGET_EXHAUSTED,
                    tail_proof=_blocking_tail(tail, kernel.ReasonRef("projections", "budget_exhausted")),
                    next_due_at=_due_at(now_dt, _DEFAULT_DELAYS[WaitScope.BUDGET_EXHAUSTED]),
                    expected_key=record.key,
                    obligation_kind=record.obligation_kind,
                    reason=kernel.ReasonRef("projections", "budget_exhausted"),
                    select_continuation=winner_cont,
                    tail_continuation=tail_continuation,
                )

        retries, retry_delay = _settle_retry_and_delay(record, phase2)
        next_due = _due_at(now_dt, retry_delay)
        progress_scope, reason, commit_status = phase2.progress_scope, phase2.reason, "skipped"
        checked_slot: ObligationKey | None = None
        became_terminal = phase2.already_terminal or phase2.next_state in _TERMINAL_STATES
        report_wait_scope = phase2.wait_scope

        # Phase 3: CAS commit under 10(SH) -> OBLIGATIONS(70, EX), sharing caller budget.
        intent = phase2.local_cleanup_intent
        cas_failed = False
        commit_budget_exhausted = False
        if not phase2.skip_shared_commit:
            admitted, commit_key = _commit_expected_key(ctx, record, phase2.recorded_local_acks, budget)
            if not admitted:
                commit_budget_exhausted = True
                report_wait_scope = WaitScope.BUDGET_EXHAUSTED
                progress_scope = ProgressScope.NONE
                reason = kernel.ReasonRef("projections", "budget_exhausted")
                cas_failed = True
                intent = None
            else:
                req = project.CommitObligationStepRequest(
                    expected_key=commit_key,
                    tx_id=kernel.TxId(f"tx-obl-{secrets.token_hex(12)}"),
                    next_state=phase2.next_state,
                    next_phase=phase2.next_phase,
                    next_cursor=dict(phase2.next_cursor),
                    next_due_at=next_due,
                    retry_count=retries,
                    idle_blocking=phase2.idle_blocking,
                    wait_scope=None if phase2.wait_scope is WaitScope.NONE else phase2.wait_scope,
                    payload_updates=None if phase2.payload_updates is None else dict(phase2.payload_updates),
                    retirement_proof=None if phase2.retirement_proof is None else dict(phase2.retirement_proof),
                    updated_at=now_dt,
                )
                outcome = ctx.store.commit_obligation_step(req, actor=actor, fence=ctx.mutation_fence, budget=budget)
                _assert_stacks_empty(ctx)
                commit_status = outcome.status
                if outcome.status == "committed":
                    became_terminal = phase2.next_state in _TERMINAL_STATES
                    if outcome.record is not None and outcome.record.state in _ACTIVE_STATES:
                        checked_slot = outcome.record.key
                else:
                    cas_failed = True
                    intent = None
                    became_terminal = outcome.status in {"already_terminal", "not_found"}
                    progress_scope = ProgressScope.NONE
                    reason = outcome.reason if outcome.reason is not None else reason
                    if (
                        outcome.status == "conflict"
                        and outcome.reason == project.project_reason(project.ProjectReasonCode.TX_INDETERMINATE)
                        and budget.snapshot().exhaustion_reason is not None
                    ):
                        commit_budget_exhausted = True
                        report_wait_scope = WaitScope.BUDGET_EXHAUSTED
                        reason = kernel.ReasonRef("projections", "budget_exhausted")
        elif record.state in _ACTIVE_STATES and not phase2.already_terminal:
            if intent is not None:
                admitted, live = _read_item_metered(ctx, record.obligation_id, budget, ensure_durable=False)
                if not admitted:
                    cas_failed = True
                    intent = None
                    commit_budget_exhausted = True
                    report_wait_scope = WaitScope.BUDGET_EXHAUSTED
                    progress_scope = ProgressScope.NONE
                    reason = kernel.ReasonRef("projections", "budget_exhausted")
                elif live is None or live.state in _TERMINAL_STATES or not _key_matches(record.key, live):
                    cas_failed = True
                    intent = None
                    became_terminal = live is None or live.state in _TERMINAL_STATES
                    progress_scope = ProgressScope.NONE
                    reason = project.project_reason(project.ProjectReasonCode.OBLIGATION_CONFLICT)
            if not cas_failed:
                checked_slot = record.key

        # Phase 4: Local eligibility merge (unlocked, skipped on failed CAS) and OutboxTailProof.
        if cas_failed:
            updated_snap = elig_snap
        else:
            try:
                updated_snap = self._merge_elig(
                    ctx,
                    elig_store,
                    elig_snap,
                    record,
                    phase2,
                    now_dt=now_dt,
                    became_terminal=became_terminal,
                    budget=budget,
                )
            except kernel.FailClosedError as exc:
                if exc.code != "local_eligibility_budget_exhausted":
                    raise
                updated_snap = elig_snap
                report_wait_scope = WaitScope.BUDGET_EXHAUSTED
                reason = kernel.ReasonRef("projections", "budget_exhausted")
        tail, next_tail_cont = self._probe_tail(
            ctx,
            now_dt,
            checked_slot=checked_slot,
            snapshot=updated_snap,
            budget=budget,
            tail_continuation=tail_continuation,
        )
        if tail.budget_exhausted:
            report_wait_scope = WaitScope.BUDGET_EXHAUSTED
            reason = kernel.ReasonRef("projections", "budget_exhausted")
        if (
            commit_status == "unknown"
            or commit_budget_exhausted
            or tail.budget_exhausted
            or report_wait_scope in {WaitScope.BUDGET_EXHAUSTED, WaitScope.LOCK_CONTENDED}
        ):
            tail = _blocking_tail(tail, reason)
        if became_terminal and tail.confirmed_global_empty and (not tail.more) and (not tail.idle_blocking):
            progress_scope = ProgressScope.OUTBOX_DRAINED

        phase2_wrote = (
            phase2.progress_scope in _SHARED_PROGRESS_SCOPES
            or phase2.items_processed > 0
            or bool(phase2.recorded_local_acks)
        )
        if commit_status == "unknown":
            shared_write_effect = kernel.EffectStatus.UNKNOWN
        elif commit_status == "committed":
            shared_write_effect = kernel.EffectStatus.COMMITTED
        elif phase2_wrote:
            shared_write_effect = kernel.EffectStatus.UNKNOWN if cas_failed else kernel.EffectStatus.COMMITTED
        else:
            shared_write_effect = kernel.EffectStatus.PROVEN_NO_EFFECT
        shared_write_committed = shared_write_effect is kernel.EffectStatus.COMMITTED
        retry_sel_cont: OutboxScanContinuation | None = None
        if commit_budget_exhausted and not phase2_wrote:
            retry_sel_cont = _build_selected_continuation(
                sel.continuation,
                sel_now=sel_now,
                sel_def_digest=sel_def_digest,
            )

        return ObligationStepReport(
            obligation_id=record.obligation_id,
            progress_scope=progress_scope,
            wait_scope=WaitScope.NONE
            if (cas_failed and not commit_budget_exhausted and not tail.budget_exhausted)
            else report_wait_scope,
            tail_proof=tail,
            next_cursor=None if cas_failed else _cursor_str(phase2.next_cursor),
            next_due_at=None
            if (became_terminal or (cas_failed and not commit_budget_exhausted and not tail.budget_exhausted))
            else (
                _due_at(now_dt, _DEFAULT_DELAYS[WaitScope.BUDGET_EXHAUSTED])
                if (commit_budget_exhausted or tail.budget_exhausted)
                else next_due
            ),
            local_cleanup_intent=intent,
            expected_key=record.key,
            obligation_kind=record.obligation_kind,
            reason=reason,
            items_processed=0 if cas_failed else phase2.items_processed,
            shared_write_committed=shared_write_committed,
            shared_write_effect=shared_write_effect,
            select_continuation=retry_sel_cont,
            tail_continuation=next_tail_cont,
        )


__all__ = (
    "SHARED_RETRY_BASE_SECONDS",
    "SHARED_RETRY_JITTER_MIN_FACTOR",
    "SHARED_RETRY_MAX_SECONDS",
    "ObligationRunner",
    "compute_shared_retry_delay",
    "deterministic_retry_jitter",
)
