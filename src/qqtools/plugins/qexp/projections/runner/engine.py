"""Stateless 4-phase ``ObligationRunner`` for project maintenance obligations.

Enforces zero Rank-70 hold during Phase 2, zero cross-domain lock nesting,
``WorkBudget`` admission, pinned ``ObligationKey`` routing, local
cleanup ack handling, and the idle-exit gate (``not more and not idle_blocking``).
"""

from __future__ import annotations

import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Final

from ... import kernel, project
from ... import storage as _storage
from .contracts import (
    LocalCleanupAckEvidence,
    LocalCleanupIntent,
    LocalCleanupPort,
    ObligationKey,
    ObligationStepReport,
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
_DEFAULT_DELAYS: Final[dict[WaitScope, float]] = {
    WaitScope.SHARED: 5.0,
    WaitScope.LOCK_CONTENDED: 1.0,
    WaitScope.BUDGET_EXHAUSTED: 1.0,
}


@dataclass(frozen=True, slots=True)
class _Phase2Normalized:
    next_state: project.ObligationState
    next_phase: str
    next_cursor: Mapping[str, Any]
    progress_scope: ProgressScope
    wait_scope: WaitScope
    items_processed: int
    retry_after_seconds: float | None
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
        and not payload_updates
        and _storage.canonical_json_digest(record.cursor) == _storage.canonical_json_digest(cursor)
    )


def _normalize_workload(record: project.ObligationRecord, res: WorkloadStepResult) -> _Phase2Normalized:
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
            and _unchanged(record, next_state, res.next_phase, res.next_cursor, ws, idle_blocking, None)
        )
        proof = None
    delay = None if res.retry_after_seconds is None else float(res.retry_after_seconds)
    if delay is None:
        delay = recheck_interval_for_wait_scope(ws) if ws in _LOCAL_DEFER_WAITS else _DEFAULT_DELAYS.get(ws)
    return _Phase2Normalized(
        next_state,
        res.next_phase,
        res.next_cursor,
        res.progress_scope,
        ws,
        res.items_processed,
        delay,
        idle_blocking,
        already_term,
        skip,
        None,
        proof,
        None,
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
        res.retry_after_seconds,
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
    exp_cursor = {"stage": exp_phase, "fences_pushed": False, "remaining_dirs": []}
    return (
        latest.state == exp_state
        and latest.phase == exp_phase
        and latest.cursor_digest.value == _storage.canonical_json_digest(exp_cursor)
    )


def _commit_expected_key(
    ctx: RunnerContext,
    record: project.ObligationRecord,
    recorded_acks: tuple[LocalCleanupAckEvidence, ...],
) -> ObligationKey:
    """Refresh ``expected_key`` iff ``latest`` matches our exact persisted acks."""
    if not recorded_acks or record.obligation_kind != "task_cleanup":
        return record.key
    exact_acks = {ev.machine_name.value: ev for ev in recorded_acks}
    if len(exact_acks) != len(recorded_acks):
        return record.key
    latest = ctx.reader.read_obligation_item(record.obligation_id, ensure_durable=True)
    if latest is None or not _expected_ack_payload_match(record, latest, exact_acks):
        return record.key
    return latest.key


def _conflict_report(
    tail: OutboxTailProof,
    expected_key: ObligationKey,
    *,
    obligation_kind: str | None = None,
) -> ObligationStepReport:
    return ObligationStepReport(
        obligation_id=expected_key.obligation_id,
        progress_scope=ProgressScope.NONE,
        wait_scope=WaitScope.NONE,
        tail_proof=tail,
        expected_key=expected_key,
        obligation_kind=obligation_kind,
        reason=project.project_reason(project.ProjectReasonCode.OBLIGATION_CONFLICT),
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
    ) -> OutboxTailProof:
        _assert_stacks_empty(ctx)
        deferrals = _local_blocker_deferrals(snapshot, now_dt)
        proof = ctx.store.confirm_outbox_tail(
            now_utc=now_dt,
            checked_slot=checked_slot,
            local_deferrals=deferrals,
            local_machine_name=ctx.local_machine_name,
        )
        _assert_stacks_empty(ctx)
        return proof

    def probe_outbox_tail(self, ctx: RunnerContext) -> OutboxTailProof:
        """Read-only tail probe returning the sealed ``project.OutboxTailProof``."""
        if type(ctx) is not RunnerContext:
            raise kernel.ValidationError("invalid_runner_context", "ctx must be a RunnerContext.")
        _assert_stacks_empty(ctx)
        now_dt = _require_now_utc(ctx)
        elig_store = self._resolve_elig(ctx)
        snap = None if elig_store is None else elig_store.read_local_eligibility_view()
        return self._probe_tail(ctx, now_dt, checked_slot=None, snapshot=snap)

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
    ) -> LocalEligibilitySnapshot | None:
        if elig_store is None or snap is None:
            return snap
        _assert_stacks_empty(ctx)
        kwargs: dict[str, Any] = {
            "obligation_id": record.obligation_id.value,
            "now_utc": now_dt,
            "expected_merge_seq": snap.merge_seq,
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
    ) -> ObligationStepReport:
        """Advance at most one obligation via the strict 4-phase unlocked-Phase-2 protocol."""
        acks = _validate_inputs(ctx, budget, actor, expected_key, completed_local_acks)
        _assert_stacks_empty(ctx)
        now_dt = _require_now_utc(ctx)
        elig_store = self._resolve_elig(ctx)
        elig_snap = None if elig_store is None else elig_store.read_local_eligibility_view()
        _assert_stacks_empty(ctx)

        entry_res = budget.reserve(max_operations=1, allow_first_overrun=False)
        if entry_res is None:
            tail = self._probe_tail(ctx, now_dt, checked_slot=None, snapshot=elig_snap)
            return ObligationStepReport(
                obligation_id=None if expected_key is None else expected_key.obligation_id,
                progress_scope=ProgressScope.NONE,
                wait_scope=WaitScope.BUDGET_EXHAUSTED,
                tail_proof=_blocking_tail(tail, kernel.ReasonRef("projections", "budget_exhausted")),
                next_due_at=_due_at(now_dt, 1.0),
                expected_key=expected_key,
            )

        # Phase 1: Read-only selection under 10(SH) -> OBLIGATIONS(70, SH), released immediately.
        try:
            sel = ctx.store.select_due_obligation(
                now_utc=now_dt,
                local_deferrals={} if elig_snap is None else elig_snap.active_deferrals(now_dt),
                local_order=None if elig_snap is None else elig_snap.project_local_order(),
                draining_only=ctx.draining_only,
                target_obligation_id=None if expected_key is None else expected_key.obligation_id,
            )
        finally:
            entry_res.commit(actual_operations=1)
        _assert_stacks_empty(ctx)

        if sel.status == "empty":
            tail = self._probe_tail(ctx, now_dt, checked_slot=None, snapshot=elig_snap)
            if expected_key is not None:
                return _conflict_report(tail, expected_key)
            drained = (not tail.more) and (not tail.idle_blocking) and tail.confirmed_global_empty
            scope = ProgressScope.OUTBOX_DRAINED if drained else ProgressScope.NONE
            return ObligationStepReport(None, scope, WaitScope.NONE, tail)

        if sel.status == "deferred_only":
            if expected_key is not None:
                item = ctx.reader.read_obligation_item(expected_key.obligation_id, ensure_durable=False)
                if item is None or item.state in _TERMINAL_STATES or not _key_matches(expected_key, item):
                    tail = self._probe_tail(ctx, now_dt, checked_slot=None, snapshot=elig_snap)
                    return _conflict_report(
                        tail, expected_key, obligation_kind=None if item is None else item.obligation_kind
                    )
            tail = self._probe_tail(ctx, now_dt, checked_slot=None, snapshot=elig_snap)
            ws = WaitScope.PEER_LOCAL if ((not tail.more) and (not tail.idle_blocking)) else WaitScope.RETRY_BACKOFF
            return ObligationStepReport(
                obligation_id=None if expected_key is None else expected_key.obligation_id,
                progress_scope=ProgressScope.NONE,
                wait_scope=ws,
                tail_proof=tail,
                next_due_at=sel.next_due_at,
                expected_key=expected_key,
            )

        record = sel.record
        assert record is not None
        if expected_key is not None and not _key_matches(expected_key, record):
            tail = self._probe_tail(ctx, now_dt, checked_slot=None, snapshot=elig_snap)
            return _conflict_report(tail, expected_key, obligation_kind=record.obligation_kind)
        if acks and record.obligation_kind != "task_cleanup" and expected_key is not None:
            raise kernel.ValidationError("cleanup_ack_kind_mismatch", f"Got {record.obligation_kind!r}.")
        _validate_actor_for_record(actor, record)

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

        next_due = _due_at(now_dt, phase2.retry_after_seconds)
        progress_scope, reason, commit_status = phase2.progress_scope, phase2.reason, "skipped"
        checked_slot: ObligationKey | None = None
        became_terminal = phase2.already_terminal or phase2.next_state in _TERMINAL_STATES

        # Phase 3: CAS commit under 10(SH) -> OBLIGATIONS(70, EX).
        intent = phase2.local_cleanup_intent
        cas_failed = False
        if not phase2.skip_shared_commit:
            commit_key = _commit_expected_key(ctx, record, phase2.recorded_local_acks)
            retries = record.retry_count + int(phase2.wait_scope in _RETRY_INC_WAITS)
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
            outcome = ctx.store.commit_obligation_step(req, actor=actor, fence=ctx.mutation_fence)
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
        elif record.state in _ACTIVE_STATES and not phase2.already_terminal:
            if intent is not None:
                live = ctx.reader.read_obligation_item(record.obligation_id, ensure_durable=False)
                if live is None or live.state in _TERMINAL_STATES or not _key_matches(record.key, live):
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
            updated_snap = self._merge_elig(
                ctx, elig_store, elig_snap, record, phase2, now_dt=now_dt, became_terminal=became_terminal
            )
        tail = self._probe_tail(ctx, now_dt, checked_slot=checked_slot, snapshot=updated_snap)
        if commit_status == "unknown" or phase2.wait_scope in {WaitScope.BUDGET_EXHAUSTED, WaitScope.LOCK_CONTENDED}:
            tail = _blocking_tail(tail, reason)
        if became_terminal and tail.confirmed_global_empty and (not tail.more) and (not tail.idle_blocking):
            progress_scope = ProgressScope.OUTBOX_DRAINED

        return ObligationStepReport(
            obligation_id=record.obligation_id,
            progress_scope=progress_scope,
            wait_scope=WaitScope.NONE if cas_failed else phase2.wait_scope,
            tail_proof=tail,
            next_cursor=None if cas_failed else _cursor_str(phase2.next_cursor),
            next_due_at=None if (became_terminal or cas_failed) else next_due,
            local_cleanup_intent=intent,
            expected_key=record.key,
            obligation_kind=record.obligation_kind,
            reason=reason,
            items_processed=0 if cas_failed else phase2.items_processed,
        )


__all__ = ("ObligationRunner",)
