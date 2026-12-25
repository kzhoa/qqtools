"""Integration tests for W4-B: 4-phase unified WorkBudget (N05) and shared retry backoff (D16)."""

from __future__ import annotations

import concurrent.futures
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.projections import runner
from qqtools.plugins.qexp.projections.runner import engine as runner_engine
from qqtools.plugins.qexp.projections.runner.handlers_workloads import WorkloadStepResult
from qqtools.plugins.qexp.projections.runner.local_eligibility import (
    LOCAL_BLOCKER_RECHECK_SECONDS,
    PEER_LOCAL_RECHECK_SECONDS,
    LocalEligibilityStore,
)

_T0 = datetime(2026, 12, 24, 14, 0, 0, tzinfo=timezone.utc)
_PROJECT_ID = kernel.ProjectId("proj-w4b-retry-budget")
_MACHINE_A = kernel.MachineName("gpu-a")
_RUNTIME_A = kernel.RuntimeId("a" * 64)
_REG_GEN_A = kernel.Incarnation("b" * 32)
_HOST_A = kernel.HostId("host-a")
_GROUP = kernel.GroupName("grp-w4b")
_CLI = kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=_MACHINE_A)
_AGENT = kernel.VerifiedActor(
    principal=kernel.PrincipalKind.LIVE_AGENT,
    machine_name=_MACHINE_A,
    capabilities=kernel.effective_capabilities(kernel.PrincipalKind.LIVE_AGENT),
    runtime_id=_RUNTIME_A,
    executor_epoch=kernel.Epoch(1),
    registration_generation=_REG_GEN_A,
)


def _ts(offset_seconds: float = 0.0) -> datetime:
    return _T0 + timedelta(seconds=offset_seconds)


def _budget(
    *,
    items_limit: int = 64,
    operations_limit: int = 512,
    bytes_limit: int = 4 * 1024 * 1024,
    soft_deadline_ms: int = 5000,
) -> kernel.WorkBudget:
    return kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=items_limit,
            operations_limit=operations_limit,
            bytes_limit=bytes_limit,
            soft_deadline_ms=soft_deadline_ms,
            initial_batch_size=min(4, items_limit),
        ),
        clock_ns=time.monotonic_ns,
    )


def _make_env(
    tmp_path: Path,
    *,
    now_dt: datetime = _T0,
    with_eligibility: bool = False,
) -> tuple[project.ProjectStore, runner.RunnerContext, project.ObligationStore, LocalEligibilityStore | None]:
    root = tmp_path / "shared" / ".qexp"
    durable = storage.DurableStore()
    store = project.ProjectStore(root, storage=durable, require_class_a_for_multiwriter=False)
    store.initialize_project(actor=_CLI, project_id=_PROJECT_ID, updated_at=now_dt)
    store.register_machine(
        project.RegisterMachineRequest(
            machine_name=_MACHINE_A,
            runtime_id=_RUNTIME_A,
            shared_root=root,
            host_id=_HOST_A,
            registration_generation=_REG_GEN_A,
            now_utc=now_dt,
        ),
        actor=_CLI,
    )
    obl_store = project.ObligationStore(store.layout, storage=durable, locks=store.locks)
    elig_path: Path | None = None
    elig_store: LocalEligibilityStore | None = None
    if with_eligibility:
        elig_root = tmp_path / "local"
        elig_path = elig_root / "maintenance-cursors" / f"outbox-eligibility-{_PROJECT_ID.value}.json"
        elig_store = LocalEligibilityStore(
            elig_root,
            project_key=_PROJECT_ID.value,
            file_path=elig_path,
        )
    ctx = runner.RunnerContext(
        project_id=_PROJECT_ID,
        layout=store.layout,
        local_machine_name=_MACHINE_A,
        store=store,
        reader=store.reader,
        now_utc=lambda: now_dt,
        local_eligibility_path=elig_path,
        locks=None,
    )
    return store, ctx, obl_store, elig_store


def _enqueue_submission_obl(
    obl_store: project.ObligationStore,
    obl_id: str,
    *,
    target_id: str = "sub-1",
    phase: str = "init",
    cursor: dict[str, Any] | None = None,
    due_at: datetime = _T0,
) -> project.ObligationRecord:
    oid = kernel.OperationId(obl_id)
    out = obl_store.enqueue_obligation(
        obligation_id=oid,
        obligation_kind="submission_finalize",
        target_id=target_id,
        tx_id=kernel.TxId(f"tx-enq-{obl_id}"),
        actor=_CLI,
        phase=phase,
        cursor={} if cursor is None else cursor,
        due_at=due_at,
        created_at=_T0,
    )
    assert out.status == "committed" and out.record is not None
    return out.record


def _wl_result(
    rec: project.ObligationRecord,
    *,
    status: str = "waiting",
    completed: bool = False,
    next_phase: str | None = None,
    next_cursor: dict[str, Any] | None = None,
    progress_scope: runner.ProgressScope = runner.ProgressScope.NONE,
    wait_scope: runner.WaitScope = runner.WaitScope.NONE,
    items_processed: int = 0,
    idle_blocking: bool = True,
    retry_after_seconds: int | None = None,
    retirement_proof: dict[str, Any] | None = None,
) -> WorkloadStepResult:
    return WorkloadStepResult(
        obligation_id=rec.obligation_id,
        obligation_kind="submission_finalize",
        status=status,  # type: ignore[arg-type]
        progress_scope=progress_scope,
        wait_scope=wait_scope,
        completed=completed,
        next_phase=rec.phase if next_phase is None else next_phase,
        next_cursor=dict(rec.cursor) if next_cursor is None else next_cursor,
        items_processed=items_processed,
        idle_blocking=idle_blocking,
        retry_after_seconds=retry_after_seconds,
        retirement_proof=retirement_proof,
    )


# ---------------------------------------------------------------------------
# D16: Pure backoff curve & deterministic jitter
# ---------------------------------------------------------------------------


def test_shared_retry_backoff_curve_jitter_and_cap() -> None:
    oid = kernel.OperationId("obl-backoff-curve-001")
    rev = kernel.Revision(3)

    expected_bases = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 60.0, 60.0, 60.0]
    for k, base in enumerate(expected_bases):
        delay = runner_engine.compute_shared_retry_delay(k, oid, rev)
        assert 0.8 * base <= delay <= base, f"k={k}: delay={delay} not in [{0.8 * base}, {base}]"
        # Pure deterministic: repeated evaluation returns identical float.
        assert runner_engine.compute_shared_retry_delay(k, oid, rev) == delay

    # Extremely large retry_count must stay capped at 60s without OverflowError.
    huge_delay = runner_engine.compute_shared_retry_delay(100, oid, rev)
    assert 48.0 <= huge_delay <= 60.0

    # Two independent revisions produce valid jitter within [0.8 * base, base].
    d_rev1 = runner_engine.compute_shared_retry_delay(2, oid, kernel.Revision(1))
    d_rev2 = runner_engine.compute_shared_retry_delay(2, oid, kernel.Revision(2))
    assert 3.2 <= d_rev1 <= 4.0
    assert 3.2 <= d_rev2 <= 4.0


def test_two_independent_runners_compute_identical_due_at(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store_a, ctx_a, obl_a, _ = _make_env(tmp_path / "a", now_dt=_T0)
    store_b, ctx_b, obl_b, _ = _make_env(tmp_path / "b", now_dt=_T0)

    oid = "obl-deterministic-dual"
    _enqueue_submission_obl(obl_a, oid)
    _enqueue_submission_obl(obl_b, oid)

    def _fake_wait(_ctx: runner.RunnerContext, rec: project.ObligationRecord, _b: runner.WorkBudget, **_kw: Any):
        return _wl_result(
            rec,
            status="waiting",
            progress_scope=runner.ProgressScope.NONE,
            wait_scope=runner.WaitScope.SHARED,
            retry_after_seconds=None,  # W4-C compatibility: handler supplies None
        )

    monkeypatch.setattr(runner_engine, "handle_submission_finalize", _fake_wait)
    eng_a = runner.ObligationRunner()
    eng_b = runner.ObligationRunner()

    rep_a = eng_a.advance_step(ctx_a, _budget(), actor=_CLI)
    rep_b = eng_b.advance_step(ctx_b, _budget(), actor=_CLI)

    assert rep_a.next_due_at is not None
    assert rep_a.next_due_at == rep_b.next_due_at
    rec_a = obl_a.read_obligation_item(kernel.OperationId(oid), ensure_durable=True)
    rec_b = obl_b.read_obligation_item(kernel.OperationId(oid), ensure_durable=True)
    assert rec_a is not None and rec_b is not None
    assert rec_a.due_at == rec_b.due_at
    assert rec_a.retry_count == 1
    assert rec_b.retry_count == 1
    assert store_a is not None and store_b is not None


# ---------------------------------------------------------------------------
# D16: Runner settlement retry_count rules & local deferral isolation
# ---------------------------------------------------------------------------


def test_shared_retry_increments_and_resets_on_progress_no_sidecar(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, ctx, obl_store, elig_store = _make_env(tmp_path, with_eligibility=True)
    oid = kernel.OperationId("obl-retry-seq-001")
    _enqueue_submission_obl(obl_store, oid.value)

    mode = {"kind": "wait", "cursor": {}, "progress": runner.ProgressScope.NONE}

    def _fake_handler(_ctx: runner.RunnerContext, rec: project.ObligationRecord, _b: runner.WorkBudget, **_kw: Any):
        if mode["kind"] == "wait":
            return _wl_result(
                rec,
                status="waiting",
                progress_scope=runner.ProgressScope.NONE,
                wait_scope=runner.WaitScope.RETRY_BACKOFF,
                retry_after_seconds=999,  # Must be ignored by ObligationRunner!
            )
        return _wl_result(
            rec,
            status="waiting",
            next_cursor=dict(mode["cursor"]),
            progress_scope=mode["progress"],
            wait_scope=runner.WaitScope.SHARED,
            retry_after_seconds=None,
        )

    monkeypatch.setattr(runner_engine, "handle_submission_finalize", _fake_handler)
    eng = runner.ObligationRunner(local_eligibility_store=elig_store)

    now = _T0
    delays: list[float] = []
    for expected_retries in range(1, 5):
        local_now = now
        step_ctx = runner.RunnerContext(
            project_id=ctx.project_id,
            layout=ctx.layout,
            local_machine_name=ctx.local_machine_name,
            store=store,
            reader=store.reader,
            now_utc=lambda t=local_now: t,
            local_eligibility_path=ctx.local_eligibility_path,
        )
        rep = eng.advance_step(step_ctx, _budget(), actor=_CLI)
        rec = obl_store.read_obligation_item(oid, ensure_durable=True)
        assert rec is not None
        assert rec.retry_count == expected_retries
        assert rep.next_due_at is not None
        due_dt = kernel.parse_utc_strict(rep.next_due_at)
        delay = (due_dt - local_now).total_seconds()
        base = min(60.0, float(2 ** (expected_retries - 1)))
        assert 0.8 * base <= delay <= base
        delays.append(delay)
        now = due_dt + timedelta(seconds=0.5)

    # Now make real shared progress -> retry_count MUST reset to 0!
    mode["kind"] = "progress"
    mode["cursor"] = {"step": 1}
    mode["progress"] = runner.ProgressScope.SHARED
    prog_now = now
    prog_ctx = runner.RunnerContext(
        project_id=ctx.project_id,
        layout=ctx.layout,
        local_machine_name=ctx.local_machine_name,
        store=store,
        reader=store.reader,
        now_utc=lambda t=prog_now: t,
        local_eligibility_path=ctx.local_eligibility_path,
    )
    rep_prog = eng.advance_step(prog_ctx, _budget(), actor=_CLI)
    rec_after = obl_store.read_obligation_item(oid, ensure_durable=True)
    assert rec_after is not None
    assert rec_after.retry_count == 0
    assert rep_prog.next_due_at is not None
    prog_delay = (kernel.parse_utc_strict(rep_prog.next_due_at) - prog_now).total_seconds()
    assert 0.8 <= prog_delay <= 1.0

    # No retry sidecar files created under shared or local roots.
    all_files = [p.name for p in tmp_path.rglob("*") if p.is_file() and not p.name.startswith("outbox-eligibility-")]
    assert not any("retry" in name.lower() for name in all_files), f"Unexpected retry sidecar: {all_files}"


@pytest.mark.parametrize(
    "wait_scope,expected_delay",
    [
        (runner.WaitScope.PEER_LOCAL, PEER_LOCAL_RECHECK_SECONDS),
        (runner.WaitScope.LOCAL_BLOCKER, LOCAL_BLOCKER_RECHECK_SECONDS),
    ],
)
def test_local_deferrals_keep_fixed_delays_and_never_bump_shared_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wait_scope: runner.WaitScope,
    expected_delay: float,
) -> None:
    _store, ctx, obl_store, elig_store = _make_env(tmp_path, with_eligibility=True)
    oid = kernel.OperationId(f"obl-local-{wait_scope.value}")
    _enqueue_submission_obl(obl_store, oid.value)

    def _fake_local(_ctx: runner.RunnerContext, rec: project.ObligationRecord, _b: runner.WorkBudget, **_kw: Any):
        return _wl_result(
            rec,
            status="waiting",
            progress_scope=runner.ProgressScope.NONE,
            wait_scope=wait_scope,
            idle_blocking=(wait_scope is runner.WaitScope.LOCAL_BLOCKER),
            retry_after_seconds=999,  # Must be ignored
        )

    monkeypatch.setattr(runner_engine, "handle_submission_finalize", _fake_local)
    eng = runner.ObligationRunner(local_eligibility_store=elig_store)
    rep = eng.advance_step(ctx, _budget(), actor=_CLI)

    rec = obl_store.read_obligation_item(oid, ensure_durable=True)
    assert rec is not None
    assert rec.retry_count == 0
    assert rep.next_due_at is not None
    assert (kernel.parse_utc_strict(rep.next_due_at) - _T0).total_seconds() == pytest.approx(expected_delay)
    assert elig_store is not None
    snap = elig_store.read_local_eligibility_view()
    assert oid.value in snap.entries
    entry_delay = (kernel.parse_utc_strict(snap.entries[oid.value].defer_until) - _T0).total_seconds()
    assert entry_delay == pytest.approx(expected_delay)


@pytest.mark.parametrize(
    "wait_scope",
    [
        runner.WaitScope.BUDGET_EXHAUSTED,
        runner.WaitScope.LOCK_CONTENDED,
        runner.WaitScope.DRAINING_ONLY,
    ],
)
def test_skip_waits_never_increment_retry_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    wait_scope: runner.WaitScope,
) -> None:
    _store, ctx, obl_store, _ = _make_env(tmp_path)
    oid = kernel.OperationId(f"obl-skip-{wait_scope.value}")
    _enqueue_submission_obl(obl_store, oid.value)

    def _fake_skip(_ctx: runner.RunnerContext, rec: project.ObligationRecord, _b: runner.WorkBudget, **_kw: Any):
        return _wl_result(
            rec,
            status="waiting",
            progress_scope=runner.ProgressScope.NONE,
            wait_scope=wait_scope,
            retry_after_seconds=999,
        )

    monkeypatch.setattr(runner_engine, "handle_submission_finalize", _fake_skip)
    eng = runner.ObligationRunner()
    rep = eng.advance_step(ctx, _budget(), actor=_CLI)
    rec = obl_store.read_obligation_item(oid, ensure_durable=True)
    assert rec is not None
    assert rec.retry_count == 0
    assert rep.wait_scope is wait_scope


# ---------------------------------------------------------------------------
# N05: 4-phase unified WorkBudget accounting & exhaustion
# ---------------------------------------------------------------------------


def test_four_phase_unified_budget_counts_real_ops_and_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _store, ctx, obl_store, elig_store = _make_env(tmp_path, with_eligibility=True)
    oid = kernel.OperationId("obl-budget-count-001")
    _enqueue_submission_obl(obl_store, oid.value)

    def _fake_complete(_ctx: runner.RunnerContext, rec: project.ObligationRecord, _b: runner.WorkBudget, **_kw: Any):
        return _wl_result(
            rec,
            status="completed",
            completed=True,
            next_phase="done",
            next_cursor={"done": True},
            progress_scope=runner.ProgressScope.OBLIGATION_COMPLETE,
            wait_scope=runner.WaitScope.NONE,
            items_processed=1,
            idle_blocking=False,
            retirement_proof={"status": "completed"},
        )

    monkeypatch.setattr(runner_engine, "handle_submission_finalize", _fake_complete)
    budget = _budget(operations_limit=256, bytes_limit=4 * 1024 * 1024)
    eng = runner.ObligationRunner(local_eligibility_store=elig_store)
    rep = eng.advance_step(ctx, budget, actor=_CLI)

    snap = budget.snapshot()
    assert rep.progress_scope is runner.ProgressScope.OUTBOX_DRAINED
    # Real ops span Phase 1 (outbox + pending-sync + item), Phase 3 (atomic pair + archive), Phase 4 (elig + tail).
    assert snap.operations_consumed >= 8
    assert snap.bytes_consumed > 0
    assert snap.operations_reserved == 0
    assert snap.bytes_reserved == 0


def test_multipage_outbox_selection_and_tail_consume_real_budget(tmp_path: Path) -> None:
    _store, ctx, obl_store, _ = _make_env(tmp_path)
    # 70 obligations span 2 outbox pages (64 + 6).
    for i in range(70):
        _enqueue_submission_obl(
            obl_store,
            f"obl-mp-{i:03d}",
            target_id=f"sub-mp-{i:03d}",
            due_at=_ts(600),  # All deferred so advance_step runs Phase 1 + Phase 4 tail proof.
        )

    tight = _budget(operations_limit=2, bytes_limit=4 * 1024 * 1024)
    eng = runner.ObligationRunner()
    rep_exhausted = eng.advance_step(ctx, tight, actor=_CLI)
    assert rep_exhausted.wait_scope is runner.WaitScope.BUDGET_EXHAUSTED
    assert rep_exhausted.tail_proof.more is True
    assert rep_exhausted.tail_proof.idle_blocking is True
    assert rep_exhausted.tail_proof.confirmed_global_empty is False
    assert tight.snapshot().operations_consumed >= 2

    generous = _budget(operations_limit=128, bytes_limit=4 * 1024 * 1024)
    rep_ok = eng.advance_step(ctx, generous, actor=_CLI)
    assert rep_ok.wait_scope is runner.WaitScope.RETRY_BACKOFF
    # Outbox read + pending-sync + 2 pages (select) + outbox + pending-sync + 2 pages + outbox + pending-sync (tail).
    assert generous.snapshot().operations_consumed >= 8
    assert generous.snapshot().bytes_consumed > 0


def test_budget_exhaustion_in_phase3_never_increments_retry_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _store, ctx, obl_store, elig_store = _make_env(tmp_path, with_eligibility=True)
    oid = kernel.OperationId("obl-p3-exhaust")
    _enqueue_submission_obl(obl_store, oid.value)

    phase2_ran = {"count": 0}

    def _fake_wait(_ctx: runner.RunnerContext, rec: project.ObligationRecord, b: runner.WorkBudget, **_kw: Any):
        phase2_ran["count"] += 1
        # Consume almost all ops so Phase 3 cannot reserve its atomic pair.
        remaining = b.policy.operations_limit - b.snapshot().operations_consumed - b.snapshot().operations_reserved
        if remaining > 1:
            b.charge_unreserved(operations=remaining - 1, bytes_amount=0)
        return _wl_result(
            rec,
            status="waiting",
            progress_scope=runner.ProgressScope.NONE,
            wait_scope=runner.WaitScope.SHARED,
        )

    monkeypatch.setattr(runner_engine, "handle_submission_finalize", _fake_wait)
    budget = _budget(operations_limit=32, bytes_limit=4 * 1024 * 1024)
    eng = runner.ObligationRunner(local_eligibility_store=elig_store)
    rep = eng.advance_step(ctx, budget, actor=_CLI)

    assert phase2_ran["count"] == 1
    assert rep.wait_scope is runner.WaitScope.BUDGET_EXHAUSTED
    assert rep.tail_proof.more is True
    assert rep.tail_proof.idle_blocking is True
    rec = obl_store.read_obligation_item(oid, ensure_durable=True)
    assert rec is not None
    assert rec.retry_count == 0


def test_budget_exhaustion_in_phase4_tail_returns_blocking_proof(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _store, ctx, obl_store, _ = _make_env(tmp_path)
    oid = kernel.OperationId("obl-p4-exhaust")
    _enqueue_submission_obl(obl_store, oid.value)

    orig_confirm = ctx.store.confirm_outbox_tail

    def _tight_confirm(*args: Any, **kwargs: Any):
        # Exhaust remaining budget right before Phase-4 tail proof executes.
        b = kwargs.get("budget")
        assert b is not None
        rem = b.policy.operations_limit - b.snapshot().operations_consumed - b.snapshot().operations_reserved
        if rem > 0:
            b.charge_unreserved(operations=rem, bytes_amount=0)
        return orig_confirm(*args, **kwargs)

    def _fake_wait(_ctx: runner.RunnerContext, rec: project.ObligationRecord, _b: runner.WorkBudget, **_kw: Any):
        return _wl_result(
            rec,
            status="waiting",
            progress_scope=runner.ProgressScope.NONE,
            wait_scope=runner.WaitScope.SHARED,
        )

    monkeypatch.setattr(runner_engine, "handle_submission_finalize", _fake_wait)
    monkeypatch.setattr(ctx.store, "confirm_outbox_tail", _tight_confirm)

    budget = _budget(operations_limit=64, bytes_limit=4 * 1024 * 1024)
    eng = runner.ObligationRunner()
    rep = eng.advance_step(ctx, budget, actor=_CLI)

    assert rep.tail_proof.more is True
    assert rep.tail_proof.idle_blocking is True
    assert rep.tail_proof.confirmed_global_empty is False
    assert rep.tail_proof.budget_exhausted is True
    assert rep.wait_scope is runner.WaitScope.BUDGET_EXHAUSTED


def test_items_only_settlement_respects_linked_parent_budget_limits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _store, ctx, obl_store, elig_store = _make_env(tmp_path, with_eligibility=True)
    oid = kernel.OperationId("obl-parent-subbudget")
    _enqueue_submission_obl(obl_store, oid.value)

    # Parent has tight ops limit; child consumes its full items_limit=1 while parent still has items left.
    parent = _budget(items_limit=4, operations_limit=8, bytes_limit=4 * 1024 * 1024)
    child = parent.sub_budget(items_limit=1, operations_limit=8, bytes_limit=4 * 1024 * 1024)

    def _fake_consume_item(_ctx: runner.RunnerContext, rec: project.ObligationRecord, b: runner.WorkBudget, **_kw: Any):
        b.consume_item()
        return _wl_result(
            rec,
            status="waiting",
            next_cursor={"step": 1},
            progress_scope=runner.ProgressScope.SHARED,
            wait_scope=runner.WaitScope.SHARED,
            items_processed=1,
        )

    monkeypatch.setattr(runner_engine, "handle_submission_finalize", _fake_consume_item)
    eng = runner.ObligationRunner(local_eligibility_store=elig_store)
    rep = eng.advance_step(ctx, child, actor=_CLI)
    # Must NOT raise InvariantViolationError; must cleanly return BUDGET_EXHAUSTED when parent ops cannot admit commit.
    assert rep.wait_scope is runner.WaitScope.BUDGET_EXHAUSTED
    assert rep.tail_proof.more is True
    assert rep.tail_proof.idle_blocking is True
    assert parent.snapshot().operations_consumed <= parent.policy.operations_limit

    # Also verify expired parent deadline blocks settlement before any write.
    now_ns = [1_000_000_000]
    exp_parent = kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=2,
            operations_limit=256,
            bytes_limit=4 * 1024 * 1024,
            soft_deadline_ms=10,
            initial_batch_size=1,
        ),
        clock_ns=lambda: now_ns[0],
    )
    exp_child = exp_parent.sub_budget(items_limit=1, operations_limit=256, bytes_limit=4 * 1024 * 1024)
    exp_child.consume_item()
    now_ns[0] += 50_000_000  # expire parent deadline
    rep_exp = eng.advance_step(ctx, exp_child, actor=_CLI)
    assert rep_exp.wait_scope is runner.WaitScope.BUDGET_EXHAUSTED
    assert exp_parent.snapshot().operations_consumed == 0


def test_cursor_rollback_with_progress_none_preserves_and_increments_retry_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, ctx, obl_store, _ = _make_env(tmp_path)
    oid = kernel.OperationId("obl-rollback-retry")
    rec0 = _enqueue_submission_obl(obl_store, oid.value, phase="rebuilding", cursor={"rb": {"offset": 5}})

    # Seed nonzero retry_count=2 via commit.
    seed = obl_store.commit_obligation_step(
        project.CommitObligationStepRequest(
            expected_key=rec0.key,
            tx_id=kernel.TxId("tx-seed-retry"),
            next_state="WAITING",
            next_phase="rebuilding",
            next_cursor={"rb": {"offset": 5}},
            next_due_at=kernel.format_utc_seconds(_T0),
            retry_count=2,
            idle_blocking=True,
            wait_scope=runner.WaitScope.RETRY_BACKOFF,
            updated_at=_T0,
        ),
        actor=_CLI,
    )
    assert seed.status == "committed" and seed.record is not None and seed.record.retry_count == 2

    # Rollback phase & clear cursor with ProgressScope.NONE -> MUST increment retry_count (2 -> 3), NOT reset to 0!
    def _fake_rollback(_ctx: runner.RunnerContext, rec: project.ObligationRecord, _b: runner.WorkBudget, **_kw: Any):
        return _wl_result(
            rec,
            status="waiting",
            next_phase="reconciling",
            next_cursor={},
            progress_scope=runner.ProgressScope.NONE,
            wait_scope=runner.WaitScope.RETRY_BACKOFF,
        )

    monkeypatch.setattr(runner_engine, "handle_submission_finalize", _fake_rollback)
    eng = runner.ObligationRunner()
    eng.advance_step(ctx, _budget(), actor=_CLI)
    after_rb = obl_store.read_obligation_item(oid, ensure_durable=True)
    assert after_rb is not None
    assert after_rb.phase == "reconciling"
    assert after_rb.retry_count == 3

    # Skip-wait scopes starting from nonzero retry_count=3 must NOT alter retry_count.
    for ws in (runner.WaitScope.BUDGET_EXHAUSTED, runner.WaitScope.LOCK_CONTENDED, runner.WaitScope.DRAINING_ONLY):
        monkeypatch.setattr(
            runner_engine,
            "handle_submission_finalize",
            lambda _c, r, _b, _ws=ws, **_kw: _wl_result(
                r, status="waiting", progress_scope=runner.ProgressScope.NONE, wait_scope=_ws
            ),
        )
        step_ctx = runner.RunnerContext(
            project_id=ctx.project_id,
            layout=ctx.layout,
            local_machine_name=ctx.local_machine_name,
            store=store,
            reader=store.reader,
            now_utc=lambda: _ts(60),
        )
        eng.advance_step(step_ctx, _budget(), actor=_CLI)
        rec_cur = obl_store.read_obligation_item(oid, ensure_durable=True)
        assert rec_cur is not None and rec_cur.retry_count == 3


def test_missing_local_eligibility_file_is_metered(tmp_path: Path) -> None:
    elig_root = tmp_path / "missing-elig"
    elig_path = elig_root / "maintenance-cursors" / f"outbox-eligibility-{_PROJECT_ID.value}.json"
    elig_store = LocalEligibilityStore(elig_root, project_key=_PROJECT_ID.value, file_path=elig_path)
    # Write lock file so shared lock acquires without missing short-circuit, while snapshot JSON stays absent.
    lock_path = Path(elig_store.lock_key.canonical_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.touch()

    b = _budget(operations_limit=1, bytes_limit=1024)
    snap = elig_store.read_local_eligibility_view(budget=b)
    assert snap.merge_seq == 0
    assert b.snapshot().operations_consumed == 1

    # Second read on now-exhausted budget must fail closed without performing an unmetered stat.
    with pytest.raises(kernel.FailClosedError, match="WorkBudget exhausted"):
        elig_store.read_local_eligibility_view(budget=b)


def test_deferred_expected_key_read_exhaustion_reports_budget_exhausted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _store, ctx, obl_store, _ = _make_env(tmp_path)
    rec = _enqueue_submission_obl(obl_store, "obl-deferred-key-exhaust", due_at=_ts(600))
    orig_select = ctx.store.select_due_obligation

    def _select_then_exhaust(*args: Any, **kwargs: Any):
        sel = orig_select(*args, **kwargs)
        b = kwargs["budget"]
        rem = b.policy.operations_limit - b.snapshot().operations_consumed - b.snapshot().operations_reserved
        if rem > 0:
            b.charge_unreserved(operations=rem, bytes_amount=0)
        return sel

    monkeypatch.setattr(ctx.store, "select_due_obligation", _select_then_exhaust)
    eng = runner.ObligationRunner()
    rep = eng.advance_step(ctx, _budget(operations_limit=16), actor=_CLI, expected_key=rec.key)
    assert rep.wait_scope is runner.WaitScope.BUDGET_EXHAUSTED
    assert rep.tail_proof.more is True
    assert rep.tail_proof.idle_blocking is True


def test_terminal_tail_only_exhaustion_reports_budget_exhausted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _store, ctx, obl_store, _ = _make_env(tmp_path)
    oid = kernel.OperationId("obl-term-tail-exhaust")
    _enqueue_submission_obl(obl_store, oid.value)

    orig_confirm = ctx.store.confirm_outbox_tail

    def _exhaust_before_tail(*args: Any, **kwargs: Any):
        b = kwargs["budget"]
        rem = b.policy.operations_limit - b.snapshot().operations_consumed - b.snapshot().operations_reserved
        if rem > 0:
            b.charge_unreserved(operations=rem, bytes_amount=0)
        return orig_confirm(*args, **kwargs)

    def _fake_complete(_ctx: runner.RunnerContext, rec: project.ObligationRecord, _b: runner.WorkBudget, **_kw: Any):
        return _wl_result(
            rec,
            status="completed",
            completed=True,
            next_phase="done",
            next_cursor={"done": True},
            progress_scope=runner.ProgressScope.OBLIGATION_COMPLETE,
            wait_scope=runner.WaitScope.NONE,
            items_processed=1,
            idle_blocking=False,
            retirement_proof={"status": "completed"},
        )

    monkeypatch.setattr(runner_engine, "handle_submission_finalize", _fake_complete)
    monkeypatch.setattr(ctx.store, "confirm_outbox_tail", _exhaust_before_tail)
    eng = runner.ObligationRunner()
    rep = eng.advance_step(ctx, _budget(operations_limit=64), actor=_CLI)
    assert rep.progress_scope is runner.ProgressScope.OBLIGATION_COMPLETE
    assert rep.wait_scope is runner.WaitScope.BUDGET_EXHAUSTED
    assert rep.tail_proof.budget_exhausted is True
    assert rep.tail_proof.more is True
    assert rep.tail_proof.idle_blocking is True


def test_expected_key_conflict_tail_exhaustion_reports_budget_exhausted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _store, ctx, obl_store, _ = _make_env(tmp_path)
    rec = _enqueue_submission_obl(obl_store, "obl-conflict-tail-exhaust")
    stale_key = kernel.ObligationKey(
        obligation_id=rec.obligation_id,
        generation=rec.generation,
        phase="other_phase",
        expected_cursor_digest=rec.cursor_digest,
        expected_progress_rev=rec.progress_rev,
    )
    orig_confirm = ctx.store.confirm_outbox_tail

    def _exhaust_before_tail(*args: Any, **kwargs: Any):
        b = kwargs["budget"]
        rem = b.policy.operations_limit - b.snapshot().operations_consumed - b.snapshot().operations_reserved
        if rem > 0:
            b.charge_unreserved(operations=rem, bytes_amount=0)
        return orig_confirm(*args, **kwargs)

    monkeypatch.setattr(ctx.store, "confirm_outbox_tail", _exhaust_before_tail)
    eng = runner.ObligationRunner()
    rep = eng.advance_step(ctx, _budget(operations_limit=32), actor=_CLI, expected_key=stale_key)
    assert rep.wait_scope is runner.WaitScope.BUDGET_EXHAUSTED
    assert rep.tail_proof.budget_exhausted is True
    assert rep.tail_proof.more is True
    assert rep.next_due_at is not None


def test_items_only_settlement_respects_ancestor_byte_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _store, ctx, obl_store, elig_store = _make_env(tmp_path, with_eligibility=True)
    oid = kernel.OperationId("obl-ancestor-bytes")
    rec = _enqueue_submission_obl(obl_store, oid.value)

    # Child has ample local bytes headroom (65_536), while parent has < 1536 bytes remaining.
    parent = _budget(items_limit=4, operations_limit=64, bytes_limit=65_536)
    child = parent.sub_budget(items_limit=1, operations_limit=64, bytes_limit=65_536)
    parent.charge_unreserved(operations=0, bytes_amount=64_000)

    # Direct check: child local headroom is large, yet ancestor byte limit blocks settlement admission.
    assert child.snapshot().bytes_consumed == 0
    assert project.obligations._admits_settlement_io(child, max_operations=1, max_bytes=4096) is False

    def _fake_consume(_ctx: runner.RunnerContext, r: project.ObligationRecord, b: runner.WorkBudget, **_kw: Any):
        b.consume_item()
        return _wl_result(
            r,
            status="waiting",
            next_cursor={"step": 1},
            progress_scope=runner.ProgressScope.SHARED,
            wait_scope=runner.WaitScope.SHARED,
            items_processed=1,
        )

    monkeypatch.setattr(runner_engine, "handle_submission_finalize", _fake_consume)
    eng = runner.ObligationRunner(local_eligibility_store=elig_store)
    rep = eng.advance_step(ctx, child, actor=_CLI)
    assert rep.wait_scope is runner.WaitScope.BUDGET_EXHAUSTED
    assert rep.tail_proof.more is True
    assert parent.snapshot().bytes_consumed <= parent.policy.bytes_limit

    # Direct commit_obligation_step against items-exhausted child with starved parent bytes must fail closed cleanly.
    outcome = obl_store.commit_obligation_step(
        project.CommitObligationStepRequest(
            expected_key=rec.key,
            tx_id=kernel.TxId("tx-ancestor-byte-fail"),
            next_state="WAITING",
            next_phase=rec.phase,
            next_cursor={"step": 2},
            next_due_at=kernel.format_utc_seconds(_T0),
            retry_count=0,
            idle_blocking=True,
            wait_scope=runner.WaitScope.SHARED,
            updated_at=_T0,
        ),
        actor=_CLI,
        budget=child,
    )
    assert outcome.status == "conflict"
    assert outcome.reason == project.project_reason(project.ProjectReasonCode.TX_INDETERMINATE)
    assert parent.snapshot().bytes_consumed <= parent.policy.bytes_limit


# ---------------------------------------------------------------------------
# Concurrent Agent + CLI selecting same obligation converges cleanly
# ---------------------------------------------------------------------------


def test_concurrent_agent_and_cli_select_same_obligation_converges(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store_cli, ctx_cli, obl_store, _ = _make_env(tmp_path)
    store_agent = project.ProjectStore(
        store_cli.layout.shared_root,
        storage=storage.DurableStore(),
        require_class_a_for_multiwriter=False,
    )
    ctx_agent = runner.RunnerContext(
        project_id=_PROJECT_ID,
        layout=store_cli.layout,
        local_machine_name=_MACHINE_A,
        store=store_agent,
        reader=store_agent.reader,
        now_utc=lambda: _T0,
    )
    oid = kernel.OperationId("obl-concurrent-cli-agent")
    _enqueue_submission_obl(obl_store, oid.value)

    barrier = threading.Barrier(2)
    orig_complete = {"calls": 0}
    mu = threading.Lock()

    def _sync_handler(_ctx: runner.RunnerContext, rec: project.ObligationRecord, _b: runner.WorkBudget, **_kw: Any):
        assert _ctx.store.locks.hierarchy.held_locks() == ()
        barrier.wait(timeout=5.0)
        with mu:
            orig_complete["calls"] += 1
        return _wl_result(
            rec,
            status="completed",
            completed=True,
            next_phase="done",
            next_cursor={"done": True},
            progress_scope=runner.ProgressScope.OBLIGATION_COMPLETE,
            wait_scope=runner.WaitScope.NONE,
            items_processed=1,
            idle_blocking=False,
            retirement_proof={"status": "completed"},
        )

    monkeypatch.setattr(runner_engine, "handle_submission_finalize", _sync_handler)
    eng = runner.ObligationRunner()

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f_cli = pool.submit(eng.advance_step, ctx_cli, _budget(), actor=_CLI)
        f_agent = pool.submit(eng.advance_step, ctx_agent, _budget(), actor=_AGENT)
        r_cli, r_agent = f_cli.result(), f_agent.result()

    assert orig_complete["calls"] == 2
    assert r_cli.obligation_id == oid and r_agent.obligation_id == oid
    winners = [r for r in (r_cli, r_agent) if r.items_processed == 1 and r.reason is None]
    losers = [r for r in (r_cli, r_agent) if r.items_processed == 0 and r.reason is not None]
    assert len(winners) == 1 and len(losers) == 1
    assert winners[0].progress_scope is runner.ProgressScope.OUTBOX_DRAINED
    assert winners[0].idle_clear is True
    assert losers[0].wait_scope is runner.WaitScope.NONE
    assert losers[0].reason == project.project_reason(project.ProjectReasonCode.OBLIGATION_CONFLICT)

    final_rec = obl_store.read_obligation_item(oid, ensure_durable=True)
    assert final_rec is not None
    assert final_rec.state == "COMPLETED"
    assert final_rec.retry_count == 0
