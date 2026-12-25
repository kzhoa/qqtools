"""Integration tests for ``projections.runner.handlers_workloads`` (G2-PR09)."""

from __future__ import annotations

import ast
import concurrent.futures
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, project, storage
from qqtools.plugins.qexp.projections.runner import contracts
from qqtools.plugins.qexp.projections.runner import handlers_workloads as hw

_T0 = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
_T0_STR = "2026-12-21T12:00:00Z"
_PROJECT_ID = kernel.ProjectId("proj-handlers-workloads")
_GROUP = kernel.GroupName("exp-wl")
_MACHINE_A = kernel.MachineName("gpu-01")
_MACHINE_B = kernel.MachineName("gpu-02")
_RUNTIME_A = kernel.RuntimeId("a" * 64)
_REG_GEN_A = kernel.Incarnation("c" * 32)
_BOOT = kernel.BootId("11111111-2222-3333-4444-555555555555")
_CLI_ACTOR = kernel.VerifiedActor.for_principal(kernel.PrincipalKind.CLI, machine_name=_MACHINE_A)


def _ts(offset_seconds: int = 0) -> datetime:
    return _T0 + timedelta(seconds=offset_seconds)


def _clock(now: datetime = _T0) -> kernel.ClockObservation:
    return kernel.ClockObservation(
        observation_id="clk-wl-1",
        provider=kernel.ClockProviderKind.CHRONY,
        observed_at=now,
        monotonic_observed_at=time.monotonic(),
        boot_id=_BOOT,
        lower_error_seconds=-0.001,
        upper_error_seconds=0.001,
        max_drift_rate=0.0001,
        provider_margin_seconds=0.001,
    )


def _budget(
    *,
    items_limit: int = 64,
    operations_limit: int = 512,
    bytes_limit: int = 2 * 1024 * 1024,
    soft_deadline_ms: int = 5000,
    clock_ns: Any = time.monotonic_ns,
) -> kernel.WorkBudget:
    return kernel.WorkBudget(
        kernel.WorkBudgetPolicy(
            items_limit=items_limit,
            operations_limit=operations_limit,
            bytes_limit=bytes_limit,
            soft_deadline_ms=soft_deadline_ms,
            initial_batch_size=min(4, items_limit),
        ),
        clock_ns=clock_ns,
    )


def _make_env(
    tmp_path: Path,
    *,
    draining_only: bool = False,
) -> tuple[project.ProjectStore, contracts.RunnerContext, project.ObligationStore]:
    root = tmp_path / "shared"
    durable = storage.DurableStore()
    store = project.ProjectStore(
        root,
        storage=durable,
        require_class_a_for_multiwriter=False,
    )
    store.initialize_project(actor=_CLI_ACTOR, project_id=_PROJECT_ID, updated_at=_T0)
    store.register_machine(
        project.RegisterMachineRequest(
            machine_name=_MACHINE_A,
            runtime_id=_RUNTIME_A,
            shared_root=root,
            registration_generation=_REG_GEN_A,
            now_utc=_T0,
        ),
        actor=_CLI_ACTOR,
    )
    obl_store = project.ObligationStore(
        store.layout,
        storage=durable,
        locks=store.locks,
    )
    ctx = contracts.RunnerContext(
        project_id=_PROJECT_ID,
        layout=store.layout,
        local_machine_name=_MACHINE_A,
        store=store,
        reader=store.reader,
        now_utc=lambda: _T0,
        locks=store.locks.hierarchy,
        draining_only=draining_only,
    )
    return store, ctx, obl_store


def _make_items(
    count: int,
    *,
    group_placement: bool = True,
    machine: kernel.MachineName = _MACHINE_A,
    name_prefix: str = "job",
    command: tuple[str, ...] | None = None,
) -> tuple[project.SubmissionItemInput, ...]:
    placement = (
        kernel.TaskPlacement(mode=kernel.PlacementMode.GROUP)
        if group_placement
        else kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(machine,))
    )
    return tuple(
        project.SubmissionItemInput(
            command=command if command is not None else ("python", "-c", f"print({i})"),
            working_directory="/work",
            lane=kernel.Lane.GPU,
            requested_gpus=1,
            name=f"{name_prefix}-{i:03d}",
            placement=placement,
        )
        for i in range(count)
    )


def _enqueue_synthetic_obligation(
    obl_store: project.ObligationStore,
    *,
    obligation_id: str,
    obligation_kind: project.ObligationKind,
    target_id: str,
    payload: dict[str, Any],
    phase: str = "step",
    cursor: dict[str, Any] | None = None,
    state: project.ObligationState = "PENDING",
) -> project.ObligationRecord:
    obl_id = kernel.OperationId(obligation_id)
    outcome = obl_store.enqueue_obligation(
        obligation_id=obl_id,
        obligation_kind=obligation_kind,
        target_id=target_id,
        tx_id=kernel.TxId(f"tx-enq-{obligation_id}"),
        actor=_CLI_ACTOR,
        phase=phase,
        cursor=cursor or {},
        payload=payload,
        due_at=_T0_STR,
        created_at=_T0_STR,
        dedup_active_target=False,
    )
    assert outcome.record is not None
    if state != "PENDING":
        return project.ObligationRecord(
            rev=outcome.record.rev,
            cell_incarnation=outcome.record.cell_incarnation,
            obligation_id=outcome.record.obligation_id,
            obligation_kind=outcome.record.obligation_kind,
            target_id=outcome.record.target_id,
            generation=outcome.record.generation,
            state=state,
            phase=outcome.record.phase,
            cursor=outcome.record.cursor,
            cursor_digest=outcome.record.cursor_digest,
            progress_rev=outcome.record.progress_rev,
            due_at=outcome.record.due_at,
            retry_count=outcome.record.retry_count,
            payload=outcome.record.payload,
            draining_eligible=outcome.record.draining_eligible,
            idle_blocking=outcome.record.idle_blocking,
            retirement_proof=outcome.record.retirement_proof,
            updated_at=outcome.record.updated_at,
            created_at=outcome.record.created_at,
            wait_scope=outcome.record.wait_scope,
        )
    return outcome.record


def _persist_cursor(
    store: project.ProjectStore,
    obl: project.ObligationRecord,
    step: hw.WorkloadStepResult,
    *,
    tx_suffix: str,
) -> project.ObligationRecord:
    next_state: project.ObligationState = "COMPLETED" if step.completed else "PENDING"
    out = store.commit_obligation_step(
        project.CommitObligationStepRequest(
            expected_key=obl.key,
            tx_id=kernel.TxId(f"tx-step-{tx_suffix}"),
            next_state=next_state,
            next_phase=step.next_phase,
            next_cursor=dict(step.next_cursor),
            next_due_at=_T0_STR,
            idle_blocking=step.idle_blocking,
            wait_scope=None if step.wait_scope is contracts.WaitScope.NONE else step.wait_scope,
            retirement_proof=None if step.retirement_proof is None else dict(step.retirement_proof),
            updated_at=_T0,
        ),
        actor=_CLI_ACTOR,
    )
    assert out.status == "committed"
    assert out.record is not None
    return out.record


def test_import_whitelist_and_forbidden_primitives() -> None:
    path = Path(hw.__file__)
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    forbidden_pkgs = ("machine", "execution", "isolation", "agent", "app")
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert "qqtools.plugins.qexp." not in node.module
            for pkg in forbidden_pkgs:
                assert f".{pkg}" not in node.module and node.module != pkg
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert "qqtools.plugins.qexp." not in alias.name
                assert alias.name != "fcntl"
    for banned in ("json.loads(", "json.dumps(", "fcntl.flock", ".resolve(", "# fmt: skip"):
        assert banned not in source


def test_submission_finalize_committed_aborted_prepared_and_budget_split(tmp_path: Path) -> None:
    store, ctx, obl_store = _make_env(tmp_path)

    # 1) COMMITTED submission crashed after manifest commit (unmaterialized tasks!),
    # split across bounded budget (items_limit=2) + idempotent replay.
    prep_ok = store.prepare_submission(
        project.SubmissionRequest(
            items=_make_items(4, group_placement=True),
            target_group=_GROUP,
            create_group=True,
            worker_delta={_MACHINE_A.value: {"role": "primary"}},
            idempotency_key="sub-ok-1",
        ),
        actor=_CLI_ACTOR,
        updated_at=_T0,
    )
    sub_svc = store._services().submission_service  # noqa: SLF001
    with pytest.raises(RuntimeError, match="crash-after-manifest"):
        sub_svc.continue_submission(
            prep_ok.operation_id,
            kernel.ExpectedRevision(prep_ok.prepared_rev),
            actor=_CLI_ACTOR,
            updated_at=_T0,
            failpoint=lambda pt: (
                (_ for _ in ()).throw(RuntimeError("crash-after-manifest")) if pt == "after_manifest_commit" else None
            ),
        )
    manifest_ok = store.reader.read_submission_manifest(prep_ok.operation_id)
    assert manifest_ok is not None and manifest_ok.state == "COMMITTED"
    obl_ok = _enqueue_synthetic_obligation(
        obl_store,
        obligation_id="obl-sub-ok",
        obligation_kind="submission_finalize",
        target_id=prep_ok.operation_id.value,
        payload={"operation_id": prep_ok.operation_id.value, "manifest_state": "COMMITTED"},
        phase="finalize",
        cursor={"offset": 0, "manifest_state": "COMMITTED"},
    )
    page0 = store.reader.read_submission_page(prep_ok.operation_id, 0)
    expected_task_ids = tuple(item.task_id for item in page0.items)

    b1 = _budget(items_limit=2)
    step1 = hw.handle_submission_finalize(ctx, obl_ok, b1, actor=_CLI_ACTOR)
    assert step1.status == "progressed"
    assert step1.completed is False
    assert step1.items_processed == 2
    assert b1.snapshot().items_consumed == 2
    assert step1.progress_scope is contracts.ProgressScope.SHARED

    obl_ok = _persist_cursor(store, obl_ok, step1, tx_suffix="sub-ok-1")
    b2 = _budget(items_limit=10)
    step2 = hw.handle_submission_finalize(ctx, obl_ok, b2, actor=_CLI_ACTOR)
    assert step2.status == "completed"
    assert step2.completed is True
    assert step2.progress_scope is contracts.ProgressScope.OBLIGATION_COMPLETE
    assert step2.wait_scope is contracts.WaitScope.NONE
    assert step2.idle_blocking is False
    assert step2.items_processed == 2
    for tid in expected_task_ids:
        assert store.reader.read_task(tid) is not None

    # Idempotent replay creates zero duplicate tasks.
    replay = hw.handle_submission_finalize(ctx, obl_ok, _budget(items_limit=10), actor=_CLI_ACTOR)
    assert replay.status == "completed"
    assert replay.retirement_proof is not None
    assert replay.retirement_proof["created_tasks"] == 0

    # 2) ABORTED submission cleanup + idempotent replay.
    prep_abort = store.prepare_submission(
        project.SubmissionRequest(
            items=_make_items(2, group_placement=True, name_prefix="ab"),
            target_group=_GROUP,
            idempotency_key="sub-abort-1",
        ),
        actor=_CLI_ACTOR,
        updated_at=_T0,
    )
    abort_res = store.abort_submission(
        prep_abort.operation_id,
        kernel.ExpectedRevision(prep_abort.prepared_rev),
        reason=kernel.ReasonRef(namespace="test", code="user_abort"),
        actor=_CLI_ACTOR,
        updated_at=_T0,
    )
    assert abort_res.status == "aborted"
    obl_abort = (
        obl_store.read_obligation_item(abort_res.obligation_id) if abort_res.obligation_id is not None else None
    ) or _enqueue_synthetic_obligation(
        obl_store,
        obligation_id="obl-sub-abort",
        obligation_kind="submission_finalize",
        target_id=prep_abort.operation_id.value,
        payload={"operation_id": prep_abort.operation_id.value, "manifest_state": "ABORTED"},
        phase="cleanup_drafts",
        cursor={"offset": 0, "manifest_state": "ABORTED"},
    )
    ab_step = hw.handle_submission_finalize(ctx, obl_abort, _budget(items_limit=10), actor=_CLI_ACTOR)
    assert ab_step.status == "completed"
    assert ab_step.completed is True
    assert ab_step.retirement_proof is not None
    assert ab_step.retirement_proof["manifest_state"] == "ABORTED"

    ab_replay = hw.handle_submission_finalize(ctx, obl_abort, _budget(items_limit=10), actor=_CLI_ACTOR)
    assert ab_replay.status == "completed"
    assert ab_replay.retirement_proof is not None
    assert ab_replay.retirement_proof["cleaned_draft_tasks"] == 0

    # 3) PREPARED manifest is never auto-committed or auto-aborted.
    prep_hold = store.prepare_submission(
        project.SubmissionRequest(
            items=_make_items(1, group_placement=False, name_prefix="hold"),
            idempotency_key="sub-hold-1",
        ),
        actor=_CLI_ACTOR,
        updated_at=_T0,
    )
    obl_hold = _enqueue_synthetic_obligation(
        obl_store,
        obligation_id="obl-sub-hold",
        obligation_kind="submission_finalize",
        target_id=prep_hold.operation_id.value,
        payload={"operation_id": prep_hold.operation_id.value, "manifest_state": "PREPARED"},
        phase="finalize",
    )
    hold_step = hw.handle_submission_finalize(ctx, obl_hold, _budget(items_limit=4), actor=_CLI_ACTOR)
    assert hold_step.status == "waiting"
    assert hold_step.wait_scope is contracts.WaitScope.SHARED
    assert hold_step.idle_blocking is True
    manifest_hold = store.reader.read_submission_manifest(prep_hold.operation_id)
    assert manifest_hold is not None and manifest_hold.state == "PREPARED"


def test_group_cancel_multipage_preserves_tasks_above_high_watermark(tmp_path: Path) -> None:
    store, ctx, obl_store = _make_env(tmp_path)

    # First submission spans 3 uneven byte-packed pages ([6, 6, 1] = 13 tasks => seq 1..13).
    prep1 = store.prepare_submission(
        project.SubmissionRequest(
            items=_make_items(13, group_placement=True, name_prefix="early", command=("python", "run.py", "a" * 1800)),
            target_group=_GROUP,
            create_group=True,
            worker_delta={_MACHINE_A.value: {"role": "primary"}},
            idempotency_key="gc-sub-1",
        ),
        actor=_CLI_ACTOR,
        updated_at=_T0,
    )
    sub1 = store.continue_submission(
        prep1.operation_id,
        kernel.ExpectedRevision(prep1.prepared_rev),
        actor=_CLI_ACTOR,
        updated_at=_T0,
    )
    assert sub1.manifest.page_count == 3
    assert [page.item_count for page in sub1.manifest.pages] == [6, 6, 1]
    assert sub1.group_seq_range == {"seq_start": 1, "seq_end": 13}

    started = store.begin_group_cancel(
        _GROUP,
        terminate_running=False,
        actor=_CLI_ACTOR,
        updated_at=_T0,
    )
    assert started.high_watermark == 13

    # Submit 3 NEW tasks strictly AFTER barrier H=13 (seq 14..16).
    prep2 = store.prepare_submission(
        project.SubmissionRequest(
            items=_make_items(3, group_placement=True, name_prefix="late"),
            target_group=_GROUP,
            idempotency_key="gc-sub-2",
        ),
        actor=_CLI_ACTOR,
        updated_at=_ts(1),
    )
    sub2 = store.continue_submission(
        prep2.operation_id,
        kernel.ExpectedRevision(prep2.prepared_rev),
        actor=_CLI_ACTOR,
        updated_at=_ts(1),
    )
    assert sub2.group_seq_range == {"seq_start": 14, "seq_end": 16}

    obl = obl_store.read_obligation_item(started.obligation_id)
    assert obl is not None

    # Paginate across bounded budget slices (items_limit=4, non-divisible by page size 6).
    steps = 0
    while True:
        steps += 1
        assert steps <= 20
        step_budget = _budget(items_limit=4, operations_limit=512)
        res = hw.handle_group_cancel(ctx, obl, step_budget, actor=_CLI_ACTOR)
        assert step_budget.snapshot().items_consumed <= 4
        if res.completed:
            assert res.status == "completed"
            assert res.progress_scope is contracts.ProgressScope.OBLIGATION_COMPLETE
            break
        assert res.status in {"progressed", "waiting"}
        obl = _persist_cursor(store, obl, res, tx_suffix=f"gc-{steps}")

    assert steps >= 4
    # Every task <= 13 MUST be cancelled.
    for tid in sub1.task_ids:
        task = store.reader.read_task(tid)
        assert task is not None and task.phase == "cancelled"
    # Every task > 13 MUST remain strictly untouched (queued)!
    for tid in sub2.task_ids:
        task = store.reader.read_task(tid)
        assert task is not None and task.phase == "queued"


def test_worker_remove_paginated_stale_epoch_and_concurrent_idempotence(tmp_path: Path) -> None:
    store, ctx, obl_store = _make_env(tmp_path)

    prep = store.prepare_submission(
        project.SubmissionRequest(
            items=_make_items(5, group_placement=True, name_prefix="wr"),
            target_group=_GROUP,
            create_group=True,
            worker_delta={
                _MACHINE_A.value: {"role": "primary"},
                _MACHINE_B.value: {"role": "primary"},
            },
            idempotency_key="wr-sub-1",
        ),
        actor=_CLI_ACTOR,
        updated_at=_T0,
    )
    store.continue_submission(
        prep.operation_id,
        kernel.ExpectedRevision(prep.prepared_rev),
        actor=_CLI_ACTOR,
        updated_at=_T0,
    )
    started = store.begin_worker_removal(
        _GROUP,
        _MACHINE_A,
        terminate_running=False,
        actor=_CLI_ACTOR,
        updated_at=_T0,
    )
    obl = obl_store.read_obligation_item(started.obligation_id)
    assert obl is not None

    # Stale expected_worker_state_epoch MUST return noop_stale without mutating group.
    stale_payload = {**dict(obl.payload), "expected_worker_state_epoch": started.expected_worker_state_epoch + 99}
    stale_obl = project.ObligationRecord(
        rev=obl.rev,
        cell_incarnation=obl.cell_incarnation,
        obligation_id=obl.obligation_id,
        obligation_kind=obl.obligation_kind,
        target_id=obl.target_id,
        generation=obl.generation,
        state=obl.state,
        phase=obl.phase,
        cursor=obl.cursor,
        cursor_digest=obl.cursor_digest,
        progress_rev=obl.progress_rev,
        due_at=obl.due_at,
        retry_count=obl.retry_count,
        payload=stale_payload,
        draining_eligible=obl.draining_eligible,
        idle_blocking=obl.idle_blocking,
        retirement_proof=obl.retirement_proof,
        updated_at=obl.updated_at,
        created_at=obl.created_at,
        wait_scope=obl.wait_scope,
    )
    stale_res = hw.handle_worker_remove(ctx, stale_obl, _budget(items_limit=10), actor=_CLI_ACTOR)
    assert stale_res.status == "noop_stale"
    assert stale_res.completed is False
    grp_after_stale = store.reader.read_group(_GROUP)
    assert grp_after_stale is not None
    assert grp_after_stale.worker_set[_MACHINE_A.value].state == "draining"

    # Paginate first 2 items, then execute final step concurrently from 2 threads.
    b1 = _budget(items_limit=2, operations_limit=512)
    step1 = hw.handle_worker_remove(ctx, obl, b1, actor=_CLI_ACTOR)
    assert step1.completed is False
    assert b1.snapshot().items_consumed <= 2
    obl = _persist_cursor(store, obl, step1, tx_suffix="wr-1")

    def _run_concurrent(_: int) -> hw.WorkloadStepResult:
        return hw.handle_worker_remove(ctx, obl, _budget(items_limit=16, operations_limit=512), actor=_CLI_ACTOR)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(_run_concurrent, (0, 1)))

    statuses = {r.status for r in results}
    assert statuses <= {"completed", "noop_stale"}
    assert "completed" in statuses or all(r.status == "noop_stale" for r in results)

    grp_final = store.reader.read_group(_GROUP)
    assert grp_final is not None
    assert grp_final.worker_set[_MACHINE_A.value].state == "removing"


def test_worker_remove_recovers_committed_transition_until_obligation_terminal(tmp_path: Path) -> None:
    store, ctx, obl_store = _make_env(tmp_path)

    prep = store.prepare_submission(
        project.SubmissionRequest(
            items=_make_items(2, group_placement=True, name_prefix="wr-rec"),
            target_group=_GROUP,
            create_group=True,
            worker_delta={
                _MACHINE_A.value: {"role": "primary"},
                _MACHINE_B.value: {"role": "primary"},
            },
            idempotency_key="wr-rec-sub-1",
        ),
        actor=_CLI_ACTOR,
        updated_at=_T0,
    )
    store.continue_submission(
        prep.operation_id,
        kernel.ExpectedRevision(prep.prepared_rev),
        actor=_CLI_ACTOR,
        updated_at=_T0,
    )
    started = store.begin_worker_removal(
        _GROUP,
        _MACHINE_A,
        terminate_running=False,
        actor=_CLI_ACTOR,
        updated_at=_T0,
    )
    obl = obl_store.read_obligation_item(started.obligation_id)
    assert obl is not None

    # First runner commits draining(E) -> removing(E+1) directly in L1 without completing the obligation.
    first = hw.handle_worker_remove(ctx, obl, _budget(items_limit=16, operations_limit=512), actor=_CLI_ACTOR)
    assert first.status == "completed"
    grp = store.reader.read_group(_GROUP)
    assert grp is not None
    worker = grp.worker_set[_MACHINE_A.value]
    assert worker.state == "removing"
    assert worker.state_epoch == started.expected_worker_state_epoch + 1
    assert worker.removal_obligation_id is None

    # While durable obligation is still PENDING, L2 recovers completed with exact retirement_proof
    # and charges all 3 durable recovery reads to WorkBudget.
    rec_budget = _budget(items_limit=16, operations_limit=512)
    recovered = hw.handle_worker_remove(ctx, obl, rec_budget, actor=_CLI_ACTOR)
    assert recovered.status == "completed"
    assert recovered.completed is True
    assert recovered.progress_scope is contracts.ProgressScope.OBLIGATION_COMPLETE
    assert recovered.wait_scope is contracts.WaitScope.NONE
    assert recovered.next_phase == "done"
    assert recovered.idle_blocking is False
    assert rec_budget.snapshot().operations_consumed >= 3
    assert recovered.retirement_proof == {
        "group_name": _GROUP.value,
        "machine_name": _MACHINE_A.value,
        "obligation_id": obl.obligation_id.value,
        "removed_worker_state_epoch": started.expected_worker_state_epoch,
    }

    # Insufficient budget on the recovery branch defers with BUDGET_EXHAUSTED without uncharged reads.
    tight_budget = _budget(items_limit=16, operations_limit=2)
    tight_res = hw.handle_worker_remove(ctx, obl, tight_budget, actor=_CLI_ACTOR)
    assert tight_res.status == "waiting"
    assert tight_res.wait_scope is contracts.WaitScope.BUDGET_EXHAUSTED
    assert tight_budget.snapshot().operations_consumed <= 2

    # Flipped terminate_running in snapshot fails closed as noop_stale.
    flipped_obl = project.ObligationRecord(
        rev=obl.rev,
        cell_incarnation=obl.cell_incarnation,
        obligation_id=obl.obligation_id,
        obligation_kind=obl.obligation_kind,
        target_id=obl.target_id,
        generation=obl.generation,
        state=obl.state,
        phase=obl.phase,
        cursor=obl.cursor,
        cursor_digest=obl.cursor_digest,
        progress_rev=obl.progress_rev,
        due_at=obl.due_at,
        retry_count=obl.retry_count,
        payload={**dict(obl.payload), "terminate_running": True},
        draining_eligible=obl.draining_eligible,
        idle_blocking=obl.idle_blocking,
        retirement_proof=obl.retirement_proof,
        updated_at=obl.updated_at,
        created_at=obl.created_at,
        wait_scope=obl.wait_scope,
    )
    assert hw.handle_worker_remove(ctx, flipped_obl, _budget(items_limit=16), actor=_CLI_ACTOR).status == "noop_stale"

    # Separately enqueued duplicate obligation with same target/epoch (no intent / cursor MAC) fails closed.
    dup_obl = _enqueue_synthetic_obligation(
        obl_store,
        obligation_id="obl-dup-no-intent",
        obligation_kind="worker_remove",
        target_id=obl.target_id,
        payload={
            "group_name": _GROUP.value,
            "machine_name": _MACHINE_A.value,
            "removal_obligation_id": "obl-dup-no-intent",
            "expected_worker_state_epoch": started.expected_worker_state_epoch,
            "terminate_running": False,
        },
        phase="drain_worker",
    )
    assert hw.handle_worker_remove(ctx, dup_obl, _budget(items_limit=16), actor=_CLI_ACTOR).status == "noop_stale"

    # Stale epoch fails closed as noop_stale.
    stale_obl = project.ObligationRecord(
        rev=obl.rev,
        cell_incarnation=obl.cell_incarnation,
        obligation_id=obl.obligation_id,
        obligation_kind=obl.obligation_kind,
        target_id=obl.target_id,
        generation=obl.generation,
        state=obl.state,
        phase=obl.phase,
        cursor=obl.cursor,
        cursor_digest=obl.cursor_digest,
        progress_rev=obl.progress_rev,
        due_at=obl.due_at,
        retry_count=obl.retry_count,
        payload={**dict(obl.payload), "expected_worker_state_epoch": started.expected_worker_state_epoch - 1},
        draining_eligible=obl.draining_eligible,
        idle_blocking=obl.idle_blocking,
        retirement_proof=obl.retirement_proof,
        updated_at=obl.updated_at,
        created_at=obl.created_at,
        wait_scope=obl.wait_scope,
    )
    assert hw.handle_worker_remove(ctx, stale_obl, _budget(items_limit=16), actor=_CLI_ACTOR).status == "noop_stale"

    # Unenqueued obligation fails closed as noop_stale.
    forged_obl = project.ObligationRecord(
        rev=obl.rev,
        cell_incarnation=obl.cell_incarnation,
        obligation_id=kernel.OperationId("obl-forged-wr"),
        obligation_kind=obl.obligation_kind,
        target_id=obl.target_id,
        generation=obl.generation,
        state="PENDING",
        phase=obl.phase,
        cursor=obl.cursor,
        cursor_digest=obl.cursor_digest,
        progress_rev=obl.progress_rev,
        due_at=obl.due_at,
        retry_count=obl.retry_count,
        payload={**dict(obl.payload), "removal_obligation_id": "obl-forged-wr"},
        draining_eligible=obl.draining_eligible,
        idle_blocking=obl.idle_blocking,
        retirement_proof=obl.retirement_proof,
        updated_at=obl.updated_at,
        created_at=obl.created_at,
        wait_scope=obl.wait_scope,
    )
    assert hw.handle_worker_remove(ctx, forged_obl, _budget(items_limit=16), actor=_CLI_ACTOR).status == "noop_stale"

    # Once durable obligation is COMPLETED, even a stale PENDING snapshot returns noop_stale.
    _persist_cursor(store, obl, recovered, tx_suffix="wr-rec-done")
    assert hw.handle_worker_remove(ctx, obl, _budget(items_limit=16), actor=_CLI_ACTOR).status == "noop_stale"


def test_gather_recovery_arming_crash_and_offline_release(tmp_path: Path) -> None:
    store, ctx, obl_store = _make_env(tmp_path)

    prep = store.prepare_submission(
        project.SubmissionRequest(
            items=_make_items(2, group_placement=True, name_prefix="gth"),
            target_group=_GROUP,
            create_group=True,
            worker_delta={_MACHINE_A.value: {"role": "primary"}},
            idempotency_key="gth-sub-1",
        ),
        actor=_CLI_ACTOR,
        updated_at=_T0,
    )
    sub = store.continue_submission(
        prep.operation_id,
        kernel.ExpectedRevision(prep.prepared_rev),
        actor=_CLI_ACTOR,
        updated_at=_T0,
    )
    old_tid, new_tid = sub.task_ids

    # Arm old owner (gen=1).
    armed = store.arm_gather(
        project.ArmGatherRequest(
            machine_name=_MACHINE_A,
            task_id=old_tid,
            gather_id=kernel.GatherId("gth-old"),
        ),
        actor=_CLI_ACTOR,
        updated_at=_T0,
    )
    assert armed.status == "armed"

    # Crash during ARMING replacement right after writing ARMING (before clearing old / setting new).
    gathers = store._services().gather_store  # noqa: SLF001
    with pytest.raises(RuntimeError, match="crash-after-arming"):
        gathers.arm_gather(
            project.ArmGatherRequest(
                machine_name=_MACHINE_A,
                task_id=new_tid,
                gather_id=kernel.GatherId("gth-new"),
                replace_existing=True,
            ),
            actor=_CLI_ACTOR,
            updated_at=_T0,
            failpoint=lambda pt: (
                (_ for _ in ()).throw(RuntimeError("crash-after-arming")) if pt == "after_arming" else None
            ),
        )
    slot_arming = store.reader.read_gather_slot(_MACHINE_A)
    assert slot_arming.phase == "ARMING"
    assert slot_arming.generation == 2
    assert slot_arming.old_task_id == old_tid
    assert slot_arming.old_group == _GROUP
    assert slot_arming.old_gen == kernel.Generation(1)

    # Stale generation returns noop_stale without altering the slot.
    stale_obl = _enqueue_synthetic_obligation(
        obl_store,
        obligation_id="obl-gth-stale",
        obligation_kind="gather_recovery",
        target_id=_MACHINE_A.value,
        payload={"machine_name": _MACHINE_A.value, "generation": 99},
    )
    stale_res = hw.handle_gather_recovery(ctx, stale_obl, _budget(items_limit=4), actor=_CLI_ACTOR)
    assert stale_res.status == "noop_stale"
    assert store.reader.read_gather_slot(_MACHINE_A).phase == "ARMING"

    # Recover gen=2: clears old owner binding and rolls slot cleanly back to IDLE.
    rec_obl = _enqueue_synthetic_obligation(
        obl_store,
        obligation_id="obl-gth-arming",
        obligation_kind="gather_recovery",
        target_id=_MACHINE_A.value,
        payload={"machine_name": _MACHINE_A.value, "generation": 2},
    )
    rec_res = hw.handle_gather_recovery(ctx, rec_obl, _budget(items_limit=4), actor=_CLI_ACTOR)
    assert rec_res.status == "completed"
    assert rec_res.completed is True
    assert rec_res.items_processed == 1
    assert rec_res.gather_outcome is not None
    assert rec_res.gather_outcome.action == "rolled_back_to_idle"
    assert old_tid in rec_res.gather_outcome.cleared_task_ids
    assert store.reader.read_gather_slot(_MACHINE_A).phase == "IDLE"
    old_task = store.reader.read_task(old_tid)
    assert old_task is not None and old_task.scheduling.gather is None

    # Arm again (gen=3), retire machine, then release offline ACTIVE slot to IDLE.
    rearmed = store.arm_gather(
        project.ArmGatherRequest(
            machine_name=_MACHINE_A,
            task_id=new_tid,
            gather_id=kernel.GatherId("gth-offline"),
        ),
        actor=_CLI_ACTOR,
        updated_at=_T0,
    )
    assert rearmed.status == "armed"
    assert rearmed.slot is not None and rearmed.slot.generation == 3

    store.validate_and_renew_registration(
        project.RegistrationRenewRequest(
            machine_name=_MACHINE_A,
            runtime_id=_RUNTIME_A,
            registration_generation=_REG_GEN_A,
            lease_ttl_seconds=10.0,
            now_utc=_T0,
        ),
        actor=_CLI_ACTOR,
    )
    ret_clock = _clock(_T0 + timedelta(days=1))
    store.retire_machine(
        project.RetireMachineRequest(
            machine_name=_MACHINE_A,
            expected_generation=_REG_GEN_A,
            reason="offline",
            now_utc=_T0 + timedelta(days=1),
            now_monotonic=ret_clock.monotonic_observed_at,
        ),
        reclaimer_clock=ret_clock,
        actor=_CLI_ACTOR,
    )
    rel_obl = _enqueue_synthetic_obligation(
        obl_store,
        obligation_id="obl-gth-offline",
        obligation_kind="gather_recovery",
        target_id=_MACHINE_A.value,
        payload={"machine_name": _MACHINE_A.value, "generation": 3},
    )
    rel_res = hw.handle_gather_recovery(ctx, rel_obl, _budget(items_limit=4), actor=_CLI_ACTOR)
    assert rel_res.status == "completed"
    assert rel_res.gather_outcome is not None
    assert rel_res.gather_outcome.action == "released_to_idle"
    assert rel_res.gather_outcome.cleared_task_ids == (new_tid,)
    assert store.reader.read_gather_slot(_MACHINE_A).phase == "IDLE"


def test_budget_exhaustion_draining_only_and_lock_free_guard(tmp_path: Path) -> None:
    store, ctx, obl_store = _make_env(tmp_path)

    o_sub = _enqueue_synthetic_obligation(
        obl_store,
        obligation_id="obl-b-sub",
        obligation_kind="submission_finalize",
        target_id="sub-nonexistent",
        payload={"operation_id": "sub-nonexistent"},
    )
    o_gc = _enqueue_synthetic_obligation(
        obl_store,
        obligation_id="obl-b-gc",
        obligation_kind="group_cancel",
        target_id=_GROUP.value,
        payload={
            "group_name": _GROUP.value,
            "obligation_id": "obl-b-gc",
            "high_watermark": 1,
            "terminate_running": False,
        },
    )
    o_wr = _enqueue_synthetic_obligation(
        obl_store,
        obligation_id="obl-b-wr",
        obligation_kind="worker_remove",
        target_id=f"{_GROUP.value}:{_MACHINE_A.value}",
        payload={
            "group_name": _GROUP.value,
            "machine_name": _MACHINE_A.value,
            "removal_obligation_id": "obl-b-wr",
            "expected_worker_state_epoch": 0,
            "terminate_running": False,
        },
    )
    o_gth = _enqueue_synthetic_obligation(
        obl_store,
        obligation_id="obl-b-gth",
        obligation_kind="gather_recovery",
        target_id=_MACHINE_A.value,
        payload={"machine_name": _MACHINE_A.value, "generation": 1},
    )

    handlers = (
        (hw.handle_submission_finalize, o_sub),
        (hw.handle_group_cancel, o_gc),
        (hw.handle_worker_remove, o_wr),
        (hw.handle_gather_recovery, o_gth),
    )

    # Pre-exhausted budget => zero over-consumption across all 4 handlers.
    for handler, obl in handlers:
        exhausted = _budget(items_limit=1, operations_limit=10)
        exhausted.consume_item()
        res = handler(ctx, obl, exhausted, actor=_CLI_ACTOR)
        assert res.status == "waiting"
        assert res.wait_scope is contracts.WaitScope.BUDGET_EXHAUSTED
        assert res.items_processed == 0
        assert exhausted.snapshot().items_consumed == 1
        assert exhausted.snapshot().operations_consumed == 0

    # Fresh operations_limit=1 on group_cancel & worker_remove => cleanly defers with zero over-consumption.
    for handler, obl in ((hw.handle_group_cancel, o_gc), (hw.handle_worker_remove, o_wr)):
        tiny = _budget(items_limit=4, operations_limit=1)
        res = handler(ctx, obl, tiny, actor=_CLI_ACTOR)
        assert res.status == "waiting"
        assert res.wait_scope is contracts.WaitScope.BUDGET_EXHAUSTED
        assert tiny.snapshot().operations_consumed == 0

    # draining_only=True defers all 4 workload handlers without consuming budget.
    drain_ctx = contracts.RunnerContext(
        project_id=_PROJECT_ID,
        layout=store.layout,
        local_machine_name=_MACHINE_A,
        store=store,
        reader=store.reader,
        now_utc=lambda: _T0,
        locks=store.locks.hierarchy,
        draining_only=True,
    )
    for handler, obl in handlers:
        b = _budget(items_limit=4)
        res = handler(drain_ctx, obl, b, actor=_CLI_ACTOR)
        assert res.status == "waiting"
        assert res.wait_scope is contracts.WaitScope.DRAINING_ONLY
        assert b.snapshot().items_consumed == 0
        assert b.snapshot().operations_consumed == 0

    # Holding OBLIGATIONS(70) MUST fail closed on Phase-2 entry for all 4 handlers.
    with store.locks.shared(store.locks.obligations_key(), create=True):
        for handler, obl in handlers:
            with pytest.raises(storage.LockOrderViolationError):
                handler(ctx, obl, _budget(items_limit=4), actor=_CLI_ACTOR)


def test_workload_handlers_delegate_shared_retry_backoff_to_runner(tmp_path: Path) -> None:
    store, ctx, obl_store = _make_env(tmp_path)
    o_sub = _enqueue_synthetic_obligation(
        obl_store,
        obligation_id="obl-bo-sub",
        obligation_kind="submission_finalize",
        target_id="sub-nonexistent",
        payload={"operation_id": "sub-nonexistent"},
    )
    o_gth = _enqueue_synthetic_obligation(
        obl_store,
        obligation_id="obl-bo-gth",
        obligation_kind="gather_recovery",
        target_id=_MACHINE_A.value,
        payload={"machine_name": _MACHINE_A.value, "generation": 1},
    )

    exhausted = _budget(items_limit=1, operations_limit=10)
    exhausted.consume_item()
    res_budget = hw.handle_submission_finalize(ctx, o_sub, exhausted, actor=_CLI_ACTOR)
    assert res_budget.wait_scope is contracts.WaitScope.BUDGET_EXHAUSTED
    assert res_budget.retry_after_seconds is None

    drain_ctx = contracts.RunnerContext(
        project_id=_PROJECT_ID,
        layout=store.layout,
        local_machine_name=_MACHINE_A,
        store=store,
        reader=store.reader,
        now_utc=lambda: _T0,
        locks=store.locks.hierarchy,
        draining_only=True,
    )
    res_drain = hw.handle_gather_recovery(drain_ctx, o_gth, _budget(items_limit=4), actor=_CLI_ACTOR)
    assert res_drain.wait_scope is contracts.WaitScope.DRAINING_ONLY
    assert res_drain.retry_after_seconds is None
