"""Regression tests for Round-5 Track-1 C1 execution safety fixes (T1-F1, T1-F5, T1-F6)."""

from __future__ import annotations

import signal
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.execution import guardian
from qqtools.plugins.qexp.execution.reconciliation import (
    CreateOrAdvanceTermination,
    EvidenceBundle,
    SharedAttemptObservation,
    SubmitResponsibilityTransition,
    SubmitSharedSync,
    plan_attempt_reconciliation,
)
from qqtools.plugins.qexp.execution.termination import (
    SharedCommitmentState,
    TerminationDecision,
    TerminationState,
    compute_termination_decision_id,
)
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AttemptId,
    AuthorityMode,
    BootId,
    ConflictError,
    Digest,
    Epoch,
    ExpectedRevision,
    FencingToken,
    HostId,
    Incarnation,
    Lane,
    LaunchClaimant,
    LaunchId,
    MachineName,
    Nonce,
    OperationId,
    PlacementMode,
    PrincipalCapabilities,
    PrincipalKind,
    ProcessIdentity,
    ProjectId,
    RequestId,
    Revision,
    RuntimeId,
    TaskId,
    TaskPlacement,
    TxId,
    VerifiedActor,
)
from qqtools.plugins.qexp.machine import (
    LocalResponsibilityRecord,
    LocalResponsibilityState,
    MarkDetachedHistorical,
    ResponsibilityExecution,
    ResponsibilityIdentity,
    ResponsibilityResources,
    ResponsibilitySendGate,
    ResponsibilitySettlement,
    ResponsibilityTransitionError,
    validate_and_apply_transition,
)
from qqtools.plugins.qexp.project.execution_lifecycle import (
    CommitHistoricalTerminalRequest,
    CommitTerminationRequest,
    ExecutionLifecycleService,
    SupersedeRequest,
)
from qqtools.plugins.qexp.project.format import initialize_shared_root
from qqtools.plugins.qexp.project.layout import ProjectLayout
from qqtools.plugins.qexp.project.locks import ProjectLockManager
from qqtools.plugins.qexp.project.scope_fence import ScopeFenceStore
from qqtools.plugins.qexp.project.task_cell import (
    DetachedAttemptsState,
    TaskActiveClaim,
    TaskActor,
    TaskAggregate,
    TaskCellStore,
    TaskControlState,
    TaskCurrentAttempt,
    TaskSchedulingState,
    TaskSpecRef,
)
from qqtools.plugins.qexp.project.tx import ProjectTx
from qqtools.plugins.qexp.storage import DurableStore, canonical_json_digest

_T0 = datetime(2026, 12, 24, 12, 0, 0, tzinfo=timezone.utc)
_T0_STR = "2026-12-24T12:00:00Z"
_PROJECT_ID = ProjectId("proj-r5-c1")
_MACHINE = MachineName("gpu-01")
_RUNTIME_ID = RuntimeId("a" * 64)
_BOOT_ID = BootId("12345678-1234-5678-1234-567812345678")
_HOST_ID = HostId("host-gpu-01")
_INC = Incarnation("b" * 32)
_SHARED_ROOT = "/tmp/qexp-r5-c1-shared"

_WORKER_AGENT_ACTOR = VerifiedActor.for_principal(
    PrincipalKind.WORKER,
    delegator=PrincipalKind.LIVE_AGENT,
    machine_name=_MACHINE,
    runtime_id=_RUNTIME_ID,
    executor_epoch=Epoch(1),
    registration_generation=_INC,
)
_CLI_ACTOR = VerifiedActor.for_principal(PrincipalKind.CLI, machine_name=_MACHINE)

_MUT_CAP = PrincipalCapabilities.MUTATE_CAPACITY
_TERM_CAPS = (
    PrincipalCapabilities.OBSERVE
    | PrincipalCapabilities.MUTATE_CAPACITY
    | PrincipalCapabilities.PUBLISH_EXECUTION_STATE
    | PrincipalCapabilities.SEND_SIGNAL
    | PrincipalCapabilities.CLAIM_AND_RENEW
)


def _ts(offset_seconds: int) -> str:
    return (_T0 + timedelta(seconds=offset_seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _task_id(seed: int) -> TaskId:
    return TaskId.from_entropy(seed.to_bytes(8, "big"))


def _digest(label: str) -> Digest:
    return Digest(canonical_json_digest({"label": label}))


def _make_pid(attempt_num: int = 1) -> ProcessIdentity:
    return ProcessIdentity(
        host_id=_HOST_ID,
        boot_id=_BOOT_ID,
        pid_ns=4026531836,
        wrapper_pid=1000 + attempt_num,
        wrapper_start_ticks=5000 + attempt_num,
        process_group_id=2000 + attempt_num,
        process_group_start_ticks=6000 + attempt_num,
    )


def _make_claimant(task_id: TaskId, attempt_number: int, token: int, launch_id: LaunchId) -> LaunchClaimant:
    return LaunchClaimant(
        runtime_id=_RUNTIME_ID,
        project_id=_PROJECT_ID,
        binding_gen=_INC,
        acquisition_id=AcquisitionId(f"acq-{attempt_number:04d}"),
        attempt_id=AttemptId(task_id, attempt_number),
        fencing_token=FencingToken(token),
        launch_id=launch_id,
        runner_nonce=Nonce(f"{attempt_number:032x}"),
        host_id=_HOST_ID,
        boot_id=_BOOT_ID,
        pid_ns=4026531836,
        wrapper_pid=1000 + attempt_number,
        wrapper_start_ticks=5000 + attempt_number,
    )


def _setup_project(tmp_path: Path) -> tuple[ProjectLayout, TaskCellStore, ExecutionLifecycleService, ProjectTx]:
    root = tmp_path / ".qexp"
    storage = DurableStore()
    identity = initialize_shared_root(root, storage=storage, project_id=_PROJECT_ID, created_at=_T0)
    layout = ProjectLayout(identity.canonical_shared_root)
    locks = ProjectLockManager(layout)
    scope_fences = ScopeFenceStore(layout, project_id=_PROJECT_ID, storage=storage, locks=locks)
    tx = ProjectTx(
        layout,
        project_id=_PROJECT_ID,
        storage=storage,
        locks=locks,
        scope_fences=scope_fences,
        require_class_a_for_multiwriter=False,
    )
    tasks = TaskCellStore(layout, storage=storage, locks=locks)
    service = ExecutionLifecycleService(
        layout,
        project_id=_PROJECT_ID,
        storage=storage,
        locks=locks,
        task_store=tasks,
        project_tx=tx,
    )
    return layout, tasks, service, tx


def _seed_running_task(
    tasks: TaskCellStore,
    tx: ProjectTx,
    task_id: TaskId,
    *,
    attempt_number: int = 1,
    fencing_token: int = 1,
    launch_consumed: bool = True,
) -> ProcessIdentity:
    aid = AttemptId(task_id, attempt_number)
    launch_id = LaunchId(f"lch-{attempt_number:04d}")
    pi = _make_pid(attempt_number)
    claim = TaskActiveClaim(
        attempt_id=aid,
        attempt_number=attempt_number,
        fencing_token=FencingToken(fencing_token),
        machine_name=_MACHINE,
        runtime_id=_RUNTIME_ID,
        registration_generation=_INC,
        acquisition_id=AcquisitionId(f"acq-{attempt_number:04d}"),
        assigned_gpus=(0,),
        assigned_cpus=0,
        authority_mode=AuthorityMode.HOLDER_BOUND,
        clock_evidence=None,
        initial_lease_expires_at=None,
    )
    attempt = TaskCurrentAttempt(
        attempt_id=aid,
        attempt_number=attempt_number,
        phase="running",
        launch_id=launch_id,
        launch_authorized_at=_T0_STR,
        launch_handoff_timeout_seconds=30.0,
        launch_consumed=launch_consumed,
        launch_claimant=_make_claimant(task_id, attempt_number, fencing_token, launch_id) if launch_consumed else None,
        process_identity=pi,
        timestamps={"claimed_at": _T0_STR},
    )
    agg = TaskAggregate(
        task_id=task_id,
        name="r5-c1-task",
        created_at=_T0_STR,
        updated_at=_T0_STR,
        phase="running",
        phase_changed_at=_T0_STR,
        spec_ref=TaskSpecRef(
            lane=Lane.GPU,
            requested_gpus=1,
            requested_cpus=None,
            working_directory="/workspace/exp",
            spec_digest=_digest(f"spec-{task_id.value}"),
            inline_spec={"command": ["python", "train.py"]},
        ),
        placement=TaskPlacement(PlacementMode.MACHINES, (_MACHINE,)),
        scheduling=TaskSchedulingState(queue_rank=10, ready_generation=1),
        actor=TaskActor.from_verified(_WORKER_AGENT_ACTOR),
        submission_op_id=OperationId("sub-001"),
        group_name=None,
        group_seq=None,
        control=TaskControlState(),
        fencing_epoch=fencing_token,
        next_attempt_number=attempt_number + 1,
        active_claim=claim,
        current_attempt=attempt,
    )
    res = tasks.publish_task_via_tx(
        tx,
        task_id,
        expected_rev=ExpectedRevision(Revision(0)),
        tx_id=TxId(f"seed-{task_id.value}"),
        build_update=lambda _cur: (agg, lambda: None, ()),
        updated_at=_T0_STR,
        actor=_WORKER_AGENT_ACTOR,
    )
    assert res.outcome == "won"
    return pi


def _seed_failed_with_detached(
    tasks: TaskCellStore,
    tx: ProjectTx,
    task_id: TaskId,
    *,
    expected_rev: Revision,
    attempt_number: int = 2,
    fencing_token: int = 2,
    detached_hot: tuple[Any, ...],
) -> Revision:
    aid = AttemptId(task_id, attempt_number)
    token = FencingToken(fencing_token)
    tx_id = TxId(f"tx-fail-{task_id.value}")
    att_payload = {
        "schema_version": 1,
        "task_id": task_id.value,
        "attempt_id": aid.value,
        "attempt_number": attempt_number,
        "fencing_token": token.value,
        "tx_id": tx_id.value,
        "phase": "failed",
        "archived_at": _ts(20),
    }
    clm_payload = {
        "schema_version": 1,
        "task_id": task_id.value,
        "attempt_id": aid.value,
        "attempt_number": attempt_number,
        "fencing_token": token.value,
        "tx_id": tx_id.value,
        "archived_at": _ts(20),
    }
    pair_ref = TaskCellStore.build_archive_pair_ref(task_id, attempt_number, token, tx_id, att_payload, clm_payload)

    def _pre_commit() -> None:
        tasks.write_archive_pair(task_id, attempt_number, token, tx_id, att_payload, clm_payload)

    def _build(cur: TaskAggregate | None) -> tuple[TaskAggregate, Any, tuple[Any, ...]]:
        assert cur is not None
        agg = TaskAggregate(
            task_id=task_id,
            name="r5-c1-task",
            created_at=_T0_STR,
            updated_at=_ts(20),
            phase="failed",
            phase_changed_at=_ts(20),
            spec_ref=cur.spec_ref,
            placement=cur.placement,
            scheduling=TaskSchedulingState(queue_rank=10, ready_generation=2),
            actor=TaskActor.from_verified(_CLI_ACTOR),
            submission_op_id=cur.submission_op_id,
            group_name=None,
            group_seq=None,
            control=TaskControlState(),
            fencing_epoch=fencing_token,
            next_attempt_number=attempt_number + 1,
            active_claim=None,
            current_attempt=None,
            last_archive_ref=pair_ref,
            tx_decisions=cur.tx_decisions,
            detached_live_attempts=DetachedAttemptsState(hot=detached_hot),
        )
        return agg, _pre_commit, ()

    res = tasks.publish_task_via_tx(
        tx,
        task_id,
        expected_rev=ExpectedRevision(expected_rev),
        tx_id=tx_id,
        build_update=_build,
        updated_at=_ts(20),
        actor=_CLI_ACTOR,
    )
    assert res.task is not None
    return res.task.rev


def _make_terminating_record(
    *,
    task_id: TaskId,
    attempt_number: int = 1,
    decision_id: str | None = None,
    with_process: bool = True,
    release_due_effect_id: str | None = None,
) -> LocalResponsibilityRecord:
    pi = _make_pid(attempt_number) if with_process else None
    aid = AttemptId(task_id, attempt_number)
    acq_id = AcquisitionId(f"acq-term-{attempt_number}")
    token = FencingToken(attempt_number)
    resolved_did = (
        decision_id
        if decision_id is not None
        else compute_termination_decision_id(
            project_id=_PROJECT_ID,
            binding_gen=_INC,
            acquisition_id=acq_id,
            task_id=task_id,
            attempt_id=aid,
            fencing_token=token,
            cause="cancel_request",
        )
    )
    return LocalResponsibilityRecord(
        schema_version=2,
        acquisition_id=acq_id,
        rev=4,
        state=LocalResponsibilityState.TERMINATING,
        capacity_held=True,
        identity=ResponsibilityIdentity(
            runtime_id=_RUNTIME_ID,
            project_id=_PROJECT_ID,
            shared_root=_SHARED_ROOT,
            machine_name=_MACHINE,
            binding_generation=_INC,
            task_id=task_id,
            group_name=None,
            attempt_id=aid,
            attempt_number=attempt_number,
            fencing_token=token,
        ),
        resources=ResponsibilityResources(
            lane="gpu",
            gpu_ids=(0,),
            cpu_slots=None,
            admission_role="primary",
            admitted_as_borrow=False,
            borrow_grant_id=None,
            gpu_limit_gpus=None,
            group_worker_set_epoch=None,
            worker_state_epoch=None,
        ),
        send_gate=ResponsibilitySendGate(
            tx_id=TxId("tx-claim-1"),
            executor_epoch=Epoch(1),
            request_id=RequestId("req-claim-1"),
            committed_at=_ts(0),
        ),
        execution=ResponsibilityExecution(
            launch_id=LaunchId(f"lch-{attempt_number:04d}"),
            process_identity=pi,
            process_created_at=_ts(1) if with_process else None,
            termination_decision_id=resolved_did,
            termination_reason="cancel_request",
            termination_requested_at=_ts(5),
        ),
        settlement=ResponsibilitySettlement(release_due_effect_id=release_due_effect_id),
        cleanup_receipt=None,
        created_at=_ts(0),
        updated_at=_ts(5),
    )


def _make_termination_decision(
    rec: LocalResponsibilityRecord,
    *,
    state: TerminationState = TerminationState.PENDING,
    shared_commitment: SharedCommitmentState = SharedCommitmentState.PENDING,
) -> TerminationDecision:
    assert rec.identity.attempt_id is not None
    assert rec.identity.fencing_token is not None
    assert rec.execution.process_identity is not None
    assert rec.execution.termination_decision_id is not None
    return TerminationDecision(
        project_id=rec.identity.project_id,
        binding_gen=rec.identity.binding_generation,
        decision_id=rec.execution.termination_decision_id,
        acquisition_id=rec.acquisition_id,
        task_id=rec.identity.task_id,
        attempt_id=rec.identity.attempt_id,
        fencing_token=rec.identity.fencing_token,
        cause="cancel_request",
        process_identity=rec.execution.process_identity,
        state=state,
        shared_commitment=shared_commitment,
        grace_seconds=5.0,
        created_at=_ts(5),
        updated_at=_ts(7),
        shared_committed_at=_ts(6) if shared_commitment is SharedCommitmentState.COMMITTED else None,
        superseded_at=_ts(7) if state is TerminationState.SUPERSEDED else None,
    )


# ---------------------------------------------------------------------------
# T1-F1: Pending cancellation (TERMINATING) must not kill superseded attempt
# ---------------------------------------------------------------------------


def test_t1_f1_commit_termination_signal_refuses_detached_attempt_with_attempt_superseded(tmp_path: Path) -> None:
    _layout, tasks, service, tx = _setup_project(tmp_path)
    tid = _task_id(101)
    pi = _seed_running_task(tasks, tx, tid, attempt_number=1, fencing_token=1, launch_consumed=True)

    sup = service.supersede_active_attempt(
        SupersedeRequest(
            task_id=tid,
            expected_attempt_id=AttemptId(tid, 1),
            expected_fencing_token=FencingToken(1),
            tx_id=TxId("sup-t1f1"),
            updated_at=_ts(5),
        ),
        actor=_CLI_ACTOR,
    )
    assert sup.status == "superseded" and sup.launch_was_unconsumed is False

    with pytest.raises(ConflictError) as exc_info:
        service.commit_termination_signal(
            CommitTerminationRequest(
                task_id=tid,
                attempt_id=AttemptId(tid, 1),
                fencing_token=FencingToken(1),
                decision_id="sig-dec-detached",
                signal_digest=_digest("sig-det"),
                process_identity=pi,
                tx_id=TxId("term-sig-after-supersede"),
                recorded_at=_ts(6),
            ),
            actor=_WORKER_AGENT_ACTOR,
        )
    assert exc_info.value.code == "attempt_superseded"


def test_t1_f1_commit_termination_signal_active_replay_remains_idempotent(tmp_path: Path) -> None:
    _layout, tasks, service, tx = _setup_project(tmp_path)
    tid = _task_id(102)
    pi = _seed_running_task(tasks, tx, tid, attempt_number=1, fencing_token=1, launch_consumed=True)

    req = CommitTerminationRequest(
        task_id=tid,
        attempt_id=AttemptId(tid, 1),
        fencing_token=FencingToken(1),
        decision_id="sig-dec-active",
        signal_digest=_digest("sig-active"),
        process_identity=pi,
        tx_id=TxId("term-sig-active-replay"),
        recorded_at=_ts(5),
    )
    first = service.commit_termination_signal(req, actor=_WORKER_AGENT_ACTOR)
    assert first.status == "committed"
    replay = service.commit_termination_signal(req, actor=_WORKER_AGENT_ACTOR)
    assert replay.status == "replayed"


def test_t1_f1_mark_detached_historical_from_terminating_clears_termination_fields() -> None:
    tid = _task_id(103)
    rec = _make_terminating_record(task_id=tid, release_due_effect_id="eff-release-1")
    nxt = validate_and_apply_transition(
        rec,
        MarkDetachedHistorical(supersede_tx_id=TxId("sup-tx-103")),
        capabilities=_MUT_CAP,
        updated_at=_ts(8),
    )
    assert isinstance(nxt, LocalResponsibilityRecord)
    assert nxt.state is LocalResponsibilityState.LIVE
    assert nxt.capacity_held is True
    assert nxt.execution.detached_historical is True
    assert nxt.execution.termination_decision_id is None
    assert nxt.execution.termination_reason is None
    assert nxt.execution.termination_requested_at is None
    assert nxt.settlement.release_due_effect_id is None


def test_t1_f1_mark_detached_historical_from_terminating_requires_process_identity() -> None:
    tid = _task_id(104)
    rec = _make_terminating_record(task_id=tid, with_process=False)
    with pytest.raises(ResponsibilityTransitionError) as exc_info:
        validate_and_apply_transition(
            rec,
            MarkDetachedHistorical(supersede_tx_id=TxId("sup-tx-104")),
            capabilities=_MUT_CAP,
            updated_at=_ts(8),
        )
    assert exc_info.value.code == "state_invariant_violated"


def test_t1_f1_reconcile_terminating_superseded_pending_suppresses_signal_and_detaches() -> None:
    tid = _task_id(105)
    rec = _make_terminating_record(task_id=tid)
    dec = _make_termination_decision(
        rec,
        state=TerminationState.PENDING,
        shared_commitment=SharedCommitmentState.PENDING,
    )
    sup_tx = TxId("sup-tx-105")
    obs = SharedAttemptObservation(observed=True, superseded=True, supersede_tx_id=sup_tx)
    plan = plan_attempt_reconciliation(
        rec,
        evidence=EvidenceBundle(terminations=(dec,)),
        wrapper_probe=None,
        pgid_probe=None,
        shared_obs=obs,
        handoff_active=False,
        capabilities=_TERM_CAPS,
        now_utc=_ts(8),
    )
    assert len(plan.actions) == 2
    term_act, tr_act = plan.actions
    assert isinstance(term_act, CreateOrAdvanceTermination)
    assert term_act.mark_superseded is True
    assert term_act.step_signal is False
    assert isinstance(tr_act, SubmitResponsibilityTransition)
    assert isinstance(tr_act.transition, MarkDetachedHistorical)
    assert tr_act.transition.supersede_tx_id == sup_tx
    assert not any(isinstance(a, SubmitSharedSync) for a in plan.actions)


def test_t1_f1_reconcile_terminating_superseded_already_superseded_or_missing_dec_detaches() -> None:
    tid = _task_id(106)
    rec = _make_terminating_record(task_id=tid)
    sup_tx = TxId("sup-tx-106")
    obs = SharedAttemptObservation(observed=True, superseded=True, supersede_tx_id=sup_tx)

    # Local decision already marked SUPERSEDED
    dec_sup = _make_termination_decision(
        rec,
        state=TerminationState.SUPERSEDED,
        shared_commitment=SharedCommitmentState.PENDING,
    )
    plan_sup = plan_attempt_reconciliation(
        rec,
        evidence=EvidenceBundle(terminations=(dec_sup,)),
        wrapper_probe=None,
        pgid_probe=None,
        shared_obs=obs,
        handoff_active=False,
        capabilities=_TERM_CAPS,
        now_utc=_ts(8),
    )
    assert len(plan_sup.actions) == 1
    assert isinstance(plan_sup.actions[0], SubmitResponsibilityTransition)
    assert isinstance(plan_sup.actions[0].transition, MarkDetachedHistorical)

    # Local decision missing while observation already reports superseded
    plan_none = plan_attempt_reconciliation(
        rec,
        evidence=EvidenceBundle(terminations=()),
        wrapper_probe=None,
        pgid_probe=None,
        shared_obs=obs,
        handoff_active=False,
        capabilities=_TERM_CAPS,
        now_utc=_ts(8),
    )
    assert len(plan_none.actions) == 1
    assert isinstance(plan_none.actions[0], SubmitResponsibilityTransition)
    assert isinstance(plan_none.actions[0].transition, MarkDetachedHistorical)


def test_t1_f1_reconcile_terminating_superseded_after_shared_commit_keeps_stepping() -> None:
    tid = _task_id(107)
    rec = _make_terminating_record(task_id=tid)
    dec = _make_termination_decision(
        rec,
        state=TerminationState.SIGNAL_COMMITTED,
        shared_commitment=SharedCommitmentState.COMMITTED,
    )
    obs = SharedAttemptObservation(observed=True, superseded=True, supersede_tx_id=TxId("sup-tx-107"))
    plan = plan_attempt_reconciliation(
        rec,
        evidence=EvidenceBundle(terminations=(dec,)),
        wrapper_probe=None,
        pgid_probe=None,
        shared_obs=obs,
        handoff_active=False,
        capabilities=_TERM_CAPS,
        now_utc=_ts(8),
    )
    assert len(plan.actions) == 1
    assert isinstance(plan.actions[0], CreateOrAdvanceTermination)
    assert plan.actions[0].step_signal is True


# ---------------------------------------------------------------------------
# T1-F5: Ordinary retry rejects detached_live_attempts
# ---------------------------------------------------------------------------


def test_t1_f5_retry_rejects_when_detached_live_attempts_present(tmp_path: Path) -> None:
    _layout, tasks, service, tx = _setup_project(tmp_path)
    tid = _task_id(201)
    _seed_running_task(tasks, tx, tid, attempt_number=1, fencing_token=1, launch_consumed=True)

    sup = service.supersede_active_attempt(
        SupersedeRequest(
            task_id=tid,
            expected_attempt_id=AttemptId(tid, 1),
            expected_fencing_token=FencingToken(1),
            tx_id=TxId("sup-t1f5"),
            updated_at=_ts(5),
        ),
        actor=_CLI_ACTOR,
    )
    assert sup.status == "superseded" and sup.launch_was_unconsumed is False
    detached_snap = tasks.read_task(tid, ensure_durable=True)
    assert detached_snap is not None
    assert detached_snap.detached_live_attempts.total_live_count == 1

    # Seed failed latest attempt #2 while detached attempt #1 remains live.
    failed_rev = _seed_failed_with_detached(
        tasks,
        tx,
        tid,
        expected_rev=detached_snap.rev,
        attempt_number=2,
        fencing_token=2,
        detached_hot=detached_snap.detached_live_attempts.hot,
    )

    with pytest.raises(ConflictError) as exc_info:
        service.retry_task(
            tid,
            expected_rev=failed_rev.value,
            tx_id=TxId("retry-with-detached"),
            updated_at=_ts(25),
            actor=_CLI_ACTOR,
        )
    assert exc_info.value.code == "detached_live_attempts_present"

    # Once detached attempt #1 settles historically, ordinary retry succeeds.
    settled = service.commit_historical_terminal(
        CommitHistoricalTerminalRequest(
            task_id=tid,
            attempt_id=AttemptId(tid, 1),
            fencing_token=FencingToken(1),
            terminal_phase="cancelled",
            exit_code=-15,
            signal=15,
            tx_id=TxId("hist-settle-1"),
            completed_at=_ts(26),
        ),
        actor=_WORKER_AGENT_ACTOR,
    )
    assert settled.status == "committed"
    assert settled.task is not None
    assert settled.task.detached_live_attempts.total_live_count == 0

    retried = service.retry_task(
        tid,
        expected_rev=settled.task.rev.value,
        tx_id=TxId("retry-after-settle"),
        updated_at=_ts(27),
        actor=_CLI_ACTOR,
    )
    assert retried.phase == "queued"


# ---------------------------------------------------------------------------
# T1-F6: Guardian drain repeatedly SIGKILLs newly forked survivors
# ---------------------------------------------------------------------------


def test_t1_f6_guardian_drain_resignals_newly_forked_survivors_with_sigkill(monkeypatch: pytest.MonkeyPatch) -> None:
    scans = iter(
        [
            [(101, 1001)],  # initial scan -> SIGTERM
            [(101, 1001)],  # term grace scan -> exit term loop -> pre-loop SIGKILL
            [(101, 1001), (202, 2002)],  # kill loop scan 1: newly forked descendant 202
            [(202, 2002)],  # kill loop scan 2: 202 still alive -> SIGKILL again
            [],  # kill loop scan 3: group empty -> return
        ]
    )
    signals_sent: list[tuple[list[tuple[int, int]], int]] = []
    clock = [0.0]

    def _fake_monotonic() -> float:
        clock[0] += 0.5
        return clock[0]

    monkeypatch.setattr(guardian, "_reap_adopted_children", lambda: None)
    monkeypatch.setattr(guardian, "_list_surviving_pgid_members", lambda _pgid, _self: next(scans))
    monkeypatch.setattr(
        guardian,
        "_signal_verified_pgid_members",
        lambda _pgid, _self, members, sig: signals_sent.append((list(members), int(sig))),
    )
    monkeypatch.setattr(guardian.time, "monotonic", _fake_monotonic)
    monkeypatch.setattr(guardian.time, "sleep", lambda _s: None)
    monkeypatch.setattr(guardian, "_DRAIN_TERM_GRACE_S", 1.0)
    monkeypatch.setattr(guardian, "_DRAIN_KILL_TIMEOUT_S", 5.0)

    guardian._drain_process_group(9999)

    assert signals_sent == [
        ([(101, 1001)], int(signal.SIGTERM)),
        ([(101, 1001)], int(signal.SIGKILL)),
        ([(101, 1001), (202, 2002)], int(signal.SIGKILL)),
        ([(202, 2002)], int(signal.SIGKILL)),
    ]


def test_t1_f1_terminating_unobserved_requests_observation_before_commit_signal() -> None:
    from qqtools.plugins.qexp.execution.ports import ObserveAttemptRequest

    tid = _task_id(108)
    rec = _make_terminating_record(task_id=tid)
    dec = _make_termination_decision(
        rec,
        state=TerminationState.PENDING,
        shared_commitment=SharedCommitmentState.PENDING,
    )
    plan = plan_attempt_reconciliation(
        rec,
        evidence=EvidenceBundle(terminations=(dec,)),
        wrapper_probe=None,
        pgid_probe=None,
        shared_obs=SharedAttemptObservation(observed=False),
        handoff_active=False,
        capabilities=_TERM_CAPS,
        now_utc=_ts(8),
    )
    assert plan.needs_shared_observation is True
    assert isinstance(plan.actions[0], SubmitSharedSync)
    assert isinstance(plan.actions[0].request, ObserveAttemptRequest)


def test_t1_f1_worker_conflict_to_supervisor_reobserve_and_detach() -> None:
    from types import SimpleNamespace

    from qqtools.plugins.qexp.entry import worker as _worker
    from qqtools.plugins.qexp.execution.ports import ExecutionSyncResult
    from qqtools.plugins.qexp.execution.supervisor import AttemptSupervisor
    from qqtools.plugins.qexp.isolation import CommitTerminationSignalRequestPayload
    from qqtools.plugins.qexp.kernel import (
        AuthorityStatus,
        EffectStatus,
        TxDecisionStatus,
        WorkBudget,
        WorkBudgetPolicy,
    )

    tid = _task_id(109)
    rec = _make_terminating_record(task_id=tid)
    dec = _make_termination_decision(
        rec,
        state=TerminationState.PENDING,
        shared_commitment=SharedCommitmentState.PENDING,
    )
    assert rec.identity.attempt_id is not None
    assert rec.identity.fencing_token is not None
    assert rec.execution.process_identity is not None

    # 1. Worker translates ConflictError("attempt_superseded") into PROVEN_NO_EFFECT / SEALED_REJECTED.
    class _SupersedingStore:
        def commit_termination_signal(self, _req: Any, *, actor: Any, fence: Any) -> Any:
            raise ConflictError("attempt_superseded", "superseded into detached_live_attempts")

    env = SimpleNamespace(
        request_id=RequestId("req-term-sup-1"),
        tx_id=TxId("tx-term-sup-1"),
        payload=CommitTerminationSignalRequestPayload(
            task_id=tid,
            attempt_id=rec.identity.attempt_id,
            fencing_token=rec.identity.fencing_token,
            decision_id=OperationId(dec.decision_id),
            signal_kind="cancel_request",
            requested_at=_ts(6),
            process_identity=rec.execution.process_identity,
        ),
    )
    ctx = SimpleNamespace(store=_SupersedingStore(), actor=_WORKER_AGENT_ACTOR, mutation_fence=None)
    hres = _worker._handle_termination_signal(ctx, env, WorkBudget(WorkBudgetPolicy(), clock_ns=lambda: 0))
    assert hres.effect_status is EffectStatus.PROVEN_NO_EFFECT
    assert hres.payload.decision is TxDecisionStatus.SEALED_REJECTED
    assert hres.reason is not None and hres.reason.code == "attempt_superseded"

    # 2. Supervisor _merge_sync_result clears obs.observed on rejected commit_termination_signal.
    sup = object.__new__(AttemptSupervisor)
    sup._pending_sync = {
        env.request_id: (
            rec.acquisition_id,
            _PROJECT_ID,
            rec.identity.attempt_id,
            "commit_termination_signal",
            dec.decision_id,
        )
    }
    sup._obs = {rec.acquisition_id: (SharedAttemptObservation(observed=True), 1.0)}
    sup._committed_terms = {}
    sup._reconcile_backoff = {}
    sync_res = ExecutionSyncResult(
        request_id=env.request_id,
        authority_status=AuthorityStatus.CURRENT,
        effect_status=hres.effect_status,
        decision_status=hres.payload.decision,
        payload={"operation_kind": "commit_termination_signal", "decision_id": dec.decision_id},
        reason=hres.reason,
    )
    sup._merge_sync_result(sync_res, WorkBudget(WorkBudgetPolicy(), clock_ns=lambda: 0))
    assert sup._obs[rec.acquisition_id][0].observed is False

    # 3. Re-observation reports superseded=True -> local decision marked SUPERSEDED + MarkDetachedHistorical.
    sup_tx = TxId("sup-tx-109")
    plan = plan_attempt_reconciliation(
        rec,
        evidence=EvidenceBundle(terminations=(dec,)),
        wrapper_probe=None,
        pgid_probe=None,
        shared_obs=SharedAttemptObservation(observed=True, superseded=True, supersede_tx_id=sup_tx),
        handoff_active=False,
        capabilities=_TERM_CAPS,
        now_utc=_ts(8),
    )
    assert len(plan.actions) == 2
    assert isinstance(plan.actions[0], CreateOrAdvanceTermination)
    assert plan.actions[0].mark_superseded is True
    assert isinstance(plan.actions[1], SubmitResponsibilityTransition)
    assert isinstance(plan.actions[1].transition, MarkDetachedHistorical)
    assert plan.actions[1].transition.supersede_tx_id == sup_tx
