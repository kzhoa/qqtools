"""Integration tests for ``qexp_v2.project.execution_lifecycle``."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AttemptId,
    AuthorityMode,
    BootId,
    CapabilityDeniedError,
    ClockObservation,
    ClockProviderKind,
    ConflictError,
    Digest,
    Epoch,
    FencingToken,
    GroupName,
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
    Revision,
    RuntimeId,
    ScopeKey,
    TaskId,
    TaskPlacement,
    TxId,
    TxSubjectKind,
    VerifiedActor,
)
from qqtools.plugins.qexp.project.events import DomainEvent, TaskUpsertedEvent
from qqtools.plugins.qexp.project.execution_lifecycle import (
    CommitHistoricalTerminalRequest,
    CommitTerminalRequest,
    CommitTerminationRequest,
    ExecutionLifecycleService,
    ExpirePrelaunchRequest,
    SupersedeRequest,
    SyncRunningRequest,
)
from qqtools.plugins.qexp.project.format import initialize_shared_root
from qqtools.plugins.qexp.project.layout import (
    TASK_MAX_BYTES,
    ProjectLayout,
    observation_shard_scope_key,
    ready_owner_scope_key,
)
from qqtools.plugins.qexp.project.lease import TaskLeaseRecord, write_task_lease
from qqtools.plugins.qexp.project.locks import ProjectLockManager
from qqtools.plugins.qexp.project.scope_fence import ScopeFenceStore
from qqtools.plugins.qexp.project.task_cell import (
    ReleaseDueRecord,
    TaskActiveClaim,
    TaskActor,
    TaskAggregate,
    TaskCellStore,
    TaskControlState,
    TaskCurrentAttempt,
    TaskPublishResult,
    TaskSchedulingState,
    TaskSpecRef,
    TxDecisionRecord,
)
from qqtools.plugins.qexp.project.tx import ProjectTx
from qqtools.plugins.qexp.storage import DurableStore, canonical_json_digest

_T0 = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
_T0_STR = "2026-12-21T12:00:00Z"
_PROJECT_ID = ProjectId("proj-exec-lifecycle")
_MACHINE = MachineName("gpu-01")
_MACHINE_2 = MachineName("gpu-02")
_RUNTIME_ID = RuntimeId("a" * 64)
_BOOT_ID = BootId("12345678-1234-5678-1234-567812345678")
_HOST_ID = HostId("host-gpu-01")
_INC = Incarnation("b" * 32)
_GROUP = GroupName("exp-a")

_AGENT_ACTOR = VerifiedActor.for_principal(
    PrincipalKind.LIVE_AGENT,
    machine_name=_MACHINE,
    runtime_id=_RUNTIME_ID,
    executor_epoch=Epoch(1),
    registration_generation=_INC,
)
_WORKER_AGENT_ACTOR = VerifiedActor.for_principal(
    PrincipalKind.WORKER,
    delegator=PrincipalKind.LIVE_AGENT,
    machine_name=_MACHINE,
    runtime_id=_RUNTIME_ID,
    executor_epoch=Epoch(1),
    registration_generation=_INC,
)
_CLI_ACTOR = VerifiedActor.for_principal(
    PrincipalKind.CLI,
    machine_name=_MACHINE,
)
_WORKER_CLI_ACTOR = VerifiedActor.for_principal(
    PrincipalKind.WORKER,
    delegator=PrincipalKind.CLI,
    machine_name=_MACHINE,
)
_CLI_DRAIN_ACTOR = VerifiedActor.for_principal(
    PrincipalKind.CLI_DRAIN,
    machine_name=_MACHINE,
)


@dataclass
class _RecordingSink:
    locks: ProjectLockManager
    events: list[DomainEvent] = field(default_factory=list)
    held_during_dispatch: list[tuple[Any, ...]] = field(default_factory=list)

    def on_committed_events(self, events: tuple[DomainEvent, ...]) -> None:
        self.held_during_dispatch.append(self.locks.held_locks())
        self.events.extend(events)


def _ts(offset_seconds: int) -> str:
    return (_T0 + timedelta(seconds=offset_seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _task_id(seed: int) -> TaskId:
    return TaskId.from_entropy(seed.to_bytes(8, "big"))


def _digest(label: str) -> Digest:
    return Digest(canonical_json_digest({"label": label}))


def _tx_hash(tx_id: str) -> str:
    return hashlib.sha256(tx_id.encode("utf-8")).hexdigest()[:16]


def _setup(
    tmp_path: Path,
) -> tuple[
    ProjectLayout,
    DurableStore,
    ProjectLockManager,
    TaskCellStore,
    ScopeFenceStore,
    _RecordingSink,
    ExecutionLifecycleService,
]:
    root = tmp_path / ".qexp"
    store = DurableStore()
    identity = initialize_shared_root(root, storage=store, project_id=_PROJECT_ID, created_at=_T0)
    layout = ProjectLayout(identity.canonical_shared_root)
    locks = ProjectLockManager(layout)
    sink = _RecordingSink(locks=locks)
    scope_fences = ScopeFenceStore(layout, project_id=_PROJECT_ID, storage=store, locks=locks)
    tx = ProjectTx(
        layout,
        project_id=_PROJECT_ID,
        storage=store,
        locks=locks,
        scope_fences=scope_fences,
        projection_sink=sink,
        require_class_a_for_multiwriter=False,
    )
    tasks = TaskCellStore(layout, storage=store, locks=locks)
    service = ExecutionLifecycleService(
        layout,
        project_id=_PROJECT_ID,
        storage=store,
        locks=locks,
        task_store=tasks,
        project_tx=tx,
    )
    return layout, store, locks, tasks, scope_fences, sink, service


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


def _make_pid(attempt_number: int) -> ProcessIdentity:
    return ProcessIdentity(
        host_id=_HOST_ID,
        boot_id=_BOOT_ID,
        pid_ns=4026531836,
        wrapper_pid=1000 + attempt_number,
        wrapper_start_ticks=5000 + attempt_number,
        process_group_id=2000 + attempt_number,
        process_group_start_ticks=6000 + attempt_number,
    )


def _seed_task(
    tasks: TaskCellStore,
    task_id: TaskId,
    *,
    phase: str = "queued",
    attempt_number: int | None = None,
    fencing_token: int | None = None,
    authority_mode: AuthorityMode = AuthorityMode.HOLDER_BOUND,
    attempt_phase: str = "starting",
    launch_consumed: bool = False,
    with_process_identity: bool = False,
    lease_expires_at: str | None = None,
    holder_bound_seconds: float = 0.05,
    cleanup_pending: bool = False,
    cancellation_requested_at: str | None = None,
    extra_releases: tuple[ReleaseDueRecord, ...] = (),
    store: DurableStore | None = None,
    layout: ProjectLayout | None = None,
    locks: ProjectLockManager | None = None,
) -> TaskAggregate:
    claim: TaskActiveClaim | None = None
    attempt: TaskCurrentAttempt | None = None
    fencing_epoch = 0
    next_attempt_number = 1
    if attempt_number is not None:
        tok = fencing_token if fencing_token is not None else attempt_number
        aid = AttemptId(task_id, attempt_number)
        launch_id = LaunchId(f"lch-{attempt_number:04d}") if authority_mode is AuthorityMode.HOLDER_BOUND else None
        clock_evidence = None
        if authority_mode is AuthorityMode.BOUNDED_LEASE:
            clock_evidence = {
                "observation_id": f"obs-holder-{attempt_number}",
                "provider": "chrony",
                "bound_seconds": holder_bound_seconds,
            }
        claim = TaskActiveClaim(
            attempt_id=aid,
            attempt_number=attempt_number,
            fencing_token=FencingToken(tok),
            machine_name=_MACHINE,
            runtime_id=_RUNTIME_ID,
            registration_generation=_INC,
            acquisition_id=AcquisitionId(f"acq-{attempt_number:04d}"),
            assigned_gpus=(0,),
            assigned_cpus=0,
            authority_mode=authority_mode,
            clock_evidence=clock_evidence,
            initial_lease_expires_at=lease_expires_at if authority_mode is AuthorityMode.BOUNDED_LEASE else None,
        )
        claimant = (
            _make_claimant(task_id, attempt_number, tok, launch_id)
            if (launch_consumed and launch_id is not None)
            else None
        )
        pid = _make_pid(attempt_number) if with_process_identity else None
        attempt = TaskCurrentAttempt(
            attempt_id=aid,
            attempt_number=attempt_number,
            phase=attempt_phase,  # type: ignore[arg-type]
            launch_id=launch_id,
            launch_authorized_at=_T0_STR if launch_id is not None else None,
            launch_handoff_timeout_seconds=30.0 if launch_id is not None else None,
            launch_consumed=launch_consumed,
            launch_claimant=claimant,
            process_identity=pid,
            timestamps={"claimed_at": _T0_STR},
        )
        fencing_epoch = tok
        next_attempt_number = attempt_number + 1

    agg = TaskAggregate(
        task_id=task_id,
        name="train-model",
        created_at=_T0_STR,
        updated_at=_T0_STR,
        phase=phase,  # type: ignore[arg-type]
        phase_changed_at=_T0_STR,
        spec_ref=TaskSpecRef(
            lane=Lane.GPU,
            requested_gpus=1,
            requested_cpus=None,
            working_directory="/workspace/exp",
            spec_digest=_digest(f"spec-{task_id.value}"),
            inline_spec={"command": ["python", "train.py"]},
        ),
        placement=TaskPlacement(PlacementMode.GROUP, ()),
        scheduling=TaskSchedulingState(queue_rank=10, ready_generation=1),
        actor=TaskActor.from_verified(_AGENT_ACTOR),
        submission_op_id=OperationId("sub-001"),
        group_name=_GROUP,
        group_seq=1,
        control=TaskControlState(
            cancellation_requested_at=cancellation_requested_at,
            cleanup_pending=cleanup_pending,
        ),
        fencing_epoch=fencing_epoch,
        next_attempt_number=next_attempt_number,
        active_claim=claim,
        current_attempt=attempt,
    )
    tx_id = TxId(f"seed-{task_id.value}")
    tx_for_seed = ProjectTx(
        tasks._layout,
        project_id=_PROJECT_ID,
        storage=tasks._storage,
        locks=tasks._locks,
        require_class_a_for_multiwriter=False,
    )
    if extra_releases:
        res = tasks.publish_task_via_tx(
            tx_for_seed,
            task_id,
            expected_rev=_expected(0),
            tx_id=tx_id,
            build_update=lambda _cur: (
                replace(agg, tx_decisions=agg.tx_decisions),
                lambda: None,
                (),
            ),
            actor=_AGENT_ACTOR,
            updated_at=_T0_STR,
        )
        assert res.outcome == "won" and res.task is not None
        current = res.task
        tx2 = TxId(f"seed-rel-{task_id.value}")
        next_agg, pre_commit = tasks.prepare_overflows(
            current, tx_id=tx2, add_releases=extra_releases, updated_at=_T0_STR
        )
        res2 = tasks.publish_task_via_tx(
            tx_for_seed,
            task_id,
            expected_rev=_expected(current.rev.value),  # type: ignore[union-attr]
            tx_id=tx2,
            build_update=lambda _cur: (next_agg, pre_commit, ()),
            actor=_AGENT_ACTOR,
            updated_at=_T0_STR,
        )
        assert res2.outcome == "won" and res2.task is not None
        return res2.task

    res = tasks.publish_task_via_tx(
        tx_for_seed,
        task_id,
        expected_rev=_expected(0),
        tx_id=tx_id,
        build_update=lambda _cur: (agg, lambda: None, ()),
        actor=_AGENT_ACTOR,
        updated_at=_T0_STR,
    )
    assert res.outcome == "won" and res.task is not None
    if (
        lease_expires_at is not None
        and attempt_number is not None
        and store is not None
        and layout is not None
        and locks is not None
    ):
        tok = fencing_token if fencing_token is not None else attempt_number
        write_task_lease(
            layout,
            storage=store,
            locks=locks,
            record=TaskLeaseRecord(
                task_id=task_id,
                attempt_id=AttemptId(task_id, attempt_number),
                fencing_token=FencingToken(tok),
                machine_name=_MACHINE,
                lease_seq=1,
                renewed_at=_T0_STR,
                lease_expires_at=lease_expires_at,
                clock_observation_id=f"obs-holder-{attempt_number}",
                clock_error_bound_seconds=holder_bound_seconds,
            ),
        )
    return res.task


def _expected(rev: int) -> Any:
    from qqtools.plugins.qexp.kernel import ExpectedRevision

    return ExpectedRevision(Revision(rev))


def _attach_next_attempt(
    tasks: TaskCellStore,
    tx: ProjectTx,
    task_id: TaskId,
    attempt_number: int,
    *,
    launch_consumed: bool = True,
) -> TaskAggregate:
    head = tasks.read_task(task_id, ensure_durable=True)
    assert head is not None and head.rev is not None
    token = max(head.fencing_epoch, attempt_number) + 1
    aid = AttemptId(task_id, attempt_number)
    launch_id = LaunchId(f"lch-{attempt_number:04d}")
    claim = TaskActiveClaim(
        attempt_id=aid,
        attempt_number=attempt_number,
        fencing_token=FencingToken(token),
        machine_name=_MACHINE,
        runtime_id=_RUNTIME_ID,
        registration_generation=_INC,
        acquisition_id=AcquisitionId(f"acq-{attempt_number:04d}"),
        assigned_gpus=(0,),
        assigned_cpus=0,
        authority_mode=AuthorityMode.HOLDER_BOUND,
    )
    claimant = _make_claimant(task_id, attempt_number, token, launch_id) if launch_consumed else None
    attempt = TaskCurrentAttempt(
        attempt_id=aid,
        attempt_number=attempt_number,
        phase="starting",
        launch_id=launch_id,
        launch_authorized_at=_T0_STR,
        launch_handoff_timeout_seconds=30.0,
        launch_consumed=launch_consumed,
        launch_claimant=claimant,
        timestamps={"claimed_at": _T0_STR},
    )
    claim_tx = TxId(f"claim-{attempt_number:04d}")
    nonce = f"{attempt_number:032x}"
    decision = TxDecisionRecord(
        tx_id=claim_tx,
        subject_kind=TxSubjectKind.COMMIT_CLAIM,
        op_kind="commit_claim",
        outcome="committed",
        commit_nonce=nonce,
        input_digest=_digest(f"claim-{attempt_number}"),
        rev=head.rev.value + 1,
        summary={"attempt_id": aid.value, "fencing_token": token},
    )
    next_agg, pre_commit = tasks.prepare_overflows(
        head,
        tx_id=claim_tx,
        add_decisions=(decision,),
        updated_at=_ts(attempt_number),
        phase="running",
        phase_changed_at=_ts(attempt_number),
        fencing_epoch=token,
        next_attempt_number=attempt_number + 1,
        active_claim=claim,
        current_attempt=attempt,
    )
    res = tasks.publish_task_via_tx(
        tx,
        task_id,
        expected_rev=_expected(head.rev.value),
        tx_id=claim_tx,
        commit_nonce=nonce,
        build_update=lambda _cur: (next_agg, pre_commit, ()),
        actor=_AGENT_ACTOR,
        updated_at=_ts(attempt_number),
    )
    assert res.outcome == "won" and res.task is not None
    return res.task


def test_sync_running_attempt_transitions_and_rejects_unconsumed(tmp_path: Path) -> None:
    _layout, _store, _locks, tasks, _fences, sink, service = _setup(tmp_path)

    # Reject unconsumed launch
    tid_unconsumed = _task_id(1)
    _seed_task(tasks, tid_unconsumed, phase="running", attempt_number=1, launch_consumed=False)
    with pytest.raises(ConflictError, match="launch is consumed"):
        service.sync_running_attempt(
            SyncRunningRequest(
                task_id=tid_unconsumed,
                attempt_id=AttemptId(tid_unconsumed, 1),
                fencing_token=FencingToken(1),
                process_identity=_make_pid(1),
                tx_id=TxId("sync-unconsumed"),
            ),
            actor=_WORKER_AGENT_ACTOR,
        )

    # Succeed when starting with launch_consumed=True
    tid = _task_id(2)
    _seed_task(tasks, tid, phase="queued", attempt_number=1, attempt_phase="starting", launch_consumed=True)
    req = SyncRunningRequest(
        task_id=tid,
        attempt_id=AttemptId(tid, 1),
        fencing_token=FencingToken(1),
        process_identity=_make_pid(1),
        launch_claimant=_make_claimant(tid, 1, 1, LaunchId("lch-0001")),
        tx_id=TxId("sync-ok-1"),
        running_at=_ts(5),
    )
    outcome = service.sync_running_attempt(req, actor=_WORKER_AGENT_ACTOR)
    assert outcome.status == "committed"
    assert outcome.task is not None
    assert outcome.task.phase == "running"
    assert outcome.task.current_attempt is not None
    assert outcome.task.current_attempt.phase == "running"
    assert outcome.task.current_attempt.process_identity == _make_pid(1)
    assert outcome.task.current_attempt.timestamps["running_at"] == _ts(5)
    assert outcome.decision is not None
    assert outcome.decision.subject_kind is TxSubjectKind.TERMINAL_ATTEMPT
    assert outcome.decision.op_kind == "sync_running"
    assert len(sink.events) == 1
    assert isinstance(sink.events[0], TaskUpsertedEvent)
    assert sink.events[0].entered_terminal is False
    assert sink.held_during_dispatch == [()]

    # Idempotent replay emits no extra event
    replay = service.sync_running_attempt(req, actor=_WORKER_AGENT_ACTOR)
    assert replay.status == "replayed"
    assert len(sink.events) == 1


def test_commit_termination_signal_invariant_9_active_and_detached(tmp_path: Path) -> None:
    _layout, _store, _locks, tasks, _fences, sink, service = _setup(tmp_path)
    assert PrincipalCapabilities.PUBLISH_EXECUTION_STATE in _WORKER_AGENT_ACTOR.capabilities
    assert PrincipalCapabilities.SEND_SIGNAL not in _WORKER_AGENT_ACTOR.capabilities

    tid = _task_id(3)
    _seed_task(
        tasks,
        tid,
        phase="running",
        attempt_number=1,
        attempt_phase="running",
        launch_consumed=True,
        with_process_identity=True,
    )
    active_req = CommitTerminationRequest(
        task_id=tid,
        attempt_id=AttemptId(tid, 1),
        fencing_token=FencingToken(1),
        decision_id="sig-dec-1",
        signal_digest=_digest("sig-1"),
        process_identity=_make_pid(1),
        signal=15,
        tx_id=TxId("term-sig-active"),
        recorded_at=_ts(10),
    )

    # Denied when lacking PUBLISH_EXECUTION_STATE
    for bad_actor in (_CLI_ACTOR, _WORKER_CLI_ACTOR, _CLI_DRAIN_ACTOR):
        with pytest.raises(CapabilityDeniedError):
            service.commit_termination_signal(active_req, actor=bad_actor)

    # Succeeds with WORKER(LIVE_AGENT) without SEND_SIGNAL
    outcome = service.commit_termination_signal(active_req, actor=_WORKER_AGENT_ACTOR)
    assert outcome.status == "committed"
    assert outcome.target == "active"
    assert outcome.task is not None
    assert outcome.task.active_claim is not None
    assert outcome.task.active_claim.termination_decision is not None
    assert outcome.task.active_claim.termination_decision["decision_id"] == "sig-dec-1"
    assert outcome.task.active_claim.termination_decision["digest"] == _digest("sig-1").value
    assert outcome.decision is not None
    assert outcome.decision.subject_kind is TxSubjectKind.TERMINATION_SIGNAL
    assert isinstance(sink.events[-1], TaskUpsertedEvent)
    assert sink.events[-1].entered_terminal is False

    # Replay is idempotent
    replay = service.commit_termination_signal(active_req, actor=_WORKER_AGENT_ACTOR)
    assert replay.status == "replayed"
    assert replay.target == "active"

    # Superseding an attempt whose termination has already been acknowledged is forbidden.
    with pytest.raises(ConflictError, match="termination has already been acknowledged"):
        service.supersede_active_attempt(
            SupersedeRequest(
                task_id=tid,
                expected_attempt_id=AttemptId(tid, 1),
                expected_fencing_token=FencingToken(1),
                tx_id=TxId("sup-det-sig-forbidden"),
                updated_at=_ts(12),
            ),
            actor=_CLI_ACTOR,
        )

    # On a fresh attempt without an acked termination, supersede into detached_live_attempts
    # and verify termination signal works on the detached attempt.
    tid_det = _task_id(4)
    _seed_task(
        tasks,
        tid_det,
        phase="running",
        attempt_number=1,
        attempt_phase="running",
        launch_consumed=True,
        with_process_identity=True,
    )
    sup = service.supersede_active_attempt(
        SupersedeRequest(
            task_id=tid_det,
            expected_attempt_id=AttemptId(tid_det, 1),
            expected_fencing_token=FencingToken(1),
            tx_id=TxId("sup-det-sig"),
            updated_at=_ts(12),
        ),
        actor=_CLI_ACTOR,
    )
    assert sup.status == "superseded" and sup.launch_was_unconsumed is False
    tx_helper = ProjectTx(
        tasks._layout,
        project_id=_PROJECT_ID,
        storage=tasks._storage,
        locks=tasks._locks,
        require_class_a_for_multiwriter=False,
    )
    _attach_next_attempt(tasks, tx_helper, tid_det, 2, launch_consumed=True)

    # T1-F1: ordinary commit_termination_signal MUST reject an explicitly superseded detached attempt
    # so pending cancellation cannot kill the process the operator elected to leave running.
    with pytest.raises(ConflictError) as det_exc:
        service.commit_termination_signal(
            CommitTerminationRequest(
                task_id=tid_det,
                attempt_id=AttemptId(tid_det, 1),
                fencing_token=FencingToken(1),
                decision_id="sig-dec-detached",
                signal_digest=_digest("sig-det"),
                process_identity=_make_pid(1),
                tx_id=TxId("term-sig-detached"),
                recorded_at=_ts(15),
            ),
            actor=_WORKER_AGENT_ACTOR,
        )
    assert det_exc.value.code == "attempt_superseded"
    latest_det = tasks.read_task(tid_det, ensure_durable=True)
    assert latest_det is not None and latest_det.active_claim is not None
    assert latest_det.active_claim.attempt_id == AttemptId(tid_det, 2)
    assert latest_det.active_claim.termination_decision is None


def test_commit_terminal_archives_before_cas_and_replays(tmp_path: Path) -> None:
    layout, _store, _locks, tasks, _fences, sink, service = _setup(tmp_path)
    for idx, term_phase in enumerate(("succeeded", "failed", "cancelled"), start=10):
        tid = _task_id(idx)
        _seed_task(
            tasks,
            tid,
            phase="running",
            attempt_number=1,
            attempt_phase="running",
            launch_consumed=True,
            with_process_identity=True,
        )
        tx_id = TxId(f"term-{term_phase}")
        req = CommitTerminalRequest(
            task_id=tid,
            attempt_id=AttemptId(tid, 1),
            fencing_token=FencingToken(1),
            terminal_phase=term_phase,  # type: ignore[arg-type]
            tx_id=tx_id,
            completed_at=_ts(20),
            exit_code=0 if term_phase == "succeeded" else 1,
            reason=f"done_{term_phase}",
        )
        with pytest.raises(CapabilityDeniedError):
            service.commit_terminal(req, actor=_CLI_ACTOR)

        outcome = service.commit_terminal(req, actor=_WORKER_AGENT_ACTOR)
        assert outcome.status == "committed"
        assert outcome.task is not None
        assert outcome.task.phase == term_phase
        assert outcome.task.active_claim is None
        assert outcome.task.current_attempt is None
        assert outcome.archive_ref is not None
        assert outcome.task.last_archive_ref == outcome.archive_ref
        attempt_path = layout.attempt_archive_dir(tid) / f"1.{_tx_hash(tx_id.value)}.json"
        claim_path = layout.task_claim_archive_dir(tid) / f"1.{_tx_hash(tx_id.value)}.json"
        assert attempt_path.exists()
        assert claim_path.exists()
        assert isinstance(sink.events[-1], TaskUpsertedEvent)
        assert sink.events[-1].entered_terminal is True
        assert sink.events[-1].task_id == tid

        events_before = len(sink.events)
        replay = service.commit_terminal(req, actor=_WORKER_AGENT_ACTOR)
        assert replay.status == "replayed"
        assert replay.archive_ref == outcome.archive_ref
        assert len(sink.events) == events_before


def test_expire_prelaunch_claim_dual_clock_bounds_and_rejections(tmp_path: Path) -> None:
    layout, store, locks, tasks, _fences, sink, service = _setup(tmp_path)
    tid = _task_id(20)
    expires_at = _ts(60)
    _seed_task(
        tasks,
        tid,
        phase="running",
        attempt_number=1,
        fencing_token=1,
        authority_mode=AuthorityMode.BOUNDED_LEASE,
        attempt_phase="claimed",
        launch_consumed=False,
        lease_expires_at=expires_at,
        holder_bound_seconds=0.5,
        store=store,
        layout=layout,
        locks=locks,
    )

    # Inside uncertainty deadzone: expires_at=T0+60, holder_bound=0.5, reclaimer_bound=0.5 -> allowed at T0+61
    now_mono = time.monotonic()
    early_clock = ClockObservation(
        observation_id="obs-reclaim-early",
        provider=ClockProviderKind.CHRONY,
        observed_at=_T0 + timedelta(seconds=60),
        monotonic_observed_at=now_mono,
        boot_id=_BOOT_ID,
        lower_error_seconds=-0.4,
        upper_error_seconds=0.4,
        max_drift_rate=0.0,
        provider_margin_seconds=0.1,
    )
    with pytest.raises(ConflictError, match="cannot be reclaimed"):
        service.expire_prelaunch_claim(
            ExpirePrelaunchRequest(
                task_id=tid,
                attempt_id=AttemptId(tid, 1),
                fencing_token=FencingToken(1),
                tx_id=TxId("exp-early"),
            ),
            reclaimer_clock=early_clock,
            actor=_WORKER_AGENT_ACTOR,
        )

    # Proven expired: observed_at=T0+62 >= T0+61
    expired_clock = ClockObservation(
        observation_id="obs-reclaim-ok",
        provider=ClockProviderKind.CHRONY,
        observed_at=_T0 + timedelta(seconds=62),
        monotonic_observed_at=now_mono,
        boot_id=_BOOT_ID,
        lower_error_seconds=-0.4,
        upper_error_seconds=0.4,
        max_drift_rate=0.0,
        provider_margin_seconds=0.1,
    )
    outcome = service.expire_prelaunch_claim(
        ExpirePrelaunchRequest(
            task_id=tid,
            attempt_id=AttemptId(tid, 1),
            fencing_token=FencingToken(1),
            tx_id=TxId("exp-ok"),
        ),
        reclaimer_clock=expired_clock,
        actor=_WORKER_AGENT_ACTOR,
    )
    assert outcome.status == "expired"
    assert outcome.task is not None
    assert outcome.task.phase == "queued"
    assert outcome.task.active_claim is None
    assert outcome.task.current_attempt is None
    assert outcome.task.fencing_epoch == 2
    assert outcome.release_due is not None
    assert outcome.clock_observation_path is not None
    assert Path(outcome.clock_observation_path).exists()
    assert tasks.read_release_due(tid, outcome.release_due.effect_id, ensure_durable=True) == outcome.release_due
    assert isinstance(sink.events[-1], TaskUpsertedEvent)
    assert sink.events[-1].entered_terminal is False

    # Reject after claim is holder_bound / starting
    tid_started = _task_id(21)
    _seed_task(
        tasks,
        tid_started,
        phase="running",
        attempt_number=1,
        fencing_token=1,
        authority_mode=AuthorityMode.HOLDER_BOUND,
        attempt_phase="starting",
        launch_consumed=False,
    )
    with pytest.raises(ConflictError, match="holder_bound"):
        service.expire_prelaunch_claim(
            ExpirePrelaunchRequest(
                task_id=tid_started,
                attempt_id=AttemptId(tid_started, 1),
                fencing_token=FencingToken(1),
                tx_id=TxId("exp-holder"),
            ),
            reclaimer_clock=expired_clock,
            actor=_WORKER_AGENT_ACTOR,
        )


def test_supersede_unconsumed_and_consumed_branches(tmp_path: Path) -> None:
    _layout, _store, _locks, tasks, _fences, sink, service = _setup(tmp_path)

    # Branch 1: launch_consumed=False -> launch_was_unconsumed=True + ReleaseDue
    tid_un = _task_id(30)
    _seed_task(tasks, tid_un, phase="running", attempt_number=1, launch_consumed=False)
    req_un = SupersedeRequest(
        task_id=tid_un,
        expected_attempt_id=AttemptId(tid_un, 1),
        expected_fencing_token=FencingToken(1),
        tx_id=TxId("sup-unconsumed"),
        new_queue_rank=3,
        updated_at=_ts(5),
    )
    with pytest.raises(CapabilityDeniedError):
        service.supersede_active_attempt(req_un, actor=_CLI_DRAIN_ACTOR)

    out_un = service.supersede_active_attempt(req_un, actor=_CLI_ACTOR)
    assert out_un.status == "superseded"
    assert out_un.launch_was_unconsumed is True
    assert out_un.release_due is not None
    assert out_un.detached_entry is None
    assert out_un.decision is not None
    assert out_un.decision.summary["launch_was_unconsumed"] is True
    assert out_un.task is not None
    assert out_un.task.phase == "queued"
    assert out_un.task.scheduling.queue_rank == 3
    assert out_un.task.fencing_epoch == 2
    assert len(tasks.iter_pending_releases(tid_un, ensure_durable=True)) == 1
    assert len(tasks.iter_detached_live_attempts(tid_un, ensure_durable=True)) == 0
    assert isinstance(sink.events[-1], TaskUpsertedEvent)
    assert sink.events[-1].entered_terminal is False

    # Replay is idempotent
    replay_un = service.supersede_active_attempt(req_un, actor=_CLI_ACTOR)
    assert replay_un.status == "replayed"
    assert replay_un.launch_was_unconsumed is True
    assert replay_un.release_due == out_un.release_due

    # Branch 2: launch_consumed=True -> NO ReleaseDue, pushed to detached_live_attempts
    tid_co = _task_id(31)
    _seed_task(tasks, tid_co, phase="running", attempt_number=1, launch_consumed=True)
    req_co = SupersedeRequest(
        task_id=tid_co,
        expected_attempt_id=AttemptId(tid_co, 1),
        expected_fencing_token=FencingToken(1),
        tx_id=TxId("sup-consumed"),
        updated_at=_ts(6),
    )
    out_co = service.supersede_active_attempt(
        req_co,
        actor=_WORKER_AGENT_ACTOR,
    )
    assert out_co.status == "superseded"
    assert out_co.launch_was_unconsumed is False
    assert out_co.release_due is None
    assert out_co.detached_entry is not None
    assert out_co.decision is not None
    assert out_co.decision.summary["launch_was_unconsumed"] is False
    assert len(tasks.iter_pending_releases(tid_co, ensure_durable=True)) == 0
    detached = tasks.iter_detached_live_attempts(tid_co, ensure_durable=True)
    assert len(detached) == 1
    assert detached[0].attempt_id == AttemptId(tid_co, 1)
    replay_co = service.supersede_active_attempt(req_co, actor=_WORKER_AGENT_ACTOR)
    assert replay_co.status == "replayed"
    assert replay_co.detached_entry == out_co.detached_entry


def test_consecutive_supersessions_spilling_cold_detached_and_historical_a1_settlement(tmp_path: Path) -> None:
    layout, store, locks, tasks, _fences, sink, service = _setup(tmp_path)
    tx_helper = ProjectTx(
        layout,
        project_id=_PROJECT_ID,
        storage=store,
        locks=locks,
        require_class_a_for_multiwriter=False,
    )
    tid = _task_id(40)
    _seed_task(tasks, tid, phase="running", attempt_number=1, fencing_token=1, launch_consumed=True)

    # TASK_HOT_DETACHED_MAX_ITEMS is 4; 6 consecutive supersessions spill A_1 (and A_2) onto cold detached storage.
    for attempt_no in range(1, 7):
        current_head = tasks.read_task(tid, ensure_durable=True)
        assert current_head is not None and current_head.active_claim is not None
        sup = service.supersede_active_attempt(
            SupersedeRequest(
                task_id=tid,
                expected_attempt_id=current_head.active_claim.attempt_id,
                expected_fencing_token=current_head.active_claim.fencing_token,
                tx_id=TxId(f"sup-chain-{attempt_no:04d}"),
                updated_at=_ts(attempt_no),
            ),
            actor=_CLI_ACTOR,
        )
        assert sup.status == "superseded"
        assert sup.launch_was_unconsumed is False
        assert sup.release_due is None
        _attach_next_attempt(tasks, tx_helper, tid, attempt_no + 1, launch_consumed=True)

    # Confirm cold detached overflow spilled A_1 out of the hot list and Task head <= 16 KiB
    detached_pages = list(layout.task_detached_dir(tid).glob("p*.json"))
    assert len(detached_pages) >= 1
    head_before = tasks.read_task(tid, ensure_durable=True)
    assert head_before is not None and head_before.rev is not None
    assert head_before.detached_live_attempts.detached_attempts_root is not None
    assert all(entry.attempt_id != AttemptId(tid, 1) for entry in head_before.detached_live_attempts.hot)
    head_file = layout.task_dir(tid) / f"v{head_before.rev.value:010d}.json"
    assert head_file.stat().st_size <= TASK_MAX_BYTES
    assert head_before.active_claim is not None
    assert head_before.active_claim.attempt_id == AttemptId(tid, 7)
    assert len(tasks.iter_detached_live_attempts(tid, ensure_durable=True)) == 6

    # Settle earliest A_1 from cold detached storage via delegated worker authority
    sink.events.clear()
    hist_tx = TxId("hist-settle-a1")
    hist_req = CommitHistoricalTerminalRequest(
        task_id=tid,
        attempt_id=AttemptId(tid, 1),
        fencing_token=FencingToken(1),
        terminal_phase="failed",
        tx_id=hist_tx,
        completed_at=_ts(500),
        exit_code=137,
        reason="late_exit_a1",
    )
    hist_out = service.commit_historical_terminal(hist_req, actor=_WORKER_AGENT_ACTOR)
    assert hist_out.status == "committed"
    expected_final_rel = f"attempts/{tid.value}/1.final.{_tx_hash(hist_tx.value)}.json"
    assert hist_out.final_archive_ref == expected_final_rel
    assert (layout.task_dir(tid).parent.parent / expected_final_rel).exists()

    # A_1 removed from detached live list; attempts 2..6 remain; 7th successor untouched
    remaining = tasks.iter_detached_live_attempts(tid, ensure_durable=True)
    assert len(remaining) == 5
    assert all(entry.attempt_id != AttemptId(tid, 1) for entry in remaining)
    head_after = tasks.read_task(tid, ensure_durable=True)
    assert head_after is not None
    assert head_after.active_claim == head_before.active_claim
    assert head_after.current_attempt == head_before.current_attempt
    assert head_after.phase == head_before.phase
    assert head_after.last_archive_ref == head_before.last_archive_ref
    assert len(sink.events) == 1
    assert isinstance(sink.events[0], TaskUpsertedEvent)
    assert sink.events[0].entered_terminal is False

    # Replay is idempotent and emits no additional event
    hist_replay = service.commit_historical_terminal(hist_req, actor=_WORKER_AGENT_ACTOR)
    assert hist_replay.status == "replayed"
    assert hist_replay.final_archive_ref == expected_final_rel
    assert len(sink.events) == 1


def test_cancel_task_and_retry_task_invariants(tmp_path: Path) -> None:
    _layout, _store, _locks, tasks, _fences, sink, service = _setup(tmp_path)
    from qqtools.plugins.qexp.project.group_cell import GroupObservationPolicy, GroupWorkerEntry
    from qqtools.plugins.qexp.project.store import ProjectStore

    ProjectStore(_layout.shared_root, storage=_store, require_class_a_for_multiwriter=False).create_group(
        _GROUP,
        worker_set={
            _MACHINE.value: GroupWorkerEntry(
                state="active", scheduling_role="primary", gpu_limit_gpus=None, state_epoch=1
            )
        },
        observation_policy=GroupObservationPolicy(),
        actor=_CLI_ACTOR,
        tx_id=TxId("create-grp-lifecycle-test"),
        updated_at=_ts(0),
    )

    # Non-terminating cancel on starting claim preserves active_claim and launch_id
    tid_active = _task_id(50)
    seeded = _seed_task(tasks, tid_active, phase="running", attempt_number=1, attempt_phase="starting")
    assert seeded.current_attempt is not None and seeded.current_attempt.launch_id is not None
    cancelled_intent = service.cancel_task(
        tid_active,
        terminate_running=False,
        actor=_CLI_ACTOR,
        op_id=OperationId("op-cancel-1"),
        tx_id=TxId("cancel-soft"),
        updated_at=_ts(5),
    )
    assert cancelled_intent.phase == "running"
    assert cancelled_intent.active_claim == seeded.active_claim
    assert cancelled_intent.current_attempt == seeded.current_attempt
    assert cancelled_intent.control.cancellation_requested_at == _ts(5)
    assert cancelled_intent.control.cancellation_op_id == OperationId("op-cancel-1")
    assert cancelled_intent.control.terminate_running is False
    assert isinstance(sink.events[-1], TaskUpsertedEvent)
    assert sink.events[-1].entered_terminal is False

    # Queued task cancels immediately to terminal cancelled
    tid_q = _task_id(51)
    _seed_task(tasks, tid_q, phase="queued")
    cancelled_q = service.cancel_task(
        tid_q,
        terminate_running=False,
        actor=_CLI_ACTOR,
        tx_id=TxId("cancel-queued"),
        updated_at=_ts(6),
    )
    assert cancelled_q.phase == "cancelled"
    assert isinstance(sink.events[-1], TaskUpsertedEvent)
    assert sink.events[-1].entered_terminal is True

    # Already terminal cancel is idempotent no-op
    events_before = len(sink.events)
    again = service.cancel_task(tid_q, terminate_running=True, actor=_CLI_ACTOR, tx_id=TxId("cancel-again"))
    assert again.rev == cancelled_q.rev
    assert len(sink.events) == events_before

    # Ordinary retry_task forbids cancelled tasks (CLI #10).
    with pytest.raises(ConflictError, match="cannot be retried"):
        service.retry_task(tid_q, actor=_CLI_ACTOR, tx_id=TxId("retry-cancelled"), updated_at=_ts(7))

    # retry_task re-queues failed tasks with a valid winning archive pair and clears cancellation metadata.
    tid_failed = _task_id(52)
    seeded_failed = _seed_task(tasks, tid_failed, phase="running", attempt_number=1, attempt_phase="running")
    assert seeded_failed.active_claim is not None
    service.commit_terminal(
        CommitTerminalRequest(
            task_id=tid_failed,
            attempt_id=seeded_failed.active_claim.attempt_id,
            fencing_token=seeded_failed.active_claim.fencing_token,
            terminal_phase="failed",
            reason="exit_nonzero",
            exit_code=1,
            tx_id=TxId("term-failed-52"),
            completed_at=_ts(6),
        ),
        actor=_WORKER_AGENT_ACTOR,
    )
    retried = service.retry_task(tid_failed, actor=_CLI_ACTOR, tx_id=TxId("retry-failed"), updated_at=_ts(7))
    assert retried.phase == "queued"
    assert retried.control.cancellation_requested_at is None
    assert retried.control.cancellation_op_id is None
    assert retried.control.terminate_running is False
    assert isinstance(sink.events[-1], TaskUpsertedEvent)
    assert sink.events[-1].entered_terminal is False

    # retry_task rejects cleanup_pending, succeeded, queued, and running
    tid_cleanup = _task_id(53)
    _seed_task(tasks, tid_cleanup, phase="failed", cleanup_pending=True)
    with pytest.raises(ConflictError, match="cleanup"):
        service.retry_task(tid_cleanup, actor=_CLI_ACTOR)

    tid_ok = _task_id(54)
    _seed_task(tasks, tid_ok, phase="succeeded")
    with pytest.raises(ConflictError, match="cannot be retried"):
        service.retry_task(tid_ok, actor=_CLI_ACTOR)

    with pytest.raises(ConflictError, match="cannot be retried"):
        service.retry_task(tid_active, actor=_CLI_ACTOR)

    # cancel_task_in_tx helper works directly on an in-memory snapshot
    in_tx_next, _pre, in_tx_events, changed = service.cancel_task_in_tx(
        cancelled_intent,
        terminate_running=True,
        tx_id=TxId("cancel-in-tx-hard"),
        updated_at=_ts(8),
        actor=_WORKER_CLI_ACTOR,
    )
    assert changed is True
    assert in_tx_next.control.terminate_running is True
    assert in_tx_next.active_claim == seeded.active_claim
    assert len(in_tx_events) == 1
    assert isinstance(in_tx_events[0], TaskUpsertedEvent)
    assert in_tx_events[0].entered_terminal is False


def test_ack_release_due_hot_cold_and_idempotent(tmp_path: Path) -> None:
    layout, store, locks, tasks, _fences, sink, service = _setup(tmp_path)
    tid = _task_id(60)
    releases = tuple(
        ReleaseDueRecord(
            effect_id=f"rel-{i:03d}",
            acquisition_id=AcquisitionId(f"acq-{i:03d}"),
            machine_name=_MACHINE if i % 2 == 0 else _MACHINE_2,
            attempt_id=AttemptId(tid, i),
            fencing_token=FencingToken(i),
            reason="explicit_supersede",
            source_tx_id=TxId(f"src-rel-{i:03d}"),
            source_rev=i,
            payload_digest=_digest(f"rel-{i:03d}"),
        )
        for i in range(1, 10)
    )
    _seed_task(tasks, tid, phase="queued", extra_releases=releases, store=store, layout=layout, locks=locks)
    assert list(layout.task_releases_dir(tid).glob("p*.json"))
    assert len(tasks.iter_pending_releases(tid, ensure_durable=True)) == 9

    # Remove oldest cold release (rel-001)
    ack_cold = service.ack_release_due(tid, "rel-001", actor=_WORKER_AGENT_ACTOR, tx_id=TxId("ack-cold-1"))
    assert ack_cold.status == "acked"
    assert tasks.read_release_due(tid, "rel-001", ensure_durable=True) is None
    assert len(tasks.iter_pending_releases(tid, ensure_durable=True)) == 8
    assert isinstance(sink.events[-1], TaskUpsertedEvent)
    assert sink.events[-1].entered_terminal is False

    # Repeat ack is idempotent with already_acked
    ack_cold_repeat = service.ack_release_due(tid, "rel-001", actor=_WORKER_AGENT_ACTOR, tx_id=TxId("ack-cold-2"))
    assert ack_cold_repeat.status == "already_acked"

    # Remove hot release (rel-009) and verify idempotent replay with same tx_id
    ack_hot = service.ack_release_due(tid, "rel-009", actor=_WORKER_AGENT_ACTOR, tx_id=TxId("ack-hot-1"))
    assert ack_hot.status == "acked"
    assert tasks.read_release_due(tid, "rel-009", ensure_durable=True) is None
    ack_hot_replay = service.ack_release_due(tid, "rel-009", actor=_WORKER_AGENT_ACTOR, tx_id=TxId("ack-hot-1"))
    assert ack_hot_replay.status == "already_acked"

    # Unknown effect_id returns not_found (never already_acked)
    ack_missing = service.ack_release_due(tid, "rel-missing", actor=_WORKER_AGENT_ACTOR)
    assert ack_missing.status == "not_found"

    # Evict the ack_release_due decision into cold storage and confirm repeat ACK still returns already_acked
    tx_helper = ProjectTx(
        layout,
        project_id=_PROJECT_ID,
        storage=store,
        locks=locks,
        require_class_a_for_multiwriter=False,
    )
    for filler_idx in range(1, 40):
        head = tasks.read_task(tid, ensure_durable=True)
        assert head is not None and head.rev is not None
        filler_tx = TxId(f"filler-ack-evict-{filler_idx:03d}")
        nonce = f"{filler_idx + 1000:032x}"
        decision = TxDecisionRecord(
            tx_id=filler_tx,
            subject_kind=TxSubjectKind.TASK_WORKLOAD_MUTATION,
            op_kind="queue_control",
            outcome="committed",
            commit_nonce=nonce,
            input_digest=_digest(filler_tx.value),
            rev=head.rev.value + 1,
            summary={"filler": filler_idx},
        )
        next_agg, pre_commit = tasks.prepare_overflows(head, tx_id=filler_tx, add_decisions=(decision,))
        res = tasks.publish_task_via_tx(
            tx_helper,
            tid,
            expected_rev=_expected(head.rev.value),
            tx_id=filler_tx,
            commit_nonce=nonce,
            build_update=lambda _cur: (next_agg, pre_commit, ()),
            actor=_AGENT_ACTOR,
            updated_at=_ts(filler_idx),
        )
        assert res.outcome == "won"
    head_evicted = tasks.read_task(tid, ensure_durable=True)
    assert head_evicted is not None
    assert "ack-cold-1" not in head_evicted.tx_decisions.hot
    assert head_evicted.tx_decisions.cold_count > 0
    ack_cold_after_evict = service.ack_release_due(
        tid, "rel-001", actor=_WORKER_AGENT_ACTOR, tx_id=TxId("ack-cold-post-evict")
    )
    assert ack_cold_after_evict.status == "already_acked"
    assert ack_cold_after_evict.decision is not None
    assert ack_cold_after_evict.decision.tx_id == TxId("ack-cold-1")
    ack_missing_after_evict = service.ack_release_due(tid, "rel-never-existed", actor=_WORKER_AGENT_ACTOR)
    assert ack_missing_after_evict.status == "not_found"

    # Verify ScopeFence was touched for ready & obs scopes on queued task transitions
    scope_store = ScopeFenceStore(layout, project_id=_PROJECT_ID, storage=store, locks=locks)
    ready_scope = scope_store.read_scope_fence(
        ready_owner_scope_key(TaskPlacement(PlacementMode.GROUP, ()), group_name=_GROUP)
    )
    obs_scope = scope_store.read_scope_fence(observation_shard_scope_key(tid))
    assert obs_scope is not None
    assert ready_scope is None or ready_scope.scope_key == ScopeKey("ready:group.exp-a")


def test_supersede_requires_exact_identity_holder_bound_and_post_launch_phase(tmp_path: Path) -> None:
    layout, store, locks, tasks, _fences, _sink, service = _setup(tmp_path)

    # Reject BOUNDED_LEASE / claimed pre-launch attempt
    tid_pre = _task_id(70)
    _seed_task(
        tasks,
        tid_pre,
        phase="running",
        attempt_number=1,
        fencing_token=1,
        authority_mode=AuthorityMode.BOUNDED_LEASE,
        attempt_phase="claimed",
        launch_consumed=False,
        lease_expires_at=_ts(60),
        store=store,
        layout=layout,
        locks=locks,
    )
    with pytest.raises(ConflictError, match="bounded_lease") as exc_bounded:
        service.supersede_active_attempt(
            SupersedeRequest(
                task_id=tid_pre,
                expected_attempt_id=AttemptId(tid_pre, 1),
                expected_fencing_token=FencingToken(1),
                tx_id=TxId("sup-reject-bounded"),
            ),
            actor=_CLI_ACTOR,
        )
    assert exc_bounded.value.code == "claim_not_holder_bound"

    # Reject HOLDER_BOUND attempt still in 'claimed' phase
    tid_claimed = _task_id(71)
    _seed_task(
        tasks,
        tid_claimed,
        phase="running",
        attempt_number=1,
        fencing_token=1,
        authority_mode=AuthorityMode.HOLDER_BOUND,
        attempt_phase="claimed",
        launch_consumed=False,
    )
    with pytest.raises(ConflictError, match="starting"):
        service.supersede_active_attempt(
            SupersedeRequest(
                task_id=tid_claimed,
                expected_attempt_id=AttemptId(tid_claimed, 1),
                expected_fencing_token=FencingToken(1),
                tx_id=TxId("sup-reject-claimed"),
            ),
            actor=_CLI_ACTOR,
        )

    # Reject stale expected_attempt_id or expected_fencing_token
    tid_ok = _task_id(72)
    _seed_task(tasks, tid_ok, phase="running", attempt_number=2, fencing_token=5, attempt_phase="running")
    with pytest.raises(ConflictError, match="attempt_id"):
        service.supersede_active_attempt(
            SupersedeRequest(
                task_id=tid_ok,
                expected_attempt_id=AttemptId(tid_ok, 1),
                expected_fencing_token=FencingToken(5),
                tx_id=TxId("sup-stale-aid"),
            ),
            actor=_CLI_ACTOR,
        )
    with pytest.raises(ConflictError, match="fencing_token"):
        service.supersede_active_attempt(
            SupersedeRequest(
                task_id=tid_ok,
                expected_attempt_id=AttemptId(tid_ok, 2),
                expected_fencing_token=FencingToken(4),
                tx_id=TxId("sup-stale-tok"),
            ),
            actor=_CLI_ACTOR,
        )


def test_sync_running_and_termination_signal_process_identity_binding(tmp_path: Path) -> None:
    _layout, _store, _locks, tasks, _fences, _sink, service = _setup(tmp_path)
    tid = _task_id(80)
    _seed_task(tasks, tid, phase="running", attempt_number=1, attempt_phase="starting", launch_consumed=True)
    good_pid = _make_pid(1)
    bad_pids = (
        replace(good_pid, host_id=HostId("other-host")),
        replace(good_pid, boot_id=BootId("87654321-4321-8765-4321-876543218765")),
        replace(good_pid, pid_ns=999999),
        replace(good_pid, wrapper_pid=9999, wrapper_start_ticks=5001),
        replace(good_pid, wrapper_start_ticks=9999),
    )
    for idx, bad_pid in enumerate(bad_pids):
        with pytest.raises(ConflictError, match="launch_claimant"):
            service.sync_running_attempt(
                SyncRunningRequest(
                    task_id=tid,
                    attempt_id=AttemptId(tid, 1),
                    fencing_token=FencingToken(1),
                    process_identity=bad_pid,
                    tx_id=TxId(f"sync-bad-pid-{idx}"),
                ),
                actor=_WORKER_AGENT_ACTOR,
            )

    # commit_termination_signal rejects starting (non-running) active attempt
    with pytest.raises(ConflictError, match="running"):
        service.commit_termination_signal(
            CommitTerminationRequest(
                task_id=tid,
                attempt_id=AttemptId(tid, 1),
                fencing_token=FencingToken(1),
                decision_id="sig-before-running",
                signal_digest=_digest("sig-before-running"),
                process_identity=good_pid,
                tx_id=TxId("sig-starting"),
            ),
            actor=_WORKER_AGENT_ACTOR,
        )

    # Advance to running, then verify mismatched process_identity is rejected
    sync_out = service.sync_running_attempt(
        SyncRunningRequest(
            task_id=tid,
            attempt_id=AttemptId(tid, 1),
            fencing_token=FencingToken(1),
            process_identity=good_pid,
            tx_id=TxId("sync-good-for-sig"),
        ),
        actor=_WORKER_AGENT_ACTOR,
    )
    assert sync_out.status == "committed"
    with pytest.raises(ConflictError, match="process_identity"):
        service.commit_termination_signal(
            CommitTerminationRequest(
                task_id=tid,
                attempt_id=AttemptId(tid, 1),
                fencing_token=FencingToken(1),
                decision_id="sig-bad-pid",
                signal_digest=_digest("sig-bad-pid"),
                process_identity=replace(good_pid, process_group_id=99999),
                tx_id=TxId("sig-mismatch-pid"),
            ),
            actor=_WORKER_AGENT_ACTOR,
        )


def test_failed_cas_does_not_leak_candidate_release_or_detached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout, store, locks, tasks, _fences, _sink, service = _setup(tmp_path)
    tid_exp = _task_id(90)
    _seed_task(
        tasks,
        tid_exp,
        phase="running",
        attempt_number=1,
        fencing_token=1,
        authority_mode=AuthorityMode.BOUNDED_LEASE,
        attempt_phase="claimed",
        launch_consumed=False,
        lease_expires_at=_ts(60),
        holder_bound_seconds=0.5,
        store=store,
        layout=layout,
        locks=locks,
    )
    expired_clock = ClockObservation(
        observation_id="obs-cas-fail",
        provider=ClockProviderKind.CHRONY,
        observed_at=_T0 + timedelta(seconds=62),
        monotonic_observed_at=time.monotonic(),
        boot_id=_BOOT_ID,
        lower_error_seconds=-0.4,
        upper_error_seconds=0.4,
        max_drift_rate=0.0,
        provider_margin_seconds=0.1,
    )
    tid_sup_un = _task_id(91)
    _seed_task(tasks, tid_sup_un, phase="running", attempt_number=1, fencing_token=1, launch_consumed=False)
    tid_sup_co = _task_id(92)
    _seed_task(tasks, tid_sup_co, phase="running", attempt_number=1, fencing_token=1, launch_consumed=True)

    for cas_outcome in ("lost", "unknown"):

        def _fake_publish(
            _tx: Any,
            task_id: TaskId,
            *,
            build_update: Any,
            _outcome: str = cas_outcome,
            **_kwargs: Any,
        ) -> TaskPublishResult:
            head = tasks.read_task(task_id, ensure_durable=True)
            build_update(head)
            return TaskPublishResult(
                outcome=_outcome,  # type: ignore[arg-type]
                snapshot=None,
                task=None,
                decision=None,
                winner_rev=Revision(99) if _outcome == "lost" else None,
            )

        monkeypatch.setattr(tasks, "publish_task_via_tx", _fake_publish)

        exp_out = service.expire_prelaunch_claim(
            ExpirePrelaunchRequest(
                task_id=tid_exp,
                attempt_id=AttemptId(tid_exp, 1),
                fencing_token=FencingToken(1),
                tx_id=TxId(f"exp-fail-{cas_outcome}"),
            ),
            reclaimer_clock=expired_clock,
            actor=_WORKER_AGENT_ACTOR,
        )
        assert exp_out.status == cas_outcome
        assert exp_out.release_due is None
        assert exp_out.clock_observation_path is None

        sup_un_out = service.supersede_active_attempt(
            SupersedeRequest(
                task_id=tid_sup_un,
                expected_attempt_id=AttemptId(tid_sup_un, 1),
                expected_fencing_token=FencingToken(1),
                tx_id=TxId(f"sup-un-fail-{cas_outcome}"),
            ),
            actor=_CLI_ACTOR,
        )
        assert sup_un_out.status == cas_outcome
        assert sup_un_out.launch_was_unconsumed is None
        assert sup_un_out.release_due is None
        assert sup_un_out.detached_entry is None

        sup_co_out = service.supersede_active_attempt(
            SupersedeRequest(
                task_id=tid_sup_co,
                expected_attempt_id=AttemptId(tid_sup_co, 1),
                expected_fencing_token=FencingToken(1),
                tx_id=TxId(f"sup-co-fail-{cas_outcome}"),
            ),
            actor=_CLI_ACTOR,
        )
        assert sup_co_out.status == cas_outcome
        assert sup_co_out.launch_was_unconsumed is None
        assert sup_co_out.release_due is None
        assert sup_co_out.detached_entry is None


def test_ack_release_due_rejects_sealed_rejected_same_tx_decision(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.project.execution_lifecycle import _canonical_input_digest

    layout, store, locks, tasks, _fences, _sink, service = _setup(tmp_path)
    tid = _task_id(95)
    _seed_task(tasks, tid, phase="queued")
    tx_helper = ProjectTx(
        layout,
        project_id=_PROJECT_ID,
        storage=store,
        locks=locks,
        require_class_a_for_multiwriter=False,
    )
    head = tasks.read_task(tid, ensure_durable=True)
    assert head is not None and head.rev is not None
    sealed_tx = TxId("ack-sealed-rejected-tx")
    effect_id = "rel-sealed-001"
    input_digest = _canonical_input_digest("ack_release_due", {"task_id": tid.value, "effect_id": effect_id})
    sealed_dec = TxDecisionRecord(
        tx_id=sealed_tx,
        subject_kind=TxSubjectKind.TASK_WORKLOAD_MUTATION,
        op_kind="ack_release_due",
        outcome="sealed_rejected",
        commit_nonce="d" * 32,
        input_digest=input_digest,
        rev=head.rev.value + 1,
        summary={"effect_id": effect_id},
    )
    next_agg, pre_commit = tasks.prepare_overflows(head, tx_id=sealed_tx, add_decisions=(sealed_dec,))
    pub = tasks.publish_task_via_tx(
        tx_helper,
        tid,
        expected_rev=_expected(head.rev.value),
        tx_id=sealed_tx,
        commit_nonce="d" * 32,
        build_update=lambda _cur: (next_agg, pre_commit, ()),
        actor=_AGENT_ACTOR,
        updated_at=_ts(5),
    )
    assert pub.outcome == "won"

    with pytest.raises(ConflictError) as exc_info:
        service.ack_release_due(tid, effect_id, actor=_WORKER_AGENT_ACTOR, tx_id=sealed_tx)
    assert exc_info.value.code == "tx_decision_already_exists"
