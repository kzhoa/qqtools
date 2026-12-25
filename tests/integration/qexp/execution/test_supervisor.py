"""Integration tests for ``qexp_v2.execution.supervisor`` and lazy ``execution.__init__``."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.execution import (
    COLD_START_CENSUS_MAX_RECORDS,
    AttemptSupervisor,
    DetachedRunnerLauncher,
    ExitRecord,
    IntentPendingRecord,
    LaunchHandle,
    LaunchHandoffState,
    LaunchIntentRecord,
    LocalCleanupIntent,
    RegistrationRecord,
    SharedCommitmentState,
    TerminationState,
    attempt_control_lock_key,
    attempt_evidence_dir,
    compute_absence_attestation_digest,
    compute_termination_decision_id,
    create_or_load_termination_decision,
    current_process_identity_parts,
    list_termination_decisions,
    mark_termination_shared_committed,
    read_termination_decision,
    write_exit,
    write_intent_pending,
    write_launch_intent,
    write_registration,
)
from qqtools.plugins.qexp.execution.ports import (
    AckReleaseDueRequest,
    BlockedOrphanEvidence,
    CleanupPendingProgress,
    CleanupReadyForAck,
    CloseUnconsumedLaunchRequest,
    CommitTerminalRequest,
    CommitTerminationSignalRequest,
    CompletedTransitionEvent,
    ExecutionQuiescenceSummary,
    ExecutionSyncResult,
    LocalCleanupAckEvidence,
    ObserveAttemptRequest,
    ReconcileTxRequest,
    SyncOperationKey,
    SyncRunningRequest,
    SyncTicket,
    TransitionAppliedImmediate,
    TransitionSubmitOutcome,
    TransitionSubmitted,
)
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AttemptId,
    AuthorityStatus,
    BootId,
    CapabilityDeniedError,
    Digest,
    EffectStatus,
    Epoch,
    ExpectedRevision,
    FencingToken,
    HostId,
    Incarnation,
    InstanceId,
    LaunchClaimant,
    LaunchId,
    MachineName,
    Nonce,
    OperationId,
    PrincipalCapabilities,
    PrincipalKind,
    ProcessIdentity,
    ProjectId,
    ReasonRef,
    RequestId,
    Revision,
    RuntimeId,
    TaskId,
    TxId,
    ValidationError,
    WorkBudget,
    WorkBudgetPolicy,
    effective_capabilities,
)
from qqtools.plugins.qexp.machine import (
    BusyLockYield,
    CensusSnapshot,
    CensusSummary,
    CleanupReceipt,
    IdleInstanceId,
    IssueCleanupReceipt,
    LocalResponsibilityRecord,
    LocalResponsibilityState,
    OccupancySnapshot,
    RecordUnlinked,
    ResponsibilityExecution,
    ResponsibilityIdentity,
    ResponsibilityResources,
    ResponsibilitySendGate,
    ResponsibilitySettlement,
    ResponsibilityTransition,
    RetireResponsibility,
    TransitionApplied,
    WritersQuiescentProof,
    validate_and_apply_transition,
)
from qqtools.plugins.qexp.storage.codec import canonical_json_digest
from qqtools.plugins.qexp.storage.locks import LockHierarchy
from qqtools.plugins.qexp.storage.store import DurableStore

REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "src"

_RUNTIME_ID = RuntimeId("a" * 64)
_PROJECT_ID = ProjectId("proj-sup")
_OTHER_PROJECT_ID = ProjectId("proj-other")
_BINDING_GEN = Incarnation("bind-sup-1")
_MACHINE = MachineName("gpu-node-1")
_INSTANCE = InstanceId("1" * 32)
_OTHER_INSTANCE = InstanceId("2" * 32)
_SHARED_ROOT = "/mnt/shared/proj-sup"
_T0 = "2026-12-21T10:00:00.000000Z"
_T1 = "2026-12-21T10:00:05.000000Z"
_T2 = "2026-12-21T10:00:10.000000Z"
_LIVE_CAPS = effective_capabilities(PrincipalKind.LIVE_AGENT)
_DRAIN_CAPS = effective_capabilities(PrincipalKind.CLI_DRAIN)
_S = LocalResponsibilityState


class _Clock:
    def __init__(self, start_ns: int = 0) -> None:
        self.now_ns = start_ns

    def __call__(self) -> int:
        return self.now_ns


def _make_budget(*, items: int = 64, ops: int = 256, ms: int = 5_000) -> WorkBudget:
    policy = WorkBudgetPolicy(
        items_limit=items, operations_limit=ops, soft_deadline_ms=ms, initial_batch_size=min(4, items)
    )
    return WorkBudget(policy, clock_ns=_Clock())


def _utc_now() -> str:
    import datetime

    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _task_id(seed: int) -> TaskId:
    return TaskId.from_entropy(seed.to_bytes(8, "big"))


def _dead_claimant(
    acq: AcquisitionId,
    attempt_id: AttemptId,
    *,
    project_id: ProjectId = _PROJECT_ID,
    launch_id: LaunchId | None = None,
    nonce: Nonce | None = None,
) -> LaunchClaimant:
    host_id, boot_id, pid_ns, _pid, _ticks = current_process_identity_parts()
    return LaunchClaimant(
        runtime_id=_RUNTIME_ID,
        project_id=project_id,
        binding_gen=_BINDING_GEN,
        acquisition_id=acq,
        attempt_id=attempt_id,
        fencing_token=FencingToken(7),
        launch_id=launch_id or LaunchId("1" * 32),
        runner_nonce=nonce or Nonce("2" * 32),
        host_id=host_id,
        boot_id=boot_id,
        pid_ns=pid_ns,
        wrapper_pid=999_999,
        wrapper_start_ticks=12345,
    )


def _dead_proc_identity(claimant: LaunchClaimant) -> ProcessIdentity:
    return ProcessIdentity(
        host_id=claimant.host_id,
        boot_id=claimant.boot_id,
        pid_ns=claimant.pid_ns,
        wrapper_pid=claimant.wrapper_pid,
        wrapper_start_ticks=claimant.wrapper_start_ticks,
        process_group_id=999_998,
        process_group_start_ticks=12346,
    )


def _base_record(
    acq_str: str,
    seed: int,
    state: LocalResponsibilityState = _S.LIVE,
    *,
    project_id: ProjectId = _PROJECT_ID,
    operation_id: OperationId | None = None,
    pi: ProcessIdentity | None = None,
    claimant: LaunchClaimant | None = None,
) -> LocalResponsibilityRecord:
    acq = AcquisitionId(acq_str)
    tid = _task_id(seed)
    aid = AttemptId(tid, 1)
    clm = claimant or _dead_claimant(acq, aid, project_id=project_id)
    proc_id = pi or _dead_proc_identity(clm)
    ident = ResponsibilityIdentity(
        _RUNTIME_ID, project_id, _SHARED_ROOT, _MACHINE, _BINDING_GEN, tid, None, aid, 1, FencingToken(7)
    )
    res = ResponsibilityResources("gpu", (0,), None, "primary", False, None, None, None, None)
    sg = ResponsibilitySendGate()
    ex = ResponsibilityExecution()
    st = ResponsibilitySettlement()
    rcpt: CleanupReceipt | None = None

    if state is _S.RESERVED_UNSENT:
        ident = replace(ident, attempt_id=None, attempt_number=None, fencing_token=None)
    elif state is _S.MAY_HAVE_SENT:
        ident = replace(ident, attempt_id=None, attempt_number=None, fencing_token=None)
        sg = ResponsibilitySendGate(TxId("tx-claim-1"), Epoch(1), RequestId("req-claim-1"), _T0)
    elif state is _S.AUTH_PENDING:
        ex = ResponsibilityExecution(launch_id=clm.launch_id, launch_claimant=clm)
    elif state is _S.LAUNCH_INTENT:
        ex = ResponsibilityExecution(launch_id=clm.launch_id, launch_claimant=clm, evidence_dir_created=True)
    elif state is _S.LIVE:
        ex = ResponsibilityExecution(
            launch_id=clm.launch_id,
            launch_claimant=clm,
            process_identity=proc_id,
            process_created_at=_T0,
            evidence_dir_created=True,
        )
    elif state is _S.LAUNCH_UNVERIFIABLE:
        ex = ResponsibilityExecution(
            launch_id=clm.launch_id,
            launch_claimant=clm,
            launch_unverifiable_intent_digest=Digest("b" * 64),
            launch_unverifiable_reason=ReasonRef("execution", "intent_without_registration_wrapper_dead"),
            evidence_dir_created=True,
        )
    elif state is _S.TERMINATING:
        did = compute_termination_decision_id(
            project_id=project_id,
            binding_gen=_BINDING_GEN,
            acquisition_id=acq,
            task_id=tid,
            attempt_id=aid,
            fencing_token=FencingToken(7),
            cause="cancel_requested",
        )
        ex = ResponsibilityExecution(
            launch_id=clm.launch_id,
            launch_claimant=clm,
            process_identity=proc_id,
            process_created_at=_T0,
            evidence_dir_created=True,
            termination_decision_id=did,
            termination_reason="cancel_requested",
            termination_requested_at=_T1,
        )
    elif state in (_S.EXIT_AWAITING_SHARED, _S.SHARED_SETTLED, _S.CLEANUP_RECEIPT_ISSUED):
        ex = ResponsibilityExecution(
            launch_id=clm.launch_id,
            launch_claimant=clm,
            process_identity=proc_id,
            process_created_at=_T0,
            evidence_dir_created=True,
            local_exited_at=_T1,
            local_exit_proof={"exit_digest": "c" * 64, "observed_exit_code": 0, "signal": None},
        )
        if state in (_S.SHARED_SETTLED, _S.CLEANUP_RECEIPT_ISSUED):
            st = ResponsibilitySettlement(
                shared_outcome="succeeded",
                shared_proof_kind="terminal_attempt",
                shared_proof_ref="tx-term-1",
                shared_proof_digest=Digest("d" * 64),
                shared_settled_at=_T2,
            )
        if state is _S.CLEANUP_RECEIPT_ISSUED:
            wq = WritersQuiescentProof(proc_id.host_id, proc_id.boot_id, True, True, True, _T2)
            rcpt = CleanupReceipt(
                2,
                f"rcpt-{acq_str}",
                _T2,
                "live_agent",
                _RUNTIME_ID,
                project_id,
                _BINDING_GEN,
                acq,
                tid,
                aid,
                1,
                FencingToken(7),
                operation_id,
                "terminal_attempt",
                "tx-term-1",
                Digest("d" * 64),
                _T1,
                wq,
            )
    held = state not in (_S.EXIT_AWAITING_SHARED, _S.SHARED_SETTLED, _S.CLEANUP_RECEIPT_ISSUED)
    return LocalResponsibilityRecord(2, acq, 1, state, held, ident, res, sg, ex, st, rcpt, _T0, _T0)


def _write_attempt_evidence(
    root: Path, rec: LocalResponsibilityRecord, *, with_exit: bool = True
) -> tuple[Digest | None, Digest]:
    clm = rec.execution.launch_claimant
    pi = rec.execution.process_identity
    assert clm is not None and pi is not None and rec.identity.attempt_id is not None
    write_intent_pending(root, IntentPendingRecord(rec.identity.task_id, 1, clm, _T0))
    write_launch_intent(
        root,
        LaunchIntentRecord(
            clm,
            rec.identity.task_id,
            1,
            (0,),
            False,
            ("python", "-c", "pass"),
            "/tmp",
            {"cell_incarnation": "inc-1", "rev": 1, "tx_id": "tx-c1", "commit_nonce": "n1"},
            _T0,
        ),
    )
    reg = RegistrationRecord(
        rec.identity.project_id,
        rec.identity.task_id,
        rec.identity.attempt_id,
        1,
        rec.acquisition_id,
        FencingToken(7),
        clm.launch_id,
        clm.runner_nonce,
        _MACHINE,
        pi,
        (0,),
        False,
        ("python", "-c", "pass"),
        "/tmp",
        _T0,
        _T0,
    )
    write_registration(root, reg)
    reg_digest = Digest(canonical_json_digest(reg.to_dict()))
    exit_digest: Digest | None = None
    if with_exit:
        ex_rec = ExitRecord(
            rec.identity.project_id,
            rec.identity.task_id,
            rec.identity.attempt_id,
            1,
            rec.acquisition_id,
            FencingToken(7),
            clm.launch_id,
            clm.runner_nonce,
            pi,
            0,
            None,
            _T1,
        )
        write_exit(root, ex_rec)
        exit_digest = Digest(canonical_json_digest(ex_rec.to_dict()))
    return exit_digest, reg_digest


def _snapshot(
    records: Sequence[LocalResponsibilityRecord],
    *,
    census_complete: bool = True,
    total_records: int | None = None,
    backpressure_active: bool = False,
    capacity_uncertain: bool = False,
    corrupt_files: tuple[str, ...] = (),
) -> CensusSnapshot:
    hot = sum(1 for r in records if r.tier == "HOT")
    warm = sum(1 for r in records if r.tier == "DRAIN_SHARED")
    cold = sum(1 for r in records if r.tier == "CLEANUP")
    total = len(records) if total_records is None else total_records
    summary = CensusSummary(
        census_complete, total, hot, warm, cold, corrupt_files, backpressure_active, capacity_uncertain
    )
    occ = OccupancySnapshot(
        frozenset(), 0, hot, warm, cold, total, backpressure_active, capacity_uncertain, census_complete
    )
    return CensusSnapshot(summary, tuple(records), occ)


class _FakeResponsibilities:
    def __init__(self, records: Sequence[LocalResponsibilityRecord] = (), *, async_mode: bool = False) -> None:
        self.records: dict[AcquisitionId, LocalResponsibilityRecord] = {r.acquisition_id: r for r in records}
        self.async_mode = async_mode
        self.events: list[CompletedTransitionEvent] = []
        self.submitted: list[tuple[AcquisitionId, ResponsibilityTransition, PrincipalCapabilities]] = []
        self.census_override: CensusSnapshot | BusyLockYield | None = None

    def read_census(self, *, max_records: int = 4096, blocking: bool = False) -> CensusSnapshot | BusyLockYield:
        del max_records, blocking
        if self.census_override is not None:
            return self.census_override
        return _snapshot(list(self.records.values()))

    def iter_responsibilities(self) -> Iterator[LocalResponsibilityRecord]:
        return iter(list(self.records.values()))

    def read_responsibility(self, acquisition_id: AcquisitionId) -> LocalResponsibilityRecord | None:
        return self.records.get(acquisition_id)

    def submit_transition(
        self,
        acquisition_id: AcquisitionId,
        expected_rev: ExpectedRevision,
        transition: ResponsibilityTransition,
        *,
        capabilities: PrincipalCapabilities,
        op_id: OperationId,
        request_id: RequestId | None = None,
    ) -> TransitionSubmitOutcome:
        self.submitted.append((acquisition_id, transition, capabilities))
        if self.async_mode:
            return TransitionSubmitted(op_id, acquisition_id, expected_rev, request_id)
        current = self.records.get(acquisition_id)
        if current is None:
            return TransitionAppliedImmediate(op_id, RecordUnlinked(acquisition_id, expected_rev.value.value))
        updated = validate_and_apply_transition(current, transition, capabilities=capabilities, updated_at=_T2)
        if updated is None:
            self.records.pop(acquisition_id, None)
            return TransitionAppliedImmediate(op_id, RecordUnlinked(acquisition_id, current.rev + 1))
        self.records[acquisition_id] = updated
        return TransitionAppliedImmediate(op_id, TransitionApplied(updated))

    def poll_completed_transitions(self) -> Sequence[CompletedTransitionEvent]:
        out = list(self.events)
        self.events.clear()
        return out


class _FakeSyncSink:
    def __init__(self) -> None:
        self.results: list[ExecutionSyncResult] = []
        self.submitted: list[tuple[str, Any, RequestId]] = []
        self._inflight: set[SyncOperationKey] = set()
        self._seq = 0

    def _enqueue(self, kind: str, key: SyncOperationKey, req: Any) -> SyncTicket:
        self._seq += 1
        req_id = RequestId(f"sync-req-{self._seq}")
        self._inflight.add(key)
        self.submitted.append((kind, req, req_id))
        return SyncTicket(key, req_id, _T2)

    def submit_sync_running(self, req: SyncRunningRequest) -> SyncTicket:
        return self._enqueue("sync_running", SyncOperationKey(req.sync_kind, req.acquisition_id, req.attempt_id), req)

    def submit_close_unconsumed_launch(self, req: CloseUnconsumedLaunchRequest) -> SyncTicket:
        return self._enqueue(
            "close_unconsumed_launch",
            SyncOperationKey("close_unconsumed_launch", req.acquisition_id, req.attempt_id),
            req,
        )

    def submit_commit_termination_signal(self, req: CommitTerminationSignalRequest) -> SyncTicket:
        return self._enqueue(
            "commit_termination_signal",
            SyncOperationKey(
                "commit_termination_signal", req.acquisition_id, req.attempt_id, decision_id=req.decision_id.value
            ),
            req,
        )

    def submit_commit_terminal(self, req: CommitTerminalRequest) -> SyncTicket:
        kind = "historical_terminal" if req.is_historical else "commit_terminal"
        return self._enqueue(kind, SyncOperationKey(kind, req.acquisition_id, req.attempt_id), req)

    def submit_observe_attempt(self, req: ObserveAttemptRequest) -> SyncTicket:
        return self._enqueue(
            "observe_attempt", SyncOperationKey("observe_attempt", req.acquisition_id, req.attempt_id), req
        )

    def submit_ack_release_due(self, req: AckReleaseDueRequest) -> SyncTicket:
        return self._enqueue(
            "ack_release_due", SyncOperationKey("ack_release_due", req.acquisition_id, req.attempt_id), req
        )

    def submit_reconcile_tx(self, req: ReconcileTxRequest) -> SyncTicket:
        return self._enqueue(
            "reconcile_tx",
            SyncOperationKey("reconcile_tx", req.acquisition_id, req.attempt_id, tx_id=req.original_tx_id),
            req,
        )

    def poll_results(self, *, max_items: int = 64) -> Sequence[ExecutionSyncResult]:
        out = self.results[:max_items]
        self.results = self.results[max_items:]
        return out

    def inflight_keys(self) -> frozenset[SyncOperationKey]:
        return frozenset(self._inflight)

    def complete(self, req_id: RequestId, key: SyncOperationKey, payload: dict[str, Any]) -> None:
        self._inflight.discard(key)
        self.results.append(
            ExecutionSyncResult(req_id, AuthorityStatus.CURRENT, EffectStatus.COMMITTED, payload=payload)
        )


class _FakeDiagnostics:
    def __init__(self) -> None:
        self.faults: list[tuple[str, ReasonRef, dict[str, Any]]] = []
        self.resolved: list[tuple[str, str]] = []
        self.quiescent_reports: list[ExecutionQuiescenceSummary] = []

    def record_fault(self, fault_code: str, reason: ReasonRef, *, details: Any = None) -> None:
        self.faults.append((fault_code, reason, dict(details or {})))

    def resolve_fault(self, fault_code: str, *, detail: str = "") -> None:
        self.resolved.append((fault_code, detail))

    def report_authority_quiescent(self, summary: ExecutionQuiescenceSummary) -> None:
        self.quiescent_reports.append(summary)


class _PoisonResponsibilities:
    def read_census(self, *, max_records: int = 4096, blocking: bool = False) -> Any:
        raise AssertionError("Rank 40 / read_census forbidden in Phase 0 safety path")

    def iter_responsibilities(self) -> Any:
        raise AssertionError("iter_responsibilities forbidden in Phase 0 safety path")

    def read_responsibility(self, acquisition_id: AcquisitionId) -> Any:
        raise AssertionError("read_responsibility forbidden in Phase 0 safety path")

    def submit_transition(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("submit_transition / LocalCommitLane forbidden in Phase 0 safety path")

    def poll_completed_transitions(self) -> Any:
        raise AssertionError("poll_completed_transitions forbidden in Phase 0 safety path")


class _PoisonSyncSink:
    def __getattr__(self, name: str) -> Any:
        def _boom(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError(f"ExecutionSyncSink.{name} forbidden in Phase 0 safety path")

        return _boom


def _spawn_ignoring_sigterm() -> tuple[subprocess.Popen[bytes], ProcessIdentity]:
    script = (
        "import signal, sys, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "sys.stdout.write('READY\\n'); sys.stdout.flush(); "
        "time.sleep(60)"
    )
    proc = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, start_new_session=True)
    assert proc.stdout is not None
    assert proc.stdout.readline().strip() == b"READY"
    host_id, boot_id, pid_ns, _wpid, _wticks = current_process_identity_parts()
    from qqtools.plugins.qexp.storage.os_env import observe_process_identity

    obs = None
    for _ in range(50):
        obs = observe_process_identity(proc.pid)
        if obs.state == "present" and obs.stat is not None:
            break
        time.sleep(0.01)
    assert obs is not None and obs.stat is not None
    pi = ProcessIdentity(
        host_id, boot_id, pid_ns, proc.pid, obs.stat.start_time_ticks, proc.pid, obs.stat.start_time_ticks
    )
    return proc, pi


def test_constructor_enforces_strict_instance_id_and_capabilities(tmp_path: Path) -> None:
    resp = _FakeResponsibilities()
    sync = _FakeSyncSink()
    with pytest.raises(ValidationError):
        AttemptSupervisor(
            machine_root=tmp_path,
            instance_id="agent-sup-1",  # type: ignore[arg-type]
            capabilities=_LIVE_CAPS,
            responsibilities=resp,
            sync_sink=sync,
        )
    with pytest.raises(ValidationError):
        AttemptSupervisor(
            machine_root=tmp_path,
            instance_id=IdleInstanceId("idle-1"),  # type: ignore[arg-type]
            capabilities=_LIVE_CAPS,
            responsibilities=resp,
            sync_sink=sync,
        )
    launcher = DetachedRunnerLauncher(start_reaper=False)
    try:
        with pytest.raises(CapabilityDeniedError):
            AttemptSupervisor(
                machine_root=tmp_path,
                instance_id=_INSTANCE,
                capabilities=_DRAIN_CAPS,
                responsibilities=resp,
                sync_sink=sync,
                launcher=launcher,
            )
    finally:
        launcher.close()


def test_cold_start_census_normal_busy_backpressure_and_orphan_detection(tmp_path: Path) -> None:
    tracked_rec = _base_record("acq-hot", 1, _S.LIVE)
    warm_rec = _base_record("acq-warm", 2, _S.EXIT_AWAITING_SHARED)
    cold_rec = _base_record("acq-cold", 3, _S.SHARED_SETTLED)
    assert tracked_rec.identity.attempt_id is not None
    attempt_evidence_dir(tmp_path, _PROJECT_ID, tracked_rec.identity.attempt_id).mkdir(parents=True)
    orphan_dir = tmp_path / "evidence" / _PROJECT_ID.value / f"{_task_id(99).value}_a1"
    orphan_dir.mkdir(parents=True)
    (orphan_dir / "stray.txt").write_text("keep-me", encoding="utf-8")

    resp = _FakeResponsibilities([cold_rec, warm_rec, tracked_rec])
    diag = _FakeDiagnostics()
    sup = AttemptSupervisor(
        machine_root=tmp_path,
        instance_id=_INSTANCE,
        capabilities=_LIVE_CAPS,
        responsibilities=resp,
        sync_sink=_FakeSyncSink(),
        diagnostics=diag,
    )

    resp.census_override = BusyLockYield("local_admission")
    busy_status = sup.cold_start_census(_make_budget())
    assert busy_status.deferred_lock_busy is True
    assert busy_status.census_complete is False
    assert sup.is_startup_complete is False

    resp.census_override = None
    status = sup.cold_start_census(_make_budget())
    assert status.census_complete is True
    assert sup.is_startup_complete is True
    assert (status.hot_count, status.drain_shared_count, status.cleanup_count) == (1, 1, 1)
    assert status.orphan_evidence_dirs == (f"{_PROJECT_ID.value}/{orphan_dir.name}",)
    assert (orphan_dir / "stray.txt").exists()
    assert any(code == "orphan_evidence_dir" for code, _r, _d in diag.faults)

    resp.census_override = _snapshot(
        [tracked_rec],
        census_complete=True,
        total_records=COLD_START_CENSUS_MAX_RECORDS + 1,
        backpressure_active=True,
        capacity_uncertain=True,
    )
    bp_status = sup.cold_start_census(_make_budget())
    assert bp_status.backpressure_active is True
    assert sup.admission_backpressure is True
    assert bp_status.hot_count == 1


def test_phase0_safety_path_drives_real_subprocess_without_rank40_or_sync(tmp_path: Path) -> None:
    proc, pi = _spawn_ignoring_sigterm()
    try:
        tid = _task_id(10)
        aid = AttemptId(tid, 1)
        acq = AcquisitionId("acq-safety-1")
        clm = LaunchClaimant(
            _RUNTIME_ID,
            _PROJECT_ID,
            _BINDING_GEN,
            acq,
            aid,
            FencingToken(7),
            LaunchId("1" * 32),
            Nonce("2" * 32),
            pi.host_id,
            pi.boot_id,
            pi.pid_ns,
            os.getpid(),
            1,
        )
        rec = _base_record(acq.value, 10, _S.TERMINATING, pi=pi, claimant=clm)
        locks = LockHierarchy()
        storage = DurableStore()
        dec, created = create_or_load_termination_decision(
            tmp_path,
            project_id=_PROJECT_ID,
            binding_gen=_BINDING_GEN,
            acquisition_id=acq,
            task_id=tid,
            attempt_id=aid,
            fencing_token=FencingToken(7),
            cause="cancel_requested",
            process_identity=pi,
            grace_seconds=0.05,
            now_utc=_utc_now(),
            locks=locks,
            storage=storage,
            blocking=True,
        )
        assert created is True and dec is not None
        dec = mark_termination_shared_committed(
            tmp_path,
            project_id=_PROJECT_ID,
            attempt_id=aid,
            decision_id=dec.decision_id,
            committed_at=_utc_now(),
            locks=locks,
            storage=storage,
            blocking=True,
        )
        assert dec is not None and dec.shared_commitment is SharedCommitmentState.COMMITTED

        resp = _FakeResponsibilities([rec])
        sup = AttemptSupervisor(
            machine_root=tmp_path,
            instance_id=_INSTANCE,
            capabilities=_LIVE_CAPS,
            responsibilities=resp,
            sync_sink=_FakeSyncSink(),
            locks=locks,
            storage=storage,
        )
        assert sup.cold_start_census(_make_budget()).census_complete is True
        # Poison both sinks to prove ZERO Rank 40 / LocalCommitLane / ExecutionSyncSink calls.
        sup._responsibilities = _PoisonResponsibilities()  # type: ignore[assignment]
        sup._sync_sink = _PoisonSyncSink()  # type: ignore[assignment]

        r1 = sup.step_local_safety_path(_make_budget())
        assert r1.signals_advanced == 1
        d_path = tmp_path / "evidence" / _PROJECT_ID.value / aid.value / "termination" / f"{dec.decision_id}.json"
        assert read_termination_decision(d_path, storage=storage).state is TerminationState.SIGTERM_SENT

        time.sleep(0.1)
        r2 = sup.step_local_safety_path(_make_budget())
        assert r2.signals_advanced == 1
        assert read_termination_decision(d_path, storage=storage).state is TerminationState.SIGKILL_SENT

        proc.wait(timeout=3.0)
        r3 = sup.step_local_safety_path(_make_budget())
        assert r3.signals_advanced == 1
        assert read_termination_decision(d_path, storage=storage).state is TerminationState.CONFIRMED
    finally:
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)


def test_reconcile_drops_stale_completions_respects_switches_and_retires_end_to_end(tmp_path: Path) -> None:
    rec = _base_record("acq-e2e", 20, _S.LIVE)
    _write_attempt_evidence(tmp_path, rec, with_exit=True)
    resp = _FakeResponsibilities([rec])
    sync = _FakeSyncSink()
    diag = _FakeDiagnostics()
    sup = AttemptSupervisor(
        machine_root=tmp_path,
        instance_id=_INSTANCE,
        capabilities=_LIVE_CAPS,
        responsibilities=resp,
        sync_sink=sync,
        diagnostics=diag,
        now_utc_fn=lambda: _T2,
    )
    assert sup.cold_start_census(_make_budget()).census_complete is True

    # Cross-instance and stale completions must be dropped without mutating cached state.
    bogus_rec = _base_record("acq-e2e", 20, _S.SHARED_SETTLED)
    resp.events.extend(
        [
            CompletedTransitionEvent(
                rec.acquisition_id,
                ExpectedRevision(Revision(1)),
                OperationId("op-foreign"),
                None,
                _OTHER_INSTANCE,
                None,
                bogus_rec,
                False,
            ),
            CompletedTransitionEvent(
                rec.acquisition_id,
                ExpectedRevision(Revision(1)),
                OperationId("op-stale"),
                None,
                _INSTANCE,
                None,
                bogus_rec,
                True,
            ),
        ]
    )
    gated = sup.step_sync_and_reconcile(_make_budget(), emit_shared=False, allow_local_commits=False)
    assert gated.stale_completions_dropped == 2
    assert gated.transitions_submitted == 0
    assert gated.sync_requests_submitted == 0
    assert resp.records[rec.acquisition_id].state is _S.LIVE

    # LIVE -> EXIT_AWAITING_SHARED
    s1 = sup.step_sync_and_reconcile(_make_budget())
    assert s1.transitions_submitted == 1
    assert resp.records[rec.acquisition_id].state is _S.EXIT_AWAITING_SHARED

    # EXIT_AWAITING_SHARED -> ObserveAttempt -> CommitTerminal -> SHARED_SETTLED
    s2 = sup.step_sync_and_reconcile(_make_budget())
    assert s2.sync_requests_submitted == 1
    kind, _req, req_id = sync.submitted[-1]
    assert kind == "observe_attempt"
    sync.complete(
        req_id,
        SyncOperationKey("observe_attempt", rec.acquisition_id, rec.identity.attempt_id),
        {"scope_kind": "attempt", "verdict": "verified", "attempt_status": "running", "shared_settled": False},
    )

    s3 = sup.step_sync_and_reconcile(_make_budget())
    assert s3.sync_requests_submitted == 1
    kind3, _req3, req_id3 = sync.submitted[-1]
    assert kind3 == "commit_terminal"
    sync.complete(
        req_id3,
        SyncOperationKey("commit_terminal", rec.acquisition_id, rec.identity.attempt_id),
        {
            "shared_settled": True,
            "shared_outcome": "succeeded",
            "shared_proof_kind": "terminal_attempt",
            "shared_proof_ref": "tx-term-e2e",
            "shared_proof_digest": "f" * 64,
        },
    )
    s4 = sup.step_sync_and_reconcile(_make_budget())
    assert s4.transitions_submitted == 1
    assert resp.records[rec.acquisition_id].state is _S.SHARED_SETTLED

    # SHARED_SETTLED -> CLEANUP_RECEIPT_ISSUED -> retired
    s5 = sup.step_sync_and_reconcile(_make_budget())
    assert s5.transitions_submitted == 1
    assert resp.records[rec.acquisition_id].state is _S.CLEANUP_RECEIPT_ISSUED

    s6 = sup.step_sync_and_reconcile(_make_budget())
    assert s6.cleanups_advanced == 1
    assert rec.acquisition_id not in resp.records
    assert rec.identity.attempt_id is not None
    assert not attempt_evidence_dir(tmp_path, _PROJECT_ID, rec.identity.attempt_id).exists()
    assert sup.quiescence_summary().quiescent is True
    assert diag.quiescent_reports and diag.quiescent_reports[-1].quiescent is True


def test_advance_local_cleanup_intent_ack_before_retire_and_absence_attestation(tmp_path: Path) -> None:
    tid_abs = _task_id(30)
    aid_abs = AttemptId(tid_abs, 1)
    intent_abs = LocalCleanupIntent(
        OperationId("ob-abs-1"),
        tid_abs,
        Revision(1),
        _MACHINE,
        (aid_abs,),
        "terminal_attempt",
        "tx-1",
        Digest("e" * 64),
    )
    resp = _FakeResponsibilities()
    sup = AttemptSupervisor(
        machine_root=tmp_path,
        instance_id=_INSTANCE,
        capabilities=_LIVE_CAPS,
        responsibilities=resp,
        sync_sink=_FakeSyncSink(),
        now_utc_fn=lambda: _T2,
    )

    # Before cold_start_census completes -> fail-closed BlockedOrphanEvidence.
    pre_out = sup.advance_local_cleanup_intent(
        _PROJECT_ID, intent_abs, binding_generation=_BINDING_GEN, runtime_id=_RUNTIME_ID, budget=_make_budget()
    )
    assert isinstance(pre_out, BlockedOrphanEvidence)

    assert sup.cold_start_census(_make_budget()).census_complete is True
    ok_out = sup.advance_local_cleanup_intent(
        _PROJECT_ID, intent_abs, binding_generation=_BINDING_GEN, runtime_id=_RUNTIME_ID, budget=_make_budget()
    )
    assert isinstance(ok_out, CleanupReadyForAck)
    assert isinstance(ok_out.evidence, LocalCleanupAckEvidence)
    expected_digest = compute_absence_attestation_digest(
        runtime_id=_RUNTIME_ID,
        binding_generation=_BINDING_GEN,
        project_id=_PROJECT_ID,
        task_id=tid_abs,
        verified_attempt_ids=(aid_abs,),
        cold_census_verified=True,
    )
    assert ok_out.evidence.receipt_digest == expected_digest

    # Orphan evidence dir triggers fail-closed BlockedOrphanEvidence.
    attempt_evidence_dir(tmp_path, _PROJECT_ID, aid_abs).mkdir(parents=True)
    orphan_out = sup.advance_local_cleanup_intent(
        _PROJECT_ID, intent_abs, binding_generation=_BINDING_GEN, runtime_id=_RUNTIME_ID, budget=_make_budget()
    )
    assert isinstance(orphan_out, BlockedOrphanEvidence)

    # AD-02 Ack-before-Retire: obligation-owned CLEANUP_RECEIPT_ISSUED must not retire before shared_ack_committed.
    op_id = OperationId("ob-ack-1")
    ob_rec = _base_record("acq-ob-1", 31, _S.CLEANUP_RECEIPT_ISSUED, operation_id=op_id)
    assert ob_rec.identity.attempt_id is not None
    _write_attempt_evidence(tmp_path, ob_rec, with_exit=True)
    resp.records[ob_rec.acquisition_id] = ob_rec
    intent_ob = LocalCleanupIntent(
        op_id,
        ob_rec.identity.task_id,
        Revision(2),
        _MACHINE,
        (ob_rec.identity.attempt_id,),
        "terminal_attempt",
        "tx-term-1",
        Digest("d" * 64),
    )
    ack_out = sup.advance_local_cleanup_intent(
        _PROJECT_ID,
        intent_ob,
        binding_generation=_BINDING_GEN,
        runtime_id=_RUNTIME_ID,
        shared_ack_committed=False,
        budget=_make_budget(),
    )
    assert isinstance(ack_out, CleanupReadyForAck)
    assert ob_rec.acquisition_id in resp.records
    ret_out = sup.advance_local_cleanup_intent(
        _PROJECT_ID,
        intent_ob,
        binding_generation=_BINDING_GEN,
        runtime_id=_RUNTIME_ID,
        shared_ack_committed=True,
        budget=_make_budget(),
    )
    assert isinstance(ret_out, CleanupPendingProgress) and ret_out.detail == "retired"
    assert ob_rec.acquisition_id not in resp.records


def test_quiescence_summary_covers_all_ten_states_and_pending_handoffs(tmp_path: Path) -> None:
    all_states = list(LocalResponsibilityState)
    assert len(all_states) == 10
    for idx, state in enumerate(all_states, start=40):
        rec = _base_record(f"acq-q-{idx}", idx, state)
        sup = AttemptSupervisor(
            machine_root=tmp_path,
            instance_id=_INSTANCE,
            capabilities=_LIVE_CAPS,
            responsibilities=_FakeResponsibilities([rec]),
            sync_sink=_FakeSyncSink(),
        )
        assert sup.cold_start_census(_make_budget()).census_complete is True
        summary = sup.quiescence_summary()
        assert summary.quiescent is False
        assert summary.total_records == 1
        assert summary.state_counts[state.value] == 1
        assert set(summary.state_counts.keys()) == {s.value for s in all_states}

    launcher = DetachedRunnerLauncher(start_reaper=False, monotonic_fn=lambda: 10.0)
    try:
        tid = _task_id(60)
        handle = LaunchHandle(
            LaunchId("1" * 32),
            AcquisitionId("acq-ho-1"),
            _PROJECT_ID,
            tid,
            AttemptId(tid, 1),
            1234,
            1.0,
            31.0,
            LaunchHandoffState.PENDING,
        )
        launcher.handoff_tracker().register_handoff(handle)
        sup_empty = AttemptSupervisor(
            machine_root=tmp_path,
            instance_id=_INSTANCE,
            capabilities=_LIVE_CAPS,
            responsibilities=_FakeResponsibilities([]),
            sync_sink=_FakeSyncSink(),
            launcher=launcher,
            monotonic_fn=lambda: 10.0,
        )
        assert sup_empty.quiescence_summary().quiescent is False
        assert sup_empty.cold_start_census(_make_budget()).census_complete is True
        assert sup_empty.quiescence_summary().quiescent is False
        assert sup_empty.quiescence_summary(_PROJECT_ID).pending_handoff_count == 1
        assert sup_empty.quiescence_summary(_OTHER_PROJECT_ID).quiescent is True

        launcher.handoff_tracker().mark_handed_off(handle.acquisition_id)
        clean = sup_empty.quiescence_summary()
        assert clean.quiescent is True and clean.total_records == 0 and clean.pending_handoff_count == 0
    finally:
        launcher.close()


def test_drain_settled_under_cli_drain_replays_receipts_only(tmp_path: Path) -> None:
    live_rec = _base_record("acq-d-live", 70, _S.LIVE)
    exit_rec = _base_record("acq-d-exit", 71, _S.EXIT_AWAITING_SHARED)
    settled_rec = _base_record("acq-d-settled", 72, _S.SHARED_SETTLED)
    other_settled = _base_record("acq-d-other", 73, _S.SHARED_SETTLED, project_id=_OTHER_PROJECT_ID)
    _write_attempt_evidence(tmp_path, settled_rec, with_exit=True)
    _write_attempt_evidence(tmp_path, other_settled, with_exit=True)

    resp = _FakeResponsibilities([live_rec, exit_rec, settled_rec, other_settled])
    sup = AttemptSupervisor(
        machine_root=tmp_path,
        instance_id=_INSTANCE,
        capabilities=_DRAIN_CAPS,
        responsibilities=resp,
        sync_sink=_FakeSyncSink(),
        now_utc_fn=lambda: _T2,
    )
    assert sup.cold_start_census(_make_budget()).census_complete is True
    # Pass 1: issues CleanupReceipt(issued_by_principal="cli_drain") for settled_rec only.
    d1 = sup.drain_settled(project_id=_PROJECT_ID, task_id=settled_rec.identity.task_id, budget=_make_budget())
    assert d1.cleanups_advanced == 1 and d1.skipped_active_count == 0 and d1.retired_count == 0
    assert resp.records[settled_rec.acquisition_id].state is _S.CLEANUP_RECEIPT_ISSUED
    assert resp.records[settled_rec.acquisition_id].cleanup_receipt is not None
    assert resp.records[settled_rec.acquisition_id].cleanup_receipt.issued_by_principal == "cli_drain"
    # Project-only drain skips live/exit while deleting evidence and retiring settled_rec.
    d2 = sup.drain_settled(project_id=_PROJECT_ID, budget=_make_budget())
    assert d2.cleanups_advanced == 1 and d2.retired_count == 1 and d2.skipped_active_count == 2
    assert settled_rec.acquisition_id not in resp.records
    assert resp.records[live_rec.acquisition_id].state is _S.LIVE
    assert resp.records[exit_rec.acquisition_id].state is _S.EXIT_AWAITING_SHARED
    assert resp.records[other_settled.acquisition_id].state is _S.SHARED_SETTLED
    assert all(isinstance(tx, (IssueCleanupReceipt, RetireResponsibility)) for _acq, tx, _caps in resp.submitted)
    assert all(caps == _DRAIN_CAPS for _acq, _tx, caps in resp.submitted)


def test_pep562_lazy_imports_isolate_machine_and_supervisor() -> None:
    code = (
        f"import sys; sys.path.insert(0, {str(SRC_ROOT)!r}); "
        "from qqtools.plugins.qexp.execution import run_attempt, run_idle_guardian; "
        "bad = [m for m in sys.modules if m.startswith('qqtools.plugins.qexp.machine') "
        "or m == 'qqtools.plugins.qexp.execution.supervisor']; "
        "assert not bad, f'leaked modules: {bad}'; "
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout!r} stderr={proc.stderr!r}"
    assert proc.stdout.strip() == "OK"


def test_symlink_evidence_and_stale_reconcile_fail_closed(tmp_path: Path) -> None:
    rec = _base_record("acq-sym", 80, _S.AUTH_PENDING)
    assert rec.identity.attempt_id is not None
    ev_dir = attempt_evidence_dir(tmp_path, _PROJECT_ID, rec.identity.attempt_id)
    ev_dir.parent.mkdir(parents=True)
    target = tmp_path / "outside"
    target.mkdir()
    os.symlink(target, ev_dir)

    resp = _FakeResponsibilities([rec])
    sync = _FakeSyncSink()
    diag = _FakeDiagnostics()
    sup = AttemptSupervisor(
        machine_root=tmp_path,
        instance_id=_INSTANCE,
        capabilities=_LIVE_CAPS,
        responsibilities=resp,
        sync_sink=sync,
        diagnostics=diag,
        now_utc_fn=lambda: _T2,
    )
    census = sup.cold_start_census(_make_budget())
    assert census.capacity_uncertain is True
    assert census.corrupt_files
    assert not any(code == "orphan_evidence_dir" for code, _r, _d in diag.faults)
    # Reconcile must hold conservatively without sealing or releasing capacity.
    res = sup.step_sync_and_reconcile(_make_budget())
    assert res.transitions_submitted == 0
    assert resp.records[rec.acquisition_id].state is _S.AUTH_PENDING
    assert not (target / "launch_aborted.json").exists()

    # STALE reconcile_tx result must never poison observation facts from payload.
    may_rec = _base_record("acq-may", 81, _S.MAY_HAVE_SENT)
    resp.records[may_rec.acquisition_id] = may_rec
    sync.results.append(
        ExecutionSyncResult(
            RequestId("sync-stale-1"),
            AuthorityStatus.STALE_FENCED,
            EffectStatus.UNKNOWN,
            payload={
                "acquisition_id": may_rec.acquisition_id.value,
                "project_id": _PROJECT_ID.value,
                "operation_kind": "reconcile_tx",
                "shared_settled": True,
            },
        )
    )
    sup.step_sync_and_reconcile(_make_budget())
    obs, _mono = sup._obs[may_rec.acquisition_id]
    assert obs.observed is False and obs.shared_settled is False
    assert obs.reconcile_authority_status is None
    assert may_rec.acquisition_id in sup._reconcile_backoff


def test_phase0_safety_path_defers_when_attempt_control_lock_busy(tmp_path: Path) -> None:
    proc, pi = _spawn_ignoring_sigterm()
    try:
        tid = _task_id(85)
        aid = AttemptId(tid, 1)
        acq = AcquisitionId("acq-busy-60")
        clm = LaunchClaimant(
            _RUNTIME_ID,
            _PROJECT_ID,
            _BINDING_GEN,
            acq,
            aid,
            FencingToken(7),
            LaunchId("1" * 32),
            Nonce("2" * 32),
            pi.host_id,
            pi.boot_id,
            pi.pid_ns,
            os.getpid(),
            1,
        )
        rec = _base_record(acq.value, 85, _S.TERMINATING, pi=pi, claimant=clm)
        locks = LockHierarchy()
        storage = DurableStore()
        dec, created = create_or_load_termination_decision(
            tmp_path,
            project_id=_PROJECT_ID,
            binding_gen=_BINDING_GEN,
            acquisition_id=acq,
            task_id=tid,
            attempt_id=aid,
            fencing_token=FencingToken(7),
            cause="cancel_requested",
            process_identity=pi,
            grace_seconds=0.05,
            now_utc=_utc_now(),
            locks=locks,
            storage=storage,
            blocking=True,
        )
        assert created is True and dec is not None
        mark_termination_shared_committed(
            tmp_path,
            project_id=_PROJECT_ID,
            attempt_id=aid,
            decision_id=dec.decision_id,
            committed_at=_utc_now(),
            locks=locks,
            storage=storage,
            blocking=True,
        )
        sup = AttemptSupervisor(
            machine_root=tmp_path,
            instance_id=_INSTANCE,
            capabilities=_LIVE_CAPS,
            responsibilities=_FakeResponsibilities([rec]),
            sync_sink=_FakeSyncSink(),
            locks=locks,
            storage=storage,
        )
        assert sup.cold_start_census(_make_budget()).census_complete is True
        sup._responsibilities = _PoisonResponsibilities()  # type: ignore[assignment]
        sup._sync_sink = _PoisonSyncSink()  # type: ignore[assignment]

        lock_path = attempt_control_lock_key(tmp_path, _PROJECT_ID, aid).path
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        holder_script = (
            "import fcntl, sys; "
            f"f = open({str(lock_path)!r}, 'a+'); "
            "fcntl.flock(f.fileno(), fcntl.LOCK_EX); "
            "sys.stdout.write('LOCKED\\n'); sys.stdout.flush(); "
            "sys.stdin.readline()"
        )
        holder = subprocess.Popen(
            [sys.executable, "-c", holder_script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        try:
            assert holder.stdout is not None and holder.stdout.readline().strip() == b"LOCKED"
            res = sup.step_local_safety_path(_make_budget())
        finally:
            if holder.stdin is not None:
                holder.stdin.close()
            if holder.stdout is not None:
                holder.stdout.close()
            holder.wait(timeout=3.0)
        assert res.deferred_lock_busy == 1
        assert res.signals_advanced == 0
        assert proc.poll() is None
    finally:
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)


def _create_committed_decision(
    root: Path,
    rec: LocalResponsibilityRecord,
    pi: ProcessIdentity,
    *,
    locks: LockHierarchy,
    storage: DurableStore,
    grace_seconds: float = 0.05,
) -> Any:
    assert rec.identity.attempt_id is not None
    dec, created = create_or_load_termination_decision(
        root,
        project_id=rec.identity.project_id,
        binding_gen=_BINDING_GEN,
        acquisition_id=rec.acquisition_id,
        task_id=rec.identity.task_id,
        attempt_id=rec.identity.attempt_id,
        fencing_token=FencingToken(7),
        cause="cancel_requested",
        process_identity=pi,
        grace_seconds=grace_seconds,
        now_utc=_utc_now(),
        locks=locks,
        storage=storage,
        blocking=True,
    )
    assert created is True and dec is not None
    committed = mark_termination_shared_committed(
        root,
        project_id=rec.identity.project_id,
        attempt_id=rec.identity.attempt_id,
        decision_id=dec.decision_id,
        committed_at=_utc_now(),
        locks=locks,
        storage=storage,
        blocking=True,
    )
    assert committed is not None
    return committed


def _close_proc(proc: subprocess.Popen[bytes]) -> None:
    if proc.stdout is not None:
        proc.stdout.close()
    if proc.poll() is None:
        proc.kill()
        proc.wait(timeout=2.0)


def test_cli_drain_phase0_sends_no_signals_and_leaves_decision_untouched(tmp_path: Path) -> None:
    proc, pi = _spawn_ignoring_sigterm()
    try:
        tid = _task_id(101)
        aid = AttemptId(tid, 1)
        clm = _dead_claimant(AcquisitionId("acq-drain-term"), aid)
        rec = _base_record("acq-drain-term", 101, _S.TERMINATING, pi=pi, claimant=clm)
        locks, storage = LockHierarchy(), DurableStore()
        dec = _create_committed_decision(tmp_path, rec, pi, locks=locks, storage=storage)
        sup = AttemptSupervisor(
            machine_root=tmp_path,
            instance_id=_INSTANCE,
            capabilities=_DRAIN_CAPS,
            responsibilities=_FakeResponsibilities([rec]),
            sync_sink=_FakeSyncSink(),
            locks=locks,
            storage=storage,
        )
        assert sup.cold_start_census(_make_budget()).census_complete is True
        sup._responsibilities = _PoisonResponsibilities()  # type: ignore[assignment]
        sup._sync_sink = _PoisonSyncSink()  # type: ignore[assignment]
        res = sup.step_local_safety_path(_make_budget())
        assert res.signals_advanced == 0
        assert res.deferred_lock_busy == 0
        assert proc.poll() is None
        after_list = list_termination_decisions(tmp_path, _PROJECT_ID, aid, storage=storage)
        after = next(d for d in after_list if d.decision_id == dec.decision_id)
        assert after.state is TerminationState.SIGNAL_COMMITTED
        assert after.shared_commitment is SharedCommitmentState.COMMITTED
        assert after.signal_attempts == ()
    finally:
        _close_proc(proc)


def test_live_observation_ttl_refreshes_and_picks_up_cancel(tmp_path: Path) -> None:
    proc, raw_pi = _spawn_ignoring_sigterm()
    try:
        clock = [10.0]
        pi = ProcessIdentity(
            raw_pi.host_id,
            raw_pi.boot_id,
            raw_pi.pid_ns,
            proc.pid,
            raw_pi.process_group_start_ticks,
            proc.pid,
            raw_pi.process_group_start_ticks,
        )
        tid = _task_id(102)
        aid = AttemptId(tid, 1)
        clm = replace(
            _dead_claimant(AcquisitionId("acq-ttl-1"), aid),
            wrapper_pid=proc.pid,
            wrapper_start_ticks=raw_pi.process_group_start_ticks,
        )
        rec = _base_record("acq-ttl-1", 102, _S.LIVE, pi=pi, claimant=clm)
        _write_attempt_evidence(tmp_path, rec, with_exit=False)
        resp = _FakeResponsibilities([rec])
        sync = _FakeSyncSink()
        sup = AttemptSupervisor(
            machine_root=tmp_path,
            instance_id=_INSTANCE,
            capabilities=_LIVE_CAPS,
            responsibilities=resp,
            sync_sink=sync,
            live_observation_ttl_seconds=5.0,
            now_utc_fn=lambda: _T2,
            monotonic_fn=lambda: clock[0],
        )
        assert sup.cold_start_census(_make_budget()).census_complete is True

        # Initial reconcile emits ObserveAttemptRequest.
        step1 = sup.step_sync_and_reconcile(_make_budget())
        assert step1.sync_requests_submitted == 1
        kind1, req1, req_id1 = sync.submitted[-1]
        assert kind1 == "observe_attempt"
        sync.complete(
            req_id1,
            SyncOperationKey("observe_attempt", rec.acquisition_id, aid),
            {"scope_kind": "attempt", "verdict": "verified", "attempt_status": "running", "terminate_running": False},
        )
        # Before TTL expires, no refresh request is emitted.
        step2 = sup.step_sync_and_reconcile(_make_budget())
        assert step2.sync_requests_submitted == 0
        assert len(sync.submitted) == 1

        # Advance past TTL -> fresh ObserveAttemptRequest emitted and deduplicated while in-flight.
        clock[0] = 15.0
        step3 = sup.step_sync_and_reconcile(_make_budget())
        assert step3.sync_requests_submitted == 1
        kind2, _req2, req_id2 = sync.submitted[-1]
        assert kind2 == "observe_attempt"
        clock[0] = 20.0
        step4 = sup.step_sync_and_reconcile(_make_budget())
        assert step4.sync_requests_submitted == 0
        assert len(sync.submitted) == 2

        # Delivering terminate_running=True triggers termination creation/transition.
        sync.complete(
            req_id2,
            SyncOperationKey("observe_attempt", rec.acquisition_id, aid),
            {
                "scope_kind": "attempt",
                "verdict": "verified",
                "attempt_status": "running",
                "terminate_running": True,
                "termination_cause": "cancel_requested",
            },
        )
        step5 = sup.step_sync_and_reconcile(_make_budget())
        assert step5.transitions_submitted >= 1 or step5.sync_requests_submitted >= 1
        assert resp.records[rec.acquisition_id].state is _S.TERMINATING
        del req1
    finally:
        _close_proc(proc)


def test_uncertain_census_blocks_absence_attestation_and_quiescence(tmp_path: Path) -> None:
    for case_name, override in (
        ("capacity_uncertain", _snapshot((), census_complete=True, capacity_uncertain=True)),
        ("backpressure", _snapshot((), census_complete=True, backpressure_active=True)),
        ("over_cap", _snapshot((), census_complete=True, total_records=COLD_START_CENSUS_MAX_RECORDS + 1)),
    ):
        resp = _FakeResponsibilities()
        resp.census_override = override
        sup = AttemptSupervisor(
            machine_root=tmp_path / case_name,
            instance_id=_INSTANCE,
            capabilities=_LIVE_CAPS,
            responsibilities=resp,
            sync_sink=_FakeSyncSink(),
        )
        census = sup.cold_start_census(_make_budget())
        assert sup.is_startup_complete is True
        assert census.census_complete is True
        assert sup.quiescence_summary().quiescent is False
        tid = _task_id(110)
        aid = AttemptId(tid, 1)
        intent = LocalCleanupIntent(
            OperationId(f"ob-unc-{case_name}"),
            tid,
            Revision(2),
            _MACHINE,
            (aid,),
            "terminal_attempt",
            "tx-term-unc",
            Digest("d" * 64),
        )
        out = sup.advance_local_cleanup_intent(
            _PROJECT_ID,
            intent,
            binding_generation=_BINDING_GEN,
            runtime_id=_RUNTIME_ID,
            shared_ack_committed=False,
            budget=_make_budget(),
        )
        assert isinstance(out, BlockedOrphanEvidence), f"{case_name} unexpectedly attested absence: {out}"


def test_phase0_safety_path_respects_work_budget(tmp_path: Path) -> None:
    proc1, pi1 = _spawn_ignoring_sigterm()
    proc2, pi2 = _spawn_ignoring_sigterm()
    try:
        tid1, tid2 = _task_id(120), _task_id(121)
        aid1, aid2 = AttemptId(tid1, 1), AttemptId(tid2, 1)
        rec1 = _base_record(
            "acq-bud-1", 120, _S.TERMINATING, pi=pi1, claimant=_dead_claimant(AcquisitionId("acq-bud-1"), aid1)
        )
        rec2 = _base_record(
            "acq-bud-2", 121, _S.TERMINATING, pi=pi2, claimant=_dead_claimant(AcquisitionId("acq-bud-2"), aid2)
        )
        locks, storage = LockHierarchy(), DurableStore()
        dec1 = _create_committed_decision(tmp_path, rec1, pi1, locks=locks, storage=storage, grace_seconds=5.0)
        dec2 = _create_committed_decision(tmp_path, rec2, pi2, locks=locks, storage=storage, grace_seconds=5.0)
        sup = AttemptSupervisor(
            machine_root=tmp_path,
            instance_id=_INSTANCE,
            capabilities=_LIVE_CAPS,
            responsibilities=_FakeResponsibilities([rec1, rec2]),
            sync_sink=_FakeSyncSink(),
            locks=locks,
            storage=storage,
        )
        assert sup.cold_start_census(_make_budget()).census_complete is True
        # Queue a committed term flush item as well; exhausted budget must touch nothing.
        pending_item = (_PROJECT_ID, aid1, dec1.decision_id)
        sup._committed_terms[pending_item] = None
        exhausted = _make_budget(items=1, ops=10)
        exhausted.consume_item()
        res0 = sup.step_local_safety_path(exhausted)
        assert res0.budget_exhausted is True
        assert res0.probed_count == 0 and res0.signals_advanced == 0 and res0.deferred_lock_busy == 0
        assert pending_item in sup._committed_terms
        d1_before = next(
            d
            for d in list_termination_decisions(tmp_path, _PROJECT_ID, aid1, storage=storage)
            if d.decision_id == dec1.decision_id
        )
        d2_before = next(
            d
            for d in list_termination_decisions(tmp_path, _PROJECT_ID, aid2, storage=storage)
            if d.decision_id == dec2.decision_id
        )
        assert d1_before.state is TerminationState.SIGNAL_COMMITTED
        assert d2_before.state is TerminationState.SIGNAL_COMMITTED
        assert proc1.poll() is None and proc2.poll() is None

        # Budget allowing exactly 1 item must step at most 1 committed decision.
        sup._committed_terms.clear()
        res1 = sup.step_local_safety_path(_make_budget(items=1, ops=10))
        assert res1.budget_exhausted is True
        assert res1.signals_advanced == 1
        d1_state = next(
            d
            for d in list_termination_decisions(tmp_path, _PROJECT_ID, aid1, storage=storage)
            if d.decision_id == dec1.decision_id
        ).state
        d2_state = next(
            d
            for d in list_termination_decisions(tmp_path, _PROJECT_ID, aid2, storage=storage)
            if d.decision_id == dec2.decision_id
        ).state
        assert {d1_state, d2_state} == {TerminationState.SIGTERM_SENT, TerminationState.SIGNAL_COMMITTED}
    finally:
        _close_proc(proc1)
        _close_proc(proc2)


def test_orphan_scan_resumes_incrementally_without_rescanning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import qqtools.plugins.qexp.execution.supervisor as supervisor_mod

    for proj in ("proj-a", "proj-b"):
        for att in ("att-1", "att-2"):
            (tmp_path / "evidence" / proj / att).mkdir(parents=True)

    opened: list[Path] = []
    real_open = supervisor_mod.open_directory_nofollow

    def _spy_open(path: Path) -> Any:
        opened.append(path)
        return real_open(path)

    monkeypatch.setattr(supervisor_mod, "open_directory_nofollow", _spy_open)
    sup = AttemptSupervisor(
        machine_root=tmp_path,
        instance_id=_INSTANCE,
        capabilities=_LIVE_CAPS,
        responsibilities=_FakeResponsibilities(),
        sync_sink=_FakeSyncSink(),
    )
    first = sup.cold_start_census(_make_budget(items=64, ops=3))
    assert first.census_complete is False
    final = first
    for _ in range(10):
        if final.census_complete:
            break
        final = sup.cold_start_census(_make_budget(items=64, ops=3))
    assert final.census_complete is True
    assert final.orphan_evidence_dirs == ("proj-a/att-1", "proj-a/att-2", "proj-b/att-1", "proj-b/att-2")
    assert len(opened) == len(set(opened))


def test_step_sync_expires_overdue_handoff_and_unblocks_quiescence(tmp_path: Path) -> None:
    clock = [1.0]
    launcher = DetachedRunnerLauncher(start_reaper=False, monotonic_fn=lambda: clock[0])
    try:
        tid = _task_id(130)
        aid = AttemptId(tid, 1)
        acq = AcquisitionId("acq-ho-expire")
        handle = LaunchHandle(
            LaunchId("1" * 32),
            acq,
            _PROJECT_ID,
            tid,
            aid,
            os.getpid(),
            1.0,
            5.0,
            LaunchHandoffState.PENDING,
        )
        launcher.handoff_tracker().register_handoff(handle)
        rec = _base_record(acq.value, 130, _S.LAUNCH_INTENT, claimant=_dead_claimant(acq, aid))
        resp = _FakeResponsibilities([rec])
        sup = AttemptSupervisor(
            machine_root=tmp_path,
            instance_id=_INSTANCE,
            capabilities=_LIVE_CAPS,
            responsibilities=resp,
            sync_sink=_FakeSyncSink(),
            launcher=launcher,
            now_utc_fn=lambda: _T2,
            monotonic_fn=lambda: clock[0],
        )
        assert sup.cold_start_census(_make_budget()).census_complete is True
        clock[0] = 2.0
        assert sup._handoff_active(acq) is True
        assert sup.quiescence_summary().pending_handoff_count == 1
        assert sup.quiescence_summary().quiescent is False

        # Past deadline_mono=5.0: step_sync_and_reconcile expires the overdue handoff.
        clock[0] = 6.0
        sup.step_sync_and_reconcile(_make_budget())
        updated_handle = launcher.handoff_tracker().get_handle(acq)
        assert updated_handle is not None and updated_handle.state is LaunchHandoffState.TIMED_OUT
        assert sup._handoff_active(acq) is False

        # Once the record is removed, quiescence_summary reflects zero pending handoffs and quiescent=True.
        resp.records.pop(acq, None)
        sup.step_sync_and_reconcile(_make_budget())
        summary = sup.quiescence_summary()
        assert summary.pending_handoff_count == 0
        assert summary.quiescent is True
    finally:
        launcher.close()


def test_weighted_tier_scheduling_prevents_hot_starving_warm_and_cold(tmp_path: Path) -> None:
    proc, raw_pi = _spawn_ignoring_sigterm()
    try:
        pi = ProcessIdentity(
            raw_pi.host_id,
            raw_pi.boot_id,
            raw_pi.pid_ns,
            proc.pid,
            raw_pi.process_group_start_ticks,
            proc.pid,
            raw_pi.process_group_start_ticks,
        )
        hot_recs = []
        for idx in range(64):
            acq = AcquisitionId(f"acq-hot-{idx:02d}")
            aid = AttemptId(_task_id(200 + idx), 1)
            clm = replace(
                _dead_claimant(acq, aid),
                wrapper_pid=proc.pid,
                wrapper_start_ticks=raw_pi.process_group_start_ticks,
            )
            hot_recs.append(_base_record(acq.value, 200 + idx, _S.LIVE, pi=pi, claimant=clm))

        warm_rec = _base_record("acq-warm-1", 301, _S.EXIT_AWAITING_SHARED)
        cold_rec = _base_record("acq-cold-1", 302, _S.SHARED_SETTLED)
        _write_attempt_evidence(tmp_path, warm_rec, with_exit=True)
        _write_attempt_evidence(tmp_path, cold_rec, with_exit=True)

        resp = _FakeResponsibilities([*hot_recs, warm_rec, cold_rec])
        sync = _FakeSyncSink()
        sup = AttemptSupervisor(
            machine_root=tmp_path,
            instance_id=_INSTANCE,
            capabilities=_LIVE_CAPS,
            responsibilities=resp,
            sync_sink=sync,
            now_utc_fn=lambda: _T2,
        )
        assert sup.cold_start_census(_make_budget(items=128, ops=256)).census_complete is True
        res = sup.step_sync_and_reconcile(_make_budget(items=64, ops=256))
        assert res.budget_exhausted is True
        # HOT still gets majority share, yet WARM and COLD both advance in slice 1 without starvation.
        assert res.sync_requests_submitted >= 1
        assert any(
            kind == "observe_attempt" and req.acquisition_id == warm_rec.acquisition_id
            for kind, req, _ in sync.submitted
        )
        assert resp.records[cold_rec.acquisition_id].state is _S.CLEANUP_RECEIPT_ISSUED

        # Even under a tiny 2-item budget, phase rotation serves WARM and COLD within 3 slices.
        warm2 = _base_record("acq-warm-2", 303, _S.EXIT_AWAITING_SHARED)
        cold2 = _base_record("acq-cold-2", 304, _S.SHARED_SETTLED)
        _write_attempt_evidence(tmp_path / "tiny", warm2, with_exit=True)
        _write_attempt_evidence(tmp_path / "tiny", cold2, with_exit=True)
        resp2 = _FakeResponsibilities([*hot_recs, warm2, cold2])
        sync2 = _FakeSyncSink()
        sup2 = AttemptSupervisor(
            machine_root=tmp_path / "tiny",
            instance_id=_INSTANCE,
            capabilities=_LIVE_CAPS,
            responsibilities=resp2,
            sync_sink=sync2,
            now_utc_fn=lambda: _T2,
        )
        assert sup2.cold_start_census(_make_budget(items=128, ops=256)).census_complete is True
        for _ in range(3):
            sup2.step_sync_and_reconcile(_make_budget(items=2, ops=20))
        assert any(
            kind == "observe_attempt" and req.acquisition_id == warm2.acquisition_id for kind, req, _ in sync2.submitted
        )
        assert resp2.records[cold2.acquisition_id].state is _S.CLEANUP_RECEIPT_ISSUED
    finally:
        _close_proc(proc)


def test_orphan_scan_bounds_scandir_reads_per_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import qqtools.plugins.qexp.execution.supervisor as supervisor_mod

    expected = {f"proj-big/att-{idx:03d}" for idx in range(150)}
    for rel in expected:
        (tmp_path / "evidence" / rel).mkdir(parents=True)

    counts = {"yielded": 0, "stats": 0}
    closed_flags: list[bool] = []
    real_scandir = supervisor_mod.os.scandir

    class _CountingEntry:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        @property
        def name(self) -> str:
            return self._inner.name

        def stat(self, *, follow_symlinks: bool = False) -> Any:
            counts["stats"] += 1
            return self._inner.stat(follow_symlinks=follow_symlinks)

    class _CountingIter:
        def __init__(self, inner: Any) -> None:
            self._inner = inner
            self._idx = len(closed_flags)
            closed_flags.append(False)

        def __next__(self) -> _CountingEntry:
            entry = next(self._inner)
            counts["yielded"] += 1
            return _CountingEntry(entry)

        def close(self) -> None:
            closed_flags[self._idx] = True
            self._inner.close()

    monkeypatch.setattr(supervisor_mod.os, "scandir", lambda fd: _CountingIter(real_scandir(fd)))
    sup = AttemptSupervisor(
        machine_root=tmp_path,
        instance_id=_INSTANCE,
        capabilities=_LIVE_CAPS,
        responsibilities=_FakeResponsibilities(),
        sync_sink=_FakeSyncSink(),
    )
    first = sup.cold_start_census(_make_budget(items=64, ops=8))
    assert first.census_complete is False
    # Must NOT enumerate or stat all 150 entries on call 1.
    assert counts["yielded"] <= 8
    assert counts["stats"] <= 8

    status = first
    for _ in range(40):
        if status.census_complete:
            break
        status = sup.cold_start_census(_make_budget(items=64, ops=8))
    assert status.census_complete is True
    assert set(status.orphan_evidence_dirs) == expected
    assert closed_flags and all(closed_flags)


def test_phase0_does_not_scan_termination_decisions_when_budget_exhausted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import qqtools.plugins.qexp.execution.supervisor as supervisor_mod

    proc1, pi1 = _spawn_ignoring_sigterm()
    proc2, pi2 = _spawn_ignoring_sigterm()
    try:
        tid1, tid2 = _task_id(320), _task_id(321)
        aid1, aid2 = AttemptId(tid1, 1), AttemptId(tid2, 1)
        rec1 = _base_record(
            "acq-scan-1", 320, _S.TERMINATING, pi=pi1, claimant=_dead_claimant(AcquisitionId("acq-scan-1"), aid1)
        )
        rec2 = _base_record(
            "acq-scan-2", 321, _S.TERMINATING, pi=pi2, claimant=_dead_claimant(AcquisitionId("acq-scan-2"), aid2)
        )
        locks, storage = LockHierarchy(), DurableStore()
        _create_committed_decision(tmp_path, rec1, pi1, locks=locks, storage=storage, grace_seconds=5.0)
        _create_committed_decision(tmp_path, rec2, pi2, locks=locks, storage=storage, grace_seconds=5.0)
        sup = AttemptSupervisor(
            machine_root=tmp_path,
            instance_id=_INSTANCE,
            capabilities=_LIVE_CAPS,
            responsibilities=_FakeResponsibilities([rec1, rec2]),
            sync_sink=_FakeSyncSink(),
            locks=locks,
            storage=storage,
        )
        assert sup.cold_start_census(_make_budget()).census_complete is True

        scan_calls: list[AttemptId] = []
        real_list = supervisor_mod.termination.list_termination_decisions

        def _spy_list(root: Path, proj_id: Any, att_id: AttemptId, *, storage: DurableStore) -> Any:
            scan_calls.append(att_id)
            return real_list(root, proj_id, att_id, storage=storage)

        monkeypatch.setattr(supervisor_mod.termination, "list_termination_decisions", _spy_list)
        exhausted = _make_budget(items=1, ops=10)
        exhausted.consume_item()
        res0 = sup.step_local_safety_path(exhausted)
        assert res0.budget_exhausted is True
        assert scan_calls == []

        # Budget allowing 1 item scans & steps record 1, never scanning record 2.
        res1 = sup.step_local_safety_path(_make_budget(items=1, ops=10))
        assert res1.budget_exhausted is True
        assert res1.signals_advanced == 1
        assert len(scan_calls) == 1
    finally:
        _close_proc(proc1)
        _close_proc(proc2)


def test_cold_started_terminating_bootstraps_initial_observe_attempt(tmp_path: Path) -> None:
    proc, raw_pi = _spawn_ignoring_sigterm()
    try:
        pi = ProcessIdentity(
            raw_pi.host_id,
            raw_pi.boot_id,
            raw_pi.pid_ns,
            proc.pid,
            raw_pi.process_group_start_ticks,
            proc.pid,
            raw_pi.process_group_start_ticks,
        )
        acq = AcquisitionId("acq-term-boot")
        aid = AttemptId(_task_id(330), 1)
        clm = replace(
            _dead_claimant(acq, aid), wrapper_pid=proc.pid, wrapper_start_ticks=raw_pi.process_group_start_ticks
        )
        rec = _base_record(acq.value, 330, _S.TERMINATING, pi=pi, claimant=clm)
        _write_attempt_evidence(tmp_path, rec, with_exit=False)
        locks, storage = LockHierarchy(), DurableStore()
        _create_committed_decision(tmp_path, rec, pi, locks=locks, storage=storage, grace_seconds=5.0)
        sync = _FakeSyncSink()
        sup = AttemptSupervisor(
            machine_root=tmp_path,
            instance_id=_INSTANCE,
            capabilities=_LIVE_CAPS,
            responsibilities=_FakeResponsibilities([rec]),
            sync_sink=sync,
            locks=locks,
            storage=storage,
            now_utc_fn=lambda: _T2,
        )
        assert sup.cold_start_census(_make_budget()).census_complete is True
        step1 = sup.step_sync_and_reconcile(_make_budget())
        assert step1.sync_requests_submitted == 1
        obs_reqs = [item for item in sync.submitted if item[0] == "observe_attempt"]
        assert len(obs_reqs) == 1
        # Still in-flight -> deduplicated on subsequent reconcile.
        step2 = sup.step_sync_and_reconcile(_make_budget())
        assert step2.sync_requests_submitted == 0
        assert len([item for item in sync.submitted if item[0] == "observe_attempt"]) == 1
    finally:
        _close_proc(proc)


def test_lazy_facade_exports_default_live_observation_ttl_seconds() -> None:
    import qqtools.plugins.qexp.execution as execution_pkg

    assert "DEFAULT_LIVE_OBSERVATION_TTL_SECONDS" in execution_pkg.__all__
    assert execution_pkg.DEFAULT_LIVE_OBSERVATION_TTL_SECONDS == 5.0


def test_weighted_cursors_visit_every_warm_and_cold_record_under_items_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import qqtools.plugins.qexp.execution.supervisor as supervisor_mod

    proc, raw_pi = _spawn_ignoring_sigterm()
    try:
        pi = ProcessIdentity(
            raw_pi.host_id,
            raw_pi.boot_id,
            raw_pi.pid_ns,
            proc.pid,
            raw_pi.process_group_start_ticks,
            proc.pid,
            raw_pi.process_group_start_ticks,
        )
        hot_recs = []
        for idx in range(8):
            acq = AcquisitionId(f"acq-h-{idx:02d}")
            aid = AttemptId(_task_id(400 + idx), 1)
            clm = replace(
                _dead_claimant(acq, aid), wrapper_pid=proc.pid, wrapper_start_ticks=raw_pi.process_group_start_ticks
            )
            hot_recs.append(_base_record(acq.value, 400 + idx, _S.LIVE, pi=pi, claimant=clm))
        warm_recs = [_base_record(f"acq-w-{idx:02d}", 420 + idx, _S.EXIT_AWAITING_SHARED) for idx in range(6)]
        cold_recs = [_base_record(f"acq-c-{idx:02d}", 440 + idx, _S.SHARED_SETTLED) for idx in range(6)]
        for rec in (*warm_recs, *cold_recs):
            _write_attempt_evidence(tmp_path, rec, with_exit=True)

        visited: list[str] = []
        real_plan = supervisor_mod.reconciliation.plan_attempt_reconciliation

        def _spy_plan(rec: LocalResponsibilityRecord, **kwargs: Any) -> Any:
            visited.append(rec.acquisition_id.value)
            return real_plan(rec, **kwargs)

        monkeypatch.setattr(supervisor_mod.reconciliation, "plan_attempt_reconciliation", _spy_plan)
        sup = AttemptSupervisor(
            machine_root=tmp_path,
            instance_id=_INSTANCE,
            capabilities=_LIVE_CAPS,
            responsibilities=_FakeResponsibilities([*hot_recs, *warm_recs, *cold_recs]),
            sync_sink=_FakeSyncSink(),
            now_utc_fn=lambda: _T2,
        )
        assert sup.cold_start_census(_make_budget(items=64, ops=256)).census_complete is True
        for _ in range(36):
            sup.step_sync_and_reconcile(_make_budget(items=1, ops=10))
        expected_warm = {r.acquisition_id.value for r in warm_recs}
        expected_cold = {r.acquisition_id.value for r in cold_recs}
        assert expected_warm.issubset(visited)
        assert expected_cold.issubset(visited)
    finally:
        _close_proc(proc)


def test_orphan_scan_handles_iter_oserror_and_budgets_disappearing_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import qqtools.plugins.qexp.execution.supervisor as supervisor_mod

    real_scandir = supervisor_mod.os.scandir
    # Subcase A: OSError raised directly from scandir iterator __next__ must not escape.
    err_root = tmp_path / "iter_err"
    (err_root / "evidence" / "proj-err").mkdir(parents=True)
    closed_err: list[bool] = []

    class _ErrIter:
        def __init__(self) -> None:
            closed_err.append(False)

        def __next__(self) -> Any:
            raise OSError("simulated EIO")

        def close(self) -> None:
            closed_err[0] = True

    monkeypatch.setattr(supervisor_mod.os, "scandir", lambda _fd: _ErrIter())
    sup_err = AttemptSupervisor(
        machine_root=err_root,
        instance_id=_INSTANCE,
        capabilities=_LIVE_CAPS,
        responsibilities=_FakeResponsibilities(),
        sync_sink=_FakeSyncSink(),
    )
    status_err = sup_err.cold_start_census(_make_budget())
    assert status_err.capacity_uncertain is True
    assert any("OSError" in item for item in status_err.corrupt_files)
    assert closed_err == [True]

    # Subcase B: disappearing entries (FileNotFoundError on stat) each consume 1 budget op.
    van_root = tmp_path / "vanish"
    for idx in range(5):
        (van_root / "evidence" / "proj-v" / f"att-{idx}").mkdir(parents=True)
    vanish_stats = {"count": 0}
    closed_van: list[bool] = []

    class _VanishEntry:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        @property
        def name(self) -> str:
            return self._inner.name

        def stat(self, *, follow_symlinks: bool = False) -> Any:
            vanish_stats["count"] += 1
            if "att-" in self._inner.name:
                raise FileNotFoundError(self._inner.name)
            return self._inner.stat(follow_symlinks=follow_symlinks)

    class _VanishIter:
        def __init__(self, inner: Any) -> None:
            self._inner = inner
            self._idx = len(closed_van)
            closed_van.append(False)

        def __next__(self) -> _VanishEntry:
            return _VanishEntry(next(self._inner))

        def close(self) -> None:
            closed_van[self._idx] = True
            self._inner.close()

    monkeypatch.setattr(supervisor_mod.os, "scandir", lambda fd: _VanishIter(real_scandir(fd)))
    sup_van = AttemptSupervisor(
        machine_root=van_root,
        instance_id=_INSTANCE,
        capabilities=_LIVE_CAPS,
        responsibilities=_FakeResponsibilities(),
        sync_sink=_FakeSyncSink(),
    )
    s1 = sup_van.cold_start_census(_make_budget(items=64, ops=4))
    assert s1.census_complete is False
    assert vanish_stats["count"] <= 2
    s2 = sup_van.cold_start_census(_make_budget(items=64, ops=3))
    assert s2.census_complete is False
    assert vanish_stats["count"] <= 4
    status_van = s2
    for _ in range(10):
        if status_van.census_complete:
            break
        status_van = sup_van.cold_start_census(_make_budget(items=64, ops=3))
    assert status_van.census_complete is True
    assert status_van.orphan_evidence_dirs == ()
    assert closed_van and all(closed_van)


def test_phase0_one_op_budget_advances_termination_across_slices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import qqtools.plugins.qexp.execution.supervisor as supervisor_mod

    proc, pi = _spawn_ignoring_sigterm()
    try:
        tid = _task_id(460)
        aid = AttemptId(tid, 1)
        rec = _base_record(
            "acq-one-op", 460, _S.TERMINATING, pi=pi, claimant=_dead_claimant(AcquisitionId("acq-one-op"), aid)
        )
        locks, storage = LockHierarchy(), DurableStore()
        dec = _create_committed_decision(tmp_path, rec, pi, locks=locks, storage=storage, grace_seconds=0.05)
        sup = AttemptSupervisor(
            machine_root=tmp_path,
            instance_id=_INSTANCE,
            capabilities=_LIVE_CAPS,
            responsibilities=_FakeResponsibilities([rec]),
            sync_sink=_FakeSyncSink(),
            locks=locks,
            storage=storage,
        )
        assert sup.cold_start_census(_make_budget()).census_complete is True

        scans = 0
        real_list = supervisor_mod.termination.list_termination_decisions

        def _spy_list(root: Path, proj_id: Any, att_id: AttemptId, *, storage: DurableStore) -> Any:
            nonlocal scans
            scans += 1
            return real_list(root, proj_id, att_id, storage=storage)

        monkeypatch.setattr(supervisor_mod.termination, "list_termination_decisions", _spy_list)
        d_path = tmp_path / "evidence" / _PROJECT_ID.value / aid.value / "termination" / f"{dec.decision_id}.json"

        # Call 1 (1 op): scans and caches pending decision without stepping yet.
        r1 = sup.step_local_safety_path(_make_budget(items=1, ops=1))
        assert r1.budget_exhausted is True and r1.signals_advanced == 0 and scans == 1

        # Call 2 (1 op): steps SIGTERM without re-scanning.
        r2 = sup.step_local_safety_path(_make_budget(items=1, ops=1))
        assert r2.signals_advanced == 1 and scans == 1
        assert read_termination_decision(d_path, storage=storage).state is TerminationState.SIGTERM_SENT

        # Call 3 (1 op after grace): steps SIGKILL without re-scanning.
        time.sleep(0.1)
        r3 = sup.step_local_safety_path(_make_budget(items=1, ops=1))
        assert r3.signals_advanced == 1 and scans == 1
        assert read_termination_decision(d_path, storage=storage).state is TerminationState.SIGKILL_SENT

        # Call 4 (1 op after exit): steps CONFIRMED without re-scanning and clears cache.
        proc.wait(timeout=3.0)
        r4 = sup.step_local_safety_path(_make_budget(items=1, ops=1))
        assert r4.signals_advanced == 1 and scans == 1
        assert read_termination_decision(d_path, storage=storage).state is TerminationState.CONFIRMED
        assert rec.acquisition_id not in sup._pending_terms
    finally:
        _close_proc(proc)


def test_publish_running_empty_payload_sets_running_and_stops_republish(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.execution.reconciliation import SharedAttemptObservation

    proc, raw_pi = _spawn_ignoring_sigterm()
    try:
        clock = [10.0]
        pi = ProcessIdentity(
            raw_pi.host_id,
            raw_pi.boot_id,
            raw_pi.pid_ns,
            proc.pid,
            raw_pi.process_group_start_ticks,
            proc.pid,
            raw_pi.process_group_start_ticks,
        )
        acq = AcquisitionId("acq-pub-run")
        aid = AttemptId(_task_id(470), 1)
        clm = replace(
            _dead_claimant(acq, aid), wrapper_pid=proc.pid, wrapper_start_ticks=raw_pi.process_group_start_ticks
        )
        rec = _base_record(acq.value, 470, _S.LIVE, pi=pi, claimant=clm)
        _write_attempt_evidence(tmp_path, rec, with_exit=False)
        sync = _FakeSyncSink()
        sup = AttemptSupervisor(
            machine_root=tmp_path,
            instance_id=_INSTANCE,
            capabilities=_LIVE_CAPS,
            responsibilities=_FakeResponsibilities([rec]),
            sync_sink=sync,
            live_observation_ttl_seconds=5.0,
            now_utc_fn=lambda: _T2,
            monotonic_fn=lambda: clock[0],
        )
        assert sup.cold_start_census(_make_budget()).census_complete is True
        sup._obs[acq] = (SharedAttemptObservation(observed=True, attempt_status="starting"), 10.0)

        step1 = sup.step_sync_and_reconcile(_make_budget())
        assert step1.sync_requests_submitted == 1
        kind1, _req1, req_id1 = sync.submitted[-1]
        assert kind1 == "sync_running"
        sync.complete(req_id1, SyncOperationKey("publish_running", acq, aid), {})

        # Empty-payload publish_running completion must set attempt_status='running' and stop republishing.
        step2 = sup.step_sync_and_reconcile(_make_budget())
        obs_after, _mono = sup._obs[acq]
        assert obs_after.attempt_status == "running"
        assert step2.sync_requests_submitted == 0
        assert len(sync.submitted) == 1

        # TTL refresh continues to work normally once monotonic clock advances past TTL.
        clock[0] = 15.0
        step3 = sup.step_sync_and_reconcile(_make_budget())
        assert step3.sync_requests_submitted == 1
        assert sync.submitted[-1][0] == "observe_attempt"
    finally:
        _close_proc(proc)


@pytest.mark.parametrize(
    ("acq_a_str", "acq_b_str"),
    [("acq-contend-a", "acq-ready-b"), ("acq-contend-z", "acq-ready-a")],
)
def test_contended_flush_committed_terms_does_not_starve_safety_stepping(
    tmp_path: Path, acq_a_str: str, acq_b_str: str
) -> None:
    proc_a, pi_a = _spawn_ignoring_sigterm()
    proc_b, pi_b = _spawn_ignoring_sigterm()
    holder: subprocess.Popen[bytes] | None = None
    try:
        tid_a, tid_b = _task_id(480), _task_id(481)
        aid_a, aid_b = AttemptId(tid_a, 1), AttemptId(tid_b, 1)
        acq_a, acq_b = AcquisitionId(acq_a_str), AcquisitionId(acq_b_str)
        rec_a = _base_record(acq_a.value, 480, _S.TERMINATING, pi=pi_a, claimant=_dead_claimant(acq_a, aid_a))
        rec_b = _base_record(acq_b.value, 481, _S.TERMINATING, pi=pi_b, claimant=_dead_claimant(acq_b, aid_b))
        locks, storage = LockHierarchy(), DurableStore()
        dec_a, created_a = create_or_load_termination_decision(
            tmp_path,
            project_id=_PROJECT_ID,
            binding_gen=_BINDING_GEN,
            acquisition_id=acq_a,
            task_id=tid_a,
            attempt_id=aid_a,
            fencing_token=FencingToken(7),
            cause="cancel_requested",
            process_identity=pi_a,
            grace_seconds=5.0,
            now_utc=_utc_now(),
            locks=locks,
            storage=storage,
            blocking=True,
        )
        assert created_a is True and dec_a is not None
        dec_b = _create_committed_decision(tmp_path, rec_b, pi_b, locks=locks, storage=storage, grace_seconds=0.05)

        sup = AttemptSupervisor(
            machine_root=tmp_path,
            instance_id=_INSTANCE,
            capabilities=_LIVE_CAPS,
            responsibilities=_FakeResponsibilities([rec_a, rec_b]),
            sync_sink=_FakeSyncSink(),
            locks=locks,
            storage=storage,
        )
        assert sup.cold_start_census(_make_budget()).census_complete is True
        pending_a = (_PROJECT_ID, aid_a, dec_a.decision_id)
        sup._committed_terms[pending_a] = None

        # Hold Attempt A's Rank 60 lock externally so every flush attempt yields lock_busy.
        lock_path = attempt_control_lock_key(tmp_path, _PROJECT_ID, aid_a).path
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        holder_script = (
            "import fcntl, sys; "
            f"f = open({str(lock_path)!r}, 'a+'); "
            "fcntl.flock(f.fileno(), fcntl.LOCK_EX); "
            "sys.stdout.write('LOCKED\\n'); sys.stdout.flush(); "
            "sys.stdin.readline()"
        )
        holder = subprocess.Popen([sys.executable, "-c", holder_script], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        assert holder.stdout is not None and holder.stdout.readline().strip() == b"LOCKED"

        b_path = tmp_path / "evidence" / _PROJECT_ID.value / aid_b.value / "termination" / f"{dec_b.decision_id}.json"
        first = sup.step_local_safety_path(_make_budget(items=1, ops=1))
        assert first.budget_exhausted is True and first.deferred_lock_busy == 1
        assert sup._safety_cursor == 0
        for _ in range(16):
            sup.step_local_safety_path(_make_budget(items=1, ops=1))
            st = read_termination_decision(b_path, storage=storage).state
            if st is TerminationState.SIGTERM_SENT:
                time.sleep(0.1)
            elif st is TerminationState.SIGKILL_SENT:
                proc_b.wait(timeout=3.0)
            elif st is TerminationState.CONFIRMED:
                break
        assert read_termination_decision(b_path, storage=storage).state is TerminationState.CONFIRMED
        assert pending_a in sup._committed_terms
    finally:
        if holder is not None:
            if holder.stdin is not None:
                holder.stdin.close()
            if holder.stdout is not None:
                holder.stdout.close()
            holder.wait(timeout=3.0)
        _close_proc(proc_a)
        _close_proc(proc_b)


def test_phase0_one_op_budget_runs_live_fallback_probe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import qqtools.plugins.qexp.execution.supervisor as supervisor_mod

    proc, pi = _spawn_ignoring_sigterm()
    try:
        acq = AcquisitionId("acq-live-probe")
        aid = AttemptId(_task_id(490), 1)
        rec = _base_record(acq.value, 490, _S.LIVE, pi=pi, claimant=_dead_claimant(acq, aid))
        sup = AttemptSupervisor(
            machine_root=tmp_path,
            instance_id=_INSTANCE,
            capabilities=_LIVE_CAPS,
            responsibilities=_FakeResponsibilities([rec]),
            sync_sink=_FakeSyncSink(),
        )
        assert sup.cold_start_census(_make_budget()).census_complete is True

        scans = 0
        probes = 0
        real_list = supervisor_mod.termination.list_termination_decisions
        real_probe = supervisor_mod.process_probe.probe_process_group

        def _spy_list(root: Path, proj_id: Any, att_id: AttemptId, *, storage: DurableStore) -> Any:
            nonlocal scans
            scans += 1
            return real_list(root, proj_id, att_id, storage=storage)

        def _spy_probe(identity: ProcessIdentity) -> Any:
            nonlocal probes
            probes += 1
            return real_probe(identity)

        monkeypatch.setattr(supervisor_mod.termination, "list_termination_decisions", _spy_list)
        monkeypatch.setattr(supervisor_mod.process_probe, "probe_process_group", _spy_probe)

        r1 = sup.step_local_safety_path(_make_budget(items=1, ops=1))
        assert r1.budget_exhausted is True and scans == 1 and probes == 0
        assert acq in sup._pending_probes

        r2 = sup.step_local_safety_path(_make_budget(items=1, ops=1))
        assert r2.probed_count == 1 and scans == 1 and probes == 1
        assert acq not in sup._pending_probes
    finally:
        _close_proc(proc)


def test_contended_flush_does_not_starve_reconcile_under_one_op_budget(tmp_path: Path) -> None:
    proc_a, pi_a = _spawn_ignoring_sigterm()
    proc_b, raw_pi_b = _spawn_ignoring_sigterm()
    holder: subprocess.Popen[bytes] | None = None
    try:
        tid_a, tid_b = _task_id(495), _task_id(496)
        aid_a, aid_b = AttemptId(tid_a, 1), AttemptId(tid_b, 1)
        acq_a, acq_b = AcquisitionId("acq-rec-contend"), AcquisitionId("acq-rec-live")
        rec_a = _base_record(acq_a.value, 495, _S.TERMINATING, pi=pi_a, claimant=_dead_claimant(acq_a, aid_a))
        pi_b = ProcessIdentity(
            raw_pi_b.host_id,
            raw_pi_b.boot_id,
            raw_pi_b.pid_ns,
            proc_b.pid,
            raw_pi_b.process_group_start_ticks,
            proc_b.pid,
            raw_pi_b.process_group_start_ticks,
        )
        clm_b = replace(
            _dead_claimant(acq_b, aid_b), wrapper_pid=proc_b.pid, wrapper_start_ticks=raw_pi_b.process_group_start_ticks
        )
        rec_b = _base_record(acq_b.value, 496, _S.LIVE, pi=pi_b, claimant=clm_b)
        _write_attempt_evidence(tmp_path, rec_b, with_exit=False)
        locks, storage = LockHierarchy(), DurableStore()
        dec_a, created_a = create_or_load_termination_decision(
            tmp_path,
            project_id=_PROJECT_ID,
            binding_gen=_BINDING_GEN,
            acquisition_id=acq_a,
            task_id=tid_a,
            attempt_id=aid_a,
            fencing_token=FencingToken(7),
            cause="cancel_requested",
            process_identity=pi_a,
            grace_seconds=5.0,
            now_utc=_utc_now(),
            locks=locks,
            storage=storage,
            blocking=True,
        )
        assert created_a is True and dec_a is not None
        sync = _FakeSyncSink()
        sup = AttemptSupervisor(
            machine_root=tmp_path,
            instance_id=_INSTANCE,
            capabilities=_LIVE_CAPS,
            responsibilities=_FakeResponsibilities([rec_a, rec_b]),
            sync_sink=sync,
            locks=locks,
            storage=storage,
            now_utc_fn=lambda: _T2,
        )
        assert sup.cold_start_census(_make_budget()).census_complete is True
        pending_a = (_PROJECT_ID, aid_a, dec_a.decision_id)
        sup._committed_terms[pending_a] = None

        lock_path = attempt_control_lock_key(tmp_path, _PROJECT_ID, aid_a).path
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        holder_script = (
            "import fcntl, sys; "
            f"f = open({str(lock_path)!r}, 'a+'); "
            "fcntl.flock(f.fileno(), fcntl.LOCK_EX); "
            "sys.stdout.write('LOCKED\\n'); sys.stdout.flush(); "
            "sys.stdin.readline()"
        )
        holder = subprocess.Popen([sys.executable, "-c", holder_script], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        assert holder.stdout is not None and holder.stdout.readline().strip() == b"LOCKED"

        # Interleave 1-op slices with exhausted slices so exhausted slices cannot reset alternation and starve B.
        for _ in range(4):
            sup.step_sync_and_reconcile(_make_budget(items=1, ops=1))
            exhausted = _make_budget(items=1, ops=1)
            exhausted.consume_item()
            sup.step_sync_and_reconcile(exhausted)
        assert any(kind == "observe_attempt" and req.acquisition_id == acq_b for kind, req, _ in sync.submitted)
        assert pending_a in sup._committed_terms
    finally:
        if holder is not None:
            if holder.stdin is not None:
                holder.stdin.close()
            if holder.stdout is not None:
                holder.stdout.close()
            holder.wait(timeout=3.0)
        _close_proc(proc_a)
        _close_proc(proc_b)


def test_phase0_one_op_budget_runs_terminating_fallback_probe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import qqtools.plugins.qexp.execution.supervisor as supervisor_mod

    proc, pi = _spawn_ignoring_sigterm()
    try:
        tid = _task_id(497)
        aid = AttemptId(tid, 1)
        acq = AcquisitionId("acq-term-probe")
        rec = _base_record(acq.value, 497, _S.TERMINATING, pi=pi, claimant=_dead_claimant(acq, aid))
        locks, storage = LockHierarchy(), DurableStore()
        # Uncommitted PENDING decision -> 0 committed decisions on disk.
        dec, created = create_or_load_termination_decision(
            tmp_path,
            project_id=_PROJECT_ID,
            binding_gen=_BINDING_GEN,
            acquisition_id=acq,
            task_id=tid,
            attempt_id=aid,
            fencing_token=FencingToken(7),
            cause="cancel_requested",
            process_identity=pi,
            grace_seconds=5.0,
            now_utc=_utc_now(),
            locks=locks,
            storage=storage,
            blocking=True,
        )
        assert created is True and dec is not None
        sup = AttemptSupervisor(
            machine_root=tmp_path,
            instance_id=_INSTANCE,
            capabilities=_LIVE_CAPS,
            responsibilities=_FakeResponsibilities([rec]),
            sync_sink=_FakeSyncSink(),
            locks=locks,
            storage=storage,
        )
        assert sup.cold_start_census(_make_budget()).census_complete is True

        scans = 0
        probes = 0
        real_list = supervisor_mod.termination.list_termination_decisions
        real_probe = supervisor_mod.process_probe.probe_process_group

        def _spy_list(root: Path, proj_id: Any, att_id: AttemptId, *, storage: DurableStore) -> Any:
            nonlocal scans
            scans += 1
            return real_list(root, proj_id, att_id, storage=storage)

        def _spy_probe(identity: ProcessIdentity) -> Any:
            nonlocal probes
            probes += 1
            return real_probe(identity)

        monkeypatch.setattr(supervisor_mod.termination, "list_termination_decisions", _spy_list)
        monkeypatch.setattr(supervisor_mod.process_probe, "probe_process_group", _spy_probe)

        r1 = sup.step_local_safety_path(_make_budget(items=1, ops=1))
        assert r1.budget_exhausted is True and scans == 1 and probes == 0
        assert acq in sup._pending_probes

        r2 = sup.step_local_safety_path(_make_budget(items=1, ops=1))
        assert r2.probed_count == 1 and scans == 1 and probes == 1
        assert acq not in sup._pending_probes
    finally:
        _close_proc(proc)
