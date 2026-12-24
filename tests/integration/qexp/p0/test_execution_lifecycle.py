"""P0 fault-injection invariants for execution lifecycle, cleanup receipts, drain, and slow-lane isolation.

Covers ``07-execution.md`` §7 veto slices using real Linux subprocesses, ``/proc`` probes,
``LockHierarchy`` locks, POSIX signals, ``CapacityLedger``, ``ProjectStore``, and ``LocalCommitLane``:
1. ``P0-B-6`` (a) ``SIGKILL`` a real child Agent process that launched 4 real detached
   ``runner -> guardian -> trainer`` attempts -> verify all 4 remain alive with zero
   ``SIGUSR1``/``SIGTERM`` -> allow natural exit -> brand-new ``AttemptSupervisor`` +
   ``LocalCommitLane`` + ``ProjectStore`` converge all 4 attempts, release all GPUs,
   and complete cleanup in ``< 15.0s``.
2. ``P0-B-6`` (b) ``SIGKILL`` a real ``runner`` process directly -> verify ``guardian``
   receives ``PR_SET_PDEATHSIG(SIGUSR1)`` and kills the entire training process group
   (child + grandchild) with zero leaked non-zombie descendants.
3. ``P0-B-7`` Cleanup receipt C1-C5 full crash replay on real ``CapacityLedger`` +
   ``ProjectStore`` + ``LockHierarchy`` (including ``AD-02`` Ack-before-Retire,
   ``AD-03`` ``progress.json`` + ``.tmp`` sweeping, C5 ``LocalAbsenceAttestation``
   with 64-hex digest, orphan file and real kernel ``chmod 000`` ``BLOCKED_ORPHAN_EVIDENCE``,
   and ``CLI_DRAIN`` capability cage).
4. ``P0-C-1`` Slow ``LocalCommitLane`` (20s stall threshold + real worker thread held
   blocking Rank 40) safety fast path decoupling (``< 1.0s`` real ``SIGTERM -> SIGKILL``
   escalation + ``/proc`` probe with zero Rank 40 acquisition) and cross-epoch /
   cross-instance ``stale_completion`` rejection without corrupting new-epoch capacity.
5. Fresh ``python -I`` runner-leaf isolation probe across
   ``execution.{errors,runner_port,process_probe,evidence,env,launch_gate,guardian,runner}``
   (plus ``idle_guardian`` and PEP 562 lazy ``execution`` entrypoints).
"""

from __future__ import annotations

import os
import pwd
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator, Sequence
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.agent.local_lanes import (
    LocalCommitCompletion,
    LocalCommitKind,
    LocalCommitLane,
    LocalCommitOp,
)
from qqtools.plugins.qexp.agent.sync_adapter import AgentResponsibilitySink
from qqtools.plugins.qexp.execution.cleanup import (
    MAX_CLEANUP_FILES_PER_SLICE,
    EvidenceCleanupCoordinator,
    build_cleanup_receipt,
    delete_attempt_evidence_slice,
    verify_attempt_evidence_absent_and_attest,
)
from qqtools.plugins.qexp.execution.evidence import (
    PROGRESS_MAILBOX_FILENAME,
    ExitRecord,
    IntentPendingRecord,
    LaunchAbortedRecord,
    LaunchIntentRecord,
    RegistrationRecord,
    attempt_evidence_dir,
    read_exit,
    read_intent_pending,
    read_registration,
    termination_dir,
    write_exit,
    write_intent_pending,
    write_launch_aborted,
    write_launch_intent,
    write_registration,
)
from qqtools.plugins.qexp.execution.launcher import DetachedRunnerLauncher, LaunchTicket
from qqtools.plugins.qexp.execution.ports import (
    AckReleaseDueRequest,
    BlockedOrphanEvidence,
    CleanupPendingProgress,
    CleanupReadyForAck,
    CloseUnconsumedLaunchRequest,
    CommitTerminalRequest,
    CommitTerminationSignalRequest,
    CompletedTransitionEvent,
    ExecutionSyncResult,
    LocalCleanupAckEvidence,
    LocalCleanupIntent,
    ObserveAttemptRequest,
    ReconcileTxRequest,
    SyncOperationKey,
    SyncRunningRequest,
    SyncTicket,
    TransitionAppliedImmediate,
    TransitionRejectedImmediate,
    TransitionSubmitOutcome,
)
from qqtools.plugins.qexp.execution.process_probe import (
    ProbeVerdict,
    ProcessProbeResult,
    current_process_identity_parts,
    probe_process_group,
    probe_wrapper_process,
)
from qqtools.plugins.qexp.execution.proofs import compute_absence_attestation_digest, compute_termination_decision_id
from qqtools.plugins.qexp.execution.supervisor import AttemptSupervisor
from qqtools.plugins.qexp.execution.termination import (
    SharedCommitmentState,
    TerminationState,
    create_or_load_termination_decision,
    list_termination_decisions,
    mark_termination_shared_committed,
    read_termination_decision,
)
from qqtools.plugins.qexp.isolation import BindingKey
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AttemptId,
    AuthorityMode,
    AuthorityStatus,
    BootId,
    CapabilityDeniedError,
    ClockObservation,
    ClockProviderKind,
    Digest,
    EffectStatus,
    Epoch,
    ExpectedRevision,
    FencingToken,
    HostId,
    Incarnation,
    InstanceId,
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
    ProofVerdict,
    ReasonRef,
    RequestId,
    Revision,
    RuntimeId,
    TaskId,
    TaskPhase,
    TaskPlacement,
    TxId,
    VerifiedActor,
    WorkBudget,
    WorkBudgetPolicy,
    effective_capabilities,
)
from qqtools.plugins.qexp.machine import (
    BusyLockYield,
    CapacityLedger,
    CensusSnapshot,
    CleanupReceipt,
    IdentityReplacementStore,
    IssueCleanupReceipt,
    LocalResponsibilityRecord,
    LocalResponsibilityState,
    MachineConfigStore,
    MachinePaths,
    MarkClaimCommitted,
    MarkLaunchAuthorized,
    MarkLaunchPending,
    MarkLive,
    MarkLocalExited,
    MarkSharedSettled,
    MarkTerminating,
    ProvisionalReserveRequest,
    RecordUnlinked,
    ReservedProvisional,
    RetireResponsibility,
    SendGateCommitted,
    TransitionApplied,
    TransitionCasConflict,
    TransitionNotFound,
    WritersQuiescentProof,
)
from qqtools.plugins.qexp.project import (
    AuthorizeLaunchRequest,
    CleanupAckRequest,
    CleanupPrepareRequest,
    CommitClaimRequest,
    ProjectStore,
    RegisterMachineRequest,
    SubmissionItemInput,
    SubmissionRequest,
)
from qqtools.plugins.qexp.project import CommitTerminalRequest as ProjectCommitTerminalRequest
from qqtools.plugins.qexp.storage import (
    DurableStore,
    LockHierarchy,
    LockKey,
    atomic_replace_json,
    canonical_json_digest,
    os_env,
)
from qqtools.plugins.qexp.storage.locks import assert_lock_stack_empty

REPO_ROOT = Path(os.path.abspath(__file__)).parents[4]
SRC_ROOT = REPO_ROOT / "src"

_PROJECT_ID = ProjectId("proj-p0-b2")
_MACHINE = MachineName("gpu-p0-b2")
_BINDING_GEN = Incarnation("b2" * 16)
_REG_GEN = Incarnation("c3" * 16)
_INST_A = InstanceId("1" * 32)
_INST_B = InstanceId("2" * 32)
_EPOCH_1 = Epoch(1)
_EPOCH_2 = Epoch(2)
_SEED = "4" * 64
_LIVE_CAPS = effective_capabilities(PrincipalKind.LIVE_AGENT)
_DRAIN_CAPS = effective_capabilities(PrincipalKind.CLI_DRAIN)
_S = LocalResponsibilityState


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _utc_dt() -> datetime:
    return datetime.now(timezone.utc)


def _task_id(seed: int) -> TaskId:
    return TaskId.from_entropy(seed.to_bytes(8, "big"))


def _budget(*, items: int = 64, ops: int = 256, ms: int = 5_000) -> WorkBudget:
    return WorkBudget(
        WorkBudgetPolicy(
            items_limit=items,
            operations_limit=ops,
            soft_deadline_ms=ms,
            initial_batch_size=min(4, items),
        ),
        clock_ns=time.monotonic_ns,
    )


def _clock_obs(boot_id: BootId, now: datetime | None = None) -> ClockObservation:
    ts = _utc_dt() if now is None else now
    return ClockObservation(
        observation_id=f"clk-{secrets.token_hex(4)}",
        provider=ClockProviderKind.CHRONY,
        observed_at=ts,
        monotonic_observed_at=time.monotonic(),
        boot_id=boot_id,
        lower_error_seconds=-0.005,
        upper_error_seconds=0.005,
        max_drift_rate=0.0005,
        provider_margin_seconds=0.002,
    )


def _wait_until(predicate: Any, *, timeout_s: float = 10.0, interval_s: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval_s)
    return bool(predicate())


def _is_alive_non_zombie(pid: int) -> bool:
    obs = os_env.observe_process_identity(pid)
    return obs.state == "present" and obs.stat is not None and obs.stat.state_char != "Z"


def _kill_pgid_best_effort(pgid: int) -> None:
    try:
        os.killpg(pgid, signal.SIGKILL)
    except OSError:
        pass


def _close_popen(proc: subprocess.Popen[Any]) -> None:
    if proc.poll() is None:
        _kill_pgid_best_effort(proc.pid)
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        pass
    for stream in (proc.stdin, proc.stdout, proc.stderr):
        if stream is not None:
            stream.close()


def _absent_probe(_arg: Any) -> ProcessProbeResult:
    return ProcessProbeResult(ProbeVerdict.ABSENT, ReasonRef("execution", "process_absent"), "exited_absent")


def _make_machine_runtime(
    base_dir: Path,
    name: str = "rt",
    *,
    gpu_ids: tuple[int, ...] = (0, 1, 2, 3),
    cpu_capacity: int = 4,
) -> tuple[MachinePaths, RuntimeId, CapacityLedger]:
    paths = MachinePaths(base_dir / name, allow_volatile_for_test=True)
    replaced = IdentityReplacementStore(paths).replace_identity(
        machine_name=_MACHINE,
        agent_mode="daemon",
        loop_interval_s=2.0,
        seed=_SEED,
        transaction_id=OperationId(f"init-{secrets.token_hex(4)}"),
    )
    rid = replaced.new_runtime_id
    MachineConfigStore(paths)
    gpu_policy = {
        "schema_version": 2,
        "revision": 1,
        "usable_gpu_ids": list(gpu_ids),
        "draining_gpu_ids": [],
    }
    atomic_replace_json(paths.gpu_policy_file, gpu_policy, max_bytes=65_536, mode=0o644)
    ledger = CapacityLedger(paths, runtime_id=rid, runtime_generation=1)
    assert not isinstance(ledger.set_cpu_lane_capacity(cpu_capacity, blocking=True), BusyLockYield)
    census = ledger.run_cold_start_census(blocking=True)
    assert not isinstance(census, BusyLockYield) and census.census_complete
    return paths, rid, ledger


def _make_project_store(
    base_dir: Path,
    rid: RuntimeId,
    *,
    host_id: HostId,
    name: str = "shared",
) -> tuple[ProjectStore, Path, VerifiedActor, VerifiedActor]:
    shared_root = base_dir / name / ".qexp"
    durable = DurableStore()
    store = ProjectStore(shared_root, storage=durable, require_class_a_for_multiwriter=False)
    now = _utc_dt()
    cli = VerifiedActor.for_principal(PrincipalKind.CLI, machine_name=_MACHINE)
    agent = VerifiedActor.for_principal(
        PrincipalKind.LIVE_AGENT,
        machine_name=_MACHINE,
        runtime_id=rid,
        registration_generation=_REG_GEN,
        executor_epoch=_EPOCH_1,
    )
    store.initialize_project(actor=cli, project_id=_PROJECT_ID, updated_at=now)
    store.register_machine(
        RegisterMachineRequest(
            machine_name=_MACHINE,
            runtime_id=rid,
            shared_root=shared_root,
            host_id=host_id,
            registration_generation=_REG_GEN,
            now_utc=now,
        ),
        actor=cli,
    )
    return store, shared_root, cli, agent


def _submit_and_authorize_task(
    store: ProjectStore,
    cli: VerifiedActor,
    agent: VerifiedActor,
    *,
    boot_id: BootId,
    gpu_id: int | None,
    command: tuple[str, ...],
    work_dir: Path,
    idem_key: str,
) -> tuple[TaskId, AttemptId, FencingToken, AcquisitionId, LaunchId]:
    now = _utc_dt()
    is_cpu = gpu_id is None
    item = SubmissionItemInput(
        command=command,
        working_directory=str(work_dir),
        lane=Lane.CPU if is_cpu else Lane.GPU,
        requested_gpus=None if is_cpu else 1,
        requested_cpus=1 if is_cpu else None,
        name=idem_key,
        placement=TaskPlacement(mode=PlacementMode.MACHINES, machines=(_MACHINE,)),
    )
    prep = store.prepare_submission(
        SubmissionRequest(items=(item,), idempotency_key=idem_key),
        actor=cli,
        updated_at=now,
    )
    res = store.continue_submission(prep.operation_id, ExpectedRevision(prep.prepared_rev), actor=cli, updated_at=now)
    assert len(res.task_ids) == 1
    task_id = res.task_ids[0]
    acq_id = AcquisitionId(f"acq-{idem_key}")
    claim_tx = TxId(f"tx-claim-{idem_key}")
    claim = store.commit_claim(
        CommitClaimRequest(
            task_id=task_id,
            tx_id=claim_tx,
            machine_name=_MACHINE,
            acquisition_id=acq_id,
            assigned_gpus=() if gpu_id is None else (gpu_id,),
            assigned_cpus=1 if is_cpu else 0,
            authority_mode=AuthorityMode.BOUNDED_LEASE,
            clock_observation=_clock_obs(boot_id, now),
            lease_expires_at=now + timedelta(minutes=5),
            updated_at=now,
        ),
        actor=agent,
    )
    assert claim.status == "committed" and claim.active_claim is not None
    attempt_id = claim.active_claim.attempt_id
    token = claim.active_claim.fencing_token
    launch_id = LaunchId(secrets.token_hex(16))
    auth = store.authorize_launch(
        AuthorizeLaunchRequest(
            task_id=task_id,
            tx_id=TxId(f"tx-auth-{idem_key}"),
            attempt_id=attempt_id,
            fencing_token=token,
            machine_name=_MACHINE,
            acquisition_id=acq_id,
            launch_id=launch_id,
            launch_handoff_timeout_seconds=30.0,
            caller_clock=_clock_obs(boot_id, now),
            updated_at=now,
        ),
        actor=agent,
    )
    assert auth.status == "authorized"
    return task_id, attempt_id, token, acq_id, launch_id


def _advance_ledger_record(
    ledger: CapacityLedger,
    *,
    shared_root: Path,
    task_id: TaskId,
    attempt_id: AttemptId,
    token: FencingToken,
    acq_id: AcquisitionId,
    launch_id: LaunchId,
    gpu_ids: tuple[int, ...] | None,
    cpu_slots: int | None,
    target_state: LocalResponsibilityState,
    claimant: LaunchClaimant | None = None,
    process_identity: ProcessIdentity | None = None,
    operation_id: OperationId | None = None,
    proof_digest: Digest | None = None,
    shared_proof_ref: str = "tx-term-p0",
    binding_generation: Incarnation = _BINDING_GEN,
) -> LocalResponsibilityRecord:
    now = _utc_now()
    lane = "gpu" if gpu_ids is not None else "cpu"
    reserved = ledger.reserve_provisional(
        ProvisionalReserveRequest(
            project_id=_PROJECT_ID,
            shared_root=shared_root,
            machine_name=_MACHINE,
            binding_generation=binding_generation,
            task_id=task_id,
            group_name=None,
            lane=lane,
            gpu_ids=gpu_ids,
            cpu_slots=cpu_slots,
            admission_role="primary",
            admitted_as_borrow=False,
            gpu_limit_gpus=None,
            group_worker_set_epoch=None,
            worker_state_epoch=None,
            expected_registry_revision=Revision(0),
            acquisition_id=acq_id,
        ),
        capabilities=_LIVE_CAPS,
        blocking=True,
    )
    assert isinstance(reserved, ReservedProvisional)
    rec = reserved.record
    if target_state is _S.RESERVED_UNSENT:
        return rec

    claim_tx_id = TxId(f"tx-claim-{acq_id.value}")
    gated = ledger.commit_send_gate(
        acq_id,
        ExpectedRevision(Revision(rec.rev)),
        capabilities=_LIVE_CAPS,
        tx_id=claim_tx_id,
        epoch=_EPOCH_1,
        request_id=RequestId(f"req-gate-{acq_id.value}"),
        blocking=True,
    )
    assert isinstance(gated, SendGateCommitted)
    rec = gated.record

    def _apply(tx: Any) -> LocalResponsibilityRecord:
        nonlocal rec
        out = ledger.apply_transition(
            acq_id,
            ExpectedRevision(Revision(rec.rev)),
            tx,
            capabilities=_LIVE_CAPS,
            blocking=True,
        )
        assert isinstance(out, TransitionApplied), f"unexpected transition outcome for {tx}: {out}"
        rec = out.record
        return rec

    _apply(MarkClaimCommitted(attempt_id, attempt_id.attempt_number, token, claim_tx_id))
    if target_state is _S.AUTH_PENDING:
        return rec
    _apply(MarkLaunchAuthorized(launch_id, evidence_dir_created=True))
    if claimant is not None:
        _apply(MarkLaunchPending(claimant))
    if target_state is _S.LAUNCH_INTENT:
        return rec

    assert process_identity is not None
    _apply(MarkLive(process_identity, now))
    if target_state is _S.LIVE:
        return rec

    if target_state is _S.TERMINATING:
        did = compute_termination_decision_id(
            project_id=_PROJECT_ID,
            binding_gen=_BINDING_GEN,
            acquisition_id=acq_id,
            task_id=task_id,
            attempt_id=attempt_id,
            fencing_token=token,
            cause="cancel_requested",
        )
        return _apply(MarkTerminating(did, "cancel_requested"))

    _apply(
        MarkLocalExited(
            {"exit_digest": "e" * 64, "observed_exit_code": 0, "signal": None}, ReasonRef("execution", "exited")
        )
    )
    if target_state is _S.EXIT_AWAITING_SHARED:
        return rec

    digest = proof_digest or Digest("d" * 64)
    _apply(MarkSharedSettled("succeeded", "terminal_attempt", shared_proof_ref, digest))
    if target_state is _S.SHARED_SETTLED:
        return rec

    assert target_state is _S.CLEANUP_RECEIPT_ISSUED
    wq = WritersQuiescentProof(process_identity.host_id, process_identity.boot_id, True, True, True, now)
    rcpt = build_cleanup_receipt(
        rec,
        receipt_id=f"rcpt-{acq_id.value}",
        issued_at=now,
        issued_by_principal="live_agent",
        writers_quiescent_proof=wq,
        operation_id=operation_id,
    )
    return _apply(IssueCleanupReceipt(rcpt))


def _populate_evidence_with_progress(
    machine_root: Path,
    locks: LockHierarchy,
    storage: DurableStore,
    *,
    claimant: LaunchClaimant,
    process_identity: ProcessIdentity,
    with_exit: bool = True,
    with_aborted: bool = False,
    with_terminations: bool = True,
) -> Path:
    attempt_id = claimant.attempt_id
    task_id = attempt_id.task_id
    now = _utc_now()
    write_intent_pending(machine_root, IntentPendingRecord(task_id, attempt_id.attempt_number, claimant, now))
    if with_aborted:
        write_launch_aborted(
            machine_root,
            LaunchAbortedRecord(
                "COMPENSATED_CLOSED",
                claimant.project_id,
                task_id,
                attempt_id,
                claimant.acquisition_id,
                claimant.fencing_token,
                claimant.launch_id,
                claimant.runner_nonce,
                "p0_b7_fixture",
                None,
                None,
                now,
            ),
        )
    write_launch_intent(
        machine_root,
        LaunchIntentRecord(
            claimant,
            task_id,
            attempt_id.attempt_number,
            (),
            True,
            (sys.executable, "-c", "pass"),
            str(machine_root),
            {"cell_incarnation": "inc-1", "rev": 1, "tx_id": "tx-1", "commit_nonce": "1" * 32},
            now,
        ),
    )
    write_registration(
        machine_root,
        RegistrationRecord(
            claimant.project_id,
            task_id,
            attempt_id,
            attempt_id.attempt_number,
            claimant.acquisition_id,
            claimant.fencing_token,
            claimant.launch_id,
            claimant.runner_nonce,
            _MACHINE,
            process_identity,
            (),
            True,
            (sys.executable, "-c", "pass"),
            str(machine_root),
            now,
            now,
        ),
    )
    if with_exit:
        write_exit(
            machine_root,
            ExitRecord(
                claimant.project_id,
                task_id,
                attempt_id,
                attempt_id.attempt_number,
                claimant.acquisition_id,
                claimant.fencing_token,
                claimant.launch_id,
                claimant.runner_nonce,
                process_identity,
                0,
                None,
                now,
            ),
        )
    if with_terminations:
        for cause in ("cause_alpha", "cause_beta"):
            create_or_load_termination_decision(
                machine_root,
                project_id=claimant.project_id,
                binding_gen=claimant.binding_gen,
                acquisition_id=claimant.acquisition_id,
                task_id=task_id,
                attempt_id=attempt_id,
                fencing_token=claimant.fencing_token,
                cause=cause,
                process_identity=process_identity,
                now_utc=now,
                locks=locks,
                storage=storage,
                blocking=True,
            )
    ev_dir = attempt_evidence_dir(machine_root, claimant.project_id, attempt_id)
    (ev_dir / PROGRESS_MAILBOX_FILENAME).write_text('{"protocol_version":3,"local_seq":1}', encoding="utf-8")
    (ev_dir / f"{PROGRESS_MAILBOX_FILENAME}.partial.tmp").write_text("tmp", encoding="utf-8")
    (ev_dir / f".{PROGRESS_MAILBOX_FILENAME}.{'a' * 32}.tmp").write_text("adv", encoding="utf-8")
    return ev_dir


def _make_claimant_and_pi(
    acq_id: AcquisitionId,
    attempt_id: AttemptId,
    token: FencingToken,
    launch_id: LaunchId,
    *,
    pid: int = 999_991,
    ticks: int = 12_345,
) -> tuple[LaunchClaimant, ProcessIdentity]:
    host_id, boot_id, pid_ns, _wp, _wt = current_process_identity_parts()
    runtime_id = RuntimeId("a" * 64)
    clm = LaunchClaimant(
        runtime_id=runtime_id,
        project_id=_PROJECT_ID,
        binding_gen=_BINDING_GEN,
        acquisition_id=acq_id,
        attempt_id=attempt_id,
        fencing_token=token,
        launch_id=launch_id,
        runner_nonce=Nonce(secrets.token_hex(16)),
        host_id=host_id,
        boot_id=boot_id,
        pid_ns=pid_ns,
        wrapper_pid=pid,
        wrapper_start_ticks=ticks,
    )
    pi = ProcessIdentity(host_id, boot_id, pid_ns, pid, ticks, pid, ticks)
    return clm, pi


class _RecordingLockHierarchy(LockHierarchy):
    def __init__(self) -> None:
        super().__init__()
        self._mu = threading.Lock()
        self.acquisitions: list[tuple[str, int, bool, bool]] = []
        self.edges: list[tuple[tuple[str, int], tuple[str, int]]] = []

    def _record(self, key: LockKey, blocking: bool, create: bool) -> None:
        held = self.held_locks()
        with self._mu:
            self.acquisitions.append((key.domain, key.rank, blocking, create))
            if held:
                top_key, _ = held[-1]
                self.edges.append(((top_key.domain, top_key.rank), (key.domain, key.rank)))

    def exclusive(self, key: LockKey, *, blocking: bool = True, create: bool = False) -> Any:
        self._record(key, blocking, create)
        return super().exclusive(key, blocking=blocking, create=create)

    def shared(self, key: LockKey, *, blocking: bool = True, create: bool = False) -> Any:
        self._record(key, blocking, create)
        return super().shared(key, blocking=blocking, create=create)


class _DirectCapacityLedgerSink:
    """Real ``ResponsibilitySink`` wired straight to ``CapacityLedger`` (``CLI_DRAIN`` mode)."""

    def __init__(self, ledger: CapacityLedger, locks: LockHierarchy) -> None:
        self._ledger = ledger
        self._locks = locks
        self.submitted: list[Any] = []

    def read_census(self, *, max_records: int = 4096, blocking: bool = False) -> CensusSnapshot | BusyLockYield:
        return self._ledger.read_census(max_records=max_records, blocking=blocking)

    def iter_responsibilities(self) -> Iterator[LocalResponsibilityRecord]:
        out = self._ledger.list_responsibilities(blocking=False)
        if isinstance(out, BusyLockYield):
            return iter(())
        return iter(out)

    def read_responsibility(self, acquisition_id: AcquisitionId) -> LocalResponsibilityRecord | None:
        return self._ledger.get_responsibility(acquisition_id)

    def submit_transition(
        self,
        acquisition_id: AcquisitionId,
        expected_rev: ExpectedRevision,
        transition: Any,
        *,
        capabilities: PrincipalCapabilities,
        op_id: OperationId,
        request_id: RequestId | None = None,
    ) -> TransitionSubmitOutcome:
        del request_id
        assert self._locks.held_locks() == (), f"locks held during submit_transition: {self._locks.held_locks()}"
        self.submitted.append(transition)
        out = self._ledger.apply_transition(
            acquisition_id, expected_rev, transition, capabilities=capabilities, blocking=False
        )
        if isinstance(out, (TransitionApplied, RecordUnlinked, TransitionNotFound, TransitionCasConflict)):
            return TransitionAppliedImmediate(op_id, out)
        return TransitionRejectedImmediate(op_id, acquisition_id, ReasonRef("machine", "busy_or_rejected"))

    def poll_completed_transitions(self) -> Sequence[CompletedTransitionEvent]:
        return ()


class _RealProjectSyncSink:
    """Minimal real ``ExecutionSyncSink`` delegating directly to ``ProjectStore``."""

    def __init__(self, store: ProjectStore, agent: VerifiedActor) -> None:
        self._store = store
        self._agent = agent
        self._results: list[ExecutionSyncResult] = []
        self._inflight: set[SyncOperationKey] = set()
        self._seq = 0

    def _next_ticket(self, key: SyncOperationKey) -> SyncTicket:
        self._seq += 1
        req_id = RequestId(f"real-sync-{self._seq}")
        return SyncTicket(key, req_id, _utc_now())

    def submit_observe_attempt(self, req: ObserveAttemptRequest) -> SyncTicket:
        key = SyncOperationKey("observe_attempt", req.acquisition_id, req.attempt_id)
        ticket = self._next_ticket(key)
        task = self._store.reader.read_task(req.task_id)
        assert task is not None
        phase_str = task.phase.value if isinstance(task.phase, TaskPhase) else str(task.phase)
        settled = phase_str in (TaskPhase.SUCCEEDED.value, TaskPhase.FAILED.value, TaskPhase.CANCELLED.value)
        rev_val = None if task.rev is None else task.rev.value
        payload: dict[str, Any] = {
            "scope_kind": "attempt",
            "verdict": ProofVerdict.VERIFIED.value,
            "attempt_status": phase_str,
            "shared_settled": settled,
            "launch_consumed": bool(task.current_attempt and task.current_attempt.launch_consumed),
        }
        if settled:
            digest = canonical_json_digest({"task_id": task.task_id.value, "phase": phase_str, "rev": rev_val})
            payload.update(
                {
                    "shared_outcome": phase_str,
                    "shared_proof_kind": "terminal_attempt",
                    "shared_proof_ref": f"task-rev-{rev_val}",
                    "shared_proof_digest": digest,
                }
            )
        self._results.append(
            ExecutionSyncResult(ticket.request_id, AuthorityStatus.CURRENT, EffectStatus.COMMITTED, payload=payload)
        )
        return ticket

    def submit_commit_terminal(self, req: CommitTerminalRequest) -> SyncTicket:
        key = SyncOperationKey(
            "historical_terminal" if req.is_historical else "commit_terminal", req.acquisition_id, req.attempt_id
        )
        ticket = self._next_ticket(key)
        phase: Any = "succeeded" if req.exit_code == 0 else "failed"
        out = self._store.commit_terminal(
            ProjectCommitTerminalRequest(
                task_id=req.task_id,
                attempt_id=req.attempt_id,
                fencing_token=req.fencing_token,
                terminal_phase=phase,
                completed_at=_utc_dt(),
                exit_code=req.exit_code,
            ),
            actor=self._agent,
        )
        assert out.status == "committed", f"commit_terminal failed: {out}"
        digest = canonical_json_digest(
            {
                "task_id": req.task_id.value,
                "tx_id": out.winner_tx_id.value if out.winner_tx_id else None,
                "phase": phase,
            }
        )
        self._results.append(
            ExecutionSyncResult(
                ticket.request_id,
                AuthorityStatus.CURRENT,
                EffectStatus.COMMITTED,
                payload={
                    "shared_settled": True,
                    "shared_outcome": phase,
                    "shared_proof_kind": "terminal_attempt",
                    "shared_proof_ref": out.winner_tx_id.value if out.winner_tx_id else f"term-{req.attempt_id.value}",
                    "shared_proof_digest": digest,
                },
            )
        )
        return ticket

    def submit_sync_running(self, req: SyncRunningRequest) -> SyncTicket:
        raise AssertionError(f"unexpected submit_sync_running: {req}")

    def submit_close_unconsumed_launch(self, req: CloseUnconsumedLaunchRequest) -> SyncTicket:
        raise AssertionError(f"unexpected submit_close_unconsumed_launch: {req}")

    def submit_commit_termination_signal(self, req: CommitTerminationSignalRequest) -> SyncTicket:
        raise AssertionError(f"unexpected submit_commit_termination_signal: {req}")

    def submit_ack_release_due(self, req: AckReleaseDueRequest) -> SyncTicket:
        raise AssertionError(f"unexpected submit_ack_release_due: {req}")

    def submit_reconcile_tx(self, req: ReconcileTxRequest) -> SyncTicket:
        raise AssertionError(f"unexpected submit_reconcile_tx: {req}")

    def poll_results(self, *, max_items: int = 64) -> Sequence[ExecutionSyncResult]:
        out = tuple(self._results[:max_items])
        del self._results[:max_items]
        return out

    def inflight_keys(self) -> frozenset[SyncOperationKey]:
        return frozenset(self._inflight)


class _ForbiddenWriteSyncSink:
    """``CLI_DRAIN`` sync sink allowing read-only ``OBSERVE`` and failing hard on any mutation RPC."""

    def __init__(self) -> None:
        self.observe_calls: list[ObserveAttemptRequest] = []

    def submit_sync_running(self, req: SyncRunningRequest) -> SyncTicket:
        raise AssertionError(f"CLI_DRAIN attempted sync_running: {req}")

    def submit_close_unconsumed_launch(self, req: CloseUnconsumedLaunchRequest) -> SyncTicket:
        raise AssertionError(f"CLI_DRAIN attempted close_unconsumed_launch: {req}")

    def submit_commit_termination_signal(self, req: CommitTerminationSignalRequest) -> SyncTicket:
        raise AssertionError(f"CLI_DRAIN attempted commit_termination_signal: {req}")

    def submit_commit_terminal(self, req: CommitTerminalRequest) -> SyncTicket:
        raise AssertionError(f"CLI_DRAIN attempted commit_terminal: {req}")

    def submit_observe_attempt(self, req: ObserveAttemptRequest) -> SyncTicket:
        self.observe_calls.append(req)
        key = SyncOperationKey("observe_attempt", req.acquisition_id, req.attempt_id)
        return SyncTicket(key, RequestId(f"obs-ro-{len(self.observe_calls)}"), _utc_now())

    def submit_ack_release_due(self, req: AckReleaseDueRequest) -> SyncTicket:
        raise AssertionError(f"CLI_DRAIN attempted ack_release_due: {req}")

    def submit_reconcile_tx(self, req: ReconcileTxRequest) -> SyncTicket:
        raise AssertionError(f"CLI_DRAIN attempted reconcile_tx: {req}")

    def poll_results(self, *, max_items: int = 64) -> Sequence[ExecutionSyncResult]:
        return ()

    def inflight_keys(self) -> frozenset[SyncOperationKey]:
        return frozenset()


def _spawn_sigterm_ignoring_group() -> tuple[subprocess.Popen[str], ProcessIdentity]:
    script = (
        "import os, signal, sys, time\n"
        f"sys.path.insert(0, {str(SRC_ROOT)!r})\n"
        "from qqtools.plugins.qexp.execution.process_probe import current_process_identity_parts\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "host_id, boot_id, pid_ns, pid, ticks = current_process_identity_parts()\n"
        "print(f'{host_id.value} {boot_id.value} {pid_ns} {pid} {os.getpgrp()} {ticks}', flush=True)\n"
        "while True:\n"
        "    time.sleep(0.2)\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-I", "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    assert proc.stdout is not None
    line = proc.stdout.readline().strip()
    assert line, f"child exited early: rc={proc.poll()} stderr={proc.stderr.read() if proc.stderr else ''}"
    host_s, boot_s, ns_s, pid_s, pgid_s, ticks_s = line.split()
    ident = ProcessIdentity(
        HostId(host_s), BootId(boot_s), int(ns_s), int(pid_s), int(ticks_s), int(pgid_s), int(ticks_s)
    )
    return proc, ident


def _pump_lane_into_sink(lane: LocalCommitLane, sink: AgentResponsibilitySink) -> int:
    count = 0
    for comp in lane.drain_completions():
        if sink.ingest_completion(comp):
            count += 1
    return count


# ---------------------------------------------------------------------------
# 1. P0-B-6 (a): SIGKILL real Agent preserves 4 real trainers + <15s converge
# ---------------------------------------------------------------------------


def test_p0_b6a_sigkill_agent_preserves_4_real_trainers_and_restarts_converge_under_15s(
    tmp_path: Path,
) -> None:
    host_id, boot_id, _pid_ns, _wp, _wt = current_process_identity_parts()
    paths, rid, ledger = _make_machine_runtime(tmp_path, gpu_ids=(0, 1, 2, 3), cpu_capacity=4)
    store, shared_root, cli, agent_actor = _make_project_store(tmp_path, rid, host_id=host_id)

    release_flag = tmp_path / "release_all.flag"
    sig_dir = tmp_path / "unexpected_signals"
    sig_dir.mkdir()
    ready_dir = tmp_path / "trainer_ready"
    ready_dir.mkdir()
    work_dir = tmp_path / "work"
    work_dir.mkdir()

    trainer_code = (
        "import os, pathlib, signal, sys, time\n"
        "sig_dir = pathlib.Path(sys.argv[1])\n"
        "idx = sys.argv[2]\n"
        "ready = pathlib.Path(sys.argv[3])\n"
        "release = pathlib.Path(sys.argv[4])\n"
        "def _mark(signum, _frame):\n"
        "    (sig_dir / f't{idx}_sig{signum}').write_text(str(signum), encoding='ascii')\n"
        "signal.signal(signal.SIGUSR1, _mark)\n"
        "signal.signal(signal.SIGTERM, _mark)\n"
        "ready.write_text(f'{os.getpid()} {os.getpgrp()}', encoding='ascii')\n"
        "deadline = time.monotonic() + 30.0\n"
        "while not release.exists() and time.monotonic() < deadline:\n"
        "    time.sleep(0.02)\n"
        "if not release.exists():\n"
        "    raise SystemExit(99)\n"
    )

    trainer_script_path = tmp_path / "trainer_boot.py"
    trainer_script_path.write_text(trainer_code, encoding="utf-8")

    specs: list[tuple[int, TaskId, AttemptId, FencingToken, AcquisitionId, LaunchId, tuple[str, ...]]] = []
    for idx in range(4):
        cmd = (
            sys.executable,
            "-I",
            str(trainer_script_path),
            str(sig_dir),
            str(idx),
            str(ready_dir / f"t{idx}.ready"),
            str(release_flag),
        )
        tid, aid, tok, acq, lid = _submit_and_authorize_task(
            store, cli, agent_actor, boot_id=boot_id, gpu_id=idx, command=cmd, work_dir=work_dir, idem_key=f"b6a-{idx}"
        )
        _advance_ledger_record(
            ledger,
            shared_root=shared_root,
            task_id=tid,
            attempt_id=aid,
            token=tok,
            acq_id=acq,
            launch_id=lid,
            gpu_ids=(idx,),
            cpu_slots=None,
            target_state=_S.LAUNCH_INTENT,
            binding_generation=_REG_GEN,
        )
        specs.append((idx, tid, aid, tok, acq, lid, cmd))

    guardian_script_path = tmp_path / "guardian_boot.py"
    guardian_script_path.write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(SRC_ROOT)!r})\n"
        "from qqtools.plugins.qexp.execution.guardian import run_guardian\n"
        "raise SystemExit(run_guardian(sys.argv[2:], expected_runner_pid=int(sys.argv[1])))\n",
        encoding="utf-8",
    )

    # Real runner bootstrap executing run_attempt + real ProjectStore.consume_launch + real guardian.
    runner_script = (
        "import sys, traceback\n"
        "from pathlib import Path\n"
        "err_log = Path(sys.argv[1]) / f'runner_err_{sys.argv[9]}.log'\n"
        "try:\n"
        f"    sys.path.insert(0, {str(SRC_ROOT)!r})\n"
        "    from qqtools.plugins.qexp.execution.runner import run_attempt\n"
        "    from qqtools.plugins.qexp.execution.runner_port import (\n"
        "        ConsumeLaunchResult, LaunchExecutionPayload, RunnerClaimantSeed,\n"
        "    )\n"
        "    from qqtools.plugins.qexp.kernel import (\n"
        "        AcquisitionId, AttemptId, ConsumeLaunchStatus, FencingToken, Incarnation,\n"
        "        LaunchId, MachineName, PrincipalKind, ProjectId, RuntimeId, TaskId, VerifiedActor,\n"
        "    )\n"
        "    from qqtools.plugins.qexp.project import ProjectStore\n"
        "    from qqtools.plugins.qexp.storage import DurableStore\n"
        "    from qqtools.plugins.qexp.storage.locks import assert_lock_stack_empty\n"
        "    m_root, s_root = Path(sys.argv[1]), Path(sys.argv[2])\n"
        "    rid = RuntimeId(sys.argv[3])\n"
        "    proj = ProjectId(sys.argv[4])\n"
        "    bgen = Incarnation(sys.argv[5])\n"
        "    rgen = Incarnation(sys.argv[6])\n"
        "    mach = MachineName(sys.argv[7])\n"
        "    tid = TaskId(sys.argv[8])\n"
        "    aid = AttemptId.parse(sys.argv[9])\n"
        "    tok = FencingToken(int(sys.argv[10]))\n"
        "    acq = AcquisitionId(sys.argv[11])\n"
        "    lid = LaunchId(sys.argv[12])\n"
        "    gpu_id = int(sys.argv[13])\n"
        "    w_dir = sys.argv[14]\n"
        "    cmd = tuple(sys.argv[15:])\n"
        "    seed = RunnerClaimantSeed(rid, proj, bgen, acq, tid, aid, aid.attempt_number, tok, lid)\n"
        "    actor = VerifiedActor.for_principal(PrincipalKind.RUNNER, machine_name=mach, runtime_id=rid)\n"
        "    class RealPort:\n"
        "        def consume_launch(self, claimant):\n"
        "            assert_lock_stack_empty()\n"
        "            st = ProjectStore(s_root, storage=DurableStore(), require_class_a_for_multiwriter=False)\n"
        "            out = st.consume_launch(claimant, actor=actor)\n"
        "            if out.status is ConsumeLaunchStatus.FIRST_GRANTED:\n"
        "                payload = LaunchExecutionPayload(\n"
        "                    proj, tid, aid, aid.attempt_number, acq, tok, lid, mach, None,\n"
        "                    cmd, w_dir, (gpu_id,), False, None, s_root / 'logs' / f'{aid.value}.log',\n"
        "                )\n"
        "                return ConsumeLaunchResult(out.status, claimant=claimant, payload=payload, winner_proof=dict(out.winner_proof or {}))\n"
        "            return ConsumeLaunchResult(out.status, claimant=out.winner_claimant, revocation_proof=out.revocation_proof, reason=out.reason)\n"
        "        def load_task_env(self, task_id, op_id):\n"
        "            return None\n"
        "        def prepare_progress_env(self, payload, *, wrapper_start_ticks):\n"
        "            return None\n"
        "    def builder(command, expected_runner_pid, fail_closed_reason):\n"
        "        assert fail_closed_reason is None\n"
        f"        return (sys.executable, '-I', {str(guardian_script_path)!r}, str(expected_runner_pid), *command)\n"
        "    outcome = run_attempt(machine_root=m_root, seed=seed, gate_port=RealPort(), guardian_command_builder=builder)\n"
        "    if outcome.status != 'completed':\n"
        "        err_log.write_text(repr(outcome), encoding='utf-8')\n"
        "except BaseException:\n"
        "    err_log.parent.mkdir(parents=True, exist_ok=True)\n"
        "    err_log.write_text(traceback.format_exc(), encoding='utf-8')\n"
        "    raise\n"
    )
    runner_script_path = tmp_path / "runner_boot.py"
    runner_script_path.write_text(runner_script, encoding="utf-8")

    # Real child Agent Python process using DetachedRunnerLauncher to launch all 4 attempts.
    agent_script = (
        "import sys, time\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(SRC_ROOT)!r})\n"
        "from qqtools.plugins.qexp.execution.launcher import DetachedRunnerLauncher, LaunchTicket\n"
        "from qqtools.plugins.qexp.kernel import (\n"
        "    AcquisitionId, AttemptId, FencingToken, LaunchId, PrincipalKind, ProjectId, TaskId, effective_capabilities,\n"
        ")\n"
        "launcher = DetachedRunnerLauncher(start_reaper=True)\n"
        "caps = effective_capabilities(PrincipalKind.LIVE_AGENT)\n"
        "m_root, s_root, r_script = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]\n"
        "meta = sys.argv[4:9]\n"
        "rows = Path(sys.argv[9]).read_text(encoding='utf-8').splitlines()\n"
        "for row in rows:\n"
        "    parts = row.split('\\t')\n"
        "    tid_s, aid_s, tok_s, acq_s, lid_s, gpu_s, w_dir = parts[:7]\n"
        "    cmd = tuple(parts[7:])\n"
        "    ticket = LaunchTicket(\n"
        "        ProjectId(meta[1]), TaskId(tid_s), AttemptId.parse(aid_s),\n"
        "        AcquisitionId(acq_s), FencingToken(int(tok_s)), LaunchId(lid_s),\n"
        "        (sys.executable, '-I', r_script, str(m_root), str(s_root), *meta, tid_s, aid_s, tok_s, acq_s, lid_s, gpu_s, w_dir, *cmd),\n"
        "        Path(w_dir),\n"
        "    )\n"
        "    launcher.initiate(ticket, capabilities=caps)\n"
        "print('AGENT_LAUNCHED_4', flush=True)\n"
        "while True:\n"
        "    time.sleep(0.5)\n"
    )
    rows_file = tmp_path / "launch_rows.tsv"
    rows_file.write_text(
        "\n".join(
            "\t".join((tid.value, aid.value, str(tok.value), acq.value, lid.value, str(idx), str(work_dir), *cmd))
            for idx, tid, aid, tok, acq, lid, cmd in specs
        ),
        encoding="utf-8",
    )

    agent_proc = subprocess.Popen(
        [
            sys.executable,
            "-I",
            "-c",
            agent_script,
            str(paths.root),
            str(shared_root),
            str(runner_script_path),
            rid.value,
            _PROJECT_ID.value,
            _REG_GEN.value,
            _REG_GEN.value,
            _MACHINE.value,
            str(rows_file),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    regs: list[RegistrationRecord] = []
    lane: LocalCommitLane | None = None
    try:
        assert agent_proc.stdout is not None
        banner = agent_proc.stdout.readline().strip()
        assert banner == "AGENT_LAUNCHED_4", f"agent failed: {agent_proc.stderr.read() if agent_proc.stderr else ''}"

        # Wait until all 4 detached runners persist intent_pending + registration and trainers are ready.
        for idx, _tid, aid, _tok, acq, _lid, _cmd in specs:
            err_path = paths.root / f"runner_err_{aid.value}.log"
            assert _wait_until(
                lambda a=aid, i=idx: (
                    read_intent_pending(paths.root, _PROJECT_ID, a) is not None
                    and read_registration(paths.root, _PROJECT_ID, a) is not None
                    and (ready_dir / f"t{i}.ready").is_file()
                ),
                timeout_s=5.0,
            ), (
                f"attempt {idx} ({aid.value}) failed to register and start; "
                f"err_log={err_path.read_text(encoding='utf-8') if err_path.exists() else '<none>'}"
            )
            pending = read_intent_pending(paths.root, _PROJECT_ID, aid)
            reg = read_registration(paths.root, _PROJECT_ID, aid)
            assert pending is not None and reg is not None
            regs.append(reg)

            # Advance real CapacityLedger to LIVE matching the running detached processes.
            rec = ledger.get_responsibility(acq)
            assert rec is not None
            out1 = ledger.apply_transition(
                acq,
                ExpectedRevision(Revision(rec.rev)),
                MarkLaunchPending(pending.claimant),
                capabilities=_LIVE_CAPS,
                blocking=True,
            )
            assert isinstance(out1, TransitionApplied)
            out2 = ledger.apply_transition(
                acq,
                ExpectedRevision(Revision(out1.record.rev)),
                MarkLive(reg.process_identity, reg.process_created_at),
                capabilities=_LIVE_CAPS,
                blocking=True,
            )
            assert isinstance(out2, TransitionApplied)

        pre_census = ledger.read_census(blocking=True)
        assert isinstance(pre_census, CensusSnapshot)
        assert pre_census.occupancy.held_gpu_ids == frozenset({0, 1, 2, 3})

        # SIGKILL the child Agent process -> all 4 runners and trainers MUST survive untouched!
        os.kill(agent_proc.pid, signal.SIGKILL)
        agent_proc.wait(timeout=5.0)
        time.sleep(0.4)

        for idx, reg in enumerate(regs):
            pi = reg.process_identity
            assert pi.wrapper_pid is not None and pi.wrapper_start_ticks is not None
            assert (
                probe_wrapper_process(
                    host_id=pi.host_id,
                    boot_id=pi.boot_id,
                    pid_ns=pi.pid_ns,
                    pid=pi.wrapper_pid,
                    start_ticks=pi.wrapper_start_ticks,
                ).verdict
                is ProbeVerdict.ALIVE
            ), f"runner {idx} died when Agent was SIGKILLed"
            assert probe_process_group(pi).verdict is ProbeVerdict.ALIVE, f"trainer pgid {idx} died when Agent died"
        assert list(sig_dir.iterdir()) == [], f"unexpected signals received: {list(sig_dir.iterdir())}"

        # Release all 4 trainers to exit 0 cleanly and let detached runners write exit.json.
        release_flag.write_text("go", encoding="utf-8")
        for idx, _tid, aid, _tok, _acq, _lid, _cmd in specs:
            assert _wait_until(
                lambda a=aid: (ex := read_exit(paths.root, _PROJECT_ID, a)) is not None and ex.observed_exit_code == 0,
                timeout_s=15.0,
            ), f"attempt {idx} did not write clean exit.json"
        assert list(sig_dir.iterdir()) == []

        # Restart: brand-new LocalCommitLane + AgentResponsibilitySink + AttemptSupervisor (<15s SLA).
        t_start = time.monotonic()
        lane = LocalCommitLane(ledger, slow_threshold_s=1.0)
        resp_sink = AgentResponsibilitySink(
            ledger,
            lane,
            owner_instance_id=_INST_B,
            executor_epoch=_EPOCH_2,
            registry_revision=Revision(1),
        )
        sync_sink = _RealProjectSyncSink(store, agent_actor)
        supervisor = AttemptSupervisor(
            machine_root=paths.root,
            instance_id=_INST_B,
            capabilities=_LIVE_CAPS,
            responsibilities=resp_sink,
            sync_sink=sync_sink,
        )

        census_status = supervisor.cold_start_census(_budget())
        assert census_status.census_complete is True
        deadline = t_start + 15.0
        while time.monotonic() < deadline:
            _pump_lane_into_sink(lane, resp_sink)
            supervisor.step_sync_and_reconcile(_budget())
            _pump_lane_into_sink(lane, resp_sink)
            if supervisor.quiescence_summary().quiescent:
                break
            time.sleep(0.01)
        elapsed = time.monotonic() - t_start

        assert elapsed < 15.0, f"4-attempt cross-restart convergence exceeded 15s SLA: {elapsed:.2f}s"
        assert supervisor.quiescence_summary().quiescent is True

        post_census = ledger.read_census(blocking=True)
        assert isinstance(post_census, CensusSnapshot)
        assert post_census.occupancy.held_gpu_ids == frozenset()
        assert post_census.summary.total_records == 0
        for _idx, tid, aid, _tok, _acq, _lid, _cmd in specs:
            task = store.reader.read_task(tid)
            assert task is not None and task.phase == TaskPhase.SUCCEEDED.value
            assert not attempt_evidence_dir(paths.root, _PROJECT_ID, aid).exists()
    finally:
        release_flag.write_text("go", encoding="utf-8")
        if lane is not None:
            lane.stop(join_timeout_s=2.0)
        _close_popen(agent_proc)
        for reg in regs:
            _kill_pgid_best_effort(reg.process_identity.process_group_id)
            if reg.process_identity.wrapper_pid is not None:
                try:
                    os.kill(reg.process_identity.wrapper_pid, signal.SIGKILL)
                except OSError:
                    pass
    assert_lock_stack_empty()


# ---------------------------------------------------------------------------
# 2. P0-B-6 (b): SIGKILL runner triggers PR_SET_PDEATHSIG(SIGUSR1) on guardian
# ---------------------------------------------------------------------------


def test_p0_b6b_sigkill_runner_triggers_pdeathsig_and_kills_entire_process_group(tmp_path: Path) -> None:
    ready_file = tmp_path / "tree_ready.txt"
    grandchild_code = "import time; time.sleep(60)"
    child_code = (
        "import os, pathlib, subprocess, sys, time\n"
        "gc = subprocess.Popen([sys.executable, '-I', '-c', sys.argv[2]])\n"
        "pathlib.Path(sys.argv[1]).write_text(f'{os.getpid()} {gc.pid} {os.getpgrp()}', encoding='ascii')\n"
        "time.sleep(60)\n"
    )
    guardian_script_path = tmp_path / "guardian_b6b.py"
    guardian_script_path.write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(SRC_ROOT)!r})\n"
        "from qqtools.plugins.qexp.execution.guardian import run_guardian\n"
        "raise SystemExit(run_guardian(sys.argv[2:], expected_runner_pid=int(sys.argv[1])))\n",
        encoding="utf-8",
    )
    tid = _task_id(602)
    aid = AttemptId(tid, 1)
    runner_script = (
        "import sys\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(SRC_ROOT)!r})\n"
        "from qqtools.plugins.qexp.execution.runner import run_attempt\n"
        "from qqtools.plugins.qexp.execution.runner_port import (\n"
        "    ConsumeLaunchResult, LaunchExecutionPayload, RunnerClaimantSeed,\n"
        ")\n"
        "from qqtools.plugins.qexp.kernel import (\n"
        "    AcquisitionId, AttemptId, ConsumeLaunchStatus, FencingToken, Incarnation,\n"
        "    LaunchId, MachineName, Nonce, ProjectId, RuntimeId, TaskId,\n"
        ")\n"
        "from qqtools.plugins.qexp.storage.locks import assert_lock_stack_empty\n"
        "m_root, ready, child_c, grand_c = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]\n"
        f"tid = TaskId({tid.value!r})\n"
        f"aid = AttemptId.parse({aid.value!r})\n"
        f"seed = RunnerClaimantSeed(RuntimeId({'a' * 64!r}), ProjectId({_PROJECT_ID.value!r}), "
        f"Incarnation({_BINDING_GEN.value!r}), AcquisitionId('acq-b6b'), tid, aid, 1, FencingToken(7), LaunchId({'b' * 32!r}))\n"
        "payload = LaunchExecutionPayload(\n"
        f"    seed.project_id, tid, aid, 1, seed.acquisition_id, seed.fencing_token, seed.launch_id, MachineName({_MACHINE.value!r}), None,\n"
        "    (sys.executable, '-I', '-c', child_c, ready, grand_c), str(m_root), (), True, None, m_root / 'logs' / 'b6b.log',\n"
        ")\n"
        "class Gate:\n"
        "    def consume_launch(self, claimant):\n"
        "        assert_lock_stack_empty()\n"
        "        return ConsumeLaunchResult(ConsumeLaunchStatus.FIRST_GRANTED, claimant=claimant, payload=payload,\n"
        "            winner_proof={'cell_incarnation': 'c1', 'rev': 1, 'tx_id': 't1', 'commit_nonce': '1' * 32})\n"
        "    def load_task_env(self, task_id, op_id):\n"
        "        return None\n"
        "    def prepare_progress_env(self, payload, *, wrapper_start_ticks):\n"
        "        return None\n"
        "def builder(command, expected_runner_pid, fail_closed_reason):\n"
        "    assert fail_closed_reason is None\n"
        f"    return (sys.executable, '-I', {str(guardian_script_path)!r}, str(expected_runner_pid), *command)\n"
        "run_attempt(machine_root=m_root, seed=seed, gate_port=Gate(), runner_nonce=Nonce('c' * 32), guardian_command_builder=builder)\n"
    )
    runner_proc = subprocess.Popen(
        [sys.executable, "-I", "-c", runner_script, str(tmp_path), str(ready_file), child_code, grandchild_code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    pgid: int | None = None
    try:
        assert _wait_until(ready_file.is_file, timeout_s=10.0)
        child_s, grand_s, pgid_s = ready_file.read_text(encoding="ascii").split()
        child_pid, grand_pid, pgid = int(child_s), int(grand_s), int(pgid_s)
        assert _wait_until(lambda: read_registration(tmp_path, _PROJECT_ID, aid) is not None, timeout_s=5.0)
        reg = read_registration(tmp_path, _PROJECT_ID, aid)
        assert reg is not None and reg.process_identity.process_group_id == pgid
        assert probe_process_group(reg.process_identity).verdict is ProbeVerdict.ALIVE
        assert _is_alive_non_zombie(child_pid) and _is_alive_non_zombie(grand_pid)

        # SIGKILL runner directly -> guardian receives PR_SET_PDEATHSIG(SIGUSR1) and kills entire PGID.
        os.kill(runner_proc.pid, signal.SIGKILL)
        runner_proc.wait(timeout=5.0)

        assert _wait_until(
            lambda: (
                probe_process_group(reg.process_identity).verdict is ProbeVerdict.ABSENT
                and not _is_alive_non_zombie(child_pid)
                and not _is_alive_non_zombie(grand_pid)
            ),
            timeout_s=3.0,
        ), (
            f"guardian PGID {pgid} leaked after runner SIGKILL: "
            f"probe={probe_process_group(reg.process_identity)}, "
            f"child={_is_alive_non_zombie(child_pid)}, grand={_is_alive_non_zombie(grand_pid)}"
        )
    finally:
        if pgid is not None:
            _kill_pgid_best_effort(pgid)
        _close_popen(runner_proc)


# ---------------------------------------------------------------------------
# 3. P0-B-7 (C1 & C2): Routine cleanup replay + progress.json/.tmp sweep
# ---------------------------------------------------------------------------


def test_p0_b7_c1_c2_cleanup_crash_replay_and_progress_v3_sweep(tmp_path: Path) -> None:
    assert MAX_CLEANUP_FILES_PER_SLICE == 8
    paths, rid, ledger = _make_machine_runtime(tmp_path, gpu_ids=(0,), cpu_capacity=2)
    store, shared_root, cli, agent_actor = _make_project_store(
        tmp_path, rid, host_id=current_process_identity_parts()[0]
    )
    storage = DurableStore()
    locks = _RecordingLockHierarchy()
    tid = _task_id(701)
    aid = AttemptId(tid, 1)
    acq = AcquisitionId("acq-b7-c1c2")
    tok = FencingToken(3)
    lid = LaunchId("d" * 32)
    clm, pi = _make_claimant_and_pi(acq, aid, tok, lid)
    clm = replace(clm, runtime_id=rid)
    rec = _advance_ledger_record(
        ledger,
        shared_root=shared_root,
        task_id=tid,
        attempt_id=aid,
        token=tok,
        acq_id=acq,
        launch_id=lid,
        gpu_ids=(0,),
        cpu_slots=None,
        target_state=_S.SHARED_SETTLED,
        claimant=clm,
        process_identity=pi,
    )
    ev_dir = _populate_evidence_with_progress(
        paths.root, locks, storage, claimant=clm, process_identity=pi, with_aborted=True
    )
    t_dir = termination_dir(paths.root, _PROJECT_ID, aid)
    assert len(list(t_dir.iterdir())) == 2
    assert sum(1 for p in ev_dir.rglob("*") if p.is_file()) == 10  # 2 term + 3 progress + 5 immutable

    # C1 crash: real LocalCommitLane blocked before IssueCleanupReceipt commits -> ZERO evidence deleted!
    lane = LocalCommitLane(ledger, slow_threshold_s=1.0)
    gate_entered = threading.Event()
    gate_release = threading.Event()
    try:
        assert lane.submit(
            AcquisitionId("acq-blocker-c1"),
            None,
            op_id=OperationId("op-block-c1"),
            owner_instance_id=_INST_A,
            executor_epoch=_EPOCH_1,
            registry_revision=Revision(0),
            binding_key=BindingKey(rid, _PROJECT_ID, _BINDING_GEN),
            op=LocalCommitOp(
                kind=LocalCommitKind.APPLY_TRANSITION,
                fn=lambda _lg: (gate_entered.set(), gate_release.wait(timeout=5.0), False)[-1],
            ),
        )
        assert gate_entered.wait(timeout=2.0)
        async_sink = AgentResponsibilitySink(
            ledger, lane, owner_instance_id=_INST_A, executor_epoch=_EPOCH_1, registry_revision=Revision(0)
        )
        coord_c1 = EvidenceCleanupCoordinator(
            machine_root=paths.root,
            locks=locks,
            storage=storage,
            responsibilities=async_sink,
            probe_wrapper_fn=_absent_probe,
            probe_pgid_fn=_absent_probe,
        )
        out_c1_pending = coord_c1.advance_responsibility_cleanup(
            rec, capabilities=_LIVE_CAPS, principal="live_agent", now_utc=_utc_now()
        )
        assert isinstance(out_c1_pending, CleanupPendingProgress)
        assert out_c1_pending.detail == "issue_cleanup_receipt_pending"
        assert sum(1 for p in ev_dir.rglob("*") if p.is_file()) == 10
        assert ledger.get_responsibility(acq).state is _S.SHARED_SETTLED  # type: ignore[union-attr]
    finally:
        gate_release.set()
        lane.stop(join_timeout_s=2.0)

    # Restart after C1 crash with brand-new CapacityLedger; shared Task does not even exist (already cleaned).
    del store, cli, agent_actor
    shutil.rmtree(shared_root)
    restarted_ledger = CapacityLedger(paths, runtime_id=rid, runtime_generation=1)
    assert not isinstance(restarted_ledger.run_cold_start_census(blocking=True), BusyLockYield)
    direct_sink = _DirectCapacityLedgerSink(restarted_ledger, locks)
    restarted_coord = EvidenceCleanupCoordinator(
        machine_root=paths.root,
        locks=locks,
        storage=storage,
        responsibilities=direct_sink,
        probe_wrapper_fn=_absent_probe,
        probe_pgid_fn=_absent_probe,
    )
    reloaded = restarted_ledger.get_responsibility(acq)
    assert reloaded is not None and reloaded.state is _S.SHARED_SETTLED

    issued = restarted_coord.advance_responsibility_cleanup(
        reloaded, capabilities=_LIVE_CAPS, principal="live_agent", now_utc=_utc_now()
    )
    assert isinstance(issued, CleanupPendingProgress) and issued.detail == "cleanup_receipt_issued"
    assert sum(1 for p in ev_dir.rglob("*") if p.is_file()) == 10

    # C2 crash midway through deleting termination/, 5 immutable files, progress.json, and .tmp files.
    s1 = delete_attempt_evidence_slice(
        paths.root,
        _PROJECT_ID,
        aid,
        locks=locks,
        storage=storage,
        max_files=2,
        probe_wrapper_fn=_absent_probe,
        probe_pgid_fn=_absent_probe,
    )
    assert s1.status == "in_progress" and s1.deleted_files == 2 and s1.remaining_files == 8
    assert not t_dir.exists()
    assert (ev_dir / PROGRESS_MAILBOX_FILENAME).exists()

    # Second restart loads self-contained CLEANUP_RECEIPT_ISSUED (zero shared Task) and sweeps all residue.
    ledger_c2 = CapacityLedger(paths, runtime_id=rid, runtime_generation=1)
    assert not isinstance(ledger_c2.run_cold_start_census(blocking=True), BusyLockYield)
    sink_c2 = _DirectCapacityLedgerSink(ledger_c2, locks)
    coord_c2 = EvidenceCleanupCoordinator(
        machine_root=paths.root,
        locks=locks,
        storage=storage,
        responsibilities=sink_c2,
        probe_wrapper_fn=_absent_probe,
        probe_pgid_fn=_absent_probe,
    )
    rec_c2 = ledger_c2.get_responsibility(acq)
    assert rec_c2 is not None and rec_c2.state is _S.CLEANUP_RECEIPT_ISSUED
    step_c2 = coord_c2.advance_responsibility_cleanup(
        rec_c2, capabilities=_LIVE_CAPS, principal="live_agent", now_utc=_utc_now(), max_files=8
    )
    assert isinstance(step_c2, CleanupPendingProgress) and step_c2.detail == "retired"
    assert not ev_dir.exists()
    assert ev_dir.parent.exists()
    assert ledger_c2.get_responsibility(acq) is None
    assert isinstance(sink_c2.submitted[-1], RetireResponsibility)
    # Confirm lock order: ascending 50(NB) -> 60(NB), never nesting Rank 40 <-> {50, 60}.
    assert ("local", 50, False, True) in locks.acquisitions
    assert ("local", 60, False, True) in locks.acquisitions
    for (pd, pr), (cd, cr) in locks.edges:
        assert not (pd == "local" and cd == "local" and {pr, cr} & {50, 60} and 40 in {pr, cr})
    assert_lock_stack_empty()


# ---------------------------------------------------------------------------
# 4. P0-B-7 (C3 & C4): AD-02 Ack-before-Retire with real ProjectStore
# ---------------------------------------------------------------------------


def test_p0_b7_c3_c4_obligation_cleanup_ack_before_retire_real_store(tmp_path: Path) -> None:
    host_id, boot_id, _ns, _wp, _wt = current_process_identity_parts()
    paths, rid, ledger = _make_machine_runtime(tmp_path, gpu_ids=(0,), cpu_capacity=2)
    store, shared_root, cli, agent_actor = _make_project_store(tmp_path, rid, host_id=host_id)
    storage = DurableStore()
    locks = LockHierarchy()

    tid, aid, tok, acq, lid = _submit_and_authorize_task(
        store,
        cli,
        agent_actor,
        boot_id=boot_id,
        gpu_id=0,
        command=(sys.executable, "-c", "pass"),
        work_dir=tmp_path,
        idem_key="b7-c3c4",
    )
    # Terminate real task in ProjectStore and prepare real task_cleanup obligation (#11).
    term_out = store.commit_terminal(
        ProjectCommitTerminalRequest(
            task_id=tid,
            attempt_id=aid,
            fencing_token=tok,
            terminal_phase="succeeded",
            completed_at=_utc_dt(),
            exit_code=0,
        ),
        actor=agent_actor,
    )
    assert term_out.status == "committed"
    prepared = store.prepare_task_cleanup(
        CleanupPrepareRequest(
            task_id=tid,
            participating_machines=(_MACHINE,),
            expected_attempt_ids_by_machine={_MACHINE.value: frozenset({aid})},
            due_at=_utc_dt(),
        ),
        actor=cli,
        updated_at=_utc_dt(),
    )
    obl = store.reader.read_obligation_item(prepared.obligation_id, ensure_durable=True)
    assert obl is not None
    proof_ref = term_out.winner_tx_id.value if term_out.winner_tx_id is not None else "tx-term-c3c4"
    proof_digest = Digest(canonical_json_digest({"task_id": tid.value, "tx_id": proof_ref}))
    clm, pi = _make_claimant_and_pi(acq, aid, tok, lid)
    clm = replace(clm, runtime_id=rid)
    _advance_ledger_record(
        ledger,
        shared_root=shared_root,
        task_id=tid,
        attempt_id=aid,
        token=tok,
        acq_id=acq,
        launch_id=lid,
        gpu_ids=(0,),
        cpu_slots=None,
        target_state=_S.SHARED_SETTLED,
        claimant=clm,
        process_identity=pi,
        proof_digest=proof_digest,
        shared_proof_ref=proof_ref,
    )
    ev_dir = _populate_evidence_with_progress(paths.root, locks, storage, claimant=clm, process_identity=pi)
    intent = LocalCleanupIntent(
        obligation_id=prepared.obligation_id,
        task_id=tid,
        cleanup_revision=obl.rev,
        required_local_machine=_MACHINE,
        expected_attempt_ids=(aid,),
        shared_proof_kind="terminal_attempt",
        shared_proof_ref=proof_ref,
        shared_proof_digest=proof_digest,
    )

    sink1 = _DirectCapacityLedgerSink(ledger, locks)
    coord1 = EvidenceCleanupCoordinator(
        machine_root=paths.root,
        locks=locks,
        storage=storage,
        responsibilities=sink1,
        probe_wrapper_fn=_absent_probe,
        probe_pgid_fn=_absent_probe,
    )
    # Step 1: Issues durable receipt with operation_id = prepared.obligation_id; 0 files deleted.
    s1 = coord1.advance_local_cleanup_intent(
        _PROJECT_ID,
        intent,
        runtime_id=rid,
        binding_generation=_BINDING_GEN,
        capabilities=_LIVE_CAPS,
        principal="live_agent",
        now_utc=_utc_now(),
        cold_census_complete=True,
        shared_ack_committed=False,
    )
    assert isinstance(s1, CleanupPendingProgress) and ev_dir.exists()
    issued_rec = ledger.get_responsibility(acq)
    assert issued_rec is not None and issued_rec.cleanup_receipt is not None
    assert issued_rec.cleanup_receipt.operation_id == prepared.obligation_id
    rcpt_id = issued_rec.cleanup_receipt.receipt_id
    rcpt_digest = issued_rec.cleanup_receipt.digest()

    # Step 2: Deletes all evidence including progress.json/.tmp -> CleanupReadyForAck (NOT retired!).
    s2 = coord1.advance_local_cleanup_intent(
        _PROJECT_ID,
        intent,
        runtime_id=rid,
        binding_generation=_BINDING_GEN,
        capabilities=_LIVE_CAPS,
        principal="live_agent",
        now_utc=_utc_now(),
        cold_census_complete=True,
        shared_ack_committed=False,
        max_files=8,
    )
    assert isinstance(s2, CleanupPendingProgress)
    s3 = coord1.advance_local_cleanup_intent(
        _PROJECT_ID,
        intent,
        runtime_id=rid,
        binding_generation=_BINDING_GEN,
        capabilities=_LIVE_CAPS,
        principal="live_agent",
        now_utc=_utc_now(),
        cold_census_complete=True,
        shared_ack_committed=False,
        max_files=8,
    )
    assert isinstance(s3, CleanupReadyForAck)
    assert isinstance(s3.evidence, LocalCleanupAckEvidence)
    assert not ev_dir.exists()

    # C3 crash BEFORE #11 record_cleanup_ack: responsibility file stays durable with receipt_id & receipt_digest.
    resp_file = paths.responsibilities_dir / f"{acq.value}.json"
    assert resp_file.is_file()
    ledger_c3 = CapacityLedger(paths, runtime_id=rid, runtime_generation=1)
    assert not isinstance(ledger_c3.run_cold_start_census(blocking=True), BusyLockYield)
    persisted_c3 = ledger_c3.get_responsibility(acq)
    assert persisted_c3 is not None and persisted_c3.state is _S.CLEANUP_RECEIPT_ISSUED
    assert persisted_c3.cleanup_receipt is not None
    assert persisted_c3.cleanup_receipt.receipt_id == rcpt_id
    assert persisted_c3.cleanup_receipt.digest() == rcpt_digest

    coord_c3 = EvidenceCleanupCoordinator(
        machine_root=paths.root,
        locks=locks,
        storage=storage,
        responsibilities=_DirectCapacityLedgerSink(ledger_c3, locks),
        probe_wrapper_fn=_absent_probe,
        probe_pgid_fn=_absent_probe,
    )
    replayed = coord_c3.advance_local_cleanup_intent(
        _PROJECT_ID,
        intent,
        runtime_id=rid,
        binding_generation=_BINDING_GEN,
        capabilities=_LIVE_CAPS,
        principal="live_agent",
        now_utc=_utc_now(),
        cold_census_complete=True,
        shared_ack_committed=False,
    )
    assert isinstance(replayed, CleanupReadyForAck)
    assert isinstance(replayed.evidence, LocalCleanupAckEvidence)
    assert replayed.evidence.receipt_id == rcpt_id
    assert replayed.evidence.receipt_digest == rcpt_digest

    # Complete real #11 ProjectStore.record_cleanup_ack!
    ack_out = store.record_cleanup_ack(
        CleanupAckRequest(
            obligation_id=prepared.obligation_id,
            task_id=tid,
            machine_name=_MACHINE,
            proof_kind=replayed.evidence.proof_kind,
            receipt_id=replayed.evidence.receipt_id,
            receipt_digest=replayed.evidence.receipt_digest,
            verified_attempt_ids=frozenset(replayed.evidence.verified_attempt_ids),
            acknowledged_at=_utc_now(),
        ),
        actor=agent_actor,
    )
    assert ack_out.all_required_acknowledged is True

    # C4 crash AFTER #11 COMMITTED and BEFORE RetireResponsibility: restart unlinks file idempotently.
    assert resp_file.is_file()
    ledger_c4 = CapacityLedger(paths, runtime_id=rid, runtime_generation=1)
    assert not isinstance(ledger_c4.run_cold_start_census(blocking=True), BusyLockYield)
    coord_c4 = EvidenceCleanupCoordinator(
        machine_root=paths.root,
        locks=locks,
        storage=storage,
        responsibilities=_DirectCapacityLedgerSink(ledger_c4, locks),
        probe_wrapper_fn=_absent_probe,
        probe_pgid_fn=_absent_probe,
    )
    retired = coord_c4.advance_local_cleanup_intent(
        _PROJECT_ID,
        intent,
        runtime_id=rid,
        binding_generation=_BINDING_GEN,
        capabilities=_LIVE_CAPS,
        principal="live_agent",
        now_utc=_utc_now(),
        cold_census_complete=True,
        shared_ack_committed=True,
    )
    assert isinstance(retired, CleanupPendingProgress) and retired.detail == "retired"
    assert not resp_file.exists()
    assert ledger_c4.get_responsibility(acq) is None
    assert_lock_stack_empty()


# ---------------------------------------------------------------------------
# 5. P0-B-7 (C5): LocalAbsenceAttestation, orphan file, and real chmod 000
# ---------------------------------------------------------------------------


def test_p0_b7_c5_absence_attestation_orphan_and_real_chmod_000(tmp_path: Path) -> None:
    host_id, boot_id, _ns, _wp, _wt = current_process_identity_parts()
    paths, rid, ledger = _make_machine_runtime(tmp_path, gpu_ids=(0,), cpu_capacity=2)
    store, _shared_root, cli, agent_actor = _make_project_store(tmp_path, rid, host_id=host_id)
    storage = DurableStore()
    locks = LockHierarchy()

    tid, aid, tok, _acq, _lid = _submit_and_authorize_task(
        store,
        cli,
        agent_actor,
        boot_id=boot_id,
        gpu_id=0,
        command=(sys.executable, "-c", "pass"),
        work_dir=tmp_path,
        idem_key="b7-c5",
    )
    term_out = store.commit_terminal(
        ProjectCommitTerminalRequest(
            task_id=tid,
            attempt_id=aid,
            fencing_token=tok,
            terminal_phase="succeeded",
            completed_at=_utc_dt(),
            exit_code=0,
        ),
        actor=agent_actor,
    )
    assert term_out.status == "committed"
    prepared = store.prepare_task_cleanup(
        CleanupPrepareRequest(
            task_id=tid,
            participating_machines=(_MACHINE,),
            expected_attempt_ids_by_machine={_MACHINE.value: frozenset({aid})},
            due_at=_utc_dt(),
        ),
        actor=cli,
        updated_at=_utc_dt(),
    )
    obl = store.reader.read_obligation_item(prepared.obligation_id, ensure_durable=True)
    assert obl is not None
    intent = LocalCleanupIntent(
        obligation_id=prepared.obligation_id,
        task_id=tid,
        cleanup_revision=obl.rev,
        required_local_machine=_MACHINE,
        expected_attempt_ids=(aid,),
        shared_proof_kind="terminal_attempt",
        shared_proof_ref=term_out.winner_tx_id.value if term_out.winner_tx_id is not None else "tx-c5",
        shared_proof_digest=Digest("f" * 64),
    )

    sup = AttemptSupervisor(
        machine_root=paths.root,
        instance_id=_INST_A,
        capabilities=_LIVE_CAPS,
        responsibilities=_DirectCapacityLedgerSink(ledger, locks),
        sync_sink=_ForbiddenWriteSyncSink(),
        locks=locks,
        storage=storage,
    )
    # Before cold_start_census completes -> fail-closed BlockedOrphanEvidence.
    pre = sup.advance_local_cleanup_intent(
        _PROJECT_ID, intent, binding_generation=_BINDING_GEN, runtime_id=rid, budget=_budget()
    )
    assert isinstance(pre, BlockedOrphanEvidence)

    assert sup.cold_start_census(_budget()).census_complete is True
    ok = sup.advance_local_cleanup_intent(
        _PROJECT_ID, intent, binding_generation=_BINDING_GEN, runtime_id=rid, budget=_budget()
    )
    assert isinstance(ok, CleanupReadyForAck)
    assert isinstance(ok.evidence, LocalCleanupAckEvidence)
    assert ok.evidence.proof_kind == "verified_no_local_residue"
    expected_digest = compute_absence_attestation_digest(
        runtime_id=rid,
        binding_generation=_BINDING_GEN,
        project_id=_PROJECT_ID,
        task_id=tid,
        verified_attempt_ids=(aid,),
        cold_census_verified=True,
    )
    assert ok.evidence.receipt_digest == expected_digest
    assert len(ok.evidence.receipt_digest.value) == 64
    ack_out = store.record_cleanup_ack(
        CleanupAckRequest(
            obligation_id=prepared.obligation_id,
            task_id=tid,
            machine_name=_MACHINE,
            proof_kind=ok.evidence.proof_kind,
            receipt_id=ok.evidence.receipt_id,
            receipt_digest=ok.evidence.receipt_digest,
            verified_attempt_ids=frozenset(ok.evidence.verified_attempt_ids),
            acknowledged_at=_utc_now(),
        ),
        actor=agent_actor,
    )
    assert ack_out.all_required_acknowledged is True

    # Inject orphan evidence file -> fail-closed BlockedOrphanEvidence (file preserved).
    orphan_dir = attempt_evidence_dir(paths.root, _PROJECT_ID, aid)
    orphan_dir.mkdir(parents=True)
    orphan_file = orphan_dir / "intent_pending.json"
    orphan_file.write_text("{}", encoding="utf-8")
    blocked_orphan = sup.advance_local_cleanup_intent(
        _PROJECT_ID, intent, binding_generation=_BINDING_GEN, runtime_id=rid, budget=_budget()
    )
    assert isinstance(blocked_orphan, BlockedOrphanEvidence)
    assert orphan_file.exists()

    # Real chmod 000 on evidence dir (always restored to 0o700 in finally).
    perm_root = Path(tempfile.mkdtemp(prefix="qexp_p0_b7_perm_", dir="/tmp"))
    perm_ev_dir = attempt_evidence_dir(perm_root, _PROJECT_ID, aid)
    try:
        os.chmod(perm_root, 0o755)
        perm_ev_dir.mkdir(parents=True)
        os.chmod(perm_root / "evidence", 0o755)
        os.chmod(perm_root / "evidence" / _PROJECT_ID.value, 0o755)
        os.chmod(perm_ev_dir, 0o000)

        if os.geteuid() == 0:
            # Drop euid/egid to nobody AFTER importing so Linux kernel enforces real EACCES on chmod 000.
            nobody = pwd.getpwnam("nobody")
            locks_dir = perm_root / "locks"
            locks_dir.mkdir(mode=0o755)
            os.chown(locks_dir, nobody.pw_uid, nobody.pw_gid)
            probe_code = (
                "import os, pwd, sys\n"
                "from pathlib import Path\n"
                f"sys.path.insert(0, {str(SRC_ROOT)!r})\n"
                "from qqtools.plugins.qexp.execution.cleanup import verify_attempt_evidence_absent_and_attest\n"
                "from qqtools.plugins.qexp.execution.ports import BlockedOrphanEvidence\n"
                "from qqtools.plugins.qexp.kernel import AttemptId, Incarnation, ProjectId, RuntimeId, TaskId\n"
                "from qqtools.plugins.qexp.storage import DurableStore, LockHierarchy\n"
                "nb = pwd.getpwnam('nobody')\n"
                "os.setegid(nb.pw_gid)\n"
                "os.seteuid(nb.pw_uid)\n"
                "try:\n"
                "    out = verify_attempt_evidence_absent_and_attest(\n"
                "        Path(sys.argv[1]),\n"
                "        runtime_id=RuntimeId(sys.argv[2]),\n"
                "        binding_generation=Incarnation(sys.argv[3]),\n"
                "        project_id=ProjectId(sys.argv[4]),\n"
                "        task_id=TaskId(sys.argv[5]),\n"
                "        expected_attempt_ids=(AttemptId.parse(sys.argv[6]),),\n"
                "        cold_census_complete=True,\n"
                "        receipt_id='abs-chmod-000',\n"
                "        locks=LockHierarchy(),\n"
                "        storage=DurableStore(),\n"
                "    )\n"
                "    assert isinstance(out, BlockedOrphanEvidence), f'unexpected {out!r}'\n"
                "    assert out.reason is not None and out.reason.code == 'evidence_dir_unreadable', f'bad reason: {out.reason!r}'\n"
                "    print('CHMOD_000_BLOCKED')\n"
                "finally:\n"
                "    os.seteuid(0)\n"
                "    os.setegid(0)\n"
            )
            res = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-c",
                    probe_code,
                    str(perm_root),
                    rid.value,
                    _BINDING_GEN.value,
                    _PROJECT_ID.value,
                    tid.value,
                    aid.value,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert res.returncode == 0, f"stdout={res.stdout!r} stderr={res.stderr!r}"
            assert res.stdout.strip() == "CHMOD_000_BLOCKED"
        else:
            out_perm = verify_attempt_evidence_absent_and_attest(
                perm_root,
                runtime_id=rid,
                binding_generation=_BINDING_GEN,
                project_id=_PROJECT_ID,
                task_id=tid,
                expected_attempt_ids=(aid,),
                cold_census_complete=True,
                receipt_id="abs-chmod-000",
                locks=locks,
                storage=storage,
            )
            assert isinstance(out_perm, BlockedOrphanEvidence)
            assert out_perm.reason is not None and out_perm.reason.code == "evidence_dir_unreadable"
    finally:
        if perm_ev_dir.exists():
            os.chmod(perm_ev_dir, 0o700)
        shutil.rmtree(perm_root, ignore_errors=True)
    assert_lock_stack_empty()


# ---------------------------------------------------------------------------
# 6. P0-B-7 (f): CLI_DRAIN capability cage with real process & CapacityLedger
# ---------------------------------------------------------------------------


def test_p0_b7_cli_drain_capability_cage_real_process_and_ledger(tmp_path: Path) -> None:
    paths, rid, ledger = _make_machine_runtime(tmp_path, gpu_ids=(0, 1, 2), cpu_capacity=2)
    shared_root = tmp_path / "shared" / ".qexp"
    locks = LockHierarchy()
    storage = DurableStore()

    # Launcher must be structurally forbidden under CLI_DRAIN.
    launcher = DetachedRunnerLauncher(start_reaper=False)
    try:
        with pytest.raises(CapabilityDeniedError):
            AttemptSupervisor(
                machine_root=paths.root,
                instance_id=_INST_A,
                capabilities=_DRAIN_CAPS,
                responsibilities=_DirectCapacityLedgerSink(ledger, locks),
                sync_sink=_ForbiddenWriteSyncSink(),
                launcher=launcher,
            )
    finally:
        launcher.close()

    live_proc, live_pi = _spawn_sigterm_ignoring_group()
    try:
        # (i) Live TERMINATING attempt with committed TerminationDecision holding GPU 0.
        tid_live = _task_id(710)
        aid_live = AttemptId(tid_live, 1)
        acq_live = AcquisitionId("acq-drain-live")
        tok_live = FencingToken(5)
        lid_live = LaunchId("1" * 32)
        clm_live = LaunchClaimant(
            rid,
            _PROJECT_ID,
            _BINDING_GEN,
            acq_live,
            aid_live,
            tok_live,
            lid_live,
            Nonce("2" * 32),
            live_pi.host_id,
            live_pi.boot_id,
            live_pi.pid_ns,
            live_proc.pid,
            int(live_pi.wrapper_start_ticks or 1),
        )
        _advance_ledger_record(
            ledger,
            shared_root=shared_root,
            task_id=tid_live,
            attempt_id=aid_live,
            token=tok_live,
            acq_id=acq_live,
            launch_id=lid_live,
            gpu_ids=(0,),
            cpu_slots=None,
            target_state=_S.TERMINATING,
            claimant=clm_live,
            process_identity=live_pi,
        )
        _populate_evidence_with_progress(
            paths.root,
            locks,
            storage,
            claimant=clm_live,
            process_identity=live_pi,
            with_exit=False,
            with_terminations=False,
        )
        dec, created = create_or_load_termination_decision(
            paths.root,
            project_id=_PROJECT_ID,
            binding_gen=_BINDING_GEN,
            acquisition_id=acq_live,
            task_id=tid_live,
            attempt_id=aid_live,
            fencing_token=tok_live,
            cause="cancel_requested",
            process_identity=live_pi,
            grace_seconds=0.05,
            now_utc=_utc_now(),
            locks=locks,
            storage=storage,
            blocking=True,
        )
        assert created is True and dec is not None
        mark_termination_shared_committed(
            paths.root,
            project_id=_PROJECT_ID,
            attempt_id=aid_live,
            decision_id=dec.decision_id,
            committed_at=_utc_now(),
            locks=locks,
            storage=storage,
            blocking=True,
        )

        # (ii) Exited attempt awaiting shared terminal.
        tid_exit = _task_id(711)
        aid_exit = AttemptId(tid_exit, 1)
        acq_exit = AcquisitionId("acq-drain-exit")
        clm_exit, pi_exit = _make_claimant_and_pi(acq_exit, aid_exit, FencingToken(6), LaunchId("3" * 32))
        clm_exit = replace(clm_exit, runtime_id=rid)
        _advance_ledger_record(
            ledger,
            shared_root=shared_root,
            task_id=tid_exit,
            attempt_id=aid_exit,
            token=FencingToken(6),
            acq_id=acq_exit,
            launch_id=LaunchId("3" * 32),
            gpu_ids=(1,),
            cpu_slots=None,
            target_state=_S.EXIT_AWAITING_SHARED,
            claimant=clm_exit,
            process_identity=pi_exit,
        )
        _populate_evidence_with_progress(
            paths.root,
            locks,
            storage,
            claimant=clm_exit,
            process_identity=pi_exit,
            with_exit=True,
            with_terminations=False,
        )

        # (iii) Existing routine CLEANUP_RECEIPT_ISSUED with full residue + progress.json/.tmp.
        tid_rcpt = _task_id(712)
        aid_rcpt = AttemptId(tid_rcpt, 1)
        acq_rcpt = AcquisitionId("acq-drain-rcpt")
        clm_rcpt, pi_rcpt = _make_claimant_and_pi(acq_rcpt, aid_rcpt, FencingToken(7), LaunchId("4" * 32))
        clm_rcpt = replace(clm_rcpt, runtime_id=rid)
        _advance_ledger_record(
            ledger,
            shared_root=shared_root,
            task_id=tid_rcpt,
            attempt_id=aid_rcpt,
            token=FencingToken(7),
            acq_id=acq_rcpt,
            launch_id=LaunchId("4" * 32),
            gpu_ids=(2,),
            cpu_slots=None,
            target_state=_S.CLEANUP_RECEIPT_ISSUED,
            claimant=clm_rcpt,
            process_identity=pi_rcpt,
        )
        ev_rcpt = _populate_evidence_with_progress(
            paths.root, locks, storage, claimant=clm_rcpt, process_identity=pi_rcpt
        )

        direct_sink = _DirectCapacityLedgerSink(ledger, locks)
        drain_sup = AttemptSupervisor(
            machine_root=paths.root,
            instance_id=_INST_A,
            capabilities=_DRAIN_CAPS,
            responsibilities=direct_sink,
            sync_sink=_ForbiddenWriteSyncSink(),
            launcher=None,
            locks=locks,
            storage=storage,
        )
        assert drain_sup.cold_start_census(_budget()).census_complete is True

        # Safety path sends ZERO signals; drain replays ONLY existing routine receipt across slices
        # (9 residue files with MAX_CLEANUP_FILES_PER_SLICE=8 takes 2 passes);
        # reconcile may perform read-only OBSERVE only, ZERO mutations or premature releases.
        safety = drain_sup.step_local_safety_path(_budget())
        assert safety.signals_advanced == 0
        drain_1 = drain_sup.drain_settled(budget=_budget())
        assert drain_1.cleanups_advanced == 1 and drain_1.skipped_active_count == 2
        drain_2 = drain_sup.drain_settled(budget=_budget())
        assert drain_2.retired_count == 1
        assert drain_2.skipped_active_count == 2
        reconcile = drain_sup.step_sync_and_reconcile(_budget())
        assert reconcile.transitions_submitted == 0
        assert reconcile.cleanups_advanced == 0

        # Live process untouched, termination decision untouched, GPU 0 still held, exit awaiting untouched.
        assert probe_process_group(live_pi).verdict is ProbeVerdict.ALIVE
        after_dec = next(
            d
            for d in list_termination_decisions(paths.root, _PROJECT_ID, aid_live, storage=storage)
            if d.decision_id == dec.decision_id
        )
        assert after_dec.state is TerminationState.SIGNAL_COMMITTED
        assert after_dec.signal_attempts == ()
        census_after = ledger.read_census(blocking=True)
        assert isinstance(census_after, CensusSnapshot)
        assert census_after.occupancy.held_gpu_ids == frozenset({0})
        assert ledger.get_responsibility(acq_live).state is _S.TERMINATING  # type: ignore[union-attr]
        assert ledger.get_responsibility(acq_exit).state is _S.EXIT_AWAITING_SHARED  # type: ignore[union-attr]

        # Receipt record retired and all its residue (including progress.json/.tmp) deleted.
        assert ledger.get_responsibility(acq_rcpt) is None
        assert not ev_rcpt.exists()
        assert all(isinstance(tx, RetireResponsibility) for tx in direct_sink.submitted)
    finally:
        _close_popen(live_proc)
    assert_lock_stack_empty()


# ---------------------------------------------------------------------------
# 7. P0-C-1: 20s slow LocalCommitLane safety fast path + stale_completion
# ---------------------------------------------------------------------------


def test_p0_c1_slow_local_commit_lane_safety_path_under_1s_and_stale_completion(tmp_path: Path) -> None:
    paths, rid, ledger = _make_machine_runtime(tmp_path, gpu_ids=(0, 1), cpu_capacity=2)
    shared_root = tmp_path / "shared" / ".qexp"
    locks = _RecordingLockHierarchy()
    storage = DurableStore()
    term_proc, term_pi = _spawn_sigterm_ignoring_group()
    live_proc, live_pi = _spawn_sigterm_ignoring_group()
    lane = LocalCommitLane(ledger, slow_threshold_s=1.0)
    gate_entered = threading.Event()
    gate_release = threading.Event()
    worker_finished = threading.Event()
    try:
        tid_term = _task_id(801)
        aid_term = AttemptId(tid_term, 1)
        acq_term = AcquisitionId("acq-c1-term")
        clm_term = LaunchClaimant(
            rid,
            _PROJECT_ID,
            _BINDING_GEN,
            acq_term,
            aid_term,
            FencingToken(8),
            LaunchId("5" * 32),
            Nonce("6" * 32),
            term_pi.host_id,
            term_pi.boot_id,
            term_pi.pid_ns,
            term_proc.pid,
            int(term_pi.wrapper_start_ticks or 1),
        )
        _advance_ledger_record(
            ledger,
            shared_root=shared_root,
            task_id=tid_term,
            attempt_id=aid_term,
            token=FencingToken(8),
            acq_id=acq_term,
            launch_id=LaunchId("5" * 32),
            gpu_ids=(0,),
            cpu_slots=None,
            target_state=_S.TERMINATING,
            claimant=clm_term,
            process_identity=term_pi,
        )
        dec, created = create_or_load_termination_decision(
            paths.root,
            project_id=_PROJECT_ID,
            binding_gen=_BINDING_GEN,
            acquisition_id=acq_term,
            task_id=tid_term,
            attempt_id=aid_term,
            fencing_token=FencingToken(8),
            cause="cancel_requested",
            process_identity=term_pi,
            grace_seconds=0.15,
            now_utc=_utc_now(),
            locks=locks,
            storage=storage,
            blocking=True,
        )
        assert created is True and dec is not None
        mark_termination_shared_committed(
            paths.root,
            project_id=_PROJECT_ID,
            attempt_id=aid_term,
            decision_id=dec.decision_id,
            committed_at=_utc_now(),
            locks=locks,
            storage=storage,
            blocking=True,
        )

        # Second live attempt to prove /proc probing runs unimpeded during lane stall.
        tid_live = _task_id(802)
        aid_live = AttemptId(tid_live, 1)
        acq_live = AcquisitionId("acq-c1-live")
        clm_live = LaunchClaimant(
            rid,
            _PROJECT_ID,
            _BINDING_GEN,
            acq_live,
            aid_live,
            FencingToken(9),
            LaunchId("7" * 32),
            Nonce("8" * 32),
            live_pi.host_id,
            live_pi.boot_id,
            live_pi.pid_ns,
            live_proc.pid,
            int(live_pi.wrapper_start_ticks or 1),
        )
        _advance_ledger_record(
            ledger,
            shared_root=shared_root,
            task_id=tid_live,
            attempt_id=aid_live,
            token=FencingToken(9),
            acq_id=acq_live,
            launch_id=LaunchId("7" * 32),
            gpu_ids=(1,),
            cpu_slots=None,
            target_state=_S.LIVE,
            claimant=clm_live,
            process_identity=live_pi,
        )

        resp_sink = AgentResponsibilitySink(
            ledger,
            lane,
            owner_instance_id=_INST_A,
            executor_epoch=_EPOCH_1,
            registry_revision=Revision(1),
        )
        sup = AttemptSupervisor(
            machine_root=paths.root,
            instance_id=_INST_A,
            capabilities=_LIVE_CAPS,
            responsibilities=resp_sink,
            sync_sink=_ForbiddenWriteSyncSink(),
            locks=locks,
            storage=storage,
        )
        assert sup.cold_start_census(_budget()).census_complete is True

        # Stall real LocalCommitLane worker while holding real local_admission.lock (Rank 40).
        stale_op = OperationId("op-old-epoch-stale")
        stale_acq = acq_live
        stale_rev = ExpectedRevision(Revision(1))
        bkey = BindingKey(rid, _PROJECT_ID, _BINDING_GEN)
        rank40_key = LockKey("local", 40, paths.locks_dir / "local_admission.lock")

        def _stalled_rank40_commit(_lg: CapacityLedger) -> bool:
            try:
                with LockHierarchy().exclusive(rank40_key, blocking=True, create=True) as acq:
                    assert acq.acquired
                    gate_entered.set()
                    gate_release.wait(timeout=30.0)
                return True
            finally:
                worker_finished.set()

        stall_start = time.monotonic()
        assert lane.submit(
            stale_acq,
            stale_rev,
            op_id=stale_op,
            owner_instance_id=_INST_A,
            executor_epoch=_EPOCH_1,
            registry_revision=Revision(1),
            binding_key=bkey,
            op=LocalCommitOp(kind=LocalCommitKind.APPLY_TRANSITION, fn=_stalled_rank40_commit),
        )
        resp_sink._inflight_ops.add((stale_op, stale_acq, stale_rev))  # noqa: SLF001
        assert gate_entered.wait(timeout=2.0)

        # Safety path must escalate real SIGTERM -> grace -> SIGKILL -> CONFIRMED and probe /proc in < 1.0s
        # across multiple ticks while the real LocalCommitLane worker remains genuinely blocked on Rank 40.
        locks.acquisitions.clear()
        d_path = (
            paths.root / "evidence" / _PROJECT_ID.value / aid_term.value / "termination" / f"{dec.decision_id}.json"
        )
        t_start = time.monotonic()
        r1 = sup.step_local_safety_path(_budget())
        assert r1.signals_advanced == 1 and r1.probed_count >= 2
        assert read_termination_decision(d_path, storage=storage).state is TerminationState.SIGTERM_SENT
        assert not worker_finished.is_set()

        time.sleep(0.2)
        r2 = sup.step_local_safety_path(_budget())
        assert r2.signals_advanced == 1
        assert read_termination_decision(d_path, storage=storage).state is TerminationState.SIGKILL_SENT
        assert not worker_finished.is_set()

        term_proc.wait(timeout=2.0)
        r3 = sup.step_local_safety_path(_budget())
        assert r3.signals_advanced == 1
        assert read_termination_decision(d_path, storage=storage).state is TerminationState.CONFIRMED
        elapsed = time.monotonic() - t_start

        assert elapsed < 1.0, f"safety path exceeded 1.0s during stalled LocalCommitLane: {elapsed:.3f}s"
        assert all(not (dom == "local" and rank == 40) for dom, rank, _blk, _cr in locks.acquisitions)
        assert probe_process_group(live_pi).verdict is ProbeVerdict.ALIVE

        # Sustained real wall-clock stall (>= 1.0s slow_threshold_s) activates degraded admission state
        # without any simulated timestamp injection.
        assert _wait_until(lambda: lane.evaluate_degraded_state().active, timeout_s=2.0)
        real_degraded = lane.evaluate_degraded_state()
        assert real_degraded.active is True and real_degraded.stalled_op_id == stale_op
        assert lane.in_flight_oldest_age() >= 1.0
        suppressed = lane.admit_new_work(
            AcquisitionId("acq-suppressed-during-stall"),
            None,
            op_id=OperationId("op-suppressed"),
            owner_instance_id=_INST_A,
            executor_epoch=_EPOCH_1,
            registry_revision=Revision(1),
            binding_key=bkey,
            op=LocalCommitOp(kind=LocalCommitKind.APPLY_TRANSITION, fn=lambda _lg: False),
        )
        assert suppressed.admitted is False and suppressed.enqueued is False
        assert not worker_finished.is_set()

        # Bounded shutdown MUST return in < 1.0s while the worker is still genuinely blocked on Rank 40.
        t_stop = time.monotonic()
        exited_while_blocked = lane.stop(join_timeout_s=0.2)
        stop_elapsed = time.monotonic() - t_stop
        assert exited_while_blocked is False
        assert stop_elapsed < 1.0, f"bounded shutdown exceeded 1.0s during stalled LocalCommitLane: {stop_elapsed:.3f}s"
        assert not worker_finished.is_set() and lane._thread.is_alive()  # noqa: SLF001

        # Keep the worker genuinely stalled for a real >= 20.0s wall-clock duration, running periodic
        # safety probe ticks throughout and asserting zero Rank 40 contention and sub-200ms latency.
        stall_deadline = stall_start + 20.1
        probe_ticks = 0
        while time.monotonic() < stall_deadline:
            assert not worker_finished.is_set()
            locks.acquisitions.clear()
            tick_start = time.monotonic()
            tick_res = sup.step_local_safety_path(_budget())
            tick_elapsed = time.monotonic() - tick_start
            assert tick_elapsed < 0.2, f"safety probe tick exceeded 0.2s during 20s stall: {tick_elapsed:.3f}s"
            assert tick_res.probed_count >= 1
            assert all(not (dom == "local" and rank == 40) for dom, rank, _blk, _cr in locks.acquisitions)
            probe_ticks += 1
            remaining = stall_deadline - time.monotonic()
            if remaining > 0:
                time.sleep(min(1.0, remaining))
        assert probe_ticks >= 10
        assert lane.in_flight_oldest_age() >= 20.0
        assert lane.evaluate_degraded_state().active is True
        assert not worker_finished.is_set() and lane._thread.is_alive()  # noqa: SLF001

        # Advance epoch before delayed completion arrives -> must be classified stale_completion and discarded.
        resp_sink.update_authority(executor_epoch=_EPOCH_2, registry_revision=Revision(2))
        gate_release.set()
        assert worker_finished.wait(timeout=5.0)
        lane._thread.join(timeout=5.0)  # noqa: SLF001
        assert not lane._thread.is_alive()  # noqa: SLF001

        drained: list[LocalCommitCompletion] = []
        assert _wait_until(
            lambda: (drained.extend(lane.drain_completions()), len(drained) >= 1)[1],
            timeout_s=5.0,
        )
        assert resp_sink.ingest_completion(drained[0]) is True
        assert resp_sink.stale_completion_count == 1

        # Cross-instance late completion injected directly into supervisor is also dropped cleanly.
        cur_live = ledger.get_responsibility(acq_live)
        assert cur_live is not None
        foreign_ev = CompletedTransitionEvent(
            acq_live,
            ExpectedRevision(Revision(cur_live.rev)),
            OperationId("op-foreign-inst"),
            None,
            _INST_B,
            None,
            replace(
                cur_live,
                state=_S.EXIT_AWAITING_SHARED,
                capacity_held=False,
                execution=replace(
                    cur_live.execution,
                    local_exited_at=_utc_now(),
                    local_exit_proof={"exit_digest": "e" * 64, "observed_exit_code": 0, "signal": None},
                ),
            ),
            False,
        )
        resp_sink._completed.append(foreign_ev)  # noqa: SLF001

        rec_res = sup.step_sync_and_reconcile(_budget(), emit_shared=False, allow_local_commits=False)
        assert rec_res.stale_completions_dropped == 2
        # New-epoch LIVE attempt capacity MUST stay intact!
        assert ledger.get_responsibility(acq_live).state is _S.LIVE  # type: ignore[union-attr]
        post_census = ledger.read_census(blocking=True)
        assert isinstance(post_census, CensusSnapshot)
        assert post_census.occupancy.held_gpu_ids == frozenset({0, 1})
    finally:
        gate_release.set()
        lane.stop(join_timeout_s=2.0)
        lane._thread.join(timeout=2.0)  # noqa: SLF001
        _close_popen(term_proc)
        _close_popen(live_proc)
    assert_lock_stack_empty()


# ---------------------------------------------------------------------------
# 8. python -I lightweight runner-leaf isolation probe
# ---------------------------------------------------------------------------


def test_python_i_runner_leaf_isolation_gate() -> None:
    forbidden_prefixes = (
        "qqtools.plugins.qexp.machine",
        "qqtools.plugins.qexp.project",
        "qqtools.plugins.qexp.isolation",
        "qqtools.plugins.qexp.agent",
        "qqtools.plugins.qexp.projections",
        "qqtools.plugins.qexp.app",
        "rich",
    )
    leaf_modules = (
        "qqtools.plugins.qexp.execution.errors",
        "qqtools.plugins.qexp.execution.runner_port",
        "qqtools.plugins.qexp.execution.process_probe",
        "qqtools.plugins.qexp.execution.evidence",
        "qqtools.plugins.qexp.execution.env",
        "qqtools.plugins.qexp.execution.launch_gate",
        "qqtools.plugins.qexp.execution.guardian",
        "qqtools.plugins.qexp.execution.runner",
        "qqtools.plugins.qexp.execution.idle_guardian",
    )
    code = (
        "import importlib, sys\n"
        f"sys.path.insert(0, {str(SRC_ROOT)!r})\n"
        f"for mod in {leaf_modules!r}:\n"
        "    importlib.import_module(mod)\n"
        "from qqtools.plugins.qexp.execution import run_attempt, run_guardian, run_idle_guardian\n"
        "assert run_attempt is not None and run_guardian is not None and run_idle_guardian is not None\n"
        f"forbidden = {forbidden_prefixes!r}\n"
        "leaked = sorted(m for m in sys.modules if any(m == p or m.startswith(p + '.') for p in forbidden))\n"
        "assert not leaked, f'forbidden modules leaked into runner leaf: {leaked}'\n"
        "assert 'qqtools.plugins.qexp.execution.supervisor' not in sys.modules\n"
        "print('LEAF_ISOLATED_OK')\n"
    )
    res = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"stdout={res.stdout!r} stderr={res.stderr!r}"
    assert res.stdout.strip() == "LEAF_ISOLATED_OK"
