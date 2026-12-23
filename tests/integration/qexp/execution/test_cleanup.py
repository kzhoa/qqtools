"""Integration tests for ``qexp_v2.execution.cleanup``.

Exercises C1-C5 crash-replay semantics, AD-02 Ack-before-Retire and absence
attestation, AD-03 ``progress.json`` + ``.tmp`` sweeping, real live-writer
refusal, ascending ``50(NB) -> 60(NB)`` lock discipline with bidirectional
``40 <-> {50, 60}`` guard, and symlink/unreadable fail-closed rejection.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.execution import cleanup as cleanup_mod
from qqtools.plugins.qexp.execution.cleanup import (
    MAX_CLEANUP_FILES_PER_SLICE,
    EvidenceCleanupCoordinator,
    build_cleanup_receipt,
    delete_attempt_evidence_slice,
    verify_attempt_evidence_absent_and_attest,
)
from qqtools.plugins.qexp.execution.errors import ExecutionError
from qqtools.plugins.qexp.execution.evidence import (
    PROGRESS_MAILBOX_FILENAME,
    ExitRecord,
    IntentPendingRecord,
    LaunchAbortedRecord,
    LaunchIntentRecord,
    RegistrationRecord,
    attempt_evidence_dir,
    termination_dir,
    write_exit,
    write_intent_pending,
    write_launch_aborted,
    write_launch_intent,
    write_registration,
)
from qqtools.plugins.qexp.execution.launch_gate import launch_gate_lock_key
from qqtools.plugins.qexp.execution.ports import (
    BlockedOrphanEvidence,
    BlockedWriterActive,
    CleanupDeferredLockBusy,
    CleanupPendingProgress,
    CleanupReadyForAck,
    CompletedTransitionEvent,
    LocalAbsenceAttestation,
    LocalCleanupAckEvidence,
    LocalCleanupIntent,
    TransitionAppliedImmediate,
    TransitionRejectedImmediate,
    TransitionSubmitOutcome,
    TransitionSubmitted,
)
from qqtools.plugins.qexp.execution.process_probe import ProbeVerdict, ProcessProbeResult
from qqtools.plugins.qexp.execution.termination import attempt_control_lock_key, create_or_load_termination_decision
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AttemptId,
    BootId,
    Digest,
    ExpectedRevision,
    FencingToken,
    HostId,
    Incarnation,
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
    effective_capabilities,
)
from qqtools.plugins.qexp.machine import (
    BusyLockYield,
    CensusSnapshot,
    CleanupReceipt,
    IssueCleanupReceipt,
    LocalResponsibilityRecord,
    LocalResponsibilityState,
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
from qqtools.plugins.qexp.storage.errors import LockOrderViolationError
from qqtools.plugins.qexp.storage.locks import LockHierarchy, LockKey, assert_lock_stack_empty
from qqtools.plugins.qexp.storage.store import DurableStore, open_directory_nofollow

REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "src"

_RUNTIME_ID = RuntimeId("a" * 64)
_PROJECT_ID = ProjectId("proj-clean")
_BINDING_GEN = Incarnation("inc-clean-1")
_MACHINE = MachineName("gpu-box-1")
_TASK_ID = TaskId("abcdef012345")
_ATTEMPT_1 = AttemptId(_TASK_ID, 1)
_ATTEMPT_2 = AttemptId(_TASK_ID, 2)
_ACQ_1 = AcquisitionId("acq-clean-1")
_TOKEN = FencingToken(3)
_LAUNCH_ID = LaunchId("b" * 32)
_NONCE = Nonce("c" * 32)
_HOST_ID = HostId("host-clean-1")
_BOOT_ID = BootId("00000000-0000-4000-8000-000000000010")
_PROOF_DIGEST = Digest("d" * 64)
_OP_11 = OperationId("op-task-cleanup-11")
_T0 = "2026-12-20T15:00:00.000000Z"
_T1 = "2026-12-20T15:00:01.000000Z"
_T2 = "2026-12-20T15:00:02.000000Z"
_T3 = "2026-12-20T15:00:03.000000Z"
_LIVE_CAPS = effective_capabilities(PrincipalKind.LIVE_AGENT)


def _absent_probe(_arg: Any) -> ProcessProbeResult:
    return ProcessProbeResult(ProbeVerdict.ABSENT, ReasonRef("execution", "process_absent"), "exited_absent")


def _unknown_probe(_arg: Any) -> ProcessProbeResult:
    return ProcessProbeResult(ProbeVerdict.UNKNOWN, ReasonRef("execution", "probe_unknown"), "unknown")


def _claimant(attempt_id: AttemptId = _ATTEMPT_1) -> LaunchClaimant:
    return LaunchClaimant(
        runtime_id=_RUNTIME_ID,
        project_id=_PROJECT_ID,
        binding_gen=_BINDING_GEN,
        acquisition_id=_ACQ_1,
        attempt_id=attempt_id,
        fencing_token=_TOKEN,
        launch_id=_LAUNCH_ID,
        runner_nonce=_NONCE,
        host_id=_HOST_ID,
        boot_id=_BOOT_ID,
        pid_ns=4026531836,
        wrapper_pid=42424,
        wrapper_start_ticks=12345,
    )


def _identity(pid: int = 42424, ticks: int = 12345) -> ProcessIdentity:
    return ProcessIdentity(
        host_id=_HOST_ID,
        boot_id=_BOOT_ID,
        pid_ns=4026531836,
        wrapper_pid=pid,
        wrapper_start_ticks=ticks,
        process_group_id=pid,
        process_group_start_ticks=ticks,
    )


def _settled_record(
    *,
    state: LocalResponsibilityState = LocalResponsibilityState.SHARED_SETTLED,
    attempt_id: AttemptId = _ATTEMPT_1,
    cleanup_receipt: CleanupReceipt | None = None,
    rev: int = 5,
    process_identity: ProcessIdentity | None = None,
) -> LocalResponsibilityRecord:
    pi = _identity() if process_identity is None else process_identity
    held = state is LocalResponsibilityState.LIVE
    return LocalResponsibilityRecord(
        schema_version=2,
        acquisition_id=_ACQ_1,
        rev=rev,
        state=state,
        capacity_held=held,
        identity=ResponsibilityIdentity(
            runtime_id=_RUNTIME_ID,
            project_id=_PROJECT_ID,
            shared_root="/shared/proj",
            machine_name=_MACHINE,
            binding_generation=_BINDING_GEN,
            task_id=attempt_id.task_id,
            group_name=None,
            attempt_id=attempt_id,
            attempt_number=attempt_id.attempt_number,
            fencing_token=_TOKEN,
        ),
        resources=ResponsibilityResources(
            lane="cpu",
            gpu_ids=None,
            cpu_slots=1,
            admission_role="primary",
            admitted_as_borrow=False,
            borrow_grant_id=None,
            gpu_limit_gpus=None,
            group_worker_set_epoch=None,
            worker_state_epoch=None,
        ),
        send_gate=ResponsibilitySendGate(),
        execution=ResponsibilityExecution(
            launch_id=_LAUNCH_ID,
            launch_claimant=_claimant(attempt_id),
            process_identity=pi,
            process_created_at=_T0,
            evidence_dir_created=True,
            local_exited_at=None if held else _T1,
            local_exit_proof=None if held else {"exit_digest": "e" * 64},
        ),
        settlement=ResponsibilitySettlement()
        if held
        else ResponsibilitySettlement(
            shared_outcome="succeeded",
            shared_proof_kind="terminal_attempt",
            shared_proof_ref="tx-terminal-1",
            shared_proof_digest=_PROOF_DIGEST,
            shared_settled_at=_T1,
        ),
        cleanup_receipt=cleanup_receipt,
        created_at=_T0,
        updated_at=_T1,
    )


def _quiescent_proof(verified_at: str = _T2) -> WritersQuiescentProof:
    return WritersQuiescentProof(
        host_id=_HOST_ID,
        boot_id=_BOOT_ID,
        pgid_absent_verified=True,
        wrapper_absent_verified=True,
        launch_gate_sealed_or_consumed=True,
        verified_at=verified_at,
    )


def _cleanup_intent(*attempt_ids: AttemptId) -> LocalCleanupIntent:
    return LocalCleanupIntent(
        obligation_id=_OP_11,
        task_id=_TASK_ID,
        cleanup_revision=Revision(4),
        required_local_machine=_MACHINE,
        expected_attempt_ids=attempt_ids or (_ATTEMPT_1,),
        shared_proof_kind="task_cleaned_tombstone",
        shared_proof_ref="tx-clean-11",
        shared_proof_digest=_PROOF_DIGEST,
    )


def _populate_full_evidence(
    machine_root: Path,
    locks: LockHierarchy,
    storage: DurableStore,
    attempt_id: AttemptId = _ATTEMPT_1,
) -> Path:
    claimant = _claimant(attempt_id)
    ident = _identity()
    write_intent_pending(
        machine_root,
        IntentPendingRecord(
            task_id=attempt_id.task_id,
            attempt_number=attempt_id.attempt_number,
            claimant=claimant,
            created_at=_T0,
        ),
    )
    write_launch_aborted(
        machine_root,
        LaunchAbortedRecord(
            status="COMPENSATED_CLOSED",
            project_id=_PROJECT_ID,
            task_id=attempt_id.task_id,
            attempt_id=attempt_id,
            acquisition_id=_ACQ_1,
            fencing_token=_TOKEN,
            launch_id=_LAUNCH_ID,
            runner_nonce=_NONCE,
            cause="test_fixture",
            revocation_proof=None,
            sealed_by_instance_id=None,
            created_at=_T0,
        ),
    )
    write_launch_intent(
        machine_root,
        LaunchIntentRecord(
            claimant=claimant,
            task_id=attempt_id.task_id,
            attempt_number=attempt_id.attempt_number,
            assigned_gpus=(),
            is_cpu_only=True,
            command=("python", "-c", "pass"),
            working_directory="/tmp",
            consume_winner_proof={"cell_incarnation": "inc-1", "rev": 1, "tx_id": "tx-1", "commit_nonce": "n-1"},
            created_at=_T0,
        ),
    )
    write_registration(
        machine_root,
        RegistrationRecord(
            project_id=_PROJECT_ID,
            task_id=attempt_id.task_id,
            attempt_id=attempt_id,
            attempt_number=attempt_id.attempt_number,
            acquisition_id=_ACQ_1,
            fencing_token=_TOKEN,
            launch_id=_LAUNCH_ID,
            runner_nonce=_NONCE,
            machine_name=_MACHINE,
            process_identity=ident,
            assigned_gpus=(),
            is_cpu_only=True,
            command=("python", "-c", "pass"),
            working_directory="/tmp",
            process_created_at=_T0,
            created_at=_T0,
        ),
    )
    write_exit(
        machine_root,
        ExitRecord(
            project_id=_PROJECT_ID,
            task_id=attempt_id.task_id,
            attempt_id=attempt_id,
            attempt_number=attempt_id.attempt_number,
            acquisition_id=_ACQ_1,
            fencing_token=_TOKEN,
            launch_id=_LAUNCH_ID,
            runner_nonce=_NONCE,
            process_identity=ident,
            observed_exit_code=0,
            signal=None,
            observed_at=_T1,
        ),
    )
    create_or_load_termination_decision(
        machine_root,
        project_id=_PROJECT_ID,
        binding_gen=_BINDING_GEN,
        acquisition_id=_ACQ_1,
        task_id=attempt_id.task_id,
        attempt_id=attempt_id,
        fencing_token=_TOKEN,
        cause="cause_1",
        process_identity=ident,
        now_utc=_T0,
        locks=locks,
        storage=storage,
    )
    create_or_load_termination_decision(
        machine_root,
        project_id=_PROJECT_ID,
        binding_gen=_BINDING_GEN,
        acquisition_id=_ACQ_1,
        task_id=attempt_id.task_id,
        attempt_id=attempt_id,
        fencing_token=_TOKEN,
        cause="cause_2",
        process_identity=ident,
        now_utc=_T0,
        locks=locks,
        storage=storage,
    )
    ev_dir = attempt_evidence_dir(machine_root, _PROJECT_ID, attempt_id)
    (ev_dir / PROGRESS_MAILBOX_FILENAME).write_text('{"step": 1}', encoding="utf-8")
    (ev_dir / f"{PROGRESS_MAILBOX_FILENAME}.abc.tmp").write_text("partial", encoding="utf-8")
    (ev_dir / f".{PROGRESS_MAILBOX_FILENAME}.{'1' * 32}.tmp").write_text("advisory", encoding="utf-8")
    return ev_dir


class _FakeResponsibilitySink:
    """Durable-backed test ResponsibilitySink verifying zero held local locks during commits."""

    def __init__(
        self,
        ledger_path: Path,
        storage: DurableStore,
        locks: LockHierarchy,
        *,
        async_mode: bool = False,
        initial: Sequence[LocalResponsibilityRecord] = (),
    ) -> None:
        self._path = ledger_path
        self._storage = storage
        self._locks = locks
        self._async_mode = async_mode
        self.submitted: list[ResponsibilityTransition] = []
        self.held_on_submit: list[tuple[tuple[LockKey, str], ...]] = []
        self._records: dict[str, LocalResponsibilityRecord] = {}
        for rec in initial:
            self._records[rec.acquisition_id.value] = rec
        if initial or not self._path.exists():
            self._flush()

    def _flush(self) -> None:
        self._storage.atomic_replace_json(
            self._path,
            {"records": {k: v.to_dict() for k, v in self._records.items()}},
            max_bytes=262_144,
        )

    def reload_from_disk(self) -> None:
        raw = self._storage.read_json_limited(self._path, max_bytes=262_144, record_type="ledger")
        self._records = {key: LocalResponsibilityRecord.from_dict(val) for key, val in raw["records"].items()}

    def read_census(self, *, max_records: int = 4096, blocking: bool = False) -> CensusSnapshot | BusyLockYield:
        raise NotImplementedError

    def iter_responsibilities(self) -> Iterator[LocalResponsibilityRecord]:
        yield from self._records.values()

    def read_responsibility(self, acquisition_id: AcquisitionId) -> LocalResponsibilityRecord | None:
        return self._records.get(acquisition_id.value)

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
        del request_id
        self.held_on_submit.append(self._locks.held_locks())
        assert self._locks.held_locks() == (), f"locks held during submit_transition: {self._locks.held_locks()}"
        self.submitted.append(transition)
        if self._async_mode:
            return TransitionSubmitted(op_id=op_id, acquisition_id=acquisition_id, expected_rev=expected_rev)
        rec = self._records.get(acquisition_id.value)
        if rec is None:
            return TransitionRejectedImmediate(op_id, acquisition_id, ReasonRef("machine", "not_found"))
        assert rec.rev == expected_rev.value.value
        nxt = validate_and_apply_transition(rec, transition, capabilities=capabilities, updated_at=_T2)
        if nxt is None:
            del self._records[acquisition_id.value]
            self._flush()
            return TransitionAppliedImmediate(op_id, RecordUnlinked(acquisition_id, rec.rev))
        self._records[acquisition_id.value] = nxt
        self._flush()
        return TransitionAppliedImmediate(op_id, TransitionApplied(nxt))

    def poll_completed_transitions(self) -> Sequence[CompletedTransitionEvent]:
        return ()


class _RecordingLockHierarchy(LockHierarchy):
    def __init__(self) -> None:
        self.acquisitions: list[tuple[str, int, bool, bool]] = []

    def exclusive(self, key: LockKey, *, blocking: bool = True, create: bool = False) -> Any:
        self.acquisitions.append((key.domain, key.rank, blocking, create))
        return super().exclusive(key, blocking=blocking, create=create)


def _spawn_live_group() -> tuple[subprocess.Popen[str], ProcessIdentity]:
    script = (
        "import json, os, time\n"
        "from qqtools.plugins.qexp.execution.process_probe import current_process_identity_parts\n"
        "host_id, boot_id, pid_ns, pid, ticks = current_process_identity_parts()\n"
        "print(json.dumps({\n"
        "    'host_id': host_id.value, 'boot_id': boot_id.value,\n"
        "    'pid_ns': pid_ns, 'pid': pid, 'pgid': os.getpgrp(), 'ticks': ticks,\n"
        "}), flush=True)\n"
        "while True:\n"
        "    time.sleep(0.2)\n"
    )
    env = dict(os.environ)
    pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(SRC_ROOT) if not pp else f"{SRC_ROOT}:{pp}"
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
        env=env,
    )
    assert proc.stdout is not None
    data = json.loads(proc.stdout.readline())
    ident = ProcessIdentity(
        host_id=HostId(data["host_id"]),
        boot_id=BootId(data["boot_id"]),
        pid_ns=int(data["pid_ns"]),
        wrapper_pid=int(data["pid"]),
        wrapper_start_ticks=int(data["ticks"]),
        process_group_id=int(data["pgid"]),
        process_group_start_ticks=int(data["ticks"]),
    )
    return proc, ident


def _cleanup_proc(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    for stream in (proc.stdout, proc.stderr):
        if stream is not None:
            stream.close()


def _hold_lock_subprocess(machine_root: Path, which: str) -> subprocess.Popen[str]:
    key_fn = "launch_gate_lock_key" if which == "launch_gate" else "attempt_control_lock_key"
    mod = "launch_gate" if which == "launch_gate" else "termination"
    script = (
        "import sys\n"
        "from pathlib import Path\n"
        f"from qqtools.plugins.qexp.execution.{mod} import {key_fn}\n"
        "from qqtools.plugins.qexp.kernel import AttemptId, ProjectId, TaskId\n"
        "from qqtools.plugins.qexp.storage.locks import LockHierarchy\n"
        f"key = {key_fn}(Path(sys.argv[1]), ProjectId('proj-clean'), AttemptId(TaskId('abcdef012345'), 1))\n"
        "with LockHierarchy().exclusive(key, blocking=True, create=True) as acq:\n"
        "    assert acq.acquired\n"
        "    print('LOCKED', flush=True)\n"
        "    sys.stdin.read()\n"
    )
    env = dict(os.environ)
    pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(SRC_ROOT) if not pp else f"{SRC_ROOT}:{pp}"
    proc = subprocess.Popen(
        [sys.executable, "-c", script, str(machine_root)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    assert proc.stdout is not None
    assert proc.stdout.readline().strip() == "LOCKED"
    return proc


def _release_holder(proc: subprocess.Popen[str]) -> None:
    if proc.stdin is not None:
        proc.stdin.close()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
    for stream in (proc.stdout, proc.stderr):
        if stream is not None:
            stream.close()


def test_c1_c2_routine_cleanup_and_sliced_crash_replay(tmp_path: Path) -> None:
    assert MAX_CLEANUP_FILES_PER_SLICE == 8
    storage = DurableStore()
    locks = _RecordingLockHierarchy()
    ev_dir = _populate_full_evidence(tmp_path, locks, storage)
    t_dir = termination_dir(tmp_path, _PROJECT_ID, _ATTEMPT_1)
    assert len(list(t_dir.iterdir())) == 2
    initial_file_count = 10  # 2 term + 3 progress + 5 immutable

    rec = _settled_record()
    ledger_path = tmp_path / "ledger.json"

    # C1 (async sink): IssueCleanupReceipt pending -> ZERO files deleted.
    async_sink = _FakeResponsibilitySink(ledger_path, storage, locks, async_mode=True, initial=[rec])
    async_coord = EvidenceCleanupCoordinator(
        machine_root=tmp_path,
        locks=locks,
        storage=storage,
        responsibilities=async_sink,
        probe_wrapper_fn=_absent_probe,
        probe_pgid_fn=_absent_probe,
        scope_fn=lambda: (_HOST_ID, _BOOT_ID),
    )
    out_async = async_coord.advance_responsibility_cleanup(
        rec, capabilities=_LIVE_CAPS, principal="live_agent", now_utc=_T2
    )
    assert isinstance(out_async, CleanupPendingProgress)
    assert out_async.detail == "issue_cleanup_receipt_pending"
    assert isinstance(async_sink.submitted[-1], IssueCleanupReceipt)
    assert async_sink.submitted[-1].receipt.operation_id is None
    assert sum(1 for p in ev_dir.rglob("*") if p.is_file()) == initial_file_count

    # C1 (sync sink): CLEANUP_RECEIPT_ISSUED persisted -> still ZERO files deleted in same step.
    sink = _FakeResponsibilitySink(ledger_path, storage, locks, initial=[rec])
    coord = EvidenceCleanupCoordinator(
        machine_root=tmp_path,
        locks=locks,
        storage=storage,
        responsibilities=sink,
        probe_wrapper_fn=_absent_probe,
        probe_pgid_fn=_absent_probe,
        scope_fn=lambda: (_HOST_ID, _BOOT_ID),
    )
    out_c1 = coord.advance_responsibility_cleanup(rec, capabilities=_LIVE_CAPS, principal="live_agent", now_utc=_T2)
    assert isinstance(out_c1, CleanupPendingProgress)
    assert out_c1.detail == "cleanup_receipt_issued"
    assert sum(1 for p in ev_dir.rglob("*") if p.is_file()) == initial_file_count
    persisted = sink.read_responsibility(_ACQ_1)
    assert persisted is not None and persisted.state is LocalResponsibilityState.CLEANUP_RECEIPT_ISSUED

    # C2: Partial slice deletion (max_files=2) across restart until rmdir + already_absent.
    slices = []
    # Slice 1 deletes both files in termination/ and removes empty termination/ dir.
    s1 = delete_attempt_evidence_slice(
        tmp_path,
        _PROJECT_ID,
        _ATTEMPT_1,
        locks=locks,
        storage=storage,
        max_files=2,
        probe_wrapper_fn=_absent_probe,
        probe_pgid_fn=_absent_probe,
    )
    slices.append(s1)
    assert s1.status == "in_progress" and s1.deleted_files == 2 and s1.remaining_files == 8
    assert not t_dir.exists()
    assert not s1.dir_removed

    # Restart simulation: brand-new sink + coordinator reading persisted record from disk.
    restarted_sink = _FakeResponsibilitySink(ledger_path, storage, locks)
    restarted_sink.reload_from_disk()
    restarted_rec = restarted_sink.read_responsibility(_ACQ_1)
    assert restarted_rec is not None
    restarted_coord = EvidenceCleanupCoordinator(
        machine_root=tmp_path,
        locks=locks,
        storage=storage,
        responsibilities=restarted_sink,
        probe_wrapper_fn=_absent_probe,
        probe_pgid_fn=_absent_probe,
        scope_fn=lambda: (_HOST_ID, _BOOT_ID),
    )
    for expected_rem in (6, 4, 2):
        step = restarted_coord.advance_responsibility_cleanup(
            restarted_rec, capabilities=_LIVE_CAPS, principal="live_agent", now_utc=_T3, max_files=2
        )
        assert isinstance(step, CleanupPendingProgress)
        assert step.detail == f"evidence_delete_in_progress:{expected_rem}"
        assert restarted_sink.read_responsibility(_ACQ_1) is not None

    # Final slice removes last 2 immutable files, rmdir(attempt_dir), fsync(parent), and retires responsibility.
    final_step = restarted_coord.advance_responsibility_cleanup(
        restarted_rec, capabilities=_LIVE_CAPS, principal="live_agent", now_utc=_T3, max_files=2
    )
    assert isinstance(final_step, CleanupPendingProgress)
    assert final_step.detail == "retired"
    assert final_step.remaining_acquisition_ids == ()
    assert not ev_dir.exists()
    assert ev_dir.parent.exists()
    assert restarted_sink.read_responsibility(_ACQ_1) is None
    assert isinstance(restarted_sink.submitted[-1], RetireResponsibility)

    # Idempotent delete after directory gone reports already_absent.
    again = delete_attempt_evidence_slice(
        tmp_path,
        _PROJECT_ID,
        _ATTEMPT_1,
        locks=locks,
        storage=storage,
        probe_wrapper_fn=_absent_probe,
        probe_pgid_fn=_absent_probe,
    )
    assert again.status == "already_absent" and again.deleted_files == 0 and again.remaining_files == 0
    assert_lock_stack_empty()


def test_c3_c4_obligation_ack_before_retire_and_replay_digest(tmp_path: Path) -> None:
    storage = DurableStore()
    locks = LockHierarchy()
    ev_dir = _populate_full_evidence(tmp_path, locks, storage)
    rec = _settled_record()
    intent = _cleanup_intent(_ATTEMPT_1)
    ledger_path = tmp_path / "ledger_obl.json"
    sink = _FakeResponsibilitySink(ledger_path, storage, locks, initial=[rec])
    coord = EvidenceCleanupCoordinator(
        machine_root=tmp_path,
        locks=locks,
        storage=storage,
        responsibilities=sink,
        probe_wrapper_fn=_absent_probe,
        probe_pgid_fn=_absent_probe,
        scope_fn=lambda: (_HOST_ID, _BOOT_ID),
    )

    # Step 1: Issues durable CleanupReceipt with operation_id=_OP_11, deletes 0 files.
    s1 = coord.advance_local_cleanup_intent(
        _PROJECT_ID,
        intent,
        runtime_id=_RUNTIME_ID,
        binding_generation=_BINDING_GEN,
        capabilities=_LIVE_CAPS,
        principal="live_agent",
        now_utc=_T2,
        cold_census_complete=True,
        shared_ack_committed=False,
    )
    assert isinstance(s1, CleanupPendingProgress)
    assert ev_dir.exists()
    issued_rec = sink.read_responsibility(_ACQ_1)
    assert issued_rec is not None and issued_rec.cleanup_receipt is not None
    expected_id = issued_rec.cleanup_receipt.receipt_id
    expected_digest = issued_rec.cleanup_receipt.digest()
    assert issued_rec.cleanup_receipt.operation_id == _OP_11

    # C3: Deletes all evidence (first 8, then last 2), emits CleanupReadyForAck WITHOUT retiring.
    s2 = coord.advance_local_cleanup_intent(
        _PROJECT_ID,
        intent,
        runtime_id=_RUNTIME_ID,
        binding_generation=_BINDING_GEN,
        capabilities=_LIVE_CAPS,
        principal="live_agent",
        now_utc=_T2,
        cold_census_complete=True,
        shared_ack_committed=False,
        max_files=8,
    )
    assert isinstance(s2, CleanupPendingProgress)
    assert s2.detail == "evidence_delete_in_progress:2"

    s3 = coord.advance_local_cleanup_intent(
        _PROJECT_ID,
        intent,
        runtime_id=_RUNTIME_ID,
        binding_generation=_BINDING_GEN,
        capabilities=_LIVE_CAPS,
        principal="live_agent",
        now_utc=_T2,
        cold_census_complete=True,
        shared_ack_committed=False,
        max_files=8,
    )
    assert isinstance(s3, CleanupReadyForAck)
    assert isinstance(s3.evidence, LocalCleanupAckEvidence)
    assert s3.evidence.obligation_id == _OP_11
    assert s3.evidence.receipt_id == expected_id
    assert s3.evidence.receipt_digest == expected_digest
    assert s3.evidence.cleaned_acquisition_ids == (_ACQ_1,)
    assert s3.evidence.verified_attempt_ids == (_ATTEMPT_1,)
    assert not ev_dir.exists()
    # Responsibility MUST still be persisted in CLEANUP_RECEIPT_ISSUED before #11 ack!
    still_present = sink.read_responsibility(_ACQ_1)
    assert still_present is not None and still_present.state is LocalResponsibilityState.CLEANUP_RECEIPT_ISSUED

    # Crash C3 replay after restart with different timestamp yields IDENTICAL receipt_id & receipt_digest.
    replayed_sink = _FakeResponsibilitySink(ledger_path, storage, locks)
    replayed_sink.reload_from_disk()
    replayed_coord = EvidenceCleanupCoordinator(
        machine_root=tmp_path,
        locks=locks,
        storage=storage,
        responsibilities=replayed_sink,
        probe_wrapper_fn=_absent_probe,
        probe_pgid_fn=_absent_probe,
        scope_fn=lambda: (_HOST_ID, _BOOT_ID),
    )
    replayed = replayed_coord.advance_local_cleanup_intent(
        _PROJECT_ID,
        intent,
        runtime_id=_RUNTIME_ID,
        binding_generation=_BINDING_GEN,
        capabilities=_LIVE_CAPS,
        principal="live_agent",
        now_utc=_T3,
        cold_census_complete=True,
        shared_ack_committed=False,
    )
    assert isinstance(replayed, CleanupReadyForAck)
    assert isinstance(replayed.evidence, LocalCleanupAckEvidence)
    assert replayed.evidence.receipt_id == expected_id
    assert replayed.evidence.receipt_digest == expected_digest
    assert replayed_sink.read_responsibility(_ACQ_1) is not None

    # C4: Once #11 ack is committed, RetireResponsibility(receipt_id, receipt_digest) unlinks record.
    retired = replayed_coord.advance_local_cleanup_intent(
        _PROJECT_ID,
        intent,
        runtime_id=_RUNTIME_ID,
        binding_generation=_BINDING_GEN,
        capabilities=_LIVE_CAPS,
        principal="live_agent",
        now_utc=_T3,
        cold_census_complete=True,
        shared_ack_committed=True,
    )
    assert isinstance(retired, CleanupPendingProgress)
    assert retired.detail == "retired"
    assert retired.remaining_acquisition_ids == ()
    assert replayed_sink.read_responsibility(_ACQ_1) is None
    assert replayed_sink.submitted == [RetireResponsibility(expected_id, expected_digest)]

    # Replaying after retirement falls through cleanly to C5 absence attestation.
    post_retire = replayed_coord.advance_local_cleanup_intent(
        _PROJECT_ID,
        intent,
        runtime_id=_RUNTIME_ID,
        binding_generation=_BINDING_GEN,
        capabilities=_LIVE_CAPS,
        principal="live_agent",
        now_utc=_T3,
        cold_census_complete=True,
        shared_ack_committed=True,
    )
    assert isinstance(post_retire, CleanupReadyForAck)
    assert isinstance(post_retire.evidence, LocalCleanupAckEvidence)
    assert post_retire.evidence.proof_kind == "verified_no_local_residue"
    assert_lock_stack_empty()


def test_c5_absence_attestation_and_fail_closed_blockers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    storage = DurableStore()
    locks = LockHierarchy()

    # Happy path: cold_census_complete=True and evidence absent.
    attested = verify_attempt_evidence_absent_and_attest(
        tmp_path,
        runtime_id=_RUNTIME_ID,
        binding_generation=_BINDING_GEN,
        project_id=_PROJECT_ID,
        task_id=_TASK_ID,
        expected_attempt_ids=(_ATTEMPT_2, _ATTEMPT_1),
        cold_census_complete=True,
        receipt_id="abs-receipt-1",
        locks=locks,
        storage=storage,
    )
    assert isinstance(attested, LocalAbsenceAttestation)
    assert attested.proof_kind == "verified_no_local_residue"
    assert attested.cold_census_verified is True
    assert attested.verified_attempt_ids == (_ATTEMPT_1, _ATTEMPT_2)
    assert re.fullmatch(r"[0-9a-f]{64}", attested.receipt_digest.value) is not None
    ack = attested.to_ack_evidence(
        obligation_id=_OP_11,
        project_id=_PROJECT_ID,
        task_id=_TASK_ID,
        cleanup_revision=Revision(2),
        machine_name=_MACHINE,
        completed_at=_T2,
    )
    assert ack.receipt_digest == attested.receipt_digest
    assert ack.cleaned_acquisition_ids == ()

    # Fail-closed: cold_census_complete=False.
    incomplete = verify_attempt_evidence_absent_and_attest(
        tmp_path,
        runtime_id=_RUNTIME_ID,
        binding_generation=_BINDING_GEN,
        project_id=_PROJECT_ID,
        task_id=_TASK_ID,
        expected_attempt_ids=(_ATTEMPT_1,),
        cold_census_complete=False,
        receipt_id="abs-receipt-2",
        locks=locks,
        storage=storage,
    )
    assert isinstance(incomplete, BlockedOrphanEvidence)
    assert incomplete.attempt_ids == (_ATTEMPT_1,)

    # Fail-closed: orphan evidence directory (even empty or with orphan file) is never deleted.
    orphan_dir = attempt_evidence_dir(tmp_path, _PROJECT_ID, _ATTEMPT_1)
    orphan_dir.mkdir(parents=True)
    assert isinstance(
        verify_attempt_evidence_absent_and_attest(
            tmp_path,
            runtime_id=_RUNTIME_ID,
            binding_generation=_BINDING_GEN,
            project_id=_PROJECT_ID,
            task_id=_TASK_ID,
            expected_attempt_ids=(_ATTEMPT_1,),
            cold_census_complete=True,
            receipt_id="abs-receipt-3",
            locks=locks,
            storage=storage,
        ),
        BlockedOrphanEvidence,
    )
    orphan_file = orphan_dir / "intent_pending.json"
    orphan_file.write_text("{}", encoding="utf-8")
    blocked_file = verify_attempt_evidence_absent_and_attest(
        tmp_path,
        runtime_id=_RUNTIME_ID,
        binding_generation=_BINDING_GEN,
        project_id=_PROJECT_ID,
        task_id=_TASK_ID,
        expected_attempt_ids=(_ATTEMPT_1,),
        cold_census_complete=True,
        receipt_id="abs-receipt-4",
        locks=locks,
        storage=storage,
    )
    assert isinstance(blocked_file, BlockedOrphanEvidence)
    assert orphan_file.exists()

    # Fail-closed: unreadable directory (PermissionError, deterministic even under root).
    real_open_dir = open_directory_nofollow

    @contextmanager
    def _deny_open(path: Path, *, require_private: bool = False) -> Iterator[int]:
        if path == orphan_dir:
            raise PermissionError(13, "Permission denied", str(path))
        with real_open_dir(path, require_private=require_private) as fd:
            yield fd

    monkeypatch.setattr(cleanup_mod.store, "open_directory_nofollow", _deny_open)
    unreadable = verify_attempt_evidence_absent_and_attest(
        tmp_path,
        runtime_id=_RUNTIME_ID,
        binding_generation=_BINDING_GEN,
        project_id=_PROJECT_ID,
        task_id=_TASK_ID,
        expected_attempt_ids=(_ATTEMPT_1,),
        cold_census_complete=True,
        receipt_id="abs-receipt-5",
        locks=locks,
        storage=storage,
    )
    assert isinstance(unreadable, BlockedOrphanEvidence)
    # Mixed task: matching A1 is CLEANUP_RECEIPT_ISSUED while uncovered A2 has an orphan dir -> fail closed.
    rcpt = build_cleanup_receipt(
        _settled_record(attempt_id=_ATTEMPT_1),
        receipt_id="rcpt-mixed-1",
        issued_at=_T2,
        issued_by_principal="live_agent",
        writers_quiescent_proof=_quiescent_proof(),
        operation_id=_OP_11,
    )
    mixed_rec = _settled_record(
        state=LocalResponsibilityState.CLEANUP_RECEIPT_ISSUED,
        attempt_id=_ATTEMPT_1,
        cleanup_receipt=rcpt,
    )
    orphan_a2 = attempt_evidence_dir(tmp_path, _PROJECT_ID, _ATTEMPT_2)
    orphan_a2.mkdir(parents=True)
    mixed_sink = _FakeResponsibilitySink(tmp_path / "ledger_mixed.json", storage, locks, initial=[mixed_rec])
    mixed_coord = EvidenceCleanupCoordinator(
        machine_root=tmp_path,
        locks=locks,
        storage=storage,
        responsibilities=mixed_sink,
        probe_wrapper_fn=_absent_probe,
        probe_pgid_fn=_absent_probe,
        scope_fn=lambda: (_HOST_ID, _BOOT_ID),
    )
    mixed_out = mixed_coord.advance_local_cleanup_intent(
        _PROJECT_ID,
        _cleanup_intent(_ATTEMPT_1, _ATTEMPT_2),
        runtime_id=_RUNTIME_ID,
        binding_generation=_BINDING_GEN,
        capabilities=_LIVE_CAPS,
        principal="live_agent",
        now_utc=_T2,
        cold_census_complete=True,
        shared_ack_committed=False,
    )
    assert isinstance(mixed_out, BlockedOrphanEvidence)
    assert mixed_out.attempt_ids == (_ATTEMPT_2,)
    assert_lock_stack_empty()


def test_build_cleanup_receipt_guards(tmp_path: Path) -> None:
    settled = _settled_record()
    proof = _quiescent_proof()
    built = build_cleanup_receipt(
        settled,
        receipt_id="rcpt-valid-1",
        issued_at=_T2,
        issued_by_principal="live_agent",
        writers_quiescent_proof=proof,
    )
    assert built.schema_version == 2
    assert built.receipt_id == "rcpt-valid-1"

    with pytest.raises(ExecutionError, match="SHARED_SETTLED"):
        build_cleanup_receipt(
            _settled_record(state=LocalResponsibilityState.LIVE),
            receipt_id="rcpt-bad-1",
            issued_at=_T2,
            issued_by_principal="live_agent",
            writers_quiescent_proof=proof,
        )
    with pytest.raises(ExecutionError, match="is_quiescent"):
        build_cleanup_receipt(
            settled,
            receipt_id="rcpt-bad-2",
            issued_at=_T2,
            issued_by_principal="live_agent",
            writers_quiescent_proof=WritersQuiescentProof(
                host_id=_HOST_ID,
                boot_id=_BOOT_ID,
                pgid_absent_verified=True,
                wrapper_absent_verified=False,
                launch_gate_sealed_or_consumed=True,
                verified_at=_T2,
            ),
        )
    # Unsealed intent_pending.json without launch_aborted/intent/registration fails closed.
    write_intent_pending(
        tmp_path,
        IntentPendingRecord(
            task_id=_TASK_ID,
            attempt_number=1,
            claimant=_claimant(),
            created_at=_T0,
        ),
    )
    with pytest.raises(ExecutionError, match="writer quiescence"):
        build_cleanup_receipt(
            settled,
            receipt_id="rcpt-bad-3",
            issued_at=_T2,
            issued_by_principal="live_agent",
            writers_quiescent_proof=proof,
            machine_root=tmp_path,
            probe_wrapper_fn=_absent_probe,
            probe_pgid_fn=_absent_probe,
        )


def test_active_writer_live_child_blocks_deletion(tmp_path: Path) -> None:
    storage = DurableStore()
    locks = LockHierarchy()
    proc, ident = _spawn_live_group()
    try:
        write_registration(
            tmp_path,
            RegistrationRecord(
                project_id=_PROJECT_ID,
                task_id=_TASK_ID,
                attempt_id=_ATTEMPT_1,
                attempt_number=1,
                acquisition_id=_ACQ_1,
                fencing_token=_TOKEN,
                launch_id=_LAUNCH_ID,
                runner_nonce=_NONCE,
                machine_name=_MACHINE,
                process_identity=ident,
                assigned_gpus=(),
                is_cpu_only=True,
                command=("python", "-c", "pass"),
                working_directory="/tmp",
                process_created_at=_T0,
                created_at=_T0,
            ),
        )
        ev_dir = attempt_evidence_dir(tmp_path, _PROJECT_ID, _ATTEMPT_1)
        mailbox = ev_dir / PROGRESS_MAILBOX_FILENAME
        mailbox.write_text('{"alive": true}', encoding="utf-8")

        blocked = delete_attempt_evidence_slice(
            tmp_path,
            _PROJECT_ID,
            _ATTEMPT_1,
            locks=locks,
            storage=storage,
        )
        assert blocked.status == "blocked_writer_active"
        assert blocked.deleted_files == 0
        assert (ev_dir / "registration.json").exists()
        assert mailbox.exists()

        # Unknown probe also fails closed without deleting anything.
        unknown = delete_attempt_evidence_slice(
            tmp_path,
            _PROJECT_ID,
            _ATTEMPT_1,
            locks=locks,
            storage=storage,
            probe_wrapper_fn=_unknown_probe,
            probe_pgid_fn=_unknown_probe,
        )
        assert unknown.status == "blocked_writer_active"
        assert unknown.deleted_files == 0
    finally:
        _cleanup_proc(proc)

    deleted = delete_attempt_evidence_slice(
        tmp_path,
        _PROJECT_ID,
        _ATTEMPT_1,
        locks=locks,
        storage=storage,
    )
    assert deleted.status == "deleted" and deleted.dir_removed is True
    assert not attempt_evidence_dir(tmp_path, _PROJECT_ID, _ATTEMPT_1).exists()
    assert_lock_stack_empty()


def test_lock_hierarchy_order_contention_and_rank40_guard(tmp_path: Path) -> None:
    storage = DurableStore()
    locks = _RecordingLockHierarchy()

    # Verify ascending 50(NB) -> 60(NB).
    out = delete_attempt_evidence_slice(tmp_path, _PROJECT_ID, _ATTEMPT_1, locks=locks, storage=storage)
    assert out.status == "already_absent"
    assert locks.acquisitions == [("local", 50, False, True), ("local", 60, False, True)]

    # Cross-process contention on rank 50 and rank 60 returns deferred_lock_busy immediately.
    for which in ("launch_gate", "attempt_control"):
        holder = _hold_lock_subprocess(tmp_path, which)
        try:
            del_out = delete_attempt_evidence_slice(
                tmp_path, _PROJECT_ID, _ATTEMPT_1, locks=locks, storage=storage, blocking=False
            )
            assert del_out.status == "deferred_lock_busy"
            assert del_out.reason is not None and which in del_out.reason.code

            att_out = verify_attempt_evidence_absent_and_attest(
                tmp_path,
                runtime_id=_RUNTIME_ID,
                binding_generation=_BINDING_GEN,
                project_id=_PROJECT_ID,
                task_id=_TASK_ID,
                expected_attempt_ids=(_ATTEMPT_1,),
                cold_census_complete=True,
                receipt_id="abs-busy",
                locks=locks,
                storage=storage,
                blocking=False,
            )
            assert isinstance(att_out, CleanupDeferredLockBusy)
            assert att_out.lock_name == which
        finally:
            _release_holder(holder)

    # Bidirectional 40 <-> {50, 60} guard rejects holding local rank 40.
    rank40_key = LockKey("local", 40, tmp_path / "locks" / "local_admission.lock")
    with locks.exclusive(rank40_key, blocking=True, create=True) as acq:
        assert acq.acquired
        with pytest.raises(LockOrderViolationError):
            delete_attempt_evidence_slice(tmp_path, _PROJECT_ID, _ATTEMPT_1, locks=locks, storage=storage)
        with pytest.raises(LockOrderViolationError):
            verify_attempt_evidence_absent_and_attest(
                tmp_path,
                runtime_id=_RUNTIME_ID,
                binding_generation=_BINDING_GEN,
                project_id=_PROJECT_ID,
                task_id=_TASK_ID,
                expected_attempt_ids=(_ATTEMPT_1,),
                cold_census_complete=True,
                receipt_id="abs-rank40",
                locks=locks,
                storage=storage,
            )
    assert launch_gate_lock_key(tmp_path, _PROJECT_ID, _ATTEMPT_1).rank == 50
    assert attempt_control_lock_key(tmp_path, _PROJECT_ID, _ATTEMPT_1).rank == 60
    assert_lock_stack_empty()


def test_symlinks_and_unexpected_entries_rejected_fail_closed(tmp_path: Path) -> None:
    storage = DurableStore()
    locks = LockHierarchy()
    sentinel = tmp_path / "external_sentinel.txt"
    sentinel.write_text("do-not-delete", encoding="utf-8")

    # Symlink entry inside attempt_dir rejected without following or deleting anything.
    ev_dir = attempt_evidence_dir(tmp_path, _PROJECT_ID, _ATTEMPT_1)
    ev_dir.mkdir(parents=True)
    mailbox = ev_dir / PROGRESS_MAILBOX_FILENAME
    mailbox.write_text("{}", encoding="utf-8")
    sym = ev_dir / "link.json"
    os.symlink(sentinel, sym)
    blocked = delete_attempt_evidence_slice(tmp_path, _PROJECT_ID, _ATTEMPT_1, locks=locks, storage=storage)
    assert blocked.status == "blocked_corrupt"
    assert blocked.deleted_files == 0
    assert sentinel.read_text(encoding="utf-8") == "do-not-delete"
    assert mailbox.exists()
    sym.unlink()

    # Symlink inside termination/ rejected without deleting anything.
    t_dir = termination_dir(tmp_path, _PROJECT_ID, _ATTEMPT_1)
    t_dir.mkdir()
    sym_term = t_dir / f"term-{'a' * 48}.json"
    os.symlink(sentinel, sym_term)
    blocked_term = delete_attempt_evidence_slice(tmp_path, _PROJECT_ID, _ATTEMPT_1, locks=locks, storage=storage)
    assert blocked_term.status == "blocked_corrupt"
    assert blocked_term.deleted_files == 0
    assert sentinel.exists()
    sym_term.unlink()
    t_dir.rmdir()

    # Unrecognized regular file rejected fail-closed.
    rogue = ev_dir / "unexpected.tmp"
    rogue.write_text("x", encoding="utf-8")
    blocked_rogue = delete_attempt_evidence_slice(tmp_path, _PROJECT_ID, _ATTEMPT_1, locks=locks, storage=storage)
    assert blocked_rogue.status == "blocked_corrupt"
    assert blocked_rogue.deleted_files == 0
    rogue.unlink()
    mailbox.unlink()
    ev_dir.rmdir()

    # Symlinked attempt_dir itself rejected in both delete and attest.
    ext_dir = tmp_path / "external_dir"
    ext_dir.mkdir()
    os.symlink(ext_dir, ev_dir)
    assert (
        delete_attempt_evidence_slice(tmp_path, _PROJECT_ID, _ATTEMPT_1, locks=locks, storage=storage).status
        == "blocked_corrupt"
    )
    assert isinstance(
        verify_attempt_evidence_absent_and_attest(
            tmp_path,
            runtime_id=_RUNTIME_ID,
            binding_generation=_BINDING_GEN,
            project_id=_PROJECT_ID,
            task_id=_TASK_ID,
            expected_attempt_ids=(_ATTEMPT_1,),
            cold_census_complete=True,
            receipt_id="abs-sym",
            locks=locks,
            storage=storage,
        ),
        BlockedOrphanEvidence,
    )
    assert ext_dir.exists()
    assert_lock_stack_empty()
