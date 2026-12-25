"""Integration tests for Wave 2 Card G2-AG02 (progress_mailbox.py + sync_adapter.py).

Covers:
- P0-C8 P1-P6 (monotonic sequence, restart monotonicity, fair batch rotation limit=4,
  per-attempt error isolation for symlink/>16 KiB/corrupt JSON, int64 overflow latch +
  PROGRESS_SEQ_OVERFLOW fault + forget_attempt, and real python -I subprocess isolation)
- All 17 methods across AgentExecutionSyncSink (9), AgentResponsibilitySink (5),
  and AgentDiagnosticSink (3), including frozen 12-family OperationContract checks,
  pinned 10<->6 LocalCleanupAckEvidence conversion & fail-closed rejection, and
  stale_completion interception on generation mismatch.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.agent.local_lanes import LocalCommitCompletion, LocalCommitKind, LocalCommitLane
from qqtools.plugins.qexp.agent.progress_mailbox import (
    MAX_SIGNED_INT64,
    PROGRESS_BATCH_LIMIT,
    PROGRESS_MAILBOX_READ_MAX_BYTES,
    PROGRESS_MAILBOX_SDK_MAX_BYTES,
    PROGRESS_SEQ_STRIDE,
    LiveAttemptRef,
    ProgressMailboxReader,
    compute_progress_seq,
)
from qqtools.plugins.qexp.agent.state import IdleCommitKey
from qqtools.plugins.qexp.agent.sync_adapter import (
    AgentDiagnosticSink,
    AgentExecutionSyncSink,
    AgentResponsibilitySink,
    BindingContext,
    build_pinned_cleanup_ack_payload,
    extract_pinned_cleanup_ack_evidence,
    to_wire_cleanup_ack_evidence,
)
from qqtools.plugins.qexp.agent.telemetry import AgentReasonCode, FaultStore, agent_reason
from qqtools.plugins.qexp.execution import AttemptSupervisor, EvidenceCleanupCoordinator
from qqtools.plugins.qexp.execution import ports as exec_ports
from qqtools.plugins.qexp.isolation import (
    OPERATION_CONTRACTS,
    AdvanceObligationStepRequestPayload,
    BindingKey,
    CommitTerminalAttemptRequestPayload,
    CommitTerminationSignalRequestPayload,
    ObserveScopeStateRequestPayload,
    ObserveScopeStateResponsePayload,
    OperationKind,
    PortEvent,
    PortRequest,
    ReconcileTxRequestPayload,
    SyncRunningAttemptRequestPayload,
    validate_port_request,
)
from qqtools.plugins.qexp.isolation import LocalCleanupAckEvidence as WireCleanupAck
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AttemptId,
    AuthorityStatus,
    BootId,
    Digest,
    EffectStatus,
    Epoch,
    ExpectedRevision,
    FencingToken,
    Generation,
    HostId,
    Incarnation,
    InstanceId,
    LaunchId,
    MachineName,
    OperationId,
    PrincipalCapabilities,
    ProcessIdentity,
    ProjectId,
    ProofVerdict,
    ReasonRef,
    RequestId,
    Revision,
    RuntimeId,
    TaskId,
    TxDecisionStatus,
    TxId,
    TxSubjectKind,
    ValidationError,
    WorkBudget,
    WorkBudgetPolicy,
)
from qqtools.plugins.qexp.machine import (
    AgentLifecycleStore,
    BusyLockYield,
    CapacityLedger,
    CensusSnapshot,
    IdleInstanceId,
    MachinePaths,
    MarkClaimCommitted,
    MarkClaimProvenNoEffect,
    MarkLaunchAuthorized,
    MarkLaunchPending,
    MarkLive,
    ProvisionalReserveRequest,
    RecordUnlinked,
    ReservedProvisional,
    SendGateCommitted,
)
from qqtools.plugins.qexp.machine.capacity import LocalAdmissionLockRank
from qqtools.plugins.qexp.storage import DurableStore, LockHierarchy, LockKey, os_env
from qqtools.plugins.qexp.storage.codec import canonical_json_bytes

RUNTIME_ID = RuntimeId("0195a3b4c5d67890abcdef1234567890" * 2)
INSTANCE_A = InstanceId("a1b2c3d4e5f60718293a4b5c6d7e8f90")
INSTANCE_B = InstanceId("b1b2c3d4e5f60718293a4b5c6d7e8f90")
BINDING_GEN = Incarnation("0195f1e2d3c4b5a69788796a5b4c3d2e")
PROJ_A = ProjectId("proj-alpha")
MACHINE_A = MachineName("node-a")
EPOCH_1 = Epoch(1)
EPOCH_2 = Epoch(2)
DIGEST_1 = Digest("d" * 64)
DIGEST_2 = Digest("e" * 64)
NOW_UTC = "2026-12-21T21:00:00Z"

LIVE_AGENT_LOCAL_CAP = (
    PrincipalCapabilities.MUTATE_CAPACITY
    | PrincipalCapabilities.SEND_SIGNAL
    | PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP
    | PrincipalCapabilities.CLEANUP_RECEIPT
)


def _budget() -> WorkBudget:
    return WorkBudget(
        WorkBudgetPolicy(items_limit=64, operations_limit=64, soft_deadline_ms=5_000), clock_ns=time.monotonic_ns
    )


def _make_ref(tmp_path: Path, idx: int) -> LiveAttemptRef:
    task_id = TaskId(f"000000000{idx:03d}")
    attempt_id = AttemptId(task_id, 1)
    mailbox = tmp_path / "evidence" / PROJ_A.value / attempt_id.value / "progress.json"
    return LiveAttemptRef(
        project_id=PROJ_A,
        task_id=task_id,
        attempt_id=attempt_id,
        fencing_token=FencingToken(idx + 1),
        mailbox_path=mailbox,
    )


def _write_mailbox(path: Path, payload: dict[str, Any] | bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, bytes):
        path.write_bytes(payload)
    else:
        path.write_bytes(canonical_json_bytes(payload, record_type="progress_mailbox_v3"))


class _FakeProjectPort:
    def __init__(self) -> None:
        self.submitted: list[PortRequest[Any]] = []
        self.events: list[PortEvent[Any]] = []

    def submit(self, request: PortRequest[Any], *, gate_token: Any = None) -> Any:
        # Validate every emitted request against the frozen 12-family OPERATION_CONTRACTS.
        assert request.operation_kind in OPERATION_CONTRACTS
        validate_port_request(request, contract=OPERATION_CONTRACTS[request.operation_kind])
        self.submitted.append(request)
        return None

    def poll(self, *, now_mono: float | None = None, max_events: int = 64) -> tuple[PortEvent[Any], ...]:
        batch = tuple(self.events[:max_events])
        del self.events[:max_events]
        return batch


def _make_binding_context() -> BindingContext:
    return BindingContext(
        binding_key=BindingKey(RUNTIME_ID, PROJ_A, BINDING_GEN),
        canonical_shared_root="/mnt/shared/.qexp",
        registry_revision=Revision(5),
        binding_enabled=True,
    )


def _make_ledger(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[MachinePaths, CapacityLedger]:
    def _fake_classify(path: str | Path, *, mountinfo_text: str | None = None) -> os_env.MountClassification:
        return os_env.MountClassification(fstype="ext4", mount_point="/", locality="local_persistent", is_overlay=False)

    monkeypatch.setattr(os_env, "classify_filesystem_mount", _fake_classify)
    paths = MachinePaths.resolve(tmp_path / "rt")
    ledger = CapacityLedger(paths, runtime_id=RUNTIME_ID)
    ledger.run_cold_start_census()
    AgentLifecycleStore(paths).initialize_fresh(runtime_id=RUNTIME_ID, registry_revision=Revision(0), now_iso=NOW_UTC)
    ledger.initialize_preemptible_lease_slot(capabilities=LIVE_AGENT_LOCAL_CAP)
    return paths, ledger


# ---------------------------------------------------------------------------
# P0-C8: ProgressMailboxReader P1-P6
# ---------------------------------------------------------------------------


def _v3_payload(local_seq: int, *, step: int | None = None) -> dict[str, Any]:
    metrics = {} if step is None else {"step": step}
    return {
        "protocol_version": 3,
        "update_id": f"u-{local_seq}",
        "local_seq": local_seq,
        "activity": {"stage": "train", "current": local_seq, "total": 1000, "unit": "step", "message": None},
        "overall": None,
        "metrics": metrics,
        "completeness": {"complete": True, "omitted_metrics": 0, "reasons": []},
    }


def test_p1_monotonic_progress_seq_emission_and_dedup(tmp_path: Path) -> None:
    assert PROGRESS_SEQ_STRIDE == 1_000_000_000
    assert MAX_SIGNED_INT64 == (1 << 63) - 1
    assert PROGRESS_MAILBOX_SDK_MAX_BYTES == 8_192
    assert PROGRESS_MAILBOX_READ_MAX_BYTES == 8_192
    assert PROGRESS_BATCH_LIMIT == 4

    ref = _make_ref(tmp_path, 1)
    assert ref.mailbox_path is not None
    reader = ProgressMailboxReader(startup_sequence=3, clock=lambda: NOW_UTC)

    _write_mailbox(ref.mailbox_path, _v3_payload(10, step=1))
    batch1 = reader.poll_batch([ref])
    assert len(batch1) == 1
    assert batch1[0].progress_seq == 3 * PROGRESS_SEQ_STRIDE + 10
    assert batch1[0].local_seq == 10
    assert batch1[0].observed_at == NOW_UTC
    assert batch1[0].payload["metrics"]["step"] == 1
    with pytest.raises(TypeError):
        batch1[0].payload["metrics"] = {}  # type: ignore[index]

    # Duplicate and regressed local_seq within same reader lifetime are suppressed.
    assert reader.poll_batch([ref]) == ()
    _write_mailbox(ref.mailbox_path, _v3_payload(5, step=0))
    assert reader.poll_batch([ref]) == ()

    # Strictly higher local_seq emits cleanly.
    _write_mailbox(ref.mailbox_path, _v3_payload(11, step=2))
    batch2 = reader.poll_batch([ref])
    assert len(batch2) == 1
    assert batch2[0].progress_seq == 3 * PROGRESS_SEQ_STRIDE + 11


def test_p2_restart_startup_sequence_suppresses_local_seq_regression(tmp_path: Path) -> None:
    ref = _make_ref(tmp_path, 2)
    assert ref.mailbox_path is not None
    assert compute_progress_seq(6, 1) > compute_progress_seq(5, 999)  # type: ignore[operator]

    r1 = ProgressMailboxReader(startup_sequence=5, clock=lambda: NOW_UTC)
    _write_mailbox(ref.mailbox_path, _v3_payload(999))
    first = r1.poll_batch([ref])
    assert len(first) == 1

    # Simulated Agent restart with startup_sequence + 1 and reset local_seq = 1.
    r2 = ProgressMailboxReader(startup_sequence=6, clock=lambda: NOW_UTC)
    _write_mailbox(ref.mailbox_path, _v3_payload(1))
    second = r2.poll_batch([ref])
    assert len(second) == 1
    assert second[0].progress_seq > first[0].progress_seq


def test_p3_fair_round_robin_capped_at_four_per_tick(tmp_path: Path) -> None:
    refs = [_make_ref(tmp_path, i) for i in range(10)]
    for i, ref in enumerate(refs):
        assert ref.mailbox_path is not None
        _write_mailbox(ref.mailbox_path, _v3_payload(i + 1))

    reader = ProgressMailboxReader(startup_sequence=1, clock=lambda: NOW_UTC)
    seen: set[str] = set()

    # Even if caller asks for limit=10, reader strictly caps per-tick batch at 4.
    b1 = reader.poll_batch(refs, limit=10)
    b2 = reader.poll_batch(refs, limit=10)
    b3 = reader.poll_batch(refs, limit=10)
    assert len(b1) == 4
    assert len(b2) == 4
    # Attempts 0 and 1 already emitted the same local_seq in b1, so wraparound dedups them.
    assert len(b3) == 2
    for batch in (b1, b2, b3):
        seen.update(sample.attempt_id.value for sample in batch)
    assert seen == {r.attempt_id.value for r in refs}


def test_p4_error_isolation_symlink_oversized_corrupt_missing(tmp_path: Path) -> None:
    r_sym = _make_ref(tmp_path, 0)
    r_big = _make_ref(tmp_path, 1)
    r_bad = _make_ref(tmp_path, 2)
    r_ok = _make_ref(tmp_path, 3)
    assert r_sym.mailbox_path and r_big.mailbox_path and r_bad.mailbox_path and r_ok.mailbox_path

    # Symlink mailbox
    target = tmp_path / "real.json"
    _write_mailbox(target, _v3_payload(1))
    r_sym.mailbox_path.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(target, r_sym.mailbox_path)

    # Oversized (> 16 KiB) mailbox
    _write_mailbox(r_big.mailbox_path, b"{" + b" " * (PROGRESS_MAILBOX_READ_MAX_BYTES + 64) + b"}")

    # Corrupt JSON mailbox
    _write_mailbox(r_bad.mailbox_path, b"{not-json")

    # Healthy sibling
    _write_mailbox(r_ok.mailbox_path, _v3_payload(42))

    reader = ProgressMailboxReader(startup_sequence=2, clock=lambda: NOW_UTC)
    samples = reader.poll_batch([r_sym, r_big, r_bad, r_ok])
    assert [s.attempt_id for s in samples] == [r_ok.attempt_id]
    assert r_sym.attempt_key in reader.last_errors
    assert r_big.attempt_key in reader.last_errors
    assert r_bad.attempt_key in reader.last_errors
    assert r_ok.attempt_key not in reader.last_errors


def test_p5_int64_overflow_latches_and_emits_reason_and_forget_clears(tmp_path: Path) -> None:
    assert compute_progress_seq(0, 1) is None
    assert compute_progress_seq(1, -1) is None
    assert compute_progress_seq(1, PROGRESS_SEQ_STRIDE) is None
    assert compute_progress_seq(True, 1) is None  # type: ignore[arg-type]
    assert compute_progress_seq(1, True) is None  # type: ignore[arg-type]
    max_startup = MAX_SIGNED_INT64 // PROGRESS_SEQ_STRIDE
    assert compute_progress_seq(max_startup + 1, 0) is None
    assert compute_progress_seq(max_startup, MAX_SIGNED_INT64 % PROGRESS_SEQ_STRIDE) == MAX_SIGNED_INT64
    assert compute_progress_seq(max_startup, (MAX_SIGNED_INT64 % PROGRESS_SEQ_STRIDE) + 1) is None

    fault_store = FaultStore()
    r_bad = _make_ref(tmp_path, 0)
    r_ok = _make_ref(tmp_path, 1)
    assert r_bad.mailbox_path and r_ok.mailbox_path
    _write_mailbox(r_bad.mailbox_path, {"protocol_version": 3, "local_seq": PROGRESS_SEQ_STRIDE})
    _write_mailbox(r_ok.mailbox_path, _v3_payload(7))

    reader = ProgressMailboxReader(startup_sequence=4, fault_store=fault_store, clock=lambda: NOW_UTC)
    samples = reader.poll_batch([r_bad, r_ok])
    assert [s.attempt_id for s in samples] == [r_ok.attempt_id]
    assert reader.halted_overflow is True
    assert reader.is_halted_overflow(r_bad.attempt_key) is True
    assert reader.is_halted_overflow(r_ok.project_id, r_ok.attempt_id) is False
    assert reader.overflow_reasons[r_bad.attempt_key] == agent_reason(AgentReasonCode.PROGRESS_SEQ_OVERFLOW)
    assert any(rec.code == AgentReasonCode.PROGRESS_SEQ_OVERFLOW.value for rec in fault_store.active)

    # Even after writing a valid local_seq, the latched attempt remains stopped.
    _write_mailbox(r_bad.mailbox_path, _v3_payload(1))
    assert reader.poll_batch([r_bad]) == ()

    # forget_attempt clears latch and dedup state cleanly.
    reader.forget_attempt(r_bad.attempt_key)
    assert reader.is_halted_overflow(r_bad.attempt_key) is False
    recovered = reader.poll_batch([r_bad])
    assert len(recovered) == 1
    assert recovered[0].local_seq == 1


def test_p6_subprocess_isolated_import_guards() -> None:
    repo_src = str(Path(os.path.abspath(__file__)).parents[4] / "src")
    env = dict(os.environ)
    env["PYTHONPATH"] = repo_src

    probe_mailbox = (
        f"import sys; sys.path.insert(0, {repo_src!r}); "
        "import qqtools.plugins.qexp.agent.progress_mailbox; "
        "mods = [m for m in sys.modules if any("
        "m.startswith(f'qqtools.plugins.qexp.{p}') "
        "for p in ('app', 'isolation', 'execution', 'project', 'projections', 'machine'))]; "
        "assert not mods, f'forbidden modules loaded: {mods}'"
    )
    res1 = subprocess.run([sys.executable, "-I", "-c", probe_mailbox], check=False, capture_output=True, text=True)
    assert res1.returncode == 0, f"stdout={res1.stdout}\nstderr={res1.stderr}"

    probe_lazy = (
        f"import sys; sys.path.insert(0, {repo_src!r}); "
        "from qqtools.plugins.qexp.agent import TelemetryReader; "
        "assert TelemetryReader is not None; "
        "mods = [m for m in sys.modules if any("
        "m.startswith(f'qqtools.plugins.qexp.agent.{p}') "
        "for p in ('progress_mailbox', 'sync_adapter', 'idle_controller'))]; "
        "assert not mods, f'forbidden agent modules loaded: {mods}'"
    )
    res2 = subprocess.run([sys.executable, "-I", "-c", probe_lazy], check=False, capture_output=True, text=True)
    assert res2.returncode == 0, f"stdout={res2.stdout}\nstderr={res2.stderr}"


# ---------------------------------------------------------------------------
# sync_adapter.py: all 17 adapter methods + pinned #11 conversion
# ---------------------------------------------------------------------------


def test_execution_sync_sink_all_9_methods_map_to_frozen_families() -> None:
    port = _FakeProjectPort()
    sink = AgentExecutionSyncSink(port, binding_resolver=lambda _pid: _make_binding_context(), clock=lambda: NOW_UTC)

    task_id = TaskId("000000000010")
    attempt_id = AttemptId(task_id, 1)
    acq_id = AcquisitionId("acq-010")
    token = FencingToken(7)
    dec_id = OperationId("dec-010")
    orig_tx = TxId("tx-orig-010")

    t1 = sink.submit_sync_running(
        exec_ports.SyncRunningRequest(
            "renew_lease", PROJ_A, task_id, attempt_id, acq_id, token, lease_expires_at=NOW_UTC
        )
    )
    t2 = sink.submit_sync_running(
        exec_ports.SyncRunningRequest("publish_running", PROJ_A, task_id, attempt_id, acq_id, token)
    )
    t3 = sink.submit_close_unconsumed_launch(
        exec_ports.CloseUnconsumedLaunchRequest(
            PROJ_A, task_id, attempt_id, acq_id, token, LaunchId("l-1"), DIGEST_1, "aborted"
        )
    )
    t4 = sink.submit_commit_termination_signal(
        exec_ports.CommitTerminationSignalRequest(
            PROJ_A, task_id, attempt_id, acq_id, token, "sigterm", dec_id, NOW_UTC
        )
    )
    t5 = sink.submit_commit_terminal(
        exec_ports.CommitTerminalRequest(PROJ_A, task_id, attempt_id, acq_id, token, DIGEST_1, is_historical=False)
    )
    t6 = sink.submit_commit_terminal(
        exec_ports.CommitTerminalRequest(PROJ_A, task_id, attempt_id, acq_id, token, DIGEST_2, is_historical=True)
    )
    t7 = sink.submit_observe_attempt(exec_ports.ObserveAttemptRequest(PROJ_A, task_id, attempt_id, acq_id, token))
    t8 = sink.submit_ack_release_due(
        exec_ports.AckReleaseDueRequest(PROJ_A, task_id, attempt_id, acq_id, token, "rel-1", DIGEST_1)
    )
    t9 = sink.submit_reconcile_tx(
        exec_ports.ReconcileTxRequest(
            PROJ_A, task_id, TxSubjectKind.COMMIT_CLAIM, orig_tx, DIGEST_1, attempt_id, acq_id
        )
    )

    assert len(OPERATION_CONTRACTS) == 12
    assert len(port.submitted) == 9
    assert len(sink.inflight_keys()) > 0

    by_id = {req.request_id: req for req in port.submitted}
    assert by_id[t1.request_id].operation_kind is OperationKind.SYNC_RUNNING_ATTEMPT
    assert by_id[t1.request_id].actor_capabilities is PrincipalCapabilities.CLAIM_AND_RENEW
    assert isinstance(by_id[t1.request_id].payload, SyncRunningAttemptRequestPayload)

    assert by_id[t2.request_id].operation_kind is OperationKind.SYNC_RUNNING_ATTEMPT
    assert by_id[t2.request_id].actor_capabilities is PrincipalCapabilities.PUBLISH_EXECUTION_STATE

    assert by_id[t3.request_id].operation_kind is OperationKind.COMMIT_TERMINAL_ATTEMPT
    assert isinstance(by_id[t3.request_id].payload, CommitTerminalAttemptRequestPayload)
    assert by_id[t3.request_id].payload.mode == "close_unconsumed_launch"

    assert by_id[t4.request_id].operation_kind is OperationKind.COMMIT_TERMINATION_SIGNAL
    assert by_id[t4.request_id].actor_capabilities is PrincipalCapabilities.PUBLISH_EXECUTION_STATE
    assert isinstance(by_id[t4.request_id].payload, CommitTerminationSignalRequestPayload)

    assert by_id[t5.request_id].payload.mode == "active_terminal"
    assert by_id[t6.request_id].payload.mode == "historical_terminal"

    assert by_id[t7.request_id].operation_kind is OperationKind.OBSERVE_SCOPE_STATE
    assert isinstance(by_id[t7.request_id].payload, ObserveScopeStateRequestPayload)
    assert by_id[t7.request_id].payload.scope_kind == "attempt"

    assert by_id[t8.request_id].payload.mode == "ack_release_due"

    assert by_id[t9.request_id].operation_kind is OperationKind.RECONCILE_TX
    assert isinstance(by_id[t9.request_id].payload, ReconcileTxRequestPayload)
    assert by_id[t9.request_id].payload.mode == "execution_reconcile"

    # Non-destructive routing: poll_results() NEVER drains shared port directly.
    for ticket in (t1, t2, t3, t4, t5, t6, t7, t8):
        req = by_id[ticket.request_id]
        port.events.append(
            PortEvent(
                request_id=req.request_id,
                tx_id=req.tx_id,
                operation_kind=req.operation_kind,
                binding_key=req.binding_key,
                executor_epoch=EPOCH_1,
                registry_revision=Revision(5),
                authority_status=AuthorityStatus.CURRENT,
                effect_status=EffectStatus.COMMITTED,
                reason=None,
                payload=None,
                worker_slot=0,
                latency_ms=1.0,
            )
        )

    # Unrouted port events remain in port.events until the reactor explicitly routes them.
    assert len(sink.poll_results(max_items=16)) == 0
    assert len(port.events) == 8

    # Interleaved foreign event (e.g. #11 obligation) is rejected and left untouched.
    foreign_event = PortEvent(
        request_id=RequestId("req-obl-foreign"),
        tx_id=TxId("tx-obl-foreign"),
        operation_kind=OperationKind.ADVANCE_OBLIGATION_STEP,
        binding_key=BindingKey(RUNTIME_ID, PROJ_A, BINDING_GEN),
        executor_epoch=EPOCH_1,
        registry_revision=Revision(5),
        authority_status=AuthorityStatus.CURRENT,
        effect_status=EffectStatus.COMMITTED,
        reason=None,
        payload=None,
        worker_slot=1,
        latency_ms=1.0,
    )
    assert sink.ingest_event(foreign_event) is False

    ev1 = PortEvent(
        request_id=t9.request_id,
        tx_id=orig_tx,
        operation_kind=OperationKind.RECONCILE_TX,
        binding_key=BindingKey(RUNTIME_ID, PROJ_A, BINDING_GEN),
        executor_epoch=EPOCH_1,
        registry_revision=Revision(5),
        authority_status=AuthorityStatus.CURRENT,
        effect_status=EffectStatus.COMMITTED,
        reason=None,
        payload={"subject_kind": TxSubjectKind.COMMIT_CLAIM, "decision": TxDecisionStatus.COMMITTED},
        worker_slot=0,
        latency_ms=1.5,
    )
    assert sink.ingest_event(ev1) is True
    assert sink.ingest_event(ev1) is False

    for ev in port.poll(max_events=16):
        assert sink.ingest_event(ev) is True

    polled = sink.poll_results(max_items=16)
    assert len(polled) == 9
    assert polled[0].subject_kind is TxSubjectKind.COMMIT_CLAIM
    assert polled[0].decision_status is TxDecisionStatus.COMMITTED
    assert sink.inflight_keys() == frozenset()


def test_pinned_cleanup_ack_10_to_6_conversion_and_fail_closed_checks() -> None:
    task_id = TaskId("000000000020")
    a1 = AttemptId(task_id, 1)
    a2 = AttemptId(task_id, 2)
    intent = exec_ports.LocalCleanupIntent(
        obligation_id=OperationId("obl-1"),
        task_id=task_id,
        cleanup_revision=Revision(3),
        required_local_machine=MACHINE_A,
        expected_attempt_ids=(a1, a2),
        shared_proof_kind="task_cleaned_tombstone",
        shared_proof_ref="ref-1",
        shared_proof_digest=DIGEST_1,
    )
    ev = exec_ports.LocalCleanupAckEvidence(
        obligation_id=OperationId("obl-1"),
        task_id=task_id,
        cleanup_revision=Revision(3),
        machine_name=MACHINE_A,
        proof_kind="cleanup_receipt",
        receipt_id="rcpt-1",
        receipt_digest=DIGEST_2,
        cleaned_acquisition_ids=(AcquisitionId("acq-1"),),
        verified_attempt_ids=(a1, a2),
        completed_at=NOW_UTC,
    )

    wire = to_wire_cleanup_ack_evidence(ev, expected_intent=intent)
    assert isinstance(wire, WireCleanupAck)
    payload = build_pinned_cleanup_ack_payload(intent=intent, evidence=ev, generation=Generation(1), phase="local_ack")
    assert payload.obligation_kind == "task_cleanup"
    assert len(payload.completed_local_cleanup_acks) == 1
    assert extract_pinned_cleanup_ack_evidence(payload, expected_intent=intent) == ev

    # Fail-closed on obligation_id, task_id, revision, machine, missing attempts, kind, cardinality.
    bad_cases = [
        exec_ports.LocalCleanupAckEvidence(
            OperationId("obl-wrong"),
            task_id,
            Revision(3),
            MACHINE_A,
            "cleanup_receipt",
            "r",
            DIGEST_2,
            (),
            (a1, a2),
            NOW_UTC,
        ),
        exec_ports.LocalCleanupAckEvidence(
            OperationId("obl-1"),
            TaskId("000000000099"),
            Revision(3),
            MACHINE_A,
            "cleanup_receipt",
            "r",
            DIGEST_2,
            (),
            (AttemptId(TaskId("000000000099"), 1),),
            NOW_UTC,
        ),
        exec_ports.LocalCleanupAckEvidence(
            OperationId("obl-1"),
            task_id,
            Revision(9),
            MACHINE_A,
            "cleanup_receipt",
            "r",
            DIGEST_2,
            (),
            (a1, a2),
            NOW_UTC,
        ),
        exec_ports.LocalCleanupAckEvidence(
            OperationId("obl-1"),
            task_id,
            Revision(3),
            MachineName("node-b"),
            "cleanup_receipt",
            "r",
            DIGEST_2,
            (),
            (a1, a2),
            NOW_UTC,
        ),
        exec_ports.LocalCleanupAckEvidence(
            OperationId("obl-1"), task_id, Revision(3), MACHINE_A, "cleanup_receipt", "r", DIGEST_2, (), (a1,), NOW_UTC
        ),
    ]
    for bad in bad_cases:
        with pytest.raises(ValidationError):
            to_wire_cleanup_ack_evidence(bad, expected_intent=intent)

    wrong_kind = AdvanceObligationStepRequestPayload(
        obligation_id=intent.obligation_id,
        obligation_kind="group_cancel",
        generation=Generation(1),
        phase="local_ack",
        completed_local_cleanup_acks=(wire,),
    )
    with pytest.raises(ValidationError):
        extract_pinned_cleanup_ack_evidence(wrong_kind, expected_intent=intent)

    wrong_card = AdvanceObligationStepRequestPayload(
        obligation_id=intent.obligation_id,
        obligation_kind="task_cleanup",
        generation=Generation(1),
        phase="local_ack",
        completed_local_cleanup_acks=(wire, wire),
    )
    with pytest.raises(ValidationError):
        extract_pinned_cleanup_ack_evidence(wrong_card, expected_intent=intent)

    empty_card = AdvanceObligationStepRequestPayload(
        obligation_id=intent.obligation_id,
        obligation_kind="task_cleanup",
        generation=Generation(1),
        phase="local_ack",
        completed_local_cleanup_acks=(),
    )
    with pytest.raises(ValidationError):
        extract_pinned_cleanup_ack_evidence(empty_card, expected_intent=intent)


def test_responsibility_sink_all_5_methods_and_stale_completion(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _, ledger = _make_ledger(monkeypatch, tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        sink = AgentResponsibilitySink(
            ledger,
            lane,
            owner_instance_id=INSTANCE_A,
            executor_epoch=EPOCH_1,
            registry_revision=Revision(1),
        )
        req = ProvisionalReserveRequest(
            project_id=PROJ_A,
            shared_root=tmp_path / "shared",
            machine_name=MACHINE_A,
            binding_generation=BINDING_GEN,
            task_id=TaskId("000000000030"),
            group_name=None,
            lane="cpu",
            gpu_ids=None,
            cpu_slots=1,
            admission_role="primary",
            admitted_as_borrow=False,
            gpu_limit_gpus=None,
            group_worker_set_epoch=None,
            worker_state_epoch=None,
            expected_registry_revision=Revision(1),
        )
        reserved = ledger.reserve_provisional(req, capabilities=LIVE_AGENT_LOCAL_CAP)
        assert isinstance(reserved, ReservedProvisional)
        acq_id = reserved.record.acquisition_id
        gated = ledger.commit_send_gate(
            acq_id,
            ExpectedRevision(Revision(reserved.record.rev)),
            capabilities=LIVE_AGENT_LOCAL_CAP,
            tx_id=TxId("tx-proof-1"),
            epoch=EPOCH_1,
            request_id=RequestId("req-gate-1"),
        )
        assert isinstance(gated, SendGateCommitted)

        census = sink.read_census()
        assert isinstance(census, CensusSnapshot)
        assert census.summary.total_records == 1
        assert [r.acquisition_id for r in sink.iter_responsibilities()] == [acq_id]
        assert sink.read_responsibility(acq_id) is not None

        submit_res = sink.submit_transition(
            acq_id,
            ExpectedRevision(Revision(gated.record.rev)),
            MarkClaimProvenNoEffect(tx_id=TxId("tx-proof-1"), reconcile_proof={"verdict": "proven_no_effect"}),
            capabilities=LIVE_AGENT_LOCAL_CAP,
            op_id=OperationId("op-trans-1"),
            request_id=RequestId("req-trans-1"),
        )
        assert isinstance(submit_res, exec_ports.TransitionSubmitted)

        # Reactor drains lane and routes only matching APPLY_TRANSITION completions.
        deadline = time.monotonic() + 2.0
        drained: list[LocalCommitCompletion] = []
        while time.monotonic() < deadline and not drained:
            drained.extend(lane.drain_completions())
            if not drained:
                time.sleep(0.01)
        assert len(drained) == 1
        assert sink.poll_completed_transitions() == ()
        assert sink.ingest_completion(drained[0]) is True
        assert sink.ingest_completion(drained[0]) is False
        completed = list(sink.poll_completed_transitions())
        assert len(completed) == 1
        assert completed[0].stale_completion is False
        assert isinstance(completed[0].outcome, RecordUnlinked)
        assert completed[0].record is None

        # Foreign lane completions (reserve/send_gate/idle) must be ignored & left untouched.
        foreign_completions = (
            LocalCommitCompletion(
                commit_key=acq_id,
                expected_rev=ExpectedRevision(Revision(1)),
                op_id=OperationId("op-reserve-foreign"),
                owner_instance_id=INSTANCE_A,
                executor_epoch=EPOCH_1,
                registry_revision=Revision(1),
                binding_key=None,
                kind=LocalCommitKind.RESERVE_PROVISIONAL,
                outcome="committed",
                new_rev=Revision(1),
            ),
            LocalCommitCompletion(
                commit_key=acq_id,
                expected_rev=ExpectedRevision(Revision(1)),
                op_id=OperationId("op-gate-foreign"),
                owner_instance_id=INSTANCE_A,
                executor_epoch=EPOCH_1,
                registry_revision=Revision(1),
                binding_key=None,
                kind=LocalCommitKind.COMMIT_SEND_GATE,
                outcome="committed",
                new_rev=Revision(2),
            ),
            LocalCommitCompletion(
                commit_key=IdleCommitKey(IdleInstanceId("idle-001")),
                expected_rev=None,
                op_id=OperationId("op-idle-foreign"),
                owner_instance_id=INSTANCE_A,
                executor_epoch=EPOCH_1,
                registry_revision=Revision(1),
                binding_key=None,
                kind=LocalCommitKind.BEGIN_PREEMPTIBLE_LEASE,
                outcome="committed",
                new_rev=Revision(1),
            ),
        )
        for foreign in foreign_completions:
            assert sink.ingest_completion(foreign) is False
        assert sink.poll_completed_transitions() == ()

        # Advance epoch -> owned late completion must be intercepted as stale_completion=True.
        stale_op = OperationId("op-stale")
        sink._inflight_ops.add((stale_op, acq_id, ExpectedRevision(Revision(1))))  # noqa: SLF001
        sink.update_authority(executor_epoch=EPOCH_2, registry_revision=Revision(2))
        stale_raw = LocalCommitCompletion(
            commit_key=acq_id,
            expected_rev=ExpectedRevision(Revision(1)),
            op_id=stale_op,
            owner_instance_id=INSTANCE_B,
            executor_epoch=EPOCH_1,
            registry_revision=Revision(1),
            binding_key=None,
            kind=LocalCommitKind.APPLY_TRANSITION,
            outcome="committed",
            new_rev=Revision(2),
            payload=completed[0].outcome,
        )
        assert sink.ingest_completion(stale_raw) is True
        intercepted = sink.poll_completed_transitions()
        assert len(intercepted) == 1
        assert intercepted[0].stale_completion is True
        assert intercepted[0].outcome is None
        assert intercepted[0].record is None
        assert intercepted[0].reason == agent_reason(AgentReasonCode.LOCAL_COMMIT_STALE_COMPLETION)
        assert sink.stale_completion_count == 1
    finally:
        assert lane.stop(join_timeout_s=1.0) is True


def test_p0_1_busy_lock_yield_preserved_across_supervisor_and_cleanup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    paths, ledger = _make_ledger(monkeypatch, tmp_path)
    lane = LocalCommitLane(ledger)
    port = _FakeProjectPort()
    try:
        req = ProvisionalReserveRequest(
            project_id=PROJ_A,
            shared_root=tmp_path / "shared",
            machine_name=MACHINE_A,
            binding_generation=BINDING_GEN,
            task_id=TaskId("000000000040"),
            group_name=None,
            lane="cpu",
            gpu_ids=None,
            cpu_slots=1,
            admission_role="primary",
            admitted_as_borrow=False,
            gpu_limit_gpus=None,
            group_worker_set_epoch=None,
            worker_state_epoch=None,
            expected_registry_revision=Revision(1),
        )
        reserved = ledger.reserve_provisional(req, capabilities=LIVE_AGENT_LOCAL_CAP)
        assert isinstance(reserved, ReservedProvisional)

        resp_sink = AgentResponsibilitySink(
            ledger, lane, owner_instance_id=INSTANCE_A, executor_epoch=EPOCH_1, registry_revision=Revision(1)
        )
        sync_sink = AgentExecutionSyncSink(
            port, binding_resolver=lambda _pid: _make_binding_context(), clock=lambda: NOW_UTC
        )
        supervisor = AttemptSupervisor(
            machine_root=paths.root,
            instance_id=INSTANCE_A,
            capabilities=LIVE_AGENT_LOCAL_CAP,
            responsibilities=resp_sink,
            sync_sink=sync_sink,
            now_utc_fn=lambda: NOW_UTC,
        )
        assert supervisor.cold_start_census(_budget()).total_records == 1

        # Hold local_admission.lock on a separate thread to induce real BusyLockYield.
        held = threading.Event()
        release = threading.Event()

        def _hold_lock() -> None:
            hierarchy = LockHierarchy()
            key = LockKey("local", int(LocalAdmissionLockRank.LOCAL_ADMISSION), paths.local_admission_lock)
            with hierarchy.exclusive(key, blocking=True, create=True):
                held.set()
                release.wait(timeout=5.0)

        holder = threading.Thread(target=_hold_lock, daemon=True)
        holder.start()
        assert held.wait(timeout=2.0)
        try:
            # (a) Adapter preserves BusyLockYield verbatim instead of returning iter(()).
            raw_it = resp_sink.iter_responsibilities()
            assert isinstance(raw_it, BusyLockYield)
            assert raw_it.lock_name == "local_admission"

            # (b) Supervisor retains previous record cache and does NOT declare quiescence.
            supervisor.step_sync_and_reconcile(_budget())
            summary = supervisor.quiescence_summary()
            assert summary.total_records == 1
            assert summary.quiescent is False

            # (c) Cleanup coordinator defers instead of certifying verified_no_local_residue.
            cleanup = EvidenceCleanupCoordinator(
                machine_root=paths.root,
                locks=LockHierarchy(),
                storage=DurableStore(),
                responsibilities=resp_sink,
            )
            task_id = TaskId("000000000040")
            intent = exec_ports.LocalCleanupIntent(
                obligation_id=OperationId("obl-busy-1"),
                task_id=task_id,
                cleanup_revision=Revision(1),
                required_local_machine=MACHINE_A,
                expected_attempt_ids=(AttemptId(task_id, 1),),
                shared_proof_kind="task_cleaned_tombstone",
                shared_proof_ref="ref-busy",
                shared_proof_digest=DIGEST_1,
            )
            outcome = cleanup.advance_local_cleanup_intent(
                PROJ_A,
                intent,
                runtime_id=RUNTIME_ID,
                binding_generation=BINDING_GEN,
                capabilities=LIVE_AGENT_LOCAL_CAP,
                principal="live_agent",
                now_utc=NOW_UTC,
                cold_census_complete=True,
            )
            assert isinstance(outcome, exec_ports.CleanupDeferredLockBusy)
            assert outcome.lock_name == "local_admission"
        finally:
            release.set()
            holder.join(timeout=2.0)
    finally:
        assert lane.stop(join_timeout_s=1.0) is True


def test_p1_10_supervisor_and_sync_sink_share_semantic_inflight_keys(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    paths, ledger = _make_ledger(monkeypatch, tmp_path)
    lane = LocalCommitLane(ledger)
    port = _FakeProjectPort()
    try:
        req = ProvisionalReserveRequest(
            project_id=PROJ_A,
            shared_root=tmp_path / "shared",
            machine_name=MACHINE_A,
            binding_generation=BINDING_GEN,
            task_id=TaskId("000000000050"),
            group_name=None,
            lane="cpu",
            gpu_ids=None,
            cpu_slots=1,
            admission_role="primary",
            admitted_as_borrow=False,
            gpu_limit_gpus=None,
            group_worker_set_epoch=None,
            worker_state_epoch=None,
            expected_registry_revision=Revision(1),
        )
        reserved = ledger.reserve_provisional(req, capabilities=LIVE_AGENT_LOCAL_CAP)
        assert isinstance(reserved, ReservedProvisional)
        gated = ledger.commit_send_gate(
            reserved.record.acquisition_id,
            ExpectedRevision(Revision(reserved.record.rev)),
            capabilities=LIVE_AGENT_LOCAL_CAP,
            tx_id=TxId("tx-reconcile-050"),
            epoch=EPOCH_1,
            request_id=RequestId("req-gate-050"),
        )
        assert isinstance(gated, SendGateCommitted)

        resp_sink = AgentResponsibilitySink(
            ledger, lane, owner_instance_id=INSTANCE_A, executor_epoch=EPOCH_1, registry_revision=Revision(1)
        )
        sync_sink = AgentExecutionSyncSink(
            port, binding_resolver=lambda _pid: _make_binding_context(), clock=lambda: NOW_UTC
        )
        supervisor = AttemptSupervisor(
            machine_root=paths.root,
            instance_id=INSTANCE_A,
            capabilities=LIVE_AGENT_LOCAL_CAP | PrincipalCapabilities.OBSERVE,
            responsibilities=resp_sink,
            sync_sink=sync_sink,
            now_utc_fn=lambda: NOW_UTC,
        )
        assert supervisor.cold_start_census(_budget()).total_records == 1

        # Repeated ticks while request is still in-flight MUST emit zero duplicates.
        supervisor.step_sync_and_reconcile(_budget())
        first_count = len(port.submitted)
        assert first_count == 1
        assert port.submitted[0].operation_kind is OperationKind.RECONCILE_TX
        supervisor.step_sync_and_reconcile(_budget())
        supervisor.step_sync_and_reconcile(_budget())
        assert len(port.submitted) == first_count
    finally:
        assert lane.stop(join_timeout_s=1.0) is True


def test_p2_12_stale_completion_checks_binding_key_and_enabled_state(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _, ledger = _make_ledger(monkeypatch, tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        bk_v1 = BindingKey(RUNTIME_ID, PROJ_A, BINDING_GEN)
        bk_v2 = BindingKey(RUNTIME_ID, PROJ_A, Incarnation("0295f1e2d3c4b5a69788796a5b4c3d2e"))
        current_key = bk_v1
        enabled = True
        sink = AgentResponsibilitySink(
            ledger,
            lane,
            owner_instance_id=INSTANCE_A,
            executor_epoch=EPOCH_1,
            registry_revision=Revision(1),
            binding_resolver=lambda _pid: current_key,
            binding_enabled_resolver=lambda _bk: enabled,
        )
        acq_id = AcquisitionId("acq-bind-check")

        # (a) Changed binding_gen marks completion stale.
        op_gen = OperationId("op-gen-mismatch")
        sink._inflight_ops.add((op_gen, acq_id, ExpectedRevision(Revision(1))))  # noqa: SLF001
        current_key = bk_v2
        assert (
            sink.ingest_completion(
                LocalCommitCompletion(
                    commit_key=acq_id,
                    expected_rev=ExpectedRevision(Revision(1)),
                    op_id=op_gen,
                    owner_instance_id=INSTANCE_A,
                    executor_epoch=EPOCH_1,
                    registry_revision=Revision(1),
                    binding_key=bk_v1,
                    kind=LocalCommitKind.APPLY_TRANSITION,
                    outcome="committed",
                    new_rev=Revision(2),
                )
            )
            is True
        )
        ev_gen = sink.poll_completed_transitions()[0]
        assert ev_gen.stale_completion is True
        assert ev_gen.reason == agent_reason(AgentReasonCode.LOCAL_COMMIT_STALE_COMPLETION)

        # (b) Disabled binding marks completion stale even with matching binding_key.
        current_key = bk_v1
        enabled = False
        op_dis = OperationId("op-binding-disabled")
        sink._inflight_ops.add((op_dis, acq_id, ExpectedRevision(Revision(1))))  # noqa: SLF001
        assert (
            sink.ingest_completion(
                LocalCommitCompletion(
                    commit_key=acq_id,
                    expected_rev=ExpectedRevision(Revision(1)),
                    op_id=op_dis,
                    owner_instance_id=INSTANCE_A,
                    executor_epoch=EPOCH_1,
                    registry_revision=Revision(1),
                    binding_key=bk_v1,
                    kind=LocalCommitKind.APPLY_TRANSITION,
                    outcome="committed",
                    new_rev=Revision(2),
                )
            )
            is True
        )
        ev_dis = sink.poll_completed_transitions()[0]
        assert ev_dis.stale_completion is True
        assert ev_dis.reason == agent_reason(AgentReasonCode.LOCAL_COMMIT_STALE_COMPLETION)

        # (c) Missing binding (binding_key=None) fails closed when binding resolver is configured.
        op_none = OperationId("op-binding-none")
        sink._inflight_ops.add((op_none, acq_id, ExpectedRevision(Revision(1))))  # noqa: SLF001
        assert (
            sink.ingest_completion(
                LocalCommitCompletion(
                    commit_key=acq_id,
                    expected_rev=ExpectedRevision(Revision(1)),
                    op_id=op_none,
                    owner_instance_id=INSTANCE_A,
                    executor_epoch=EPOCH_1,
                    registry_revision=Revision(1),
                    binding_key=None,
                    kind=LocalCommitKind.APPLY_TRANSITION,
                    outcome="committed",
                    new_rev=Revision(2),
                )
            )
            is True
        )
        ev_none = sink.poll_completed_transitions()[0]
        assert ev_none.stale_completion is True
        assert ev_none.reason == agent_reason(AgentReasonCode.LOCAL_COMMIT_STALE_COMPLETION)
        assert sink.stale_completion_count == 3

        # (d) submit_transition rejects immediately when binding_resolver returns None.
        req_miss = ProvisionalReserveRequest(
            project_id=PROJ_A,
            shared_root=tmp_path / "shared",
            machine_name=MACHINE_A,
            binding_generation=BINDING_GEN,
            task_id=TaskId("000000000061"),
            group_name=None,
            lane="cpu",
            gpu_ids=None,
            cpu_slots=1,
            admission_role="primary",
            admitted_as_borrow=False,
            gpu_limit_gpus=None,
            group_worker_set_epoch=None,
            worker_state_epoch=None,
            expected_registry_revision=Revision(1),
        )
        reserved_miss = ledger.reserve_provisional(req_miss, capabilities=LIVE_AGENT_LOCAL_CAP)
        assert isinstance(reserved_miss, ReservedProvisional)
        missing_sink = AgentResponsibilitySink(
            ledger,
            lane,
            owner_instance_id=INSTANCE_A,
            executor_epoch=EPOCH_1,
            registry_revision=Revision(1),
            binding_resolver=lambda _pid: None,
        )
        rejected = missing_sink.submit_transition(
            reserved_miss.record.acquisition_id,
            ExpectedRevision(Revision(reserved_miss.record.rev)),
            MarkClaimProvenNoEffect(tx_id=TxId("tx-miss-1"), reconcile_proof={"verdict": "proven_no_effect"}),
            capabilities=LIVE_AGENT_LOCAL_CAP,
            op_id=OperationId("op-miss-submit"),
        )
        assert isinstance(rejected, exec_ports.TransitionRejectedImmediate)
        assert rejected.detail == "missing_binding"
    finally:
        assert lane.stop(join_timeout_s=1.0) is True


def test_p2_10_shared_op_id_distinct_acquisitions_reverse_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _, ledger = _make_ledger(monkeypatch, tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        sink = AgentResponsibilitySink(
            ledger, lane, owner_instance_id=INSTANCE_A, executor_epoch=EPOCH_1, registry_revision=Revision(1)
        )
        acq_1 = AcquisitionId("acq-shared-1")
        acq_2 = AcquisitionId("acq-shared-2")
        shared_op = OperationId("op-shared-retire")
        rev_1 = ExpectedRevision(Revision(1))
        rev_2 = ExpectedRevision(Revision(2))
        sink._inflight_ops.add((shared_op, acq_1, rev_1))  # noqa: SLF001
        sink._inflight_ops.add((shared_op, acq_2, rev_2))  # noqa: SLF001

        c2 = LocalCommitCompletion(
            commit_key=acq_2,
            expected_rev=rev_2,
            op_id=shared_op,
            owner_instance_id=INSTANCE_A,
            executor_epoch=EPOCH_1,
            registry_revision=Revision(1),
            binding_key=None,
            kind=LocalCommitKind.APPLY_TRANSITION,
            outcome="committed",
            new_rev=Revision(3),
        )
        c1 = LocalCommitCompletion(
            commit_key=acq_1,
            expected_rev=rev_1,
            op_id=shared_op,
            owner_instance_id=INSTANCE_A,
            executor_epoch=EPOCH_1,
            registry_revision=Revision(1),
            binding_key=None,
            kind=LocalCommitKind.APPLY_TRANSITION,
            outcome="committed",
            new_rev=Revision(2),
        )
        assert sink.ingest_completion(c2) is True
        assert sink.ingest_completion(c1) is True
        assert sink.ingest_completion(c2) is False
        events = sink.poll_completed_transitions()
        assert [(e.acquisition_id, e.expected_rev) for e in events] == [(acq_2, rev_2), (acq_1, rev_1)]
        assert all(not e.stale_completion for e in events)
    finally:
        assert lane.stop(join_timeout_s=1.0) is True


def _advance_to_live(
    ledger: CapacityLedger, tmp_path: Path, task_suffix: str
) -> tuple[AcquisitionId, TaskId, AttemptId]:
    task_id = TaskId(f"000000000{task_suffix}")
    attempt_id = AttemptId(task_id, 1)
    token = FencingToken(1)
    tx_id = TxId(f"tx-live-{task_suffix}")
    req = ProvisionalReserveRequest(
        project_id=PROJ_A,
        shared_root=tmp_path / "shared",
        machine_name=MACHINE_A,
        binding_generation=BINDING_GEN,
        task_id=task_id,
        group_name=None,
        lane="cpu",
        gpu_ids=None,
        cpu_slots=1,
        admission_role="primary",
        admitted_as_borrow=False,
        gpu_limit_gpus=None,
        group_worker_set_epoch=None,
        worker_state_epoch=None,
        expected_registry_revision=Revision(1),
    )
    res = ledger.reserve_provisional(req, capabilities=LIVE_AGENT_LOCAL_CAP)
    assert isinstance(res, ReservedProvisional)
    acq_id = res.record.acquisition_id
    gated = ledger.commit_send_gate(
        acq_id,
        ExpectedRevision(Revision(res.record.rev)),
        capabilities=LIVE_AGENT_LOCAL_CAP,
        tx_id=tx_id,
        epoch=EPOCH_1,
        request_id=RequestId(f"req-gate-{task_suffix}"),
    )
    assert isinstance(gated, SendGateCommitted)
    rev = gated.record.rev
    from qqtools.plugins.qexp.kernel import LaunchClaimant, Nonce
    from qqtools.plugins.qexp.machine import TransitionApplied

    claimant = LaunchClaimant(
        runtime_id=RUNTIME_ID,
        project_id=PROJ_A,
        binding_gen=BINDING_GEN,
        acquisition_id=acq_id,
        attempt_id=attempt_id,
        fencing_token=token,
        launch_id=LaunchId(f"launch-{task_suffix}"),
        runner_nonce=Nonce("a" * 32),
        host_id=HostId("host-1"),
        boot_id=BootId("550e8400-e29b-41d4-a716-446655440000"),
        pid_ns=1234,
        wrapper_pid=999_999,
        wrapper_start_ticks=1,
    )
    pi = ProcessIdentity(
        host_id=HostId("host-1"),
        boot_id=BootId("550e8400-e29b-41d4-a716-446655440000"),
        pid_ns=1234,
        wrapper_pid=999_999,
        wrapper_start_ticks=1,
        process_group_id=999_999,
        process_group_start_ticks=1,
    )
    for tr in (
        MarkClaimCommitted(attempt_id, 1, token, tx_id),
        MarkLaunchAuthorized(LaunchId(f"launch-{task_suffix}"), True),
        MarkLaunchPending(claimant),
        MarkLive(pi, NOW_UTC),
    ):
        out = ledger.apply_transition(acq_id, ExpectedRevision(Revision(rev)), tr, capabilities=LIVE_AGENT_LOCAL_CAP)
        assert isinstance(out, TransitionApplied)
        rev = out.record.rev
    return acq_id, task_id, attempt_id


def test_p1_8_observe_scope_state_verified_vs_stale_end_to_end(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    paths, ledger = _make_ledger(monkeypatch, tmp_path)
    lane = LocalCommitLane(ledger)
    port = _FakeProjectPort()
    try:
        acq_id, task_id, attempt_id = _advance_to_live(ledger, tmp_path, "081")
        resp_sink = AgentResponsibilitySink(
            ledger, lane, owner_instance_id=INSTANCE_A, executor_epoch=EPOCH_1, registry_revision=Revision(1)
        )
        sync_sink = AgentExecutionSyncSink(
            port, binding_resolver=lambda _pid: _make_binding_context(), clock=lambda: NOW_UTC
        )
        supervisor = AttemptSupervisor(
            machine_root=paths.root,
            instance_id=INSTANCE_A,
            capabilities=LIVE_AGENT_LOCAL_CAP | PrincipalCapabilities.OBSERVE,
            responsibilities=resp_sink,
            sync_sink=sync_sink,
            now_utc_fn=lambda: NOW_UTC,
        )
        assert supervisor.cold_start_census(_budget()).total_records == 1

        # First tick submits observe_attempt for the LIVE record.
        supervisor.step_sync_and_reconcile(_budget())
        obs_reqs = [r for r in port.submitted if r.operation_kind is OperationKind.OBSERVE_SCOPE_STATE]
        assert len(obs_reqs) == 1
        obs_req = obs_reqs[0]

        # (a) STALE verdict must NOT flatten summary_entries or trigger termination.
        stale_ev = PortEvent(
            request_id=obs_req.request_id,
            tx_id=obs_req.tx_id,
            operation_kind=obs_req.operation_kind,
            binding_key=obs_req.binding_key,
            executor_epoch=EPOCH_1,
            registry_revision=Revision(5),
            authority_status=AuthorityStatus.CURRENT,
            effect_status=EffectStatus.COMMITTED,
            reason=None,
            payload=ObserveScopeStateResponsePayload(
                scope_kind="attempt",
                verdict=ProofVerdict.STALE,
                summary_entries={
                    "attempt_status": "running",
                    "terminate_running": "true",
                    "termination_cause": "cancelled",
                },
            ),
            worker_slot=0,
            latency_ms=1.0,
        )
        assert sync_sink.ingest_event(stale_ev) is True
        supervisor.step_sync_and_reconcile(_budget())
        term_dir = paths.attempt_evidence_dir(PROJ_A, attempt_id) / "termination"
        assert not term_dir.exists() or list(term_dir.glob("*.json")) == []

        # (b) VERIFIED verdict flattens typed fields and drives termination decision creation.
        obs_reqs_after = [r for r in port.submitted if r.operation_kind is OperationKind.OBSERVE_SCOPE_STATE]
        assert len(obs_reqs_after) >= 2
        obs_req_2 = obs_reqs_after[-1]
        verified_ev = PortEvent(
            request_id=obs_req_2.request_id,
            tx_id=obs_req_2.tx_id,
            operation_kind=obs_req_2.operation_kind,
            binding_key=obs_req_2.binding_key,
            executor_epoch=EPOCH_1,
            registry_revision=Revision(5),
            authority_status=AuthorityStatus.CURRENT,
            effect_status=EffectStatus.COMMITTED,
            reason=None,
            payload=ObserveScopeStateResponsePayload(
                scope_kind="attempt",
                verdict=ProofVerdict.VERIFIED,
                summary_entries={
                    "attempt_status": "running",
                    "terminate_running": "true",
                    "termination_cause": "cancelled",
                },
            ),
            worker_slot=0,
            latency_ms=1.0,
        )
        assert sync_sink.ingest_event(verified_ev) is True
        supervisor.step_sync_and_reconcile(_budget())
        assert term_dir.exists()
        assert len(list(term_dir.glob("*.json"))) == 1
    finally:
        assert lane.stop(join_timeout_s=1.0) is True


def test_p0_1_empty_census_then_locked_refresh_is_not_quiescent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    paths, ledger = _make_ledger(monkeypatch, tmp_path)
    lane = LocalCommitLane(ledger)
    port = _FakeProjectPort()
    try:
        resp_sink = AgentResponsibilitySink(
            ledger, lane, owner_instance_id=INSTANCE_A, executor_epoch=EPOCH_1, registry_revision=Revision(1)
        )
        sync_sink = AgentExecutionSyncSink(
            port, binding_resolver=lambda _pid: _make_binding_context(), clock=lambda: NOW_UTC
        )
        supervisor = AttemptSupervisor(
            machine_root=paths.root,
            instance_id=INSTANCE_A,
            capabilities=LIVE_AGENT_LOCAL_CAP | PrincipalCapabilities.OBSERVE,
            responsibilities=resp_sink,
            sync_sink=sync_sink,
            now_utc_fn=lambda: NOW_UTC,
        )
        assert supervisor.cold_start_census(_budget()).total_records == 0

        # Create a live responsibility AFTER empty census.
        req = ProvisionalReserveRequest(
            project_id=PROJ_A,
            shared_root=tmp_path / "shared",
            machine_name=MACHINE_A,
            binding_generation=BINDING_GEN,
            task_id=TaskId("000000000090"),
            group_name=None,
            lane="cpu",
            gpu_ids=None,
            cpu_slots=1,
            admission_role="primary",
            admitted_as_borrow=False,
            gpu_limit_gpus=None,
            group_worker_set_epoch=None,
            worker_state_epoch=None,
            expected_registry_revision=Revision(1),
        )
        assert isinstance(ledger.reserve_provisional(req, capabilities=LIVE_AGENT_LOCAL_CAP), ReservedProvisional)

        held = threading.Event()
        release = threading.Event()

        def _hold_lock() -> None:
            hierarchy = LockHierarchy()
            key = LockKey("local", int(LocalAdmissionLockRank.LOCAL_ADMISSION), paths.local_admission_lock)
            with hierarchy.exclusive(key, blocking=True, create=True):
                held.set()
                release.wait(timeout=5.0)

        holder = threading.Thread(target=_hold_lock, daemon=True)
        holder.start()
        assert held.wait(timeout=2.0)
        try:
            supervisor.step_sync_and_reconcile(_budget())
            assert supervisor.quiescence_summary().quiescent is False
        finally:
            release.set()
            holder.join(timeout=2.0)

        supervisor.step_sync_and_reconcile(_budget())
        summary = supervisor.quiescence_summary()
        assert summary.total_records == 1
        assert summary.quiescent is False
    finally:
        assert lane.stop(join_timeout_s=1.0) is True


@pytest.mark.parametrize(
    ("case_name", "bad_payload"),
    [
        (
            "empty_summary_entries",
            ObserveScopeStateResponsePayload(scope_kind="attempt", verdict=ProofVerdict.VERIFIED, summary_entries={}),
        ),
        (
            "malformed_attempt_json",
            ObserveScopeStateResponsePayload(
                scope_kind="attempt", verdict=ProofVerdict.VERIFIED, summary_entries={"attempt": "{bad-json"}
            ),
        ),
        (
            "invalid_bool_token",
            ObserveScopeStateResponsePayload(
                scope_kind="attempt",
                verdict=ProofVerdict.VERIFIED,
                summary_entries={"attempt_status": "running", "terminate_running": "maybe"},
            ),
        ),
        (
            "wrong_scope_kind",
            ObserveScopeStateResponsePayload(
                scope_kind="quiescence",
                verdict=ProofVerdict.VERIFIED,
                summary_entries={"attempt_status": "running"},
            ),
        ),
    ],
)
def test_r3_p1_5_invalid_observe_payloads_clear_observation_and_reschedule(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    case_name: str,
    bad_payload: ObserveScopeStateResponsePayload,
) -> None:
    paths, ledger = _make_ledger(monkeypatch, tmp_path)
    lane = LocalCommitLane(ledger)
    port = _FakeProjectPort()
    now_mono = [100.0]
    try:
        acq_id, _task_id, _attempt_id = _advance_to_live(ledger, tmp_path, "085")
        resp_sink = AgentResponsibilitySink(
            ledger, lane, owner_instance_id=INSTANCE_A, executor_epoch=EPOCH_1, registry_revision=Revision(1)
        )
        sync_sink = AgentExecutionSyncSink(
            port, binding_resolver=lambda _pid: _make_binding_context(), clock=lambda: NOW_UTC
        )
        supervisor = AttemptSupervisor(
            machine_root=paths.root,
            instance_id=INSTANCE_A,
            capabilities=LIVE_AGENT_LOCAL_CAP | PrincipalCapabilities.OBSERVE,
            responsibilities=resp_sink,
            sync_sink=sync_sink,
            live_observation_ttl_seconds=10.0,
            now_utc_fn=lambda: NOW_UTC,
            monotonic_fn=lambda: now_mono[0],
        )
        assert supervisor.cold_start_census(_budget()).total_records == 1

        # 1. Deliver valid VERIFIED observation -> observed=True, fresh stamp, no immediate re-observe.
        supervisor.step_sync_and_reconcile(_budget())
        obs_req_1 = [r for r in port.submitted if r.operation_kind is OperationKind.OBSERVE_SCOPE_STATE][-1]
        assert sync_sink.ingest_event(
            PortEvent(
                request_id=obs_req_1.request_id,
                tx_id=obs_req_1.tx_id,
                operation_kind=obs_req_1.operation_kind,
                binding_key=obs_req_1.binding_key,
                executor_epoch=EPOCH_1,
                registry_revision=Revision(5),
                authority_status=AuthorityStatus.CURRENT,
                effect_status=EffectStatus.COMMITTED,
                reason=None,
                payload=ObserveScopeStateResponsePayload(
                    scope_kind="attempt",
                    verdict=ProofVerdict.VERIFIED,
                    summary_entries={"attempt_status": "running", "terminate_running": "false"},
                ),
                worker_slot=0,
                latency_ms=1.0,
            )
        )
        supervisor.step_sync_and_reconcile(_budget())
        obs_ok, stamp_ok = supervisor._obs[acq_id]  # noqa: SLF001
        assert obs_ok.observed is True
        assert stamp_ok == 100.0
        assert len([r for r in port.submitted if r.operation_kind is OperationKind.OBSERVE_SCOPE_STATE]) == 1

        # 2. Advance past TTL to issue next observe_attempt, then deliver invalid payload.
        now_mono[0] = 111.0
        supervisor.step_sync_and_reconcile(_budget())
        obs_reqs = [r for r in port.submitted if r.operation_kind is OperationKind.OBSERVE_SCOPE_STATE]
        assert len(obs_reqs) == 2
        obs_req_2 = obs_reqs[-1]
        assert sync_sink.ingest_event(
            PortEvent(
                request_id=obs_req_2.request_id,
                tx_id=obs_req_2.tx_id,
                operation_kind=obs_req_2.operation_kind,
                binding_key=obs_req_2.binding_key,
                executor_epoch=EPOCH_1,
                registry_revision=Revision(5),
                authority_status=AuthorityStatus.CURRENT,
                effect_status=EffectStatus.COMMITTED,
                reason=None,
                payload=bad_payload,
                worker_slot=0,
                latency_ms=1.0,
            )
        )
        supervisor.step_sync_and_reconcile(_budget())
        obs_after, stamp_after = supervisor._obs[acq_id]  # noqa: SLF001
        assert obs_after.observed is False, case_name
        assert stamp_after is None, case_name
        # Next observe_attempt must be scheduled promptly (same tick or next tick without waiting for TTL).
        if len([r for r in port.submitted if r.operation_kind is OperationKind.OBSERVE_SCOPE_STATE]) == 2:
            supervisor.step_sync_and_reconcile(_budget())
        assert len([r for r in port.submitted if r.operation_kind is OperationKind.OBSERVE_SCOPE_STATE]) == 3, case_name
    finally:
        assert lane.stop(join_timeout_s=1.0) is True


def test_r3_p1_5_supervisor_rejects_observe_attempt_missing_verdict(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    paths, ledger = _make_ledger(monkeypatch, tmp_path)
    lane = LocalCommitLane(ledger)
    port = _FakeProjectPort()
    try:
        acq_id, _task_id, _attempt_id = _advance_to_live(ledger, tmp_path, "086")
        resp_sink = AgentResponsibilitySink(
            ledger, lane, owner_instance_id=INSTANCE_A, executor_epoch=EPOCH_1, registry_revision=Revision(1)
        )
        sync_sink = AgentExecutionSyncSink(
            port, binding_resolver=lambda _pid: _make_binding_context(), clock=lambda: NOW_UTC
        )
        supervisor = AttemptSupervisor(
            machine_root=paths.root,
            instance_id=INSTANCE_A,
            capabilities=LIVE_AGENT_LOCAL_CAP | PrincipalCapabilities.OBSERVE,
            responsibilities=resp_sink,
            sync_sink=sync_sink,
            now_utc_fn=lambda: NOW_UTC,
        )
        assert supervisor.cold_start_census(_budget()).total_records == 1
        supervisor.step_sync_and_reconcile(_budget())
        req = [r for r in port.submitted if r.operation_kind is OperationKind.OBSERVE_SCOPE_STATE][-1]
        sync_sink._inflight.pop(req.request_id, None)  # noqa: SLF001
        sync_sink._buffered.append(  # noqa: SLF001
            exec_ports.ExecutionSyncResult(
                request_id=req.request_id,
                authority_status=AuthorityStatus.CURRENT,
                effect_status=EffectStatus.COMMITTED,
                payload={"scope_kind": "attempt", "attempt_status": "running"},
            )
        )
        supervisor.step_sync_and_reconcile(_budget())
        obs_after, stamp_after = supervisor._obs[acq_id]  # noqa: SLF001
        assert obs_after.observed is False
        assert stamp_after is None
    finally:
        assert lane.stop(join_timeout_s=1.0) is True


def test_r3_p2_7_binding_enabled_resolver_requires_binding_resolver(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _, ledger = _make_ledger(monkeypatch, tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        with pytest.raises(ValidationError) as exc_info:
            AgentResponsibilitySink(
                ledger,
                lane,
                owner_instance_id=INSTANCE_A,
                executor_epoch=EPOCH_1,
                registry_revision=Revision(1),
                binding_enabled_resolver=lambda _bk: True,
            )
        assert exc_info.value.code == "invalid_binding_resolvers"

        bk = BindingKey(RUNTIME_ID, PROJ_A, BINDING_GEN)
        sink = AgentResponsibilitySink(
            ledger,
            lane,
            owner_instance_id=INSTANCE_A,
            executor_epoch=EPOCH_1,
            registry_revision=Revision(1),
            binding_resolver=lambda _pid: bk,
            binding_enabled_resolver=lambda candidate: candidate == bk,
        )
        req = ProvisionalReserveRequest(
            project_id=PROJ_A,
            shared_root=tmp_path / "shared",
            machine_name=MACHINE_A,
            binding_generation=BINDING_GEN,
            task_id=TaskId("000000000087"),
            group_name=None,
            lane="cpu",
            gpu_ids=None,
            cpu_slots=1,
            admission_role="primary",
            admitted_as_borrow=False,
            gpu_limit_gpus=None,
            group_worker_set_epoch=None,
            worker_state_epoch=None,
            expected_registry_revision=Revision(1),
        )
        reserved = ledger.reserve_provisional(req, capabilities=LIVE_AGENT_LOCAL_CAP)
        assert isinstance(reserved, ReservedProvisional)
        gated = ledger.commit_send_gate(
            reserved.record.acquisition_id,
            ExpectedRevision(Revision(reserved.record.rev)),
            capabilities=LIVE_AGENT_LOCAL_CAP,
            tx_id=TxId("tx-r3-p2-7"),
            epoch=EPOCH_1,
            request_id=RequestId("req-r3-p2-7"),
        )
        assert isinstance(gated, SendGateCommitted)
        submit_res = sink.submit_transition(
            reserved.record.acquisition_id,
            ExpectedRevision(Revision(gated.record.rev)),
            MarkClaimProvenNoEffect(tx_id=TxId("tx-r3-p2-7"), reconcile_proof={"verdict": "proven_no_effect"}),
            capabilities=LIVE_AGENT_LOCAL_CAP,
            op_id=OperationId("op-r3-p2-7"),
            request_id=RequestId("req-r3-p2-7-t"),
        )
        assert isinstance(submit_res, exec_ports.TransitionSubmitted)
        deadline = time.monotonic() + 2.0
        drained: list[LocalCommitCompletion] = []
        while time.monotonic() < deadline and not drained:
            drained.extend(lane.drain_completions())
            if not drained:
                time.sleep(0.01)
        assert len(drained) == 1
        assert sink.ingest_completion(drained[0]) is True
        events = sink.poll_completed_transitions()
        assert len(events) == 1
        assert events[0].stale_completion is False
        assert isinstance(events[0].outcome, RecordUnlinked)
    finally:
        assert lane.stop(join_timeout_s=1.0) is True


def test_diagnostic_sink_all_3_methods() -> None:
    store = FaultStore()
    seen: list[exec_ports.ExecutionQuiescenceSummary] = []
    sink = AgentDiagnosticSink(store, on_quiescence=seen.append, clock=lambda: NOW_UTC)

    sink.record_fault("probe_failed", ReasonRef("execution", "probe_failed"), details={"attempt_id": "att-1"})
    assert len(store.active) == 1
    assert store.active[0].subject_key == "att-1"

    sink.resolve_fault("probe_failed", detail="recovered")
    assert store.active == ()
    assert len(store.history_ring) == 1
    assert store.history_ring[0].resolution_reason == "recovered"

    summary = exec_ports.ExecutionQuiescenceSummary(
        quiescent=True,
        total_records=0,
        hot_count=0,
        exit_awaiting_shared_count=0,
        shared_settled_count=0,
        cleanup_receipt_issued_count=0,
        pending_handoff_count=0,
    )
    sink.report_authority_quiescent(summary)
    assert sink.last_quiescence == summary
    assert seen == [summary]
