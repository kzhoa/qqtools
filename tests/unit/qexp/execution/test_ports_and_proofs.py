"""Pure unit tests for ``qexp_v2.execution.ports`` and ``qexp_v2.execution.proofs``."""

from __future__ import annotations

import ast
import inspect
from dataclasses import fields, replace
from pathlib import Path
from types import MappingProxyType
from typing import Protocol

import pytest

from qqtools.plugins.qexp.execution import ports, proofs
from qqtools.plugins.qexp.execution.evidence import (
    ExitRecord,
    IntentPendingRecord,
    LaunchAbortedRecord,
    LaunchIntentRecord,
    RegistrationRecord,
)
from qqtools.plugins.qexp.execution.ports import (
    AckReleaseDueRequest,
    BlockedOrphanEvidence,
    BlockedWriterActive,
    CensusStatus,
    CleanupDeferredLockBusy,
    CleanupPendingProgress,
    CleanupReadyForAck,
    CloseUnconsumedLaunchRequest,
    CommitTerminalRequest,
    CommitTerminationSignalRequest,
    CompletedTransitionEvent,
    DiagnosticSink,
    DrainSettledResult,
    ExecutionQuiescenceSummary,
    ExecutionSyncResult,
    ExecutionSyncSink,
    LocalAbsenceAttestation,
    LocalCleanupAckEvidence,
    LocalCleanupIntent,
    ObserveAttemptRequest,
    ReconcileStepResult,
    ReconcileTxRequest,
    ResponsibilitySink,
    SafetyStepResult,
    SyncOperationKey,
    SyncRunningRequest,
    SyncTicket,
    TransitionAppliedImmediate,
    TransitionRejectedImmediate,
    TransitionSubmitted,
)
from qqtools.plugins.qexp.execution.proofs import (
    ProofCheckVerdict,
    ProofVerification,
    classify_evidence_consistency,
    compute_absence_attestation_digest,
    compute_termination_decision_id,
    verify_cleanup_receipt_proof,
    verify_exit_proof,
    verify_historical_terminal_proof,
    verify_release_due_proof,
    verify_running_proof,
    verify_unstarted_close_proof,
)
from qqtools.plugins.qexp.isolation import contracts as iso_contracts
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
    HostId,
    Incarnation,
    InstanceId,
    LaunchClaimant,
    LaunchId,
    MachineName,
    Nonce,
    OperationId,
    ProcessIdentity,
    ProjectId,
    ReasonRef,
    RequestId,
    Revision,
    RuntimeId,
    TaskId,
    TxDecisionStatus,
    TxId,
    TxSubjectKind,
    ValidationError,
)
from qqtools.plugins.qexp.machine import (
    CleanupReceipt,
    LocalResponsibilityRecord,
    LocalResponsibilityState,
    ResponsibilityExecution,
    ResponsibilityIdentity,
    ResponsibilityResources,
    ResponsibilitySendGate,
    ResponsibilitySettlement,
    TransitionApplied,
    WritersQuiescentProof,
)
from qqtools.plugins.qexp.storage.codec import canonical_json_digest

_NOW = "2026-12-21T10:00:00.000000Z"
_LATER = "2026-12-21T10:05:00.000000Z"
_RUNTIME_ID = RuntimeId("a" * 64)
_PROJECT_ID = ProjectId("proj-alpha")
_OTHER_PROJECT_ID = ProjectId("proj-beta")
_BINDING_GEN = Incarnation("bind-gen-1")
_ACQ_ID = AcquisitionId("acq-001")
_OTHER_ACQ_ID = AcquisitionId("acq-002")
_TASK_ID = TaskId.from_entropy(b"\x01" * 8)
_OTHER_TASK_ID = TaskId.from_entropy(b"\x02" * 8)
_ATTEMPT_ID = AttemptId(_TASK_ID, 1)
_ATTEMPT_ID_2 = AttemptId(_TASK_ID, 2)
_OTHER_TASK_ATTEMPT = AttemptId(_OTHER_TASK_ID, 1)
_FENCING = FencingToken(7)
_OTHER_FENCING = FencingToken(8)
_LAUNCH_ID = LaunchId("1" * 32)
_OTHER_LAUNCH_ID = LaunchId("2" * 32)
_NONCE = Nonce("3" * 32)
_OTHER_NONCE = Nonce("4" * 32)
_HOST_ID = HostId("host-local-1")
_BOOT_ID = BootId("11111111-2222-4333-8444-555555555555")
_MACHINE = MachineName("node-a")
_INSTANCE_ID = InstanceId("c" * 32)
_OP_ID = OperationId("op-001")
_REQ_ID = RequestId("req-001")
_TX_ID = TxId("tx-001")
_DIGEST_A = Digest("a" * 64)
_DIGEST_B = Digest("b" * 64)
_REV_3 = Revision(3)


def _claimant(**overrides: object) -> LaunchClaimant:
    data: dict[str, object] = {
        "runtime_id": _RUNTIME_ID,
        "project_id": _PROJECT_ID,
        "binding_gen": _BINDING_GEN,
        "acquisition_id": _ACQ_ID,
        "attempt_id": _ATTEMPT_ID,
        "fencing_token": _FENCING,
        "launch_id": _LAUNCH_ID,
        "runner_nonce": _NONCE,
        "host_id": _HOST_ID,
        "boot_id": _BOOT_ID,
        "pid_ns": 4026531836,
        "wrapper_pid": 12345,
        "wrapper_start_ticks": 999,
    }
    data.update(overrides)
    return LaunchClaimant(**data)  # type: ignore[arg-type]


def _process_identity(**overrides: object) -> ProcessIdentity:
    data: dict[str, object] = {
        "host_id": _HOST_ID,
        "boot_id": _BOOT_ID,
        "pid_ns": 4026531836,
        "wrapper_pid": 12345,
        "wrapper_start_ticks": 999,
        "process_group_id": 23456,
        "process_group_start_ticks": 1111,
    }
    data.update(overrides)
    return ProcessIdentity(**data)  # type: ignore[arg-type]


def _intent_pending(claimant: LaunchClaimant | None = None) -> IntentPendingRecord:
    clm = _claimant() if claimant is None else claimant
    return IntentPendingRecord(
        task_id=clm.attempt_id.task_id,
        attempt_number=clm.attempt_id.attempt_number,
        claimant=clm,
        created_at=_NOW,
    )


def _launch_intent(claimant: LaunchClaimant | None = None, **overrides: object) -> LaunchIntentRecord:
    clm = _claimant() if claimant is None else claimant
    data: dict[str, object] = {
        "claimant": clm,
        "task_id": clm.attempt_id.task_id,
        "attempt_number": clm.attempt_id.attempt_number,
        "assigned_gpus": (0,),
        "is_cpu_only": False,
        "command": ("python3", "train.py"),
        "working_directory": "/work",
        "consume_winner_proof": {
            "cell_incarnation": "cell-1",
            "rev": 2,
            "tx_id": "tx-consume-1",
            "commit_nonce": "5" * 32,
        },
        "created_at": _NOW,
    }
    data.update(overrides)
    return LaunchIntentRecord(**data)  # type: ignore[arg-type]


def _registration(**overrides: object) -> RegistrationRecord:
    data: dict[str, object] = {
        "project_id": _PROJECT_ID,
        "task_id": _TASK_ID,
        "attempt_id": _ATTEMPT_ID,
        "attempt_number": 1,
        "acquisition_id": _ACQ_ID,
        "fencing_token": _FENCING,
        "launch_id": _LAUNCH_ID,
        "runner_nonce": _NONCE,
        "machine_name": _MACHINE,
        "process_identity": _process_identity(),
        "assigned_gpus": (0,),
        "is_cpu_only": False,
        "command": ("python3", "train.py"),
        "working_directory": "/work",
        "process_created_at": _NOW,
        "created_at": _NOW,
    }
    data.update(overrides)
    return RegistrationRecord(**data)  # type: ignore[arg-type]


def _exit_record(**overrides: object) -> ExitRecord:
    data: dict[str, object] = {
        "project_id": _PROJECT_ID,
        "task_id": _TASK_ID,
        "attempt_id": _ATTEMPT_ID,
        "attempt_number": 1,
        "acquisition_id": _ACQ_ID,
        "fencing_token": _FENCING,
        "launch_id": _LAUNCH_ID,
        "runner_nonce": _NONCE,
        "process_identity": _process_identity(),
        "observed_exit_code": 0,
        "signal": None,
        "observed_at": _LATER,
    }
    data.update(overrides)
    return ExitRecord(**data)  # type: ignore[arg-type]


def _aborted_record(**overrides: object) -> LaunchAbortedRecord:
    data: dict[str, object] = {
        "status": "COMPENSATED_CLOSED",
        "project_id": _PROJECT_ID,
        "task_id": _TASK_ID,
        "attempt_id": _ATTEMPT_ID,
        "acquisition_id": _ACQ_ID,
        "fencing_token": _FENCING,
        "launch_id": _LAUNCH_ID,
        "runner_nonce": _NONCE,
        "cause": "creator_dead_before_intent",
        "revocation_proof": None,
        "sealed_by_instance_id": _INSTANCE_ID,
        "created_at": _LATER,
    }
    data.update(overrides)
    return LaunchAbortedRecord(**data)  # type: ignore[arg-type]


def _base_identity(*, bound_attempt: bool = True) -> ResponsibilityIdentity:
    return ResponsibilityIdentity(
        runtime_id=_RUNTIME_ID,
        project_id=_PROJECT_ID,
        shared_root="/shared/proj",
        machine_name=_MACHINE,
        binding_generation=_BINDING_GEN,
        task_id=_TASK_ID,
        group_name=None,
        attempt_id=_ATTEMPT_ID if bound_attempt else None,
        attempt_number=1 if bound_attempt else None,
        fencing_token=_FENCING if bound_attempt else None,
    )


def _resources() -> ResponsibilityResources:
    return ResponsibilityResources(
        lane="gpu",
        gpu_ids=(0,),
        cpu_slots=None,
        admission_role="primary",
        admitted_as_borrow=False,
        borrow_grant_id=None,
        gpu_limit_gpus=1,
        group_worker_set_epoch=None,
        worker_state_epoch=None,
    )


def _send_gate() -> ResponsibilitySendGate:
    return ResponsibilitySendGate(
        tx_id=_TX_ID,
        executor_epoch=Epoch(1),
        request_id=_REQ_ID,
        committed_at=_NOW,
    )


def _make_receipt(
    *,
    quiescent: bool = True,
    shared_proof_kind: str = "terminal_attempt",
    shared_proof_ref: str = "task-001/a1",
    shared_proof_digest: Digest = _DIGEST_A,
    fencing_token: FencingToken = _FENCING,
    acquisition_id: AcquisitionId = _ACQ_ID,
) -> CleanupReceipt:
    return CleanupReceipt(
        schema_version=2,
        receipt_id="rcpt-001",
        issued_at=_LATER,
        issued_by_principal="live_agent",
        runtime_id=_RUNTIME_ID,
        project_id=_PROJECT_ID,
        binding_generation=_BINDING_GEN,
        acquisition_id=acquisition_id,
        task_id=_TASK_ID,
        attempt_id=_ATTEMPT_ID,
        attempt_number=1,
        fencing_token=fencing_token,
        operation_id=None,
        shared_proof_kind=shared_proof_kind,  # type: ignore[arg-type]
        shared_proof_ref=shared_proof_ref,
        shared_proof_digest=shared_proof_digest,
        capacity_released_at=_LATER,
        writers_quiescent_proof=WritersQuiescentProof(
            host_id=_HOST_ID,
            boot_id=_BOOT_ID,
            pgid_absent_verified=quiescent,
            wrapper_absent_verified=True,
            launch_gate_sealed_or_consumed=True,
            verified_at=_LATER,
        ),
    )


def _make_record(
    state: LocalResponsibilityState,
    *,
    execution: ResponsibilityExecution | None = None,
    settlement: ResponsibilitySettlement | None = None,
    cleanup_receipt: CleanupReceipt | None = None,
    bound_attempt: bool = True,
) -> LocalResponsibilityRecord:
    capacity_held = state in {
        LocalResponsibilityState.RESERVED_UNSENT,
        LocalResponsibilityState.MAY_HAVE_SENT,
        LocalResponsibilityState.AUTH_PENDING,
        LocalResponsibilityState.LAUNCH_INTENT,
        LocalResponsibilityState.LIVE,
        LocalResponsibilityState.LAUNCH_UNVERIFIABLE,
        LocalResponsibilityState.TERMINATING,
    }
    return LocalResponsibilityRecord(
        schema_version=2,
        acquisition_id=_ACQ_ID,
        rev=2,
        state=state,
        capacity_held=capacity_held,
        identity=_base_identity(bound_attempt=bound_attempt),
        resources=_resources(),
        send_gate=_send_gate() if state is not LocalResponsibilityState.RESERVED_UNSENT else ResponsibilitySendGate(),
        execution=ResponsibilityExecution() if execution is None else execution,
        settlement=ResponsibilitySettlement() if settlement is None else settlement,
        cleanup_receipt=cleanup_receipt,
        created_at=_NOW,
        updated_at=_LATER,
    )


def _protocol_methods(proto: type) -> frozenset[str]:
    assert issubclass(proto, Protocol)
    own_names = {name for name, val in vars(proto).items() if not name.startswith("_") and callable(val)}
    return frozenset(own_names)


# ---------------------------------------------------------------------------
# Protocol & import boundary tests
# ---------------------------------------------------------------------------


def test_protocol_exact_method_sets() -> None:
    assert _protocol_methods(ExecutionSyncSink) == frozenset(
        {
            "submit_sync_running",
            "submit_close_unconsumed_launch",
            "submit_commit_termination_signal",
            "submit_commit_terminal",
            "submit_observe_attempt",
            "submit_ack_release_due",
            "submit_reconcile_tx",
            "poll_results",
            "inflight_keys",
        }
    )
    assert _protocol_methods(ResponsibilitySink) == frozenset(
        {
            "read_census",
            "iter_responsibilities",
            "read_responsibility",
            "submit_transition",
            "poll_completed_transitions",
        }
    )
    assert _protocol_methods(DiagnosticSink) == frozenset(
        {
            "record_fault",
            "resolve_fault",
            "report_authority_quiescent",
        }
    )


def test_protocol_signatures_have_expected_keyword_parameters() -> None:
    sig_census = inspect.signature(ResponsibilitySink.read_census)
    assert list(sig_census.parameters) == ["self", "max_records", "blocking"]
    sig_submit = inspect.signature(ResponsibilitySink.submit_transition)
    assert sig_submit.parameters["capabilities"].kind is inspect.Parameter.KEYWORD_ONLY
    assert sig_submit.parameters["op_id"].kind is inspect.Parameter.KEYWORD_ONLY
    assert sig_submit.parameters["request_id"].kind is inspect.Parameter.KEYWORD_ONLY
    sig_poll = inspect.signature(ExecutionSyncSink.poll_results)
    assert sig_poll.parameters["max_items"].default == 64


def test_no_forbidden_imports_and_no_bare_json_in_ports_or_proofs() -> None:
    forbidden_roots = {"project", "isolation", "projections", "agent", "app", "entry", "json", "fcntl"}
    for module in (ports, proofs):
        source = Path(module.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_roots
                    assert not alias.name.startswith("qqtools.plugins.qexp")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod.split(".")[0] not in forbidden_roots
                assert "qqtools.plugins.qexp." not in mod


# ---------------------------------------------------------------------------
# Ports DTO tests & AD-02 field isomorphism
# ---------------------------------------------------------------------------


def test_local_cleanup_intent_8_fields_match_isolation_contract() -> None:
    port_fields = tuple(f.name for f in fields(LocalCleanupIntent))
    iso_fields = tuple(f.name for f in fields(iso_contracts.LocalCleanupIntent))
    assert len(port_fields) == 8
    assert port_fields == iso_fields

    intent = LocalCleanupIntent(
        obligation_id=_OP_ID,
        task_id=_TASK_ID,
        cleanup_revision=_REV_3,
        required_local_machine=_MACHINE,
        expected_attempt_ids=(_ATTEMPT_ID, _ATTEMPT_ID_2),
        shared_proof_kind="task_cleaned_tombstone",
        shared_proof_ref="ob-1/tombstone",
        shared_proof_digest=_DIGEST_A,
    )
    assert intent.expected_attempt_ids == (_ATTEMPT_ID, _ATTEMPT_ID_2)

    with pytest.raises(ValidationError, match="does not belong to task"):
        LocalCleanupIntent(
            obligation_id=_OP_ID,
            task_id=_TASK_ID,
            cleanup_revision=_REV_3,
            required_local_machine=_MACHINE,
            expected_attempt_ids=(_OTHER_TASK_ATTEMPT,),
            shared_proof_kind="task_cleaned_tombstone",
            shared_proof_ref="ob-1/tombstone",
            shared_proof_digest=_DIGEST_A,
        )


def test_local_cleanup_ack_evidence_10_fields_and_strict_validation() -> None:
    ack_fields = tuple(f.name for f in fields(LocalCleanupAckEvidence))
    iso_ack_fields = tuple(f.name for f in fields(iso_contracts.LocalCleanupAckEvidence))
    assert len(ack_fields) == 10
    assert ack_fields == (
        "obligation_id",
        "task_id",
        "cleanup_revision",
        "machine_name",
        *iso_ack_fields,
    )

    ack = LocalCleanupAckEvidence(
        obligation_id=_OP_ID,
        task_id=_TASK_ID,
        cleanup_revision=_REV_3,
        machine_name=_MACHINE,
        proof_kind="cleanup_receipt",
        receipt_id="rcpt-123",
        receipt_digest=_DIGEST_A,
        cleaned_acquisition_ids=(_ACQ_ID,),
        verified_attempt_ids=(_ATTEMPT_ID,),
        completed_at=_LATER,
    )
    assert ack.proof_kind == "cleanup_receipt"

    with pytest.raises(ValidationError, match="cleanup_receipt"):
        LocalCleanupAckEvidence(
            obligation_id=_OP_ID,
            task_id=_TASK_ID,
            cleanup_revision=_REV_3,
            machine_name=_MACHINE,
            proof_kind="none_present",  # type: ignore[arg-type]
            receipt_id="rcpt-123",
            receipt_digest=_DIGEST_A,
            cleaned_acquisition_ids=(),
            verified_attempt_ids=(),
            completed_at=_LATER,
        )

    with pytest.raises(ValidationError, match="receipt_id"):
        LocalCleanupAckEvidence(
            obligation_id=_OP_ID,
            task_id=_TASK_ID,
            cleanup_revision=_REV_3,
            machine_name=_MACHINE,
            proof_kind="cleanup_receipt",
            receipt_id="",
            receipt_digest=_DIGEST_A,
            cleaned_acquisition_ids=(),
            verified_attempt_ids=(),
            completed_at=_LATER,
        )

    with pytest.raises(ValidationError, match="does not belong to task"):
        LocalCleanupAckEvidence(
            obligation_id=_OP_ID,
            task_id=_TASK_ID,
            cleanup_revision=_REV_3,
            machine_name=_MACHINE,
            proof_kind="verified_no_local_residue",
            receipt_id="rcpt-123",
            receipt_digest=_DIGEST_A,
            cleaned_acquisition_ids=(),
            verified_attempt_ids=(_OTHER_TASK_ATTEMPT,),
            completed_at=_LATER,
        )

    with pytest.raises(ValidationError):
        LocalCleanupAckEvidence(
            obligation_id=_OP_ID,
            task_id=_TASK_ID,
            cleanup_revision=_REV_3,
            machine_name=_MACHINE,
            proof_kind="verified_no_local_residue",
            receipt_id="rcpt-123",
            receipt_digest=_DIGEST_A,
            cleaned_acquisition_ids=(),
            verified_attempt_ids=(_ATTEMPT_ID,),
            completed_at="2026-12-21T10:05:00+08:00",
        )


def test_local_absence_attestation_conversion() -> None:
    digest = compute_absence_attestation_digest(
        runtime_id=_RUNTIME_ID,
        binding_generation=_BINDING_GEN,
        project_id=_PROJECT_ID,
        task_id=_TASK_ID,
        verified_attempt_ids=(_ATTEMPT_ID_2, _ATTEMPT_ID, _ATTEMPT_ID),
        cold_census_verified=True,
    )
    att = LocalAbsenceAttestation(
        proof_kind="verified_no_local_residue",
        receipt_id="abs-001",
        receipt_digest=digest,
        runtime_id=_RUNTIME_ID,
        binding_generation=_BINDING_GEN,
        verified_attempt_ids=(_ATTEMPT_ID, _ATTEMPT_ID_2),
        cold_census_verified=True,
    )
    ack = att.to_ack_evidence(
        obligation_id=_OP_ID,
        project_id=_PROJECT_ID,
        task_id=_TASK_ID,
        cleanup_revision=_REV_3,
        machine_name=_MACHINE,
        completed_at=_LATER,
    )
    assert ack.proof_kind == "verified_no_local_residue"
    assert ack.cleaned_acquisition_ids == ()
    assert ack.receipt_digest == digest
    assert ack.verified_attempt_ids == (_ATTEMPT_ID, _ATTEMPT_ID_2)

    forged = replace(att, receipt_digest=_DIGEST_B)
    with pytest.raises(ValidationError, match="receipt_digest"):
        forged.to_ack_evidence(
            obligation_id=_OP_ID,
            project_id=_PROJECT_ID,
            task_id=_TASK_ID,
            cleanup_revision=_REV_3,
            machine_name=_MACHINE,
            completed_at=_LATER,
        )

    unverified = replace(att, cold_census_verified=False)
    with pytest.raises(ValidationError, match="cold_census_verified"):
        unverified.to_ack_evidence(
            obligation_id=_OP_ID,
            project_id=_PROJECT_ID,
            task_id=_TASK_ID,
            cleanup_revision=_REV_3,
            machine_name=_MACHINE,
            completed_at=_LATER,
        )

    with pytest.raises(ValidationError, match="verified_no_local_residue"):
        LocalAbsenceAttestation(
            proof_kind="none_present",  # type: ignore[arg-type]
            receipt_id="abs-001",
            receipt_digest=digest,
            runtime_id=_RUNTIME_ID,
            binding_generation=_BINDING_GEN,
            verified_attempt_ids=(_ATTEMPT_ID,),
            cold_census_verified=True,
        )


def test_sync_dtos_and_payload_freezing() -> None:
    key = SyncOperationKey("sync_running", acquisition_id=_ACQ_ID, attempt_id=_ATTEMPT_ID, tx_id=_TX_ID)
    ticket = SyncTicket(key=key, request_id=_REQ_ID, enqueued_at=_NOW)
    assert ticket.key == key

    nested = {"items": [1, 2], "meta": {"ok": True}}
    result = ExecutionSyncResult(
        request_id=_REQ_ID,
        authority_status=AuthorityStatus.CURRENT,
        effect_status=EffectStatus.COMMITTED,
        subject_kind=TxSubjectKind.TERMINAL_ATTEMPT,
        decision_status=TxDecisionStatus.COMMITTED,
        reason=ReasonRef("execution", "ok"),
        payload=nested,
    )
    nested["items"].append(3)  # type: ignore[attr-defined]
    assert isinstance(result.payload, MappingProxyType)
    assert result.payload["items"] == (1, 2)
    with pytest.raises(TypeError):
        result.payload["x"] = 1  # type: ignore[index]

    assert SyncRunningRequest("publish_running", _PROJECT_ID, _TASK_ID, _ATTEMPT_ID, _ACQ_ID, _FENCING).sync_kind
    assert (
        CloseUnconsumedLaunchRequest(
            _PROJECT_ID, _TASK_ID, _ATTEMPT_ID, _ACQ_ID, _FENCING, _LAUNCH_ID, _DIGEST_A, "dead"
        ).cause
        == "dead"
    )
    assert (
        CommitTerminationSignalRequest(
            _PROJECT_ID, _TASK_ID, _ATTEMPT_ID, _ACQ_ID, _FENCING, "sigterm", _OP_ID, _NOW
        ).signal_kind
        == "sigterm"
    )
    assert CommitTerminalRequest(
        _PROJECT_ID, _TASK_ID, _ATTEMPT_ID, _ACQ_ID, _FENCING, _DIGEST_A, is_historical=True, exit_code=0
    ).is_historical
    assert ObserveAttemptRequest(_PROJECT_ID, _TASK_ID, _ATTEMPT_ID).attempt_id == _ATTEMPT_ID
    assert (
        AckReleaseDueRequest(
            _PROJECT_ID, _TASK_ID, _ATTEMPT_ID, _ACQ_ID, _FENCING, "eff-1", _DIGEST_A
        ).release_due_effect_id
        == "eff-1"
    )
    assert (
        ReconcileTxRequest(_PROJECT_ID, _TASK_ID, TxSubjectKind.COMMIT_CLAIM, _TX_ID, _DIGEST_A).subject_kind
        is TxSubjectKind.COMMIT_CLAIM
    )

    rec = _make_record(LocalResponsibilityState.AUTH_PENDING)
    submitted = TransitionSubmitted(_OP_ID, _ACQ_ID, ExpectedRevision(Revision(2)), _REQ_ID)
    applied = TransitionAppliedImmediate(_OP_ID, TransitionApplied(rec))
    rejected = TransitionRejectedImmediate(_OP_ID, _ACQ_ID, ReasonRef("execution", "denied"), "nope")
    event = CompletedTransitionEvent(
        _ACQ_ID, ExpectedRevision(Revision(2)), _OP_ID, _REQ_ID, _INSTANCE_ID, None, rec, stale_completion=True
    )
    assert (submitted.op_id, applied.op_id, rejected.detail, event.stale_completion) == (_OP_ID, _OP_ID, "nope", True)

    assert isinstance(
        CleanupReadyForAck(
            LocalAbsenceAttestation(
                "verified_no_local_residue", "r1", _DIGEST_A, _RUNTIME_ID, _BINDING_GEN, (_ATTEMPT_ID,), True
            )
        ),
        CleanupReadyForAck,
    )
    assert CleanupPendingProgress("slicing", (_ACQ_ID,)).remaining_acquisition_ids == (_ACQ_ID,)
    assert CleanupDeferredLockBusy("launch.lock").lock_name == "launch.lock"
    assert BlockedOrphanEvidence((_ATTEMPT_ID,), ReasonRef("execution", "orphan")).attempt_ids == (_ATTEMPT_ID,)
    assert BlockedWriterActive((_ATTEMPT_ID,), ReasonRef("execution", "active")).attempt_ids == (_ATTEMPT_ID,)

    quiescence = ExecutionQuiescenceSummary(
        quiescent=False,
        total_records=1,
        hot_count=1,
        exit_awaiting_shared_count=0,
        shared_settled_count=0,
        cleanup_receipt_issued_count=0,
        pending_handoff_count=0,
        state_counts={"LIVE": 1},
    )
    assert isinstance(quiescence.state_counts, MappingProxyType)
    assert CensusStatus(True, 1, 1, 0, 0).census_complete
    assert SafetyStepResult(probed_count=2).probed_count == 2
    assert ReconcileStepResult(stale_completions_dropped=1).stale_completions_dropped == 1
    assert DrainSettledResult(retired_count=1).retired_count == 1


# ---------------------------------------------------------------------------
# Pure digest & proof verifier tests
# ---------------------------------------------------------------------------


def test_deterministic_digests() -> None:
    d1 = compute_termination_decision_id(
        project_id=_PROJECT_ID,
        binding_gen=_BINDING_GEN,
        acquisition_id=_ACQ_ID,
        task_id=_TASK_ID,
        attempt_id=_ATTEMPT_ID,
        fencing_token=_FENCING,
        cause="user_cancel",
    )
    d2 = compute_termination_decision_id(
        project_id=_PROJECT_ID,
        binding_gen=_BINDING_GEN,
        acquisition_id=_ACQ_ID,
        task_id=_TASK_ID,
        attempt_id=_ATTEMPT_ID,
        fencing_token=_FENCING,
        cause="user_cancel",
    )
    d3 = compute_termination_decision_id(
        project_id=_PROJECT_ID,
        binding_gen=_BINDING_GEN,
        acquisition_id=_ACQ_ID,
        task_id=_TASK_ID,
        attempt_id=_ATTEMPT_ID,
        fencing_token=_OTHER_FENCING,
        cause="user_cancel",
    )
    assert d1 == d2
    assert d1.startswith("term-") and len(d1) == 5 + 48
    assert d1 != d3

    a1 = compute_absence_attestation_digest(
        runtime_id=_RUNTIME_ID,
        binding_generation=_BINDING_GEN,
        project_id=_PROJECT_ID,
        task_id=_TASK_ID,
        verified_attempt_ids=(_ATTEMPT_ID_2, _ATTEMPT_ID),
        cold_census_verified=True,
    )
    a2 = compute_absence_attestation_digest(
        runtime_id=_RUNTIME_ID,
        binding_generation=_BINDING_GEN,
        project_id=_PROJECT_ID,
        task_id=_TASK_ID,
        verified_attempt_ids=(_ATTEMPT_ID, _ATTEMPT_ID_2, _ATTEMPT_ID),
        cold_census_verified=True,
    )
    assert a1 == a2


def test_proof_verification_requires_reason_when_not_converged() -> None:
    with pytest.raises(ValidationError, match="requires ReasonRef"):
        ProofVerification(verdict=ProofCheckVerdict.INVALID)
    with pytest.raises(ValidationError, match="requires ReasonRef"):
        ProofVerification(verdict=ProofCheckVerdict.REPAIRABLE)
    ok = ProofVerification(verdict=ProofCheckVerdict.CONVERGED)
    assert ok.reason is None


def test_verify_running_proof_matrix() -> None:
    reg = _registration()
    clm = _claimant()

    intent_rec = _make_record(
        LocalResponsibilityState.LAUNCH_INTENT,
        execution=ResponsibilityExecution(launch_id=_LAUNCH_ID, launch_claimant=clm, evidence_dir_created=True),
    )
    assert verify_running_proof(intent_rec, None).verdict is ProofCheckVerdict.REPAIRABLE
    assert verify_running_proof(intent_rec, reg).verdict is ProofCheckVerdict.REPAIRABLE

    live_rec = _make_record(
        LocalResponsibilityState.LIVE,
        execution=ResponsibilityExecution(
            launch_id=_LAUNCH_ID,
            launch_claimant=clm,
            process_identity=reg.process_identity,
            process_created_at=reg.process_created_at,
            evidence_dir_created=True,
        ),
    )
    res_ok = verify_running_proof(live_rec, reg)
    assert res_ok.verdict is ProofCheckVerdict.CONVERGED
    assert res_ok.digest == Digest(canonical_json_digest(reg.to_dict()))
    assert verify_running_proof(live_rec, None).verdict is ProofCheckVerdict.INVALID

    bad_fence = _registration(fencing_token=_OTHER_FENCING)
    assert verify_running_proof(live_rec, bad_fence).verdict is ProofCheckVerdict.INVALID

    bad_pid = _registration(process_identity=_process_identity(process_group_id=99999))
    assert verify_running_proof(live_rec, bad_pid).verdict is ProofCheckVerdict.INVALID

    bad_nonce = _registration(runner_nonce=_OTHER_NONCE)
    assert verify_running_proof(live_rec, bad_nonce).verdict is ProofCheckVerdict.INVALID

    auth_rec = _make_record(LocalResponsibilityState.AUTH_PENDING)
    assert verify_running_proof(auth_rec, reg).verdict is ProofCheckVerdict.INVALID


def test_verify_exit_proof_matrix() -> None:
    reg = _registration()
    exit_rec = _exit_record()
    exit_digest = canonical_json_digest(exit_rec.to_dict())

    live_rec = _make_record(
        LocalResponsibilityState.LIVE,
        execution=ResponsibilityExecution(
            launch_id=_LAUNCH_ID,
            launch_claimant=_claimant(),
            process_identity=reg.process_identity,
            process_created_at=_NOW,
            evidence_dir_created=True,
        ),
    )
    assert verify_exit_proof(live_rec, reg, None).verdict is ProofCheckVerdict.REPAIRABLE
    assert verify_exit_proof(live_rec, reg, exit_rec).verdict is ProofCheckVerdict.REPAIRABLE

    exited_rec = _make_record(
        LocalResponsibilityState.EXIT_AWAITING_SHARED,
        execution=ResponsibilityExecution(
            launch_id=_LAUNCH_ID,
            launch_claimant=_claimant(),
            process_identity=reg.process_identity,
            process_created_at=_NOW,
            evidence_dir_created=True,
            local_exited_at=_LATER,
            local_exit_proof={"exit_digest": exit_digest},
        ),
    )
    assert verify_exit_proof(exited_rec, reg, exit_rec).verdict is ProofCheckVerdict.CONVERGED
    assert verify_exit_proof(exited_rec, reg, None).verdict is ProofCheckVerdict.INVALID
    assert verify_exit_proof(exited_rec, reg, _exit_record(fencing_token=_OTHER_FENCING)).verdict is (
        ProofCheckVerdict.INVALID
    )
    assert (
        verify_exit_proof(
            exited_rec,
            _registration(process_identity=_process_identity(process_group_start_ticks=2222)),
            exit_rec,
        ).verdict
        is ProofCheckVerdict.INVALID
    )

    bad_digest_rec = _make_record(
        LocalResponsibilityState.EXIT_AWAITING_SHARED,
        execution=ResponsibilityExecution(
            launch_id=_LAUNCH_ID,
            launch_claimant=_claimant(),
            process_identity=reg.process_identity,
            process_created_at=_NOW,
            evidence_dir_created=True,
            local_exited_at=_LATER,
            local_exit_proof={"exit_digest": _DIGEST_B.value},
        ),
    )
    assert verify_exit_proof(bad_digest_rec, reg, exit_rec).verdict is ProofCheckVerdict.INVALID

    missing_digest_rec = _make_record(
        LocalResponsibilityState.EXIT_AWAITING_SHARED,
        execution=ResponsibilityExecution(
            launch_id=_LAUNCH_ID,
            launch_claimant=_claimant(),
            process_identity=reg.process_identity,
            process_created_at=_NOW,
            evidence_dir_created=True,
            local_exited_at=_LATER,
            local_exit_proof={"exit_code": 0},
        ),
    )
    assert verify_exit_proof(missing_digest_rec, reg, exit_rec).verdict is ProofCheckVerdict.INVALID

    missing_pi_rec = _make_record(
        LocalResponsibilityState.EXIT_AWAITING_SHARED,
        execution=ResponsibilityExecution(
            launch_id=_LAUNCH_ID,
            launch_claimant=_claimant(),
            evidence_dir_created=True,
            local_exited_at=_LATER,
            local_exit_proof={"exit_digest": exit_digest},
        ),
    )
    assert verify_exit_proof(missing_pi_rec, None, exit_rec).verdict is ProofCheckVerdict.INVALID


def test_verify_unstarted_close_proof_matrix() -> None:
    aborted = _aborted_record()
    aborted_digest = canonical_json_digest(aborted.to_dict())

    intent_rec = _make_record(
        LocalResponsibilityState.LAUNCH_INTENT,
        execution=ResponsibilityExecution(launch_id=_LAUNCH_ID, launch_claimant=_claimant(), evidence_dir_created=True),
    )
    assert verify_unstarted_close_proof(intent_rec, None).verdict is ProofCheckVerdict.REPAIRABLE
    assert verify_unstarted_close_proof(intent_rec, aborted).verdict is ProofCheckVerdict.REPAIRABLE

    closed_rec = _make_record(
        LocalResponsibilityState.EXIT_AWAITING_SHARED,
        execution=ResponsibilityExecution(
            launch_id=_LAUNCH_ID,
            launch_claimant=_claimant(),
            evidence_dir_created=True,
            local_exited_at=_LATER,
            local_exit_proof={"unstarted_closed": True, "aborted_digest": aborted_digest},
        ),
    )
    assert verify_unstarted_close_proof(closed_rec, aborted).verdict is ProofCheckVerdict.CONVERGED

    wrong_digest_rec = _make_record(
        LocalResponsibilityState.EXIT_AWAITING_SHARED,
        execution=ResponsibilityExecution(
            launch_id=_LAUNCH_ID,
            launch_claimant=_claimant(),
            evidence_dir_created=True,
            local_exited_at=_LATER,
            local_exit_proof={"unstarted_closed": True, "aborted_digest": _DIGEST_B.value},
        ),
    )
    assert verify_unstarted_close_proof(wrong_digest_rec, aborted).verdict is ProofCheckVerdict.INVALID

    missing_aborted_digest_rec = _make_record(
        LocalResponsibilityState.EXIT_AWAITING_SHARED,
        execution=ResponsibilityExecution(
            launch_id=_LAUNCH_ID,
            launch_claimant=_claimant(),
            evidence_dir_created=True,
            local_exited_at=_LATER,
            local_exit_proof={"unstarted_closed": True},
        ),
    )
    assert verify_unstarted_close_proof(missing_aborted_digest_rec, aborted).verdict is ProofCheckVerdict.INVALID

    live_rec = _make_record(
        LocalResponsibilityState.LIVE,
        execution=ResponsibilityExecution(
            launch_id=_LAUNCH_ID,
            process_identity=_process_identity(),
            process_created_at=_NOW,
        ),
    )
    assert verify_unstarted_close_proof(live_rec, aborted).verdict is ProofCheckVerdict.INVALID
    assert verify_unstarted_close_proof(intent_rec, _aborted_record(launch_id=_OTHER_LAUNCH_ID)).verdict is (
        ProofCheckVerdict.INVALID
    )


def test_verify_historical_terminal_proof_matrix() -> None:
    exit_rec = _exit_record()
    pi = exit_rec.process_identity

    not_hist = _make_record(
        LocalResponsibilityState.LIVE,
        execution=ResponsibilityExecution(process_identity=pi, process_created_at=_NOW, detached_historical=False),
    )
    assert verify_historical_terminal_proof(not_hist, exit_rec).verdict is ProofCheckVerdict.INVALID

    hist_live = _make_record(
        LocalResponsibilityState.LIVE,
        execution=ResponsibilityExecution(
            launch_id=_LAUNCH_ID, process_identity=pi, process_created_at=_NOW, detached_historical=True
        ),
    )
    assert verify_historical_terminal_proof(hist_live, None).verdict is ProofCheckVerdict.REPAIRABLE
    assert verify_historical_terminal_proof(hist_live, exit_rec).verdict is ProofCheckVerdict.REPAIRABLE

    hist_exited = _make_record(
        LocalResponsibilityState.EXIT_AWAITING_SHARED,
        execution=ResponsibilityExecution(
            launch_id=_LAUNCH_ID,
            process_identity=pi,
            process_created_at=_NOW,
            detached_historical=True,
            local_exited_at=_LATER,
            local_exit_proof={"exit_digest": canonical_json_digest(exit_rec.to_dict())},
        ),
    )
    assert verify_historical_terminal_proof(hist_exited, exit_rec).verdict is ProofCheckVerdict.REPAIRABLE

    hist_settled = _make_record(
        LocalResponsibilityState.SHARED_SETTLED,
        execution=hist_exited.execution,
        settlement=ResponsibilitySettlement(
            shared_outcome="succeeded",
            shared_proof_kind="historical_terminal",
            shared_proof_ref="hist/a1",
            shared_proof_digest=_DIGEST_A,
            shared_settled_at=_LATER,
        ),
    )
    assert verify_historical_terminal_proof(hist_settled, exit_rec).verdict is ProofCheckVerdict.CONVERGED

    wrong_kind = replace(
        hist_settled, settlement=replace(hist_settled.settlement, shared_proof_kind="terminal_attempt")
    )
    assert verify_historical_terminal_proof(wrong_kind, exit_rec).verdict is ProofCheckVerdict.INVALID


def test_verify_release_due_and_cleanup_receipt_proofs() -> None:
    rec = _make_record(
        LocalResponsibilityState.EXIT_AWAITING_SHARED,
        execution=ResponsibilityExecution(local_exited_at=_LATER, local_exit_proof={"exit_code": 0}),
        settlement=ResponsibilitySettlement(release_due_effect_id="eff-1"),
    )
    rd = {
        "project_id": _PROJECT_ID.value,
        "task_id": _TASK_ID.value,
        "attempt_id": _ATTEMPT_ID.value,
        "acquisition_id": _ACQ_ID.value,
        "fencing_token": _FENCING.value,
        "effect_id": "eff-1",
    }
    assert verify_release_due_proof(rec, rd).verdict is ProofCheckVerdict.REPAIRABLE
    assert verify_release_due_proof(rec, {**rd, "acked": True}).verdict is ProofCheckVerdict.CONVERGED
    assert verify_release_due_proof(rec, {**rd, "fencing_token": True}).verdict is ProofCheckVerdict.INVALID
    assert verify_release_due_proof(rec, {**rd, "effect_id": "eff-other"}).verdict is ProofCheckVerdict.INVALID
    for invalid_state, exec_data in (
        (LocalResponsibilityState.AUTH_PENDING, ResponsibilityExecution()),
        (
            LocalResponsibilityState.LIVE,
            ResponsibilityExecution(process_identity=_process_identity(), process_created_at=_NOW),
        ),
        (
            LocalResponsibilityState.TERMINATING,
            ResponsibilityExecution(
                process_identity=_process_identity(),
                process_created_at=_NOW,
                termination_decision_id="term-001",
                termination_reason="cancel",
            ),
        ),
    ):
        non_released = _make_record(invalid_state, execution=exec_data)
        assert verify_release_due_proof(non_released, {**rd, "acked": True}).verdict is ProofCheckVerdict.INVALID
        assert verify_release_due_proof(non_released, rd).verdict is ProofCheckVerdict.INVALID

    settled = _make_record(
        LocalResponsibilityState.SHARED_SETTLED,
        execution=ResponsibilityExecution(local_exited_at=_LATER, local_exit_proof={"exit_code": 0}),
        settlement=ResponsibilitySettlement(
            shared_outcome="succeeded",
            shared_proof_kind="terminal_attempt",
            shared_proof_ref="task-001/a1",
            shared_proof_digest=_DIGEST_A,
            shared_settled_at=_LATER,
        ),
    )
    rcpt = _make_receipt()
    assert verify_cleanup_receipt_proof(settled, None).verdict is ProofCheckVerdict.REPAIRABLE
    assert verify_cleanup_receipt_proof(settled, rcpt).verdict is ProofCheckVerdict.REPAIRABLE
    assert verify_cleanup_receipt_proof(settled, _make_receipt(quiescent=False)).verdict is ProofCheckVerdict.INVALID
    assert verify_cleanup_receipt_proof(settled, _make_receipt(shared_proof_digest=_DIGEST_B)).verdict is (
        ProofCheckVerdict.INVALID
    )

    issued = _make_record(
        LocalResponsibilityState.CLEANUP_RECEIPT_ISSUED,
        execution=settled.execution,
        settlement=settled.settlement,
        cleanup_receipt=rcpt,
    )
    assert verify_cleanup_receipt_proof(issued, rcpt).verdict is ProofCheckVerdict.CONVERGED
    assert verify_cleanup_receipt_proof(issued, None).verdict is ProofCheckVerdict.INVALID
    assert verify_cleanup_receipt_proof(issued, _make_receipt(fencing_token=_OTHER_FENCING)).verdict is (
        ProofCheckVerdict.INVALID
    )


def test_classify_evidence_consistency_matrix() -> None:
    clm = _claimant()
    pending = _intent_pending(clm)
    intent = _launch_intent(clm)
    reg = _registration()
    exit_rec = _exit_record()
    aborted = _aborted_record()

    live_rec = _make_record(
        LocalResponsibilityState.LIVE,
        execution=ResponsibilityExecution(
            launch_id=_LAUNCH_ID,
            launch_claimant=clm,
            process_identity=reg.process_identity,
            process_created_at=reg.process_created_at,
            evidence_dir_created=True,
        ),
    )
    assert classify_evidence_consistency(live_rec, intent_pending=pending, intent=intent, registration=reg).verdict is (
        ProofCheckVerdict.CONVERGED
    )
    assert (
        classify_evidence_consistency(
            live_rec, intent_pending=pending, intent=intent, registration=reg, exit_record=exit_rec
        ).verdict
        is ProofCheckVerdict.REPAIRABLE
    )
    assert classify_evidence_consistency(live_rec, launch_aborted=aborted, intent=intent).verdict is (
        ProofCheckVerdict.INVALID
    )
    assert classify_evidence_consistency(live_rec, exit_record=exit_rec).verdict is ProofCheckVerdict.INVALID
    assert classify_evidence_consistency(live_rec, registration=reg).verdict is ProofCheckVerdict.INVALID
    assert classify_evidence_consistency(live_rec, intent_pending=pending, intent=intent).verdict is (
        ProofCheckVerdict.INVALID
    )

    mismatched_intent = _launch_intent(_claimant(project_id=_OTHER_PROJECT_ID))
    assert classify_evidence_consistency(
        live_rec, intent_pending=pending, intent=mismatched_intent, registration=reg
    ).verdict is (ProofCheckVerdict.INVALID)

    mismatched_gpus = _registration(assigned_gpus=(1,))
    assert (
        classify_evidence_consistency(
            live_rec, intent_pending=pending, intent=intent, registration=mismatched_gpus
        ).verdict
        is ProofCheckVerdict.INVALID
    )

    intent_state = _make_record(
        LocalResponsibilityState.LAUNCH_INTENT,
        execution=ResponsibilityExecution(launch_id=_LAUNCH_ID, launch_claimant=clm, evidence_dir_created=True),
    )
    assert classify_evidence_consistency(intent_state, intent_pending=pending, launch_aborted=aborted).verdict is (
        ProofCheckVerdict.REPAIRABLE
    )
    assert (
        classify_evidence_consistency(intent_state, intent_pending=pending, intent=intent, registration=reg).verdict
        is ProofCheckVerdict.REPAIRABLE
    )


def test_ports_dto_explicit_fail_closed_validation() -> None:
    # Ensure reflective get_type_hints / _matches_hint fallback is completely removed.
    ports_source = Path(ports.__file__).read_text(encoding="utf-8")
    assert "get_type_hints" not in ports_source
    assert "_matches_hint" not in ports_source

    with pytest.raises(ValidationError):
        SyncOperationKey("bad kind with spaces")
    with pytest.raises(ValidationError):
        SyncRunningRequest(
            "invalid_kind",  # type: ignore[arg-type]
            _PROJECT_ID,
            _TASK_ID,
            _ATTEMPT_ID,
            _ACQ_ID,
            _FENCING,
        )
    with pytest.raises(ValidationError, match="must belong to task_id"):
        SyncRunningRequest("publish_running", _PROJECT_ID, _TASK_ID, _OTHER_TASK_ATTEMPT, _ACQ_ID, _FENCING)
    with pytest.raises(ValidationError):
        CommitTerminalRequest(
            _PROJECT_ID,
            _TASK_ID,
            _ATTEMPT_ID,
            _ACQ_ID,
            _FENCING,
            _DIGEST_A,
            is_historical=True,
            expire_prelaunch=True,
        )
    with pytest.raises(ValidationError):
        CommitTerminalRequest(
            _PROJECT_ID,
            _TASK_ID,
            _ATTEMPT_ID,
            _ACQ_ID,
            _FENCING,
            _DIGEST_A,
            exit_code=True,  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError):
        TransitionAppliedImmediate(_OP_ID, "not-an-outcome")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        CompletedTransitionEvent(
            _ACQ_ID,
            ExpectedRevision(Revision(2)),
            _OP_ID,
            _REQ_ID,
            _INSTANCE_ID,
            "not-an-outcome",  # type: ignore[arg-type]
            None,
        )
    with pytest.raises(ValidationError):
        ExecutionSyncResult(
            request_id=_REQ_ID,
            authority_status=AuthorityStatus.CURRENT,
            effect_status=EffectStatus.COMMITTED,
            payload="not-a-mapping",  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError):
        ExecutionQuiescenceSummary(
            quiescent=False,
            total_records=True,  # type: ignore[arg-type]
            hot_count=0,
            exit_awaiting_shared_count=0,
            shared_settled_count=0,
            cleanup_receipt_issued_count=0,
            pending_handoff_count=0,
        )
    with pytest.raises(ValidationError):
        ExecutionQuiescenceSummary(
            quiescent=False,
            total_records=0,
            hot_count=0,
            exit_awaiting_shared_count=0,
            shared_settled_count=0,
            cleanup_receipt_issued_count=0,
            pending_handoff_count=0,
            state_counts={"LIVE": -1},
        )
    with pytest.raises(ValidationError):
        LocalCleanupIntent(
            obligation_id=_OP_ID,
            task_id=_TASK_ID,
            cleanup_revision=_REV_3,
            required_local_machine=_MACHINE,
            expected_attempt_ids=[_ATTEMPT_ID],  # type: ignore[arg-type]
            shared_proof_kind="task_cleaned_tombstone",
            shared_proof_ref="ob-1/tombstone",
            shared_proof_digest=_DIGEST_A,
        )


def test_execution_quiescence_summary_validates_state_counts_keys_before_sort_and_non_negative_counts() -> None:
    with pytest.raises(ValidationError):
        ExecutionQuiescenceSummary(
            quiescent=False,
            total_records=3,
            hot_count=1,
            exit_awaiting_shared_count=0,
            shared_settled_count=0,
            cleanup_receipt_issued_count=0,
            pending_handoff_count=0,
            state_counts={"running": 1, 1: 2},  # type: ignore[dict-item]
        )
    with pytest.raises(ValidationError):
        ExecutionQuiescenceSummary(
            quiescent=False,
            total_records=1,
            hot_count=0,
            exit_awaiting_shared_count=0,
            shared_settled_count=0,
            cleanup_receipt_issued_count=0,
            pending_handoff_count=0,
            state_counts={"": 1},
        )
    for bad_field in (
        "total_records",
        "hot_count",
        "exit_awaiting_shared_count",
        "shared_settled_count",
        "cleanup_receipt_issued_count",
        "pending_handoff_count",
        "launch_unverifiable_count",
    ):
        kwargs: dict[str, int | bool] = {
            "quiescent": False,
            "total_records": 0,
            "hot_count": 0,
            "exit_awaiting_shared_count": 0,
            "shared_settled_count": 0,
            "cleanup_receipt_issued_count": 0,
            "pending_handoff_count": 0,
            "launch_unverifiable_count": 0,
        }
        kwargs[bad_field] = -1
        with pytest.raises(ValidationError):
            ExecutionQuiescenceSummary(**kwargs)  # type: ignore[arg-type]
