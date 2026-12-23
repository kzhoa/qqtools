"""Pure unit tests for ``qexp_v2.machine.responsibilities`` (no subprocess/multiprocessing/I/O)."""

from __future__ import annotations

from typing import Any

import pytest

from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AttemptId,
    AuthorityStatus,
    BootId,
    Digest,
    EffectStatus,
    Epoch,
    FencingToken,
    GroupName,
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
    TxDecisionStatus,
    TxId,
    TxSubjectKind,
    effective_capabilities,
)
from qqtools.plugins.qexp.machine import responsibilities as resp_mod
from qqtools.plugins.qexp.machine.errors import ResponsibilityTransitionError
from qqtools.plugins.qexp.machine.responsibilities import (
    CAPACITY_HELD_STATES,
    CAPACITY_RELEASED_STATES,
    CLEANUP_RECEIPT_MAX_BYTES,
    RESPONSIBILITY_RECORD_MAX_BYTES,
    BorrowGrant,
    CensusSnapshot,
    CensusSummary,
    CleanupReceipt,
    CloseExistingClaimAction,
    CpuLanePolicy,
    ExternalVramSnapshot,
    HandoffFenceSnapshot,
    HoldAndReconcileAction,
    IssueCleanupReceipt,
    LocalResponsibilityRecord,
    LocalResponsibilityState,
    MarkClaimCommitted,
    MarkClaimProvenNoEffect,
    MarkDetachedHistorical,
    MarkLaunchAuthorized,
    MarkLaunchPending,
    MarkLaunchUnverifiable,
    MarkLive,
    MarkLocalExited,
    MarkSharedSettled,
    MarkTerminating,
    MarkUnstartedClosed,
    OccupancySnapshot,
    ReleaseClaimOfferAction,
    ReservationMatch,
    ResponsibilityExecution,
    ResponsibilityIdentity,
    ResponsibilityResources,
    ResponsibilitySendGate,
    ResponsibilitySettlement,
    RetainProcessAndEvidenceAction,
    RetireResponsibility,
    ScopedResolution,
    VerifyTombstoneAndSettleAction,
    WritersQuiescentProof,
    route_resolution,
    validate_and_apply_transition,
)
from qqtools.plugins.qexp.storage.codec import canonical_json_digest

_TS0 = "2026-12-20T14:49:58Z"
_TS1 = "2026-12-20T14:50:00Z"
_TS2 = "2026-12-20T14:50:05Z"

_RUNTIME_ID = RuntimeId("a" * 64)
_PROJECT_ID = ProjectId("proj_0123456789ab")
_SHARED_ROOT = "/mnt/shared/exp1/.qexp"
_MACHINE_NAME = MachineName("gpu-node-01")
_BINDING_GEN = Incarnation("7f3c9d1a2b4e4c8fa10b2c3d4e5f6071")
_TASK_ID = TaskId("0123456789ab")
_OTHER_TASK_ID = TaskId("abcdefghjkm0")
_ATTEMPT_ID = AttemptId(_TASK_ID, 1)
_OTHER_ATTEMPT_ID = AttemptId(_TASK_ID, 2)
_ACQ_ID = AcquisitionId("acq0123456789abcdef0123456789abc")
_OTHER_ACQ_ID = AcquisitionId("acqfffffffffffffffffffffffffffff")
_FENCING = FencingToken(7)
_TX_ID = TxId("tx-claim-001")
_OTHER_TX_ID = TxId("tx-other-999")
_EPOCH = Epoch(3)
_REQ_ID = RequestId("req-001")
_LAUNCH_ID = LaunchId("launch-001")
_NONCE = Nonce("0123456789abcdef")
_OTHER_NONCE = Nonce("fedcba9876543210")
_HOST_ID = HostId("host-abc-123")
_BOOT_ID = BootId("12345678-1234-4234-8234-123456789abc")
_OP_ID = OperationId("op-cleanup-001")
_DIGEST_A = Digest("1" * 64)
_DIGEST_B = Digest("2" * 64)
_REASON = ReasonRef(namespace="machine", code="test_reason")

_LIVE_AGENT_CAPS = effective_capabilities(PrincipalKind.LIVE_AGENT)
_CLI_DRAIN_CAPS = effective_capabilities(PrincipalKind.CLI_DRAIN)


def _make_claimant(*, runner_nonce: Nonce = _NONCE, wrapper_pid: int = 1234) -> LaunchClaimant:
    return LaunchClaimant(
        runtime_id=_RUNTIME_ID,
        project_id=_PROJECT_ID,
        binding_gen=_BINDING_GEN,
        acquisition_id=_ACQ_ID,
        attempt_id=_ATTEMPT_ID,
        fencing_token=_FENCING,
        launch_id=_LAUNCH_ID,
        runner_nonce=runner_nonce,
        host_id=_HOST_ID,
        boot_id=_BOOT_ID,
        pid_ns=4026531836,
        wrapper_pid=wrapper_pid,
        wrapper_start_ticks=55555,
    )


def _make_process_identity() -> ProcessIdentity:
    return ProcessIdentity(
        host_id=_HOST_ID,
        boot_id=_BOOT_ID,
        pid_ns=4026531836,
        wrapper_pid=1234,
        wrapper_start_ticks=55555,
        process_group_id=1235,
        process_group_start_ticks=55556,
    )


def _make_quiescent_proof(
    *,
    pgid_absent_verified: bool = True,
    wrapper_absent_verified: bool = True,
    launch_gate_sealed_or_consumed: bool = True,
) -> WritersQuiescentProof:
    return WritersQuiescentProof(
        host_id=_HOST_ID,
        boot_id=_BOOT_ID,
        pgid_absent_verified=pgid_absent_verified,
        wrapper_absent_verified=wrapper_absent_verified,
        launch_gate_sealed_or_consumed=launch_gate_sealed_or_consumed,
        verified_at=_TS2,
    )


def _make_receipt(
    *,
    receipt_id: str = "rcpt-001",
    acquisition_id: AcquisitionId = _ACQ_ID,
    runtime_id: RuntimeId = _RUNTIME_ID,
    project_id: ProjectId = _PROJECT_ID,
    binding_generation: Incarnation = _BINDING_GEN,
    task_id: TaskId = _TASK_ID,
    attempt_id: AttemptId | None = _ATTEMPT_ID,
    attempt_number: int | None = 1,
    fencing_token: FencingToken | None = _FENCING,
    operation_id: OperationId | None = _OP_ID,
    shared_proof_ref: str = "tx-terminal-001",
    proof: WritersQuiescentProof | None = None,
) -> CleanupReceipt:
    return CleanupReceipt(
        schema_version=2,
        receipt_id=receipt_id,
        issued_at=_TS2,
        issued_by_principal="live_agent",
        runtime_id=runtime_id,
        project_id=project_id,
        binding_generation=binding_generation,
        acquisition_id=acquisition_id,
        task_id=task_id,
        attempt_id=attempt_id,
        attempt_number=attempt_number,
        fencing_token=fencing_token,
        operation_id=operation_id,
        shared_proof_kind="terminal_attempt",
        shared_proof_ref=shared_proof_ref,
        shared_proof_digest=_DIGEST_A,
        capacity_released_at=_TS1,
        writers_quiescent_proof=_make_quiescent_proof() if proof is None else proof,
    )


_UNSET: Any = object()


def _make_record(
    state: LocalResponsibilityState,
    *,
    lane: str = "gpu",
    send_tx_id: Any = _UNSET,
    attempt_id: Any = _UNSET,
    attempt_number: Any = _UNSET,
    fencing_token: Any = _UNSET,
    evidence_dir_created: bool = False,
    launch_id: LaunchId | None = None,
    launch_claimant: LaunchClaimant | None = None,
    local_exit_proof: dict[str, Any] | None = None,
    cleanup_receipt: CleanupReceipt | None = None,
) -> LocalResponsibilityRecord:
    resolved_send_tx_id: TxId | None = (
        (None if state is LocalResponsibilityState.RESERVED_UNSENT else _TX_ID) if send_tx_id is _UNSET else send_tx_id
    )
    pre_claim = state in (LocalResponsibilityState.RESERVED_UNSENT, LocalResponsibilityState.MAY_HAVE_SENT)
    resolved_attempt_id: AttemptId | None = (None if pre_claim else _ATTEMPT_ID) if attempt_id is _UNSET else attempt_id
    resolved_attempt_number: int | None = (None if pre_claim else 1) if attempt_number is _UNSET else attempt_number
    resolved_fencing_token: FencingToken | None = (
        (None if pre_claim else _FENCING) if fencing_token is _UNSET else fencing_token
    )
    if state is LocalResponsibilityState.CLEANUP_RECEIPT_ISSUED and cleanup_receipt is None:
        cleanup_receipt = _make_receipt(
            attempt_id=resolved_attempt_id,
            attempt_number=resolved_attempt_number,
            fencing_token=resolved_fencing_token,
        )
    resolved_launch_id = (
        _LAUNCH_ID
        if launch_id is None and launch_claimant is None and state is LocalResponsibilityState.LAUNCH_INTENT
        else launch_id
    )
    exited_states = (
        LocalResponsibilityState.EXIT_AWAITING_SHARED,
        LocalResponsibilityState.SHARED_SETTLED,
        LocalResponsibilityState.CLEANUP_RECEIPT_ISSUED,
    )
    resolved_exit_proof = (
        {"unstarted_closed": True} if local_exit_proof is None and state in exited_states else local_exit_proof
    )
    settlement = (
        ResponsibilitySettlement(
            shared_outcome="succeeded",
            shared_proof_kind="terminal_attempt",
            shared_proof_ref="tx-terminal-001",
            shared_proof_digest=_DIGEST_A,
            shared_settled_at=_TS1,
        )
        if state in (LocalResponsibilityState.SHARED_SETTLED, LocalResponsibilityState.CLEANUP_RECEIPT_ISSUED)
        else ResponsibilitySettlement()
    )
    resources = (
        ResponsibilityResources(
            lane="gpu",
            gpu_ids=(0, 1),
            cpu_slots=None,
            admission_role="primary",
            admitted_as_borrow=False,
            borrow_grant_id=None,
            gpu_limit_gpus=4,
            group_worker_set_epoch=12,
            worker_state_epoch=3,
        )
        if lane == "gpu"
        else ResponsibilityResources(
            lane="cpu",
            gpu_ids=None,
            cpu_slots=4,
            admission_role="borrow",
            admitted_as_borrow=True,
            borrow_grant_id="grant-1",
            gpu_limit_gpus=None,
            group_worker_set_epoch=None,
            worker_state_epoch=None,
        )
    )
    return LocalResponsibilityRecord(
        schema_version=2,
        acquisition_id=_ACQ_ID,
        rev=5,
        state=state,
        capacity_held=(state in CAPACITY_HELD_STATES),
        identity=ResponsibilityIdentity(
            runtime_id=_RUNTIME_ID,
            project_id=_PROJECT_ID,
            shared_root=_SHARED_ROOT,
            machine_name=_MACHINE_NAME,
            binding_generation=_BINDING_GEN,
            task_id=_TASK_ID,
            group_name=GroupName("grp-alpha"),
            attempt_id=resolved_attempt_id,
            attempt_number=resolved_attempt_number,
            fencing_token=resolved_fencing_token,
        ),
        resources=resources,
        send_gate=ResponsibilitySendGate(
            tx_id=resolved_send_tx_id,
            executor_epoch=_EPOCH if resolved_send_tx_id is not None else None,
            request_id=_REQ_ID if resolved_send_tx_id is not None else None,
            committed_at=_TS1 if resolved_send_tx_id is not None else None,
        ),
        execution=ResponsibilityExecution(
            launch_id=resolved_launch_id,
            launch_claimant=launch_claimant,
            process_identity=_make_process_identity() if state is LocalResponsibilityState.LIVE else None,
            process_created_at=_TS1 if state is LocalResponsibilityState.LIVE else None,
            launch_unverifiable_intent_digest=(
                _DIGEST_A if state is LocalResponsibilityState.LAUNCH_UNVERIFIABLE else None
            ),
            launch_unverifiable_reason=_REASON if state is LocalResponsibilityState.LAUNCH_UNVERIFIABLE else None,
            evidence_dir_created=evidence_dir_created,
            termination_decision_id="dec-1" if state is LocalResponsibilityState.TERMINATING else None,
            termination_reason="cancelled" if state is LocalResponsibilityState.TERMINATING else None,
            termination_requested_at=_TS1 if state is LocalResponsibilityState.TERMINATING else None,
            local_exited_at=_TS1 if state in exited_states else None,
            local_exit_proof=resolved_exit_proof,
        ),
        settlement=settlement,
        cleanup_receipt=cleanup_receipt,
        created_at=_TS0,
        updated_at=_TS1,
    )


def _all_transitions_for(receipt: CleanupReceipt) -> dict[str, Any]:
    return {
        "MarkClaimCommitted": MarkClaimCommitted(
            attempt_id=_ATTEMPT_ID,
            attempt_number=1,
            fencing_token=_FENCING,
            claim_tx_id=_TX_ID,
        ),
        "MarkClaimProvenNoEffect": MarkClaimProvenNoEffect(
            tx_id=_TX_ID,
            reconcile_proof={"decision": "sealed_rejected"},
        ),
        "MarkLaunchAuthorized": MarkLaunchAuthorized(launch_id=_LAUNCH_ID, evidence_dir_created=True),
        "MarkLaunchPending": MarkLaunchPending(claimant=_make_claimant()),
        "MarkLive": MarkLive(process_identity=_make_process_identity(), process_created_at=_TS2),
        "MarkLaunchUnverifiable": MarkLaunchUnverifiable(intent_digest=_DIGEST_A, reason=_REASON),
        "MarkDetachedHistorical": MarkDetachedHistorical(supersede_tx_id=_OTHER_TX_ID),
        "MarkTerminating": MarkTerminating(decision_id="dec-1", cause="cancelled", release_due_effect_id="rd-1"),
        "MarkLocalExited": MarkLocalExited(exit_proof={"pgid_absent": True}, reason=_REASON),
        "MarkUnstartedClosed": MarkUnstartedClosed(
            aborted_digest=None,
            shared_settled=False,
        ),
        "MarkSharedSettled": MarkSharedSettled(
            shared_outcome="succeeded",
            shared_proof_kind="terminal_attempt",
            shared_proof_ref="tx-terminal-001",
            shared_proof_digest=_DIGEST_A,
        ),
        "IssueCleanupReceipt": IssueCleanupReceipt(receipt=receipt),
        "RetireResponsibility": RetireResponsibility(receipt_id=receipt.receipt_id, receipt_digest=receipt.digest()),
    }


_EXPECTED_LEGAL_TARGETS: dict[tuple[LocalResponsibilityState, str], LocalResponsibilityState | None] = {
    (LocalResponsibilityState.MAY_HAVE_SENT, "MarkClaimCommitted"): LocalResponsibilityState.AUTH_PENDING,
    (LocalResponsibilityState.MAY_HAVE_SENT, "MarkClaimProvenNoEffect"): None,
    (LocalResponsibilityState.AUTH_PENDING, "MarkLaunchAuthorized"): LocalResponsibilityState.LAUNCH_INTENT,
    (LocalResponsibilityState.AUTH_PENDING, "MarkLaunchPending"): LocalResponsibilityState.LAUNCH_INTENT,
    (LocalResponsibilityState.LAUNCH_INTENT, "MarkLaunchPending"): LocalResponsibilityState.LAUNCH_INTENT,
    (LocalResponsibilityState.LAUNCH_INTENT, "MarkLive"): LocalResponsibilityState.LIVE,
    (LocalResponsibilityState.LAUNCH_INTENT, "MarkLaunchUnverifiable"): LocalResponsibilityState.LAUNCH_UNVERIFIABLE,
    (LocalResponsibilityState.LIVE, "MarkDetachedHistorical"): LocalResponsibilityState.LIVE,
    (LocalResponsibilityState.AUTH_PENDING, "MarkTerminating"): LocalResponsibilityState.TERMINATING,
    (LocalResponsibilityState.LAUNCH_INTENT, "MarkTerminating"): LocalResponsibilityState.TERMINATING,
    (LocalResponsibilityState.LIVE, "MarkTerminating"): LocalResponsibilityState.TERMINATING,
    (LocalResponsibilityState.LAUNCH_INTENT, "MarkLocalExited"): LocalResponsibilityState.EXIT_AWAITING_SHARED,
    (LocalResponsibilityState.LIVE, "MarkLocalExited"): LocalResponsibilityState.EXIT_AWAITING_SHARED,
    (LocalResponsibilityState.TERMINATING, "MarkLocalExited"): LocalResponsibilityState.EXIT_AWAITING_SHARED,
    (LocalResponsibilityState.AUTH_PENDING, "MarkUnstartedClosed"): LocalResponsibilityState.EXIT_AWAITING_SHARED,
    (LocalResponsibilityState.LAUNCH_INTENT, "MarkUnstartedClosed"): LocalResponsibilityState.EXIT_AWAITING_SHARED,
    (LocalResponsibilityState.EXIT_AWAITING_SHARED, "MarkSharedSettled"): LocalResponsibilityState.SHARED_SETTLED,
    (LocalResponsibilityState.SHARED_SETTLED, "IssueCleanupReceipt"): LocalResponsibilityState.CLEANUP_RECEIPT_ISSUED,
    (LocalResponsibilityState.CLEANUP_RECEIPT_ISSUED, "RetireResponsibility"): None,
}


# ---------------------------------------------------------------------------
# 1. State partition, tier, and constants
# ---------------------------------------------------------------------------


def test_state_partition_and_tier_invariants() -> None:
    all_states = set(LocalResponsibilityState)
    assert len(all_states) == 10
    assert len(CAPACITY_HELD_STATES) == 7
    assert len(CAPACITY_RELEASED_STATES) == 3
    assert CAPACITY_HELD_STATES.isdisjoint(CAPACITY_RELEASED_STATES)
    assert CAPACITY_HELD_STATES | CAPACITY_RELEASED_STATES == all_states

    assert RESPONSIBILITY_RECORD_MAX_BYTES == 32_768
    assert CLEANUP_RECEIPT_MAX_BYTES == 4_096

    for state in all_states:
        rec = _make_record(state)
        if state in CAPACITY_HELD_STATES:
            assert rec.tier == "HOT"
            assert rec.capacity_held is True
        elif state is LocalResponsibilityState.EXIT_AWAITING_SHARED:
            assert rec.tier == "DRAIN_SHARED"
            assert rec.capacity_held is False
        else:
            assert rec.tier == "CLEANUP"
            assert rec.capacity_held is False


# ---------------------------------------------------------------------------
# 2. Exhaustive 10-state x 13-transition matrix
# ---------------------------------------------------------------------------


def test_exhaustive_10_by_13_transition_matrix() -> None:
    receipt = _make_receipt()
    transitions = _all_transitions_for(receipt)
    assert len(transitions) == 13

    release_transitions_observed: set[str] = set()

    for state in LocalResponsibilityState:
        record = _make_record(
            state, cleanup_receipt=receipt if state is LocalResponsibilityState.CLEANUP_RECEIPT_ISSUED else None
        )
        for name, transition in transitions.items():
            key = (state, name)
            if key in _EXPECTED_LEGAL_TARGETS:
                expected_target = _EXPECTED_LEGAL_TARGETS[key]
                result = validate_and_apply_transition(
                    record,
                    transition,
                    capabilities=_LIVE_AGENT_CAPS,
                    updated_at=_TS2,
                )
                if expected_target is None:
                    assert result is None
                else:
                    assert result is not None
                    assert result.state is expected_target
                    assert result.rev == record.rev + 1
                    assert result.updated_at == _TS2
                    assert result.capacity_held == (expected_target in CAPACITY_HELD_STATES)
                    if record.capacity_held and not result.capacity_held:
                        release_transitions_observed.add(name)
            else:
                with pytest.raises(ResponsibilityTransitionError):
                    validate_and_apply_transition(
                        record,
                        transition,
                        capabilities=_LIVE_AGENT_CAPS,
                        updated_at=_TS2,
                    )

    assert release_transitions_observed == {"MarkLocalExited", "MarkUnstartedClosed"}


def test_cli_drain_never_mutates_any_held_record_and_only_issues_or_retires() -> None:
    receipt = _make_receipt()
    transitions = _all_transitions_for(receipt)

    for state in CAPACITY_HELD_STATES:
        record = _make_record(state)
        for name, transition in transitions.items():
            with pytest.raises(ResponsibilityTransitionError) as exc_info:
                validate_and_apply_transition(
                    record,
                    transition,
                    capabilities=_CLI_DRAIN_CAPS,
                    updated_at=_TS2,
                )
            if name in {"IssueCleanupReceipt", "RetireResponsibility"}:
                expected_code = (
                    "launch_unverifiable_locked"
                    if state is LocalResponsibilityState.LAUNCH_UNVERIFIABLE
                    else "illegal_state_transition"
                )
                assert exc_info.value.code == expected_code
            else:
                assert exc_info.value.code == "capability_denied"

    # CLI_DRAIN cannot run MarkSharedSettled from EXIT_AWAITING_SHARED
    exit_rec = _make_record(LocalResponsibilityState.EXIT_AWAITING_SHARED)
    with pytest.raises(ResponsibilityTransitionError) as exc_info:
        validate_and_apply_transition(
            exit_rec,
            transitions["MarkSharedSettled"],
            capabilities=_CLI_DRAIN_CAPS,
            updated_at=_TS2,
        )
    assert exc_info.value.code == "capability_denied"

    # CLI_DRAIN can issue receipt on SHARED_SETTLED and retire on CLEANUP_RECEIPT_ISSUED
    settled_rec = _make_record(LocalResponsibilityState.SHARED_SETTLED)
    issued = validate_and_apply_transition(
        settled_rec,
        IssueCleanupReceipt(receipt=receipt),
        capabilities=_CLI_DRAIN_CAPS,
        updated_at=_TS2,
    )
    assert issued is not None
    assert issued.state is LocalResponsibilityState.CLEANUP_RECEIPT_ISSUED
    unlinked = validate_and_apply_transition(
        issued,
        RetireResponsibility(receipt_id=receipt.receipt_id, receipt_digest=receipt.digest()),
        capabilities=_CLI_DRAIN_CAPS,
        updated_at=_TS2,
    )
    assert unlinked is None


def test_transition_specific_invariants() -> None:
    # MarkLaunchPending idempotent for same claimant, rejects different claimant
    same_claimant = _make_claimant()
    other_claimant = _make_claimant(runner_nonce=_OTHER_NONCE)
    rec = _make_record(LocalResponsibilityState.AUTH_PENDING, launch_id=_LAUNCH_ID)
    pending1 = validate_and_apply_transition(
        rec,
        MarkLaunchPending(claimant=same_claimant),
        capabilities=_LIVE_AGENT_CAPS,
        updated_at=_TS2,
    )
    assert pending1 is not None
    assert pending1.state is LocalResponsibilityState.LAUNCH_INTENT
    assert pending1.execution.launch_claimant == same_claimant

    pending2 = validate_and_apply_transition(
        pending1,
        MarkLaunchPending(claimant=same_claimant),
        capabilities=_LIVE_AGENT_CAPS,
        updated_at=_TS2,
    )
    assert pending2 is not None
    assert pending2.rev == pending1.rev + 1

    with pytest.raises(ResponsibilityTransitionError) as exc_info:
        validate_and_apply_transition(
            pending1,
            MarkLaunchPending(claimant=other_claimant),
            capabilities=_LIVE_AGENT_CAPS,
            updated_at=_TS2,
        )
    assert exc_info.value.code == "launch_claimant_conflict"

    # MarkUnstartedClosed with aborted_digest=None and shared_settled=True -> SHARED_SETTLED
    closed_settled = validate_and_apply_transition(
        rec,
        MarkUnstartedClosed(
            aborted_digest=None,
            shared_settled=True,
            shared_proof_ref="tx-close-1",
            shared_proof_digest=_DIGEST_A,
        ),
        capabilities=_LIVE_AGENT_CAPS,
        updated_at=_TS2,
    )
    assert closed_settled is not None
    assert closed_settled.state is LocalResponsibilityState.SHARED_SETTLED
    assert closed_settled.capacity_held is False
    assert closed_settled.settlement.shared_proof_ref == "tx-close-1"
    assert closed_settled.settlement.shared_proof_digest == _DIGEST_A
    assert closed_settled.settlement.shared_settled_at == _TS2
    assert LocalResponsibilityRecord.from_dict(closed_settled.to_dict()) == closed_settled

    with pytest.raises(ResponsibilityTransitionError):
        MarkUnstartedClosed(aborted_digest=None, shared_settled=True, shared_proof_ref=None)
    with pytest.raises(ResponsibilityTransitionError) as exc_digest:
        MarkUnstartedClosed(aborted_digest=None, shared_settled=True, shared_proof_ref="tx-close-1")
    assert exc_digest.value.code == "missing_shared_proof_digest"

    # MarkClaimProvenNoEffect rejects mismatched tx_id and existing evidence dir
    may_sent = _make_record(LocalResponsibilityState.MAY_HAVE_SENT, send_tx_id=_TX_ID, evidence_dir_created=False)
    with pytest.raises(ResponsibilityTransitionError):
        validate_and_apply_transition(
            may_sent,
            MarkClaimProvenNoEffect(tx_id=_OTHER_TX_ID, reconcile_proof={"ok": True}),
            capabilities=_LIVE_AGENT_CAPS,
            updated_at=_TS2,
        )
    may_sent_ev = _make_record(LocalResponsibilityState.MAY_HAVE_SENT, send_tx_id=_TX_ID, evidence_dir_created=False)
    ev_exec = ResponsibilityExecution(evidence_dir_created=True)
    object.__setattr__(may_sent_ev, "execution", ev_exec)
    with pytest.raises(ResponsibilityTransitionError) as exc_ev:
        validate_and_apply_transition(
            may_sent_ev,
            MarkClaimProvenNoEffect(tx_id=_TX_ID, reconcile_proof={"ok": True}),
            capabilities=_LIVE_AGENT_CAPS,
            updated_at=_TS2,
        )
    assert exc_ev.value.code == "evidence_dir_exists"

    # MarkClaimCommitted rejects mismatched tx_id
    with pytest.raises(ResponsibilityTransitionError):
        validate_and_apply_transition(
            may_sent,
            MarkClaimCommitted(
                attempt_id=_ATTEMPT_ID,
                attempt_number=1,
                fencing_token=_FENCING,
                claim_tx_id=_OTHER_TX_ID,
            ),
            capabilities=_LIVE_AGENT_CAPS,
            updated_at=_TS2,
        )

    # MarkDetachedHistorical sets detached_historical=True
    live_rec = _make_record(LocalResponsibilityState.LIVE)
    detached = validate_and_apply_transition(
        live_rec,
        MarkDetachedHistorical(supersede_tx_id=_OTHER_TX_ID),
        capabilities=_LIVE_AGENT_CAPS,
        updated_at=_TS2,
    )
    assert detached is not None
    assert detached.state is LocalResponsibilityState.LIVE
    assert detached.execution.detached_historical is True

    # MarkTerminating requires both MUTATE_CAPACITY and SEND_SIGNAL
    with pytest.raises(ResponsibilityTransitionError) as exc_info:
        validate_and_apply_transition(
            live_rec,
            MarkTerminating(decision_id="dec-1", cause="cancel"),
            capabilities=PrincipalCapabilities.MUTATE_CAPACITY,
            updated_at=_TS2,
        )
    assert exc_info.value.code == "capability_denied"

    # MarkSharedSettled requires both MUTATE_CAPACITY and RECONCILE_SETTLED_CLEANUP
    exit_rec = _make_record(LocalResponsibilityState.EXIT_AWAITING_SHARED)
    settle_t = MarkSharedSettled(
        shared_outcome="cleaned",
        shared_proof_kind="task_cleaned_tombstone",
        shared_proof_ref="tombstone:001",
        shared_proof_digest=_DIGEST_B,
    )
    with pytest.raises(ResponsibilityTransitionError):
        validate_and_apply_transition(
            exit_rec,
            settle_t,
            capabilities=PrincipalCapabilities.MUTATE_CAPACITY,
            updated_at=_TS2,
        )
    settled = validate_and_apply_transition(exit_rec, settle_t, capabilities=_LIVE_AGENT_CAPS, updated_at=_TS2)
    assert settled is not None
    assert settled.settlement.task_cleaned_tombstone is True

    # IssueCleanupReceipt rejects mismatched identity and non-quiescent proof
    for bad_receipt in (
        _make_receipt(acquisition_id=_OTHER_ACQ_ID),
        _make_receipt(runtime_id=RuntimeId("b" * 64)),
        _make_receipt(project_id=ProjectId("proj_other")),
        _make_receipt(binding_generation=Incarnation("other-gen")),
        _make_receipt(attempt_id=_OTHER_ATTEMPT_ID, attempt_number=2),
        _make_receipt(fencing_token=FencingToken(9)),
        _make_receipt(proof=_make_quiescent_proof(pgid_absent_verified=False)),
        _make_receipt(proof=_make_quiescent_proof(wrapper_absent_verified=False)),
        _make_receipt(proof=_make_quiescent_proof(launch_gate_sealed_or_consumed=False)),
    ):
        with pytest.raises(ResponsibilityTransitionError):
            validate_and_apply_transition(
                settled,
                IssueCleanupReceipt(receipt=bad_receipt),
                capabilities=_LIVE_AGENT_CAPS,
                updated_at=_TS2,
            )

    # RetireResponsibility rejects mismatched receipt_id or receipt_digest
    valid_receipt = _make_receipt()
    issued = validate_and_apply_transition(
        settled,
        IssueCleanupReceipt(receipt=valid_receipt),
        capabilities=_LIVE_AGENT_CAPS,
        updated_at=_TS2,
    )
    assert issued is not None
    with pytest.raises(ResponsibilityTransitionError) as exc_info:
        validate_and_apply_transition(
            issued,
            RetireResponsibility(receipt_id="rcpt-wrong", receipt_digest=valid_receipt.digest()),
            capabilities=_LIVE_AGENT_CAPS,
            updated_at=_TS2,
        )
    assert exc_info.value.code == "receipt_id_mismatch"
    with pytest.raises(ResponsibilityTransitionError) as exc_info:
        validate_and_apply_transition(
            issued,
            RetireResponsibility(receipt_id=valid_receipt.receipt_id, receipt_digest=_DIGEST_B),
            capabilities=_LIVE_AGENT_CAPS,
            updated_at=_TS2,
        )
    assert exc_info.value.code == "receipt_digest_mismatch"


def test_launch_unverifiable_rejects_every_transition() -> None:
    receipt = _make_receipt()
    locked = _make_record(LocalResponsibilityState.LAUNCH_UNVERIFIABLE)
    for transition in _all_transitions_for(receipt).values():
        with pytest.raises(ResponsibilityTransitionError) as exc_info:
            validate_and_apply_transition(
                locked,
                transition,
                capabilities=_LIVE_AGENT_CAPS,
                updated_at=_TS2,
            )
        assert exc_info.value.code == "launch_unverifiable_locked"


# ---------------------------------------------------------------------------
# 3. route_resolution full decision matrix
# ---------------------------------------------------------------------------


def _make_resolution(
    *,
    authority_status: AuthorityStatus = AuthorityStatus.CURRENT,
    effect_status: EffectStatus = EffectStatus.PROVEN_NO_EFFECT,
    subject_kind: TxSubjectKind = TxSubjectKind.COMMIT_CLAIM,
    decision: TxDecisionStatus = TxDecisionStatus.SEALED_REJECTED,
    task_id: TaskId = _TASK_ID,
    attempt_id: AttemptId | None = None,
    acquisition_id: AcquisitionId | None = _ACQ_ID,
    tx_id: TxId = _TX_ID,
) -> ScopedResolution:
    return ScopedResolution(
        authority_status=authority_status,
        effect_status=effect_status,
        subject_kind=subject_kind,
        decision=decision,
        task_id=task_id,
        attempt_id=attempt_id,
        acquisition_id=acquisition_id,
        tx_id=tx_id,
        input_digest=_DIGEST_A,
        current_disposition="reconciled",
    )


def test_route_resolution_decision_matrix() -> None:
    may_sent = _make_record(
        LocalResponsibilityState.MAY_HAVE_SENT,
        attempt_id=None,
        attempt_number=None,
        fencing_token=None,
    )
    auth_pending = _make_record(LocalResponsibilityState.AUTH_PENDING)
    live = _make_record(LocalResponsibilityState.LIVE)

    # Record missing -> Hold
    assert isinstance(route_resolution(None, _make_resolution()), HoldAndReconcileAction)

    # STALE_FENCED / UNKNOWN -> Hold (even for TASK_CLEANED and COMMIT_CLAIM)
    assert isinstance(
        route_resolution(may_sent, _make_resolution(authority_status=AuthorityStatus.STALE_FENCED)),
        HoldAndReconcileAction,
    )
    assert isinstance(
        route_resolution(
            may_sent,
            _make_resolution(
                authority_status=AuthorityStatus.STALE_FENCED,
                decision=TxDecisionStatus.TASK_CLEANED,
            ),
        ),
        HoldAndReconcileAction,
    )
    assert isinstance(
        route_resolution(may_sent, _make_resolution(effect_status=EffectStatus.UNKNOWN)),
        HoldAndReconcileAction,
    )

    # Identity mismatches -> Hold
    assert isinstance(
        route_resolution(may_sent, _make_resolution(acquisition_id=_OTHER_ACQ_ID)),
        HoldAndReconcileAction,
    )
    assert isinstance(
        route_resolution(may_sent, _make_resolution(task_id=_OTHER_TASK_ID)),
        HoldAndReconcileAction,
    )
    assert isinstance(
        route_resolution(
            live, _make_resolution(attempt_id=_OTHER_ATTEMPT_ID, subject_kind=TxSubjectKind.TERMINAL_ATTEMPT)
        ),
        HoldAndReconcileAction,
    )

    # TASK_CLEANED -> VerifyTombstoneAndSettleAction (never ReleaseClaimOfferAction)
    tombstone_action = route_resolution(
        may_sent,
        _make_resolution(
            effect_status=EffectStatus.PROVEN_NO_EFFECT,
            decision=TxDecisionStatus.TASK_CLEANED,
        ),
    )
    assert isinstance(tombstone_action, VerifyTombstoneAndSettleAction)
    assert tombstone_action.task_id == _TASK_ID
    assert tombstone_action.input_digest == _DIGEST_A

    # Exact match CURRENT + PROVEN_NO_EFFECT + COMMIT_CLAIM + SEALED_REJECTED -> ReleaseClaimOfferAction
    release_action = route_resolution(may_sent, _make_resolution())
    assert isinstance(release_action, ReleaseClaimOfferAction)
    assert release_action.acquisition_id == _ACQ_ID
    assert release_action.tx_id == _TX_ID

    # COMMIT_CLAIM wrong state / wrong tx_id / unexpected attempt_id -> Hold
    assert isinstance(route_resolution(auth_pending, _make_resolution()), HoldAndReconcileAction)
    assert isinstance(route_resolution(may_sent, _make_resolution(tx_id=_OTHER_TX_ID)), HoldAndReconcileAction)
    assert isinstance(route_resolution(may_sent, _make_resolution(attempt_id=_ATTEMPT_ID)), HoldAndReconcileAction)

    # Denied AUTHORIZE_LAUNCH -> CloseExistingClaimAction
    close_action = route_resolution(
        auth_pending,
        _make_resolution(subject_kind=TxSubjectKind.AUTHORIZE_LAUNCH, attempt_id=_ATTEMPT_ID),
    )
    assert isinstance(close_action, CloseExistingClaimAction)
    assert close_action.acquisition_id == _ACQ_ID

    # Denied TERMINATION_SIGNAL / TERMINAL_ATTEMPT / HISTORICAL_TERMINAL -> RetainProcessAndEvidenceAction
    for subject in (
        TxSubjectKind.TERMINATION_SIGNAL,
        TxSubjectKind.TERMINAL_ATTEMPT,
        TxSubjectKind.HISTORICAL_TERMINAL,
    ):
        retain = route_resolution(live, _make_resolution(subject_kind=subject, attempt_id=_ATTEMPT_ID))
        assert isinstance(retain, RetainProcessAndEvidenceAction)
        assert retain.subject_kind is subject

    # Denied TASK_WORKLOAD_MUTATION, PARTIAL, and COMMITTED -> Hold
    assert isinstance(
        route_resolution(live, _make_resolution(subject_kind=TxSubjectKind.TASK_WORKLOAD_MUTATION)),
        HoldAndReconcileAction,
    )
    assert isinstance(
        route_resolution(may_sent, _make_resolution(effect_status=EffectStatus.PARTIAL)),
        HoldAndReconcileAction,
    )
    assert isinstance(
        route_resolution(
            may_sent,
            _make_resolution(effect_status=EffectStatus.COMMITTED, decision=TxDecisionStatus.COMMITTED),
        ),
        HoldAndReconcileAction,
    )


# ---------------------------------------------------------------------------
# 4. Serialization round-trip, strict validation, and byte limits
# ---------------------------------------------------------------------------


def test_cleanup_receipt_round_trip_digest_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    receipt = _make_receipt()
    data = receipt.to_dict()
    assert len(data) == 18  # schema_version + 17 payload fields
    restored = CleanupReceipt.from_dict(data)
    assert restored == receipt
    assert receipt.digest() == Digest(canonical_json_digest(data))

    # Unknown / missing key rejection
    bad_extra = dict(data)
    bad_extra["unexpected"] = 1
    with pytest.raises(ResponsibilityTransitionError):
        CleanupReceipt.from_dict(bad_extra)

    bad_missing = dict(data)
    del bad_missing["receipt_id"]
    with pytest.raises(ResponsibilityTransitionError):
        CleanupReceipt.from_dict(bad_missing)

    # bool-as-int / int-as-bool rejection
    for field_name in ("schema_version", "attempt_number", "fencing_token"):
        bad_bool = dict(data)
        bad_bool[field_name] = True
        with pytest.raises(ResponsibilityTransitionError):
            CleanupReceipt.from_dict(bad_bool)

    bad_proof = dict(data)
    bad_proof["writers_quiescent_proof"] = dict(data["writers_quiescent_proof"])
    bad_proof["writers_quiescent_proof"]["pgid_absent_verified"] = 1
    with pytest.raises(ResponsibilityTransitionError):
        CleanupReceipt.from_dict(bad_proof)

    # Nested unknown key rejection
    bad_proof_extra = dict(data)
    bad_proof_extra["writers_quiescent_proof"] = dict(data["writers_quiescent_proof"], extra=True)
    with pytest.raises(ResponsibilityTransitionError):
        CleanupReceipt.from_dict(bad_proof_extra)

    # 4 KiB byte-limit enforcement
    monkeypatch.setattr(resp_mod, "CLEANUP_RECEIPT_MAX_BYTES", len(canonical_json_digest(data)) + 10)
    with pytest.raises(ResponsibilityTransitionError) as exc_info:
        _make_receipt()
    assert exc_info.value.code == "record_too_large"


def test_responsibility_record_round_trip_and_strict_invariants() -> None:
    gpu_rec = _make_record(
        LocalResponsibilityState.CLEANUP_RECEIPT_ISSUED,
        lane="gpu",
        launch_id=_LAUNCH_ID,
        launch_claimant=_make_claimant(),
        local_exit_proof={"exit_code": 0, "pgid_absent": True, "nested": [1, True, "ok"]},
    )
    gpu_dict = gpu_rec.to_dict()
    assert LocalResponsibilityRecord.from_dict(gpu_dict, expected_acquisition_id=_ACQ_ID) == gpu_rec

    cpu_rec = _make_record(LocalResponsibilityState.RESERVED_UNSENT, lane="cpu")
    assert LocalResponsibilityRecord.from_dict(cpu_rec.to_dict()) == cpu_rec

    # expected_acquisition_id mismatch
    with pytest.raises(ResponsibilityTransitionError) as exc_info:
        LocalResponsibilityRecord.from_dict(gpu_dict, expected_acquisition_id=_OTHER_ACQ_ID)
    assert exc_info.value.code == "acquisition_id_mismatch"

    # Unknown key at top level and nested sections
    bad_top = dict(gpu_dict, extra_field=1)
    with pytest.raises(ResponsibilityTransitionError):
        LocalResponsibilityRecord.from_dict(bad_top)

    for section in ("identity", "resources", "send_gate", "execution", "settlement"):
        bad_nested = dict(gpu_dict)
        bad_nested[section] = dict(gpu_dict[section], extra_field="x")
        with pytest.raises(ResponsibilityTransitionError):
            LocalResponsibilityRecord.from_dict(bad_nested)

    # bool-as-int rejection
    bad_rev = dict(gpu_dict, rev=True)
    with pytest.raises(ResponsibilityTransitionError):
        LocalResponsibilityRecord.from_dict(bad_rev)

    bad_schema = dict(gpu_dict, schema_version=True)
    with pytest.raises(ResponsibilityTransitionError):
        LocalResponsibilityRecord.from_dict(bad_schema)

    bad_gpu_bool = dict(gpu_dict)
    bad_gpu_bool["resources"] = dict(gpu_dict["resources"], gpu_ids=[True])
    with pytest.raises(ResponsibilityTransitionError):
        LocalResponsibilityRecord.from_dict(bad_gpu_bool)

    bad_epoch_bool = dict(gpu_dict)
    bad_epoch_bool["send_gate"] = dict(gpu_dict["send_gate"], executor_epoch=False)
    with pytest.raises(ResponsibilityTransitionError):
        LocalResponsibilityRecord.from_dict(bad_epoch_bool)

    # capacity_held invariant mismatch
    bad_held = dict(gpu_dict, capacity_held=True)
    with pytest.raises(ResponsibilityTransitionError):
        LocalResponsibilityRecord.from_dict(bad_held)

    # CLEANUP_RECEIPT_ISSUED requires cleanup_receipt
    bad_no_rcpt = dict(gpu_dict, cleanup_receipt=None)
    with pytest.raises(ResponsibilityTransitionError):
        LocalResponsibilityRecord.from_dict(bad_no_rcpt)

    # Non-CLEANUP_RECEIPT_ISSUED forbids cleanup_receipt
    live_dict = _make_record(LocalResponsibilityState.LIVE).to_dict()
    live_dict["cleanup_receipt"] = _make_receipt().to_dict()
    with pytest.raises(ResponsibilityTransitionError):
        LocalResponsibilityRecord.from_dict(live_dict)

    # Lane allocation invariants
    for bad_resources in (
        {"lane": "gpu", "gpu_ids": [], "cpu_slots": None},
        {"lane": "gpu", "gpu_ids": [0, 0], "cpu_slots": None},
        {"lane": "gpu", "gpu_ids": [0], "cpu_slots": 1},
        {"lane": "cpu", "gpu_ids": None, "cpu_slots": 0},
        {"lane": "cpu", "gpu_ids": [0], "cpu_slots": 2},
    ):
        candidate = dict(live_dict)
        candidate["resources"] = dict(live_dict["resources"], **bad_resources)
        with pytest.raises(ResponsibilityTransitionError):
            LocalResponsibilityRecord.from_dict(candidate)

    # Uncanonical shared_root rejection
    for bad_root in ("relative/.qexp", "/mnt/a/../b/.qexp", "/"):
        candidate = dict(live_dict)
        candidate["identity"] = dict(live_dict["identity"], shared_root=bad_root)
        with pytest.raises(ResponsibilityTransitionError):
            LocalResponsibilityRecord.from_dict(candidate)

    # Non-finite float and cycle in local_exit_proof
    with pytest.raises(ResponsibilityTransitionError):
        _make_record(LocalResponsibilityState.EXIT_AWAITING_SHARED, local_exit_proof={"bad": float("nan")})
    with pytest.raises(ResponsibilityTransitionError):
        _make_record(LocalResponsibilityState.EXIT_AWAITING_SHARED, local_exit_proof={"bad": float("inf")})
    cyclic: dict[str, Any] = {}
    cyclic["self"] = cyclic
    with pytest.raises(ResponsibilityTransitionError):
        _make_record(LocalResponsibilityState.EXIT_AWAITING_SHARED, local_exit_proof=cyclic)

    # 32 KiB real byte-limit enforcement
    with pytest.raises(ResponsibilityTransitionError) as exc_info:
        _make_record(
            LocalResponsibilityState.EXIT_AWAITING_SHARED,
            local_exit_proof={"blob": "x" * RESPONSIBILITY_RECORD_MAX_BYTES},
        )
    assert exc_info.value.code == "record_too_large"


def test_supporting_pure_value_types() -> None:
    gpu_rec = _make_record(LocalResponsibilityState.RESERVED_UNSENT, lane="gpu")
    match = ReservationMatch(
        project_id=_PROJECT_ID,
        binding_generation=_BINDING_GEN,
        task_id=_TASK_ID,
        lane="gpu",
        gpu_ids=(1, 0),  # canonicalized to (0, 1)
    )
    assert match.gpu_ids == (0, 1)
    assert match.matches(gpu_rec) is True
    cpu_match = ReservationMatch(
        project_id=_PROJECT_ID,
        binding_generation=_BINDING_GEN,
        task_id=_TASK_ID,
        lane="cpu",
        cpu_slots=2,
    )
    assert cpu_match.matches(gpu_rec) is False

    policy = CpuLanePolicy(schema_version=2, capacity=8, revision=Revision(3))
    assert CpuLanePolicy.from_dict(policy.to_dict()) == policy
    with pytest.raises(ResponsibilityTransitionError):
        CpuLanePolicy.from_dict({"schema_version": 2, "capacity": True, "revision": 3})
    with pytest.raises(ResponsibilityTransitionError):
        CpuLanePolicy.from_dict({"schema_version": 2, "capacity": 8, "revision": 3, "extra": 1})

    grant = BorrowGrant(
        grant_id="grant-001",
        project_id=_PROJECT_ID,
        task_id=_TASK_ID,
        capacity_digest=_DIGEST_A,
        registry_revision=Revision(4),
        expires_mono=123.5,
        lane="gpu",
        gpu_ids=(0,),
    )
    assert grant.gpu_ids == (0,)
    with pytest.raises(ResponsibilityTransitionError):
        BorrowGrant(
            grant_id="grant-bad",
            project_id=_PROJECT_ID,
            task_id=_TASK_ID,
            capacity_digest=_DIGEST_A,
            registry_revision=Revision(4),
            expires_mono=float("inf"),
            lane="cpu",
            cpu_slots=1,
        )

    vram = ExternalVramSnapshot(
        per_gpu_external_mib={0: 256, 1: 0},
        accounting_mode="process_level",
        excluded_idle_gpu_ids=(1,),
        excluded_reasons={1: "idle_job"},
        observed_at=_TS1,
    )
    assert vram.per_gpu_external_mib[0] == 256
    with pytest.raises(TypeError):
        vram.per_gpu_external_mib[2] = 10  # type: ignore[index]
    with pytest.raises(ResponsibilityTransitionError):
        ExternalVramSnapshot(per_gpu_external_mib={0: True}, accounting_mode="process_level")

    fence = HandoffFenceSnapshot(membership_rev=5, pending_count=0)
    assert fence.membership_rev == 5

    occ = OccupancySnapshot(
        held_gpu_ids=frozenset({0, 1}),
        held_cpu_slots=0,
        held_record_count=1,
        drain_shared_count=0,
        cleanup_count=0,
        total_record_count=1,
        backpressure_active=False,
        capacity_uncertain=False,
        census_complete=True,
        per_project_held_gpu_ids={_PROJECT_ID: frozenset({0, 1})},
        per_project_held_cpu_slots={_PROJECT_ID: 0},
    )
    summary = CensusSummary(
        census_complete=True,
        total_records=1,
        hot_count=1,
        drain_shared_count=0,
        cleanup_count=0,
        corrupt_files=(),
        backpressure_active=False,
        capacity_uncertain=False,
    )
    snap = CensusSnapshot(summary=summary, records=(gpu_rec,), occupancy=occ)
    assert snap.summary.hot_count == 1


def test_m2_state_specific_cross_field_invariants_and_round_trip() -> None:
    proc_dict = _make_process_identity()
    proc_payload = {
        "host_id": proc_dict.host_id.value,
        "boot_id": proc_dict.boot_id.value,
        "pid_ns": proc_dict.pid_ns,
        "wrapper_pid": proc_dict.wrapper_pid,
        "wrapper_start_ticks": proc_dict.wrapper_start_ticks,
        "process_group_id": proc_dict.process_group_id,
        "process_group_start_ticks": proc_dict.process_group_start_ticks,
    }
    claimant_obj = _make_claimant()
    claimant_payload = {
        "runtime_id": claimant_obj.runtime_id.value,
        "project_id": claimant_obj.project_id.value,
        "binding_gen": claimant_obj.binding_gen.value,
        "acquisition_id": claimant_obj.acquisition_id.value,
        "attempt_id": claimant_obj.attempt_id.value,
        "fencing_token": claimant_obj.fencing_token.value,
        "launch_id": claimant_obj.launch_id.value,
        "runner_nonce": claimant_obj.runner_nonce.value,
        "host_id": claimant_obj.host_id.value,
        "boot_id": claimant_obj.boot_id.value,
        "pid_ns": claimant_obj.pid_ns,
        "wrapper_pid": claimant_obj.wrapper_pid,
        "wrapper_start_ticks": claimant_obj.wrapper_start_ticks,
    }
    reason_payload = {"namespace": _REASON.namespace, "code": _REASON.code}
    post_claim_identity_samples = {
        "attempt_id": _ATTEMPT_ID.value,
        "attempt_number": 1,
        "fencing_token": _FENCING.value,
    }
    send_gate_samples = {
        "tx_id": _TX_ID.value,
        "executor_epoch": _EPOCH.value,
        "request_id": _REQ_ID.value,
        "committed_at": _TS1,
    }
    exec_samples: dict[str, Any] = {
        "launch_id": _LAUNCH_ID.value,
        "launch_claimant": claimant_payload,
        "process_identity": proc_payload,
        "process_created_at": _TS1,
        "launch_unverifiable_intent_digest": _DIGEST_A.value,
        "launch_unverifiable_reason": reason_payload,
        "detached_historical": True,
        "evidence_dir_created": True,
        "termination_decision_id": "dec-1",
        "termination_reason": "cancelled",
        "termination_requested_at": _TS1,
        "local_exited_at": _TS1,
        "local_exit_proof": {"exit_code": 0},
    }
    settled_proof_samples: dict[str, Any] = {
        "shared_outcome": "succeeded",
        "shared_proof_kind": "terminal_attempt",
        "shared_proof_ref": "tx-terminal-001",
        "shared_proof_digest": _DIGEST_A.value,
        "shared_settled_at": _TS1,
        "task_cleaned_tombstone": True,
    }
    all_settlement_samples = dict(settled_proof_samples, release_due_effect_id="rd-1")

    def _assert_rejects(base: dict[str, Any], section: str, samples: dict[str, Any]) -> None:
        for field_name, bad_value in samples.items():
            bad = dict(base, **{section: dict(base[section], **{field_name: bad_value})})
            with pytest.raises(ResponsibilityTransitionError) as exc_info:
                LocalResponsibilityRecord.from_dict(bad)
            assert exc_info.value.code == "state_invariant_violated", (base["state"], section, field_name)

    # Tampered RESERVED_UNSENT flipped directly to SHARED_SETTLED without claim/attempt/settlement proof.
    reserved_dict = _make_record(LocalResponsibilityState.RESERVED_UNSENT).to_dict()
    tampered_settled = dict(reserved_dict, state="SHARED_SETTLED", capacity_held=False)
    with pytest.raises(ResponsibilityTransitionError) as exc_info:
        LocalResponsibilityRecord.from_dict(tampered_settled)
    assert exc_info.value.code == "state_invariant_violated"

    # RESERVED_UNSENT forbids all send_gate, claim identity, execution, and settlement fields.
    _assert_rejects(reserved_dict, "send_gate", send_gate_samples)
    _assert_rejects(reserved_dict, "identity", post_claim_identity_samples)
    _assert_rejects(reserved_dict, "execution", exec_samples)
    _assert_rejects(reserved_dict, "settlement", all_settlement_samples)

    # MAY_HAVE_SENT requires complete send_gate and forbids claim identity, execution, and settlement fields.
    may_dict = _make_record(LocalResponsibilityState.MAY_HAVE_SENT).to_dict()
    for gate_field in ("tx_id", "executor_epoch", "request_id", "committed_at"):
        bad = dict(may_dict, send_gate=dict(may_dict["send_gate"], **{gate_field: None}))
        with pytest.raises(ResponsibilityTransitionError) as exc_info:
            LocalResponsibilityRecord.from_dict(bad)
        assert exc_info.value.code == "state_invariant_violated"
    _assert_rejects(may_dict, "identity", post_claim_identity_samples)
    _assert_rejects(may_dict, "execution", exec_samples)
    _assert_rejects(may_dict, "settlement", all_settlement_samples)

    # Bound identity required for AUTH_PENDING and later states.
    for state in (
        LocalResponsibilityState.AUTH_PENDING,
        LocalResponsibilityState.LAUNCH_INTENT,
        LocalResponsibilityState.LIVE,
        LocalResponsibilityState.LAUNCH_UNVERIFIABLE,
        LocalResponsibilityState.TERMINATING,
        LocalResponsibilityState.EXIT_AWAITING_SHARED,
        LocalResponsibilityState.SHARED_SETTLED,
        LocalResponsibilityState.CLEANUP_RECEIPT_ISSUED,
    ):
        valid_dict = _make_record(state).to_dict()
        assert LocalResponsibilityRecord.from_dict(valid_dict).state is state
        for id_field in ("attempt_id", "attempt_number", "fencing_token"):
            bad = dict(valid_dict, identity=dict(valid_dict["identity"], **{id_field: None}))
            with pytest.raises(ResponsibilityTransitionError):
                LocalResponsibilityRecord.from_dict(bad)

    # AUTH_PENDING forbids process, unverifiable, detached, termination, exit, and settlement fields.
    auth_dict = _make_record(LocalResponsibilityState.AUTH_PENDING).to_dict()
    _assert_rejects(
        auth_dict,
        "execution",
        {
            k: exec_samples[k]
            for k in (
                "process_identity",
                "process_created_at",
                "launch_unverifiable_intent_digest",
                "launch_unverifiable_reason",
                "detached_historical",
                "termination_decision_id",
                "termination_reason",
                "termination_requested_at",
                "local_exited_at",
                "local_exit_proof",
            )
        },
    )
    _assert_rejects(auth_dict, "settlement", all_settlement_samples)

    # LAUNCH_INTENT requires launch_id or launch_claimant and forbids later-state fields.
    intent_dict = _make_record(LocalResponsibilityState.LAUNCH_INTENT).to_dict()
    bad_intent = dict(
        intent_dict,
        execution=dict(intent_dict["execution"], launch_id=None, launch_claimant=None),
    )
    with pytest.raises(ResponsibilityTransitionError):
        LocalResponsibilityRecord.from_dict(bad_intent)
    _assert_rejects(
        intent_dict,
        "execution",
        {
            k: exec_samples[k]
            for k in (
                "process_identity",
                "process_created_at",
                "launch_unverifiable_intent_digest",
                "launch_unverifiable_reason",
                "detached_historical",
                "termination_decision_id",
                "termination_reason",
                "termination_requested_at",
                "local_exited_at",
                "local_exit_proof",
            )
        },
    )
    _assert_rejects(intent_dict, "settlement", all_settlement_samples)

    # LIVE requires process_identity/process_created_at and forbids unverifiable/termination/exit/settlement fields.
    live_dict = _make_record(LocalResponsibilityState.LIVE).to_dict()
    for field_name in ("process_identity", "process_created_at"):
        bad_live = dict(live_dict, execution=dict(live_dict["execution"], **{field_name: None}))
        with pytest.raises(ResponsibilityTransitionError):
            LocalResponsibilityRecord.from_dict(bad_live)
    _assert_rejects(
        live_dict,
        "execution",
        {
            k: exec_samples[k]
            for k in (
                "launch_unverifiable_intent_digest",
                "launch_unverifiable_reason",
                "termination_decision_id",
                "termination_reason",
                "termination_requested_at",
                "local_exited_at",
                "local_exit_proof",
            )
        },
    )
    _assert_rejects(live_dict, "settlement", all_settlement_samples)

    # LAUNCH_UNVERIFIABLE requires intent_digest and reason and forbids process/detached/termination/exit/settlement.
    unv_dict = _make_record(LocalResponsibilityState.LAUNCH_UNVERIFIABLE).to_dict()
    for field_name in ("launch_unverifiable_intent_digest", "launch_unverifiable_reason"):
        bad_unv = dict(unv_dict, execution=dict(unv_dict["execution"], **{field_name: None}))
        with pytest.raises(ResponsibilityTransitionError):
            LocalResponsibilityRecord.from_dict(bad_unv)
    _assert_rejects(
        unv_dict,
        "execution",
        {
            k: exec_samples[k]
            for k in (
                "process_identity",
                "process_created_at",
                "detached_historical",
                "termination_decision_id",
                "termination_reason",
                "termination_requested_at",
                "local_exited_at",
                "local_exit_proof",
            )
        },
    )
    _assert_rejects(unv_dict, "settlement", all_settlement_samples)

    # TERMINATING requires termination_decision_id, forbids unverifiable/exit/settled-proof, allows release_due_effect_id.
    term_dict = _make_record(LocalResponsibilityState.TERMINATING).to_dict()
    bad_term = dict(term_dict, execution=dict(term_dict["execution"], termination_decision_id=None))
    with pytest.raises(ResponsibilityTransitionError):
        LocalResponsibilityRecord.from_dict(bad_term)
    _assert_rejects(
        term_dict,
        "execution",
        {
            k: exec_samples[k]
            for k in (
                "launch_unverifiable_intent_digest",
                "launch_unverifiable_reason",
                "local_exited_at",
                "local_exit_proof",
            )
        },
    )
    _assert_rejects(term_dict, "settlement", settled_proof_samples)
    term_with_effect = dict(term_dict, settlement=dict(term_dict["settlement"], release_due_effect_id="rd-1"))
    assert LocalResponsibilityRecord.from_dict(term_with_effect).settlement.release_due_effect_id == "rd-1"

    # EXIT_AWAITING_SHARED requires local_exited_at and non-empty local_exit_proof; termination_reason alone fails.
    exit_dict = _make_record(LocalResponsibilityState.EXIT_AWAITING_SHARED).to_dict()
    for bad_exec_override in (
        {"local_exited_at": None, "local_exit_proof": None, "termination_reason": "cancelled"},
        {"local_exited_at": None, "local_exit_proof": {"exit_code": 0}},
        {"local_exited_at": _TS1, "local_exit_proof": None},
        {"local_exited_at": _TS1, "local_exit_proof": {}},
        {
            "process_identity": proc_payload,
            "process_created_at": _TS1,
            "local_exited_at": _TS1,
            "local_exit_proof": None,
        },
        {
            "process_identity": proc_payload,
            "process_created_at": None,
            "local_exited_at": _TS1,
            "local_exit_proof": {"exit_code": 0},
        },
        {
            "process_identity": proc_payload,
            "process_created_at": _TS1,
            "local_exited_at": None,
            "local_exit_proof": None,
            "termination_reason": "cancelled",
        },
    ):
        bad_exit = dict(exit_dict, execution=dict(exit_dict["execution"], **bad_exec_override))
        with pytest.raises(ResponsibilityTransitionError) as exc_exit:
            LocalResponsibilityRecord.from_dict(bad_exit)
        assert exc_exit.value.code == "state_invariant_violated"
    _assert_rejects(exit_dict, "settlement", settled_proof_samples)
    _assert_rejects(
        exit_dict,
        "execution",
        {
            "launch_unverifiable_intent_digest": _DIGEST_A.value,
            "launch_unverifiable_reason": reason_payload,
        },
    )

    # Legitimate MarkUnstartedClosed and MarkLocalExited outputs round-trip cleanly.
    auth_rec = _make_record(LocalResponsibilityState.AUTH_PENDING)
    for aborted_digest in (None, _DIGEST_A):
        unstarted = validate_and_apply_transition(
            auth_rec,
            MarkUnstartedClosed(aborted_digest=aborted_digest, shared_settled=False),
            capabilities=_LIVE_AGENT_CAPS,
            updated_at=_TS2,
        )
        assert unstarted is not None
        assert unstarted.state is LocalResponsibilityState.EXIT_AWAITING_SHARED
        assert unstarted.execution.local_exited_at == _TS2
        assert unstarted.execution.local_exit_proof is not None
        assert unstarted.execution.local_exit_proof["unstarted_closed"] is True
        assert LocalResponsibilityRecord.from_dict(unstarted.to_dict()) == unstarted

    live_rec = _make_record(LocalResponsibilityState.LIVE)
    term_rec = validate_and_apply_transition(
        live_rec,
        MarkTerminating(decision_id="dec-cancel", cause="cancel", release_due_effect_id="rd-9"),
        capabilities=_LIVE_AGENT_CAPS,
        updated_at=_TS2,
    )
    assert term_rec is not None
    exited_rec = validate_and_apply_transition(
        term_rec,
        MarkLocalExited(exit_proof={"pgid_absent": True}, reason=_REASON),
        capabilities=_LIVE_AGENT_CAPS,
        updated_at=_TS2,
    )
    assert exited_rec is not None
    assert exited_rec.settlement.release_due_effect_id == "rd-9"
    assert LocalResponsibilityRecord.from_dict(exited_rec.to_dict()) == exited_rec

    # SHARED_SETTLED requires local_exited_at, local_exit_proof when process_identity is set, and all 4 proof fields.
    settled_dict = _make_record(LocalResponsibilityState.SHARED_SETTLED).to_dict()
    for field_name in ("shared_proof_kind", "shared_proof_ref", "shared_proof_digest", "shared_settled_at"):
        bad_settled = dict(settled_dict, settlement=dict(settled_dict["settlement"], **{field_name: None}))
        with pytest.raises(ResponsibilityTransitionError):
            LocalResponsibilityRecord.from_dict(bad_settled)
    with pytest.raises(ResponsibilityTransitionError):
        LocalResponsibilityRecord.from_dict(
            dict(settled_dict, execution=dict(settled_dict["execution"], local_exited_at=None))
        )
    with pytest.raises(ResponsibilityTransitionError):
        LocalResponsibilityRecord.from_dict(
            dict(
                settled_dict,
                execution=dict(
                    settled_dict["execution"],
                    process_identity=proc_payload,
                    process_created_at=_TS1,
                    local_exit_proof=None,
                ),
            )
        )
    _assert_rejects(
        settled_dict,
        "execution",
        {
            "launch_unverifiable_intent_digest": _DIGEST_A.value,
            "launch_unverifiable_reason": reason_payload,
        },
    )

    # CLEANUP_RECEIPT_ISSUED requires receipt identity match, quiescent proof, local_exited_at, and process exit proof.
    rcpt_dict = _make_record(LocalResponsibilityState.CLEANUP_RECEIPT_ISSUED).to_dict()
    bad_rcpt_project = dict(
        rcpt_dict,
        cleanup_receipt=dict(rcpt_dict["cleanup_receipt"], project_id="proj_wrong"),
    )
    with pytest.raises(ResponsibilityTransitionError) as exc_rcpt:
        LocalResponsibilityRecord.from_dict(bad_rcpt_project)
    assert exc_rcpt.value.code == "receipt_identity_mismatch"
    with pytest.raises(ResponsibilityTransitionError):
        LocalResponsibilityRecord.from_dict(
            dict(rcpt_dict, execution=dict(rcpt_dict["execution"], local_exited_at=None))
        )
    with pytest.raises(ResponsibilityTransitionError):
        LocalResponsibilityRecord.from_dict(
            dict(
                rcpt_dict,
                execution=dict(
                    rcpt_dict["execution"],
                    process_identity=proc_payload,
                    process_created_at=_TS1,
                    local_exit_proof=None,
                ),
            )
        )


def test_m11_resources_admission_role_matches_admitted_as_borrow() -> None:
    for role, flag in (("borrow", False), ("primary", True)):
        with pytest.raises(ResponsibilityTransitionError) as exc_info:
            ResponsibilityResources(
                lane="gpu",
                gpu_ids=(0,),
                cpu_slots=None,
                admission_role=role,  # type: ignore[arg-type]
                admitted_as_borrow=flag,
                borrow_grant_id=None,
                gpu_limit_gpus=None,
                group_worker_set_epoch=None,
                worker_state_epoch=None,
            )
        assert exc_info.value.code == "admission_role_borrow_mismatch"


def test_m2_r3_unstarted_and_local_exit_proof_strictly_separated() -> None:
    # Helper distinguishes strict unstarted_closed=True marker only.
    assert resp_mod._is_unstarted_exit_proof({"unstarted_closed": True}) is True
    assert resp_mod._is_unstarted_exit_proof({"unstarted_closed": True, "aborted_digest": _DIGEST_A.value}) is True
    for non_unstarted in (
        None,
        {},
        {"exit_code": 0},
        {"unstarted_closed": False},
        {"unstarted_closed": 1},
        {"unstarted_closed": "true"},
        {"unstarted_closed": None},
    ):
        assert resp_mod._is_unstarted_exit_proof(non_unstarted) is False

    # MarkLocalExited rejects any proof containing unstarted_closed as well as empty mappings.
    for bad_proof in (
        {"unstarted_closed": True},
        {"unstarted_closed": True, "aborted_digest": _DIGEST_A.value},
        {"unstarted_closed": False},
        {"unstarted_closed": None},
        {"unstarted_closed": 1},
        {"unstarted_closed": "true"},
        {"exit_code": 0, "unstarted_closed": True},
    ):
        with pytest.raises(ResponsibilityTransitionError) as exc_info:
            MarkLocalExited(exit_proof=bad_proof, reason=_REASON)
        assert exc_info.value.code == "invalid_local_exit_proof"

    with pytest.raises(ResponsibilityTransitionError) as exc_empty:
        MarkLocalExited(exit_proof={}, reason=_REASON)
    assert exc_empty.value.code == "empty_proof_mapping"

    # Transition boundary also rejects bypassed MarkLocalExited instances across all valid source states.
    intent_rec = _make_record(LocalResponsibilityState.LAUNCH_INTENT)
    live_rec = _make_record(LocalResponsibilityState.LIVE)
    term_rec = _make_record(LocalResponsibilityState.TERMINATING)
    for src_rec in (intent_rec, live_rec, term_rec):
        for bad_proof in (
            {"unstarted_closed": True},
            {"unstarted_closed": True, "aborted_digest": _DIGEST_A.value},
            {"unstarted_closed": False},
        ):
            bypassed = MarkLocalExited(exit_proof={"exit_code": 0}, reason=_REASON)
            object.__setattr__(bypassed, "exit_proof", bad_proof)
            with pytest.raises(ResponsibilityTransitionError) as exc_info:
                validate_and_apply_transition(
                    src_rec,
                    bypassed,
                    capabilities=_LIVE_AGENT_CAPS,
                    updated_at=_TS2,
                )
            assert exc_info.value.code == "invalid_local_exit_proof"
        bypassed_empty = MarkLocalExited(exit_proof={"exit_code": 0}, reason=_REASON)
        object.__setattr__(bypassed_empty, "exit_proof", {})
        with pytest.raises(ResponsibilityTransitionError) as exc_empty:
            validate_and_apply_transition(
                src_rec,
                bypassed_empty,
                capabilities=_LIVE_AGENT_CAPS,
                updated_at=_TS2,
            )
        assert exc_empty.value.code == "empty_proof_mapping"

    # Decoding/validation rejects unstarted_closed paired with process/termination/detached history
    # and rejects malformed unstarted_closed proofs across all three released states.
    proc_obj = _make_process_identity()
    proc_payload = {
        "host_id": proc_obj.host_id.value,
        "boot_id": proc_obj.boot_id.value,
        "pid_ns": proc_obj.pid_ns,
        "wrapper_pid": proc_obj.wrapper_pid,
        "wrapper_start_ticks": proc_obj.wrapper_start_ticks,
        "process_group_id": proc_obj.process_group_id,
        "process_group_start_ticks": proc_obj.process_group_start_ticks,
    }
    forbidden_history_overrides: tuple[dict[str, Any], ...] = (
        {"process_identity": proc_payload},
        {"process_identity": proc_payload, "process_created_at": _TS1},
        {"process_created_at": _TS1},
        {"termination_decision_id": "dec-1"},
        {"termination_reason": "cancelled"},
        {"termination_requested_at": _TS1},
        {"detached_historical": True},
    )
    malformed_unstarted_proofs: tuple[dict[str, Any], ...] = (
        {"unstarted_closed": False},
        {"unstarted_closed": 1},
        {"unstarted_closed": "true"},
        {"unstarted_closed": None},
        {"unstarted_closed": True, "exit_code": 0},
        {"unstarted_closed": True, "extra": "nope"},
        {"unstarted_closed": True, "aborted_digest": "not-a-digest"},
        {"unstarted_closed": True, "aborted_digest": None},
        {"unstarted_closed": True, "aborted_digest": 123},
    )
    for released_state in (
        LocalResponsibilityState.EXIT_AWAITING_SHARED,
        LocalResponsibilityState.SHARED_SETTLED,
        LocalResponsibilityState.CLEANUP_RECEIPT_ISSUED,
    ):
        base_dict = _make_record(released_state).to_dict()
        for proof in (
            {"unstarted_closed": True},
            {"unstarted_closed": True, "aborted_digest": _DIGEST_A.value},
        ):
            clean = dict(base_dict, execution=dict(base_dict["execution"], local_exit_proof=proof))
            assert LocalResponsibilityRecord.from_dict(clean).execution.local_exit_proof is not None
            for override in forbidden_history_overrides:
                bad = dict(
                    base_dict,
                    execution=dict(base_dict["execution"], local_exit_proof=proof, **override),
                )
                with pytest.raises(ResponsibilityTransitionError) as exc_info:
                    LocalResponsibilityRecord.from_dict(bad)
                assert exc_info.value.code == "state_invariant_violated", (released_state, proof, override)

        for bad_proof in malformed_unstarted_proofs:
            bad = dict(base_dict, execution=dict(base_dict["execution"], local_exit_proof=bad_proof))
            with pytest.raises(ResponsibilityTransitionError) as exc_info:
                LocalResponsibilityRecord.from_dict(bad)
            assert exc_info.value.code == "state_invariant_violated", (released_state, bad_proof)

        for bad_proc_proof in (None, {}, {"unstarted_closed": True}, {"unstarted_closed": False}):
            bad = dict(
                base_dict,
                execution=dict(
                    base_dict["execution"],
                    process_identity=proc_payload,
                    process_created_at=_TS1,
                    local_exit_proof=bad_proc_proof,
                ),
            )
            with pytest.raises(ResponsibilityTransitionError) as exc_info:
                LocalResponsibilityRecord.from_dict(bad)
            assert exc_info.value.code == "state_invariant_violated", (released_state, bad_proc_proof)

    # Legitimate MarkUnstartedClosed (with and without aborted_digest) and MarkLocalExited remain valid.
    for pre_rec in (_make_record(LocalResponsibilityState.AUTH_PENDING), intent_rec):
        for aborted_digest in (None, _DIGEST_A):
            closed = validate_and_apply_transition(
                pre_rec,
                MarkUnstartedClosed(aborted_digest=aborted_digest, shared_settled=False),
                capabilities=_LIVE_AGENT_CAPS,
                updated_at=_TS2,
            )
            assert closed is not None
            assert closed.state is LocalResponsibilityState.EXIT_AWAITING_SHARED
            assert closed.capacity_held is False
            assert closed.execution.local_exited_at == _TS2
            expected_proof: dict[str, Any] = {"unstarted_closed": True}
            if aborted_digest is not None:
                expected_proof["aborted_digest"] = aborted_digest.value
            assert dict(closed.execution.local_exit_proof or {}) == expected_proof
            assert LocalResponsibilityRecord.from_dict(closed.to_dict()) == closed

    for src_rec in (intent_rec, live_rec, term_rec):
        exited = validate_and_apply_transition(
            src_rec,
            MarkLocalExited(exit_proof={"pgid_absent": True, "exit_code": 0}, reason=_REASON),
            capabilities=_LIVE_AGENT_CAPS,
            updated_at=_TS2,
        )
        assert exited is not None
        assert exited.state is LocalResponsibilityState.EXIT_AWAITING_SHARED
        assert exited.capacity_held is False
        assert dict(exited.execution.local_exit_proof or {}) == {"pgid_absent": True, "exit_code": 0}
        assert LocalResponsibilityRecord.from_dict(exited.to_dict()) == exited
