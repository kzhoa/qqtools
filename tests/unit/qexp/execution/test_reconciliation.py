"""Pure unit tests for ``qexp_v2.execution.reconciliation``."""

from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.execution import reconciliation
from qqtools.plugins.qexp.execution.evidence import (
    ExitRecord,
    IntentPendingRecord,
    LaunchAbortedRecord,
    LaunchIntentRecord,
    RegistrationRecord,
)
from qqtools.plugins.qexp.execution.ports import (
    AckReleaseDueRequest,
    CloseUnconsumedLaunchRequest,
    CommitTerminalRequest,
    CommitTerminationSignalRequest,
    ObserveAttemptRequest,
    ReconcileTxRequest,
    SyncRunningRequest,
)
from qqtools.plugins.qexp.execution.process_probe import ProbeVerdict, ProcessProbeResult
from qqtools.plugins.qexp.execution.proofs import compute_termination_decision_id
from qqtools.plugins.qexp.execution.reconciliation import (
    AdvanceEvidenceCleanup,
    CreateOrAdvanceTermination,
    EvidenceBundle,
    NoopWait,
    ReconcilePlan,
    RecordFault,
    SealCompensatedClosed,
    SharedAttemptObservation,
    SubmitResponsibilityTransition,
    SubmitSharedSync,
    plan_attempt_reconciliation,
)
from qqtools.plugins.qexp.execution.termination import (
    SharedCommitmentState,
    SignalAttemptRecord,
    TerminationDecision,
    TerminationState,
)
from qqtools.plugins.qexp.kernel import (
    AcquisitionId,
    AttemptId,
    AuthorityStatus,
    BootId,
    Digest,
    EffectStatus,
    Epoch,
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
    RuntimeId,
    TaskId,
    TxDecisionStatus,
    TxId,
    ValidationError,
    effective_capabilities,
)
from qqtools.plugins.qexp.machine import (
    CleanupReceipt,
    IssueCleanupReceipt,
    LocalResponsibilityRecord,
    LocalResponsibilityState,
    MarkClaimCommitted,
    MarkClaimProvenNoEffect,
    MarkDetachedHistorical,
    MarkLaunchPending,
    MarkLaunchUnverifiable,
    MarkLive,
    MarkLocalExited,
    MarkSharedSettled,
    MarkTerminating,
    MarkUnstartedClosed,
    ResponsibilityExecution,
    ResponsibilityIdentity,
    ResponsibilityResources,
    ResponsibilitySendGate,
    ResponsibilitySettlement,
    WritersQuiescentProof,
    validate_and_apply_transition,
)
from qqtools.plugins.qexp.storage.codec import canonical_json_digest

_T0 = "2026-12-21T10:00:00.000000Z"
_T1 = "2026-12-21T10:00:10.000000Z"
_T2 = "2026-12-21T10:01:00.000000Z"
_T3 = "2026-12-21T10:02:00.000000Z"

_RUNTIME_ID = RuntimeId("a" * 64)
_PROJECT_ID = ProjectId("proj-alpha")
_BINDING_GEN = Incarnation("bind-gen-1")
_ACQ_ID = AcquisitionId("acq-001")
_TASK_ID = TaskId.from_entropy(b"\x01" * 8)
_ATTEMPT_ID = AttemptId(_TASK_ID, 1)
_OTHER_ATTEMPT_ID = AttemptId(_TASK_ID, 2)
_FENCING = FencingToken(7)
_LAUNCH_ID = LaunchId("1" * 32)
_OTHER_LAUNCH_ID = LaunchId("2" * 32)
_NONCE = Nonce("3" * 32)
_OTHER_NONCE = Nonce("4" * 32)
_HOST_ID = HostId("host-local-1")
_BOOT_ID = BootId("11111111-2222-4333-8444-555555555555")
_MACHINE = MachineName("node-a")
_INSTANCE_ID = InstanceId("c" * 32)
_OP_ID = OperationId("op-cleanup-1")
_TX_ID = TxId("tx-claim-001")
_SUPERSEDE_TX_ID = TxId("tx-supersede-001")
_REQ_ID = RequestId("req-001")
_DIGEST_A = Digest("a" * 64)
_DIGEST_B = Digest("b" * 64)

_LIVE_CAPS = effective_capabilities(PrincipalKind.LIVE_AGENT)
_DRAIN_CAPS = effective_capabilities(PrincipalKind.CLI_DRAIN)
_NO_CAPS = PrincipalCapabilities.NONE

_ALIVE = ProcessProbeResult(verdict=ProbeVerdict.ALIVE, reason=None, exact_state="alive")
_ABSENT = ProcessProbeResult(
    verdict=ProbeVerdict.ABSENT,
    reason=ReasonRef("execution", "process_absent"),
    exact_state="exited_absent",
)
_UNKNOWN = ProcessProbeResult(
    verdict=ProbeVerdict.UNKNOWN,
    reason=ReasonRef("execution", "probe_unknown"),
    exact_state="unknown",
)

_S = LocalResponsibilityState


def _claimant(**overrides: Any) -> LaunchClaimant:
    data: dict[str, Any] = {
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
    return LaunchClaimant(**data)


def _process_identity(**overrides: Any) -> ProcessIdentity:
    data: dict[str, Any] = {
        "host_id": _HOST_ID,
        "boot_id": _BOOT_ID,
        "pid_ns": 4026531836,
        "wrapper_pid": 12345,
        "wrapper_start_ticks": 999,
        "process_group_id": 23456,
        "process_group_start_ticks": 1111,
    }
    data.update(overrides)
    return ProcessIdentity(**data)


def _intent_pending(claimant: LaunchClaimant | None = None) -> IntentPendingRecord:
    clm = _claimant() if claimant is None else claimant
    return IntentPendingRecord(
        task_id=clm.attempt_id.task_id,
        attempt_number=clm.attempt_id.attempt_number,
        claimant=clm,
        created_at=_T0,
    )


def _launch_intent(claimant: LaunchClaimant | None = None) -> LaunchIntentRecord:
    clm = _claimant() if claimant is None else claimant
    return LaunchIntentRecord(
        claimant=clm,
        task_id=clm.attempt_id.task_id,
        attempt_number=clm.attempt_id.attempt_number,
        assigned_gpus=(0,),
        is_cpu_only=False,
        command=("python3", "train.py"),
        working_directory="/work",
        consume_winner_proof={
            "cell_incarnation": "cell-1",
            "rev": 2,
            "tx_id": "tx-consume-1",
            "commit_nonce": "nonce-1",
        },
        created_at=_T0,
    )


def _registration(claimant: LaunchClaimant | None = None, pi: ProcessIdentity | None = None) -> RegistrationRecord:
    clm = _claimant() if claimant is None else claimant
    ident = _process_identity() if pi is None else pi
    return RegistrationRecord(
        project_id=clm.project_id,
        task_id=clm.attempt_id.task_id,
        attempt_id=clm.attempt_id,
        attempt_number=clm.attempt_id.attempt_number,
        acquisition_id=clm.acquisition_id,
        fencing_token=clm.fencing_token,
        launch_id=clm.launch_id,
        runner_nonce=clm.runner_nonce,
        machine_name=_MACHINE,
        process_identity=ident,
        assigned_gpus=(0,),
        is_cpu_only=False,
        command=("python3", "train.py"),
        working_directory="/work",
        process_created_at=_T0,
        created_at=_T0,
    )


def _exit_record(
    claimant: LaunchClaimant | None = None,
    pi: ProcessIdentity | None = None,
    *,
    exit_code: int = 0,
    sig: int | None = None,
) -> ExitRecord:
    clm = _claimant() if claimant is None else claimant
    ident = _process_identity() if pi is None else pi
    return ExitRecord(
        project_id=clm.project_id,
        task_id=clm.attempt_id.task_id,
        attempt_id=clm.attempt_id,
        attempt_number=clm.attempt_id.attempt_number,
        acquisition_id=clm.acquisition_id,
        fencing_token=clm.fencing_token,
        launch_id=clm.launch_id,
        runner_nonce=clm.runner_nonce,
        process_identity=ident,
        observed_exit_code=exit_code,
        signal=sig,
        observed_at=_T1,
    )


def _aborted(
    status: str = "COMPENSATED_CLOSED",
    *,
    runner_nonce: Nonce | None = _NONCE,
    launch_id: LaunchId = _LAUNCH_ID,
) -> LaunchAbortedRecord:
    return LaunchAbortedRecord(
        status=status,  # type: ignore[arg-type]
        project_id=_PROJECT_ID,
        task_id=_TASK_ID,
        attempt_id=_ATTEMPT_ID,
        acquisition_id=_ACQ_ID,
        fencing_token=_FENCING,
        launch_id=launch_id,
        runner_nonce=runner_nonce,
        cause="test_abort",
        revocation_proof={"tx_id": "tx-rev"} if status == "REVOKED" else None,
        sealed_by_instance_id=_INSTANCE_ID if status == "COMPENSATED_CLOSED" else None,
        created_at=_T0,
    )


def _release_due(*, acked: bool = False, effect_id: str = "rd-001", fencing: int = 7) -> dict[str, Any]:
    return {
        "project_id": _PROJECT_ID.value,
        "task_id": _TASK_ID.value,
        "attempt_id": _ATTEMPT_ID.value,
        "acquisition_id": _ACQ_ID.value,
        "fencing_token": fencing,
        "effect_id": effect_id,
        "acked": acked,
    }


def _termination(
    *,
    cause: str = "cancel_all",
    state: TerminationState = TerminationState.PENDING,
    shared_commitment: SharedCommitmentState = SharedCommitmentState.PENDING,
) -> TerminationDecision:
    decision_id = compute_termination_decision_id(
        project_id=_PROJECT_ID,
        binding_gen=_BINDING_GEN,
        acquisition_id=_ACQ_ID,
        task_id=_TASK_ID,
        attempt_id=_ATTEMPT_ID,
        fencing_token=_FENCING,
        cause=cause,
    )
    committed_at = _T1 if shared_commitment is SharedCommitmentState.COMMITTED else None
    sigterm_at = _T1 if state in (TerminationState.SIGTERM_SENT, TerminationState.CONFIRMED) else None
    confirmed_at = _T2 if state is TerminationState.CONFIRMED else None
    superseded_at = _T1 if state is TerminationState.SUPERSEDED else None
    attempts = (
        (SignalAttemptRecord(signal_name="SIGTERM", sent_at=_T1, outcome="delivered"),)
        if sigterm_at is not None
        else ()
    )
    return TerminationDecision(
        decision_id=decision_id,
        project_id=_PROJECT_ID,
        binding_gen=_BINDING_GEN,
        acquisition_id=_ACQ_ID,
        task_id=_TASK_ID,
        attempt_id=_ATTEMPT_ID,
        fencing_token=_FENCING,
        cause=cause,
        process_identity=_process_identity(),
        state=state,
        shared_commitment=shared_commitment,
        grace_seconds=10.0,
        created_at=_T0,
        updated_at=_T2 if confirmed_at else (_T1 if (committed_at or superseded_at) else _T0),
        shared_committed_at=committed_at,
        sigterm_sent_at=sigterm_at,
        confirmed_at=confirmed_at,
        superseded_at=superseded_at,
        signal_attempts=attempts,
    )


def _base_record(
    state: LocalResponsibilityState,
    *,
    rev: int = 3,
    launch_id: LaunchId | None = _LAUNCH_ID,
    claimant: LaunchClaimant | None = None,
    pi: ProcessIdentity | None = None,
    detached_historical: bool = False,
    termination_decision_id: str | None = None,
    termination_reason: str | None = None,
    local_exit_proof: dict[str, Any] | None = None,
    shared_proof_kind: str = "terminal_attempt",
    operation_id: OperationId | None = None,
    updated_at: str = _T0,
) -> LocalResponsibilityRecord:
    has_claim = state not in (_S.RESERVED_UNSENT, _S.MAY_HAVE_SENT)
    identity = ResponsibilityIdentity(
        runtime_id=_RUNTIME_ID,
        project_id=_PROJECT_ID,
        shared_root="/mnt/shared/proj/.qexp",
        machine_name=_MACHINE,
        binding_generation=_BINDING_GEN,
        task_id=_TASK_ID,
        group_name=None,
        attempt_id=_ATTEMPT_ID if has_claim else None,
        attempt_number=1 if has_claim else None,
        fencing_token=_FENCING if has_claim else None,
    )
    resources = ResponsibilityResources(
        lane="gpu",
        gpu_ids=(0,),
        cpu_slots=None,
        admission_role="primary",
        admitted_as_borrow=False,
        borrow_grant_id=None,
        gpu_limit_gpus=1,
        group_worker_set_epoch=1,
        worker_state_epoch=1,
    )
    send_gate = (
        ResponsibilitySendGate()
        if state is _S.RESERVED_UNSENT
        else ResponsibilitySendGate(tx_id=_TX_ID, executor_epoch=Epoch(1), request_id=_REQ_ID, committed_at=_T0)
    )
    execution = ResponsibilityExecution()
    settlement = ResponsibilitySettlement()
    receipt: CleanupReceipt | None = None

    if state is _S.AUTH_PENDING:
        execution = ResponsibilityExecution(launch_id=launch_id, launch_claimant=claimant)
    elif state is _S.LAUNCH_INTENT:
        execution = ResponsibilityExecution(
            launch_id=launch_id,
            launch_claimant=claimant,
            evidence_dir_created=claimant is not None,
        )
    elif state is _S.LIVE:
        execution = ResponsibilityExecution(
            launch_id=launch_id,
            launch_claimant=claimant,
            process_identity=_process_identity() if pi is None else pi,
            process_created_at=_T0,
            detached_historical=detached_historical,
            evidence_dir_created=True,
        )
    elif state is _S.LAUNCH_UNVERIFIABLE:
        execution = ResponsibilityExecution(
            launch_id=launch_id,
            launch_claimant=claimant,
            launch_unverifiable_intent_digest=_DIGEST_A,
            launch_unverifiable_reason=ReasonRef("execution", "intent_without_registration_wrapper_dead"),
            evidence_dir_created=True,
        )
    elif state is _S.TERMINATING:
        tid = termination_decision_id or _termination().decision_id
        execution = ResponsibilityExecution(
            launch_id=launch_id,
            launch_claimant=claimant,
            process_identity=_process_identity() if pi is None else pi,
            process_created_at=_T0,
            detached_historical=detached_historical,
            evidence_dir_created=True,
            termination_decision_id=tid,
            termination_reason=termination_reason or "cancel_all",
            termination_requested_at=_T0,
        )
    elif state in (_S.EXIT_AWAITING_SHARED, _S.SHARED_SETTLED, _S.CLEANUP_RECEIPT_ISSUED):
        exit_proof = local_exit_proof
        use_pi = pi
        if exit_proof is None:
            use_pi = _process_identity() if pi is None else pi
            exit_proof = {"exit_digest": canonical_json_digest(_exit_record(pi=use_pi).to_dict())}
        execution = ResponsibilityExecution(
            launch_id=launch_id,
            launch_claimant=claimant,
            process_identity=use_pi,
            process_created_at=_T0 if use_pi is not None else None,
            detached_historical=detached_historical,
            evidence_dir_created=True,
            local_exited_at=_T1,
            local_exit_proof=exit_proof,
        )
        if state in (_S.SHARED_SETTLED, _S.CLEANUP_RECEIPT_ISSUED):
            settlement = ResponsibilitySettlement(
                shared_outcome="succeeded",
                shared_proof_kind=shared_proof_kind,  # type: ignore[arg-type]
                shared_proof_ref="tx-settled-1",
                shared_proof_digest=_DIGEST_B,
                shared_settled_at=_T2,
            )
        if state is _S.CLEANUP_RECEIPT_ISSUED:
            receipt = CleanupReceipt(
                schema_version=2,
                receipt_id="rcpt-" + ("f" * 48),
                issued_at=_T2,
                issued_by_principal="live_agent",
                runtime_id=_RUNTIME_ID,
                project_id=_PROJECT_ID,
                binding_generation=_BINDING_GEN,
                acquisition_id=_ACQ_ID,
                task_id=_TASK_ID,
                attempt_id=_ATTEMPT_ID,
                attempt_number=1,
                fencing_token=_FENCING,
                operation_id=operation_id,
                shared_proof_kind=shared_proof_kind,  # type: ignore[arg-type]
                shared_proof_ref="tx-settled-1",
                shared_proof_digest=_DIGEST_B,
                capacity_released_at=_T1,
                writers_quiescent_proof=WritersQuiescentProof(
                    host_id=_HOST_ID,
                    boot_id=_BOOT_ID,
                    pgid_absent_verified=True,
                    wrapper_absent_verified=True,
                    launch_gate_sealed_or_consumed=True,
                    verified_at=_T2,
                ),
            )

    return LocalResponsibilityRecord(
        schema_version=2,
        acquisition_id=_ACQ_ID,
        rev=rev,
        state=state,
        capacity_held=state
        in (
            _S.RESERVED_UNSENT,
            _S.MAY_HAVE_SENT,
            _S.AUTH_PENDING,
            _S.LAUNCH_INTENT,
            _S.LIVE,
            _S.LAUNCH_UNVERIFIABLE,
            _S.TERMINATING,
        ),
        identity=identity,
        resources=resources,
        send_gate=send_gate,
        execution=execution,
        settlement=settlement,
        cleanup_receipt=receipt,
        created_at=_T0,
        updated_at=updated_at,
    )


def _plan(
    record: LocalResponsibilityRecord,
    *,
    evidence: EvidenceBundle | None = None,
    wrapper_probe: ProcessProbeResult | None = None,
    pgid_probe: ProcessProbeResult | None = None,
    shared_obs: SharedAttemptObservation | None = None,
    handoff_active: bool = False,
    capabilities: PrincipalCapabilities = _LIVE_CAPS,
    now_utc: str = _T2,
    timeout_s: float = 30.0,
) -> ReconcilePlan:
    """Invoke reconciliation and validate every emitted transition against L1 machine."""
    plan = plan_attempt_reconciliation(
        record,
        evidence=EvidenceBundle() if evidence is None else evidence,
        wrapper_probe=wrapper_probe,
        pgid_probe=pgid_probe,
        shared_obs=shared_obs,
        handoff_active=handoff_active,
        capabilities=capabilities,
        now_utc=now_utc,
        launch_handoff_timeout_seconds=timeout_s,
    )
    for action in plan.actions:
        if isinstance(action, SubmitResponsibilityTransition):
            assert action.acquisition_id == record.acquisition_id
            assert action.expected_rev.value.value == record.rev
            validate_and_apply_transition(
                record,
                action.transition,
                capabilities=capabilities,
                updated_at=now_utc,
            )
    return plan


# ---------------------------------------------------------------------------
# Architectural purity & model validation tests
# ---------------------------------------------------------------------------


def test_reconciliation_and_test_module_are_pure() -> None:
    repo_root = Path(__file__).resolve().parents[4]
    src_path = repo_root / "src/qqtools/plugins/qexp/execution/reconciliation.py"
    src_tree = ast.parse(src_path.read_text(encoding="utf-8"))
    forbidden_roots = {
        "os",
        "subprocess",
        "multiprocessing",
        "fcntl",
        "pathlib",
        "json",
        "shutil",
        "socket",
        "threading",
    }
    forbidden_pkgs = {"project", "isolation", "projections", "agent", "app", "entry"}
    for node in ast.walk(src_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden_roots
                assert "plugins.qexp." not in alias.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert mod.split(".")[0] not in forbidden_roots
            assert "plugins.qexp." not in mod
            if node.level == 2:
                assert mod.split(".")[0] not in forbidden_pkgs

    test_tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    for node in ast.walk(test_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in {"subprocess", "multiprocessing"}
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert mod.split(".")[0] not in {"subprocess", "multiprocessing"}


def test_input_models_validate_and_freeze() -> None:
    obs = SharedAttemptObservation(observed=True, release_due=_release_due())
    with pytest.raises(TypeError):
        obs.release_due["acked"] = True  # type: ignore[index]
    with pytest.raises(ValidationError):
        EvidenceBundle(evidence_dir_readable="yes")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        SharedAttemptObservation(observed=True, launch_consumed=1)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# States 1 & 2: RESERVED_UNSENT & MAY_HAVE_SENT
# ---------------------------------------------------------------------------


def test_reserved_unsent_waits_for_send_gate() -> None:
    rec = _base_record(_S.RESERVED_UNSENT)
    plan_active = _plan(rec, handoff_active=True)
    assert [type(a) for a in plan_active.actions] == [NoopWait]
    assert not plan_active.blocked_by_capability

    plan_orphaned = _plan(rec, handoff_active=False)
    assert [type(a).__name__ for a in plan_orphaned.actions] == ["ReleaseUnpreparedOffer"]
    assert not plan_orphaned.blocked_by_capability


def test_may_have_sent_requests_reconcile_tx_when_unobserved() -> None:
    rec = _base_record(_S.MAY_HAVE_SENT)
    plan = _plan(rec, shared_obs=SharedAttemptObservation(observed=False))
    assert plan.needs_shared_observation
    assert len(plan.actions) == 1
    assert isinstance(plan.actions[0], SubmitSharedSync)
    assert isinstance(plan.actions[0].request, ReconcileTxRequest)
    assert plan.actions[0].request.original_tx_id == _TX_ID


def test_may_have_sent_committed_and_proven_no_effect_and_unknown() -> None:
    rec = _base_record(_S.MAY_HAVE_SENT)
    obs_committed = SharedAttemptObservation(
        observed=True,
        winner_claimant=_claimant(),
        reconcile_authority_status=AuthorityStatus.CURRENT,
        reconcile_effect_status=EffectStatus.COMMITTED,
        reconcile_decision=TxDecisionStatus.COMMITTED,
    )
    plan_ok = _plan(rec, shared_obs=obs_committed)
    assert isinstance(plan_ok.actions[0], SubmitResponsibilityTransition)
    assert isinstance(plan_ok.actions[0].transition, MarkClaimCommitted)

    obs_missing = replace(obs_committed, winner_claimant=None)
    assert isinstance(_plan(rec, shared_obs=obs_missing).actions[0], NoopWait)

    obs_mismatch = replace(obs_committed, winner_claimant=_claimant(project_id=ProjectId("proj-other")))
    assert isinstance(_plan(rec, shared_obs=obs_mismatch).actions[0], RecordFault)

    obs_no_effect = SharedAttemptObservation(
        observed=True,
        reconcile_authority_status=AuthorityStatus.CURRENT,
        reconcile_effect_status=EffectStatus.PROVEN_NO_EFFECT,
        reconcile_decision=TxDecisionStatus.SEALED_REJECTED,
    )
    plan_unlink = _plan(rec, shared_obs=obs_no_effect)
    assert isinstance(plan_unlink.actions[0], SubmitResponsibilityTransition)
    assert isinstance(plan_unlink.actions[0].transition, MarkClaimProvenNoEffect)
    assert (
        validate_and_apply_transition(rec, plan_unlink.actions[0].transition, capabilities=_LIVE_CAPS, updated_at=_T2)
        is None
    )

    obs_unknown = SharedAttemptObservation(
        observed=True,
        reconcile_authority_status=AuthorityStatus.CURRENT,
        reconcile_effect_status=EffectStatus.UNKNOWN,
        reconcile_decision=TxDecisionStatus.SEALED_REJECTED,
    )
    assert [type(a) for a in _plan(rec, shared_obs=obs_unknown).actions] == [NoopWait]

    obs_stale = SharedAttemptObservation(
        observed=True,
        reconcile_authority_status=AuthorityStatus.STALE_FENCED,
        reconcile_effect_status=EffectStatus.PROVEN_NO_EFFECT,
        reconcile_decision=TxDecisionStatus.SEALED_REJECTED,
    )
    assert [type(a) for a in _plan(rec, shared_obs=obs_stale).actions] == [NoopWait]

    obs_cleaned = SharedAttemptObservation(
        observed=True,
        reconcile_authority_status=AuthorityStatus.CURRENT,
        reconcile_effect_status=EffectStatus.COMMITTED,
        reconcile_decision=TxDecisionStatus.TASK_CLEANED,
        task_tombstone=True,
    )
    assert [type(a) for a in _plan(rec, shared_obs=obs_cleaned).actions] == [NoopWait]

    no_obs_plan = _plan(rec, capabilities=_NO_CAPS)
    assert no_obs_plan.blocked_by_capability
    assert [type(a) for a in no_obs_plan.actions] == [NoopWait]


# ---------------------------------------------------------------------------
# States 3 & 4: AUTH_PENDING & LAUNCH_INTENT
# ---------------------------------------------------------------------------


def test_auth_pending_binds_intent_pending_and_rejects_foreign_claimant() -> None:
    rec = _base_record(_S.AUTH_PENDING, launch_id=None)
    plan = _plan(rec, evidence=EvidenceBundle(intent_pending=_intent_pending()))
    assert isinstance(plan.actions[0], SubmitResponsibilityTransition)
    assert isinstance(plan.actions[0].transition, MarkLaunchPending)

    rec_bound = _base_record(_S.AUTH_PENDING, claimant=_claimant())
    foreign = _claimant(runner_nonce=_OTHER_NONCE)
    fault_plan = _plan(rec_bound, evidence=EvidenceBundle(intent_pending=_intent_pending(foreign)))
    assert isinstance(fault_plan.actions[0], RecordFault)
    assert fault_plan.actions[0].code == "foreign_claimant"

    foreign_attempt = _claimant(attempt_id=_OTHER_ATTEMPT_ID)
    fault_plan_2 = _plan(rec, evidence=EvidenceBundle(intent_pending=_intent_pending(foreign_attempt)))
    assert isinstance(fault_plan_2.actions[0], RecordFault)
    assert fault_plan_2.actions[0].code == "foreign_claimant"


def test_pending_only_alive_unknown_absent_and_unreadable() -> None:
    clm = _claimant()
    rec = _base_record(_S.LAUNCH_INTENT, claimant=clm)
    ev = EvidenceBundle(intent_pending=_intent_pending(clm))

    for probe in (_ALIVE, _UNKNOWN, None):
        plan = _plan(rec, evidence=ev, wrapper_probe=probe)
        assert [type(a) for a in plan.actions] == [NoopWait]

    unreadable = EvidenceBundle(intent_pending=_intent_pending(clm), evidence_dir_readable=False)
    assert [type(a) for a in _plan(rec, evidence=unreadable, wrapper_probe=_ABSENT).actions] == [NoopWait]

    not_enoent = EvidenceBundle(intent_pending=_intent_pending(clm), missing_files_proven_enoent=False)
    assert [type(a) for a in _plan(rec, evidence=not_enoent, wrapper_probe=_ABSENT).actions] == [NoopWait]

    seal_plan = _plan(
        rec,
        evidence=ev,
        wrapper_probe=_ABSENT,
        shared_obs=SharedAttemptObservation(observed=True, launch_consumed=False),
    )
    assert len(seal_plan.actions) == 1
    assert isinstance(seal_plan.actions[0], SealCompensatedClosed)
    assert seal_plan.actions[0].runner_nonce == _NONCE
    assert seal_plan.actions[0].cause == "pending_only_creator_dead"


def test_consumed_only_winner_probe_unreadable_and_seal_to_release() -> None:
    winner = _claimant()
    rec = _base_record(_S.LAUNCH_INTENT, launch_id=_LAUNCH_ID, claimant=None)
    obs_consumed = SharedAttemptObservation(observed=True, launch_consumed=True, winner_claimant=winner)

    assert [
        type(a) for a in _plan(rec, handoff_active=True, shared_obs=obs_consumed, wrapper_probe=_ABSENT).actions
    ] == [NoopWait]
    assert [
        type(a) for a in _plan(rec, now_utc=_T1, timeout_s=30.0, shared_obs=obs_consumed, wrapper_probe=_ABSENT).actions
    ] == [NoopWait]

    for probe in (_ALIVE, _UNKNOWN, None):
        assert [type(a) for a in _plan(rec, shared_obs=obs_consumed, wrapper_probe=probe).actions] == [NoopWait]

    unreadable = EvidenceBundle(evidence_dir_readable=False)
    assert [
        type(a) for a in _plan(rec, evidence=unreadable, shared_obs=obs_consumed, wrapper_probe=_ABSENT).actions
    ] == [NoopWait]

    not_enoent = EvidenceBundle(missing_files_proven_enoent=False)
    assert [
        type(a) for a in _plan(rec, evidence=not_enoent, shared_obs=obs_consumed, wrapper_probe=_ABSENT).actions
    ] == [NoopWait]

    obs_no_winner = SharedAttemptObservation(observed=True, launch_consumed=True, winner_claimant=None)
    assert _plan(rec, shared_obs=obs_no_winner, wrapper_probe=_ABSENT).needs_shared_observation

    obs_bad_winner = SharedAttemptObservation(
        observed=True, launch_consumed=True, winner_claimant=_claimant(attempt_id=_OTHER_ATTEMPT_ID)
    )
    assert isinstance(_plan(rec, shared_obs=obs_bad_winner, wrapper_probe=_ABSENT).actions[0], RecordFault)

    seal_plan = _plan(rec, shared_obs=obs_consumed, wrapper_probe=_ABSENT)
    assert isinstance(seal_plan.actions[0], SealCompensatedClosed)
    assert seal_plan.actions[0].cause == "launch_consumed_creator_dead_before_intent"

    # After sealing COMPENSATED_CLOSED, launch_consumed=True releases via MarkUnstartedClosed.
    ev_aborted = EvidenceBundle(launch_aborted=_aborted("COMPENSATED_CLOSED"))
    close_plan = _plan(rec, evidence=ev_aborted, shared_obs=obs_consumed, wrapper_probe=_ABSENT)
    assert isinstance(close_plan.actions[0], SubmitResponsibilityTransition)
    assert isinstance(close_plan.actions[0].transition, MarkUnstartedClosed)
    assert not close_plan.actions[0].transition.shared_settled


def test_revoked_and_compensated_closed_tombstones() -> None:
    rec = _base_record(_S.LAUNCH_INTENT, claimant=_claimant())
    ev_revoked = EvidenceBundle(launch_aborted=_aborted("REVOKED"))

    assert [type(a) for a in _plan(rec, evidence=ev_revoked, wrapper_probe=_ALIVE).actions] == [NoopWait]
    obs_unobs = _plan(rec, evidence=ev_revoked, wrapper_probe=_ABSENT, shared_obs=None)
    assert obs_unobs.needs_shared_observation
    assert isinstance(obs_unobs.actions[0], SubmitSharedSync)
    assert isinstance(obs_unobs.actions[0].request, ObserveAttemptRequest)

    obs_rd = SharedAttemptObservation(observed=True, release_due=_release_due())
    rev_plan = _plan(rec, evidence=ev_revoked, wrapper_probe=_ABSENT, shared_obs=obs_rd)
    assert isinstance(rev_plan.actions[0], SubmitResponsibilityTransition)
    assert isinstance(rev_plan.actions[0].transition, MarkUnstartedClosed)
    assert not rev_plan.actions[0].transition.shared_settled

    obs_rd_bad = SharedAttemptObservation(observed=True, release_due=_release_due(fencing=99))
    assert isinstance(
        _plan(rec, evidence=ev_revoked, wrapper_probe=_ABSENT, shared_obs=obs_rd_bad).actions[0], RecordFault
    )

    obs_settled = SharedAttemptObservation(
        observed=True,
        shared_settled=True,
        shared_proof_kind="unconsumed_closed",
        shared_proof_ref="tx-unconsumed-1",
        shared_proof_digest=_DIGEST_A,
    )
    rev_settled = _plan(rec, evidence=ev_revoked, wrapper_probe=_ABSENT, shared_obs=obs_settled)
    assert isinstance(rev_settled.actions[0], SubmitResponsibilityTransition)
    assert isinstance(rev_settled.actions[0].transition, MarkUnstartedClosed)
    assert rev_settled.actions[0].transition.shared_settled

    ev_comp = EvidenceBundle(launch_aborted=_aborted("COMPENSATED_CLOSED"))
    comp_plan = _plan(
        rec,
        evidence=ev_comp,
        wrapper_probe=_ABSENT,
        shared_obs=SharedAttemptObservation(observed=True, launch_consumed=False),
    )
    assert isinstance(comp_plan.actions[0], SubmitSharedSync)
    assert isinstance(comp_plan.actions[0].request, CloseUnconsumedLaunchRequest)

    empty_rec = _base_record(_S.AUTH_PENDING, launch_id=None)
    assert [type(a) for a in _plan(empty_rec, shared_obs=obs_settled, wrapper_probe=None).actions] == [NoopWait]
    auth_settled = _plan(empty_rec, shared_obs=obs_settled, wrapper_probe=_ABSENT)
    assert isinstance(auth_settled.actions[0], SubmitResponsibilityTransition)
    assert isinstance(auth_settled.actions[0].transition, MarkUnstartedClosed)
    assert auth_settled.actions[0].transition.aborted_digest is None


def test_intent_without_registration_marks_launch_unverifiable_and_never_releases() -> None:
    clm = _claimant()
    rec = _base_record(_S.LAUNCH_INTENT, claimant=clm)
    ev = EvidenceBundle(intent_pending=_intent_pending(clm), intent=_launch_intent(clm))

    assert [type(a) for a in _plan(rec, evidence=ev, wrapper_probe=_ALIVE).actions] == [NoopWait]
    assert [type(a) for a in _plan(rec, evidence=ev, wrapper_probe=_UNKNOWN).actions] == [NoopWait]

    unv_plan = _plan(rec, evidence=ev, wrapper_probe=_ABSENT)
    assert isinstance(unv_plan.actions[0], SubmitResponsibilityTransition)
    assert isinstance(unv_plan.actions[0].transition, MarkLaunchUnverifiable)
    next_rec = validate_and_apply_transition(
        rec, unv_plan.actions[0].transition, capabilities=_LIVE_CAPS, updated_at=_T2
    )
    assert next_rec is not None and next_rec.state is _S.LAUNCH_UNVERIFIABLE and next_rec.capacity_held

    # Once LAUNCH_UNVERIFIABLE, even exit_record + launch_aborted + shared_settled + ABSENT never release capacity.
    stuck_plan = _plan(
        next_rec,
        evidence=EvidenceBundle(
            intent=_launch_intent(clm), registration=_registration(clm), exit_record=_exit_record(clm)
        ),
        wrapper_probe=_ABSENT,
        pgid_probe=_ABSENT,
        shared_obs=SharedAttemptObservation(
            observed=True,
            shared_settled=True,
            shared_proof_kind="terminal_attempt",
            shared_proof_ref="tx-s",
            shared_proof_digest=_DIGEST_A,
            terminate_running=True,
        ),
    )
    assert {type(a) for a in stuck_plan.actions} == {RecordFault, NoopWait}


def test_launch_intent_registration_marks_live_and_consistency_faults() -> None:
    clm = _claimant()
    rec = _base_record(_S.LAUNCH_INTENT, claimant=clm)
    ev_live = EvidenceBundle(
        intent_pending=_intent_pending(clm), intent=_launch_intent(clm), registration=_registration(clm)
    )
    live_plan = _plan(rec, evidence=ev_live)
    assert isinstance(live_plan.actions[0], SubmitResponsibilityTransition)
    assert isinstance(live_plan.actions[0].transition, MarkLive)

    ev_auth = EvidenceBundle(intent=_launch_intent(clm), registration=_registration(clm))
    auth_plan = _plan(_base_record(_S.AUTH_PENDING, claimant=None), evidence=ev_auth)
    assert isinstance(auth_plan.actions[0], SubmitResponsibilityTransition)
    assert isinstance(auth_plan.actions[0].transition, MarkLaunchPending)

    ev_conflict = EvidenceBundle(launch_aborted=_aborted("COMPENSATED_CLOSED"), intent=_launch_intent(clm))
    assert isinstance(_plan(rec, evidence=ev_conflict).actions[0], RecordFault)

    ev_no_intent = EvidenceBundle(registration=_registration(clm))
    assert isinstance(_plan(rec, evidence=ev_no_intent).actions[0], RecordFault)


# ---------------------------------------------------------------------------
# State 5: LIVE (sync running, 3-mode cancel, natural exit)
# ---------------------------------------------------------------------------


def test_live_three_mode_cancel_and_sync_running() -> None:
    rec = _base_record(_S.LIVE, claimant=_claimant())

    # Sync running when observed as starting (ordinary pause / non-terminating cancel does NOT terminate).
    obs_starting = SharedAttemptObservation(
        observed=True, attempt_status="starting", terminate_running=False, superseded=False
    )
    sync_plan = _plan(rec, shared_obs=obs_starting)
    assert len(sync_plan.actions) == 1
    assert isinstance(sync_plan.actions[0], SubmitSharedSync)
    assert isinstance(sync_plan.actions[0].request, SyncRunningRequest)

    obs_running = SharedAttemptObservation(
        observed=True, attempt_status="running", terminate_running=False, superseded=False
    )
    assert [type(a) for a in _plan(rec, shared_obs=obs_running).actions] == [NoopWait]

    # Mode 1b: starting + terminate_running=True MUST publish SyncRunning first so #9 sees phase='running'.
    obs_starting_kill = SharedAttemptObservation(
        observed=True, attempt_status="starting", terminate_running=True, termination_cause="cancel_all"
    )
    sync_before_kill = _plan(rec, shared_obs=obs_starting_kill)
    assert len(sync_before_kill.actions) == 1
    assert isinstance(sync_before_kill.actions[0], SubmitSharedSync)
    assert isinstance(sync_before_kill.actions[0].request, SyncRunningRequest)

    # Mode 2: terminate_running=True enters TERMINATING + creates termination decision.
    obs_kill = SharedAttemptObservation(
        observed=True, attempt_status="running", terminate_running=True, termination_cause="cancel_all"
    )
    term_plan = _plan(rec, shared_obs=obs_kill)
    assert [type(a) for a in term_plan.actions] == [CreateOrAdvanceTermination, SubmitResponsibilityTransition]
    assert isinstance(term_plan.actions[0], CreateOrAdvanceTermination)
    assert isinstance(term_plan.actions[1], SubmitResponsibilityTransition)
    assert isinstance(term_plan.actions[1].transition, MarkTerminating)
    assert term_plan.actions[0].decision_id == term_plan.actions[1].transition.decision_id

    # Mode 3: superseded=True marks detached_historical first, even if exit_record or terminate_running is set.
    obs_sup = SharedAttemptObservation(
        observed=True, superseded=True, supersede_tx_id=_SUPERSEDE_TX_ID, terminate_running=True
    )
    sup_plan = _plan(rec, evidence=EvidenceBundle(exit_record=_exit_record()), pgid_probe=_ABSENT, shared_obs=obs_sup)
    assert isinstance(sup_plan.actions[0], SubmitResponsibilityTransition)
    assert isinstance(sup_plan.actions[0].transition, MarkDetachedHistorical)

    # Already detached_historical ignores terminate_running and does not publish running.
    hist_rec = _base_record(_S.LIVE, claimant=_claimant(), detached_historical=True)
    assert [type(a) for a in _plan(hist_rec, shared_obs=obs_kill).actions] == [NoopWait]

    # Once detached_historical + exited + pgid absent -> MarkLocalExited -> EXIT_AWAITING_SHARED(is_historical=True).
    ev_exit = EvidenceBundle(registration=_registration(), exit_record=_exit_record(exit_code=0))
    exit_plan = _plan(hist_rec, evidence=ev_exit, pgid_probe=_ABSENT, wrapper_probe=_ABSENT, shared_obs=obs_sup)
    assert isinstance(exit_plan.actions[0], SubmitResponsibilityTransition)
    assert isinstance(exit_plan.actions[0].transition, MarkLocalExited)
    assert exit_plan.actions[0].transition.exit_proof["exit_digest"] == canonical_json_digest(
        ev_exit.exit_record.to_dict()
    )  # type: ignore[union-attr]

    exited_rec = validate_and_apply_transition(
        hist_rec, exit_plan.actions[0].transition, capabilities=_LIVE_CAPS, updated_at=_T2
    )
    assert exited_rec is not None and exited_rec.state is _S.EXIT_AWAITING_SHARED and not exited_rec.capacity_held
    commit_plan = _plan(exited_rec, evidence=ev_exit, shared_obs=SharedAttemptObservation(observed=True))
    assert isinstance(commit_plan.actions[0], SubmitSharedSync)
    assert isinstance(commit_plan.actions[0].request, CommitTerminalRequest)
    assert commit_plan.actions[0].request.is_historical is True

    # Live exit waits while pgid or wrapper is still alive/unknown.
    assert [type(a) for a in _plan(rec, evidence=ev_exit, pgid_probe=_ALIVE, wrapper_probe=_ABSENT).actions] == [
        NoopWait
    ]
    assert [type(a) for a in _plan(rec, evidence=ev_exit, pgid_probe=_ABSENT, wrapper_probe=_ALIVE).actions] == [
        NoopWait
    ]
    assert [type(a) for a in _plan(rec, evidence=ev_exit, pgid_probe=_ABSENT, wrapper_probe=None).actions] == [NoopWait]


# ---------------------------------------------------------------------------
# State 7: TERMINATING
# ---------------------------------------------------------------------------


def test_terminating_drives_commit_signal_step_and_exit_supersede() -> None:
    term_pending = _termination(state=TerminationState.PENDING, shared_commitment=SharedCommitmentState.PENDING)
    rec = _base_record(_S.TERMINATING, claimant=_claimant(), termination_decision_id=term_pending.decision_id)

    # Missing decision file recreates it.
    recreate = _plan(rec, evidence=EvidenceBundle(terminations=()))
    assert isinstance(recreate.actions[0], CreateOrAdvanceTermination)
    assert not recreate.actions[0].step_signal

    # Pending shared_commitment submits #9 CommitTerminationSignalRequest.
    commit_sig = _plan(
        rec,
        evidence=EvidenceBundle(terminations=(term_pending,)),
        shared_obs=SharedAttemptObservation(observed=True),
    )
    assert isinstance(commit_sig.actions[0], SubmitSharedSync)
    assert isinstance(commit_sig.actions[0].request, CommitTerminationSignalRequest)
    assert commit_sig.actions[0].request.decision_id.value == term_pending.decision_id

    # Committed decision advances signal stepping.
    term_committed = _termination(
        state=TerminationState.SIGNAL_COMMITTED, shared_commitment=SharedCommitmentState.COMMITTED
    )
    step_plan = _plan(rec, evidence=EvidenceBundle(terminations=(term_committed,)))
    assert isinstance(step_plan.actions[0], CreateOrAdvanceTermination)
    assert step_plan.actions[0].step_signal is True

    # Confirmed decision waits for durable exit.json.
    term_confirmed = _termination(state=TerminationState.CONFIRMED, shared_commitment=SharedCommitmentState.COMMITTED)
    assert [type(a) for a in _plan(rec, evidence=EvidenceBundle(terminations=(term_confirmed,))).actions] == [NoopWait]

    # Natural exit while decision is PENDING supersedes it and exits locally.
    ev_exit = EvidenceBundle(
        registration=_registration(), exit_record=_exit_record(exit_code=143, sig=15), terminations=(term_pending,)
    )
    ex_plan = _plan(rec, evidence=ev_exit, pgid_probe=_ABSENT, wrapper_probe=_ABSENT)
    assert [type(a) for a in ex_plan.actions] == [CreateOrAdvanceTermination, SubmitResponsibilityTransition]
    assert isinstance(ex_plan.actions[0], CreateOrAdvanceTermination)
    assert ex_plan.actions[0].mark_superseded is True
    assert isinstance(ex_plan.actions[1], SubmitResponsibilityTransition)
    assert isinstance(ex_plan.actions[1].transition, MarkLocalExited)

    # Exit after SIGTERM_SENT does NOT emit mark_superseded.
    term_sigterm = _termination(state=TerminationState.SIGTERM_SENT, shared_commitment=SharedCommitmentState.COMMITTED)
    ev_exit_2 = EvidenceBundle(
        registration=_registration(), exit_record=_exit_record(exit_code=143, sig=15), terminations=(term_sigterm,)
    )
    ex_plan_2 = _plan(rec, evidence=ev_exit_2, pgid_probe=_ABSENT, wrapper_probe=_ABSENT)
    assert len(ex_plan_2.actions) == 1
    assert isinstance(ex_plan_2.actions[0], SubmitResponsibilityTransition)


# ---------------------------------------------------------------------------
# States 8, 9, 10: EXIT_AWAITING_SHARED, SHARED_SETTLED, CLEANUP_RECEIPT_ISSUED
# ---------------------------------------------------------------------------


def test_exit_awaiting_shared_ack_settle_and_unstarted_close() -> None:
    rec = _base_record(_S.EXIT_AWAITING_SHARED, claimant=_claimant())

    unobs = _plan(rec, shared_obs=None)
    assert unobs.needs_shared_observation
    assert isinstance(unobs.actions[0], SubmitSharedSync)
    assert isinstance(unobs.actions[0].request, ObserveAttemptRequest)

    ack_plan = _plan(rec, shared_obs=SharedAttemptObservation(observed=True, release_due=_release_due(acked=False)))
    assert isinstance(ack_plan.actions[0], SubmitSharedSync)
    assert isinstance(ack_plan.actions[0].request, AckReleaseDueRequest)

    bad_rd_plan = _plan(rec, shared_obs=SharedAttemptObservation(observed=True, release_due=_release_due(fencing=99)))
    assert isinstance(bad_rd_plan.actions[0], RecordFault)

    settled_obs = SharedAttemptObservation(
        observed=True,
        release_due=_release_due(acked=True),
        shared_settled=True,
        shared_outcome="succeeded",
        shared_proof_kind="terminal_attempt",
        shared_proof_ref="tx-settled-1",
        shared_proof_digest=_DIGEST_B,
    )
    settle_plan = _plan(rec, shared_obs=settled_obs)
    assert isinstance(settle_plan.actions[0], SubmitResponsibilityTransition)
    assert isinstance(settle_plan.actions[0].transition, MarkSharedSettled)

    tomb_obs = SharedAttemptObservation(
        observed=True,
        shared_settled=True,
        shared_proof_ref="tomb-1",
        shared_proof_digest=_DIGEST_B,
        task_tombstone=True,
    )
    tomb_plan = _plan(rec, shared_obs=tomb_obs)
    assert isinstance(tomb_plan.actions[0], SubmitResponsibilityTransition)
    assert isinstance(tomb_plan.actions[0].transition, MarkSharedSettled)
    assert tomb_plan.actions[0].transition.shared_proof_kind == "task_cleaned_tombstone"

    unstarted_aborted = _aborted("COMPENSATED_CLOSED")
    unstarted_digest = canonical_json_digest(unstarted_aborted.to_dict())
    unstarted_rec = _base_record(
        _S.EXIT_AWAITING_SHARED,
        claimant=None,
        pi=None,
        local_exit_proof={"unstarted_closed": True, "aborted_digest": unstarted_digest},
    )
    close_sync = _plan(
        unstarted_rec,
        evidence=EvidenceBundle(launch_aborted=unstarted_aborted),
        shared_obs=SharedAttemptObservation(observed=True, launch_consumed=False),
    )
    assert isinstance(close_sync.actions[0], SubmitSharedSync)
    assert isinstance(close_sync.actions[0].request, CloseUnconsumedLaunchRequest)

    consumed_sync = _plan(
        unstarted_rec,
        evidence=EvidenceBundle(launch_aborted=unstarted_aborted),
        shared_obs=SharedAttemptObservation(observed=True, launch_consumed=True),
    )
    assert isinstance(consumed_sync.actions[0], SubmitSharedSync)
    assert isinstance(consumed_sync.actions[0].request, CommitTerminalRequest)
    assert consumed_sync.actions[0].request.terminal_status == "launch_consumed_creator_dead_before_intent"


def test_shared_settled_and_cleanup_receipt_issued() -> None:
    rec = _base_record(_S.SHARED_SETTLED, claimant=_claimant())
    ev = EvidenceBundle(
        intent_pending=_intent_pending(),
        intent=_launch_intent(),
        registration=_registration(),
        exit_record=_exit_record(),
    )

    assert [type(a) for a in _plan(rec, evidence=ev, pgid_probe=_ALIVE, wrapper_probe=_ABSENT).actions] == [NoopWait]
    assert [type(a) for a in _plan(rec, evidence=ev, pgid_probe=_ABSENT, wrapper_probe=_ALIVE).actions] == [NoopWait]
    assert [
        type(a)
        for a in _plan(
            rec, evidence=EvidenceBundle(intent_pending=_intent_pending()), pgid_probe=_ABSENT, wrapper_probe=_ABSENT
        ).actions
    ] == [NoopWait]

    live_receipt = _plan(rec, evidence=ev, pgid_probe=_ABSENT, wrapper_probe=_ABSENT, capabilities=_LIVE_CAPS)
    assert isinstance(live_receipt.actions[0], SubmitResponsibilityTransition)
    assert isinstance(live_receipt.actions[0].transition, IssueCleanupReceipt)
    assert live_receipt.actions[0].transition.receipt.issued_by_principal == "live_agent"

    drain_receipt = _plan(rec, evidence=ev, pgid_probe=_ABSENT, wrapper_probe=_ABSENT, capabilities=_DRAIN_CAPS)
    assert isinstance(drain_receipt.actions[0], SubmitResponsibilityTransition)
    assert isinstance(drain_receipt.actions[0].transition, IssueCleanupReceipt)
    assert drain_receipt.actions[0].transition.receipt.issued_by_principal == "cli_drain"

    cleanup_rec = _base_record(_S.CLEANUP_RECEIPT_ISSUED, claimant=_claimant(), operation_id=_OP_ID)
    for caps in (_LIVE_CAPS, _DRAIN_CAPS):
        plan = _plan(cleanup_rec, capabilities=caps)
        assert len(plan.actions) == 1
        assert isinstance(plan.actions[0], AdvanceEvidenceCleanup)
        assert plan.actions[0].operation_id == _OP_ID


# ---------------------------------------------------------------------------
# CLI_DRAIN capability cage across states
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("state", "evidence", "shared_obs"),
    [
        (_S.RESERVED_UNSENT, EvidenceBundle(), SharedAttemptObservation(observed=True)),
        (
            _S.MAY_HAVE_SENT,
            EvidenceBundle(),
            SharedAttemptObservation(
                observed=True,
                winner_claimant=_claimant(),
                reconcile_authority_status=AuthorityStatus.CURRENT,
                reconcile_effect_status=EffectStatus.PROVEN_NO_EFFECT,
                reconcile_decision=TxDecisionStatus.SEALED_REJECTED,
            ),
        ),
        (_S.AUTH_PENDING, EvidenceBundle(intent_pending=_intent_pending()), SharedAttemptObservation(observed=True)),
        (
            _S.LAUNCH_INTENT,
            EvidenceBundle(intent_pending=_intent_pending(), launch_aborted=_aborted("COMPENSATED_CLOSED")),
            SharedAttemptObservation(observed=True, launch_consumed=False),
        ),
        (
            _S.LIVE,
            EvidenceBundle(registration=_registration(), exit_record=_exit_record()),
            SharedAttemptObservation(
                observed=True, terminate_running=True, superseded=True, supersede_tx_id=_SUPERSEDE_TX_ID
            ),
        ),
        (_S.LAUNCH_UNVERIFIABLE, EvidenceBundle(), SharedAttemptObservation(observed=True)),
        (
            _S.TERMINATING,
            EvidenceBundle(
                terminations=(
                    _termination(
                        state=TerminationState.SIGNAL_COMMITTED, shared_commitment=SharedCommitmentState.COMMITTED
                    ),
                )
            ),
            SharedAttemptObservation(observed=True),
        ),
        (
            _S.EXIT_AWAITING_SHARED,
            EvidenceBundle(exit_record=_exit_record()),
            SharedAttemptObservation(
                observed=True,
                release_due=_release_due(),
                shared_settled=True,
                shared_proof_kind="terminal_attempt",
                shared_proof_ref="tx-s",
                shared_proof_digest=_DIGEST_B,
            ),
        ),
    ],
)
def test_cli_drain_capability_cage_forbids_mutations_and_signals(
    state: LocalResponsibilityState,
    evidence: EvidenceBundle,
    shared_obs: SharedAttemptObservation,
) -> None:
    clm = _claimant() if state in (_S.LAUNCH_INTENT, _S.LIVE, _S.TERMINATING, _S.EXIT_AWAITING_SHARED) else None
    rec = _base_record(state, claimant=clm)
    plan = _plan(
        rec,
        evidence=evidence,
        wrapper_probe=_ABSENT,
        pgid_probe=_ABSENT,
        shared_obs=shared_obs,
        capabilities=_DRAIN_CAPS,
    )
    assert plan.blocked_by_capability is True
    for action in plan.actions:
        assert not isinstance(
            action, (SealCompensatedClosed, CreateOrAdvanceTermination, SubmitResponsibilityTransition, RecordFault)
        )
        if isinstance(action, SubmitSharedSync):
            assert isinstance(action.request, (ObserveAttemptRequest, ReconcileTxRequest))
