"""Focused regression tests for Round-3 Audit Fix Track R3-C3.

Covers:
- C3-4: ``SettleTombstonedMayHaveSent`` transition, reconciliation verification,
  and ``DispatchCoordinator`` tombstone verification consumer.
- C3-5: Operation-bound ``CLEANUP_RECEIPT_ISSUED`` cold recovery in
  reconciliation, supervisor, and dispatch.
- R3-2: Agent-side Gather maintenance discovery from ``OBSERVE_SCOPE_STATE``.
- R3-5: Ungranted borrow proposals/candidates do not preempt Idle Jobs.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from qqtools.plugins.qexp import isolation as _iso
from qqtools.plugins.qexp import kernel as _k
from qqtools.plugins.qexp import machine as _m
from qqtools.plugins.qexp.agent import dispatch as _dp
from qqtools.plugins.qexp.agent import idle_controller as _ic
from qqtools.plugins.qexp.agent import local_lanes as _ll
from qqtools.plugins.qexp.agent import reactor as _rx
from qqtools.plugins.qexp.agent import state as _st
from qqtools.plugins.qexp.agent import working_set as _ws
from qqtools.plugins.qexp.execution import ports as _ep
from qqtools.plugins.qexp.execution import reconciliation as _rec
from qqtools.plugins.qexp.execution import supervisor as _sup
from qqtools.plugins.qexp.machine import responsibilities as _mr

_NOW_UTC = "2026-12-24T19:00:00Z"
_RID = _k.RuntimeId("a" * 64)
_INST = _k.InstanceId("b" * 32)
_HOST = _k.HostId("host-1")
_BOOT = _k.BootId("550e8400-e29b-41d4-a716-446655440000")
_GEN_1 = _k.Incarnation("0195f1e2d3c4b5a69788796a5b4c3d01")
_REQ_1 = _k.RequestId("1" * 32)
_TX_1 = _k.TxId("3" * 32)
_DIG_1 = _k.Digest("c" * 64)
_DIG_2 = _k.Digest("d" * 64)
_DIG_3 = _k.Digest("e" * 64)
_TASK_1 = _k.TaskId("000000000001")
_ATT_1 = _k.AttemptId(_TASK_1, 1)
_ACQ_1 = _k.AcquisitionId("acq-r3c3-0001")
_OP_OBL = _k.OperationId("obl-cleanup-001")
_LIVE_CAPS = (
    _k.PrincipalCapabilities.OBSERVE
    | _k.PrincipalCapabilities.MUTATE_CAPACITY
    | _k.PrincipalCapabilities.SPAWN_RUNNER
    | _k.PrincipalCapabilities.SEND_SIGNAL
    | _k.PrincipalCapabilities.CLEANUP_RECEIPT
    | _k.PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP
)
_NO_CAPS = _k.PrincipalCapabilities(0)


def _bk(project: str = "proj-a", gen: _k.Incarnation = _GEN_1) -> _iso.BindingKey:
    return _iso.BindingKey(_RID, _k.ProjectId(project), gen)


def _binding(bk: _iso.BindingKey, *, enabled: bool = True) -> _m.ProjectBinding:
    return _m.ProjectBinding(
        project_id=bk.project_id,
        shared_root=f"/tmp/r3c3/{bk.project_id.value}",
        machine_name=_k.MachineName("m0"),
        runtime_id=bk.runtime_id,
        binding_generation=bk.binding_gen,
        enabled=enabled,
        runtime_root="/tmp/r3c3-rt",
    )


def _reactor_state(bindings: list[_m.ProjectBinding], *, reg_rev: int = 1) -> _st.ReactorState:
    st = _st.ReactorState(
        runtime_id=_RID,
        instance_id=_INST,
        startup_sequence=1,
        host_id=_HOST,
        boot_id=_BOOT,
        pid=123,
        start_ticks=456,
        executor_epoch=_k.Epoch(1),
        registry_revision=_k.Revision(reg_rev),
        cold_census_complete=True,
    )
    for b in bindings:
        bk = _iso.BindingKey(b.runtime_id, b.project_id, b.binding_generation)
        st.bindings[bk] = _st.BindingRuntimeState(binding=b, validated_registry_rev=_k.Revision(reg_rev))
    return st


def _may_have_sent_record(*, rev: int = 2, evidence_dir_created: bool = False) -> _m.LocalResponsibilityRecord:
    return _m.LocalResponsibilityRecord(
        schema_version=2,
        acquisition_id=_ACQ_1,
        rev=rev,
        state=_m.LocalResponsibilityState.MAY_HAVE_SENT,
        capacity_held=True,
        identity=_m.ResponsibilityIdentity(
            runtime_id=_RID,
            project_id=_k.ProjectId("proj-a"),
            shared_root="/tmp/r3c3/proj-a",
            machine_name=_k.MachineName("m0"),
            binding_generation=_GEN_1,
            task_id=_TASK_1,
            group_name=None,
            attempt_id=None,
            attempt_number=None,
            fencing_token=None,
        ),
        resources=_m.ResponsibilityResources(
            lane="gpu",
            gpu_ids=(0,),
            cpu_slots=None,
            admission_role="primary",
            admitted_as_borrow=False,
            borrow_grant_id=None,
            gpu_limit_gpus=1,
            group_worker_set_epoch=None,
            worker_state_epoch=None,
        ),
        send_gate=_m.ResponsibilitySendGate(
            tx_id=_TX_1,
            executor_epoch=_k.Epoch(1),
            request_id=_REQ_1,
            committed_at=_NOW_UTC,
        ),
        execution=_m.ResponsibilityExecution(evidence_dir_created=evidence_dir_created),
        settlement=_m.ResponsibilitySettlement(),
        cleanup_receipt=None,
        created_at=_NOW_UTC,
        updated_at=_NOW_UTC,
    )


def _op_bound_receipt_record() -> tuple[_m.LocalResponsibilityRecord, _m.CleanupReceipt]:
    rcpt = _m.CleanupReceipt(
        schema_version=2,
        receipt_id="rcpt-r3c3-opbound-0001",
        issued_at=_NOW_UTC,
        issued_by_principal="live_agent",
        runtime_id=_RID,
        project_id=_k.ProjectId("proj-a"),
        binding_generation=_GEN_1,
        acquisition_id=_ACQ_1,
        task_id=_TASK_1,
        attempt_id=_ATT_1,
        attempt_number=1,
        fencing_token=_k.FencingToken(7),
        operation_id=_OP_OBL,
        shared_proof_kind="terminal_attempt",
        shared_proof_ref="attempts/1",
        shared_proof_digest=_DIG_1,
        capacity_released_at=_NOW_UTC,
        writers_quiescent_proof=_m.WritersQuiescentProof(
            host_id=_HOST,
            boot_id=_BOOT,
            pgid_absent_verified=True,
            wrapper_absent_verified=True,
            launch_gate_sealed_or_consumed=True,
            verified_at=_NOW_UTC,
        ),
    )
    rec = _m.LocalResponsibilityRecord(
        schema_version=2,
        acquisition_id=_ACQ_1,
        rev=5,
        state=_m.LocalResponsibilityState.CLEANUP_RECEIPT_ISSUED,
        capacity_held=False,
        identity=_m.ResponsibilityIdentity(
            runtime_id=_RID,
            project_id=_k.ProjectId("proj-a"),
            shared_root="/tmp/r3c3/proj-a",
            machine_name=_k.MachineName("m0"),
            binding_generation=_GEN_1,
            task_id=_TASK_1,
            group_name=None,
            attempt_id=_ATT_1,
            attempt_number=1,
            fencing_token=_k.FencingToken(7),
        ),
        resources=_m.ResponsibilityResources(
            lane="gpu",
            gpu_ids=(0,),
            cpu_slots=None,
            admission_role="primary",
            admitted_as_borrow=False,
            borrow_grant_id=None,
            gpu_limit_gpus=1,
            group_worker_set_epoch=None,
            worker_state_epoch=None,
        ),
        send_gate=_m.ResponsibilitySendGate(
            tx_id=_TX_1,
            executor_epoch=_k.Epoch(1),
            request_id=_REQ_1,
            committed_at=_NOW_UTC,
        ),
        execution=_m.ResponsibilityExecution(
            launch_id=_k.LaunchId("lnch-r3c3-0001"),
            evidence_dir_created=True,
            local_exited_at=_NOW_UTC,
            local_exit_proof={"observed_exit_code": 0},
        ),
        settlement=_m.ResponsibilitySettlement(
            shared_outcome="succeeded",
            shared_proof_kind="terminal_attempt",
            shared_proof_ref="attempts/1",
            shared_proof_digest=_DIG_1,
            shared_settled_at=_NOW_UTC,
        ),
        cleanup_receipt=rcpt,
        created_at=_NOW_UTC,
        updated_at=_NOW_UTC,
    )
    return rec, rcpt


def _make_fake_ledger(*, record: _m.LocalResponsibilityRecord | None = None, free_cpus: int = 4) -> Any:
    ledger = MagicMock(spec=_m.CapacityLedger)
    ledger._runtime_id = _RID
    ledger.get_responsibility.return_value = record
    ledger.observe_readonly.return_value = SimpleNamespace(
        held_gpu_ids=(),
        held_cpu_slots=0,
        capacity_uncertain=False,
        backpressure_active=False,
    )
    ledger.load_cpu_lane_policy.return_value = SimpleNamespace(capacity=free_cpus)
    return ledger


def _make_dispatch(
    st: _st.ReactorState,
    *,
    ledger: Any = None,
    supervisor: Any = None,
    runtime_root: Path | None = None,
) -> _dp.DispatchCoordinator:
    port = MagicMock()
    port.in_flight_bindings.return_value = frozenset()
    lane = MagicMock(spec=_ll.LocalCommitLane)
    lane.ledger = ledger if ledger is not None else _make_fake_ledger()
    lane.evaluate_degraded_state.return_value = _st.DegradedAdmissionState()
    lane.submit.return_value = True
    return _dp.DispatchCoordinator(
        st,
        port,
        lane,
        ledger=lane.ledger,
        supervisor=supervisor,
        machine_name=_k.MachineName("m0"),
        runtime_root=runtime_root or Path("/tmp/r3c3-rt"),
        available_gpus=(0, 1),
        runner_argv_builder=lambda *a, **kw: ("true",),
        clock_mono=lambda: 10.0,
        clock_utc_fn=lambda: _NOW_UTC,
    )


def _proposal(bk: _iso.BindingKey, *, role: str, task_id: _k.TaskId = _TASK_1) -> _dp.ClaimProposal:
    rr = _m.ProvisionalReserveRequest(
        project_id=bk.project_id,
        shared_root=Path(f"/tmp/r3c3/{bk.project_id.value}"),
        machine_name=_k.MachineName("m0"),
        binding_generation=bk.binding_gen,
        task_id=task_id,
        group_name=None,
        lane="gpu",
        gpu_ids=(0,),
        cpu_slots=None,
        admission_role=role,  # type: ignore[arg-type]
        admitted_as_borrow=(role == "borrow"),
        gpu_limit_gpus=1,
        group_worker_set_epoch=None,
        worker_state_epoch=None,
        expected_registry_revision=_k.Revision(1),
    )
    return _dp.ClaimProposal(
        binding_key=bk,
        reserve_request=rr,
        expected_task_rev=_k.ExpectedRevision(_k.Revision(1)),
        claim_digest=_DIG_1,
    )


# ---------------------------------------------------------------------------
# C3-4: SettleTombstonedMayHaveSent + reconciliation + dispatch consumer
# ---------------------------------------------------------------------------


def test_c3_4_settle_tombstoned_may_have_sent_validation() -> None:
    rec = _may_have_sent_record(rev=2)
    tr = _mr.SettleTombstonedMayHaveSent(
        acquisition_id=_ACQ_1,
        task_id=_TASK_1,
        tx_id=_TX_1,
        expected_rev=2,
        tombstone_proof_ref="tombstones/000000000001",
        tombstone_proof_digest=_DIG_2,
        reconcile_input_digest=_DIG_1,
        zero_evidence_verified=True,
    )
    # Valid proof + matching identity + rev + zero evidence -> unlinks record.
    assert _m.validate_and_apply_transition(rec, tr, capabilities=_LIVE_CAPS, updated_at=_NOW_UTC) is None

    # Rejects missing capability.
    with pytest.raises(_m.ResponsibilityTransitionError):
        _m.validate_and_apply_transition(
            rec, tr, capabilities=_k.PrincipalCapabilities.MUTATE_CAPACITY, updated_at=_NOW_UTC
        )

    # Rejects wrong rev.
    with pytest.raises(_m.ResponsibilityTransitionError):
        _m.validate_and_apply_transition(
            rec, replace(tr, expected_rev=99), capabilities=_LIVE_CAPS, updated_at=_NOW_UTC
        )

    # Rejects wrong tx_id.
    with pytest.raises(_m.ResponsibilityTransitionError):
        _m.validate_and_apply_transition(
            rec, replace(tr, tx_id=_k.TxId("9" * 32)), capabilities=_LIVE_CAPS, updated_at=_NOW_UTC
        )

    # Rejects zero_evidence_verified=False.
    with pytest.raises(_m.ResponsibilityTransitionError):
        _m.validate_and_apply_transition(
            rec, replace(tr, zero_evidence_verified=False), capabilities=_LIVE_CAPS, updated_at=_NOW_UTC
        )

    # Rejects when evidence_dir_created is True.
    with pytest.raises(_m.ResponsibilityTransitionError):
        _m.validate_and_apply_transition(
            _may_have_sent_record(rev=2, evidence_dir_created=True),
            tr,
            capabilities=_LIVE_CAPS,
            updated_at=_NOW_UTC,
        )

    # Rejects when execution launch_id is present (also rejected by MAY_HAVE_SENT invariant).
    with pytest.raises(_m.ResponsibilityTransitionError):
        replace(rec, execution=replace(rec.execution, launch_id=_k.LaunchId("lnch-r3c3-9999")))


def test_c3_4_reconciliation_tombstone_settle_vs_hold() -> None:
    rec = _may_have_sent_record(rev=2)

    # Incomplete tombstone proof -> conservative hold preserved.
    obs_incomplete = _rec.SharedAttemptObservation(
        observed=True,
        reconcile_authority_status=_k.AuthorityStatus.CURRENT,
        reconcile_effect_status=_k.EffectStatus.COMMITTED,
        reconcile_decision=_k.TxDecisionStatus.TASK_CLEANED,
        task_tombstone=True,
    )
    plan_hold = _rec.plan_attempt_reconciliation(
        rec,
        evidence=_rec.EvidenceBundle(),
        wrapper_probe=None,
        pgid_probe=None,
        shared_obs=obs_incomplete,
        handoff_active=False,
        capabilities=_LIVE_CAPS,
        now_utc=_NOW_UTC,
    )
    assert isinstance(plan_hold.actions[0], _rec.NoopWait)
    assert plan_hold.actions[0].detail == "cannot skip capacity release"
    assert plan_hold.actions[0].reason.code == "task_cleaned_verify_tombstone"

    # Complete tombstone proof + zero evidence -> SettleTombstonedMayHaveSent (never MarkClaimProvenNoEffect).
    obs_complete = _rec.SharedAttemptObservation(
        observed=True,
        reconcile_authority_status=_k.AuthorityStatus.CURRENT,
        reconcile_effect_status=_k.EffectStatus.COMMITTED,
        reconcile_decision=_k.TxDecisionStatus.TASK_CLEANED,
        task_tombstone=True,
        shared_proof_kind="task_cleaned_tombstone",
        shared_proof_ref="tombstones/000000000001",
        shared_proof_digest=_DIG_2,
    )
    plan_settle = _rec.plan_attempt_reconciliation(
        rec,
        evidence=_rec.EvidenceBundle(),
        wrapper_probe=None,
        pgid_probe=None,
        shared_obs=obs_complete,
        handoff_active=False,
        capabilities=_LIVE_CAPS,
        now_utc=_NOW_UTC,
    )
    assert isinstance(plan_settle.actions[0], _rec.SubmitResponsibilityTransition)
    assert isinstance(plan_settle.actions[0].transition, _mr.SettleTombstonedMayHaveSent)

    # Complete proof but evidence not proven ENOENT on disk -> hold preserved.
    plan_ev_exists = _rec.plan_attempt_reconciliation(
        rec,
        evidence=_rec.EvidenceBundle(missing_files_proven_enoent=False),
        wrapper_probe=None,
        pgid_probe=None,
        shared_obs=obs_complete,
        handoff_active=False,
        capabilities=_LIVE_CAPS,
        now_utc=_NOW_UTC,
    )
    assert isinstance(plan_ev_exists.actions[0], _rec.NoopWait)
    assert plan_ev_exists.actions[0].detail == "cannot skip capacity release"
    assert plan_ev_exists.actions[0].reason.code == "task_cleaned_verify_tombstone"


def test_c3_4_real_ledger_tombstone_unlink_releases_occupancy(tmp_path: Path) -> None:
    paths = _m.MachinePaths(tmp_path / "rt", allow_volatile_for_test=True)
    ledger = _m.CapacityLedger(paths, runtime_id=_RID)
    ledger.run_cold_start_census(blocking=True)
    _m.AgentLifecycleStore(paths).initialize_fresh(runtime_id=_RID, registry_revision=_k.Revision(0), now_iso=_NOW_UTC)
    ledger.initialize_preemptible_lease_slot(capabilities=_LIVE_CAPS)
    rr = _m.ProvisionalReserveRequest(
        project_id=_k.ProjectId("proj-a"),
        shared_root=Path("/tmp/r3c3/proj-a"),
        machine_name=_k.MachineName("m0"),
        binding_generation=_GEN_1,
        task_id=_TASK_1,
        group_name=None,
        lane="gpu",
        gpu_ids=(0,),
        cpu_slots=None,
        admission_role="primary",
        admitted_as_borrow=False,
        gpu_limit_gpus=1,
        group_worker_set_epoch=None,
        worker_state_epoch=None,
        expected_registry_revision=_k.Revision(1),
        acquisition_id=_ACQ_1,
    )
    res = ledger.reserve_provisional(rr, capabilities=_LIVE_CAPS, blocking=True)
    assert isinstance(res, _m.ReservedProvisional)
    assert ledger.observe_readonly().held_gpu_ids == frozenset({0})

    gate = ledger.commit_send_gate(
        _ACQ_1,
        _k.ExpectedRevision(_k.Revision(res.record.rev)),
        capabilities=_LIVE_CAPS,
        tx_id=_TX_1,
        epoch=_k.Epoch(1),
        request_id=_REQ_1,
        blocking=True,
    )
    assert isinstance(gate, _m.SendGateCommitted)
    assert gate.record.state is _m.LocalResponsibilityState.MAY_HAVE_SENT

    # Task evidence on disk blocks settlement (even with attempt_id=None on MAY_HAVE_SENT).
    att_ev_dir = tmp_path / "rt" / "evidence" / "proj-a" / _ATT_1.value
    att_ev_dir.mkdir(parents=True)
    assert _sup.has_task_evidence_on_disk(tmp_path / "rt", _k.ProjectId("proj-a"), _TASK_1) is True

    # Removing task evidence allows durable unlink and releases held GPU capacity.
    att_ev_dir.rmdir()
    assert _sup.has_task_evidence_on_disk(tmp_path / "rt", _k.ProjectId("proj-a"), _TASK_1) is False

    tr = _mr.SettleTombstonedMayHaveSent(
        acquisition_id=_ACQ_1,
        task_id=_TASK_1,
        tx_id=_TX_1,
        expected_rev=gate.record.rev,
        tombstone_proof_ref="tombstones/000000000001",
        tombstone_proof_digest=_DIG_2,
        reconcile_input_digest=_DIG_1,
        zero_evidence_verified=True,
    )
    out = ledger.apply_transition(
        _ACQ_1,
        _k.ExpectedRevision(_k.Revision(gate.record.rev)),
        tr,
        capabilities=_LIVE_CAPS,
        blocking=True,
    )
    assert isinstance(out, _m.RecordUnlinked)
    assert ledger.get_responsibility(_ACQ_1) is None
    assert ledger.observe_readonly().held_gpu_ids == frozenset()


class _DirectLedgerSink:
    """Thin synchronous ResponsibilitySink backed by a real CapacityLedger."""

    def __init__(self, ledger: _m.CapacityLedger) -> None:
        self._ledger = ledger

    def read_census(self, *, max_records: int = 4096, blocking: bool = False) -> _m.CensusSnapshot | _m.BusyLockYield:
        return self._ledger.read_census(max_records=max_records, blocking=blocking)

    def iter_responsibilities(self) -> Any:
        result = self._ledger.list_responsibilities(blocking=False)
        return result if isinstance(result, _m.BusyLockYield) else iter(result)

    def read_responsibility(self, acquisition_id: _k.AcquisitionId) -> _m.LocalResponsibilityRecord | None:
        return self._ledger.get_responsibility(acquisition_id)

    def submit_transition(
        self,
        acquisition_id: _k.AcquisitionId,
        expected_rev: _k.ExpectedRevision,
        transition: _m.ResponsibilityTransition,
        *,
        capabilities: _k.PrincipalCapabilities,
        op_id: _k.OperationId,
        request_id: _k.RequestId | None = None,
    ) -> _ep.TransitionSubmitOutcome:
        out = self._ledger.apply_transition(
            acquisition_id, expected_rev, transition, capabilities=capabilities, blocking=True
        )
        return _ep.TransitionAppliedImmediate(op_id, out)

    def poll_completed_transitions(self) -> tuple[_ep.CompletedTransitionEvent, ...]:
        return ()


def _init_real_ledger(tmp_path: Path, name: str = "rt") -> tuple[Path, _m.CapacityLedger]:
    rt = tmp_path / name
    paths = _m.MachinePaths(rt, allow_volatile_for_test=True)
    ledger = _m.CapacityLedger(paths, runtime_id=_RID)
    ledger.run_cold_start_census(blocking=True)
    _m.AgentLifecycleStore(paths).initialize_fresh(runtime_id=_RID, registry_revision=_k.Revision(0), now_iso=_NOW_UTC)
    ledger.initialize_preemptible_lease_slot(capabilities=_LIVE_CAPS)
    return rt, ledger


def _seed_op_bound_receipt_in_ledger(
    ledger: _m.CapacityLedger,
    *,
    acq_id: _k.AcquisitionId,
    attempt_id: _k.AttemptId,
    receipt_id: str,
    tx_id: _k.TxId,
    req_id: _k.RequestId,
) -> tuple[_m.LocalResponsibilityRecord, _m.CleanupReceipt]:
    rr = _m.ProvisionalReserveRequest(
        project_id=_k.ProjectId("proj-a"),
        shared_root=Path("/tmp/r3c3/proj-a"),
        machine_name=_k.MachineName("m0"),
        binding_generation=_GEN_1,
        task_id=attempt_id.task_id,
        group_name=None,
        lane="gpu",
        gpu_ids=(0 if attempt_id.attempt_number == 1 else 1,),
        cpu_slots=None,
        admission_role="primary",
        admitted_as_borrow=False,
        gpu_limit_gpus=1,
        group_worker_set_epoch=None,
        worker_state_epoch=None,
        expected_registry_revision=_k.Revision(1),
        acquisition_id=acq_id,
    )
    res = ledger.reserve_provisional(rr, capabilities=_LIVE_CAPS, blocking=True)
    assert isinstance(res, _m.ReservedProvisional)
    gate = ledger.commit_send_gate(
        acq_id,
        _k.ExpectedRevision(_k.Revision(res.record.rev)),
        capabilities=_LIVE_CAPS,
        tx_id=tx_id,
        epoch=_k.Epoch(1),
        request_id=req_id,
        blocking=True,
    )
    assert isinstance(gate, _m.SendGateCommitted)
    cur = gate.record
    ft = _k.FencingToken(6 + attempt_id.attempt_number)
    for tr in (
        _m.MarkClaimCommitted(attempt_id, attempt_id.attempt_number, ft, tx_id),
        _m.MarkLaunchAuthorized(_k.LaunchId(f"lnch-{acq_id.value}"), True),
        _m.MarkLocalExited({"observed_exit_code": 0}, _k.ReasonRef("execution", "exited")),
        _m.MarkSharedSettled("succeeded", "terminal_attempt", f"attempts/{attempt_id.attempt_number}", _DIG_1),
    ):
        applied = ledger.apply_transition(
            acq_id, _k.ExpectedRevision(_k.Revision(cur.rev)), tr, capabilities=_LIVE_CAPS, blocking=True
        )
        assert isinstance(applied, _m.TransitionApplied)
        cur = applied.record
    rcpt = _m.CleanupReceipt(
        schema_version=2,
        receipt_id=receipt_id,
        issued_at=_NOW_UTC,
        issued_by_principal="live_agent",
        runtime_id=_RID,
        project_id=_k.ProjectId("proj-a"),
        binding_generation=_GEN_1,
        acquisition_id=acq_id,
        task_id=attempt_id.task_id,
        attempt_id=attempt_id,
        attempt_number=attempt_id.attempt_number,
        fencing_token=ft,
        operation_id=_OP_OBL,
        shared_proof_kind="terminal_attempt",
        shared_proof_ref=f"attempts/{attempt_id.attempt_number}",
        shared_proof_digest=_DIG_1,
        capacity_released_at=_NOW_UTC,
        writers_quiescent_proof=_m.WritersQuiescentProof(
            host_id=_HOST,
            boot_id=_BOOT,
            pgid_absent_verified=True,
            wrapper_absent_verified=True,
            launch_gate_sealed_or_consumed=True,
            verified_at=_NOW_UTC,
        ),
    )
    issued = ledger.apply_transition(
        acq_id,
        _k.ExpectedRevision(_k.Revision(cur.rev)),
        _m.IssueCleanupReceipt(rcpt),
        capabilities=_LIVE_CAPS,
        blocking=True,
    )
    assert isinstance(issued, _m.TransitionApplied)
    return issued.record, rcpt


def test_c3_4_dispatch_consumes_pending_tombstone_verifications(tmp_path: Path) -> None:
    bk = _bk()
    st = _reactor_state([_binding(bk)])
    rt, ledger = _init_real_ledger(tmp_path)
    rr = _m.ProvisionalReserveRequest(
        project_id=_k.ProjectId("proj-a"),
        shared_root=Path("/tmp/r3c3/proj-a"),
        machine_name=_k.MachineName("m0"),
        binding_generation=_GEN_1,
        task_id=_TASK_1,
        group_name=None,
        lane="gpu",
        gpu_ids=(0,),
        cpu_slots=None,
        admission_role="primary",
        admitted_as_borrow=False,
        gpu_limit_gpus=1,
        group_worker_set_epoch=None,
        worker_state_epoch=None,
        expected_registry_revision=_k.Revision(1),
        acquisition_id=_ACQ_1,
    )
    res = ledger.reserve_provisional(rr, capabilities=_LIVE_CAPS, blocking=True)
    assert isinstance(res, _m.ReservedProvisional)
    gate = ledger.commit_send_gate(
        _ACQ_1,
        _k.ExpectedRevision(_k.Revision(res.record.rev)),
        capabilities=_LIVE_CAPS,
        tx_id=_TX_1,
        epoch=_k.Epoch(1),
        request_id=_REQ_1,
        blocking=True,
    )
    assert isinstance(gate, _m.SendGateCommitted)

    # Real AttemptSupervisor discovers MAY_HAVE_SENT + TASK_CLEANED (incomplete tombstone proof).
    sync_sink = MagicMock()
    sync_sink.poll_results.return_value = ()
    sync_sink.inflight_keys.return_value = frozenset()
    sup = _sup.AttemptSupervisor(
        machine_root=rt,
        instance_id=_INST,
        capabilities=_LIVE_CAPS,
        responsibilities=_DirectLedgerSink(ledger),
        sync_sink=sync_sink,
        now_utc_fn=lambda: _NOW_UTC,
        monotonic_fn=lambda: 10.0,
    )
    budget = _k.WorkBudget(_k.WorkBudgetPolicy(64, 128, 1000), clock_ns=lambda: 0)
    sup.cold_start_census(budget)
    assert sup.is_startup_complete
    sup._obs[_ACQ_1] = (
        _rec.SharedAttemptObservation(
            observed=True,
            reconcile_authority_status=_k.AuthorityStatus.CURRENT,
            reconcile_effect_status=_k.EffectStatus.COMMITTED,
            reconcile_decision=_k.TxDecisionStatus.TASK_CLEANED,
            task_tombstone=True,
        ),
        10.0,
    )
    dispatch = _make_dispatch(st, ledger=ledger, supervisor=sup, runtime_root=rt)

    # _step_tombstone_verifications discovers pending work via REAL supervisor (no mocking/seeding).
    errs: list[str] = []
    dispatch._step_tombstone_verifications(10.0, errs)
    assert errs == []
    assert _ACQ_1 in dispatch.pending_tombstone_verifications
    reqs = [r for _, r in dispatch._port_q if r.operation_kind is _iso.OperationKind.OBSERVE_SCOPE_STATE]
    assert len(reqs) == 1
    assert reqs[0].payload.scope_kind == "attempt"
    assert reqs[0].payload.task_id == _TASK_1
    assert reqs[0].payload.attempt_id is None
    req = reqs[0]
    ref = dispatch._claim_refs[req.request_id]
    assert ref.tombstone_verify is True

    # Incomplete observe response preserves the tombstone hold.
    incomplete_ev = _iso.PortEvent(
        request_id=req.request_id,
        tx_id=req.tx_id,
        operation_kind=_iso.OperationKind.OBSERVE_SCOPE_STATE,
        binding_key=bk,
        registry_revision=_k.Revision(1),
        executor_epoch=_k.Epoch(1),
        authority_status=_k.AuthorityStatus.CURRENT,
        effect_status=_k.EffectStatus.COMMITTED,
        reason=None,
        worker_slot=0,
        latency_ms=1.0,
        payload=_iso.ObserveScopeStateResponsePayload(
            scope_kind="attempt",
            verdict=_k.ProofVerdict.VERIFIED,
            summary_entries={"task_tombstone": "true", "task_id": _TASK_1.value},
        ),
    )
    dispatch._on_tombstone_observe(incomplete_ev, ref, 11.0)
    assert _ACQ_1 in dispatch.pending_tombstone_verifications
    assert not dispatch._pending_trs

    # Complete verified tombstone response submits SettleTombstonedMayHaveSent and clears hold on commit.
    dispatch._claim_refs[req.request_id] = ref
    verified_ev = replace(
        incomplete_ev,
        payload=_iso.ObserveScopeStateResponsePayload(
            scope_kind="attempt",
            verdict=_k.ProofVerdict.VERIFIED,
            summary_entries={
                "task_tombstone": "true",
                "task_id": _TASK_1.value,
                "shared_proof_kind": "task_cleaned_tombstone",
                "shared_proof_ref": "tombstones/000000000001",
                "shared_proof_digest": _DIG_2.value,
            },
        ),
    )
    dispatch._on_tombstone_observe(verified_ev, ref, 12.0)
    assert len(dispatch._pending_trs) == 1
    (op_id, acq_id), ptr = next(iter(dispatch._pending_trs.items()))
    assert acq_id == _ACQ_1
    assert isinstance(ptr.transition, _mr.SettleTombstonedMayHaveSent)
    assert _ACQ_1 in dispatch.pending_tombstone_verifications

    # Simulate commit completion -> clears hold.
    comp = _ll.LocalCommitCompletion(
        commit_key=_ACQ_1,
        expected_rev=_k.ExpectedRevision(_k.Revision(2)),
        op_id=op_id,
        owner_instance_id=_INST,
        executor_epoch=_k.Epoch(1),
        registry_revision=_k.Revision(1),
        binding_key=bk,
        kind=_st.LocalCommitKind.APPLY_TRANSITION,
        outcome="committed",
        new_rev=None,
        tx_id=_TX_1,
        request_id=req.request_id,
        payload=_m.RecordUnlinked(_ACQ_1, 2),
    )
    assert dispatch.ingest_local_completion(comp, now_mono=13.0) is True
    assert _ACQ_1 not in dispatch.pending_tombstone_verifications


# ---------------------------------------------------------------------------
# C3-5: Operation-bound CLEANUP_RECEIPT_ISSUED cold recovery
# ---------------------------------------------------------------------------


def test_c3_5_reconciliation_marks_shared_ack_verified_only_with_proof() -> None:
    rec, rcpt = _op_bound_receipt_record()

    # Unobserved -> shared_ack_verified is False.
    plan_unobs = _rec.plan_attempt_reconciliation(
        rec,
        evidence=_rec.EvidenceBundle(),
        wrapper_probe=None,
        pgid_probe=None,
        shared_obs=_rec.SharedAttemptObservation(observed=False),
        handoff_active=False,
        capabilities=_LIVE_CAPS,
        now_utc=_NOW_UTC,
    )
    assert isinstance(plan_unobs.actions[0], _rec.AdvanceEvidenceCleanup)
    assert plan_unobs.actions[0].operation_id == _OP_OBL
    assert plan_unobs.actions[0].shared_ack_verified is False

    # Terminal tombstone proof -> shared_ack_verified is True.
    plan_tomb = _rec.plan_attempt_reconciliation(
        rec,
        evidence=_rec.EvidenceBundle(),
        wrapper_probe=None,
        pgid_probe=None,
        shared_obs=_rec.SharedAttemptObservation(observed=True, task_tombstone=True),
        handoff_active=False,
        capabilities=_LIVE_CAPS,
        now_utc=_NOW_UTC,
    )
    assert isinstance(plan_tomb.actions[0], _rec.AdvanceEvidenceCleanup)
    assert plan_tomb.actions[0].shared_ack_verified is True

    # Matching receipt ack proof -> shared_ack_verified is True.
    plan_ack = _rec.plan_attempt_reconciliation(
        rec,
        evidence=_rec.EvidenceBundle(),
        wrapper_probe=None,
        pgid_probe=None,
        shared_obs=_rec.SharedAttemptObservation(
            observed=True,
            shared_settled=True,
            shared_proof_ref=rcpt.receipt_id,
            shared_proof_digest=rcpt.digest(),
        ),
        handoff_active=False,
        capabilities=_LIVE_CAPS,
        now_utc=_NOW_UTC,
    )
    assert isinstance(plan_ack.actions[0], _rec.AdvanceEvidenceCleanup)
    assert plan_ack.actions[0].shared_ack_verified is True


def test_c3_5_supervisor_exposes_and_observes_and_retires_op_bound_receipts(tmp_path: Path) -> None:
    rec, _rcpt = _op_bound_receipt_record()
    resp_sink = MagicMock()
    resp_sink.read_census.return_value = _m.CensusSnapshot(
        summary=_m.CensusSummary(
            census_complete=True,
            total_records=1,
            hot_count=0,
            drain_shared_count=0,
            cleanup_count=1,
            corrupt_files=(),
            backpressure_active=False,
            capacity_uncertain=False,
        ),
        records=(rec,),
        occupancy=_m.OccupancySnapshot(
            held_gpu_ids=frozenset(),
            held_cpu_slots=0,
            held_record_count=0,
            drain_shared_count=0,
            cleanup_count=1,
            total_record_count=1,
            backpressure_active=False,
            capacity_uncertain=False,
            census_complete=True,
        ),
    )
    resp_sink.iter_responsibilities.return_value = (rec,)
    sync_sink = MagicMock()
    sync_sink.poll_results.return_value = ()
    sync_sink.inflight_keys.return_value = frozenset()
    sync_sink.submit_observe_attempt.return_value = SimpleNamespace(request_id=_REQ_1)

    sup = _sup.AttemptSupervisor(
        machine_root=tmp_path,
        instance_id=_INST,
        capabilities=_LIVE_CAPS,
        responsibilities=resp_sink,
        sync_sink=sync_sink,
        now_utc_fn=lambda: _NOW_UTC,
        monotonic_fn=lambda: 100.0,
    )
    budget = _k.WorkBudget(_k.WorkBudgetPolicy(64, 128, 1000), clock_ns=lambda: 0)
    sup.cold_start_census(budget)
    assert sup.is_startup_complete
    assert sup.pending_operation_bound_cleanups() == (rec,)

    # Without observation, supervisor emits ObserveAttemptRequest for the op-bound receipt.
    step = sup.step_sync_and_reconcile(budget)
    assert step.sync_requests_submitted == 1
    sync_sink.submit_observe_attempt.assert_called_once()

    # Once tombstone observation arrives, supervisor resumes retirement via advance_responsibility_cleanup.
    sup._obs[_ACQ_1] = (_rec.SharedAttemptObservation(observed=True, task_tombstone=True), 100.0)
    sup._cleanup = MagicMock()
    sup._cleanup.advance_responsibility_cleanup.return_value = _ep.CleanupPendingProgress("retired", ())
    step2 = sup.step_sync_and_reconcile(budget)
    assert step2.cleanups_advanced == 1
    sup._cleanup.advance_responsibility_cleanup.assert_called_once()
    call_kw = sup._cleanup.advance_responsibility_cleanup.call_args.kwargs
    assert call_kw["shared_ack_committed"] is True
    assert call_kw["operation_id"] == _OP_OBL
    assert _ACQ_1 not in sup._records


def test_c3_5_dispatch_redrives_obligation_for_op_bound_receipt(tmp_path: Path) -> None:
    bk = _bk()
    st = _reactor_state([_binding(bk)])
    rt, ledger = _init_real_ledger(tmp_path)
    att2 = _k.AttemptId(_TASK_1, 2)
    acq2 = _k.AcquisitionId("acq-r3c3-0002")
    _rec1, _rcpt1 = _seed_op_bound_receipt_in_ledger(
        ledger,
        acq_id=_ACQ_1,
        attempt_id=_ATT_1,
        receipt_id="rcpt-r3c3-opbound-0001",
        tx_id=_TX_1,
        req_id=_REQ_1,
    )
    _rec2, _rcpt2 = _seed_op_bound_receipt_in_ledger(
        ledger,
        acq_id=acq2,
        attempt_id=att2,
        receipt_id="rcpt-r3c3-opbound-0002",
        tx_id=_k.TxId("4" * 32),
        req_id=_k.RequestId("5" * 32),
    )

    # Create real evidence files on disk for both attempts; cleanup must delete them BEFORE ack!
    ev1 = rt / "evidence" / "proj-a" / _ATT_1.value
    ev2 = rt / "evidence" / "proj-a" / att2.value
    ev1.mkdir(parents=True)
    ev2.mkdir(parents=True)
    (ev1 / "progress.json").write_text("{}", encoding="utf-8")
    (ev2 / "progress.json").write_text("{}", encoding="utf-8")

    sync_sink = MagicMock()
    sync_sink.poll_results.return_value = ()
    sync_sink.inflight_keys.return_value = frozenset()
    sup = _sup.AttemptSupervisor(
        machine_root=rt,
        instance_id=_INST,
        capabilities=_LIVE_CAPS,
        responsibilities=_DirectLedgerSink(ledger),
        sync_sink=sync_sink,
        now_utc_fn=lambda: _NOW_UTC,
        monotonic_fn=lambda: 10.0,
    )
    sup._cleanup._scope_fn = lambda: (_HOST, _BOOT)
    budget = _k.WorkBudget(_k.WorkBudgetPolicy(64, 128, 1000), clock_ns=lambda: 0)
    sup.cold_start_census(budget)
    assert sup.is_startup_complete
    assert len(sup.pending_operation_bound_cleanups()) == 2

    dispatch = _make_dispatch(st, ledger=ledger, supervisor=sup, runtime_root=rt)
    submitted_reqs: list[_iso.PortRequest[Any]] = []
    dispatch._port.health_snapshot.return_value = SimpleNamespace(
        envelope="healthy",
        free_slot_count=4,
        overdue_worker_count=0,
        foreign_occupied_slot_count=0,
        unreaped_worker_count=0,
    )

    def _record_submit(req: _iso.PortRequest[Any], **_kw: Any) -> None:
        if req.operation_kind is _iso.OperationKind.ADVANCE_OBLIGATION_STEP:
            assert not ev1.exists(), "ev1 must be deleted BEFORE pinned ack is submitted"
            assert not ev2.exists(), "ev2 must be deleted BEFORE pinned ack is submitted"
        submitted_reqs.append(req)

    dispatch._port.submit.side_effect = _record_submit

    # Tick 1: real supervisor + real cleanup deletes BOTH attempt evidence dirs BEFORE
    # emitting ONE aggregated pinned ack through real run_tick() -> port.submit().
    summary1 = dispatch.run_tick(now_mono=10.0, enable_renewals=False, enable_snapshots=False)
    assert summary1.errors == ()
    _p0 = next(iter(st.pending_local_cleanups.values()))
    assert not ev1.exists(), f"ev1 survived; stage={_p0.stage} last_error={_p0.last_error}"
    assert not ev2.exists()
    ack_reqs = [r for r in submitted_reqs if r.operation_kind is _iso.OperationKind.ADVANCE_OBLIGATION_STEP]
    assert len(ack_reqs) == 1
    ack_req = ack_reqs[0]
    assert ack_req.request_id in dispatch._ack_keys
    wire_acks = ack_req.payload.completed_local_cleanup_acks
    assert len(wire_acks) == 1
    assert set(wire_acks[0].cleaned_acquisition_ids) == {_ACQ_1, acq2}
    assert set(wire_acks[0].verified_attempt_ids) == {_ATT_1, att2}
    assert len(st.pending_local_cleanups) == 1
    ack_key = next(iter(st.pending_local_cleanups))
    assert st.pending_local_cleanups[ack_key].stage == "ack_in_flight"

    # Worker confirms durable shared ack via idempotent (PROVEN_NO_EFFECT, ProgressScope.SHARED)
    # through real ingest_port_event() (simulating a peer machine still unacked).
    ev = _iso.PortEvent(
        request_id=ack_req.request_id,
        tx_id=ack_req.tx_id,
        operation_kind=_iso.OperationKind.ADVANCE_OBLIGATION_STEP,
        binding_key=bk,
        registry_revision=_k.Revision(1),
        executor_epoch=_k.Epoch(1),
        authority_status=_k.AuthorityStatus.CURRENT,
        effect_status=_k.EffectStatus.PROVEN_NO_EFFECT,
        reason=None,
        worker_slot=0,
        latency_ms=1.0,
        payload=_iso.AdvanceObligationStepResponsePayload(
            obligation_id=_OP_OBL,
            progress_scope=_k.ProgressScope.SHARED,
            wait_scope=_k.WaitScope.NONE,
            next_cursor=None,
            more=False,
            idle_blocking=False,
        ),
    )
    assert dispatch.ingest_port_event(ev, now_mono=11.0) is True
    assert st.pending_local_cleanups[ack_key].stage == "ack_committed_retiring"

    # Tick 2: retires BOTH local responsibilities from the REAL CapacityLedger.
    summary2 = dispatch.run_tick(now_mono=11.0, enable_renewals=False, enable_snapshots=False)
    assert summary2.errors == ()
    assert ack_key not in st.pending_local_cleanups
    assert ledger.get_responsibility(_ACQ_1) is None
    assert ledger.get_responsibility(acq2) is None


# ---------------------------------------------------------------------------
# R3-2: Agent-side Gather maintenance discovery from OBSERVE_SCOPE_STATE
# ---------------------------------------------------------------------------


def test_r3_2_observe_ws_discovers_gather_maintenance_from_observe_scope_state() -> None:
    bk = _bk()
    st = _reactor_state([_binding(bk)])
    dispatch = _make_dispatch(st)
    port = dispatch._port
    lane = dispatch._lane
    ws = _ws.WorkingSetManager(state=st)
    reactor = _rx.AgentReactor(st, port, lane, dispatch, working_set=ws, clock_mono=lambda: 10.0)
    try:
        entry = st.bindings[bk]
        entry.outbox_tail_confirmed = True

        real_payload = _iso.ObserveScopeStateResponsePayload(
            scope_kind="scope_fence",
            verdict=_k.ProofVerdict.VERIFIED,
            scope_vector_digest=_DIG_1,
            has_demand=False,
            quiescent=True,
            outbox_revision=1,
            gather_maintenance_task_id=_TASK_1,
        )
        ev = _iso.PortEvent(
            request_id=_REQ_1,
            tx_id=_TX_1,
            operation_kind=_iso.OperationKind.OBSERVE_SCOPE_STATE,
            binding_key=bk,
            registry_revision=_k.Revision(1),
            executor_epoch=_k.Epoch(1),
            authority_status=_k.AuthorityStatus.CURRENT,
            effect_status=_k.EffectStatus.COMMITTED,
            reason=None,
            worker_slot=0,
            latency_ms=1.0,
            payload=real_payload,
        )
        reactor._observe_ws(ev, 11.0)
        assert reactor._pending_gather_maint[bk] == _TASK_1.value
        assert entry.outbox_tail_confirmed is False
        ob_lane = entry.lane_states[_st.QuiescenceLane.OBLIGATIONS]
        assert ob_lane.state == "active"
    finally:
        reactor.close()


# ---------------------------------------------------------------------------
# R3-5: Ungranted borrow proposals do NOT preempt Idle Jobs
# ---------------------------------------------------------------------------


def test_r3_5_ungranted_borrow_does_not_preempt_idle_job() -> None:
    bk = _bk()
    st = _reactor_state([_binding(bk)])
    st.bindings[bk].initially_reconciled = True
    st.gpu_probe = SimpleNamespace(is_unknown=False)  # type: ignore[assignment]
    dispatch = _make_dispatch(st)

    # Queue an ungranted borrow proposal (no BorrowGrant issued yet).
    borrow_prop = _proposal(bk, role="borrow")
    dispatch.queue_claim_proposal(borrow_prop)

    # pending_reserve_requests still exposes it for proof acquisition,
    # while grant_backed_reserve_requests excludes it!
    assert len(dispatch.pending_reserve_requests()) == 1
    assert dispatch.grant_backed_reserve_requests() == ()

    # Add an ungranted borrow RetainedCandidate as well.
    st.bindings[bk].retained_candidates[_TASK_1] = _st.RetainedCandidate(
        task_id=_TASK_1,
        lane=_k.Lane.GPU,
        admission_role=_k.AdmissionRole.BORROW,
        round_id=_k.OperationId("rnd-borrow-1"),
        observed_mono=10.0,
    )

    idle_ctrl = MagicMock(spec=_ic.IdleController)
    idle_ctrl.has_pending_commit.return_value = False
    idle_ctrl.tick.return_value = _ic.IdleControllerState(
        phase="idle",
        reason=None,
        idle_instance_id=None,
        lease_rev=None,
        resolved_gpu_ids=(),
        idle_since_mono=None,
        idle_elapsed_seconds=0.0,
        next_retry_mono=None,
        next_retry_at_utc=None,
        failure_count=0,
        last_exit_reason=None,
        last_status_seq=0,
        active_process_identity=None,
        adopted_on_cold_start=False,
        command_started_at=None,
        blocked_error=None,
    )
    ws = _ws.WorkingSetManager(state=st)
    ws._registry_revision = _k.Revision(1)

    reactor = _rx.AgentReactor(
        st,
        dispatch._port,
        dispatch._lane,
        dispatch,
        working_set=ws,
        idle_controller=idle_ctrl,
        clock_mono=lambda: 10.0,
    )
    try:
        handoff = _m.HandoffFenceSnapshot(membership_rev=0, pending_count=0)
        errs: list[str] = []
        reactor._phase3(10.0, 100.0, None, handoff, errs)
        assert errs == []
        assert idle_ctrl.tick.call_args.kwargs["training_signal"] == "quiet"

        # Once a borrow grant is actually active, training_signal flips to "busy".
        st.active_borrow_grants["gpu"] = _m.BorrowGrant(
            grant_id="bg-test-001",
            project_id=bk.project_id,
            task_id=_TASK_1,
            capacity_digest=_DIG_1,
            registry_revision=_k.Revision(1),
            expires_mono=20.0,
            lane="gpu",
            gpu_ids=(0,),
            cpu_slots=None,
        )
        reactor._phase3(11.0, 101.0, None, handoff, errs)
        assert idle_ctrl.tick.call_args.kwargs["training_signal"] == "busy"

        # A primary proposal in _claims is always included in grant_backed_reserve_requests.
        st.active_borrow_grants.clear()
        dispatch.queue_claim_proposal(_proposal(bk, role="primary", task_id=_k.TaskId("000000000002")))
        assert len(dispatch.grant_backed_reserve_requests()) == 1
        assert dispatch.grant_backed_reserve_requests()[0].admission_role == "primary"
    finally:
        reactor.close()
