"""Focused regression tests for Round-2 Audit Track R2-C4 (agent state, dispatch, reactor, idle, mailbox)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

from qqtools.plugins.qexp import isolation as _iso
from qqtools.plugins.qexp import kernel as _k
from qqtools.plugins.qexp import machine as _m
from qqtools.plugins.qexp.agent import dispatch as _dp
from qqtools.plugins.qexp.agent import idle_controller as _ic
from qqtools.plugins.qexp.agent import local_lanes as _ll
from qqtools.plugins.qexp.agent import progress_mailbox as _pm
from qqtools.plugins.qexp.agent import reactor as _rx
from qqtools.plugins.qexp.agent import state as _st
from qqtools.plugins.qexp.agent import sync_adapter as _sa
from qqtools.plugins.qexp.agent import telemetry as _tm
from qqtools.plugins.qexp.execution import ports as _ep

_NOW_UTC = "2026-12-24T18:00:00Z"
_RID = _k.RuntimeId("a" * 64)
_INST = _k.InstanceId("b" * 32)
_BOOT = _k.BootId("550e8400-e29b-41d4-a716-446655440000")
_GEN_1 = _k.Incarnation("0195f1e2d3c4b5a69788796a5b4c3d01")
_REQ_1 = _k.RequestId("1" * 32)
_REQ_2 = _k.RequestId("2" * 32)
_TX_1 = _k.TxId("3" * 32)


def _bk(project: str = "proj-a", gen: _k.Incarnation = _GEN_1, runtime: _k.RuntimeId = _RID) -> _iso.BindingKey:
    return _iso.BindingKey(runtime, _k.ProjectId(project), gen)


def _binding(bk: _iso.BindingKey, *, enabled: bool = True, root: str = "/tmp/r2c4") -> _m.ProjectBinding:
    return _m.ProjectBinding(
        project_id=bk.project_id,
        shared_root=f"{root}/{bk.project_id.value}",
        machine_name=_k.MachineName("m0"),
        runtime_id=bk.runtime_id,
        binding_generation=bk.binding_gen,
        enabled=enabled,
        runtime_root="/var/lib/qexp/runtime",
    )


def _reactor_state(bindings: list[_m.ProjectBinding], *, reg_rev: int = 1) -> _st.ReactorState:
    st = _st.ReactorState(
        runtime_id=_RID,
        instance_id=_INST,
        startup_sequence=1,
        host_id=_k.HostId("host-1"),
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


def _make_fake_ledger(*, free_gpus: tuple[int, ...] = (0, 1), free_cpus: int = 4) -> Any:
    ledger = MagicMock(spec=_m.CapacityLedger)
    ledger._runtime_id = _RID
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
    available_gpus: tuple[int, ...] = (0, 1),
    fault_store: _tm.FaultStore | None = None,
    supervisor: Any = None,
) -> _dp.DispatchCoordinator:
    port = MagicMock()
    port.in_flight_bindings.return_value = frozenset()
    lane = MagicMock(spec=_ll.LocalCommitLane)
    lane.ledger = ledger if ledger is not None else _make_fake_ledger(free_gpus=available_gpus)
    lane.evaluate_degraded_state.return_value = _st.DegradedAdmissionState()
    return _dp.DispatchCoordinator(
        st,
        port,
        lane,
        ledger=lane.ledger,
        fault_store=fault_store,
        supervisor=supervisor,
        machine_name=_k.MachineName("m0"),
        runtime_root=Path("/tmp/r2c4-rt"),
        available_gpus=available_gpus,
        runner_argv_builder=lambda *a, **kw: ("true",),
        clock_mono=lambda: 10.0,
        clock_utc_fn=lambda: _NOW_UTC,
    )


def _valid_v3(local_seq: int, *, message: str | None = None, metrics: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "protocol_version": 3,
        "update_id": f"u-{local_seq}",
        "local_seq": local_seq,
        "activity": {
            "stage": "train",
            "current": local_seq,
            "total": 1000,
            "unit": "step",
            "message": message,
        },
        "overall": None,
        "metrics": {"loss": 0.5} if metrics is None else metrics,
        "completeness": {"complete": True, "omitted_metrics": 0, "reasons": []},
    }


def _port_event(
    bk: _iso.BindingKey,
    op: _iso.OperationKind,
    payload: Any,
    *,
    req_id: _k.RequestId | None = None,
    reg_rev: int = 1,
    effect: _k.EffectStatus = _k.EffectStatus.COMMITTED,
) -> _iso.PortEvent[Any]:
    return _iso.PortEvent(
        request_id=req_id or _REQ_1,
        tx_id=_TX_1,
        operation_kind=op,
        binding_key=bk,
        executor_epoch=_k.Epoch(1),
        registry_revision=_k.Revision(reg_rev),
        authority_status=_k.AuthorityStatus.CURRENT,
        effect_status=effect,
        reason=None,
        payload=payload,
        worker_slot=None,
        latency_ms=1.0,
    )


def _meta(bk: _iso.BindingKey, op: _iso.OperationKind, payload: Any) -> _dp._PortMeta:
    req = _iso.PortRequest(
        request_id=_REQ_1,
        tx_id=_TX_1,
        operation_kind=op,
        binding_key=bk,
        canonical_shared_root=f"/tmp/r2c4/{bk.project_id.value}",
        registry_revision=_k.Revision(1),
        delegator_principal=_k.PrincipalKind.LIVE_AGENT,
        actor_capabilities=_k.PrincipalCapabilities.OBSERVE,
        binding_enabled=True,
        source_revisions={},
        payload=payload,
    )
    return _dp._PortMeta(req=req)


def test_r2_2_borrow_proof_uses_sampled_capacity_and_shared_predicate() -> None:
    bk = _bk("proj-a")
    st = _reactor_state([_binding(bk)])
    dig = _k.Digest("a" * 64)
    entry = st.bindings[bk]
    dp_two = _make_dispatch(st, available_gpus=(0, 1))
    rx = _rx.AgentReactor(st, dp_two._port, dp_two._lane, dp_two, clock_mono=lambda: 10.0)

    # Reactor has a different cached _prev_free_cap than the worker's sampled capacity.
    rx._prev_free_cap = ((0, 1, 2, 3), 8)
    rx._obs_req_lanes[_REQ_1] = "gpu"
    obs_pl = _iso.ObserveScopeStateResponsePayload(
        scope_kind="primary_demand",
        verdict=_k.ProofVerdict.VERIFIED,
        scope_vector_digest=dig,
        has_demand=False,
        min_aggregation_needed=4,
        sampled_free_gpu_count=2,
        sampled_free_cpu_count=4,
    )
    rx._observe_ws(_port_event(bk, _iso.OperationKind.OBSERVE_SCOPE_STATE, obs_pl, req_id=_REQ_1), 10.0)
    assert entry.primary_emptiness_proof is not None
    assert entry.primary_emptiness_proof.free_gpu_count == 2
    assert entry.primary_emptiness_proof.free_cpu_count == 4
    assert entry.primary_emptiness_proof.min_aggregation_needed == 4

    # GPU 2 -> 3 stays valid under both reactor and dispatch (3 < min_aggregation_needed=4).
    dp_three = _make_dispatch(st, available_gpus=(0, 1, 2))
    assert dp_three.can_admit_borrow(_k.Lane.GPU) is True
    rx._invalidate_primary_emptiness_for_capacity(11.0, free_gpu_count=3, free_cpu_count=4)
    assert entry.primary_emptiness_proof is not None

    # GPU 3 -> 4 reaches min_aggregation_needed=4: both dispatch and reactor reject/invalidate.
    dp_four = _make_dispatch(st, available_gpus=(0, 1, 2, 3))
    assert dp_four.can_admit_borrow(_k.Lane.GPU) is False
    stale_req_id = _REQ_2
    rx._req_turns[stale_req_id] = (_k.Revision(1), 0)
    rx._req_cap_epochs[stale_req_id] = rx._capacity_epoch
    rx._invalidate_primary_emptiness_for_capacity(12.0, free_gpu_count=4, free_cpu_count=4)
    assert entry.primary_emptiness_proof is None

    stale_ev = _port_event(
        bk,
        _iso.OperationKind.OBSERVE_SCOPE_STATE,
        _iso.ObserveScopeStateResponsePayload(
            scope_kind="primary_demand",
            verdict=_k.ProofVerdict.VERIFIED,
            scope_vector_digest=dig,
            has_demand=False,
        ),
        req_id=stale_req_id,
    )
    assert rx._is_stale_proof_ev(stale_ev) is True
    rx.close()


def test_r2_3_disabled_binding_cleanup_ack_sets_draining_only() -> None:
    bk = _bk("proj-disabled")
    st = _reactor_state([_binding(bk, enabled=False)])
    dp = _make_dispatch(st)

    ob_id = _k.OperationId("ob-1")
    tid = _k.TaskId("0123456789ab")
    aid = _k.AttemptId(tid, 1)
    intent = _iso.LocalCleanupIntent(
        obligation_id=ob_id,
        task_id=tid,
        cleanup_revision=_k.Revision(1),
        required_local_machine=_k.MachineName("m0"),
        expected_attempt_ids=(aid,),
        shared_proof_kind="task_tombstone",
        shared_proof_ref="ref-1",
        shared_proof_digest=_k.Digest("f" * 64),
    )
    ck = _st.LocalCleanupKey(bk, ob_id, tid, _k.Revision(1))
    dom_ack = _ep.LocalCleanupAckEvidence(
        obligation_id=ob_id,
        task_id=tid,
        cleanup_revision=_k.Revision(1),
        machine_name=_k.MachineName("m0"),
        proof_kind="verified_no_local_residue",
        receipt_id="rcpt-1",
        receipt_digest=_k.Digest("b" * 64),
        cleaned_acquisition_ids=(),
        verified_attempt_ids=(aid,),
        completed_at=_NOW_UTC,
    )
    st.pending_local_cleanups[ck] = _st.PendingLocalCleanup(ck, intent, stage="receipt_committed")
    dp._dom_acks[ck] = dom_ack

    acks = dp._step_cleanups(10.0, [])
    assert len(acks) == 1
    _, req, _ = acks[0]
    assert req.binding_enabled is False
    assert isinstance(req.payload, _iso.AdvanceObligationStepRequestPayload)
    assert req.payload.obligation_kind == "task_cleanup"
    assert req.payload.draining_only is True
    assert len(req.payload.completed_local_cleanup_acks) == 1


def test_r2_4_observe_invalidates_outbox_tail_on_revision_change_none_or_unverified() -> None:
    bk = _bk("proj-a")
    st = _reactor_state([_binding(bk)])
    dp = _make_dispatch(st)
    rx = _rx.AgentReactor(st, dp._port, dp._lane, dp, clock_mono=lambda: 10.0)
    entry = st.bindings[bk]
    dig = _k.Digest("c" * 64)

    adv_pl = _iso.AdvanceObligationStepResponsePayload(
        obligation_id=None,
        progress_scope=_k.ProgressScope.OUTBOX_DRAINED,
        wait_scope=_k.WaitScope.NONE,
        next_cursor=None,
        more=False,
        idle_blocking=False,
        outbox_revision=7,
    )
    dp._on_obligation(
        _port_event(bk, _iso.OperationKind.ADVANCE_OBLIGATION_STEP, adv_pl),
        _meta(bk, _iso.OperationKind.ADVANCE_OBLIGATION_STEP, None),
        10.0,
    )
    assert entry.outbox_tail_confirmed is True
    assert entry.outbox_revision == 7

    # Matching revision preserves confirmation.
    obs_same = _iso.ObserveScopeStateResponsePayload(
        scope_kind="scope_fence", verdict=_k.ProofVerdict.VERIFIED, scope_vector_digest=dig, outbox_revision=7
    )
    rx._observe_ws(_port_event(bk, _iso.OperationKind.OBSERVE_SCOPE_STATE, obs_same), 11.0)
    assert entry.outbox_tail_confirmed is True

    # Changed revision invalidates confirmation and marks OBLIGATIONS active.
    obs_changed = _iso.ObserveScopeStateResponsePayload(
        scope_kind="scope_fence", verdict=_k.ProofVerdict.VERIFIED, scope_vector_digest=dig, outbox_revision=8
    )
    rx._observe_ws(_port_event(bk, _iso.OperationKind.OBSERVE_SCOPE_STATE, obs_changed), 12.0)
    assert entry.outbox_tail_confirmed is False
    assert entry.outbox_revision is None
    assert entry.lane_states[_st.QuiescenceLane.OBLIGATIONS].state == "active"

    # Re-confirm at rev 8, then verify UNVERIFIED observation (early return path) also invalidates.
    entry.outbox_tail_confirmed = True
    entry.outbox_revision = 8
    obs_unverified = _iso.ObserveScopeStateResponsePayload(
        scope_kind="scope_fence", verdict=_k.ProofVerdict.UNVERIFIED, scope_vector_digest=None, outbox_revision=None
    )
    rx._observe_ws(_port_event(bk, _iso.OperationKind.OBSERVE_SCOPE_STATE, obs_unverified), 13.0)
    assert entry.outbox_tail_confirmed is False
    assert entry.outbox_revision is None
    rx.close()


def test_r2_6_outbox_continuation_cached_and_cleared() -> None:
    bk = _bk("proj-a")
    st = _reactor_state([_binding(bk)])
    dp = _make_dispatch(st)

    cont_json = json.dumps({"page": 2, "cursor": "abc"}, sort_keys=True)
    pl1 = _iso.AdvanceObligationStepResponsePayload(
        obligation_id=None,
        progress_scope=_k.ProgressScope.NONE,
        wait_scope=_k.WaitScope.BUDGET_EXHAUSTED,
        next_cursor=None,
        more=True,
        idle_blocking=False,
        outbox_continuation=cont_json,
    )
    dp._on_obligation(
        _port_event(bk, _iso.OperationKind.ADVANCE_OBLIGATION_STEP, pl1),
        _meta(bk, _iso.OperationKind.ADVANCE_OBLIGATION_STEP, None),
        10.0,
    )
    assert dp.get_outbox_continuation(bk) == cont_json

    pl2 = _iso.AdvanceObligationStepResponsePayload(
        obligation_id=None,
        progress_scope=_k.ProgressScope.NONE,
        wait_scope=_k.WaitScope.NONE,
        next_cursor=None,
        more=False,
        idle_blocking=False,
        outbox_continuation=None,
    )
    dp._on_obligation(
        _port_event(bk, _iso.OperationKind.ADVANCE_OBLIGATION_STEP, pl2),
        _meta(bk, _iso.OperationKind.ADVANCE_OBLIGATION_STEP, None),
        11.0,
    )
    assert dp.get_outbox_continuation(bk) is None

    dp._on_obligation(
        _port_event(bk, _iso.OperationKind.ADVANCE_OBLIGATION_STEP, pl1),
        _meta(bk, _iso.OperationKind.ADVANCE_OBLIGATION_STEP, None),
        12.0,
    )
    assert dp.get_outbox_continuation(bk) == cont_json
    st.bindings.pop(bk)
    dp._sync_roster()
    assert dp.get_outbox_continuation(bk) is None


def _make_idle_ctrl(tmp_path: Path, slot: _m.PreemptibleLeaseSlot) -> _ic.IdleController:
    paths = _m.MachinePaths(tmp_path / "machine", allow_volatile_for_test=True)
    ledger = MagicMock(spec=_m.CapacityLedger)
    ledger.observe_preemptible_lease_readonly.return_value = _m.PreemptibleLeaseObservation(
        present=True,
        valid=True,
        slot=slot,
        reason=None,
        matches_bound_generation=True,
    )
    lane = MagicMock(spec=_ll.LocalCommitLane)
    ctrl = _ic.IdleController(
        paths,
        ledger,
        lane,
        runtime_id=_RID,
        instance_id=_INST,
        executor_epoch=_k.Epoch(1),
        registry_revision=_k.Revision(1),
        host_id=_k.HostId("host-1"),
        boot_id=_BOOT,
        pid_ns=1,
        pid=123,
        start_ticks=10,
        startup_sequence=1,
        handoff_check=lambda: _m.HandoffFenceSnapshot(pending_count=0, membership_rev=_k.Revision(1)),
        clock_mono=lambda: 10.0,
        clock_wall=lambda: 1000.0,
    )
    ctrl._cold_done = True
    return ctrl


def test_r2_8_idle_controller_retiring_release_rollover_and_late_commit(tmp_path: Path) -> None:
    idle_id = _m.IdleInstanceId("idle-0123456789abcdef")
    retry_ok = _m.PreemptibleRetryReceipt(
        idle_instance_id=idle_id,
        outcome="succeeded",
        exit_code=0,
        exited_at=_NOW_UTC,
        failure_count=0,
        next_retry_at=None,
        boot_id=_BOOT,
        terminal_receipt_digest=_k.Digest("d" * 64),
    )
    cleared_ok = _m.PreemptibleLeaseSlot(
        schema_version=2,
        runtime_id=_RID,
        runtime_generation=1,
        record_rev=_k.Revision(4),
        demand_revision=_k.Revision(1),
        lease=None,
        retry_receipt=retry_ok,
    )
    stopping_lease = _m.PreemptibleLease(
        lease_kind="idle_job",
        idle_instance_id=idle_id,
        owner_instance_id=_INST,
        owner_identity=_m.LeaseOwnerIdentity(host_id="host-1", boot_id=_BOOT, pid_ns=1, pid=123, start_ticks=10),
        phase="STOPPING",
        created_at=_NOW_UTC,
        updated_at=_NOW_UTC,
        resolved_gpu_ids=(0,),
        idle_config_revision=_k.Revision(1),
        agent_config_revision=_k.Revision(1),
        gpu_policy_revision=_k.Revision(1),
        gpu_policy_fingerprint=_k.Digest("3" * 64),
        demand_revision_at_prepare=_k.Revision(0),
        handoff_membership_rev=0,
        config_digest=_k.Digest("4" * 64),
        stop_timeout_seconds=10.0,
        stop=_m.PreemptibleStopRecord(
            reason="training_demand",
            requester="idle_controller",
            requested_at=_NOW_UTC,
            origin_phase="PREPARING",
            grace_deadline_mono=20.0,
            grace_deadline_boot_id=_BOOT,
        ),
    )
    ctrl = _make_idle_ctrl(tmp_path, cleared_ok)
    ctrl._run = _ic._Run(
        idle_id=idle_id,
        rev=_k.Revision(3),
        lease=stopping_lease,
        stopping=True,
        stop_saved=True,
        stop_reason=_k.ReasonRef("agent", "training_demand"),
        rel_meta=(None, None, "released"),
    )
    ctrl._pend = (_k.OperationId("rel-1"), _st.IdleCommitKey(idle_id))
    state = ctrl.tick(
        training_signal="busy",
        config=None,
        gpu_probe=None,
        registry_revision=_k.Revision(2),
        now_mono=11.0,
        now_wall=1001.0,
    )
    assert ctrl._run is None
    assert ctrl._retiring_rel is None
    assert state.phase != "stopping"

    # Second scenario: lease is still STOPPING during rollover, then late RELEASE commits with failed exit receipt.
    still_stopping_slot = _m.PreemptibleLeaseSlot(
        schema_version=2,
        runtime_id=_RID,
        runtime_generation=1,
        record_rev=_k.Revision(3),
        demand_revision=_k.Revision(1),
        lease=stopping_lease,
        retry_receipt=None,
    )
    ctrl2 = _make_idle_ctrl(tmp_path / "late", still_stopping_slot)
    rel_op = _k.OperationId("rel-late")
    commit_key = _st.IdleCommitKey(idle_id)
    ctrl2._run = _ic._Run(
        idle_id=idle_id,
        rev=_k.Revision(3),
        lease=still_stopping_slot.lease,
        stopping=True,
        stop_saved=True,
        stop_reason=_k.ReasonRef("agent", "training_demand"),
        rel_meta=(50.0, "2026-12-24T18:01:00Z", "exit_code_1"),
    )
    ctrl2._pend = (rel_op, commit_key)
    ctrl2.tick(
        training_signal="busy",
        config=None,
        gpu_probe=None,
        registry_revision=_k.Revision(2),
        now_mono=11.0,
        now_wall=1001.0,
    )
    assert ctrl2._retiring_rel is not None
    retry_failed = _m.PreemptibleRetryReceipt(
        idle_instance_id=idle_id,
        outcome="failed",
        exit_code=1,
        exited_at=_NOW_UTC,
        failure_count=2,
        next_retry_at="2026-12-24T18:01:00Z",
        boot_id=_BOOT,
        terminal_receipt_digest=_k.Digest("e" * 64),
    )
    cleared_failed = _m.PreemptibleLeaseSlot(
        schema_version=2,
        runtime_id=_RID,
        runtime_generation=1,
        record_rev=_k.Revision(4),
        demand_revision=_k.Revision(1),
        lease=None,
        retry_receipt=retry_failed,
    )
    comp = _ll.LocalCommitCompletion(
        commit_key=commit_key,
        expected_rev=_k.ExpectedRevision(_k.Revision(3)),
        op_id=rel_op,
        owner_instance_id=_INST,
        executor_epoch=_k.Epoch(1),
        registry_revision=_k.Revision(1),
        binding_key=None,
        kind=_st.LocalCommitKind.RELEASE_PREEMPTIBLE_LEASE,
        outcome="committed",
        new_rev=_k.Revision(4),
        payload=_m.PreemptibleTransitionCommitted(operation="release", slot=cleared_failed),
        reason=None,
        tx_id=None,
        request_id=None,
    )
    assert ctrl2.ingest_completion(comp) is True
    assert ctrl2._run is None
    assert ctrl2._retiring_rel is None
    assert ctrl2._fails == 2
    assert ctrl2._retry_mono == 50.0
    assert ctrl2._last_exit == "exit_code_1"


def test_c2_10_sync_adapter_forwards_process_identity_real_dto() -> None:
    bk = _bk("proj-a")
    captured: list[_iso.PortRequest[Any]] = []
    port = MagicMock()
    port.submit.side_effect = captured.append
    sink = _sa.AgentExecutionSyncSink(
        port,
        binding_resolver=lambda _pid: _sa.BindingContext(bk, "/tmp/r2c4/proj-a", _k.Revision(1), True),
    )
    tid = _k.TaskId("0123456789ab")
    aid = _k.AttemptId(tid, 1)
    pi = _k.ProcessIdentity(
        host_id=_k.HostId("host-1"),
        boot_id=_BOOT,
        pid_ns=1,
        wrapper_pid=222,
        wrapper_start_ticks=333,
        process_group_id=222,
        process_group_start_ticks=333,
    )
    req = _ep.CommitTerminationSignalRequest(
        project_id=bk.project_id,
        task_id=tid,
        attempt_id=aid,
        acquisition_id=_k.AcquisitionId("acq-1"),
        fencing_token=_k.FencingToken(1),
        signal_kind="sigterm",
        decision_id=_k.OperationId("dec-1"),
        requested_at=_NOW_UTC,
        process_identity=pi,
    )
    sink.submit_commit_termination_signal(req)
    assert len(captured) == 1
    assert isinstance(captured[0].payload, _iso.CommitTerminationSignalRequestPayload)
    assert captured[0].payload.process_identity == pi


def test_r2_11_candidate_dedup_scoped_by_project_id() -> None:
    bk_a, bk_b = _bk("proj-a"), _bk("proj-b")
    st = _reactor_state([_binding(bk_a), _binding(bk_b)])
    dp = _make_dispatch(st)
    dp._lnch = MagicMock()

    shared_tid = _k.TaskId("abcdef012345")
    rr_a = _m.ProvisionalReserveRequest(
        project_id=bk_a.project_id,
        shared_root=Path("/tmp/r2c4/proj-a"),
        machine_name=_k.MachineName("m0"),
        binding_generation=bk_a.binding_gen,
        task_id=shared_tid,
        group_name=None,
        lane="gpu",
        gpu_ids=(0,),
        cpu_slots=None,
        admission_role="primary",
        admitted_as_borrow=False,
        gpu_limit_gpus=None,
        group_worker_set_epoch=None,
        worker_state_epoch=None,
        expected_registry_revision=_k.Revision(1),
    )
    dp.queue_claim_proposal(
        _dp.ClaimProposal(
            binding_key=bk_a,
            reserve_request=rr_a,
            expected_task_rev=_k.ExpectedRevision(_k.Revision(1)),
            claim_digest=_k.Digest("e" * 64),
        )
    )

    spec_b = json.dumps({"lane": "gpu", "admission_role": "primary", "task_rev": 1, "requested_gpus": 1})
    obs_pl = _iso.ObserveCandidatesResponsePayload(
        round_id=_k.OperationId("rnd-1"),
        verdict=_k.ProofVerdict.VERIFIED,
        candidate_task_ids=(shared_tid,),
        candidate_entries={shared_tid.value: spec_b},
    )
    dp._on_observe_candidates(
        _port_event(bk_b, _iso.OperationKind.OBSERVE_CANDIDATES, obs_pl),
        _meta(bk_b, _iso.OperationKind.OBSERVE_CANDIDATES, None),
        10.0,
    )
    assert len(dp._claims) == 2
    assert {c.binding_key for c in dp._claims} == {bk_a, bk_b}


def test_r2_12_binding_removal_resolves_overdue_snapshot_fault() -> None:
    bk = _bk("proj-gone")
    st = _reactor_state([_binding(bk)])
    fs = _tm.FaultStore()
    dp = _make_dispatch(st, fault_store=fs)
    dp._sync_roster()

    rec = fs.record(
        code=_tm.AgentReasonCode.PROJECT_SNAPSHOT_OVERDUE,
        subject_key=f"{bk.project_id.value}:{bk.binding_gen.value}",
        source_revision=3,
        observed_at=_NOW_UTC,
        details={"request_id": "r1"},
    )
    assert rec is not None
    tr = dp._snaps[bk]
    tr.seq = 3
    tr.act_seq = 3
    tr.overdue = True
    tr.ep_id = rec.episode_id
    tr.ep_rev = rec.observation_rev
    assert len(fs.active) == 1

    st.bindings.pop(bk)
    dp._sync_roster()
    assert len(fs.active) == 0


def test_r2_13_malformed_and_oversized_progress_do_not_poison_local_seq_and_overflow_latches(tmp_path: Path) -> None:
    mb = tmp_path / "progress.json"
    tid = _k.TaskId("0123456789ab")
    ref = _pm.LiveAttemptRef(
        project_id=_k.ProjectId("proj-a"),
        task_id=tid,
        attempt_id=_k.AttemptId(tid, 1),
        fencing_token=_k.FencingToken(1),
        mailbox_path=mb,
    )
    reader = _pm.ProgressMailboxReader(startup_sequence=1, clock=lambda: _NOW_UTC)

    # Malformed object with huge valid-range local_seq must not advance _last_local_seq.
    mb.write_text(json.dumps({"local_seq": 999_999_999}), encoding="utf-8")
    assert reader.poll_batch([ref]) == ()
    assert reader.last_errors[ref.attempt_key] == "invalid_progress_v3"
    assert ref.attempt_key not in reader._last_local_seq

    # Valid-schema v3 payload padded past PROGRESS_MAILBOX_READ_MAX_BYTES (16 KiB) must be rejected without poisoning.
    oversized_valid = json.dumps(_valid_v3(500)) + (" " * (_pm.PROGRESS_MAILBOX_READ_MAX_BYTES + 64))
    assert len(oversized_valid.encode("utf-8")) > _pm.PROGRESS_MAILBOX_READ_MAX_BYTES
    mb.write_text(oversized_valid, encoding="utf-8")
    assert reader.poll_batch([ref]) == ()
    assert reader.last_errors[ref.attempt_key] == "RecordSizeError"
    assert ref.attempt_key not in reader._last_local_seq

    # Valid v3 payload under 8 KiB succeeds with local_seq=1.
    mb.write_text(json.dumps(_valid_v3(1)), encoding="utf-8")
    samples = reader.poll_batch([ref])
    assert len(samples) == 1
    assert samples[0].local_seq == 1
    assert samples[0].progress_seq == _pm.PROGRESS_SEQ_STRIDE + 1

    # Overflow local_seq (>= PROGRESS_SEQ_STRIDE) still latches overflow BEFORE validate_payload_v3.
    mb.write_text(json.dumps({"local_seq": _pm.PROGRESS_SEQ_STRIDE}), encoding="utf-8")
    assert reader.poll_batch([ref]) == ()
    assert reader.is_halted_overflow(ref.attempt_key) is True


def test_dispatch_port_submit_fault_details_and_resolution_lifecycle() -> None:
    bk = _bk("proj-a")
    bk_other_gen = _bk("proj-a", gen=_k.Incarnation("0195f1e2d3c4b5a69788796a5b4c3d02"))
    st = _reactor_state([_binding(bk)])
    fs = _tm.FaultStore()
    now_mono = [10.0]
    port = MagicMock()
    port.in_flight_bindings.return_value = frozenset()
    port.health_snapshot.return_value = SimpleNamespace(
        free_slot_count=4,
        envelope="healthy",
        hang_limit_exceeded=False,
    )
    lane = MagicMock(spec=_ll.LocalCommitLane)
    lane.ledger = _make_fake_ledger()
    lane.evaluate_degraded_state.return_value = _st.DegradedAdmissionState()
    dp = _dp.DispatchCoordinator(
        st,
        port,
        lane,
        ledger=lane.ledger,
        fault_store=fs,
        machine_name=_k.MachineName("m0"),
        runtime_root=Path("/tmp/r2c4-rt"),
        available_gpus=(0, 1),
        runner_argv_builder=lambda *a, **kw: ("true",),
        clock_mono=lambda: now_mono[0],
        clock_utc_fn=lambda: _NOW_UTC,
    )
    dp._sync_roster()

    # 1. Inject ContractViolationError with lone surrogate caused by TimeoutError during ObserveScopeState submit.
    timeout_err = _iso.ContractViolationError(
        "Slot assignment persistence failed\udcff\x00before deadline",
        reason=_iso.IsolationReasonCode.EXECUTOR_EPOCH_FENCED.to_ref(),
        operation_kind=_iso.OperationKind.OBSERVE_SCOPE_STATE,
    )
    timeout_err.__cause__ = TimeoutError("assign timeout")
    port.submit.side_effect = timeout_err
    obs_req = dp.build_port_request(
        bk, _iso.OperationKind.OBSERVE_SCOPE_STATE, _iso.ObserveScopeStateRequestPayload("scope_fence")
    )
    dp.queue_port_request(obs_req)
    errs: list[str] = []
    dp._dispatch(now_mono[0], [], False, False, None, errs)

    assert len(fs.active) == 1
    fault = fs.active[0]
    assert fault.code == "dispatch_port_submit_ObserveScopeState_error"
    assert fault.subject_key == f"{bk.project_id.value}:{bk.binding_gen.value}"
    assert fault.details["error_type"] == "ContractViolationError"
    assert fault.details["reason_code"] == "isolation:executor_epoch_fenced"
    assert fault.details["cause_type"] == "TimeoutError"
    assert "Slot assignment persistence" in fault.details["detail"]
    assert "\x00" not in fault.details["detail"]
    assert fault.details["binding_generation"] == bk.binding_gen.value
    assert fault.details["operation_kind"] == "ObserveScopeState"
    assert isinstance(fault.details["budget_before_submit_ms"], int)
    assert isinstance(fault.details["budget_after_submit_ms"], int)
    # FaultStore.to_payload() must succeed with strict UTF-8 JSON even with lone surrogate in original message.
    serialized = fs.to_payload(runtime_id=_RID, instance_id=_INST, sample_seq=1, persisted_at=_NOW_UTC)
    assert len(serialized["active"]) == 1
    assert dp._arb._is_backed_off(bk, _iso.OperationKind.OBSERVE_SCOPE_STATE, now_mono[0]) is True

    # 2. Worker failure event (CURRENT + PROVEN_NO_EFFECT + payload=None) MUST NOT resolve fault or clear backoff.
    worker_crash_ev = _port_event(
        bk,
        _iso.OperationKind.OBSERVE_SCOPE_STATE,
        None,
        effect=_k.EffectStatus.PROVEN_NO_EFFECT,
    )
    dp._inflight[worker_crash_ev.request_id] = _meta(bk, _iso.OperationKind.OBSERVE_SCOPE_STATE, None)
    dp.ingest_port_event(worker_crash_ev, now_mono=now_mono[0] + 1.0)
    assert len(fs.active) == 1
    assert dp._arb._is_backed_off(bk, _iso.OperationKind.OBSERVE_SCOPE_STATE, now_mono[0] + 1.0) is True

    # Same for external-owner worker failure with payload=None.
    ext_crash_ev = _port_event(
        bk,
        _iso.OperationKind.OBSERVE_SCOPE_STATE,
        None,
        effect=_k.EffectStatus.PROVEN_NO_EFFECT,
    )
    ext_meta = _dp._PortMeta(
        dp.build_port_request(
            bk, _iso.OperationKind.OBSERVE_SCOPE_STATE, _iso.ObserveScopeStateRequestPayload("attempt")
        ),
        external_owner=True,
    )
    dp._inflight[ext_crash_ev.request_id] = ext_meta
    dp._external_req_ids.add(ext_crash_ev.request_id)
    dp.ingest_port_event(ext_crash_ev, now_mono=now_mono[0] + 2.0)
    assert len(fs.active) == 1

    # 3. A success on a different binding generation does NOT resolve bk's fault.
    other_ev = _port_event(
        bk_other_gen,
        _iso.OperationKind.OBSERVE_SCOPE_STATE,
        _iso.ObserveScopeStateResponsePayload(scope_kind="scope_fence", verdict=_k.ProofVerdict.VERIFIED),
        effect=_k.EffectStatus.PROVEN_NO_EFFECT,
    )
    dp._inflight[other_ev.request_id] = _meta(bk_other_gen, _iso.OperationKind.OBSERVE_SCOPE_STATE, None)
    dp.ingest_port_event(other_ev, now_mono=now_mono[0] + 5.0)
    assert len(fs.active) == 1

    # 4. Subsequent valid read-only ObserveScopeState (PROVEN_NO_EFFECT + VERIFIED) resolves fault AND clears backoff.
    ok_obs_ev = _port_event(
        bk,
        _iso.OperationKind.OBSERVE_SCOPE_STATE,
        _iso.ObserveScopeStateResponsePayload(scope_kind="scope_fence", verdict=_k.ProofVerdict.VERIFIED),
        effect=_k.EffectStatus.PROVEN_NO_EFFECT,
    )
    dp._inflight[ok_obs_ev.request_id] = _meta(bk, _iso.OperationKind.OBSERVE_SCOPE_STATE, None)
    dp.ingest_port_event(ok_obs_ev, now_mono=now_mono[0] + 6.0)
    assert len(fs.active) == 0
    assert len(fs.history_ring) == 1
    assert fs.history_ring[-1].resolution_reason == "later_success_observed"
    assert dp._arb._is_backed_off(bk, _iso.OperationKind.OBSERVE_SCOPE_STATE, now_mono[0]) is False

    # 5. Broken __str__() on submit exception must never abort fault recording, backoff, or queue drop.
    class _BrokenStrError(RuntimeError):
        def __str__(self) -> str:
            raise ValueError("broken str")

    port.submit.side_effect = _BrokenStrError()
    now_mono[0] += 10.0
    dp.queue_port_request(
        dp.build_port_request(
            bk, _iso.OperationKind.OBSERVE_SCOPE_STATE, _iso.ObserveScopeStateRequestPayload("scope_fence")
        )
    )
    dp._dispatch(now_mono[0], [], False, False, None, [])
    assert len(fs.active) == 1
    assert fs.active[0].details["error_type"] == "_BrokenStrError"
    assert len(dp._port_q) == 0
    assert dp._arb._is_backed_off(bk, _iso.OperationKind.OBSERVE_SCOPE_STATE, now_mono[0]) is True

    # 6. Cross-generation rebind: stale-gen fault and queued request must NOT clobber new-gen fault.
    st.bindings[bk_other_gen] = _st.BindingRuntimeState(
        binding=_binding(bk_other_gen), validated_registry_rev=_k.Revision(2)
    )
    dp._sync_roster()
    port.submit.side_effect = _iso.ContractViolationError(
        "Worker pool saturated",
        reason=_iso.IsolationReasonCode.POOL_SATURATED.to_ref(),
        operation_kind=_iso.OperationKind.OBSERVE_SCOPE_STATE,
    )
    now_mono[0] += 10.0
    dp.queue_port_request(
        dp.build_port_request(
            bk_other_gen, _iso.OperationKind.OBSERVE_SCOPE_STATE, _iso.ObserveScopeStateRequestPayload("scope_fence")
        )
    )
    dp._dispatch(now_mono[0], [], False, False, None, [])
    assert {f.subject_key for f in fs.active} == {
        f"{bk.project_id.value}:{bk.binding_gen.value}",
        f"{bk_other_gen.project_id.value}:{bk_other_gen.binding_gen.value}",
    }
    # Rebind removes old generation and prunes its stale queued request without resolving new generation's fault.
    dp.queue_port_request(
        dp.build_port_request(
            bk, _iso.OperationKind.OBSERVE_SCOPE_STATE, _iso.ObserveScopeStateRequestPayload("scope_fence")
        )
    )
    st.bindings.pop(bk)
    dp._sync_roster()
    assert [f.subject_key for f in fs.active] == [f"{bk_other_gen.project_id.value}:{bk_other_gen.binding_gen.value}"]
    assert all(req.binding_key != bk for _, req in dp._port_q)

    # Clean up remaining fault via binding removal.
    st.bindings.pop(bk_other_gen)
    dp._sync_roster()
    assert len(fs.active) == 0
    assert fs.history_ring[-1].resolution_reason == "binding_removed"


def test_dispatch_port_submit_multi_op_and_reconcile_fault_resolution() -> None:
    bk = _bk("proj-a")
    st = _reactor_state([_binding(bk)])
    fs = _tm.FaultStore()
    now_mono = [10.0]
    port = MagicMock()
    port.in_flight_bindings.return_value = frozenset()
    port.health_snapshot.return_value = SimpleNamespace(
        free_slot_count=4, envelope="healthy", hang_limit_exceeded=False
    )
    lane = MagicMock(spec=_ll.LocalCommitLane)
    lane.ledger = _make_fake_ledger()
    lane.evaluate_degraded_state.return_value = _st.DegradedAdmissionState()
    dp = _dp.DispatchCoordinator(
        st,
        port,
        lane,
        ledger=lane.ledger,
        fault_store=fs,
        machine_name=_k.MachineName("m0"),
        runtime_root=Path("/tmp/r2c4-rt"),
        available_gpus=(0, 1),
        runner_argv_builder=lambda *a, **kw: ("true",),
        clock_mono=lambda: now_mono[0],
        clock_utc_fn=lambda: _NOW_UTC,
    )
    dp._sync_roster()

    for op, pl, exc in (
        (
            _iso.OperationKind.VALIDATE_AND_RENEW_REGISTRATION,
            _iso.ValidateAndRenewRegistrationRequestPayload("renew", _k.MachineName("m0"), bk.binding_gen),
            _iso.ContractViolationError(
                "Worker pool saturated (4/4 slots occupied)",
                reason=_iso.IsolationReasonCode.POOL_SATURATED.to_ref(),
                operation_kind=_iso.OperationKind.VALIDATE_AND_RENEW_REGISTRATION,
            ),
        ),
        (
            _iso.OperationKind.ADVANCE_OBLIGATION_STEP,
            _iso.AdvanceObligationStepRequestPayload(None, None, None, None),
            _iso.ContractViolationError(
                "request payload rejected",
                reason=_iso.IsolationReasonCode.CODEC_REQUEST_REJECTED.to_ref(),
                operation_kind=_iso.OperationKind.ADVANCE_OBLIGATION_STEP,
            ),
        ),
        (
            _iso.OperationKind.RECONCILE_TX,
            _iso.ReconcileTxRequestPayload(
                mode="execution_reconcile",
                subject_kind=_k.TxSubjectKind.COMMIT_CLAIM,
                task_id=_k.TaskId("0123456789ab"),
                original_tx_id=_TX_1,
                input_digest=_k.Digest("a" * 64),
            ),
            _iso.ContractViolationError(
                "Worker pool saturated",
                reason=_iso.IsolationReasonCode.POOL_SATURATED.to_ref(),
                operation_kind=_iso.OperationKind.RECONCILE_TX,
            ),
        ),
    ):
        port.submit.side_effect = exc
        now_mono[0] += 10.0
        dp.queue_port_request(dp.build_port_request(bk, op, pl))
        dp._dispatch(now_mono[0], [], False, False, None, [])

    assert {f.code for f in fs.active} == {
        "dispatch_port_submit_ValidateAndRenewRegistration_error",
        "dispatch_port_submit_AdvanceObligationStep_error",
        "dispatch_port_submit_ReconcileTx_error",
    }

    # ReconcileTx failure with payload=None must NOT resolve fault.
    bad_rec_ev = _port_event(bk, _iso.OperationKind.RECONCILE_TX, None, effect=_k.EffectStatus.PROVEN_NO_EFFECT)
    dp._inflight[bad_rec_ev.request_id] = _meta(bk, _iso.OperationKind.RECONCILE_TX, None)
    dp.ingest_port_event(bad_rec_ev, now_mono=now_mono[0] + 1.0)
    assert len(fs.active) == 3

    # Valid renewal resolves only renewal fault.
    ren_ev = _port_event(
        bk,
        _iso.OperationKind.VALIDATE_AND_RENEW_REGISTRATION,
        _iso.ValidateAndRenewRegistrationResponsePayload(
            action="renew",
            machine_name=_k.MachineName("m0"),
            registration_gen=bk.binding_gen,
            registration_revision=_k.Revision(2),
            eligible=True,
        ),
        effect=_k.EffectStatus.COMMITTED,
    )
    dp._inflight[ren_ev.request_id] = _meta(bk, _iso.OperationKind.VALIDATE_AND_RENEW_REGISTRATION, None)
    dp.ingest_port_event(ren_ev, now_mono=now_mono[0] + 2.0)

    # Valid ADV (PROVEN_NO_EFFECT) resolves ADV fault.
    adv_ev = _port_event(
        bk,
        _iso.OperationKind.ADVANCE_OBLIGATION_STEP,
        _iso.AdvanceObligationStepResponsePayload(
            obligation_id=None,
            progress_scope=_k.ProgressScope.OUTBOX_DRAINED,
            wait_scope=_k.WaitScope.NONE,
            next_cursor=None,
            more=False,
            idle_blocking=False,
            outbox_revision=1,
        ),
        effect=_k.EffectStatus.PROVEN_NO_EFFECT,
    )
    dp._inflight[adv_ev.request_id] = _meta(bk, _iso.OperationKind.ADVANCE_OBLIGATION_STEP, None)
    dp.ingest_port_event(adv_ev, now_mono=now_mono[0] + 3.0)

    # Valid ReconcileTx (PROVEN_NO_EFFECT + typed payload) resolves ReconcileTx fault.
    rec_ev = _port_event(
        bk,
        _iso.OperationKind.RECONCILE_TX,
        _iso.ReconcileTxResponsePayload(
            subject_kind=_k.TxSubjectKind.COMMIT_CLAIM,
            decision=_k.TxDecisionStatus.SEALED_REJECTED,
            task_id=_k.TaskId("0123456789ab"),
            attempt_id=None,
            acquisition_id=None,
            tx_id=_TX_1,
            input_digest=_k.Digest("a" * 64),
            current_disposition="sealed_rejected",
        ),
        effect=_k.EffectStatus.PROVEN_NO_EFFECT,
    )
    dp._inflight[rec_ev.request_id] = _meta(bk, _iso.OperationKind.RECONCILE_TX, None)
    dp.ingest_port_event(rec_ev, now_mono=now_mono[0] + 4.0)
    assert len(fs.active) == 0
