"""Regression tests for Auditor 1 Wave-1 prelaunch, clock, settlement, retry, handoff, and cleanup fixes."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import isolation as _iso
from qqtools.plugins.qexp import kernel as _k
from qqtools.plugins.qexp import machine as _m
from qqtools.plugins.qexp import project as _p
from qqtools.plugins.qexp import storage as _s
from qqtools.plugins.qexp.agent import dispatch as _dispatch
from qqtools.plugins.qexp.agent import state as _st
from qqtools.plugins.qexp.entry import worker as _worker
from qqtools.plugins.qexp.execution import cleanup as _cleanup
from qqtools.plugins.qexp.execution import evidence as _ev
from qqtools.plugins.qexp.execution import ports as _ports
from qqtools.plugins.qexp.execution import reconciliation as _rec
from qqtools.plugins.qexp.execution import supervisor as _sup
from qqtools.plugins.qexp.execution.process_probe import ProbeVerdict, ProcessProbeResult

_NOW = "2026-12-24T01:00:00Z"
_LATER = "2026-12-24T01:01:00Z"
_CAPS = _k.PRINCIPAL_CAPABILITY_CEILINGS[_k.PrincipalKind.LIVE_AGENT]
_CLI_CAPS = _k.PRINCIPAL_CAPABILITY_CEILINGS[_k.PrincipalKind.CLI]


def _budget() -> _k.WorkBudget:
    return _k.WorkBudget(_k.WorkBudgetPolicy(), clock_ns=time.monotonic_ns)


def _setup_machine(root: Path, *, gpu_ids: tuple[int, ...] = (0,)) -> tuple[_m.MachinePaths, _m.CapacityLedger]:
    paths = _m.MachinePaths(root, allow_volatile_for_test=True)
    paths.root.mkdir(parents=True, exist_ok=True)
    for d in (
        paths.responsibilities_dir,
        paths.evidence_dir,
        paths.locks_dir,
    ):
        d.mkdir(parents=True, exist_ok=True)
    ident = _m.MachineIdentity(paths).load_or_initialize()
    _m.AgentLifecycleStore(paths).initialize_fresh(
        runtime_id=ident.runtime_id,
        registry_revision=_k.Revision(0),
        now_iso=_NOW,
    )
    ledger = _m.CapacityLedger(paths, runtime_id=ident.runtime_id)
    ledger.initialize_preemptible_lease_slot(capabilities=_CAPS)
    paths.gpu_policy_file.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "mode": "fixed",
                "allow_gpu_ids": list(gpu_ids),
                "revision": 1,
                "updated_at": _NOW,
            }
        ),
        encoding="utf-8",
    )
    ledger.run_cold_start_census(blocking=True)
    return paths, ledger


def _setup_project(
    root: Path, *, handoff_timeout_s: float = 30.0
) -> tuple[_p.ProjectStore, _k.ProjectId, _k.VerifiedActor]:
    shared_root = root / "shared"
    shared_root.mkdir(parents=True, exist_ok=True)
    store = _p.ProjectStore(shared_root, storage=_s.DurableStore())
    layout = store.layout
    proj_id = _k.ProjectId("proj-audit-01")
    machine = _k.MachineName("host-a")
    runtime_id = _k.RuntimeId("b" * 64)
    gen = _k.Incarnation("gen-1")
    store.initialize_project(
        project_id=proj_id,
        actor=_k.VerifiedActor(
            principal=_k.PrincipalKind.CLI,
            machine_name=machine,
            runtime_id=runtime_id,
            registration_generation=gen,
            capabilities=_CLI_CAPS,
        ),
    )
    cfg_store = _p.ProjectConfigStore(layout, storage=store._storage, locks=store.locks)
    cfg_store.write_mount_qualification(
        _p.MountQualificationRecord(
            qualified=True,
            qualification_mode="two_endpoint",
            class_a_qualified=True,
            canonical_shared_root=str(layout.shared_root),
            qualified_at=_NOW,
            endpoints=("host-a", "host-b"),
            report_digest=_k.Digest("c" * 64),
            checks=tuple((name, True) for name in sorted(_p.REQUIRED_CLASS_A_CHECKS)),
        )
    )
    if handoff_timeout_s != 30.0:
        cfg_store.save_launch_handoff_policy(
            _p.LaunchHandoffPolicy(handoff_timeout_seconds=handoff_timeout_s),
        )
    actor = _k.VerifiedActor(
        principal=_k.PrincipalKind.LIVE_AGENT,
        machine_name=machine,
        runtime_id=runtime_id,
        registration_generation=gen,
        capabilities=_CAPS,
        executor_epoch=_k.Epoch(1),
    )
    store.register_machine(
        _p.RegisterMachineRequest(
            machine_name=machine,
            runtime_id=runtime_id,
            shared_root=shared_root,
            registration_generation=gen,
        ),
        actor=actor,
    )
    return store, proj_id, actor


def _submit_simple_task(store: _p.ProjectStore, actor: _k.VerifiedActor, *, name: str = "t1") -> _k.TaskId:
    tid = _k.TaskId("000000000001")
    init_tx = _k.TxId("tx-init-1")
    task_store = _p.TaskCellStore(store.layout, storage=store._storage, locks=store.locks)
    project_tx = store._services().project_tx

    def _build(current: _p.TaskAggregate | None) -> tuple[_p.TaskAggregate, Any, tuple[()]]:
        assert current is None
        spec = _p.TaskSpecRef(
            lane=_k.Lane.GPU,
            requested_gpus=1,
            requested_cpus=None,
            working_directory="/tmp",
            spec_digest=_k.Digest("1" * 64),
            inline_spec={"command": ["python", "train.py"]},
        )
        decision = _p.TxDecisionRecord(
            tx_id=init_tx,
            subject_kind=_k.TxSubjectKind.TASK_WORKLOAD_MUTATION,
            op_kind="task_create",
            outcome="committed",
            commit_nonce="a" * 32,
            input_digest=_k.Digest("2" * 64),
            rev=1,
            summary={"note": "created"},
        )
        agg = _p.TaskAggregate(
            task_id=tid,
            name=name,
            created_at=_NOW,
            updated_at=_NOW,
            phase="queued",
            phase_changed_at=_NOW,
            spec_ref=spec,
            placement=_k.TaskPlacement(mode=_k.PlacementMode.MACHINES, machines=(actor.machine_name,)),
            scheduling=_p.TaskSchedulingState(queue_rank=10),
            actor=_p.TaskActor.from_verified(actor),
        )
        return task_store.prepare_overflows(agg, tx_id=init_tx, add_decisions=(decision,)) + ((),)

    res = task_store.publish_task_via_tx(
        project_tx,
        tid,
        expected_rev=_k.ExpectedRevision(_k.Revision(0)),
        tx_id=init_tx,
        build_update=_build,
        actor=actor,
    )
    assert res.outcome == "won"
    return tid


def _make_worker_ctx(store: _p.ProjectStore, proj_id: _k.ProjectId, actor: _k.VerifiedActor) -> _worker._CallCtx:
    bk = _iso.BindingKey(actor.runtime_id, proj_id, actor.registration_generation)
    return _worker._CallCtx(
        binding_key=bk,
        machine_name=actor.machine_name,
        registration_generation=actor.registration_generation,
        binding_state="enabled",
        actor=actor,
        mutation_fence=None,  # type: ignore[arg-type]
        durable=store._storage,
        store=store,
    )


class _DummySyncSink:
    def poll_results(self, *, max_items: int = 64) -> tuple[_ports.ExecutionSyncResult, ...]:
        return ()

    def inflight_keys(self) -> frozenset[_ports.SyncOperationKey]:
        return frozenset()


class _LedgerRespSink:
    def __init__(self, ledger: _m.CapacityLedger) -> None:
        self._ledger = ledger

    def read_census(self, *, max_records: int = 4096, blocking: bool = False) -> Any:
        return self._ledger.read_census(max_records=max_records, blocking=blocking)

    def iter_responsibilities(self) -> Any:
        return iter(self._ledger.list_responsibilities(blocking=False))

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
    ) -> _ports.TransitionSubmitOutcome:
        out = self._ledger.apply_transition(
            acquisition_id, expected_rev, transition, capabilities=capabilities, blocking=False
        )
        return _ports.TransitionAppliedImmediate(op_id, acquisition_id, expected_rev, out)

    def poll_completed_transitions(self) -> tuple[_ports.CompletedTransitionEvent, ...]:
        return ()


# ---------------------------------------------------------------------------
# A1 #1: Orphaned RESERVED_UNSENT reconciliation
# ---------------------------------------------------------------------------


def test_a1_1_orphaned_reserved_unsent_released_and_live_send_gate_preserved(tmp_path: Path) -> None:
    paths, ledger = _setup_machine(tmp_path / "machine", gpu_ids=(0,))
    acq = _k.AcquisitionId("acq-orphan-1")
    proj = _k.ProjectId("proj-audit-01")
    tid = _k.TaskId("000000000001")
    res = ledger.reserve_provisional(
        _m.ProvisionalReserveRequest(
            project_id=proj,
            shared_root=tmp_path / "shared",
            machine_name=_k.MachineName("host-a"),
            binding_generation=_k.Incarnation("gen-1"),
            task_id=tid,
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
            acquisition_id=acq,
        ),
        capabilities=_CAPS,
        blocking=True,
    )
    assert isinstance(res, _m.ReservedProvisional)
    assert ledger.get_responsibility(acq) is not None

    sup = _sup.AttemptSupervisor(
        machine_root=paths.root,
        instance_id=_k.InstanceId("a" * 32),
        capabilities=_CAPS,
        responsibilities=_LedgerRespSink(ledger),
        sync_sink=_DummySyncSink(),
        release_offer_fn=lambda a, r, exp: ledger.release_unprepared_offer(
            a, r, capabilities=_CAPS, expected=exp, blocking=False
        ),
        now_utc_fn=lambda: _NOW,
    )
    census = sup.cold_start_census(_budget())
    assert census.census_complete

    # Live in-flight send-gate owner must NOT be released.
    sup.set_active_claim_checker(lambda a: a == acq)
    step1 = sup.step_sync_and_reconcile(_budget())
    assert step1.transitions_submitted == 0
    assert ledger.get_responsibility(acq) is not None

    # Orphaned (no live owner) must be released via release_unprepared_offer.
    sup.set_active_claim_checker(lambda _: False)
    step2 = sup.step_sync_and_reconcile(_budget())
    assert step2.transitions_submitted == 1
    assert ledger.get_responsibility(acq) is None
    assert sup.quiescence_summary().quiescent


# ---------------------------------------------------------------------------
# A1 #2: Recover committed claim from MAY_HAVE_SENT after restart
# ---------------------------------------------------------------------------


def test_a1_2_may_have_sent_recovers_fencing_token_from_reconcile_tx(tmp_path: Path) -> None:
    store, proj_id, actor = _setup_project(tmp_path)
    tid = _submit_simple_task(store, actor)
    ctx = _make_worker_ctx(store, proj_id, actor)
    acq = _k.AcquisitionId("acq-may-sent-1")
    tx_id = _k.TxId("tx-commit-claim-1")
    digest = _k.Digest(_s.canonical_json_digest({"acq": acq.value}))

    claim_out = store.commit_claim(
        _p.CommitClaimRequest(
            task_id=tid,
            tx_id=tx_id,
            machine_name=actor.machine_name,
            acquisition_id=acq,
            assigned_gpus=(0,),
            assigned_cpus=0,
            authority_mode=_k.AuthorityMode.HOLDER_BOUND,
            claim_digest=digest,
        ),
        actor=actor,
    )
    assert claim_out.status == "committed"
    assert claim_out.active_claim is not None

    env = _iso.RequestEnvelope(
        protocol_version=_iso.PROTOCOL_VERSION,
        runtime_id=actor.runtime_id,
        executor_epoch=_k.Epoch(1),
        request_id=_k.RequestId("req-rec-1"),
        tx_id=_k.TxId("tx-rec-1"),
        operation_kind=_iso.OperationKind.RECONCILE_TX,
        binding_key=ctx.binding_key,
        canonical_shared_root=str(store.layout.shared_root),
        registry_revision=_k.Revision(1),
        delegator_principal="live_agent",
        binding_enabled=True,
        source_revisions={"task": claim_out.task.rev},
        deadline_remaining_ms=5000,
        payload=_iso.ReconcileTxRequestPayload(
            mode="execution_reconcile",
            subject_kind=_k.TxSubjectKind.COMMIT_CLAIM,
            task_id=tid,
            original_tx_id=tx_id,
            input_digest=digest,
            acquisition_id=acq,
        ),
    )
    res = _worker._handle_reconcile_tx(ctx, env, _budget())
    assert res.payload is not None
    assert res.payload.decision is _k.TxDecisionStatus.COMMITTED
    assert res.payload.attempt_id == claim_out.active_claim.attempt_id
    assert res.payload.fencing_token == claim_out.active_claim.fencing_token

    # Verify supervisor + planner emit MarkClaimCommitted without winner_claimant.
    rec = _m.LocalResponsibilityRecord(
        schema_version=2,
        acquisition_id=acq,
        rev=2,
        state=_m.LocalResponsibilityState.MAY_HAVE_SENT,
        created_at=_NOW,
        updated_at=_NOW,
        identity=_m.ResponsibilityIdentity(
            runtime_id=actor.runtime_id,
            project_id=proj_id,
            shared_root="/tmp/shared",
            binding_generation=actor.registration_generation,
            machine_name=actor.machine_name,
            group_name=None,
            task_id=tid,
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
            tx_id=tx_id,
            executor_epoch=_k.Epoch(1),
            request_id=_k.RequestId("req-claim-1"),
            committed_at=_NOW,
        ),
        execution=_m.ResponsibilityExecution(),
        capacity_held=True,
        settlement=_m.ResponsibilitySettlement(),
        cleanup_receipt=None,
    )
    obs = _rec.SharedAttemptObservation(
        observed=False,
        reconcile_authority_status=_k.AuthorityStatus.CURRENT,
        reconcile_effect_status=_k.EffectStatus.COMMITTED,
        reconcile_decision=_k.TxDecisionStatus.COMMITTED,
        reconcile_attempt_id=res.payload.attempt_id,
        reconcile_fencing_token=res.payload.fencing_token,
    )
    plan = _rec.plan_attempt_reconciliation(
        rec,
        evidence=_rec.EvidenceBundle(),
        wrapper_probe=None,
        pgid_probe=None,
        shared_obs=obs,
        handoff_active=False,
        capabilities=_CAPS,
        now_utc=_NOW,
    )
    assert len(plan.actions) == 1
    act = plan.actions[0]
    assert isinstance(act, _rec.SubmitResponsibilityTransition)
    assert isinstance(act.transition, _m.MarkClaimCommitted)
    assert act.transition.attempt_id == claim_out.active_claim.attempt_id
    assert act.transition.fencing_token == claim_out.active_claim.fencing_token


# ---------------------------------------------------------------------------
# A1 #3: Rejected launch authorization & HOLDER_BOUND prelaunch recovery
# ---------------------------------------------------------------------------


def test_a1_3_rejected_auth_and_holder_bound_prelaunch_recovery(tmp_path: Path) -> None:
    store, proj_id, actor = _setup_project(tmp_path)
    tid = _submit_simple_task(store, actor)
    acq = _k.AcquisitionId("acq-hb-1")
    claim_out = store.commit_claim(
        _p.CommitClaimRequest(
            task_id=tid,
            tx_id=_k.TxId("tx-hb-claim"),
            machine_name=actor.machine_name,
            acquisition_id=acq,
            assigned_gpus=(0,),
            assigned_cpus=0,
            authority_mode=_k.AuthorityMode.HOLDER_BOUND,
        ),
        actor=actor,
    )
    assert claim_out.status == "committed" and claim_out.active_claim is not None, claim_out.reason
    claim = claim_out.active_claim

    # Cross-holder HOLDER_BOUND expire must be rejected.
    other_actor = _k.VerifiedActor(
        principal=_k.PrincipalKind.LIVE_AGENT,
        machine_name=_k.MachineName("host-b"),
        runtime_id=_k.RuntimeId("c" * 64),
        registration_generation=_k.Incarnation("gen-other"),
        capabilities=_CAPS,
        executor_epoch=_k.Epoch(1),
    )
    with pytest.raises(_k.ConflictError) as exc_info:
        store.expire_prelaunch_claim(
            _p.ExpirePrelaunchRequest(
                task_id=tid,
                attempt_id=claim.attempt_id,
                fencing_token=claim.fencing_token,
                reason="holder_prelaunch_timeout",
            ),
            reclaimer_clock=None,
            actor=other_actor,
        )
    assert exc_info.value.code == "claim_already_holder_bound"

    # Same-holder HOLDER_BOUND prelaunch close succeeds and requeues task with ReleaseDue.
    exp_out = store.expire_prelaunch_claim(
        _p.ExpirePrelaunchRequest(
            task_id=tid,
            attempt_id=claim.attempt_id,
            fencing_token=claim.fencing_token,
            reason="authorize_launch_rejected",
        ),
        reclaimer_clock=None,
        actor=actor,
    )
    assert exp_out.status == "expired"
    assert exp_out.release_due is not None
    assert exp_out.task is not None and exp_out.task.phase == "queued"

    # Reconciliation plans expire_prelaunch for timed-out HOLDER_BOUND AUTH_PENDING without launch_id.
    rec = _m.LocalResponsibilityRecord(
        schema_version=2,
        acquisition_id=acq,
        rev=3,
        state=_m.LocalResponsibilityState.AUTH_PENDING,
        created_at=_NOW,
        updated_at=_NOW,
        identity=_m.ResponsibilityIdentity(
            runtime_id=actor.runtime_id,
            project_id=proj_id,
            shared_root="/tmp/shared",
            binding_generation=actor.registration_generation,
            machine_name=actor.machine_name,
            group_name=None,
            task_id=tid,
            attempt_id=claim.attempt_id,
            attempt_number=claim.attempt_number,
            fencing_token=claim.fencing_token,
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
            tx_id=_k.TxId("tx-hb-claim"),
            executor_epoch=_k.Epoch(1),
            request_id=_k.RequestId("req-hb-claim"),
            committed_at=_NOW,
        ),
        execution=_m.ResponsibilityExecution(),
        capacity_held=True,
        settlement=_m.ResponsibilitySettlement(),
        cleanup_receipt=None,
    )
    obs = _rec.SharedAttemptObservation(
        observed=True,
        attempt_status="claimed",
        authority_mode=_k.AuthorityMode.HOLDER_BOUND.value,
        launch_id=None,
        launch_consumed=False,
        shared_settled=False,
    )
    plan = _rec.plan_attempt_reconciliation(
        rec,
        evidence=_rec.EvidenceBundle(),
        wrapper_probe=ProcessProbeResult(
            ProbeVerdict.ABSENT, _k.ReasonRef("execution", "absent"), exact_state="absent"
        ),
        pgid_probe=None,
        shared_obs=obs,
        handoff_active=False,
        capabilities=_CAPS,
        now_utc=_LATER,
        launch_handoff_timeout_seconds=30.0,
    )
    assert len(plan.actions) == 1
    assert isinstance(plan.actions[0], _rec.SubmitSharedSync)
    assert isinstance(plan.actions[0].request, _ports.CommitTerminalRequest)
    assert plan.actions[0].request.expire_prelaunch is True
    assert plan.actions[0].request.terminal_status == "holder_prelaunch_timeout"


def test_a1_3_dispatch_authorize_launch_rejected_submits_fenced_prelaunch_close(tmp_path: Path) -> None:
    paths, ledger = _setup_machine(tmp_path / "machine", gpu_ids=(0,))
    acq = _k.AcquisitionId("acq-auth-rej-1")
    proj = _k.ProjectId("proj-audit-01")
    tid = _k.TaskId("000000000001")
    aid = _k.AttemptId(tid, 1)
    ft = _k.FencingToken(1)
    bk = _iso.BindingKey(_k.RuntimeId("b" * 64), proj, _k.Incarnation("gen-1"))

    # Put ledger record into AUTH_PENDING.
    res = ledger.reserve_provisional(
        _m.ProvisionalReserveRequest(
            project_id=proj,
            shared_root=tmp_path / "shared",
            machine_name=_k.MachineName("host-a"),
            binding_generation=_k.Incarnation("gen-1"),
            task_id=tid,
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
            acquisition_id=acq,
        ),
        capabilities=_CAPS,
        blocking=True,
    )
    assert isinstance(res, _m.ReservedProvisional)
    sg = ledger.commit_send_gate(
        acq,
        _k.ExpectedRevision(_k.Revision(res.record.rev)),
        capabilities=_CAPS,
        tx_id=_k.TxId("tx-sg-1"),
        epoch=_k.Epoch(1),
        request_id=_k.RequestId("req-sg-1"),
        blocking=True,
    )
    assert isinstance(sg, _m.SendGateCommitted)
    cc = ledger.apply_transition(
        acq,
        _k.ExpectedRevision(_k.Revision(sg.record.rev)),
        _m.MarkClaimCommitted(aid, 1, ft, _k.TxId("tx-sg-1")),
        capabilities=_CAPS,
        blocking=True,
    )
    assert isinstance(cc, _m.TransitionApplied)

    from qqtools.plugins.qexp.agent import local_lanes as _ll

    class _DummyPort:
        def __init__(self) -> None:
            self.submitted: list[_iso.PortRequest[Any]] = []

        @property
        def current_epoch(self) -> _k.Epoch:
            return _k.Epoch(1)

        def submit(self, req: _iso.PortRequest[Any], *_args: Any, **_kwargs: Any) -> _iso.SubmitReceipt:
            self.submitted.append(req)
            return _iso.SubmitReceipt(
                req.request_id, req.tx_id, req.operation_kind, req.binding_key, _k.Epoch(1), 0, 0.0
            )

        def poll(self, *, now_mono: float, max_events: int = 32) -> tuple[_iso.PortEvent[Any], ...]:
            return ()

        def poll_interests(self) -> tuple[Any, ...]:
            return ()

        def in_flight_bindings(self) -> frozenset[Any]:
            return frozenset()

        def has_unfinished_work(self) -> bool:
            return False

        def health_snapshot(self, *, now_mono: float | None = None) -> _iso.PoolHealthSnapshot:
            return _iso.PoolHealthSnapshot(
                protocol_version=2,
                executor_epoch=_k.Epoch(1),
                epoch_active=True,
                epoch_mode="normal",
                capacity=4,
                supported_hang_limit=2,
                active_worker_count=0,
                idle_worker_count=4,
                overdue_worker_count=0,
                foreign_occupied_slot_count=0,
                unreaped_worker_count=0,
                buffered_event_count=0,
                free_slot_count=4,
                envelope="healthy",
                oldest_overdue_mono=None,
                blocking_project_ids=(),
                slot_states=(),
            )

    ident = _m.MachineIdentity(paths).load_readonly()
    assert ident is not None
    st = _st.ReactorState(
        runtime_id=ident.runtime_id,
        instance_id=_k.InstanceId("a" * 32),
        startup_sequence=1,
        host_id=_k.HostId(_s.current_process_scope().host_id),
        boot_id=_k.BootId(_s.current_process_scope().boot_id),
        pid=1,
        start_ticks=1,
        executor_epoch=_k.Epoch(1),
        registry_revision=_k.Revision(1),
        bindings={
            bk: _st.BindingRuntimeState(
                binding=_m.ProjectBinding(
                    project_id=proj,
                    shared_root=str(tmp_path / "shared"),
                    machine_name=_k.MachineName("host-a"),
                    enabled=True,
                    binding_generation=_k.Incarnation("gen-1"),
                    runtime_id=ident.runtime_id,
                    runtime_root=str(paths.root),
                )
            )
        },
    )
    lane = _ll.LocalCommitLane(ledger)
    port = _DummyPort()
    coord = _dispatch.DispatchCoordinator(
        st,
        port,  # type: ignore[arg-type]
        lane,
        ledger=ledger,
        runtime_root=paths.root,
        clock_utc_fn=lambda: _NOW,
    )
    port_req = coord._mk_req(
        bk,
        _iso.OperationKind.AUTHORIZE_LAUNCH,
        _iso.AuthorizeLaunchRequestPayload(
            task_id=tid,
            attempt_id=aid,
            fencing_token=ft,
            launch_id=_k.LaunchId("launch-1"),
            acquisition_id=acq,
            expected_task_rev=_k.ExpectedRevision(_k.Revision(2)),
            authorization_digest=_k.Digest("b" * 64),
        ),
    )
    req_id = port_req.request_id
    meta = _dispatch._PortMeta(
        req=port_req,
        auth_acq_id=acq,
        auth_expected_rev=_k.ExpectedRevision(_k.Revision(cc.record.rev)),
    )
    coord._inflight[req_id] = meta
    ev = _iso.PortEvent(
        request_id=req_id,
        binding_key=bk,
        operation_kind=_iso.OperationKind.AUTHORIZE_LAUNCH,
        tx_id=_k.TxId("tx-auth-1"),
        executor_epoch=_k.Epoch(1),
        registry_revision=_k.Revision(1),
        worker_slot=0,
        latency_ms=1,
        authority_status=_k.AuthorityStatus.CURRENT,
        effect_status=_k.EffectStatus.PROVEN_NO_EFFECT,
        reason=_k.ReasonRef("project", "group_not_active"),
        payload=_iso.AuthorizeLaunchResponsePayload(
            task_id=tid,
            attempt_id=aid,
            launch_id=_k.LaunchId("launch-1"),
            decision=_k.TxDecisionStatus.SEALED_REJECTED,
            task_rev=_k.Revision(3),
            reason=_k.ReasonRef("project", "group_not_active"),
        ),
    )
    # Must NOT raise TypeError and must NOT release local capacity unsafely.
    assert coord.ingest_port_event(ev, now_mono=2.0) is True
    rec_after = ledger.get_responsibility(acq)
    assert rec_after is not None and rec_after.state is _m.LocalResponsibilityState.AUTH_PENDING
    assert len(coord._port_q) == 1
    wi, queued_req = coord._port_q[0]
    assert isinstance(wi, _iso.WorkIntent)
    assert queued_req.operation_kind is _iso.OperationKind.COMMIT_TERMINAL_ATTEMPT
    assert queued_req.payload.mode == "expire_prelaunch"
    assert queued_req.payload.terminal_status == "authorize_launch_rejected"

    tick = coord.run_tick(now_mono=3.0, enable_renewals=False, enable_snapshots=False)
    assert tick.errors == ()
    assert tick.submitted_port_requests == 1
    assert len(port.submitted) == 1
    assert port.submitted[0].operation_kind is _iso.OperationKind.COMMIT_TERMINAL_ATTEMPT
    assert port.submitted[0].payload.mode == "expire_prelaunch"


# ---------------------------------------------------------------------------
# A1 #4: Policy-aware worker clock probing
# ---------------------------------------------------------------------------


def test_a1_4_worker_clock_probing_uses_providers_and_interval_intersection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Real call does not fail with TypeError(priority=...).
    mode, obs = _worker._resolve_claim_clock_authority(_k.LeasePolicy())
    assert mode in (_k.AuthorityMode.BOUNDED_LEASE, _k.AuthorityMode.HOLDER_BOUND)

    # 2. Programming errors (TypeError) must NOT be swallowed.
    def _raise_type_error(**_kw: Any) -> Any:
        raise TypeError("bug_in_probe")

    monkeypatch.setattr(_s, "probe_clock_providers", _raise_type_error)
    with pytest.raises(TypeError, match="bug_in_probe"):
        _worker._resolve_claim_clock_authority(_k.LeasePolicy())

    # 3. Healthy overlapping providers select BOUNDED_LEASE; conflicting providers degrade to HOLDER_BOUND.
    now_ns = int(datetime.now(timezone.utc).timestamp() * 1_000_000_000)
    mono_ns = int(1000.0 * 1_000_000_000)
    boot_id = _s.current_process_scope().boot_id
    monkeypatch.setattr(_worker.time, "monotonic", lambda: 1000.5)

    seen_providers: list[tuple[str, ...]] = []

    def _probe_ok(*, providers: tuple[str, ...] = ("chrony", "linux_adjtimex"), **_kw: Any) -> tuple[Any, ...]:
        seen_providers.append(tuple(providers))
        return (
            _s.ClockProbeResult(
                provider="chrony",
                sample=_s.RawClockSample(
                    provider="chrony",
                    sample_id="s-chrony",
                    observed_utc_ns=now_ns,
                    observed_monotonic_ns=mono_ns,
                    boot_id=boot_id,
                    lower_error_seconds=-0.01,
                    upper_error_seconds=0.01,
                    max_drift_rate=0.0001,
                ),
            ),
            _s.ClockProbeResult(
                provider="linux_adjtimex",
                sample=_s.RawClockSample(
                    provider="linux_adjtimex",
                    sample_id="s-adj",
                    observed_utc_ns=now_ns,
                    observed_monotonic_ns=mono_ns,
                    boot_id=boot_id,
                    lower_error_seconds=-0.02,
                    upper_error_seconds=0.02,
                    max_drift_rate=0.0001,
                ),
            ),
        )

    monkeypatch.setattr(_s, "probe_clock_providers", _probe_ok)
    mode_ok, obs_ok = _worker._resolve_claim_clock_authority(_k.LeasePolicy())
    assert seen_providers[-1] == ("chrony", "linux_adjtimex")
    assert mode_ok is _k.AuthorityMode.BOUNDED_LEASE
    assert obs_ok is not None and obs_ok.observation_id == "s-chrony"

    def _probe_conflict(*, providers: tuple[str, ...] = ("chrony", "linux_adjtimex"), **_kw: Any) -> tuple[Any, ...]:
        return (
            _s.ClockProbeResult(
                provider="chrony",
                sample=_s.RawClockSample(
                    provider="chrony",
                    sample_id="s-c",
                    observed_utc_ns=now_ns,
                    observed_monotonic_ns=mono_ns,
                    boot_id=boot_id,
                    lower_error_seconds=-0.05,
                    upper_error_seconds=-0.03,
                    max_drift_rate=0.0001,
                ),
            ),
            _s.ClockProbeResult(
                provider="linux_adjtimex",
                sample=_s.RawClockSample(
                    provider="linux_adjtimex",
                    sample_id="s-a",
                    observed_utc_ns=now_ns,
                    observed_monotonic_ns=mono_ns,
                    boot_id=boot_id,
                    lower_error_seconds=0.03,
                    upper_error_seconds=0.05,
                    max_drift_rate=0.0001,
                ),
            ),
        )

    monkeypatch.setattr(_s, "probe_clock_providers", _probe_conflict)
    mode_bad, obs_bad = _worker._resolve_claim_clock_authority(_k.LeasePolicy())
    assert mode_bad is _k.AuthorityMode.HOLDER_BOUND
    assert obs_bad is None


# ---------------------------------------------------------------------------
# A1 #7: Compensated launch closure ReleaseDue ack & empty-evidence receipt
# ---------------------------------------------------------------------------


def test_a1_7_compensated_closed_waits_for_release_due_ack_and_empty_receipt_uses_local_scope() -> None:
    proj = _k.ProjectId("proj-audit-01")
    tid = _k.TaskId("000000000001")
    aid = _k.AttemptId(tid, 1)
    acq = _k.AcquisitionId("acq-comp-1")
    ft = _k.FencingToken(1)
    lid = _k.LaunchId("launch-comp-1")
    ab_rec = _ev.LaunchAbortedRecord(
        status="COMPENSATED_CLOSED",
        project_id=proj,
        task_id=tid,
        attempt_id=aid,
        acquisition_id=acq,
        fencing_token=ft,
        launch_id=lid,
        runner_nonce=None,
        cause="handoff_timeout",
        revocation_proof=None,
        sealed_by_instance_id=_k.InstanceId("a" * 32),
        created_at=_NOW,
    )
    rec = _m.LocalResponsibilityRecord(
        schema_version=2,
        acquisition_id=acq,
        rev=3,
        state=_m.LocalResponsibilityState.LAUNCH_INTENT,
        created_at=_NOW,
        updated_at=_NOW,
        identity=_m.ResponsibilityIdentity(
            runtime_id=_k.RuntimeId("b" * 64),
            project_id=proj,
            shared_root="/tmp/shared",
            binding_generation=_k.Incarnation("gen-1"),
            machine_name=_k.MachineName("host-a"),
            group_name=None,
            task_id=tid,
            attempt_id=aid,
            attempt_number=1,
            fencing_token=ft,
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
            tx_id=_k.TxId("tx-1"),
            executor_epoch=_k.Epoch(1),
            request_id=_k.RequestId("req-1"),
            committed_at=_NOW,
        ),
        execution=_m.ResponsibilityExecution(launch_id=lid, evidence_dir_created=True),
        capacity_held=True,
        settlement=_m.ResponsibilitySettlement(),
        cleanup_receipt=None,
    )
    obs = _rec.SharedAttemptObservation(
        observed=True,
        shared_settled=True,
        shared_outcome="handoff_timeout",
        shared_proof_kind="unconsumed_closed",
        shared_proof_ref="tasks/000000000001/releases/eff-1",
        shared_proof_digest=_k.Digest("a" * 64),
        release_due={
            "project_id": proj.value,
            "task_id": tid.value,
            "attempt_id": aid.value,
            "acquisition_id": acq.value,
            "fencing_token": ft.value,
            "effect_id": "eff-1",
            "acked": False,
        },
    )
    plan = _rec.plan_attempt_reconciliation(
        rec,
        evidence=_rec.EvidenceBundle(launch_aborted=ab_rec),
        wrapper_probe=ProcessProbeResult(
            ProbeVerdict.ABSENT, _k.ReasonRef("execution", "absent"), exact_state="absent"
        ),
        pgid_probe=None,
        shared_obs=obs,
        handoff_active=False,
        capabilities=_CAPS,
        now_utc=_NOW,
    )
    assert len(plan.actions) == 1
    act = plan.actions[0]
    assert isinstance(act, _rec.SubmitResponsibilityTransition)
    assert isinstance(act.transition, _m.MarkUnstartedClosed)
    assert act.transition.shared_settled is False

    # Empty-evidence SHARED_SETTLED receipt uses local_host_scope fallback.
    settled_rec = _m.LocalResponsibilityRecord(
        schema_version=2,
        acquisition_id=acq,
        rev=5,
        state=_m.LocalResponsibilityState.SHARED_SETTLED,
        created_at=_NOW,
        updated_at=_NOW,
        identity=rec.identity,
        resources=rec.resources,
        send_gate=rec.send_gate,
        execution=_m.ResponsibilityExecution(
            local_exited_at=_NOW,
            local_exit_proof={"unstarted_closed": True},
        ),
        settlement=_m.ResponsibilitySettlement(
            shared_settled_at=_NOW,
            shared_outcome="authorize_launch_rejected",
            shared_proof_kind="unconsumed_closed",
            shared_proof_ref="tasks/000000000001/releases/eff-1",
            shared_proof_digest=_k.Digest("a" * 64),
        ),
        capacity_held=False,
        cleanup_receipt=None,
    )
    plan2 = _rec.plan_attempt_reconciliation(
        settled_rec,
        evidence=_rec.EvidenceBundle(),
        wrapper_probe=None,
        pgid_probe=None,
        shared_obs=_rec.SharedAttemptObservation(observed=True, shared_settled=True),
        handoff_active=False,
        capabilities=_CAPS,
        now_utc=_NOW,
        local_host_scope=(_k.HostId("host-1"), _k.BootId("12345678-1234-4234-8234-123456789012")),
    )
    assert len(plan2.actions) == 1
    assert isinstance(plan2.actions[0], _rec.SubmitResponsibilityTransition)
    assert isinstance(plan2.actions[0].transition, _m.IssueCleanupReceipt)
    assert plan2.actions[0].transition.receipt.writers_quiescent_proof.host_id == _k.HostId("host-1")


# ---------------------------------------------------------------------------
# A1 #14: Immediate retry settlement resolution across hot & archived decisions
# ---------------------------------------------------------------------------


def test_a1_14_immediate_retry_resolves_preceding_ordinary_terminal_attempt(tmp_path: Path) -> None:
    store, proj_id, actor = _setup_project(tmp_path)
    tid = _submit_simple_task(store, actor)
    ctx = _make_worker_ctx(store, proj_id, actor)

    claim_out = store.commit_claim(
        _p.CommitClaimRequest(
            task_id=tid,
            tx_id=_k.TxId("tx-claim-14"),
            machine_name=actor.machine_name,
            acquisition_id=_k.AcquisitionId("acq-14"),
            assigned_gpus=(0,),
            assigned_cpus=0,
            authority_mode=_k.AuthorityMode.HOLDER_BOUND,
        ),
        actor=actor,
    )
    assert claim_out.active_claim is not None
    aid1 = claim_out.active_claim.attempt_id
    ft1 = claim_out.active_claim.fencing_token

    term_out = store.commit_terminal(
        _p.CommitTerminalRequest(
            task_id=tid,
            attempt_id=aid1,
            fencing_token=ft1,
            terminal_phase="failed",
            tx_id=_k.TxId("tx-term-14"),
            exit_code=1,
            reason="boom",
        ),
        actor=actor,
    )
    assert term_out.status == "committed"

    cli_actor = _k.VerifiedActor(
        principal=_k.PrincipalKind.CLI,
        machine_name=actor.machine_name,
        runtime_id=actor.runtime_id,
        registration_generation=actor.registration_generation,
        capabilities=_CLI_CAPS,
    )
    retry_out = store.retry_task(tid, actor=cli_actor)
    assert retry_out.phase == "queued"

    entries = _worker._attempt_summary_entries(
        ctx,
        _iso.ObserveScopeStateRequestPayload(
            scope_kind="attempt",
            task_id=tid,
            attempt_id=aid1,
        ),
    )
    assert entries.get("attempt_missing") is None
    assert entries["shared_settled"] == "true"
    assert entries["shared_proof_kind"] == "terminal_attempt"
    assert entries["shared_outcome"] == "failed"
    assert entries["fencing_token"] == str(ft1.value)
    assert "shared_proof_ref" in entries and "shared_proof_digest" in entries


# ---------------------------------------------------------------------------
# A1 #15: Propagate frozen launch_handoff_timeout_seconds
# ---------------------------------------------------------------------------


def test_a1_15_frozen_handoff_timeout_propagates_end_to_end(tmp_path: Path) -> None:
    store, proj_id, actor = _setup_project(tmp_path, handoff_timeout_s=120.0)
    tid = _submit_simple_task(store, actor)
    ctx = _make_worker_ctx(store, proj_id, actor)
    acq = _k.AcquisitionId("acq-handoff-15")
    claim_out = store.commit_claim(
        _p.CommitClaimRequest(
            task_id=tid,
            tx_id=_k.TxId("tx-claim-15"),
            machine_name=actor.machine_name,
            acquisition_id=acq,
            assigned_gpus=(0,),
            assigned_cpus=0,
            authority_mode=_k.AuthorityMode.HOLDER_BOUND,
        ),
        actor=actor,
    )
    assert claim_out.active_claim is not None
    aid = claim_out.active_claim.attempt_id
    ft = claim_out.active_claim.fencing_token
    lid = _k.LaunchId("launch-15")

    auth_env = _iso.RequestEnvelope(
        protocol_version=_iso.PROTOCOL_VERSION,
        runtime_id=actor.runtime_id,
        executor_epoch=_k.Epoch(1),
        request_id=_k.RequestId("req-auth-15"),
        tx_id=_k.TxId("tx-auth-15"),
        operation_kind=_iso.OperationKind.AUTHORIZE_LAUNCH,
        binding_key=ctx.binding_key,
        canonical_shared_root=str(store.layout.shared_root),
        registry_revision=_k.Revision(1),
        delegator_principal="live_agent",
        binding_enabled=True,
        source_revisions={"task": claim_out.task.rev},
        deadline_remaining_ms=5000,
        payload=_iso.AuthorizeLaunchRequestPayload(
            task_id=tid,
            attempt_id=aid,
            fencing_token=ft,
            launch_id=lid,
            acquisition_id=acq,
            expected_task_rev=_k.ExpectedRevision(claim_out.task.rev),
            authorization_digest=_k.Digest("b" * 64),
        ),
    )
    auth_res = _worker._handle_authorize_launch(ctx, auth_env, _budget())
    assert auth_res.payload is not None
    assert auth_res.payload.decision is _k.TxDecisionStatus.COMMITTED
    assert auth_res.payload.launch_handoff_timeout_seconds == 120.0

    # Observation exposes launch_handoff_timeout_seconds and reconciliation honors 120.0s (not 30.0s).
    entries = _worker._attempt_summary_entries(
        ctx,
        _iso.ObserveScopeStateRequestPayload(scope_kind="attempt", task_id=tid, attempt_id=aid),
    )
    assert entries["launch_handoff_timeout_seconds"] == "120.0"
    ok_parse, parsed_timeout = _sup._parse_obs_field(
        "launch_handoff_timeout_seconds", entries["launch_handoff_timeout_seconds"]
    )
    assert ok_parse and parsed_timeout == 120.0

    rec = _m.LocalResponsibilityRecord(
        schema_version=2,
        acquisition_id=acq,
        rev=4,
        state=_m.LocalResponsibilityState.LAUNCH_INTENT,
        created_at=_NOW,
        updated_at=_NOW,
        identity=_m.ResponsibilityIdentity(
            runtime_id=actor.runtime_id,
            project_id=proj_id,
            shared_root="/tmp/shared",
            binding_generation=actor.registration_generation,
            machine_name=actor.machine_name,
            group_name=None,
            task_id=tid,
            attempt_id=aid,
            attempt_number=1,
            fencing_token=ft,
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
            tx_id=_k.TxId("tx-claim-15"),
            executor_epoch=_k.Epoch(1),
            request_id=_k.RequestId("req-claim-15"),
            committed_at=_NOW,
        ),
        execution=_m.ResponsibilityExecution(launch_id=lid, evidence_dir_created=True),
        capacity_held=True,
        settlement=_m.ResponsibilitySettlement(),
        cleanup_receipt=None,
    )
    obs = _rec.SharedAttemptObservation(
        observed=True,
        attempt_status="starting",
        launch_id=lid,
        launch_consumed=False,
        launch_handoff_timeout_seconds=120.0,
    )
    # 60s elapsed is > 30s default, but < 120s frozen timeout -> must wait!
    plan = _rec.plan_attempt_reconciliation(
        rec,
        evidence=_rec.EvidenceBundle(),
        wrapper_probe=ProcessProbeResult(
            ProbeVerdict.ABSENT, _k.ReasonRef("execution", "absent"), exact_state="absent"
        ),
        pgid_probe=None,
        shared_obs=obs,
        handoff_active=False,
        capabilities=_CAPS,
        now_utc=_LATER,
        launch_handoff_timeout_seconds=30.0,
    )
    assert len(plan.actions) == 1
    assert isinstance(plan.actions[0], _rec.NoopWait)
    assert plan.actions[0].reason.code == "launch_handoff_timeout_pending"


# ---------------------------------------------------------------------------
# A1 #18: Interrupted SDK progress tmp file cleanup
# ---------------------------------------------------------------------------


def test_a1_18_cleanup_accepts_sdk_12_hex_progress_tmp_file(tmp_path: Path) -> None:
    assert _cleanup._is_progress_name(".progress.json.0123456789ab.tmp")
    assert _cleanup._is_progress_name(f".progress.json.{'a' * 32}.tmp")
    assert not _cleanup._is_progress_name(".progress.json.nothex123456.tmp")

    proj_id = _k.ProjectId("proj-audit-01")
    tid = _k.TaskId("000000000001")
    aid = _k.AttemptId(tid, 1)
    ev_dir = _ev.attempt_evidence_dir(tmp_path, proj_id, aid)
    ev_dir.mkdir(parents=True, exist_ok=True)
    tmp_file = ev_dir / ".progress.json.0123456789ab.tmp"
    tmp_file.write_text("{}", encoding="utf-8")

    # Also write a valid sealed launch_aborted.json so cleanup can proceed.
    ab_rec = _ev.LaunchAbortedRecord(
        status="REVOKED",
        project_id=proj_id,
        task_id=tid,
        attempt_id=aid,
        acquisition_id=_k.AcquisitionId("acq-18"),
        fencing_token=_k.FencingToken(1),
        launch_id=_k.LaunchId("launch-18"),
        runner_nonce=None,
        cause="test",
        revocation_proof=None,
        sealed_by_instance_id=_k.InstanceId("a" * 32),
        created_at=_NOW,
    )
    (ev_dir / "launch_aborted.json").write_text(json.dumps(ab_rec.to_dict()), encoding="utf-8")
    out = _cleanup.delete_attempt_evidence_slice(
        tmp_path,
        project_id=proj_id,
        attempt_id=aid,
        locks=_s.LockHierarchy(),
        storage=_s.DurableStore(),
        max_files=8,
        blocking=True,
    )
    assert out.status == "deleted"
    assert not tmp_file.exists()


# ---------------------------------------------------------------------------
# R1 regression tests
# ---------------------------------------------------------------------------


def test_r1_3_prelaunch_empty_release_due_unacked_awaits_ack(tmp_path: Path) -> None:
    _, ledger = _setup_machine(tmp_path / "machine", gpu_ids=(0,))
    acq = _k.AcquisitionId("acq-r1-3")
    proj = _k.ProjectId("proj-audit-01")
    tid = _k.TaskId("000000000001")
    aid = _k.AttemptId(tid, 1)
    ft = _k.FencingToken(1)
    res = ledger.reserve_provisional(
        _m.ProvisionalReserveRequest(
            project_id=proj,
            shared_root=tmp_path / "shared",
            machine_name=_k.MachineName("host-a"),
            binding_generation=_k.Incarnation("gen-1"),
            task_id=tid,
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
            acquisition_id=acq,
        ),
        capabilities=_CAPS,
        blocking=True,
    )
    assert isinstance(res, _m.ReservedProvisional)
    sg = ledger.commit_send_gate(
        acq,
        _k.ExpectedRevision(_k.Revision(res.record.rev)),
        capabilities=_CAPS,
        tx_id=_k.TxId("tx-r1-3"),
        epoch=_k.Epoch(1),
        request_id=_k.RequestId("req-r1-3"),
        blocking=True,
    )
    assert isinstance(sg, _m.SendGateCommitted)
    cc = ledger.apply_transition(
        acq,
        _k.ExpectedRevision(_k.Revision(sg.record.rev)),
        _m.MarkClaimCommitted(aid, 1, ft, _k.TxId("tx-r1-3")),
        capabilities=_CAPS,
        blocking=True,
    )
    assert isinstance(cc, _m.TransitionApplied)

    plan = _rec.plan_attempt_reconciliation(
        cc.record,
        evidence=_rec.EvidenceBundle(missing_files_proven_enoent=True),
        wrapper_probe=ProcessProbeResult(
            ProbeVerdict.ABSENT, _k.ReasonRef("execution", "absent"), exact_state="absent"
        ),
        pgid_probe=None,
        shared_obs=_rec.SharedAttemptObservation(
            observed=True,
            shared_settled=True,
            shared_outcome="expire_prelaunch",
            shared_proof_kind="unconsumed_closed",
            shared_proof_ref="attempts/000000000001/1.json",
            shared_proof_digest=_k.Digest("a" * 64),
            release_due={
                "project_id": proj.value,
                "task_id": tid.value,
                "attempt_id": aid.value,
                "acquisition_id": acq.value,
                "fencing_token": ft.value,
                "effect_id": "eff-1",
                "acked": False,
            },
        ),
        handoff_active=False,
        now_utc="2026-12-24T01:05:00Z",
        capabilities=_k.PrincipalCapabilities.MUTATE_CAPACITY | _k.PrincipalCapabilities.PUBLISH_EXECUTION_STATE,
    )
    assert len(plan.actions) == 1
    act = plan.actions[0]
    assert isinstance(act, _rec.SubmitResponsibilityTransition)
    assert isinstance(act.transition, _m.MarkUnstartedClosed)
    assert act.transition.shared_settled is False


def test_r1_4_dispatch_stale_authority_after_reserve_releases_unprepared_offer(tmp_path: Path) -> None:
    paths, ledger = _setup_machine(tmp_path / "machine", gpu_ids=(0,))
    acq = _k.AcquisitionId("acq-r1-4")
    proj = _k.ProjectId("proj-audit-01")
    tid = _k.TaskId("000000000001")
    bk = _iso.BindingKey(_k.RuntimeId("b" * 64), proj, _k.Incarnation("gen-1"))

    rr = _m.ProvisionalReserveRequest(
        project_id=proj,
        shared_root=tmp_path / "shared",
        machine_name=_k.MachineName("host-a"),
        binding_generation=_k.Incarnation("gen-1"),
        task_id=tid,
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
        acquisition_id=acq,
    )
    res = ledger.reserve_provisional(rr, capabilities=_CAPS, blocking=True)
    assert isinstance(res, _m.ReservedProvisional)

    from qqtools.plugins.qexp.agent import local_lanes as _ll

    class _DummyPort:
        pass

    ident = _m.MachineIdentity(paths).load_readonly()
    assert ident is not None
    st = _st.ReactorState(
        runtime_id=ident.runtime_id,
        instance_id=_k.InstanceId("a" * 32),
        startup_sequence=1,
        host_id=_k.HostId(_s.current_process_scope().host_id),
        boot_id=_k.BootId(_s.current_process_scope().boot_id),
        pid=1,
        start_ticks=1,
        executor_epoch=_k.Epoch(1),
        registry_revision=_k.Revision(1),
        bindings={},  # Authority gone / unbound after reserve
    )
    lane = _ll.LocalCommitLane(ledger)
    coord = _dispatch.DispatchCoordinator(
        st,
        _DummyPort(),  # type: ignore[arg-type]
        lane,
        ledger=ledger,
        local_capabilities=_CAPS,
        runtime_root=paths.root,
        clock_utc_fn=lambda: _NOW,
    )
    prop = _dispatch.ClaimProposal(
        binding_key=bk,
        reserve_request=rr,
        expected_task_rev=_k.ExpectedRevision(_k.Revision(1)),
        claim_digest=_k.Digest("c" * 64),
    )
    comp = _ll.LocalCommitCompletion(
        commit_key=acq,
        expected_rev=None,
        op_id=_k.OperationId("op-res-1"),
        owner_instance_id=st.instance_id,
        executor_epoch=st.executor_epoch,
        registry_revision=st.registry_revision,
        binding_key=bk,
        kind=_ll.LocalCommitKind.RESERVE_PROVISIONAL,
        outcome="committed",
        new_rev=_k.Revision(res.record.rev),
        payload=res,
    )
    coord._on_reserve_done(acq, prop, comp)
    deadline = time.monotonic() + 2.0
    while ledger.get_responsibility(acq) is not None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert ledger.get_responsibility(acq) is None


def test_r1_5_prelaunch_lease_renewal_respects_custom_handoff_timeout(tmp_path: Path) -> None:
    _, ledger = _setup_machine(tmp_path / "machine", gpu_ids=(0,))
    acq = _k.AcquisitionId("acq-r1-5")
    proj = _k.ProjectId("proj-audit-01")
    tid = _k.TaskId("000000000001")
    aid = _k.AttemptId(tid, 1)
    ft = _k.FencingToken(1)
    res = ledger.reserve_provisional(
        _m.ProvisionalReserveRequest(
            project_id=proj,
            shared_root=tmp_path / "shared",
            machine_name=_k.MachineName("host-a"),
            binding_generation=_k.Incarnation("gen-1"),
            task_id=tid,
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
            acquisition_id=acq,
        ),
        capabilities=_CAPS,
        blocking=True,
    )
    assert isinstance(res, _m.ReservedProvisional)
    sg = ledger.commit_send_gate(
        acq,
        _k.ExpectedRevision(_k.Revision(res.record.rev)),
        capabilities=_CAPS,
        tx_id=_k.TxId("tx-r1-5"),
        epoch=_k.Epoch(1),
        request_id=_k.RequestId("req-r1-5"),
        blocking=True,
    )
    assert isinstance(sg, _m.SendGateCommitted)
    cc = ledger.apply_transition(
        acq,
        _k.ExpectedRevision(_k.Revision(sg.record.rev)),
        _m.MarkClaimCommitted(aid, 1, ft, _k.TxId("tx-r1-5")),
        capabilities=_CAPS,
        blocking=True,
    )
    assert isinstance(cc, _m.TransitionApplied)

    rec = replace(cc.record, updated_at="2026-12-24T01:00:00Z")
    caps = _CAPS
    # Elapsed = 45s (> default 30s), custom handoff timeout = 120s -> should renew.
    plan_long = _rec.plan_attempt_reconciliation(
        rec,
        evidence=_rec.EvidenceBundle(missing_files_proven_enoent=True),
        wrapper_probe=ProcessProbeResult(
            ProbeVerdict.ABSENT, _k.ReasonRef("execution", "absent"), exact_state="absent"
        ),
        pgid_probe=None,
        shared_obs=_rec.SharedAttemptObservation(
            observed=True,
            attempt_status="claimed",
            authority_mode=_k.AuthorityMode.BOUNDED_LEASE.value,
            lease_expires_at="2026-12-24T01:01:00Z",
            lease_renew_at="2026-12-24T01:00:30Z",
            launch_handoff_timeout_seconds=120.0,
        ),
        handoff_active=False,
        now_utc="2026-12-24T01:00:45Z",
        capabilities=caps,
    )
    assert len(plan_long.actions) == 1
    assert isinstance(plan_long.actions[0], _rec.SubmitSharedSync)
    assert plan_long.actions[0].request.sync_kind == "renew_lease"

    # Elapsed = 15s (< default 30s), custom handoff timeout = 10s -> must NOT renew.
    plan_short = _rec.plan_attempt_reconciliation(
        rec,
        evidence=_rec.EvidenceBundle(missing_files_proven_enoent=True),
        wrapper_probe=ProcessProbeResult(
            ProbeVerdict.ABSENT, _k.ReasonRef("execution", "absent"), exact_state="absent"
        ),
        pgid_probe=None,
        shared_obs=_rec.SharedAttemptObservation(
            observed=True,
            attempt_status="claimed",
            authority_mode=_k.AuthorityMode.BOUNDED_LEASE.value,
            lease_expires_at="2026-12-24T01:01:00Z",
            lease_renew_at="2026-12-24T01:00:10Z",
            launch_handoff_timeout_seconds=10.0,
        ),
        handoff_active=False,
        now_utc="2026-12-24T01:00:15Z",
        capabilities=caps,
    )
    assert not any(
        isinstance(a, _rec.SubmitSharedSync) and getattr(a.request, "sync_kind", None) == "renew_lease"
        for a in plan_short.actions
    )


def test_r1_6_commit_claim_and_renew_include_clock_drift_and_validate_staleness(tmp_path: Path) -> None:
    store, _, agent_actor = _setup_project(tmp_path)
    tid = _submit_simple_task(store, agent_actor)
    mach = agent_actor.machine_name
    now_dt = datetime.now(timezone.utc)
    now_mono = time.monotonic()
    boot_id = _k.BootId(_s.current_process_scope().boot_id)
    stale_obs = _k.ClockObservation(
        observation_id="obs-stale",
        provider=_k.ClockProviderKind.CHRONY,
        observed_at=now_dt - timedelta(seconds=600),
        monotonic_observed_at=max(0.0, now_mono - 600.0),
        boot_id=boot_id,
        lower_error_seconds=-0.01,
        upper_error_seconds=0.01,
        max_drift_rate=0.001,
        provider_margin_seconds=0.01,
    )
    rej = store.commit_claim(
        _p.CommitClaimRequest(
            task_id=tid,
            tx_id=_k.TxId("tx-claim-stale"),
            machine_name=mach,
            acquisition_id=_k.AcquisitionId("acq-stale"),
            assigned_gpus=(0,),
            assigned_cpus=0,
            authority_mode=_k.AuthorityMode.BOUNDED_LEASE,
            clock_observation=stale_obs,
            claim_digest=_k.Digest("d" * 64),
        ),
        actor=agent_actor,
    )
    assert rej.status == "rejected"
    assert rej.reason is not None and rej.reason.code == "clock_observation_stale"

    # Valid observation with 10s age and 0.005 drift rate -> drift > 0.
    good_obs = _k.ClockObservation(
        observation_id="obs-good",
        provider=_k.ClockProviderKind.CHRONY,
        observed_at=now_dt - timedelta(seconds=10),
        monotonic_observed_at=max(0.0, now_mono - 10.0),
        boot_id=boot_id,
        lower_error_seconds=-0.1,
        upper_error_seconds=0.1,
        max_drift_rate=0.005,
        provider_margin_seconds=0.02,
    )
    ok = store.commit_claim(
        _p.CommitClaimRequest(
            task_id=tid,
            tx_id=_k.TxId("tx-claim-good"),
            machine_name=mach,
            acquisition_id=_k.AcquisitionId("acq-good"),
            assigned_gpus=(0,),
            assigned_cpus=0,
            authority_mode=_k.AuthorityMode.BOUNDED_LEASE,
            clock_observation=good_obs,
            claim_digest=_k.Digest("e" * 64),
        ),
        actor=agent_actor,
    )
    assert ok.status == "committed" and ok.task is not None and ok.task.active_claim is not None
    assert ok.task.active_claim.clock_evidence is not None
    # Drift over ~10s at 0.005/s adds ~0.05s on top of observed_bound + margin (0.12s);
    # commit_claim truncates now_dt to whole seconds, so age >= 9s.
    assert float(ok.task.active_claim.clock_evidence["bound_seconds"]) >= 0.1 + 9.0 * 0.005 + 0.02

    renew_obs = _k.ClockObservation(
        observation_id="obs-renew",
        provider=_k.ClockProviderKind.CHRONY,
        observed_at=now_dt - timedelta(seconds=20),
        monotonic_observed_at=max(0.0, now_mono - 20.0),
        boot_id=boot_id,
        lower_error_seconds=-0.1,
        upper_error_seconds=0.1,
        max_drift_rate=0.005,
        provider_margin_seconds=0.02,
    )
    ren = store.renew_attempt_lease(
        _p.RenewLeaseRequest(
            task_id=tid,
            attempt_id=ok.task.active_claim.attempt_id,
            fencing_token=ok.task.active_claim.fencing_token,
            machine_name=mach,
            acquisition_id=_k.AcquisitionId("acq-good"),
            clock_observation=renew_obs,
        ),
        actor=agent_actor,
    )
    assert ren.status == "renewed" and ren.lease is not None
    assert ren.lease.clock_error_bound_seconds >= 0.1 + 19.0 * 0.005 + 0.02


def test_same_holder_prelaunch_lease_expired_verifies_expiry_and_blocks_peer_and_authorized(tmp_path: Path) -> None:
    """Same-holder prelaunch_lease_expired without reclaimer_clock rejects unexpired/authorized claims and accepts expired."""
    store, _, holder_actor = _setup_project(tmp_path)
    tid = _submit_simple_task(store, holder_actor)
    mach = holder_actor.machine_name
    peer_actor = _k.VerifiedActor(
        principal=_k.PrincipalKind.LIVE_AGENT,
        machine_name=_k.MachineName("host-peer"),
        runtime_id=_k.RuntimeId("8" * 64),
        registration_generation=_k.Incarnation("gen-peer-1"),
        capabilities=_CAPS,
        executor_epoch=_k.Epoch(1),
    )
    now_dt = datetime.now(timezone.utc).replace(microsecond=0)
    boot_id = _k.BootId(_s.current_process_scope().boot_id)
    obs = _k.ClockObservation(
        observation_id="obs-claim-exp",
        provider=_k.ClockProviderKind.CHRONY,
        observed_at=now_dt,
        monotonic_observed_at=time.monotonic(),
        boot_id=boot_id,
        lower_error_seconds=-0.01,
        upper_error_seconds=0.01,
        max_drift_rate=1e-6,
        provider_margin_seconds=0.01,
    )
    claim_out = store.commit_claim(
        _p.CommitClaimRequest(
            task_id=tid,
            tx_id=_k.TxId("tx-claim-exp"),
            machine_name=mach,
            acquisition_id=_k.AcquisitionId("acq-exp"),
            assigned_gpus=(0,),
            assigned_cpus=0,
            authority_mode=_k.AuthorityMode.BOUNDED_LEASE,
            clock_observation=obs,
            lease_ttl_seconds=120.0,
            updated_at=now_dt,
        ),
        actor=holder_actor,
    )
    assert claim_out.status == "committed" and claim_out.active_claim is not None
    claim = claim_out.active_claim

    # 1. Same-holder prelaunch_lease_expired MUST reject an UNEXPIRED bounded lease.
    with pytest.raises(_k.ConflictError) as exc_unexp:
        store.expire_prelaunch_claim(
            _p.ExpirePrelaunchRequest(
                task_id=tid,
                attempt_id=claim.attempt_id,
                fencing_token=claim.fencing_token,
                reason="prelaunch_lease_expired",
                expired_at=_k.format_utc_seconds(now_dt + timedelta(seconds=10)),
            ),
            reclaimer_clock=None,
            actor=holder_actor,
        )
    assert exc_unexp.value.code == "lease_not_expired"

    # 2. Cross-holder without reclaimer_clock MUST still be rejected even after expiry.
    with pytest.raises(_k.ConflictError) as exc_peer:
        store.expire_prelaunch_claim(
            _p.ExpirePrelaunchRequest(
                task_id=tid,
                attempt_id=claim.attempt_id,
                fencing_token=claim.fencing_token,
                reason="prelaunch_lease_expired",
                expired_at=_k.format_utc_seconds(now_dt + timedelta(seconds=300)),
            ),
            reclaimer_clock=None,
            actor=peer_actor,
        )
    assert exc_peer.value.code == "reclaimer_clock_unhealthy"

    # 2b. Different runtime_id sharing machine_name + registration_generation is NOT same holder.
    wrong_rt_actor = _k.VerifiedActor(
        principal=_k.PrincipalKind.LIVE_AGENT,
        machine_name=mach,
        runtime_id=_k.RuntimeId("7" * 64),
        registration_generation=holder_actor.registration_generation,
        capabilities=_CAPS,
        executor_epoch=_k.Epoch(1),
    )
    with pytest.raises(_k.ConflictError) as exc_rt:
        store.expire_prelaunch_claim(
            _p.ExpirePrelaunchRequest(
                task_id=tid,
                attempt_id=claim.attempt_id,
                fencing_token=claim.fencing_token,
                reason="prelaunch_lease_expired",
                expired_at=_k.format_utc_seconds(now_dt + timedelta(seconds=300)),
            ),
            reclaimer_clock=None,
            actor=wrong_rt_actor,
        )
    assert exc_rt.value.code == "reclaimer_clock_unhealthy"

    # 3. Same-holder after lease expiry succeeds without reclaimer_clock and emits ReleaseDue.
    exp_ok = store.expire_prelaunch_claim(
        _p.ExpirePrelaunchRequest(
            task_id=tid,
            attempt_id=claim.attempt_id,
            fencing_token=claim.fencing_token,
            reason="prelaunch_lease_expired",
            expired_at=_k.format_utc_seconds(now_dt + timedelta(seconds=300)),
        ),
        reclaimer_clock=None,
        actor=holder_actor,
    )
    assert exp_ok.status == "expired" and exp_ok.release_due is not None
    assert exp_ok.task is not None and exp_ok.task.phase == "queued"

    # 4. Once AuthorizeLaunch sets launch_id, expire_prelaunch_claim rejects even same-holder.
    claim2 = store.commit_claim(
        _p.CommitClaimRequest(
            task_id=tid,
            tx_id=_k.TxId("tx-claim-exp-2"),
            machine_name=mach,
            acquisition_id=_k.AcquisitionId("acq-exp-2"),
            assigned_gpus=(0,),
            assigned_cpus=0,
            authority_mode=_k.AuthorityMode.BOUNDED_LEASE,
            clock_observation=obs,
            lease_ttl_seconds=120.0,
            updated_at=now_dt,
        ),
        actor=holder_actor,
    )
    assert claim2.status == "committed" and claim2.active_claim is not None
    auth2 = store.authorize_launch(
        _p.AuthorizeLaunchRequest(
            task_id=tid,
            tx_id=_k.TxId("tx-auth-exp-2"),
            attempt_id=claim2.active_claim.attempt_id,
            fencing_token=claim2.active_claim.fencing_token,
            machine_name=mach,
            acquisition_id=_k.AcquisitionId("acq-exp-2"),
            launch_id=_k.LaunchId("f" * 32),
            caller_clock=obs,
            updated_at=now_dt,
        ),
        actor=holder_actor,
    )
    assert auth2.status == "authorized"
    with pytest.raises(_k.ConflictError) as exc_auth:
        store.expire_prelaunch_claim(
            _p.ExpirePrelaunchRequest(
                task_id=tid,
                attempt_id=claim2.active_claim.attempt_id,
                fencing_token=claim2.active_claim.fencing_token,
                reason="prelaunch_lease_expired",
                expired_at=_k.format_utc_seconds(now_dt + timedelta(seconds=300)),
            ),
            reclaimer_clock=None,
            actor=holder_actor,
        )
    assert exc_auth.value.code == "claim_already_holder_bound"
