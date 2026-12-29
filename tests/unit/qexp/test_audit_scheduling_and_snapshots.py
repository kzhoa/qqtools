"""Regression tests for Wave-2 scheduling, continuation, and snapshot audit fixes (A1 #5, #6, #8, #9, #13, #17, #21, #22)."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, machine, project
from qqtools.plugins.qexp.agent.dispatch import DispatchCoordinator, RegistrationRenewalHealth
from qqtools.plugins.qexp.agent.local_lanes import LocalCommitLane
from qqtools.plugins.qexp.agent.local_probes import GpuProbeRequest, GpuProbeSnapshot
from qqtools.plugins.qexp.agent.progress_mailbox import LiveAttemptRef, ProgressMailboxReader
from qqtools.plugins.qexp.agent.reactor import AgentReactor
from qqtools.plugins.qexp.agent.state import BindingRuntimeState, PrimaryEmptinessProof, QuiescenceLane, ReactorState
from qqtools.plugins.qexp.agent.working_set import WorkingSetManager
from qqtools.plugins.qexp.app.commands import setup_lifecycle, submission
from qqtools.plugins.qexp.app.commands.submission import SubmissionItemInput, SubmissionRequest
from qqtools.plugins.qexp.app.queries.groups import _machine_caps
from qqtools.plugins.qexp.entry import worker as worker_entry
from qqtools.plugins.qexp.execution.launcher import DetachedRunnerLauncher
from qqtools.plugins.qexp.execution.supervisor import AttemptSupervisor
from qqtools.plugins.qexp.isolation import (
    BindingKey,
    CommitClaimRequestPayload,
    ObserveCandidatesResponsePayload,
    ObserveScopeStateResponsePayload,
    OperationKind,
    PoolHealthSnapshot,
    PortEvent,
    PortRequest,
    PublishMachineSnapshotRequestPayload,
    PublishMachineSnapshotResponsePayload,
    RequestEnvelope,
    SubmitReceipt,
    WorkerMutationFence,
)
from qqtools.plugins.qexp.projections import coverage as _cov
from qqtools.plugins.qexp.projections.observation.layout import ObservationRow
from qqtools.plugins.qexp.projections.ready.selector import MAX_CONTINUATION_BYTES, _parse_continuation, _ScanState
from qqtools.plugins.qexp.projections.sink import ProjectionSinkImpl
from qqtools.plugins.qexp.storage import DurableStore, StorageError, canonical_json_bytes

_NOW_UTC = "2026-12-24T01:00:00Z"


class _FakePort:
    def __init__(self) -> None:
        self.submitted: list[PortRequest[Any]] = []
        self.events: list[PortEvent[Any]] = []

    @property
    def current_epoch(self) -> kernel.Epoch:
        return kernel.Epoch(1)

    def submit(self, req: PortRequest[Any], *_args: Any, **_kwargs: Any) -> SubmitReceipt:
        self.submitted.append(req)
        return SubmitReceipt(req.request_id, req.tx_id, req.operation_kind, req.binding_key, kernel.Epoch(1), 0, 0.0)

    def poll(self, *, now_mono: float, max_events: int = 32) -> tuple[PortEvent[Any], ...]:
        out = tuple(self.events[:max_events])
        del self.events[:max_events]
        return out

    def poll_interests(self) -> tuple[Any, ...]:
        return ()

    def in_flight_bindings(self) -> frozenset[Any]:
        return frozenset()

    def has_unfinished_work(self) -> bool:
        return False

    def health_snapshot(self, *, now_mono: float | None = None) -> PoolHealthSnapshot:
        return PoolHealthSnapshot(
            protocol_version=2,
            executor_epoch=kernel.Epoch(1),
            epoch_active=True,
            epoch_mode="normal",
            capacity=4,
            supported_hang_limit=2,
            active_worker_count=0,
            idle_worker_count=4,
            overdue_worker_count=0,
            foreign_occupied_slot_count=0,
            unreaped_worker_count=0,
            buffered_event_count=len(self.events),
            free_slot_count=4,
            envelope="healthy",
            oldest_overdue_mono=None,
            blocking_project_ids=(),
            slot_states=(),
        )


def _init_project(root: Path, machine_name: str = "box1") -> tuple[project.ProjectStore, kernel.MachineName]:
    res = setup_lifecycle.init_project(root, project_id="proj-audit")
    store = project.ProjectStore(res.shared_root, storage=DurableStore())
    mach = kernel.MachineName(machine_name)
    actor = kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.CLI,
        machine_name=mach,
        capabilities=(
            kernel.PrincipalCapabilities.OBSERVE
            | kernel.PrincipalCapabilities.SUBMIT_WORK
            | kernel.PrincipalCapabilities.MUTATE_QUEUE_CONTROL
            | kernel.PrincipalCapabilities.MUTATE_GROUP_WORKERS
            | kernel.PrincipalCapabilities.MUTATE_REGISTRATION
            | kernel.PrincipalCapabilities.ADVANCE_OBLIGATION
        ),
    )
    reg = store.register_machine(
        project.RegisterMachineRequest(
            machine_name=mach,
            runtime_id=kernel.RuntimeId("1" * 64),
            shared_root=res.shared_root,
            host_id=kernel.HostId("host-1"),
            registration_generation=kernel.Incarnation("gen-1"),
        ),
        actor=actor,
    )
    assert reg.machine_name == mach
    return store, mach, actor


def _call_ctx(
    store: project.ProjectStore,
    mach: kernel.MachineName,
    *,
    reg_gen: str = "gen-1",
    proj_id: str = "proj-audit",
) -> worker_entry._CallCtx:
    bk = BindingKey(kernel.RuntimeId("1" * 64), kernel.ProjectId(proj_id), kernel.Incarnation(reg_gen))
    actor = kernel.VerifiedActor.for_principal(
        kernel.PrincipalKind.LIVE_AGENT,
        machine_name=mach,
        runtime_id=kernel.RuntimeId("1" * 64),
        executor_epoch=kernel.Epoch(1),
        registration_generation=kernel.Incarnation(reg_gen),
        capabilities=(
            kernel.PrincipalCapabilities.OBSERVE
            | kernel.PrincipalCapabilities.MUTATE_REGISTRATION
            | kernel.PrincipalCapabilities.ADVANCE_OBLIGATION
            | kernel.PrincipalCapabilities.CLAIM_AND_RENEW
            | kernel.PrincipalCapabilities.PUBLISH_EXECUTION_STATE
            | kernel.PrincipalCapabilities.SPAWN_RUNNER
            | kernel.PrincipalCapabilities.SEND_SIGNAL
            | kernel.PrincipalCapabilities.MUTATE_CAPACITY
            | kernel.PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP
            | kernel.PrincipalCapabilities.CLEANUP_RECEIPT
        ),
    )
    return worker_entry._CallCtx(
        store=store,
        durable=DurableStore(),
        binding_key=bk,
        machine_name=mach,
        registration_generation=kernel.Incarnation(reg_gen),
        binding_state="active",
        actor=actor,
        mutation_fence=None,
    )


def _envelope(
    payload: Any,
    bk: BindingKey,
    op: OperationKind,
    *,
    tx_id: str = "1" * 32,
) -> Any:
    return SimpleNamespace(
        request_id=kernel.RequestId("2" * 32),
        tx_id=kernel.TxId(tx_id),
        binding_key=bk,
        operation_kind=op,
        executor_epoch=kernel.Epoch(1),
        registry_revision=kernel.Revision(1),
        runtime_id=bk.runtime_id,
        canonical_shared_root="/tmp/shared",
        payload=payload,
    )


# ---------------------------------------------------------------------------
# A1 #5: Borrow scheduling end-to-end (primary_demand proofs + admitted_as_borrow)
# ---------------------------------------------------------------------------


def test_a1_5_reactor_schedules_primary_demand_proofs_and_invalidates_on_authority_change(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    setup_lifecycle.init_agent_runtime(rt, machine_name="box1", allow_volatile_for_test=True)
    paths = machine.MachinePaths(rt, allow_volatile_for_test=True)
    ident = machine.MachineIdentity(paths).load_readonly()
    assert ident is not None
    ledger = machine.CapacityLedger(paths)
    ledger.run_cold_start_census(blocking=True)
    ledger.set_cpu_lane_capacity(0, blocking=True)
    lane = LocalCommitLane(ledger)
    port = _FakePort()
    launcher = DetachedRunnerLauncher(start_reaper=False)
    pid_b = kernel.ProjectId("proj-borrow")
    pid_p = kernel.ProjectId("proj-primary")
    bk_b = BindingKey(ident.runtime_id, pid_b, kernel.Incarnation("gen-b"))
    bk_p = BindingKey(ident.runtime_id, pid_p, kernel.Incarnation("gen-p"))
    b_borrow = machine.ProjectBinding(
        project_id=pid_b,
        shared_root=str(tmp_path / "shared-b"),
        machine_name=kernel.MachineName("box1"),
        enabled=True,
        binding_generation=kernel.Incarnation("gen-b"),
        runtime_id=ident.runtime_id,
        runtime_root=str(rt),
    )
    b_primary = machine.ProjectBinding(
        project_id=pid_p,
        shared_root=str(tmp_path / "shared-p"),
        machine_name=kernel.MachineName("box1"),
        enabled=True,
        binding_generation=kernel.Incarnation("gen-p"),
        runtime_id=ident.runtime_id,
        runtime_root=str(rt),
    )
    st = ReactorState(
        runtime_id=ident.runtime_id,
        instance_id=kernel.InstanceId("2" * 32),
        startup_sequence=1,
        host_id=ident.host_id,
        boot_id=kernel.BootId("11111111-2222-3333-4444-555555555555"),
        pid=100,
        start_ticks=100,
        executor_epoch=kernel.Epoch(1),
        agent_mode="daemon",
        loop_interval_s=5.0,
        cold_census_complete=True,
        registry_revision=kernel.Revision(1),
    )
    dispatch = DispatchCoordinator(
        st,
        port,  # type: ignore[arg-type]
        lane,
        ledger=ledger,
        launcher=launcher,
        runtime_root=rt,
        runner_argv_builder=lambda *a, **kw: ("true",),
        available_gpus=(0,),
        clock_mono=lambda: 10.0,
        clock_utc_fn=lambda: _NOW_UTC,
    )
    reg_rev = kernel.Revision(1)
    reactor = AgentReactor(
        st,
        port,  # type: ignore[arg-type]
        lane,
        dispatch,
        registry_loader=lambda: SimpleNamespace(revision=reg_rev, bindings=(b_borrow, b_primary)),  # type: ignore[arg-type]
        clock_mono=lambda: 10.0,
        clock_wall=lambda: 1_766_365_210.0,
        clock_utc_fn=lambda: _NOW_UTC,
    )
    try:
        dig = kernel.Digest("a" * 64)
        reactor._working_set.sync_registry_bindings((b_borrow, b_primary), registry_revision=reg_rev, now_mono=10.0)
        for bk, pid in ((bk_b, pid_b), (bk_p, pid_p)):
            st.bindings[bk].snapshot_instance_id = st.instance_id
            st.bindings[bk].scope_vector_digest = dig
            st.bindings[bk].outbox_tail_confirmed = True
            dispatch._rhealth[bk] = RegistrationRenewalHealth(bk, status="renewed", last_renewed_mono=10.0)
            dispatch._sync_roster()
            dispatch._snaps[bk].due = 999.0
        reactor._working_set.mark_lane_state(
            pid_b, QuiescenceLane.SCHEDULER, "active", scope_vector_digest=dig, now_mono=10.0
        )
        reactor._working_set.mark_lane_state(
            pid_p, QuiescenceLane.SCHEDULER, "quiescent", scope_vector_digest=dig, now_mono=10.0
        )
        st.bindings[bk_p].residency = "dormant"
        reactor._last_res_obs_mono[bk_b] = 10.0
        reactor._exhausted_lanes[bk_b] = (dig, {"gpu"})

        # Tick 1: borrow binding probes borrow candidates, dormant primary binding probes primary_demand.
        o1 = reactor.run_once(now_mono=10.1, now_wall=1_766_365_210.0)
        obs_reqs = [
            r
            for r in port.submitted
            if r.operation_kind is OperationKind.OBSERVE_SCOPE_STATE and r.payload.scope_kind == "primary_demand"
        ]
        assert len(obs_reqs) == 1, (
            o1.errors,
            [r.operation_kind for r in port.submitted],
            [r.operation_kind for _, r in dispatch._port_q],
            reactor._exhausted_lanes,
            reactor._primary_demand,
            st.bindings[bk_p].primary_emptiness_proof,
            st.bindings[bk_p].binding.enabled,
        )
        assert obs_reqs[0].binding_key == bk_p
        assert obs_reqs[0].payload.scope_keys == ("gpu",)

        # Deliver VERIFIED primary_demand(has_demand=False) -> populates lane-specific proof.
        port.events.append(
            PortEvent(
                request_id=obs_reqs[0].request_id,
                tx_id=obs_reqs[0].tx_id,
                binding_key=bk_p,
                operation_kind=OperationKind.OBSERVE_SCOPE_STATE,
                executor_epoch=kernel.Epoch(1),
                registry_revision=reg_rev,
                authority_status=kernel.AuthorityStatus.CURRENT,
                effect_status=kernel.EffectStatus.PROVEN_NO_EFFECT,
                reason=None,
                worker_slot=0,
                latency_ms=1.0,
                payload=ObserveScopeStateResponsePayload(
                    scope_kind="primary_demand",
                    verdict=kernel.ProofVerdict.VERIFIED,
                    scope_vector_digest=dig,
                    has_demand=False,
                    quiescent=True,
                ),
            )
        )
        reactor.run_once(now_mono=10.2, now_wall=1_766_365_210.0)
        proof_p = st.bindings[bk_p].primary_emptiness_proof
        assert proof_p is not None
        assert proof_p.lane is kernel.Lane.GPU

        # Authority change (registry revision bump) must invalidate proof.
        reg_rev = kernel.Revision(2)
        reactor.run_once(now_mono=10.3, now_wall=1_766_365_210.0)
        assert st.bindings[bk_p].primary_emptiness_proof is None
    finally:
        reactor.close()


def test_a1_5_admitted_as_borrow_propagated_through_commit_claim_ipc(tmp_path: Path) -> None:
    store, mach, cli_actor = _init_project(tmp_path / "shared")
    ctx = _call_ctx(store, mach)
    sub = submission.submit_tasks(
        SubmissionRequest(
            items=(
                SubmissionItemInput(
                    command=("echo", "hi"),
                    working_directory=str(tmp_path),
                    lane=kernel.Lane.GPU,
                    requested_gpus=1,
                    placement=kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(mach,)),
                ),
            ),
        ),
        shared_root=store.layout.shared_root,
        actor=cli_actor,
    )
    tid = kernel.TaskId(sub.task_ids[0])
    worker_entry._handle_machine_snapshot(
        ctx,
        _envelope(
            PublishMachineSnapshotRequestPayload(
                machine_name=mach,
                instance_id=kernel.InstanceId("3" * 32),
                snapshot_seq=kernel.Revision(1),
                stop_snapshot=False,
                observed_at=_NOW_UTC,
                usable_gpu_count=1,
                free_gpu_count=1,
                usable_cpu_count=0,
                free_cpu_count=0,
                visible_gpu_ids=(0,),
                free_gpu_ids=(0,),
            ),
            ctx.binding_key,
            OperationKind.PUBLISH_MACHINE_SNAPSHOT,
        ),
        kernel.WorkBudget(kernel.WorkBudgetPolicy(), clock_ns=time.monotonic_ns),
    )
    mv = worker_entry._build_machine_view(ctx)
    assert mv is not None
    assert mv.capacity_known is True
    assert mv.group_usage_known is True

    res = worker_entry._handle_commit_claim(
        ctx,
        _envelope(
            CommitClaimRequestPayload(
                task_id=tid,
                acquisition_id=kernel.AcquisitionId("acq-borrow-1"),
                machine_name=mach,
                lane="gpu",
                expected_task_rev=kernel.ExpectedRevision(kernel.Revision(1)),
                claim_digest=kernel.Digest("b" * 64),
                gpu_ids=(0,),
                cpu_count=0,
                admitted_as_borrow=True,
            ),
            ctx.binding_key,
            OperationKind.COMMIT_CLAIM,
        ),
        kernel.WorkBudget(kernel.WorkBudgetPolicy(), clock_ns=time.monotonic_ns),
    )
    assert res.effect_status is kernel.EffectStatus.COMMITTED
    task = store.reader.read_task(tid, ensure_durable=False)
    assert task is not None and task.active_claim is not None
    assert task.active_claim.admitted_as_borrow is True


# ---------------------------------------------------------------------------
# A1 #6 & #17: Dispatch gpu_context hook + external VRAM config wiring
# ---------------------------------------------------------------------------


def test_a1_6_and_a1_17_dispatch_gpu_context_and_external_vram_wiring(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    setup_lifecycle.init_agent_runtime(rt, machine_name="box1", allow_volatile_for_test=True)
    paths = machine.MachinePaths(rt, allow_volatile_for_test=True)
    ident = machine.MachineIdentity(paths).load_readonly()
    assert ident is not None
    cfg_store = machine.MachineConfigStore(paths)
    cfg_store.save_config(
        machine.AgentConfig(
            schema_version=2,
            revision=kernel.Revision(2),
            machine_name=kernel.MachineName("box1"),
            agent_mode="daemon",
            loop_interval_s=5.0,
            updated_at=_NOW_UTC,
            external_vram_policy="skip-busy",
            external_vram_threshold_mib=512,
        ),
        expected_revision=kernel.ExpectedRevision(kernel.Revision(1)),
    )

    ledger = machine.CapacityLedger(paths)
    ledger.run_cold_start_census(blocking=True)
    # Set initial GPU policy allowing GPUs (0, 1).
    pol_res = ledger.set_gpu_policy((0, 1), mode="explicit", now_iso=_NOW_UTC, blocking=True)
    assert isinstance(pol_res, tuple)
    pol_rec = pol_res[1]

    # Reactor polls GpuProbeSlot with configured external_vram_policy & threshold.
    submitted_probes: list[GpuProbeRequest] = []

    class _FakeProbeSlot:
        def __init__(self, snap: GpuProbeSnapshot) -> None:
            self._snap = snap

        def drain_latest(self, *, now_mono: float, max_age_s: float) -> GpuProbeSnapshot | None:
            return self._snap

        def is_busy(self) -> bool:
            return False

        def submit(self, req: GpuProbeRequest) -> bool:
            submitted_probes.append(req)
            return True

    gpu_ctx = machine.GpuReservationContext(
        discovery=machine.GpuDiscovery(
            gpu_ids=(0, 1),
            status="available",
        ),
        environment_gpu_ids=None,
        environment_status="unset",
    )
    ext_vram = machine.ExternalVramSnapshot(
        status="ok",
        accounting_mode="process_level",
        per_gpu_external_mib={0: 700, 1: 100},
        excluded_idle_gpu_ids=(),
        observed_at=_NOW_UTC,
    )
    probe_snap = GpuProbeSnapshot(
        status="available",
        observed_mono=10.0,
        observed_at=_NOW_UTC,
        visible_gpu_ids=(0, 1),
        draining_gpu_ids=(),
        external_busy_gpu_ids=(0,),
        idle_excluded_gpu_ids=(),
        external_vram_policy="skip-busy",
        external_vram_threshold_mib=512,
        policy_revision=pol_rec.revision,
        gpu_context=gpu_ctx,
        external_vram=ext_vram,
    )
    lane = LocalCommitLane(ledger)
    port = _FakePort()
    launcher = DetachedRunnerLauncher(start_reaper=False)
    st = ReactorState(
        runtime_id=ident.runtime_id,
        instance_id=kernel.InstanceId("2" * 32),
        startup_sequence=1,
        host_id=ident.host_id,
        boot_id=kernel.BootId("11111111-2222-3333-4444-555555555555"),
        pid=100,
        start_ticks=100,
        executor_epoch=kernel.Epoch(1),
        agent_mode="daemon",
        loop_interval_s=5.0,
        cold_census_complete=True,
        registry_revision=kernel.Revision(1),
        gpu_probe=probe_snap,
    )
    dispatch = DispatchCoordinator(
        st,
        port,  # type: ignore[arg-type]
        lane,
        ledger=ledger,
        launcher=launcher,
        runtime_root=rt,
        runner_argv_builder=lambda *a, **kw: ("true",),
        clock_mono=lambda: 10.0,
        clock_utc_fn=lambda: _NOW_UTC,
    )
    reactor = AgentReactor(
        st,
        port,  # type: ignore[arg-type]
        lane,
        dispatch,
        config_store=cfg_store,
        gpu_probe_slot=_FakeProbeSlot(probe_snap),  # type: ignore[arg-type]
        clock_mono=lambda: 10.0,
        clock_wall=lambda: 1_766_365_210.0,
        clock_utc_fn=lambda: _NOW_UTC,
    )
    try:
        reactor.run_once(now_mono=10.1, now_wall=1_766_365_210.0)
        # Phase 1 loads config; next poll submits GpuProbeRequest with configured policy & threshold.
        reactor.run_once(now_mono=16.0, now_wall=1_766_365_216.0)
        assert any(
            p.external_vram_policy == "skip-busy" and p.external_vram_threshold_mib == 512 for p in submitted_probes
        )
        # Dispatch reranking with threshold_mib=512 skips GPU 0 (700 MiB >= 512) and keeps GPU 1 (100 MiB < 512).
        usable, free, _, _, _ = dispatch._local_capacity_snapshot()
        assert usable == (1,) and free == (1,)

        # Simulate ObserveCandidates returning a GPU task -> Proposal carries gpu_context.
        bk = BindingKey(ident.runtime_id, kernel.ProjectId("proj-1"), kernel.Incarnation("gen-1"))
        st.bindings[bk] = BindingRuntimeState(
            binding=machine.ProjectBinding(
                project_id=kernel.ProjectId("proj-1"),
                shared_root=str(tmp_path / "shared"),
                machine_name=kernel.MachineName("box1"),
                enabled=True,
                binding_generation=kernel.Incarnation("gen-1"),
                runtime_id=ident.runtime_id,
                runtime_root=str(rt),
            )
        )
        cand_meta = json.dumps(
            {
                "task_rev": 1,
                "lane": "gpu",
                "admission_role": "primary",
                "requested_gpus": 1,
                "requested_cpus": 0,
            }
        )
        dispatch._on_observe_candidates(
            PortEvent(
                request_id=kernel.RequestId("3" * 32),
                tx_id=kernel.TxId("4" * 32),
                binding_key=bk,
                operation_kind=OperationKind.OBSERVE_CANDIDATES,
                executor_epoch=kernel.Epoch(1),
                registry_revision=kernel.Revision(1),
                authority_status=kernel.AuthorityStatus.CURRENT,
                effect_status=kernel.EffectStatus.PROVEN_NO_EFFECT,
                reason=None,
                worker_slot=0,
                latency_ms=1.0,
                payload=ObserveCandidatesResponsePayload(
                    round_id=kernel.OperationId("rnd-1"),
                    verdict=kernel.ProofVerdict.VERIFIED,
                    candidate_task_ids=(kernel.TaskId("222222222221"),),
                    candidate_entries={"222222222221": cand_meta},
                ),
            ),
            None,  # type: ignore[arg-type]
            16.0,
        )
        reqs = [p.reserve_request for p in dispatch._claims]
        assert len(reqs) == 1
        assert reqs[0].gpu_context == gpu_ctx

        # Now remove GPU 1 from policy BEFORE reservation commits -> ledger rejects removed GPU!
        ledger.set_gpu_policy(
            (0,),
            mode="explicit",
            expected_revision=kernel.ExpectedRevision(pol_rec.revision),
            now_iso=_NOW_UTC,
            blocking=True,
        )
        res_removed = ledger.reserve_provisional(
            reqs[0],
            capabilities=kernel.PrincipalCapabilities.MUTATE_CAPACITY,
            blocking=True,
        )
        assert isinstance(res_removed, machine.ReserveRejected)
        assert res_removed.reason.code == "gpu_not_visible"
    finally:
        reactor.close()


# ---------------------------------------------------------------------------
# A1 #8: Group GPU usage (claim_machine + multi-page + fail closed)
# ---------------------------------------------------------------------------


def _obs_row(tid: str, *, claim_machine: str | None, group_name: str | None, gpus: int) -> Any:
    return SimpleNamespace(
        task_id=tid,
        group_name=group_name,
        phase="running",
        paused=False,
        lane="gpu",
        claim_machine=claim_machine,
        requested_gpus=gpus,
    )


def test_a1_8_group_gpu_usage_paginates_and_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store, mach, _ = _init_project(tmp_path / "shared")
    ctx = _call_ctx(store, mach)

    page1_rows = tuple(_obs_row(f"t-{i:04d}", claim_machine="box1", group_name="grp-a", gpus=1) for i in range(512))
    page2_rows = (_obs_row("t-0512", claim_machine="box1", group_name="grp-b", gpus=2),)

    class _FakeStore:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def list_tasks(self, *, phase: str | None = None, page_size: int = 50, cursor: str | None = None) -> Any:
            if cursor is None:
                return SimpleNamespace(
                    items=page1_rows,
                    has_more=True,
                    next_cursor="page-2",
                    coverage=SimpleNamespace(state=_cov.CoverageState.VERIFIED),
                    proof_digest="same",
                )
            return SimpleNamespace(
                items=page2_rows,
                has_more=False,
                next_cursor=None,
                coverage=SimpleNamespace(state=_cov.CoverageState.VERIFIED),
                proof_digest="same",
            )

    monkeypatch.setattr(worker_entry._pj, "ObservationIndex", lambda *a, **kw: object())
    monkeypatch.setattr(worker_entry._pj, "ObservationQueryStore", _FakeStore)
    usage, known = worker_entry._compute_machine_group_gpu_usage(ctx)
    assert known is True
    assert usage == {kernel.GroupName("grp-a"): 512, kernel.GroupName("grp-b"): 2}

    class ChangedPage(_FakeStore):
        def list_tasks(self, **kwargs: Any) -> Any:
            result = super().list_tasks(**kwargs)
            if kwargs["cursor"]:
                result.proof_digest = "changed"
            return result

    monkeypatch.setattr(worker_entry._pj, "ObservationQueryStore", ChangedPage)
    assert worker_entry._compute_machine_group_gpu_usage(ctx) == ({}, False)

    # Partial coverage -> group_usage_known=False.
    class _PartialStore:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def list_tasks(self, **kwargs: Any) -> Any:
            return SimpleNamespace(
                items=page2_rows,
                has_more=False,
                next_cursor=None,
                coverage=SimpleNamespace(state=_cov.CoverageState.PARTIAL),
            )

    monkeypatch.setattr(worker_entry._pj, "ObservationQueryStore", _PartialStore)
    usage2, known2 = worker_entry._compute_machine_group_gpu_usage(ctx)
    assert known2 is False and usage2 == {}

    # StorageError -> group_usage_known=False.
    class _ErrorStore:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def list_tasks(self, **kwargs: Any) -> Any:
            raise StorageError("io_fail", "boom")

    monkeypatch.setattr(worker_entry._pj, "ObservationQueryStore", _ErrorStore)
    usage3, known3 = worker_entry._compute_machine_group_gpu_usage(ctx)
    assert known3 is False and usage3 == {}


# ---------------------------------------------------------------------------
# A1 #9: Gather admission evidence on CommitClaimRequest
# ---------------------------------------------------------------------------


def test_a1_9_gather_competitor_admitted_when_surplus_gpus_exist(tmp_path: Path) -> None:
    store, mach, cli_actor = _init_project(tmp_path / "shared")
    ctx = _call_ctx(store, mach)
    actor = ctx.actor

    # Group with 2-GPU gather target and 1-GPU competitor; machine has 3 GPUs (surplus = 1).
    sub_g = submission.submit_tasks(
        SubmissionRequest(
            items=(
                SubmissionItemInput(
                    command=("echo", "g"),
                    working_directory=str(tmp_path),
                    lane=kernel.Lane.GPU,
                    requested_gpus=2,
                    placement=kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(mach,)),
                ),
            ),
            target_group=kernel.GroupName("grp-g"),
            create_group=True,
        ),
        shared_root=store.layout.shared_root,
        actor=cli_actor,
    )
    sub_c = submission.submit_tasks(
        SubmissionRequest(
            items=(
                SubmissionItemInput(
                    command=("echo", "c"),
                    working_directory=str(tmp_path),
                    lane=kernel.Lane.GPU,
                    requested_gpus=1,
                    placement=kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(mach,)),
                ),
            ),
            target_group=kernel.GroupName("grp-c"),
            create_group=True,
        ),
        shared_root=store.layout.shared_root,
        actor=cli_actor,
    )
    t_gather = kernel.TaskId(sub_g.task_ids[0])
    t_comp = kernel.TaskId(sub_c.task_ids[0])
    sink = ProjectionSinkImpl(store, default_actor=actor, storage=DurableStore(), locks=store.locks)
    arm_res = store._services().gather_store.arm_gather(
        project.ArmGatherRequest(
            machine_name=mach,
            task_id=t_gather,
            gather_id=kernel.GatherId("gth-1"),
        ),
        actor=cli_actor,
    )
    sink.on_committed_events(arm_res.events)
    rec_res = store.reconcile_gather_slot(mach, now_utc=datetime.now(timezone.utc), actor=actor)
    sink.on_committed_events(rec_res.events)

    # Snapshot already reflects provisional reservation of GPU 0 for t-comp (2 GPUs still free).
    worker_entry._handle_machine_snapshot(
        ctx,
        _envelope(
            PublishMachineSnapshotRequestPayload(
                machine_name=mach,
                instance_id=kernel.InstanceId("3" * 32),
                snapshot_seq=kernel.Revision(1),
                stop_snapshot=False,
                observed_at=_NOW_UTC,
                usable_gpu_count=3,
                free_gpu_count=2,
                usable_cpu_count=0,
                free_cpu_count=0,
                visible_gpu_ids=(0, 1, 2),
                reserved_gpu_ids=(0,),
                free_gpu_ids=(1, 2),
            ),
            ctx.binding_key,
            OperationKind.PUBLISH_MACHINE_SNAPSHOT,
        ),
        kernel.WorkBudget(kernel.WorkBudgetPolicy(), clock_ns=time.monotonic_ns),
    )

    mv = worker_entry._build_machine_view(ctx)
    assert mv is not None
    assert mv.capacity_known is True
    assert mv.group_usage_known is True

    res = worker_entry._handle_commit_claim(
        ctx,
        _envelope(
            CommitClaimRequestPayload(
                task_id=t_comp,
                acquisition_id=kernel.AcquisitionId("acq-comp"),
                machine_name=mach,
                lane="gpu",
                expected_task_rev=kernel.ExpectedRevision(kernel.Revision(1)),
                claim_digest=kernel.Digest("c" * 64),
                gpu_ids=(0,),
                cpu_count=0,
            ),
            ctx.binding_key,
            OperationKind.COMMIT_CLAIM,
        ),
        kernel.WorkBudget(kernel.WorkBudgetPolicy(), clock_ns=time.monotonic_ns),
    )
    assert res.effect_status is kernel.EffectStatus.COMMITTED


# ---------------------------------------------------------------------------
# A1 #13: Bound ready-queue continuation cursor
# ---------------------------------------------------------------------------


def test_a1_13_continuation_cursor_bounded_under_4096_bytes() -> None:
    scope = kernel.ScopeKey("obs:00")
    entry = _cov.ScopeVectorEntry(
        scope_key=scope,
        incarnation="inc-1",
        rev=1,
        covered_rev=1,
        pending_empty=False,
        view_root=None,
        view_root_digest=None,
        domain_meta_digest=kernel.Digest("a" * 64),
    )
    waiting = {kernel.TaskId(f"task0000{i:04d}") for i in range(350)}
    state = _ScanState(
        waiting_task_ids=waiting,
        pinned_prereq_entries={scope: entry},
        observed_prereq_entries={scope: entry},
        limit_blocked_group_usage={},
        budget_hit=True,
        last_key=(0, 2, 10, "task00000349"),
        page_hints={"proj-1/gpu": (1, 10, "task00000349")},
    )
    cont = state.continuation()
    assert cont is not None
    raw_bytes = canonical_json_bytes(cont, record_type="candidates_cursor")
    assert len(raw_bytes) <= MAX_CONTINUATION_BYTES
    assert cont["after_key"] == [0, 2, 10, "task00000349"]
    assert "pinned_prereq_versions" in cont

    encoded = worker_entry._encode_candidates_cursor(cont)
    assert encoded is not None
    decoded = worker_entry._decode_candidates_cursor(encoded)
    assert decoded is not None
    parsed = _parse_continuation(decoded)
    assert parsed[0] == (0, 2, 10, "task00000349")
    assert scope in parsed[5]

    # Oversized continuation must be rejected at both parse and encode/decode.
    oversized = {
        "after_key": [0, 2, 10, "task00000349"],
        "waiting_task_ids": sorted(tid.value for tid in waiting),
        "pinned_prereq_versions": {"obs:00": ["inc-1", 1]},
    }
    with pytest.raises(kernel.ValidationError):
        _parse_continuation(oversized)
    with pytest.raises(kernel.ValidationError):
        worker_entry._encode_candidates_cursor(oversized)
    with pytest.raises(kernel.ValidationError):
        worker_entry._decode_candidates_cursor(json.dumps(oversized))


# ---------------------------------------------------------------------------
# A1 #21: Mailbox eviction hook
# ---------------------------------------------------------------------------


def test_a1_21_mailbox_eviction_waits_for_pending_publication_then_forgets(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    setup_lifecycle.init_agent_runtime(rt, machine_name="box1", allow_volatile_for_test=True)
    paths = machine.MachinePaths(rt, allow_volatile_for_test=True)
    ident = machine.MachineIdentity(paths).load_readonly()
    assert ident is not None
    ledger = machine.CapacityLedger(paths)
    ledger.run_cold_start_census(blocking=True)
    ledger.set_cpu_lane_capacity(0, blocking=True)
    lane = LocalCommitLane(ledger)
    port = _FakePort()
    launcher = DetachedRunnerLauncher(start_reaper=False)
    sup = AttemptSupervisor(
        machine_root=rt,
        instance_id=kernel.InstanceId("2" * 32),
        capabilities=(
            kernel.PrincipalCapabilities.OBSERVE
            | kernel.PrincipalCapabilities.SPAWN_RUNNER
            | kernel.PrincipalCapabilities.MUTATE_CAPACITY
            | kernel.PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP
            | kernel.PrincipalCapabilities.CLEANUP_RECEIPT
        ),
        responsibilities=ledger,
        sync_sink=SimpleNamespace(),  # type: ignore[arg-type]
        launcher=launcher,
    )
    preg = ProgressMailboxReader(paths, startup_sequence=1)

    pid = kernel.ProjectId("proj-mb")
    tid = kernel.TaskId("taskmb000001")
    aid = kernel.AttemptId(tid, 1)
    mb_path = paths.attempt_evidence_dir(pid, aid) / "progress.mailbox.jsonl"
    mb_path.parent.mkdir(parents=True, exist_ok=True)
    mb_path.write_text(
        json.dumps(
            {
                "protocol_version": 3,
                "update_id": "u-mb-1",
                "local_seq": 1,
                "activity": {"stage": "train", "current": 1, "total": 10, "unit": "step", "message": None},
                "overall": {"current": 1, "total": 10, "unit": "step", "label": None},
                "metrics": {},
                "completeness": {"complete": True, "omitted_metrics": 0, "reasons": []},
            }
        ),
        encoding="utf-8",
    )

    st = ReactorState(
        runtime_id=ident.runtime_id,
        instance_id=kernel.InstanceId("2" * 32),
        startup_sequence=1,
        host_id=ident.host_id,
        boot_id=kernel.BootId("11111111-2222-3333-4444-555555555555"),
        pid=100,
        start_ticks=100,
        executor_epoch=kernel.Epoch(1),
        agent_mode="daemon",
        loop_interval_s=5.0,
        cold_census_complete=True,
        registry_revision=kernel.Revision(1),
    )
    dispatch = DispatchCoordinator(
        st,
        port,  # type: ignore[arg-type]
        lane,
        ledger=ledger,
        launcher=launcher,
        supervisor=sup,
        progress_reader=preg,
        clock_mono=lambda: 10.0,
        clock_utc_fn=lambda: _NOW_UTC,
    )
    live_ref = LiveAttemptRef(
        project_id=pid,
        task_id=tid,
        attempt_id=aid,
        fencing_token=kernel.FencingToken(1),
        mailbox_path=mb_path,
    )
    # Poll once -> mailbox tracks (pid, aid), buffered in _prog_buf.
    dispatch._poll_progress((live_ref,))
    assert (pid, aid) in preg._last_local_seq
    assert (pid, aid) in dispatch._prog_buf

    # Attempt retires via supervisor._unlink_local while sample is still buffered in _prog_buf -> must NOT evict yet!
    acq_id = kernel.AcquisitionId("acq-mb-1")
    sup._records[acq_id] = SimpleNamespace(  # type: ignore[assignment]
        identity=SimpleNamespace(project_id=pid, attempt_id=aid)
    )
    sup._unlink_local(acq_id)
    dispatch._poll_progress(())
    assert (pid, aid) in preg._last_local_seq

    # Drain _prog_buf -> next poll/evict forgets attempt cleanly.
    dispatch._prog_buf.clear()
    dispatch._poll_progress(())
    assert (pid, aid) not in preg._last_local_seq


# ---------------------------------------------------------------------------
# A1 #22: Preserve real GPU IDs & draining state in machine snapshots
# ---------------------------------------------------------------------------


def test_a1_22_snapshot_preserves_noncontiguous_gpu_ids_and_draining_state(tmp_path: Path) -> None:
    rt = tmp_path / "rt"
    setup_lifecycle.init_agent_runtime(rt, machine_name="box1", allow_volatile_for_test=True)
    paths = machine.MachinePaths(rt, allow_volatile_for_test=True)
    ident = machine.MachineIdentity(paths).load_readonly()
    assert ident is not None
    ledger = machine.CapacityLedger(paths)
    ledger.run_cold_start_census(blocking=True)
    ledger.set_cpu_lane_capacity(0, blocking=True)
    lane = LocalCommitLane(ledger)
    port = _FakePort()
    launcher = DetachedRunnerLauncher(start_reaper=False)

    gpu_view = machine.GpuPolicyView(
        mode="explicit",
        source="persisted",
        revision=kernel.Revision(3),
        policy_fingerprint=kernel.Digest("d" * 64),
        configured_gpu_ids=(5,),
        discovered_gpu_ids=(2, 5),
        visible_gpu_ids=(5,),
        undiscovered_configured_gpu_ids=(),
        reserved_gpu_ids=(2,),
        unreserved_gpu_ids=(5,),
        draining_gpu_ids=(2,),
        discovery_status="available",
        visible_status="available",
    )
    probe_snap = GpuProbeSnapshot(
        status="available",
        observed_mono=10.0,
        observed_at=_NOW_UTC,
        visible_gpu_ids=(5,),
        draining_gpu_ids=(2,),
        external_busy_gpu_ids=(),
        idle_excluded_gpu_ids=(),
        external_vram_policy="prefer-clean",
        policy_revision=kernel.Revision(3),
        gpu_view=gpu_view,
    )
    st = ReactorState(
        runtime_id=ident.runtime_id,
        instance_id=kernel.InstanceId("2" * 32),
        startup_sequence=1,
        host_id=ident.host_id,
        boot_id=kernel.BootId("11111111-2222-3333-4444-555555555555"),
        pid=100,
        start_ticks=100,
        executor_epoch=kernel.Epoch(1),
        agent_mode="daemon",
        loop_interval_s=5.0,
        cold_census_complete=True,
        registry_revision=kernel.Revision(1),
        gpu_probe=probe_snap,
    )
    bk = BindingKey(ident.runtime_id, kernel.ProjectId("proj-snap"), kernel.Incarnation("gen-1"))
    st.bindings[bk] = BindingRuntimeState(
        binding=machine.ProjectBinding(
            project_id=kernel.ProjectId("proj-snap"),
            shared_root=str(tmp_path / "shared"),
            machine_name=kernel.MachineName("box1"),
            enabled=True,
            binding_generation=kernel.Incarnation("gen-1"),
            runtime_id=ident.runtime_id,
            runtime_root=str(rt),
        )
    )
    dispatch = DispatchCoordinator(
        st,
        port,  # type: ignore[arg-type]
        lane,
        ledger=ledger,
        launcher=launcher,
        runtime_root=rt,
        runner_argv_builder=lambda *a, **kw: ("true",),
        clock_mono=lambda: 10.0,
        clock_utc_fn=lambda: _NOW_UTC,
    )
    usable, free, _, _, drain_active = dispatch._local_capacity_snapshot()
    assert usable == (5,)
    assert free == (5,)
    assert drain_active is True

    dispatch.run_tick(now_mono=10.1, enable_renewals=False, enable_snapshots=True)
    snap_reqs = [r for r in port.submitted if r.operation_kind is OperationKind.PUBLISH_MACHINE_SNAPSHOT]
    assert len(snap_reqs) == 1
    pl = snap_reqs[0].payload
    assert isinstance(pl, PublishMachineSnapshotRequestPayload)
    assert pl.drain_active is True
    assert pl.visible_gpu_ids == (5,)
    assert pl.draining_gpu_ids == (2,)
    assert pl.free_gpu_ids == (5,)
    assert pl.gpu_policy_revision == kernel.Revision(3)
    assert pl.gpu_policy_source == "persisted"
    assert pl.gpu_discovery_status == "available"

    # Persist via worker._handle_machine_snapshot and verify _build_machine_view + groups._machine_caps.
    store, mach, _ = _init_project(tmp_path / "shared")
    ctx = _call_ctx(store, mach, proj_id="proj-snap")
    worker_entry._handle_machine_snapshot(
        ctx,
        _envelope(replace(pl, machine_name=mach), ctx.binding_key, OperationKind.PUBLISH_MACHINE_SNAPSHOT),
        kernel.WorkBudget(kernel.WorkBudgetPolicy(), clock_ns=time.monotonic_ns),
    )
    mv = worker_entry._build_machine_view(ctx)
    assert mv is not None
    assert mv.visible_gpus == (5,)
    assert mv.draining_gpus == (2,)
    assert mv.unreserved_gpu_capacity == 1

    summary = store.reader.read_machine_state(mach, "summary")
    vis, raw_u, _ = _machine_caps(summary)
    assert vis == (5,)
    assert raw_u == 1


def test_r1_7_unknown_external_vram_policy_falls_back_to_ignore(tmp_path: Path) -> None:
    store, mach, _ = _init_project(tmp_path / "shared")
    ctx = _call_ctx(store, mach, proj_id="proj-audit")
    bad_snap = {
        "machine_name": mach.value,
        "usable_gpu_count": 1,
        "free_gpu_count": 1,
        "usable_cpu_count": 2,
        "free_cpu_count": 2,
        "drain_active": False,
        "external_vram_policy": "unknown-future-policy",
    }
    DurableStore().atomic_replace_json(store.layout.machine_state_file(mach, "summary"), bad_snap)
    mv = worker_entry._build_machine_view(ctx)
    assert mv is not None
    assert mv.external_vram_policy is kernel.ExternalVramPolicy.IGNORE


def test_decode_machine_summary_details_worker_parity_and_bounds(tmp_path: Path) -> None:
    store, mach, _ = _init_project(tmp_path / "shared")
    ctx = _call_ctx(store, mach, proj_id="proj-decode")

    # Count-only GPU fallback sets has_reserved and respects max_gpu_count bound.
    count_only = {
        "usable_gpu_count": 3,
        "free_gpu_count": 1,
        "free_cpu_count": 6,
        "drain_active": False,
    }
    decoded = project.decode_machine_summary_details(mach, count_only, max_gpu_count=kernel.MAX_GPU_INDEX + 1)
    assert decoded is not None
    assert decoded.usable_gpu_count == 3
    assert decoded.free_gpu_count == 1
    assert decoded.has_reserved is True
    assert decoded.machine_view.visible_gpus == (0, 1, 2)
    assert decoded.machine_view.reserved_gpus == (0, 1)
    assert decoded.machine_view.group_usage_known is False

    # Oversized count-only payload rejected when max_gpu_count is set.
    oversized = dict(count_only, usable_gpu_count=kernel.MAX_GPU_INDEX + 2)
    assert project.decode_machine_summary_details(mach, oversized, max_gpu_count=kernel.MAX_GPU_INDEX + 1) is None

    # Non-sequence visible_gpu_ids returns None instead of TypeError.
    non_seq = dict(count_only, visible_gpu_ids=42)
    assert project.decode_machine_summary_details(mach, non_seq) is None

    # Invalid GPU IDs still propagate ValidationError to preserve worker semantics.
    bad_gpu_ids = dict(count_only, visible_gpu_ids=[0, -1])
    DurableStore().atomic_replace_json(store.layout.machine_state_file(mach, "summary"), bad_gpu_ids)
    with pytest.raises(kernel.ValidationError):
        worker_entry._build_machine_view(ctx)
