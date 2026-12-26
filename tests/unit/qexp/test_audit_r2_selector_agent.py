"""Focused Round-2 runtime audit regression suite for selector, probes, working set, dispatch, and reactor.

Covers RT #1, #2, #4, #6, #9, #11, #16, #18, #19, #20.
"""

from __future__ import annotations

import secrets
import time
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp import kernel, machine, project
from qqtools.plugins.qexp.agent.dispatch import ClaimProposal, DispatchCoordinator, _PortMeta, _SnapTrack
from qqtools.plugins.qexp.agent.local_lanes import LocalCommitLane
from qqtools.plugins.qexp.agent.local_probes import GpuProbeSnapshot
from qqtools.plugins.qexp.agent.reactor import AgentReactor
from qqtools.plugins.qexp.agent.state import BindingRuntimeState, ProjectBinding, QuiescenceLane, ReactorState
from qqtools.plugins.qexp.agent.working_set import HandoffFenceSnapshot, WorkingSetManager
from qqtools.plugins.qexp.execution.launcher import DetachedRunnerLauncher
from qqtools.plugins.qexp.execution.ports import ExecutionQuiescenceSummary
from qqtools.plugins.qexp.isolation import (
    AdvanceObligationStepResponsePayload,
    BindingKey,
    CommitClaimRequestPayload,
    LocalCleanupIntent,
    ObserveScopeStateResponsePayload,
    OperationKind,
    PortEvent,
    PortRequest,
    PublishMachineSnapshotRequestPayload,
    ReconcileTxResponsePayload,
    SubmitReceipt,
)
from qqtools.plugins.qexp.projections.coverage import CoverageVerifier, MonotonicDelta
from qqtools.plugins.qexp.projections.observation.index import ObservationIndex
from qqtools.plugins.qexp.projections.observation.layout import ObservationRow
from qqtools.plugins.qexp.projections.ready.index import ReadyIndex
from qqtools.plugins.qexp.projections.ready.selector import MAX_CONTINUATION_BYTES, QueueEngine
from qqtools.plugins.qexp.storage import CellReadEmpty, DurableStore, canonical_json_bytes, canonical_json_digest

_NOW_UTC = "2026-12-24T04:00:00Z"
_NOW_DT = datetime(2026, 12, 24, 4, 0, tzinfo=timezone.utc)


def _tid(seed: int) -> kernel.TaskId:
    return kernel.TaskId.from_entropy(seed.to_bytes(8, "big"))


class _FakeSupervisor:
    def __init__(self, *, quiescent: bool = True) -> None:
        self.is_startup_complete = True
        self.admission_backpressure = False
        self.quiescent = quiescent

    def quiescence_summary(self, *, project_id: kernel.ProjectId | None = None) -> ExecutionQuiescenceSummary:
        return ExecutionQuiescenceSummary(
            quiescent=self.quiescent,
            total_records=0,
            hot_count=0,
            exit_awaiting_shared_count=0,
            shared_settled_count=0,
            cleanup_receipt_issued_count=0,
            pending_handoff_count=0,
        )

    def preauth_resumable_claims(self) -> tuple[Any, ...]:
        return ()

    def step(self, *_args: Any, **_kwargs: Any) -> Any:
        return None

    def drain_retired_attempt_keys(self) -> tuple[Any, ...]:
        return ()

    def active_live_attempt_refs(self) -> tuple[Any, ...]:
        return ()


class _FakePort:
    def __init__(self) -> None:
        self.submitted: list[PortRequest[Any]] = []
        self.events: list[PortEvent[Any]] = []

    @property
    def current_epoch(self) -> kernel.Epoch:
        return kernel.Epoch(1)

    def submit(self, request: PortRequest[Any], *, now_mono: float | None = None) -> SubmitReceipt:
        self.submitted.append(request)
        return SubmitReceipt(request.request_id, kernel.OperationId(f"op-{len(self.submitted)}"), 1)

    def drain_events(self, *, max_items: int = 64) -> tuple[PortEvent[Any], ...]:
        out = tuple(self.events[:max_items])
        del self.events[:max_items]
        return out

    def in_flight_bindings(self) -> frozenset[BindingKey]:
        return frozenset()

    def has_unfinished_work(self) -> bool:
        return False

    def close(self) -> None:
        return None


def _mk_agent_env(
    tmp_path: Path, *, available_gpus: tuple[int, ...] | None = (0,)
) -> tuple[
    machine.CapacityLedger,
    ReactorState,
    BindingKey,
    WorkingSetManager,
    _FakePort,
    DispatchCoordinator,
    AgentReactor,
]:
    paths = machine.MachinePaths(tmp_path / "runtime", allow_volatile_for_test=True)
    paths.ensure_layout()
    ident = machine.MachineIdentity(paths).load_or_initialize()
    machine.AgentLifecycleStore(paths).initialize_fresh(
        runtime_id=ident.runtime_id, registry_revision=kernel.Revision(1), now_iso=_NOW_UTC
    )
    caps = (
        kernel.PrincipalCapabilities.MUTATE_CAPACITY
        | kernel.PrincipalCapabilities.SPAWN_RUNNER
        | kernel.PrincipalCapabilities.SEND_SIGNAL
        | kernel.PrincipalCapabilities.CLEANUP_RECEIPT
        | kernel.PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP
    )
    ledger = machine.CapacityLedger(paths, runtime_id=ident.runtime_id, runtime_generation=1)
    ledger.initialize_preemptible_lease_slot(runtime_generation=1, capabilities=caps, blocking=True)
    ledger.run_cold_start_census(blocking=True)
    proj_root = tmp_path / "proj"
    proj_root.mkdir(parents=True, exist_ok=True)
    binding = ProjectBinding(
        project_id=kernel.ProjectId("p1"),
        shared_root=str(proj_root),
        machine_name=kernel.MachineName("m1"),
        enabled=True,
        binding_generation=kernel.Incarnation(f"{1:032x}"),
        runtime_id=ident.runtime_id,
        runtime_root=str(tmp_path / "runtime"),
    )
    bk = BindingKey(binding.runtime_id, binding.project_id, binding.binding_generation)
    st = ReactorState(
        runtime_id=binding.runtime_id,
        instance_id=kernel.InstanceId("a1b2c3d4e5f60718293a4b5c6d7e8f90"),
        executor_epoch=kernel.Epoch(1),
        startup_sequence=1,
        host_id=kernel.HostId("host-1"),
        boot_id=kernel.BootId("550e8400-e29b-41d4-a716-446655440000"),
        pid=1234,
        start_ticks=100,
        registry_revision=kernel.Revision(1),
        local_wake_turn=1,
        agent_mode="on_demand",
        loop_interval_s=5.0,
        cold_census_complete=True,
    )
    st.bindings[bk] = BindingRuntimeState(
        binding=binding,
        validated_registry_rev=kernel.Revision(1),
        local_wake_turn=1,
        scope_vector_digest=kernel.Digest("a" * 64),
        initially_reconciled=True,
    )
    ws = WorkingSetManager(state=st)
    port = _FakePort()
    lane = LocalCommitLane(ledger)
    launcher = DetachedRunnerLauncher()
    dispatch = DispatchCoordinator(
        st,
        port,
        lane,
        ledger=ledger,
        machine_name=kernel.MachineName("m1"),
        available_gpus=available_gpus,
        launcher=launcher,
        runner_argv_builder=lambda _ticket: ("python", "-c", "pass"),
        runtime_root=tmp_path / "runtime",
    )
    reactor = AgentReactor(
        st,
        port,
        lane,
        dispatch,
        working_set=ws,
        supervisor=None,
        clock_mono=lambda: 100.0,
        clock_wall=lambda: 1_766_365_200.0,
    )
    return ledger, st, bk, ws, port, dispatch, reactor


def _actor(principal: kernel.PrincipalKind = kernel.PrincipalKind.LIVE_AGENT) -> kernel.VerifiedActor:
    caps = kernel.effective_capabilities(principal)
    needs_claim = kernel.PrincipalCapabilities.CLAIM_AND_RENEW in caps
    return kernel.VerifiedActor(
        principal=principal,
        machine_name=kernel.MachineName("m1"),
        capabilities=caps,
        runtime_id=kernel.RuntimeId("d" * 64) if needs_claim else None,
        executor_epoch=kernel.Epoch(1) if needs_claim else None,
        registration_generation=kernel.Incarnation("reg-gen-1") if needs_claim else None,
    )


class _ReadyEnv:
    def __init__(self, tmp_path: Path) -> None:
        self.pid = kernel.ProjectId("p1")
        self.m1 = kernel.MachineName("m1")
        self.store = DurableStore()
        self.root = tmp_path / "shared" / ".qexp"
        self.proj = project.ProjectStore(self.root, storage=self.store)
        self.proj.initialize_project(actor=_actor(), project_id=self.pid, updated_at=_NOW_DT)
        self.layout = self.proj.layout
        self.locks = self.proj.locks
        self.fences = project.ScopeFenceStore(self.layout, project_id=self.pid, storage=self.store, locks=self.locks)
        self.tasks = project.TaskCellStore(self.layout, storage=self.store, locks=self.locks)
        self.groups = project.GroupCellStore(self.layout, storage=self.store, locks=self.locks)
        self.ptx = project.ProjectTx(
            self.layout,
            project_id=self.pid,
            storage=self.store,
            locks=self.locks,
            scope_fences=self.fences,
        )
        self.ready = ReadyIndex(
            self.layout, project_id=self.pid, storage=self.store, locks=self.locks, project_store=self.proj
        )
        self.obs_idx = ObservationIndex(
            self.layout, project_id=self.pid, storage=self.store, locks=self.locks, project_store=self.proj
        )
        self.verifier = CoverageVerifier(
            self.layout, project_id=self.pid, reader=self.proj.reader, storage=self.store, locks=self.locks.hierarchy
        )
        self.engine = QueueEngine(
            self.ready,
            verifier=self.verifier,
            reader=self.proj.reader,
            storage=self.store,
            locks=self.locks,
        )
        self.init_clean_scope(kernel.ScopeKey("ready:catalog"), "cat-init")
        for idx in range(project.OBSERVATION_SHARD_COUNT):
            self.init_clean_scope(kernel.ScopeKey(f"obs:{idx:02x}"), f"obs-init-{idx:02x}")

    def init_clean_scope(self, scope: kernel.ScopeKey, tx: str) -> None:
        with self.locks.shared(self.locks.schema_key()):
            with self.locks.exclusive(self.locks.scope_key(scope)):
                cur = self.proj.reader.read_scope_fence(scope, ensure_durable=True)
                exp = kernel.ExpectedRevision(kernel.Revision(0) if cur is None else cur.rev)
                next_rev = 1 if cur is None else cur.rev.value + 1
                inc = cur.scope_incarnation if cur is not None else kernel.Incarnation(f"inc-{tx}")
                self.proj.commit_scope_rebuild(
                    project.CommitScopeRebuildRequest(
                        scope_key=scope,
                        expected_rev=exp,
                        tx_id=kernel.TxId(tx),
                        covered_rev=next_rev,
                        scope_incarnation=inc,
                        updated_at=_NOW_DT,
                    ),
                    actor=_actor(),
                )

    def clean_scope(self, scope: kernel.ScopeKey, tx: str) -> None:
        cur = self.proj.reader.read_scope_fence(scope, ensure_durable=True)
        if cur is None:
            self.init_clean_scope(scope, tx)
            return
        with self.locks.shared(self.locks.schema_key()):
            with self.locks.exclusive(self.locks.scope_key(scope)):
                cur = self.proj.reader.read_scope_fence(scope, ensure_durable=True)
                assert cur is not None
                self.proj.commit_scope_rebuild(
                    project.CommitScopeRebuildRequest(
                        scope_key=scope,
                        expected_rev=kernel.ExpectedRevision(cur.rev),
                        tx_id=kernel.TxId(tx),
                        covered_rev=cur.rev.value + 1,
                        scope_incarnation=cur.scope_incarnation,
                        clear_tx_ids=tuple(it.tx_id for it in cur.pending.values()),
                        view_root=cur.view_root,
                        view_root_digest=cur.view_root_digest,
                        updated_at=_NOW_DT,
                    ),
                    actor=_actor(),
                )

    def clean_all_obs_and_catalog(self, tag: str) -> None:
        self.clean_scope(kernel.ScopeKey("ready:catalog"), f"cat-{tag}")
        for idx in range(project.OBSERVATION_SHARD_COUNT):
            sk = kernel.ScopeKey(f"obs:{idx:02x}")
            cur = self.proj.reader.read_scope_fence(sk, ensure_durable=True)
            if cur is not None and not (cur.pending_empty and cur.covered_rev == cur.rev.value):
                self.clean_scope(sk, f"obs-{idx:02x}-{tag}")

    def put_group(self, name: kernel.GroupName, *, role: str = "primary", gpu_limit: int | None = None) -> None:
        workers = {self.m1.value: project.GroupWorkerEntry("active", role, gpu_limit, 0)}
        with self.locks.shared(self.locks.schema_key()):
            with self.locks.exclusive(self.locks.group_key(name)):
                cell = self.groups.cell(name)
                cur = cell.read_latest(ensure_durable=True)
                exp_rev = 0 if isinstance(cur, CellReadEmpty) else cur.snapshot.rev
                target_rev = exp_rev + 1
                payload = self.groups.prepare_group_write(
                    group_name=name,
                    tx_id=kernel.TxId(f"grp-{name.value}-{target_rev}"),
                    dispatch_state="active",
                    worker_set=workers,
                    next_seq=2,
                    updated_at=_NOW_DT,
                    actor=_actor(kernel.PrincipalKind.CLI),
                )
                cell.cas_publish(
                    exp_rev,
                    payload,
                    tx_id=f"grp-{name.value}-{target_rev}",
                    commit_nonce=secrets.token_hex(16),
                    causal_chain_verifier=lambda hr, _t, n: cell.verify_hash_chain_membership(hr, target_rev, n),
                )
                scope = kernel.ScopeKey(f"ready:group.{name.value}")
        if self.proj.reader.read_scope_fence(scope, ensure_durable=True) is None:
            self.init_clean_scope(scope, f"init-{name.value}")

    def put_task(
        self,
        tid: kernel.TaskId,
        *,
        lane: kernel.Lane = kernel.Lane.GPU,
        gpus: int | None = 1,
        cpus: int | None = None,
        rank: int = 0,
        group: kernel.GroupName | None = None,
        deps: Sequence[kernel.TaskId] = (),
        phase: str = "queued",
    ) -> project.TaskAggregate:
        placement = (
            kernel.TaskPlacement(mode=kernel.PlacementMode.GROUP)
            if group is not None
            else kernel.TaskPlacement(mode=kernel.PlacementMode.MACHINES, machines=(self.m1,))
        )
        agg = project.TaskAggregate(
            task_id=tid,
            name=f"task-{tid.value}",
            group_name=group,
            phase=phase,  # type: ignore[arg-type]
            placement=placement,
            spec_ref=project.TaskSpecRef(
                lane=lane,
                requested_gpus=gpus if lane is kernel.Lane.GPU else 0,
                requested_cpus=None if lane is kernel.Lane.GPU else cpus,
                working_directory="/tmp/work",
                spec_digest=kernel.Digest(canonical_json_digest({"id": tid.value})),
                inline_spec={"cmd": ["echo", tid.value]},
            ),
            actor=project.TaskActor(principal=kernel.PrincipalKind.CLI, machine_name=self.m1),
            scheduling=project.TaskSchedulingState(
                ready_generation=1,
                queue_rank=rank,
                paused=False,
                paused_at=None,
            ),
            depends_on_task_ids=tuple(sorted(deps)),
            phase_changed_at=_NOW_UTC,
            created_at=_NOW_UTC,
            updated_at=_NOW_UTC,
        )
        cur = self.proj.reader.read_task(tid, ensure_durable=True)
        rev = kernel.Revision(0) if cur is None or cur.rev is None else cur.rev
        tx_id = kernel.TxId(f"put-{tid.value}-{rev.value + 1}")
        res = self.tasks.publish_task_via_tx(
            self.ptx,
            tid,
            expected_rev=kernel.ExpectedRevision(rev),
            tx_id=tx_id,
            build_update=lambda _c: (agg, lambda: None, ()),
            actor=_actor(kernel.PrincipalKind.CLI),
            updated_at=_NOW_UTC,
        )
        assert res.task is not None
        return res.task

    def publish_obs(self, tasks: Sequence[project.TaskAggregate], tag: str) -> None:
        for t in tasks:
            sk = project.observation_shard_scope_key(t.task_id)
            tx = kernel.TxId(f"obs-pub-{t.task_id.value}-{tag}")
            touch = project.ScopeTouch(
                sk,
                "task",
                t.task_id.value,
                t.rev.value,
                "upsert",
                kernel.TxSubjectKind.TASK_WORKLOAD_MUTATION,  # type: ignore[union-attr]
            )
            self.proj.bump_scope_fences(project.BumpScopeFencesRequest((touch,), tx, _NOW_DT), actor=_actor())
            row = ObservationRow(
                task_id=t.task_id.value,
                source_task_rev=t.rev.value,  # type: ignore[union-attr]
                tombstone_bit=0,
                submission_op_id=None,
                name=t.name,
                group_name=None if t.group_name is None else t.group_name.value,
                phase=t.phase,
                paused=t.scheduling.paused,
                phase_changed_at=t.phase_changed_at,
                lane=t.spec_ref.lane.value,
                requested_gpus=t.spec_ref.requested_gpus,
                requested_cpus=t.spec_ref.requested_cpus,
                queue_rank=t.scheduling.queue_rank,
                claim_machine=None,
                current_attempt_id=None,
                created_at=t.created_at,
            )
            delta = MonotonicDelta(tx, t.task_id.value, (row.source_task_rev, 0), "upsert", 0, row.to_dict())
            assert self.obs_idx.apply_task_deltas(sk, tx, (delta,), actor=_actor()) == "published"

    def rebuild_owners(self, scopes: Sequence[kernel.ScopeKey]) -> None:
        for sk in scopes:
            self.ready.rebuild_owner(sk, actor=_actor(), updated_at=_NOW_DT)


# ---------------------------------------------------------------------------
# RT #1: Unavailable GPU discovery must not disable CPU dispatch
# ---------------------------------------------------------------------------


def test_rt1_unavailable_gpu_discovery_allows_cpu_selection(tmp_path: Path) -> None:
    env = _ReadyEnv(tmp_path)
    t1 = _tid(1)
    env.put_task(t1, lane=kernel.Lane.CPU, cpus=2, rank=0)
    scope = kernel.ScopeKey("ready:machine.m1")
    env.init_clean_scope(scope, "init-m1")
    env.rebuild_owners([scope])
    env.clean_all_obs_and_catalog("c1")

    mv = kernel.MachineView(
        machine_name=kernel.MachineName("m1"),
        visible_gpus=(),
        unreserved_gpu_capacity=0,
        unreserved_cpu_capacity=4,
        capacity_known=True,
        gpu_capacity_known=False,
    )
    assert mv.is_lane_capacity_known("cpu") is True
    assert mv.is_lane_capacity_known("gpu") is False

    cpu_ctx = kernel.SelectionContext(
        kernel.MachineName("m1"),
        kernel.Lane.CPU,
        kernel.AdmissionRole.PRIMARY,
        None,
        4,
        {},
    )
    cpu_res = env.engine.select_next(cpu_ctx, mv)
    assert isinstance(cpu_res.outcome, kernel.Selected)
    assert cpu_res.outcome.candidate.task_id == t1

    gpu_ctx = kernel.SelectionContext(
        kernel.MachineName("m1"),
        kernel.Lane.GPU,
        kernel.AdmissionRole.PRIMARY,
        None,
        1,
        {},
    )
    gpu_res = env.engine.select_next(gpu_ctx, mv)
    assert isinstance(gpu_res.outcome, kernel.Unresolved)


def test_rt1_dispatch_available_gpus_override_reports_ok_discovery_status(tmp_path: Path) -> None:
    _ledger, st, bk, _ws, _port, dispatch, _reactor = _mk_agent_env(tmp_path, available_gpus=(0,))
    st.gpu_probe = None
    dispatch._snaps[bk] = _SnapTrack()
    intents = dispatch._snap_intents(100.0, frozenset())
    assert len(intents) == 1
    pl = intents[0][1].payload
    assert isinstance(pl, PublishMachineSnapshotRequestPayload)
    assert pl.gpu_discovery_status == "ok"
    assert pl.visible_gpu_ids == (0,)


# ---------------------------------------------------------------------------
# RT #2: Borrow candidates retained while primary proof pending; primary_demand never marks quiescent
# ---------------------------------------------------------------------------


def test_rt2_borrow_proposal_retained_until_primary_proof_arrives(tmp_path: Path) -> None:
    _ledger, st, bk, _ws, port, dispatch, reactor = _mk_agent_env(tmp_path, available_gpus=(0,))
    entry = st.bindings[bk]
    entry.primary_emptiness_proof = None

    rr = machine.ProvisionalReserveRequest(
        project_id=bk.project_id,
        shared_root=Path(entry.binding.shared_root),
        machine_name=kernel.MachineName("m1"),
        binding_generation=bk.binding_gen,
        task_id=_tid(2),
        group_name=None,
        lane="gpu",
        gpu_ids=(0,),
        cpu_slots=None,
        admission_role="borrow",
        admitted_as_borrow=True,
        gpu_limit_gpus=None,
        group_worker_set_epoch=None,
        worker_state_epoch=None,
        expected_registry_revision=kernel.Revision(1),
    )
    prop = ClaimProposal(
        binding_key=bk,
        reserve_request=rr,
        expected_task_rev=kernel.ExpectedRevision(kernel.Revision(1)),
        claim_digest=kernel.Digest("b" * 64),
    )
    dispatch.queue_claim_proposal(prop)

    # Proof still pending -> proposal MUST remain queued, not discarded.
    errs: list[str] = []
    dispatch._drain_claim_queues(100.0, errs)
    assert len(dispatch._claims) == 1
    assert len(dispatch._reserves) == 0

    # Primary-only emptiness probe with quiescent=True MUST NOT mark scheduler quiescent.
    from qqtools.plugins.qexp.isolation import ObserveScopeStateRequestPayload

    obs_req = dispatch._mk_req(
        bk, OperationKind.OBSERVE_SCOPE_STATE, ObserveScopeStateRequestPayload("primary_demand", scope_keys=("gpu",))
    )
    event = PortEvent(
        request_id=obs_req.request_id,
        binding_key=bk,
        operation_kind=OperationKind.OBSERVE_SCOPE_STATE,
        tx_id=obs_req.tx_id,
        authority_status=kernel.AuthorityStatus.CURRENT,
        effect_status=kernel.EffectStatus.COMMITTED,
        executor_epoch=kernel.Epoch(1),
        registry_revision=kernel.Revision(1),
        reason=None,
        worker_slot=0,
        latency_ms=1.0,
        payload=ObserveScopeStateResponsePayload(
            scope_kind="primary_demand",
            verdict=kernel.ProofVerdict.VERIFIED,
            scope_vector_digest=entry.scope_vector_digest,
            has_demand=False,
            quiescent=True,
        ),
    )
    # Only an outstanding lane-specific response can authorize borrowing.
    reactor._observe_ws(event, 101.0)
    assert entry.primary_emptiness_proof is None
    reactor._obs_req_lanes[obs_req.request_id] = "gpu"
    reactor._obs_req_scopes[obs_req.request_id] = "primary_demand"
    reactor._observe_ws(event, 101.0)
    assert entry.primary_emptiness_proof is not None
    assert entry.primary_emptiness_proof.lane is kernel.Lane.GPU
    sched_lane = entry.lane_states.get(QuiescenceLane.SCHEDULER)
    assert sched_lane is None or sched_lane.state != "quiescent"

    # Now proof is valid -> next drain submits the retained borrow proposal!
    dispatch._drain_claim_queues(102.0, errs)
    assert len(dispatch._claims) == 0
    assert len(dispatch._reserves) == 1


# ---------------------------------------------------------------------------
# RT #4: is_claim_in_flight includes _reserves and _gate_recover_q
# ---------------------------------------------------------------------------


def test_rt4_is_claim_in_flight_includes_reserves_and_gate_recover(tmp_path: Path) -> None:
    _ledger, st, bk, _ws, _port, dispatch, _reactor = _mk_agent_env(tmp_path, available_gpus=(0,))
    entry = st.bindings[bk]
    acq = kernel.AcquisitionId("acq-r4")
    rr = machine.ProvisionalReserveRequest(
        project_id=bk.project_id,
        shared_root=Path(entry.binding.shared_root),
        machine_name=kernel.MachineName("m1"),
        binding_generation=bk.binding_gen,
        task_id=_tid(4),
        group_name=None,
        acquisition_id=acq,
        lane="gpu",
        gpu_ids=(0,),
        cpu_slots=None,
        admission_role="primary",
        admitted_as_borrow=False,
        gpu_limit_gpus=None,
        group_worker_set_epoch=None,
        worker_state_epoch=None,
        expected_registry_revision=kernel.Revision(1),
    )
    prop = ClaimProposal(
        binding_key=bk,
        reserve_request=rr,
        expected_task_rev=kernel.ExpectedRevision(kernel.Revision(1)),
        claim_digest=kernel.Digest("c" * 64),
    )
    dispatch.queue_claim_proposal(prop)
    dispatch._drain_claim_queues(100.0, [])
    assert len(dispatch._reserves) == 1
    assert dispatch.is_claim_in_flight(acq) is True


# ---------------------------------------------------------------------------
# RT #6: Worker-set and worker-state epochs forwarded to CommitClaimRequestPayload
# ---------------------------------------------------------------------------


def test_rt6_commit_claim_carries_observed_worker_epochs(tmp_path: Path) -> None:
    ledger, st, bk, _ws, port, dispatch, _reactor = _mk_agent_env(tmp_path, available_gpus=(0,))
    entry = st.bindings[bk]
    acq = kernel.AcquisitionId("acq-r6")
    rr = machine.ProvisionalReserveRequest(
        project_id=bk.project_id,
        shared_root=Path(entry.binding.shared_root),
        machine_name=kernel.MachineName("m1"),
        binding_generation=bk.binding_gen,
        task_id=_tid(6),
        acquisition_id=acq,
        group_name=kernel.GroupName("g1"),
        lane="cpu",
        gpu_ids=None,
        cpu_slots=1,
        admission_role="primary",
        admitted_as_borrow=False,
        gpu_limit_gpus=None,
        group_worker_set_epoch=7,
        worker_state_epoch=11,
        expected_registry_revision=kernel.Revision(1),
    )
    prop = ClaimProposal(
        binding_key=bk,
        reserve_request=rr,
        expected_task_rev=kernel.ExpectedRevision(kernel.Revision(1)),
        claim_digest=kernel.Digest("d" * 64),
    )
    dispatch.queue_claim_proposal(prop)
    dispatch._drain_claim_queues(100.0, [])
    # Wait for LocalCommitLane to finish reserve_provisional and ingest completion.
    for _ in range(100):
        comps = dispatch._lane.drain_completions()
        if comps:
            for c in comps:
                dispatch.ingest_local_completion(c, now_mono=101.0)
            break
        time.sleep(0.01)
    # Drain gate completion -> queues CommitClaimRequestPayload on port.
    for _ in range(100):
        comps = dispatch._lane.drain_completions()
        if comps:
            for c in comps:
                dispatch.ingest_local_completion(c, now_mono=102.0)
            break
        time.sleep(0.01)
    dispatch._drain_claim_queues(103.0, [])
    # Check both _port_q and _ready_gates / _gates / port.submitted for CommitClaimRequestPayload
    claim_reqs = (
        [req for _, req in dispatch._port_q if isinstance(req.payload, CommitClaimRequestPayload)]
        or [
            entry[0].request
            for entry in dispatch._ready_gates.values()
            if isinstance(entry[0].request.payload, CommitClaimRequestPayload)
        ]
        or [
            gate.request
            for gate in dispatch._gates.values()
            if isinstance(gate.request.payload, CommitClaimRequestPayload)
        ]
        or [
            pend.request
            for pend in dispatch._gate_retry_q
            if isinstance(pend.request.payload, CommitClaimRequestPayload)
        ]
    )
    assert len(claim_reqs) == 1
    assert claim_reqs[0].payload.expected_group_worker_set_epoch == 7
    assert claim_reqs[0].payload.expected_worker_state_epoch == 11


# ---------------------------------------------------------------------------
# RT #9: Large dependency fan-in (300+ prereqs) stays well under 4096B continuation limit
# ---------------------------------------------------------------------------


def test_rt9_large_dependency_fan_in_continuation_under_4096_bytes(tmp_path: Path, monkeypatch: Any) -> None:
    env = _ReadyEnv(tmp_path)
    prereq_ids: list[kernel.TaskId] = []
    prereq_tasks: list[project.TaskAggregate] = []
    for i in range(320):
        pid = _tid(1000 + i)
        prereq_tasks.append(env.put_task(pid, lane=kernel.Lane.CPU, cpus=1, rank=0, phase="succeeded"))
        prereq_ids.append(pid)
    target_tid = _tid(2000)
    target = env.put_task(target_tid, lane=kernel.Lane.CPU, cpus=1, rank=1, deps=(prereq_ids[0],))
    scope = kernel.ScopeKey("ready:machine.m1")
    env.init_clean_scope(scope, "init-m1")
    env.publish_obs([*prereq_tasks, target], "p9")
    env.rebuild_owners([scope])
    env.clean_all_obs_and_catalog("c9")

    from qqtools.plugins.qexp.projections.ready import inspect as _ready_inspect

    orig_read = _ready_inspect.read_task_prereqs

    def _read_320(task: project.TaskAggregate, reader: Any) -> tuple[kernel.TaskId, ...]:
        if task.task_id == target_tid:
            return tuple(prereq_ids)
        return orig_read(task, reader)

    monkeypatch.setattr(_ready_inspect, "read_task_prereqs", _read_320)

    mv = kernel.MachineView(
        machine_name=kernel.MachineName("m1"),
        unreserved_cpu_capacity=4,
        capacity_known=True,
    )
    ctx = kernel.SelectionContext(
        kernel.MachineName("m1"),
        kernel.Lane.CPU,
        kernel.AdmissionRole.PRIMARY,
        None,
        4,
        {},
    )
    cont: dict[str, Any] | None = None
    steps = 0
    while True:
        res = env.engine.select_next(ctx, mv, continuation=cont, max_task_hydrations=16)
        steps += 1
        if isinstance(res.outcome, kernel.BudgetExhausted):
            cont = dict(res.outcome.next_continuation)
            assert len(canonical_json_bytes(cont, record_type="candidates_cursor")) <= MAX_CONTINUATION_BYTES
            assert len(canonical_json_bytes(cont, record_type="candidates_cursor")) < 1500
        else:
            assert isinstance(res.outcome, kernel.Selected)
            assert res.outcome.candidate.task_id == target_tid
            break
    assert steps > 5


# ---------------------------------------------------------------------------
# RT #11: Dispatch tail confirmation respects local blockers and PEER_LOCAL deferrals
# ---------------------------------------------------------------------------


def test_rt11_tail_confirmation_respects_local_blocker_and_peer_local(tmp_path: Path) -> None:
    _ledger, st, bk, _ws, port, dispatch, reactor = _mk_agent_env(tmp_path, available_gpus=(0,))
    entry = st.bindings[bk]
    req = dispatch._mk_req(bk, OperationKind.ADVANCE_OBLIGATION_STEP, kernel.ReasonRef("agent", "step"))

    # Case 1: LOCAL_BLOCKER with local_cleanup_intent must NOT confirm tail even if idle_blocking=False.
    ev_local = PortEvent(
        request_id=req.request_id,
        binding_key=bk,
        operation_kind=OperationKind.ADVANCE_OBLIGATION_STEP,
        tx_id=req.tx_id,
        authority_status=kernel.AuthorityStatus.CURRENT,
        effect_status=kernel.EffectStatus.COMMITTED,
        executor_epoch=kernel.Epoch(1),
        registry_revision=kernel.Revision(1),
        reason=None,
        worker_slot=0,
        latency_ms=1.0,
        payload=AdvanceObligationStepResponsePayload(
            obligation_id=kernel.OperationId("ob-1"),
            progress_scope=kernel.ProgressScope.NONE,
            wait_scope=kernel.WaitScope.LOCAL_BLOCKER,
            next_cursor=None,
            more=False,
            idle_blocking=False,
            local_cleanup_intent=LocalCleanupIntent(
                obligation_id=kernel.OperationId("ob-1"),
                task_id=_tid(11),
                cleanup_revision=kernel.Revision(1),
                required_local_machine=kernel.MachineName("m1"),
                expected_attempt_ids=(kernel.AttemptId.parse(f"{_tid(11).value}-attempt-1"),),
                shared_proof_kind="cleanup",
                shared_proof_ref="ref",
                shared_proof_digest=kernel.Digest("f" * 64),
            ),
        ),
    )
    dispatch._on_obligation(ev_local, _PortMeta(req), 100.0)
    reactor._observe_ws(ev_local, 100.0)
    assert entry.outbox_tail_confirmed is False
    assert entry.pending_obligations_blocking_idle is True

    # Case 2: PEER_LOCAL with more=True (locally actionable slots behind peer deferral) -> tail NOT confirmed.
    ev_peer_more = PortEvent(
        request_id=req.request_id,
        binding_key=bk,
        operation_kind=OperationKind.ADVANCE_OBLIGATION_STEP,
        tx_id=req.tx_id,
        authority_status=kernel.AuthorityStatus.CURRENT,
        effect_status=kernel.EffectStatus.COMMITTED,
        executor_epoch=kernel.Epoch(1),
        registry_revision=kernel.Revision(1),
        reason=None,
        worker_slot=0,
        latency_ms=1.0,
        payload=AdvanceObligationStepResponsePayload(
            obligation_id=kernel.OperationId("ob-2"),
            progress_scope=kernel.ProgressScope.NONE,
            wait_scope=kernel.WaitScope.PEER_LOCAL,
            next_cursor="c1",
            more=True,
            idle_blocking=False,
        ),
    )
    dispatch._on_obligation(ev_peer_more, _PortMeta(req), 101.0)
    assert entry.outbox_tail_confirmed is False

    # Case 3: PEER_LOCAL with more=False, idle_blocking=False (genuinely peer-only) -> tail confirmed.
    ev_peer_only = PortEvent(
        request_id=req.request_id,
        binding_key=bk,
        operation_kind=OperationKind.ADVANCE_OBLIGATION_STEP,
        tx_id=req.tx_id,
        authority_status=kernel.AuthorityStatus.CURRENT,
        effect_status=kernel.EffectStatus.COMMITTED,
        executor_epoch=kernel.Epoch(1),
        registry_revision=kernel.Revision(1),
        reason=None,
        worker_slot=0,
        latency_ms=1.0,
        payload=AdvanceObligationStepResponsePayload(
            obligation_id=kernel.OperationId("ob-3"),
            progress_scope=kernel.ProgressScope.NONE,
            wait_scope=kernel.WaitScope.PEER_LOCAL,
            next_cursor=None,
            more=False,
            idle_blocking=False,
        ),
    )
    dispatch._on_obligation(ev_peer_only, _PortMeta(req), 102.0)
    assert entry.outbox_tail_confirmed is True


# ---------------------------------------------------------------------------
# RT #16: Ungathered wide primary tasks do not block borrow admission
# ---------------------------------------------------------------------------


def test_rt16_ungathered_wide_primary_does_not_suppress_borrow(tmp_path: Path) -> None:
    env = _ReadyEnv(tmp_path)
    g_prim = kernel.GroupName("g-prim")
    g_bor = kernel.GroupName("g-bor")
    env.put_group(g_prim, role="primary", gpu_limit=2)
    env.put_group(g_bor, role="borrow", gpu_limit=1)
    env.put_task(_tid(16), lane=kernel.Lane.GPU, gpus=2, rank=0, group=g_prim)
    env.put_task(_tid(17), lane=kernel.Lane.GPU, gpus=1, rank=1, group=g_bor)
    env.rebuild_owners([kernel.ScopeKey("ready:group.g-prim"), kernel.ScopeKey("ready:group.g-bor")])
    env.clean_all_obs_and_catalog("c16")

    mv = kernel.MachineView(
        machine_name=kernel.MachineName("m1"),
        visible_gpus=(0, 1),
        reserved_gpus=(0,),
        unreserved_gpu_capacity=1,
        unreserved_cpu_capacity=4,
        capacity_known=True,
    )
    pd = env.engine.probe_primary_demand(mv, 1, "gpu")
    assert pd.state is kernel.PrimaryDemandState.NO_PRIMARY_DEMAND
    assert pd.witness is not None
    assert pd.witness.min_aggregation_needed == 2

    q = env.engine.probe_quiescence(mv)
    assert q.has_primary_demand is False


# ---------------------------------------------------------------------------
# RT #18: Live claim reconciliation stops after recovered attempt expired
# ---------------------------------------------------------------------------


def test_rt18_reconcile_observe_does_not_loop_on_expired_attempt(tmp_path: Path) -> None:
    _ledger, st, bk, _ws, _port, dispatch, _reactor = _mk_agent_env(tmp_path, available_gpus=(0,))
    acq = kernel.AcquisitionId("acq-r18")
    tid = _tid(18)
    att = kernel.AttemptId.parse(f"{tid.value}-attempt-1")
    tok = kernel.FencingToken(42)
    tx = kernel.TxId("tx-r18")
    dig = kernel.Digest("e" * 64)

    from qqtools.plugins.qexp.agent.dispatch import _ClaimRef, _PortMeta
    from qqtools.plugins.qexp.isolation import ReconcileTxRequestPayload

    ref = _ClaimRef(acq, tid, tx, dig, bk)
    rec_req = dispatch._mk_req(
        bk,
        OperationKind.RECONCILE_TX,
        ReconcileTxRequestPayload(kernel.TxSubjectKind.COMMIT_CLAIM, tid, acq, tx, dig),
    )
    dispatch._claim_refs[rec_req.request_id] = ref
    dispatch._on_reconcile(
        PortEvent(
            request_id=rec_req.request_id,
            binding_key=bk,
            operation_kind=OperationKind.RECONCILE_TX,
            tx_id=tx,
            authority_status=kernel.AuthorityStatus.CURRENT,
            effect_status=kernel.EffectStatus.COMMITTED,
            executor_epoch=kernel.Epoch(1),
            registry_revision=kernel.Revision(1),
            reason=None,
            worker_slot=0,
            latency_ms=1.0,
            payload=ReconcileTxResponsePayload(
                subject_kind=kernel.TxSubjectKind.COMMIT_CLAIM,
                task_id=tid,
                attempt_id=att,
                acquisition_id=acq,
                tx_id=tx,
                input_digest=dig,
                decision=kernel.TxDecisionStatus.COMMITTED,
                current_disposition="committed",
                fencing_token=tok,
            ),
        ),
        _PortMeta(rec_req, acq, None, None, ref),
        100.0,
    )
    assert len(dispatch._port_q) == 1
    obs_req = dispatch._port_q.popleft()[1]
    assert dispatch._claim_refs[obs_req.request_id].expected_fencing_token == tok

    # Simulate expired attempt: summary_entries has terminal_decision but lacks active winner_claimant fields.
    dispatch._on_observe(
        PortEvent(
            request_id=obs_req.request_id,
            binding_key=bk,
            operation_kind=OperationKind.OBSERVE_SCOPE_STATE,
            tx_id=obs_req.tx_id,
            authority_status=kernel.AuthorityStatus.CURRENT,
            effect_status=kernel.EffectStatus.COMMITTED,
            executor_epoch=kernel.Epoch(1),
            registry_revision=kernel.Revision(1),
            reason=None,
            worker_slot=0,
            latency_ms=1.0,
            payload=ObserveScopeStateResponsePayload(
                scope_kind="attempt",
                verdict=kernel.ProofVerdict.VERIFIED,
                summary_entries={"attempt": f'{{"attempt_id": "{att.value}", "terminal_decision": "expired"}}'},
            ),
        ),
        _PortMeta(obs_req, acq, None, None, dispatch._claim_refs[obs_req.request_id]),
        101.0,
    )
    # Must NOT re-enqueue OBSERVE_SCOPE_STATE in an infinite loop.
    assert len(dispatch._port_q) == 0


# ---------------------------------------------------------------------------
# RT #19: Disabled bindings with no local responsibility do not block idle exit
# ---------------------------------------------------------------------------


def test_rt19_disabled_binding_without_local_work_unblocks_idle_exit(tmp_path: Path) -> None:
    _ledger, st, bk, ws, _port, _dispatch, reactor = _mk_agent_env(tmp_path, available_gpus=(0,))
    sup = _FakeSupervisor(quiescent=True)
    reactor._supervisor = sup  # type: ignore[assignment]
    disabled_binding = replace(st.bindings[bk].binding, enabled=False)
    ws.sync_registry_bindings((disabled_binding,), registry_revision=kernel.Revision(2), now_mono=100.0)
    reactor._reset_binding_proofs(bk, 100.0)
    assert st.bindings[bk].pending_obligations_blocking_idle is True

    all_dormant = reactor._sync_lanes_and_dormancy(101.0, [])
    assert all_dormant is False  # no enabled bindings
    assert st.bindings[bk].pending_obligations_blocking_idle is False

    proof = ws.collect_idle_exit_proof(
        cold_census_complete=True,
        execution_quiescence=sup.quiescence_summary(),
        handoff_snapshot=HandoffFenceSnapshot(0, 0),
        now_mono=101.0,
    )
    assert "disabled_binding_blocking:p1" not in proof.blocking_reasons
    assert not proof.blocking_reasons


# ---------------------------------------------------------------------------
# RT #20: Cached GPU probe expires during stuck probe and degrades GPU capacity
# ---------------------------------------------------------------------------


def test_rt20_stuck_gpu_probe_expires_and_degrades_capacity(tmp_path: Path) -> None:
    _ledger, st, _bk, _ws, _port, dispatch, reactor = _mk_agent_env(tmp_path, available_gpus=None)
    st.gpu_probe = GpuProbeSnapshot(
        status="available",
        observed_mono=10.0,
        observed_at=_NOW_UTC,
        visible_gpu_ids=(0, 1),
        draining_gpu_ids=(),
        external_busy_gpu_ids=(),
        idle_excluded_gpu_ids=(),
        external_vram_policy="prefer-clean",
        policy_revision=kernel.Revision(1),
    )

    class _StuckGpuSlot:
        def drain_latest(self, *, now_mono: float, max_age_s: float) -> GpuProbeSnapshot | None:
            return None

        def is_busy(self) -> bool:
            return True

        def submit(self, _req: Any) -> bool:
            return False

    reactor._gpu_probe_slot = _StuckGpuSlot()  # type: ignore[assignment]
    # Fresh at 20.0 (max_age = 15.0)
    reactor._poll_probes(20.0, [])
    assert st.gpu_probe is not None and not st.gpu_probe.is_unknown

    # Expired at 30.0 (30.0 - 10.0 = 20.0 > 15.0) even though drain_latest returned None!
    reactor._poll_probes(30.0, [])
    assert st.gpu_probe is not None and st.gpu_probe.is_unknown
    assert st.gpu_probe.reason is not None and st.gpu_probe.reason.code == "gpu_probe_stale"

    usable_gpus, free_gpus, _usable_cpus, _free_cpus, _drain = dispatch._local_capacity_snapshot()
    assert usable_gpus == ()
    assert free_gpus == ()


def test_m1_on_observe_rejects_contradictory_winner_and_fencing_token(tmp_path: Path) -> None:
    ledger, _st, bk, _ws, _port, dispatch, _reactor = _mk_agent_env(tmp_path, available_gpus=(0,))
    acq = kernel.AcquisitionId("acq-m1-contra")
    tid = _tid(181)
    att = kernel.AttemptId.parse(f"{tid.value}-attempt-1")
    other_att = kernel.AttemptId.parse(f"{tid.value}-attempt-2")
    tok = kernel.FencingToken(42)
    other_tok = kernel.FencingToken(99)
    tx = kernel.TxId("tx-m1-contra")
    dig = kernel.Digest("f" * 64)

    res = ledger.reserve_provisional(
        machine.ProvisionalReserveRequest(
            project_id=bk.project_id,
            shared_root=Path(_st.bindings[bk].binding.shared_root),
            machine_name=kernel.MachineName("m1"),
            binding_generation=bk.binding_gen,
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
            expected_registry_revision=kernel.Revision(1),
            acquisition_id=acq,
        ),
        capabilities=dispatch._lcaps,
        blocking=True,
    )
    assert isinstance(res, machine.ReservedProvisional)
    sent = ledger.commit_send_gate(
        acq,
        kernel.ExpectedRevision(kernel.Revision(res.record.rev)),
        capabilities=dispatch._lcaps,
        tx_id=tx,
        epoch=kernel.Epoch(1),
        request_id=kernel.RequestId("req-m1-gate"),
        blocking=True,
    )
    assert isinstance(sent, machine.SendGateCommitted)

    from qqtools.plugins.qexp.agent.dispatch import _ClaimRef, _PortMeta
    from qqtools.plugins.qexp.isolation import ObserveScopeStateRequestPayload

    ref = _ClaimRef(acq, tid, tx, dig, bk, expected_attempt_id=att, expected_fencing_token=tok)
    obs_req = dispatch._mk_req(bk, OperationKind.OBSERVE_SCOPE_STATE, ObserveScopeStateRequestPayload("attempt", att))

    # Case 1: contradictory winner_claimant identity must NOT fall back to (att, tok).
    dispatch._claim_refs[obs_req.request_id] = ref
    dispatch._on_observe(
        PortEvent(
            request_id=obs_req.request_id,
            binding_key=bk,
            operation_kind=OperationKind.OBSERVE_SCOPE_STATE,
            tx_id=obs_req.tx_id,
            authority_status=kernel.AuthorityStatus.CURRENT,
            effect_status=kernel.EffectStatus.COMMITTED,
            executor_epoch=kernel.Epoch(1),
            registry_revision=kernel.Revision(1),
            reason=None,
            worker_slot=0,
            latency_ms=1.0,
            payload=ObserveScopeStateResponsePayload(
                scope_kind="attempt",
                verdict=kernel.ProofVerdict.VERIFIED,
                summary_entries={
                    "attempt": (
                        f'{{"attempt_id": "{att.value}", '
                        f'"winner_claimant": "{{\\"attempt_id\\": \\"{other_att.value}\\", '
                        f'\\"fencing_token\\": {other_tok.value}}}"}}'
                    )
                },
            ),
        ),
        _PortMeta(obs_req, acq, None, None, ref),
        101.0,
    )
    rec_after_contra = ledger.get_responsibility(acq)
    assert rec_after_contra is not None
    assert rec_after_contra.state is machine.LocalResponsibilityState.MAY_HAVE_SENT
    assert len(dispatch._pending_trs) == 0
    assert len(dispatch._port_q) == 1
    assert dispatch._port_q[0][1].operation_kind is OperationKind.OBSERVE_SCOPE_STATE
    dispatch._port_q.clear()

    # Case 2: extracted fencing_token mismatch must NOT be accepted.
    obs_req2 = dispatch._mk_req(bk, OperationKind.OBSERVE_SCOPE_STATE, ObserveScopeStateRequestPayload("attempt", att))
    dispatch._claim_refs[obs_req2.request_id] = ref
    dispatch._on_observe(
        PortEvent(
            request_id=obs_req2.request_id,
            binding_key=bk,
            operation_kind=OperationKind.OBSERVE_SCOPE_STATE,
            tx_id=obs_req2.tx_id,
            authority_status=kernel.AuthorityStatus.CURRENT,
            effect_status=kernel.EffectStatus.COMMITTED,
            executor_epoch=kernel.Epoch(1),
            registry_revision=kernel.Revision(1),
            reason=None,
            worker_slot=0,
            latency_ms=1.0,
            payload=ObserveScopeStateResponsePayload(
                scope_kind="attempt",
                verdict=kernel.ProofVerdict.VERIFIED,
                summary_entries={
                    "attempt": (
                        f'{{"runtime_id": "{bk.runtime_id.value}", '
                        f'"project_id": "{bk.project_id.value}", '
                        f'"binding_gen": "{bk.binding_gen.value}", '
                        f'"acquisition_id": "{acq.value}", '
                        f'"task_id": "{tid.value}", '
                        f'"attempt_id": "{att.value}", '
                        f'"fencing_token": {other_tok.value}}}'
                    )
                },
            ),
        ),
        _PortMeta(obs_req2, acq, None, None, ref),
        102.0,
    )
    rec_after_tok_mismatch = ledger.get_responsibility(acq)
    assert rec_after_tok_mismatch is not None
    assert rec_after_tok_mismatch.state is machine.LocalResponsibilityState.MAY_HAVE_SENT
    assert len(dispatch._pending_trs) == 0
    assert len(dispatch._port_q) == 1
    assert dispatch._port_q[0][1].operation_kind is OperationKind.OBSERVE_SCOPE_STATE


@pytest.mark.parametrize(
    ("case_id", "task_seed", "token_val", "summary_builder"),
    [
        (
            "unconsumed_closed",
            182,
            42,
            lambda att_s, acq_s, tok_s: {
                "attempt_id": att_s,
                "shared_settled": "true",
                "shared_outcome": "cancelled",
                "shared_proof_kind": "unconsumed_closed",
                "launch_consumed": "false",
                "fencing_token": tok_s,
            },
        ),
        (
            "detached_superseded",
            183,
            77,
            lambda att_s, acq_s, tok_s: {
                "attempt_id": att_s,
                "superseded": "true",
                "supersede_tx_id": "tx-sup-1",
                "acquisition_id": acq_s,
                "fencing_token": tok_s,
                "shared_settled": "true",
                "shared_outcome": "historical_terminal",
                "shared_proof_kind": "historical_terminal",
            },
        ),
    ],
)
def test_m1_on_observe_accepts_worker_terminal_and_detached_payloads_with_matching_token(
    tmp_path: Path,
    case_id: str,
    task_seed: int,
    token_val: int,
    summary_builder: object,
) -> None:
    """Exact worker.py:825-864 payloads with matching fencing_token must converge and transition ledger."""
    ledger, st, bk, _ws, _port, dispatch, _reactor = _mk_agent_env(tmp_path, available_gpus=(0,))
    from qqtools.plugins.qexp.agent.dispatch import _ClaimRef, _PortMeta
    from qqtools.plugins.qexp.isolation import ObserveScopeStateRequestPayload

    tid = _tid(task_seed)
    att = kernel.AttemptId.parse(f"{tid.value}-attempt-1")
    tok = kernel.FencingToken(token_val)
    acq = kernel.AcquisitionId(f"acq-m1-{case_id}")
    tx = kernel.TxId(f"tx-m1-{case_id}")
    dig = kernel.Digest("1" * 64)
    res = ledger.reserve_provisional(
        machine.ProvisionalReserveRequest(
            project_id=bk.project_id,
            shared_root=Path(st.bindings[bk].binding.shared_root),
            machine_name=kernel.MachineName("m1"),
            binding_generation=bk.binding_gen,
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
            expected_registry_revision=kernel.Revision(1),
            acquisition_id=acq,
        ),
        capabilities=dispatch._lcaps,
        blocking=True,
    )
    assert isinstance(res, machine.ReservedProvisional)
    sent = ledger.commit_send_gate(
        acq,
        kernel.ExpectedRevision(kernel.Revision(res.record.rev)),
        capabilities=dispatch._lcaps,
        tx_id=tx,
        epoch=kernel.Epoch(1),
        request_id=kernel.RequestId(f"req-{acq.value}"),
        blocking=True,
    )
    assert isinstance(sent, machine.SendGateCommitted)

    ref = _ClaimRef(acq, tid, tx, dig, bk, expected_attempt_id=att, expected_fencing_token=tok)
    obs_req = dispatch._mk_req(bk, OperationKind.OBSERVE_SCOPE_STATE, ObserveScopeStateRequestPayload("attempt", att))
    dispatch._claim_refs[obs_req.request_id] = ref
    dispatch._on_observe(
        PortEvent(
            request_id=obs_req.request_id,
            binding_key=bk,
            operation_kind=OperationKind.OBSERVE_SCOPE_STATE,
            tx_id=obs_req.tx_id,
            authority_status=kernel.AuthorityStatus.CURRENT,
            effect_status=kernel.EffectStatus.COMMITTED,
            executor_epoch=kernel.Epoch(1),
            registry_revision=kernel.Revision(1),
            reason=None,
            worker_slot=0,
            latency_ms=1.0,
            payload=ObserveScopeStateResponsePayload(
                scope_kind="attempt",
                verdict=kernel.ProofVerdict.VERIFIED,
                summary_entries=summary_builder(att.value, acq.value, str(tok.value)),  # type: ignore[operator]
            ),
        ),
        _PortMeta(obs_req, acq, None, None, ref),
        101.0,
    )
    assert len(dispatch._port_q) == 0
    assert len(dispatch._pending_trs) == 1
    ptr = next(iter(dispatch._pending_trs.values()))
    assert ptr.acquisition_id == acq
    assert isinstance(ptr.transition, machine.MarkClaimCommitted)
    assert ptr.transition.attempt_id == att
    assert ptr.transition.fencing_token == tok

    deadline = time.monotonic() + 5.0
    while dispatch._pending_trs and time.monotonic() < deadline:
        for comp in dispatch._lane.drain_completions():
            dispatch.ingest_local_completion(comp, now_mono=101.1)
        if dispatch._pending_trs:
            time.sleep(0.01)
    assert not dispatch._pending_trs
    rec = ledger.get_responsibility(acq)
    assert rec is not None
    assert rec.state is machine.LocalResponsibilityState.AUTH_PENDING
    assert rec.identity.attempt_id == att
    assert rec.identity.fencing_token == tok


def test_m1_auth_pending_recovery_preserves_fencing_token_and_exits_on_terminal(tmp_path: Path) -> None:
    """AUTH_PENDING recovery passes expected_fencing_token and exits cleanly on terminal observation."""
    ledger, st, bk, _ws, _port, dispatch, _reactor = _mk_agent_env(tmp_path, available_gpus=(0,))
    from qqtools.plugins.qexp.agent.dispatch import _PortMeta

    tid = _tid(184)
    att = kernel.AttemptId.parse(f"{tid.value}-attempt-1")
    tok = kernel.FencingToken(99)
    acq = kernel.AcquisitionId("acq-m1-auth-term")
    tx = kernel.TxId("tx-m1-auth-term")
    res = ledger.reserve_provisional(
        machine.ProvisionalReserveRequest(
            project_id=bk.project_id,
            shared_root=Path(st.bindings[bk].binding.shared_root),
            machine_name=kernel.MachineName("m1"),
            binding_generation=bk.binding_gen,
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
            expected_registry_revision=kernel.Revision(1),
            acquisition_id=acq,
        ),
        capabilities=dispatch._lcaps,
        blocking=True,
    )
    assert isinstance(res, machine.ReservedProvisional)
    sent = ledger.commit_send_gate(
        acq,
        kernel.ExpectedRevision(kernel.Revision(res.record.rev)),
        capabilities=dispatch._lcaps,
        tx_id=tx,
        epoch=kernel.Epoch(1),
        request_id=kernel.RequestId(f"req-{acq.value}"),
        blocking=True,
    )
    assert isinstance(sent, machine.SendGateCommitted)
    ledger.apply_transition(
        acq,
        kernel.ExpectedRevision(kernel.Revision(sent.record.rev)),
        machine.MarkClaimCommitted(att, att.attempt_number, tok, tx),
        capabilities=dispatch._lcaps,
        blocking=True,
    )

    dispatch._enqueue_authorize_launch(acq, bk)
    assert acq in dispatch._awaiting_auth_rev
    assert len(dispatch._port_q) == 1
    _intent, obs_req = dispatch._port_q.popleft()
    assert obs_req.operation_kind is OperationKind.OBSERVE_SCOPE_STATE
    ref = dispatch._claim_refs[obs_req.request_id]
    assert ref.expected_fencing_token == tok

    dispatch._on_observe(
        PortEvent(
            request_id=obs_req.request_id,
            binding_key=bk,
            operation_kind=OperationKind.OBSERVE_SCOPE_STATE,
            tx_id=obs_req.tx_id,
            authority_status=kernel.AuthorityStatus.CURRENT,
            effect_status=kernel.EffectStatus.COMMITTED,
            executor_epoch=kernel.Epoch(1),
            registry_revision=kernel.Revision(1),
            reason=None,
            worker_slot=0,
            latency_ms=1.0,
            payload=ObserveScopeStateResponsePayload(
                scope_kind="attempt",
                verdict=kernel.ProofVerdict.VERIFIED,
                summary_entries={
                    "attempt_id": att.value,
                    "shared_settled": "true",
                    "shared_outcome": "cancelled",
                    "shared_proof_kind": "unconsumed_closed",
                    "launch_consumed": "false",
                    "fencing_token": str(tok.value),
                    "task_rev": "3",
                },
            ),
        ),
        _PortMeta(obs_req, acq, None, None, ref),
        102.0,
    )
    assert acq not in dispatch._awaiting_auth_rev
    assert acq not in dispatch._pending_auths
    assert acq not in dispatch._claimed_task_revs
    assert len(dispatch._port_q) == 0


def test_gather_policy_unknown_gpu_capacity_is_unresolved() -> None:
    """G-17: capacity_known=True with gpu_capacity_known=False must return UNRESOLVED, not PERMANENTLY_INFEASIBLE."""
    mv = kernel.MachineView(
        machine_name=kernel.MachineName("m1"),
        visible_gpus=(),
        unreserved_gpu_capacity=0,
        unreserved_cpu_capacity=4,
        capacity_known=True,
        gpu_capacity_known=False,
        group_usage_known=True,
    )
    decision = kernel.evaluate_gather_policy(
        mv,
        requested_gpus=2,
        group_gpu_usage=0,
        group_gpu_limit=None,
    )
    assert decision.state is kernel.GatherPolicyState.UNRESOLVED
    assert decision.barrier_active is True
    assert decision.maintenance_hint is None


def test_s2_primary_demand_is_lane_aware(tmp_path: Path) -> None:
    """GPU primary demand must not suppress CPU borrow, and CPU primary demand must not suppress GPU borrow."""
    _ledger, st, bk, _ws, _port, dispatch, reactor = _mk_agent_env(tmp_path, available_gpus=(0,))
    entry = st.bindings[bk]
    entry.primary_emptiness_proof = None

    from qqtools.plugins.qexp.isolation import ObserveScopeStateRequestPayload

    def _observe_primary_demand(lane: str, has_demand: bool) -> None:
        obs_req = dispatch._mk_req(
            bk, OperationKind.OBSERVE_SCOPE_STATE, ObserveScopeStateRequestPayload("primary_demand")
        )
        reactor._obs_req_lanes[obs_req.request_id] = lane  # type: ignore[assignment]
        reactor._observe_ws(
            PortEvent(
                request_id=obs_req.request_id,
                binding_key=bk,
                operation_kind=OperationKind.OBSERVE_SCOPE_STATE,
                tx_id=obs_req.tx_id,
                authority_status=kernel.AuthorityStatus.CURRENT,
                effect_status=kernel.EffectStatus.COMMITTED,
                executor_epoch=kernel.Epoch(1),
                registry_revision=kernel.Revision(1),
                reason=None,
                worker_slot=0,
                latency_ms=1.0,
                payload=ObserveScopeStateResponsePayload(
                    scope_kind="primary_demand",
                    verdict=kernel.ProofVerdict.VERIFIED,
                    scope_vector_digest=entry.scope_vector_digest,
                    has_demand=has_demand,
                    quiescent=False,
                ),
            ),
            101.0,
        )

    def _mk_borrow_prop(task_seed: int, lane: str) -> ClaimProposal:
        rr = machine.ProvisionalReserveRequest(
            project_id=bk.project_id,
            shared_root=Path(entry.binding.shared_root),
            machine_name=kernel.MachineName("m1"),
            binding_generation=bk.binding_gen,
            task_id=_tid(task_seed),
            group_name=None,
            lane=lane,  # type: ignore[arg-type]
            gpu_ids=(0,) if lane == "gpu" else None,
            cpu_slots=1 if lane == "cpu" else None,
            admission_role="borrow",
            admitted_as_borrow=True,
            gpu_limit_gpus=1 if lane == "gpu" else None,
            group_worker_set_epoch=None,
            worker_state_epoch=None,
            expected_registry_revision=kernel.Revision(1),
        )
        return ClaimProposal(
            binding_key=bk,
            reserve_request=rr,
            expected_task_rev=kernel.ExpectedRevision(kernel.Revision(1)),
            claim_digest=kernel.Digest(f"{task_seed % 10}" * 64),
        )

    # GPU primary demand suppresses GPU borrow, but NOT CPU borrow.
    _observe_primary_demand("gpu", True)
    assert reactor._has_primary_demand_for_lane("gpu") is True
    assert reactor._has_primary_demand_for_lane("cpu") is False
    assert dispatch._is_borrow_proof_pending(_mk_borrow_prop(201, "gpu")) is False
    assert dispatch._is_borrow_proof_pending(_mk_borrow_prop(202, "cpu")) is True

    # Clear GPU demand, set CPU primary demand: suppresses CPU borrow, NOT GPU borrow.
    _observe_primary_demand("gpu", False)
    _observe_primary_demand("cpu", True)
    assert reactor._has_primary_demand_for_lane("gpu") is False
    assert reactor._has_primary_demand_for_lane("cpu") is True
    assert dispatch._is_borrow_proof_pending(_mk_borrow_prop(203, "gpu")) is True
    assert dispatch._is_borrow_proof_pending(_mk_borrow_prop(204, "cpu")) is False


def test_s2_aggregate_scope_fence_resolved_by_cpu_primary_demand_probe(tmp_path: Path) -> None:
    """Aggregate scope_fence demand must let the reactor schedule a CPU primary_demand probe when CPU is exhausted."""
    _ledger, st, bk, _ws, _port, dispatch, reactor = _mk_agent_env(tmp_path, available_gpus=())
    entry = st.bindings[bk]
    entry.primary_emptiness_proof = None
    entry.residency = "resident"
    entry.snapshot_instance_id = st.instance_id
    entry.snapshot_overdue = False
    entry.outbox_tail_confirmed = True
    from qqtools.plugins.qexp.agent.dispatch import RegistrationRenewalHealth

    dispatch._rhealth[bk] = RegistrationRenewalHealth(bk, status="renewed")
    reactor._exhausted_lanes[bk] = (entry.scope_vector_digest, {"cpu"})
    reactor._last_res_obs_mono[bk] = 101.0

    from qqtools.plugins.qexp.isolation import ObserveScopeStateRequestPayload

    fence_req = dispatch._mk_req(bk, OperationKind.OBSERVE_SCOPE_STATE, ObserveScopeStateRequestPayload("scope_fence"))
    reactor._observe_ws(
        PortEvent(
            request_id=fence_req.request_id,
            binding_key=bk,
            operation_kind=OperationKind.OBSERVE_SCOPE_STATE,
            tx_id=fence_req.tx_id,
            authority_status=kernel.AuthorityStatus.CURRENT,
            effect_status=kernel.EffectStatus.COMMITTED,
            executor_epoch=kernel.Epoch(1),
            registry_revision=kernel.Revision(1),
            reason=None,
            worker_slot=0,
            latency_ms=1.0,
            payload=ObserveScopeStateResponsePayload(
                scope_kind="scope_fence",
                verdict=kernel.ProofVerdict.VERIFIED,
                scope_vector_digest=entry.scope_vector_digest,
                has_demand=True,
                quiescent=False,
            ),
        ),
        101.0,
    )
    assert reactor._has_primary_demand_for_lane("gpu") is True
    assert reactor._has_primary_demand_for_lane("cpu") is True
    assert reactor._has_confirmed_primary_demand_for_lane("cpu") is False

    # The reactor itself must schedule the lane-specific "cpu" primary_demand probe
    # without enqueueing borrow candidates while aggregate demand is unresolved.
    errs: list[str] = []
    reactor._enqueue_cold_probes(101.5, errs)
    assert not errs
    queued_ops = [req for _intent, req in dispatch._port_q]
    assert not [req for req in queued_ops if req.operation_kind is OperationKind.OBSERVE_CANDIDATES]
    cpu_reqs = [
        req
        for req in queued_ops
        if req.operation_kind is OperationKind.OBSERVE_SCOPE_STATE
        and isinstance(req.payload, ObserveScopeStateRequestPayload)
        and req.payload.scope_kind == "primary_demand"
        and req.payload.scope_keys == ("cpu",)
    ]
    assert len(cpu_reqs) == 1
    cpu_req = cpu_reqs[0]
    assert reactor._obs_req_lanes.get(cpu_req.request_id) == "cpu"

    reactor._observe_ws(
        PortEvent(
            request_id=cpu_req.request_id,
            binding_key=bk,
            operation_kind=OperationKind.OBSERVE_SCOPE_STATE,
            tx_id=cpu_req.tx_id,
            authority_status=kernel.AuthorityStatus.CURRENT,
            effect_status=kernel.EffectStatus.COMMITTED,
            executor_epoch=kernel.Epoch(1),
            registry_revision=kernel.Revision(1),
            reason=None,
            worker_slot=0,
            latency_ms=1.0,
            payload=ObserveScopeStateResponsePayload(
                scope_kind="primary_demand",
                verdict=kernel.ProofVerdict.VERIFIED,
                scope_vector_digest=entry.scope_vector_digest,
                has_demand=False,
                quiescent=False,
            ),
        ),
        102.0,
    )
    assert reactor._has_primary_demand_for_lane("cpu") is False
    assert reactor._has_primary_demand_for_lane("gpu") is True


def test_observe_candidates_gather_maintenance_wakes_obligations(tmp_path: Path) -> None:
    """Batch 4 #6: non-null gather_maintenance_task_id marks obligations pending/active without write-side effects."""
    _ledger, st, bk, ws, _port, dispatch, reactor = _mk_agent_env(tmp_path, available_gpus=(0,))
    from qqtools.plugins.qexp.agent import state as agent_state
    from qqtools.plugins.qexp.agent.dispatch import _PortMeta
    from qqtools.plugins.qexp.isolation import ObserveCandidatesRequestPayload, ObserveCandidatesResponsePayload

    entry = st.bindings[bk]
    entry.outbox_tail_confirmed = True
    ws.mark_lane_state(
        bk.project_id,
        agent_state.QuiescenceLane.OBLIGATIONS,
        "quiescent",
        outbox_more=False,
        idle_blocking=False,
        now_mono=100.0,
    )

    cand_req = dispatch._mk_req(
        bk,
        OperationKind.OBSERVE_CANDIDATES,
        ObserveCandidatesRequestPayload(
            lane="gpu",
            admission_role="primary",
            round_id=kernel.OperationId("rnd-gm-1"),
            max_candidates=16,
        ),
    )
    cand_ev = PortEvent(
        request_id=cand_req.request_id,
        binding_key=bk,
        operation_kind=OperationKind.OBSERVE_CANDIDATES,
        tx_id=cand_req.tx_id,
        authority_status=kernel.AuthorityStatus.CURRENT,
        effect_status=kernel.EffectStatus.COMMITTED,
        executor_epoch=kernel.Epoch(1),
        registry_revision=kernel.Revision(1),
        reason=None,
        worker_slot=0,
        latency_ms=1.0,
        payload=ObserveCandidatesResponsePayload(
            verdict=kernel.ProofVerdict.VERIFIED,
            round_id=kernel.OperationId("rnd-gm-1"),
            candidate_task_ids=(),
            gather_maintenance_task_id="task-gm-1",
            gather_maintenance_reason="stale_barrier",
        ),
    )

    dispatch._on_observe_candidates(cand_ev, _PortMeta(cand_req, None, None, None, None), 101.0)
    assert entry.outbox_tail_confirmed is False

    entry.outbox_tail_confirmed = True
    reactor._observe_ws(cand_ev, 102.0)
    assert entry.outbox_tail_confirmed is False
    assert entry.lane_states[agent_state.QuiescenceLane.OBLIGATIONS].state == "active"

    # Forward gather_maintenance_task_id on emitted AdvanceObligationStepRequestPayload.
    entry.residency = "resident"
    entry.snapshot_instance_id = st.instance_id
    entry.snapshot_overdue = False
    entry.scope_vector_digest = kernel.Digest("1" * 64)
    from qqtools.plugins.qexp.agent.dispatch import RegistrationRenewalHealth

    dispatch._rhealth[bk] = RegistrationRenewalHealth(bk, status="renewed")
    ws.mark_lane_state(
        bk.project_id,
        agent_state.QuiescenceLane.SCHEDULER,
        "quiescent",
        scope_vector_digest=entry.scope_vector_digest,
        now_mono=102.0,
    )
    reactor._last_res_obs_mono[bk] = 102.0
    errs: list[str] = []
    reactor._enqueue_cold_probes(102.0, errs)
    assert errs == []
    adv_reqs = [
        req
        for req in dispatch.pending_and_inflight_port_requests()
        if req.operation_kind is OperationKind.ADVANCE_OBLIGATION_STEP and req.binding_key == bk
    ]
    assert len(adv_reqs) == 1
    assert adv_reqs[0].payload.gather_maintenance_task_id == "task-gm-1"

    # Completing the obligation step clears the pending hint ONLY when the matching
    # gather_maintenance_task_id request conclusively finishes with no obligation progress
    # and no deferred wait scope.
    from qqtools.plugins.qexp.isolation import AdvanceObligationStepResponsePayload

    def _adv_ev(
        request_id: kernel.RequestId,
        tx_id: kernel.TxId,
        *,
        obligation_id: str | None = None,
        progress_scope: kernel.ProgressScope = kernel.ProgressScope.OUTBOX_DRAINED,
        wait_scope: kernel.WaitScope = kernel.WaitScope.NONE,
        more: bool = False,
    ) -> PortEvent[AdvanceObligationStepResponsePayload]:
        return PortEvent(
            request_id=request_id,
            binding_key=bk,
            operation_kind=OperationKind.ADVANCE_OBLIGATION_STEP,
            tx_id=tx_id,
            authority_status=kernel.AuthorityStatus.CURRENT,
            effect_status=kernel.EffectStatus.COMMITTED,
            executor_epoch=kernel.Epoch(1),
            registry_revision=kernel.Revision(1),
            reason=None,
            worker_slot=0,
            latency_ms=1.0,
            payload=AdvanceObligationStepResponsePayload(
                obligation_id=obligation_id,
                progress_scope=progress_scope,
                wait_scope=wait_scope,
                next_cursor=None,
                more=more,
                idle_blocking=False,
            ),
        )

    # 1. BUDGET_EXHAUSTED (even with more=False) retains the hint.
    reactor._observe_ws(
        _adv_ev(adv_reqs[0].request_id, adv_reqs[0].tx_id, wait_scope=kernel.WaitScope.BUDGET_EXHAUSTED, more=False),
        103.0,
    )
    assert reactor._pending_gather_maint.get(bk) == "task-gm-1"
    assert entry.outbox_tail_confirmed is False

    # 2. Ordinary obligation progress (obligation_id != None) retains the hint.
    reactor._adv_req_gather_maint[adv_reqs[0].request_id] = "task-gm-1"
    reactor._observe_ws(
        _adv_ev(
            adv_reqs[0].request_id,
            adv_reqs[0].tx_id,
            obligation_id="ob-other-1",
            progress_scope=kernel.ProgressScope.OBLIGATION_COMPLETE,
            wait_scope=kernel.WaitScope.NONE,
            more=False,
        ),
        103.5,
    )
    assert reactor._pending_gather_maint.get(bk) == "task-gm-1"
    assert entry.outbox_tail_confirmed is False

    # 3. Unrelated request that did not carry gather_maintenance_task_id retains the hint.
    reactor._observe_ws(
        _adv_ev(kernel.RequestId("req-unrelated-adv"), adv_reqs[0].tx_id, wait_scope=kernel.WaitScope.NONE, more=False),
        104.0,
    )
    assert reactor._pending_gather_maint.get(bk) == "task-gm-1"
    assert entry.outbox_tail_confirmed is False

    # 4. Conclusive response for the matching request clears the hint.
    reactor._adv_req_gather_maint[adv_reqs[0].request_id] = "task-gm-1"
    reactor._observe_ws(
        _adv_ev(adv_reqs[0].request_id, adv_reqs[0].tx_id, wait_scope=kernel.WaitScope.NONE, more=False),
        105.0,
    )
    assert bk not in reactor._pending_gather_maint


def test_scope_digest_change_invalidates_confirmed_primary_demand(tmp_path: Path) -> None:
    """Batch 1: scope_vector_digest change clears _confirmed_primary_demand while keeping _primary_demand."""
    _ledger, st, bk, _ws, _port, dispatch, reactor = _mk_agent_env(tmp_path, available_gpus=(0,))
    from qqtools.plugins.qexp.isolation import ObserveScopeStateRequestPayload, ObserveScopeStateResponsePayload

    entry = st.bindings[bk]
    entry.scope_vector_digest = kernel.Digest("2" * 64)
    reactor._primary_demand[bk] = {"cpu"}
    reactor._confirmed_primary_demand[bk] = {"cpu"}

    obs_req = dispatch._mk_req(
        bk,
        OperationKind.OBSERVE_SCOPE_STATE,
        ObserveScopeStateRequestPayload("primary_demand"),
    )
    reactor._obs_req_lanes[obs_req.request_id] = "gpu"
    obs_ev = PortEvent(
        request_id=obs_req.request_id,
        binding_key=bk,
        operation_kind=OperationKind.OBSERVE_SCOPE_STATE,
        tx_id=obs_req.tx_id,
        authority_status=kernel.AuthorityStatus.CURRENT,
        effect_status=kernel.EffectStatus.COMMITTED,
        executor_epoch=kernel.Epoch(1),
        registry_revision=kernel.Revision(1),
        reason=None,
        worker_slot=0,
        latency_ms=1.0,
        payload=ObserveScopeStateResponsePayload(
            scope_kind="primary_demand",
            verdict=kernel.ProofVerdict.VERIFIED,
            quiescent=False,
            has_demand=True,
            scope_vector_digest=kernel.Digest("3" * 64),
        ),
    )
    reactor._observe_ws(obs_ev, 200.0)
    assert reactor._has_confirmed_primary_demand_for_lane("cpu") is False
    assert reactor._has_confirmed_primary_demand_for_lane("gpu") is True
    assert reactor._has_primary_demand_for_lane("cpu") is True
