"""Integration tests for Wave 2 Card G2-AG05 (``agent/dispatch.py``)."""

from __future__ import annotations

import ast
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from qqtools.plugins.qexp.agent.dispatch import (
    DEFAULT_CLEANUP_DEFERRAL_SECONDS,
    DEFAULT_PORT_IO_TIMEOUT_SECONDS,
    MAX_LAUNCHES_PER_TICK,
    MAX_PORT_SUBMIT_BUDGET_SECONDS,
    RENEWAL_ROTATION_WINDOW,
    ClaimProposal,
    DispatchCoordinator,
    PendingSendGate,
)
from qqtools.plugins.qexp.agent.local_lanes import LocalCommitCompletion, LocalCommitKind, LocalCommitLane
from qqtools.plugins.qexp.agent.progress_mailbox import (
    PROGRESS_BATCH_LIMIT,
    PROGRESS_SEQ_STRIDE,
    LiveAttemptRef,
    ProgressMailboxReader,
)
from qqtools.plugins.qexp.agent.state import (
    BindingRuntimeState,
    LocalCleanupKey,
    PendingLocalCleanup,
    PrimaryEmptinessProof,
    ReactorState,
)
from qqtools.plugins.qexp.agent.sync_adapter import AgentResponsibilitySink
from qqtools.plugins.qexp.agent.telemetry import AgentReasonCode, FaultStore, agent_reason
from qqtools.plugins.qexp.execution import AttemptSupervisor, DetachedRunnerLauncher, LaunchTicket
from qqtools.plugins.qexp.execution import ports as exec_ports
from qqtools.plugins.qexp.isolation import (
    OPERATION_CONTRACTS,
    AdmitSend,
    AdvanceObligationStepRequestPayload,
    AdvanceObligationStepResponsePayload,
    BindingKey,
    CommitClaimRequestPayload,
    CommitClaimResponsePayload,
    LocalCleanupIntent,
    ObserveScopeStateRequestPayload,
    ObserveScopeStateResponsePayload,
    OperationKind,
    PoolHealthSnapshot,
    PortEvent,
    PortRequest,
    PublishMachineSnapshotResponsePayload,
    PublishProgressRequestPayload,
    ReconcileTxRequestPayload,
    ReconcileTxResponsePayload,
    SubmitReceipt,
    ValidateAndRenewRegistrationResponsePayload,
    validate_port_request,
)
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
    LaunchId,
    MachineName,
    OperationId,
    PrincipalCapabilities,
    PrincipalKind,
    ProcessIdentity,
    ProgressScope,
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
    WaitScope,
    WorkBudget,
    WorkBudgetPolicy,
    effective_capabilities,
)
from qqtools.plugins.qexp.machine import (
    AgentConfig,
    AgentLifecycleStore,
    CapacityLedger,
    GpuPolicyRecord,
    HandoffFenceSnapshot,
    LeaseOwnerIdentity,
    MachineConfigStore,
    MachineIdentity,
    MachinePaths,
    MarkClaimCommitted,
    MarkLaunchAuthorized,
    MarkLive,
    MarkLocalExited,
    MarkSharedSettled,
    PreemptiblePrepareCommitted,
    PreemptiblePrepareRequest,
    ProjectBinding,
    ProvisionalReserveRequest,
    ReservedProvisional,
    ResponsibilityTransitionError,
    SendGateCommitted,
    compute_gpu_policy_fingerprint,
)
from qqtools.plugins.qexp.storage import DurableStore, LockHierarchy, atomic_replace_json, canonical_json_digest, os_env

RUNTIME_ID = RuntimeId("0195a3b4c5d67890abcdef1234567890" * 2)
INSTANCE_1 = InstanceId("a1b2c3d4e5f60718293a4b5c6d7e8f90")
INSTANCE_2 = InstanceId("b1b2c3d4e5f60718293a4b5c6d7e8f90")
HOST_1 = HostId("host-dispatch-01")
BOOT_1 = BootId("550e8400-e29b-41d4-a716-446655440000")
MACH_1 = MachineName("node-a")
DIG_1 = Digest("a" * 64)
DIG_2 = Digest("b" * 64)
NOW_UTC = "2026-12-21T23:30:00Z"
LOCAL_CAPS = (
    PrincipalCapabilities.MUTATE_CAPACITY
    | PrincipalCapabilities.SPAWN_RUNNER
    | PrincipalCapabilities.SEND_SIGNAL
    | PrincipalCapabilities.CLEANUP_RECEIPT
    | PrincipalCapabilities.RECONCILE_SETTLED_CLEANUP
)
SHARED_CAPS = effective_capabilities(PrincipalKind.WORKER, delegator=PrincipalKind.LIVE_AGENT)


def _gen(idx: int) -> Incarnation:
    return Incarnation(f"{idx:032x}")


def _binding(idx: int, root: Path, *, enabled: bool = True, gen: Incarnation | None = None) -> ProjectBinding:
    pid = ProjectId(f"proj-{idx:03d}")
    shared = str(root / "shared" / pid.value / ".qexp")
    return ProjectBinding(pid, shared, MACH_1, enabled, gen or _gen(idx), RUNTIME_ID, str(root / "runtime"))


def _state(bindings: list[ProjectBinding], *, rev: int = 1, epoch: int = 1, census: bool = True) -> ReactorState:
    st = ReactorState(
        runtime_id=RUNTIME_ID,
        instance_id=INSTANCE_1,
        startup_sequence=3,
        host_id=HOST_1,
        boot_id=BOOT_1,
        pid=12345,
        start_ticks=100,
        executor_epoch=Epoch(epoch),
        registry_revision=Revision(rev),
        local_wake_turn=1,
        cold_census_complete=census,
    )
    for b in bindings:
        entry = BindingRuntimeState(b, validated_registry_rev=Revision(rev), local_wake_turn=1)
        st.bindings[entry.binding_key] = entry
    return st


def _prove_primary_empty(st: ReactorState, bk: BindingKey, *, rev: int | None = None, wake: int | None = None) -> None:
    entry = st.bindings[bk]
    dig = Digest(canonical_json_digest({"project": bk.project_id.value, "gen": bk.binding_gen.value}))
    entry.scope_vector_digest = dig
    entry.primary_emptiness_proof = PrimaryEmptinessProof(
        bk,
        st.registry_revision if rev is None else Revision(rev),
        st.local_wake_turn if wake is None else wake,
        dig,
        1.0,
    )


def _make_claim_proposal(
    bk: BindingKey,
    root: Path,
    *,
    role: str = "primary",
    acq_id: AcquisitionId | None = None,
    task_idx: int = 1,
    gpu_ids: tuple[int, ...] = (0,),
    borrow_digest: Digest | None = None,
    expected_reg_rev: int = 1,
    shared_root: Path | None = None,
) -> ClaimProposal:
    req = ProvisionalReserveRequest(
        project_id=bk.project_id,
        shared_root=shared_root or (root / "shared" / bk.project_id.value / ".qexp"),
        machine_name=MACH_1,
        binding_generation=bk.binding_gen,
        task_id=TaskId(f"00000000{task_idx:04d}"),
        group_name=None,
        lane="gpu",
        gpu_ids=gpu_ids,
        cpu_slots=None,
        admission_role=role,  # type: ignore[arg-type]
        admitted_as_borrow=(role == "borrow"),
        gpu_limit_gpus=None,
        group_worker_set_epoch=None,
        worker_state_epoch=None,
        expected_registry_revision=Revision(expected_reg_rev),
        acquisition_id=acq_id,
    )
    return ClaimProposal(bk, req, ExpectedRevision(Revision(1)), DIG_1, borrow_digest)


class FakeProjectPort:
    """Deterministic fake port enforcing request contracts, future IO deadlines, exclusive bindings, and no poll()."""

    def __init__(self, epoch: Epoch = Epoch(1), *, free_slots: int = 4) -> None:
        self._epoch = epoch
        self.capacity = free_slots
        self.submitted: list[tuple[PortRequest[Any], AdmitSend | None]] = []
        self.in_flight: dict[BindingKey, PortRequest[Any]] = {}
        self.raise_on_health = False
        self.now_mono: float = 0.0
        self.fail_on: Callable[[PortRequest[Any]], Exception | None] | None = None

    @property
    def current_epoch(self) -> Epoch | None:
        return self._epoch

    def submit(self, request: PortRequest[Any], *, gate_token: AdmitSend | None = None) -> SubmitReceipt:
        validate_port_request(request, contract=OPERATION_CONTRACTS[request.operation_kind])
        if request.deadline_mono is not None:
            now_real = time.monotonic()
            if request.deadline_mono <= now_real or request.deadline_mono <= self.now_mono:
                raise RuntimeError(f"expired_deadline:{request.deadline_mono}")
        if request.binding_key in self.in_flight:
            raise RuntimeError(f"binding_in_flight:{request.binding_key.project_id.value}")
        if self.fail_on is not None and (err := self.fail_on(request)) is not None:
            raise err
        if OPERATION_CONTRACTS[request.operation_kind].requires_send_gate:
            assert gate_token is not None, "CommitClaim requires AdmitSend"
            gate_token.consume(request_id=request.request_id, tx_id=request.tx_id, executor_epoch=self._epoch)
        self.submitted.append((request, gate_token))
        self.in_flight[request.binding_key] = request
        return SubmitReceipt(
            request.request_id,
            request.tx_id,
            request.operation_kind,
            request.binding_key,
            self._epoch,
            0,
            time.monotonic(),
        )

    def poll(self, *, now_mono: float | None = None, max_events: int = 64) -> tuple[PortEvent[Any], ...]:
        raise AssertionError("DispatchCoordinator must NEVER call ProjectPort.poll() directly!")

    def in_flight_bindings(self) -> frozenset[BindingKey]:
        return frozenset(self.in_flight)

    def health_snapshot(self, *, now_mono: float | None = None) -> PoolHealthSnapshot:
        if self.raise_on_health:
            raise RuntimeError("injected_health_failure")
        free = max(0, self.capacity - len(self.in_flight))
        return PoolHealthSnapshot(
            protocol_version=2,
            executor_epoch=self._epoch,
            epoch_active=True,
            epoch_mode="normal",
            capacity=self.capacity,
            supported_hang_limit=2,
            active_worker_count=len(self.in_flight),
            idle_worker_count=free,
            overdue_worker_count=0,
            foreign_occupied_slot_count=0,
            unreaped_worker_count=0,
            buffered_event_count=0,
            free_slot_count=free,
            envelope="healthy",
            oldest_overdue_mono=None,
            blocking_project_ids=(),
            slot_states=(),
        )

    def complete(
        self,
        req: PortRequest[Any],
        *,
        effect: EffectStatus,
        payload: Any,
        reason: Any = None,
        authority: AuthorityStatus = AuthorityStatus.CURRENT,
    ) -> PortEvent[Any]:
        self.in_flight.pop(req.binding_key, None)
        return PortEvent(
            req.request_id,
            req.tx_id,
            req.operation_kind,
            req.binding_key,
            self._epoch,
            req.registry_revision,
            authority,
            effect,
            reason,
            payload,
            0,
            1.0,
        )


def _drain_into(
    lane: LocalCommitLane, coord: DispatchCoordinator, *, expect: int = 1, timeout_s: float = 3.0
) -> list[LocalCommitCompletion]:
    got: list[LocalCommitCompletion] = []
    deadline = time.monotonic() + timeout_s
    while len(got) < expect and time.monotonic() < deadline:
        for comp in lane.drain_completions():
            got.append(comp)
            coord.ingest_local_completion(comp, now_mono=10.0)
        if len(got) < expect:
            time.sleep(0.01)
    assert len(got) >= expect, f"Expected >= {expect} completions, got {len(got)}: {got}"
    return got


def _mk_ledger(tmp_path: Path, *, with_lease: bool = False) -> tuple[MachinePaths, CapacityLedger]:
    paths = MachinePaths(tmp_path / "runtime", allow_volatile_for_test=True)
    paths.ensure_layout()
    ident = MachineIdentity(paths).load_or_initialize()
    global RUNTIME_ID
    RUNTIME_ID = ident.runtime_id
    AgentLifecycleStore(paths).initialize_fresh(runtime_id=RUNTIME_ID, registry_revision=Revision(0), now_iso=NOW_UTC)
    ledger = CapacityLedger(paths, runtime_id=RUNTIME_ID, runtime_generation=1)
    if with_lease:
        MachineConfigStore(paths).save_config(
            AgentConfig(2, Revision(1), MACH_1, "daemon", 5.0, NOW_UTC), expected_revision=None
        )
    ledger.initialize_preemptible_lease_slot(runtime_generation=1, capabilities=LOCAL_CAPS, blocking=True)
    ledger.run_cold_start_census(blocking=True)
    return paths, ledger


def _reserve_and_dispatch_claim(
    coord: DispatchCoordinator,
    lane: LocalCommitLane,
    bk: BindingKey,
    tmp_path: Path,
    *,
    acq_id: AcquisitionId,
    task_idx: int,
    gpu_id: int,
    port: FakeProjectPort,
    now_mono: float = 1.0,
) -> PortRequest[Any]:
    before = len(port.submitted)
    coord.queue_claim_proposal(_make_claim_proposal(bk, tmp_path, acq_id=acq_id, task_idx=task_idx, gpu_ids=(gpu_id,)))
    coord.run_tick(now_mono=now_mono, enable_renewals=False, enable_snapshots=False)
    _drain_into(lane, coord, expect=1)  # reserve completes -> submits commit_send_gate
    _drain_into(lane, coord, expect=1)  # gate commits -> staged in _ready_gates (does not bypass pool!)
    assert len(port.submitted) == before
    coord.run_tick(now_mono=now_mono + 1.0, enable_renewals=False, enable_snapshots=False)
    assert len(port.submitted) == before + 1
    req, tok = port.submitted[-1]
    assert req.operation_kind is OperationKind.COMMIT_CLAIM
    assert tok is not None and tok.consumed
    return req


def test_primary_before_borrow_and_finally_clear(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        b1, b2, b3 = _binding(1, tmp_path), _binding(2, tmp_path), _binding(3, tmp_path, enabled=False)
        st = _state([b1, b2, b3])
        port = FakeProjectPort()
        coord_no_ledger = DispatchCoordinator(st, port, lane, machine_name=MACH_1)
        bk1, bk2 = next(iter(st.bindings)), list(st.bindings)[1]

        # Missing primary emptiness proof on both enabled bindings -> borrow rejected.
        assert not coord_no_ledger.can_admit_borrow("gpu")
        coord_no_ledger.queue_claim_proposal(_make_claim_proposal(bk1, tmp_path, role="borrow"))
        s1 = coord_no_ledger.run_tick(now_mono=1.0, enable_renewals=False, enable_snapshots=False)
        assert s1.borrow_grants_issued == 0 and st.active_borrow_grants == {}

        # Only b1 proved -> still rejected (b2 enabled lacks proof).
        _prove_primary_empty(st, bk1)
        assert not coord_no_ledger.can_admit_borrow("gpu")

        # Stale registry_revision proof on b2 -> still rejected.
        _prove_primary_empty(st, bk2, rev=99)
        assert not coord_no_ledger.can_admit_borrow("gpu")

        # All enabled bindings proved (disabled b3 does not block!), and default constructor resolves commit_lane._ledger!
        _prove_primary_empty(st, bk2)
        assert coord_no_ledger.can_admit_borrow("gpu")
        assert coord_no_ledger._ledger is ledger
        acq_auto = AcquisitionId("acq-borrow-auto")
        coord_no_ledger.queue_claim_proposal(_make_claim_proposal(bk1, tmp_path, role="borrow", acq_id=acq_auto))
        s_auto = coord_no_ledger.run_tick(now_mono=1.5, enable_renewals=False, enable_snapshots=False)
        assert s_auto.borrow_grants_issued == 1 and st.active_borrow_grants == {}
        deadline = time.monotonic() + 3.0
        auto_comps: list[LocalCommitCompletion] = []
        while not auto_comps and time.monotonic() < deadline:
            auto_comps.extend(lane.drain_completions())
            if not auto_comps:
                time.sleep(0.01)
        assert len(auto_comps) == 1 and isinstance(auto_comps[0].payload, ReservedProvisional)
        assert coord_no_ledger.ingest_local_completion(auto_comps[0], now_mono=1.8)
        _drain_into(lane, coord_no_ledger, expect=1)

        # With explicit CapacityLedger, borrow uses genuine capacity_digest_readonly() and commits ReservedProvisional!
        coord = DispatchCoordinator(st, port, lane, ledger=ledger, machine_name=MACH_1)
        acq_b = AcquisitionId("acq-borrow-0001")
        coord.queue_claim_proposal(
            _make_claim_proposal(bk1, tmp_path, role="borrow", acq_id=acq_b, task_idx=2, gpu_ids=(1,))
        )
        s2 = coord.run_tick(now_mono=2.0, enable_renewals=False, enable_snapshots=False)
        assert s2.borrow_grants_issued == 1
        assert s2.borrow_grants_cleared == 1
        assert st.active_borrow_grants == {}
        # R2 P2 #11: inspect durable RESERVED_UNSENT BEFORE ingesting completion (which triggers async send gate).
        deadline = time.monotonic() + 3.0
        raw_comps: list[LocalCommitCompletion] = []
        while not raw_comps and time.monotonic() < deadline:
            raw_comps.extend(lane.drain_completions())
            if not raw_comps:
                time.sleep(0.01)
        assert len(raw_comps) == 1 and isinstance(raw_comps[0].payload, ReservedProvisional)
        rec = ledger.get_responsibility(acq_b)
        assert rec is not None and rec.state.value == "RESERVED_UNSENT"
        assert coord.ingest_local_completion(raw_comps[0], now_mono=10.0)
        _drain_into(lane, coord, expect=1)

        # Even if an uncaught exception escapes run_tick(), active_borrow_grants is cleared in finally.
        st.active_borrow_grants["gpu"] = object()  # type: ignore[assignment]
        orig = coord._sync_roster
        coord._sync_roster = lambda _errs=None: (_ for _ in ()).throw(RuntimeError("boom"))  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="boom"):
            coord.run_tick(now_mono=3.0)
        coord._sync_roster = orig  # type: ignore[method-assign]
        assert st.active_borrow_grants == {}
    finally:
        lane.stop()


@pytest.mark.parametrize("borrow_first", [True, False])
def test_primary_beats_conflicting_borrow_in_both_queue_orders(tmp_path: Path, borrow_first: bool) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        b1, b2 = _binding(1, tmp_path), _binding(2, tmp_path)
        st = _state([b1, b2])
        bk1, bk2 = list(st.bindings)
        _prove_primary_empty(st, bk1)
        _prove_primary_empty(st, bk2)
        coord = DispatchCoordinator(st, FakeProjectPort(), lane, ledger=ledger, machine_name=MACH_1)
        acq_p, acq_b = AcquisitionId("acq-prio-p001"), AcquisitionId("acq-prio-b001")
        p_prop = _make_claim_proposal(bk1, tmp_path, role="primary", acq_id=acq_p, task_idx=1, gpu_ids=(0,))
        b_prop = _make_claim_proposal(bk2, tmp_path, role="borrow", acq_id=acq_b, task_idx=2, gpu_ids=(0,))
        for prop in (b_prop, p_prop) if borrow_first else (p_prop, b_prop):
            coord.queue_claim_proposal(prop)
        summary = coord.run_tick(now_mono=1.0, enable_renewals=False, enable_snapshots=False)
        assert summary.borrow_grants_issued == 0
        assert len(coord._claims) == 1
        assert coord._claims[0].reserve_request.admission_role == "borrow"
        comps = _drain_into(lane, coord, expect=1)
        assert isinstance(comps[0].payload, ReservedProvisional)
        assert comps[0].commit_key == acq_p
    finally:
        lane.stop()


def test_waiting_for_idle_exit_yields_lock_free(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path, with_lease=True)
    lane = LocalCommitLane(ledger)
    try:
        from qqtools.plugins.qexp.machine import IdleInstanceId

        idle_cfg = {
            "schema_version": 2,
            "enabled": True,
            "revision": 1,
            "gpu_ids": [0],
            "command_argv": [sys.executable, "-c", "pass"],
        }
        atomic_replace_json(paths.idle_job_config_file, idle_cfg, max_bytes=65_536, mode=0o644)
        gpu_rec = GpuPolicyRecord(2, Revision(1), "explicit", (0,), NOW_UTC)
        atomic_replace_json(paths.gpu_policy_file, gpu_rec.to_dict(), max_bytes=65_536, mode=0o644)
        gpu_fp = compute_gpu_policy_fingerprint(gpu_rec)
        cfg_dig = Digest(canonical_json_digest(idle_cfg))
        scope = os_env.current_process_scope()
        obs = os_env.observe_process_identity(sys.modules["os"].getpid())
        assert obs.stat is not None
        prep = PreemptiblePrepareRequest(
            idle_instance_id=IdleInstanceId("idle-001"),
            owner_instance_id=INSTANCE_1,
            owner_identity=LeaseOwnerIdentity(
                scope.host_id, BootId(scope.boot_id), scope.pid_ns_inode, obs.stat.pid, obs.stat.start_time_ticks
            ),
            runtime_generation=1,
            resolved_gpu_ids=(0,),
            idle_config_revision=Revision(1),
            agent_config_revision=Revision(1),
            gpu_policy_revision=Revision(1),
            gpu_policy_fingerprint=gpu_fp,
            expected_demand_revision=Revision(0),
            handoff_membership_rev=0,
            config_digest=cfg_dig,
            stop_timeout_seconds=5.0,
        )
        res = ledger.begin_preemptible_lease(
            prep,
            capabilities=LOCAL_CAPS,
            handoff_check=lambda: HandoffFenceSnapshot(0, 0),
            visible_gpu_ids=(0,),
        )
        assert isinstance(res, PreemptiblePrepareCommitted)

        b1 = _binding(1, tmp_path)
        st = _state([b1])
        bk1 = next(iter(st.bindings))
        port = FakeProjectPort()
        preempted: list[Any] = []
        coord = DispatchCoordinator(st, port, lane, machine_name=MACH_1, on_idle_preemption_needed=preempted.append)
        coord.queue_claim_proposal(_make_claim_proposal(bk1, tmp_path, role="primary", gpu_ids=(0,)))
        coord.run_tick(now_mono=1.0, enable_renewals=False, enable_snapshots=False)
        _drain_into(lane, coord, expect=1)

        assert len(preempted) == 1
        assert coord.idle_preemption_requests_total == 1
        assert port.submitted == []
        s2 = coord.run_tick(now_mono=2.0, enable_renewals=False, enable_snapshots=False)
        assert s2.idle_preemption_requests == 1
    finally:
        lane.stop()


def test_commit_send_gate_and_authority_fencing(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        b1, b2 = _binding(1, tmp_path), _binding(2, tmp_path)
        st = _state([b1, b2])
        bk1, bk2 = list(st.bindings)
        port = FakeProjectPort()
        faults = FaultStore()
        coord = DispatchCoordinator(st, port, lane, fault_store=faults, machine_name=MACH_1)

        # Happy path: reserve -> commit_send_gate -> _ready_gates -> run_tick() -> AdmitSend -> CommitClaim.
        acq_ok = AcquisitionId("acq-happy-0001")
        claim_req = _reserve_and_dispatch_claim(
            coord, lane, bk1, tmp_path, acq_id=acq_ok, task_idx=1, gpu_id=0, port=port
        )
        tid = claim_req.payload.task_id
        ev = port.complete(
            claim_req,
            effect=EffectStatus.COMMITTED,
            payload=CommitClaimResponsePayload(
                tid, acq_ok, TxDecisionStatus.COMMITTED, AttemptId(tid, 1), FencingToken(1)
            ),
        )
        assert coord.ingest_port_event(ev, now_mono=2.5)
        _drain_into(lane, coord, expect=1)  # MarkClaimCommitted
        rec = ledger.get_responsibility(acq_ok)
        assert rec is not None and rec.state.value == "AUTH_PENDING"

        # Stale fencing cases: epoch bump, registry_revision bump, binding_enabled=False, owner_instance_id replacement.
        for idx, mutate in enumerate(
            (
                lambda s: setattr(s, "executor_epoch", Epoch(s.executor_epoch.value + 1)),
                lambda s: setattr(s, "registry_revision", Revision(s.registry_revision.value + 1)),  # type: ignore[union-attr]
                lambda s: setattr(s.bindings[bk1], "binding", _binding(1, tmp_path, enabled=False)),
                lambda s: setattr(s, "instance_id", INSTANCE_2),
            ),
            start=2,
        ):
            st.bindings[bk1].binding = _binding(1, tmp_path, enabled=True)
            acq_s = AcquisitionId(f"acq-stale-{idx:04d}")
            pl = _make_claim_proposal(bk1, tmp_path, acq_id=acq_s, task_idx=idx, gpu_ids=(idx,))
            rv = ledger.reserve_provisional(pl.reserve_request, capabilities=LOCAL_CAPS)
            assert isinstance(rv, ReservedProvisional)
            creq = coord._mk_req(
                bk1,
                OperationKind.COMMIT_CLAIM,
                CommitClaimRequestPayload(
                    pl.reserve_request.task_id, acq_s, MACH_1, "gpu", pl.expected_task_rev, DIG_1, (idx,), 0
                ),
            )
            oid = coord.prepare_and_submit_send_gate(
                creq, acquisition_id=acq_s, expected_rev=ExpectedRevision(Revision(rv.record.rev)), now_mono=5.0
            )
            assert oid is not None
            before_sent = len(port.submitted)
            mutate(st)
            _drain_into(lane, coord, expect=1)
            coord.run_tick(now_mono=6.0, enable_renewals=False, enable_snapshots=False)
            assert len(port.submitted) == before_sent
            after_rec = ledger.get_responsibility(acq_s)
            assert after_rec is not None and after_rec.state.value == "MAY_HAVE_SENT"

        # Mismatched completion binding_key and missing completion identity MUST NOT substitute sp.*!
        st.instance_id = INSTANCE_1
        st.bindings[bk1].binding = _binding(1, tmp_path, enabled=True)
        for idx, override_bk in enumerate((bk2, None), start=6):
            acq_m = AcquisitionId(f"acq-idbad-{idx:04d}")
            pl = _make_claim_proposal(bk1, tmp_path, acq_id=acq_m, task_idx=idx, gpu_ids=(idx,))
            rv = ledger.reserve_provisional(pl.reserve_request, capabilities=LOCAL_CAPS)
            assert isinstance(rv, ReservedProvisional)
            creq = coord._mk_req(
                bk1,
                OperationKind.COMMIT_CLAIM,
                CommitClaimRequestPayload(
                    pl.reserve_request.task_id, acq_m, MACH_1, "gpu", pl.expected_task_rev, DIG_1, (idx,), 0
                ),
            )
            from qqtools.plugins.qexp.agent.dispatch import PendingSendGate

            oid = OperationId(f"op-idbad-{idx:04d}")
            sp = coord._gate.prepare_gate_spec(
                creq,
                acquisition_id=acq_m,
                expected_rev=ExpectedRevision(Revision(rv.record.rev)),
                executor_epoch=st.executor_epoch,
                owner_instance_id=st.instance_id,
            )
            pend = PendingSendGate(oid, sp, creq)
            coord._gates[(oid, acq_m)] = pend
            real_g = ledger.commit_send_gate(
                acq_m,
                pend.spec.expected_rev,
                capabilities=LOCAL_CAPS,
                tx_id=pend.spec.tx_id,
                epoch=pend.spec.executor_epoch,
                request_id=pend.spec.request_id,
            )
            assert isinstance(real_g, SendGateCommitted)
            bad_comp = LocalCommitCompletion(
                commit_key=acq_m,
                expected_rev=pend.spec.expected_rev,
                op_id=oid,
                owner_instance_id=st.instance_id,
                executor_epoch=st.executor_epoch,
                registry_revision=st.registry_revision,  # type: ignore[arg-type]
                binding_key=override_bk,
                kind=LocalCommitKind.COMMIT_SEND_GATE,
                outcome="committed",
                new_rev=Revision(real_g.record.rev),
                tx_id=pend.spec.tx_id,
                request_id=pend.spec.request_id,
                payload=real_g,
            )
            before_sent = len(port.submitted)
            assert coord.ingest_local_completion(bad_comp, now_mono=8.0)
            assert len(port.submitted) == before_sent

        details = [s.detail for s in coord.stale_gate_completions]
        assert "binding_key mismatch" in details
        assert "gate_completion_missing_identity" in details

        # Proposal identity mismatch (wrong shared_root & wrong expected_registry_revision) rejected before reserve!
        before_stale = len(coord.stale_gate_completions)
        coord.queue_claim_proposal(
            _make_claim_proposal(
                bk1,
                tmp_path,
                acq_id=AcquisitionId("acq-bad-root"),
                task_idx=9,
                gpu_ids=(1,),
                shared_root=tmp_path / "wrong-root",
            )
        )
        coord.queue_claim_proposal(
            _make_claim_proposal(
                bk1, tmp_path, acq_id=AcquisitionId("acq-bad-rev"), task_idx=10, gpu_ids=(2,), expected_reg_rev=99
            )
        )
        coord.run_tick(now_mono=9.0, enable_renewals=False, enable_snapshots=False)
        assert len(coord.stale_gate_completions) == before_stale + 2
        assert ledger.get_responsibility(AcquisitionId("acq-bad-root")) is None
        assert ledger.get_responsibility(AcquisitionId("acq-bad-rev")) is None
        assert any(f.code == AgentReasonCode.LOCAL_COMMIT_STALE_COMPLETION.value for f in faults.active)
    finally:
        lane.stop()


def test_claim_rejection_cleaned_and_unknown_effect(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        b1 = _binding(1, tmp_path)
        st = _state([b1])
        bk1 = next(iter(st.bindings))
        port = FakeProjectPort()
        coord = DispatchCoordinator(st, port, lane, ledger=ledger, machine_name=MACH_1)

        # SEALED_REJECTED with PROVEN_NO_EFFECT unlinks MAY_HAVE_SENT cleanly via MarkClaimProvenNoEffect.
        acq_rej = AcquisitionId("acq-rej-0001")
        req_rej = _reserve_and_dispatch_claim(
            coord, lane, bk1, tmp_path, acq_id=acq_rej, task_idx=1, gpu_id=1, port=port
        )
        ev_rej = port.complete(
            req_rej,
            effect=EffectStatus.PROVEN_NO_EFFECT,
            payload=CommitClaimResponsePayload(req_rej.payload.task_id, acq_rej, TxDecisionStatus.SEALED_REJECTED),
        )
        assert coord.ingest_port_event(ev_rej, now_mono=3.0)
        _drain_into(lane, coord, expect=1)
        assert ledger.get_responsibility(acq_rej) is None

        # R2 P1 #1: TASK_CLEANED MUST NOT apply MarkClaimProvenNoEffect — hold & route to tombstone verification / #7.
        acq_cln = AcquisitionId("acq-cln-0002")
        req_cln = _reserve_and_dispatch_claim(
            coord, lane, bk1, tmp_path, acq_id=acq_cln, task_idx=2, gpu_id=2, port=port, now_mono=5.0
        )
        ev_cln = port.complete(
            req_cln,
            effect=EffectStatus.PROVEN_NO_EFFECT,
            payload=CommitClaimResponsePayload(req_cln.payload.task_id, acq_cln, TxDecisionStatus.TASK_CLEANED),
        )
        assert coord.ingest_port_event(ev_cln, now_mono=7.0)
        rec_cln = ledger.get_responsibility(acq_cln)
        assert rec_cln is not None and rec_cln.state.value == "MAY_HAVE_SENT"
        assert acq_cln in coord.pending_tombstone_verifications
        coord.run_tick(now_mono=8.0, enable_renewals=False, enable_snapshots=False)
        recon_cln = port.submitted[-1][0]
        assert recon_cln.operation_kind is OperationKind.RECONCILE_TX
        recon_ev = port.complete(
            recon_cln,
            effect=EffectStatus.PROVEN_NO_EFFECT,
            payload=ReconcileTxResponsePayload(
                TxSubjectKind.COMMIT_CLAIM,
                req_cln.payload.task_id,
                None,
                acq_cln,
                req_cln.tx_id,
                DIG_1,
                TxDecisionStatus.TASK_CLEANED,
                "task_cleaned",
            ),
        )
        assert coord.ingest_port_event(recon_ev, now_mono=8.5)
        rec_cln_after = ledger.get_responsibility(acq_cln)
        assert rec_cln_after is not None and rec_cln_after.state.value == "MAY_HAVE_SENT"
        assert all(
            wi.operation_kind is OperationKind.OBSERVE_SCOPE_STATE for wi, _ in coord._port_q
        )  # Zero RECONCILE_TX tight loop!
        coord._port_q.clear()
        coord.pending_tombstone_verifications.clear()

        # UNKNOWN effect and STALE_FENCED authority keep MAY_HAVE_SENT and enqueue #7 ReconcileTx.
        for idx, (eff, auth) in enumerate(
            ((EffectStatus.UNKNOWN, AuthorityStatus.CURRENT), (EffectStatus.COMMITTED, AuthorityStatus.STALE_FENCED)),
            start=3,
        ):
            acq = AcquisitionId(f"acq-unk-{idx:04d}")
            t_now = 10.0 * idx
            req = _reserve_and_dispatch_claim(
                coord, lane, bk1, tmp_path, acq_id=acq, task_idx=idx, gpu_id=idx, port=port, now_mono=t_now
            )
            ev = port.complete(req, effect=eff, payload=None)
            if auth is not AuthorityStatus.CURRENT:
                ev = PortEvent(
                    ev.request_id,
                    ev.tx_id,
                    ev.operation_kind,
                    ev.binding_key,
                    ev.executor_epoch,
                    ev.registry_revision,
                    auth,
                    eff,
                    ev.reason,
                    None,
                    0,
                    t_now + 2.0,
                )
            assert coord.ingest_port_event(ev, now_mono=t_now + 2.0)
            rec = ledger.get_responsibility(acq)
            assert rec is not None and rec.state.value == "MAY_HAVE_SENT"
            coord.run_tick(now_mono=t_now + 3.0, enable_renewals=False, enable_snapshots=False)
            recon = port.submitted[-1][0]
            assert recon.operation_kind is OperationKind.RECONCILE_TX
            assert isinstance(recon.payload, ReconcileTxRequestPayload)
            assert recon.payload.acquisition_id == acq
            assert coord.ingest_port_event(
                port.complete(
                    recon,
                    effect=EffectStatus.PROVEN_NO_EFFECT,
                    payload=ReconcileTxResponsePayload(
                        TxSubjectKind.COMMIT_CLAIM,
                        req.payload.task_id,
                        None,
                        acq,
                        req.tx_id,
                        DIG_1,
                        TxDecisionStatus.SEALED_REJECTED,
                        "sealed_rejected",
                    ),
                ),
                now_mono=t_now + 3.5,
            )
            _drain_into(lane, coord, expect=1)
            assert ledger.get_responsibility(acq) is None
    finally:
        lane.stop()


def test_ready_gate_pool_admission_busy_yield_and_submit_failure(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        b1 = _binding(1, tmp_path)
        st = _state([b1])
        bk1 = next(iter(st.bindings))
        port = FakeProjectPort()
        coord = DispatchCoordinator(st, port, lane, machine_name=MACH_1)

        # Interleaving: reserve -> renewal occupies bk1 -> gate commits -> retained until renewal finishes -> dispatched.
        acq = AcquisitionId("acq-inter-0001")
        coord.queue_claim_proposal(_make_claim_proposal(bk1, tmp_path, acq_id=acq, task_idx=1, gpu_ids=(0,)))
        coord.run_tick(now_mono=1.0, enable_renewals=False, enable_snapshots=False)
        _drain_into(lane, coord, expect=1)  # reserve done -> gate queued
        occ_req = coord._mk_req(bk1, OperationKind.OBSERVE_SCOPE_STATE, None)
        port.in_flight[bk1] = occ_req
        _drain_into(lane, coord, expect=1)  # gate committed while binding occupied!
        assert len(coord._ready_gates) == 1 and port.submitted == []
        coord.run_tick(now_mono=2.0, enable_renewals=False, enable_snapshots=False)
        assert len(coord._ready_gates) == 1 and port.submitted == []
        port.in_flight.pop(bk1, None)
        coord.run_tick(now_mono=3.0, enable_renewals=False, enable_snapshots=False)
        assert len(port.submitted) == 1 and port.submitted[0][0].operation_kind is OperationKind.COMMIT_CLAIM
        first_claim = port.submitted[0][0]
        assert coord.ingest_port_event(
            port.complete(
                first_claim,
                effect=EffectStatus.PROVEN_NO_EFFECT,
                payload=CommitClaimResponsePayload(first_claim.payload.task_id, acq, TxDecisionStatus.SEALED_REJECTED),
            ),
            now_mono=3.5,
        )
        _drain_into(lane, coord, expect=1)

        # busy_yield on RESERVE_PROVISIONAL retries proposal instead of dropping.
        prop = _make_claim_proposal(bk1, tmp_path, acq_id=AcquisitionId("acq-by-res"), task_idx=2, gpu_ids=(1,))
        op_r = OperationId("op-by-res")
        coord._reserves[(op_r, AcquisitionId("acq-by-res"))] = prop
        by_res = LocalCommitCompletion(
            commit_key=AcquisitionId("acq-by-res"),
            expected_rev=None,
            op_id=op_r,
            owner_instance_id=st.instance_id,
            executor_epoch=st.executor_epoch,
            registry_revision=st.registry_revision,  # type: ignore[arg-type]
            binding_key=bk1,
            kind=LocalCommitKind.RESERVE_PROVISIONAL,
            outcome="busy_yield",
            new_rev=None,
        )
        assert coord.ingest_local_completion(by_res, now_mono=4.0)
        assert coord._claims and coord._claims[0].reserve_request.acquisition_id == AcquisitionId("acq-by-res")
        coord._claims.clear()

        # busy_yield on COMMIT_SEND_GATE retries gate via _gate_retry_q on next run_tick().
        acq_bg = AcquisitionId("acq-by-gate")
        pl_bg = _make_claim_proposal(bk1, tmp_path, acq_id=acq_bg, task_idx=3, gpu_ids=(2,))
        rv_bg = ledger.reserve_provisional(pl_bg.reserve_request, capabilities=LOCAL_CAPS)
        assert isinstance(rv_bg, ReservedProvisional)
        creq = coord._mk_req(
            bk1,
            OperationKind.COMMIT_CLAIM,
            CommitClaimRequestPayload(
                pl_bg.reserve_request.task_id, acq_bg, MACH_1, "gpu", pl_bg.expected_task_rev, DIG_1, (2,), 0
            ),
        )
        from qqtools.plugins.qexp.agent.dispatch import PendingSendGate

        op_bg = OperationId("op-by-gate")
        sp_bg = coord._gate.prepare_gate_spec(
            creq,
            acquisition_id=acq_bg,
            expected_rev=ExpectedRevision(Revision(rv_bg.record.rev)),
            executor_epoch=st.executor_epoch,
            owner_instance_id=st.instance_id,
        )
        coord._gates[(op_bg, acq_bg)] = PendingSendGate(op_bg, sp_bg, creq)
        by_gate = LocalCommitCompletion(
            commit_key=acq_bg,
            expected_rev=sp_bg.expected_rev,
            op_id=op_bg,
            owner_instance_id=st.instance_id,
            executor_epoch=st.executor_epoch,
            registry_revision=st.registry_revision,  # type: ignore[arg-type]
            binding_key=bk1,
            kind=LocalCommitKind.COMMIT_SEND_GATE,
            outcome="busy_yield",
            new_rev=None,
        )
        assert coord.ingest_local_completion(by_gate, now_mono=4.5)
        assert len(coord._gate_retry_q) == 1
        port.fail_on = lambda r: (
            RuntimeError("post_commit_boom") if r.operation_kind is OperationKind.COMMIT_CLAIM else None
        )
        s_retry = coord.run_tick(now_mono=5.0, enable_renewals=False, enable_snapshots=False)
        assert s_retry.errors == ()
        assert len(coord._gate_retry_q) == 0
        _drain_into(lane, coord, expect=1)
        s_fail = coord.run_tick(now_mono=6.0, enable_renewals=False, enable_snapshots=False)
        assert any("port_submit:CommitClaim:RuntimeError" in e for e in s_fail.errors)
        port.fail_on = None
        coord.run_tick(now_mono=7.0, enable_renewals=False, enable_snapshots=False)
        assert port.submitted[-1][0].operation_kind is OperationKind.RECONCILE_TX
    finally:
        lane.stop()


def test_degraded_lane_blocks_new_admission_and_launches_but_keeps_maintenance(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger, slow_threshold_s=0.1)
    gate = threading.Event()
    entered = threading.Event()
    try:
        b1, b2 = _binding(1, tmp_path), _binding(2, tmp_path)
        st = _state([b1, b2])
        bk1, bk2 = list(st.bindings)
        port = FakeProjectPort()
        coord = DispatchCoordinator(st, port, lane, machine_name=MACH_1)

        # Stall LocalCommitLane worker with a blocking dummy op.
        from qqtools.plugins.qexp.agent.local_lanes import LocalCommitOp

        def _block(_lg: CapacityLedger) -> bool:
            entered.set()
            gate.wait(timeout=5.0)
            return True

        assert lane.submit(
            AcquisitionId("acq-stall-0001"),
            None,
            op_id=OperationId("op-stall"),
            owner_instance_id=INSTANCE_1,
            executor_epoch=Epoch(1),
            registry_revision=Revision(1),
            binding_key=bk1,
            op=LocalCommitOp(LocalCommitKind.APPLY_TRANSITION, _block),
            now_mono=1.0,
        )
        assert entered.wait(timeout=2.0)

        coord.queue_claim_proposal(_make_claim_proposal(bk1, tmp_path, acq_id=AcquisitionId("acq-blocked")))
        tkt = LaunchTicket(
            bk1.project_id,
            TaskId("000000009001"),
            AttemptId(TaskId("000000009001"), 1),
            AcquisitionId("acq-launch-9001"),
            FencingToken(1),
            LaunchId("lnch-9001"),
            (sys.executable, "-c", "pass"),
            tmp_path,
        )
        launcher = DetachedRunnerLauncher(start_reaper=False)
        coord._lnch = launcher
        coord.queue_launch_ticket(tkt)
        # Queue a #7 ReconcileTx request — must keep flowing while degraded!
        recon_req = coord._mk_req(
            bk2,
            OperationKind.RECONCILE_TX,
            ReconcileTxRequestPayload(
                "execution_reconcile", TxSubjectKind.COMMIT_CLAIM, TaskId("000000000002"), TxId("1" * 32), DIG_1
            ),
        )
        coord.queue_port_request(recon_req)

        summary = coord.run_tick(now_mono=2.0, enable_renewals=True, enable_snapshots=False)
        assert summary.degraded_admission_active
        assert summary.launched_attempts == 0
        assert summary.admitted_claims == 0
        assert summary.submitted_port_requests >= 2
        ops = {r.operation_kind for r, _ in port.submitted}
        assert OperationKind.RECONCILE_TX in ops
        assert OperationKind.VALIDATE_AND_RENEW_REGISTRATION in ops
        assert OperationKind.COMMIT_CLAIM not in ops
        assert len(coord._claims) == 1 and len(coord._launches) == 1

        gate.set()
        _drain_into(lane, coord, expect=1)
        launcher.close()
    finally:
        gate.set()
        lane.stop()


def test_65_plus_binding_fair_rotation_without_cursor_pinning(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        bindings = [_binding(i, tmp_path) for i in range(1, 69)]
        st = _state(bindings)
        keys = list(st.bindings)
        bk1, bk2, bk65 = keys[0], keys[1], keys[64]
        port = FakeProjectPort(free_slots=4)
        coord = DispatchCoordinator(st, port, lane, machine_name=MACH_1)

        # Pin #1 as hung/in-flight and mark #2 as UNKNOWN.
        hung_req = coord._mk_req(bk1, OperationKind.OBSERVE_SCOPE_STATE, None)
        port.in_flight[bk1] = hung_req
        coord.mark_renewal_unknown(bk2, now_mono=1.0, reason="timeout")

        seen: set[BindingKey] = set()
        for tick in range(24):
            now = 1.0 + tick * 0.01
            coord.run_tick(now_mono=now, enable_renewals=True, enable_snapshots=False)
            for req, _ in list(port.submitted):
                if req.binding_key in port.in_flight and req.binding_key != bk1:
                    seen.add(req.binding_key)
                    if req.binding_key == bk2:
                        ev = port.complete(req, effect=EffectStatus.UNKNOWN, payload=None)
                    else:
                        pl = ValidateAndRenewRegistrationResponsePayload(
                            "renew", MACH_1, req.binding_key.binding_gen, Revision(2), True
                        )
                        ev = port.complete(req, effect=EffectStatus.COMMITTED, payload=pl)
                    coord.ingest_port_event(ev, now_mono=now + 0.005)

        assert bk65 in seen
        assert keys[67] in seen
        renewed = set(coord.renewed_binding_keys())
        assert bk1 not in renewed
        assert bk2 not in renewed
        assert bk65 in renewed
        assert coord.renewal_health(bk1).status == "owner_occupied"  # type: ignore[union-attr]
        assert coord.renewal_health(bk2).status == "unknown"  # type: ignore[union-attr]
        assert RENEWAL_ROTATION_WINDOW == 64
    finally:
        lane.stop()


def test_due_snapshot_uses_future_io_deadline_with_mixed_traffic(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        b1, b2, b3, b4 = _binding(1, tmp_path), _binding(2, tmp_path), _binding(3, tmp_path), _binding(4, tmp_path)
        st = _state([b1, b2, b3, b4])
        bk1, bk2, bk3, bk4 = list(st.bindings)
        port = FakeProjectPort(free_slots=4)
        port.now_mono = 10.0
        coord = DispatchCoordinator(st, port, lane, machine_name=MACH_1)
        coord._sync_roster()
        coord._snaps[bk3].due = 99.0
        coord._snaps[bk4].due = 99.0
        maint_req = coord._mk_req(
            bk3,
            OperationKind.RECONCILE_TX,
            ReconcileTxRequestPayload(
                "execution_reconcile", TxSubjectKind.COMMIT_CLAIM, TaskId("000000000003"), TxId("9" * 32), DIG_1
            ),
        )
        coord.queue_port_request(maint_req)
        # Default run_tick() mixes due snapshots (bk1, bk2 with t.due=0.0 < now=10.0), maintenance (bk3), and renewal (bk4).
        before = max(time.monotonic(), 10.0)
        s = coord.run_tick(now_mono=10.0, enable_renewals=True, enable_snapshots=True)
        after = max(time.monotonic(), 10.0)
        assert s.errors == ()
        assert s.submitted_port_requests == 4
        # R3 P1 #5: EVERY submitted PortRequest (not only snapshots) has a bounded <= 0.5s transport deadline!
        assert all(
            r.submit_deadline_mono is not None
            and before < r.submit_deadline_mono <= after + MAX_PORT_SUBMIT_BUDGET_SECONDS
            for r, _ in port.submitted
        )
        snap_reqs = [r for r, _ in port.submitted if r.operation_kind is OperationKind.PUBLISH_MACHINE_SNAPSHOT]
        assert len(snap_reqs) >= 1 and s.snapshot_boosts == len(snap_reqs)
        assert all(r.deadline_mono is None for r in snap_reqs)
        assert DEFAULT_PORT_IO_TIMEOUT_SECONDS == 0.25 and MAX_PORT_SUBMIT_BUDGET_SECONDS == 0.5
        with pytest.raises(ValidationError):
            DispatchCoordinator(st, port, lane, machine_name=MACH_1, port_io_timeout_seconds=10.0)
        assert any(r.binding_key == bk3 and r.operation_kind is OperationKind.RECONCILE_TX for r, _ in port.submitted)
        assert any(
            r.binding_key == bk4 and r.operation_kind is OperationKind.VALIDATE_AND_RENEW_REGISTRATION
            for r, _ in port.submitted
        )
        # Caller-queued request with 99s deadline is tightened to <= after + 0.5s before port.submit().
        for r, _ in list(port.submitted):
            coord.ingest_port_event(port.complete(r, effect=EffectStatus.COMMITTED, payload=None), now_mono=10.5)
        long_req = coord._mk_req(
            bk3,
            OperationKind.RECONCILE_TX,
            ReconcileTxRequestPayload(
                "execution_reconcile", TxSubjectKind.COMMIT_CLAIM, TaskId("000000000003"), TxId("8" * 32), DIG_1
            ),
            dl=max(time.monotonic(), 11.0) + 99.0,
        )
        coord.queue_port_request(long_req)
        b2 = max(time.monotonic(), 11.0)
        coord.run_tick(now_mono=11.0, enable_renewals=False, enable_snapshots=False)
        a2 = max(time.monotonic(), 11.0)
        tightened = port.submitted[-1][0]
        assert tightened.deadline_mono == long_req.deadline_mono
        assert (
            tightened.submit_deadline_mono is not None
            and b2 < tightened.submit_deadline_mono <= a2 + MAX_PORT_SUBMIT_BUDGET_SECONDS
        )
    finally:
        lane.stop()


def test_single_port_submit_failure_isolates_and_retires_healthy_items(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        b1, b2, b3 = _binding(1, tmp_path), _binding(2, tmp_path), _binding(3, tmp_path)
        st = _state([b1, b2, b3])
        bk1, bk2, bk3 = list(st.bindings)
        port = FakeProjectPort(free_slots=4)
        port.fail_on = lambda r: RuntimeError("boom_item2") if r.binding_key == bk2 else None
        coord = DispatchCoordinator(st, port, lane, machine_name=MACH_1)
        for idx, bk in enumerate((bk1, bk2, bk3), start=1):
            coord.queue_port_request(
                coord._mk_req(
                    bk,
                    OperationKind.RECONCILE_TX,
                    ReconcileTxRequestPayload(
                        "execution_reconcile",
                        TxSubjectKind.COMMIT_CLAIM,
                        TaskId(f"00000000{idx:04d}"),
                        TxId(f"{idx}" * 32),
                        DIG_1,
                    ),
                )
            )
        s1 = coord.run_tick(now_mono=1.0, enable_renewals=False, enable_snapshots=False)
        assert s1.submitted_port_requests == 2
        assert {r.binding_key for r, _ in port.submitted} == {bk1, bk3}
        assert any("port_submit:ReconcileTx:RuntimeError" in e for e in s1.errors)
        assert not coord._port_q
        s2 = coord.run_tick(now_mono=2.0, enable_renewals=False, enable_snapshots=False)
        assert s2.submitted_port_requests == 0
    finally:
        lane.stop()


def test_external_submit_failure_callback_exception_isolated(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        b1, b2 = _binding(1, tmp_path), _binding(2, tmp_path)
        st = _state([b1, b2])
        bk1, bk2 = list(st.bindings)
        port = FakeProjectPort(free_slots=4)
        port.fail_on = lambda r: RuntimeError("submit_boom") if r.binding_key == bk1 else None
        coord = DispatchCoordinator(st, port, lane, machine_name=MACH_1)

        def _broken_cb(_req: Any, _exc: Exception) -> None:
            raise ValueError("callback_boom")

        coord.set_external_submit_failure_callback(_broken_cb)
        coord.queue_external_port_request(
            coord._mk_req(
                bk1,
                OperationKind.OBSERVE_SCOPE_STATE,
                ObserveScopeStateRequestPayload("attempt", task_id=TaskId("000000000001")),
            )
        )
        coord.queue_port_request(
            coord._mk_req(
                bk2,
                OperationKind.RECONCILE_TX,
                ReconcileTxRequestPayload(
                    "execution_reconcile",
                    TxSubjectKind.COMMIT_CLAIM,
                    TaskId("000000000002"),
                    TxId("2" * 32),
                    DIG_1,
                ),
            )
        )
        summary = coord.run_tick(now_mono=1.0, enable_renewals=False, enable_snapshots=False)
        assert summary.submitted_port_requests == 1
        assert [r.binding_key for r, _ in port.submitted] == [bk2]
        assert any("external_submit_failure_cb:ObserveScopeState:ValueError" in e for e in summary.errors)
        assert not coord._port_q
    finally:
        lane.stop()


def test_supervision_intent_and_bidirectional_fault_isolation(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.isolation import ObserveScopeStateResponsePayload, WorkIntent
    from qqtools.plugins.qexp.kernel import ProofVerdict

    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        b1 = _binding(1, tmp_path)
        st = _state([b1])
        bk1 = next(iter(st.bindings))
        port = FakeProjectPort(free_slots=4)
        faults = FaultStore()
        coord = DispatchCoordinator(st, port, lane, fault_store=faults, machine_name=MACH_1)

        # B1: internal explicit intent cannot inject a custom backoff_scope.
        internal_req = coord._mk_req(
            bk1, OperationKind.OBSERVE_SCOPE_STATE, ObserveScopeStateRequestPayload("scope_fence")
        )
        internal_custom = WorkIntent(
            bk1,
            "background",
            OperationKind.OBSERVE_SCOPE_STATE,
            "scope_fence",
            ("k",),
            backoff_scope="custom_internal_scope",
        )
        coord.queue_port_request(internal_req, intent=internal_custom)
        assert coord._port_q[-1][0].backoff_scope is None
        coord._port_q.clear()
        acq_g = AcquisitionId("acq-gate-scope-norm")
        g_prop = _make_claim_proposal(bk1, tmp_path, acq_id=acq_g, task_idx=9, gpu_ids=(0,))
        rv_g = ledger.reserve_provisional(g_prop.reserve_request, capabilities=LOCAL_CAPS)
        assert isinstance(rv_g, ReservedProvisional)
        g_req = coord._mk_req(
            bk1,
            OperationKind.COMMIT_CLAIM,
            CommitClaimRequestPayload(
                g_prop.reserve_request.task_id, acq_g, MACH_1, "gpu", g_prop.expected_task_rev, DIG_1, (0,), 0
            ),
        )
        g_wi = WorkIntent(
            bk1, "primary", OperationKind.COMMIT_CLAIM, "claim", ("k",), backoff_scope="custom_gate_scope"
        )
        g_oid = coord.prepare_and_submit_send_gate(
            g_req, acquisition_id=acq_g, expected_rev=ExpectedRevision(Revision(rv_g.record.rev)), work_intent=g_wi
        )
        assert g_oid is not None
        assert coord._gates[(g_oid, acq_g)].work_intent is not None
        assert coord._gates[(g_oid, acq_g)].work_intent.backoff_scope is None
        coord._gates.clear()

        # Fail scope_fence repeatedly (60s cap).
        port.fail_on = lambda _r: RuntimeError("transient_submit_err")
        for i in range(8):
            coord.queue_port_request(
                coord._mk_req(bk1, OperationKind.OBSERVE_SCOPE_STATE, ObserveScopeStateRequestPayload("scope_fence"))
            )
            coord.run_tick(now_mono=10.0 + i * 70.0, enable_renewals=False, enable_snapshots=False)
        assert coord._arb._is_backed_off(bk1, OperationKind.OBSERVE_SCOPE_STATE, 500.0 + 59.0) is True

        # Explicit intent passed to queue_external_port_request keeps caller fields while enforcing scoped backoff.
        ext_req = coord._mk_req(
            bk1,
            OperationKind.OBSERVE_SCOPE_STATE,
            ObserveScopeStateRequestPayload("attempt", task_id=TaskId("000000000001")),
        )
        custom_intent = WorkIntent(
            bk1,
            "authority",
            OperationKind.OBSERVE_SCOPE_STATE,
            "custom_fam",
            ("custom_key",),
            deadline_mono=999.0,
            backoff_scope="wrong_scope",
        )
        coord.queue_external_port_request(ext_req, intent=custom_intent)
        queued_intent, _ = coord._port_q[-1]
        assert queued_intent.service_class == "authority"
        assert queued_intent.work_family == "custom_fam"
        assert queued_intent.deadline_mono == 999.0
        assert queued_intent.backoff_scope == "supervisor_attempt_observe"

        # Even while scope_fence is backed off for 60s, external attempt observe is still selected.
        coord.run_tick(now_mono=510.0, enable_renewals=False, enable_snapshots=False)
        active_faults = {f.subject_key: f for f in faults.active}
        base_sk = f"{bk1.project_id.value}:{bk1.binding_gen.value}"
        sup_sk = f"{base_sk}:supervisor_attempt_observe"
        assert base_sk in active_faults and sup_sk in active_faults
        assert active_faults[base_sk].details["scope_kind"] == "scope_fence"
        assert active_faults[base_sk].details["external_owner"] is False
        assert active_faults[sup_sk].details["scope_kind"] == "attempt"
        assert active_faults[sup_sk].details["external_owner"] is True

        # Direction 1: succeeding supervisor attempt observe resolves ONLY supervisor fault/backoff.
        port.fail_on = None
        ext_req2 = coord._mk_req(
            bk1,
            OperationKind.OBSERVE_SCOPE_STATE,
            ObserveScopeStateRequestPayload("attempt", task_id=TaskId("000000000001")),
        )
        coord.queue_external_port_request(ext_req2)
        assert (
            coord.run_tick(now_mono=511.0, enable_renewals=False, enable_snapshots=False).submitted_port_requests == 1
        )
        ev_unverified = port.complete(
            ext_req2,
            effect=EffectStatus.PROVEN_NO_EFFECT,
            payload=ObserveScopeStateResponsePayload(scope_kind="attempt", verdict=ProofVerdict.UNVERIFIED),
        )
        assert coord.ingest_port_event(ev_unverified, now_mono=511.1) is False
        assert sup_sk not in {f.subject_key for f in faults.active}
        assert base_sk in {f.subject_key for f in faults.active}
        assert coord._arb._is_backed_off(bk1, OperationKind.OBSERVE_SCOPE_STATE, 511.2) is True

        # Direction 2: re-fail supervisor, then succeed default scope_fence; supervisor fault must remain active.
        port.fail_on = lambda _r: TimeoutError("sup_again")
        coord.queue_external_port_request(
            coord._mk_req(
                bk1,
                OperationKind.OBSERVE_SCOPE_STATE,
                ObserveScopeStateRequestPayload("attempt", task_id=TaskId("000000000001")),
            )
        )
        coord.run_tick(now_mono=570.0, enable_renewals=False, enable_snapshots=False)
        assert sup_sk in {f.subject_key for f in faults.active}

        port.fail_on = None
        int_ok_req = coord._mk_req(
            bk1, OperationKind.OBSERVE_SCOPE_STATE, ObserveScopeStateRequestPayload("scope_fence")
        )
        coord.queue_port_request(int_ok_req)
        assert (
            coord.run_tick(now_mono=571.0, enable_renewals=False, enable_snapshots=False).submitted_port_requests == 1
        )
        ev_int_ok = port.complete(
            int_ok_req,
            effect=EffectStatus.PROVEN_NO_EFFECT,
            payload=ObserveScopeStateResponsePayload(
                scope_kind="scope_fence", verdict=ProofVerdict.VERIFIED, scope_vector_digest=DIG_1
            ),
        )
        assert coord.ingest_port_event(ev_int_ok, now_mono=571.1) is True
        assert base_sk not in {f.subject_key for f in faults.active}
        assert sup_sk in {f.subject_key for f in faults.active}
    finally:
        lane.stop()


def test_supervision_event_backoff_semantics_and_stale_authority(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.isolation import ObserveScopeStateResponsePayload
    from qqtools.plugins.qexp.kernel import ProofVerdict

    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        b1 = _binding(1, tmp_path)
        st = _state([b1])
        bk1 = next(iter(st.bindings))
        port = FakeProjectPort(free_slots=4)
        coord = DispatchCoordinator(st, port, lane, machine_name=MACH_1)

        # CURRENT + PROVEN_NO_EFFECT + payload=None (sandbox read-only failure) and CURRENT + UNKNOWN both back off at 5s cap.
        for idx in range(6):
            req = coord._mk_req(
                bk1,
                OperationKind.OBSERVE_SCOPE_STATE,
                ObserveScopeStateRequestPayload("attempt", task_id=TaskId("000000000001")),
            )
            coord.queue_external_port_request(req)
            t = 10.0 + idx * 10.0
            assert (
                coord.run_tick(now_mono=t, enable_renewals=False, enable_snapshots=False).submitted_port_requests == 1
            )
            eff = EffectStatus.PROVEN_NO_EFFECT if idx % 2 == 0 else EffectStatus.UNKNOWN
            ev = port.complete(req, effect=eff, payload=None)
            assert coord.ingest_port_event(ev, now_mono=t + 0.1) is False
        assert coord._arb._is_backed_off(
            bk1, OperationKind.OBSERVE_SCOPE_STATE, 60.1 + 4.9, "supervisor_attempt_observe"
        )
        assert not coord._arb._is_backed_off(
            bk1, OperationKind.OBSERVE_SCOPE_STATE, 60.1 + 5.0, "supervisor_attempt_observe"
        )

        # B2a: STALE_FENCED + PROVEN_NO_EFFECT neither clears nor extends backoff.
        req_stale_clean = coord._mk_req(
            bk1,
            OperationKind.OBSERVE_SCOPE_STATE,
            ObserveScopeStateRequestPayload("attempt", task_id=TaskId("000000000001")),
        )
        coord.queue_external_port_request(req_stale_clean)
        assert coord.run_tick(now_mono=70.0, enable_renewals=False, enable_snapshots=False).submitted_port_requests == 1
        ev_stale_clean = port.complete(
            req_stale_clean,
            authority=AuthorityStatus.STALE_FENCED,
            effect=EffectStatus.PROVEN_NO_EFFECT,
            payload=ObserveScopeStateResponsePayload(scope_kind="attempt", verdict=ProofVerdict.VERIFIED),
        )
        assert coord.ingest_port_event(ev_stale_clean, now_mono=70.1) is False
        assert not coord._arb._is_backed_off(bk1, OperationKind.OBSERVE_SCOPE_STATE, 70.1, "supervisor_attempt_observe")

        # B2b: STALE_FENCED + UNKNOWN still records scoped failure (capped at 5s) since effect is ambiguous.
        req_stale_unk = coord._mk_req(
            bk1,
            OperationKind.OBSERVE_SCOPE_STATE,
            ObserveScopeStateRequestPayload("attempt", task_id=TaskId("000000000001")),
        )
        coord.queue_external_port_request(req_stale_unk)
        assert coord.run_tick(now_mono=80.0, enable_renewals=False, enable_snapshots=False).submitted_port_requests == 1
        ev_stale_unk = port.complete(
            req_stale_unk, authority=AuthorityStatus.STALE_FENCED, effect=EffectStatus.UNKNOWN, payload=None
        )
        assert coord.ingest_port_event(ev_stale_unk, now_mono=80.1) is False
        assert coord._arb._is_backed_off(
            bk1, OperationKind.OBSERVE_SCOPE_STATE, 80.1 + 4.9, "supervisor_attempt_observe"
        )
        assert not coord._arb._is_backed_off(
            bk1, OperationKind.OBSERVE_SCOPE_STATE, 80.1 + 5.0, "supervisor_attempt_observe"
        )

        # Valid CURRENT response clears backoff and resets next failure to 0.5s.
        req_ok = coord._mk_req(
            bk1,
            OperationKind.OBSERVE_SCOPE_STATE,
            ObserveScopeStateRequestPayload("attempt", task_id=TaskId("000000000001")),
        )
        coord.queue_external_port_request(req_ok)
        assert coord.run_tick(now_mono=90.0, enable_renewals=False, enable_snapshots=False).submitted_port_requests == 1
        ev_ok = port.complete(
            req_ok,
            effect=EffectStatus.PROVEN_NO_EFFECT,
            payload=ObserveScopeStateResponsePayload(scope_kind="attempt", verdict=ProofVerdict.VERIFIED),
        )
        assert coord.ingest_port_event(ev_ok, now_mono=90.1) is False
        port.fail_on = lambda _r: TimeoutError("after_reset")
        coord.queue_external_port_request(
            coord._mk_req(
                bk1,
                OperationKind.OBSERVE_SCOPE_STATE,
                ObserveScopeStateRequestPayload("attempt", task_id=TaskId("000000000001")),
            )
        )
        coord.run_tick(now_mono=100.0, enable_renewals=False, enable_snapshots=False)
        assert coord._arb._is_backed_off(bk1, OperationKind.OBSERVE_SCOPE_STATE, 100.4, "supervisor_attempt_observe")
        assert not coord._arb._is_backed_off(
            bk1, OperationKind.OBSERVE_SCOPE_STATE, 100.5, "supervisor_attempt_observe"
        )
    finally:
        lane.stop()


def test_termination_signal_external_vs_internal_backoff_caps(tmp_path: Path) -> None:
    from qqtools.plugins.qexp.isolation import (
        CommitTerminationSignalRequestPayload,
        CommitTerminationSignalResponsePayload,
    )
    from qqtools.plugins.qexp.kernel import AttemptId, FencingToken, OperationId, TxDecisionStatus

    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        b1 = _binding(1, tmp_path)
        st = _state([b1])
        bk1 = next(iter(st.bindings))
        port = FakeProjectPort(free_slots=4)
        coord = DispatchCoordinator(st, port, lane, machine_name=MACH_1)

        tid = TaskId("000000000009")
        att = AttemptId(tid, 1)
        term_pl = CommitTerminationSignalRequestPayload(
            tid, att, FencingToken(1), "cancel_request", OperationId("term-" + "b" * 48), "2026-12-22T00:00:00Z"
        )
        port.fail_on = lambda _r: TimeoutError("busy")
        for idx in range(6):
            coord.queue_external_port_request(coord._mk_req(bk1, OperationKind.COMMIT_TERMINATION_SIGNAL, term_pl))
            coord.run_tick(now_mono=10.0 + idx * 10.0, enable_renewals=False, enable_snapshots=False)
        assert coord._arb._is_backed_off(
            bk1, OperationKind.COMMIT_TERMINATION_SIGNAL, 64.9, "supervisor_termination_signal"
        )
        assert not coord._arb._is_backed_off(
            bk1, OperationKind.COMMIT_TERMINATION_SIGNAL, 65.0, "supervisor_termination_signal"
        )

        # Internal COMMIT_TERMINATION_SIGNAL uses default None scope and 60s cap independently.
        for idx in range(8):
            coord.queue_port_request(coord._mk_req(bk1, OperationKind.COMMIT_TERMINATION_SIGNAL, term_pl))
            coord.run_tick(now_mono=100.0 + idx * 70.0, enable_renewals=False, enable_snapshots=False)
        assert coord._arb._is_backed_off(bk1, OperationKind.COMMIT_TERMINATION_SIGNAL, 590.0 + 59.0, None)
        assert not coord._arb._is_backed_off(
            bk1, OperationKind.COMMIT_TERMINATION_SIGNAL, 590.0 + 1.0, "supervisor_termination_signal"
        )

        # Valid response clears external termination backoff and resets to 0.5s.
        port.fail_on = None
        r_term = coord._mk_req(bk1, OperationKind.COMMIT_TERMINATION_SIGNAL, term_pl)
        coord.queue_external_port_request(r_term)
        assert (
            coord.run_tick(now_mono=600.0, enable_renewals=False, enable_snapshots=False).submitted_port_requests == 1
        )
        ev_ok = port.complete(
            r_term,
            effect=EffectStatus.COMMITTED,
            payload=CommitTerminationSignalResponsePayload(
                tid, att, OperationId("term-" + "b" * 48), TxDecisionStatus.COMMITTED
            ),
        )
        assert coord.ingest_port_event(ev_ok, now_mono=600.1) is False
        port.fail_on = lambda _r: TimeoutError("again")
        coord.queue_external_port_request(coord._mk_req(bk1, OperationKind.COMMIT_TERMINATION_SIGNAL, term_pl))
        coord.run_tick(now_mono=610.0, enable_renewals=False, enable_snapshots=False)
        assert coord._arb._is_backed_off(
            bk1, OperationKind.COMMIT_TERMINATION_SIGNAL, 610.4, "supervisor_termination_signal"
        )
        assert not coord._arb._is_backed_off(
            bk1, OperationKind.COMMIT_TERMINATION_SIGNAL, 610.5, "supervisor_termination_signal"
        )
    finally:
        lane.stop()


def test_binding_removal_isolates_external_callback_and_fault_store_exceptions(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        b1, b2, b3 = _binding(1, tmp_path), _binding(2, tmp_path), _binding(3, tmp_path)
        st = _state([b1, b2, b3])
        bk1, bk2, bk3 = list(st.bindings)
        port = FakeProjectPort(free_slots=4)

        class _ExplodingFaultStore(FaultStore):
            def record(self, *args: Any, **kwargs: Any) -> Any:
                raise RuntimeError("fault_store_boom")

        coord = DispatchCoordinator(st, port, lane, fault_store=_ExplodingFaultStore(), machine_name=MACH_1)

        seen_callbacks: list[BindingKey] = []

        def _flaky_reentrant_cb(req: Any, _exc: Exception) -> None:
            seen_callbacks.append(req.binding_key)
            if req.binding_key == bk1:
                # Re-enqueueing onto _port_q during binding-removal callback must not mutate iterating deque.
                coord.queue_external_port_request(
                    coord._mk_req(
                        bk3,
                        OperationKind.OBSERVE_SCOPE_STATE,
                        ObserveScopeStateRequestPayload("attempt", task_id=TaskId("000000000004")),
                    )
                )
                raise RuntimeError("cb1_boom")

        coord.set_external_submit_failure_callback(_flaky_reentrant_cb)
        for bk, tid in ((bk1, "000000000001"), (bk2, "000000000002"), (bk3, "000000000003")):
            coord.queue_external_port_request(
                coord._mk_req(
                    bk,
                    OperationKind.OBSERVE_SCOPE_STATE,
                    ObserveScopeStateRequestPayload("attempt", task_id=TaskId(tid)),
                )
            )
        # Remove bk1 and bk2; keep bk3 healthy.
        st.bindings.pop(bk1)
        st.bindings.pop(bk2)
        summary = coord.run_tick(now_mono=1.0, enable_renewals=False, enable_snapshots=False)
        assert seen_callbacks == [bk1, bk2]
        # Callback error recorded exactly once even when FaultStore.record also raises.
        assert summary.errors.count("external_submit_failure_cb:ObserveScopeState:RuntimeError") == 1
        assert [r.binding_key for r, _ in port.submitted] == [bk3]
    finally:
        lane.stop()


def test_single_project_snapshot_overdue_isolation_and_boost(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        b1, b2 = _binding(1, tmp_path), _binding(2, tmp_path)
        st = _state([b1, b2])
        bk1, bk2 = list(st.bindings)
        port = FakeProjectPort(free_slots=4)
        faults = FaultStore()
        coord = DispatchCoordinator(st, port, lane, fault_store=faults, machine_name=MACH_1)

        s0 = coord.run_tick(now_mono=0.0, enable_renewals=False, enable_snapshots=True)
        assert s0.snapshot_boosts == 2
        req_a = next(r for r, _ in port.submitted if r.binding_key == bk1)
        req_b = next(r for r, _ in port.submitted if r.binding_key == bk2)

        # Complete B promptly; keep A hung past 3 * loop_interval_s = 15s.
        ev_b = port.complete(
            req_b, effect=EffectStatus.COMMITTED, payload=PublishMachineSnapshotResponsePayload(MACH_1, Revision(1))
        )
        assert coord.ingest_port_event(ev_b, now_mono=1.0)
        s1 = coord.run_tick(now_mono=16.0, enable_renewals=False, enable_snapshots=True)
        assert s1.snapshot_overdue_count == 1
        assert st.bindings[bk1].snapshot_overdue is True
        assert st.bindings[bk2].snapshot_overdue is False
        total, overdue, top = coord.snapshot_progression_summary(now_mono=16.0)
        assert total == 2 and overdue == 1 and top[0].binding_key == bk1 and top[0].overdue
        assert any(f.code == AgentReasonCode.PROJECT_SNAPSHOT_OVERDUE.value for f in faults.active)

        # Late seq=1 completion for A must NOT clear overdue episode (requires strictly newer seq=2).
        ev_a1 = port.complete(
            req_a, effect=EffectStatus.COMMITTED, payload=PublishMachineSnapshotResponsePayload(MACH_1, Revision(1))
        )
        coord.ingest_port_event(ev_a1, now_mono=17.0)
        assert st.bindings[bk1].snapshot_overdue is True

        # Fresh seq=2 snapshot after retry interval (17.0 + 5.0 = 22.0) resolves fault & clears A's overdue flag.
        coord.run_tick(now_mono=23.0, enable_renewals=False, enable_snapshots=True)
        req_a2 = [r for r, _ in port.submitted if r.binding_key == bk1][-1]
        assert req_a2.request_id != req_a.request_id
        ev_a2 = port.complete(
            req_a2, effect=EffectStatus.COMMITTED, payload=PublishMachineSnapshotResponsePayload(MACH_1, Revision(2))
        )
        coord.ingest_port_event(ev_a2, now_mono=23.5)
        assert st.bindings[bk1].snapshot_overdue is False
        assert not any(f.code == AgentReasonCode.PROJECT_SNAPSHOT_OVERDUE.value for f in faults.active)
    finally:
        lane.stop()


def test_obligation_local_blocker_dedup_ack_before_retire_and_progress_dispatch(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        b1 = _binding(1, tmp_path)
        st = _state([b1])
        bk1 = next(iter(st.bindings))
        port = FakeProjectPort(free_slots=4)
        resp_sink = AgentResponsibilitySink(
            ledger, lane, owner_instance_id=INSTANCE_1, executor_epoch=Epoch(1), registry_revision=Revision(1)
        )
        sup = AttemptSupervisor(
            machine_root=paths.root,
            instance_id=INSTANCE_1,
            capabilities=LOCAL_CAPS,
            responsibilities=resp_sink,
            sync_sink=None,  # type: ignore[arg-type]
            locks=LockHierarchy(),
            storage=DurableStore(),
            now_utc_fn=lambda: NOW_UTC,
        )
        prog_reader = ProgressMailboxReader(paths, startup_sequence=3, fault_store=FaultStore())
        coord = DispatchCoordinator(
            st,
            port,
            lane,
            supervisor=sup,
            progress_reader=prog_reader,
            machine_name=MACH_1,
            clock_utc_fn=lambda: NOW_UTC,
        )

        # Seed a SHARED_SETTLED responsibility for task-0010 / attempt 1.
        tid = TaskId("000000000010")
        aid = AttemptId(tid, 1)
        acq = AcquisitionId("acq-clean-0010")
        rr = _make_claim_proposal(bk1, tmp_path, acq_id=acq, task_idx=10).reserve_request
        rec = ledger.reserve_provisional(rr, capabilities=LOCAL_CAPS)
        assert isinstance(rec, ReservedProvisional)
        rev = ExpectedRevision(Revision(rec.record.rev))
        g = ledger.commit_send_gate(
            acq, rev, capabilities=LOCAL_CAPS, tx_id=TxId("2" * 32), epoch=Epoch(1), request_id=RequestId("3" * 32)
        )
        assert isinstance(g, SendGateCommitted)
        scope = os_env.current_process_scope()
        pi = ProcessIdentity(HostId(scope.host_id), BootId(scope.boot_id), scope.pid_ns_inode, None, None, 999999, 0)
        for tr in (
            MarkClaimCommitted(aid, 1, FencingToken(1), TxId("2" * 32)),
            MarkLaunchAuthorized(LaunchId("lnch-10"), False),
            MarkLive(pi, NOW_UTC),
            MarkLocalExited({"pgid_absent": True}, ReasonRef("exec", "exit")),
            MarkSharedSettled("succeeded", "terminal_attempt", "ref-10", DIG_1),
        ):
            cur = ledger.get_responsibility(acq)
            assert cur is not None
            out = ledger.apply_transition(acq, ExpectedRevision(Revision(cur.rev)), tr, capabilities=LOCAL_CAPS)
            assert hasattr(out, "record")

        # Refresh supervisor census after seeding SHARED_SETTLED responsibility.
        sup.cold_start_census(
            WorkBudget(
                WorkBudgetPolicy(items_limit=64, operations_limit=64, soft_deadline_ms=1000), clock_ns=time.monotonic_ns
            )
        )
        # Queue initial #11 step and inject duplicate LOCAL_BLOCKER responses.
        ob_id = OperationId("ob-cleanup-10")
        ob_req = coord._mk_req(
            bk1,
            OperationKind.ADVANCE_OBLIGATION_STEP,
            AdvanceObligationStepRequestPayload(ob_id, "task_cleanup", None, None),
        )
        coord.queue_port_request(ob_req)
        coord.run_tick(now_mono=1.0, enable_renewals=False, enable_snapshots=False)
        intent = LocalCleanupIntent(ob_id, tid, Revision(1), MACH_1, (aid,), "terminal_attempt", "ref-10", DIG_1)
        resp_pl = AdvanceObligationStepResponsePayload(
            ob_id, ProgressScope.LOCAL, WaitScope.LOCAL_BLOCKER, None, True, True, intent
        )
        # Duplicate LOCAL_BLOCKER events every 4s deduplicate, extend shared suppression, and NEVER postpone local cleanup.
        sent_ob = port.submitted[-1][0]
        assert coord.ingest_port_event(
            port.complete(sent_ob, effect=EffectStatus.COMMITTED, payload=resp_pl), now_mono=2.0
        )
        coord._dedup_cleanup(bk1, intent, 2.5)
        assert len(st.pending_local_cleanups) == 1
        assert DEFAULT_CLEANUP_DEFERRAL_SECONDS == 5.0
        assert coord.is_obligation_deferred(ob_id, now_mono=6.0)
        pending_entry = next(iter(st.pending_local_cleanups.values()))
        assert pending_entry.defer_until_mono == 2.0

        # Repeated duplicate via ingest_port_event before cleanup runs extends shared defer without postponing local due.
        dup_req = coord._mk_req(
            bk1,
            OperationKind.ADVANCE_OBLIGATION_STEP,
            AdvanceObligationStepRequestPayload(ob_id, "task_cleanup", None, None),
        )
        dup_ev = port.complete(dup_req, effect=EffectStatus.COMMITTED, payload=resp_pl)
        coord._inflight[dup_req.request_id] = type("_M", (), {"req": dup_req, "ack_key": None})()  # type: ignore[assignment]
        assert coord.ingest_port_event(dup_ev, now_mono=2.5)
        assert pending_entry.defer_until_mono == 2.0
        coord._dedup_cleanup(bk1, intent, 6.5)
        assert pending_entry.defer_until_mono == 2.0
        assert coord.is_obligation_deferred(ob_id, now_mono=10.0)
        # Local cleanup runs immediately at t=3.0 despite repeated duplicates extending shared defer to 11.5!
        coord.run_tick(now_mono=3.0, enable_renewals=False, enable_snapshots=False)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            for comp in lane.drain_completions():
                resp_sink.ingest_completion(comp)
            if (cur := ledger.get_responsibility(acq)) is not None and cur.state.value == "CLEANUP_RECEIPT_ISSUED":
                break
            time.sleep(0.01)
        assert ledger.get_responsibility(acq).state.value == "CLEANUP_RECEIPT_ISSUED"  # type: ignore[union-attr]

        # Stale (authority_status != CURRENT) #11 response must be ignored (no tail update, no new cleanup intent!).
        stale_ob_id = OperationId("ob-stale-99")
        stale_intent = LocalCleanupIntent(
            stale_ob_id, tid, Revision(9), MACH_1, (aid,), "terminal_attempt", "ref-9", DIG_1
        )
        stale_req = coord._mk_req(
            bk1,
            OperationKind.ADVANCE_OBLIGATION_STEP,
            AdvanceObligationStepRequestPayload(stale_ob_id, "task_cleanup", None, None),
        )
        coord.queue_port_request(stale_req)
        coord.run_tick(now_mono=3.5, enable_renewals=False, enable_snapshots=False)
        stale_sent = port.submitted[-1][0]
        port.in_flight.pop(bk1, None)
        stale_ev = PortEvent(
            stale_sent.request_id,
            stale_sent.tx_id,
            stale_sent.operation_kind,
            stale_sent.binding_key,
            Epoch(1),
            stale_sent.registry_revision,
            AuthorityStatus.STALE_FENCED,
            EffectStatus.COMMITTED,
            None,
            AdvanceObligationStepResponsePayload(
                stale_ob_id, ProgressScope.LOCAL, WaitScope.LOCAL_BLOCKER, None, False, False, stale_intent
            ),
            0,
            3.6,
        )
        assert coord.ingest_port_event(stale_ev, now_mono=3.6)
        assert len(st.pending_local_cleanups) == 1
        assert st.bindings[bk1].outbox_tail_confirmed is False

        # Step 2 emits pinned ack once receipt is committed; stale ack response reverts stage to receipt_committed.
        coord.run_tick(now_mono=14.0, enable_renewals=False, enable_snapshots=False)
        ack_reqs = [
            r
            for r, _ in port.submitted
            if r.operation_kind is OperationKind.ADVANCE_OBLIGATION_STEP and r.payload.completed_local_cleanup_acks
        ]
        assert len(ack_reqs) == 1
        assert ack_reqs[0].payload.obligation_id == ob_id
        assert len(ack_reqs[0].payload.completed_local_cleanup_acks) == 1
        # Must NOT retire before #11 COMMITTED!
        assert ledger.get_responsibility(acq) is not None

        stale_ack_ev = PortEvent(
            ack_reqs[0].request_id,
            ack_reqs[0].tx_id,
            ack_reqs[0].operation_kind,
            ack_reqs[0].binding_key,
            Epoch(1),
            ack_reqs[0].registry_revision,
            AuthorityStatus.STALE_FENCED,
            EffectStatus.UNKNOWN,
            None,
            None,
            0,
            14.5,
        )
        port.in_flight.pop(bk1, None)
        assert coord.ingest_port_event(stale_ack_ev, now_mono=14.5)
        assert pending_entry.stage == "receipt_committed"
        coord.run_tick(now_mono=20.0, enable_renewals=False, enable_snapshots=False)
        ack_reqs = [
            r
            for r, _ in port.submitted
            if r.operation_kind is OperationKind.ADVANCE_OBLIGATION_STEP and r.payload.completed_local_cleanup_acks
        ]
        assert len(ack_reqs) == 2

        # Inject #11 COMMITTED -> next tick submits RetireResponsibility and removes pending cleanup.
        ack_ev = port.complete(
            ack_reqs[-1],
            effect=EffectStatus.COMMITTED,
            payload=AdvanceObligationStepResponsePayload(
                ob_id, ProgressScope.OBLIGATION_COMPLETE, WaitScope.NONE, None, False, False
            ),
        )
        assert coord.ingest_port_event(ack_ev, now_mono=20.5)
        s_ack = coord.run_tick(now_mono=21.0, enable_renewals=False, enable_snapshots=False)
        assert s_ack.local_cleanups_acked == 1
        deadline = time.monotonic() + 2.0
        while ledger.get_responsibility(acq) is not None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert ledger.get_responsibility(acq) is None
        coord.run_tick(now_mono=27.0, enable_renewals=False, enable_snapshots=False)
        assert st.pending_local_cleanups == {}

        # #12 PublishProgress background dispatch respecting PROGRESS_BATCH_LIMIT=4 & overflow lock-out.
        refs: list[LiveAttemptRef] = []
        for i in range(6):
            t_i = TaskId(f"00000001{i:04d}")
            a_i = AttemptId(t_i, 1)
            mb = tmp_path / "evidence" / bk1.project_id.value / a_i.value / "progress.json"
            atomic_replace_json(
                mb,
                {
                    "protocol_version": 3,
                    "update_id": f"u-{i}",
                    "local_seq": PROGRESS_SEQ_STRIDE if i == 0 else i + 1,
                    "activity": {"stage": "train", "current": i, "total": 10, "unit": "step", "message": None},
                    "overall": None,
                    "metrics": {},
                    "completeness": {"complete": True, "omitted_metrics": 0, "reasons": []},
                },
            )
            refs.append(LiveAttemptRef(bk1.project_id, t_i, a_i, FencingToken(i + 1), mb))
        coord.run_tick(now_mono=28.0, live_attempts=refs, enable_renewals=False, enable_snapshots=False)
        assert prog_reader.is_halted_overflow(bk1.project_id, refs[0].attempt_id)
        prog_sent = [r for r, _ in port.submitted if r.operation_kind is OperationKind.PUBLISH_PROGRESS]
        assert len(prog_sent) == 1
        assert isinstance(prog_sent[0].payload, PublishProgressRequestPayload)
        assert prog_sent[0].payload.task_id != refs[0].task_id
        assert PROGRESS_BATCH_LIMIT == 4
    finally:
        lane.stop()


def test_max_launches_per_tick_cap_and_hygiene(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    launcher = DetachedRunnerLauncher(start_reaper=False)
    try:
        st = _state([_binding(1, tmp_path)])
        port = FakeProjectPort()
        coord = DispatchCoordinator(st, port, lane, launcher=launcher, machine_name=MACH_1)
        for i in range(7):
            tid = TaskId(f"00000002{i:04d}")
            coord.queue_launch_ticket(
                LaunchTicket(
                    ProjectId("proj-001"),
                    tid,
                    AttemptId(tid, 1),
                    AcquisitionId(f"acq-l-{i:04d}"),
                    FencingToken(i + 1),
                    LaunchId(f"lnch-{i:04d}"),
                    (sys.executable, "-c", "pass"),
                    tmp_path,
                )
            )
        s1 = coord.run_tick(now_mono=1.0, enable_renewals=False, enable_snapshots=False)
        assert s1.launched_attempts == MAX_LAUNCHES_PER_TICK == 4
        s2 = coord.run_tick(now_mono=2.0, enable_renewals=False, enable_snapshots=False)
        assert s2.launched_attempts == 3

        # Static hygiene: zero forbidden calls/comments in dispatch.py.
        dispatch_src = Path("src/qqtools/plugins/qexp/agent/dispatch.py").read_text(encoding="utf-8")
        for forbidden in (
            "json.loads",
            "json.dumps",
            "fcntl.flock",
            "Path.resolve(",
            "# fmt: skip",
            "drain_completions(",
            ".poll(",
        ):
            assert forbidden not in dispatch_src, f"Forbidden token {forbidden!r} found in dispatch.py"
        tree = ast.parse(dispatch_src)
        assert not any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "resolve"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in ("Path", "p", "path")
            for node in ast.walk(tree)
        )
    finally:
        launcher.close()
        lane.stop()


def test_degraded_mid_tick_blocks_launch_and_retains_tickets(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    launcher = DetachedRunnerLauncher(start_reaper=False)
    try:
        st = _state([_binding(1, tmp_path)])
        coord = DispatchCoordinator(st, FakeProjectPort(), lane, launcher=launcher, machine_name=MACH_1)
        tid = TaskId("000000030001")
        coord.queue_launch_ticket(
            LaunchTicket(
                ProjectId("proj-001"),
                tid,
                AttemptId(tid, 1),
                AcquisitionId("acq-mid-deg"),
                FencingToken(1),
                LaunchId("lnch-mid-deg"),
                (sys.executable, "-c", "pass"),
                tmp_path,
            )
        )
        orig_dispatch = coord._dispatch

        def _flip_degraded(*args: Any, **kwargs: Any) -> Any:
            out = orig_dispatch(*args, **kwargs)
            st.admission_degraded.active = True
            return out

        coord._dispatch = _flip_degraded  # type: ignore[method-assign]
        summary = coord.run_tick(now_mono=1.0, enable_renewals=False, enable_snapshots=False)
        assert summary.degraded_admission_active is True
        assert summary.launched_attempts == 0
        assert len(coord._launches) == 1
    finally:
        launcher.close()
        lane.stop()


def test_failed_spawn_attempts_respect_max_launches_cap(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    launcher = DetachedRunnerLauncher(start_reaper=False)
    try:
        st = _state([_binding(1, tmp_path)])
        coord = DispatchCoordinator(st, FakeProjectPort(), lane, launcher=launcher, machine_name=MACH_1)
        calls = 0

        def _fail_spawn(*args: Any, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            raise OSError("spawn_boom")

        launcher.initiate = _fail_spawn  # type: ignore[method-assign]
        for i in range(7):
            tid = TaskId(f"00000004{i:04d}")
            coord.queue_launch_ticket(
                LaunchTicket(
                    ProjectId("proj-001"),
                    tid,
                    AttemptId(tid, 1),
                    AcquisitionId(f"acq-f-{i:04d}"),
                    FencingToken(i + 1),
                    LaunchId(f"lnch-f-{i:04d}"),
                    (sys.executable, "-c", "pass"),
                    tmp_path,
                )
            )
        s1 = coord.run_tick(now_mono=1.0, enable_renewals=False, enable_snapshots=False)
        assert calls == MAX_LAUNCHES_PER_TICK == 4
        assert s1.launched_attempts == 0
        assert len(s1.errors) == 4
        assert len(coord._launches) == 3
    finally:
        launcher.close()
        lane.stop()


def test_reconcile_tx_response_and_retry_retention(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        b1 = _binding(1, tmp_path)
        st = _state([b1])
        bk1 = next(iter(st.bindings))
        port = FakeProjectPort()
        coord = DispatchCoordinator(st, port, lane, ledger=ledger, machine_name=MACH_1)

        # Case A: #7 SEALED_REJECTED unlinks durable MAY_HAVE_SENT via MarkClaimProvenNoEffect.
        acq_a = AcquisitionId("acq-rec-a001")
        req_a = _reserve_and_dispatch_claim(coord, lane, bk1, tmp_path, acq_id=acq_a, task_idx=1, gpu_id=1, port=port)
        assert coord.ingest_port_event(port.complete(req_a, effect=EffectStatus.UNKNOWN, payload=None), now_mono=3.0)
        # Inject transient submit failure -> claim-tracked #7 MUST be retained in _port_q and retried!
        port.fail_on = lambda r: (
            RuntimeError("reconcile_boom") if r.operation_kind is OperationKind.RECONCILE_TX else None
        )
        s_fail = coord.run_tick(now_mono=4.0, enable_renewals=False, enable_snapshots=False)
        assert any("port_submit:ReconcileTx:RuntimeError" in e for e in s_fail.errors)
        assert len(coord._port_q) == 1
        port.fail_on = None
        coord.run_tick(now_mono=20.0, enable_renewals=False, enable_snapshots=False)
        recon_a = port.submitted[-1][0]
        assert recon_a.operation_kind is OperationKind.RECONCILE_TX and not coord._port_q
        # Mismatched #7 acquisition_id is fenced without mutating CapacityLedger.
        bad_ev = port.complete(
            recon_a,
            effect=EffectStatus.PROVEN_NO_EFFECT,
            payload=ReconcileTxResponsePayload(
                TxSubjectKind.COMMIT_CLAIM,
                req_a.payload.task_id,
                None,
                AcquisitionId("acq-wrong"),
                req_a.tx_id,
                DIG_1,
                TxDecisionStatus.SEALED_REJECTED,
                "sealed_rejected",
            ),
        )
        assert coord.ingest_port_event(bad_ev, now_mono=20.5)
        assert ledger.get_responsibility(acq_a) is not None
        assert any(s.detail == "reconcile_response_identity_mismatch" for s in coord.stale_gate_completions)
        # R3 P1 #2: mismatched #7 retains recovery (re-enqueues #7) and mismatched input_digest also fences!
        assert len(coord._port_q) == 1
        coord.run_tick(now_mono=30.0, enable_renewals=False, enable_snapshots=False)
        recon_a2 = port.submitted[-1][0]
        assert recon_a2.operation_kind is OperationKind.RECONCILE_TX
        bad_dig_ev = port.complete(
            recon_a2,
            effect=EffectStatus.PROVEN_NO_EFFECT,
            payload=ReconcileTxResponsePayload(
                TxSubjectKind.COMMIT_CLAIM,
                req_a.payload.task_id,
                None,
                acq_a,
                req_a.tx_id,
                DIG_2,
                TxDecisionStatus.SEALED_REJECTED,
                "sealed_rejected",
            ),
        )
        assert coord.ingest_port_event(bad_dig_ev, now_mono=30.5)
        assert ledger.get_responsibility(acq_a) is not None and len(coord._port_q) == 1
        coord.run_tick(now_mono=40.0, enable_renewals=False, enable_snapshots=False)
        recon_a3 = port.submitted[-1][0]
        assert coord.ingest_port_event(
            port.complete(
                recon_a3,
                effect=EffectStatus.PROVEN_NO_EFFECT,
                payload=ReconcileTxResponsePayload(
                    TxSubjectKind.COMMIT_CLAIM,
                    req_a.payload.task_id,
                    None,
                    acq_a,
                    req_a.tx_id,
                    DIG_1,
                    TxDecisionStatus.SEALED_REJECTED,
                    "sealed_rejected",
                ),
            ),
            now_mono=40.5,
        )
        _drain_into(lane, coord, expect=1)
        assert ledger.get_responsibility(acq_a) is None

        # Case B: #7 COMMITTED -> #3 ObserveScopeState -> VERIFIED claimant -> durable MarkClaimCommitted (AUTH_PENDING).
        acq_b = AcquisitionId("acq-rec-b001")
        req_b = _reserve_and_dispatch_claim(
            coord, lane, bk1, tmp_path, acq_id=acq_b, task_idx=2, gpu_id=2, port=port, now_mono=50.0
        )
        assert coord.ingest_port_event(port.complete(req_b, effect=EffectStatus.UNKNOWN, payload=None), now_mono=52.0)
        coord.run_tick(now_mono=53.0, enable_renewals=False, enable_snapshots=False)
        recon_b = port.submitted[-1][0]
        tid_b = req_b.payload.task_id
        att_b = AttemptId(tid_b, 1)
        assert coord.ingest_port_event(
            port.complete(
                recon_b,
                effect=EffectStatus.COMMITTED,
                payload=ReconcileTxResponsePayload(
                    TxSubjectKind.COMMIT_CLAIM,
                    tid_b,
                    att_b,
                    acq_b,
                    req_b.tx_id,
                    DIG_1,
                    TxDecisionStatus.COMMITTED,
                    "committed",
                ),
            ),
            now_mono=53.5,
        )
        assert acq_b in coord.pending_committed_claim_reconciles
        assert ledger.get_responsibility(acq_b).state.value == "MAY_HAVE_SENT"  # type: ignore[union-attr]
        coord.run_tick(now_mono=54.0, enable_renewals=False, enable_snapshots=False)
        obs_req = port.submitted[-1][0]
        assert obs_req.operation_kind is OperationKind.OBSERVE_SCOPE_STATE
        assert isinstance(obs_req.payload, ObserveScopeStateRequestPayload)
        assert obs_req.payload.attempt_id == att_b
        # Non-VERIFIED observation retains recovery & re-queues #3 ObserveScopeState.
        assert coord.ingest_port_event(
            port.complete(
                obs_req,
                effect=EffectStatus.COMMITTED,
                payload=ObserveScopeStateResponsePayload("attempt", ProofVerdict.UNVERIFIED),
            ),
            now_mono=54.5,
        )
        assert acq_b in coord.pending_committed_claim_reconciles and len(coord._port_q) == 1
        coord.run_tick(now_mono=60.0, enable_renewals=False, enable_snapshots=False)
        obs_req2 = port.submitted[-1][0]
        # VERIFIED observation with complete claimant identity advances durable responsibility to AUTH_PENDING.
        obs_pl = ObserveScopeStateResponsePayload(
            "attempt",
            ProofVerdict.VERIFIED,
            summary_entries={
                "runtime_id": bk1.runtime_id.value,
                "project_id": bk1.project_id.value,
                "binding_gen": bk1.binding_gen.value,
                "attempt_id": att_b.value,
                "acquisition_id": acq_b.value,
                "task_id": tid_b.value,
                "fencing_token": "7",
            },
        )
        assert coord.ingest_port_event(
            port.complete(obs_req2, effect=EffectStatus.COMMITTED, payload=obs_pl), now_mono=60.5
        )
        _drain_into(lane, coord, expect=1)
        rec_b = ledger.get_responsibility(acq_b)
        assert rec_b is not None and rec_b.state.value == "AUTH_PENDING"
        assert acq_b not in coord.pending_committed_claim_reconciles
    finally:
        lane.stop()


@pytest.mark.parametrize(
    "mutate",
    [
        lambda s: setattr(s, "executor_epoch", Epoch(s.executor_epoch.value + 1)),
        lambda s: setattr(s, "instance_id", INSTANCE_2),
    ],
)
def test_busy_yield_gate_retry_fences_authority_change(tmp_path: Path, mutate: Any) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        st = _state([_binding(1, tmp_path)])
        bk1 = next(iter(st.bindings))
        faults = FaultStore()
        coord = DispatchCoordinator(st, FakeProjectPort(), lane, fault_store=faults, machine_name=MACH_1)
        acq = AcquisitionId("acq-by-auth-01")
        pl = _make_claim_proposal(bk1, tmp_path, acq_id=acq, task_idx=1, gpu_ids=(0,))
        rv = ledger.reserve_provisional(pl.reserve_request, capabilities=LOCAL_CAPS)
        assert isinstance(rv, ReservedProvisional)
        creq = coord._mk_req(
            bk1,
            OperationKind.COMMIT_CLAIM,
            CommitClaimRequestPayload(
                pl.reserve_request.task_id, acq, MACH_1, "gpu", pl.expected_task_rev, DIG_1, (0,), 0
            ),
        )
        op_id = OperationId("op-by-auth")
        sp = coord._gate.prepare_gate_spec(
            creq,
            acquisition_id=acq,
            expected_rev=ExpectedRevision(Revision(rv.record.rev)),
            executor_epoch=st.executor_epoch,
            owner_instance_id=st.instance_id,
        )
        coord._gates[(op_id, acq)] = PendingSendGate(op_id, sp, creq)
        by_comp = LocalCommitCompletion(
            commit_key=acq,
            expected_rev=sp.expected_rev,
            op_id=op_id,
            owner_instance_id=st.instance_id,
            executor_epoch=st.executor_epoch,
            registry_revision=st.registry_revision,  # type: ignore[arg-type]
            binding_key=bk1,
            kind=LocalCommitKind.COMMIT_SEND_GATE,
            outcome="busy_yield",
            new_rev=None,
        )
        assert coord.ingest_local_completion(by_comp, now_mono=1.0)
        # Advance epoch or owner_instance_id with UNCHANGED registry_revision!
        mutate(st)
        coord.run_tick(now_mono=2.0, enable_renewals=False, enable_snapshots=False)
        assert not coord._gate_retry_q
        assert any(s.detail == "gate_retry_authority_changed" for s in coord.stale_gate_completions)
        assert any(f.code == AgentReasonCode.LOCAL_COMMIT_STALE_COMPLETION.value for f in faults.active)
        rec = ledger.get_responsibility(acq)
        assert rec is not None and rec.state.value == "RESERVED_UNSENT"
    finally:
        lane.stop()


def test_degraded_and_cutoff_gate_retain_reserved_unsent(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        st = _state([_binding(1, tmp_path)])
        bk1 = next(iter(st.bindings))
        coord = DispatchCoordinator(st, FakeProjectPort(), lane, ledger=ledger, machine_name=MACH_1)

        # (a) Lane degraded right before _on_reserve_done() calls prepare_and_submit_send_gate().
        acq_a = AcquisitionId("acq-deg-gate-1")
        coord.queue_claim_proposal(_make_claim_proposal(bk1, tmp_path, acq_id=acq_a, task_idx=1, gpu_ids=(0,)))
        coord.run_tick(now_mono=1.0, enable_renewals=False, enable_snapshots=False)
        raw_comps: list[LocalCommitCompletion] = []
        deadline = time.monotonic() + 3.0
        while not raw_comps and time.monotonic() < deadline:
            raw_comps.extend(lane.drain_completions())
            if not raw_comps:
                time.sleep(0.01)
        st.admission_degraded.active = True
        assert coord.ingest_local_completion(raw_comps[0], now_mono=2.0)
        assert len(coord._gate_retry_q) == 1
        assert ledger.get_responsibility(acq_a).state.value == "RESERVED_UNSENT"  # type: ignore[union-attr]
        st.admission_degraded.active = False
        coord.run_tick(now_mono=3.0, enable_renewals=False, enable_snapshots=False)
        _drain_into(lane, coord, expect=1)
        assert ledger.get_responsibility(acq_a).state.value == "MAY_HAVE_SENT"  # type: ignore[union-attr]

        # (b) Execution-time cutoff rejection retains PendingSendGate and recovers once healthy.
        acq_b = AcquisitionId("acq-cut-gate-2")
        pl_b = _make_claim_proposal(bk1, tmp_path, acq_id=acq_b, task_idx=2, gpu_ids=(1,))
        rv_b = ledger.reserve_provisional(pl_b.reserve_request, capabilities=LOCAL_CAPS)
        assert isinstance(rv_b, ReservedProvisional)
        creq_b = coord._mk_req(
            bk1,
            OperationKind.COMMIT_CLAIM,
            CommitClaimRequestPayload(
                pl_b.reserve_request.task_id, acq_b, MACH_1, "gpu", pl_b.expected_task_rev, DIG_1, (1,), 0
            ),
        )
        op_b = OperationId("op-cut-gate")
        sp_b = coord._gate.prepare_gate_spec(
            creq_b,
            acquisition_id=acq_b,
            expected_rev=ExpectedRevision(Revision(rv_b.record.rev)),
            executor_epoch=st.executor_epoch,
            owner_instance_id=st.instance_id,
        )
        coord._gates[(op_b, acq_b)] = PendingSendGate(op_b, sp_b, creq_b)
        cutoff = LocalCommitCompletion(
            commit_key=acq_b,
            expected_rev=sp_b.expected_rev,
            op_id=op_b,
            owner_instance_id=st.instance_id,
            executor_epoch=st.executor_epoch,
            registry_revision=st.registry_revision,  # type: ignore[arg-type]
            binding_key=bk1,
            kind=LocalCommitKind.COMMIT_SEND_GATE,
            outcome="rejected",
            new_rev=None,
            tx_id=sp_b.tx_id,
            request_id=sp_b.request_id,
            payload=None,
            reason=agent_reason(AgentReasonCode.LOCAL_COMMIT_LANE_STALLED),
        )
        assert coord.ingest_local_completion(cutoff, now_mono=4.0)
        assert len(coord._gate_retry_q) == 1
        coord.run_tick(now_mono=5.0, enable_renewals=False, enable_snapshots=False)
        _drain_into(lane, coord, expect=1)
        assert ledger.get_responsibility(acq_b).state.value == "MAY_HAVE_SENT"  # type: ignore[union-attr]
    finally:
        lane.stop()


def test_gate_and_claim_identity_verification(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        b1, b2 = _binding(1, tmp_path), _binding(2, tmp_path)
        st = _state([b1, b2])
        bk1, bk2 = list(st.bindings)
        port = FakeProjectPort()
        coord = DispatchCoordinator(st, port, lane, ledger=ledger, machine_name=MACH_1)

        acq = AcquisitionId("acq-idchk-01")
        pl = _make_claim_proposal(bk1, tmp_path, acq_id=acq, task_idx=1, gpu_ids=(0,))
        rv = ledger.reserve_provisional(pl.reserve_request, capabilities=LOCAL_CAPS)
        assert isinstance(rv, ReservedProvisional)
        creq = coord._mk_req(
            bk1,
            OperationKind.COMMIT_CLAIM,
            CommitClaimRequestPayload(
                pl.reserve_request.task_id, acq, MACH_1, "gpu", pl.expected_task_rev, DIG_1, (0,), 0
            ),
        )
        exp_rev = ExpectedRevision(Revision(rv.record.rev))
        with pytest.raises(ValidationError, match="acquisition_id"):
            coord.prepare_and_submit_send_gate(creq, acquisition_id=AcquisitionId("acq-other"), expected_rev=exp_rev)
        with pytest.raises(ValidationError, match="binding_key"):
            coord.prepare_and_submit_send_gate(creq, acquisition_id=acq, expected_rev=exp_rev, binding_key=bk2)
        with pytest.raises(ValidationError, match="task_id"):
            coord.prepare_and_submit_send_gate(
                creq, acquisition_id=acq, expected_rev=exp_rev, task_id=TaskId("000000009999")
            )
        with pytest.raises(ValidationError, match="machine_name"):
            coord.prepare_and_submit_send_gate(
                creq, acquisition_id=acq, expected_rev=exp_rev, machine_name=MachineName("other-node")
            )
        # R3 P1 #4: durable reservation identity mismatch (acq reserved for T1, request names T2 without task_id kwarg).
        wrong_task_req = coord._mk_req(
            bk1,
            OperationKind.COMMIT_CLAIM,
            CommitClaimRequestPayload(TaskId("000000009999"), acq, MACH_1, "gpu", pl.expected_task_rev, DIG_1, (0,), 0),
        )
        with pytest.raises(ValidationError) as exc_info:
            coord.prepare_and_submit_send_gate(wrong_task_req, acquisition_id=acq, expected_rev=exp_rev)
        assert exc_info.value.code == "durable_reservation_mismatch"

        # Mismatched acquisition_id / task_id and mismatched ev.tx_id in CommitClaimResponsePayload MUST NOT unlink.
        acq2 = AcquisitionId("acq-idchk-02")
        req2 = _reserve_and_dispatch_claim(coord, lane, bk1, tmp_path, acq_id=acq2, task_idx=2, gpu_id=1, port=port)
        bad_resp = port.complete(
            req2,
            effect=EffectStatus.PROVEN_NO_EFFECT,
            payload=CommitClaimResponsePayload(TaskId("000000009999"), acq2, TxDecisionStatus.SEALED_REJECTED),
        )
        assert coord.ingest_port_event(bad_resp, now_mono=3.0)
        rec2 = ledger.get_responsibility(acq2)
        assert rec2 is not None and rec2.state.value == "MAY_HAVE_SENT"
        assert any(s.detail == "claim_response_identity_mismatch" for s in coord.stale_gate_completions)

        # Flush acq2's enqueued #7 ReconcileTx before testing mismatched ev.tx_id on acq3.
        coord.run_tick(now_mono=5.0, enable_renewals=False, enable_snapshots=False)
        # Mismatched ev.tx_id fences without unlinking and enqueues #7 ReconcileTx.
        acq3 = AcquisitionId("acq-idchk-03")
        req3 = _reserve_and_dispatch_claim(
            coord, lane, bk2, tmp_path, acq_id=acq3, task_idx=3, gpu_id=2, port=port, now_mono=10.0
        )
        bad_tx_ev = PortEvent(
            req3.request_id,
            TxId("f" * 32),
            req3.operation_kind,
            req3.binding_key,
            Epoch(1),
            req3.registry_revision,
            AuthorityStatus.CURRENT,
            EffectStatus.PROVEN_NO_EFFECT,
            None,
            CommitClaimResponsePayload(req3.payload.task_id, acq3, TxDecisionStatus.SEALED_REJECTED),
            0,
            12.0,
        )
        assert coord.ingest_port_event(bad_tx_ev, now_mono=12.0)
        assert ledger.get_responsibility(acq3) is not None
        assert any(s.detail == "claim_response_tx_id_mismatch" for s in coord.stale_gate_completions)
    finally:
        lane.stop()


def test_shared_cleanup_defer_enforced_per_binding_and_exempts_acks(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        b1, b2 = _binding(1, tmp_path), _binding(2, tmp_path)
        st = _state([b1, b2])
        bk1, bk2 = list(st.bindings)
        port = FakeProjectPort(free_slots=4)
        coord = DispatchCoordinator(st, port, lane, machine_name=MACH_1)

        ob_id = OperationId("ob-shared-01")
        tid = TaskId("000000000077")
        aid = AttemptId(tid, 1)
        intent = LocalCleanupIntent(ob_id, tid, Revision(1), MACH_1, (aid,), "terminal_attempt", "ref-77", DIG_1)
        coord._dedup_cleanup(bk1, intent, 1.0)
        assert coord.is_obligation_deferred(ob_id, binding_key=bk1, now_mono=2.0)
        assert not coord.is_obligation_deferred(ob_id, binding_key=bk2, now_mono=2.0)

        coord.queue_port_request(
            coord._mk_req(
                bk1,
                OperationKind.ADVANCE_OBLIGATION_STEP,
                AdvanceObligationStepRequestPayload(ob_id, "task_cleanup", None, None),
            )
        )
        coord.queue_port_request(
            coord._mk_req(
                bk2,
                OperationKind.ADVANCE_OBLIGATION_STEP,
                AdvanceObligationStepRequestPayload(ob_id, "task_cleanup", None, None),
            )
        )
        # Ordinary #11 for (bk1, ob_id) suppressed while (bk2, ob_id) dispatches!
        coord.run_tick(now_mono=2.0, enable_renewals=False, enable_snapshots=False)
        assert [r.binding_key for r, _ in port.submitted] == [bk2]

        # Pinned cleanup ack #11 for (bk1, ob_id) IS exempt and dispatches immediately!
        from qqtools.plugins.qexp.isolation import LocalCleanupAckEvidence

        ack_ev = LocalCleanupAckEvidence("verified_no_local_residue", "rcpt-77", DIG_1, (), (aid,), NOW_UTC)
        coord.queue_port_request(
            coord._mk_req(
                bk1,
                OperationKind.ADVANCE_OBLIGATION_STEP,
                AdvanceObligationStepRequestPayload(
                    ob_id, "task_cleanup", None, None, completed_local_cleanup_acks=(ack_ev,)
                ),
            )
        )
        coord.run_tick(now_mono=2.5, enable_renewals=False, enable_snapshots=False)
        assert len(port.submitted) == 2 and bool(port.submitted[-1][0].payload.completed_local_cleanup_acks)
        assert coord.ingest_port_event(
            port.complete(port.submitted[-1][0], effect=EffectStatus.COMMITTED, payload=None), now_mono=3.0
        )
        # Once 1.0 + 5.0 = 6.0 passes, ordinary #11 for (bk1, ob_id) dispatches.
        coord.run_tick(now_mono=6.5, enable_renewals=False, enable_snapshots=False)
        assert len(port.submitted) == 3 and not port.submitted[-1][0].payload.completed_local_cleanup_acks
    finally:
        lane.stop()


def test_per_source_exception_isolation_in_collect_and_cleanups(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    launcher = DetachedRunnerLauncher(start_reaper=False)
    try:
        b1, b2 = _binding(1, tmp_path), _binding(2, tmp_path)
        st = _state([b1, b2])
        bk1, bk2 = list(st.bindings)
        port = FakeProjectPort(free_slots=4)
        faults = FaultStore()
        coord = DispatchCoordinator(st, port, lane, launcher=launcher, fault_store=faults, machine_name=MACH_1)
        # Inject one failing cleanup item and one healthy sibling cleanup ack, plus failing _prog_intents.
        t1, t2 = TaskId("000000000081"), TaskId("000000000082")
        ob1, ob2 = OperationId("ob-bad-81"), OperationId("ob-ok-82")
        it1 = LocalCleanupIntent(ob1, t1, Revision(1), MACH_1, (AttemptId(t1, 1),), "terminal_attempt", "r1", DIG_1)
        it2 = LocalCleanupIntent(ob2, t2, Revision(1), MACH_1, (AttemptId(t2, 1),), "terminal_attempt", "r2", DIG_2)
        k1, k2 = LocalCleanupKey(bk1, ob1, t1, Revision(1)), LocalCleanupKey(bk2, ob2, t2, Revision(1))
        st.pending_local_cleanups[k1] = PendingLocalCleanup(k1, it1, "pending_local", None, 0.0)
        st.pending_local_cleanups[k2] = PendingLocalCleanup(k2, it2, "receipt_committed", None, 0.0)
        from qqtools.plugins.qexp.execution import ports as ep

        dom2 = ep.LocalCleanupAckEvidence(
            ob2,
            t2,
            Revision(1),
            MACH_1,
            "verified_no_local_residue",
            "rcpt-82",
            DIG_2,
            (),
            (AttemptId(t2, 1),),
            NOW_UTC,
        )
        coord._dom_acks[k2] = dom2
        coord._sup = type(
            "_Sup",
            (),
            {"advance_local_cleanup_intent": lambda *a, **k: (_ for _ in ()).throw(RuntimeError("cln_boom"))},
        )()  # type: ignore[assignment]
        coord._prog_intents = lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("prog_boom"))  # type: ignore[method-assign]
        coord.mark_renewal_unknown(bk2, now_mono=1.0)
        tid_l = TaskId("000000050001")
        coord.queue_launch_ticket(
            LaunchTicket(
                bk1.project_id,
                tid_l,
                AttemptId(tid_l, 1),
                AcquisitionId("acq-iso-lnch"),
                FencingToken(1),
                LaunchId("lnch-iso-1"),
                (sys.executable, "-c", "pass"),
                tmp_path,
            )
        )
        s = coord.run_tick(now_mono=1.0, enable_renewals=True, enable_snapshots=False)
        assert "local_cleanup:RuntimeError" in s.errors
        assert "collect_progress:RuntimeError" in s.errors
        assert s.launched_attempts == 1
        ops = {(r.binding_key, r.operation_kind) for r, _ in port.submitted}
        assert (bk1, OperationKind.VALIDATE_AND_RENEW_REGISTRATION) in ops
        assert (bk2, OperationKind.ADVANCE_OBLIGATION_STEP) in ops
        assert len(faults.active) >= 2
    finally:
        launcher.close()
        lane.stop()


def test_borrow_capacity_digest_cached_per_tick(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        b1, b2, b3 = _binding(1, tmp_path), _binding(2, tmp_path), _binding(3, tmp_path)
        st = _state([b1, b2, b3])
        for bk in st.bindings:
            _prove_primary_empty(st, bk)
        bk1, bk2, bk3 = list(st.bindings)
        coord = DispatchCoordinator(st, FakeProjectPort(), lane, ledger=ledger, machine_name=MACH_1)
        calls = 0
        orig_digest = ledger.capacity_digest_readonly

        def _counting_digest(ext: Any = None) -> Digest:
            nonlocal calls
            calls += 1
            return orig_digest(ext)

        ledger.capacity_digest_readonly = _counting_digest  # type: ignore[method-assign]
        for idx, bk in enumerate((bk1, bk2, bk3), start=1):
            coord.queue_claim_proposal(
                _make_claim_proposal(
                    bk,
                    tmp_path,
                    role="borrow",
                    acq_id=AcquisitionId(f"acq-bc-{idx:04d}"),
                    task_idx=idx,
                    gpu_ids=(idx - 1,),
                )
            )
        # R3 P1 #6: sequential borrow admission lets each borrow + send gate settle so all 3 succeed durably!
        s1 = coord.run_tick(now_mono=1.0, enable_renewals=False, enable_snapshots=False)
        assert s1.borrow_grants_issued == 1 and len(coord._claims) == 2 and calls == 1
        _drain_into(lane, coord, expect=1)  # reserve -> submits gate
        _drain_into(lane, coord, expect=1)  # gate commits
        s2 = coord.run_tick(now_mono=2.0, enable_renewals=False, enable_snapshots=False)
        assert s2.borrow_grants_issued == 1 and len(coord._claims) == 1
        _drain_into(lane, coord, expect=1)  # reserve -> submits gate
        _drain_into(lane, coord, expect=1)  # gate commits
        s3 = coord.run_tick(now_mono=3.0, enable_renewals=False, enable_snapshots=False)
        assert s3.borrow_grants_issued == 1 and len(coord._claims) == 0
        _drain_into(lane, coord, expect=1)  # reserve -> submits gate
        _drain_into(lane, coord, expect=1)  # gate commits
        for idx in (1, 2, 3):
            rec = ledger.get_responsibility(AcquisitionId(f"acq-bc-{idx:04d}"))
            assert rec is not None and rec.state.value == "MAY_HAVE_SENT"

        # Explicit capacity_digest bypasses capacity_digest_readonly completely.
        calls = 0
        supplied = orig_digest()
        coord.queue_claim_proposal(
            _make_claim_proposal(
                bk1, tmp_path, role="borrow", acq_id=AcquisitionId("acq-bc-0004"), task_idx=4, gpu_ids=(3,)
            )
        )
        s4 = coord.run_tick(now_mono=4.0, enable_renewals=False, enable_snapshots=False, capacity_digest=supplied)
        assert s4.borrow_grants_issued == 1 and calls == 0
    finally:
        lane.stop()


def test_claim_payloadless_proven_no_effect_and_default_ledger(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        st = _state([_binding(1, tmp_path)])
        bk1 = next(iter(st.bindings))
        port = FakeProjectPort()
        # No explicit ledger= kwarg: DispatchCoordinator resolves commit_lane._ledger automatically.
        coord = DispatchCoordinator(st, port, lane, machine_name=MACH_1)
        assert coord._ledger is ledger
        acq = AcquisitionId("acq-plless-01")
        req = _reserve_and_dispatch_claim(coord, lane, bk1, tmp_path, acq_id=acq, task_idx=1, gpu_id=0, port=port)
        assert coord.ingest_port_event(
            port.complete(req, effect=EffectStatus.PROVEN_NO_EFFECT, payload=None), now_mono=3.0
        )
        assert len(coord._port_q) == 1
        coord.run_tick(now_mono=4.0, enable_renewals=False, enable_snapshots=False)
        recon = port.submitted[-1][0]
        assert recon.operation_kind is OperationKind.RECONCILE_TX
        assert coord.ingest_port_event(
            port.complete(
                recon,
                effect=EffectStatus.PROVEN_NO_EFFECT,
                payload=ReconcileTxResponsePayload(
                    TxSubjectKind.COMMIT_CLAIM,
                    req.payload.task_id,
                    None,
                    acq,
                    req.tx_id,
                    DIG_1,
                    TxDecisionStatus.SEALED_REJECTED,
                    "sealed_rejected",
                ),
            ),
            now_mono=4.5,
        )
        _drain_into(lane, coord, expect=1)
        assert ledger.get_responsibility(acq) is None
    finally:
        lane.stop()


def test_apply_transition_retry_on_submit_false_and_busy_yield(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        st = _state([_binding(1, tmp_path)])
        bk1 = next(iter(st.bindings))
        port = FakeProjectPort()
        coord = DispatchCoordinator(st, port, lane, machine_name=MACH_1)
        acq = AcquisitionId("acq-trretry-1")
        req = _reserve_and_dispatch_claim(coord, lane, bk1, tmp_path, acq_id=acq, task_idx=1, gpu_id=0, port=port)
        # First lane.submit() returns False (acquisition contended) -> retained in _tr_retry_q -> retried next tick.
        orig_submit = lane.submit
        calls = 0

        def _reject_once(*args: Any, **kwargs: Any) -> bool:
            nonlocal calls
            calls += 1
            if calls == 1:
                return False
            return orig_submit(*args, **kwargs)

        lane.submit = _reject_once  # type: ignore[method-assign]
        ev = port.complete(
            req,
            effect=EffectStatus.PROVEN_NO_EFFECT,
            payload=CommitClaimResponsePayload(req.payload.task_id, acq, TxDecisionStatus.SEALED_REJECTED),
        )
        assert coord.ingest_port_event(ev, now_mono=3.0)
        assert len(coord._tr_retry_q) == 1
        # Simulate busy_yield on a tracked transition completion -> also retained & retried!
        ptr = coord._tr_retry_q.popleft()
        coord._pending_trs[(ptr.op_id, acq)] = ptr
        by_comp = LocalCommitCompletion(
            commit_key=acq,
            expected_rev=ptr.expected_rev,
            op_id=ptr.op_id,
            owner_instance_id=st.instance_id,
            executor_epoch=st.executor_epoch,
            registry_revision=st.registry_revision,  # type: ignore[arg-type]
            binding_key=bk1,
            kind=LocalCommitKind.APPLY_TRANSITION,
            outcome="busy_yield",
            new_rev=None,
        )
        assert coord.ingest_local_completion(by_comp, now_mono=3.5)
        assert len(coord._tr_retry_q) == 1
        coord.run_tick(now_mono=4.0, enable_renewals=False, enable_snapshots=False)
        _drain_into(lane, coord, expect=1)
        assert ledger.get_responsibility(acq) is None
    finally:
        lane.stop()


def test_port_in_flight_and_arbiter_select_exception_isolation(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    launcher = DetachedRunnerLauncher(start_reaper=False)
    try:
        st = _state([_binding(1, tmp_path)])
        port = FakeProjectPort()
        coord = DispatchCoordinator(st, port, lane, launcher=launcher, machine_name=MACH_1)

        def _q_launch(idx: int) -> None:
            tid = TaskId(f"00000006{idx:04d}")
            coord.queue_launch_ticket(
                LaunchTicket(
                    ProjectId("proj-001"),
                    tid,
                    AttemptId(tid, 1),
                    AcquisitionId(f"acq-p7-{idx:04d}"),
                    FencingToken(idx),
                    LaunchId(f"lnch-p7-{idx:04d}"),
                    (sys.executable, "-c", "pass"),
                    tmp_path,
                )
            )

        orig_inflight = port.in_flight_bindings
        port.in_flight_bindings = lambda: (_ for _ in ()).throw(RuntimeError("if_boom"))  # type: ignore[method-assign]
        st.active_borrow_grants["gpu"] = object()  # type: ignore[assignment]
        _q_launch(1)
        s1 = coord.run_tick(now_mono=1.0, enable_renewals=True, enable_snapshots=False)
        assert "port_in_flight:RuntimeError" in s1.errors
        assert s1.launched_attempts == 1 and st.active_borrow_grants == {}

        port.in_flight_bindings = orig_inflight  # type: ignore[method-assign]
        coord._arb.select = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("arb_boom"))  # type: ignore[method-assign]
        _q_launch(2)
        s2 = coord.run_tick(now_mono=2.0, enable_renewals=True, enable_snapshots=False)
        assert "arbiter_select:RuntimeError" in s2.errors
        assert s2.launched_attempts == 1 and st.active_borrow_grants == {}
    finally:
        launcher.close()
        lane.stop()


def test_admitted_claims_reported_on_sending_tick_only(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        st = _state([_binding(1, tmp_path)])
        bk1 = next(iter(st.bindings))
        port = FakeProjectPort()
        coord = DispatchCoordinator(st, port, lane, machine_name=MACH_1)
        acq = AcquisitionId("acq-adm-cnt-1")
        coord.queue_claim_proposal(_make_claim_proposal(bk1, tmp_path, acq_id=acq, task_idx=1, gpu_ids=(0,)))
        coord.run_tick(now_mono=1.0, enable_renewals=False, enable_snapshots=False)
        _drain_into(lane, coord, expect=1)
        _drain_into(lane, coord, expect=1)
        tick1 = coord.run_tick(now_mono=2.0, enable_renewals=False, enable_snapshots=False)
        tick2 = coord.run_tick(now_mono=3.0, enable_renewals=False, enable_snapshots=False)
        assert tick1.admitted_claims == 1
        assert tick2.admitted_claims == 0
    finally:
        lane.stop()


def test_observe_claimant_identity_and_fencing_token_validation(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        st = _state([_binding(1, tmp_path)])
        bk1 = next(iter(st.bindings))
        port = FakeProjectPort()
        coord = DispatchCoordinator(st, port, lane, machine_name=MACH_1)
        acq = AcquisitionId("acq-obsval-1")
        tid = TaskId("000000000042")
        att = AttemptId(tid, 1)
        from qqtools.plugins.qexp.agent.dispatch import _ClaimRef

        ref = _ClaimRef(acq, tid, TxId("a" * 32), DIG_1, bk1, expected_attempt_id=att)
        base = {
            "runtime_id": bk1.runtime_id.value,
            "project_id": bk1.project_id.value,
            "binding_gen": bk1.binding_gen.value,
            "acquisition_id": acq.value,
            "task_id": tid.value,
            "attempt_id": att.value,
            "fencing_token": "9",
        }
        assert coord._extract_claim_fencing(base, ref) == (att, FencingToken(9))
        # Missing any single identity field must fail closed.
        for key in ("runtime_id", "project_id", "binding_gen", "acquisition_id", "task_id", "attempt_id"):
            incomplete = {k: v for k, v in base.items() if k != key}
            assert coord._extract_claim_fencing(incomplete, ref) is None, f"missing {key} accepted"
        # Contradictory identity fields must fail closed.
        for key, bad_val in (
            ("runtime_id", "0" * 64),
            ("project_id", "proj-other"),
            ("binding_gen", "f" * 32),
            ("acquisition_id", "acq-other"),
            ("task_id", "000000009999"),
            ("attempt_id", AttemptId(tid, 2).value),
        ):
            assert coord._extract_claim_fencing({**base, key: bad_val}, ref) is None, f"bad {key} accepted"
        # R4 P2-1: malformed or oversized numeric fencing_token and attempt_id fail closed without ValueError.
        for bad_tok in ("9" * 65, "not-a-num", "12.5", "０１", "0", -1, True):
            assert coord._extract_claim_fencing({**base, "fencing_token": bad_tok}, ref) is None
        for bad_att in ("bad-attempt", f"{tid.value}-attempt-{'9' * 5000}", f"{tid.value}-attempt-0"):
            assert coord._extract_claim_fencing({**base, "attempt_id": bad_att}, ref) is None
    finally:
        lane.stop()


def test_gate_durable_allocation_and_machine_validation(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        st = _state([_binding(1, tmp_path)])
        bk1 = next(iter(st.bindings))
        port = FakeProjectPort()
        # Intentionally omit coordinator machine_name (None): must STILL validate payload.machine_name == rec.identity.machine_name!
        coord = DispatchCoordinator(st, port, lane, machine_name=None)
        acq = AcquisitionId("acq-alloc-01")
        pl = _make_claim_proposal(bk1, tmp_path, acq_id=acq, task_idx=1, gpu_ids=(0,))
        rv = ledger.reserve_provisional(pl.reserve_request, capabilities=LOCAL_CAPS)
        assert isinstance(rv, ReservedProvisional)
        exp_rev = ExpectedRevision(Revision(rv.record.rev))

        for bad_pl in (
            CommitClaimRequestPayload(
                pl.reserve_request.task_id, acq, MACH_1, "gpu", pl.expected_task_rev, DIG_1, (1,), 0
            ),
            CommitClaimRequestPayload(
                pl.reserve_request.task_id, acq, MACH_1, "gpu", pl.expected_task_rev, DIG_1, (0,), 2
            ),
            CommitClaimRequestPayload(
                pl.reserve_request.task_id, acq, MACH_1, "cpu", pl.expected_task_rev, DIG_1, (), 1
            ),
            CommitClaimRequestPayload(
                pl.reserve_request.task_id, acq, MachineName("other-node"), "gpu", pl.expected_task_rev, DIG_1, (0,), 0
            ),
        ):
            creq = coord._mk_req(bk1, OperationKind.COMMIT_CLAIM, bad_pl)
            with pytest.raises(ValidationError) as exc_info:
                coord.prepare_and_submit_send_gate(creq, acquisition_id=acq, expected_rev=exp_rev)
            assert exc_info.value.code == "durable_reservation_mismatch"
    finally:
        lane.stop()


def test_single_absolute_tick_dispatch_budget_stops_slow_submissions(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        bindings = [_binding(i, tmp_path) for i in range(1, 5)]
        st = _state(bindings)
        bks = list(st.bindings)
        clock = [time.monotonic() + 10.0]
        start = clock[0]

        class SlowFakePort(FakeProjectPort):
            def submit(self, request: PortRequest[Any], *, gate_token: AdmitSend | None = None) -> SubmitReceipt:
                res = super().submit(request, gate_token=gate_token)
                clock[0] += 0.1
                return res

        port = SlowFakePort(free_slots=4)
        coord = DispatchCoordinator(
            st,
            port,
            lane,
            machine_name=MACH_1,
            port_io_timeout_seconds=0.25,
            clock_mono=lambda: clock[0],
        )
        for idx, bk in enumerate(bks, start=1):
            coord.queue_port_request(
                coord._mk_req(
                    bk,
                    OperationKind.RECONCILE_TX,
                    ReconcileTxRequestPayload(
                        "execution_reconcile",
                        TxSubjectKind.COMMIT_CLAIM,
                        TaskId(f"00000000{idx:04d}"),
                        TxId(f"{idx}" * 32),
                        DIG_1,
                    ),
                )
            )
        s1 = coord.run_tick(now_mono=start, enable_renewals=False, enable_snapshots=False)
        assert s1.submitted_port_requests == 3
        assert len(coord._port_q) == 1
        assert all(
            r.deadline_mono is None and r.submit_deadline_mono == pytest.approx(start + 0.25) for r, _ in port.submitted
        )
        s2 = coord.run_tick(now_mono=clock[0], enable_renewals=False, enable_snapshots=False)
        assert s2.submitted_port_requests == 1 and not coord._port_q
    finally:
        lane.stop()


def test_primary_and_borrow_serialized_both_succeed_durably(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        b1, b2 = _binding(1, tmp_path), _binding(2, tmp_path)
        st = _state([b1, b2])
        bk1, bk2 = list(st.bindings)
        _prove_primary_empty(st, bk1)
        _prove_primary_empty(st, bk2)
        coord = DispatchCoordinator(st, FakeProjectPort(), lane, ledger=ledger, machine_name=MACH_1)
        acq_p, acq_b = AcquisitionId("acq-ser-p01"), AcquisitionId("acq-ser-b01")
        coord.queue_claim_proposal(
            _make_claim_proposal(bk1, tmp_path, role="primary", acq_id=acq_p, task_idx=1, gpu_ids=(0,))
        )
        coord.queue_claim_proposal(
            _make_claim_proposal(bk2, tmp_path, role="borrow", acq_id=acq_b, task_idx=2, gpu_ids=(1,))
        )
        # Borrow waits while primary reservation (and its send gate) is in flight so digest stays fresh!
        s1 = coord.run_tick(now_mono=1.0, enable_renewals=False, enable_snapshots=False)
        assert s1.borrow_grants_issued == 0 and len(coord._claims) == 1
        _drain_into(lane, coord, expect=1)  # primary reserve -> gate
        _drain_into(lane, coord, expect=1)  # primary gate commits
        s2 = coord.run_tick(now_mono=2.0, enable_renewals=False, enable_snapshots=False)
        assert s2.borrow_grants_issued == 1 and not coord._claims
        _drain_into(lane, coord, expect=1)  # borrow reserve -> gate
        _drain_into(lane, coord, expect=1)  # borrow gate commits
        assert ledger.get_responsibility(acq_p).state.value == "MAY_HAVE_SENT"  # type: ignore[union-attr]
        assert ledger.get_responsibility(acq_b).state.value == "MAY_HAVE_SENT"  # type: ignore[union-attr]
    finally:
        lane.stop()


def test_durable_read_exception_preserves_gate_and_isolates_siblings(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    launcher = DetachedRunnerLauncher(start_reaper=False)
    try:
        b1, b2 = _binding(1, tmp_path), _binding(2, tmp_path)
        st = _state([b1, b2])
        bk1, bk2 = list(st.bindings)
        port = FakeProjectPort(free_slots=4)
        coord = DispatchCoordinator(st, port, lane, launcher=launcher, machine_name=MACH_1)
        acq = AcquisitionId("acq-readerr-1")
        coord.queue_claim_proposal(_make_claim_proposal(bk1, tmp_path, acq_id=acq, task_idx=1, gpu_ids=(0,)))
        coord.run_tick(now_mono=1.0, enable_renewals=False, enable_snapshots=False)
        _drain_into(lane, coord, expect=1)
        _drain_into(lane, coord, expect=1)
        assert len(coord._ready_gates) == 1

        orig_get = ledger.get_responsibility
        fail_once = [True]

        def _flaky_get(aid: AcquisitionId) -> Any:
            if fail_once[0] and aid == acq:
                fail_once[0] = False
                raise ResponsibilityTransitionError("transient_read", "injected")
            return orig_get(aid)

        ledger.get_responsibility = _flaky_get  # type: ignore[method-assign]
        tid_l = TaskId("000000070001")
        coord.queue_launch_ticket(
            LaunchTicket(
                bk2.project_id,
                tid_l,
                AttemptId(tid_l, 1),
                AcquisitionId("acq-re-lnch"),
                FencingToken(1),
                LaunchId("lnch-re-1"),
                (sys.executable, "-c", "pass"),
                tmp_path,
            )
        )
        coord.mark_renewal_unknown(bk1, now_mono=2.0)
        s1 = coord.run_tick(now_mono=2.0, enable_renewals=True, enable_snapshots=False)
        assert "gate_durable_read:ResponsibilityTransitionError" in s1.errors
        assert len(coord._ready_gates) == 1  # gate preserved!
        assert s1.launched_attempts == 1
        assert any(
            r.binding_key == bk2 and r.operation_kind is OperationKind.VALIDATE_AND_RENEW_REGISTRATION
            for r, _ in port.submitted
        )
        # Next tick recovers and dispatches binding A's preserved gate!
        s2 = coord.run_tick(now_mono=3.0, enable_renewals=False, enable_snapshots=False)
        assert s2.errors == () and not coord._ready_gates
        assert any(r.binding_key == bk1 and r.operation_kind is OperationKind.COMMIT_CLAIM for r, _ in port.submitted)
    finally:
        launcher.close()
        lane.stop()


def test_tracked_transition_recovers_on_error_and_submit_exception(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        st = _state([_binding(1, tmp_path)])
        bk1 = next(iter(st.bindings))
        port = FakeProjectPort()
        coord = DispatchCoordinator(st, port, lane, machine_name=MACH_1)

        # (a) lane.submit() raises -> retained in _tr_retry_q -> retried & unlinked.
        acq1 = AcquisitionId("acq-trerr-01")
        req1 = _reserve_and_dispatch_claim(coord, lane, bk1, tmp_path, acq_id=acq1, task_idx=1, gpu_id=0, port=port)
        orig_submit = lane.submit
        raise_once = [True]

        def _raising_submit(*args: Any, **kwargs: Any) -> bool:
            if raise_once[0]:
                raise_once[0] = False
                raise RuntimeError("lane_submit_boom")
            return orig_submit(*args, **kwargs)

        lane.submit = _raising_submit  # type: ignore[method-assign]
        ev1 = port.complete(
            req1,
            effect=EffectStatus.PROVEN_NO_EFFECT,
            payload=CommitClaimResponsePayload(req1.payload.task_id, acq1, TxDecisionStatus.SEALED_REJECTED),
        )
        assert coord.ingest_port_event(ev1, now_mono=3.0)
        assert len(coord._tr_retry_q) == 1
        # (b) outcome="error" BEFORE durable mutation -> re-read sees MAY_HAVE_SENT -> retained & retried!
        ptr = coord._tr_retry_q.popleft()
        coord._pending_trs[(ptr.op_id, acq1)] = ptr
        err_comp = LocalCommitCompletion(
            commit_key=acq1,
            expected_rev=ptr.expected_rev,
            op_id=ptr.op_id,
            owner_instance_id=st.instance_id,
            executor_epoch=st.executor_epoch,
            registry_revision=st.registry_revision,  # type: ignore[arg-type]
            binding_key=bk1,
            kind=LocalCommitKind.APPLY_TRANSITION,
            outcome="error",
            new_rev=None,
        )
        assert coord.ingest_local_completion(err_comp, now_mono=3.5)
        assert len(coord._tr_retry_q) == 1
        coord.run_tick(now_mono=4.0, enable_renewals=False, enable_snapshots=False)
        _drain_into(lane, coord, expect=1)
        assert ledger.get_responsibility(acq1) is None

        # (c) outcome="error" AFTER durable mutation (record already unlinked) -> settles cleanly without retrying!
        coord._pending_trs[(ptr.op_id, acq1)] = ptr
        assert coord.ingest_local_completion(err_comp, now_mono=5.0)
        assert not coord._tr_retry_q
    finally:
        lane.stop()


def test_observe_envelope_contradictions_and_winner_claimant_task_id(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        st = _state([_binding(1, tmp_path)])
        bk1 = next(iter(st.bindings))
        coord = DispatchCoordinator(st, FakeProjectPort(), lane, machine_name=MACH_1)
        from qqtools.plugins.qexp.agent.dispatch import _ClaimRef
        from qqtools.plugins.qexp.storage import canonical_json_bytes

        acq = AcquisitionId("acq-env-001")
        tid = TaskId("000000000042")
        att = AttemptId(tid, 1)
        ref = _ClaimRef(acq, tid, TxId("a" * 32), DIG_1, bk1, expected_attempt_id=att)
        full_wc = {
            "runtime_id": bk1.runtime_id.value,
            "project_id": bk1.project_id.value,
            "binding_gen": bk1.binding_gen.value,
            "acquisition_id": acq.value,
            "task_id": tid.value,
            "attempt_id": att.value,
            "fencing_token": 7,
        }
        wc_json = canonical_json_bytes(full_wc).decode("utf-8")
        assert coord._extract_claim_fencing({"winner_claimant": wc_json}, ref) == (att, FencingToken(7))

        # R6 P1-1: canonical 13-field LaunchClaimant.to_mapping() (no separate task_id key) succeeds!
        no_task = {k: v for k, v in full_wc.items() if k != "task_id"}
        assert coord._extract_claim_fencing(
            {"winner_claimant": canonical_json_bytes(no_task).decode("utf-8")}, ref
        ) == (att, FencingToken(7))
        # Contradictory explicit task_id in winner_claimant or outer flat entry MUST still fail closed!
        bad_wc_task = {**full_wc, "task_id": "000000009999"}
        assert (
            coord._extract_claim_fencing({"winner_claimant": canonical_json_bytes(bad_wc_task).decode("utf-8")}, ref)
            is None
        )
        assert (
            coord._extract_claim_fencing(
                {"winner_claimant": canonical_json_bytes(no_task).decode("utf-8"), "task_id": "000000009999"}, ref
            )
            is None
        )
        # Flat entries without winner_claimant still require explicit task_id.
        assert coord._extract_claim_fencing(no_task, ref) is None

        # Contradictory outer flat field MUST NOT overwrite attempt envelope acquisition_id.
        att_env = canonical_json_bytes({**full_wc, "acquisition_id": "acq-wrong"}).decode("utf-8")
        assert coord._extract_claim_fencing({"attempt": att_env, "acquisition_id": acq.value}, ref) is None

        # Overlapping contradictory winner_claimant vs attempt envelope MUST fail closed.
        att_ok = canonical_json_bytes({**full_wc, "fencing_token": 8}).decode("utf-8")
        assert coord._extract_claim_fencing({"attempt": att_ok, "winner_claimant": wc_json}, ref) is None
    finally:
        lane.stop()


def test_reserve_to_gate_transient_read_failure_retains_original_authority(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        st = _state([_binding(1, tmp_path)])
        bk1 = next(iter(st.bindings))
        faults = FaultStore()
        coord = DispatchCoordinator(st, FakeProjectPort(), lane, fault_store=faults, machine_name=MACH_1)
        acq = AcquisitionId("acq-r2g-001")
        coord.queue_claim_proposal(_make_claim_proposal(bk1, tmp_path, acq_id=acq, task_idx=1, gpu_ids=(0,)))
        coord.run_tick(now_mono=1.0, enable_renewals=False, enable_snapshots=False)
        raw_comps: list[LocalCommitCompletion] = []
        deadline = time.monotonic() + 3.0
        while not raw_comps and time.monotonic() < deadline:
            raw_comps.extend(lane.drain_completions())
            if not raw_comps:
                time.sleep(0.01)

        orig_get = ledger.get_responsibility
        fail_once = [True]

        def _flaky_get(aid: AcquisitionId) -> Any:
            if fail_once[0] and aid == acq:
                fail_once[0] = False
                raise ResponsibilityTransitionError("transient_read", "injected")
            return orig_get(aid)

        ledger.get_responsibility = _flaky_get  # type: ignore[method-assign]
        assert coord.ingest_local_completion(raw_comps[0], now_mono=2.0)
        assert len(coord._gate_retry_q) == 1
        assert coord._gate_retry_q[0].spec.executor_epoch == Epoch(1)
        assert ledger.get_responsibility(acq).state.value == "RESERVED_UNSENT"  # type: ignore[union-attr]
        coord.run_tick(now_mono=3.0, enable_renewals=False, enable_snapshots=False)
        _drain_into(lane, coord, expect=1)
        assert ledger.get_responsibility(acq).state.value == "MAY_HAVE_SENT"  # type: ignore[union-attr]
    finally:
        lane.stop()


def test_ambiguous_mark_claim_committed_preserves_reconcile_on_missing_or_contradictory_state(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        from qqtools.plugins.qexp.agent.dispatch import _PendingTr
        from qqtools.plugins.qexp.machine import ScopedResolution

        st = _state([_binding(1, tmp_path)])
        bk1 = next(iter(st.bindings))
        faults = FaultStore()
        coord = DispatchCoordinator(st, FakeProjectPort(), lane, fault_store=faults, machine_name=MACH_1)
        tid = TaskId("000000000055")
        att1, att2 = AttemptId(tid, 1), AttemptId(tid, 2)
        tx = TxId("c" * 32)
        res_stub = ScopedResolution(
            AuthorityStatus.CURRENT,
            EffectStatus.COMMITTED,
            TxSubjectKind.COMMIT_CLAIM,
            TxDecisionStatus.COMMITTED,
            tid,
            att1,
            AcquisitionId("acq-miss-55"),
            tx,
            DIG_1,
            "committed",
        )

        # (a) Unexpectedly missing responsibility on ambiguous MarkClaimCommitted keeps pending entry + records fault.
        acq_miss = AcquisitionId("acq-miss-55")
        coord.pending_committed_claim_reconciles[acq_miss] = res_stub
        ptr_miss = _PendingTr(
            OperationId("op-tr-miss"),
            acq_miss,
            ExpectedRevision(Revision(1)),
            MarkClaimCommitted(att1, 1, FencingToken(7), tx),
            bk1,
            Revision(1),
            tx,
            RequestId("d" * 32),
            clear_reconcile_on_commit=True,
        )
        coord._pending_trs[(ptr_miss.op_id, acq_miss)] = ptr_miss
        err_miss = LocalCommitCompletion(
            acq_miss,
            ptr_miss.expected_rev,
            ptr_miss.op_id,
            st.instance_id,
            st.executor_epoch,
            Revision(1),
            bk1,
            LocalCommitKind.APPLY_TRANSITION,
            "error",
            None,
        )
        assert coord.ingest_local_completion(err_miss, now_mono=1.0)
        assert acq_miss in coord.pending_committed_claim_reconciles
        assert any(f.code == "dispatch_tr_missing_after_claim_commit_error" for f in faults.active)

        # (b) Contradictory AUTH_PENDING fencing_token/attempt_id keeps pending entry + records fault.
        acq_con = AcquisitionId("acq-con-55")
        pl = _make_claim_proposal(bk1, tmp_path, acq_id=acq_con, task_idx=55, gpu_ids=(0,))
        rv = ledger.reserve_provisional(pl.reserve_request, capabilities=LOCAL_CAPS)
        assert isinstance(rv, ReservedProvisional)
        sg = ledger.commit_send_gate(
            acq_con,
            ExpectedRevision(Revision(rv.record.rev)),
            capabilities=LOCAL_CAPS,
            tx_id=tx,
            epoch=Epoch(1),
            request_id=RequestId("e" * 32),
        )
        assert isinstance(sg, SendGateCommitted)
        mc = ledger.apply_transition(
            acq_con,
            ExpectedRevision(Revision(sg.record.rev)),
            MarkClaimCommitted(att2, 2, FencingToken(99), tx),
            capabilities=LOCAL_CAPS,
        )
        assert hasattr(mc, "record")
        coord.pending_committed_claim_reconciles[acq_con] = res_stub
        ptr_con = _PendingTr(
            OperationId("op-tr-con"),
            acq_con,
            ExpectedRevision(Revision(sg.record.rev)),
            MarkClaimCommitted(att1, 1, FencingToken(7), tx),
            bk1,
            Revision(1),
            tx,
            RequestId("e" * 32),
            clear_reconcile_on_commit=True,
        )
        coord._pending_trs[(ptr_con.op_id, acq_con)] = ptr_con
        err_con = LocalCommitCompletion(
            acq_con,
            ptr_con.expected_rev,
            ptr_con.op_id,
            st.instance_id,
            st.executor_epoch,
            Revision(1),
            bk1,
            LocalCommitKind.APPLY_TRANSITION,
            "error",
            None,
        )
        assert coord.ingest_local_completion(err_con, now_mono=2.0)
        assert acq_con in coord.pending_committed_claim_reconciles
        assert any(f.code == "dispatch_tr_contradictory_claim_state_error" for f in faults.active)
    finally:
        lane.stop()


def test_registered_binding_machine_and_shared_root_enforced_without_coord_machine(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        b1 = _binding(1, tmp_path)
        st = _state([b1])
        bk1 = next(iter(st.bindings))
        # Coordinator machine_name intentionally None: must enforce registered ProjectBinding machine & shared_root!
        coord = DispatchCoordinator(st, FakeProjectPort(), lane, machine_name=None)
        wrong_mach = MachineName("node-wrong")
        bad_rr = ProvisionalReserveRequest(
            project_id=bk1.project_id,
            shared_root=Path(b1.shared_root),
            machine_name=wrong_mach,
            binding_generation=bk1.binding_gen,
            task_id=TaskId("000000000066"),
            group_name=None,
            lane="gpu",
            gpu_ids=(0,),
            cpu_slots=None,
            admission_role="primary",
            admitted_as_borrow=False,
            gpu_limit_gpus=None,
            group_worker_set_epoch=None,
            worker_state_epoch=None,
            expected_registry_revision=Revision(1),
            acquisition_id=AcquisitionId("acq-rmach-66"),
        )
        # Proposal with wrong machine rejected before reserve!
        coord.queue_claim_proposal(ClaimProposal(bk1, bad_rr, ExpectedRevision(Revision(1)), DIG_1))
        coord.run_tick(now_mono=1.0, enable_renewals=False, enable_snapshots=False)
        assert any(s.detail == "proposal_identity_mismatch" for s in coord.stale_gate_completions)
        assert ledger.get_responsibility(AcquisitionId("acq-rmach-66")) is None

        # Even if proposal AND durable reservation agree on node-wrong, gate validation rejects against binding node-a!
        rv_m = ledger.reserve_provisional(bad_rr, capabilities=LOCAL_CAPS)
        assert isinstance(rv_m, ReservedProvisional)
        creq_m = coord._mk_req(
            bk1,
            OperationKind.COMMIT_CLAIM,
            CommitClaimRequestPayload(
                bad_rr.task_id,
                AcquisitionId("acq-rmach-66"),
                wrong_mach,
                "gpu",
                ExpectedRevision(Revision(1)),
                DIG_1,
                (0,),
                0,
            ),
        )
        with pytest.raises(ValidationError) as exc_m:
            coord.prepare_and_submit_send_gate(
                creq_m,
                acquisition_id=AcquisitionId("acq-rmach-66"),
                expected_rev=ExpectedRevision(Revision(rv_m.record.rev)),
            )
        assert exc_m.value.code == "durable_reservation_mismatch"

        # Wrong canonical_shared_root on PortRequest also rejected against registered binding & durable identity!
        acq_r = AcquisitionId("acq-rroot-67")
        good_pl = _make_claim_proposal(bk1, tmp_path, acq_id=acq_r, task_idx=67, gpu_ids=(1,))
        rv_r = ledger.reserve_provisional(good_pl.reserve_request, capabilities=LOCAL_CAPS)
        assert isinstance(rv_r, ReservedProvisional)
        creq_r = coord._mk_req(
            bk1,
            OperationKind.COMMIT_CLAIM,
            CommitClaimRequestPayload(
                good_pl.reserve_request.task_id, acq_r, MACH_1, "gpu", ExpectedRevision(Revision(1)), DIG_1, (1,), 0
            ),
        )
        from dataclasses import replace as dc_replace

        creq_bad_root = dc_replace(creq_r, canonical_shared_root=str(tmp_path / "wrong-shared-root"))
        with pytest.raises(ValidationError) as exc_r:
            coord.prepare_and_submit_send_gate(
                creq_bad_root, acquisition_id=acq_r, expected_rev=ExpectedRevision(Revision(rv_r.record.rev))
            )
        assert exc_r.value.code == "durable_reservation_mismatch"
    finally:
        lane.stop()


def test_stale_explicit_borrow_digest_retry_refreshes_from_ledger(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        b1, b2 = _binding(1, tmp_path), _binding(2, tmp_path)
        st = _state([b1, b2])
        bk1, bk2 = list(st.bindings)
        _prove_primary_empty(st, bk1)
        _prove_primary_empty(st, bk2)
        coord = DispatchCoordinator(st, FakeProjectPort(), lane, machine_name=MACH_1)
        stale_dig = ledger.capacity_digest_readonly()
        # Mutate ledger with a primary reservation so stale_dig is genuinely invalid!
        p_pl = _make_claim_proposal(
            bk1, tmp_path, role="primary", acq_id=AcquisitionId("acq-sd-p1"), task_idx=1, gpu_ids=(0,)
        )
        rv = ledger.reserve_provisional(p_pl.reserve_request, capabilities=LOCAL_CAPS)
        assert isinstance(rv, ReservedProvisional)
        acq_b = AcquisitionId("acq-sd-b1")
        b_pl = _make_claim_proposal(
            bk2, tmp_path, role="borrow", acq_id=acq_b, task_idx=2, gpu_ids=(1,), borrow_digest=stale_dig
        )
        coord.queue_claim_proposal(b_pl)
        coord.run_tick(now_mono=1.0, enable_renewals=False, enable_snapshots=False)
        _drain_into(lane, coord, expect=1)  # rejected borrow_grant_invalid -> drops stale explicit digest & re-queues!
        assert len(coord._claims) == 1 and coord._claims[0].borrow_capacity_digest is None
        coord.run_tick(now_mono=2.0, enable_renewals=False, enable_snapshots=False)
        _drain_into(lane, coord, expect=1)  # succeeds with fresh ledger digest!
        _drain_into(lane, coord, expect=1)  # send gate commits!
        assert ledger.get_responsibility(acq_b).state.value == "MAY_HAVE_SENT"  # type: ignore[union-attr]
    finally:
        lane.stop()


def test_ready_gate_rechecks_tick_deadline_before_pop_and_submit(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        st = _state([_binding(1, tmp_path)])
        bk1 = next(iter(st.bindings))
        clock = [time.monotonic() + 10.0]
        start = clock[0]
        port = FakeProjectPort(free_slots=4)
        coord = DispatchCoordinator(
            st, port, lane, machine_name=MACH_1, port_io_timeout_seconds=0.25, clock_mono=lambda: clock[0]
        )
        acq = AcquisitionId("acq-rechk-1")
        coord.queue_claim_proposal(_make_claim_proposal(bk1, tmp_path, acq_id=acq, task_idx=1, gpu_ids=(0,)))
        coord.run_tick(now_mono=start, enable_renewals=False, enable_snapshots=False)
        _drain_into(lane, coord, expect=1)
        _drain_into(lane, coord, expect=1)
        assert len(coord._ready_gates) == 1

        orig_get = ledger.get_responsibility
        bump_once = [True]

        def _slow_get(aid: AcquisitionId) -> Any:
            rec = orig_get(aid)
            if bump_once[0] and aid == acq:
                bump_once[0] = False
                clock[0] += 0.3  # expires tick_deadline AFTER read, BEFORE pop & submit!
            return rec

        ledger.get_responsibility = _slow_get  # type: ignore[method-assign]
        s1 = coord.run_tick(now_mono=start, enable_renewals=False, enable_snapshots=False)
        assert s1.submitted_port_requests == 0
        assert len(coord._ready_gates) == 1
        assert not port.submitted and not coord._port_q
        # Next tick with fresh budget dispatches the preserved ready gate cleanly!
        s2 = coord.run_tick(now_mono=clock[0], enable_renewals=False, enable_snapshots=False)
        assert s2.submitted_port_requests == 1 and not coord._ready_gates
        assert port.submitted[0][0].operation_kind is OperationKind.COMMIT_CLAIM
    finally:
        lane.stop()


def test_observe_real_launch_claimant_mapping_advances_to_auth_pending(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        from qqtools.plugins.qexp.kernel import LaunchClaimant, Nonce
        from qqtools.plugins.qexp.storage import canonical_json_bytes

        st = _state([_binding(1, tmp_path)])
        bk1 = next(iter(st.bindings))
        port = FakeProjectPort()
        coord = DispatchCoordinator(st, port, lane, machine_name=MACH_1)
        acq = AcquisitionId("acq-lc-e2e-1")
        req = _reserve_and_dispatch_claim(coord, lane, bk1, tmp_path, acq_id=acq, task_idx=1, gpu_id=0, port=port)
        tid = req.payload.task_id
        att = AttemptId(tid, 1)
        assert coord.ingest_port_event(port.complete(req, effect=EffectStatus.UNKNOWN, payload=None), now_mono=3.0)
        coord.run_tick(now_mono=4.0, enable_renewals=False, enable_snapshots=False)
        recon = port.submitted[-1][0]
        assert coord.ingest_port_event(
            port.complete(
                recon,
                effect=EffectStatus.COMMITTED,
                payload=ReconcileTxResponsePayload(
                    TxSubjectKind.COMMIT_CLAIM, tid, att, acq, req.tx_id, DIG_1, TxDecisionStatus.COMMITTED, "committed"
                ),
            ),
            now_mono=4.5,
        )
        coord.run_tick(now_mono=5.0, enable_renewals=False, enable_snapshots=False)
        obs_req = port.submitted[-1][0]
        claimant = LaunchClaimant(
            runtime_id=bk1.runtime_id,
            project_id=bk1.project_id,
            binding_gen=bk1.binding_gen,
            acquisition_id=acq,
            attempt_id=att,
            fencing_token=FencingToken(7),
            launch_id=LaunchId("lnch-lc-1"),
            runner_nonce=Nonce("a" * 32),
            host_id=HOST_1,
            boot_id=BOOT_1,
            pid_ns=4026531836,
            wrapper_pid=12345,
            wrapper_start_ticks=100,
        )
        wc_json = canonical_json_bytes(claimant.to_mapping()).decode("utf-8")
        obs_pl = ObserveScopeStateResponsePayload(
            "attempt", ProofVerdict.VERIFIED, summary_entries={"winner_claimant": wc_json}
        )
        assert coord.ingest_port_event(
            port.complete(obs_req, effect=EffectStatus.COMMITTED, payload=obs_pl), now_mono=5.5
        )
        _drain_into(lane, coord, expect=1)
        rec = ledger.get_responsibility(acq)
        assert rec is not None and rec.state.value == "AUTH_PENDING"
        assert acq not in coord.pending_committed_claim_reconciles
    finally:
        lane.stop()


def test_send_gate_error_recovers_before_and_after_durable_write(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        st = _state([_binding(1, tmp_path)])
        bk1 = next(iter(st.bindings))
        port = FakeProjectPort()
        faults = FaultStore()
        coord = DispatchCoordinator(st, port, lane, fault_store=faults, machine_name=MACH_1)

        # (a) error while still RESERVED_UNSENT -> retained in _gate_retry_q & retried cleanly to MAY_HAVE_SENT.
        acq_a = AcquisitionId("acq-gerr-a1")
        pl_a = _make_claim_proposal(bk1, tmp_path, acq_id=acq_a, task_idx=1, gpu_ids=(0,))
        rv_a = ledger.reserve_provisional(pl_a.reserve_request, capabilities=LOCAL_CAPS)
        assert isinstance(rv_a, ReservedProvisional)
        creq_a = coord._mk_req(
            bk1,
            OperationKind.COMMIT_CLAIM,
            CommitClaimRequestPayload(
                pl_a.reserve_request.task_id, acq_a, MACH_1, "gpu", pl_a.expected_task_rev, DIG_1, (0,), 0
            ),
        )
        op_a = OperationId("op-gerr-a1")
        sp_a = coord._gate.prepare_gate_spec(
            creq_a,
            acquisition_id=acq_a,
            expected_rev=ExpectedRevision(Revision(rv_a.record.rev)),
            executor_epoch=st.executor_epoch,
            owner_instance_id=st.instance_id,
        )
        coord._gates[(op_a, acq_a)] = PendingSendGate(op_a, sp_a, creq_a)
        err_a = LocalCommitCompletion(
            acq_a,
            sp_a.expected_rev,
            op_a,
            st.instance_id,
            st.executor_epoch,
            Revision(1),
            bk1,
            LocalCommitKind.COMMIT_SEND_GATE,
            "error",
            None,
            tx_id=sp_a.tx_id,
            request_id=sp_a.request_id,
        )
        assert coord.ingest_local_completion(err_a, now_mono=1.0)
        assert len(coord._gate_retry_q) == 1
        assert any(f.code == "dispatch_gate_error_retry_error" for f in faults.active)
        coord.run_tick(now_mono=2.0, enable_renewals=False, enable_snapshots=False)
        _drain_into(lane, coord, expect=1)
        assert ledger.get_responsibility(acq_a).state.value == "MAY_HAVE_SENT"  # type: ignore[union-attr]

        # (b) error AFTER MAY_HAVE_SENT with matching send_gate.tx_id -> routes to #7 ReconcileTx (no gate replay!).
        acq_b = AcquisitionId("acq-gerr-b1")
        pl_b = _make_claim_proposal(bk1, tmp_path, acq_id=acq_b, task_idx=2, gpu_ids=(1,))
        rv_b = ledger.reserve_provisional(pl_b.reserve_request, capabilities=LOCAL_CAPS)
        assert isinstance(rv_b, ReservedProvisional)
        creq_b = coord._mk_req(
            bk1,
            OperationKind.COMMIT_CLAIM,
            CommitClaimRequestPayload(
                pl_b.reserve_request.task_id, acq_b, MACH_1, "gpu", pl_b.expected_task_rev, DIG_1, (1,), 0
            ),
        )
        op_b = OperationId("op-gerr-b1")
        sp_b = coord._gate.prepare_gate_spec(
            creq_b,
            acquisition_id=acq_b,
            expected_rev=ExpectedRevision(Revision(rv_b.record.rev)),
            executor_epoch=st.executor_epoch,
            owner_instance_id=st.instance_id,
        )
        sg_b = ledger.commit_send_gate(
            acq_b,
            sp_b.expected_rev,
            capabilities=LOCAL_CAPS,
            tx_id=sp_b.tx_id,
            epoch=sp_b.executor_epoch,
            request_id=sp_b.request_id,
        )
        assert isinstance(sg_b, SendGateCommitted)
        coord._gates[(op_b, acq_b)] = PendingSendGate(op_b, sp_b, creq_b)
        err_b = LocalCommitCompletion(
            acq_b,
            sp_b.expected_rev,
            op_b,
            st.instance_id,
            st.executor_epoch,
            Revision(1),
            bk1,
            LocalCommitKind.COMMIT_SEND_GATE,
            "error",
            None,
            tx_id=sp_b.tx_id,
            request_id=sp_b.request_id,
        )
        assert coord.ingest_local_completion(err_b, now_mono=3.0)
        assert not coord._gate_retry_q and len(coord._port_q) == 1
        assert any(f.code == "dispatch_gate_error_reconcile_error" for f in faults.active)
        coord.run_tick(now_mono=4.0, enable_renewals=False, enable_snapshots=False)
        assert port.submitted[-1][0].operation_kind is OperationKind.RECONCILE_TX

        # (c) R7 P1-1: post-write MAY_HAVE_SENT + outcome="error" + one-shot durable read failure ->
        # retained in _gate_recover_q, re-inspected on next tick -> routes to #7 ReconcileTx with zero gate replay!
        port_c = FakeProjectPort()
        coord_c = DispatchCoordinator(st, port_c, lane, fault_store=faults, machine_name=MACH_1)
        acq_c = AcquisitionId("acq-gerr-c1")
        pl_c = _make_claim_proposal(bk1, tmp_path, acq_id=acq_c, task_idx=3, gpu_ids=(2,))
        rv_c = ledger.reserve_provisional(pl_c.reserve_request, capabilities=LOCAL_CAPS)
        assert isinstance(rv_c, ReservedProvisional)
        creq_c = coord_c._mk_req(
            bk1,
            OperationKind.COMMIT_CLAIM,
            CommitClaimRequestPayload(
                pl_c.reserve_request.task_id, acq_c, MACH_1, "gpu", pl_c.expected_task_rev, DIG_1, (2,), 0
            ),
        )
        op_c = OperationId("op-gerr-c1")
        sp_c = coord_c._gate.prepare_gate_spec(
            creq_c,
            acquisition_id=acq_c,
            expected_rev=ExpectedRevision(Revision(rv_c.record.rev)),
            executor_epoch=st.executor_epoch,
            owner_instance_id=st.instance_id,
        )
        sg_c = ledger.commit_send_gate(
            acq_c,
            sp_c.expected_rev,
            capabilities=LOCAL_CAPS,
            tx_id=sp_c.tx_id,
            epoch=sp_c.executor_epoch,
            request_id=sp_c.request_id,
        )
        assert isinstance(sg_c, SendGateCommitted)
        coord_c._gates[(op_c, acq_c)] = PendingSendGate(op_c, sp_c, creq_c)
        err_c = LocalCommitCompletion(
            acq_c,
            sp_c.expected_rev,
            op_c,
            st.instance_id,
            st.executor_epoch,
            Revision(1),
            bk1,
            LocalCommitKind.COMMIT_SEND_GATE,
            "error",
            None,
            tx_id=sp_c.tx_id,
            request_id=sp_c.request_id,
        )
        orig_get = ledger.get_responsibility
        fail_once = [True]

        def flaky_get(aid: AcquisitionId) -> Any:
            if aid == acq_c and fail_once[0]:
                fail_once[0] = False
                raise ResponsibilityTransitionError("transient_read", "transient durable read failure")
            return orig_get(aid)

        ledger.get_responsibility = flaky_get  # type: ignore[method-assign]
        try:
            assert coord_c.ingest_local_completion(err_c, now_mono=5.0)
            assert len(coord_c._gate_recover_q) == 1
            assert not coord_c._gate_retry_q
            gate_replays_before = len(coord_c._gates)
            coord_c.run_tick(now_mono=6.0, enable_renewals=False, enable_snapshots=False)
            assert not coord_c._gate_recover_q
            assert not coord_c._gate_retry_q
            assert len(coord_c._gates) == gate_replays_before
            assert any(
                req.operation_kind is OperationKind.RECONCILE_TX and req.payload.original_tx_id == sp_c.tx_id
                for req, _ in port_c.submitted
            )
            still = orig_get(acq_c)
            assert still is not None and still.state.value == "MAY_HAVE_SENT"
        finally:
            ledger.get_responsibility = orig_get  # type: ignore[method-assign]
    finally:
        lane.stop()


def test_transition_not_found_on_mark_claim_committed_preserves_reconcile_and_faults(tmp_path: Path) -> None:
    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        from qqtools.plugins.qexp.agent.dispatch import _PendingTr
        from qqtools.plugins.qexp.machine import ScopedResolution, TransitionNotFound

        st = _state([_binding(1, tmp_path)])
        bk1 = next(iter(st.bindings))
        faults = FaultStore()
        coord = DispatchCoordinator(st, FakeProjectPort(), lane, fault_store=faults, machine_name=MACH_1)
        acq = AcquisitionId("acq-tnf-001")
        tid = TaskId("000000000091")
        att = AttemptId(tid, 1)
        tx = TxId("9" * 32)
        coord.pending_committed_claim_reconciles[acq] = ScopedResolution(
            AuthorityStatus.CURRENT,
            EffectStatus.COMMITTED,
            TxSubjectKind.COMMIT_CLAIM,
            TxDecisionStatus.COMMITTED,
            tid,
            att,
            acq,
            tx,
            DIG_1,
            "committed",
        )
        ptr = _PendingTr(
            OperationId("op-tnf-1"),
            acq,
            ExpectedRevision(Revision(1)),
            MarkClaimCommitted(att, 1, FencingToken(7), tx),
            bk1,
            Revision(1),
            tx,
            RequestId("8" * 32),
            clear_reconcile_on_commit=True,
        )
        assert coord._dispatch_pending_tr(ptr, now=1.0)
        comps = _drain_into(lane, coord, expect=1)
        assert comps[0].outcome == "rejected" and isinstance(comps[0].payload, TransitionNotFound)
        assert acq in coord.pending_committed_claim_reconciles
        assert any(f.code == "dispatch_tr_missing_after_claim_commit_error" for f in faults.active)
    finally:
        lane.stop()


def test_reconciled_claim_and_unknown_authorize_launch_replay_same_tx_to_launch_ticket(tmp_path: Path) -> None:
    """P1-1: Reconciled claim recovers task_rev and UNKNOWN AuthorizeLaunch replays same tx_id/launch_id."""
    from qqtools.plugins.qexp.isolation import AuthorizeLaunchResponsePayload

    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        b1 = _binding(1, tmp_path)
        st = _state([b1])
        bk1 = next(iter(st.bindings))
        port = FakeProjectPort(free_slots=4)
        launched: list[LaunchTicket] = []

        class _StubLauncher:
            def initiate(self, ticket: LaunchTicket, *, capabilities: Any) -> Any:
                launched.append(ticket)
                return None

        def _fake_argv(**kw: Any) -> tuple[str, ...]:
            return ("/usr/bin/python3", "-m", "runner", kw["launch_id"])

        coord = DispatchCoordinator(
            st,
            port,
            lane,
            ledger=ledger,
            launcher=_StubLauncher(),  # type: ignore[arg-type]
            machine_name=MACH_1,
            runtime_root=paths.root,
            available_gpus=(),
            runner_argv_builder=_fake_argv,
            clock_utc_fn=lambda: NOW_UTC,
        )
        tid = TaskId("000000000051")
        att = AttemptId(tid, 1)
        acq = AcquisitionId("acq-auth-replay-1")
        rr = _make_claim_proposal(bk1, tmp_path, acq_id=acq, task_idx=51, gpu_ids=(0,)).reserve_request
        res = ledger.reserve_provisional(rr, capabilities=LOCAL_CAPS)
        assert isinstance(res, ReservedProvisional)
        tx_claim = TxId("a" * 32)
        g = ledger.commit_send_gate(
            acq,
            ExpectedRevision(Revision(res.record.rev)),
            capabilities=LOCAL_CAPS,
            tx_id=tx_claim,
            epoch=Epoch(1),
            request_id=RequestId("b" * 32),
        )
        assert isinstance(g, SendGateCommitted)

        # Simulate reconciled claim -> ObserveScopeState("attempt") returning task_rev="4".
        from qqtools.plugins.qexp.agent.dispatch import _ClaimRef

        ref = _ClaimRef(acq, tid, tx_claim, DIG_1, bk1, expected_attempt_id=att)
        coord._enqueue_claim_observe(ref)
        coord.run_tick(now_mono=1.0, enable_renewals=False, enable_snapshots=False)
        obs_req = next(r for r, _ in port.submitted if r.operation_kind is OperationKind.OBSERVE_SCOPE_STATE)
        obs_ev = port.complete(
            obs_req,
            effect=EffectStatus.PROVEN_NO_EFFECT,
            payload=ObserveScopeStateResponsePayload(
                scope_kind="attempt",
                verdict=ProofVerdict.VERIFIED,
                summary_entries={
                    "runtime_id": bk1.runtime_id.value,
                    "project_id": bk1.project_id.value,
                    "binding_gen": bk1.binding_gen.value,
                    "acquisition_id": acq.value,
                    "task_id": tid.value,
                    "attempt_id": att.value,
                    "fencing_token": "9",
                    "task_rev": "4",
                },
            ),
        )
        assert coord.ingest_port_event(obs_ev, now_mono=1.1) is True
        # Drain MarkClaimCommitted -> automatically enqueues #6 AUTHORIZE_LAUNCH.
        _drain_into(lane, coord, expect=1)
        coord.run_tick(now_mono=1.2, enable_renewals=False, enable_snapshots=False)
        auth_reqs = [r for r, _ in port.submitted if r.operation_kind is OperationKind.AUTHORIZE_LAUNCH]
        assert len(auth_reqs) == 1
        first_auth = auth_reqs[0]
        assert first_auth.payload.expected_task_rev == ExpectedRevision(Revision(4))

        # Deliver UNKNOWN on first AuthorizeLaunch -> must replay EXACT same tx_id & launch_id!
        unk_ev = port.complete(first_auth, effect=EffectStatus.UNKNOWN, payload=None)
        assert coord.ingest_port_event(unk_ev, now_mono=1.3) is True
        coord.run_tick(now_mono=10.0, enable_renewals=False, enable_snapshots=False)
        auth_reqs = [r for r, _ in port.submitted if r.operation_kind is OperationKind.AUTHORIZE_LAUNCH]
        assert len(auth_reqs) == 2
        replay_auth = auth_reqs[1]
        assert replay_auth.tx_id == first_auth.tx_id
        assert replay_auth.payload.launch_id == first_auth.payload.launch_id

        # Deliver COMMITTED on replay -> MarkLaunchAuthorized -> LAUNCH_INTENT -> LaunchTicket initiated!
        ok_ev = port.complete(
            replay_auth,
            effect=EffectStatus.COMMITTED,
            payload=AuthorizeLaunchResponsePayload(
                task_id=tid,
                attempt_id=att,
                launch_id=replay_auth.payload.launch_id,
                decision=TxDecisionStatus.COMMITTED,
                task_rev=Revision(5),
            ),
        )
        assert coord.ingest_port_event(ok_ev, now_mono=10.1) is True
        _drain_into(lane, coord, expect=1)
        rec_after = ledger.get_responsibility(acq)
        assert rec_after is not None and rec_after.state.value == "LAUNCH_INTENT"
        coord.run_tick(now_mono=10.2, enable_renewals=False, enable_snapshots=False)
        assert len(launched) == 1
        assert launched[0].launch_id == first_auth.payload.launch_id
    finally:
        lane.stop()


def test_external_sync_submit_exception_clears_inflight_and_emits_unknown(tmp_path: Path) -> None:
    """P1-2: port.submit() failure on externally owned sync request clears sink inflight and notifies unknown."""
    from qqtools.plugins.qexp.agent.sync_adapter import AgentExecutionSyncSink, BindingContext

    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        b1 = _binding(1, tmp_path)
        st = _state([b1])
        bk1 = next(iter(st.bindings))
        port = FakeProjectPort(free_slots=4)

        def _boom_submit(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("worker_acquisition_timeout")

        port.submit = _boom_submit  # type: ignore[method-assign]
        coord = DispatchCoordinator(st, port, lane, ledger=ledger, machine_name=MACH_1, clock_utc_fn=lambda: NOW_UTC)
        sync_sink = AgentExecutionSyncSink(
            port,
            binding_resolver=lambda _pid: BindingContext(bk1, b1.shared_root, Revision(1), True),
        )
        sync_sink.set_submitter(coord.queue_external_port_request)
        coord.set_external_submit_failure_callback(lambda r, _e: sync_sink.fail_submission(r))

        tid = TaskId("000000000052")
        att = AttemptId(tid, 1)
        req = exec_ports.ObserveAttemptRequest(bk1.project_id, tid, att, AcquisitionId("acq-ext-1"), FencingToken(1))
        tkt = sync_sink.submit_observe_attempt(req)
        assert tkt.key in sync_sink.inflight_keys()

        coord.run_tick(now_mono=1.0, enable_renewals=False, enable_snapshots=False)
        assert tkt.key not in sync_sink.inflight_keys()
        results = sync_sink.poll_results()
        assert len(results) == 1 and results[0].effect_status is EffectStatus.UNKNOWN
    finally:
        lane.stop()


def test_authorize_launch_ensure_directory_failure_retains_pending_auth_and_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-1: ensure_directory failure on COMMITTED AuthorizeLaunch retains _PendingAuth and retries."""
    from qqtools.plugins.qexp import storage as _st_mod
    from qqtools.plugins.qexp.isolation import AuthorizeLaunchResponsePayload

    paths, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        b1 = _binding(1, tmp_path)
        st = _state([b1])
        bk1 = next(iter(st.bindings))
        port = FakeProjectPort(free_slots=4)
        launched: list[Any] = []

        class _FakeLauncher:
            def initiate(self, ticket: Any, *, capabilities: Any) -> None:
                launched.append(ticket)

        coord = DispatchCoordinator(
            st,
            port,
            lane,
            ledger=ledger,
            launcher=_FakeLauncher(),  # type: ignore[arg-type]
            machine_name=MACH_1,
            runtime_root=paths.root,
            runner_argv_builder=lambda **_kw: ("/usr/bin/python3",),
            clock_utc_fn=lambda: NOW_UTC,
        )
        tid = TaskId("000000000053")
        att = AttemptId(tid, 1)
        acq = AcquisitionId("acq-auth-dir-fail")
        coord.queue_claim_proposal(_make_claim_proposal(bk1, tmp_path, acq_id=acq, task_idx=53, gpu_ids=(0,)))
        coord.run_tick(now_mono=1.0, enable_renewals=False, enable_snapshots=False)
        _drain_into(lane, coord, expect=1)
        _drain_into(lane, coord, expect=1)
        coord.run_tick(now_mono=1.1, enable_renewals=False, enable_snapshots=False)
        claim_req = next(r for r, _ in port.submitted if r.operation_kind is OperationKind.COMMIT_CLAIM)
        claim_ev = port.complete(
            claim_req,
            effect=EffectStatus.COMMITTED,
            payload=CommitClaimResponsePayload(
                task_id=tid,
                acquisition_id=acq,
                attempt_id=att,
                fencing_token=FencingToken(1),
                decision=TxDecisionStatus.COMMITTED,
                task_rev=Revision(4),
            ),
        )
        assert coord.ingest_port_event(claim_ev, now_mono=1.2) is True
        _drain_into(lane, coord, expect=1)

        # Dispatch AuthorizeLaunch #1.
        coord.run_tick(now_mono=1.3, enable_renewals=False, enable_snapshots=False)
        auth_req1 = next(r for r, _ in port.submitted if r.operation_kind is OperationKind.AUTHORIZE_LAUNCH)

        # Inject OSError in ensure_directory during COMMITTED response handling.
        orig_ensure = _st_mod.ensure_directory
        fail_once = [True]

        def _flaky_ensure(path: Path, *args: Any, **kwargs: Any) -> Path:
            if fail_once[0]:
                fail_once[0] = False
                raise OSError("transient_mkdir_io_error")
            return orig_ensure(path, *args, **kwargs)

        monkeypatch.setattr(_st_mod, "ensure_directory", _flaky_ensure)
        ev1 = port.complete(
            auth_req1,
            effect=EffectStatus.COMMITTED,
            payload=AuthorizeLaunchResponsePayload(
                task_id=tid,
                attempt_id=att,
                launch_id=auth_req1.payload.launch_id,
                decision=TxDecisionStatus.COMMITTED,
                task_rev=Revision(5),
            ),
        )
        assert coord.ingest_port_event(ev1, now_mono=1.4) is True
        # Must NOT strand: _pending_auths[acq] retained and exact same tx_id/launch_id re-queued!
        assert acq in coord._pending_auths
        rec_mid = ledger.get_responsibility(acq)
        assert rec_mid is not None and rec_mid.state.value == "AUTH_PENDING"

        coord.run_tick(now_mono=10.0, enable_renewals=False, enable_snapshots=False)
        auth_reqs = [r for r, _ in port.submitted if r.operation_kind is OperationKind.AUTHORIZE_LAUNCH]
        assert len(auth_reqs) == 2
        assert auth_reqs[1].tx_id == auth_req1.tx_id
        assert auth_reqs[1].payload.launch_id == auth_req1.payload.launch_id

        # Retry succeeds -> ensure_directory succeeds -> MarkLaunchAuthorized -> LaunchTicket initiated.
        ev2 = port.complete(
            auth_reqs[1],
            effect=EffectStatus.COMMITTED,
            payload=AuthorizeLaunchResponsePayload(
                task_id=tid,
                attempt_id=att,
                launch_id=auth_reqs[1].payload.launch_id,
                decision=TxDecisionStatus.COMMITTED,
                task_rev=Revision(5),
            ),
        )
        assert coord.ingest_port_event(ev2, now_mono=10.1) is True
        assert acq not in coord._pending_auths
        _drain_into(lane, coord, expect=1)
        rec_after = ledger.get_responsibility(acq)
        assert rec_after is not None and rec_after.state.value == "LAUNCH_INTENT"
        coord.run_tick(now_mono=10.2, enable_renewals=False, enable_snapshots=False)
        assert len(launched) == 1 and launched[0].launch_id == auth_req1.payload.launch_id
    finally:
        lane.stop()


def test_mark_snapshots_due_republishes_immediately_idle_and_inflight(tmp_path: Path) -> None:
    """GPU probe state transitions trigger an immediate snapshot republish without waiting loop_interval_s."""
    from qqtools.plugins.qexp.agent.local_probes import GpuProbeSnapshot
    from qqtools.plugins.qexp.agent.reactor import _gpu_probe_snapshot_changed

    _, ledger = _mk_ledger(tmp_path)
    lane = LocalCommitLane(ledger)
    try:
        b1 = _binding(1, tmp_path)
        st = _state([b1])
        st.loop_interval_s = 5.0
        bk1 = next(iter(st.bindings))
        port = FakeProjectPort(free_slots=4)
        coord = DispatchCoordinator(
            st,
            port,
            lane,
            machine_name=MACH_1,
            local_capabilities=LOCAL_CAPS,
            shared_capabilities=SHARED_CAPS,
            clock_utc_fn=lambda: NOW_UTC,
        )

        # 1. Tick 0 publishes seq=1 while gpu_probe is still None.
        coord.run_tick(now_mono=0.0, enable_renewals=False, enable_snapshots=True)
        snaps = [r for r, _ in port.submitted if r.operation_kind is OperationKind.PUBLISH_MACHINE_SNAPSHOT]
        assert len(snaps) == 1
        assert snaps[0].payload.gpu_discovery_status == "unavailable"

        # 2. In-flight invalidation: mark_snapshots_due while seq=1 is in flight sets dirty,
        #    so completion schedules seq=2 immediately instead of waiting +5.0s.
        coord.mark_snapshots_due(now_mono=0.1)
        ev1 = port.complete(
            snaps[0], effect=EffectStatus.COMMITTED, payload=PublishMachineSnapshotResponsePayload(MACH_1, Revision(1))
        )
        assert coord.ingest_port_event(ev1, now_mono=0.2) is True
        coord.run_tick(now_mono=0.2, enable_renewals=False, enable_snapshots=True)
        snaps = [r for r, _ in port.submitted if r.operation_kind is OperationKind.PUBLISH_MACHINE_SNAPSHOT]
        assert len(snaps) == 2

        # 3. Complete seq=2 (next scheduled due = 5.3); idle mark_snapshots_due pulls due back to 0.5.
        ev2 = port.complete(
            snaps[1], effect=EffectStatus.COMMITTED, payload=PublishMachineSnapshotResponsePayload(MACH_1, Revision(2))
        )
        assert coord.ingest_port_event(ev2, now_mono=0.3) is True
        coord.run_tick(now_mono=0.4, enable_renewals=False, enable_snapshots=True)
        assert len([r for r, _ in port.submitted if r.operation_kind is OperationKind.PUBLISH_MACHINE_SNAPSHOT]) == 2
        coord.mark_snapshots_due(now_mono=0.5)
        coord.run_tick(now_mono=0.5, enable_renewals=False, enable_snapshots=True)
        snaps = [r for r, _ in port.submitted if r.operation_kind is OperationKind.PUBLISH_MACHINE_SNAPSHOT]
        assert len(snaps) == 3

        # 4. _gpu_probe_snapshot_changed ignores timestamp-only refreshes and flags visibility/status changes.
        p_ok_1 = GpuProbeSnapshot(
            status="available",
            observed_mono=1.0,
            observed_at="2026-12-25T00:00:00Z",
            visible_gpu_ids=(0, 1),
            draining_gpu_ids=(),
            external_busy_gpu_ids=(),
            idle_excluded_gpu_ids=(),
            external_vram_policy="prefer-clean",
            policy_revision=Revision(1),
        )
        p_ok_2 = GpuProbeSnapshot(
            status="available",
            observed_mono=6.0,
            observed_at="2026-12-25T00:00:05Z",
            visible_gpu_ids=(0, 1),
            draining_gpu_ids=(),
            external_busy_gpu_ids=(),
            idle_excluded_gpu_ids=(),
            external_vram_policy="prefer-clean",
            policy_revision=Revision(1),
        )
        p_changed = GpuProbeSnapshot(
            status="available",
            observed_mono=7.0,
            observed_at="2026-12-25T00:00:06Z",
            visible_gpu_ids=(0,),
            draining_gpu_ids=(),
            external_busy_gpu_ids=(),
            idle_excluded_gpu_ids=(),
            external_vram_policy="prefer-clean",
            policy_revision=Revision(2),
        )
        assert _gpu_probe_snapshot_changed(None, p_ok_1) is True
        assert _gpu_probe_snapshot_changed(p_ok_1, p_ok_2) is False
        assert _gpu_probe_snapshot_changed(p_ok_2, p_changed) is True
        assert bk1 in coord._snaps
    finally:
        lane.stop()
